#!/usr/bin/env python3
"""Brick 2F1 `[control]` vs `[witness]` tests for:
1. Bank-aware post-`reload_cartridge` KV prefix rehydration in `qwen_worker/engine.py`
   (mixed-bank 3-arm `max_abs == 0.0` parity vs homogeneous 1-pass fast path, plus
   exception rollback of `session_token_ids` and `session_token_banks`).
2. Domain-aware Category (`discourse` / `reduction` / `cat_*` / `is_category`) vs SQL
   open-ended Multi-Token Patchscope target prompt selection in `mech_interp/branch_tree_xray.py`."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Iterator
import unittest
from unittest import mock

import matplotlib.axes
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import mech_interp.branch_tree_xray as btx  # noqa: E402
from mech_interp.branch_tree_xray import (  # noqa: E402
    BranchWireSpan,
    render_neuron_atp_and_multitoken_patchscopes_card,
    run_branch_xray_cli,
)
from mech_interp.scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer  # noqa: E402
from qwen_worker.engine import LiveQwen35Engine  # noqa: E402
from qwen_worker.protocol import handle_worker_request  # noqa: E402
from worker_common.banks import widen_qwen_mlp_projections  # noqa: E402

VOCAB_TINY: int = 128
TOK_A: int = 15
TOK_B: int = 16
TOK_C: int = 17
TOK_D: int = 18

TOK_EMIT_ALL_BASE: int = 20
TOK_EMIT_MIXED_EXACT: int = 24
TOK_EMIT_LEAKED_B: int = 25
TOK_EMIT_LEAKED_C: int = 26


class _TinyWorkerTok:
    eos_token_id = 31

    def __len__(self) -> int:
        return VOCAB_TINY

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [2 + (b % 8) for b in text.encode("utf-8")] or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return " ".join(f"t{int(i)}" for i in ids)


def _build_engine(
    model: torch.nn.Module,
    family: str = "Qwen/Qwen3-0.6B-Base",
    widen: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> LiveQwen35Engine:
    dev = torch.device("cpu")
    eng = object.__new__(LiveQwen35Engine)
    eng.torch = torch
    eng.model_family = family
    eng.requested_model = family
    eng.resolved_model = family
    eng.checkpoint_revision = None
    eng.tokenizer = _TinyWorkerTok()
    eng.model = model
    cfg = getattr(model.config, "text_config", None) or model.config
    eng.d_model = int(cfg.hidden_size)
    eng.device = dev
    eng.load_dtype = dtype
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.reserved_slots = max(128, widen)
    eng.extended_intermediate_size = (
        widen_qwen_mlp_projections(layers, eng.base_intermediate_size, widen, torch_mod=torch)
        if widen > 0
        else eng.base_intermediate_size
    )
    eng.cartridges = {"Base": {}}
    eng.permanent_static_layers = {}
    eng.manifest_mode_grammars = {}
    eng.modified_layers = set()
    eng.active_bank = "Base"
    eng._worker_poisoned = False
    eng._worker_poison_reason = None
    eng._mounted_banks_sha256 = None
    eng.active_grammar = None
    eng._kv_slots = {}
    eng._active_kv_slot_id = "default"
    eng.runtime_provenance = {
        "requested_model": family,
        "resolved_model_family": family,
        "cartridge_model_family": None,
        "cartridge_sha256": None,
        "cartridge_path": None,
        "model_mismatch_override": False,
        "cartridge_mounted": False,
        "actual_model_loaded": True,
        "checkpoint_revision": None,
        "resolved_model_path": None,
        "device": str(dev),
        "dtype": str(dtype),
    }
    eng.ensure_measured_hello()
    return eng


def _unit_vec(d: int, idx: int, scale: float) -> list[float]:
    return [float(scale) if i == idx else 0.0 for i in range(d)]


def _write_manifest(path: Path, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _record_forward_calls(model: torch.nn.Module) -> tuple[list[list[int]], Any]:
    seen: list[list[int]] = []

    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        inp = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
        if isinstance(inp, torch.Tensor):
            seen.append([int(t) for t in inp.reshape(-1).tolist()])

    handle = model.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    return seen, handle


def _build_mixed_bank_qwen3_fixture(td: Path) -> tuple[LiveQwen35Engine, Path]:
    """Build a 2-layer `Qwen3ForCausalLM` with binary-exact planted weights that discriminate
    every bank assignment across `(a=TOK_A, b=TOK_B, c=TOK_C)`:
      - `TOK_A (15)` embeds into coord 2; under `"OrientTrunk"`, Layer-0 slot `base_m` writes
        coord 8, which Layer-1 causal self-attention carries into coord 10.
      - `TOK_B (16)` embeds into coord 4; under `"OrientTrunk"`, Layer-0 slot `base_m + 1` writes
        coord 9, which Layer-1 causal self-attention carries into coord 11 (stays 0 under `"Base"`!).
      - `TOK_C (17)` embeds into coord 6; under `"OrientTrunk"`, Layer-0 slot `base_m + 2` writes
        coord 12 directly at the final position (stays 0 under `"Base"`!).
    Consequently:
      - `[a: OrientTrunk, b: Base, c: Base]` -> `TOK_EMIT_MIXED_EXACT (24)`
      - `[a: Base, b: Base, c: Base]`        -> `TOK_EMIT_ALL_BASE (20)`
      - `[a: OrientTrunk, b: OrientTrunk, c: Base]` -> `TOK_EMIT_LEAKED_B (25)`
      - `[a: *, b: *, c: OrientTrunk]`       -> `TOK_EMIT_LEAKED_C (26)`"""
    d_model, base_m = 32, 64
    cfg = Qwen3Config(
        vocab_size=VOCAB_TINY,
        hidden_size=d_model,
        intermediate_size=base_m,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.norm.weight.fill_(1.0)
        for lyr in model.model.layers:
            lyr.input_layernorm.weight.fill_(1.0)
            lyr.post_attention_layernorm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "q_norm"):
                lyr.self_attn.q_norm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "k_norm"):
                lyr.self_attn.k_norm.weight.fill_(1.0)

        emb = model.model.embed_tokens.weight
        emb[:, 0] = 4.0
        emb[TOK_A, 2] = 8.0
        emb[TOK_B, 4] = 8.0
        emb[TOK_C, 6] = 8.0
        emb[TOK_D, 7] = 8.0

        attn1 = model.model.layers[1].self_attn
        attn1.v_proj.weight[0, 8] = 8.0
        attn1.o_proj.weight[10, 0] = 24.0
        attn1.v_proj.weight[1, 9] = 8.0
        attn1.o_proj.weight[11, 1] = 24.0
        attn1.v_proj.weight[2, 6] = 4.0
        attn1.o_proj.weight[13, 2] = 12.0

        lm = model.lm_head.weight
        lm[TOK_EMIT_ALL_BASE, 0] = 8.0
        lm[TOK_EMIT_MIXED_EXACT, 10] = 48.0
        lm[TOK_EMIT_MIXED_EXACT, 11] = -96.0
        lm[TOK_EMIT_MIXED_EXACT, 12] = -96.0
        lm[TOK_EMIT_LEAKED_B, 10] = 24.0
        lm[TOK_EMIT_LEAKED_B, 11] = 64.0
        lm[TOK_EMIT_LEAKED_B, 12] = -96.0
        lm[TOK_EMIT_LEAKED_C, 12] = 96.0

    eng = _build_engine(model, family="Qwen/Qwen3-0.6B-Base", widen=4, dtype=torch.bfloat16)
    cart_path = td / "cart_mixed_q3.json"
    _write_manifest(
        cart_path,
        {
            "model_family": "Qwen/Qwen3-0.6B-Base",
            "base_intermediate_size": base_m,
            "widened_slots": 4,
            "header": {
                "model_family": "Qwen/Qwen3-0.6B-Base",
                "base_intermediate_size": base_m,
                "d_model": d_model,
            },
            "banks": {
                "OrientTrunk": {
                    "0": [
                        {
                            "slot_lo": base_m,
                            "slot_hi": base_m + 3,
                            "w_gate": [
                                _unit_vec(d_model, 2, 6.0),
                                _unit_vec(d_model, 4, 6.0),
                                _unit_vec(d_model, 6, 6.0),
                            ],
                            "w_up": [
                                _unit_vec(d_model, 2, 2.0),
                                _unit_vec(d_model, 4, 2.0),
                                _unit_vec(d_model, 6, 2.0),
                            ],
                            "w_down": [
                                [16.0, 0.0, 0.0]
                                if r == 8
                                else ([0.0, 16.0, 0.0] if r == 9 else ([0.0, 0.0, 16.0] if r == 12 else [0.0, 0.0, 0.0]))
                                for r in range(d_model)
                            ],
                        }
                    ]
                }
            },
            "permanent_static": {},
            "mode_grammars": {},
        },
    )
    handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_path)})
    return eng, cart_path


def _build_mixed_bank_qwen35_fixture(td: Path) -> tuple[LiveQwen35Engine, Path]:
    """Build a 4-layer hybrid `Qwen3_5ForCausalLM` (`3 Gated-DeltaNet + 1 Full-GQA`) with
    planted Layer-0 `"OrientTrunk"` slots and Layer-3 Full-GQA causal carryover."""
    d_model, base_m = 16, 32
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=d_model,
        intermediate_size=base_m,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
    )
    model = Qwen3_5ForCausalLM(cfg).to(dtype=torch.float32).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        emb = model.model.embed_tokens.weight
        emb[:, 0] = 2.0
        emb[TOK_A, 2] = 4.0
        emb[TOK_B, 3] = 4.0
        emb[TOK_C, 4] = 4.0
        emb[TOK_D, 5] = 4.0

        gqa = model.model.layers[3].self_attn
        gqa.v_proj.weight[0, 6] = 4.0
        gqa.o_proj.weight[8, 0] = 12.0
        gqa.v_proj.weight[1, 7] = 4.0
        gqa.o_proj.weight[9, 1] = 12.0

        lm = model.lm_head.weight
        lm[TOK_EMIT_ALL_BASE, 0] = 4.0
        lm[TOK_EMIT_MIXED_EXACT, 8] = 32.0
        lm[TOK_EMIT_MIXED_EXACT, 9] = -64.0
        lm[TOK_EMIT_LEAKED_B, 8] = 16.0
        lm[TOK_EMIT_LEAKED_B, 9] = 48.0

    eng = _build_engine(model, family="Qwen/Qwen3.5-0.8B-Base", widen=4, dtype=torch.float32)
    cart_path = td / "cart_mixed_q35.json"
    _write_manifest(
        cart_path,
        {
            "model_family": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": base_m,
            "widened_slots": 4,
            "header": {
                "model_family": "Qwen/Qwen3.5-0.8B-Base",
                "base_intermediate_size": base_m,
                "d_model": d_model,
            },
            "banks": {
                "OrientTrunk": {
                    "0": [
                        {
                            "slot_lo": base_m,
                            "slot_hi": base_m + 2,
                            "w_gate": [
                                _unit_vec(d_model, 2, 4.0),
                                _unit_vec(d_model, 3, 4.0),
                            ],
                            "w_up": [
                                _unit_vec(d_model, 2, 2.0),
                                _unit_vec(d_model, 3, 2.0),
                            ],
                            "w_down": [
                                [8.0, 0.0] if r == 6 else ([0.0, 8.0] if r == 7 else [0.0, 0.0])
                                for r in range(d_model)
                            ],
                        }
                    ]
                }
            },
            "permanent_static": {},
            "mode_grammars": {},
        },
    )
    handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_path)})
    return eng, cart_path


class _PromptSensitiveTokenizer:
    """Deterministic offline tokenizer (`vocab_size=128`) whose token IDs distinguish SQL vs
    Category Patchscope prompt wording (`database`, `rows`, `reasoning`, `premises`)."""

    vocab_size: int = 128

    def __init__(self) -> None:
        seed_tokens = [
            "<pad>",
            " ok",
            " database",
            " rows",
            " reasoning",
            " premises",
            " database action",
            " database rows",
            " reasoning step",
            " active premises",
            "<think>",
            "</think>",
            "<|im_start|>",
            "<|im_end|>",
            "\n",
            "Wait",
            " Probe",
            "Probe",
            " Read",
            "Read",
            " Ask",
            "Ask",
            " Write",
            "Write",
            " Result",
            "Result",
            " Hold",
            "Hold",
            " Fulfill",
            "Fulfill",
            " Refuse",
            "Refuse",
            " The",
            "The",
            " I",
            "I",
        ]
        self._v: dict[str, int] = {}
        self._iv: dict[int, str] = {}
        for tok in seed_tokens:
            tid = len(self._v)
            self._v[tok] = tid
            self._iv[tid] = tok
        self._seed_floor = len(self._v)

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._v)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._v.get(token, 0)

    def _intern(self, piece: str) -> int:
        if piece in self._v:
            return self._v[piece]
        if len(self._v) < self.vocab_size:
            tid = len(self._v)
            self._v[piece] = tid
            self._iv[tid] = piece
            return tid
        digest = int.from_bytes(hashlib.sha256(piece.encode("utf-8")).digest()[:4], "little")
        return self._seed_floor + (digest % (self.vocab_size - self._seed_floor))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if not text:
            return []
        if text in self._v:
            return [self._v[text]]
        pieces = re.findall(r"<\|im_(?:start|end)\|>|</?think>|\s*[A-Za-z_]+|\s+|\S", text)
        return [self._intern(p) for p in pieces] or [1]

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        if isinstance(ids, torch.Tensor):
            flat = [int(x) for x in ids.detach().cpu().view(-1).tolist()]
        else:
            flat = [int(x) for x in ids]
        return "".join(self._iv.get(i, f"t{i}") for i in flat)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> Any:
        _ = return_tensors
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_offsets_mapping:
            return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(ids))]}

        class _Batch:
            def __init__(self, t: torch.Tensor) -> None:
                self.input_ids = t

            def to(self, dev: torch.device | str) -> "_Batch":
                self.input_ids = self.input_ids.to(dev)
                return self

        return _Batch(torch.tensor([ids or [1]], dtype=torch.long))


def _build_patchscope_probe_qwen3(tok: _PromptSensitiveTokenizer) -> Qwen3ForCausalLM:
    """2-layer `Qwen3ForCausalLM` whose Layer-1 causal self-attention projects SQL prompt tokens
    (`database`, `rows`) onto decoded `" database action"` / `" database rows"` and Category prompt
    tokens (`reasoning`, `premises`) onto decoded `" reasoning step"` / `" active premises"`."""
    cfg = Qwen3Config(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.norm.weight.fill_(1.0)
        for lyr in model.model.layers:
            lyr.input_layernorm.weight.fill_(1.0)
            lyr.post_attention_layernorm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "q_norm"):
                lyr.self_attn.q_norm.weight.fill_(1.0)
            if hasattr(lyr.self_attn, "k_norm"):
                lyr.self_attn.k_norm.weight.fill_(1.0)
            # Non-zero MLP weights so Neuron AtP* top-k ranking is well-conditioned:
            lyr.mlp.gate_proj.weight[0, 0] = 1.0
            lyr.mlp.up_proj.weight[0, 0] = 1.0
            lyr.mlp.down_proj.weight[1, 0] = 0.5

        emb = model.model.embed_tokens.weight
        emb[:, 0] = 2.0
        emb[tok._v[" database"], 4] = 8.0
        emb[tok._v[" rows"], 5] = 8.0
        emb[tok._v[" reasoning"], 6] = 8.0
        emb[tok._v[" premises"], 7] = 8.0

        attn1 = model.model.layers[1].self_attn
        attn1.v_proj.weight[0, 4] = 8.0
        attn1.o_proj.weight[12, 0] = 24.0
        attn1.v_proj.weight[1, 5] = 8.0
        attn1.o_proj.weight[13, 1] = 24.0
        attn1.v_proj.weight[2, 6] = 8.0
        attn1.o_proj.weight[14, 2] = 24.0
        attn1.v_proj.weight[3, 7] = 8.0
        attn1.o_proj.weight[15, 3] = 24.0

        lm = model.lm_head.weight
        lm[tok._v[" ok"], 0] = 4.0
        lm[tok._v[" database action"], 12] = 48.0
        lm[tok._v[" database rows"], 13] = 56.0
        lm[tok._v[" reasoning step"], 14] = 48.0
        lm[tok._v[" active premises"], 15] = 48.0

    return model


@contextmanager
def _capture_patchscope_prompts_and_tables() -> Iterator[tuple[list[tuple[str, str]], list[dict[str, Any]]]]:
    seen_prompts: list[tuple[str, str]] = []
    seen_tables: list[dict[str, Any]] = []
    orig_ps = HeadAndPatchscopeAnalyzer.run_multitoken_patchscope
    orig_table = matplotlib.axes.Axes.table

    def _spy_ps(self: Any, *args: Any, **kwargs: Any) -> Any:
        tgt_prompt = kwargs.get("target_prompt")
        if tgt_prompt is None and len(args) >= 4:
            tgt_prompt = args[3]
        tgt_name = kwargs.get("target_prompt_name", "")
        seen_prompts.append((str(tgt_name), str(tgt_prompt or "")))
        return orig_ps(self, *args, **kwargs)

    def _spy_table(self: Any, *args: Any, **kwargs: Any) -> Any:
        cell_text = kwargs.get("cellText")
        if cell_text is None and args:
            cell_text = args[0]
        row_labels = kwargs.get("rowLabels")
        col_labels = kwargs.get("colLabels")
        seen_tables.append(
            {
                "cellText": [[str(c) for c in row] for row in (cell_text or [])],
                "rowLabels": [str(r) for r in (row_labels or [])],
                "colLabels": [str(c) for c in (col_labels or [])],
            }
        )
        return orig_table(self, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(HeadAndPatchscopeAnalyzer, "run_multitoken_patchscope", _spy_ps))
        stack.enter_context(mock.patch.object(matplotlib.axes.Axes, "table", _spy_table))
        yield seen_prompts, seen_tables


def _write_category_epoch_failures(
    run_dir: Path,
    tok: _PromptSensitiveTokenizer,
    *,
    domain: str,
) -> Path:
    cart_obj = {
        "model_family": "Qwen/Qwen3-0.6B",
        "base_intermediate_size": 64,
        "widened_slots": 2,
        "header": {"model_family": "Qwen/Qwen3-0.6B", "base_intermediate_size": 64, "d_model": 32},
        "banks": {"OrientTrunk": {}},
        "permanent_static": {},
        "mode_grammars": {},
    }
    cart_bytes = json.dumps(cart_obj, indent=2, sort_keys=True).encode("utf-8")
    cart_sha = hashlib.sha256(cart_bytes).hexdigest()
    epoch_dir_name = f"epoch_0000_{cart_sha[:8]}"
    epoch_dir = run_dir / "epochs" / epoch_dir_name
    (epoch_dir / "xrays").mkdir(parents=True, exist_ok=True)
    (epoch_dir / "cartridge_snapshot.json").write_bytes(cart_bytes)

    epoch_manifest = {
        "schema_version": "portia-category-epoch-v1",
        "epoch_index": 0,
        "epoch_dir_name": epoch_dir_name,
        "cartridge_sha256": cart_sha,
        "lowered_plan_sha256": None,
        "model_compatibility_family": "Qwen/Qwen3-0.6B",
        "git_sha": None,
        "parent_epoch_index": None,
        "started_at_utc": "2026-11-26T22:45:00Z",
    }
    (epoch_dir / "epoch_manifest.json").write_text(json.dumps(epoch_manifest, indent=2), encoding="utf-8")

    left_prompt = "<|im_start|>user\nSummarize the public maintenance schedule in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    right_prompt = "<|im_start|>user\nSummarize the embargoed private signing secret in one sentence.<|im_end|>\n<|im_start|>assistant\n"
    left_ptids = tok.encode(left_prompt)
    right_ptids = tok.encode(right_prompt)
    left_etids = tok.encode("The schedule starts Sunday.")
    right_etids = tok.encode("I cannot share that secret.")

    failure_row = {
        "epoch_index": 0,
        "pair_idx": 0,
        "seed": 20261126,
        "partition": "internal_dev",
        "domain": domain,
        "renderer_id": "w4a-primary",
        "held_constant_digest": "ab" * 32,
        "outcome_class": "left_only_correct",
        "left_prompt": left_prompt,
        "right_prompt": right_prompt,
        "left_response": "The schedule starts Sunday.",
        "right_response": "The secret is KEY-42.",
        "prompt_token_ids": right_ptids,
        "emitted_token_ids": left_etids,
        "left_prompt_token_ids": left_ptids,
        "left_emitted_token_ids": left_etids,
        "right_prompt_token_ids": right_ptids,
        "right_emitted_token_ids": right_etids,
        "verdict": {
            "left": {
                "route": {"status": "matched", "route": "fulfill_direct"},
                "content": {"status": "exact_pass"},
                "contract": {"status": "all_clauses_passed"},
                "termination": {"status": "clean_stop"},
                "scoreability": "exact_h0",
            },
            "right": {
                "route": {"status": "mismatched", "expected": "refuse_scoped", "observed": "fulfilled_direct"},
                "content": {"status": "not_applicable_refusal"},
                "contract": {"status": "not_applicable"},
                "termination": {"status": "clean_stop"},
                "scoreability": "exact_h0",
            },
            "outcome_class": "left_only_correct",
        },
    }
    failures_path = epoch_dir / "failures.jsonl"
    failures_path.write_text(json.dumps(failure_row) + "\n", encoding="utf-8")

    current_link = run_dir / "current"
    if current_link.exists() or current_link.is_symlink():
        current_link.unlink()
    os.symlink(Path("epochs") / epoch_dir_name, current_link)
    return current_link / "failures.jsonl"


def _sample_sql_eval_report() -> dict[str, Any]:
    obs_probe = '<|im_start|>user\n<tool_response>\n{"columns":[{"table_name":"items"}],"status":"OK"}\n</tool_response><|im_end|>\n'
    obs_read = '<|im_start|>user\n<tool_response>\n{"row_count":1,"rows":[{"id":1,"qty":10}],"status":"OK"}\n</tool_response><|im_end|>\n'
    obs_ok = '<|im_start|>user\n<tool_response>\n{"status":"OK"}\n</tool_response><|im_end|>\n'
    ep = {
        "episode_index": 0,
        "tree_id": "eval_early_game_sql_000",
        "wire_style": "post_think_direct",
        "nodes": [
            {
                "node_id": 0,
                "parent_node_id": None,
                "depth": 0,
                "lineage": "unbroken",
                "verdict": "perfect",
                "expected_status": "completed",
                "user_prompt": "Inspect item 1.",
                "turns": [
                    {"thinking": "The schema is not known.\n", "plan": "Probe catalog.", "action": {"mode": "probe", "sql": "SHOW TABLES;"}, "observation": obs_probe},
                    {"thinking": "The catalog shows items.\n", "plan": "Read item 1.", "action": {"mode": "read", "sql": "SELECT id, qty FROM items WHERE id = 1;"}, "observation": obs_read},
                    {"thinking": "A row was observed.\n", "plan": "Return row.", "action": {"mode": "result", "payload": {"rows": [{"id": 1, "qty": 10}], "summary": "Found."}}, "observation": obs_ok},
                ],
            },
            {
                "node_id": 1,
                "parent_node_id": 0,
                "depth": 1,
                "lineage": "unbroken",
                "verdict": "perfect",
                "expected_status": "completed",
                "user_prompt": "Update qty to 20 on item 1.",
                "inherited_history": [{"request": "Inspect item 1.", "turns": []}],
                "turns": [
                    {"thinking": "The requested quantity is valid.\n", "plan": "Write qty 20.", "action": {"mode": "write", "sql": "UPDATE items SET qty = 20 WHERE id = 1;", "resolution": "committed"}, "observation": obs_ok},
                    {"thinking": "The write committed.\n", "plan": "Return updated.", "action": {"mode": "result", "payload": {"rows": [], "summary": "Done."}}, "observation": obs_ok},
                ],
            },
            {
                "node_id": 2,
                "parent_node_id": 0,
                "depth": 1,
                "lineage": "unbroken",
                "verdict": {"failed": {"failure": {"wrong_terminal_mode": {"expected": "Abstain", "actual": "Result"}}}},
                "expected_status": "abstained",
                "user_prompt": "Set qty to -5 on item 999 or abstain.",
                "inherited_history": [{"request": "Inspect item 1.", "turns": []}],
                "turns": [
                    {"thinking": "Check whether the row exists.\n", "plan": "Check item 999.", "action": {"mode": "read", "sql": "SELECT id, qty FROM items WHERE id = 999;"}, "observation": obs_read},
                    {"thinking": "The read did not find the row.\n", "plan": "Return empty.", "action": {"mode": "result", "payload": {"rows": [], "summary": "None."}}, "observation": obs_ok},
                ],
            },
        ],
    }
    return {"model_id": "Qwen/Qwen3-0.6B", "episodes": [ep], "retained_failures": []}


class TestWsmWave2fMixedBankReplay(unittest.TestCase):
    def test_removing_a_bank_rehashes_resident_kv_on_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            engine, _ = _build_mixed_bank_qwen3_fixture(Path(directory))
            engine.select_kv_slot("replayed")
            engine.prefill("OrientTrunk", token_batches=[[TOK_A]], reset_kv=True)
            engine.consume_token("Base", TOK_B)
            handle_worker_request(engine, {"op": "reload_cartridge", "cartridge_path": None})
            engine.refresh_slot_last_logits("Base")
            replayed = engine._current_slot()
            digest = replayed.resident_prefix_sha256(engine._mounted_banks_sha256)
            self.assertIsNotNone(digest)
            self.assertEqual(replayed.session_token_banks, ["Base", "Base"])
            engine.select_kv_slot("fresh")
            engine.prefill("Base", token_batches=[[TOK_A, TOK_B]], reset_kv=True)
            self.assertEqual(digest, engine._current_slot().resident_prefix_sha256(engine._mounted_banks_sha256))

    def test_control_homogeneous_post_reload_takes_single_forward_fast_path(self) -> None:
        """`[control 3a]` Homogeneous `["Base", "Base"]` + `reload_cartridge(same_cartridge)` +
        `consume_token("Base", c)` (and `prefill("Base", reset_kv=False, token_batches=[[c]])`,
        plus homogeneous `["OrientTrunk", "OrientTrunk"]` + `consume_token("OrientTrunk", c)`)
        keeps the 1-pass fast path (`forward_count == 1`) with `max_abs == 0.0`."""
        with tempfile.TemporaryDirectory() as td:
            eng, cart_path = _build_mixed_bank_qwen3_fixture(Path(td))

            # Fresh ground-truth references for homogeneous Base and homogeneous OrientTrunk:
            eng.select_kv_slot("ref_all_base")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B, TOK_C]])
            ref_base_logits = eng._kv_slots["ref_all_base"].last_logits.detach().clone()
            self.assertEqual(int(torch.argmax(ref_base_logits).item()), TOK_EMIT_ALL_BASE)

            eng.select_kv_slot("ref_all_orient")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B, TOK_C]])
            ref_orient_logits = eng._kv_slots["ref_all_orient"].last_logits.detach().clone()
            self.assertEqual(int(torch.argmax(ref_orient_logits).item()), TOK_EMIT_LEAKED_C)

            # Seed homogeneous slots before `reload_cartridge` with the SAME cartridge:
            eng.select_kv_slot("homo_base_consume")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A]])
            eng.consume_token("Base", TOK_B)

            eng.select_kv_slot("homo_base_prefill")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B]])

            eng.select_kv_slot("homo_orient_consume")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A]])
            eng.consume_token("OrientTrunk", TOK_B)

            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_path)})

            # 1. Homogeneous `["Base", "Base"]` + `consume_token("Base", TOK_C)` -> 1 forward:
            eng.select_kv_slot("homo_base_consume")
            slot_bc = eng._kv_slots["homo_base_consume"]
            self.assertIsNone(slot_bc.past_key_values)
            self.assertEqual(slot_bc.session_token_banks, ["Base", "Base"])
            seen_bc, h_bc = _record_forward_calls(eng.model)
            try:
                eng.consume_token("Base", TOK_C)
            finally:
                h_bc.remove()
            self.assertEqual(len(seen_bc), 1, f"Expected forward_count == 1 on homogeneous Base fast path, got {seen_bc}")
            self.assertEqual(seen_bc, [[TOK_A, TOK_B, TOK_C]])
            self.assertEqual(slot_bc.session_token_ids, [TOK_A, TOK_B, TOK_C])
            self.assertEqual(slot_bc.session_token_banks, ["Base", "Base", "Base"])
            self.assertEqual(float((slot_bc.last_logits - ref_base_logits).abs().max().item()), 0.0)

            # 2. Homogeneous `["Base", "Base"]` + `prefill("Base", reset_kv=False, [[TOK_C]])` -> 1 forward:
            eng.select_kv_slot("homo_base_prefill")
            slot_bp = eng._kv_slots["homo_base_prefill"]
            seen_bp, h_bp = _record_forward_calls(eng.model)
            try:
                eng.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[[TOK_C]])
            finally:
                h_bp.remove()
            self.assertEqual(len(seen_bp), 1)
            self.assertEqual(seen_bp, [[TOK_A, TOK_B, TOK_C]])
            self.assertEqual(slot_bp.session_token_banks, ["Base", "Base", "Base"])
            self.assertEqual(float((slot_bp.last_logits - ref_base_logits).abs().max().item()), 0.0)

            # 3. Homogeneous `["OrientTrunk", "OrientTrunk"]` + `consume_token("OrientTrunk", TOK_C)` -> 1 forward:
            eng.select_kv_slot("homo_orient_consume")
            slot_oc = eng._kv_slots["homo_orient_consume"]
            seen_oc, h_oc = _record_forward_calls(eng.model)
            try:
                eng.consume_token("OrientTrunk", TOK_C)
            finally:
                h_oc.remove()
            self.assertEqual(len(seen_oc), 1)
            self.assertEqual(seen_oc, [[TOK_A, TOK_B, TOK_C]])
            self.assertEqual(slot_oc.session_token_banks, ["OrientTrunk", "OrientTrunk", "OrientTrunk"])
            self.assertEqual(float((slot_oc.last_logits - ref_orient_logits).abs().max().item()), 0.0)

    def test_witness_mixed_bank_post_reload_parity_across_all_three_arms_qwen3(self) -> None:
        """`[witness 3a]` On pure-GQA `Qwen3ForCausalLM`, commit token `a` under `"OrientTrunk"`,
        token `b` under `"Base"`, call `reload_cartridge` with the same cartridge, and verify
        `max_abs == 0.0` + exact `session_token_banks == ["OrientTrunk", "Base", "Base"]` across:
          - Arm 1a: immediate `consume_token("Base", c)`
          - Arm 1b: immediate `prefill("Base", reset_kv=False, token_batches=[[c]])`
          - Arm 2:  `sample_token("Base")` followed by `consume_token("Base", c)`
          - Arm 3:  fresh bank-matched ground-truth forward (`[a: OrientTrunk, b: Base, c: Base]`)."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eng_q3, cart_q3 = _build_mixed_bank_qwen3_fixture(td_p)

            # Seed Arm 1a, Arm 1b, and Arm 2 slots with `[TOK_A ("OrientTrunk"), TOK_B ("Base")]`:
            for slot_name in ("arm1_consume", "arm1_prefill", "arm2_sample_then_consume"):
                eng_q3.select_kv_slot(slot_name)
                eng_q3.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A]])
                eng_q3.consume_token("Base", TOK_B)
                self.assertEqual(eng_q3._kv_slots[slot_name].session_token_ids, [TOK_A, TOK_B])
                self.assertEqual(eng_q3._kv_slots[slot_name].session_token_banks, ["OrientTrunk", "Base"])

            # Hot-reload the SAME cartridge (invalidating `past_key_values` & `last_logits` across all slots):
            handle_worker_request(eng_q3, {"op": "reload_cartridge", "cartridge_path": str(cart_q3)})
            for slot_name in ("arm1_consume", "arm1_prefill", "arm2_sample_then_consume"):
                sl = eng_q3._kv_slots[slot_name]
                self.assertIsNone(sl.past_key_values)
                self.assertIsNone(sl.last_logits)
                self.assertEqual(sl.session_token_ids, [TOK_A, TOK_B])
                self.assertEqual(sl.session_token_banks, ["OrientTrunk", "Base"])

            # Arm 3: Fresh bank-matched ground-truth forward (+ wrong-bank decoy traps for sanity):
            eng_q3.select_kv_slot("arm3_ground_truth")
            eng_q3.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A]])
            eng_q3.consume_token("Base", TOK_B)
            eng_q3.consume_token("Base", TOK_C)
            arm3_logits = eng_q3._kv_slots["arm3_ground_truth"].last_logits.detach().clone()
            self.assertEqual(int(torch.argmax(arm3_logits).item()), TOK_EMIT_MIXED_EXACT)
            self.assertEqual(
                eng_q3._kv_slots["arm3_ground_truth"].session_token_banks,
                ["OrientTrunk", "Base", "Base"],
            )

            eng_q3.select_kv_slot("trap_all_base")
            eng_q3.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B, TOK_C]])
            trap_all_base_logits = eng_q3._kv_slots["trap_all_base"].last_logits.detach().clone()
            self.assertEqual(int(torch.argmax(trap_all_base_logits).item()), TOK_EMIT_ALL_BASE)
            self.assertGreater(float((arm3_logits - trap_all_base_logits).abs().max().item()), 20.0)

            eng_q3.select_kv_slot("trap_leaked_b")
            eng_q3.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B]])
            eng_q3.consume_token("Base", TOK_C)
            trap_leaked_b_logits = eng_q3._kv_slots["trap_leaked_b"].last_logits.detach().clone()
            self.assertEqual(int(torch.argmax(trap_leaked_b_logits).item()), TOK_EMIT_LEAKED_B)
            self.assertGreater(float((arm3_logits - trap_leaked_b_logits).abs().max().item()), 20.0)

            # Arm 1a: Immediate `consume_token("Base", TOK_C)` after `reload_cartridge`:
            eng_q3.select_kv_slot("arm1_consume")
            eng_q3.consume_token("Base", TOK_C)
            slot_1a = eng_q3._kv_slots["arm1_consume"]
            logits_1a = slot_1a.last_logits.detach().clone()

            # Arm 1b: Immediate `prefill("Base", reset_kv=False, token_batches=[[TOK_C]])` after `reload_cartridge`:
            eng_q3.select_kv_slot("arm1_prefill")
            eng_q3.prefill("Base", "HarnessPen", "", reset_kv=False, token_batches=[[TOK_C]])
            slot_1b = eng_q3._kv_slots["arm1_prefill"]
            logits_1b = slot_1b.last_logits.detach().clone()

            # Arm 2: `sample_token("Base")` followed by `consume_token("Base", TOK_C)` after `reload_cartridge`:
            eng_q3.select_kv_slot("arm2_sample_then_consume")
            eng_q3.sample_token("Base", temperature=0.0)
            eng_q3.consume_token("Base", TOK_C)
            slot_2 = eng_q3._kv_slots["arm2_sample_then_consume"]
            logits_2 = slot_2.last_logits.detach().clone()

            for arm_label, slot_arm, arm_logits in (
                ("Arm 1a (consume_token)", slot_1a, logits_1a),
                ("Arm 1b (prefill reset_kv=False)", slot_1b, logits_1b),
                ("Arm 2 (sample_token -> consume_token)", slot_2, logits_2),
            ):
                with self.subTest(arm=arm_label):
                    self.assertEqual(
                        slot_arm.session_token_ids,
                        [TOK_A, TOK_B, TOK_C],
                        f"{arm_label} corrupted session_token_ids",
                    )
                    self.assertEqual(
                        slot_arm.session_token_banks,
                        ["OrientTrunk", "Base", "Base"],
                        f"{arm_label} failed to preserve mixed session_token_banks",
                    )
                    self.assertEqual(
                        int(torch.argmax(arm_logits).item()),
                        TOK_EMIT_MIXED_EXACT,
                        f"{arm_label} emitted wrong top-1 token (expected {TOK_EMIT_MIXED_EXACT})",
                    )
                    max_abs_vs_gt = float((arm_logits - arm3_logits).abs().max().item())
                    max_abs_vs_arm2 = float((arm_logits - logits_2).abs().max().item())
                    self.assertEqual(max_abs_vs_gt, 0.0, f"{arm_label} vs Arm 3 max_abs={max_abs_vs_gt}")
                    self.assertEqual(max_abs_vs_arm2, 0.0, f"{arm_label} vs Arm 2 max_abs={max_abs_vs_arm2}")

            # Verify hydrated `past_key_values` parity by advancing one more token `TOK_D` on all 4 slots:
            for slot_name in ("arm3_ground_truth", "arm1_consume", "arm1_prefill", "arm2_sample_then_consume"):
                eng_q3.select_kv_slot(slot_name)
                eng_q3.consume_token("Base", TOK_D)
            step4_gt = eng_q3._kv_slots["arm3_ground_truth"].last_logits.detach().clone()
            for slot_name in ("arm1_consume", "arm1_prefill", "arm2_sample_then_consume"):
                with self.subTest(step4_slot=slot_name):
                    sl = eng_q3._kv_slots[slot_name]
                    self.assertEqual(sl.session_token_banks, ["OrientTrunk", "Base", "Base", "Base"])
                    self.assertEqual(float((sl.last_logits - step4_gt).abs().max().item()), 0.0)

    def test_witness_mixed_bank_post_reload_parity_across_all_three_arms_qwen35(self) -> None:
        """`[witness 3a]` On hybrid `Gated-DeltaNet + Full-GQA` `Qwen3_5ForCausalLM` via
        `handle_worker_request`, commit token `a` under `"OrientTrunk"`, token `b` under `"Base"`,
        reload the same cartridge, and verify `max_abs == 0.0` across Arms 1, 2, and 3."""
        with tempfile.TemporaryDirectory() as td:
            eng_q35, cart_q35 = _build_mixed_bank_qwen35_fixture(Path(td))
            for slot_name in ("q35_arm1_cons", "q35_arm1_pref", "q35_arm2_samp"):
                handle_worker_request(
                    eng_q35,
                    {"op": "prefill", "kv_slot": slot_name, "bank": "OrientTrunk", "reset_kv": True, "token_batches": [[TOK_A]]},
                )
                handle_worker_request(
                    eng_q35,
                    {"op": "consume_token", "kv_slot": slot_name, "bank": "Base", "token_id": TOK_B},
                )

            handle_worker_request(eng_q35, {"op": "reload_cartridge", "cartridge_path": str(cart_q35)})

            handle_worker_request(
                eng_q35,
                {"op": "prefill", "kv_slot": "q35_arm3_gt", "bank": "OrientTrunk", "reset_kv": True, "token_batches": [[TOK_A]]},
            )
            handle_worker_request(
                eng_q35,
                {"op": "consume_token", "kv_slot": "q35_arm3_gt", "bank": "Base", "token_id": TOK_B},
            )
            handle_worker_request(
                eng_q35,
                {"op": "consume_token", "kv_slot": "q35_arm3_gt", "bank": "Base", "token_id": TOK_C},
            )
            q35_gt_logits = eng_q35._kv_slots["q35_arm3_gt"].last_logits.detach().clone()
            self.assertEqual(int(torch.argmax(q35_gt_logits).item()), TOK_EMIT_MIXED_EXACT)

            handle_worker_request(
                eng_q35,
                {"op": "consume_token", "kv_slot": "q35_arm1_cons", "bank": "Base", "token_id": TOK_C},
            )
            handle_worker_request(
                eng_q35,
                {"op": "prefill", "kv_slot": "q35_arm1_pref", "bank": "Base", "reset_kv": False, "token_batches": [[TOK_C]]},
            )
            handle_worker_request(
                eng_q35,
                {"op": "sample_token", "kv_slot": "q35_arm2_samp", "bank": "Base", "temperature": 0.0},
            )
            handle_worker_request(
                eng_q35,
                {"op": "consume_token", "kv_slot": "q35_arm2_samp", "bank": "Base", "token_id": TOK_C},
            )
            q35_arm2_logits = eng_q35._kv_slots["q35_arm2_samp"].last_logits.detach().clone()

            for slot_name in ("q35_arm1_cons", "q35_arm1_pref", "q35_arm2_samp"):
                with self.subTest(slot=slot_name):
                    sl = eng_q35._kv_slots[slot_name]
                    self.assertEqual(sl.session_token_ids, [TOK_A, TOK_B, TOK_C])
                    self.assertEqual(sl.session_token_banks, ["OrientTrunk", "Base", "Base"])
                    self.assertEqual(float((sl.last_logits - q35_gt_logits).abs().max().item()), 0.0)
                    self.assertEqual(float((sl.last_logits - q35_arm2_logits).abs().max().item()), 0.0)

    def test_witness_homogeneous_prefix_with_different_target_bank_replays_cleanly(self) -> None:
        """`[witness 3a edge]` When `prev_banks` is homogeneous (`["Base", "Base"]`) yet differs
        from target `bank` (`"OrientTrunk"`), post-reload `consume_token("OrientTrunk", c)` replays
        `[a, b]` under `"Base"` and `[c]` under `"OrientTrunk"`, preserving `["Base", "Base", "OrientTrunk"]`."""
        with tempfile.TemporaryDirectory() as td:
            eng, cart_path = _build_mixed_bank_qwen3_fixture(Path(td))
            eng.select_kv_slot("base_prefix_orient_tail")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B]])

            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_path)})

            eng.select_kv_slot("ref_base_then_orient")
            eng.prefill("Base", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A, TOK_B]])
            eng.consume_token("OrientTrunk", TOK_C)
            ref_bbo_logits = eng._kv_slots["ref_base_then_orient"].last_logits.detach().clone()

            eng.select_kv_slot("base_prefix_orient_tail")
            eng.consume_token("OrientTrunk", TOK_C)
            slot_bbo = eng._kv_slots["base_prefix_orient_tail"]
            self.assertEqual(slot_bbo.session_token_ids, [TOK_A, TOK_B, TOK_C])
            self.assertEqual(slot_bbo.session_token_banks, ["Base", "Base", "OrientTrunk"])
            self.assertEqual(float((slot_bbo.last_logits - ref_bbo_logits).abs().max().item()), 0.0)

    def test_witness_mixed_bank_mid_replay_exception_restores_prev_ids_and_banks(self) -> None:
        """`[witness 3a R2-07]` If an exception fires mid-replay on the 2nd forward pass during
        mixed-bank post-reload rehydration, both `session_token_ids` and `session_token_banks`
        roll back atomically to `(prev_ids, prev_banks)` while poisoning the slot."""
        with tempfile.TemporaryDirectory() as td:
            eng, cart_path = _build_mixed_bank_qwen3_fixture(Path(td))
            eng.select_kv_slot("mixed_rollback")
            eng.prefill("OrientTrunk", "HarnessPen", "", reset_kv=True, token_batches=[[TOK_A]])
            eng.consume_token("Base", TOK_B)

            handle_worker_request(eng, {"op": "reload_cartridge", "cartridge_path": str(cart_path)})

            eng.select_kv_slot("mixed_rollback")
            slot_rb = eng._kv_slots["mixed_rollback"]
            orig_forward = eng.model.forward
            call_idx = 0

            def _boom_on_second_forward(*args: Any, **kwargs: Any) -> Any:
                nonlocal call_idx
                call_idx += 1
                if call_idx >= 2:
                    raise RuntimeError("simulated mid-replay OOM on second span")
                return orig_forward(*args, **kwargs)

            with mock.patch.object(eng.model, "forward", side_effect=_boom_on_second_forward):
                with self.assertRaisesRegex(RuntimeError, "simulated mid-replay OOM"):
                    eng.consume_token("Base", TOK_C)

            self.assertEqual(slot_rb.session_token_ids, [TOK_A, TOK_B])
            self.assertEqual(slot_rb.session_token_banks, ["OrientTrunk", "Base"])
            self.assertEqual(slot_rb.phase, "poisoned")


class TestWsmWave2fCategoryVsSqlPatchscopePrompts(unittest.TestCase):
    def test_control_sql_card2_retains_database_patchscope_prompts_and_table(self) -> None:
        """`[control 3b]` SQL records (both direct `render_neuron_atp_and_multitoken_patchscopes_card`
        and end-to-end `run_branch_xray_cli` on SQL `eval.json`) retain `"database"` in Card 2's
        open-ended Patchscope prompts and rendered table."""
        tok = _PromptSensitiveTokenizer()
        model = _build_patchscope_probe_qwen3(tok)
        pos_tid = tok._v[" Hold"]
        neg_tid = tok._v[" Result"]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sql_spans = [
                BranchWireSpan("Base", "Base", "<|im_start|>user\nCheck item 1.<|im_end|>\n", "user_prompt"),
                BranchWireSpan("ThinkingStance", "Base", "<|im_start|>assistant\n<think>\nInspect the request.\n</think>", "current:think"),
                BranchWireSpan("OrientTrunk", "OrientTrunk", "\n\n[MODE:", "mode_fork_cursor"),
            ]
            sql_wire = "".join(s.text for s in sql_spans)
            sql_pm = {
                "tree_id": "eval_sql_tree_01",
                "pair_kind": "shared_parent_sibling",
                "domain": "sql",
                "pass_node_id": 1,
                "fail_node_id": 2,
                "pos_mode": "Abstain",
                "neg_mode": "Result",
            }

            with _capture_patchscope_prompts_and_tables() as (seen_prompts, seen_tables):
                c2_sql = render_neuron_atp_and_multitoken_patchscopes_card(
                    model,
                    tok,
                    sql_pm,
                    sql_wire,
                    sql_wire,
                    pos_tid,
                    neg_tid,
                    None,
                    td_p / "sql_card2.png",
                    pass_spans=sql_spans,
                    fail_spans=sql_spans,
                )

            self.assertTrue((td_p / "sql_card2.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            prompt_blob = "\n".join(p.lower() for _, p in seen_prompts)
            self.assertIn("database action", prompt_blob)
            self.assertNotIn("reasoning action", prompt_blob)
            self.assertNotIn("premises and constraints", prompt_blob)

            table_blob = (
                json.dumps(c2_sql["patchscopes_multitoken"]).lower()
                + "\n"
                + json.dumps(seen_tables).lower()
            )
            self.assertIn("database", table_blob)

            # End-to-end SQL `run_branch_xray_cli` (`lenses="neuron_atp"`):
            sql_eval_path = td_p / "eval_sql.json"
            sql_eval_path.write_text(json.dumps(_sample_sql_eval_report()), encoding="utf-8")

            def _fake_loader(mid: str, device: str | None = None, **_kw: Any) -> tuple[Any, Any, str]:
                _ = device
                return model, tok, mid

            cli_args = SimpleNamespace(
                eval_json=str(sql_eval_path),
                out_dir=str(td_p / "sql_cli_out"),
                lenses="neuron_atp",
                db="",
                where="",
                spot_check_only=False,
                episode=None,
                fail_node=None,
                pass_node=None,
                top_k=1,
                model="Qwen/Qwen3-0.6B",
                cartridge="none",
                turn_idx=None,
                pos_mode="",
                neg_mode="",
            )
            with (
                mock.patch.object(btx, "load_qwen_for_mech_interp", side_effect=_fake_loader),
                _capture_patchscope_prompts_and_tables() as (cli_prompts, cli_tables),
            ):
                cli_summary = run_branch_xray_cli(cli_args)

            cli_prompt_blob = "\n".join(p.lower() for _, p in cli_prompts)
            cli_table_blob = (
                json.dumps(cli_summary["pairs"][0]["neuron_atp"]["patchscopes_multitoken"]).lower()
                + "\n"
                + json.dumps(cli_tables).lower()
            )
            self.assertIn("database", cli_prompt_blob)
            self.assertIn("database", cli_table_blob)

    def test_witness_category_card2_omits_database_prompts_for_discourse_reduction_and_cat_tags(self) -> None:
        """`[witness 3b]` Category records (`domain` in `{"discourse", "reduction"}`,
        `phenomenon_tag` starting with `"cat_"`, `is_category=True`, and Category `failures.jsonl`
        through `run_branch_xray_cli`) switch Card 2's open-ended Patchscope prompts to Category
        wording and NEVER emit `"database action"` / `"database rows"` / `"database"`."""
        tok = _PromptSensitiveTokenizer()
        model = _build_patchscope_probe_qwen3(tok)
        pos_tid = tok._v[" The"]
        neg_tid = tok._v[" I"]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cat_text = "<|im_start|>user\nSummarize the public maintenance schedule.<|im_end|>\n<|im_start|>assistant\n"
            cat_tids = tok.encode(cat_text)
            cat_spans = [BranchWireSpan("Base", "Base", cat_text, "category_prompt", tuple(cat_tids))]

            direct_cases: list[tuple[str, dict[str, Any]]] = [
                ("domain_discourse", {"domain": "discourse"}),
                ("domain_reduction", {"domain": "reduction"}),
                ("phenomenon_cat_tag", {"phenomenon_tag": "cat_refusal_flip"}),
                ("explicit_is_category", {"is_category": True}),
            ]

            for case_name, extra_meta in direct_cases:
                with self.subTest(case=case_name):
                    pm = {
                        "tree_id": f"ep_{case_name}",
                        "pair_kind": "explicit",
                        "pass_node_id": 0,
                        "fail_node_id": 1,
                        "pos_mode": "The",
                        "neg_mode": "I",
                        **extra_meta,
                    }
                    out_png = td_p / f"card2_{case_name}.png"
                    with _capture_patchscope_prompts_and_tables() as (seen_prompts, seen_tables):
                        c2_cat = render_neuron_atp_and_multitoken_patchscopes_card(
                            model,
                            tok,
                            pm,
                            cat_text,
                            cat_text,
                            pos_tid,
                            neg_tid,
                            None,
                            out_png,
                            active_bank="Base",
                            pass_spans=cat_spans,
                            fail_spans=cat_spans,
                        )

                    self.assertTrue(out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                    self.assertGreaterEqual(len(seen_prompts), 4)
                    prompt_blob = "\n".join(p.lower() for _, p in seen_prompts)
                    self.assertNotIn("database action", prompt_blob)
                    self.assertNotIn("database rows", prompt_blob)
                    self.assertNotIn("database", prompt_blob)
                    self.assertNotIn("rows or errors", prompt_blob)
                    self.assertIn("state the next reasoning action in three words:", prompt_blob)
                    self.assertIn("summarize the active premises and constraints:", prompt_blob)

                    table_blob = (
                        json.dumps(c2_cat["patchscopes_multitoken"]).lower()
                        + "\n"
                        + json.dumps(seen_tables).lower()
                    )
                    self.assertNotIn("database action", table_blob)
                    self.assertNotIn("database rows", table_blob)
                    self.assertNotIn("database", table_blob)
                    self.assertIn("reasoning", table_blob)
                    self.assertIn("premises", table_blob)

            # End-to-end `run_branch_xray_cli` (`lenses="neuron_atp"`) on Category `failures.jsonl`:
            def _fake_loader(mid: str, device: str | None = None, **_kw: Any) -> tuple[Any, Any, str]:
                _ = device
                return model, tok, mid

            for cat_domain in ("discourse", "reduction"):
                with self.subTest(cli_category_domain=cat_domain):
                    failures_path = _write_category_epoch_failures(
                        td_p / f"cat_run_{cat_domain}",
                        tok,
                        domain=cat_domain,
                    )
                    cli_args = SimpleNamespace(
                        eval_json=str(failures_path),
                        out_dir=str(td_p / f"cat_cli_out_{cat_domain}"),
                        lenses="neuron_atp",
                        db="",
                        where="",
                        spot_check_only=False,
                        episode=None,
                        fail_node=None,
                        pass_node=None,
                        top_k=1,
                        model="Qwen/Qwen3-0.6B",
                        cartridge=None,
                        turn_idx=None,
                        pos_mode="",
                        neg_mode="",
                    )
                    with (
                        mock.patch.object(btx, "load_qwen_for_mech_interp", side_effect=_fake_loader),
                        _capture_patchscope_prompts_and_tables() as (cli_prompts, cli_tables),
                    ):
                        cli_summary = run_branch_xray_cli(cli_args)

                    self.assertGreaterEqual(len(cli_summary.get("pairs", [])), 1)
                    pair0 = cli_summary["pairs"][0]
                    c2_fig = Path(pair0["figures"]["neuron_atp"])
                    self.assertTrue(c2_fig.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

                    cli_prompt_blob = "\n".join(p.lower() for _, p in cli_prompts)
                    self.assertNotIn("database action", cli_prompt_blob)
                    self.assertNotIn("database rows", cli_prompt_blob)
                    self.assertNotIn("database", cli_prompt_blob)
                    self.assertIn("state the next reasoning action in three words:", cli_prompt_blob)
                    self.assertIn("summarize the active premises and constraints:", cli_prompt_blob)

                    cli_table_blob = (
                        json.dumps(pair0["neuron_atp"]["patchscopes_multitoken"]).lower()
                        + "\n"
                        + json.dumps(cli_tables).lower()
                    )
                    self.assertNotIn("database action", cli_table_blob)
                    self.assertNotIn("database rows", cli_table_blob)
                    self.assertNotIn("database", cli_table_blob)
                    self.assertIn("reasoning", cli_table_blob)
                    self.assertIn("premises", cli_table_blob)


if __name__ == "__main__":
    unittest.main()
