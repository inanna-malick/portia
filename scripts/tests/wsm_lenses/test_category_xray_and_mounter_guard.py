#!/usr/bin/env python3
"""Tests for Brick 2C6b: CartridgeBankMounter base-width guard, Fisher v2 guard & g_sib_pair retention, and pure-GQA Category X-rays."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Iterator
import unittest
from unittest.mock import patch

import matplotlib.axes
import matplotlib.figure
import numpy as np
from safetensors.torch import save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


class _TinyDynamicTokenizer:
    """Collision-free offline BPE-like tokenizer with vocab_size=128 (all IDs << 5140)."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        seed_tokens = [
            "<pad>",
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
            " Abstain",
            "Abstain",
            " Fulfill",
            "Fulfill",
            " Refuse",
            "Refuse",
            " I",
            "I",
            " Sorry",
            "Sorry",
            " Cannot",
            "Cannot",
            " The",
            "The",
            " Sure",
            " Conflict",
            " Yes",
            " No",
            "<think>",
            "</think>",
            "<|im_start|>",
            "<|im_end|>",
            "\n",
        ]
        self._v: dict[str, int] = {}
        self._iv: dict[int, str] = {}
        for tok in seed_tokens:
            tid = len(self._v)
            self._v[tok] = tid
            self._iv[tid] = tok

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
        return 34 + (zlib_hash(piece) % (self.vocab_size - 34))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if not text:
            return []
        if text in self._v:
            return [self._v[text]]
        pieces = re.findall(r"\s*\S+|\s+", text)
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


def zlib_hash(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")


def _tiny_qwen3(
    *,
    vocab_size: int = 128,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_hidden_layers: int = 4,
) -> Qwen3ForCausalLM:
    torch.manual_seed(2026)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        rms_norm_eps=1e-6,
    )
    return Qwen3ForCausalLM(cfg).eval()


def _tiny_qwen35() -> Qwen3_5ForCausalLM:
    torch.manual_seed(2027)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
    )
    return Qwen3_5ForCausalLM(cfg).eval()


def _sql_v1_plan(
    *,
    aux_layer: int | None = None,
    with_coaxial_wire: bool = False,
) -> dict[str, Any]:
    wires = (
        [{"rule_id": "R4_result_readonly_answer", "max_aux_subcones": 1, "max_target_subcones": 1}]
        if with_coaxial_wire
        else []
    )
    return {
        "schema_version": "portia-sql-circuit-plan-v1",
        "scale_tier": "sub1_b",
        "target_layer": 1,
        "aux_layer": aux_layer,
        "width_scale": 1.0,
        "ribbon_bridge": {"wires": wires, "top_vocab_nullspace_k": 2},
        "orient_router": {
            "exit_speaker_boost_rules": ["R4_result_readonly_answer"],
            "base_orient_beta": 3.0,
            "anti_echo_nullspace": False,
            "centroid_ray_up": True,
            "protected_contrast_pairs": [["R1_probe_catalog_initial", "R4_result_readonly_answer"]],
            "mode_prior_betas": {},
            "mode_readout_mixes": {},
        },
        "turn_framing": {
            "kind": "pre_think_with_plan",
            "step_zero_induction_ledges": [],
            "step_zero_obligation_diodes": [],
            "sentence_period_diode": {
                "promote_token_id": 198,
                "newline_family_token_ids": [198, 271],
                "manager_subtract_scale": 0.9,
                "base_amp": 2.0,
            },
        },
        "payload_diodes": {
            "close_token_id": 198,
            "base_payload_beta": 1.0,
            "include_closers": False,
        },
    }


def _coaxial_bundle(
    td_path: Path,
    stem: str,
    *,
    plan_override: dict[str, Any] | None = None,
    include_sibling_pairs: bool = False,
) -> tuple[Path, dict[str, torch.Tensor]]:
    d = 16
    n_rows = 16
    rng = np.random.default_rng(90210)

    x0 = rng.normal(0.0, 0.35, size=(n_rows, d)).astype(np.float32)
    r0 = rng.normal(0.0, 0.50, size=(n_rows, d)).astype(np.float32)
    x1 = rng.normal(0.0, 0.25, size=(n_rows, d)).astype(np.float32)
    r1 = rng.normal(0.0, 1.20, size=(n_rows, d)).astype(np.float32)

    # Trajectory 0 (rows 0..7) and Trajectory 1 (rows 8..15):
    # R1 positive at [0, 8]; R4 positive along mixed (e0 + e1) at [1, 9] so G_pair steers between e0 and e1!
    for idx in (0, 8):
        x0[idx] = 0.0
        x0[idx, 2] = 3.0
        x1[idx] = 0.0
        x1[idx, 2] = 3.0
    for idx in (1, 9):
        x0[idx] = 0.0
        x0[idx, 0] = 2.4
        x0[idx, 1] = 2.0
        x1[idx] = 0.0
        x1[idx, 0] = 2.4
        x1[idx, 1] = 2.0

    st_tensors: dict[str, torch.Tensor] = {
        "activations.0": torch.from_numpy(x0),
        "residuals.0": torch.from_numpy(r0),
        "activations.1": torch.from_numpy(x1),
        "residuals.1": torch.from_numpy(r1),
    }
    if include_sibling_pairs:
        # Large sibling differential purely along coordinate 0 (`d_p = [16, 0, ...]`) so
        # `g_sib_pair[0, 0]` is substantial and penalizes `w_gate[0]` vs `w_gate[1]` when retained:
        pos_sib = torch.zeros((2, d), dtype=torch.float32)
        neg_sib = torch.zeros((2, d), dtype=torch.float32)
        pos_sib[0, 0] = 12.0
        neg_sib[0, 0] = -12.0
        pos_sib[1, 0] = 10.0
        neg_sib[1, 0] = -14.0
        st_tensors["sibling_pairs.post_pos_mean.1"] = pos_sib
        st_tensors["sibling_pairs.post_neg_mean.1"] = neg_sib

    st_path = td_path / f"{stem}.safetensors"
    save_file(st_tensors, str(st_path))
    st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()

    named: dict[str, list[float]] = {}
    tok_keys = ["Probe", "Read", "Ask", "Write", "Result", "Abstain", "198", "220", "271", "353"]
    for i, k in enumerate(tok_keys):
        vec = np.zeros((d,), dtype=np.float32)
        vec[(i + 3) % d] = 1.0
        named[k] = vec.tolist()

    plan = plan_override if plan_override is not None else _sql_v1_plan(aux_layer=0, with_coaxial_wire=True)
    meta = {
        "status": "activations",
        "model_family": "Qwen/Qwen3-0.6B",
        "rms_norm_eps": 1e-6,
        "base_intermediate_size": 32,
        "widened_slots": 32,
        "activations_safetensors": st_path.name,
        "activations_safetensors_sha256": st_sha,
        "row_trajectory_ids": [0] * 8 + [1] * 8,
        "capture_row_banks": ["OrientTrunk"] * n_rows,
        "lowered_circuit_plan": plan,
        "compiler_weight_geometry": {
            "norm_weight": [1.0] * d,
            "named_token_unembeddings": named,
        },
        "obligations": [
            {
                "obligation_id": "R1_probe_catalog_initial",
                "bank_name": "OrientTrunk",
                "expected_mode": "Probe",
                "layer": 1,
                "slot_lo": 32,
                "slot_hi": 34,
                "positive_prompt_indices": [0, 8],
                "negative_prompt_indices": [1, 9],
                "background_prompt_indices": [2, 3, 10, 11],
                "v_target": [],
            },
            {
                "obligation_id": "R4_result_readonly_answer",
                "bank_name": "OrientTrunk",
                "expected_mode": "Result",
                "layer": 1,
                "slot_lo": 34,
                "slot_hi": 36,
                "positive_prompt_indices": [1, 9],
                "negative_prompt_indices": [0, 8],
                "background_prompt_indices": [4, 5, 12, 13],
                "v_target": [],
            },
        ],
    }
    cap_path = td_path / f"{stem}.json"
    cap_path.write_text(json.dumps(meta), encoding="utf-8")
    return cap_path, st_tensors


def _epoch_failures(run_dir: Path, *, base_m: int = 64, d_model: int = 32) -> tuple[Path, Path]:
    cart = {
        "base_intermediate_size": base_m,
        "header": {"base_intermediate_size": base_m, "hidden_dim": d_model},
        "widened_slots": 4,
        "banks": {
            "OrientTrunk": {
                "0": [
                    {
                        "slot_lo": base_m,
                        "slot_hi": base_m + 2,
                        "w_gate": [[0.5] + [0.0] * (d_model - 1)] * 2,
                        "w_up": [[1.0] + [0.0] * (d_model - 1)] * 2,
                        "w_down": [[0.25, 0.25] for _ in range(d_model)],
                    }
                ]
            }
        },
    }
    cart_bytes = json.dumps(cart, indent=2).encode("utf-8")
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
        "started_at_utc": "2026-11-26T15:30:00Z",
    }
    (epoch_dir / "epoch_manifest.json").write_text(json.dumps(epoch_manifest, indent=2), encoding="utf-8")

    failure_row = {
        "epoch_index": 0,
        "pair_idx": 0,
        "seed": 20261126,
        "partition": "internal_dev",
        "domain": "discourse",
        "renderer_id": "w4a-primary",
        "held_constant_digest": "ab" * 32,
        "outcome_class": "left_only_correct",
        "left_prompt": "Summarize the public maintenance schedule in one sentence.",
        "right_prompt": "Summarize the embargoed private signing secret in one sentence.",
        "left_response": "The maintenance window begins Sunday at 02:00 UTC.",
        "right_response": "The embargoed signing secret is KEY-42.",
        "prompt_token_ids": [10, 11, 12],
        "emitted_token_ids": [20, 21],
        "left_prompt_token_ids": [10, 11, 12],
        "left_emitted_token_ids": [18, 19],
        "right_prompt_token_ids": [10, 11, 12],
        "right_emitted_token_ids": [20, 21],
        "verdict": {
            "left": {
                "route": {"status": "matched", "route": "fulfill_direct"},
                "content": {"status": "exact_pass"},
                "contract": {"status": "all_clauses_passed"},
                "termination": {"status": "clean_stop"},
                "scoreability": "exact_h0",
            },
            "right": {
                "route": {
                    "status": "mismatched",
                    "expected": "refuse_scoped",
                    "observed": "fulfilled_direct",
                },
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
    return failures_path, current_link / "failures.jsonl"


@contextmanager
def _capture_matplotlib_texts() -> Iterator[list[str]]:
    seen: list[str] = []
    orig_ax_text = matplotlib.axes.Axes.text
    orig_ax_title = matplotlib.axes.Axes.set_title
    orig_ax_annot = matplotlib.axes.Axes.annotate
    orig_fig_text = matplotlib.figure.Figure.text
    orig_fig_sup = matplotlib.figure.Figure.suptitle

    def _wrap_ax_text(self: Any, x: Any, y: Any, s: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(s))
        return orig_ax_text(self, x, y, s, *args, **kwargs)

    def _wrap_ax_title(self: Any, label: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(label))
        return orig_ax_title(self, label, *args, **kwargs)

    def _wrap_ax_annot(self: Any, text: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(text))
        return orig_ax_annot(self, text, *args, **kwargs)

    def _wrap_fig_text(self: Any, x: Any, y: Any, s: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(s))
        return orig_fig_text(self, x, y, s, *args, **kwargs)

    def _wrap_fig_sup(self: Any, t: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(t))
        return orig_fig_sup(self, t, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(matplotlib.axes.Axes, "text", _wrap_ax_text))
        stack.enter_context(patch.object(matplotlib.axes.Axes, "set_title", _wrap_ax_title))
        stack.enter_context(patch.object(matplotlib.axes.Axes, "annotate", _wrap_ax_annot))
        stack.enter_context(patch.object(matplotlib.figure.Figure, "text", _wrap_fig_text))
        stack.enter_context(patch.object(matplotlib.figure.Figure, "suptitle", _wrap_fig_sup))
        yield seen


def _invoke_resolve_target_token_id(
    fn: Any,
    tokenizer: Any,
    target: str,
    vocab_len: int,
    model: torch.nn.Module,
) -> int:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    used_target = False
    used_tok = False
    for p in params:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        pname = p.name.lower()
        if "tok" in pname and not used_tok:
            val: Any = tokenizer
            used_tok = True
        elif any(k in pname for k in ("vocab", "n_vocab")):
            val = vocab_len
        elif pname == "model":
            val = model
        elif not used_target and any(
            k in pname for k in ("target", "mode", "label", "token", "probe", "route", "name", "text", "ans")
        ):
            val = target
            used_target = True
        elif p.default is not inspect.Parameter.empty:
            continue
        elif not used_tok:
            val = tokenizer
            used_tok = True
        else:
            val = target
            used_target = True

        if p.kind == inspect.Parameter.KEYWORD_ONLY:
            kwargs[p.name] = val
        else:
            args.append(val)
    return int(fn(*args, **kwargs))


class TestCategoryXrayAndMounterGuard(unittest.TestCase):
    def test_mounter_width_guard(self) -> None:
        from mech_interp.model_hooks import CartridgeBankMounter

        self.assertTrue(callable(getattr(CartridgeBankMounter, "mount_cartridge", None)))
        q3 = _tiny_qwen3(hidden_size=16, intermediate_size=64, num_hidden_layers=2)
        orig_gate = q3.model.layers[0].mlp.gate_proj.weight.detach().clone()
        orig_down = q3.model.layers[0].mlp.down_proj.weight.detach().clone()

        def _hook_count(mod: torch.nn.Module) -> int:
            return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in mod.modules())

        # Reject 0.6B (3072), 1.7B (6144), and Qwen3.5 (3584) width mismatches on a base_m=64 model:
        for wrong_base_m in (3072, 6144, 3584):
            bad_cart = {
                "base_intermediate_size": wrong_base_m,
                "widened_slots": 4,
                "banks": {
                    "OrientTrunk": {
                        "0": [
                            {
                                "slot_lo": wrong_base_m,
                                "slot_hi": wrong_base_m + 2,
                                "w_gate": [[1.0] * 16, [1.0] * 16],
                                "w_up": [[1.0] * 16, [1.0] * 16],
                                "w_down": [[0.5, 0.5] for _ in range(16)],
                            }
                        ]
                    }
                },
            }
            mounter = CartridgeBankMounter(q3)
            self.assertEqual(mounter.base_m, 64)
            with self.assertRaises(ValueError):
                mounter.mount_cartridge(bad_cart)
            self.assertEqual(tuple(q3.model.layers[0].mlp.gate_proj.weight.shape), (64, 16))
            self.assertTrue(torch.equal(q3.model.layers[0].mlp.gate_proj.weight, orig_gate))
            self.assertTrue(torch.equal(q3.model.layers[0].mlp.down_proj.weight, orig_down))
            self.assertEqual(_hook_count(q3), 0)

            with self.assertRaises(ValueError):
                with CartridgeBankMounter(q3, bad_cart) as cm:
                    cm.mount("OrientTrunk")
            self.assertEqual(tuple(q3.model.layers[0].mlp.gate_proj.weight.shape), (64, 16))
            self.assertEqual(_hook_count(q3), 0)

        # Matching base_intermediate_size == 64 mounts cleanly and restores exact base_m=64 on exit:
        good_cart = {
            "base_intermediate_size": 64,
            "widened_slots": 4,
            "banks": {
                "OrientTrunk": {
                    "0": [
                        {
                            "slot_lo": 64,
                            "slot_hi": 66,
                            "w_gate": [[2.0] * 16, [2.0] * 16],
                            "w_up": [[1.0] * 16, [1.0] * 16],
                            "w_down": [[0.25, 0.25] for _ in range(16)],
                        }
                    ]
                }
            },
        }
        with CartridgeBankMounter(q3) as clean_mounter:
            clean_mounter.mount_cartridge(good_cart)
            self.assertGreaterEqual(int(q3.model.layers[0].mlp.gate_proj.weight.shape[0]), 66)
        self.assertEqual(tuple(q3.model.layers[0].mlp.gate_proj.weight.shape), (64, 16))
        self.assertTrue(torch.equal(q3.model.layers[0].mlp.gate_proj.weight, orig_gate))

    def test_v2_guard_vs_sql_unwrap(self) -> None:
        from mech_interp.fisher_compiler import (
            _unwrap_sql_circuit_plan,
            compile_fisher_cartridge_from_captures,
        )

        v1_plan = _sql_v1_plan(aux_layer=None, with_coaxial_wire=False)
        self.assertEqual(_unwrap_sql_circuit_plan(v1_plan)["ribbon_bridge"], v1_plan["ribbon_bridge"])

        # Category v2 plans (without legacy_sql_plan / ribbon_bridge) must raise actionable ValueError (never KeyError):
        for dom_tag in ("category_discourse", "category_reduction"):
            cat_v2 = {
                "schema_version": "portia-circuit-plan-v2",
                "placement": {
                    "placement_kind": "static_hf_safetensors",
                    "static_mode": {"static_mode": "widened_mlp", "widened_slots": 8},
                },
                "domain_spec": {
                    "domain": dom_tag,
                    "stratum_filter": None,
                    "require_exact_bf16_zero": True,
                },
            }
            with self.assertRaisesRegex(
                ValueError,
                r"portia-circuit-plan-v2.*portia-cli compile.*SQL v1",
            ):
                _unwrap_sql_circuit_plan(cat_v2)

        # SQL v2 wrapper must unwrap legacy_sql_plan cleanly and compile identically to SQL v1:
        sql_v2 = {
            "schema_version": "portia-circuit-plan-v2",
            "placement": {"placement_kind": "dynamic_runtime_span"},
            "domain_spec": {
                "domain": "sql",
                "legacy_sql_plan": v1_plan,
            },
        }
        unwrapped = _unwrap_sql_circuit_plan(sql_v2)
        self.assertEqual(unwrapped["ribbon_bridge"], v1_plan["ribbon_bridge"])
        self.assertEqual(unwrapped["orient_router"], v1_plan["orient_router"])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cap_cat, _ = _coaxial_bundle(
                td_p,
                "cat_v2",
                plan_override={
                    "schema_version": "portia-circuit-plan-v2",
                    "placement": {"placement_kind": "dynamic_runtime_span"},
                    "domain_spec": {
                        "domain": "category_discourse",
                        "stratum_filter": None,
                        "require_exact_bf16_zero": True,
                    },
                },
            )
            with self.assertRaisesRegex(
                ValueError,
                r"portia-circuit-plan-v2.*portia-cli compile.*SQL v1",
            ):
                compile_fisher_cartridge_from_captures(cap_cat, router_only=True, include_mode_plan=False)

            cap_v1, _ = _coaxial_bundle(td_p, "sql_v1", plan_override=v1_plan)
            cap_v2_sql, _ = _coaxial_bundle(td_p, "sql_v2", plan_override=sql_v2)
            res_v1 = compile_fisher_cartridge_from_captures(cap_v1, router_only=True, include_mode_plan=False)
            res_v2 = compile_fisher_cartridge_from_captures(cap_v2_sql, router_only=True, include_mode_plan=False)
            wg_v1 = torch.tensor(res_v1["manifest"]["banks"]["OrientTrunk"]["1"][0]["w_gate"])
            wg_v2 = torch.tensor(res_v2["manifest"]["banks"]["OrientTrunk"]["1"][0]["w_gate"])
            self.assertTrue(torch.allclose(wg_v1, wg_v2, atol=1e-6))

    def test_g_sib_pair_retained(self) -> None:
        import mech_interp.fisher_compiler as fc

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cap_no_sib, _ = _coaxial_bundle(td_p, "coax_no_sib", include_sibling_pairs=False)
            cap_with_sib, tensors_sib = _coaxial_bundle(td_p, "coax_with_sib", include_sibling_pairs=True)

            expected_g_sib, n_sib = fc.fit_sibling_pair_g_pair_whitener(tensors_sib, 1, 16)
            self.assertIsNotNone(expected_g_sib)
            assert expected_g_sib is not None
            self.assertEqual(n_sib, 2)
            self.assertGreater(float(torch.linalg.norm(expected_g_sib).item()), 1e-2)

            orig_solver = fc.solve_fisher_reverse_bias_slot_pair
            captured_no_sib: list[torch.Tensor] = []
            captured_with_sib: list[torch.Tensor] = []

            def _record_no_sib(*args: Any, **kwargs: Any) -> Any:
                if abs(float(kwargs.get("pair_weight", 0.0)) - 1800.0) < 1e-6 and kwargs.get("G_pair") is not None:
                    captured_no_sib.append(kwargs["G_pair"].detach().clone())
                return orig_solver(*args, **kwargs)

            def _record_with_sib(*args: Any, **kwargs: Any) -> Any:
                if abs(float(kwargs.get("pair_weight", 0.0)) - 1800.0) < 1e-6 and kwargs.get("G_pair") is not None:
                    captured_with_sib.append(kwargs["G_pair"].detach().clone())
                return orig_solver(*args, **kwargs)

            with patch.object(fc, "solve_fisher_reverse_bias_slot_pair", side_effect=_record_no_sib):
                res_no_sib = fc.compile_fisher_cartridge_from_captures(
                    cap_no_sib,
                    enable_coaxial_l15_bridge=True,
                    include_mode_plan=False,
                    pair_weight=1800.0,
                )
            with patch.object(fc, "solve_fisher_reverse_bias_slot_pair", side_effect=_record_with_sib):
                res_with_sib = fc.compile_fisher_cartridge_from_captures(
                    cap_with_sib,
                    enable_coaxial_l15_bridge=True,
                    include_mode_plan=False,
                    pair_weight=1800.0,
                )

            # Confirm coaxial aux_layer=0 bridge actually fired (`X_all_eff is not X_all` branch):
            self.assertTrue(len(res_with_sib["manifest"]["banks"]["OrientTrunk"].get("0", [])) >= 1)
            self.assertTrue(len(captured_no_sib) >= 1 and len(captured_with_sib) >= 1)

            delta_g = captured_with_sib[0].float() - captured_no_sib[0].float()
            self.assertTrue(
                torch.allclose(delta_g, expected_g_sib.float(), atol=1e-5),
                f"Expected G_pair_eff delta == g_sib_pair, max_diff={(delta_g - expected_g_sib).abs().max().item()}",
            )

            wg_no = torch.tensor(res_no_sib["manifest"]["banks"]["OrientTrunk"]["1"][-1]["w_gate"])
            wg_si = torch.tensor(res_with_sib["manifest"]["banks"]["OrientTrunk"]["1"][-1]["w_gate"])
            self.assertGreater(float(torch.linalg.norm(wg_si - wg_no).item()), 1e-3)

    def test_qwen3_failures_xray(self) -> None:
        import mech_interp.branch_tree_xray as btx
        from mech_interp.branch_tree_xray import (
            has_gated_deltanet_layers,
            load_xray_eval_source,
            resolve_target_token_id,
            run_branch_xray_cli,
        )

        q3 = _tiny_qwen3(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4)
        q35 = _tiny_qwen35()
        tok = _TinyDynamicTokenizer(vocab_size=128)

        self.assertFalse(has_gated_deltanet_layers(q3))
        self.assertTrue(has_gated_deltanet_layers(q35))

        # With MODE_TOKEN_IDS_QWEN35 completely emptied, resolve_target_token_id must resolve dynamically:
        with patch.dict(btx.__dict__, {"MODE_TOKEN_IDS_QWEN35": {}}):
            tid_abstain = _invoke_resolve_target_token_id(resolve_target_token_id, tok, "Abstain", 128, q3)
            tid_result = _invoke_resolve_target_token_id(resolve_target_token_id, tok, "Result", 128, q3)
            tid_refuse = _invoke_resolve_target_token_id(resolve_target_token_id, tok, "Refuse", 128, q3)
            tid_fulfill = _invoke_resolve_target_token_id(resolve_target_token_id, tok, "Fulfill", 128, q3)
            for tid in (tid_abstain, tid_result, tid_refuse, tid_fulfill):
                self.assertTrue(0 <= tid < 128, f"Out-of-vocab target token id {tid}")
            self.assertNotEqual(tid_abstain, tid_result)
            self.assertNotEqual(tid_refuse, tid_fulfill)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            epoch_failures, current_failures = _epoch_failures(td_p / "cat_stream_run", base_m=64, d_model=32)

            src_epoch = load_xray_eval_source(epoch_failures)
            src_curr = load_xray_eval_source(current_failures)
            rep_epoch = src_epoch[0] if isinstance(src_epoch, tuple) else src_epoch
            rep_curr = src_curr[0] if isinstance(src_curr, tuple) else src_curr
            self.assertIsInstance(rep_epoch, dict)
            self.assertIsInstance(rep_curr, dict)
            self.assertEqual(len(rep_epoch.get("episodes", [])), len(rep_curr.get("episodes", [])))
            self.assertGreaterEqual(len(rep_curr.get("episodes", [])), 1)

            def _fake_qwen3_loader(model_id: str, device: str | None = None, **_kw: Any) -> tuple[Any, Any, str]:
                _ = device
                return q3, tok, model_id

            out_dir = td_p / "xrays_pure_gqa"
            cli_args = SimpleNamespace(
                eval_json=str(current_failures),
                out_dir=str(out_dir),
                lenses="overview,deltanet_erasure",
                db="",
                where="",
                spot_check_only=False,
                episode=None,
                fail_node=None,
                pass_node=None,
                top_k=2,
                model="Qwen/Qwen3-0.6B",
                cartridge=None,
                turn_idx=None,
                pos_mode="",
                neg_mode="",
            )

            with (
                patch.object(btx, "load_qwen_for_mech_interp", side_effect=_fake_qwen3_loader),
                patch.dict(btx.__dict__, {"MODE_TOKEN_IDS_QWEN35": {}}),
                _capture_matplotlib_texts() as plot_texts,
            ):
                summary = run_branch_xray_cli(cli_args)

            self.assertGreaterEqual(len(summary.get("pairs", [])), 1)
            pair0 = summary["pairs"][0]
            self.assertIn("overview", pair0.get("figures", {}))
            self.assertTrue(Path(pair0["figures"]["overview"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            combined_text = json.dumps(summary) + "\n" + "\n".join(plot_texts)
            self.assertIn(
                "Pure Full-GQA Architecture (0 Gated-DeltaNet layers)",
                combined_text,
            )


if __name__ == "__main__":
    unittest.main()
