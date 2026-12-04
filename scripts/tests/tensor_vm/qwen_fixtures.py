"""Compact Tensor VM bundle and synthetic Qwen model used by the parity suites."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from qwen_worker.engine import LiveQwen35Engine
from tests.tensor_vm.qwen_vocabulary import _qwen_1digit_vocab_pieces


class _ProjectedVmTokenizer:
    """The first 64 codec rows have VM tables, 12 more are ordinary model tokens."""

    def __init__(self, full_pieces: list[tuple[str, bool]], vm_ids: list[int]) -> None:
        selected = set(vm_ids)
        assert len(vm_ids) == len(selected) == 64
        extra = [piece for old_id, piece in enumerate(full_pieces) if old_id not in selected][:12]
        self.pieces = [full_pieces[i] for i in vm_ids] + extra
        self.piece_to_id = {p: i for i, (p, _) in enumerate(self.pieces)}
        assert len(self.piece_to_id) == 76
        self.eos_token_id = self.piece_to_id["<|im_end|>"]
        self._max_len = max(len(p) for p, _ in self.pieces)

    def __len__(self) -> int:
        return len(self.pieces)

    def tid(self, piece: str) -> int:
        return self.piece_to_id[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched: tuple[int, int] | None = None
            hi = min(n, i + self._max_len)
            for end in range(hi, i, -1):
                sub = text[i:end]
                if sub in self.piece_to_id:
                    matched = (end - i, self.piece_to_id[sub])
                    break
            if matched is None:
                raise ValueError(f"Unencodable character {text[i]!r} in projected tokenizer")
            out.append(matched[1])
            i += matched[0]
        return out

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        _ = clean_up_tokenization_spaces
        parts: list[str] = []
        for raw_i in ids:
            idx = int(raw_i)
            if 0 <= idx < len(self.pieces):
                p, is_sp = self.pieces[idx]
                if skip_special_tokens and is_sp:
                    continue
                parts.append(p)
            else:
                raise ValueError(f"token {idx} outside the {len(self)}-row codec")
        return "".join(parts)


def _build_compact_v64_bundle(
    src_qwen_1digit_dir: Path,
    out_dir: Path,
    *,
    config_overrides: dict[str, Any] | None = None,
    constraints_overrides: dict[str, Any] | None = None,
) -> _ProjectedVmTokenizer:
    """Project `146`-token `arith_exact__qwen_1digit` bundle down to an exact `V_vm = 64` bundle."""
    full_pieces = _qwen_1digit_vocab_pieces()
    assert len(full_pieces) == 146
    full_id_by_piece = {p: idx for idx, (p, _) in enumerate(full_pieces)}

    st_tensors = load_file(str(src_qwen_1digit_dir / "tables.safetensors"), device="cpu")
    emit_keys = (
        "emit_head_nospace",
        "emit_head_space",
        "emit_full3",
        "emit_frac_tail",
        "emit_symbols",
    )
    required_old_ids: list[int] = []
    seen_old: set[int] = set()
    for ek in emit_keys:
        mat = st_tensors[ek]
        for row_idx in range(int(mat.shape[0])):
            cnt = int(mat[row_idx, 0].item())
            for k in range(cnt):
                otid = int(mat[row_idx, 1 + k].item())
                if otid not in seen_old:
                    seen_old.add(otid)
                    required_old_ids.append(otid)

    extra_wanted_pieces = [
        "\n", ",", "+", "*", "/", "=", "(", "[", "{", ":", ";", "\"", "?", "!",
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        " +", " *", " /", " =",
        " Step", " Item", " Total", " quantum", " straw", "berry",
        "Q", "A",
    ]
    for p in extra_wanted_pieces:
        otid = full_id_by_piece[p]
        if otid not in seen_old:
            seen_old.add(otid)
            required_old_ids.append(otid)

    for cand_id in range(len(full_pieces)):
        if len(required_old_ids) >= 64:
            break
        if cand_id not in seen_old:
            seen_old.add(cand_id)
            required_old_ids.append(cand_id)

    assert len(required_old_ids) == 64
    keep_old_ids = sorted(required_old_ids)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_old_ids)}
    keep_idx_t = torch.tensor(keep_old_ids, dtype=torch.long)

    new_st: dict[str, torch.Tensor] = {}
    for k, ten in st_tensors.items():
        if k in ("lexer_table", "tok_constraint_bits", "tok_ifeval_cls"):
            new_st[k] = ten.index_select(0, keep_idx_t).to(dtype=torch.int32).contiguous()
        elif k == "token_letter_counts":
            new_st[k] = ten.index_select(1, keep_idx_t).to(dtype=torch.uint8).contiguous()
        elif k in emit_keys:
            remapped = ten.clone().to(dtype=torch.int32)
            for r in range(int(remapped.shape[0])):
                cnt = int(remapped[r, 0].item())
                for c in range(cnt):
                    old_t = int(remapped[r, 1 + c].item())
                    remapped[r, 1 + c] = old_to_new[old_t]
            new_st[k] = remapped.contiguous()
        elif k == "ifeval_emit_prefixes":
            remapped = torch.zeros_like(ten, dtype=torch.int32)
            for r in range(int(ten.shape[0])):
                cnt = int(ten[r, 0].item())
                old_row = [int(ten[r, 1 + c].item()) for c in range(cnt)]
                if cnt > 0 and all(ot in old_to_new for ot in old_row):
                    remapped[r, 0] = cnt
                    for c, ot in enumerate(old_row):
                        remapped[r, 1 + c] = old_to_new[ot]
            new_st[k] = remapped.contiguous()
        elif ten.dtype == torch.int16:
            new_st[k] = ten.to(dtype=torch.int16).contiguous()
        else:
            new_st[k] = ten.to(dtype=torch.int32).contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    st_out_path = out_dir / "tables.safetensors"
    save_file(new_st, str(st_out_path))
    st_sha = hashlib.sha256(st_out_path.read_bytes()).hexdigest()

    manifest = copy.deepcopy(
        json.loads((src_qwen_1digit_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    manifest["vocab_size"] = 64
    manifest["tables_safetensors_sha256"] = st_sha
    manifest["total_safetensors_bytes"] = st_out_path.stat().st_size
    manifest["config"]["constraints"] = {
        "ban_commas": False,
        "ban_forbidden_chars": False,
        "require_closed_quotes_on_stop": False,
        "require_postscript_before_stop": False,
        "min_words_before_stop": None,
        "max_words": None,
        "min_sentences_before_stop": None,
        "min_keyword_counts_before_stop": [],
    }
    if config_overrides:
        manifest["config"].update(config_overrides)
    if constraints_overrides:
        manifest["config"]["constraints"].update(constraints_overrides)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return _ProjectedVmTokenizer(full_pieces, keep_old_ids)


def _build_synthetic_qwen3_engine(
    tokenizer: _ProjectedVmTokenizer,
    *,
    vocab_logits: int = 80,
    d_model: int = 64,
    base_m: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> LiveQwen35Engine:
    cfg = Qwen3Config(
        vocab_size=vocab_logits,
        hidden_size=d_model,
        intermediate_size=base_m,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype).eval()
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

    family = "Qwen/Qwen3-0.6B-Base"
    eng = object.__new__(LiveQwen35Engine)
    eng.torch = torch
    eng.model_family = family
    eng.requested_model = family
    eng.resolved_model = family
    eng.checkpoint_revision = None
    eng.tokenizer = tokenizer
    eng.model = model
    eng.d_model = d_model
    eng.device = torch.device("cpu")
    eng.load_dtype = dtype
    layers = model.model.layers
    eng.base_intermediate_size = int(layers[0].mlp.gate_proj.weight.shape[0])
    eng.reserved_slots = 128
    eng.extended_intermediate_size = eng.base_intermediate_size
    eng.cartridges = {"Base": {}}
    eng.permanent_static_layers = {}
    eng.manifest_mode_grammars = {}
    eng.modified_layers = set()
    eng.active_bank = "Base"
    eng._in_mux_scope = False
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
        "device": "cpu",
        "dtype": str(dtype),
    }
    eng.ensure_measured_hello()
    return eng


def _plant_bigram_transitions(
    model: Qwen3ForCausalLM,
    transitions: list[tuple[int, list[tuple[int, float]]]],
) -> None:
    """Plant exact `prev_tok -> [(cand_tok, score), ...]` logits on zero-attention `Qwen3ForCausalLM`."""
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()
        model.lm_head.weight.zero_()
        for coord_idx, (prev_tid, ranked_targets) in enumerate(transitions):
            model.model.embed_tokens.weight[prev_tid, coord_idx] = 4.0
            for cand_tid, score in ranked_targets:
                model.lm_head.weight[cand_tid, coord_idx] = float(score)
