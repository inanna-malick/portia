"""`~60 MB` `inkling_skeleton.safetensors` extractor and zero-GPU Python loader (`D2`).

Extracts all `24` `mlp.gate.{weight,e_score_correction_bias}`, all `RMSNorm` weights, all `48`
layer `ShortConv` `conv1d.weight`s (+ KV sconv kernels), all `BlockAttnRes` / `MessageAttnRes` /
`final_input` query & norm tensors (+ low-rank loop `message_gate` weights), and `lm_head.weight` /
`embed_tokens.weight` metadata (+ compact special-token ISA slice) while **strictly skipping** the
`25 GB` 3D MoE `experts` tensors and dense attention projections.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any

from safetensors import safe_open
import torch

SKELETON_STREAM_CHUNK_BYTES: int = 256 * 1024
_SAFETENSORS_DTYPE_RANK: dict[str, int] = {
    "BOOL": 0,
    "U8": 1,
    "I8": 2,
    "F8_E5M2": 3,
    "F8_E4M3": 4,
    "I16": 5,
    "U16": 6,
    "F16": 7,
    "BF16": 8,
    "I32": 9,
    "U32": 10,
    "F32": 11,
    "F64": 12,
    "I64": 13,
    "U64": 14,
}
_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int32: "I32",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int64: "I64",
}

PORTIA_INKLING_SKELETON_SCHEMA_V1: str = "portia-inkling-skeleton-v1"
SUPPORTED_INKLING_SKELETON_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {PORTIA_INKLING_SKELETON_SCHEMA_V1}
)


def validate_skeleton_schema_version(
    schema_version: Any,
    *,
    source: Path | str = "<memory>",
) -> str:
    """Validate `schema_version` on an `inkling_skeleton.safetensors` header, failing closed on missing or unknown versions."""
    ver = str(schema_version or "").strip()
    if not ver:
        raise ValueError(
            f"Missing 'schema_version' metadata in skeleton safetensors {source}; "
            f"expected {PORTIA_INKLING_SKELETON_SCHEMA_V1!r}"
        )
    if ver not in SUPPORTED_INKLING_SKELETON_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported skeleton schema_version {ver!r} in {source}; "
            f"supported={sorted(SUPPORTED_INKLING_SKELETON_SCHEMA_VERSIONS)}"
        )
    return ver

_LAYER_KEY_RE = re.compile(r"^(?:model\.(?:language_model\.|llm\.)?)?layers\.(\d+)\.(.+)$")
_ATTN_RES_ATTN_Q_RE = re.compile(r"^attn_res\.attn_queries\.(\d+)$")
_ATTN_RES_MLP_Q_RE = re.compile(r"^attn_res\.mlp_queries\.(\d+)$")

_CONTROLLER_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("controllers.attn.", "q_message_gate."),
    ("controllers.k.", "k_message_gate."),
    ("controllers.v.", "v_message_gate."),
    ("controllers.mlp.", "mlp_message_gate."),
    ("q_message_gate.", "q_message_gate."),
    ("k_message_gate.", "k_message_gate."),
    ("v_message_gate.", "v_message_gate."),
    ("mlp_message_gate.", "mlp_message_gate."),
)
_CONTROLLER_TAIL_MAP: dict[str, str] = {
    "down_weight": "down_proj.weight",
    "gain_weight": "message_gate_proj.weight",
    "forget_weight": "forget_gate_proj.weight",
}

_LAYER_DIRECT_REST_MAP: dict[str, str] = {
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp.gate.e_score_correction_bias": "mlp.gate.e_score_correction_bias",
    "mlp.gate.bias": "mlp.gate.e_score_correction_bias",
    "input_layernorm.weight": "input_layernorm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "q_input_layernorm.weight": "q_input_layernorm.weight",
    "q_input_norm.weight": "q_input_layernorm.weight",
    "k_input_layernorm.weight": "k_input_layernorm.weight",
    "k_input_norm.weight": "k_input_layernorm.weight",
    "v_input_layernorm.weight": "v_input_layernorm.weight",
    "v_input_norm.weight": "v_input_layernorm.weight",
    "self_attn.q_proj.norm.scale": "self_attn.q_proj.norm.scale",
    "attn.q_l2_clip.scale": "self_attn.q_proj.norm.scale",
    "self_attn.q_l2_clip.scale": "self_attn.q_proj.norm.scale",
    "self_attn.relative_position_bias.norm.scale": "self_attn.relative_position_bias.norm.scale",
    "attn.rel_l2_clip.scale": "self_attn.relative_position_bias.norm.scale",
    "self_attn.rel_l2_clip.scale": "self_attn.relative_position_bias.norm.scale",
    "self_attn.sink_proj.weight": "self_attn.sink_proj.weight",
    "attn.attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "self_attn.attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "post_attention_convolution.conv1d.weight": "post_attention_convolution.conv1d.weight",
    "post_attention_convolution.weight": "post_attention_convolution.conv1d.weight",
    "attn_sconv.weight": "post_attention_convolution.conv1d.weight",
    "attn_sconv.conv1d.weight": "post_attention_convolution.conv1d.weight",
    "post_mlp_convolution.conv1d.weight": "post_mlp_convolution.conv1d.weight",
    "post_mlp_convolution.weight": "post_mlp_convolution.conv1d.weight",
    "mlp_sconv.weight": "post_mlp_convolution.conv1d.weight",
    "mlp_sconv.conv1d.weight": "post_mlp_convolution.conv1d.weight",
    "self_attn.k_proj.sconv.conv1d.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "attn.k_sconv.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "attn.k_sconv.conv1d.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "self_attn.k_sconv.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "self_attn.k_sconv.conv1d.weight": "self_attn.k_proj.sconv.conv1d.weight",
    "self_attn.v_proj.sconv.conv1d.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "attn.v_sconv.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "attn.v_sconv.conv1d.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "self_attn.v_sconv.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "self_attn.v_sconv.conv1d.weight": "self_attn.v_proj.sconv.conv1d.weight",
    "self_attn.k_proj.sconv.static_weight": "self_attn.k_proj.sconv.static_weight",
    "attn.k_sconv.static_w": "self_attn.k_proj.sconv.static_weight",
    "attn.k_sconv.static_weight": "self_attn.k_proj.sconv.static_weight",
    "self_attn.k_sconv.static_w": "self_attn.k_proj.sconv.static_weight",
    "self_attn.k_sconv.static_weight": "self_attn.k_proj.sconv.static_weight",
    "self_attn.v_proj.sconv.static_weight": "self_attn.v_proj.sconv.static_weight",
    "attn.v_sconv.static_w": "self_attn.v_proj.sconv.static_weight",
    "attn.v_sconv.static_weight": "self_attn.v_proj.sconv.static_weight",
    "self_attn.v_sconv.static_w": "self_attn.v_proj.sconv.static_weight",
    "self_attn.v_sconv.static_weight": "self_attn.v_proj.sconv.static_weight",
    "attention_input.query": "attention_input.query",
    "mlp_input.query": "mlp_input.query",
}


def _strip_model_prefix(raw_key: str) -> str:
    for pfx in ("model.language_model.", "model.llm.", "model."):
        if raw_key.startswith(pfx):
            return raw_key[len(pfx) :]
    return raw_key


def _classify_cross_pass_query_key(raw_key: str) -> str | None:
    stripped = _strip_model_prefix(raw_key)
    if stripped == "middle_cycle_cross_pass_queries":
        return "queries"
    if stripped == "middle_cycle_cross_pass_kv_queries":
        return "kv_queries"
    return None


def _detect_layout_and_vocab_keys(all_keys: set[str]) -> tuple[str, str, str]:
    if any(k.startswith("model.language_model.layers.") for k in all_keys) or (
        "model.language_model.embed_tokens.weight" in all_keys
    ):
        layout, e_key, u_key = (
            "hf_conditional_gen",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
        )
    elif any(k.startswith("model.llm.layers.") for k in all_keys) or ("model.llm.embed.weight" in all_keys):
        layout, e_key, u_key = ("tml_raw", "model.llm.embed.weight", "model.llm.unembed.weight")
    elif any(k.startswith("model.layers.") for k in all_keys) or ("model.embed_tokens.weight" in all_keys):
        layout, e_key, u_key = ("hf_causal_lm", "model.embed_tokens.weight", "lm_head.weight")
    else:
        layout, e_key, u_key = ("bare_layers", "embed_tokens.weight", "lm_head.weight")

    if e_key not in all_keys:
        for cand in (
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
            "embed.weight",
        ):
            if cand in all_keys:
                e_key = cand
                break
    if u_key not in all_keys:
        for cand in ("lm_head.weight", "model.llm.unembed.weight", "unembed.weight"):
            if cand in all_keys:
                u_key = cand
                break
    return layout, e_key, u_key


def canonicalize_skeleton_tensor_key(raw_key: str) -> str | None:
    """Return canonical `model.*` skeleton tensor key if `raw_key` belongs in `inkling_skeleton.safetensors`,
    or `None` if `raw_key` must be skipped (e.g. `25 GB` MoE `experts` or dense `q/k/v/o_proj.linear`)."""
    if (
        ".mlp.experts." in raw_key
        or raw_key.endswith(".mlp.experts")
        or raw_key.startswith(("model.visual.", "model.vision_tower.", "vision_tower."))
    ):
        return None

    stripped = _strip_model_prefix(raw_key)

    if stripped in ("norm.weight", "final_norm.weight"):
        return "model.norm.weight"
    if stripped in ("embed_tokens.embed_norm.weight", "embed.embed_norm.weight", "embed_norm.weight"):
        return "model.embed_tokens.embed_norm.weight"
    if stripped in ("final_input.query", "attn_res.output_query"):
        return "model.final_input.query"
    if stripped.startswith("final_input.norm."):
        return f"model.{stripped}"
    if stripped.startswith("attn_res.output_norm."):
        tail = stripped[len("attn_res.output_norm.") :]
        return f"model.final_input.norm.{tail}"
    if stripped == "message_input.query" or stripped.startswith("message_input.norm."):
        return f"model.{stripped}"

    m_aq = _ATTN_RES_ATTN_Q_RE.match(stripped)
    if m_aq is not None:
        return f"model.layers.{int(m_aq.group(1)) + 1}.attention_input.query"
    m_mq = _ATTN_RES_MLP_Q_RE.match(stripped)
    if m_mq is not None:
        return f"model.layers.{int(m_mq.group(1))}.mlp_input.query"

    m = _LAYER_KEY_RE.match(raw_key)
    if m is None:
        return None
    layer_idx = int(m.group(1))
    rest = m.group(2)

    if layer_idx == 23 and rest in (
        "self_attn.o_proj.gate_proj.weight",
        "attn.gate_attn.weight",
        "self_attn.gate_attn.weight",
    ):
        return "model.layers.23.self_attn.o_proj.gate_proj.weight"

    direct = _LAYER_DIRECT_REST_MAP.get(rest)
    if direct is not None:
        return f"model.layers.{layer_idx}.{direct}"

    if rest.startswith(("attention_input.norm.", "mlp_input.norm.")):
        return f"model.layers.{layer_idx}.{rest}"

    for src_pfx, dst_pfx in _CONTROLLER_PREFIX_MAP:
        if rest.startswith(src_pfx):
            tail = rest[len(src_pfx) :]
            mapped_tail = _CONTROLLER_TAIL_MAP.get(tail, tail)
            return f"model.layers.{layer_idx}.{dst_pfx}{mapped_tail}"

    return None


def _parse_inkling_config_dict(ckpt_dir: Path) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    raw: dict[str, Any] = {}
    if cfg_path.is_file():
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            tc = loaded.get("text_config")
            raw = tc if isinstance(tc, dict) else loaded

    def _int(keys: tuple[str, ...], default: int) -> int:
        for k in keys:
            if k in raw and isinstance(raw[k], int):
                return int(raw[k])
        return default

    return {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "hidden_size": _int(("hidden_size",), 2304),
        "moe_intermediate_size": _int(("moe_intermediate_size", "intermediate_size"), 1152),
        "num_hidden_layers": _int(("num_hidden_layers",), 24),
        "n_routed_experts": _int(("n_routed_experts", "num_local_experts"), 128),
        "top_k_experts": _int(("num_experts_per_tok", "top_k"), 8),
        "conv_kernel_size": _int(("conv_kernel_size", "sconv_kernel_size"), 4),
        "unpadded_vocab_size": _int(("unpadded_vocab_size",), 200_058),
    }


def _discover_checkpoint_shards(ckpt_dir: Path) -> tuple[dict[str, str], list[str]]:
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = {str(k): str(v) for k, v in (idx_obj.get("weight_map") or {}).items()}
        shards = sorted(set(wmap.values()))
        return wmap, shards
    single = ckpt_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {ckpt_dir}")
    return {}, ["model.safetensors"]


def _dtype_byte_width(dtype_str: str) -> int:
    return {
        "F64": 8,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "BF16": 2,
        "F16": 2,
        "I16": 2,
        "U16": 2,
        "F8_E4M3": 1,
        "U8": 1,
        "I8": 1,
        "BOOL": 1,
    }.get(dtype_str, 2)


@dataclass(slots=True)
class SkeletonExtractionReceipt:
    """Receipt returned by `extract_inkling_skeleton`."""

    output_path: str
    tensors_extracted: int
    tensors_skipped: int
    expert_tensors_skipped: int
    skeleton_bytes: int
    skipped_bytes: int
    hidden_size: int
    num_layers: int
    num_router_layers: int
    num_shortconv_kernels: int
    vocab_metadata: dict[str, Any]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SkeletonExtractionReceipt:
        return cls(
            output_path=str(raw["output_path"]),
            tensors_extracted=int(raw["tensors_extracted"]),
            tensors_skipped=int(raw["tensors_skipped"]),
            expert_tensors_skipped=int(raw["expert_tensors_skipped"]),
            skeleton_bytes=int(raw["skeleton_bytes"]),
            skipped_bytes=int(raw["skipped_bytes"]),
            hidden_size=int(raw["hidden_size"]),
            num_layers=int(raw["num_layers"]),
            num_router_layers=int(raw["num_router_layers"]),
            num_shortconv_kernels=int(raw["num_shortconv_kernels"]),
            vocab_metadata=dict(raw.get("vocab_metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "tensors_extracted": self.tensors_extracted,
            "tensors_skipped": self.tensors_skipped,
            "expert_tensors_skipped": self.expert_tensors_skipped,
            "skeleton_bytes": self.skeleton_bytes,
            "skipped_bytes": self.skipped_bytes,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_router_layers": self.num_router_layers,
            "num_shortconv_kernels": self.num_shortconv_kernels,
            "vocab_metadata": self.vocab_metadata,
        }


def _decode_vocab_rows_to_bf16(
    shard_path: Path,
    tensor_key: str,
    lo: int,
    hi: int,
    scale_shard_path: Path | None = None,
) -> torch.Tensor:
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        raw_rows = sf.get_slice(tensor_key)[lo:hi]
    if scale_shard_path is not None:
        from .patch_eval import dequantize_mxfp8_1x32_torch

        scale_key = f"{tensor_key}_scale"
        with safe_open(str(scale_shard_path), framework="pt", device="cpu") as sf_sc:
            sc_rows = sf_sc.get_slice(scale_key)[lo:hi]
        f32_rows = dequantize_mxfp8_1x32_torch(raw_rows, sc_rows)
    elif raw_rows.dtype == torch.float8_e4m3fn:
        from .patch_eval import _F8_E4M3FN_LUT

        f32_rows = _F8_E4M3FN_LUT[raw_rows.view(torch.uint8).long()]
    else:
        f32_rows = raw_rows.float()
    if not torch.isfinite(f32_rows).all():
        raise ValueError(f"Non-finite value in {tensor_key}[{lo}:{hi}] while extracting skeleton")
    return f32_rows.to(torch.bfloat16).contiguous()


def _merge_tml_raw_message_queries(q_tensor: torch.Tensor, kv_tensor: torch.Tensor) -> torch.Tensor:
    """Merge `(2 * num_loop_layers, D)` `middle_cycle_cross_pass_{queries,kv_queries}` into `(num_loop_layers, 4, D)`."""
    if q_tensor.ndim != 2 or tuple(q_tensor.shape) != tuple(kv_tensor.shape):
        raise ValueError(
            f"middle_cycle_cross_pass query shape mismatch: {tuple(q_tensor.shape)} vs {tuple(kv_tensor.shape)}"
        )
    two_l = int(q_tensor.shape[0])
    if two_l < 2 or two_l % 2 != 0:
        raise ValueError(f"Invalid middle_cycle_cross_pass_queries leading dim {two_l}")
    out_dtype = q_tensor.dtype if q_tensor.dtype == kv_tensor.dtype else torch.float32
    q_unf = q_tensor.to(out_dtype).unflatten(0, (-1, 2))
    kv_unf = kv_tensor.to(out_dtype).unflatten(0, (-1, 2))
    return torch.cat([q_unf[:, :1], kv_unf, q_unf[:, 1:]], dim=1).contiguous()


_MAX_SKELETON_LEXICAL_ROWS: int = 96
_INKLING_UNPADDED_VOCAB_SIZE: int = 200_058
_LEXICAL_SEEDS: tuple[str, ...] = (
    "read",
    "rg",
    "edit",
    "bash",
    "python",
    "fold",
    "commit",
    "rewind",
    "fork",
    "subagent",
    "parent",
    "escalate",
    "respond",
    "user",
    "model",
    "tool",
    "system",
    "{",
    '{"',
    "```",
    "---\n",
    "+++",
    "import",
    "def",
    "fn",
    "test",
    "pytest",
    "cargo",
    "git",
    "diff",
)


def _select_canonical_lexical_token_ids(ckpt_dir: Path, v_rows: int, special_lo: int) -> list[int]:
    lex_upper = min(special_lo if special_lo > 0 else v_rows, v_rows, _INKLING_UNPADDED_VOCAB_SIZE)
    if lex_upper <= 0:
        return []
    selected: set[int] = set()
    tok_path = ckpt_dir / "tokenizer.json"
    if tok_path.is_file():
        try:
            tok_obj = json.loads(tok_path.read_text(encoding="utf-8"))
            vocab_obj = (tok_obj.get("model") or {}).get("vocab") or {}
            if isinstance(vocab_obj, Mapping):
                for word in _LEXICAL_SEEDS:
                    for cand in (word, f"Ġ{word}", f" {word}", f"_{word}"):
                        tid = vocab_obj.get(cand)
                        if (
                            isinstance(tid, int)
                            and 0 <= tid < lex_upper
                            and len(selected) < _MAX_SKELETON_LEXICAL_ROWS
                        ):
                            selected.add(int(tid))
        except Exception:
            pass
    for tid in range(lex_upper):
        if len(selected) >= _MAX_SKELETON_LEXICAL_ROWS:
            break
        selected.add(tid)
    return sorted(selected)


def _decode_sparse_vocab_rows_to_bf16(
    shard_path: Path,
    tensor_key: str,
    row_ids: list[int],
    scale_shard_path: Path | None = None,
) -> torch.Tensor:
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(tensor_key)
        raw_rows = torch.stack([sl[int(r)] for r in row_ids], dim=0)
    if scale_shard_path is not None:
        from .patch_eval import dequantize_mxfp8_1x32_torch

        scale_key = f"{tensor_key}_scale"
        with safe_open(str(scale_shard_path), framework="pt", device="cpu") as sf_sc:
            sl_sc = sf_sc.get_slice(scale_key)
            sc_rows = torch.stack([sl_sc[int(r)] for r in row_ids], dim=0)
        f32_rows = dequantize_mxfp8_1x32_torch(raw_rows, sc_rows)
    elif raw_rows.dtype == torch.float8_e4m3fn:
        from .patch_eval import _F8_E4M3FN_LUT

        f32_rows = _F8_E4M3FN_LUT[raw_rows.view(torch.uint8).long()]
    else:
        f32_rows = raw_rows.float()
    if not torch.isfinite(f32_rows).all():
        raise ValueError(f"Non-finite value in sparse {tensor_key} rows while extracting skeleton")
    return f32_rows.to(torch.bfloat16).contiguous()


def _read_safetensors_shard_header(shard_path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Read ONLY the 8-byte length prefix + JSON header of a `.safetensors` shard (`< 128 KB` RAM)."""
    with shard_path.open("rb") as f:
        len_raw = f.read(8)
        if len(len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {shard_path}")
        (hdr_len,) = struct.unpack("<Q", len_raw)
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {shard_path}")
    parsed = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Invalid safetensors header object in {shard_path}")
    tensors: dict[str, dict[str, Any]] = {}
    for k, v in parsed.items():
        if k == "__metadata__":
            continue
        if isinstance(v, Mapping):
            tensors[str(k)] = dict(v)
    return 8 + int(hdr_len), tensors


def _tensor_to_raw_le_bytes(t: torch.Tensor) -> tuple[str, list[int], bytes]:
    c = t.detach().cpu().contiguous()
    dt_str = _TORCH_TO_SAFETENSORS_DTYPE.get(c.dtype)
    if dt_str is None:
        if hasattr(torch, "float8_e4m3fn") and c.dtype == torch.float8_e4m3fn:
            dt_str = "F8_E4M3"
        elif hasattr(torch, "float8_e5m2") and c.dtype == torch.float8_e5m2:
            dt_str = "F8_E5M2"
        else:
            raise ValueError(f"Unsupported torch dtype {c.dtype} for skeleton safetensors")
    raw = bytes(c.view(torch.uint8).reshape(-1).numpy())
    return dt_str, [int(x) for x in c.shape], raw


def _stream_planned_skeleton_safetensors(
    planned: Mapping[str, dict[str, Any]],
    metadata: Mapping[str, str],
    out_path: Path,
) -> None:
    """2-pass `< 4 MiB` header-first `.safetensors` writer (`256 KiB` chunks + `fsync` + atomic `os.replace`)."""
    ordered_items = sorted(
        planned.items(),
        key=lambda kv: (-_SAFETENSORS_DTYPE_RANK.get(str(kv[1]["dtype"]), -1), kv[0]),
    )
    sorted_meta = {str(k): str(v) for k, v in sorted(metadata.items())}
    hdr_obj: dict[str, Any] = {"__metadata__": sorted_meta}

    cursor = 0
    for name, spec in ordered_items:
        byte_len = int(spec["byte_len"])
        shape = [int(d) for d in spec["shape"]]
        dtype_str = str(spec["dtype"])
        numel = 1
        for dim in shape:
            numel *= dim
        expected_bytes = numel * _dtype_byte_width(dtype_str)
        if expected_bytes != byte_len:
            raise ValueError(
                f"Byte length mismatch on {name} ({dtype_str} {shape}): expected {expected_bytes}, got {byte_len}"
            )
        next_cursor = cursor + byte_len
        hdr_obj[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [cursor, next_cursor],
        }
        cursor = next_cursor

    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_f = tempfile.NamedTemporaryFile(
        mode="wb",
        buffering=SKELETON_STREAM_CHUNK_BYTES,
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.tmp.",
        delete=False,
    )
    tmp_name = Path(tmp_f.name)
    cached_shard_path: Path | None = None
    cached_shard_f: Any = None
    try:
        tmp_f.write(struct.pack("<Q", len(hdr_bytes)))
        tmp_f.write(hdr_bytes)

        for name, spec in ordered_items:
            in_mem: bytes | None = spec.get("bytes")
            if in_mem is not None:
                tmp_f.write(in_mem)
                continue

            shard_path: Path = spec["shard_path"]
            abs_off = int(spec["byte_offset"])
            remaining = int(spec["byte_len"])
            if cached_shard_path != shard_path:
                if cached_shard_f is not None:
                    cached_shard_f.close()
                cached_shard_f = shard_path.open("rb")
                cached_shard_path = shard_path

            cached_shard_f.seek(abs_off)
            while remaining > 0:
                to_read = min(remaining, SKELETON_STREAM_CHUNK_BYTES)
                chunk = cached_shard_f.read(to_read)
                if len(chunk) != to_read:
                    raise IOError(
                        f"Unexpected EOF streaming {name} from {shard_path} at offset {abs_off}"
                    )
                tmp_f.write(chunk)
                remaining -= to_read

        tmp_f.flush()
        os.fsync(tmp_f.fileno())
        tmp_f.close()
        os.replace(tmp_name, out_path)
    except BaseException:
        try:
            tmp_f.close()
        except Exception:
            pass
        try:
            if tmp_name.exists():
                tmp_name.unlink()
        except Exception:
            pass
        raise
    finally:
        if cached_shard_f is not None:
            cached_shard_f.close()


def _resolve_portia_cli_binary() -> Path | None:
    """Locate a pre-built `portia-cli` binary via `PORTIA_CLI_BIN`, `CARGO_TARGET_DIR`, `<repo>/target/{release,debug}`, or `PATH`."""
    import shutil
    from worker_common.checkpoint import candidate_cargo_target_dirs

    env_bin = os.environ.get("PORTIA_CLI_BIN", "").strip()
    if env_bin:
        if env_bin.lower() in ("0", "false", "none", "off", "python"):
            return None
        cand = Path(env_bin)
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
        return None

    repo_root = Path(__file__).resolve().parents[2]
    for target_root in candidate_cargo_target_dirs(repo_root):
        for rel in ("release/portia-cli", "debug/portia-cli"):
            cand = target_root / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    which_hit = shutil.which("portia-cli")
    if which_hit is not None:
        return Path(which_hit)
    return None


def extract_inkling_skeleton(
    checkpoint_dir: Path | str,
    output_safetensors_path: Path | str,
    *,
    _force_python: bool = False,
) -> SkeletonExtractionReceipt:
    """Extract `~60 MB` `inkling_skeleton.safetensors` from `checkpoint_dir` without opening `25 GB` MoE shards.

    Delegates to `portia-cli inkling extract-skeleton` when a compiled `portia-cli` binary is available
    (unless `_force_python=True`), falling back to the pure-Python shard slicer when `portia-cli` is absent.
    """
    ckpt_dir = Path(checkpoint_dir)
    out_path = Path(output_safetensors_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not _force_python:
        cli_bin = _resolve_portia_cli_binary()
        if cli_bin is not None:
            _discover_checkpoint_shards(ckpt_dir)
            proc = subprocess.run(
                [
                    str(cli_bin),
                    "inkling",
                    "extract-skeleton",
                    "--checkpoint-dir",
                    str(ckpt_dir),
                    "--out-safetensors",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"portia-cli inkling extract-skeleton failed: {detail}")
            parsed = json.loads(proc.stdout)
            raw_receipt = (
                parsed["receipt"]
                if isinstance(parsed, Mapping) and isinstance(parsed.get("receipt"), Mapping)
                else parsed
            )
            if not isinstance(raw_receipt, Mapping):
                raise RuntimeError(
                    f"Unexpected JSON payload from portia-cli inkling extract-skeleton: {parsed!r}"
                )
            if out_path.is_file():
                with safe_open(str(out_path), framework="pt", device="cpu") as sf_chk:
                    chk_meta = dict(sf_chk.metadata() or {})
                validate_skeleton_schema_version(chk_meta.get("schema_version"), source=out_path)
            return SkeletonExtractionReceipt.from_dict(raw_receipt)

    cfg = _parse_inkling_config_dict(ckpt_dir)
    wmap, shard_files = _discover_checkpoint_shards(ckpt_dir)

    key_to_shard: dict[str, Path] = {}
    key_shapes: dict[str, tuple[int, ...]] = {}
    key_dtypes: dict[str, str] = {}
    skipped_cnt = 0
    expert_skipped_cnt = 0
    skipped_bytes = 0

    if wmap:
        idx_keys = set(wmap.keys())
        layout_name, embed_key, lm_head_key = _detect_layout_and_vocab_keys(idx_keys)
        embed_scale_key = f"{embed_key}_scale"
        lm_scale_key = f"{lm_head_key}_scale"

        needed_shard_names: set[str] = set()
        for raw_k, sname in wmap.items():
            if (
                canonicalize_skeleton_tensor_key(raw_k) is not None
                or _classify_cross_pass_query_key(raw_k) is not None
                or raw_k in (embed_key, lm_head_key, embed_scale_key, lm_scale_key)
            ):
                needed_shard_names.add(sname)

        for raw_k, sname in wmap.items():
            if sname not in needed_shard_names:
                skipped_cnt += 1
                if ".mlp.experts." in raw_k or raw_k.endswith(".mlp.experts"):
                    expert_skipped_cnt += 1
        for sname in shard_files:
            if sname not in needed_shard_names:
                sp = ckpt_dir / sname
                if sp.is_file():
                    skipped_bytes += int(sp.stat().st_size)

        shards_to_inspect = sorted(needed_shard_names)
    else:
        shards_to_inspect = shard_files
        layout_name, embed_key, lm_head_key = ("", "", "")

    shard_headers: dict[Path, tuple[int, dict[str, dict[str, Any]]]] = {}
    key_offsets: dict[str, tuple[int, int]] = {}
    for sname in shards_to_inspect:
        spath = ckpt_dir / sname
        data_start, hdr_tensors = _read_safetensors_shard_header(spath)
        shard_headers[spath] = (data_start, hdr_tensors)
        for k, info in hdr_tensors.items():
            key_to_shard[k] = spath
            key_shapes[k] = tuple(int(x) for x in info.get("shape", ()))
            key_dtypes[k] = str(info.get("dtype", ""))
            offs = info.get("data_offsets", (0, 0))
            key_offsets[k] = (int(offs[0]), int(offs[1]))

    opened_keys = set(key_to_shard.keys())
    if not wmap:
        layout_name, embed_key, lm_head_key = _detect_layout_and_vocab_keys(opened_keys)

    # Group strictly skeleton-selected keys by shard so pure-expert shards are never touched:
    by_shard: dict[Path, list[tuple[str, str]]] = {}
    cross_pass_sources: dict[str, tuple[Path, str]] = {}

    for raw_k in sorted(opened_keys):
        canon = canonicalize_skeleton_tensor_key(raw_k)
        if canon is not None:
            by_shard.setdefault(key_to_shard[raw_k], []).append((raw_k, canon))
        else:
            cp_kind = _classify_cross_pass_query_key(raw_k)
            if cp_kind is not None:
                cross_pass_sources[cp_kind] = (key_to_shard[raw_k], raw_k)
            else:
                skipped_cnt += 1
                if ".mlp.experts." in raw_k or raw_k.endswith(".mlp.experts"):
                    expert_skipped_cnt += 1
                numel = 1
                for dim in key_shapes[raw_k]:
                    numel *= dim
                skipped_bytes += numel * _dtype_byte_width(key_dtypes[raw_k])

    def _plan_in_memory(t: torch.Tensor) -> dict[str, Any]:
        dt_s, shp_l, raw_b = _tensor_to_raw_le_bytes(t)
        return {
            "dtype": dt_s,
            "shape": shp_l,
            "byte_len": len(raw_b),
            "bytes": raw_b,
        }

    planned_tensors: dict[str, dict[str, Any]] = {}
    for spath, pairs in by_shard.items():
        data_start, _ = shard_headers[spath]
        for raw_k, canon_k in pairs:
            if canon_k in planned_tensors:
                continue
            off_lo, off_hi = key_offsets[raw_k]
            if off_hi < off_lo:
                raise ValueError(f"Invalid data_offsets {(off_lo, off_hi)} on {raw_k} in {spath}")
            raw_shape = list(key_shapes[raw_k])
            if canon_k.endswith(".mlp.gate.weight") and len(raw_shape) == 2:
                cfg["n_routed_experts"] = int(raw_shape[0])
                cfg["hidden_size"] = int(raw_shape[1])
            out_shape = (
                [raw_shape[0], 1, raw_shape[1]]
                if canon_k.endswith(".conv1d.weight") and len(raw_shape) == 2
                else raw_shape
            )
            planned_tensors[canon_k] = {
                "dtype": key_dtypes[raw_k],
                "shape": out_shape,
                "shard_path": spath,
                "byte_offset": data_start + off_lo,
                "byte_len": off_hi - off_lo,
            }

    if (
        "model.message_input.query" not in planned_tensors
        and "queries" in cross_pass_sources
        and "kv_queries" in cross_pass_sources
    ):
        q_sp, q_rk = cross_pass_sources["queries"]
        kv_sp, kv_rk = cross_pass_sources["kv_queries"]
        with safe_open(str(q_sp), framework="pt", device="cpu") as sf_q:
            q_t = sf_q.get_tensor(q_rk)
        with safe_open(str(kv_sp), framework="pt", device="cpu") as sf_kv:
            kv_t = sf_kv.get_tensor(kv_rk)
        planned_tensors["model.message_input.query"] = _plan_in_memory(
            _merge_tml_raw_message_queries(q_t, kv_t)
        )

    # Extract `lm_head.weight` & `embed_tokens.weight` metadata + compact special-token ISA slice (`<= 60` rows):
    embed_shape = list(key_shapes[embed_key]) if embed_key in key_shapes else []
    embed_dtype = key_dtypes.get(embed_key, "")
    raw_lm_shape = list(key_shapes[lm_head_key]) if lm_head_key in key_shapes else []
    lm_dtype = key_dtypes.get(lm_head_key, "")
    if embed_shape and len(embed_shape) == 2:
        cfg["hidden_size"] = int(embed_shape[1])

    unpadded_v = int(cfg["unpadded_vocab_size"])
    lm_shape = list(raw_lm_shape)
    if len(lm_shape) == 2 and lm_shape[0] > unpadded_v:
        lm_shape[0] = unpadded_v

    if embed_key in key_to_shard and len(embed_shape) == 2:
        v_rows = int(embed_shape[0])
        hi = min(v_rows, unpadded_v) if v_rows >= unpadded_v else v_rows
        lo = 199_998 if hi >= 200_058 else max(0, hi - min(60, hi))
        if hi > lo:
            planned_tensors["vocab.special_token_ids"] = _plan_in_memory(
                torch.arange(lo, hi, dtype=torch.int32)
            )
            e_sc_path = key_to_shard.get(f"{embed_key}_scale")
            planned_tensors["vocab.special_embed_rows"] = _plan_in_memory(
                _decode_vocab_rows_to_bf16(
                    key_to_shard[embed_key], embed_key, lo, hi, scale_shard_path=e_sc_path
                )
            )
            if lm_head_key in key_to_shard and len(raw_lm_shape) == 2 and int(raw_lm_shape[0]) >= hi:
                u_sc_path = key_to_shard.get(f"{lm_head_key}_scale")
                planned_tensors["vocab.special_lm_head_rows"] = _plan_in_memory(
                    _decode_vocab_rows_to_bf16(
                        key_to_shard[lm_head_key], lm_head_key, lo, hi, scale_shard_path=u_sc_path
                    )
                )

        lex_ids = _select_canonical_lexical_token_ids(ckpt_dir, v_rows, lo)
        if lex_ids:
            planned_tensors["vocab.lexical_token_ids"] = _plan_in_memory(
                torch.tensor(lex_ids, dtype=torch.int32)
            )
            e_sc_path = key_to_shard.get(f"{embed_key}_scale")
            planned_tensors["vocab.lexical_embed_rows"] = _plan_in_memory(
                _decode_sparse_vocab_rows_to_bf16(
                    key_to_shard[embed_key], embed_key, lex_ids, scale_shard_path=e_sc_path
                )
            )
            max_lex = max(lex_ids)
            if (
                lm_head_key in key_to_shard
                and len(raw_lm_shape) == 2
                and int(raw_lm_shape[0]) > max_lex
                and int(raw_lm_shape[1]) == int(embed_shape[1])
            ):
                u_sc_path = key_to_shard.get(f"{lm_head_key}_scale")
                planned_tensors["vocab.lexical_lm_head_rows"] = _plan_in_memory(
                    _decode_sparse_vocab_rows_to_bf16(
                        key_to_shard[lm_head_key], lm_head_key, lex_ids, scale_shard_path=u_sc_path
                    )
                )

    if not planned_tensors:
        raise ValueError(f"Zero Inkling2Loop skeleton tensors discovered in {ckpt_dir}")

    if "model.embed_tokens.embed_norm.weight" not in planned_tensors and int(cfg["hidden_size"]) > 0:
        planned_tensors["model.embed_tokens.embed_norm.weight"] = _plan_in_memory(
            torch.ones(int(cfg["hidden_size"]), dtype=torch.bfloat16)
        )

    vocab_meta = {
        "source_key_layout": layout_name,
        "embed_key": embed_key,
        "embed_shape": embed_shape,
        "embed_dtype": embed_dtype,
        "lm_head_key": lm_head_key,
        "lm_head_shape": lm_shape,
        "lm_head_dtype": lm_dtype,
        "unpadded_vocab_size": unpadded_v,
    }
    metadata = {
        "schema_version": PORTIA_INKLING_SKELETON_SCHEMA_V1,
        "config_json": json.dumps(cfg, sort_keys=True),
        "vocab_metadata_json": json.dumps(vocab_meta, sort_keys=True),
    }
    _stream_planned_skeleton_safetensors(planned_tensors, metadata, out_path)

    skeleton_bytes = int(out_path.stat().st_size)
    router_layers = sum(1 for k in planned_tensors if k.endswith(".mlp.gate.weight"))
    sconv_kernels = sum(
        1
        for k in planned_tensors
        if k.endswith(
            (
                ".post_attention_convolution.conv1d.weight",
                ".post_mlp_convolution.conv1d.weight",
            )
        )
    )
    return SkeletonExtractionReceipt(
        output_path=str(out_path),
        tensors_extracted=len(planned_tensors),
        tensors_skipped=skipped_cnt,
        expert_tensors_skipped=expert_skipped_cnt,
        skeleton_bytes=skeleton_bytes,
        skipped_bytes=skipped_bytes,
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_hidden_layers"]),
        num_router_layers=router_layers,
        num_shortconv_kernels=sconv_kernels,
        vocab_metadata=vocab_meta,
    )


def load_inkling_skeleton(skeleton_path: Path | str) -> dict[str, Any]:
    """Mmap-load `inkling_skeleton.safetensors` tensors and parsed metadata into Python with strict `schema_version` validation."""
    path = Path(skeleton_path)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
        schema_ver = validate_skeleton_schema_version(meta.get("schema_version"), source=path)
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k)
    config = json.loads(meta.get("config_json", "{}"))
    vocab_meta = json.loads(meta.get("vocab_metadata_json", "{}"))
    return {
        "schema_version": schema_ver,
        "config": config,
        "vocab_metadata": vocab_meta,
        "tensors": tensors,
    }
