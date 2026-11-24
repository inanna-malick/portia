"""`~60 MB` `inkling_skeleton.safetensors` extractor and zero-GPU Python loader (`D2`).

Extracts all `24` `mlp.gate.{weight,e_score_correction_bias}`, all `RMSNorm` weights, all `48`
layer `ShortConv` `conv1d.weight`s (+ KV sconv kernels), all `BlockAttnRes` / `MessageAttnRes` /
`final_input` query & norm tensors (+ low-rank loop `message_gate` weights), and `lm_head.weight` /
`embed_tokens.weight` metadata (+ compact special-token ISA slice) while **strictly skipping** the
`25 GB` 3D MoE `experts` tensors and dense attention projections.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

PORTIA_INKLING_SKELETON_SCHEMA_V1: str = "portia-inkling-skeleton-v1"

_LAYER_KEY_RE = re.compile(r"^(?:model\.(?:language_model\.|llm\.)?)?layers\.(\d+)\.(.+)$")


def _detect_layout_and_vocab_keys(all_keys: set[str]) -> tuple[str, str, str]:
    if any(k.startswith("model.language_model.layers.") for k in all_keys) or (
        "model.language_model.embed_tokens.weight" in all_keys
    ):
        return (
            "hf_conditional_gen",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
        )
    if any(k.startswith("model.llm.layers.") for k in all_keys) or ("model.llm.embed.weight" in all_keys):
        return ("tml_raw", "model.llm.embed.weight", "model.llm.unembed.weight")
    if any(k.startswith("model.layers.") for k in all_keys) or ("model.embed_tokens.weight" in all_keys):
        return ("hf_causal_lm", "model.embed_tokens.weight", "lm_head.weight")
    return ("bare_layers", "embed_tokens.weight", "lm_head.weight")


def canonicalize_skeleton_tensor_key(raw_key: str) -> str | None:
    """Return canonical `model.*` skeleton tensor key if `raw_key` belongs in `inkling_skeleton.safetensors`,
    or `None` if `raw_key` must be skipped (e.g. `25 GB` MoE `experts` or dense `q/k/v/o_proj.linear`)."""
    if ".mlp.experts." in raw_key or raw_key.endswith(".mlp.experts"):
        return None

    # Top-level non-layer keys:
    stripped = raw_key
    for pfx in ("model.language_model.", "model.llm.", "model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break

    if stripped in ("norm.weight", "final_norm.weight"):
        return "model.norm.weight"
    if stripped in ("embed_tokens.embed_norm.weight", "embed.embed_norm.weight", "embed_norm.weight"):
        return "model.embed_tokens.embed_norm.weight"
    if stripped == "final_input.query" or stripped.startswith("final_input.norm."):
        return f"model.{stripped}"
    if stripped == "message_input.query" or stripped.startswith("message_input.norm."):
        return f"model.{stripped}"

    m = _LAYER_KEY_RE.match(raw_key)
    if m is None:
        return None
    layer_idx = int(m.group(1))
    rest = m.group(2)

    # 1. Router gate weight & post-sigmoid bias:
    if rest == "mlp.gate.weight":
        return f"model.layers.{layer_idx}.mlp.gate.weight"
    if rest in ("mlp.gate.e_score_correction_bias", "mlp.gate.bias"):
        return f"model.layers.{layer_idx}.mlp.gate.e_score_correction_bias"

    # 2. Layer RMSNorms & attention head/pos-bias norm scales (+ tiny sink_proj):
    if rest in (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "q_input_layernorm.weight",
        "k_input_layernorm.weight",
        "v_input_layernorm.weight",
        "self_attn.q_proj.norm.scale",
        "self_attn.relative_position_bias.norm.scale",
        "self_attn.sink_proj.weight",
    ):
        return f"model.layers.{layer_idx}.{rest}"

    # 3. All 48 layer ShortConv kernels (+ KV sconv kernels):
    if rest in (
        "post_attention_convolution.conv1d.weight",
        "post_mlp_convolution.conv1d.weight",
        "self_attn.k_proj.sconv.conv1d.weight",
        "self_attn.v_proj.sconv.conv1d.weight",
        "self_attn.k_proj.sconv.static_weight",
        "self_attn.v_proj.sconv.static_weight",
    ):
        return f"model.layers.{layer_idx}.{rest}"

    # 4. BlockAttnRes queries & norms + low-rank loop MessageGates:
    if (
        rest in ("attention_input.query", "mlp_input.query")
        or rest.startswith("attention_input.norm.")
        or rest.startswith("mlp_input.norm.")
    ):
        return f"model.layers.{layer_idx}.{rest}"

    if rest.startswith(("q_message_gate.", "k_message_gate.", "v_message_gate.", "mlp_message_gate.")):
        return f"model.layers.{layer_idx}.{rest}"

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


def extract_inkling_skeleton(
    checkpoint_dir: Path | str,
    output_safetensors_path: Path | str,
) -> SkeletonExtractionReceipt:
    """Extract `~60 MB` `inkling_skeleton.safetensors` from `checkpoint_dir` without loading `25 GB` MoE shards."""
    ckpt_dir = Path(checkpoint_dir)
    out_path = Path(output_safetensors_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = _parse_inkling_config_dict(ckpt_dir)
    _, shard_files = _discover_checkpoint_shards(ckpt_dir)

    key_to_shard: dict[str, Path] = {}
    key_shapes: dict[str, tuple[int, ...]] = {}
    key_dtypes: dict[str, str] = {}
    for sname in shard_files:
        spath = ckpt_dir / sname
        with safe_open(str(spath), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                key_to_shard[k] = spath
                key_shapes[k] = tuple(int(x) for x in sl.get_shape())
                key_dtypes[k] = str(sl.get_dtype())

    all_keys = set(key_to_shard.keys())
    layout_name, embed_key, lm_head_key = _detect_layout_and_vocab_keys(all_keys)
    # Fallback search if untied/alt vocab key name:
    if embed_key not in all_keys:
        for cand in (
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.llm.embed.weight",
            "embed_tokens.weight",
            "embed.weight",
        ):
            if cand in all_keys:
                embed_key = cand
                break
    if lm_head_key not in all_keys:
        for cand in ("lm_head.weight", "model.llm.unembed.weight", "unembed.weight"):
            if cand in all_keys:
                lm_head_key = cand
                break

    # Group strictly skeleton-selected keys by shard so pure-expert shards are never touched again:
    by_shard: dict[Path, list[tuple[str, str]]] = {}
    skipped_cnt = 0
    expert_skipped_cnt = 0
    skipped_bytes = 0

    for raw_k in sorted(all_keys):
        canon = canonicalize_skeleton_tensor_key(raw_k)
        if canon is not None:
            by_shard.setdefault(key_to_shard[raw_k], []).append((raw_k, canon))
        else:
            skipped_cnt += 1
            if ".mlp.experts." in raw_k or raw_k.endswith(".mlp.experts"):
                expert_skipped_cnt += 1
            numel = 1
            for dim in key_shapes[raw_k]:
                numel *= dim
            skipped_bytes += numel * _dtype_byte_width(key_dtypes[raw_k])

    extracted_tensors: dict[str, torch.Tensor] = {}
    for spath, pairs in by_shard.items():
        with safe_open(str(spath), framework="pt", device="cpu") as sf:
            for raw_k, canon_k in pairs:
                if canon_k not in extracted_tensors:
                    extracted_tensors[canon_k] = sf.get_tensor(raw_k).contiguous()

    # Extract `lm_head.weight` & `embed_tokens.weight` metadata + compact special-token ISA slice (`<= 60` rows):
    embed_shape = list(key_shapes[embed_key]) if embed_key in key_shapes else []
    embed_dtype = key_dtypes.get(embed_key, "")
    lm_shape = list(key_shapes[lm_head_key]) if lm_head_key in key_shapes else []
    lm_dtype = key_dtypes.get(lm_head_key, "")
    if embed_shape and len(embed_shape) == 2:
        cfg["hidden_size"] = int(embed_shape[1])

    unpadded_v = int(cfg["unpadded_vocab_size"])
    if embed_key in key_to_shard and len(embed_shape) == 2:
        v_rows = int(embed_shape[0])
        hi = min(v_rows, unpadded_v) if v_rows >= unpadded_v else v_rows
        lo = 199_998 if hi >= 200_058 else max(0, hi - min(60, hi))
        if hi > lo:
            extracted_tensors["vocab.special_token_ids"] = torch.arange(lo, hi, dtype=torch.int32)
            with safe_open(str(key_to_shard[embed_key]), framework="pt", device="cpu") as sf_e:
                extracted_tensors["vocab.special_embed_rows"] = (
                    sf_e.get_slice(embed_key)[lo:hi].to(torch.bfloat16).contiguous()
                )
            if lm_head_key in key_to_shard and len(lm_shape) == 2 and int(lm_shape[0]) >= hi:
                with safe_open(str(key_to_shard[lm_head_key]), framework="pt", device="cpu") as sf_u:
                    extracted_tensors["vocab.special_lm_head_rows"] = (
                        sf_u.get_slice(lm_head_key)[lo:hi].to(torch.bfloat16).contiguous()
                    )

    # Infer dimensions from router gate if config.json was absent:
    for k, t in extracted_tensors.items():
        if k.endswith(".mlp.gate.weight") and t.ndim == 2:
            cfg["n_routed_experts"] = int(t.shape[0])
            cfg["hidden_size"] = int(t.shape[1])
            break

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
    save_file(extracted_tensors, str(out_path), metadata=metadata)

    skeleton_bytes = int(out_path.stat().st_size)
    router_layers = sum(1 for k in extracted_tensors if k.endswith(".mlp.gate.weight"))
    sconv_kernels = sum(
        1
        for k in extracted_tensors
        if k.endswith(
            (
                ".post_attention_convolution.conv1d.weight",
                ".post_mlp_convolution.conv1d.weight",
            )
        )
    )
    return SkeletonExtractionReceipt(
        output_path=str(out_path),
        tensors_extracted=len(extracted_tensors),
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
    """Mmap-load `inkling_skeleton.safetensors` tensors and parsed metadata into Python."""
    path = Path(skeleton_path)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k)
    config = json.loads(meta.get("config_json", "{}"))
    vocab_meta = json.loads(meta.get("vocab_metadata_json", "{}"))
    return {
        "schema_version": meta.get("schema_version", ""),
        "config": config,
        "vocab_metadata": vocab_meta,
        "tensors": tensors,
    }
