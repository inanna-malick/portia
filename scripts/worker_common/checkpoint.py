"""Shared local-first HuggingFace checkpoint resolution, VLM/CausalLM text-backbone unwrapping, and decoder weight guards."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import Any

from .banks import (
    LayerAttentionKind,
    OutputHeadBinding,
    QueryLayout,
    RmsNormWeightConvention,
)

_EXPECTED_VLM_AUX_PREFIXES = ("mtp.", "model.mtp.", "visual.", "model.visual.", "vision_tower.", "model.vision_tower.")


@dataclass(frozen=True, slots=True)
class CheckpointLoadSpec:
    requested_model: str
    resolved_dir: Path
    checkpoint_sha256: str
    tokenizer_sha256: str
    dtype_name: str


def unwrap_text_backbone(model: Any) -> Any:
    """Single canonical CausalLM / VLM decoder text-backbone unwrapper across `Qwen3.5` and `Inkling2Loop`."""
    if model is None:
        return None
    text_m = getattr(model, "text_model", None)
    if text_m is not None and hasattr(text_m, "layers"):
        return text_m
    direct_lm = getattr(model, "language_model", None)
    if direct_lm is not None:
        lm_inner = getattr(direct_lm, "model", None)
        if lm_inner is not None and hasattr(lm_inner, "layers"):
            return lm_inner
        if hasattr(direct_lm, "layers"):
            return direct_lm
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None:
            lm_inner = getattr(lm, "model", None)
            return lm_inner if (lm_inner is not None and hasattr(lm_inner, "layers")) else lm
        llm = getattr(inner, "llm", None)
        if llm is not None and hasattr(llm, "layers"):
            return llm
        if hasattr(inner, "layers"):
            return inner
    outer_llm = getattr(model, "llm", None)
    if outer_llm is not None and hasattr(outer_llm, "layers"):
        return outer_llm
    return inner if inner is not None else model


unwrap_inkling_text_model = unwrap_text_backbone
_unwrap_language_model = unwrap_text_backbone


def hf_hub_cache_roots() -> list[Path]:
    hf_home = os.environ.get("HF_HOME", "").strip()
    roots = (
        os.environ.get("HF_HUB_CACHE", "").strip(),
        os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip(),
        Path(hf_home) / "hub" if hf_home else None,
        Path.home() / ".cache" / "huggingface" / "hub",
    )
    return list(dict.fromkeys(Path(root).expanduser() for root in roots if root))


def _resolve_hf_hub_cache_root() -> Path:
    return hf_hub_cache_roots()[0]


def _is_valid_checkpoint_snapshot_dir(d: Path) -> bool:
    return d.is_dir() and (d / "config.json").is_file() and (
        any(p.is_file() for p in d.glob("*.safetensors"))
        or any(p.is_file() for p in d.glob("*.bin"))
        or (d / "model.safetensors.index.json").is_file()
    )


def _resolve_hf_repo_cache(repo_dir: Path) -> str | None:
    """Resolve a validated snapshot directory (`config.json` + weights) from an HF hub repo dir; never return corrupt partial dirs."""
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.is_dir():
        return None

    ref_main = repo_dir / "refs" / "main"
    if (
        ref_main.is_file()
        and (rev := ref_main.read_text(encoding="utf-8").strip())
        and "/" not in rev
        and "\\" not in rev
        and rev not in (".", "..")
        and _is_valid_checkpoint_snapshot_dir(snaps_dir / rev)
    ):
        return str((snaps_dir / rev).resolve())
    snaps = sorted(s for s in snaps_dir.iterdir() if _is_valid_checkpoint_snapshot_dir(s))
    return str(snaps[-1].resolve()) if snaps else None


def try_resolve_cached_snapshot_dir(model_id_or_dir: str | Path) -> Path | None:
    """Resolve local weights or a cached Hub repo, preferring its main revision."""
    model = str(model_id_or_dir).strip()
    if not model:
        return None
    path = Path(model).expanduser()
    if path.exists():
        if _is_valid_checkpoint_snapshot_dir(path):
            return path.resolve()
        repo_dirs = [path.parent if path.name == "snapshots" else path]
    else:
        repo_name = model if model.startswith("models--") else "models--" + model.replace("/", "--")
        repo_dirs = [root / repo_name for root in hf_hub_cache_roots()]
    for repo_dir in repo_dirs:
        if snapshot := _resolve_hf_repo_cache(repo_dir):
            return Path(snapshot)
    return None


def _verify_pretrained_loading_info(model: Any, loading_info: dict[str, Any]) -> None:
    if error_msgs := [str(e) for e in (loading_info.get("error_msgs") or ()) if str(e).strip()]:
        raise RuntimeError(f"HuggingFace from_pretrained reported load errors: {error_msgs}")
    if mismatched := list(loading_info.get("mismatched_keys") or ()):
        raise RuntimeError(f"HuggingFace from_pretrained reported mismatched tensor shapes: {mismatched}")
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None)
    tied_ok = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(text_cfg, "tie_word_embeddings", False))
    tied_keys = set(getattr(model, "_tied_weights_keys", None) or ())
    unexpected_missing: list[str] = []
    for key in loading_info.get("missing_keys") or ():
        k = str(key)
        if k.startswith(_EXPECTED_VLM_AUX_PREFIXES) or k.endswith(".inv_freq"):
            continue
        if (tied_ok and k in ("lm_head.weight", "model.lm_head.weight", "model.language_model.lm_head.weight")) or k in tied_keys:
            continue
        unexpected_missing.append(k)
    if unexpected_missing:
        raise RuntimeError(f"Checkpoint missing required decoder/trunk weights on load: {unexpected_missing}")


def _load_causal_lm_checked(auto_model_cls: Any, target_id: Any, **kwargs: Any) -> Any:
    try:
        loaded = auto_model_cls.from_pretrained(target_id, **kwargs, output_loading_info=True)
    except TypeError:
        return auto_model_cls.from_pretrained(target_id, **kwargs)
    if isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[1], dict):
        model, loading_info = loaded
        _verify_pretrained_loading_info(model, loading_info)
        return model
    return loaded


def _set_hf_download_progress(enabled: bool, transformers_mod: Any) -> None:
    if enabled:
        transformers_mod.utils.logging.enable_progress_bar()
    else:
        transformers_mod.utils.logging.disable_progress_bar()
    try:
        import huggingface_hub.utils as hf_utils

        if enabled and not os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", "").strip():
            hf_utils.enable_progress_bars()
        elif not enabled:
            hf_utils.disable_progress_bars()
    except Exception:
        pass


def _resolve_startup_load_dtype(torch_mod: Any, raw_env_dtype: str | None = None) -> Any:
    dtype_map = {
        "bf16": torch_mod.bfloat16,
        "bfloat16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "float16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "float32": torch_mod.float32,
    }
    key = (raw_env_dtype if raw_env_dtype is not None else os.environ.get("PORTIA_DTYPE", "")).strip().lower()
    return dtype_map.get(key, torch_mod.bfloat16)


def _load_checkpoint_local_first(
    *,
    requested_model: str,
    resolved_model: str,
    load_dtype: Any,
    transformers_mod: Any,
    cached_file_fn: Any,
    auto_config_cls: Any,
    auto_tokenizer_cls: Any,
    auto_model_cls: Any,
) -> tuple[Any, Any, str | None, str]:
    _set_hf_download_progress(False, transformers_mod)
    for local_only in (True, False):
        target_id = resolved_model if local_only else requested_model
        if not local_only:
            sys.stderr.write(
                f"[portia-worker] Downloading {requested_model} to HuggingFace cache (first-time setup)...\n"
            )
            sys.stderr.flush()
            _set_hf_download_progress(True, transformers_mod)
        try:
            cfg_dir = Path(cached_file_fn(target_id, "config.json", local_files_only=local_only)).parent
            cfg = auto_config_cls.from_pretrained(cfg_dir, local_files_only=True)
            loaded_revision = cfg_dir.name if cfg_dir.parent.name == "snapshots" else getattr(cfg, "_commit_hash", None)
            tokenizer = auto_tokenizer_cls.from_pretrained(target_id, revision=loaded_revision, local_files_only=local_only)
            model = _load_causal_lm_checked(
                auto_model_cls,
                target_id,
                config=cfg,
                revision=loaded_revision,
                local_files_only=local_only,
                dtype=load_dtype,
                low_cpu_mem_usage=True,
            )
            return tokenizer, model, loaded_revision, str(cfg_dir)
        except Exception:
            if not local_only:
                raise
        finally:
            if not local_only:
                _set_hf_download_progress(False, transformers_mod)
    raise RuntimeError(f"unreachable checkpoint resolution state for {requested_model!r}")


_SHARD_SAMPLE_WINDOW_BYTES: int = 64 * 1024

_QWEN3_GEOM_TO_SCALE: dict[tuple[int, int, int, int], str] = {
    (28, 1024, 3072, 16): "0.6B",
    (28, 2048, 6144, 16): "1.7B",
    (36, 2560, 9728, 32): "4B",
    (36, 4096, 12288, 32): "8B",
    (40, 5120, 17408, 40): "14B",
    (64, 5120, 25600, 64): "32B",
}

_QWEN35_GEOM_TO_SCALE: dict[tuple[int, int, int], str] = {
    (24, 1024, 3584): "0.8B",
    (24, 2048, 6144): "2B",
    (32, 2560, 9216): "4B",
    (32, 4096, 12288): "9B",
    (64, 5120, 17408): "27B",
}


def _read_validated_safetensors_header_bytes(path: Path) -> tuple[int, bytes]:
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (hdr_len,) = struct.unpack("<Q", prefix)
        if hdr_len == 0 or hdr_len > 100 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header payload in {path}")
    parsed = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")
    return 8 + int(hdr_len), hdr_bytes


def _hash_safetensors_payload_window(hasher: Any, shard_name: str, path: Path) -> None:
    payload_offset, hdr = _read_validated_safetensors_header_bytes(path)
    file_len = int(path.stat().st_size)
    sample_len = min(max(0, file_len - payload_offset), _SHARD_SAMPLE_WINDOW_BYTES)
    with path.open("rb") as fh:
        fh.seek(payload_offset)
        head_buf = fh.read(sample_len)
        fh.seek(max(0, file_len - sample_len))
        tail_buf = fh.read(sample_len)
    if len(head_buf) != sample_len or len(tail_buf) != sample_len:
        raise ValueError(f"Short read while sampling safetensors shard {path}")
    hasher.update(b"\0shard_sample\0")
    hasher.update(shard_name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(file_len.to_bytes(8, "little", signed=False))
    hasher.update(hdr)
    hasher.update(head_buf)
    hasher.update(tail_buf)


def compute_config_json_sha256(snapshot_dir: Path | str | None) -> str:
    """Raw lowercase hex SHA-256 of `config.json` bytes (`phase2_coupler_lock.md` §2.1)."""
    if snapshot_dir is None:
        return ""
    cfg_path = Path(snapshot_dir) / "config.json"
    if not cfg_path.is_file():
        return ""
    return hashlib.sha256(cfg_path.read_bytes()).hexdigest()


def compute_framed_tokenizer_sha256(snapshot_dir: Path | str | None) -> str:
    """Lowercase hex SHA-256 over framed `<filename>\\0<raw_bytes>\\0` across
    `["tokenizer.json", "tokenizer_config.json"]` (`shard_hash.rs` parity)."""
    if snapshot_dir is None:
        return ""
    sdir = Path(snapshot_dir)
    if not sdir.is_dir():
        return ""
    tok_hasher = hashlib.sha256()
    found_tok = False
    for name in ("tokenizer.json", "tokenizer_config.json"):
        p = sdir / name
        if p.is_file():
            found_tok = True
            tok_hasher.update(name.encode("utf-8"))
            tok_hasher.update(b"\0")
            tok_hasher.update(p.read_bytes())
            tok_hasher.update(b"\0")
    return tok_hasher.hexdigest() if found_tok else ""


def compute_rust_parity_checkpoint_config_sha256(snapshot_dir: Path | str | None) -> str:
    """Exact byte-for-byte parity with Rust `shard_hash.rs::compute_snapshot_compatibility_key`."""
    if snapshot_dir is None:
        return ""
    sdir = Path(snapshot_dir)
    cfg_path = sdir / "config.json"
    if not sdir.is_dir() or not cfg_path.is_file():
        return ""
    cfg_hasher = hashlib.sha256()
    cfg_hasher.update(b"config.json\0")
    cfg_hasher.update(cfg_path.read_bytes())

    index_path = sdir / "model.safetensors.index.json"
    single_shard = sdir / "model.safetensors"
    required_shards: set[str] = set()
    if index_path.is_file():
        index_bytes = index_path.read_bytes()
        parsed_idx = json.loads(index_bytes.decode("utf-8"))
        weight_map = parsed_idx.get("weight_map") if isinstance(parsed_idx, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        for shard_str in sorted(set(str(v) for v in weight_map.values())):
            if not (sdir / shard_str).is_file():
                raise FileNotFoundError(f"Missing safetensors weight shard {shard_str!r} referenced by {index_path}")
            required_shards.add(shard_str)
        cfg_hasher.update(b"\0model.safetensors.index.json\0")
        cfg_hasher.update(index_bytes)
    elif single_shard.is_file():
        _, hdr_bytes = _read_validated_safetensors_header_bytes(single_shard)
        cfg_hasher.update(b"\0model.safetensors:header\0")
        cfg_hasher.update(hdr_bytes)
    else:
        return ""

    shard_names = sorted(
        {p.name for p in sdir.iterdir() if p.is_file() and p.name.endswith(".safetensors")} | required_shards
    )
    for shard_name in shard_names:
        _hash_safetensors_payload_window(cfg_hasher, shard_name, sdir / shard_name)
    return cfg_hasher.hexdigest()


def _hash_file_bounded(path: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        remaining = max_bytes
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    h.update(f":{path.stat().st_size}".encode("ascii"))
    return h.hexdigest()


def _compute_dir_digests(resolved_dir: Path) -> tuple[str, str]:
    try:
        ckpt_sha = compute_rust_parity_checkpoint_config_sha256(resolved_dir)
    except Exception:
        ckpt_sha = ""
    if not ckpt_sha:
        ckpt_sha = compute_config_json_sha256(resolved_dir)
    tok_sha = compute_framed_tokenizer_sha256(resolved_dir)
    return ckpt_sha, tok_sha


_QWEN3_VALID_SCALES: dict[str, str] = {
    "0.6b": "0.6B",
    "06b": "0.6B",
    "1.7b": "1.7B",
    "17b": "1.7B",
    "4b": "4B",
    "8b": "8B",
    "14b": "14B",
    "32b": "32B",
}
_QWEN35_VALID_SCALES: dict[str, str] = {
    "0.8b": "0.8B",
    "08b": "0.8B",
    "2b": "2B",
    "4b": "4B",
    "9b": "9B",
    "27b": "27B",
}
_ALL_QWEN_SCALES: set[str] = set(_QWEN3_VALID_SCALES) | set(_QWEN35_VALID_SCALES)


def _parse_requested_family_hint(raw: str | None) -> str | None:
    """Canonicalize explicit model-family hints matching Rust `ModelFamily::parse_flexible` (`1:1`)."""
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip()
    low = s.lower()
    if "models--thinkingmachines--inkling-2-mini" in low or low in (
        "inkling",
        "inkling2",
        "inkling-2-mini",
        "inkling2-mini",
        "inkling_2_mini",
        "inkling2_mini",
        "thinkingmachines/inkling-2-mini",
        "thinkingmachines/inkling2-mini",
        "thinkingmachines/inkling_2_mini",
        "thinkingmachines/inkling2_mini",
    ):
        return "thinkingmachines/Inkling-2-Mini"

    for marker, canon_family, valid_scales in (
        ("models--qwen--qwen3.5-", "Qwen3.5", _QWEN35_VALID_SCALES),
        ("models--qwen--qwen3-", "Qwen3", _QWEN3_VALID_SCALES),
    ):
        idx = low.find(marker)
        if idx != -1:
            seg = low[idx + len(marker) :].split("/", 1)[0]
            is_base = seg.endswith("-base") or seg.endswith("_base")
            sz_raw = seg[:-5] if is_base else seg
            if sz_raw not in valid_scales:
                raise ValueError(f"Invalid {canon_family} model family or scale {raw!r}")
            return f"Qwen/{canon_family}-{valid_scales[sz_raw]}{'-Base' if is_base else ''}"

    for pfx, canon_family, valid_scales in (
        ("qwen/qwen3.5-", "Qwen3.5", _QWEN35_VALID_SCALES),
        ("qwen3.5-", "Qwen3.5", _QWEN35_VALID_SCALES),
        ("qwen/qwen3-", "Qwen3", _QWEN3_VALID_SCALES),
        ("qwen3-", "Qwen3", _QWEN3_VALID_SCALES),
        ("qwen-", "Qwen3.5", _QWEN35_VALID_SCALES),
    ):
        if low.startswith(pfx):
            rem = low[len(pfx) :]
            is_base = rem.endswith("-base") or rem.endswith("_base")
            sz_raw = rem[:-5] if is_base else rem
            if sz_raw not in valid_scales:
                raise ValueError(f"Invalid {canon_family} model family or scale {raw!r}")
            return f"Qwen/{canon_family}-{valid_scales[sz_raw]}{'-Base' if is_base else ''}"

    # Unprefixed SQL shorthands ("0.8b-base", "2b-base", "4b-base", "9b-base", "27b-base") resolve to Qwen3.5;
    # Qwen3-only unprefixed scales ("0.6b", "1.7b", "8b", "14b", "32b") fail closed per `ModelFamily::parse_flexible`.
    is_base_s = low.endswith("-base") or low.endswith("_base")
    sz_s = low[:-5] if is_base_s else low
    if sz_s in _ALL_QWEN_SCALES:
        if sz_s in _QWEN35_VALID_SCALES:
            return f"Qwen/Qwen3.5-{_QWEN35_VALID_SCALES[sz_s]}{'-Base' if is_base_s else ''}"
        raise ValueError(f"Invalid unprefixed Qwen3.5 scale shorthand {raw!r}")

    if "/" in s and not Path(s).exists() and len(s.split("/")) == 2:
        parts = s.split("/")
        if all(
            p and p not in (".", "..") and all(ch.isalnum() or ch in "-_." for ch in p)
            for p in parts
        ):
            return s
    return None


def _extract_eos_ids(cfg: Any, text_cfg: Any, tokenizer: Any = None) -> list[int]:
    ids: list[int] = []
    for src in (text_cfg, cfg, tokenizer):
        if src is None:
            continue
        raw = getattr(src, "eos_token_id", None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            if raw not in ids:
                ids.append(raw)
        elif isinstance(raw, (list, tuple)):
            for x in raw:
                if isinstance(x, int) and not isinstance(x, bool) and x not in ids:
                    ids.append(x)
    return ids


def _infer_measured_canonical_family(
    *,
    model_type: str,
    num_layers: int,
    hidden_size: int,
    base_intermediate_size: int,
    num_q_heads: int,
    eos_ids: list[int],
    cfg_name_or_path: str,
    resolved_dir: Path | None,
) -> str | None:
    mt = model_type.strip().lower()
    if mt in ("inkling2", "inkling2_loop", "inkling2_loop_text"):
        return "thinkingmachines/Inkling-2-Mini"
    path_hints = " ".join(
        s for s in (cfg_name_or_path, str(resolved_dir) if resolved_dir is not None else "") if s
    ).lower()
    explicit_path_base = "-base" in path_hints or "_base" in path_hints
    explicit_path_chat = "-instruct" in path_hints or "-chat" in path_hints
    if mt == "qwen3":
        scale = _QWEN3_GEOM_TO_SCALE.get((num_layers, hidden_size, base_intermediate_size, num_q_heads))
        if scale is None:
            return None
        # Qwen3 Base declares EOS 151643, whereas Chat declares 151645:
        if 151645 in eos_ids and not explicit_path_base:
            is_base = False
        elif 151643 in eos_ids and 151645 not in eos_ids:
            is_base = True
        elif explicit_path_base and not explicit_path_chat:
            is_base = True
        else:
            is_base = False
        return f"Qwen/Qwen3-{scale}{'-Base' if is_base else ''}"
    if mt in ("qwen3_5", "qwen3_5_text"):
        scale = _QWEN35_GEOM_TO_SCALE.get((num_layers, hidden_size, base_intermediate_size))
        if scale is None:
            return None
        if 248046 in eos_ids and not explicit_path_base:
            is_base = False
        elif 248044 in eos_ids and 248046 not in eos_ids:
            is_base = True
        elif explicit_path_base and not explicit_path_chat:
            is_base = True
        else:
            is_base = False
        return f"Qwen/Qwen3.5-{scale}{'-Base' if is_base else ''}"
    return None


def _synthesize_in_memory_config_sha256(cfg: Any, text_cfg: Any, fallback_meta: dict[str, Any]) -> str:
    """Compute a deterministic 64-hex SHA-256 when `model` was constructed in-memory without a disk `config.json`."""
    payload: Any = None
    for candidate in (cfg, text_cfg):
        if candidate is None:
            continue
        to_dict = getattr(candidate, "to_dict", None)
        if callable(to_dict):
            try:
                payload = to_dict()
                break
            except Exception:
                pass
    if not isinstance(payload, dict):
        payload = fallback_meta
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(b"portia-in-memory-config-v1\0" + canonical).hexdigest()


def _synthesize_in_memory_tokenizer_sha256(
    tokenizer: Any,
    *,
    vocab_size: int,
    eos_ids: list[int],
    canonical_family: str,
) -> str:
    """Compute a deterministic 64-hex SHA-256 when `tokenizer` has no on-disk `tokenizer.json`."""
    hasher = hashlib.sha256()
    hasher.update(b"portia-in-memory-tokenizer-v1\0")
    backend_tok = getattr(tokenizer, "backend_tokenizer", None) if tokenizer is not None else None
    to_str = getattr(backend_tok, "to_str", None) if backend_tok is not None else None
    if callable(to_str):
        try:
            raw_json = to_str()
            if isinstance(raw_json, str) and raw_json:
                hasher.update(b"backend_tokenizer.json\0")
                hasher.update(raw_json.encode("utf-8"))
                hasher.update(b"\0")
                return hasher.hexdigest()
        except Exception:
            pass
    meta = {
        "tokenizer_class": type(tokenizer).__qualname__ if tokenizer is not None else "None",
        "name_or_path": str(getattr(tokenizer, "name_or_path", "") or "") if tokenizer is not None else "",
        "vocab_size": int(vocab_size),
        "eos_token_ids": [int(x) for x in eos_ids],
        "canonical_model_family": canonical_family,
    }
    hasher.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return hasher.hexdigest()


def compute_measured_worker_hello(
    *,
    model: Any,
    tokenizer: Any = None,
    resolved_model_path: str | Path | None = None,
    requested_model: str = "",
    explicit_model_family: str | None = None,
    cartridge_model_family: str | None = None,
    load_dtype: Any = None,
    base_intermediate_size_override: int | None = None,
    extended_intermediate_size_override: int | None = None,
    mounted_banks_sha256: str | None = None,
    capabilities: list[str] | tuple[str, ...] | set[str] | None = None,
    allow_mismatch: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build `(measured_hello, compatibility_key_or_none)` strictly matching Rust `MeasuredWorkerHello` (`R2-19`)."""
    import torch

    if model is None:
        raise ValueError("compute_measured_worker_hello requires a loaded non-null model")

    lm = unwrap_text_backbone(model)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    layers = list(getattr(lm, "layers", None) or ())
    num_layers = len(layers) if layers else int(getattr(text_cfg, "num_hidden_layers", 0) or 0)

    cfg_inter = int(
        getattr(text_cfg, "intermediate_size", 0)
        or getattr(text_cfg, "moe_intermediate_size", 0)
        or 0
    )
    first_mlp = getattr(layers[0], "mlp", None) if layers else None
    gate_w = getattr(getattr(first_mlp, "gate_proj", None), "weight", None)
    if gate_w is not None and hasattr(gate_w, "shape") and len(gate_w.shape) == 2:
        ext_inter = int(gate_w.shape[0])
        hidden_size = int(gate_w.shape[1])
    else:
        hidden_size = int(getattr(text_cfg, "hidden_size", 0) or 0)
        ext_inter = cfg_inter
    base_inter = (
        int(base_intermediate_size_override)
        if base_intermediate_size_override is not None
        else (cfg_inter or ext_inter)
    )
    if extended_intermediate_size_override is not None:
        ext_inter = int(extended_intermediate_size_override)

    model_type = str(
        getattr(text_cfg, "model_type", None)
        or getattr(cfg, "model_type", None)
        or type(model).__name__
    )
    mt_low = model_type.strip().lower()

    norm_mod = (
        getattr(lm, "norm", None)
        or (getattr(layers[0], "post_attention_layernorm", None) if layers else None)
        or getattr(model, "norm", None)
    )
    norm_cls = type(norm_mod).__name__ if norm_mod is not None else ""
    if "Qwen3_5" in norm_cls or mt_low in ("qwen3_5", "qwen3_5_text"):
        rmsnorm_conv = RmsNormWeightConvention.ONE_PLUS_OFFSET.value
    else:
        rmsnorm_conv = RmsNormWeightConvention.DIRECT_WEIGHT.value

    rms_eps = float(
        getattr(norm_mod, "eps", None)
        or getattr(norm_mod, "variance_epsilon", None)
        or getattr(text_cfg, "rms_norm_eps", None)
        or 1e-6
    )

    first_gqa_attn = None
    for lyr in layers:
        if not hasattr(lyr, "linear_attn") and first_gqa_attn is None and hasattr(lyr, "self_attn"):
            first_gqa_attn = lyr.self_attn

    num_q_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 0) or num_q_heads)
    head_dim = int(getattr(text_cfg, "head_dim", 0) or (hidden_size // num_q_heads if num_q_heads > 0 else 0))

    wq = getattr(getattr(first_gqa_attn, "q_proj", None), "weight", None) if first_gqa_attn is not None else None
    if isinstance(wq, torch.Tensor) and wq.ndim == 2:
        q_rows = int(wq.shape[0])
        q_norm_w = getattr(getattr(first_gqa_attn, "q_norm", None), "weight", None)
        if head_dim <= 0 and isinstance(q_norm_w, torch.Tensor):
            head_dim = int(q_norm_w.shape[0])
        wk = getattr(getattr(first_gqa_attn, "k_proj", None), "weight", None)
        if num_kv_heads <= 0 and isinstance(wk, torch.Tensor) and head_dim > 0:
            num_kv_heads = int(wk.shape[0] // head_dim)
        if num_q_heads > 0 and head_dim > 0 and q_rows == 2 * num_q_heads * head_dim:
            query_layout = QueryLayout.INTERLEAVED_OUTPUT_GATE.value
        else:
            query_layout = QueryLayout.PLAIN.value
            if num_q_heads <= 0 and head_dim > 0:
                num_q_heads = q_rows // head_dim
    else:
        query_layout = (
            QueryLayout.INTERLEAVED_OUTPUT_GATE.value
            if mt_low in ("qwen3_5", "qwen3_5_text")
            else QueryLayout.PLAIN.value
        )
        if cfg is None and hidden_size > 0 and num_q_heads <= 0:
            num_q_heads = 1
            num_kv_heads = 1
            head_dim = hidden_size

    embed_mod = getattr(lm, "embed_tokens", None) or getattr(model, "embed_tokens", None)
    lm_head_mod = (
        getattr(model, "lm_head", None)
        or getattr(getattr(model, "language_model", None), "lm_head", None)
        or getattr(lm, "lm_head", None)
    )
    embed_w = getattr(embed_mod, "weight", None)
    head_w = getattr(lm_head_mod, "weight", None)
    declared_tie = getattr(text_cfg, "tie_word_embeddings", None)
    if declared_tie is None:
        declared_tie = getattr(cfg, "tie_word_embeddings", None)

    if isinstance(embed_w, torch.Tensor) and isinstance(head_w, torch.Tensor):
        physical_tied = (
            embed_w.data_ptr() == head_w.data_ptr()
            or (embed_w.shape == head_w.shape and bool(torch.equal(embed_w.detach(), head_w.detach())))
        )
        if declared_tie is True and not physical_tied and not allow_mismatch:
            raise RuntimeError(
                "Checkpoint config declares tie_word_embeddings=true, but loaded lm_head.weight differs from embed_tokens.weight"
            )
        tie_word_embeddings = bool(declared_tie) if declared_tie is not None else physical_tied
    else:
        if declared_tie is False and head_w is None and embed_w is not None and not allow_mismatch:
            raise RuntimeError("Checkpoint config declares tie_word_embeddings=false, but lm_head.weight is missing")
        tie_word_embeddings = bool(declared_tie) if declared_tie is not None else False
    vocab_size = int(
        head_w.shape[0]
        if isinstance(head_w, torch.Tensor)
        else (
            embed_w.shape[0]
            if isinstance(embed_w, torch.Tensor)
            else (
                getattr(text_cfg, "vocab_size", 0)
                or (len(tokenizer) if tokenizer is not None and hasattr(tokenizer, "__len__") else 0)
            )
        )
    )

    if (
        not (rms_eps > 0.0 and rms_eps != float("inf"))
        or hidden_size <= 0
        or base_inter <= 0
        or num_layers <= 0
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or head_dim <= 0
        or vocab_size <= 0
        or (num_q_heads % num_kv_heads) != 0
    ):
        raise ValueError(
            f"Invalid measured_hello geometry: d={hidden_size}, ff={base_inter}, L={num_layers}, "
            f"hq={num_q_heads}, hkv={num_kv_heads}, hd={head_dim}, V={vocab_size}, eps={rms_eps}"
        )

    cfg_name = str(getattr(cfg, "_name_or_path", "") or getattr(text_cfg, "_name_or_path", "") or "")
    tok_name = str(getattr(tokenizer, "name_or_path", "") or "") if tokenizer is not None else ""

    sdir: Path | None = None
    for raw_cand in (resolved_model_path, cfg_name, requested_model):
        if raw_cand is None or not str(raw_cand).strip():
            continue
        cs = str(raw_cand).strip()
        cand = Path(cs).expanduser()
        if cand.is_dir() and (cand / "config.json").is_file():
            sdir = cand.resolve()
            break
        if cand.is_file() and (cand.parent / "config.json").is_file():
            sdir = cand.parent.resolve()
            break
        cached_snap = try_resolve_cached_snapshot_dir(cs)
        if cached_snap is not None:
            sdir = cached_snap
            break

    tok_dir: Path | None = sdir
    if (tok_dir is None or not compute_framed_tokenizer_sha256(tok_dir)) and tok_name:
        t_cand = Path(tok_name).expanduser()
        if t_cand.is_dir() and compute_framed_tokenizer_sha256(t_cand):
            tok_dir = t_cand.resolve()
        else:
            cached_tok = try_resolve_cached_snapshot_dir(tok_name)
            if cached_tok is not None and compute_framed_tokenizer_sha256(cached_tok):
                tok_dir = cached_tok

    disk_config_sha = compute_config_json_sha256(sdir)
    disk_tok_sha = compute_framed_tokenizer_sha256(tok_dir)
    try:
        ckpt_compat_sha = compute_rust_parity_checkpoint_config_sha256(sdir)
    except Exception:
        ckpt_compat_sha = ""

    eos_ids = _extract_eos_ids(cfg, text_cfg, tokenizer)
    measured_family = _infer_measured_canonical_family(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        base_intermediate_size=base_inter,
        num_q_heads=num_q_heads,
        eos_ids=eos_ids,
        cfg_name_or_path=cfg_name,
        resolved_dir=sdir,
    )

    explicit_hint = _parse_requested_family_hint(explicit_model_family)
    req_hint = _parse_requested_family_hint(requested_model)
    cart_hint = _parse_requested_family_hint(cartridge_model_family)

    # R2-19: Never echo a requested family when measured model_type / geometry disagrees!
    if measured_family is not None:
        for src_label, hint in (
            ("--model-family", explicit_hint),
            ("--model-path", req_hint),
            ("cartridge", cart_hint),
        ):
            if hint is not None and hint != measured_family and not allow_mismatch:
                raise ValueError(
                    f"ModelFamilyConflict ({src_label}): declared {hint!r} contradicts measured loaded model {measured_family!r}"
                )
        canonical_family = measured_family
    else:
        # Non-catalog / synthetic test model: still reject explicit Qwen3 <-> Qwen3.5 or Inkling architecture mismatches!
        for src_label, hint in (("--model-family", explicit_hint), ("--model-path", req_hint), ("cartridge", cart_hint)):
            if hint is not None and not allow_mismatch:
                if hint.startswith("Qwen/Qwen3-") and mt_low in ("qwen3_5", "qwen3_5_text", "inkling2", "inkling2_loop", "inkling2_loop_text"):
                    raise ValueError(f"ModelFamilyConflict ({src_label}): {hint!r} vs loaded model_type={model_type!r}")
                if hint.startswith("Qwen/Qwen3.5-") and mt_low in ("qwen3", "inkling2", "inkling2_loop", "inkling2_loop_text"):
                    raise ValueError(f"ModelFamilyConflict ({src_label}): {hint!r} vs loaded model_type={model_type!r}")
                if hint == "thinkingmachines/Inkling-2-Mini" and mt_low in ("qwen3", "qwen3_5", "qwen3_5_text"):
                    raise ValueError(f"ModelFamilyConflict ({src_label}): {hint!r} vs loaded model_type={model_type!r}")
        sdir_hint = None
        if sdir is not None:
            try:
                sdir_hint = _parse_requested_family_hint(str(sdir))
            except ValueError:
                sdir_hint = None
        canonical_family = (
            explicit_hint
            or cart_hint
            or req_hint
            or sdir_hint
            or f"custom/{mt_low or 'unknown'}"
        )

    if load_dtype == torch.float16:
        dtype_str = "float16"
    elif load_dtype == torch.float32:
        dtype_str = "float32"
    else:
        dtype_str = "bfloat16"

    config_sha = (
        disk_config_sha
        if len(disk_config_sha) == 64
        else _synthesize_in_memory_config_sha256(
            cfg,
            text_cfg,
            {
                "canonical_model_family": canonical_family,
                "model_type": model_type,
                "hidden_size": hidden_size,
                "intermediate_size": base_inter,
                "extended_intermediate_size": ext_inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_q_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
                "rms_norm_eps": rms_eps,
                "rmsnorm_convention": rmsnorm_conv,
                "query_layout": query_layout,
                "tie_word_embeddings": tie_word_embeddings,
            },
        )
    )
    tok_sha = (
        disk_tok_sha
        if len(disk_tok_sha) == 64
        else _synthesize_in_memory_tokenizer_sha256(
            tokenizer,
            vocab_size=vocab_size,
            eos_ids=eos_ids,
            canonical_family=canonical_family,
        )
    )

    measured_hello: dict[str, Any] = {
        "canonical_model_family": canonical_family,
        "config_sha256": config_sha,
        "tokenizer_sha256": tok_sha,
        "compute_dtype": dtype_str,
        "rmsnorm_convention": rmsnorm_conv,
        "rms_norm_eps": rms_eps,
        "query_layout": query_layout,
        "tie_word_embeddings": tie_word_embeddings,
        "hidden_size": hidden_size,
        "intermediate_size": base_inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
    }
    if isinstance(mounted_banks_sha256, str) and len(mounted_banks_sha256) == 64:
        measured_hello["mounted_banks_sha256"] = mounted_banks_sha256.lower()
    if eos_ids:
        measured_hello["eos_token_ids"] = eos_ids
    if capabilities:
        caps_sorted = sorted({str(c).strip() for c in capabilities if str(c).strip()})
        if caps_sorted:
            measured_hello["capabilities"] = caps_sorted

    compat_key: dict[str, Any] | None = None
    if len(ckpt_compat_sha) == 64 and len(disk_tok_sha) == 64 and "/" in canonical_family:
        compat_key = {
            "canonical_model_family": canonical_family,
            "checkpoint_config_sha256": ckpt_compat_sha,
            "tokenizer_sha256": disk_tok_sha,
            "compute_dtype": dtype_str,
        }
    return measured_hello, compat_key


def _dtype_canonical_name(raw_dtype: str | None = None) -> str:
    import torch

    dt = _resolve_startup_load_dtype(torch, raw_dtype)
    if dt == torch.bfloat16:
        return "bfloat16"
    if dt == torch.float16:
        return "float16"
    return "float32"


def resolve_local_or_hf_checkpoint(
    model_path: str,
    *,
    allow_remote_download: bool = True,
    raw_dtype: str | None = None,
) -> CheckpointLoadSpec:
    """Resolve `model_path` against local directories or the HF cache with strict snapshot validation (zero corrupt `snaps[-1]` fallback)."""
    requested = model_path.strip()
    if not requested:
        raise ValueError("model_path must be non-empty")
    dtype_name = _dtype_canonical_name(raw_dtype if raw_dtype is not None else os.environ.get("PORTIA_DTYPE"))

    cand = Path(requested).expanduser()
    if cand.is_file():
        resolved_dir = cand.resolve().parent
    elif cand.is_dir() and not (cand / "snapshots").is_dir() and cand.name != "snapshots":
        resolved_dir = cand.resolve()
    else:
        resolved_dir = try_resolve_cached_snapshot_dir(requested)
        if resolved_dir is None:
            if cand.exists() or not allow_remote_download:
                raise FileNotFoundError(f"No cached checkpoint with config.json and weights for {requested!r}")
            from transformers.utils.hub import cached_file

            cfg_path = cached_file(requested, "config.json", local_files_only=False)
            if cfg_path is None:
                raise FileNotFoundError(f"Unable to resolve config.json for {requested!r}")
            resolved_dir = Path(cfg_path).parent
    ckpt_sha, tok_sha = _compute_dir_digests(resolved_dir)
    return CheckpointLoadSpec(
        requested_model=requested,
        resolved_dir=resolved_dir,
        checkpoint_sha256=ckpt_sha,
        tokenizer_sha256=tok_sha,
        dtype_name=dtype_name,
    )


def candidate_cargo_target_dirs(repo_root: Path) -> list[Path]:
    target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    local_target = repo_root / "target"
    if target_dir and Path(target_dir) != local_target:
        return [Path(target_dir), local_target]
    return [local_target]


def try_resolve_portia_cli_binary(
    override: Path | str | None = None, *, repo_root: Path | None = None
) -> Path | None:
    """Find an executable in the explicit location, current build targets, or PATH."""
    selected = override if override is not None else os.environ.get("PORTIA_CLI_BIN", "").strip()
    if selected:
        binary = Path(selected)
        return binary.absolute() if binary.is_file() and os.access(binary, os.X_OK) else None

    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    for target_root in candidate_cargo_target_dirs(root):
        for profile in ("release", "debug"):
            binary = target_root / profile / "portia-cli"
            if binary.is_file() and os.access(binary, os.X_OK):
                return binary.absolute()
    found = shutil.which("portia-cli")
    return Path(found).absolute() if found else None


def resolve_portia_cli_binary(
    override: Path | str | None = None, *, repo_root: Path | None = None
) -> Path:
    binary = try_resolve_portia_cli_binary(override, repo_root=repo_root)
    if binary is None:
        selected = override if override is not None else os.environ.get("PORTIA_CLI_BIN", "").strip()
        if selected:
            raise FileNotFoundError(f"Configured portia-cli binary is missing or not executable: {selected}")
        raise FileNotFoundError(
            "Pre-built Rust binary `portia-cli` not found in CARGO_TARGET_DIR, target/{release,debug}, "
            "or PATH; build via `cargo build --release -p portia-cli` or set PORTIA_CLI_BIN"
        )
    return binary
