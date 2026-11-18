"""HuggingFace cache resolution, local-first checkpoint loading, and decoder weight guards."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

_EXPECTED_VLM_AUX_PREFIXES = ("mtp.", "model.mtp.", "visual.", "model.visual.")


def _unwrap_language_model(model: Any) -> Any:
    """Resolve inner decoder backbone across CausalLM (`model.model`) and VLM (`model.model.language_model`) wrappers."""
    if model is None:
        return None
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", None)
    if lm is not None:
        lm_inner = getattr(lm, "model", None)
        return lm_inner if hasattr(lm_inner, "layers") else lm
    if not hasattr(inner, "layers") and hasattr(model, "language_model"):
        outer_lm = model.language_model
        outer_inner = getattr(outer_lm, "model", None)
        return outer_inner if hasattr(outer_inner, "layers") else outer_lm
    return inner


def _resolve_hf_hub_cache_root() -> Path:
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if val := os.environ.get(env_key, "").strip():
            return Path(val)
    if hf_home := os.environ.get("HF_HOME", "").strip():
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_hf_repo_cache(repo_dir: Path) -> str | None:
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.is_dir():
        return None

    def _valid(d: Path) -> bool:
        return d.is_dir() and (d / "config.json").is_file() and (
            any(p.is_file() for p in d.glob("*.safetensors"))
            or any(p.is_file() for p in d.glob("*.bin"))
            or (d / "model.safetensors.index.json").is_file()
        )

    ref_main = repo_dir / "refs" / "main"
    if (
        ref_main.is_file()
        and (rev := ref_main.read_text(encoding="utf-8").strip())
        and "/" not in rev
        and "\\" not in rev
        and rev not in (".", "..")
        and _valid(snaps_dir / rev)
    ):
        return str(snaps_dir / rev)
    snaps = sorted(s for s in snaps_dir.iterdir() if _valid(s))
    return str(snaps[-1]) if snaps else None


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
