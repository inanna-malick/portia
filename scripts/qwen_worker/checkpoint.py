"""HuggingFace cache resolution, local-first checkpoint loading, and decoder weight guards (delegating to `worker_common.checkpoint`)."""
from __future__ import annotations

from worker_common.checkpoint import (
    _load_causal_lm_checked,
    _load_checkpoint_local_first,
    _resolve_hf_hub_cache_root,
    _resolve_hf_repo_cache,
    _resolve_startup_load_dtype,
    _set_hf_download_progress,
    _verify_pretrained_loading_info,
    unwrap_text_backbone as _unwrap_language_model,
)

__all__ = [
    "_load_causal_lm_checked",
    "_load_checkpoint_local_first",
    "_resolve_hf_hub_cache_root",
    "_resolve_hf_repo_cache",
    "_resolve_startup_load_dtype",
    "_set_hf_download_progress",
    "_unwrap_language_model",
    "_verify_pretrained_loading_info",
]
