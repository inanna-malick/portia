"""Snapshot discovery, text backbone selection and checked local-first loading."""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import gc
from pathlib import Path
import sys
from typing import Any

from .. import checkpoint as _pkg
from .digests import indexed_shards


_EXPECTED_VLM_AUX_PREFIXES = ("mtp.", "model.mtp.", "visual.", "model.visual.", "vision_tower.", "model.vision_tower.")


def trim_process_heap() -> None:
    """Release unreachable Python objects and return freed glibc malloc arenas to the OS on Linux."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _strip_accelerate_hooks(model: Any) -> None:
    """Detach `accelerate` device hooks after direct-to-GPU shard streaming so dynamic bank swaps touch plain `nn.Parameter`s."""
    try:
        from accelerate.hooks import remove_hook_from_submodules

        remove_hook_from_submodules(model)
    except Exception:
        pass
    if hasattr(model, "hf_device_map"):
        try:
            delattr(model, "hf_device_map")
        except Exception:
            pass


def _prune_unused_vlm_aux_modules(model: Any) -> None:
    """Drop unused multimodal vision/MTP subtrees on text-only workers to reclaim VRAM and host RAM."""
    if model is None:
        return
    removed = False
    for owner in (model, getattr(model, "model", None)):
        if owner is None:
            continue
        mods = getattr(owner, "_modules", None)
        for attr in ("visual", "vision_tower", "multi_modal_projector", "mtp"):
            if isinstance(mods, dict) and mods.get(attr) is not None:
                mods[attr] = None
                removed = True
            elif attr in getattr(owner, "__dict__", {}) and getattr(owner, attr, None) is not None:
                setattr(owner, attr, None)
                removed = True
    if removed:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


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
    hf_home = _pkg.os.environ.get("HF_HOME", "").strip()
    roots = (
        _pkg.os.environ.get("HF_HUB_CACHE", "").strip(),
        _pkg.os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip(),
        _pkg.Path(hf_home) / "hub" if hf_home else None,
        _pkg.Path.home() / ".cache" / "huggingface" / "hub",
    )
    return list(dict.fromkeys(_pkg.Path(root).expanduser() for root in roots if root))


def _resolve_hf_hub_cache_root() -> Path:
    return _pkg.hf_hub_cache_roots()[0]


def _is_valid_checkpoint_snapshot_dir(d: Path) -> bool:
    if not (d / "config.json").is_file():
        return False
    index = d / "model.safetensors.index.json"
    if index.exists() or index.is_symlink():
        if not index.is_file():
            return False
        try:
            indexed_shards(index, index.read_bytes())
        except (ValueError, OSError):
            return False
        return True
    return any(p.is_file() for pattern in ("*.safetensors", "*.bin") for p in d.glob(pattern))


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
        and _pkg._is_valid_checkpoint_snapshot_dir(snaps_dir / rev)
    ):
        return str((snaps_dir / rev).resolve())
    snaps = sorted(s for s in snaps_dir.iterdir() if _pkg._is_valid_checkpoint_snapshot_dir(s))
    return str(snaps[-1].resolve()) if snaps else None


def try_resolve_cached_snapshot_dir(model_id_or_dir: str | Path) -> Path | None:
    """Resolve local weights or a cached Hub repo, preferring its main revision."""
    model = str(model_id_or_dir).strip()
    if not model:
        return None
    path = _pkg.Path(model).expanduser()
    if path.exists():
        if _pkg._is_valid_checkpoint_snapshot_dir(path):
            return path.resolve()
        repo_dirs = [path.parent if path.name == "snapshots" else path]
    else:
        repo_name = model if model.startswith("models--") else "models--" + model.replace("/", "--")
        repo_dirs = [root / repo_name for root in _pkg.hf_hub_cache_roots()]
    for repo_dir in repo_dirs:
        if snapshot := _pkg._resolve_hf_repo_cache(repo_dir):
            return _pkg.Path(snapshot)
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
        if k.startswith(_pkg._EXPECTED_VLM_AUX_PREFIXES) or k.endswith(".inv_freq"):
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
        _pkg._verify_pretrained_loading_info(model, loading_info)
        return model
    return loaded


def _set_hf_download_progress(enabled: bool, transformers_mod: Any) -> None:
    if enabled:
        transformers_mod.utils.logging.enable_progress_bar()
    else:
        transformers_mod.utils.logging.disable_progress_bar()
    try:
        import huggingface_hub.utils as hf_utils

        if enabled and not _pkg.os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", "").strip():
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
    key = (raw_env_dtype if raw_env_dtype is not None else _pkg.os.environ.get("PORTIA_DTYPE", "")).strip().lower()
    if key in dtype_map:
        return dtype_map[key]
    if torch_mod.cuda.is_available() and torch_mod.cuda.get_device_capability()[0] < 8:
        return torch_mod.float16
    return torch_mod.bfloat16


def _install_fast_qwen35_kernels_if_available() -> None:
    """Bind installed `fla` Triton gated-delta-rule ops + fast `seq_len == 1` depthwise conv onto `modeling_qwen3_5`
    even when `HF_HUB_OFFLINE=1` prevents `transformers`'s Hub kernel lookup."""
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    except Exception:
        return
    if getattr(m, "_portia_fast_kernels_bound", False):
        return
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        from inspect import Parameter, signature, unwrap

        def dispatch(cuda_kernel, fallback):
            torch_reference = unwrap(fallback)
            cuda_params = frozenset(
                name for name, param in signature(cuda_kernel).parameters.items()
                if param.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
            )
            def gated_delta_rule(query, *args, **kwargs):
                if query.is_cuda:
                    filtered = {k: v for k, v in kwargs.items() if k in cuda_params} if cuda_params else kwargs
                    return cuda_kernel(query, *args, **filtered)
                if kwargs.get('cu_seqlens') is not None or kwargs.get('seq_idx') is not None:
                    raise ValueError('The PyTorch gated delta rule cannot keep packed sequences apart')
                return torch_reference(query, *args, **kwargs)
            gated_delta_rule._portia_numerical_dispatch = {"cuda": cuda_kernel, "default": torch_reference}
            return gated_delta_rule

        m.torch_recurrent_gated_delta_rule = dispatch(fused_recurrent_gated_delta_rule, m.torch_recurrent_gated_delta_rule)
        m.torch_chunk_gated_delta_rule = dispatch(chunk_gated_delta_rule, m.torch_chunk_gated_delta_rule)
    except Exception:
        pass
    try:
        import torch
        import torch.nn.functional as F

        def _fast_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
            state_len = conv_state.shape[-1]
            k_len = weight.shape[-1]
            hs_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
            conv_state.copy_(hs_new[:, :, -state_len:])
            window = hs_new[:, :, -(k_len + hidden_states.shape[-1] - 1):]
            out = F.conv1d(window, weight.unsqueeze(1), bias, groups=hidden_states.shape[1])
            if activation in ("silu", "swish"):
                out = F.silu(out)
            elif activation is not None:
                out = m.ACT2FN[activation](out)
            return out.to(hidden_states.dtype)

        m.causal_conv1d_update = _fast_causal_conv1d_update
    except Exception:
        pass
    m._portia_fast_kernels_bound = True


_SUBSTRATE_COMPANION_PATTERNS: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "generation_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "portia_model_provenance.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_templates/*.jinja",
)


def _materialize_hf_substrate_companions(repo_id: str, *, revision: str | None = None) -> None:
    """Materialize all optional metadata files hashed by `InstalledSubstrate::read` (`substrate.rs`)
    when populating a HuggingFace Hub snapshot so later `snapshot_download` calls cannot mutate `sha256`."""
    cand = _pkg.Path(repo_id).expanduser()
    if cand.exists():
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id,
            revision=revision,
            allow_patterns=list(_SUBSTRATE_COMPANION_PATTERNS),
        )
    except Exception:
        pass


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
    target_device: Any = None,
) -> tuple[Any, Any, str | None, str]:
    _pkg._set_hf_download_progress(False, transformers_mod)
    _install_fast_qwen35_kernels_if_available()
    dev_str = str(target_device).strip() if target_device is not None else ""
    stream_to_cuda = dev_str.startswith("cuda")
    dm_dev = "cuda:0" if dev_str == "cuda" else dev_str
    for local_only in (True, False):
        target_id = resolved_model if local_only else requested_model
        if not local_only:
            _pkg.sys.stderr.write(
                f"[portia-worker] Downloading {requested_model} to HuggingFace cache (first-time setup)...\n"
            )
            _pkg.sys.stderr.flush()
            _pkg._set_hf_download_progress(True, transformers_mod)
        try:
            cfg_dir = _pkg.Path(cached_file_fn(target_id, "config.json", local_files_only=local_only)).parent
            cfg = auto_config_cls.from_pretrained(cfg_dir, local_files_only=True)
            loaded_revision = cfg_dir.name if cfg_dir.parent.name == "snapshots" else getattr(cfg, "_commit_hash", None)
            if not local_only:
                _pkg._materialize_hf_substrate_companions(target_id, revision=loaded_revision)
            tokenizer = auto_tokenizer_cls.from_pretrained(target_id, revision=loaded_revision, local_files_only=local_only)
            common_kw = dict(
                config=cfg,
                revision=loaded_revision,
                local_files_only=local_only,
                dtype=load_dtype,
                low_cpu_mem_usage=True,
            )
            if stream_to_cuda:
                try:
                    model = _pkg._load_causal_lm_checked(
                        auto_model_cls,
                        target_id,
                        **common_kw,
                        device_map={"": dm_dev},
                    )
                    _strip_accelerate_hooks(model)
                except (TypeError, ValueError, ImportError):
                    model = _pkg._load_causal_lm_checked(auto_model_cls, target_id, **common_kw)
            else:
                model = _pkg._load_causal_lm_checked(auto_model_cls, target_id, **common_kw)
            _prune_unused_vlm_aux_modules(model)
            trim_process_heap()
            return tokenizer, model, loaded_revision, str(cfg_dir)
        except Exception:
            if not local_only:
                raise
        finally:
            if not local_only:
                _pkg._set_hf_download_progress(False, transformers_mod)
    raise RuntimeError(f"unreachable checkpoint resolution state for {requested_model!r}")

def _dtype_canonical_name(raw_dtype: str | None = None) -> str:
    import torch

    dt = _pkg._resolve_startup_load_dtype(torch, raw_dtype)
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
    dtype_name = _pkg._dtype_canonical_name(raw_dtype if raw_dtype is not None else _pkg.os.environ.get("PORTIA_DTYPE"))

    cand = _pkg.Path(requested).expanduser()
    if cand.is_file():
        resolved_dir = cand.resolve().parent
    elif cand.is_dir() and not (cand / "snapshots").is_dir() and cand.name != "snapshots":
        resolved_dir = cand.resolve()
    else:
        resolved_dir = _pkg.try_resolve_cached_snapshot_dir(requested)
        if resolved_dir is None:
            if cand.exists() or not allow_remote_download:
                raise FileNotFoundError(f"No cached checkpoint with config.json and weights for {requested!r}")
            from transformers.utils.hub import cached_file

            cfg_path = cached_file(requested, "config.json", local_files_only=False)
            if cfg_path is None:
                raise FileNotFoundError(f"Unable to resolve config.json for {requested!r}")
            resolved_dir = _pkg.Path(cfg_path).parent
            rev = resolved_dir.name if resolved_dir.parent.name == "snapshots" else None
            _pkg._materialize_hf_substrate_companions(requested, revision=rev)
    ckpt_sha, tok_sha = _pkg._compute_dir_digests(resolved_dir)
    return _pkg.CheckpointLoadSpec(
        requested_model=requested,
        resolved_dir=resolved_dir,
        checkpoint_sha256=ckpt_sha,
        tokenizer_sha256=tok_sha,
        dtype_name=dtype_name,
    )
