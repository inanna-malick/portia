"""Shared local-first HuggingFace checkpoint resolution, VLM/CausalLM text-backbone unwrapping, and decoder weight guards."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import sys
from typing import Any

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
    ckpt_hasher = hashlib.sha256()
    found_ckpt = False
    for name in ("config.json", "model.safetensors.index.json", "model.safetensors"):
        cand = resolved_dir / name
        if cand.is_file():
            ckpt_hasher.update(name.encode("utf-8"))
            ckpt_hasher.update(_hash_file_bounded(cand).encode("ascii"))
            found_ckpt = True
    if not found_ckpt:
        for shard in sorted(resolved_dir.glob("*.safetensors")):
            ckpt_hasher.update(shard.name.encode("utf-8"))
            ckpt_hasher.update(_hash_file_bounded(shard, max_bytes=65536).encode("ascii"))
            found_ckpt = True
    ckpt_sha = ckpt_hasher.hexdigest() if found_ckpt else ""

    tok_hasher = hashlib.sha256()
    found_tok = False
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        cand = resolved_dir / name
        if cand.is_file():
            tok_hasher.update(name.encode("utf-8"))
            tok_hasher.update(_hash_file_bounded(cand).encode("ascii"))
            found_tok = True
    tok_sha = tok_hasher.hexdigest() if found_tok else ""
    return ckpt_sha, tok_sha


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
