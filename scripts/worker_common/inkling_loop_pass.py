"""Canonical `48`-visit `Inkling2Loop` execution pass and sync-free MoE expert patcher (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Callable, Iterator
import copy
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from types import MethodType
from typing import Any
import warnings

import torch
import torch.nn as nn
from transformers.cache_utils import LinearAttentionAndSlidingWindowAttentionLayer

from .banks import (
    BASE_BANK,
    INKLING_2_MINI_HIDDEN_SIZE,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    RecurrentLoopTopology,
    SpliceRegime,
    visit_to_cache_idx,
)
from .checkpoint import (
    _load_causal_lm_checked,
    _resolve_hf_repo_cache,
    _resolve_startup_load_dtype,
    _set_hf_download_progress,
    resolve_local_or_hf_checkpoint,
    unwrap_text_backbone,
)

VISIT_41_COMMITMENT_IDX: int = 41
_CUDA_SM_MAJOR_CACHE: dict[int, int] = {}


def _cuda_sm_major(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = 0 if device.index is None else int(device.index)
    cached = _CUDA_SM_MAJOR_CACHE.get(idx)
    if cached is None:
        try:
            major, _ = torch.cuda.get_device_capability(idx)
            cached = int(major)
        except Exception:
            cached = 0
        _CUDA_SM_MAJOR_CACHE[idx] = cached
    return cached


@dataclass(frozen=True, slots=True)
class UnwrappedInklingBackbone:
    """Normalized handles for `Inkling2LoopForCausalLM`, `Inkling2LoopForConditionalGeneration`, and text backbones."""

    text_model: nn.Module
    lm_head: nn.Module | None
    text_config: Any
    logit_softcap: Callable[[torch.Tensor], torch.Tensor] | nn.Module | None = None

    def __iter__(self) -> Iterator[Any]:
        yield self.text_model
        yield self.lm_head
        yield self.text_config

    def project_logits(
        self,
        normed_hidden_states: torch.Tensor,
        *,
        unembed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Project normalized hidden states through `lm_head`, apply optional non-mutating `unembed_overlay_fn`
        post-`lm_head` pre-`30*tanh`, and apply `final_logit_softcapping` in `fp32`."""
        if self.lm_head is None:
            raise ValueError("Cannot compute logits on an Inkling backbone without lm_head")
        raw_logits = self.lm_head(normed_hidden_states).float()
        if unembed_overlay_fn is not None:
            raw_logits = unembed_overlay_fn(normed_hidden_states, raw_logits)
        if self.logit_softcap is not None:
            return self.logit_softcap(raw_logits)
        cap = float(getattr(self.text_config, "final_logit_softcapping", 30.0))
        if cap > 0.0:
            return torch.tanh(raw_logits / cap) * cap
        return raw_logits


def lookup_inkling_inputs_embeds(
    text_model: nn.Module,
    input_ids: torch.Tensor,
    *,
    embed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Lookup `embed_tokens` + `embed_scale`, applying optional `embed_overlay_fn` pre-`embed_norm`
    without mutating `embed_tokens.weight` in HBM3e."""
    embed_mod = text_model.embed_tokens
    if embed_overlay_fn is None:
        inputs_embeds = embed_mod(input_ids)
    else:
        embed_norm = getattr(embed_mod, "embed_norm", None)
        if isinstance(embed_mod, nn.Embedding) and callable(embed_norm):
            raw_embeds = nn.Embedding.forward(embed_mod, input_ids)
            raw_embeds = embed_overlay_fn(input_ids, raw_embeds)
            inputs_embeds = embed_norm(raw_embeds)
        else:
            inputs_embeds = embed_overlay_fn(input_ids, embed_mod(input_ids))
    embed_scale = getattr(text_model, "embed_scale", None)
    if embed_scale is not None:
        inputs_embeds = inputs_embeds * embed_scale
    return inputs_embeds


def unwrap_inkling_text_backbone(model: Any) -> UnwrappedInklingBackbone:
    """Unwrap `Inkling2LoopForCausalLM`, VLM `Inkling2LoopForConditionalGeneration`, or bare `Inkling2LoopTextModel`."""
    if isinstance(model, UnwrappedInklingBackbone):
        return model

    lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "llm", None), "unembed", None)
    logit_softcap = getattr(model, "logit_softcap", None)
    inner = getattr(model, "model", None)
    if lm_head is None and inner is not None and getattr(inner, "llm", None) is not None:
        lm_head = getattr(inner.llm, "unembed", None)

    text_model = unwrap_text_backbone(model)
    if not hasattr(text_model, "layers"):
        raise TypeError(
            f"Expected Inkling2Loop model with .model, .language_model, or .layers; got {type(model).__name__}"
        )

    text_config = getattr(text_model, "config", None)
    if text_config is None:
        outer_cfg = getattr(model, "config", None)
        text_config = getattr(outer_cfg, "text_config", outer_cfg)
    if text_config is None:
        raise ValueError(f"Could not resolve Inkling2LoopTextConfig from {type(model).__name__}")

    return UnwrappedInklingBackbone(
        text_model=text_model,
        lm_head=lm_head,
        text_config=text_config,
        logit_softcap=logit_softcap,
    )


def inkling_experts_bmm_forward(
    experts_mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Sync-free `index_select + torch.bmm` expert forward (`0` `.nonzero()`, `0` host stalls, `fp32` accumulation)."""
    orig_shape = hidden_states.shape
    d_model = int(orig_shape[-1])
    x_2d = hidden_states.reshape(-1, d_model)
    n_tokens = int(x_2d.shape[0])
    top_k = int(top_k_index.shape[-1]) if top_k_index.ndim >= 2 else int(top_k_index.numel())
    if n_tokens == 0 or top_k == 0:
        return torch.zeros_like(hidden_states)

    gate_up_proj = experts_mod.gate_up_proj
    down_proj = experts_mod.down_proj
    if gate_up_proj.data_ptr() % 16 != 0:
        gate_up_proj = gate_up_proj.clone()
    if down_proj.data_ptr() % 16 != 0:
        down_proj = down_proj.clone()
    num_experts = int(getattr(experts_mod, "num_experts", gate_up_proj.shape[0]))
    flat_idx = top_k_index.reshape(-1).long()
    valid = (flat_idx >= 0) & (flat_idx < num_experts)
    safe_idx = flat_idx.clamp(0, num_experts - 1)

    gate_up_w = gate_up_proj.index_select(0, safe_idx)  # [N * K, 2 * I, D]
    down_w = down_proj.index_select(0, safe_idx)        # [N * K, D, I]

    x_rep = (
        x_2d.to(dtype=gate_up_w.dtype)
        .unsqueeze(1)
        .expand(n_tokens, top_k, d_model)
        .reshape(n_tokens * top_k, 1, d_model)
    )
    gate_up = torch.bmm(x_rep, gate_up_w.transpose(1, 2)).squeeze(1)
    activated = experts_mod._apply_gate(gate_up)
    down = torch.bmm(activated.to(dtype=down_w.dtype).unsqueeze(1), down_w.transpose(1, 2)).squeeze(1)

    flat_weights = top_k_weights.reshape(n_tokens * top_k, 1).float() * valid.unsqueeze(1).float()
    out_fp32 = (down.float() * flat_weights).view(n_tokens, top_k, d_model).sum(dim=1)
    return out_fp32.to(dtype=hidden_states.dtype).reshape(orig_shape)


def inkling_experts_grouped_mm_forward(
    experts_mod: nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Sync-free `argsort + histc.cumsum + torch._grouped_mm` expert forward (`0` HBM weight copies, `0` `.nonzero()`)."""
    orig_shape = hidden_states.shape
    d_model = int(orig_shape[-1])
    x_2d = hidden_states.reshape(-1, d_model)
    n_tokens = int(x_2d.shape[0])
    top_k = int(top_k_index.shape[-1]) if top_k_index.ndim >= 2 else int(top_k_index.numel())
    if n_tokens == 0 or top_k == 0:
        return torch.zeros_like(hidden_states)

    gate_up_proj = experts_mod.gate_up_proj
    down_proj = experts_mod.down_proj
    if gate_up_proj.data_ptr() % 16 != 0:
        gate_up_proj = gate_up_proj.clone()
    if down_proj.data_ptr() % 16 != 0:
        down_proj = down_proj.clone()
    num_experts = int(getattr(experts_mod, "num_experts", gate_up_proj.shape[0]))
    total_assign = n_tokens * top_k
    flat_idx = top_k_index.reshape(-1).long()
    valid = (flat_idx >= 0) & (flat_idx < num_experts)
    safe_idx = torch.where(valid, flat_idx, torch.zeros_like(flat_idx))

    perm = torch.argsort(safe_idx)
    sorted_tok_ids = torch.div(perm, top_k, rounding_mode="floor")

    if num_experts == 1:
        offs = torch.full((1,), total_assign, dtype=torch.int32, device=x_2d.device)
    else:
        counts = torch.histc(safe_idx.float(), bins=num_experts, min=0.0, max=float(num_experts - 1)).round()
        offs = counts.to(dtype=torch.int32).cumsum(0, dtype=torch.int32)

    x_sorted = x_2d.to(dtype=gate_up_proj.dtype).index_select(0, sorted_tok_ids)
    gate_up_sorted = torch._grouped_mm(x_sorted, gate_up_proj.transpose(-2, -1), offs=offs)
    act_sorted = experts_mod._apply_gate(gate_up_sorted)
    down_sorted = torch._grouped_mm(act_sorted.to(dtype=down_proj.dtype), down_proj.transpose(-2, -1), offs=offs)

    sorted_weights = (top_k_weights.reshape(-1).float() * valid.float()).index_select(0, perm).unsqueeze(-1)
    weighted_sorted = down_sorted.float() * sorted_weights

    out_fp32 = torch.zeros((n_tokens, d_model), dtype=torch.float32, device=x_2d.device)
    out_fp32.index_add_(0, sorted_tok_ids, weighted_sorted)
    return out_fp32.to(dtype=hidden_states.dtype).reshape(orig_shape)


class ExpertsSyncFreePatchHandle:
    """Reversible handle patching `Inkling2LoopExperts.forward` across all layers of an `Inkling2LoopTextModel`."""

    def __init__(
        self,
        patched_entries: list[tuple[nn.Module, bool, Any]],
        mode: str,
        bmm_max_tokens: int,
        *,
        owner_text_model: nn.Module | None = None,
    ) -> None:
        self._patched_entries = patched_entries
        self.mode = mode
        self.bmm_max_tokens = bmm_max_tokens
        self._owner_text_model = owner_text_model
        self._active = True

    @property
    def is_patched(self) -> bool:
        return self._active

    @property
    def num_patched_layers(self) -> int:
        return len(self._patched_entries)

    def unpatch(self) -> None:
        if not self._active:
            return
        while self._patched_entries:
            experts_mod, had_instance_attr, prev_forward = self._patched_entries.pop()
            if had_instance_attr:
                experts_mod.__dict__["forward"] = prev_forward
            else:
                experts_mod.__dict__.pop("forward", None)
            if hasattr(experts_mod, "_portia_sync_free_patched"):
                delattr(experts_mod, "_portia_sync_free_patched")
        owner = self._owner_text_model
        if owner is not None and getattr(owner, "_portia_sync_free_handle", None) is self:
            delattr(owner, "_portia_sync_free_handle")
        self._active = False

    def __enter__(self) -> ExpertsSyncFreePatchHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unpatch()


def patch_inkling_experts_sync_free(
    model_or_text_model: Any,
    *,
    mode: str = "auto",
    bmm_max_tokens: int = 0,
) -> ExpertsSyncFreePatchHandle:
    """Patch all `Inkling2LoopExperts` modules on `model_or_text_model` to eliminate `.nonzero()` / `torch.where` syncs,
    returning the active `ExpertsSyncFreePatchHandle` cleanly without double-patching."""
    if mode not in ("auto", "bmm", "grouped_mm"):
        raise ValueError(f"Unsupported sync-free expert mode {mode!r}; expected 'auto', 'bmm', or 'grouped_mm'")
    bmm_cap = max(0, int(bmm_max_tokens))
    backbone = unwrap_inkling_text_backbone(model_or_text_model)
    text_model = backbone.text_model

    existing = getattr(text_model, "_portia_sync_free_handle", None)
    if isinstance(existing, ExpertsSyncFreePatchHandle) and existing.is_patched:
        if existing.mode == mode and existing.bmm_max_tokens == bmm_cap:
            return ExpertsSyncFreePatchHandle([], mode=mode, bmm_max_tokens=bmm_cap)
        existing.unpatch()

    patched_entries: list[tuple[nn.Module, bool, Any]] = []

    def _make_bound_forward(exp_mod: nn.Module) -> Callable[..., torch.Tensor]:
        def _patched_forward(
            self_exp: nn.Module,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            if mode == "bmm":
                return inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            if mode == "grouped_mm":
                return inkling_experts_grouped_mm_forward(self_exp, hidden_states, top_k_index, top_k_weights)

            n_tokens = int(hidden_states.numel() // max(1, int(hidden_states.shape[-1])))
            if n_tokens <= bmm_cap or not hasattr(torch, "_grouped_mm"):
                return inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)

            dev = hidden_states.device
            gu_ref = self_exp.gate_up_proj
            dn_ref = self_exp.down_proj
            w_dtype = gu_ref.dtype
            aligned_16 = (
                gu_ref.data_ptr() % 16 == 0
                and dn_ref.data_ptr() % 16 == 0
                and (int(gu_ref.shape[-1]) * gu_ref.element_size()) % 16 == 0
                and (int(dn_ref.shape[-1]) * dn_ref.element_size()) % 16 == 0
            )
            if not aligned_16:
                return inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            if dev.type == "cuda":
                if w_dtype in (torch.bfloat16, torch.float16) and _cuda_sm_major(dev) >= 8:
                    return inkling_experts_grouped_mm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
                return inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            if w_dtype in (torch.bfloat16, torch.float32):
                return inkling_experts_grouped_mm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            return inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)

        return MethodType(_patched_forward, exp_mod)

    for layer in getattr(text_model, "layers", ()) or ():
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if experts is None:
            continue
        if getattr(experts, "_portia_sync_free_patched", False):
            continue
        gu = getattr(experts, "gate_up_proj", None)
        dn = getattr(experts, "down_proj", None)
        if not (
            isinstance(gu, torch.Tensor)
            and gu.ndim == 3
            and isinstance(dn, torch.Tensor)
            and dn.ndim == 3
            and hasattr(experts, "_apply_gate")
        ):
            continue
        had_attr = "forward" in experts.__dict__
        prev_fwd = experts.__dict__.get("forward")
        experts.__dict__["forward"] = _make_bound_forward(experts)
        experts._portia_sync_free_patched = True  # type: ignore[attr-defined]
        patched_entries.append((experts, had_attr, prev_fwd))

    handle = ExpertsSyncFreePatchHandle(
        patched_entries,
        mode=mode,
        bmm_max_tokens=bmm_cap,
        owner_text_model=text_model,
    )
    text_model._portia_sync_free_handle = handle  # type: ignore[attr-defined]
    if model_or_text_model is not text_model:
        try:
            model_or_text_model._portia_sync_free_handle = handle
        except Exception:
            pass
    return handle


def clamp_blas_threads_to_one() -> None:
    """Clamp `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1` to prevent host CPU thread storms."""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env_key] = "1"
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


_WARNED_MISSING_CAUSAL_CONV1D: bool = False


def verify_cuda_causal_conv1d(
    *,
    fail_closed: bool | None = None,
    device: str | torch.device | None = None,
) -> bool:
    """Verify native CUDA `causal_conv1d` extension is active (`fail-closed` on SM >= 8.0 when `auto` or `1`;
    exact PyTorch `F.conv1d` path on Turing SM < 8.0 or CPU without per-call warning spam)."""
    global _WARNED_MISSING_CAUSAL_CONV1D
    has_wheel = importlib.util.find_spec("causal_conv1d") is not None
    has_fn = False
    if has_wheel:
        try:
            from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

            fn = getattr(m_ink, "causal_conv1d_fn", None)
            mod_name = str(getattr(fn, "__module__", ""))
            has_fn = callable(fn) and (
                mod_name.startswith("causal_conv1d") or bool(getattr(fn, "_portia_dtype_guarded", False))
            )
        except Exception:
            has_fn = False
    if has_wheel and has_fn:
        return True

    if device is not None and str(device).strip():
        dev = torch.device(str(device).strip())
    elif getattr(torch, "cuda", None) and torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    sm_major = _cuda_sm_major(dev) if dev.type == "cuda" else 0

    env_raw = os.environ.get("PORTIA_REQUIRE_CAUSAL_CONV1D", "").strip().lower()
    if fail_closed is not None:
        must_fail = bool(fail_closed)
    elif env_raw in ("1", "true", "yes", "on"):
        must_fail = True
    elif env_raw in ("0", "false", "no", "off"):
        must_fail = False
    else:
        must_fail = dev.type == "cuda" and sm_major >= 8

    msg = (
        "Native CUDA `causal_conv1d` kernel is not installed; `Inkling2Loop` ShortConv on CUDA SM >= 8.0 requires "
        "`causal_conv1d` for production throughput (`PORTIA_REQUIRE_CAUSAL_CONV1D=1|auto|0`)."
    )
    if must_fail:
        raise RuntimeError(msg)
    if dev.type == "cuda" and sm_major >= 8 and not _WARNED_MISSING_CAUSAL_CONV1D:
        _WARNED_MISSING_CAUSAL_CONV1D = True
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return False


def load_inkling_text_checkpoint(
    checkpoint_dir: Path | str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    local_files_only: bool | None = None,
    require_causal_conv1d: bool | None = None,
) -> tuple[Any, Any, str | None]:
    """Load text-only `Inkling2LoopForCausalLM` (skipping unused `vision_tower` weights on VLM configs)
    with `accelerate` meta-device GPU dispatch (`device_map={"": resolved_dev}`), sync-free MoE patching,
    BLAS thread clamping (`=1`), CUDA `causal_conv1d` verification, and fast `AutoTokenizer` resolution."""
    clamp_blas_threads_to_one()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from transformers.utils.hub import cached_file

    transformers.utils.logging.set_verbosity_error()
    _set_hf_download_progress(False, transformers)

    requested = str(checkpoint_dir).strip()
    if not requested:
        raise ValueError("checkpoint_dir must be non-empty")

    if device is not None and str(device).strip():
        resolved_dev = str(device).strip()
    else:
        env_dev = os.environ.get("PORTIA_DEVICE", "").strip().lower()
        if env_dev in ("cpu", "mps") or env_dev.startswith("cuda"):
            resolved_dev = env_dev
        else:
            use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
            resolved_dev = "cuda:0" if use_cuda else "cpu"

    is_cuda = resolved_dev.startswith("cuda")
    dm_dev = "cuda:0" if resolved_dev == "cuda" else resolved_dev
    if is_cuda:
        verify_cuda_causal_conv1d(fail_closed=require_causal_conv1d, device=dm_dev)
        torch.set_float32_matmul_precision("high")

    if dtype is not None:
        eff_dtype: torch.dtype | None = dtype
    elif os.environ.get("PORTIA_DTYPE", "").strip():
        eff_dtype = _resolve_startup_load_dtype(torch)
    elif is_cuda:
        eff_dtype = torch.bfloat16
    else:
        eff_dtype = None

    cand_path = Path(requested)
    attempts: list[tuple[str, bool]] = []
    if cand_path.exists():
        if (cand_path / "snapshots").is_dir():
            snap_dir = _resolve_hf_repo_cache(cand_path)
            local_target = snap_dir if snap_dir is not None else str(cand_path.resolve())
        elif cand_path.name == "snapshots" and cand_path.is_dir():
            snap_dir = _resolve_hf_repo_cache(cand_path.parent)
            local_target = snap_dir if snap_dir is not None else str(cand_path.resolve())
        elif cand_path.is_file():
            local_target = str(cand_path.parent.resolve())
        else:
            local_target = str(cand_path.resolve())
        eff_local = True if local_files_only is None else bool(local_files_only)
        attempts.append((local_target, eff_local))
    else:
        resolved_hint: str | None = None
        try:
            ckpt_spec = resolve_local_or_hf_checkpoint(requested, allow_remote_download=False)
            resolved_hint = str(ckpt_spec.resolved_dir)
        except FileNotFoundError:
            resolved_hint = None

        if local_files_only is True:
            attempts.append((resolved_hint or requested, True))
        elif local_files_only is False:
            if resolved_hint is not None:
                attempts.append((resolved_hint, True))
            attempts.append((requested, False))
        else:
            attempts.append((resolved_hint or requested, True))
            attempts.append((requested, False))

    last_exc: Exception | None = None
    for idx, (target_id, only_local) in enumerate(attempts):
        is_last_attempt = idx == len(attempts) - 1
        if not only_local:
            sys.stderr.write(
                f"[portia-worker] Downloading {requested} to HuggingFace cache (first-time setup)...\n"
            )
            sys.stderr.flush()
            _set_hf_download_progress(True, transformers)
        try:
            target_path = Path(target_id)
            if target_path.is_dir():
                cfg_dir = target_path.resolve()
            else:
                cfg_file = cached_file(target_id, "config.json", local_files_only=only_local)
                if cfg_file is None:
                    raise FileNotFoundError(f"Unable to resolve config.json for {target_id!r}")
                cfg_dir = Path(cfg_file).resolve().parent

            auto_cfg = AutoConfig.from_pretrained(str(cfg_dir), local_files_only=True)
            loaded_revision: str | None = (
                cfg_dir.name
                if cfg_dir.parent.name == "snapshots"
                else getattr(auto_cfg, "_commit_hash", None)
            )
            is_local_dir = target_path.is_dir()

            model_kwargs: dict[str, Any] = {
                "local_files_only": only_local,
                "low_cpu_mem_usage": True,
            }
            if loaded_revision is not None and not is_local_dir:
                model_kwargs["revision"] = loaded_revision
            if eff_dtype is not None:
                model_kwargs["dtype"] = eff_dtype
            if is_cuda:
                model_kwargs["device_map"] = {"": dm_dev}

            from .lazy_experts import (
                mount_lazy_compressed_experts,
                should_enable_lazy_experts,
                suppress_eager_inkling_expert_allocation,
            )

            text_cfg = getattr(auto_cfg, "text_config", None)
            is_inkling_loop_arch = (
                text_cfg is not None
                or isinstance(auto_cfg, Inkling2LoopTextConfig)
                or getattr(auto_cfg, "model_type", "") == "inkling2_loop_text"
            )
            eff_target_dev = dm_dev if is_cuda else resolved_dev
            if (
                is_inkling_loop_arch
                and not is_local_dir
                and not any(cfg_dir.glob("*.safetensors"))
                and os.environ.get("PORTIA_LAZY_EXPERTS", "").strip().lower() not in ("0", "false", "no", "off")
            ):
                from huggingface_hub import snapshot_download

                snap_kwargs: dict[str, Any] = {
                    "local_files_only": only_local,
                    "allow_patterns": ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
                }
                if loaded_revision is not None:
                    snap_kwargs["revision"] = loaded_revision
                cfg_dir = Path(snapshot_download(str(target_id), **snap_kwargs)).resolve()

            use_lazy_experts = is_inkling_loop_arch and should_enable_lazy_experts(
                cfg_dir, device=eff_target_dev
            )

            def _invoke_loader() -> Any:
                if text_cfg is not None:
                    vlm_key_mapping = {
                        r"^model\.language_model\.embed_tokens\.embed_norm\.": "model.embed_norm.",
                        r"^model\.language_model\.(.*\.(?:convolution|sconv)\.weight_proj)\.weight$": r"model.\1",
                        r"^model\.language_model\.": "model.",
                    }
                    return _load_causal_lm_checked(
                        Inkling2LoopForCausalLM,
                        str(cfg_dir if use_lazy_experts else target_id),
                        config=text_cfg,
                        key_mapping=vlm_key_mapping,
                        **model_kwargs,
                    )
                if isinstance(auto_cfg, Inkling2LoopTextConfig) or getattr(auto_cfg, "model_type", "") == "inkling2_loop_text":
                    return _load_causal_lm_checked(
                        Inkling2LoopForCausalLM,
                        str(cfg_dir if use_lazy_experts else target_id),
                        config=auto_cfg,
                        **model_kwargs,
                    )
                return _load_causal_lm_checked(
                    AutoModelForCausalLM,
                    str(target_id),
                    config=auto_cfg,
                    **model_kwargs,
                )

            if use_lazy_experts:
                with suppress_eager_inkling_expert_allocation():
                    model = _invoke_loader()
                mount_lazy_compressed_experts(
                    model,
                    cfg_dir,
                    device=eff_target_dev,
                    dtype=eff_dtype,
                )
                if not is_cuda:
                    model = model.to(resolved_dev)
            else:
                model = _invoke_loader()
                if not is_cuda:
                    model = model.to(resolved_dev)
            model.eval()
            patch_inkling_experts_sync_free(model)

            tok_kwargs: dict[str, Any] = {"local_files_only": only_local}
            if loaded_revision is not None and not is_local_dir:
                tok_kwargs["revision"] = loaded_revision
            tokenizer = AutoTokenizer.from_pretrained(str(target_id), **tok_kwargs)
            return model, tokenizer, loaded_revision
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if is_last_attempt:
                raise
        finally:
            if not only_local:
                _set_hf_download_progress(False, transformers)

    assert last_exc is not None
    raise last_exc


class _BoundedSlidingLayer(LinearAttentionAndSlidingWindowAttentionLayer):
    """Sliding-window + ShortConv cache layer that clones `keys` / `values` to contiguous
    `[B, H_kv, <= sliding_window, D_h]` storage whenever `not record_past and full_keys.shape[-2] > sliding_window`,
    eliminating the `5x` `[32k, D]` prefill `UntypedStorage` retention leak across `40` SWA visits (`A2 P0-5`)."""

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_key_states, full_value_states = super().update(key_states, value_states, *args, **kwargs)
        if not self.record_past and int(full_key_states.shape[-2]) > int(self.sliding_window):
            self.keys = self.keys.contiguous().clone()
            self.values = self.values.contiguous().clone()
        return full_key_states, full_value_states


def prepare_sync_free_inkling_cache(
    text_config: Any,
    *,
    device: torch.device | str | None = None,
) -> Any:
    """Create a `48`-visit `DynamicCache` with `_BoundedSlidingLayer`, `record_past=False`, and device-resident sliding window."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=text_config)
    upgrade_inkling_cache_inplace(cache, text_config, device=device)
    return cache


def upgrade_inkling_cache_inplace(
    cache: Any,
    text_config: Any,
    *,
    device: torch.device | str | None = None,
) -> Any:
    """Ensure `cache.layers` has all `48` loop-pass slots, `_BoundedSlidingLayer` storage cap, `record_past=False`,
    and sync-free `_sliding_window_tensor`."""
    if cache is None or not hasattr(cache, "layers"):
        return cache

    n_layers = int(text_config.num_hidden_layers)
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    loop_passes = int(text_config.loop_num_passes)
    if len(cache.layers) == n_layers and loop_passes > 1:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (loop_passes - 1)]

    dev = torch.device(device) if device is not None else None
    for layer in cache.layers:
        if isinstance(layer, LinearAttentionAndSlidingWindowAttentionLayer) and not isinstance(
            layer, _BoundedSlidingLayer
        ):
            layer.__class__ = _BoundedSlidingLayer
        if hasattr(layer, "record_past"):
            layer.record_past = False
        if isinstance(layer, _BoundedSlidingLayer) and getattr(layer, "is_initialized", False) and not layer.record_past:
            keys_t = getattr(layer, "keys", None)
            vals_t = getattr(layer, "values", None)
            if isinstance(keys_t, torch.Tensor) and keys_t.ndim == 4 and keys_t.numel() > 0:
                cap_bytes = (
                    int(keys_t.shape[0])
                    * int(keys_t.shape[1])
                    * int(layer.sliding_window)
                    * int(keys_t.shape[3])
                    * keys_t.element_size()
                )
                if keys_t.untyped_storage().nbytes() > cap_bytes:
                    layer.keys = keys_t.contiguous().clone()
                    if isinstance(vals_t, torch.Tensor):
                        layer.values = vals_t.contiguous().clone()
        if (
            dev is not None
            and hasattr(layer, "_sliding_window_tensor")
            and isinstance(layer._sliding_window_tensor, torch.Tensor)
            and layer._sliding_window_tensor.device != dev
        ):
            layer._sliding_window_tensor = torch.full(
                (),
                int(layer.sliding_window),
                dtype=torch.long,
                device=dev,
            )
    return cache


@dataclass(slots=True)
class VisitCallContext:
    """Per-visit execution context passed to custom `layer_executor` implementations."""

    visit_idx: int
    layer_idx: int
    pass_idx: int
    cache_layer_idx: int
    cache_offset: int
    decoder_layer: nn.Module
    hidden_states: torch.Tensor
    block_states: torch.Tensor
    messages: torch.Tensor | None
    position_ids: torch.Tensor
    position_embeddings: Any
    attention_mask: torch.Tensor | None
    relative_distance: torch.Tensor | None
    conv_mask: torch.Tensor | None
    cache: Any
    post_mlp_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    capture_router: bool = False


@dataclass(slots=True)
class LayerVisitResult:
    """Output returned by `layer_executor` or `execute_visit_subblocks` for a single visit."""

    hidden_states: torch.Tensor
    block_states: torch.Tensor | None = None
    mlp_in: torch.Tensor | None = None
    h_m_pre: torch.Tensor | None = None
    attn_conv: torch.Tensor | None = None
    post_mlp: torch.Tensor | None = None
    q_in: torch.Tensor | None = None
    k_in: torch.Tensor | None = None
    v_in: torch.Tensor | None = None
    router_indices: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    msg_gate_norms: torch.Tensor | None = None
    aux: Any = None


@dataclass(slots=True)
class VisitStepTrace:
    """Rich zero-hook visit telemetry exposed to `visit_observer(visit_idx, resid_post, trace)`."""

    visit_idx: int
    layer_idx: int
    pass_idx: int
    cache_layer_idx: int
    cache_offset: int
    block_states_before: torch.Tensor
    block_states_after: torch.Tensor
    messages: torch.Tensor | None
    position_ids: torch.Tensor
    mlp_in: torch.Tensor | None = None
    h_m_pre: torch.Tensor | None = None
    attn_conv: torch.Tensor | None = None
    post_mlp: torch.Tensor | None = None
    q_in: torch.Tensor | None = None
    k_in: torch.Tensor | None = None
    v_in: torch.Tensor | None = None
    router_indices: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    msg_gate_norms: torch.Tensor | None = None
    aux: Any = None


@dataclass(slots=True)
class LoopPassOutput:
    """Result of `run_48_visit_pass`."""

    last_hidden_state: torch.Tensor
    logits: torch.Tensor | None
    cache: Any
    coda_block4_norm_input: torch.Tensor | None = None


def execute_visit_subblocks(
    ctx: VisitCallContext,
    *,
    attn_and_post_conv_fn: Callable[[VisitCallContext, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
    post_mlp_conv_fn: Callable[[VisitCallContext, torch.Tensor], torch.Tensor] | None = None,
    post_mlp_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    capture_router: bool = False,
    capture_message_gate_norms: bool = False,
) -> LayerVisitResult:
    """Execute one `Inkling2Loop` visit using canonical `BlockAttnRes` + `MessageGate` + `MoE` sub-steps.

    Custom attention/cache backends (`SharedPrefixRadixBranchCache`, `InklingCompiledDecodeKernels`,
    `SelectiveGlobalRefresh`) supply `attn_and_post_conv_fn` and `post_mlp_conv_fn` without duplicating
    `BlockAttentionResidual`, `MessageGate`, `RMSNorm`, or `SparseMoeBlock`.
    """
    lyr = ctx.decoder_layer
    h_in = ctx.hidden_states
    b_states = ctx.block_states
    messages = ctx.messages
    dtype = h_in.dtype
    block_residual = h_in
    mlp_message: torch.Tensor | None = None
    msg_norms: torch.Tensor | None = None
    s_len = int(h_in.shape[1])

    if lyr.attention_type == "sliding_attention":
        h_attn = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
        if messages is None:
            q_in = k_in = v_in = lyr.input_layernorm(h_attn).to(dtype)
            if capture_message_gate_norms:
                msg_norms = torch.zeros((s_len, 4), dtype=torch.float32, device=h_in.device)
        else:
            qm, km, vm, mlp_message = messages.unbind(-2)
            qg = lyr.q_message_gate(h_attn, qm)
            kg = lyr.k_message_gate(h_attn, km)
            vg = lyr.v_message_gate(h_attn, vm)
            if capture_message_gate_norms:
                msg_norms = torch.stack(
                    [
                        (qg.detach().float() - h_attn.detach().float()).norm(dim=-1)[0],
                        (kg.detach().float() - h_attn.detach().float()).norm(dim=-1)[0],
                        (vg.detach().float() - h_attn.detach().float()).norm(dim=-1)[0],
                        torch.zeros((s_len,), dtype=torch.float32, device=h_in.device),
                    ],
                    dim=-1,
                )
            q_in = lyr.input_layernorm(qg).to(dtype)
            k_in = lyr.input_layernorm(kg).to(dtype)
            v_in = lyr.input_layernorm(vg).to(dtype)
    else:
        if lyr.attention_input is None:
            qh = kh = vh = h_in
        else:
            qh, kh, vh = lyr.attention_input(b_states, h_in)
        if messages is None:
            if capture_message_gate_norms:
                msg_norms = torch.zeros((s_len, 4), dtype=torch.float32, device=h_in.device)
        else:
            qm, km, vm, mlp_message = messages.unbind(-2)
            qg = lyr.q_message_gate(qh, qm)
            kg = lyr.k_message_gate(kh, km)
            vg = lyr.v_message_gate(vh, vm)
            if capture_message_gate_norms:
                msg_norms = torch.stack(
                    [
                        (qg.detach().float() - qh.detach().float()).norm(dim=-1)[0],
                        (kg.detach().float() - kh.detach().float()).norm(dim=-1)[0],
                        (vg.detach().float() - vh.detach().float()).norm(dim=-1)[0],
                        torch.zeros((s_len,), dtype=torch.float32, device=h_in.device),
                    ],
                    dim=-1,
                )
            qh, kh, vh = qg, kg, vg
        q_in = lyr.q_input_layernorm(qh).to(dtype)
        k_in = lyr.k_input_layernorm(kh).to(dtype)
        v_in = lyr.v_input_layernorm(vh).to(dtype)

    if attn_and_post_conv_fn is not None:
        attn_conv = attn_and_post_conv_fn(ctx, q_in, k_in, v_in)
    else:
        attn_out, _ = lyr.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=ctx.attention_mask,
            relative_distance=ctx.relative_distance,
            conv_mask=ctx.conv_mask,
            cache=ctx.cache,
            cache_offset=ctx.cache_offset,
            position_ids=ctx.position_ids,
        )
        attn_conv = lyr.post_attention_convolution(
            attn_out,
            cache=ctx.cache,
            conv_mask=ctx.conv_mask,
            cache_offset=ctx.cache_offset,
        )

    residual = h_m = attn_conv.float()
    if lyr.is_block_boundary:
        next_block_states = torch.cat([b_states.to(h_in.device), block_residual.unsqueeze(-2)], dim=-2)
    else:
        next_block_states = b_states
        residual = h_m = block_residual.float() + h_m

    h_m_pre = lyr.mlp_input(next_block_states, h_m)[0]
    if mlp_message is not None:
        h_m_gated = lyr.mlp_message_gate(h_m_pre, mlp_message)
        if msg_norms is not None:
            msg_norms[:, 3] = (h_m_gated.detach().float() - h_m_pre.detach().float()).norm(dim=-1)[0]
        h_m_pre = h_m_gated
    mlp_in = lyr.post_attention_layernorm(h_m_pre).to(dtype)

    router_indices: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None
    if capture_router or ctx.capture_router:
        d_model = int(mlp_in.shape[-1])
        flat_z = mlp_in.reshape(-1, d_model)
        _, router_weights, router_indices = lyr.mlp.gate(flat_z)
        mlp_raw = lyr.mlp.experts(flat_z, router_indices, router_weights).reshape_as(mlp_in)
    else:
        mlp_raw = lyr.mlp(mlp_in)

    if post_mlp_conv_fn is not None:
        post_mlp = post_mlp_conv_fn(ctx, mlp_raw)
    else:
        post_mlp = lyr.post_mlp_convolution(
            mlp_raw,
            cache=ctx.cache,
            conv_mask=ctx.conv_mask,
            cache_offset=ctx.cache_offset,
        )

    eff_post_mlp_hook = post_mlp_hook if post_mlp_hook is not None else ctx.post_mlp_hook
    if eff_post_mlp_hook is not None:
        post_mlp = eff_post_mlp_hook(ctx.visit_idx, ctx.layer_idx, post_mlp, mlp_in)

    resid_post = (residual + post_mlp).to(dtype)
    return LayerVisitResult(
        hidden_states=resid_post,
        block_states=next_block_states,
        mlp_in=mlp_in,
        h_m_pre=h_m_pre,
        attn_conv=attn_conv,
        post_mlp=post_mlp,
        q_in=q_in,
        k_in=k_in,
        v_in=v_in,
        router_indices=router_indices,
        router_weights=router_weights,
        msg_gate_norms=msg_norms,
    )


def walk_48_visit_recurrence(
    text_model: nn.Module,
    text_config: Any,
    inputs_embeds: torch.Tensor,
    step_visit_fn: Callable[
        [
            int,
            int,
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            tuple[torch.Tensor, torch.Tensor, int] | None,
        ],
        tuple[torch.Tensor, torch.Tensor],
    ],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single canonical `4`-subblock `prelude -> pass0 -> middle_passes(message_input) -> coda` walker."""
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    n_layers = int(text_config.num_hidden_layers)
    num_passes = int(text_config.loop_num_passes)

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    visit_cursor = 0

    for layer_idx in range(loop_start):
        hidden_states, block_states = step_visit_fn(
            visit_cursor, layer_idx, 0, hidden_states, block_states, None, None
        )
        visit_cursor += 1

    pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
    num_pre_loop_blocks = int(pre_loop_block_states.shape[-2])

    for layer_idx in range(loop_start, loop_end):
        hidden_states, block_states = step_visit_fn(
            visit_cursor, layer_idx, 0, hidden_states, block_states, None, None
        )
        visit_cursor += 1

    for pass_idx in range(1, num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        for loop_layer_idx, layer_idx in enumerate(range(loop_start, loop_end)):
            messages = text_model.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            hidden_states, block_states = step_visit_fn(
                visit_cursor,
                layer_idx,
                pass_idx,
                hidden_states,
                block_states,
                messages,
                (previous_block_states, previous_hidden_states, loop_layer_idx),
            )
            visit_cursor += 1

    for layer_idx in range(loop_end, n_layers):
        hidden_states, block_states = step_visit_fn(
            visit_cursor, layer_idx, 0, hidden_states, block_states, None, None
        )
        visit_cursor += 1

    return hidden_states, block_states


def run_48_visit_pass(
    model_or_backbone: Any,
    input_ids: torch.LongTensor | None = None,
    *,
    inputs_embeds: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None = None,
    cache: Any = None,
    use_cache: bool = False,
    logits_to_keep: int | torch.Tensor = 0,
    return_logits: bool | None = None,
    capture_coda_norm_input: bool = False,
    slice_final_to_keep: bool = False,
    layer_executor: Callable[[VisitCallContext], LayerVisitResult | torch.Tensor] | None = None,
    post_mlp_hook: Callable[[int, int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    visit41_resid_post_hook: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    visit_observer: Callable[[int, torch.Tensor, VisitStepTrace], None] | None = None,
    visit_resid_intervention: Callable[[int, int, int, torch.Tensor], torch.Tensor] | None = None,
    embed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    unembed_overlay_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    capture_router_in_observer: bool = False,
    build_hf_masks: bool | None = None,
    topology: RecurrentLoopTopology | None = None,
    prefill_chunk_size: int = 2048,
) -> LoopPassOutput:
    """Execute one canonical `48`-visit `Inkling2Loop` forward pass (`< 1e-6` `fp32` parity with HF `forward`)."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds")

    backbone = unwrap_inkling_text_backbone(model_or_backbone)
    text_model = backbone.text_model
    text_config = backbone.text_config
    topo = topology if topology is not None else RecurrentLoopTopology.from_text_config(text_config)

    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = lookup_inkling_inputs_embeds(
            text_model,
            input_ids,
            embed_overlay_fn=embed_overlay_fn,
        )

    dev = inputs_embeds.device
    seq_len = int(inputs_embeds.shape[1])

    if use_cache and cache is None:
        cache = prepare_sync_free_inkling_cache(text_config, device=dev)
    elif cache is not None and hasattr(cache, "layers"):
        upgrade_inkling_cache_inplace(cache, text_config, device=dev)

    chunk_sz = int(prefill_chunk_size) if prefill_chunk_size is not None else 0
    if (
        cache is not None
        and chunk_sz > 0
        and seq_len > chunk_sz
        and visit_observer is None
        and visit_resid_intervention is None
        and layer_executor is None
        and post_mlp_hook is None
        and visit41_resid_post_hook is None
        and not isinstance(attention_mask, dict)
    ):
        past_base = int(cache.get_seq_length()) if hasattr(cache, "get_seq_length") else 0
        want_logits = (backbone.lm_head is not None) if return_logits is None else bool(return_logits)
        tail_only = (
            slice_final_to_keep
            and not capture_coda_norm_input
            and isinstance(logits_to_keep, int)
            and logits_to_keep > 0
        )
        keep_from = max(0, seq_len - int(logits_to_keep)) if tail_only else 0

        lhs_chunks: list[torch.Tensor] = []
        coda_chunks: list[torch.Tensor] = []
        for c_lo in range(0, seq_len, chunk_sz):
            c_hi = min(seq_len, c_lo + chunk_sz)
            c_pos = position_ids[:, c_lo:c_hi] if position_ids is not None else None
            c_mask = (
                attention_mask[:, : past_base + c_hi]
                if isinstance(attention_mask, torch.Tensor)
                else None
            )
            need_chunk_lhs = c_hi > keep_from
            c_out = run_48_visit_pass(
                backbone,
                inputs_embeds=inputs_embeds[:, c_lo:c_hi, :],
                position_ids=c_pos,
                attention_mask=c_mask,
                cache=cache,
                use_cache=True,
                logits_to_keep=0,
                return_logits=False,
                capture_coda_norm_input=capture_coda_norm_input,
                slice_final_to_keep=False,
                build_hf_masks=build_hf_masks,
                topology=topo,
                prefill_chunk_size=0,
            )
            if need_chunk_lhs:
                lhs_chunks.append(c_out.last_hidden_state)
            if capture_coda_norm_input and c_out.coda_block4_norm_input is not None:
                coda_chunks.append(c_out.coda_block4_norm_input)

        cat_lhs = torch.cat(lhs_chunks, dim=1)
        if tail_only:
            last_hidden_state = cat_lhs[:, -int(logits_to_keep) :, :]
            sliced_for_logits = last_hidden_state
            coda_out = None
        else:
            last_hidden_state = cat_lhs
            coda_out = torch.cat(coda_chunks, dim=1) if capture_coda_norm_input else None
            if isinstance(logits_to_keep, int):
                sliced_for_logits = (
                    last_hidden_state[:, -logits_to_keep:, :]
                    if logits_to_keep > 0
                    else last_hidden_state
                )
            else:
                sliced_for_logits = last_hidden_state.index_select(
                    1, logits_to_keep.to(last_hidden_state.device)
                )

        if want_logits:
            t_proj = int(sliced_for_logits.shape[1])
            if t_proj <= chunk_sz:
                logits = backbone.project_logits(sliced_for_logits, unembed_overlay_fn=unembed_overlay_fn)
            else:
                logits = torch.cat(
                    [
                        backbone.project_logits(
                            sliced_for_logits[:, p_lo : p_lo + chunk_sz, :],
                            unembed_overlay_fn=unembed_overlay_fn,
                        )
                        for p_lo in range(0, t_proj, chunk_sz)
                    ],
                    dim=1,
                )
        else:
            logits = None

        return LoopPassOutput(
            last_hidden_state=last_hidden_state,
            logits=logits,
            cache=cache,
            coda_block4_norm_input=coda_out,
        )

    if position_ids is None:
        if cache is not None and hasattr(cache, "get_position_ids"):
            position_ids = cache.get_position_ids(seq_len, device=dev)
        else:
            past_seen_tokens = int(cache.get_seq_length()) if (cache is not None and hasattr(cache, "get_seq_length")) else 0
            position_ids = (torch.arange(seq_len, device=dev, dtype=torch.long) + past_seen_tokens).unsqueeze(0)

    rotary_emb = getattr(text_model, "rotary_emb", None)
    position_embeddings = rotary_emb(inputs_embeds, position_ids) if rotary_emb is not None else None

    should_build_masks = (layer_executor is None) if build_hf_masks is None else bool(build_hf_masks)
    if isinstance(attention_mask, dict):
        causal_mask_mapping = attention_mask
    elif should_build_masks:
        from transformers.masking_utils import (
            create_causal_mask,
            create_recurrent_attention_mask,
            create_sliding_window_causal_mask,
        )

        mask_kwargs = {
            "config": text_config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
    else:
        causal_mask_mapping = {
            "full_attention": None,
            "sliding_attention": None,
            "linear_attention": None,
        }

    if should_build_masks:
        from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

        relative_distance_mapping: dict[str, torch.Tensor | None] = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }
    else:
        relative_distance_mapping = {
            "full_attention": None,
            "sliding_attention": None,
        }

    need_subblock_trace = (
        post_mlp_hook is not None
        or visit_observer is not None
        or capture_router_in_observer
    )

    def _step_visit(
        visit_idx: int,
        layer_idx: int,
        pass_idx: int,
        h_cur: torch.Tensor,
        b_cur: torch.Tensor,
        messages: torch.Tensor | None = None,
        _msg_src: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decoder_layer = text_model.layers[layer_idx]
        c_idx = visit_to_cache_idx(visit_idx, topo)
        c_offset = c_idx - layer_idx
        attn_type = decoder_layer.attention_type

        ctx = VisitCallContext(
            visit_idx=visit_idx,
            layer_idx=layer_idx,
            pass_idx=pass_idx,
            cache_layer_idx=c_idx,
            cache_offset=c_offset,
            decoder_layer=decoder_layer,
            hidden_states=h_cur,
            block_states=b_cur,
            messages=messages,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping.get(attn_type),
            relative_distance=relative_distance_mapping.get(attn_type),
            conv_mask=causal_mask_mapping.get("linear_attention"),
            cache=cache,
            post_mlp_hook=post_mlp_hook,
            capture_router=capture_router_in_observer,
        )

        if layer_executor is not None:
            raw_res = layer_executor(ctx)
            visit_res = raw_res if isinstance(raw_res, LayerVisitResult) else LayerVisitResult(hidden_states=raw_res)
            if visit_res.block_states is not None:
                b_next = visit_res.block_states
            elif decoder_layer.is_block_boundary:
                b_next = torch.cat([b_cur.to(h_cur.device), h_cur.unsqueeze(-2)], dim=-2)
            else:
                b_next = b_cur
            resid_post = visit_res.hidden_states
        elif need_subblock_trace:
            visit_res = execute_visit_subblocks(
                ctx,
                post_mlp_hook=post_mlp_hook,
                capture_router=capture_router_in_observer,
            )
            resid_post = visit_res.hidden_states
            b_next = visit_res.block_states if visit_res.block_states is not None else b_cur
        else:
            if messages is not None:
                resid_post = decoder_layer(
                    h_cur,
                    b_cur,
                    messages,
                    attention_mask=ctx.attention_mask,
                    relative_distance=ctx.relative_distance,
                    conv_mask=ctx.conv_mask,
                    cache=cache,
                    cache_offset=c_offset,
                    position_ids=position_ids,
                )
            elif c_offset != 0:
                resid_post = decoder_layer(
                    h_cur,
                    b_cur,
                    attention_mask=ctx.attention_mask,
                    relative_distance=ctx.relative_distance,
                    conv_mask=ctx.conv_mask,
                    cache=cache,
                    cache_offset=c_offset,
                    position_ids=position_ids,
                )
            else:
                resid_post = decoder_layer(
                    h_cur,
                    b_cur,
                    attention_mask=ctx.attention_mask,
                    relative_distance=ctx.relative_distance,
                    conv_mask=ctx.conv_mask,
                    cache=cache,
                    position_ids=position_ids,
                )
            if decoder_layer.is_block_boundary:
                b_next = torch.cat([b_cur.to(h_cur.device), h_cur.unsqueeze(-2)], dim=-2)
            else:
                b_next = b_cur
            visit_res = None

        if visit41_resid_post_hook is not None and visit_idx == VISIT_41_COMMITMENT_IDX:
            resid_post = visit41_resid_post_hook(resid_post, visit_idx)
        if visit_resid_intervention is not None:
            resid_post = visit_resid_intervention(visit_idx, layer_idx, pass_idx, resid_post)

        if visit_observer is not None:
            trace = VisitStepTrace(
                visit_idx=visit_idx,
                layer_idx=layer_idx,
                pass_idx=pass_idx,
                cache_layer_idx=c_idx,
                cache_offset=c_offset,
                block_states_before=b_cur,
                block_states_after=b_next,
                messages=messages,
                position_ids=position_ids,
                mlp_in=visit_res.mlp_in if visit_res is not None else None,
                h_m_pre=visit_res.h_m_pre if visit_res is not None else None,
                attn_conv=visit_res.attn_conv if visit_res is not None else None,
                post_mlp=visit_res.post_mlp if visit_res is not None else None,
                q_in=visit_res.q_in if visit_res is not None else None,
                k_in=visit_res.k_in if visit_res is not None else None,
                v_in=visit_res.v_in if visit_res is not None else None,
                router_indices=visit_res.router_indices if visit_res is not None else None,
                router_weights=visit_res.router_weights if visit_res is not None else None,
                msg_gate_norms=visit_res.msg_gate_norms if visit_res is not None else None,
                aux=visit_res.aux if visit_res is not None else None,
            )
            visit_observer(visit_idx, resid_post, trace)

        return resid_post, b_next

    hidden_states, block_states = walk_48_visit_recurrence(
        text_model,
        text_config,
        inputs_embeds,
        _step_visit,
    )

    if (
        slice_final_to_keep
        and not capture_coda_norm_input
        and isinstance(logits_to_keep, int)
        and logits_to_keep > 0
    ):
        coda_norm_input = text_model.final_input(
            block_states[:, -logits_to_keep:, :, :],
            hidden_states[:, -logits_to_keep:, :],
        )[0]
        last_hidden_state = text_model.norm(coda_norm_input).to(inputs_embeds.dtype)
        sliced_for_logits = last_hidden_state
    else:
        coda_norm_input = text_model.final_input(block_states, hidden_states)[0]
        last_hidden_state = text_model.norm(coda_norm_input).to(inputs_embeds.dtype)
        if isinstance(logits_to_keep, int):
            sliced_for_logits = last_hidden_state[:, -logits_to_keep:, :] if logits_to_keep > 0 else last_hidden_state
        else:
            sliced_for_logits = last_hidden_state.index_select(1, logits_to_keep.to(last_hidden_state.device))

    want_logits = (backbone.lm_head is not None) if return_logits is None else bool(return_logits)
    logits = backbone.project_logits(sliced_for_logits, unembed_overlay_fn=unembed_overlay_fn) if want_logits else None

    return LoopPassOutput(
        last_hidden_state=last_hidden_state,
        logits=logits,
        cache=cache,
        coda_block4_norm_input=coda_norm_input if capture_coda_norm_input else None,
    )


__all__ = [
    "AnchorKind",
    "BASE_BANK",
    "ExpertsSyncFreePatchHandle",
    "INKLING_2_MINI_HIDDEN_SIZE",
    "LayerVisitResult",
    "LoopPassOutput",
    "ORIENT_TRUNK_BANK",
    "SpliceRegime",
    "UnwrappedInklingBackbone",
    "VISIT_41_COMMITMENT_IDX",
    "VisitCallContext",
    "VisitStepTrace",
    "_BoundedSlidingLayer",
    "clamp_blas_threads_to_one",
    "execute_visit_subblocks",
    "inkling_experts_bmm_forward",
    "inkling_experts_grouped_mm_forward",
    "load_inkling_text_checkpoint",
    "lookup_inkling_inputs_embeds",
    "patch_inkling_experts_sync_free",
    "prepare_sync_free_inkling_cache",
    "run_48_visit_pass",
    "unwrap_inkling_text_backbone",
    "upgrade_inkling_cache_inplace",
    "verify_cuda_causal_conv1d",
    "walk_48_visit_recurrence",
]
