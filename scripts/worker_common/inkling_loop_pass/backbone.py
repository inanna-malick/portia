from __future__ import annotations

from types import MethodType
import torch.nn.functional as F

from .. import inkling_loop_pass as _pkg
from . import Any, Callable, Iterator, dataclass, nn, torch



VISIT_41_COMMITMENT_IDX: int = 41
_CUDA_SM_MAJOR_CACHE: dict[int, int] = {}


def _cuda_sm_major(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = 0 if device.index is None else int(device.index)
    cached = _pkg._CUDA_SM_MAJOR_CACHE.get(idx)
    if cached is None:
        try:
            major, _ = torch.cuda.get_device_capability(idx)
            cached = int(major)
        except Exception:
            cached = 0
        _pkg._CUDA_SM_MAJOR_CACHE[idx] = cached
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
    if isinstance(model, _pkg.UnwrappedInklingBackbone):
        return model

    lm_head = getattr(model, "lm_head", None) or getattr(getattr(model, "llm", None), "unembed", None)
    logit_softcap = getattr(model, "logit_softcap", None)
    inner = getattr(model, "model", None)
    if lm_head is None and inner is not None and getattr(inner, "llm", None) is not None:
        lm_head = getattr(inner.llm, "unembed", None)

    text_model = _pkg.unwrap_text_backbone(model)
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

    return _pkg.UnwrappedInklingBackbone(
        text_model=text_model,
        lm_head=lm_head,
        text_config=text_config,
        logit_softcap=logit_softcap,
    )


def _resolve_combined_fg_linear(mg: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    fw = mg.forget_gate_proj.weight
    mw = mg.message_gate_proj.weight
    fb = mg.forget_gate_proj.bias
    mb = mg.message_gate_proj.bias
    key = (fw.data_ptr(), fw._version, mw.data_ptr(), mw._version)
    cached = getattr(mg, "_portia_combined_fg_cache", None)
    if cached is not None:
        c_key, comb_w, comb_b, aliased = cached
        if (
            aliased
            and c_key[0] == key[0]
            and c_key[2] == key[2]
            and comb_w.dtype == fw.dtype
            and comb_w.device == fw.device
            and fb is None
            and mb is None
        ):
            if c_key != key:
                mg._portia_combined_fg_cache = (key, comb_w, comb_b, True)  # type: ignore[attr-defined]
            return comb_w, comb_b
        if c_key == key and comb_w.dtype == fw.dtype and comb_w.device == fw.device and fb is None and mb is None:
            return comb_w, comb_b

    d_out = int(fw.shape[0])
    comb_w = torch.cat((fw.detach(), mw.detach()), dim=0).contiguous()
    comb_b: torch.Tensor | None = None
    aliased = False
    if fb is None and mb is None and fw.dtype == mw.dtype and fw.shape == mw.shape and fw.device == mw.device:
        # Point both parameters' `.data` at disjoint `[0..D)` and `[D..2D)` slices of `comb_w`
        # so in-place `.weight.data.add_()` mutations (which bypass `_version`) update `comb_w` live.
        fw.data = comb_w[:d_out]
        mw.data = comb_w[d_out:]
        key = (fw.data_ptr(), fw._version, mw.data_ptr(), mw._version)
        aliased = True
    elif fb is not None or mb is not None:
        z_f = fb.detach() if fb is not None else torch.zeros((d_out,), dtype=comb_w.dtype, device=comb_w.device)
        z_m = mb.detach() if mb is not None else torch.zeros((int(mw.shape[0]),), dtype=comb_w.dtype, device=comb_w.device)
        comb_b = torch.cat((z_f, z_m), dim=0).contiguous()
    mg._portia_combined_fg_cache = (key, comb_w, comb_b, aliased)  # type: ignore[attr-defined]
    return comb_w, comb_b


def _fast_unweighted_rms_norm_forward(self_norm: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    d_dim = int(hidden_states.shape[-1])
    if hidden_states.is_cuda:
        return F.rms_norm(hidden_states, (d_dim,), weight=None, eps=self_norm.eps)
    return F.rms_norm(hidden_states.float(), (d_dim,), weight=None, eps=self_norm.eps).to(hidden_states.dtype)


def _fast_weighted_rms_norm_forward(self_norm: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    d_dim = int(hidden_states.shape[-1])
    w = self_norm.weight
    if hidden_states.is_cuda:
        w_in = w.to(hidden_states.dtype) if w.dtype != hidden_states.dtype else w
        return F.rms_norm(hidden_states, (d_dim,), weight=w_in, eps=self_norm.variance_epsilon)
    w_f32 = w.float() if w.dtype != torch.float32 else w
    return F.rms_norm(hidden_states.float(), (d_dim,), weight=w_f32, eps=self_norm.variance_epsilon).to(
        hidden_states.dtype
    )


def _fast_message_gate_forward(
    self_mg: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    comb_w, comb_b = _resolve_combined_fg_linear(self_mg)
    down_w = self_mg.down_proj.weight
    down_b = self_mg.down_proj.bias
    d_dim = int(hidden_states.shape[-1])
    eps = float(self_mg.norm.eps)
    need_act_grad = torch.is_grad_enabled() and (hidden_states.requires_grad or message.requires_grad)

    if not need_act_grad and _pkg.can_use_triton_fast_kernels(hidden_states.device) and d_dim <= 8192:
        norm_cat = _pkg.triton_dual_rms_norm_cat(hidden_states, message, eps=eps, out_dtype=down_w.dtype)
        gate_h = F.linear(norm_cat, down_w, down_b)
        if gate_h.dtype != comb_w.dtype:
            gate_h = gate_h.to(comb_w.dtype)
        fg = F.linear(gate_h, comb_w, comb_b)
        return _pkg.triton_message_gate_mix(fg, hidden_states, message)

    hf = hidden_states.float()
    mf = message.float()
    gh = torch.cat(
        (F.rms_norm(hf, (d_dim,), weight=None, eps=eps), F.rms_norm(mf, (d_dim,), weight=None, eps=eps)),
        dim=-1,
    )
    gh_in = gh.to(down_w.dtype) if gh.dtype != down_w.dtype else gh
    gate_h = F.linear(gh_in, down_w, down_b).float()
    fg = F.linear(gate_h, comb_w, comb_b)
    f_raw, g_raw = fg.chunk(2, dim=-1)
    return (1.0 - torch.tanh(f_raw)) * hf + torch.tanh(g_raw) * mf


def _fast_experts_apply_gate(self_exp: nn.Module, gate_up: torch.Tensor) -> torch.Tensor:
    c1 = float(self_exp.act_fn.gate_softcap.softcap)
    c2 = float(self_exp.act_fn.up_softcap.softcap)
    need_grad = torch.is_grad_enabled() and gate_up.requires_grad
    if (
        not need_grad
        and _pkg.can_use_triton_fast_kernels(gate_up.device)
        and gate_up.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _pkg.triton_softcapped_swiglu(gate_up, c1, c2)
    gate, up = gate_up.chunk(2, dim=-1)
    g_f, u_f = gate.float(), up.float()
    return ((torch.tanh(g_f / c1) * c1) * torch.sigmoid(g_f) * (torch.tanh(u_f / c2) * c2)).to(gate_up.dtype)


class FastNormsAndGatesPatchHandle:
    """Reversible handle patching `Inkling2Loop` `RMSNorm`, `MessageGate`, and `SoftcappedSwiGLU` modules."""

    def __init__(
        self,
        patched_entries: list[tuple[nn.Module, str, bool, Any]],
        *,
        owner_root: nn.Module | None = None,
    ) -> None:
        self._patched_entries = patched_entries
        self._owner_root = owner_root
        self._active = True

    @property
    def is_patched(self) -> bool:
        return self._active

    @property
    def num_patched_modules(self) -> int:
        return len(self._patched_entries)

    def unpatch(self) -> None:
        if not self._active:
            return
        while self._patched_entries:
            mod, attr_name, had_attr, prev_fn = self._patched_entries.pop()
            if had_attr:
                mod.__dict__[attr_name] = prev_fn
            else:
                mod.__dict__.pop(attr_name, None)
            if hasattr(mod, "_portia_fast_norm_gate_patched"):
                delattr(mod, "_portia_fast_norm_gate_patched")
            if hasattr(mod, "_portia_combined_fg_cache"):
                delattr(mod, "_portia_combined_fg_cache")
                if hasattr(mod, "forget_gate_proj") and hasattr(mod, "message_gate_proj"):
                    mod.forget_gate_proj.weight.data = mod.forget_gate_proj.weight.data.clone()
                    mod.message_gate_proj.weight.data = mod.message_gate_proj.weight.data.clone()
        owner = self._owner_root
        if owner is not None and getattr(owner, "_portia_fast_norms_gates_handle", None) is self:
            delattr(owner, "_portia_fast_norms_gates_handle")
        self._active = False

    def __enter__(self) -> FastNormsAndGatesPatchHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unpatch()


def patch_inkling_fast_norms_and_gates(model_or_module: Any) -> FastNormsAndGatesPatchHandle:
    """Patch `Inkling2LoopRMSNorm`, `Inkling2LoopUnweightedRMSNorm`, `Inkling2LoopMessageGate`,
    and `Inkling2LoopExperts._apply_gate` (including `MmapLazyCompressedExperts`) across `model_or_module`."""
    if hasattr(model_or_module, "layers") or hasattr(model_or_module, "model") or hasattr(model_or_module, "language_model"):
        root_mod: nn.Module = _pkg.unwrap_inkling_text_backbone(model_or_module).text_model
    elif isinstance(model_or_module, nn.Module):
        root_mod = model_or_module
    else:
        raise TypeError(f"Expected Inkling2Loop model or nn.Module, got {type(model_or_module).__name__}")

    existing = getattr(root_mod, "_portia_fast_norms_gates_handle", None)
    if isinstance(existing, _pkg.FastNormsAndGatesPatchHandle) and existing.is_patched:
        return _pkg.FastNormsAndGatesPatchHandle([])

    entries: list[tuple[nn.Module, str, bool, Any]] = []

    def _bind(mod: nn.Module, attr: str, fn: Any) -> None:
        if getattr(mod, "_portia_fast_norm_gate_patched", False):
            return
        had = attr in mod.__dict__
        prev = mod.__dict__.get(attr)
        mod.__dict__[attr] = MethodType(fn, mod)
        mod._portia_fast_norm_gate_patched = True  # type: ignore[attr-defined]
        entries.append((mod, attr, had, prev))

    for mod in root_mod.modules():
        cls_name = type(mod).__name__
        if cls_name == "Inkling2LoopUnweightedRMSNorm":
            _bind(mod, "forward", _fast_unweighted_rms_norm_forward)
        elif cls_name == "Inkling2LoopRMSNorm":
            _bind(mod, "forward", _fast_weighted_rms_norm_forward)
        elif cls_name == "Inkling2LoopMessageGate":
            _resolve_combined_fg_linear(mod)
            _bind(mod, "forward", _fast_message_gate_forward)
        elif hasattr(mod, "_apply_gate") and hasattr(mod, "act_fn"):
            act_fn = getattr(mod, "act_fn", None)
            if hasattr(act_fn, "gate_softcap") and hasattr(act_fn, "up_softcap"):
                _bind(mod, "_apply_gate", _fast_experts_apply_gate)

    handle = _pkg.FastNormsAndGatesPatchHandle(entries, owner_root=root_mod)
    root_mod._portia_fast_norms_gates_handle = handle  # type: ignore[attr-defined]
    if model_or_module is not root_mod:
        try:
            model_or_module._portia_fast_norms_gates_handle = handle
        except Exception:
            pass
    return handle
