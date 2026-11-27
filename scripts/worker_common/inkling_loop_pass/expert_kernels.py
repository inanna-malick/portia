from __future__ import annotations

from .. import inkling_loop_pass as _pkg
from . import Any, Callable, nn, torch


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
    backbone = _pkg.unwrap_inkling_text_backbone(model_or_text_model)
    text_model = backbone.text_model

    existing = getattr(text_model, "_portia_sync_free_handle", None)
    if isinstance(existing, _pkg.ExpertsSyncFreePatchHandle) and existing.is_patched:
        if existing.mode == mode and existing.bmm_max_tokens == bmm_cap:
            return _pkg.ExpertsSyncFreePatchHandle([], mode=mode, bmm_max_tokens=bmm_cap)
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
                return _pkg.inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            if mode == "grouped_mm":
                return _pkg.inkling_experts_grouped_mm_forward(self_exp, hidden_states, top_k_index, top_k_weights)

            n_tokens = int(hidden_states.numel() // max(1, int(hidden_states.shape[-1])))
            if n_tokens <= bmm_cap or not hasattr(torch, "_grouped_mm"):
                return _pkg.inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)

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
                return _pkg.inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            if dev.type == "cuda":
                if w_dtype in (torch.bfloat16, torch.float16) and _pkg._cuda_sm_major(dev) >= 8:
                    return _pkg.inkling_experts_grouped_mm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
                return _pkg.inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            if w_dtype in (torch.bfloat16, torch.float32):
                return _pkg.inkling_experts_grouped_mm_forward(self_exp, hidden_states, top_k_index, top_k_weights)
            return _pkg.inkling_experts_bmm_forward(self_exp, hidden_states, top_k_index, top_k_weights)

        return _pkg.MethodType(_patched_forward, exp_mod)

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

    handle = _pkg.ExpertsSyncFreePatchHandle(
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
