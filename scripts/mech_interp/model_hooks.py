"""Model layer/norm/unembedding hooks and live SpanCartridge bank mounter for `Qwen3.5`."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _unwrap_language_model(model: nn.Module) -> nn.Module:
    """Resolve inner decoder backbone across Qwen3.5 CausalLM and VLM wrappers."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        return inner.language_model
    return inner


def _get_layers(model: nn.Module) -> nn.ModuleList:
    lm = _unwrap_language_model(model)
    if hasattr(lm, "layers"):
        return lm.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def _get_norm_multiplier(
    norm_mod: Optional[nn.Module], d_model: int, device: torch.device
) -> torch.Tensor:
    """
    Extract exact per-coordinate RMSNorm multiplier gamma in R^{d_model}.
    Handles both standard `Qwen3RMSNorm` (`x_norm * weight`) and
    `Qwen3_5RMSNorm` (`x_norm * (1.0 + weight)`).
    """
    if norm_mod is None:
        return torch.ones(d_model, device=device, dtype=torch.float32)
    dtype = next(norm_mod.parameters()).dtype
    ones = torch.ones((1, 1, d_model), device=device, dtype=dtype)
    with torch.no_grad():
        return norm_mod(ones)[0, 0].detach().float()


def _get_unembedding_and_final_norm(model: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(model, "lm_head"):
        w_u = model.lm_head.weight.detach().float()
    elif hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        w_u = model.language_model.lm_head.weight.detach().float()
    else:
        raise AttributeError(f"Cannot locate lm_head on {type(model).__name__}")
    lm = _unwrap_language_model(model)
    final_norm = getattr(lm, "norm", None) or getattr(model, "norm", None)
    final_norm_w = _get_norm_multiplier(final_norm, w_u.shape[1], w_u.device)
    return w_u, final_norm_w


def _resolve_token_ids(tokenizer: Any, token_strs: Sequence[str]) -> List[int]:
    ids: List[int] = []
    vocab = tokenizer.get_vocab()
    for s in token_strs:
        if s in vocab:
            ids.append(int(tokenizer.convert_tokens_to_ids(s)))
        else:
            enc = tokenizer.encode(s, add_special_tokens=False)
            if enc:
                ids.append(int(enc[0]))
    return ids


def _collect_multi_layer_io(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Collect `(h_pre_norm, x_post_norm_mlp_in)` at the final token across `layer_indices`."""
    layers = _get_layers(model)
    device = next(model.parameters()).device
    w_u, _ = _get_unembedding_and_final_norm(model)
    hidden_size = int(w_u.shape[1])
    unique_layers = sorted(set(layer_indices))

    h_lists: Dict[int, List[torch.Tensor]] = {l: [] for l in unique_layers}
    x_lists: Dict[int, List[torch.Tensor]] = {l: [] for l in unique_layers}

    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        boxes_h: Dict[int, List[torch.Tensor]] = {l: [] for l in unique_layers}
        boxes_x: Dict[int, List[torch.Tensor]] = {l: [] for l in unique_layers}
        handles = []

        for l in unique_layers:
            layer_mod = layers[l]

            def make_pre(l_idx: int):
                def _pre(_mod, args):
                    boxes_h[l_idx].append(args[0][0, -1].detach().float())
                return _pre

            def make_mlp(l_idx: int):
                def _pre(_mod, args):
                    boxes_x[l_idx].append(args[0][0, -1].detach().float())
                return _pre

            handles.append(layer_mod.post_attention_layernorm.register_forward_pre_hook(make_pre(l)))
            handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp(l)))

        with torch.no_grad():
            model(input_ids=ids, use_cache=False)

        for h in handles:
            h.remove()

        for l in unique_layers:
            if boxes_h[l]:
                h_lists[l].append(boxes_h[l][0])
            if boxes_x[l]:
                x_lists[l].append(boxes_x[l][0])

    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l in unique_layers:
        h_t = torch.stack(h_lists[l], dim=0) if h_lists[l] else torch.empty((0, hidden_size), device=device)
        x_t = torch.stack(x_lists[l], dim=0) if x_lists[l] else torch.empty((0, hidden_size), device=device)
        out[l] = (h_t, x_t)
    return out


def _collect_layer_io(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _collect_multi_layer_io(model, tokenizer, prompts, [layer_idx])[layer_idx]


def find_dormant_slots(
    model: nn.Module,
    fit_states: Optional[torch.Tensor] = None,
    layer_idx: int = 22,
    count: int = 32,
) -> List[Tuple[int, float]]:
    """
    Rank existing base MLP columns at `layer_idx` by maximum empirical output perturbation
    `max_{x in fit_states} |SiLU(x @ w_gate[s]) * (x @ w_up[s])| * ||w_down[:, s]||_2`.
    """
    mlp = _get_layers(model)[layer_idx].mlp
    wg = mlp.gate_proj.weight.detach().float().cpu()
    wu = mlp.up_proj.weight.detach().float().cpu()
    wd = mlp.down_proj.weight.detach().float().cpu()
    d_norm = wd.norm(dim=0)
    if fit_states is not None and fit_states.numel() > 0:
        x_cpu = fit_states.detach().float().cpu()
        act = (F.silu(x_cpu @ wg.T) * (x_cpu @ wu.T)).abs() * d_norm.unsqueeze(0)
        score = act.max(dim=0).values
    else:
        score = wg.norm(dim=1) * wu.norm(dim=1) * d_norm
    top_idx = torch.argsort(score)[:count].tolist()
    return [(int(idx), float(score[idx].item())) for idx in top_idx]


def compute_dual_gram_readout(
    w_u: torch.Tensor,
    final_norm_w: torch.Tensor,
    pos_token_ids: List[int],
    neg_token_ids: List[int],
    lam: float = 0.10,
) -> torch.Tensor:
    """Dual Gram unembedding readout `v = normalize(V^T (V V^T + lam I)^{-1} 1)`."""
    device = w_u.device
    d_model = w_u.shape[1]
    w_eff = w_u * final_norm_w.unsqueeze(0)

    fibers: List[torch.Tensor] = []
    if pos_token_ids and neg_token_ids:
        for p_id in pos_token_ids:
            for n_id in neg_token_ids:
                if p_id == n_id:
                    continue
                diff = w_eff[p_id] - w_eff[n_id]
                d_norm = torch.linalg.norm(diff)
                if d_norm > 1e-8:
                    fibers.append(diff / d_norm)

    if not fibers:
        w_pos = w_eff[pos_token_ids].mean(dim=0) if pos_token_ids else torch.zeros(d_model, device=device)
        w_neg = w_eff[neg_token_ids].mean(dim=0) if neg_token_ids else torch.zeros(d_model, device=device)
        c = w_pos - w_neg
        return c / (torch.linalg.norm(c) + 1e-8)

    v_mat = torch.stack(fibers, dim=0)
    m_fibers = v_mat.shape[0]
    gram_dual = (v_mat @ v_mat.T) + lam * torch.eye(m_fibers, device=device, dtype=torch.float32)
    ones = torch.ones(m_fibers, device=device, dtype=torch.float32)
    try:
        alpha = torch.linalg.solve(gram_dual, ones)
        v = v_mat.T @ alpha
    except Exception:
        v = v_mat.mean(dim=0)

    v_norm = torch.linalg.norm(v)
    return v / v_norm if v_norm > 1e-8 else v


def load_qwen_for_mech_interp(
    model_id: str = "Qwen/Qwen3.5-0.8B-Base",
    device: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[nn.Module, Any, str]:
    """Load Qwen3.5 local-first using `qwen_worker.checkpoint` resolution."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import cached_file
    from qwen_worker.checkpoint import _load_checkpoint_local_first

    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, _rev, resolved_path = _load_checkpoint_local_first(
        requested_model=model_id,
        resolved_model=model_id,
        load_dtype=dtype if resolved_dev != "cpu" else torch.float32,
        transformers_mod=transformers,
        cached_file_fn=cached_file,
        auto_config_cls=AutoConfig,
        auto_tokenizer_cls=AutoTokenizer,
        auto_model_cls=AutoModelForCausalLM,
    )
    model.to(resolved_dev)
    model.eval()
    return model, tokenizer, resolved_path


class CartridgeBankMounter:
    """
    Context-managed in-place bank mounter so `Patchscopes`, `AtP*`, `DLA`, and
    `DeltaNetStateScopeAnalyzer` can inspect `W_0` vs any `WireCartridgeManifestJson` bank
    directly on the live PyTorch model.
    """

    def __init__(self, model: nn.Module, cartridge_dict: Optional[Dict[str, Any]] = None) -> None:
        self.model = model
        self.layers = _get_layers(model)
        self.base_m = int(self.layers[0].mlp.gate_proj.weight.shape[0])
        self.cartridge = cartridge_dict
        self.widened = 0
        self.original_projections = []

    def __enter__(self):
        if self.cartridge is not None:
            for block in self.layers:
                mlp = block.mlp
                self.original_projections.append((mlp.gate_proj, mlp.up_proj, mlp.down_proj))
            added = int(self.cartridge.get("widened_slots", 128))
            try:
                self._ensure_widened(added)
            except Exception:
                self.__exit__(None, None, None)
                raise
        return self

    def __exit__(self, *_):
        for block, projections in zip(self.layers, self.original_projections):
            mlp = block.mlp
            mlp.gate_proj, mlp.up_proj, mlp.down_proj = projections
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = self.base_m
        self.original_projections.clear()
        self.widened = 0

    def _ensure_widened(self, added: int) -> None:
        cur_m = int(self.layers[0].mlp.gate_proj.weight.shape[0])
        if cur_m >= self.base_m + added:
            self.widened = cur_m - self.base_m
            return
        m_ext = self.base_m + added
        with torch.no_grad():
            for blk in self.layers:
                mlp = blk.mlp
                gw, uw, dw = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
                d_model, dt, dev = int(gw.shape[1]), gw.dtype, gw.device
                ng = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dt)
                nu = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dt)
                nd = nn.Linear(m_ext, d_model, bias=False, device=dev, dtype=dt)
                ng.weight.zero_()
                nu.weight.zero_()
                nd.weight.zero_()
                ng.weight[: self.base_m].copy_(gw[: self.base_m])
                nu.weight[: self.base_m].copy_(uw[: self.base_m])
                nd.weight[:, : self.base_m].copy_(dw[:, : self.base_m])
                if hasattr(mlp, "intermediate_size"):
                    mlp.intermediate_size = m_ext
                mlp.gate_proj, mlp.up_proj, mlp.down_proj = ng, nu, nd
        self.widened = added

    def mount(self, bank_name: str = "Base") -> None:
        """Mount `'Base'` (zeros widened slots) or a named bank such as `'OrientTrunk'`."""
        if self.cartridge is not None and not self.widened:
            self._ensure_widened(int(self.cartridge.get("widened_slots", 128)))
        with torch.no_grad():
            for blk in self.layers:
                mlp = blk.mlp
                if int(mlp.gate_proj.weight.shape[0]) > self.base_m:
                    mlp.gate_proj.weight[self.base_m :].zero_()
                    mlp.up_proj.weight[self.base_m :].zero_()
                    mlp.down_proj.weight[:, self.base_m :].zero_()
            if self.cartridge is None:
                return
            for l_str, entries in (self.cartridge.get("permanent_static") or {}).items():
                self._apply_entries(int(l_str), entries)
            if bank_name == "Base":
                return
            bank_layers = (self.cartridge.get("banks") or {}).get(bank_name) or {}
            for l_str, entries in bank_layers.items():
                self._apply_entries(int(l_str), entries)

    def _apply_entries(self, layer_idx: int, entries: Any) -> None:
        mlp = self.layers[layer_idx].mlp
        dt, dev = mlp.gate_proj.weight.dtype, mlp.gate_proj.weight.device
        for e in entries if isinstance(entries, list) else [entries]:
            lo, hi = int(e["slot_lo"]), int(e["slot_hi"])
            wg = torch.tensor(e["w_gate"], dtype=torch.float32, device=dev).to(dt)
            wu = torch.tensor(e["w_up"], dtype=torch.float32, device=dev).to(dt)
            wd = torch.tensor(e["w_down"], dtype=torch.float32, device=dev).to(dt)
            mlp.gate_proj.weight[lo:hi].copy_(wg)
            mlp.up_proj.weight[lo:hi].copy_(wu)
            mlp.down_proj.weight[:, lo:hi].copy_(wd)
