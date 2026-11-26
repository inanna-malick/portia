"""Model layer/norm/unembedding hooks and live SpanCartridge bank mounter across `Qwen3` and `Qwen3.5`."""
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

from worker_common.banks import RmsNormWeightConvention  # noqa: E402
from worker_common.checkpoint import unwrap_text_backbone  # noqa: E402


def _unwrap_language_model(model: nn.Module) -> nn.Module:
    """Resolve inner decoder backbone across CausalLM and VLM wrappers."""
    return unwrap_text_backbone(model)


def _get_layers(model: nn.Module) -> nn.ModuleList:
    lm = _unwrap_language_model(model)
    if hasattr(lm, "layers"):
        return lm.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def _get_norm_eps(norm_mod: Optional[nn.Module], model: Optional[nn.Module] = None, default: float = 1e-6) -> float:
    """Extract exact RMSNorm epsilon from module attributes or model config (`0` hardcoded `1e-6` drift)."""
    if norm_mod is not None:
        for attr in ("eps", "variance_epsilon"):
            val = getattr(norm_mod, attr, None)
            if isinstance(val, (int, float)) and float(val) > 0.0:
                return float(val)
    if model is not None:
        cfg = getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", None) or cfg
        val = getattr(text_cfg, "rms_norm_eps", None)
        if isinstance(val, (int, float)) and float(val) > 0.0:
            return float(val)
    return float(default)


def inspect_hf_norm_spec(
    norm_mod: Optional[nn.Module],
    d_model: int,
    device: torch.device,
    *,
    model: Optional[nn.Module] = None,
) -> Tuple[str, torch.Tensor, float]:
    """Return `(rmsnorm_convention, effective_scale, eps)` from typed `weight` & module `eps` (`0` `norm(ones)` rounding!)."""
    eps = _get_norm_eps(norm_mod, model=model)
    if norm_mod is None:
        return (
            RmsNormWeightConvention.DIRECT_WEIGHT.value,
            torch.ones(d_model, device=device, dtype=torch.float32),
            eps,
        )
    raw_w = getattr(norm_mod, "weight", None)
    if isinstance(raw_w, torch.Tensor) and int(raw_w.numel()) == int(d_model):
        cls_name = type(norm_mod).__name__
        explicit_conv = getattr(norm_mod, "_portia_rmsnorm_convention", None)
        cfg = getattr(model, "config", None) if model is not None else None
        text_cfg = getattr(cfg, "text_config", None) or cfg
        mt_low = str(getattr(text_cfg, "model_type", "") or "").strip().lower()
        is_one_plus = (
            explicit_conv == RmsNormWeightConvention.ONE_PLUS_OFFSET.value
            or (
                explicit_conv != RmsNormWeightConvention.DIRECT_WEIGHT.value
                and "Gated" not in cls_name
                and (
                    "Qwen3_5" in cls_name
                    or "Qwen35" in cls_name
                    or "OnePlus" in cls_name
                    or mt_low in ("qwen3_5", "qwen3_5_text")
                )
            )
        )
        w_f32 = raw_w.detach().to(device=device, dtype=torch.float32).reshape(d_model)
        if is_one_plus:
            return RmsNormWeightConvention.ONE_PLUS_OFFSET.value, (1.0 + w_f32), eps
        return RmsNormWeightConvention.DIRECT_WEIGHT.value, w_f32, eps

    # Fallback only for synthetic test modules without a `.weight` parameter (e.g. `lambda x: x * 2.0`):
    params = list(norm_mod.parameters())
    dtype = params[0].dtype if params else torch.float32
    ones = torch.ones((1, 1, d_model), device=device, dtype=dtype)
    with torch.no_grad():
        return RmsNormWeightConvention.DIRECT_WEIGHT.value, norm_mod(ones)[0, 0].detach().float(), eps


def _get_norm_multiplier(
    norm_mod: Optional[nn.Module],
    d_model: int,
    device: torch.device,
    *,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Extract exact per-coordinate RMSNorm multiplier (`s = w` on `Qwen3` vs `s = 1 + w` on `Qwen3.5`)."""
    _, scale, _ = inspect_hf_norm_spec(norm_mod, d_model, device, model=model)
    return scale


def apply_exact_rmsnorm(h: torch.Tensor, eff_scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply `h * rsqrt(mean(h^2) + eps) * eff_scale` in `float32` matching HF accumulation order."""
    hf = h.float()
    inv_rms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (hf * inv_rms) * eff_scale.to(device=hf.device, dtype=torch.float32)


def _get_unembedding_and_final_norm(model: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    lm = _unwrap_language_model(model)
    if hasattr(model, "lm_head") and getattr(model.lm_head, "weight", None) is not None:
        w_u = model.lm_head.weight.detach().float()
    elif hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        w_u = model.language_model.lm_head.weight.detach().float()
    elif hasattr(lm, "embed_tokens") and getattr(lm.embed_tokens, "weight", None) is not None:
        w_u = lm.embed_tokens.weight.detach().float()
    else:
        raise AttributeError(f"Cannot locate lm_head or tied embed_tokens on {type(model).__name__}")
    final_norm = getattr(lm, "norm", None) or getattr(model, "norm", None)
    final_norm_w = _get_norm_multiplier(final_norm, w_u.shape[1], w_u.device, model=model)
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
        try:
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
        finally:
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
    """Load Qwen3.5 local-first using `worker_common.checkpoint` resolution."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import cached_file
    from worker_common.checkpoint import _load_checkpoint_local_first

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


def validate_cartridge_base_width(
    cartridge_json: Optional[Dict[str, Any]],
    base_m: int,
    *,
    require_present: bool = False,
) -> None:
    """Verify `int(cartridge_json["base_intermediate_size"]) == base_m` fail-closed before mounting."""
    if cartridge_json is None:
        if require_present:
            raise ValueError(f"Expected cartridge manifest dict for base_m={base_m}, got None")
        return
    if not isinstance(cartridge_json, dict):
        raise ValueError(f"Cartridge manifest must be a dict, got {type(cartridge_json).__name__}")
    if "base_intermediate_size" in cartridge_json:
        raw_base = cartridge_json["base_intermediate_size"]
        if raw_base is None or isinstance(raw_base, bool):
            raise ValueError(
                f"Invalid cartridge base_intermediate_size={raw_base!r} (expected {base_m})"
            )
        declared_base_m = int(raw_base)
        if declared_base_m != int(base_m):
            raise ValueError(
                f"Cartridge base_intermediate_size={declared_base_m} mismatches model base_m={base_m}"
            )
        return
    if require_present:
        raise ValueError(
            f"Cartridge manifest missing required base_intermediate_size (model base_m={base_m})"
        )
    # Guard minimal synthetic dicts omitting `base_intermediate_size` against cross-scale slot overwrites:
    for lmap in [
        cartridge_json.get("permanent_static") or {},
        *((cartridge_json.get("banks") or {}).values()),
    ]:
        if not isinstance(lmap, dict):
            continue
        for entries in lmap.values():
            ent_list = entries if isinstance(entries, list) else [entries]
            for ent in ent_list:
                if isinstance(ent, dict) and "slot_lo" in ent and int(ent["slot_lo"]) < int(base_m):
                    raise ValueError(
                        f"Cartridge slot_lo={ent['slot_lo']} < model base_m={base_m} (mismatched base width)"
                    )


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
        validate_cartridge_base_width(cartridge_dict, self.base_m)
        self.cartridge = cartridge_dict
        self.widened = 0
        self.original_projections = []

    def __enter__(self):
        if self.cartridge is not None:
            validate_cartridge_base_width(self.cartridge, self.base_m)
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
        from worker_common.banks import widen_qwen_mlp_projections

        m_ext = widen_qwen_mlp_projections(self.layers, self.base_m, added, torch_mod=torch)
        self.widened = m_ext - self.base_m

    def mount_cartridge(self, cartridge_json: Dict[str, Any], bank_name: str = "Base") -> None:
        """Validate `int(cartridge_json['base_intermediate_size']) == self.base_m` and mount `cartridge_json`."""
        validate_cartridge_base_width(cartridge_json, self.base_m, require_present=True)
        if not self.original_projections:
            for block in self.layers:
                mlp = block.mlp
                self.original_projections.append((mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        self.cartridge = cartridge_json
        added = int(cartridge_json.get("widened_slots", 128))
        try:
            if int(self.layers[0].mlp.gate_proj.weight.shape[0]) < self.base_m + added:
                self._ensure_widened(added)
            self.mount(bank_name)
        except Exception:
            self.__exit__(None, None, None)
            raise

    def mount_stock_w0(self) -> None:
        """Zero all widened slots `[self.base_m:]` without applying `permanent_static` or dynamic banks."""
        with torch.no_grad():
            for blk in self.layers:
                mlp = blk.mlp
                if int(mlp.gate_proj.weight.shape[0]) > self.base_m:
                    mlp.gate_proj.weight[self.base_m :].zero_()
                    mlp.up_proj.weight[self.base_m :].zero_()
                    mlp.down_proj.weight[:, self.base_m :].zero_()

    def mount(self, bank_name: str = "Base") -> None:
        """Mount `'Base'` (zeros widened slots + applies `permanent_static`) or a named bank."""
        if self.cartridge is not None:
            validate_cartridge_base_width(self.cartridge, self.base_m)
            if not self.widened:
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
        from worker_common.banks import copy_qwen_mlp_slot_entries

        copy_qwen_mlp_slot_entries(self.layers[layer_idx].mlp, entries, torch_mod=torch, cache_in_dict=False)


CartridgeMounter = CartridgeBankMounter


try:
    from transformers.models.qwen3.modeling_qwen3 import (
        apply_rotary_pos_emb as _apply_rope_qwen3,
    )
except ImportError:
    _apply_rope_qwen3 = None

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb as _apply_rope_qwen35,
    )
except ImportError:
    _apply_rope_qwen35 = None


def _resolve_language_config(model: nn.Module) -> Any:
    """Resolve text decoder config across CausalLM and VLM-wrapped Qwen3 / Qwen3.5 checkpoints."""
    lm = _unwrap_language_model(model)
    for cand in (
        getattr(lm, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(model, "config", None), "language_config", None),
        getattr(model, "config", None),
    ):
        if (
            cand is not None
            and hasattr(cand, "hidden_size")
            and hasattr(cand, "num_attention_heads")
        ):
            return cand
    return getattr(lm, "config", None) or getattr(model, "config", None)


def _apply_generic_rope_slice(
    q_normed: torch.Tensor,
    k_normed: torch.Tensor,
    pos_emb: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotary application supporting both full (`Qwen3`) and partial (`Qwen3.5`) rotary slices."""
    if pos_emb is None:
        return q_normed, k_normed
    cos, sin = pos_emb
    cos_f = cos.float()
    sin_f = sin.float()
    if cos_f.ndim == 3:
        cos_f = cos_f.unsqueeze(1)
        sin_f = sin_f.unsqueeze(1)
    s_len = int(q_normed.shape[2])
    cos_f = cos_f[:, :, :s_len, :]
    sin_f = sin_f[:, :, :s_len, :]
    rot_dim = int(cos_f.shape[-1])
    if not (0 < rot_dim <= int(q_normed.shape[-1]) and rot_dim % 2 == 0):
        return q_normed, k_normed

    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    q_ro = q_normed[..., :rot_dim] * cos_f + _rot_half(q_normed[..., :rot_dim]) * sin_f
    k_ro = k_normed[..., :rot_dim] * cos_f + _rot_half(k_normed[..., :rot_dim]) * sin_f
    if rot_dim == int(q_normed.shape[-1]):
        return q_ro, k_ro
    return (
        torch.cat([q_ro, q_normed[..., rot_dim:]], dim=-1),
        torch.cat([k_ro, k_normed[..., rot_dim:]], dim=-1),
    )


@torch.no_grad()
def reconstruct_gqa_layer_head_writes(
    sa: nn.Module,
    x_sa_in: torch.Tensor,
    pos_emb: Any,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    t: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Single canonical GQA head reconstruction across `Qwen3` (`QueryLayout.PLAIN`, rectangular `q_proj`,
    `q_norm`/`k_norm`, full RoPE, layers `0..N-1`) and `Qwen3.5` (`QueryLayout.INTERLEAVED_OUTPUT_GATE`)."""
    s_len = int(x_sa_in.shape[1])
    kv_hidden_shape = (1, s_len, n_kv_heads, head_dim)
    x_f = x_sa_in.float()

    w_q = sa.q_proj.weight.detach().float()
    b_q = sa.q_proj.bias.detach().float() if getattr(sa.q_proj, "bias", None) is not None else None
    w_k = sa.k_proj.weight.detach().float()
    b_k = sa.k_proj.bias.detach().float() if getattr(sa.k_proj, "bias", None) is not None else None
    w_v = sa.v_proj.weight.detach().float()
    b_v = sa.v_proj.bias.detach().float() if getattr(sa.v_proj, "bias", None) is not None else None
    w_o = sa.o_proj.weight.detach().float()

    q_rows = int(w_q.shape[0])
    if q_rows == n_heads * head_dim * 2:
        query_layout = "interleaved_output_gate"
        q_and_gate = F.linear(x_f, w_q, b_q).view(1, s_len, n_heads, head_dim * 2)
        q_raw, gate_raw = torch.chunk(q_and_gate, 2, dim=-1)
        gate_sig = torch.sigmoid(gate_raw[0, t])  # [n_heads, head_dim]
    elif q_rows == n_heads * head_dim:
        query_layout = "plain"
        q_raw = F.linear(x_f, w_q, b_q).view(1, s_len, n_heads, head_dim)
        gate_sig = torch.ones((n_heads, head_dim), device=device, dtype=torch.float32)
    else:
        raise ValueError(
            f"Unsupported q_proj row count {q_rows} for n_heads={n_heads}, head_dim={head_dim}"
        )

    q_norm_mod = getattr(sa, "q_norm", None)
    k_norm_mod = getattr(sa, "k_norm", None)
    q_normed = (
        q_norm_mod(q_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
        if q_norm_mod is not None
        else q_raw.transpose(1, 2).float()
    )
    k_proj_raw = F.linear(x_f, w_k, b_k).view(kv_hidden_shape)
    k_normed = (
        k_norm_mod(k_proj_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
        if k_norm_mod is not None
        else k_proj_raw.transpose(1, 2).float()
    )

    if pos_emb is not None:
        cos, sin = pos_emb
        if (
            query_layout == "interleaved_output_gate"
            and _apply_rope_qwen35 is not None
            and cos.ndim == 3
        ):
            q_rot, k_rot = _apply_rope_qwen35(q_normed, k_normed, cos.float(), sin.float())
        elif (
            query_layout == "plain"
            and _apply_rope_qwen3 is not None
            and cos.ndim == 3
            and int(cos.shape[-1]) == int(head_dim)
        ):
            q_rot, k_rot = _apply_rope_qwen3(q_normed, k_normed, cos.float(), sin.float())
        else:
            q_rot, k_rot = _apply_generic_rope_slice(q_normed, k_normed, pos_emb)
    else:
        q_rot, k_rot = q_normed, k_normed

    v_states = F.linear(x_f, w_v, b_v).view(1, s_len, n_kv_heads, head_dim)[0, : t + 1]
    kv_groups = max(1, n_heads // n_kv_heads)

    probs_list: List[torch.Tensor] = []
    dh_list: List[torch.Tensor] = []
    for h in range(n_heads):
        h_kv = h // kv_groups
        q_t_h = q_rot[0, h, t, :]
        k_all_h = k_rot[0, h_kv, : t + 1, :]
        scores_h = (k_all_h @ q_t_h) * (head_dim**-0.5)
        probs_h = F.softmax(scores_h, dim=-1)
        attn_v_h = probs_h @ v_states[:, h_kv, :]
        gated_v_h = gate_sig[h] * attn_v_h
        w_o_h = w_o[:, h * head_dim : (h + 1) * head_dim]
        dh_list.append(w_o_h @ gated_v_h)
        probs_list.append(probs_h)

    return {
        "query_layout": query_layout,
        "probs_per_head": probs_list,
        "v_states": v_states,
        "gate_sig": gate_sig,
        "w_o": w_o,
        "dh_per_head": dh_list,
    }

