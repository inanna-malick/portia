"""Decoder geometry, RMSNorm conventions and activation probes."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import inspect
import torch
import torch.nn as nn

from .. import model_hooks as _pkg


def _unwrap_language_model(model: nn.Module) -> nn.Module:
    """Resolve inner decoder backbone across CausalLM and VLM wrappers."""
    return _pkg.unwrap_text_backbone(model)


def _get_layers(model: nn.Module) -> nn.ModuleList:
    lm = _pkg._unwrap_language_model(model)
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
    eps = _pkg._get_norm_eps(norm_mod, model=model)
    if norm_mod is None:
        return (
            _pkg.RmsNormWeightConvention.DIRECT_WEIGHT.value,
            _pkg.torch.ones(d_model, device=device, dtype=_pkg.torch.float32),
            eps,
        )
    raw_w = getattr(norm_mod, "weight", None)
    if isinstance(raw_w, _pkg.torch.Tensor) and int(raw_w.numel()) == int(d_model):
        cls_name = type(norm_mod).__name__
        explicit_conv = getattr(norm_mod, "_portia_rmsnorm_convention", None)
        cfg = getattr(model, "config", None) if model is not None else None
        text_cfg = getattr(cfg, "text_config", None) or cfg
        mt_low = str(getattr(text_cfg, "model_type", "") or "").strip().lower()
        is_one_plus = (
            explicit_conv == _pkg.RmsNormWeightConvention.ONE_PLUS_OFFSET.value
            or (
                explicit_conv != _pkg.RmsNormWeightConvention.DIRECT_WEIGHT.value
                and "Gated" not in cls_name
                and (
                    "Qwen3_5" in cls_name
                    or "Qwen35" in cls_name
                    or "OnePlus" in cls_name
                    or mt_low in ("qwen3_5", "qwen3_5_text")
                )
            )
        )
        w_f32 = raw_w.detach().to(device=device, dtype=_pkg.torch.float32).reshape(d_model)
        if is_one_plus:
            return _pkg.RmsNormWeightConvention.ONE_PLUS_OFFSET.value, (1.0 + w_f32), eps
        return _pkg.RmsNormWeightConvention.DIRECT_WEIGHT.value, w_f32, eps

    # Fallback only for synthetic test modules without a `.weight` parameter (e.g. `lambda x: x * 2.0`):
    params = list(norm_mod.parameters())
    dtype = params[0].dtype if params else _pkg.torch.float32
    ones = _pkg.torch.ones((1, 1, d_model), device=device, dtype=dtype)
    with _pkg.torch.no_grad():
        return _pkg.RmsNormWeightConvention.DIRECT_WEIGHT.value, norm_mod(ones)[0, 0].detach().float(), eps


def _get_norm_multiplier(
    norm_mod: Optional[nn.Module],
    d_model: int,
    device: torch.device,
    *,
    model: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Extract exact per-coordinate RMSNorm multiplier (`s = w` on `Qwen3` vs `s = 1 + w` on `Qwen3.5`)."""
    _, scale, _ = _pkg.inspect_hf_norm_spec(norm_mod, d_model, device, model=model)
    return scale


def apply_exact_rmsnorm(h: torch.Tensor, eff_scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply `h * rsqrt(mean(h^2) + eps) * eff_scale` in `float32` matching HF accumulation order."""
    hf = h.float()
    inv_rms = _pkg.torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (hf * inv_rms) * eff_scale.to(device=hf.device, dtype=_pkg.torch.float32)


def _get_unembedding_and_final_norm(model: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    lm = _pkg._unwrap_language_model(model)
    if hasattr(model, "lm_head") and getattr(model.lm_head, "weight", None) is not None:
        w_u = model.lm_head.weight.detach().float()
    elif hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
        w_u = model.language_model.lm_head.weight.detach().float()
    elif hasattr(lm, "embed_tokens") and getattr(lm.embed_tokens, "weight", None) is not None:
        w_u = lm.embed_tokens.weight.detach().float()
    else:
        raise AttributeError(f"Cannot locate lm_head or tied embed_tokens on {type(model).__name__}")
    final_norm = getattr(lm, "norm", None) or getattr(model, "norm", None)
    final_norm_w = _pkg._get_norm_multiplier(final_norm, w_u.shape[1], w_u.device, model=model)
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
    layers = _pkg._get_layers(model)
    device = next(model.parameters()).device
    w_u, _ = _pkg._get_unembedding_and_final_norm(model)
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

            with _pkg.torch.no_grad():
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
        h_t = _pkg.torch.stack(h_lists[l], dim=0) if h_lists[l] else _pkg.torch.empty((0, hidden_size), device=device)
        x_t = _pkg.torch.stack(x_lists[l], dim=0) if x_lists[l] else _pkg.torch.empty((0, hidden_size), device=device)
        out[l] = (h_t, x_t)
    return out


def _collect_layer_io(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _pkg._collect_multi_layer_io(model, tokenizer, prompts, [layer_idx])[layer_idx]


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
    mlp = _pkg._get_layers(model)[layer_idx].mlp
    wg = mlp.gate_proj.weight.detach().float().cpu()
    wu = mlp.up_proj.weight.detach().float().cpu()
    wd = mlp.down_proj.weight.detach().float().cpu()
    d_norm = wd.norm(dim=0)
    if fit_states is not None and fit_states.numel() > 0:
        x_cpu = fit_states.detach().float().cpu()
        act = (_pkg.F.silu(x_cpu @ wg.T) * (x_cpu @ wu.T)).abs() * d_norm.unsqueeze(0)
        score = act.max(dim=0).values
    else:
        score = wg.norm(dim=1) * wu.norm(dim=1) * d_norm
    top_idx = _pkg.torch.argsort(score)[:count].tolist()
    return [(int(idx), float(score[idx].item())) for idx in top_idx]


def whiten_readout_against_final_norm(
    unscaled: torch.Tensor,
    final_norm_w: torch.Tensor,
    lam_rel: float = 0.10,
) -> torch.Tensor:
    """Closed-form ridge Gram whitening `δh_j = (s_j / (s_j^2 + λ_eff)) * u_j` against final RMSNorm
    scale `s_j`, eliminating `s_j^2` (`6400×`) outlier-channel hijacking (`"ElBlocked"`).
    """
    s = final_norm_w.to(device=unscaled.device, dtype=_pkg.torch.float32)
    u = unscaled.to(dtype=_pkg.torch.float32)
    s2 = s * s
    active_s2 = s2[s2 > 1e-12]
    med_s2 = float(active_s2.median().item()) if int(active_s2.numel()) > 0 else 1.0
    lam_eff = max(float(lam_rel) * max(med_s2, 1e-6), 1e-8)
    w = (s / (s2 + lam_eff)) * u
    wn = _pkg.torch.linalg.norm(w, dim=-1, keepdim=True)
    return _pkg.torch.where(wn > 1e-8, w / wn, w)


def probe_turn_close_token_id(tokenizer: Any) -> Optional[int]:
    """Derive the checkpoint's turn-close readout token (`Cold-Seam-3`: `151645` Qwen, `200020` Phi-4,
    `128009` Llama-3) with zero hardcoded family strings by formatting a 1-turn dummy `[user, assistant='y']`
    chat template and locating the token immediately following `'y'`.
    """
    if not hasattr(tokenizer, "apply_chat_template"):
        return getattr(tokenizer, "eos_token_id", None)
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
    marker = "PORTIA_TURN_CLOSE_PROBE_Y_987654"
    msgs_m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": marker}]
    try:
        rendered = tokenizer.apply_chat_template(msgs_m, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs_m, tokenize=False, add_generation_prompt=False)
    idx = rendered.find(marker)
    if idx < 0:
        _ = msgs
        return getattr(tokenizer, "eos_token_id", None)
    tail = rendered[idx + len(marker) :]
    tail_ids = tokenizer.encode(tail, add_special_tokens=False)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tid in tail_ids:
        if tid is not None and tid != unk_id:
            return int(tid)
    return getattr(tokenizer, "eos_token_id", None)


def compute_dual_gram_readout(
    w_u: torch.Tensor,
    final_norm_w: torch.Tensor,
    pos_token_ids: List[int],
    neg_token_ids: List[int],
    lam: float = 0.10,
    whiten_norm_outliers: bool = False,
) -> torch.Tensor:
    """Dual Gram unembedding readout `v = normalize(V^T (V V^T + lam I)^{-1} 1)`."""
    device = w_u.device
    d_model = w_u.shape[1]
    if whiten_norm_outliers:
        s = final_norm_w.to(device=device, dtype=_pkg.torch.float32)
        s2 = s * s
        act_s2 = s2[s2 > 1e-12]
        med_s2 = float(act_s2.median().item()) if int(act_s2.numel()) > 0 else 1.0
        lam_eff = max(float(lam) * max(med_s2, 1e-6), 1e-8)
        w_eff = w_u.to(dtype=_pkg.torch.float32) * (s / (s2 + lam_eff)).unsqueeze(0)
    else:
        w_eff = w_u * final_norm_w.unsqueeze(0)

    fibers: List[torch.Tensor] = []
    if pos_token_ids and neg_token_ids:
        for p_id in pos_token_ids:
            for n_id in neg_token_ids:
                if p_id == n_id:
                    continue
                diff = w_eff[p_id] - w_eff[n_id]
                d_norm = _pkg.torch.linalg.norm(diff)
                if d_norm > 1e-8:
                    fibers.append(diff / d_norm)

    if not fibers:
        w_pos = w_eff[pos_token_ids].mean(dim=0) if pos_token_ids else _pkg.torch.zeros(d_model, device=device)
        w_neg = w_eff[neg_token_ids].mean(dim=0) if neg_token_ids else _pkg.torch.zeros(d_model, device=device)
        c = w_pos - w_neg
        return c / (_pkg.torch.linalg.norm(c) + 1e-8)

    v_mat = _pkg.torch.stack(fibers, dim=0)
    m_fibers = v_mat.shape[0]
    gram_dual = (v_mat @ v_mat.T) + lam * _pkg.torch.eye(m_fibers, device=device, dtype=_pkg.torch.float32)
    ones = _pkg.torch.ones(m_fibers, device=device, dtype=_pkg.torch.float32)
    try:
        alpha = _pkg.torch.linalg.solve(gram_dual, ones)
        v = v_mat.T @ alpha
    except Exception:
        v = v_mat.mean(dim=0)

    v_norm = _pkg.torch.linalg.norm(v)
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

    resolved_dev = device or ("cuda" if _pkg.torch.cuda.is_available() else "cpu")
    tokenizer, model, _rev, resolved_path = _load_checkpoint_local_first(
        requested_model=model_id,
        resolved_model=model_id,
        load_dtype=dtype if resolved_dev != "cpu" else _pkg.torch.float32,
        transformers_mod=transformers,
        cached_file_fn=cached_file,
        auto_config_cls=AutoConfig,
        auto_tokenizer_cls=AutoTokenizer,
        auto_model_cls=AutoModelForCausalLM,
        target_device=resolved_dev,
    )
    first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
    if first_param is None or (
        str(first_param.device) != str(resolved_dev)
        and first_param.device.type != str(resolved_dev).split(":")[0]
    ):
        model.to(resolved_dev)
    model.eval()
    return model, tokenizer, resolved_path


def model_supports_logits_to_keep(model: Any) -> bool:
    """Return True when `model.forward` (or callable `model`) accepts `logits_to_keep`."""
    target = getattr(model, "forward", model)
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    if "logits_to_keep" in params:
        return True
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return bool(has_var_kw and hasattr(model, "lm_head") and hasattr(model, "config"))


def logits_to_keep_kwargs(
    model: Any,
    logits_to_keep: int = 1,
    *,
    pos: Optional[int] = None,
    seq_len: Optional[int] = None,
) -> Dict[str, int]:
    """Build `{'logits_to_keep': k}` iff `model` supports it and `pos` targets the final token."""
    if logits_to_keep is None or int(logits_to_keep) <= 0:
        return {}
    if pos is not None:
        if seq_len is not None:
            eff_pos = int(pos) if int(pos) >= 0 else int(seq_len) + int(pos)
            if eff_pos != int(seq_len) - 1:
                return {}
        elif int(pos) != -1:
            return {}
    if model_supports_logits_to_keep(model):
        return {"logits_to_keep": int(logits_to_keep)}
    return {}


def slice_sequence_to_pos(seq: torch.Tensor, pos: Optional[int] = None) -> Tuple[torch.Tensor, int]:
    """Slice `[B, T, ...]` to `seq[:, :eff_pos + 1]` when `pos` targets an interior token `0 <= eff_pos < T - 1`."""
    if seq.ndim < 2 or int(seq.shape[1]) <= 0:
        raise ValueError(f"Expected sequence tensor with shape [B, T >= 1, ...], got {tuple(seq.shape)}")
    seq_len = int(seq.shape[1])
    if pos is None or int(pos) == -1:
        return seq, seq_len - 1
    eff_pos = int(pos) if int(pos) >= 0 else seq_len + int(pos)
    if not 0 <= eff_pos < seq_len:
        raise IndexError(f"Token position {pos} out of bounds for sequence length {seq_len}")
    if eff_pos < seq_len - 1:
        return seq[:, : eff_pos + 1], eff_pos
    return seq, eff_pos


def select_last_token_logits(
    logits: torch.Tensor,
    *,
    pos: int = -1,
    seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Extract `[B, V]` logits at `pos` across `[B, 1, V]` (`logits_to_keep=1`), `[B, T, V]`, or `[B, V]`."""
    if logits.ndim == 3:
        if int(logits.shape[1]) == 1:
            if int(pos) != -1 and (
                seq_len is None or (int(pos) if int(pos) >= 0 else int(seq_len) + int(pos)) != int(seq_len) - 1
            ):
                raise ValueError(f"Cannot index interior token position {pos} from [B, 1, V] tail-only logits")
            return logits[:, -1, :]
        return logits[:, int(pos), :]
    if logits.ndim == 2:
        return logits
    raise ValueError(f"Expected 2D or 3D logits tensor, got shape {tuple(logits.shape)}")
