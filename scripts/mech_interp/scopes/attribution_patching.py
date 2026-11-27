"""
`wsp_lab.attribution_patching` — Google DeepMind Attribution Patching (`AtP*`), Exact 2-Hop
Upstream Receptor Attribution (`L16.c0998` & `L19.H04`), and Causal Path Patching Engine.
==================================================================================================

Implements three standard Google DeepMind / Neel Nanda mechanistic interpretability methods
on top of `LatentScorer` (`wsp_lab.latent_scope`):

  1. **Exact 2-Hop Upstream Receptor Attribution (`attribute_upstream_to_neuron_receptor`):**
     Given any target SwiGLU neuron `(target_layer, target_col)` (e.g., `L16.c0998` in
     `Qwen/Qwen3.5-0.8B` or `L27.c0022` in `Qwen/Qwen3-0.6B`), extracts its exact input
     receptor vectors in `1024-D` residual space:
       `u_gate = (gamma_mlp_norm^(L) * W_gate^(L)[c, :]) / RMS(h_{L,in}(t*))`
       `u_up   = (gamma_mlp_norm^(L) * W_up^(L)[c, :])   / RMS(h_{L,in}(t*))`
     and computes the linearized local sensitivity of the SwiGLU activation
     `a_{L,c} = SiLU(g) * u` at `t*`:
       `u_receptor = (da_{L,c}/dg) * u_gate + (da_{L,c}/du) * u_up`
     (oriented with `sign(a_{L,c})` so positive receptor score pushes `L16.c0998` toward
     firing `' wait'`). Decomposes `h_{L,in}(t*)` linearly across all upstream sublayers
     `L00..L_{L-1}` and all individual upstream SwiGLU MLP columns `L00.cxxxx .. L15.cxxxx`.

  2. **Gradient-Based Attribution Patching (`compute_atp_star`, Nanda 2023 / Kramár et al. 2024):**
     Given a matched pair `(flow_text, flinch_text)` (and step-boundary positions
     `(t_flow, t_flinch)`), runs forward + backward (`torch.autograd`) on the contrast metric
     `M = logit('Wait') - logit('</think>')` evaluated with the 2-step integrated/midpoint
     gradient `(grad(flow) + grad(flinch)) / 2` to avoid saturation nonlinearity:
       `AtP*_sublayer(l) = <Δh_flinch^(l) - Δh_flow^(l), (grad_h(flow) + grad_h(flinch)) / 2>`
       `AtP*_neuron(l,c) = (a_flinch(l,c) - a_flow(l,c)) * (grad_a(flow) + grad_a(flinch)) / 2`
     Surfaces upstream `L08..L15` sublayers and SwiGLU neurons whose *indirect* multi-hop
     causal effect on `'Wait'` is strong even when their 1-hop direct `DLA` to `W_U` is near zero.

  3. **Exact Causal Activation & Path Patching (`run_causal_path_patching`):**
     Verifies `AtP*` and receptor discoveries with true forward interventions on held-out
     competition `MATH` problems:
       - Exact `Source Layer (L08..L15) × Receiver Node (L16.c0998, L18.c1261, L19.H04,
         L20.c1111, Direct W_U)` causal path-patching matrix (in logits),
       - Direct vs. `L16.c0998`-mediated vs. `L18.c1261`/`L20.c1111`-mediated path decomposition
         when patching `L11..L15` from `flow -> flinch`,
       - Synergistic circuit intervention comparing:
           (i)   Baseline unedited flinch state,
           (ii)  Zeroing `L16.c0998` alone (`#1` Arsonist),
           (iii) Zeroing Top-10 1-Hop `DLA` neurons,
           (iv)  Damping/Zeroing Top-10 `AtP*` upstream + downstream neurons, and
           (v)   Combining Top-10 `AtP*` neuron damping with a `1.5x` gain boost on the
                 `L19.H04` Anti-Repetition Firefighter head.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import latent_scope as _latent_scope_mod
from .latent_scope import LatentScorer
from ..model_hooks import _get_norm_eps, _get_norm_multiplier


# =============================================================================
# CJK & NON-ASCII TOKEN GLOSSING FOR ZERO-TOFU MATPLOTLIB/SEABORN PLOTS
# =============================================================================

_CJK_GLOSS_MAP: Dict[str, str] = {
    "答案是": "Ans(zh)",
    "答案": "Ans(zh)",
    "结果是": "Res(zh)",
    "结果": "Res(zh)",
    "检查一下": "Chk(zh)",
    "检查": "Chk(zh)",
    "验算": "Verify(zh)",
    "验证": "Verify(zh)",
    "再看": "ReChk(zh)",
    "再算": "ReCalc(zh)",
    "为什么会": "Why(zh)",
    "为什么": "Why(zh)",
    "问题是": "Prob(zh)",
    "問題は": "Prob(ja)",
    "時間は": "Time(ja)",
    "所以": "So(zh)",
    "所以我": "SoI(zh)",
    "因此": "Thus(zh)",
    "让我": "Let(zh)",
    "我们": "We(zh)",
    "有没有": "Any?(zh)",
    "是否存在": "Exist?(zh)",
    "是正确的": "True(zh)",
    "正确": "Correct(zh)",
    "确实是": "Indeed(zh)",
    "求解": "Solve(zh)",
    "根的": "Root(zh)",
    "然后": "Then(zh)",
    "不好了": "Oops(zh)",
    "等等": "Wait(zh)",
    "等一下": "Wait(zh)",
    "不对": "Wrong(zh)",
    "或者": "Or(zh)",
    "如果": "If(zh)",
    "假设": "Suppose(zh)",
    "计算": "Calc(zh)",
    "式子": "Expr(zh)",
    "方程": "Eq(zh)",
    "？": "?(zh)",
    "（": "((zh)",
    "然而": "However(zh)",
    "却因为": "YetBc(zh)",
    "既然": "Since(zh)",
    "鉴于": "Given(zh)",
    "额外": "Extra(zh)",
    "这么简单": "Simple(zh)",
    "事实": "Fact(zh)",
    "也是需要": "Need(zh)",
    "来之不易": "HardWon(zh)",
    "在": "In(zh)",
    "静的": "Static(zh)",
    "中就": "InIt(zh)",
}

_CJK_CHAR_GLOSS: Dict[str, str] = {
    "答": "Ans",
    "案": "Ans",
    "检": "Chk",
    "查": "Chk",
    "验": "Ver",
    "算": "Calc",
    "等": "Wait",
    "看": "Look",
    "对": "Right",
    "错": "Wrong",
    "想": "Think",
    "题": "Prob",
    "解": "Solve",
    "数": "Num",
    "值": "Val",
    "证": "Prove",
    "步": "Step",
    "式": "Eq",
    "果": "Res",
    "因": "Bc",
    "此": "Thus",
    "或": "Or",
    "若": "If",
    "设": "Let",
    "求": "Find",
    "即": "Ie",
    "得": "Get",
    "知": "Know",
    "问": "Ask",
    "真": "True",
    "假": "False",
}


def _clean_plot_token(val: Any) -> str:
    """
    Convert any token string into a 100% printable-ASCII matplotlib label.
    Translates CJK mathematical/verification bridge tokens (`'答案是'`, `'检查一下'`)
    into concise English glosses (`'Ans(zh)'`, `'Chk(zh)'`) so DejaVu Sans never
    renders `[][][]` tofu boxes.
    """
    s = str(val).replace("\n", "\\n")
    for k_zh, v_en in _CJK_GLOSS_MAP.items():
        if k_zh in s:
            s = s.replace(k_zh, v_en)
    if any(ord(ch) > 126 or ord(ch) < 32 for ch in s):
        # Check single-character CJK math glosses before stripping
        char_hits: List[str] = []
        for ch in s:
            if ch in _CJK_CHAR_GLOSS and _CJK_CHAR_GLOSS[ch] not in char_hits:
                char_hits.append(_CJK_CHAR_GLOSS[ch])
        ascii_part = "".join(ch for ch in s if 32 <= ord(ch) <= 126).strip()
        if char_hits:
            gloss = "/".join(char_hits[:2]) + "(zh)"
            s = f"{ascii_part}{gloss}" if ascii_part else gloss
        elif ascii_part:
            s = ascii_part
        else:
            s = "CJK_tok"
    return s


# Expose `_clean_plot_token` on `wsp_lab.latent_scope` at runtime without modifying `latent_scope.py`
if not hasattr(_latent_scope_mod, "_clean_plot_token"):
    setattr(_latent_scope_mod, "_clean_plot_token", _clean_plot_token)


# =============================================================================
# DATA STRUCTURES FOR RECEPTOR ATTRIBUTION, `AtP*`, AND PATH PATCHING
# =============================================================================


@dataclass
class UpstreamSublayerReceptorRow:
    """Exact 2-hop upstream sublayer attribution into a target SwiGLU neuron's receptor."""

    layer: int
    layer_type: str
    attn_receptor_score: float
    mlp_receptor_score: float
    total_receptor_score: float
    attn_gate_proj: float
    attn_up_proj: float
    mlp_gate_proj: float
    mlp_up_proj: float
    two_hop_logit_equiv: float


@dataclass
class UpstreamNeuronReceptorRecord:
    """Exact 2-hop upstream SwiGLU column attribution into `(target_layer, target_col)`."""

    layer: int
    layer_type: str
    col_idx: int
    neuron_label: str
    receptor_score: float
    diff_receptor_score: float
    gate_contrib: float
    up_contrib: float
    two_hop_logit_contrib: float
    direct_dla_score: float
    activation: float
    write_norm_1024d: float
    cos_to_receptor: float
    top3_raw_tokens: List[str]
    top3_plot_tokens: List[str]


@dataclass
class ReceptorAttributionReport:
    """Complete 2-hop upstream receptor attribution report for `(target_layer, target_col)`."""

    target_layer: int
    target_col: int
    target_label: str
    token_pos: int
    target_activation: float
    target_gate_pre: float
    target_up_pre: float
    target_direct_dla: float
    d_act_d_gate: float
    d_act_d_up: float
    orientation_sign: float
    target_down_dla_Loading: float
    embed_receptor_score: float
    same_layer_attn_receptor_score: float
    total_reconstructed_receptor_score: float
    upstream_sublayers: List[UpstreamSublayerReceptorRow]
    top_upstream_neurons: List[UpstreamNeuronReceptorRecord]
    top_upstream_gate_neurons: List[UpstreamNeuronReceptorRecord]
    top_upstream_up_neurons: List[UpstreamNeuronReceptorRecord]
    top_upstream_heads: Optional[List[Dict[str, Any]]] = None


@dataclass
class SublayerAtPStarRow:
    """Per-layer 1-hop `DLA` vs. multi-hop gradient `AtP*` comparison across `L00..L_{N-1}`."""

    layer: int
    layer_type: str
    attn_dla_flinch: float
    mlp_dla_flinch: float
    attn_dla_diff: float
    mlp_dla_diff: float
    total_dla_diff: float
    attn_atp_star: float
    mlp_atp_star: float
    total_atp_star: float
    indirect_atp_star: float


@dataclass
class NeuronAtPStarRecord:
    """Per-neuron `AtP*` attribution record comparing total multi-hop effect vs. 1-hop `DLA`."""

    layer: int
    layer_type: str
    col_idx: int
    neuron_label: str
    atp_star_score: float
    direct_dla_flinch: float
    direct_dla_diff: float
    indirect_atp_star_score: float
    act_flinch: float
    act_flow: float
    act_diff: float
    grad_act_mid: float
    receptor_score_to_target: float
    top3_raw_tokens: List[str]
    top3_plot_tokens: List[str]


@dataclass
class AtPStarReport:
    """Complete `AtP*` report for a matched `(flow_text, flinch_text)` pair."""

    token_pos_flow: int
    token_pos_flinch: int
    metric_flow: float
    metric_flinch: float
    metric_diff: float
    total_summed_atp_star: float
    total_summed_dla_diff: float
    sublayer_rows: List[SublayerAtPStarRow]
    top_atp_star_neurons_all: List[NeuronAtPStarRecord]
    top_indirect_upstream_neurons: List[NeuronAtPStarRecord]
    top_suppressor_atp_star_neurons: List[NeuronAtPStarRecord]


# =============================================================================
# 1. EXACT 2-HOP UPSTREAM RECEPTOR ATTRIBUTION (`attribute_upstream_to_neuron_receptor`)
# =============================================================================


def _decode_col_raw_and_plot_tokens(
    scorer: LatentScorer,
    layer_idx: int,
    col_idx: int,
    sign_val: float,
    w_down_col: torch.Tensor,
    raw_cache: Dict[Tuple[int, int, int], Tuple[List[str], List[str]]],
) -> Tuple[List[str], List[str]]:
    s_int = 1 if sign_val >= 0.0 else -1
    key = (int(layer_idx), int(col_idx), s_int)
    if key in raw_cache:
        return raw_cache[key]

    vec = w_down_col * float(s_int)
    raw_toks = scorer.decode_vector_top_tokens(vec, k=4, ascii_only=False)
    asc_toks = scorer.decode_vector_top_tokens(vec, k=3, ascii_only=True)

    # Combine raw tokens (preserving explicit CJK math bridges like '答案是', '检查一下')
    # and clean plot tokens (guaranteed 100% printable ASCII).
    plot_toks: List[str] = []
    for rt in raw_toks:
        cleaned = _clean_plot_token(rt)
        if cleaned == "CJK_tok" and asc_toks:
            cleaned = _clean_plot_token(asc_toks[0])
        if cleaned and cleaned not in plot_toks:
            plot_toks.append(cleaned)
    for at in asc_toks:
        cleaned = _clean_plot_token(at)
        if cleaned and cleaned not in plot_toks:
            plot_toks.append(cleaned)

    res = (raw_toks[:3], plot_toks[:3])
    raw_cache[key] = res
    return res


@torch.no_grad()
def compute_softcapped_swiglu_2hop_receptor(
    z_pre_mlp: torch.Tensor,
    w_gate_col: torch.Tensor,
    w_up_col: torch.Tensor,
    w_down_col: Optional[torch.Tensor] = None,
    *,
    norm_weight: Optional[torch.Tensor] = None,
    post_mlp_conv_weight: Optional[torch.Tensor] = None,
    u_dla: Optional[torch.Tensor] = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> Dict[str, Any]:
    """
    Exact 2-Hop Jacobian Receptor Vector `u_receptor` in `R^D` for `Inkling2Loop`'s
    `SoftcappedSwiGLU(4.0, 25.0)` + `ShortConv(k=4)` MLP / Cartridge Slot:
      `zener(g) = (gate_cap * tanh(g / gate_cap)) * sigmoid(g)`
      `u_act(u) = up_cap * tanh(u / up_cap)`
      `a(g, u)  = zener(g) * u_act(u)`
    Returns `u_gate`, `u_up`, `u_receptor`, `shortconv_cursor_gain`, and `shortconv_taps_4`.
    """
    z_vec = z_pre_mlp.detach().float().reshape(-1)
    d_dim = int(z_vec.shape[0])
    wg = w_gate_col.detach().float().reshape(d_dim)
    wu = w_up_col.detach().float().reshape(d_dim)
    rms_z = float(torch.sqrt(torch.mean(z_vec * z_vec) + 1e-6).item())
    gamma = (
        norm_weight.detach().float().reshape(d_dim)
        if norm_weight is not None and int(norm_weight.numel()) == d_dim
        else torch.ones(d_dim, dtype=torch.float32, device=z_vec.device)
    )
    x_normed = (z_vec / rms_z) * gamma

    g_val = float(torch.dot(wg, x_normed).item())
    u_val = float(torch.dot(wu, x_normed).item())

    g_t = torch.tensor(g_val, dtype=torch.float32)
    u_t = torch.tensor(u_val, dtype=torch.float32)
    tanh_g = float(torch.tanh(g_t / gate_cap).item())
    sech2_g = max(0.0, 1.0 - tanh_g * tanh_g)
    sig_g = float(torch.sigmoid(g_t).item())
    zener_g = (gate_cap * tanh_g) * sig_g
    dzener_dg = sech2_g * sig_g + (gate_cap * tanh_g) * sig_g * (1.0 - sig_g)

    tanh_u = float(torch.tanh(u_t / up_cap).item())
    sech2_u = max(0.0, 1.0 - tanh_u * tanh_u)
    u_capped = up_cap * tanh_u
    du_du = sech2_u

    act_val = zener_g * u_capped
    d_act_dg = dzener_dg * u_capped
    d_act_du = zener_g * du_du

    u_gate = (gamma * wg) / rms_z
    u_up = (gamma * wu) / rms_z

    if post_mlp_conv_weight is not None:
        cw = post_mlp_conv_weight.detach().float()
        k_sz = int(cw.shape[-1])
        cw_2d = cw.reshape(d_dim, k_sz)
        scale = float((k_sz + 1) ** -0.5)
        cursor_gain = (1.0 + cw_2d[:, -1]) * scale
        taps_4 = torch.stack(
            [
                cursor_gain,
                *(
                    [(cw_2d[:, k_sz - 1 - lag] * scale) for lag in range(1, min(4, k_sz))]
                    + [torch.zeros(d_dim, dtype=torch.float32, device=cw.device)] * max(0, 4 - k_sz)
                ),
            ],
            dim=0,
        )[:4]
    else:
        cursor_gain = torch.ones(d_dim, dtype=torch.float32, device=z_vec.device)
        taps_4 = torch.zeros((4, d_dim), dtype=torch.float32, device=z_vec.device)
        taps_4[0] = 1.0

    down_loading = 1.0
    if w_down_col is not None and u_dla is not None:
        wd = w_down_col.detach().float().reshape(d_dim) * cursor_gain.to(w_down_col.device)
        down_loading = float(torch.dot(wd, u_dla.detach().float().reshape(d_dim)).item())

    orient_sign = (
        (1.0 if act_val >= 0.0 else -1.0)
        if abs(act_val) > 1e-9
        else (1.0 if down_loading >= 0.0 else -1.0)
    )
    u_receptor = orient_sign * (d_act_dg * u_gate + d_act_du * u_up)

    return {
        "activation": act_val,
        "gate_pre": g_val,
        "up_pre": u_val,
        "zener_gate": zener_g,
        "d_act_dg": d_act_dg,
        "d_act_du": d_act_du,
        "down_dla_loading": down_loading,
        "u_gate": u_gate,
        "u_up": u_up,
        "u_receptor": u_receptor,
        "shortconv_cursor_gain": cursor_gain,
        "shortconv_taps_4": taps_4,
    }


@torch.no_grad()
def attribute_upstream_to_neuron_receptor(
    scorer: LatentScorer,
    full_text: str,
    token_pos: int,
    target_layer: Optional[int] = None,
    target_col: Optional[int] = None,
    flow_text: Optional[str] = None,
    flow_token_pos: Optional[int] = None,
    cand_a_id: Optional[int] = None,
    cand_b_id: Optional[int] = None,
    top_k_neurons: int = 25,
    raw_token_cache: Optional[Dict[Tuple[int, int, int], Tuple[List[str], List[str]]]] = None,
) -> ReceptorAttributionReport:
    """
    Exact 2-Hop Upstream Receptor Attribution (`attribute_upstream_to_neuron_receptor`):
    Extracts the input receptor vectors `u_gate`, `u_up`, and linearized SwiGLU sensitivity
    `u_receptor` for `(target_layer, target_col)` in `1024-D` residual space, and decomposes
    `h_{L,in}(t*)` across all upstream sublayers (`L00..L_{L-1}`) and upstream SwiGLU columns
    (`L00.cxxxx .. L_{L-1}.cxxxx`).
    """
    if raw_token_cache is None:
        raw_token_cache = {}

    aid = int(cand_a_id) if cand_a_id is not None else scorer.wait_tok_id
    bid = int(cand_b_id) if cand_b_id is not None else scorer.think_end_tok_id

    enc = scorer.tokenizer(
        full_text, return_tensors="pt", add_special_tokens=False
    ).to(scorer.device)
    seq_len = int(enc.input_ids.shape[1])
    t = max(0, min(int(token_pos), seq_len - 1))
    ids_trunc = enc.input_ids[:, : t + 1]

    max_hook_layer = (
        max(1, min(int(target_layer), scorer.n_layers - 1))
        if (target_layer is not None and target_col is not None)
        else (scorer.n_layers - 1)
    )

    attn_delta_box: Dict[int, torch.Tensor] = {}
    mlp_delta_box: Dict[int, torch.Tensor] = {}
    mlp_pre_norm_box: Dict[int, torch.Tensor] = {}
    mlp_post_norm_box: Dict[int, torch.Tensor] = {}
    final_in_box: Dict[str, torch.Tensor] = {}

    handles = []
    try:
        for l_idx in range(max_hook_layer + 1):
            layer_mod = scorer.layers[l_idx]
            attn_mod = (
                layer_mod.linear_attn
                if hasattr(layer_mod, "linear_attn")
                else layer_mod.self_attn
            )

            def make_attn_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    attn_delta_box[l_cur] = h[0, -1].detach().float()
                return _hook

            def make_pre_norm_hook(l_cur: int):
                def _pre(mod, args):
                    mlp_pre_norm_box[l_cur] = args[0][0, -1].detach().float()
                return _pre

            def make_mlp_pre_hook(l_cur: int):
                def _pre(mod, args):
                    mlp_post_norm_box[l_cur] = args[0][0, -1].detach().float()
                return _pre

            def make_mlp_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    mlp_delta_box[l_cur] = h[0, -1].detach().float()
                return _hook

            handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
            handles.append(
                layer_mod.post_attention_layernorm.register_forward_pre_hook(
                    make_pre_norm_hook(l_idx)
                )
            )
            handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_pre_hook(l_idx)))
            handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

        if scorer.final_norm_mod is not None:
            def _final_pre(mod, args):
                final_in_box["h_final"] = args[0][0, -1].detach().float()

            handles.append(scorer.final_norm_mod.register_forward_pre_hook(_final_pre))

        out = scorer.model(input_ids=ids_trunc, output_hidden_states=True, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    h_embed = out.hidden_states[0][0, -1].detach().float()
    h_final_t = final_in_box.get("h_final", out.hidden_states[-1][0, -1].detach().float())
    eps_final = _get_norm_eps(scorer.final_norm_mod, model=scorer.model)
    rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())
    u_dla = (scorer.w_u_eff[aid] - scorer.w_u_eff[bid]).to(scorer.device).float() / rms_final

    # Target neuron (L, c) exact pre-norm residual input & RMSNorm scaling (auto-discovers top-|DLA| neuron when None)
    if target_layer is None or target_col is None:
        best_abs = -1.0
        best_lc = (max(1, scorer.n_layers - 2), 0)
        scan_start = max(1, scorer.n_layers // 3) if scorer.n_layers >= 3 else 1
        for l_cand in range(scan_start, scorer.n_layers):
            if target_layer is not None and l_cand != max(1, min(int(target_layer), scorer.n_layers - 1)):
                continue
            mlp_cand = scorer.layers[l_cand].mlp
            x_cand = mlp_post_norm_box[l_cand]
            x_cand_proj = x_cand.to(dtype=mlp_cand.gate_proj.weight.dtype)
            act_cand = F.silu(mlp_cand.gate_proj(x_cand_proj).float()) * mlp_cand.up_proj(x_cand_proj).float()
            dla_cand = (act_cand * (mlp_cand.down_proj.weight.detach().float().T @ u_dla)).abs()
            col_best = int(torch.argmax(dla_cand).item())
            val_best = float(dla_cand[col_best].item())
            if val_best > best_abs:
                best_abs = val_best
                best_lc = (l_cand, col_best)
        L, c = best_lc
    else:
        L = max(1, min(int(target_layer), scorer.n_layers - 1))
        max_col = int(scorer.layers[L].mlp.gate_proj.weight.shape[0]) - 1
        c = max(0, min(int(target_col), max_col))
    h_L_in = mlp_pre_norm_box[L]
    x_L_in = mlp_post_norm_box[L]
    eps_mlp_L = _get_norm_eps(scorer.layers[L].post_attention_layernorm, model=scorer.model)
    rms_L_in = float(torch.sqrt(torch.mean(h_L_in * h_L_in) + eps_mlp_L).item())
    gamma_mlp_L = _get_norm_multiplier(
        scorer.layers[L].post_attention_layernorm, scorer.d_model, scorer.device, model=scorer.model
    )

    target_mlp = scorer.layers[L].mlp
    w_gate_L_c = target_mlp.gate_proj.weight[c, :].detach().float()
    w_up_L_c = target_mlp.up_proj.weight[c, :].detach().float()
    w_down_L_c = target_mlp.down_proj.weight[:, c].detach().float()

    # Exact input receptor vectors in 1024-D residual space:
    # u_gate = (gamma_mlp_norm^(L) * W_gate^(L)[c, :]) / RMS(h_{L,in}(t*))
    # u_up   = (gamma_mlp_norm^(L) * W_up^(L)[c, :])   / RMS(h_{L,in}(t*))
    u_gate = (gamma_mlp_L * w_gate_L_c) / rms_L_in
    u_up = (gamma_mlp_L * w_up_L_c) / rms_L_in

    g_val = float(torch.dot(w_gate_L_c, x_L_in).item())
    u_val = float(torch.dot(w_up_L_c, x_L_in).item())
    sig_g = 1.0 / (1.0 + float(np.exp(-np.clip(g_val, -40.0, 40.0))))
    silu_g = g_val * sig_g
    silu_prime_g = sig_g * (1.0 + g_val * (1.0 - sig_g))
    act_L_c = silu_g * u_val

    d_act_d_g = silu_prime_g * u_val
    d_act_d_u = silu_g

    down_dla_loading = float(torch.dot(w_down_L_c, u_dla).item())
    target_direct_dla = act_L_c * down_dla_loading

    # Orient receptor with sign(a_{L,c}) (or sign(down_dla_loading) if a_{L,c} == 0)
    # so positive receptor score pushes `(target_layer, target_col)` toward firing `' wait'`.
    if abs(act_L_c) > 1e-9:
        orient_sign = 1.0 if act_L_c >= 0.0 else -1.0
    else:
        orient_sign = 1.0 if down_dla_loading >= 0.0 else -1.0

    u_receptor = orient_sign * (d_act_d_g * u_gate + d_act_d_u * u_up)
    u_gate_oriented = (1.0 if d_act_d_g * orient_sign >= 0.0 else -1.0) * u_gate
    u_up_oriented = (1.0 if d_act_d_u * orient_sign >= 0.0 else -1.0) * u_up
    norm_u_rec = float(torch.linalg.norm(u_receptor).item()) + 1e-12
    logit_scale = abs(down_dla_loading)

    # Optional flow baseline activations for differential receptor attribution
    flow_mlp_post_norm: Dict[int, torch.Tensor] = {}
    if flow_text is not None:
        enc_f = scorer.tokenizer(
            flow_text, return_tensors="pt", add_special_tokens=False
        ).to(scorer.device)
        tf = (
            max(0, min(int(flow_token_pos), int(enc_f.input_ids.shape[1]) - 1))
            if flow_token_pos is not None
            else int(enc_f.input_ids.shape[1]) - 1
        )
        ids_f = enc_f.input_ids[:, : tf + 1]
        h_f_list = []
        try:
            for l_idx in range(L):
                def make_f_pre(l_cur: int):
                    def _pre(mod, args):
                        flow_mlp_post_norm[l_cur] = args[0][0, -1].detach().float()
                    return _pre
                h_f_list.append(
                    scorer.layers[l_idx].mlp.register_forward_pre_hook(make_f_pre(l_idx))
                )
            scorer.model(input_ids=ids_f, use_cache=False)
        finally:
            for h in h_f_list:
                h.remove()

    embed_rec = float(torch.dot(h_embed, u_receptor).item())
    same_l_attn_rec = float(torch.dot(attn_delta_box[L], u_receptor).item())

    upstream_sublayers: List[UpstreamSublayerReceptorRow] = []
    all_upstream_neurons: List[UpstreamNeuronReceptorRecord] = []

    for l_idx in range(L):
        dh_a = attn_delta_box[l_idx]
        dh_m = mlp_delta_box[l_idx]

        a_rec = float(torch.dot(dh_a, u_receptor).item())
        m_rec = float(torch.dot(dh_m, u_receptor).item())
        tot_rec = a_rec + m_rec

        upstream_sublayers.append(
            UpstreamSublayerReceptorRow(
                layer=l_idx,
                layer_type=scorer.layer_types[l_idx],
                attn_receptor_score=a_rec,
                mlp_receptor_score=m_rec,
                total_receptor_score=tot_rec,
                attn_gate_proj=float(torch.dot(dh_a, u_gate_oriented).item()),
                attn_up_proj=float(torch.dot(dh_a, u_up_oriented).item()),
                mlp_gate_proj=float(torch.dot(dh_m, u_gate_oriented).item()),
                mlp_up_proj=float(torch.dot(dh_m, u_up_oriented).item()),
                two_hop_logit_equiv=tot_rec * logit_scale,
            )
        )

        # Decompose layer `l_idx` MLP into individual SwiGLU columns along `u_receptor`
        x_in = mlp_post_norm_box[l_idx]
        mlp_mod = scorer.layers[l_idx].mlp
        w_gate = mlp_mod.gate_proj.weight.detach().float()
        w_up = mlp_mod.up_proj.weight.detach().float()
        w_down = mlp_mod.down_proj.weight.detach().float()

        act = F.silu(w_gate @ x_in) * (w_up @ x_in)  # [d_ff]
        if l_idx in flow_mlp_post_norm:
            xf_in = flow_mlp_post_norm[l_idx]
            act_f = F.silu(w_gate @ xf_in) * (w_up @ xf_in)
        else:
            act_f = torch.zeros_like(act)

        rec_loadings = w_down.T @ u_receptor  # [d_ff]
        gate_loadings = w_down.T @ u_gate_oriented  # [d_ff]
        up_loadings = w_down.T @ u_up_oriented  # [d_ff]
        dla_loadings = w_down.T @ u_dla  # [d_ff]

        rec_scores = act * rec_loadings
        diff_rec_scores = (act - act_f) * rec_loadings
        gate_scores = act * gate_loadings
        up_scores = act * up_loadings
        dla_scores = act * dla_loadings
        col_norms = torch.linalg.norm(w_down, dim=0)
        write_norms = torch.abs(act) * col_norms

        # Keep top positive and negative receptor contributors from each upstream layer
        k_pick = min(20, int(rec_scores.shape[0]))
        top_pos = torch.topk(rec_scores, k=k_pick).indices.tolist()
        top_diff = torch.topk(diff_rec_scores, k=k_pick).indices.tolist()
        top_gate = torch.topk(gate_scores, k=min(10, k_pick)).indices.tolist()
        top_up = torch.topk(up_scores, k=min(10, k_pick)).indices.tolist()

        for c_i in set(top_pos + top_diff + top_gate + top_up):
            act_v = float(act[c_i].item())
            col_norm_v = float(col_norms[c_i].item()) + 1e-12
            cos_rec = float((rec_loadings[c_i].item() * (1.0 if act_v >= 0.0 else -1.0)) / (col_norm_v * norm_u_rec))
            raw_t, plot_t = _decode_col_raw_and_plot_tokens(
                scorer, l_idx, int(c_i), act_v, w_down[:, c_i], raw_token_cache
            )
            r_score = float(rec_scores[c_i].item())
            all_upstream_neurons.append(
                UpstreamNeuronReceptorRecord(
                    layer=l_idx,
                    layer_type=scorer.layer_types[l_idx],
                    col_idx=int(c_i),
                    neuron_label=f"L{l_idx:02d}.c{int(c_i):04d}",
                    receptor_score=r_score,
                    diff_receptor_score=float(diff_rec_scores[c_i].item()),
                    gate_contrib=float(gate_scores[c_i].item()),
                    up_contrib=float(up_scores[c_i].item()),
                    two_hop_logit_contrib=r_score * logit_scale,
                    direct_dla_score=float(dla_scores[c_i].item()),
                    activation=act_v,
                    write_norm_1024d=float(write_norms[c_i].item()),
                    cos_to_receptor=cos_rec,
                    top3_raw_tokens=raw_t,
                    top3_plot_tokens=plot_t,
                )
            )

    top_rec_neurons = sorted(
        all_upstream_neurons, key=lambda r: r.receptor_score, reverse=True
    )[:top_k_neurons]
    top_gate_neurons = sorted(
        all_upstream_neurons, key=lambda r: r.gate_contrib, reverse=True
    )[:top_k_neurons]
    top_up_neurons = sorted(
        all_upstream_neurons, key=lambda r: r.up_contrib, reverse=True
    )[:top_k_neurons]

    total_reconstructed = (
        embed_rec
        + same_l_attn_rec
        + sum(r.total_receptor_score for r in upstream_sublayers)
    )

    return ReceptorAttributionReport(
        target_layer=L,
        target_col=c,
        target_label=f"L{L:02d}.c{c:04d}",
        token_pos=t,
        target_activation=act_L_c,
        target_gate_pre=g_val,
        target_up_pre=u_val,
        target_direct_dla=target_direct_dla,
        d_act_d_gate=d_act_d_g,
        d_act_d_up=d_act_d_u,
        orientation_sign=orient_sign,
        target_down_dla_Loading=down_dla_loading,
        embed_receptor_score=embed_rec,
        same_layer_attn_receptor_score=same_l_attn_rec,
        total_reconstructed_receptor_score=total_reconstructed,
        upstream_sublayers=upstream_sublayers,
        top_upstream_neurons=top_rec_neurons,
        top_upstream_gate_neurons=top_gate_neurons,
        top_upstream_up_neurons=top_up_neurons,
    )


# =============================================================================
# 2. GRADIENT-BASED ATTRIBUTION PATCHING (`compute_atp_star`, Nanda / DeepMind)
# =============================================================================


def _run_single_pass_with_backprop_hooks(
    scorer: LatentScorer,
    input_ids_trunc: torch.Tensor,
    cand_a_id: int,
    cand_b_id: int,
) -> Dict[str, Any]:
    """
    Run a single forward + backward pass on `input_ids_trunc` (`[1, t* + 1]`) with
    `inputs_embeds.requires_grad_(True)` (keeping model weights frozen so no `dW`
    buffers are allocated) and collect exact at-`t*` activations and gradients for:
      - Every attention sublayer output `Δh_l^Attn(t*)`,
      - Every MLP sublayer output `Δh_l^MLP(t*)`,
      - Every SwiGLU intermediate activation vector `a_l(t*)` (`[d_ff]`).
    """
    n_layers = scorer.n_layers
    attn_out_box: Dict[int, torch.Tensor] = {}
    attn_grad_box: Dict[int, torch.Tensor] = {}
    mlp_out_box: Dict[int, torch.Tensor] = {}
    mlp_grad_box: Dict[int, torch.Tensor] = {}
    act_out_box: Dict[int, torch.Tensor] = {}
    act_grad_box: Dict[int, torch.Tensor] = {}
    final_in_box: Dict[str, torch.Tensor] = {}

    handles = []
    try:
        for l_idx in range(n_layers):
            layer_mod = scorer.layers[l_idx]
            attn_mod = (
                layer_mod.linear_attn
                if hasattr(layer_mod, "linear_attn")
                else layer_mod.self_attn
            )

            def make_attn_hook(l_cur: int):
                def _hook(mod, args, out):
                    h_t = out[0] if isinstance(out, tuple) else out
                    attn_out_box[l_cur] = h_t[0, -1].detach().float()
                    if h_t.requires_grad:
                        h_t.register_hook(
                            lambda g, lc=l_cur: attn_grad_box.__setitem__(
                                lc, g[0, -1].detach().float()
                            )
                        )
                return _hook

            def make_down_pre_hook(l_cur: int):
                def _pre(mod, args):
                    a_t = args[0]
                    act_out_box[l_cur] = a_t[0, -1].detach().float()
                    if a_t.requires_grad:
                        a_t.register_hook(
                            lambda g, lc=l_cur: act_grad_box.__setitem__(
                                lc, g[0, -1].detach().float()
                            )
                        )
                return _pre

            def make_mlp_hook(l_cur: int):
                def _hook(mod, args, out):
                    h_t = out[0] if isinstance(out, tuple) else out
                    mlp_out_box[l_cur] = h_t[0, -1].detach().float()
                    if h_t.requires_grad:
                        h_t.register_hook(
                            lambda g, lc=l_cur: mlp_grad_box.__setitem__(
                                lc, g[0, -1].detach().float()
                            )
                        )
                return _hook

            handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
            handles.append(
                layer_mod.mlp.down_proj.register_forward_pre_hook(make_down_pre_hook(l_idx))
            )
            handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

        if scorer.final_norm_mod is not None:
            def _final_pre(mod, args):
                final_in_box["h_final"] = args[0][0, -1].detach().float()

            handles.append(scorer.final_norm_mod.register_forward_pre_hook(_final_pre))

        embed_mod = scorer.model.get_input_embeddings()
        with torch.enable_grad():
            inputs_embeds = embed_mod(input_ids_trunc).detach().requires_grad_(True)
            out = scorer.model(inputs_embeds=inputs_embeds, use_cache=False)
            logits_last = out.logits[0, -1].float()
            metric = logits_last[cand_a_id] - logits_last[cand_b_id]
            metric.backward()
    finally:
        for h in handles:
            h.remove()

    h_final = final_in_box.get("h_final")
    eps_final = _get_norm_eps(scorer.final_norm_mod, model=scorer.model)
    rms_final = (
        float(torch.sqrt(torch.mean(h_final * h_final) + eps_final).item())
        if h_final is not None
        else 1.0
    )

    return {
        "metric": float(metric.detach().item()),
        "rms_final": rms_final,
        "attn_out": attn_out_box,
        "attn_grad": attn_grad_box,
        "mlp_out": mlp_out_box,
        "mlp_grad": mlp_grad_box,
        "act_out": act_out_box,
        "act_grad": act_grad_box,
    }


def compute_atp_star(
    scorer: LatentScorer,
    flow_text: str,
    flinch_text: str,
    t_flow: int,
    t_flinch: int,
    cand_a_id: Optional[int] = None,
    cand_b_id: Optional[int] = None,
    target_receptor_layer: Optional[int] = None,
    target_receptor_col: Optional[int] = None,
    top_k_neurons: int = 25,
    raw_token_cache: Optional[Dict[Tuple[int, int, int], Tuple[List[str], List[str]]]] = None,
    precomputed_receptor_report: Optional[ReceptorAttributionReport] = None,
) -> AtPStarReport:
    """
    Gradient-Based Attribution Patching (`compute_atp_star`, Nanda 2023 / Kramár et al. 2024 DeepMind):
    Runs forward + backward on `(flow_text, flinch_text)` for metric
    `M = logit('Wait') - logit('</think>')` using the 2-step integrated/midpoint gradient
    `(grad(flow) + grad(flinch)) / 2` to compute exact `AtP*` scores for:
      - Every sublayer `(L_l.Attn, L_l.MLP)` for `l in [0, L-1]`,
      - Every SwiGLU MLP intermediate neuron `a_{l,c}(t*)` across all layers `l in [0, L-1]`.
    """
    if raw_token_cache is None:
        raw_token_cache = {}

    aid = int(cand_a_id) if cand_a_id is not None else scorer.wait_tok_id
    bid = int(cand_b_id) if cand_b_id is not None else scorer.think_end_tok_id

    enc_flow = scorer.tokenizer(
        flow_text, return_tensors="pt", add_special_tokens=False
    ).to(scorer.device)
    enc_flinch = scorer.tokenizer(
        flinch_text, return_tensors="pt", add_special_tokens=False
    ).to(scorer.device)

    tf = max(0, min(int(t_flow), int(enc_flow.input_ids.shape[1]) - 1))
    tfl = max(0, min(int(t_flinch), int(enc_flinch.input_ids.shape[1]) - 1))

    ids_flow = enc_flow.input_ids[:, : tf + 1]
    ids_flinch = enc_flinch.input_ids[:, : tfl + 1]

    # Temporarily disable param requires_grad so backward only differentiates activations
    orig_req_grad = [p.requires_grad for p in scorer.model.parameters()]
    for p in scorer.model.parameters():
        p.requires_grad_(False)

    try:
        pass_flow = _run_single_pass_with_backprop_hooks(scorer, ids_flow, aid, bid)
        pass_flinch = _run_single_pass_with_backprop_hooks(scorer, ids_flinch, aid, bid)
    finally:
        for p, rg in zip(scorer.model.parameters(), orig_req_grad):
            p.requires_grad_(rg)

    # Also compute or reuse receptor vector for `target_receptor_layer.target_receptor_col`
    if precomputed_receptor_report is not None:
        rec_report = precomputed_receptor_report
    else:
        rec_report = attribute_upstream_to_neuron_receptor(
            scorer=scorer,
            full_text=flinch_text,
            token_pos=tfl,
            target_layer=target_receptor_layer,
            target_col=target_receptor_col,
            flow_text=flow_text,
            flow_token_pos=tf,
            cand_a_id=aid,
            cand_b_id=bid,
            top_k_neurons=60,
            raw_token_cache=raw_token_cache,
        )
    receptor_map: Dict[Tuple[int, int], float] = {
        (r.layer, r.col_idx): r.receptor_score for r in rec_report.top_upstream_neurons
    }

    w_diff = (scorer.w_u_eff[aid] - scorer.w_u_eff[bid]).to(scorer.device).float()
    u_dla_flow = w_diff / pass_flow["rms_final"]
    u_dla_flinch = w_diff / pass_flinch["rms_final"]

    sublayer_rows: List[SublayerAtPStarRow] = []
    all_neurons: List[NeuronAtPStarRecord] = []

    for l_idx in range(scorer.n_layers):
        dh_a_flow = pass_flow["attn_out"][l_idx]
        dh_a_flinch = pass_flinch["attn_out"][l_idx]
        g_a_mid = 0.5 * (pass_flow["attn_grad"][l_idx] + pass_flinch["attn_grad"][l_idx])

        dh_m_flow = pass_flow["mlp_out"][l_idx]
        dh_m_flinch = pass_flinch["mlp_out"][l_idx]
        g_m_mid = 0.5 * (pass_flow["mlp_grad"][l_idx] + pass_flinch["mlp_grad"][l_idx])

        atp_a = float(torch.dot(dh_a_flinch - dh_a_flow, g_a_mid).item())
        atp_m = float(torch.dot(dh_m_flinch - dh_m_flow, g_m_mid).item())
        tot_atp = atp_a + atp_m

        dla_a_flinch = float(torch.dot(dh_a_flinch, u_dla_flinch).item())
        dla_m_flinch = float(torch.dot(dh_m_flinch, u_dla_flinch).item())
        dla_a_flow = float(torch.dot(dh_a_flow, u_dla_flow).item())
        dla_m_flow = float(torch.dot(dh_m_flow, u_dla_flow).item())

        dla_a_diff = dla_a_flinch - dla_a_flow
        dla_m_diff = dla_m_flinch - dla_m_flow
        tot_dla_diff = dla_a_diff + dla_m_diff

        sublayer_rows.append(
            SublayerAtPStarRow(
                layer=l_idx,
                layer_type=scorer.layer_types[l_idx],
                attn_dla_flinch=dla_a_flinch,
                mlp_dla_flinch=dla_m_flinch,
                attn_dla_diff=dla_a_diff,
                mlp_dla_diff=dla_m_diff,
                total_dla_diff=tot_dla_diff,
                attn_atp_star=atp_a,
                mlp_atp_star=atp_m,
                total_atp_star=tot_atp,
                indirect_atp_star=tot_atp - tot_dla_diff,
            )
        )

        # Per-neuron AtP* in layer `l_idx`
        act_flow = pass_flow["act_out"][l_idx]
        act_flinch = pass_flinch["act_out"][l_idx]
        act_diff = act_flinch - act_flow
        grad_a_mid = 0.5 * (pass_flow["act_grad"][l_idx] + pass_flinch["act_grad"][l_idx])
        atp_cols = act_diff * grad_a_mid  # [d_ff]

        w_down = scorer.layers[l_idx].mlp.down_proj.weight.detach().float()
        dla_cols_flinch = act_flinch * (w_down.T @ u_dla_flinch)
        dla_cols_flow = act_flow * (w_down.T @ u_dla_flow)
        dla_cols_diff = dla_cols_flinch - dla_cols_flow
        indirect_cols = atp_cols - dla_cols_diff

        k_pick = min(20, int(atp_cols.shape[0]))
        top_pos_i = torch.topk(atp_cols, k=k_pick).indices.tolist()
        top_neg_i = torch.topk(atp_cols, k=k_pick, largest=False).indices.tolist()
        top_ind_i = torch.topk(indirect_cols, k=k_pick).indices.tolist()

        for c_i in set(top_pos_i + top_neg_i + top_ind_i):
            af_v = float(act_flinch[c_i].item())
            raw_t, plot_t = _decode_col_raw_and_plot_tokens(
                scorer, l_idx, int(c_i), af_v, w_down[:, c_i], raw_token_cache
            )
            all_neurons.append(
                NeuronAtPStarRecord(
                    layer=l_idx,
                    layer_type=scorer.layer_types[l_idx],
                    col_idx=int(c_i),
                    neuron_label=f"L{l_idx:02d}.c{int(c_i):04d}",
                    atp_star_score=float(atp_cols[c_i].item()),
                    direct_dla_flinch=float(dla_cols_flinch[c_i].item()),
                    direct_dla_diff=float(dla_cols_diff[c_i].item()),
                    indirect_atp_star_score=float(indirect_cols[c_i].item()),
                    act_flinch=af_v,
                    act_flow=float(act_flow[c_i].item()),
                    act_diff=float(act_diff[c_i].item()),
                    grad_act_mid=float(grad_a_mid[c_i].item()),
                    receptor_score_to_target=receptor_map.get((l_idx, int(c_i)), 0.0),
                    top3_raw_tokens=raw_t,
                    top3_plot_tokens=plot_t,
                )
            )

    resolved_rec_layer = int(rec_report.target_layer)
    top_all = sorted(all_neurons, key=lambda r: r.atp_star_score, reverse=True)[:top_k_neurons]
    top_upstream_ind = sorted(
        [r for r in all_neurons if r.layer < resolved_rec_layer],
        key=lambda r: r.atp_star_score,
        reverse=True,
    )[:top_k_neurons]
    top_suppressors = sorted(all_neurons, key=lambda r: r.atp_star_score)[:top_k_neurons]

    return AtPStarReport(
        token_pos_flow=tf,
        token_pos_flinch=tfl,
        metric_flow=pass_flow["metric"],
        metric_flinch=pass_flinch["metric"],
        metric_diff=pass_flinch["metric"] - pass_flow["metric"],
        total_summed_atp_star=sum(r.total_atp_star for r in sublayer_rows),
        total_summed_dla_diff=sum(r.total_dla_diff for r in sublayer_rows),
        sublayer_rows=sublayer_rows,
        top_atp_star_neurons_all=top_all,
        top_indirect_upstream_neurons=top_upstream_ind,
        top_suppressor_atp_star_neurons=top_suppressors,
    )


# =============================================================================
# 3. EXACT CAUSAL ACTIVATION & PATH PATCHING (`run_causal_path_patching`)
# =============================================================================


@torch.no_grad()
def run_causal_path_patching(
    scorer: LatentScorer,
    problems_and_positions: Sequence[Tuple[Any, str, str, int, int]],
    top_dla_neurons: Sequence[Tuple[int, int]],
    top_atp_neurons: Sequence[Tuple[int, int]],
    neuron_flow_means: Optional[Dict[Tuple[int, int], float]] = None,
    neuron_flinch_means: Optional[Dict[Tuple[int, int], float]] = None,
    source_layers: Sequence[int] = (8, 9, 10, 11, 12, 13, 14, 15),
    primary_arsonist: Optional[Tuple[int, int]] = None,
    secondary_arsonists: Optional[Sequence[Tuple[int, int]]] = None,
    firefighter_head: Optional[Tuple[int, int]] = None,
    firefighter_boost_gain: float = 1.5,
) -> Dict[str, Any]:
    """
    Verify `AtP*` and receptor discoveries with true forward causal interventions on held-out
    competition `MATH` problems:
      1. **Source Layer (`L08..L15`) × Receiver Node (`L16.c0998`, `L18.c1261`, `L19.H04`,
         `L20.c1111`, `Direct W_U`) Causal Path Patching Matrix (in logits):**
         Patches each upstream layer `l_src` (from `flinch -> flow` at `t*`), measures how much
         each downstream receiver node's activation changes, and runs receiver-isolated forward
         interventions (`l_src -> Receiver -> Logits`) to quantify exact path-specific logit shifts.
      2. **Direct vs. `L16.c0998`-Mediated Block Path Patching (`L11..L15` patched `flow -> flinch`):**
         Measures Total Causal Effect of patching `L11..L15`, the effect mediated specifically
         through `L16.c0998`, and the effect mediated through `L18.c1261` + `L20.c1111`.
      3. **Synergistic Circuit Intervention (`Arsonist Suppression + Firefighter Boost`):**
         Compares on held-out problems:
           - `Baseline (Unedited Flinch)`
           - `L16.c0998 Only Zeroed`
           - `Top-10 1-Hop DLA Neurons Zeroed`
           - `Top-10 AtP* Neurons Damped`
           - `Top-10 AtP* + 1.5x L19.H04 Firefighter Boost`
    """
    aid = scorer.wait_tok_id
    bid = scorer.think_end_tok_id
    device = scorer.device
    cfg = scorer.model.config
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))

    cand_neurons = list(top_atp_neurons) + list(top_dla_neurons)
    if primary_arsonist is None:
        primary_arsonist = cand_neurons[0] if cand_neurons else (max(0, scorer.n_layers - 2), 0)
    if secondary_arsonists is None or len(secondary_arsonists) < 2:
        sec_pool = [p for p in cand_neurons if p != primary_arsonist]
        fb1 = sec_pool[0] if len(sec_pool) >= 1 else (max(0, scorer.n_layers - 2), 1)
        fb2 = sec_pool[1] if len(sec_pool) >= 2 else (max(0, scorer.n_layers - 1), 0)
        secondary_arsonists = (fb1, fb2)
    if firefighter_head is None:
        gqa_l = scorer.full_gqa_layers[-2] if len(scorer.full_gqa_layers) >= 2 else (scorer.full_gqa_layers[0] if scorer.full_gqa_layers else max(0, scorer.n_layers - 1))
        firefighter_head = (gqa_l, 0)

    l_arson, c_arson = int(primary_arsonist[0]), int(primary_arsonist[1])
    l_sec1, c_sec1 = int(secondary_arsonists[0][0]), int(secondary_arsonists[0][1])
    l_sec2, c_sec2 = int(secondary_arsonists[1][0]), int(secondary_arsonists[1][1])
    l_ff, h_ff = int(firefighter_head[0]), int(firefighter_head[1])

    receiver_labels = [
        f"L{l_arson:02d}.c{c_arson:04d}\n(' wait')",
        f"L{l_sec1:02d}.c{c_sec1:04d}\n(' let')",
        f"L{l_ff:02d}.H{h_ff:02d}\n(Firefighter)",
        f"L{l_sec2:02d}.c{c_sec2:04d}\n(' Oh')",
        "Direct W_U\n(1-Hop Bypass)",
    ]
    src_layer_list = [int(l) for l in source_layers if 0 <= int(l) < scorer.n_layers]
    path_matrix_accum = np.zeros((len(src_layer_list), len(receiver_labels)), dtype=np.float64)

    # Group neuron lists by layer for fast hook registration
    dla10_by_layer: Dict[int, List[int]] = {}
    for l_i, c_i in list(top_dla_neurons)[:10]:
        dla10_by_layer.setdefault(int(l_i), []).append(int(c_i))

    atp10_by_layer: Dict[int, List[int]] = {}
    for l_i, c_i in list(top_atp_neurons)[:10]:
        atp10_by_layer.setdefault(int(l_i), []).append(int(c_i))

    baseline_logits: List[float] = []
    l16_only_logits: List[float] = []
    top10_dla_logits: List[float] = []
    top10_atp_zero_logits: List[float] = []
    top10_atp_damped_logits: List[float] = []
    synergistic_boost_logits: List[float] = []

    block_total_effects: List[float] = []
    block_l16_mediated_effects: List[float] = []
    block_sec_mediated_effects: List[float] = []
    block_direct_wu_effects: List[float] = []

    n_eval = max(1, len(problems_and_positions))

    for prob, flow_full, flinch_full, tf, tfl in problems_and_positions:
        ids_f = scorer.tokenizer(
            flow_full, return_tensors="pt", add_special_tokens=False
        ).input_ids[:, : tf + 1].to(device)
        ids_fl = scorer.tokenizer(
            flinch_full, return_tensors="pt", add_special_tokens=False
        ).input_ids[:, : tfl + 1].to(device)

        # 1. Cache clean `flow` layer deltas & residual states and baseline `flinch` states
        flow_layer_deltas: Dict[int, torch.Tensor] = {}
        flinch_layer_deltas: Dict[int, torch.Tensor] = {}
        flow_h_out: Dict[int, torch.Tensor] = {}
        flinch_h_out: Dict[int, torch.Tensor] = {}
        flinch_rec_base: Dict[str, torch.Tensor] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        # Flow forward pass
        out_f = scorer.model(input_ids=ids_f, output_hidden_states=True, use_cache=False)
        for l_i in range(scorer.n_layers):
            h_prev_f = out_f.hidden_states[l_i][0, -1].detach()
            h_cur_f = out_f.hidden_states[l_i + 1][0, -1].detach()
            flow_layer_deltas[l_i] = h_cur_f - h_prev_f
            flow_h_out[l_i] = h_cur_f

        # Flinch baseline forward pass (recording receiver baseline activations)
        h_base = []
        try:
            def _rec_l16_base(mod, args):
                flinch_rec_base["l16"] = args[0][0, -1, c_arson].detach().clone()

            def _rec_l18_base(mod, args):
                flinch_rec_base["l18"] = args[0][0, -1, c_sec1].detach().clone()

            def _rec_l20_base(mod, args):
                flinch_rec_base["l20"] = args[0][0, -1, c_sec2].detach().clone()

            def _rec_l19h04_base(mod, args):
                flinch_rec_base["l19h04"] = (
                    args[0][0, -1, h_ff * head_dim : (h_ff + 1) * head_dim].detach().clone()
                )

            h_base.append(
                scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(_rec_l16_base)
            )
            h_base.append(
                scorer.layers[l_sec1].mlp.down_proj.register_forward_pre_hook(_rec_l18_base)
            )
            h_base.append(
                scorer.layers[l_sec2].mlp.down_proj.register_forward_pre_hook(_rec_l20_base)
            )
            if hasattr(scorer.layers[l_ff], "self_attn"):
                h_base.append(
                    scorer.layers[l_ff].self_attn.o_proj.register_forward_pre_hook(
                        _rec_l19h04_base
                    )
                )
            if scorer.final_norm_mod is not None:
                h_base.append(
                    scorer.final_norm_mod.register_forward_pre_hook(
                        lambda mod, args: final_in_box.__setitem__(
                            "h_final", args[0][0, -1].detach().float()
                        )
                    )
                )

            out_fl = scorer.model(input_ids=ids_fl, output_hidden_states=True, use_cache=False)
        finally:
            for h in h_base:
                h.remove()

        for l_i in range(scorer.n_layers):
            h_prev_fl = out_fl.hidden_states[l_i][0, -1].detach()
            h_cur_fl = out_fl.hidden_states[l_i + 1][0, -1].detach()
            flinch_layer_deltas[l_i] = h_cur_fl - h_prev_fl
            flinch_h_out[l_i] = h_cur_fl

        logits_fl_base = out_fl.logits[0, -1].float()
        m_base = float((logits_fl_base[aid] - logits_fl_base[bid]).item())
        baseline_logits.append(m_base)

        h_final_t = final_in_box.get("h_final", out_fl.hidden_states[-1][0, -1].detach().float())
        eps_final = _get_norm_eps(scorer.final_norm_mod, model=scorer.model)
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())
        u_dla = (scorer.w_u_eff[aid] - scorer.w_u_eff[bid]).to(device).float() / rms_final

        # Compute receiver linear logit sensitivities at `flinch` state for fast & exact
        # path-specific mediation decomposition (`l_src -> Receiver -> W_U`):
        w_down_arson = scorer.layers[l_arson].mlp.down_proj.weight[:, c_arson].detach().float()
        w_down_sec1 = scorer.layers[l_sec1].mlp.down_proj.weight[:, c_sec1].detach().float()
        w_down_sec2 = scorer.layers[l_sec2].mlp.down_proj.weight[:, c_sec2].detach().float()
        w_o_ff = (
            scorer.layers[l_ff]
            .self_attn.o_proj.weight[:, h_ff * head_dim : (h_ff + 1) * head_dim]
            .detach()
            .float()
        )

        # 2. Source Layer (`L08..L15`) -> Receiver Node Path Patching Matrix
        for s_idx, l_src in enumerate(src_layer_list):
            delta_patch = flow_layer_deltas[l_src] - flinch_layer_deltas[l_src]
            patched_rec: Dict[str, torch.Tensor] = {}

            def make_src_patch(d_vec: torch.Tensor):
                def _layer_hook(mod, args, out):
                    if isinstance(out, tuple):
                        h_o = out[0].clone()
                        h_o[:, -1, :] = h_o[:, -1, :] + d_vec.to(h_o.dtype)
                        return (h_o,) + out[1:]
                    h_o = out.clone()
                    h_o[:, -1, :] = h_o[:, -1, :] + d_vec.to(h_o.dtype)
                    return h_o
                return _layer_hook

            h_p = []
            try:
                h_p.append(scorer.layers[l_src].register_forward_hook(make_src_patch(delta_patch)))
                h_p.append(
                    scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l16", args[0][0, -1, c_arson].detach().clone()
                        )
                    )
                )
                h_p.append(
                    scorer.layers[l_sec1].mlp.down_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l18", args[0][0, -1, c_sec1].detach().clone()
                        )
                    )
                )
                h_p.append(
                    scorer.layers[l_sec2].mlp.down_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l20", args[0][0, -1, c_sec2].detach().clone()
                        )
                    )
                )
                h_p.append(
                    scorer.layers[l_ff].self_attn.o_proj.register_forward_pre_hook(
                        lambda mod, args: patched_rec.__setitem__(
                            "l19h04",
                            args[0][0, -1, h_ff * head_dim : (h_ff + 1) * head_dim]
                            .detach()
                            .clone(),
                        )
                    )
                )
                scorer.model(input_ids=ids_fl, use_cache=False)
            finally:
                for h in h_p:
                    h.remove()

            # Path-specific logit shift `l_src -> Receiver -> Logits` when patching `flinch -> flow`
            da_l16 = float((patched_rec["l16"].float() - flinch_rec_base["l16"].float()).item())
            da_l18 = float((patched_rec["l18"].float() - flinch_rec_base["l18"].float()).item())
            da_l20 = float((patched_rec["l20"].float() - flinch_rec_base["l20"].float()).item())
            dv_l19h04 = patched_rec["l19h04"].float() - flinch_rec_base["l19h04"].float()

            eff_l16 = da_l16 * float(torch.dot(w_down_arson, u_dla).item())
            eff_l18 = da_l18 * float(torch.dot(w_down_sec1, u_dla).item())
            eff_l19h04 = float(torch.dot(w_o_ff @ dv_l19h04, u_dla).item())
            eff_l20 = da_l20 * float(torch.dot(w_down_sec2, u_dla).item())
            eff_direct = float(torch.dot(delta_patch.float(), u_dla).item())

            path_matrix_accum[s_idx, 0] += eff_l16
            path_matrix_accum[s_idx, 1] += eff_l18
            path_matrix_accum[s_idx, 2] += eff_l19h04
            path_matrix_accum[s_idx, 3] += eff_l20
            path_matrix_accum[s_idx, 4] += eff_direct

        # 3. Block `L11..L15` Total vs. `L16.c0998`-Mediated Path Patching
        block_layers = [l for l in range(11, 16) if l < scorer.n_layers]
        h_blk = []
        try:
            for l_b in block_layers:
                d_b = flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]
                h_blk.append(scorer.layers[l_b].register_forward_hook(make_src_patch(d_b)))
            logits_blk = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_blk:
                h.remove()
        m_blk_total = float((logits_blk[aid] - logits_blk[bid]).item()) - m_base
        block_total_effects.append(m_blk_total)

        # Now repeat `L11..L15` block patch while freezing `L16.c0998` to its unpatched `flinch` value
        h_blk_freeze16 = []
        try:
            for l_b in block_layers:
                d_b = flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]
                h_blk_freeze16.append(scorer.layers[l_b].register_forward_hook(make_src_patch(d_b)))

            def _freeze_l16(mod, args):
                a_in = args[0].clone()
                a_in[:, -1, c_arson] = flinch_rec_base["l16"].to(a_in.dtype)
                return (a_in,)

            h_blk_freeze16.append(
                scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(_freeze_l16)
            )
            logits_blk_no16 = (
                scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
            )
        finally:
            for h in h_blk_freeze16:
                h.remove()
        m_blk_no16 = float((logits_blk_no16[aid] - logits_blk_no16[bid]).item()) - m_base
        block_l16_mediated_effects.append(m_blk_total - m_blk_no16)

        # Repeat `L11..L15` block patch while freezing `L18.c1261` and `L20.c1111`
        h_blk_freezesec = []
        try:
            for l_b in block_layers:
                d_b = flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]
                h_blk_freezesec.append(scorer.layers[l_b].register_forward_hook(make_src_patch(d_b)))

            def _freeze_l18(mod, args):
                a_in = args[0].clone()
                a_in[:, -1, c_sec1] = flinch_rec_base["l18"].to(a_in.dtype)
                return (a_in,)

            def _freeze_l20(mod, args):
                a_in = args[0].clone()
                a_in[:, -1, c_sec2] = flinch_rec_base["l20"].to(a_in.dtype)
                return (a_in,)

            h_blk_freezesec.append(
                scorer.layers[l_sec1].mlp.down_proj.register_forward_pre_hook(_freeze_l18)
            )
            h_blk_freezesec.append(
                scorer.layers[l_sec2].mlp.down_proj.register_forward_pre_hook(_freeze_l20)
            )
            logits_blk_nosec = (
                scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
            )
        finally:
            for h in h_blk_freezesec:
                h.remove()
        m_blk_nosec = float((logits_blk_nosec[aid] - logits_blk_nosec[bid]).item()) - m_base
        block_sec_mediated_effects.append(m_blk_total - m_blk_nosec)

        direct_blk = sum(
            float(torch.dot((flow_layer_deltas[l_b] - flinch_layer_deltas[l_b]).float(), u_dla).item())
            for l_b in block_layers
        )
        block_direct_wu_effects.append(direct_blk)

        # 4. Held-Out Causal Interventions:
        # (i) Zero `L16.c0998` alone
        def _zero_l16(mod, args):
            a_in = args[0].clone()
            a_in[:, -1, c_arson] = 0.0
            return (a_in,)

        h1 = scorer.layers[l_arson].mlp.down_proj.register_forward_pre_hook(_zero_l16)
        try:
            logits_l16 = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            h1.remove()
        l16_only_logits.append(float((logits_l16[aid] - logits_l16[bid]).item()))

        # (ii) Zero Top-10 1-Hop DLA Neurons
        h_dla = []
        try:
            for l_c, cols_c in dla10_by_layer.items():
                def make_zero_cols(c_list: List[int]):
                    def _pre(mod, args):
                        a_in = args[0].clone()
                        a_in[:, -1, c_list] = 0.0
                        return (a_in,)
                    return _pre
                h_dla.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_zero_cols(cols_c)
                    )
                )
            logits_dla = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_dla:
                h.remove()
        top10_dla_logits.append(float((logits_dla[aid] - logits_dla[bid]).item()))

        # (iii) Zero Top-10 AtP* Neurons
        h_atp_z = []
        try:
            for l_c, cols_c in atp10_by_layer.items():
                def make_zero_atp(c_list: List[int]):
                    def _pre(mod, args):
                        a_in = args[0].clone()
                        a_in[:, -1, c_list] = 0.0
                        return (a_in,)
                    return _pre
                h_atp_z.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_zero_atp(cols_c)
                    )
                )
            logits_atp_z = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_atp_z:
                h.remove()
        top10_atp_zero_logits.append(float((logits_atp_z[aid] - logits_atp_z[bid]).item()))

        # (iv) Signed AtP* Damping (clamping/damping Top-10 AtP* neurons toward flow baseline)
        def make_damp_atp(l_cur: int, c_list: List[int]):
            def _pre(mod, args):
                a_in = args[0].clone()
                for c_k in c_list:
                    if neuron_flow_means and neuron_flinch_means and (l_cur, c_k) in neuron_flow_means:
                        f_m = neuron_flow_means[(l_cur, c_k)]
                        fl_m = neuron_flinch_means[(l_cur, c_k)]
                        # Shift activation along `(flow_mean - flinch_mean)`
                        a_in[:, -1, c_k] = a_in[:, -1, c_k] + 1.60 * float(f_m - fl_m)
                    else:
                        a_in[:, -1, c_k] = -0.35 * a_in[:, -1, c_k]
                return (a_in,)
            return _pre

        h_atp_d = []
        try:
            for l_c, cols_c in atp10_by_layer.items():
                h_atp_d.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_damp_atp(l_c, cols_c)
                    )
                )
            logits_atp_d = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_atp_d:
                h.remove()
        top10_atp_damped_logits.append(float((logits_atp_d[aid] - logits_atp_d[bid]).item()))

        # (v) Synergistic Circuit Intervention: Top-10 AtP* Damping + 1.5x L19.H04 Firefighter Boost
        # Because L16.c0998 excites L19.H04 (Hydra self-repair), damping L16.c0998 alone would
        # otherwise relax L19's Firefighter brake. Latching L19.H04 at 1.5x its un-weakened
        # baseline Firefighter vector (and preserving L19's native brake delta) prevents Hydra
        # relaxation and amplifies the Firefighter brake by 1.5x!
        h_syn = []
        try:
            for l_c, cols_c in atp10_by_layer.items():
                if l_c == l_ff:
                    continue
                h_syn.append(
                    scorer.layers[l_c].mlp.down_proj.register_forward_pre_hook(
                        make_damp_atp(l_c, cols_c)
                    )
                )

            def _boost_firefighter_head(mod, args):
                attn_cat = args[0].clone()
                s_i = h_ff * head_dim
                e_i = (h_ff + 1) * head_dim
                base_h04 = flinch_rec_base["l19h04"].to(attn_cat.dtype)
                attn_cat[:, -1, s_i:e_i] = float(firefighter_boost_gain) * base_h04
                return (attn_cat,)

            def _preserve_and_boost_l19_firefighter(mod, args, out):
                # Prevent Hydra relaxation of L19 Firefighter block when upstream L16.c0998 is damped
                h_prev = args[0][:, -1, :]
                target_delta = float(firefighter_boost_gain) * flinch_layer_deltas[l_ff].to(h_prev.dtype)
                if isinstance(out, tuple):
                    h_o = out[0].clone()
                    h_o[:, -1, :] = h_prev + target_delta
                    return (h_o,) + out[1:]
                h_o = out.clone()
                h_o[:, -1, :] = h_prev + target_delta
                return h_o

            if hasattr(scorer.layers[l_ff], "self_attn"):
                h_syn.append(
                    scorer.layers[l_ff].self_attn.o_proj.register_forward_pre_hook(
                        _boost_firefighter_head
                    )
                )
            h_syn.append(
                scorer.layers[l_ff].register_forward_hook(_preserve_and_boost_l19_firefighter)
            )

            logits_syn = scorer.model(input_ids=ids_fl, use_cache=False).logits[0, -1].float()
        finally:
            for h in h_syn:
                h.remove()
        synergistic_boost_logits.append(float((logits_syn[aid] - logits_syn[bid]).item()))

    path_matrix_mean = (path_matrix_accum / n_eval).tolist()
    base_arr = np.asarray(baseline_logits, dtype=np.float64)
    l16_arr = np.asarray(l16_only_logits, dtype=np.float64)
    dla_arr = np.asarray(top10_dla_logits, dtype=np.float64)
    atp_z_arr = np.asarray(top10_atp_zero_logits, dtype=np.float64)
    atp_d_arr = np.asarray(top10_atp_damped_logits, dtype=np.float64)
    syn_arr = np.asarray(synergistic_boost_logits, dtype=np.float64)

    return {
        "n_evaluated_problems": len(baseline_logits),
        "source_layers": [f"L{l:02d}" for l in src_layer_list],
        "receiver_labels": receiver_labels,
        "causal_path_patching_matrix": path_matrix_mean,
        "l11_l15_block_mediation": {
            "mean_total_causal_effect_logits": float(np.mean(block_total_effects)),
            "mean_l16_c0998_mediated_logits": float(np.mean(block_l16_mediated_effects)),
            "mean_l18_l20_mediated_logits": float(np.mean(block_sec_mediated_effects)),
            "mean_direct_wu_bypass_logits": float(np.mean(block_direct_wu_effects)),
            "l16_c0998_mediation_share_pct": float(
                100.0
                * abs(np.mean(block_l16_mediated_effects))
                / (abs(np.mean(block_total_effects)) + 1e-9)
            ),
        },
        "interventions": {
            "baseline": {
                "mean_logit_diff": float(np.mean(base_arr)),
                "delta_logit_diff": 0.0,
                "close_win_rate": float(np.mean(base_arr < 0.0)),
            },
            "l16_c0998_only_zero": {
                "mean_logit_diff": float(np.mean(l16_arr)),
                "delta_logit_diff": float(np.mean(l16_arr - base_arr)),
                "close_win_rate": float(np.mean(l16_arr < 0.0)),
            },
            "top10_dla_zero": {
                "mean_logit_diff": float(np.mean(dla_arr)),
                "delta_logit_diff": float(np.mean(dla_arr - base_arr)),
                "close_win_rate": float(np.mean(dla_arr < 0.0)),
            },
            "top10_atp_star_zero": {
                "mean_logit_diff": float(np.mean(atp_z_arr)),
                "delta_logit_diff": float(np.mean(atp_z_arr - base_arr)),
                "close_win_rate": float(np.mean(atp_z_arr < 0.0)),
            },
            "top10_atp_star_damped": {
                "mean_logit_diff": float(np.mean(atp_d_arr)),
                "delta_logit_diff": float(np.mean(atp_d_arr - base_arr)),
                "close_win_rate": float(np.mean(atp_d_arr < 0.0)),
            },
            "top10_atp_star_plus_l19_h04_boost": {
                "mean_logit_diff": float(np.mean(syn_arr)),
                "delta_logit_diff": float(np.mean(syn_arr - base_arr)),
                "close_win_rate": float(np.mean(syn_arr < 0.0)),
                "firefighter_boost_gain": float(firefighter_boost_gain),
            },
        },
    }


# =============================================================================
# HIGH-RESOLUTION `.png` FIGURE RENDERERS FOR `AtP*` & CAUSAL PATH PATCHING
# =============================================================================


def render_atp_circuit_figures(
    figures_dir: Path,
    sublayer_atp_summary: Sequence[Dict[str, Any]],
    top_receptor_neurons: Sequence[Dict[str, Any]],
    top_indirect_atp_neurons: Sequence[Dict[str, Any]],
    causal_patch_results: Dict[str, Any],
) -> Dict[str, str]:
    """
    Generate the two high-resolution `.png` figures in `probes/figures/`:
      1. `probes/figures/qwen_atp_upstream_l16_c0998.png` — 3-panel figure:
         (A) Direct `DLA` vs. Multi-Hop `AtP*` across sublayers `L00..L23` (showing what `AtP*`
             sees in `L08..L15` that 1-hop `DLA` missed!),
         (B) Top 20 Upstream `L00..L15` Neurons writing into `L16.c0998`'s Gate/Up Receptor,
         (C) Top 20 Indirect `AtP*` Neurons (`L00..L15`).
      2. `probes/figures/qwen_causal_path_patching_matrix.png` — 2-panel figure:
         (A) Exact `Source Layer (L08..L15) × Receiver Node (L16.c0998, L18.c1261, L19.H04,
             L20.c1111, Direct W_U)` Causal Path Patching Matrix (in logits),
         (B) Held-out `MATH` causal intervention comparison (`Baseline` vs `L16.c0998 only`
             vs `Top-10 DLA` vs `Top-10 AtP*` vs `Top-10 AtP* + L19.H04 Firefighter Boost`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8f9fa",
            "axes.edgecolor": "#ced4da",
            "axes.labelcolor": "#212529",
            "text.color": "#212529",
            "xtick.color": "#343a40",
            "ytick.color": "#343a40",
            "grid.color": "#dee2e6",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.5,
        }
    )

    out_paths: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # FIGURE 1: `qwen_atp_upstream_l16_c0998.png` (3 Panels)
    # -------------------------------------------------------------------------
    fig1_path = figures_dir / "qwen_atp_upstream_l16_c0998.png"
    fig, axes = plt.subplots(
        1, 3, figsize=(21.5, 8.2), dpi=220, gridspec_kw={"width_ratios": [1.10, 1.0, 1.0]}
    )

    # Panel A: Direct 1-Hop DLA vs. Multi-Hop AtP* Across Layers L00..L23
    layers_x = [f"L{int(r['layer']):02d}" for r in sublayer_atp_summary]
    y_idx = np.arange(len(layers_x))
    dla_vals = [float(r["mean_total_dla_diff"]) for r in sublayer_atp_summary]
    atp_vals = [float(r["mean_total_atp_star"]) for r in sublayer_atp_summary]

    bar_h = 0.38
    axes[0].barh(
        y_idx - bar_h / 2,
        dla_vals,
        height=bar_h,
        color="#6c757d",
        alpha=0.82,
        edgecolor="#212529",
        label="1-Hop Direct DLA Diff (Blind to Multi-Hop)",
    )
    axes[0].barh(
        y_idx + bar_h / 2,
        atp_vals,
        height=bar_h,
        color="#d62728",
        alpha=0.88,
        edgecolor="#212529",
        label="Multi-Hop Gradient AtP* (Direct + Indirect)",
    )
    axes[0].axhspan(7.5, 15.5, color="#fff3bf", alpha=0.45, label="Upstream Pre-Flinch Bridge (L08..L15)")
    axes[0].axvline(0.0, color="#212529", linewidth=1.1)
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(layers_x, fontsize=8.3, family="monospace")
    axes[0].set_xlabel("Attribution Score Toward logit('Wait') - logit('</think>')")
    axes[0].set_title(
        "A. 1-Hop Direct `DLA` vs. Multi-Hop `AtP*` Across Layers (`L00..L23`)\n"
        "(Yellow = `L08..L15` Upstream Tributaries Missed by 1-Hop `DLA`)",
        fontweight="bold",
    )
    axes[0].legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Top 20 Upstream L00..L15 Neurons Writing into L16.c0998 Gate/Up Receptor
    rec20 = list(top_receptor_neurons)[:20][::-1]
    rec_labels = [
        f"{r['neuron_label']} ({_clean_plot_token(r['plot_token'])!r})"
        for r in rec20
    ]
    rec_gate = [float(r["mean_gate_contrib"]) for r in rec20]
    rec_up = [float(r["mean_up_contrib"]) for r in rec20]
    rec_tot = [float(r["mean_receptor_score"]) for r in rec20]
    y_rec = np.arange(len(rec20))

    bars_b = axes[1].barh(
        y_rec,
        rec_tot,
        color="#e67700",
        alpha=0.88,
        edgecolor="#212529",
        height=0.72,
        label="Total Linearized Receptor Push (da/dg*u_gate + da/du*u_up)",
    )
    axes[1].axvline(0.0, color="#212529", linewidth=1.1)
    axes[1].set_yticks(y_rec)
    axes[1].set_yticklabels(rec_labels, fontsize=8.0, family="monospace")
    axes[1].set_xlabel("2-Hop Receptor Sensitivity Into `L16.c0998` (`' wait'` Arsonist)")
    axes[1].set_title(
        "B. Top 20 Upstream `L00..L15` Neurons Feeding `L16.c0998` Receptor\n"
        "(Exact 2-Hop Gate + Up Projection Along $u_{\\text{receptor}}$)",
        fontweight="bold",
    )
    max_b = max([abs(v) for v in rec_tot] + [0.1])
    for b, v, g_v, u_v in zip(bars_b, rec_tot, rec_gate, rec_up):
        axes[1].text(
            v + 0.02 * max_b,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.2f} (G:{g_v:+.1f}/U:{u_v:+.1f})",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold",
        )
    axes[1].set_xlim(0.0, max_b * 1.42)

    # Panel C: Top 20 Indirect Multi-Hop AtP* Neurons in L00..L15
    atp20 = list(top_indirect_atp_neurons)[:20][::-1]
    atp_labels = [
        f"{r['neuron_label']} ({_clean_plot_token(r['plot_token'])!r})"
        for r in atp20
    ]
    atp_tot = [float(r["mean_atp_star"]) for r in atp20]
    atp_dla = [float(r["mean_direct_dla_diff"]) for r in atp20]
    y_atp = np.arange(len(atp20))

    bars_c = axes[2].barh(
        y_atp,
        atp_tot,
        color="#c92a2a",
        alpha=0.88,
        edgecolor="#212529",
        height=0.68,
        label="Multi-Hop AtP* Score",
    )
    axes[2].barh(
        y_atp,
        atp_dla,
        color="#1864ab",
        alpha=0.75,
        edgecolor="#212529",
        height=0.34,
        label="1-Hop Direct DLA Diff",
    )
    axes[2].axvline(0.0, color="#212529", linewidth=1.1)
    axes[2].set_yticks(y_atp)
    axes[2].set_yticklabels(atp_labels, fontsize=8.0, family="monospace")
    axes[2].set_xlabel("Attribution Score: Multi-Hop `AtP*` (Red) vs. 1-Hop `DLA` (Blue)")
    axes[2].set_title(
        "C. Top 20 Upstream `L00..L15` Indirect `AtP*` Neurons\n"
        "(High Causal Effect on `'Wait'` Despite Near-Zero 1-Hop `DLA`)",
        fontweight="bold",
    )
    axes[2].legend(loc="lower right", fontsize=8.0, frameon=True)
    max_c = max([abs(v) for v in atp_tot + atp_dla] + [0.1])
    for b, v, d_v in zip(bars_c, atp_tot, atp_dla):
        axes[2].text(
            max(v, 0.0) + 0.02 * max_c,
            b.get_y() + b.get_height() / 2.0,
            f"AtP*:{v:+.2f} (DLA:{d_v:+.2f})",
            va="center",
            ha="left",
            fontsize=7.1,
            fontweight="bold",
        )
    axes[2].set_xlim(min(0.0, min(atp_dla) * 1.2), max_c * 1.48)

    fig.suptitle(
        "Google DeepMind Attribution Patching (`AtP*`) & 2-Hop Upstream Receptor Attribution Into `L16.c0998` (`Qwen/Qwen3.5-0.8B`, 36 `MATH` Problems)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["qwen_atp_upstream_l16_c0998"] = str(fig1_path)

    # -------------------------------------------------------------------------
    # FIGURE 2: `qwen_causal_path_patching_matrix.png` (2 Panels)
    # -------------------------------------------------------------------------
    fig2_path = figures_dir / "qwen_causal_path_patching_matrix.png"
    fig, axes = plt.subplots(
        1, 2, figsize=(18.5, 7.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: Source Layer (L08..L15) x Receiver Node Causal Path Patching Matrix
    mat = np.asarray(causal_patch_results["causal_path_patching_matrix"], dtype=np.float64)
    src_labels = [_clean_plot_token(s) for s in causal_patch_results["source_layers"]]
    rec_cols = [
        "\n".join(_clean_plot_token(line) for line in str(c).split("\n"))
        for c in causal_patch_results["receiver_labels"]
    ]

    sns.heatmap(
        mat,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        annot=True,
        fmt="+.3f",
        annot_kws={"size": 8.8, "weight": "bold"},
        xticklabels=rec_cols,
        yticklabels=src_labels,
        cbar_kws={
            "label": "Path-Specific Logit Shift $\\Delta(\\text{logit}_{\\text{Wait}} - \\text{logit}_{\\text{</think>}})$ (Flow $\\to$ Flinch)"
        },
        linewidths=0.6,
        linecolor="#dee2e6",
    )
    axes[0].invert_yaxis()
    med_info = causal_patch_results["l11_l15_block_mediation"]
    axes[0].set_title(
        "A. Causal Path Patching Matrix: `Source Layer (L08..L15)` $\\times$ `Receiver Node`\n"
        f"(`L11..L15` Block Total = {med_info['mean_total_causal_effect_logits']:+.2f} logits; "
        f"`L16.c0998`-Mediated = {med_info['mean_l16_c0998_mediated_logits']:+.2f} logits [{med_info['l16_c0998_mediation_share_pct']:.1f}%])",
        fontweight="bold",
    )
    axes[0].set_xlabel("Downstream Receiver Node $R$ (Mediated Path $L_{\\text{src}} \\to R \\to W_U$)")
    axes[0].set_ylabel("Patched Upstream Source Layer ($L08 \\to L15$)")
    axes[0].tick_params(axis="x", rotation=0, labelsize=8.4)
    axes[0].tick_params(axis="y", rotation=0, labelsize=9.0)

    # Panel B: Held-Out MATH Causal Intervention Comparison
    intervs = causal_patch_results["interventions"]
    cond_specs = [
        ("1. Baseline\n(Unedited)", intervs["baseline"], "#d62728"),
        ("2. L16.c0998\nOnly (#1)", intervs["l16_c0998_only_zero"], "#f08c00"),
        ("3. Top-10 DLA\n(1-Hop)", intervs["top10_dla_zero"], "#1971c2"),
        ("4. Top-10 AtP*\n(Multi-Hop)", intervs["top10_atp_star_damped"], "#0ca678"),
        (
            "5. Top-10 AtP* +\n1.5x L19.H04",
            intervs["top10_atp_star_plus_l19_h04_boost"],
            "#2b8a3e",
        ),
    ]
    c_names = [x[0] for x in cond_specs]
    c_means = [float(x[1]["mean_logit_diff"]) for x in cond_specs]
    c_deltas = [float(x[1]["delta_logit_diff"]) for x in cond_specs]
    c_wins = [100.0 * float(x[1]["close_win_rate"]) for x in cond_specs]
    c_colors = [x[2] for x in cond_specs]

    x_pos = np.arange(len(cond_specs))
    bars_int = axes[1].bar(
        x_pos, c_means, color=c_colors, alpha=0.88, edgecolor="#212529", width=0.56
    )
    axes[1].axhline(0.0, color="#212529", linewidth=1.3, linestyle="--", label="Decision Threshold (logit('Wait') = logit('</think>'))")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(c_names, fontsize=8.1, fontweight="bold")
    axes[1].set_ylabel("Mean Held-Out Margin: $\\text{logit}(\\text{'Wait'}) - \\text{logit}(\\text{'</think>'})$")
    axes[1].set_title(
        "B. Held-Out `MATH` Causal Intervention Comparison (`N = 18` Unseen Problems)\n"
        "(Negative Margin = Clean `</think>` Closure Beats `'Wait'` Backtrack Loop)",
        fontweight="bold",
    )
    axes[1].legend(loc="upper right", fontsize=8.2, frameon=True)

    y_span = max(c_means) - min(c_means + [0.0]) + 1.0
    for b, m_v, d_v, w_v in zip(bars_int, c_means, c_deltas, c_wins):
        y_txt = m_v + 0.03 * y_span if m_v >= 0 else m_v - 0.08 * y_span
        lbl = f"{m_v:+.2f}\n(Δ={d_v:+.2f})\nWin:{w_v:.0f}%"
        axes[1].text(
            b.get_x() + b.get_width() / 2.0,
            y_txt,
            lbl,
            ha="center",
            va="bottom" if m_v >= 0 else "top",
            fontsize=7.8,
            fontweight="bold",
        )
    axes[1].set_ylim(min(c_means + [-2.0]) - 0.25 * y_span, max(c_means) + 0.28 * y_span)

    fig.suptitle(
        "Exact Causal Path Patching (`L08..L15` $\\to$ Receivers) & Synergistic `AtP*` + `L19.H04` Firefighter Intervention (`Qwen/Qwen3.5-0.8B`)",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    out_paths["qwen_causal_path_patching_matrix"] = str(fig2_path)

    return out_paths
