from __future__ import annotations

from .. import attribution_patching as _pkg
from . import Any, Dict, List, Optional, _latent_scope_mod, dataclass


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
    for k_zh, v_en in _pkg._CJK_GLOSS_MAP.items():
        if k_zh in s:
            s = s.replace(k_zh, v_en)
    if any(ord(ch) > 126 or ord(ch) < 32 for ch in s):
        # Check single-character CJK math glosses before stripping
        char_hits: List[str] = []
        for ch in s:
            if ch in _pkg._CJK_CHAR_GLOSS and _pkg._CJK_CHAR_GLOSS[ch] not in char_hits:
                char_hits.append(_pkg._CJK_CHAR_GLOSS[ch])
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
