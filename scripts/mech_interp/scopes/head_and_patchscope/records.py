from __future__ import annotations

from .. import head_and_patchscope as _pkg
from . import Any, Dict, List, Optional, Sequence, Tuple, dataclass, nn, torch


def resolve_penultimate_and_final_gqa_layers(
    layers: Sequence[nn.Module],
    target_layer: Optional[int] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Resolve `(penultimate_gqa_layer, final_post_router_gqa_layer)` dynamically across
    `24L` (`L19, L23` around `L22`), `32L` (`L27, L31` around `L30`), and synthetic stacks.
    """
    gqa_layers = [
        idx for idx, blk in enumerate(layers) if not hasattr(blk, "linear_attn")
    ]
    if not gqa_layers:
        return None, None
    tgt = (
        int(target_layer)
        if target_layer is not None and 0 <= int(target_layer) < len(layers)
        else max(0, len(layers) - 2)
    )
    before_tgt = [idx for idx in gqa_layers if idx < tgt]
    after_tgt = [idx for idx in gqa_layers if idx > tgt]
    penult_gqa = before_tgt[-1] if before_tgt else (
        gqa_layers[-2] if len(gqa_layers) >= 2 else gqa_layers[0]
    )
    final_gqa = after_tgt[-1] if after_tgt else gqa_layers[-1]
    return penult_gqa, final_gqa

try:
    from transformers.models.qwen3.modeling_qwen3 import (
        apply_rotary_pos_emb as apply_rope_qwen3,
    )
except ImportError:
    apply_rope_qwen3 = None

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb as apply_rope_qwen35,
    )
except ImportError:
    apply_rope_qwen35 = None

try:
    from ..latent_scope import _clean_plot_token as _ls_clean_plot_token  # type: ignore
except ImportError:
    _ls_clean_plot_token = None


_CJK_GLOSS_MAP: Dict[str, str] = {
    "答案是": "Ans(zh)",
    "结果是": "Res(zh)",
    "检查一下": "Chk(zh)",
    "检查": "Chk(zh)",
    "再看": "ReChk(zh)",
    "为什么会": "Why(zh)",
    "问题是": "Prob(zh)",
    "問題は": "Prob(ja)",
    "時間は": "Time(ja)",
    "所以": "So(zh)",
    "所以我": "SoI(zh)",
    "让我": "Let(zh)",
    "有没有": "Any?(zh)",
    "是否存在": "Exist?(zh)",
    "是正确的": "True(zh)",
    "确实是": "Indeed(zh)",
    "求解": "Solve(zh)",
    "根的": "Root(zh)",
    "然后": "Then(zh)",
    "不好了": "Oops(zh)",
    "新时代中国特色社会主义": "Cliche(zh)",
    "俱乐部": "Club(zh)",
    "需要注意": "Note(zh)",
    "保持高度": "High(zh)",
    "操作中": "Op(zh)",
    "但如果": "ButIf(zh)",
    "但是由于": "Since(zh)",
    "β": "beta",
    "γ": "gamma",
    "Δ": "Delta",
    "θ": "theta",
    "ℓ": "l",
    "×": "x",
    "—": "--",
    "–": "-",
}


def _clean_plot_token(val: Any, max_len: Optional[int] = None) -> str:
    """
    Sanitize any token or multi-token phrase for matplotlib/seaborn rendering so zero
    non-ASCII `[][][]` tofu boxes ever appear in `.png` figures.
    Preserves actual newlines `\n` used for multi-line axis/cell formatting.
    """
    s = str(val)
    for k_zh, v_en in _pkg._CJK_GLOSS_MAP.items():
        if k_zh in s:
            s = s.replace(k_zh, v_en)
    # Strip '$' so matplotlib never treats two math-mode tokens in a label/cell as mathtext
    s = s.replace("$", "")
    if any((ord(ch) > 126 or (ord(ch) < 32 and ch not in ("\n", "\t"))) for ch in s):
        cleaned_chars: List[str] = []
        i = 0
        while i < len(s):
            ch = s[i]
            if (32 <= ord(ch) <= 126) or ch in ("\n", "\t"):
                cleaned_chars.append(ch)
            elif ord(ch) in (0x2192, 0x27F6):
                cleaned_chars.append("->")
            elif ord(ch) == 0x00D7:
                cleaned_chars.append("x")
            elif ord(ch) == 0x2212:
                cleaned_chars.append("-")
            else:
                if not cleaned_chars or cleaned_chars[-1] != "[CJK]":
                    cleaned_chars.append("[CJK]")
            i += 1
        s = "".join(cleaned_chars).strip()
        if not s:
            s = "[CJK]"
    if max_len is not None and len(s) > max_len:
        s = s[:max_len]
    return s



# =============================================================================
# DATA STRUCTURES FOR PILLARS #2 & #3
# =============================================================================


@dataclass
class SourceTokenAttributionItem:
    """Exact value-weighted attribution from a single source token `s <= t*` in head `(l, h)`."""

    pos: int
    token_id: int
    token_str: str
    rel_dist: int
    attn_prob: float
    value_write_norm_1024d: float  # ||A[t*, s] * W_O^{l,h} (g(t*) ⊙ v(s))||_2
    raw_vo_norm_1024d: float       # ||W_O^{l,h} (g(t*) ⊙ v(s))||_2 (unweighted by A[t*, s])
    dla_src: float                 # A[t*, s] * <W_O^{l,h}(g(t*) ⊙ v(s)), u_dla>
    receptor_src: float            # A[t*, s] * <W_O^{l,h}(g(t*) ⊙ v(s)), u_receptor>


@dataclass
class ValueWeightedGQAHeadRecord:
    """Full-GQA attention head record with exact value-weighted source-token DLA decomposition."""

    layer: int
    head_idx: int
    kv_head_idx: int
    head_label: str  # e.g. 'L19.H04'
    head_dla: float
    sum_source_dla: float
    conservation_err_dla: float
    head_receptor_score: float
    sum_source_receptor: float
    head_write_norm_1024d: float
    gate_sigmoid_mean: float
    max_attn_sink_pos: int
    max_attn_sink_token: str
    max_attn_sink_prob: float
    max_attn_sink_dla: float
    top_positive_dla_sources: List[SourceTokenAttributionItem]
    top_negative_dla_sources: List[SourceTokenAttributionItem]
    top_abs_dla_sources: List[SourceTokenAttributionItem]
    top_receptor_sources: List[SourceTokenAttributionItem]
    all_source_dla: List[float]
    all_source_receptor: List[float]
    all_attn_probs: List[float]


@dataclass
class DeltaNetHeadRecord:
    """Individual Gated-DeltaNet linear-attention head `L_l.DH_h` (`h in 0..15`) attribution."""

    layer: int
    head_idx: int
    head_label: str  # e.g. 'L16.DH04'
    dla_score: float
    receptor_exact_score: float
    receptor_grad_score: float
    write_norm_1024d: float
    pre_out_norm_128d: float
    beta_write_gate: float   # sigmoid(in_proj_b)[t*, h]
    decay_retention: float   # exp(g)[t*, h] in (0, 1]


@dataclass
class TargetNeuronReceptorSpec:
    """Exact linear & Jacobian receptor vectors in `R^{d_model}` for a target SwiGLU neuron."""

    layer: int
    col_idx: int
    neuron_label: str
    neuron_dla: float
    activation: float
    gate_pre: float
    up_pre: float
    s_down_dla: float
    rms_pre_mlp: float
    u_receptor_exact: torch.Tensor  # sum_{upstream <= layer.Attn} <Δh, u_receptor_exact> == neuron_dla
    u_receptor_grad: torch.Tensor   # first-order Jacobian combining gate_proj & up_proj derivatives
    u_gate_receptor: torch.Tensor   # <h_mid, u_gate_receptor> == gate_pre
    u_up_receptor: torch.Tensor     # <h_mid, u_up_receptor> == up_pre


@dataclass
class PatchscopeCellResult:
    """Open-ended multi-token Patchscope readout for a single `(source_layer, source_pos, prompt)`."""

    source_layer: int
    target_layer: int
    source_pos: int
    step_label: str
    target_prompt_name: str
    target_prompt: str
    source_norm: float
    target_orig_norm: float
    generated_token_ids: List[int]
    generated_tokens: List[str]
    decoded_phrase: str
    clean_plot_phrase: str
    first_token_top1_prob: float
    wait_minus_close_logit_step0: float
