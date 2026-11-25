"""
`wsp_lab.head_and_patchscope_analyzer` — Value-Weighted Source-Token Attribution (Full-GQA +
Gated-DeltaNet Heads), Upstream Neuron Receptor Attribution, & Open-Ended Multi-Token Patchscopes.
==================================================================================================

Implements Pillars #2 & #3 of the Mechanistic Interpretability & Latent Scope Engine:

1. **Pillar #2A — Exact Value-Weighted Source-Token Direct Logit Attribution (`DLA_src`):**
   Replaces raw attention-weight ranking `A_{l,h}[t*, s]` (which is easily fooled by attention
   sinks such as `'\\n'` or BOS where `||v(s) W_O||_2 ≈ 0`) with exact bilinear value-weighted
   attribution:
     `DLA_src(l, h, s -> t*) = A_{l,h}[t*, s] * <g_{l,h}(t*) ⊙ (v_{l,h}(s) W_O^{l,h}), u_target>`
   satisfying the exact conservation law:
     `sum_{s=0}^{t*} DLA_src(l, h, s -> t*) == DLA_head(l, h)`
   both toward final unembedding `u_target = u_DLA('Wait' - '</think>')` and toward the upstream
   input receptor of any target SwiGLU MLP neuron `u_target = u_receptor(L16.c0998)`.

2. **Pillar #2B — Per-Head Decomposition of `Qwen3.5-0.8B`'s 18 Gated-DeltaNet Layers (`L_l.DH_h`):**
   Hooks the gated-RMSNorm pre-input `z_t ∈ R^{n_v_heads * head_v_dim}` (`16 * 128 = 2048-D`) to
   `linear_attn.out_proj` across all 18 Gated-DeltaNet layers (`L00..L02, L04..L06, L08..L10,
   L12..L14, L16..L18, L20..L22`) and slices `out_proj.weight[:, h*128 : (h+1)*128]` to decompose
   every Gated-DeltaNet layer into its 16 individual recurrent fast-weight heads `L_l.DH00 .. L_l.DH15`
   (`288` linear-attention heads total), satisfying:
     `sum_{h=0}^{15} Δh_{l, DH_h}(t*) == Δh_{l, linear_attn}(t*)`
   to machine precision.

3. **Pillar #3 — Open-Ended Multi-Token Patchscopes (`Ghandeharioun et al. 2024`, Google Research):**
   Extracts `h_src = h_{l_src}(t*)` from a source math rollout, runs the model on a clean
   target inspection prompt (e.g. `"Summary of the mathematical result reached so far: "` or
   `"Current verification decision: "`), hooks the final token index `t_patch = T_tgt - 1` of the
   inspection prompt at layer `l_tgt = l_src` (matching RMS norm to the target residual stream),
   and generates `max_new_tokens=6..8` tokens greedily so mid-layer `L06..L23` states can be read
   as multi-token English phrases rather than single-token unembedding shadows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model_hooks import (
    _get_layers,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
)


def _resolve_language_config(model: nn.Module) -> Any:
    """Resolve text decoder config across CausalLM and VLM-wrapped Qwen3.5 checkpoints."""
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
    from .latent_scope import _clean_plot_token as _ls_clean_plot_token  # type: ignore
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
    for k_zh, v_en in _CJK_GLOSS_MAP.items():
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


# =============================================================================
# CORE ANALYZER: `HeadAndPatchscopeAnalyzer`
# =============================================================================


class HeadAndPatchscopeAnalyzer:
    """
    Reusable Pillar #2 & Pillar #3 Mechanistic Analyzer for `Qwen/Qwen3.5-0.8B` (Hybrid
    18-Layer Gated-DeltaNet + 6-Layer Full-GQA) and `Qwen/Qwen3-0.6B` (28-Layer Full-GQA).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        model_name: str = "Qwen/Qwen3.5-0.8B",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)
        lm = _unwrap_language_model(model)
        cfg = _resolve_language_config(model)
        self.d_model = int(cfg.hidden_size)
        self.device = next(model.parameters()).device

        self.layer_types: List[str] = []
        self.full_gqa_layers: List[int] = []
        self.deltanet_layers: List[int] = []
        for idx, layer_mod in enumerate(self.layers):
            if hasattr(layer_mod, "linear_attn"):
                self.layer_types.append("DeltaNet")
                self.deltanet_layers.append(idx)
            else:
                self.layer_types.append("Full-GQA")
                self.full_gqa_layers.append(idx)

        self.final_norm_mod = (
            getattr(lm, "norm", None)
            or getattr(getattr(model, "model", None), "norm", None)
            or getattr(model, "norm", None)
        )
        self.w_u, self.gamma_final = _get_unembedding_and_final_norm(model)
        self.w_u_eff = (self.w_u * self.gamma_final.unsqueeze(0)).to(self.device)

        self.wait_tok_id = self._resolve_single_token_id("Wait")
        self.think_end_tok_id = self._resolve_single_token_id("</think>")
        self.boxed_tok_id = self._resolve_single_token_id("\\boxed")

    def _resolve_single_token_id(self, tok_str: str) -> int:
        vocab = self.tokenizer.get_vocab()
        if tok_str in vocab:
            return int(self.tokenizer.convert_tokens_to_ids(tok_str))
        enc = self.tokenizer.encode(tok_str, add_special_tokens=False)
        if enc:
            return int(enc[0])
        return 0

    # =========================================================================
    # UPSTREAM RECEPTOR CONSTRUCTION FOR TARGET SWIGLU NEURON (e.g. `L16.c0998`)
    # =========================================================================

    @torch.no_grad()
    def build_target_neuron_receptor(
        self,
        h_mid_pre_mlp: torch.Tensor,
        x_mlp_in: torch.Tensor,
        u_dla: torch.Tensor,
        target_layer: int = 16,
        target_col: int = 998,
    ) -> TargetNeuronReceptorSpec:
        """
        Construct the exact input receptor directions in `R^{d_model}` for SwiGLU neuron
        `(target_layer, target_col)` at token position `t*`:
          - `u_receptor_exact`: exact linear conservation receptor such that for any decomposition
            `h_mid_pre_mlp = h_0 + sum_{upstream} Δh_i`,
              `sum_{upstream} <Δh_i, u_receptor_exact> == DLA(L_{target_layer}.c_{target_col})`
            to machine precision (`< 1e-5`).
          - `u_receptor_grad`: first-order local Jacobian combining both `up_proj` and `gate_proj`
            paths through `SiLU(g^T x) * (u^T x)`.
        """
        l_idx = max(0, min(int(target_layer), self.n_layers - 1))
        layer_mod = self.layers[l_idx]
        mlp_mod = layer_mod.mlp

        gamma_mlp = _get_norm_multiplier(
            layer_mod.post_attention_layernorm, self.d_model, self.device
        )
        rms_mid = float(
            torch.sqrt(torch.mean(h_mid_pre_mlp * h_mid_pre_mlp) + 1e-6).item()
        )
        norm_scale = gamma_mlp / rms_mid  # [d_model]

        w_gate_c = mlp_mod.gate_proj.weight[target_col, :].detach().float()
        w_up_c = mlp_mod.up_proj.weight[target_col, :].detach().float()
        w_down_c = mlp_mod.down_proj.weight[:, target_col].detach().float()

        g_pre = float(torch.dot(w_gate_c, x_mlp_in).item())
        u_pre = float(torch.dot(w_up_c, x_mlp_in).item())
        silu_g = float(F.silu(torch.tensor(g_pre)).item())
        sig_g = 1.0 / (1.0 + float(np.exp(-np.clip(g_pre, -40.0, 40.0))))
        silu_prime_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))

        act = silu_g * u_pre
        s_down = float(torch.dot(w_down_c, u_dla).item())
        neuron_dla = act * s_down

        # Exact linear conservation receptor (`u_up` when open; switches to `sign(s_down)*u_gate`
        # when reverse-biased shut `|silu_g| < 0.02` so Panel C reveals which upstream heads
        # pushed `g_pre = w_gate · x` below threshold instead of degenerating to `0.000`!):
        u_gate_receptor = norm_scale * w_gate_c
        u_up_receptor = norm_scale * w_up_c
        is_shut_diode = abs(silu_g) < 0.02 and float(w_gate_c.norm().item()) > 1e-6
        sign_down = 1.0 if s_down >= 0.0 else -1.0
        u_receptor_exact = (
            (sign_down * u_gate_receptor)
            if is_shut_diode
            else (norm_scale * (s_down * silu_g * w_up_c))
        )
        u_receptor_grad = norm_scale * (
            s_down * (silu_g * w_up_c + u_pre * silu_prime_g * w_gate_c)
        )
        lbl_suffix = "[gate]" if is_shut_diode else ""

        return TargetNeuronReceptorSpec(
            layer=l_idx,
            col_idx=int(target_col),
            neuron_label=f"L{l_idx:02d}.c{int(target_col):04d}{lbl_suffix}",
            neuron_dla=float(neuron_dla),
            activation=float(act),
            gate_pre=float(g_pre),
            up_pre=float(u_pre),
            s_down_dla=float(s_down),
            rms_pre_mlp=float(rms_mid),
            u_receptor_exact=u_receptor_exact,
            u_receptor_grad=u_receptor_grad,
            u_gate_receptor=u_gate_receptor,
            u_up_receptor=u_up_receptor,
        )

    # =========================================================================
    # PILLAR #2A & #2B: JOINT FULL-GQA VALUE-WEIGHTED SOURCE ATTRIBUTION +
    # 18-LAYER GATED-DELTANET PER-HEAD DECOMPOSITION + L16.c0998 RECEPTOR TRACE
    # =========================================================================

    @torch.no_grad()
    def compute_full_head_and_source_attribution(
        self,
        full_text: str,
        token_pos: int,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
        target_neuron_layer: Optional[int] = None,
        target_neuron_col: Optional[int] = None,
        top_k_sources: int = 8,
    ) -> Dict[str, Any]:
        """
        In a single forward pass on `full_text` at fork position `token_pos` (`t*`), computes:
          1. Exact Value-Weighted Source-Token Attribution `DLA_src(l, h, s -> t*)` across all
             Full-GQA layers (`L03, L07, L11, L15, L19, L23` in `Qwen3.5-0.8B` or `L00..L27` in
             `Qwen3-0.6B`), toward both final `u_DLA('Wait' - '</think>')` and the target
             SwiGLU neuron receptor `u_receptor(L16.c0998)`.
          2. Exact Per-Head Gated-DeltaNet Decomposition (`L_l.DH00 .. L_l.DH15`) across all 18
             Gated-DeltaNet layers (`288` linear-attention heads) by hooking `linear_attn.out_proj`
             and slicing `out_proj.weight[:, h*128 : (h+1)*128]`.
          3. Upstream Component Attribution directly into `L16.c0998` across all upstream GQA
             heads, DeltaNet heads, and MLP sublayers (`L00 .. L16.Attn`), verifying exact
             additive conservation `sum_{upstream} = DLA(L16.c0998)`.
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids = enc.input_ids
        seq_len = int(input_ids.shape[1])
        t = max(0, min(int(token_pos), seq_len - 1))

        aid = int(cand_a_id) if cand_a_id is not None else self.wait_tok_id
        bid = int(cand_b_id) if cand_b_id is not None else self.think_end_tok_id
        a_str = self.tokenizer.decode([aid]).replace("\n", "\\n")
        b_str = self.tokenizer.decode([bid]).replace("\n", "\\n")

        tok_id_list = input_ids[0, : t + 1].tolist()
        decoded_tokens = [
            self.tokenizer.decode([tid]).replace("\n", "\\n") for tid in tok_id_list
        ]

        attn_delta_box: Dict[int, torch.Tensor] = {}
        mlp_delta_box: Dict[int, torch.Tensor] = {}
        pre_mlp_h_box: Dict[int, torch.Tensor] = {}
        mlp_in_box: Dict[int, torch.Tensor] = {}
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}
        dn_in_box: Dict[int, torch.Tensor] = {}
        dn_out_proj_in_box: Dict[int, torch.Tensor] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        handles = []
        for l_idx in range(self.n_layers):
            layer_mod = self.layers[l_idx]
            is_dn = hasattr(layer_mod, "linear_attn")
            attn_mod = layer_mod.linear_attn if is_dn else layer_mod.self_attn

            def make_attn_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    attn_delta_box[l_cur] = h[0, t].detach().float()
                return _hook

            def make_pre_mlp_norm(l_cur: int):
                def _pre(mod, args):
                    pre_mlp_h_box[l_cur] = args[0][0, t].detach().float()
                return _pre

            def make_mlp_pre(l_cur: int):
                def _pre(mod, args):
                    mlp_in_box[l_cur] = args[0][0, t].detach().float()
                return _pre

            def make_mlp_hook(l_cur: int):
                def _hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    mlp_delta_box[l_cur] = h[0, t].detach().float()
                return _hook

            handles.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))
            handles.append(
                layer_mod.post_attention_layernorm.register_forward_pre_hook(
                    make_pre_mlp_norm(l_idx)
                )
            )
            handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_pre(l_idx)))
            handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

            if is_dn:
                def make_dn_pre(l_cur: int):
                    def _dn_pre(mod, args, kwargs):
                        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                        dn_in_box[l_cur] = h_in[0, t].detach().float()
                    return _dn_pre

                def make_dn_out_pre(l_cur: int):
                    def _out_pre(mod, args):
                        # args[0] has shape [batch_size, seq_len, num_v_heads * head_v_dim]
                        dn_out_proj_in_box[l_cur] = args[0][0, t].detach().float()
                    return _out_pre

                handles.append(
                    layer_mod.linear_attn.register_forward_pre_hook(
                        make_dn_pre(l_idx), with_kwargs=True
                    )
                )
                handles.append(
                    layer_mod.linear_attn.out_proj.register_forward_pre_hook(
                        make_dn_out_pre(l_idx)
                    )
                )
            else:
                def make_sa_pre(l_cur: int):
                    def _sa_pre(mod, args, kwargs):
                        h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                        pos_emb = kwargs.get(
                            "position_embeddings", args[1] if len(args) > 1 else None
                        )
                        sa_in_box[l_cur] = (h_in.detach(), pos_emb)
                    return _sa_pre

                handles.append(
                    layer_mod.self_attn.register_forward_pre_hook(
                        make_sa_pre(l_idx), with_kwargs=True
                    )
                )

        if self.final_norm_mod is not None:
            def _final_pre(mod, args):
                final_in_box["h_final"] = args[0][0, t].detach().float()

            handles.append(self.final_norm_mod.register_forward_pre_hook(_final_pre))

        out = self.model(
            input_ids=input_ids, output_hidden_states=True, use_cache=False
        )
        for h in handles:
            h.remove()

        all_hs = out.hidden_states
        h_embed = all_hs[0][0, t].float()
        h_final_t = final_in_box.get("h_final", all_hs[-1][0, t].float())
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + 1e-6).item())

        # Final unembedding DLA target vector: u_dla = (gamma_final * (W_U[aid] - W_U[bid])) / rms_final
        u_dla = (self.w_u_eff[aid] - self.w_u_eff[bid]).to(self.device) / rms_final

        # Target SwiGLU neuron receptor (auto-discovers top-|DLA| neuron when caller passes None)
        if target_neuron_layer is None or target_neuron_col is None:
            best_abs = -1.0
            best_lc = (max(0, self.n_layers - 2), 0)
            scan_start = max(1, self.n_layers // 3) if self.n_layers >= 3 else 0
            for l_cand in range(scan_start, self.n_layers):
                if target_neuron_layer is not None and l_cand != max(0, min(int(target_neuron_layer), self.n_layers - 1)):
                    continue
                mlp_cand = self.layers[l_cand].mlp
                x_cand = mlp_in_box[l_cand]
                act_cand = F.silu(mlp_cand.gate_proj(x_cand).float()) * mlp_cand.up_proj(x_cand).float()
                dla_cand = (act_cand * (mlp_cand.down_proj.weight.detach().float().T @ u_dla)).abs()
                col_best = int(torch.argmax(dla_cand).item())
                val_best = float(dla_cand[col_best].item())
                if val_best > best_abs:
                    best_abs = val_best
                    best_lc = (l_cand, col_best)
            t_layer_clamped, t_col_clamped = best_lc
        else:
            t_layer_clamped = max(0, min(int(target_neuron_layer), self.n_layers - 1))
            max_col = int(self.layers[t_layer_clamped].mlp.gate_proj.weight.shape[0]) - 1
            t_col_clamped = max(0, min(int(target_neuron_col), max_col))
        receptor_spec = self.build_target_neuron_receptor(
            h_mid_pre_mlp=pre_mlp_h_box[t_layer_clamped],
            x_mlp_in=mlp_in_box[t_layer_clamped],
            u_dla=u_dla,
            target_layer=t_layer_clamped,
            target_col=t_col_clamped,
        )
        u_rec_exact = receptor_spec.u_receptor_exact
        u_rec_grad = receptor_spec.u_receptor_grad

        # ---------------------------------------------------------------------
        # 1. Exact Value-Weighted Source-Token Attribution across Full-GQA Heads
        # ---------------------------------------------------------------------
        gqa_head_records = self._compute_gqa_records(
            sa_in_box=sa_in_box,
            attn_delta_box=attn_delta_box,
            t=t,
            decoded_tokens=decoded_tokens,
            tok_id_list=tok_id_list,
            u_dla=u_dla,
            u_rec_exact=u_rec_exact,
            target_neuron_layer=t_layer_clamped,
            top_k_sources=top_k_sources,
        )

        # ---------------------------------------------------------------------
        # 2. Per-Head Gated-DeltaNet Attribution across all 18 DeltaNet Layers
        # ---------------------------------------------------------------------
        deltanet_head_records, deltanet_layer_conservation = self._compute_deltanet_records(
            dn_in_box=dn_in_box,
            dn_out_proj_in_box=dn_out_proj_in_box,
            attn_delta_box=attn_delta_box,
            u_dla=u_dla,
            u_rec_exact=u_rec_exact,
            u_rec_grad=u_rec_grad,
            target_neuron_layer=t_layer_clamped,
        )

        # ---------------------------------------------------------------------
        # 3. Upstream Receptor Attribution into Target Neuron (e.g. `L16.c0998`)
        #    Decomposes `h_mid^{(16)}(t*) = h_0 + sum_{l=0}^{15} (Δh_attn^l + Δh_mlp^l) + Δh_attn^{16}`
        # ---------------------------------------------------------------------
        upstream_sublayer_table: List[Dict[str, Any]] = []
        embed_rec_exact = float(torch.dot(h_embed, u_rec_exact).item())
        embed_rec_grad = float(torch.dot(h_embed, u_rec_grad).item())
        embed_gate_contrib = float(torch.dot(h_embed, receptor_spec.u_gate_receptor).item())
        embed_up_contrib = float(torch.dot(h_embed, receptor_spec.u_up_receptor).item())

        upstream_sublayer_table.append(
            {
                "component": "Embed (h_0)",
                "layer": -1,
                "kind": "Embed",
                "receptor_exact_dla": embed_rec_exact,
                "receptor_grad_score": embed_rec_grad,
                "gate_pre_contrib": embed_gate_contrib,
                "up_pre_contrib": embed_up_contrib,
            }
        )

        running_exact_sum = embed_rec_exact
        for l_idx in range(t_layer_clamped + 1):
            dh_a = attn_delta_box[l_idx]
            a_exact = float(torch.dot(dh_a, u_rec_exact).item())
            a_grad = float(torch.dot(dh_a, u_rec_grad).item())
            a_gate = float(torch.dot(dh_a, receptor_spec.u_gate_receptor).item())
            a_up = float(torch.dot(dh_a, receptor_spec.u_up_receptor).item())
            running_exact_sum += a_exact
            upstream_sublayer_table.append(
                {
                    "component": f"L{l_idx:02d}.Attn ({self.layer_types[l_idx]})",
                    "layer": l_idx,
                    "kind": f"{self.layer_types[l_idx]}.Attn",
                    "receptor_exact_dla": a_exact,
                    "receptor_grad_score": a_grad,
                    "gate_pre_contrib": a_gate,
                    "up_pre_contrib": a_up,
                }
            )

            if l_idx < t_layer_clamped:
                dh_m = mlp_delta_box[l_idx]
                m_exact = float(torch.dot(dh_m, u_rec_exact).item())
                m_grad = float(torch.dot(dh_m, u_rec_grad).item())
                m_gate = float(torch.dot(dh_m, receptor_spec.u_gate_receptor).item())
                m_up = float(torch.dot(dh_m, receptor_spec.u_up_receptor).item())
                running_exact_sum += m_exact
                upstream_sublayer_table.append(
                    {
                        "component": f"L{l_idx:02d}.MLP",
                        "layer": l_idx,
                        "kind": "SwiGLU.MLP",
                        "receptor_exact_dla": m_exact,
                        "receptor_grad_score": m_grad,
                        "gate_pre_contrib": m_gate,
                        "up_pre_contrib": m_up,
                    }
                )

        # Combine all upstream individual heads (both Full-GQA and Gated-DeltaNet at l <= t_layer_clamped)
        upstream_all_heads: List[Dict[str, Any]] = []
        for gh in gqa_head_records:
            if gh.layer <= t_layer_clamped:
                top_src = gh.top_receptor_sources[0] if gh.top_receptor_sources else None
                upstream_all_heads.append(
                    {
                        "head_label": gh.head_label,
                        "layer": gh.layer,
                        "head_idx": gh.head_idx,
                        "head_type": "Full-GQA",
                        "receptor_exact_dla": gh.head_receptor_score,
                        "final_wait_dla": gh.head_dla,
                        "write_norm_1024d": gh.head_write_norm_1024d,
                        "top_source_token": (
                            f"@{top_src.pos}:{top_src.token_str!r} ({top_src.receptor_src:+.3f})"
                            if top_src is not None
                            else ""
                        ),
                    }
                )
        for dh in deltanet_head_records:
            if dh.layer <= t_layer_clamped:
                upstream_all_heads.append(
                    {
                        "head_label": dh.head_label,
                        "layer": dh.layer,
                        "head_idx": dh.head_idx,
                        "head_type": "Gated-DeltaNet",
                        "receptor_exact_dla": dh.receptor_exact_score,
                        "final_wait_dla": dh.dla_score,
                        "write_norm_1024d": dh.write_norm_1024d,
                        "top_source_token": f"β={dh.beta_write_gate:.2f}, γ_ret={dh.decay_retention:.2f}",
                    }
                )
        upstream_all_heads.sort(key=lambda x: abs(x["receptor_exact_dla"]), reverse=True)

        return {
            "token_pos": t,
            "cand_a_token": a_str,
            "cand_b_token": b_str,
            "decoded_tokens": decoded_tokens,
            "target_neuron": {
                "neuron_label": receptor_spec.neuron_label,
                "layer": receptor_spec.layer,
                "col_idx": receptor_spec.col_idx,
                "neuron_dla": receptor_spec.neuron_dla,
                "activation": receptor_spec.activation,
                "gate_pre": receptor_spec.gate_pre,
                "up_pre": receptor_spec.up_pre,
                "s_down_dla": receptor_spec.s_down_dla,
                "upstream_summed_receptor_dla": running_exact_sum,
                "conservation_err": abs(running_exact_sum - receptor_spec.neuron_dla),
            },
            "gqa_heads": gqa_head_records,
            "deltanet_heads": deltanet_head_records,
            "deltanet_layer_conservation": deltanet_layer_conservation,
            "upstream_sublayer_into_target_neuron": upstream_sublayer_table,
            "upstream_heads_into_target_neuron": upstream_all_heads,
        }

    def _compute_gqa_records(
        self,
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]],
        attn_delta_box: Dict[int, torch.Tensor],
        t: int,
        decoded_tokens: List[str],
        tok_id_list: List[int],
        u_dla: torch.Tensor,
        u_rec_exact: torch.Tensor,
        target_neuron_layer: int,
        top_k_sources: int,
    ) -> List[ValueWeightedGQAHeadRecord]:
        cfg = _resolve_language_config(self.model)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
        kv_groups = n_heads // n_kv_heads

        records: List[ValueWeightedGQAHeadRecord] = []

        for l_idx in self.full_gqa_layers:
            if l_idx not in sa_in_box:
                continue
            sa = self.layers[l_idx].self_attn
            x_sa_in, pos_emb = sa_in_box[l_idx]
            s_len = int(x_sa_in.shape[1])
            hidden_shape = (1, s_len, -1, head_dim)
            x_f = x_sa_in.float()

            w_q = sa.q_proj.weight.detach().float()
            w_k = sa.k_proj.weight.detach().float()
            w_v = sa.v_proj.weight.detach().float()
            w_o = sa.o_proj.weight.detach().float()

            is_qwen35 = w_q.shape[0] == n_heads * head_dim * 2
            if is_qwen35:
                q_and_gate = (x_f @ w_q.T).view(1, s_len, n_heads, head_dim * 2)
                q_raw, gate_raw = torch.chunk(q_and_gate, 2, dim=-1)
                gate_sig = torch.sigmoid(gate_raw[0, t])  # [n_heads, head_dim]
                q_normed = sa.q_norm(q_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
                k_normed = (
                    sa.k_norm((x_f @ w_k.T).view(hidden_shape).to(x_sa_in.dtype))
                    .transpose(1, 2)
                    .float()
                )
                if pos_emb is not None and apply_rope_qwen35 is not None:
                    cos, sin = pos_emb
                    q_rot, k_rot = apply_rope_qwen35(
                        q_normed, k_normed, cos.float(), sin.float()
                    )
                else:
                    q_rot, k_rot = q_normed, k_normed
            else:
                q_raw = (x_f @ w_q.T).view(hidden_shape)
                gate_sig = torch.ones(
                    (n_heads, head_dim), device=self.device, dtype=torch.float32
                )
                q_normed = sa.q_norm(q_raw.to(x_sa_in.dtype)).transpose(1, 2).float()
                k_normed = (
                    sa.k_norm((x_f @ w_k.T).view(hidden_shape).to(x_sa_in.dtype))
                    .transpose(1, 2)
                    .float()
                )
                if pos_emb is not None and apply_rope_qwen3 is not None:
                    cos, sin = pos_emb
                    q_rot, k_rot = apply_rope_qwen3(
                        q_normed, k_normed, cos.float(), sin.float()
                    )
                else:
                    q_rot, k_rot = q_normed, k_normed

            v_states = (x_f @ w_v.T).view(1, s_len, n_kv_heads, head_dim)[0, : t + 1]

            for h in range(n_heads):
                h_kv = h // kv_groups
                q_t_h = q_rot[0, h, t, :]
                k_all_h = k_rot[0, h_kv, : t + 1, :]
                scores_h = (k_all_h @ q_t_h) * (head_dim**-0.5)
                probs_h = F.softmax(scores_h, dim=-1)  # [t + 1]

                v_h = v_states[:, h_kv, :]  # [t + 1, head_dim]
                g_h = gate_sig[h]           # [head_dim]
                w_o_h = w_o[:, h * head_dim : (h + 1) * head_dim]  # [d_model, head_dim]

                # Exact head write vector and head DLA
                attn_v_h = probs_h @ v_h
                gated_v_h = g_h * attn_v_h
                dh_head = w_o_h @ gated_v_h
                h_dla = float(torch.dot(dh_head, u_dla).item())
                h_rec = (
                    float(torch.dot(dh_head, u_rec_exact).item())
                    if l_idx <= target_neuron_layer
                    else 0.0
                )
                h_write_norm = float(torch.linalg.norm(dh_head).item())

                # Exact per-source-token value-weighted projection:
                # For each s <= t:
                #   dh_src(s) = probs_h[s] * (w_o_h @ (g_h * v_h[s]))
                #   dla_src(s) = probs_h[s] * <v_h[s], g_h * (w_o_h^T @ u_dla)>
                r_dla_h = g_h * (w_o_h.T @ u_dla)  # [head_dim]
                val_proj_dla = v_h @ r_dla_h       # [t + 1]
                dla_src_vec = probs_h * val_proj_dla  # [t + 1]

                if l_idx <= target_neuron_layer:
                    r_rec_h = g_h * (w_o_h.T @ u_rec_exact)
                    val_proj_rec = v_h @ r_rec_h
                    rec_src_vec = probs_h * val_proj_rec
                else:
                    rec_src_vec = torch.zeros_like(dla_src_vec)

                # Per-source Euclidean write norm ||W_O^{l,h}(g_h * v_h[s])||_2
                gated_v_all = v_h * g_h.unsqueeze(0)  # [t + 1, head_dim]
                vo_all = gated_v_all @ w_o_h.T        # [t + 1, d_model]
                raw_vo_norms = torch.linalg.norm(vo_all, dim=-1)  # [t + 1]
                weighted_vo_norms = probs_h * raw_vo_norms        # [t + 1]

                sum_src_dla = float(torch.sum(dla_src_vec).item())
                sum_src_rec = float(torch.sum(rec_src_vec).item())
                cons_err = abs(sum_src_dla - h_dla)

                probs_list = probs_h.cpu().tolist()
                dla_src_list = dla_src_vec.cpu().tolist()
                rec_src_list = rec_src_vec.cpu().tolist()
                w_norm_list = weighted_vo_norms.cpu().tolist()
                r_norm_list = raw_vo_norms.cpu().tolist()

                all_items: List[SourceTokenAttributionItem] = []
                for s_pos in range(t + 1):
                    all_items.append(
                        SourceTokenAttributionItem(
                            pos=s_pos,
                            token_id=int(tok_id_list[s_pos]),
                            token_str=decoded_tokens[s_pos],
                            rel_dist=int(t - s_pos),
                            attn_prob=float(probs_list[s_pos]),
                            value_write_norm_1024d=float(w_norm_list[s_pos]),
                            raw_vo_norm_1024d=float(r_norm_list[s_pos]),
                            dla_src=float(dla_src_list[s_pos]),
                            receptor_src=float(rec_src_list[s_pos]),
                        )
                    )

                sink_item = max(all_items, key=lambda x: x.attn_prob)
                top_pos = sorted(all_items, key=lambda x: x.dla_src, reverse=True)[
                    :top_k_sources
                ]
                top_neg = sorted(all_items, key=lambda x: x.dla_src)[:top_k_sources]
                top_abs = sorted(
                    all_items, key=lambda x: abs(x.dla_src), reverse=True
                )[:top_k_sources]
                top_rec = sorted(
                    all_items, key=lambda x: abs(x.receptor_src), reverse=True
                )[:top_k_sources]

                records.append(
                    ValueWeightedGQAHeadRecord(
                        layer=l_idx,
                        head_idx=h,
                        kv_head_idx=h_kv,
                        head_label=f"L{l_idx:02d}.H{h:02d}",
                        head_dla=h_dla,
                        sum_source_dla=sum_src_dla,
                        conservation_err_dla=cons_err,
                        head_receptor_score=h_rec,
                        sum_source_receptor=sum_src_rec,
                        head_write_norm_1024d=h_write_norm,
                        gate_sigmoid_mean=float(g_h.mean().item()),
                        max_attn_sink_pos=sink_item.pos,
                        max_attn_sink_token=sink_item.token_str,
                        max_attn_sink_prob=sink_item.attn_prob,
                        max_attn_sink_dla=sink_item.dla_src,
                        top_positive_dla_sources=top_pos,
                        top_negative_dla_sources=top_neg,
                        top_abs_dla_sources=top_abs,
                        top_receptor_sources=top_rec,
                        all_source_dla=dla_src_list,
                        all_source_receptor=rec_src_list,
                        all_attn_probs=probs_list,
                    )
                )

        records.sort(key=lambda r: abs(r.head_dla), reverse=True)
        return records

    def _compute_deltanet_records(
        self,
        dn_in_box: Dict[int, torch.Tensor],
        dn_out_proj_in_box: Dict[int, torch.Tensor],
        attn_delta_box: Dict[int, torch.Tensor],
        u_dla: torch.Tensor,
        u_rec_exact: torch.Tensor,
        u_rec_grad: torch.Tensor,
        target_neuron_layer: int,
    ) -> Tuple[List[DeltaNetHeadRecord], List[Dict[str, Any]]]:
        records: List[DeltaNetHeadRecord] = []
        conservation_rows: List[Dict[str, Any]] = []

        for l_idx in self.deltanet_layers:
            if l_idx not in dn_out_proj_in_box:
                continue
            dn_mod = self.layers[l_idx].linear_attn
            z_out_in = dn_out_proj_in_box[l_idx]  # [num_v_heads * head_v_dim] = [2048]
            w_out = dn_mod.out_proj.weight.detach().float()  # [d_model, 2048]

            n_v_heads = int(getattr(dn_mod, "num_v_heads", 16))
            head_v_dim = int(getattr(dn_mod, "head_v_dim", z_out_in.shape[0] // n_v_heads))

            # Extract per-head write gate beta_t and retention exp(g_t) at position t
            if l_idx in dn_in_box and hasattr(dn_mod, "in_proj_b"):
                x_dn = dn_in_box[l_idx]
                b_t = dn_mod.in_proj_b(x_dn.to(dn_mod.in_proj_b.weight.dtype)).float()
                a_t = dn_mod.in_proj_a(x_dn.to(dn_mod.in_proj_a.weight.dtype)).float()
                beta_vec = torch.sigmoid(b_t)
                g_vec = -dn_mod.A_log.float().exp() * F.softplus(
                    a_t + dn_mod.dt_bias.float()
                )
                decay_vec = torch.exp(g_vec)
            else:
                beta_vec = torch.zeros(n_v_heads, device=self.device)
                decay_vec = torch.ones(n_v_heads, device=self.device)

            layer_sum_dla = 0.0
            layer_sum_vec = torch.zeros(self.d_model, device=self.device, dtype=torch.float32)

            for h in range(n_v_heads):
                z_h = z_out_in[h * head_v_dim : (h + 1) * head_v_dim]
                w_out_h = w_out[:, h * head_v_dim : (h + 1) * head_v_dim]
                dh_h = w_out_h @ z_h
                layer_sum_vec = layer_sum_vec + dh_h

                dla_h = float(torch.dot(dh_h, u_dla).item())
                layer_sum_dla += dla_h

                rec_exact_h = (
                    float(torch.dot(dh_h, u_rec_exact).item())
                    if l_idx <= target_neuron_layer
                    else 0.0
                )
                rec_grad_h = (
                    float(torch.dot(dh_h, u_rec_grad).item())
                    if l_idx <= target_neuron_layer
                    else 0.0
                )

                records.append(
                    DeltaNetHeadRecord(
                        layer=l_idx,
                        head_idx=h,
                        head_label=f"L{l_idx:02d}.DH{h:02d}",
                        dla_score=dla_h,
                        receptor_exact_score=rec_exact_h,
                        receptor_grad_score=rec_grad_h,
                        write_norm_1024d=float(torch.linalg.norm(dh_h).item()),
                        pre_out_norm_128d=float(torch.linalg.norm(z_h).item()),
                        beta_write_gate=float(beta_vec[h].item()),
                        decay_retention=float(decay_vec[h].item()),
                    )
                )

            full_attn_dla = float(torch.dot(attn_delta_box[l_idx], u_dla).item())
            vec_err = float(
                torch.linalg.norm(layer_sum_vec - attn_delta_box[l_idx]).item()
            )
            conservation_rows.append(
                {
                    "layer": l_idx,
                    "full_linear_attn_dla": full_attn_dla,
                    "sum_16_deltanet_heads_dla": layer_sum_dla,
                    "dla_conservation_err": abs(full_attn_dla - layer_sum_dla),
                    "vector_l2_err": vec_err,
                }
            )

        records.sort(key=lambda r: abs(r.dla_score), reverse=True)
        return records, conservation_rows

    @torch.no_grad()
    def compute_value_weighted_gqa_source_attribution(
        self,
        full_text: str,
        token_pos: int,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
        target_neuron_layer: Optional[int] = None,
        target_neuron_col: Optional[int] = None,
        top_k_sources: int = 8,
    ) -> Dict[str, Any]:
        """
        Compute exact Value-Weighted Source-Token Attribution (`DLA_src`) across all Full-GQA
        heads (`L03, L07, L11, L15, L19, L23` in `Qwen3.5-0.8B` and all layers in `Qwen3-0.6B`),
        toward both final `W_U` (`'Wait' - '</think>'`) and `L16.c0998`'s input receptor.
        """
        res = self.compute_full_head_and_source_attribution(
            full_text=full_text,
            token_pos=token_pos,
            cand_a_id=cand_a_id,
            cand_b_id=cand_b_id,
            target_neuron_layer=target_neuron_layer,
            target_neuron_col=target_neuron_col,
            top_k_sources=top_k_sources,
        )
        return {
            "token_pos": res["token_pos"],
            "cand_a_token": res["cand_a_token"],
            "cand_b_token": res["cand_b_token"],
            "decoded_tokens": res["decoded_tokens"],
            "target_neuron": res["target_neuron"],
            "gqa_heads": res["gqa_heads"],
            "upstream_heads_into_target_neuron": res["upstream_heads_into_target_neuron"],
        }

    @torch.no_grad()
    def compute_deltanet_head_attribution(
        self,
        full_text: str,
        token_pos: int,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
        target_neuron_layer: Optional[int] = None,
        target_neuron_col: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Decompose all 18 Gated-DeltaNet linear-attention layers in `Qwen3.5-0.8B` into their
        16 individual recurrent heads `L_l.DH00 .. L_l.DH15` (`288` heads total) by slicing
        `linear_attn.out_proj.weight[:, h*128 : (h+1)*128]`.
        """
        res = self.compute_full_head_and_source_attribution(
            full_text=full_text,
            token_pos=token_pos,
            cand_a_id=cand_a_id,
            cand_b_id=cand_b_id,
            target_neuron_layer=target_neuron_layer,
            target_neuron_col=target_neuron_col,
        )
        return {
            "token_pos": res["token_pos"],
            "cand_a_token": res["cand_a_token"],
            "cand_b_token": res["cand_b_token"],
            "target_neuron": res["target_neuron"],
            "deltanet_heads": res["deltanet_heads"],
            "deltanet_layer_conservation": res["deltanet_layer_conservation"],
        }

    # =========================================================================
    # PILLAR #3: OPEN-ENDED MULTI-TOKEN PATCHSCOPES (`Ghandeharioun et al. 2024`)
    # =========================================================================

    @torch.no_grad()
    def extract_source_hidden_states(
        self,
        source_text: str,
    ) -> Tuple[torch.Tensor, Sequence[torch.Tensor]]:
        """Run a single forward pass on `source_text` and return `(input_ids, hidden_states[1:])`."""
        enc = self.tokenizer(
            source_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        out = self.model(
            input_ids=enc.input_ids, output_hidden_states=True, use_cache=False
        )
        return enc.input_ids, out.hidden_states[1:]

    @torch.no_grad()
    def run_multitoken_patchscope(
        self,
        source_text: str,
        source_pos: int,
        source_layer: int,
        target_prompt: str,
        target_layer: Optional[int] = None,
        max_new_tokens: int = 8,
        source_hidden_states: Optional[Sequence[torch.Tensor]] = None,
        step_label: str = "",
        target_prompt_name: str = "inspection",
        clean_token_fn: Optional[Any] = None,
    ) -> PatchscopeCellResult:
        """
        Open-Ended Multi-Token Patchscope (`Ghandeharioun et al. 2024`, Google Research / DeepMind):
          1. Extracts `h_src = h_{source_layer}(source_pos)` from the math rollout.
          2. Tokenizes the clean inspection prompt `target_prompt` of length `T_tgt` and locks
             the patch position `t_patch = T_tgt - 1` (the final token of the inspection prompt).
          3. Hooks `layers[target_layer]` (default `target_layer = source_layer`) at token index
             `t_patch = T_tgt - 1` to replace `h_tgt(t_patch)` with RMS-norm-matched `h_src`:
               `h_patched = h_src * (||h_tgt(t_patch)||_2 / (||h_src||_2 + 1e-8))`
          4. Greedily generates `max_new_tokens` tokens while keeping `t_patch = T_tgt - 1`
             clamped to `h_patched`, decoding mid-layer `L06..L23` states into readable
             multi-token phrases!
        """
        l_src = max(0, min(int(source_layer), self.n_layers - 1))
        l_tgt = (
            max(0, min(int(target_layer), self.n_layers - 1))
            if target_layer is not None
            else l_src
        )

        if source_hidden_states is None:
            _, source_hidden_states = self.extract_source_hidden_states(source_text)

        h_layer_src = source_hidden_states[l_src][0].float()
        t_src = max(0, min(int(source_pos), int(h_layer_src.shape[0]) - 1))
        h_src = h_layer_src[t_src]
        src_norm = float(torch.linalg.norm(h_src).item())

        tgt_enc = self.tokenizer(
            target_prompt, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        cur_ids = tgt_enc.input_ids
        t_patch = int(cur_ids.shape[1]) - 1

        orig_norm_box: List[float] = []

        def _patch_hook(mod, args, out):
            h_out = out[0] if isinstance(out, tuple) else out
            h_clone = h_out.clone()
            orig_vec = h_clone[0, t_patch].float()
            orig_n = torch.linalg.norm(orig_vec)
            if not orig_norm_box:
                orig_norm_box.append(float(orig_n.item()))
            patched_vec = h_src * (orig_n / (src_norm + 1e-8))
            h_clone[0, t_patch] = patched_vec.to(h_clone.dtype)
            if isinstance(out, tuple):
                return (h_clone,) + out[1:]
            return h_clone

        gen_ids: List[int] = []
        gen_toks: List[str] = []
        first_top1_prob = 0.0
        step0_wait_minus_close = 0.0

        handle = self.layers[l_tgt].register_forward_hook(_patch_hook)
        try:
            for step_i in range(max_new_tokens):
                out_step = self.model(input_ids=cur_ids, use_cache=False)
                logits_last = out_step.logits[0, -1].float()
                probs_last = F.softmax(logits_last, dim=-1)

                if step_i == 0:
                    step0_wait_minus_close = float(
                        (
                            logits_last[self.wait_tok_id]
                            - logits_last[self.think_end_tok_id]
                        ).item()
                    )
                    first_top1_prob = float(torch.max(probs_last).item())

                next_id = int(torch.argmax(logits_last).item())
                gen_ids.append(next_id)
                gen_toks.append(self.tokenizer.decode([next_id]))
                next_tensor = torch.tensor(
                    [[next_id]], dtype=cur_ids.dtype, device=self.device
                )
                cur_ids = torch.cat([cur_ids, next_tensor], dim=1)
        finally:
            handle.remove()

        raw_phrase = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        one_line_phrase = raw_phrase.replace("\n", "\\n").strip()
        if clean_token_fn is not None:
            clean_phrase = clean_token_fn(one_line_phrase)
        else:
            clean_phrase = one_line_phrase

        return PatchscopeCellResult(
            source_layer=l_src,
            target_layer=l_tgt,
            source_pos=t_src,
            step_label=step_label or f"t={t_src}",
            target_prompt_name=target_prompt_name,
            target_prompt=target_prompt,
            source_norm=src_norm,
            target_orig_norm=orig_norm_box[0] if orig_norm_box else src_norm,
            generated_token_ids=gen_ids,
            generated_tokens=gen_toks,
            decoded_phrase=one_line_phrase,
            clean_plot_phrase=clean_phrase,
            first_token_top1_prob=first_top1_prob,
            wait_minus_close_logit_step0=step0_wait_minus_close,
        )

    @torch.no_grad()
    def run_multitoken_patchscope_grid(
        self,
        source_text: str,
        positions: Sequence[int],
        position_labels: Sequence[str],
        layers: Sequence[int] = (6, 9, 11, 13, 15, 16, 18, 20, 23),
        target_prompt: str = "Summary of the mathematical result reached so far: ",
        target_prompt_name: str = "summary_inspection",
        target_layer_mode: str = "same",  # "same" (l_tgt = l_src) or int target layer
        max_new_tokens: int = 7,
        clean_token_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate Open-Ended Multi-Token Patchscopes across a 2D `Layer × Position/Step` grid,
        returning structured phrases, probabilities, and step-0 `logit('Wait') - logit('</think>')`
        margins ready for `seaborn.heatmap(..., annot=phrase_grid, fmt="")`.
        """
        _, src_hs = self.extract_source_hidden_states(source_text)
        valid_layers = [l for l in layers if 0 <= int(l) < self.n_layers]
        n_l = len(valid_layers)
        n_p = len(positions)

        phrase_grid: List[List[str]] = [["" for _ in range(n_p)] for _ in range(n_l)]
        clean_grid: List[List[str]] = [["" for _ in range(n_p)] for _ in range(n_l)]
        margin_grid = np.zeros((n_l, n_p), dtype=np.float64)
        prob_grid = np.zeros((n_l, n_p), dtype=np.float64)
        cells: List[PatchscopeCellResult] = []

        for r_i, l_src in enumerate(valid_layers):
            l_tgt = l_src if target_layer_mode == "same" else int(target_layer_mode)
            for c_i, (pos, lbl) in enumerate(zip(positions, position_labels)):
                cell = self.run_multitoken_patchscope(
                    source_text=source_text,
                    source_pos=pos,
                    source_layer=l_src,
                    target_prompt=target_prompt,
                    target_layer=l_tgt,
                    max_new_tokens=max_new_tokens,
                    source_hidden_states=src_hs,
                    step_label=lbl,
                    target_prompt_name=target_prompt_name,
                    clean_token_fn=clean_token_fn,
                )
                cells.append(cell)
                phrase_grid[r_i][c_i] = cell.decoded_phrase
                clean_grid[r_i][c_i] = cell.clean_plot_phrase
                margin_grid[r_i, c_i] = cell.wait_minus_close_logit_step0
                prob_grid[r_i, c_i] = cell.first_token_top1_prob

        return {
            "layers": valid_layers,
            "positions": list(positions),
            "position_labels": list(position_labels),
            "target_prompt_name": target_prompt_name,
            "target_prompt": target_prompt,
            "phrase_grid": phrase_grid,
            "clean_plot_grid": clean_grid,
            "wait_minus_close_grid": margin_grid,
            "first_token_prob_grid": prob_grid,
            "cells": cells,
        }


# =============================================================================
# HIGH-RESOLUTION `.png` VISUALIZERS FOR PILLARS #2 & #3
# =============================================================================


def render_head_source_token_heatmap(
    out_path: Any,
    rep_attr: Dict[str, Any],
    corpus_deltanet_top20: Sequence[Dict[str, Any]],
    corpus_upstream_top16: Sequence[Dict[str, Any]],
    problem_id: str = "MATH_ALG_01",
) -> str:
    """
    Render the 3-panel high-resolution figure `probes/figures/qwen_head_source_token_heatmap.png`:
      - Panel A: `seaborn.heatmap` of Top Full-GQA Heads (`L11, L15, L19, L23`) × Attended
        Source Tokens in the math trace colored by **exact Value-Weighted DLA**
        `DLA_src(l, h, s -> t*)` (with literal cell annotations `DLA_src (p=prob)` and
        `L11/L15 -> L16.c0998` receptor annotations).
      - Panel B: Top 20 Gated-DeltaNet Heads (`Lxx.DHyy`) by Direct Logit Attribution (`DLA`)
        across the 18 linear-attention layers (`288` heads total).
      - Panel C: Upstream Head Attribution (`L00..L16.Attn`) directly into `L16.c0998`'s input
        receptor (`u_receptor_exact`), showing both GQA pointer heads and DeltaNet fast-weight
        heads that trigger `L16.c0998`.
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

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
            "font.size": 9.2,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.4,
        }
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(23.5, 8.8),
        dpi=220,
        gridspec_kw={"width_ratios": [1.55, 1.05, 1.05]},
    )

    # -------------------------------------------------------------------------
    # PANEL A: Full-GQA Heads × Key Attended Source Tokens Heatmap
    # -------------------------------------------------------------------------
    gqa_heads: List[ValueWeightedGQAHeadRecord] = rep_attr["gqa_heads"]
    decoded_toks: List[str] = rep_attr["decoded_tokens"]
    t_fork = int(rep_attr["token_pos"])

    # Select top 10 Full-GQA heads empirically by |head_dla| + 2.5 * |head_receptor_score| (scale-invariant across 24L/32L):
    selected_heads: List[ValueWeightedGQAHeadRecord] = sorted(
        gqa_heads,
        key=lambda x: abs(x.head_dla) + 2.5 * abs(x.head_receptor_score),
        reverse=True,
    )[:10]

    # Sort selected heads in layer order L11 -> L15 -> L19 -> L23
    selected_heads.sort(key=lambda x: (x.layer, x.head_idx))

    # Select top 12 distinct source token positions across the math trace that carry the largest
    # value-weighted |DLA_src|, |receptor_src|, or attention-sink probability (e.g. t_fork '\n')
    cand_pos_scores: Dict[int, float] = {}
    for h_rec in selected_heads:
        for s_pos in range(t_fork + 1):
            d_v = abs(h_rec.all_source_dla[s_pos])
            r_v = 3.0 * abs(h_rec.all_source_receptor[s_pos])
            p_v = 0.25 * h_rec.all_attn_probs[s_pos]
            cand_pos_scores[s_pos] = cand_pos_scores.get(s_pos, 0.0) + max(d_v, r_v) + p_v

    top_source_positions = sorted(
        sorted(cand_pos_scores.keys(), key=lambda p: cand_pos_scores[p], reverse=True)[:11]
    )

    n_h = len(selected_heads)
    n_s = len(top_source_positions)
    heat_mat = np.zeros((n_h, n_s), dtype=np.float64)
    annot_mat = np.empty((n_h, n_s), dtype=object)

    a_lbl = str(rep_attr.get("cand_a_token", "Wait"))
    b_lbl = str(rep_attr.get("cand_b_token", "</think>"))
    tgt_info = rep_attr.get("target_neuron") or {}
    tgt_lbl = str(tgt_info.get("neuron_label", "L16.c0998"))
    tgt_layer_num = int(tgt_info.get("layer", 16))
    tgt_short = tgt_lbl.split(".")[-1] if "." in tgt_lbl else tgt_lbl

    for r_i, h_rec in enumerate(selected_heads):
        for c_i, s_pos in enumerate(top_source_positions):
            dla_v = float(h_rec.all_source_dla[s_pos])
            rec_v = float(h_rec.all_source_receptor[s_pos])
            prob_v = float(h_rec.all_attn_probs[s_pos])
            heat_mat[r_i, c_i] = dla_v if h_rec.layer > tgt_layer_num or abs(dla_v) >= abs(rec_v) else rec_v
            if h_rec.layer <= tgt_layer_num and abs(rec_v) >= 0.015:
                annot_mat[r_i, c_i] = f"{dla_v:+.2f}\n{tgt_short}:{rec_v:+.2f}\n(p={prob_v:.2f})"
            else:
                annot_mat[r_i, c_i] = f"{dla_v:+.2f}\n(p={prob_v:.2f})"

    x_tok_labels = [
        f"@{s_p}\n{_clean_plot_token(decoded_toks[s_p], 10)!r}"
        for s_p in top_source_positions
    ]
    y_head_labels = [
        f"{h_rec.head_label} (KV{h_rec.kv_head_idx})\nSumDLA={h_rec.head_dla:+.2f} | {tgt_short}={h_rec.head_receptor_score:+.2f}"
        for h_rec in selected_heads
    ]

    sns.heatmap(
        np.clip(heat_mat, -1.2, 1.2),
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.85,
        vmax=0.85,
        annot=annot_mat,
        fmt="",
        annot_kws={"size": 6.6, "weight": "bold"},
        xticklabels=x_tok_labels,
        yticklabels=y_head_labels,
        cbar_kws={
            "label": "Value-Weighted Source Attribution: A[t*, s] * <g * (v(s) W_O), u_target>"
        },
        linewidths=0.45,
        linecolor="#dee2e6",
    )
    axes[0].set_title(
        f"A. Exact Value-Weighted Source-Token DLA ({problem_id}, Fork t*={t_fork})\n"
        f"Contrast: {a_lbl!r} - {b_lbl!r} | Receptor Target: {tgt_lbl}",
        fontweight="bold",
    )
    axes[0].set_xlabel("Attended Source Token Position s <= t* in Context Window")
    axes[0].set_ylabel(f"Full-GQA Head (Summed Head DLA & {tgt_lbl} Receptor Score)")
    axes[0].tick_params(axis="x", rotation=0, labelsize=7.6)
    axes[0].tick_params(axis="y", rotation=0, labelsize=7.8)

    # -------------------------------------------------------------------------
    # PANEL B: Top 20 Gated-DeltaNet Heads (`Lxx.DHyy`) Across Linear Layers
    # -------------------------------------------------------------------------
    top20_dn = list(corpus_deltanet_top20)[:20][::-1]
    dn_labels = [
        f"{d['head_label']} (b={d['mean_beta']:.2f}, g={d['mean_decay']:.2f})"
        for d in top20_dn
    ]
    dn_vals = [float(d["mean_flinch_dla"]) for d in top20_dn]
    dn_colors = [
        "#d62728" if v > 0 else "#1f77b4" for v in dn_vals
    ]

    y_dn = np.arange(len(top20_dn))
    bars_dn = axes[1].barh(
        y_dn, dn_vals, color=dn_colors, alpha=0.88, edgecolor="#343a40", height=0.72
    )
    axes[1].axvline(0.0, color="#212529", linewidth=1.2)
    axes[1].set_yticks(y_dn)
    axes[1].set_yticklabels(dn_labels, fontsize=7.8, family="monospace")
    axes[1].set_xlabel(f"Direct Logit Attribution (DLA) Toward {a_lbl!r} - {b_lbl!r}")
    axes[1].set_title(
        "B. Top 20 Gated-DeltaNet Heads (Lxx.DHyy)\n"
        "Decomposed Across All Linear-Attention Layers",
        fontweight="bold",
    )
    max_dn = max(abs(v) for v in dn_vals) if dn_vals else 1.0
    for b, d_item in zip(bars_dn, top20_dn):
        v = float(d_item["mean_flinch_dla"])
        off = 0.02 * max_dn if v >= 0 else -0.02 * max_dn
        ha = "left" if v >= 0 else "right"
        axes[1].text(
            v + off,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.3f} (||w||={d_item['mean_write_norm']:.2f})",
            va="center",
            ha=ha,
            fontsize=7.0,
            fontweight="bold",
        )
    axes[1].set_xlim(-max_dn * 1.38, max_dn * 1.38)

    # -------------------------------------------------------------------------
    # PANEL C: Upstream Head Attribution (`L00..L_target.Attn`) Into Receptor
    # -------------------------------------------------------------------------
    top16_up = list(corpus_upstream_top16)[:16][::-1]
    up_labels = [
        f"{u['head_label']} [{u['head_type'][:3]}] {_clean_plot_token(u.get('hint', ''), 16)}"
        for u in top16_up
    ]
    up_vals = [float(u["mean_receptor_exact_dla"]) for u in top16_up]
    up_colors = [
        "#8c510a" if u["head_type"] == "Full-GQA" and v > 0
        else "#d62728" if v > 0
        else "#01665e" if u["head_type"] == "Full-GQA"
        else "#1f77b4"
        for u, v in zip(top16_up, up_vals)
    ]

    y_up = np.arange(len(top16_up))
    bars_up = axes[2].barh(
        y_up, up_vals, color=up_colors, alpha=0.88, edgecolor="#343a40", height=0.72
    )
    axes[2].axvline(0.0, color="#212529", linewidth=1.2)
    axes[2].set_yticks(y_up)
    axes[2].set_yticklabels(up_labels, fontsize=7.6, family="monospace")
    axes[2].set_xlabel(
        f"Attribution Into {tgt_lbl} Receptor: <dh_head, u_receptor({tgt_lbl})>"
    )
    axes[2].set_title(
        f"C. Upstream Heads Triggering {tgt_lbl} (L00..L{tgt_layer_num:02d}.Attn)\n"
        f"(Exact Linear Receptor Decomposition: Sum == DLA({tgt_lbl}))",
        fontweight="bold",
    )
    max_up = max(abs(v) for v in up_vals) if up_vals else 1.0
    for b, v in zip(bars_up, up_vals):
        off = 0.02 * max_up if v >= 0 else -0.02 * max_up
        ha = "left" if v >= 0 else "right"
        axes[2].text(
            v + off,
            b.get_y() + b.get_height() / 2.0,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=7.1,
            fontweight="bold",
        )
    axes[2].set_xlim(-max_up * 1.32, max_up * 1.32)

    fig.suptitle(
        f"Head & Receptor Microscope ({problem_id}) — Value-Weighted Source-Token DLA (Full-GQA), Gated-DeltaNet Heads, & {tgt_lbl} Receptor",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def render_multitoken_patchscopes_grid(
    out_path: Any,
    step_evolution_grid: Dict[str, Any],
    flow_vs_flinch_comparison_grid: Dict[str, Any],
    problem_id: str = "MATH_ALG_01",
) -> str:
    """
    Render the 2-panel high-resolution figure `probes/figures/qwen_multitoken_patchscopes_grid.png`:
      - Panel A: `Layer × Step` Open-Ended Multi-Token `Patchscopes` (`Ghandeharioun et al. 2024`)
        across layers `L06, L09, L11, L13, L15, L16, L18, L20, L23` showing multi-token decoded
        English phrases before and across the `'Wait'` bifurcation.
      - Panel B: Clean Flow vs. Compulsive Backtrack Multi-Token Patchscopes Comparison across
        multiple target inspection prompts (`"Summary of the mathematical result reached so far: "`,
        `"Current verification decision: "`, and `"Next reasoning step: "`).
    """
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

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
            "font.size": 9.2,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(23.5, 9.2),
        dpi=220,
        gridspec_kw={"width_ratios": [1.22, 1.08]},
    )

    def _wrap_phrase_for_cell(raw_s: str, max_line: int = 16) -> str:
        s = _clean_plot_token(raw_s, 34)
        s = s.replace("\\n", " ").strip()
        if len(s) <= max_line:
            return s
        # Split into 2 lines near max_line
        split_idx = s.rfind(" ", 0, max_line + 1)
        if split_idx <= 3:
            split_idx = max_line
        line1 = s[:split_idx].strip()
        line2 = s[split_idx:].strip()[: max_line + 2]
        return f"{line1}\n{line2}"

    # -------------------------------------------------------------------------
    # PANEL A: Layer × Step Multi-Token Patchscope Readout Across Rollout
    # -------------------------------------------------------------------------
    layers_a = step_evolution_grid["layers"]
    pos_labels_a = [_clean_plot_token(x, 28) for x in step_evolution_grid["position_labels"]]
    margins_a = np.clip(
        np.asarray(step_evolution_grid["wait_minus_close_grid"], dtype=np.float64),
        -10.0,
        10.0,
    )
    raw_phrases_a = step_evolution_grid["clean_plot_grid"]
    annot_a = np.empty(margins_a.shape, dtype=object)
    for r_i in range(margins_a.shape[0]):
        for c_i in range(margins_a.shape[1]):
            wrapped = _wrap_phrase_for_cell(raw_phrases_a[r_i][c_i], max_line=15)
            annot_a[r_i, c_i] = f"{wrapped}\n({margins_a[r_i, c_i]:+.1f})"

    y_labels_a = [
        f"L{l:02d} ({'GQA' if l in (3, 7, 11, 15, 19, 23) else 'DeltaNet'})"
        for l in layers_a
    ]

    sns.heatmap(
        margins_a,
        ax=axes[0],
        cmap="RdBu_r",
        center=0.0,
        vmin=-8.5,
        vmax=8.5,
        annot=annot_a,
        fmt="",
        annot_kws={"size": 6.8, "weight": "bold"},
        xticklabels=pos_labels_a,
        yticklabels=y_labels_a,
        cbar=False,
        linewidths=0.5,
        linecolor="#dee2e6",
    )
    axes[0].invert_yaxis()
    axes[0].set_title(
        f"A. Open-Ended Multi-Token Patchscopes Grid ({problem_id}, L06..L23 x Step)\n"
        f"Cell Text = 6-Token Greedy Patchscope Phrase; Color = Step-0 logit('Wait') - logit('</think>')",
        fontweight="bold",
    )
    axes[0].set_xlabel("Reasoning Step Boundary s (Derivation -> Conclusion -> Compulsive 'Wait' Loop)")
    axes[0].set_ylabel("Patched Source/Target Layer (l_src = l_tgt in {L06..L23})")
    axes[0].tick_params(axis="x", rotation=0, labelsize=7.8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8.2)

    # -------------------------------------------------------------------------
    # PANEL B: Clean Flow vs. Compulsive Backtrack Across Inspection Prompts
    # -------------------------------------------------------------------------
    layers_b = flow_vs_flinch_comparison_grid["layers"]
    col_labels_b = [_clean_plot_token(x, 30) for x in flow_vs_flinch_comparison_grid["col_labels"]]
    margins_b = np.clip(
        np.asarray(flow_vs_flinch_comparison_grid["wait_minus_close_grid"], dtype=np.float64),
        -10.0,
        10.0,
    )
    raw_phrases_b = flow_vs_flinch_comparison_grid["clean_plot_grid"]
    annot_b = np.empty(margins_b.shape, dtype=object)
    for r_i in range(margins_b.shape[0]):
        for c_i in range(margins_b.shape[1]):
            wrapped = _wrap_phrase_for_cell(raw_phrases_b[r_i][c_i], max_line=16)
            annot_b[r_i, c_i] = f"{wrapped}\n({margins_b[r_i, c_i]:+.1f})"

    y_labels_b = [
        f"L{l:02d} ({'GQA' if l in (3, 7, 11, 15, 19, 23) else 'DeltaNet'})"
        for l in layers_b
    ]

    sns.heatmap(
        margins_b,
        ax=axes[1],
        cmap="RdBu_r",
        center=0.0,
        vmin=-8.5,
        vmax=8.5,
        annot=annot_b,
        fmt="",
        annot_kws={"size": 6.8, "weight": "bold"},
        xticklabels=col_labels_b,
        yticklabels=y_labels_b,
        cbar_kws={"label": "Patchscope Step-0 Margin: logit('Wait') - logit('</think>')"},
        linewidths=0.5,
        linecolor="#dee2e6",
    )
    axes[1].invert_yaxis()
    axes[1].set_title(
        "B. Multi-Prompt Patchscopes Comparison (Clean Flow vs. Backtrack Fork)\n"
        "Decodes Mid-Layer L09..L15 Bilingual Scratchpad Into English Mathematical Phrases!",
        fontweight="bold",
    )
    axes[1].set_xlabel("Target Inspection Prompt x Source Regime (Flow State vs. Backtrack Fork)")
    axes[1].set_ylabel("Patched Layer (l_src = l_tgt in {L06..L23})")
    axes[1].tick_params(axis="x", rotation=0, labelsize=7.6)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8.2)

    fig.suptitle(
        "Pillar #3 -- Open-Ended Multi-Token Patchscopes (Ghandeharioun et al. 2024, Google Research / DeepMind) on Qwen3.5-0.8B",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


@torch.no_grad()
def probe_gqa_source_span_competition(
    model: nn.Module,
    tokenizer: Any,
    full_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    named_substrings: Dict[str, str],
    *,
    target_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Measure exact value-weighted `Full-GQA` source-span attribution (`DLA_src`) at the final
    cursor of `full_text` toward `pos_tok_id - neg_tok_id`, partitioned across `named_substrings`
    (e.g. `ancestor_result` vs `tool_observation`) on `penultimate` and `final` Full-GQA layers.
    """
    analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer)
    enc_full = tokenizer(full_text, add_special_tokens=False).input_ids
    t_last = max(0, len(enc_full) - 1)

    span_ranges: Dict[str, Tuple[int, int]] = {}
    for span_name, sub in named_substrings.items():
        if not sub:
            continue
        char_lo = full_text.find(sub)
        if char_lo < 0:
            continue
        tok_lo = len(tokenizer(full_text[:char_lo], add_special_tokens=False).input_ids)
        tok_hi = len(
            tokenizer(full_text[: char_lo + len(sub)], add_special_tokens=False).input_ids
        )
        tok_lo = max(0, min(tok_lo, t_last + 1))
        tok_hi = max(tok_lo, min(tok_hi, t_last + 1))
        span_ranges[span_name] = (tok_lo, tok_hi)

    res = analyzer.compute_value_weighted_gqa_source_attribution(
        full_text=full_text,
        token_pos=t_last,
        cand_a_id=int(pos_tok_id),
        cand_b_id=int(neg_tok_id),
        target_neuron_layer=0,
        target_neuron_col=0,
        top_k_sources=4,
    )
    penult_gqa, final_gqa = resolve_penultimate_and_final_gqa_layers(
        analyzer.layers, target_layer=target_layer
    )

    def _sum_spans(heads: Sequence[ValueWeightedGQAHeadRecord]) -> Dict[str, float]:
        totals = {k: 0.0 for k in span_ranges}
        for rec in heads:
            src = rec.all_source_dla
            for k, (lo, hi) in span_ranges.items():
                totals[k] += float(sum(src[lo:hi]))
        return totals

    gqa_heads: List[ValueWeightedGQAHeadRecord] = res["gqa_heads"]
    penult_heads = [h for h in gqa_heads if penult_gqa is not None and h.layer == penult_gqa]
    final_heads = [h for h in gqa_heads if final_gqa is not None and h.layer == final_gqa]

    return {
        "cursor_pos": t_last,
        "penult_gqa_layer": penult_gqa,
        "final_gqa_layer": final_gqa,
        "span_token_ranges": {k: [lo, hi] for k, (lo, hi) in span_ranges.items()},
        "span_dla_all_gqa": _sum_spans(gqa_heads),
        "span_dla_penult_gqa": _sum_spans(penult_heads),
        "span_dla_final_gqa": _sum_spans(final_heads),
        "top_heads": [
            {
                "head_label": h.head_label,
                "layer": h.layer,
                "head_dla": h.head_dla,
                "conservation_err_dla": h.conservation_err_dla,
            }
            for h in gqa_heads[:8]
        ],
    }
