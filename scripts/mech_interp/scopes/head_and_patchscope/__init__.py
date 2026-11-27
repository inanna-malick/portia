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

from ...model_hooks import (
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _resolve_language_config,
    _unwrap_language_model,
    reconstruct_gqa_layer_head_writes,
)

from .records import (
    DeltaNetHeadRecord,
    PatchscopeCellResult,
    SourceTokenAttributionItem,
    TargetNeuronReceptorSpec,
    ValueWeightedGQAHeadRecord,
    _CJK_GLOSS_MAP,
    _clean_plot_token,
    _ls_clean_plot_token,
    apply_rope_qwen3,
    apply_rope_qwen35,
    resolve_penultimate_and_final_gqa_layers,
)
from .head_attribution import _HeadAttribution
from .head_records import _HeadRecords
from .multitoken import _MultiTokenPatchscopes

# =============================================================================
# CORE ANALYZER: `HeadAndPatchscopeAnalyzer`
# =============================================================================


class HeadAndPatchscopeAnalyzer(_HeadAttribution, _HeadRecords, _MultiTokenPatchscopes):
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
            layer_mod.post_attention_layernorm, self.d_model, self.device, model=self.model
        )
        eps_mlp = _get_norm_eps(layer_mod.post_attention_layernorm, model=self.model)
        rms_mid = float(
            torch.sqrt(torch.mean(h_mid_pre_mlp * h_mid_pre_mlp) + eps_mlp).item()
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

from .figures import render_head_source_token_heatmap, render_multitoken_patchscopes_grid
from .competition import probe_gqa_source_span_competition
