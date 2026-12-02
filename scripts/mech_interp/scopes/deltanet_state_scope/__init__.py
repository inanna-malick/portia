"""
`wsp_lab.deltanet_state_scope` — Gated-DeltaNet Recurrent Fast-Weight State (`S_l(t)`)
Cartography, Adjoint Source-Token Attribution, & 3:1 `DeltaNet <-> Full-GQA` Seam Analyzer.
===========================================================================================

Implements the mechanistic cartography suite for `Qwen3.5`'s 3:1 hybrid
architecture (`18` `Gated-DeltaNet` linear-attention layers + `6` `Full-GQA` softmax pointer
layers `L03, L07, L11, L15, L19, L23`):

1. **Exact Step-by-Step `Gated-DeltaNet` Recurrent State Unrolling (`S_{l,h}(t) in R^{128x128}`):**
   Reconstructs the exact fp32 recurrent fast-weight update across all 18 `Gated-DeltaNet`
   layers (`288` heads total, `d_k = 128, d_v = 128`):
     `S_{l,h}(t) = alpha_{l,h}(t) * (I - beta_{l,h}(t) k_t k_t^T) S_{l,h}(t-1) + beta_{l,h}(t) k_t v_t^T`
   where:
     - `alpha_{l,h}(t) = exp(g_{l,h}(t)) in (0, 1]` is the retention/decay gate,
     - `beta_{l,h}(t) = sigmoid(b_{l,h}(t)) in (0, 1)` is the Householder write/erasure gate,
     - `o_{l,h}(t) = S_{l,h}(t)^T q_{l,h}(t)` is the linear-attention readout prior to
       `Qwen3_5RMSNormGated(o_{l,h}(t), z_{l,h}(t))` and `out_proj`.

2. **Exact 3-Part Recurrent Decomposition (`Prior Carryover` + `Householder Key-Erasure` + `Fresh Write`):**
   Because `Qwen3_5RMSNormGated(o, z)` scales `o` by `rms(o)^{-1} * weight * SiLU(z)`, at any
   decision token `t*` a DeltaNet head's residual write `dh_{l,h}(t*)` and Direct Logit
   Attribution `DLA(l, h, t*)` decompose with exact additive conservation (`err < 1e-5`):
     `DLA_head(l, h, t*) = DLA_prior_carry(l, h) + DLA_key_erase(l, h) + DLA_fresh_write(l, h)`
   separating persistent un-flushed recurrent state `S_{l,h}(t*-1)` from the immediate step-`t*`
   token write.

3. **Exact Backward Adjoint Token/Clause-of-Origin Attribution (`tau -> t*`) for `Gated-DeltaNet`:**
   Propagates the readout query `q_{t*}` backward through the exact transpose transition operator
     `q_tilde_{tau-1} = alpha_tau * (q_tilde_tau - beta_tau * (q_tilde_tau^T k_tau) k_tau)`
   yielding an exact source-token decomposition over `tau in {0, ..., t*}`:
     `sum_{tau=0}^{t*} DLA_deltanet_src(l, h, tau -> t*) == DLA_head(l, h, t*)`
   to machine precision (`< 1e-5`)!

4. **Recurrent State Spectral Norm, Effective Rank (`SVD(S_l(t))`), & 3:1 Seam Cohomology:**
   Tracks `||S_{l,h}(t)||_F`, spectral norm `sigma_1(S_{l,h}(t))`, participation-ratio effective
   rank `r_eff(S_{l,h}(t)) = (sum sigma_i^2)^2 / (sum sigma_i^4)`, and measures the exact 3:1
   handoff across `L10->L11`, `L14->L15`, `L18->L19`, and `L19->L20..L22->L23`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..head_and_patchscope import (
    HeadAndPatchscopeAnalyzer,
    _clean_plot_token,
    _resolve_language_config,
    resolve_penultimate_and_final_gqa_layers,
)
from ...model_hooks import (
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
    reconstruct_gqa_layer_head_writes,
)

from .dynamics import render_deltanet_state_dynamics_figure, render_deltanet_vs_gqa_handoff_figure
from .erasure import render_deltanet_householder_erasure_vs_gqa_card
from .interventions import _CausalInterventions
from .recurrence import (
    DeltaNetHeadDecompositionRecord,
    SQL_AGENT_SPAN_KEYS,
    _DeltaNetRecurrence,
    _classify_token_clause_bucket,
    _l2norm_fp32,
    _partition_sql_agent_wire_spans,
    project_deltanet_qkv_gates,
    step_deltanet_recurrence_state,
)


class DeltaNetStateScope(_DeltaNetRecurrence, _CausalInterventions):
    """Measure exact DeltaNet state and its causal contribution along a trajectory."""
    @torch.no_grad()
    def analyze_trajectory(
        self,
        full_text: str,
        t_star: Optional[int] = None,
        prompt_text: str = "",
        checkpoint_positions: Optional[Sequence[int]] = None,
        return_token_series: bool = False,
        skip_deltanet_unroll: bool = False,
        *,
        pos_tok_id: Optional[int] = None,
        neg_tok_id: Optional[int] = None,
        receptor_layer: Optional[int] = None,
        receptor_col: Optional[int] = None,
        target_layer: Optional[int] = None,
        skip_coat_hooks: bool = False,
        input_ids_override: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        Scale-invariant (`24L` / `32L` CausalLM & VLM) `Gated-DeltaNet` + `Full-GQA` trajectory
        and seam analyzer on `full_text` up to decision index `t_star` (defaults to `seq_len - 1`):
          1. Captures all sublayer inputs and residual deltas `dh_attn^l(t*), dh_mlp^l(t*)`.
          2. Unrolls all `Gated-DeltaNet` layers with exact 3-term Yang et al. (`Prior Carryover`,
             `Householder Key-Erasure`, `Fresh Observation Write`) and backward adjoint source-token
             decompositions toward `pos_tok_id - neg_tok_id`.
          3. Computes `Full-GQA` value-weighted source-token attribution across all `Full-GQA`
             layers, including `penultimate_gqa_layer` (`L19`/`L27`) and `final_gqa_layer` (`L23`/`L31`).
          4. Aggregates exact additive source-span attribution over SQL-agent wire regions.
        """
        if input_ids_override is None:
            input_ids = self.tokenizer(full_text, return_tensors="pt", add_special_tokens=False).to(self.device).input_ids
        else:
            input_ids = torch.tensor([list(input_ids_override)], dtype=torch.long, device=self.device)
        seq_len = int(input_ids.shape[1])
        t = (
            seq_len - 1
            if (t_star is None or int(t_star) < 0)
            else max(0, min(int(t_star), seq_len - 1))
        )

        vocab_sz = int(self.w_u_eff.shape[0])
        p_tid = min(max(0, int(pos_tok_id if pos_tok_id is not None else self.wait_tok_id)), vocab_sz - 1)
        n_tid = min(max(0, int(neg_tok_id if neg_tok_id is not None else self.think_end_tok_id)), vocab_sz - 1)

        tok_id_list = input_ids[0, : t + 1].tolist()
        decoded_tokens = [
            self.tokenizer.decode([tid]).replace("\n", "\\n") for tid in tok_id_list
        ]

        prompt_end_pos = 0
        if prompt_text:
            p_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
            prompt_end_pos = min(len(p_ids), t)

        first_wait_pos: Optional[int] = None
        conclusion_start_pos = max(prompt_end_pos, int(0.65 * t))
        for pos_i in range(prompt_end_pos, t + 1):
            t_low = decoded_tokens[pos_i].strip().lower()
            if first_wait_pos is None and t_low in ("wait", "hold", "actually", "hmm"):
                first_wait_pos = pos_i
            if first_wait_pos is None and t_low in ("thus", "therefore", "hence", "so"):
                conclusion_start_pos = min(conclusion_start_pos, pos_i)

        dn_in_seq_box: Dict[int, torch.Tensor] = {}
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}
        attn_delta_box: Dict[int, torch.Tensor] = {}
        mlp_delta_box: Dict[int, torch.Tensor] = {}
        pre_mlp_h_box: Dict[int, torch.Tensor] = {}
        mlp_in_box: Dict[int, torch.Tensor] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        handles = []
        try:
            for l_idx in range(self.n_layers):
                layer_mod = self.layers[l_idx]
                is_dn = hasattr(layer_mod, "linear_attn")
                attn_mod = layer_mod.linear_attn if is_dn else layer_mod.self_attn

                if is_dn:
                    def make_dn_pre_seq(l_cur: int):
                        def _pre(mod, args, kwargs):
                            h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            dn_in_seq_box[l_cur] = h_in[:, : t + 1, :].detach()
                        return _pre

                    handles.append(
                        layer_mod.linear_attn.register_forward_pre_hook(
                            make_dn_pre_seq(l_idx), with_kwargs=True
                        )
                    )
                else:
                    def make_sa_pre_seq(l_cur: int):
                        def _pre(mod, args, kwargs):
                            h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                            pos_emb = kwargs.get(
                                "position_embeddings", args[1] if len(args) > 1 else None
                            )
                            sa_in_box[l_cur] = (h_in.detach(), pos_emb)
                        return _pre

                    handles.append(
                        layer_mod.self_attn.register_forward_pre_hook(
                            make_sa_pre_seq(l_idx), with_kwargs=True
                        )
                    )

                def make_attn_hook(l_cur: int):
                    def _hook(mod, args, out):
                        h = out[0] if isinstance(out, tuple) else out
                        attn_delta_box[l_cur] = h[0, t].detach().float()
                    return _hook

                def make_pre_mlp(l_cur: int):
                    def _pre(mod, args):
                        pre_mlp_h_box[l_cur] = args[0][0, t].detach().float()
                    return _pre

                def make_mlp_in(l_cur: int):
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
                        make_pre_mlp(l_idx)
                    )
                )
                handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_in(l_idx)))
                handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

            if self.final_norm_mod is not None:
                def _final_pre(mod, args):
                    final_in_box["h_final"] = args[0][0, t].detach().float()
                handles.append(self.final_norm_mod.register_forward_pre_hook(_final_pre))

            out = self.model(
                input_ids=input_ids[:, : t + 1], output_hidden_states=True, use_cache=False
            )
        finally:
            for h in handles:
                h.remove()

        all_hs = out.hidden_states
        h_final_t = final_in_box.get("h_final", all_hs[-1][0, t].float())
        eps_final = _get_norm_eps(self.final_norm_mod, model=self.model)
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())
        u_dla = (
            self.w_u_eff[p_tid] - self.w_u_eff[n_tid]
        ).to(self.device) / rms_final

        logits_t = out.logits[0, t].float()
        logit_margin = float((logits_t[p_tid] - logits_t[n_tid]).item())

        # Optional SwiGLU neuron receptor (only constructed when requested and in bounds)
        u_rec_c0998: Optional[torch.Tensor] = None
        c0998_neuron_dla = 0.0
        c0998_activation = 0.0
        rec_layer_eff = -1
        if receptor_layer is not None and receptor_col is not None and self.n_layers > 0:
            rec_layer_eff = max(0, min(int(receptor_layer), self.n_layers - 1))
            max_col = int(self.layers[rec_layer_eff].mlp.gate_proj.weight.shape[0]) - 1
            rec_col_eff = max(0, min(int(receptor_col), max_col))
            receptor_spec = self.head_analyzer.build_target_neuron_receptor(
                h_mid_pre_mlp=pre_mlp_h_box[rec_layer_eff],
                x_mlp_in=mlp_in_box[rec_layer_eff],
                u_dla=u_dla,
                target_layer=rec_layer_eff,
                target_col=rec_col_eff,
            )
            u_rec_c0998 = receptor_spec.u_receptor_exact
            c0998_neuron_dla = receptor_spec.neuron_dla
            c0998_activation = receptor_spec.activation

        # Unroll all DeltaNet layers (unless skip_deltanet_unroll is set)
        deltanet_heads: List[DeltaNetHeadDecompositionRecord] = []
        layer_checkpoint_spectra: Dict[int, Dict[int, Dict[str, Any]]] = {}
        token_series_by_layer: Dict[int, Dict[str, Any]] = {}
        dn_src_sum_vec = np.zeros(t + 1, dtype=np.float64)

        if not skip_deltanet_unroll:
            for l_idx in self.deltanet_layers:
                unrolled = self.unroll_deltanet_layer_exact(
                    layer_idx=l_idx,
                    x_dn_in=dn_in_seq_box[l_idx],
                    u_dla=u_dla,
                    u_rec_c0998=u_rec_c0998,
                    t_star=t,
                    decoded_tokens=decoded_tokens,
                    prompt_end_pos=prompt_end_pos,
                    first_wait_pos=first_wait_pos,
                    conclusion_start_pos=conclusion_start_pos,
                    checkpoint_positions=checkpoint_positions,
                    receptor_layer=rec_layer_eff if u_rec_c0998 is not None else None,
                )
                deltanet_heads.extend(unrolled["head_records"])
                dn_src_sum_vec += unrolled["dla_src_matrix"].sum(axis=1)
                if checkpoint_positions:
                    layer_checkpoint_spectra[l_idx] = unrolled["checkpoint_spectra"]
                if return_token_series:
                    token_series_by_layer[l_idx] = {
                        "dla_src_matrix": unrolled["dla_src_matrix"],
                        "rec_src_matrix": unrolled["rec_src_matrix"],
                        "alpha_seq": unrolled["alpha_seq"],
                        "beta_seq": unrolled["beta_seq"],
                    }

        # Compute 3:1 Seam Handoff telemetry across all layers at t*
        layer_seam_profile: List[Dict[str, Any]] = []
        running_margin = float(torch.dot(all_hs[0][0, t].float(), u_dla).item())
        for l_idx in range(self.n_layers):
            h_in_l = all_hs[l_idx][0, t].float()
            h_out_l = all_hs[l_idx + 1][0, t].float()
            dh_a = attn_delta_box[l_idx]
            dh_m = mlp_delta_box[l_idx]
            dla_a = float(torch.dot(dh_a, u_dla).item())
            dla_m = float(torch.dot(dh_m, u_dla).item())
            rec_a = (
                float(torch.dot(dh_a, u_rec_c0998).item())
                if (u_rec_c0998 is not None and l_idx <= rec_layer_eff)
                else 0.0
            )
            rec_m = (
                float(torch.dot(dh_m, u_rec_c0998).item())
                if (u_rec_c0998 is not None and l_idx < rec_layer_eff)
                else 0.0
            )
            running_margin += dla_a + dla_m

            cos_step = float(
                F.cosine_similarity(h_in_l.unsqueeze(0), h_out_l.unsqueeze(0)).item()
            )
            ang_deg = float(np.degrees(np.arccos(np.clip(cos_step, -1.0, 1.0))))

            if l_idx in self.deltanet_layers and not skip_deltanet_unroll:
                l_heads = [r for r in deltanet_heads if r.layer == l_idx]
                prior_dla = sum(r.prior_carry_dla for r in l_heads)
                erase_dla = sum(r.key_erase_dla for r in l_heads)
                carry_dla = sum(r.net_carryover_dla for r in l_heads)
                fresh_dla = sum(r.fresh_write_dla for r in l_heads)
                cons_err_l = max((r.conservation_err for r in l_heads), default=0.0)
                mean_alpha_l = float(np.mean([r.alpha_t for r in l_heads]))
                mean_beta_l = float(np.mean([r.beta_t for r in l_heads]))
                mean_rank_l = float(np.mean([r.state_eff_rank for r in l_heads]))
                mean_frob_l = float(np.mean([r.state_frob_norm for r in l_heads]))
            else:
                prior_dla = 0.0
                erase_dla = 0.0
                carry_dla = 0.0
                fresh_dla = 0.0
                cons_err_l = 0.0
                mean_alpha_l = 0.0
                mean_beta_l = 0.0
                mean_rank_l = 0.0
                mean_frob_l = 0.0

            layer_seam_profile.append(
                {
                    "layer": l_idx,
                    "layer_type": self.layer_types[l_idx],
                    "attn_dla": dla_a,
                    "mlp_dla": dla_m,
                    "total_layer_dla": dla_a + dla_m,
                    "cumulative_dla_margin": running_margin,
                    "c0998_receptor_attn": rec_a,
                    "c0998_receptor_mlp": rec_m,
                    "deltanet_prior_carry_dla": prior_dla,
                    "deltanet_key_erase_dla": erase_dla,
                    "deltanet_carryover_dla": carry_dla,
                    "deltanet_fresh_write_dla": fresh_dla,
                    "deltanet_conservation_err": cons_err_l,
                    "mean_alpha": mean_alpha_l,
                    "mean_beta": mean_beta_l,
                    "mean_eff_rank": mean_rank_l,
                    "mean_frob_norm": mean_frob_l,
                    "angular_turn_deg": ang_deg,
                }
            )

        u_rec_gqa = u_rec_c0998 if u_rec_c0998 is not None else torch.zeros_like(u_dla)
        gqa_heads = self.head_analyzer._compute_gqa_records(
            sa_in_box=sa_in_box,
            attn_delta_box=attn_delta_box,
            t=t,
            decoded_tokens=decoded_tokens,
            tok_id_list=tok_id_list,
            u_dla=u_dla,
            u_rec_exact=u_rec_gqa,
            target_neuron_layer=rec_layer_eff if u_rec_c0998 is not None else -1,
            top_k_sources=2,
        )

        penult_gqa_layer, final_gqa_layer = resolve_penultimate_and_final_gqa_layers(
            self.layers, target_layer=target_layer
        )
        dh_penult_h04 = self._extract_gqa_head_write_vec(
            sa_in_box=sa_in_box,
            layer_idx=penult_gqa_layer,
            head_idx=4,
            t=t,
        )

        # Exact SQL-agent wire-span source attribution across DeltaNet vs Penult/Final Full-GQA
        wire_spans = _partition_sql_agent_wire_spans(
            full_text=full_text, tokenizer=self.tokenizer, seq_len=t + 1, token_ids=input_ids_override
        )
        penult_gqa_src = np.zeros(t + 1, dtype=np.float64)
        final_gqa_src = np.zeros(t + 1, dtype=np.float64)
        for gh in gqa_heads:
            if penult_gqa_layer is not None and gh.layer == penult_gqa_layer:
                penult_gqa_src += np.asarray(gh.all_source_dla, dtype=np.float64)
            if final_gqa_layer is not None and gh.layer == final_gqa_layer:
                final_gqa_src += np.asarray(gh.all_source_dla, dtype=np.float64)

        sql_span_attribution = {
            "spans": {k: [lo, hi] for k, (lo, hi) in wire_spans.items()},
            "deltanet_adjoint": {
                k: float(dn_src_sum_vec[lo:hi].sum()) if not skip_deltanet_unroll else 0.0
                for k, (lo, hi) in wire_spans.items()
            },
            "penult_gqa": {
                k: float(penult_gqa_src[lo:hi].sum())
                for k, (lo, hi) in wire_spans.items()
            },
            "final_gqa": {
                k: float(final_gqa_src[lo:hi].sum())
                for k, (lo, hi) in wire_spans.items()
            },
        }

        # =====================================================================
        # KV Coat-Hook Extraction across Full-GQA Layers (optional)
        # =====================================================================
        coat_hook_by_layer: Dict[int, Dict[str, Any]] = {}
        if not skip_coat_hooks and self.full_gqa_layers:
            self._ensure_svd_basis()
            assert self.v_vis_svd is not None and self.v_dark_svd is not None and self.v_lex_basis is not None
            cfg = _resolve_language_config(self.model)
            n_heads = int(cfg.num_attention_heads)
            n_kv_heads = int(cfg.num_key_value_heads)
            head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
            kv_groups = max(1, n_heads // n_kv_heads)

            for l_gqa in self.full_gqa_layers:
                if l_gqa not in sa_in_box:
                    continue
                sa_g = self.layers[l_gqa].self_attn
                xg, _ = sa_in_box[l_gqa]
                xg_f = xg[:, : t + 1, :].float()
                wq_g = sa_g.q_proj.weight.detach().float()
                wv_g = sa_g.v_proj.weight.detach().float()
                wo_g = sa_g.o_proj.weight.detach().float()

                if int(wq_g.shape[0]) == n_heads * head_dim * 2:
                    qg_and_gate = (xg_f @ wq_g.T).view(1, t + 1, n_heads, head_dim * 2)
                    _, gate_raw_g = torch.chunk(qg_and_gate, 2, dim=-1)
                    gate_sig_g = torch.sigmoid(gate_raw_g[0, t])
                else:
                    gate_sig_g = torch.ones((n_heads, head_dim), device=self.device, dtype=torch.float32)
                v_all_g = (xg_f @ wv_g.T).view(1, t + 1, n_kv_heads, head_dim)[0]

                v_nl_kv = v_all_g[t]
                u_nl_heads: List[torch.Tensor] = []
                for h_i in range(n_heads):
                    kv_i = h_i // kv_groups
                    wo_hi = wo_g[:, h_i * head_dim : (h_i + 1) * head_dim]
                    u_hi = wo_hi @ (gate_sig_g[h_i] * v_nl_kv[kv_i])
                    u_nl_heads.append(u_hi)
                u_nl_layer = torch.stack(u_nl_heads, dim=0).sum(dim=0)

                proj_vis = self.v_vis_svd.T @ u_nl_layer
                proj_dark = self.v_dark_svd.T @ u_nl_layer
                proj_lex = self.v_lex_basis.T @ u_nl_layer

                tot_sq = float((u_nl_layer * u_nl_layer).sum().item()) + 1e-12
                vis_sq = float((proj_vis * proj_vis).sum().item())
                dark_sq = float((proj_dark * proj_dark).sum().item())
                lex_sq = float((proj_lex * proj_lex).sum().item())

                nl_dla = float(torch.dot(u_nl_layer, u_dla).item())
                nl_c998 = (
                    float(torch.dot(u_nl_layer, u_rec_c0998).item())
                    if (u_rec_c0998 is not None and l_gqa <= rec_layer_eff)
                    else 0.0
                )

                if first_wait_pos is not None and 0 <= first_wait_pos <= t:
                    v_wt_kv = v_all_g[first_wait_pos]
                    u_wt_heads = []
                    for h_i in range(n_heads):
                        kv_i = h_i // kv_groups
                        wo_hi = wo_g[:, h_i * head_dim : (h_i + 1) * head_dim]
                        u_wt_heads.append(wo_hi @ (gate_sig_g[h_i] * v_wt_kv[kv_i]))
                    u_wt_layer = torch.stack(u_wt_heads, dim=0).sum(dim=0)
                    wt_tot_sq = float((u_wt_layer * u_wt_layer).sum().item()) + 1e-12
                    wt_dark_sq = float(((self.v_dark_svd.T @ u_wt_layer) ** 2).sum().item())
                    wt_lex_sq = float(((self.v_lex_basis.T @ u_wt_layer) ** 2).sum().item())
                    wt_dla = float(torch.dot(u_wt_layer, u_dla).item())
                    wt_c998 = (
                        float(torch.dot(u_wt_layer, u_rec_c0998).item())
                        if (u_rec_c0998 is not None and l_gqa <= rec_layer_eff)
                        else 0.0
                    )
                    wait_hook_info = {
                        "present": True,
                        "norm": float(np.sqrt(wt_tot_sq)),
                        "dark_svd_frac": wt_dark_sq / wt_tot_sq,
                        "ker_lex_frac": max(0.0, 1.0 - wt_lex_sq / wt_tot_sq),
                        "surface_dla": wt_dla,
                        "c0998_receptor_push": wt_c998,
                    }
                else:
                    wait_hook_info = {
                        "present": False,
                        "norm": 0.0,
                        "dark_svd_frac": 0.0,
                        "ker_lex_frac": 0.0,
                        "surface_dla": 0.0,
                        "c0998_receptor_push": 0.0,
                    }

                pre_idx = max(0, l_gqa - 3)
                h_pre_3dn = all_hs[pre_idx][0, t].float()
                h_post_3dn = all_hs[l_gqa][0, t].float()
                dh_3dn = h_post_3dn - h_pre_3dn
                gamma_gqa = _get_norm_multiplier(
                    self.layers[l_gqa].input_layernorm, self.d_model, self.device, model=self.model
                )
                eps_in_gqa = _get_norm_eps(self.layers[l_gqa].input_layernorm, model=self.model)
                rms_post_3dn = torch.sqrt(torch.mean(h_post_3dn * h_post_3dn) + eps_in_gqa)
                in_norm_mult = gamma_gqa / rms_post_3dn
                v_nl_from_3dn = ((dh_3dn * in_norm_mult) @ wv_g.T).reshape(-1)
                v_nl_from_pre = ((h_pre_3dn * in_norm_mult) @ wv_g.T).reshape(-1)
                norm_3dn = float(torch.linalg.norm(v_nl_from_3dn).item())
                norm_pre = float(torch.linalg.norm(v_nl_from_pre).item())
                triplet_3dn_share = norm_3dn / (norm_3dn + norm_pre + 1e-12)
                upstream_window_kind = (
                    "pure_gqa_window" if not self.deltanet_layers else "deltanet_3block_triplet"
                )

                coat_hook_by_layer[l_gqa] = {
                    "layer": l_gqa,
                    "upstream_window_kind": upstream_window_kind,
                    "v_nl_flat": v_nl_kv.reshape(-1).detach().cpu().numpy(),
                    "v_nl_from_3dn": v_nl_from_3dn.detach().cpu().numpy(),
                    "triplet_3dn_write_share": triplet_3dn_share,
                    "v_nl_kv0": v_nl_kv[0].detach().cpu().numpy(),
                    "v_nl_kv1": v_nl_kv[min(1, n_kv_heads - 1)].detach().cpu().numpy(),
                    "u_nl_vis_vec": proj_vis.detach().cpu().numpy(),
                    "u_nl_dark_vec": proj_dark.detach().cpu().numpy(),
                    "gate_sig_t": gate_sig_g.detach().cpu().numpy(),
                    "nl_ov_norm": float(np.sqrt(tot_sq)),
                    "nl_vis_svd_frac": vis_sq / tot_sq,
                    "nl_dark_svd_frac": dark_sq / tot_sq,
                    "nl_ker_lex_frac": max(0.0, 1.0 - lex_sq / tot_sq),
                    "nl_surface_dla": nl_dla,
                    "nl_c0998_receptor_push": nl_c998,
                    "wait_hook": wait_hook_info,
                }

        return {
            "t_star": t,
            "architecture_topology": "pure_gqa" if not self.deltanet_layers else "hybrid_deltanet_gqa",
            "deltanet_layer_count": len(self.deltanet_layers),
            "pos_tok_id": p_tid,
            "neg_tok_id": n_tid,
            "logit_margin": logit_margin,
            "logit_margin_wait_minus_close": logit_margin,
            "penult_gqa_layer": penult_gqa_layer,
            "final_gqa_layer": final_gqa_layer,
            "c0998_neuron_dla": c0998_neuron_dla,
            "c0998_activation": c0998_activation,
            "decoded_tokens": decoded_tokens,
            "prompt_end_pos": prompt_end_pos,
            "first_wait_pos": first_wait_pos,
            "conclusion_start_pos": conclusion_start_pos,
            "deltanet_heads": deltanet_heads,
            "gqa_heads": gqa_heads,
            "dh_l19_h04": dh_penult_h04,
            "u_dla": u_dla.detach(),
            "sql_span_attribution": sql_span_attribution,
            "coat_hook_by_layer": coat_hook_by_layer,
            "layer_seam_profile": layer_seam_profile,
            "layer_checkpoint_spectra": layer_checkpoint_spectra,
            "token_series_by_layer": token_series_by_layer,
        }

    # =========================================================================
    # BATCHED (B=10) CAUSAL SEAM, RECURRENT GATE, & COAT-HOOK SURGERY ENGINE
    # =========================================================================
