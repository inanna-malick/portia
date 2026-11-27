"""Counterfactual carryover and fresh-write interventions."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ...model_hooks import _get_norm_eps
from ..head_and_patchscope import resolve_penultimate_and_final_gqa_layers


class _CausalInterventions:
    @torch.no_grad()
    def evaluate_causal_deltanet_interventions(
        self,
        full_text: str,
        t_star: int,
        dh_l19_h04: Optional[torch.Tensor] = None,
        dh_l23_coathook_proj: Optional[torch.Tensor] = None,
        return_l19_counterfactual: bool = False,
    ) -> Any:
        r"""
        Tests exact causal interventions at the `DeltaNet <-> Full-GQA` seam at `t_star`
        in a SINGLE batched `B = 10` forward pass, measuring `logit('Wait') - logit('</think>')`,
        `P('</think>')`, and `L16.c0998` activation across 10 surgical configurations:
          0. `baseline`: Unedited forward pass.
          1. `damp_l16_deltanet_feeders`: Zero/damp `L16.DH02, L16.DH14, L16.DH04, L13.DH13, L12.DH12`
             (the persistent alpha ~ 1 DeltaNet heads feeding `L16.c0998`).
          2. `flush_late_deltanet_proloop`: Zero the recurrent readout of `L21.DH05, L22.DH08, L20.DH09`
             (the late DeltaNet heads that override `L19.H04`'s brake).
          3. `boost_l22_dh13_brake_2.5x`: Amplify native anti-loop DeltaNet brake heads
             `L22.DH13` (gamma=0.999) and `L18.DH14` by `2.5x`.
          4. `combined_deltanet_only`: Combine (1) + (2) + (3) purely inside Gated-DeltaNet heads
             (zero edits to Full-GQA or MLP neurons!).
          5. `ablate_gqa_l19_h04_brake`: Counterfactual ablation of `Full-GQA` firefighter `L19.H04`
             to measure how `L20-L22` DeltaNet heads respond when `L19.H04` is removed.
          6. `boost_gqa_l19_h04_only_1.5x`: Boost `Full-GQA` `L19.H04` alone by `1.5x` without
             flushing `L21.DH05 / L22.DH08`.
          7. `hybrid_seam_synergy`: Combined `DeltaNet` State Surgery (`L16.DH02/14/04` +
             `L21.DH05/L22.DH08` damp + `2.5x L22.DH13`) + `1.5x GQA L19.H04` + `L16.c0998` damp.
          8. `coathook_l23_anxiety_proj_only`: Surgical rank-1 projection of the RLVR
             newline-anxiety tag on `L23.H05/06/07 (KV1)` and `L23.H02 (KV0)` (`\n` KV coat-hook
             reader) orthogonalized against the genuine algebraic error vector `d_err` and
             preserving 100% of `Omega_dark = ker W_U`.
          9. `transplant_deltanet_plus_l23_coathook`: Combined DeltaNet + L23 intervention combining
             (a) `Gated-DeltaNet` State Surgery (`L16.DH02/04/14` + `L21.DH05/L22.DH08` damp +
             `2.5x L22.DH13`) + `1.5x GQA L19.H04` + (b) `L23` KV Coat-Hook Surgical
             Projection (`preserving Omega_dark & genuine error catch`)!
        """
        enc = self.tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        input_ids_1 = enc.input_ids[:, : t_star + 1]
        t = int(input_ids_1.shape[1]) - 1

        penult_l, final_l = resolve_penultimate_and_final_gqa_layers(self.layers)
        l19_ref = penult_l if penult_l is not None else min(19, self.n_layers - 1)
        l23_ref = final_l if final_l is not None else min(23, self.n_layers - 1)
        if dh_l19_h04 is None:
            l19_sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}

            def _l19_pre(mod, args, kwargs):
                h_in = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pos_emb = kwargs.get(
                    "position_embeddings", args[1] if len(args) > 1 else None
                )
                l19_sa_in_box[l19_ref] = (h_in.detach(), pos_emb)

            h_pre = self.layers[l19_ref].self_attn.register_forward_pre_hook(
                _l19_pre, with_kwargs=True
            )
            try:
                _ = self.model(input_ids=input_ids_1, use_cache=False)
            finally:
                h_pre.remove()
            dh_l19_h04 = self._extract_gqa_head_write_vec(
                sa_in_box=l19_sa_in_box,
                layer_idx=l19_ref,
                head_idx=4,
                t=t,
            )

        arm_names = [
            "baseline",
            "damp_l16_deltanet_feeders",
            "flush_late_deltanet_proloop",
            "boost_l22_dh13_brake_2.5x",
            "combined_deltanet_only",
            "ablate_gqa_l19_h04_brake",
            "boost_gqa_l19_h04_only_1.5x",
            "hybrid_seam_synergy",
            "coathook_l23_anxiety_proj_only",
            "transplant_deltanet_plus_l23_coathook",
        ]
        n_arms = len(arm_names)
        l16_feeders = {
            (13, 13): 0.0,
            (14, 12): 0.0,
            (16, 1): 0.0,
            (16, 2): 0.0,
            (16, 4): 0.0,
            (16, 14): 0.0,
            (16, 15): 0.0,
        }
        late_proloop = {
            (20, 9): 0.0,
            (21, 5): 0.0,
            (21, 14): 0.0,
            (21, 15): 0.0,
            (22, 6): 0.0,
            (22, 7): 0.0,
            (22, 8): 0.0,
            (22, 10): 0.0,
        }
        brake_boost = {
            (22, 13): 3.0,
            (21, 4): 2.0,
        }
        combined_dn = {}
        combined_dn.update(l16_feeders)
        combined_dn.update(late_proloop)
        combined_dn.update(brake_boost)

        arm_dn_maps = [
            {},             # 0: baseline
            l16_feeders,    # 1: damp_l16_deltanet_feeders
            late_proloop,   # 2: flush_late_deltanet_proloop
            brake_boost,    # 3: boost_l22_dh13_brake_2.5x
            combined_dn,    # 4: combined_deltanet_only
            {},             # 5: ablate_gqa_l19_h04_brake
            {},             # 6: boost_gqa_l19_h04_only_1.5x
            combined_dn,    # 7: hybrid_seam_synergy
            {},             # 8: coathook_l23_anxiety_proj_only
            combined_dn,    # 9: transplant_deltanet_plus_l23_coathook
        ]
        l19_scales = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.5, 1.5, 1.0, 1.5]
        c0998_scales = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]
        l23_coathook_active = [False, False, False, False, False, False, False, False, True, True]

        # Collect active DeltaNet layers across all arms (filtered safely on pure-GQA / non-24L models)
        raw_dn_candidates = {l_i for m in arm_dn_maps for (l_i, _) in m.keys()} | (
            {20, 21, 22} if return_l19_counterfactual else set()
        )
        active_dn_layers = sorted(
            l_i
            for l_i in raw_dn_candidates
            if 0 <= l_i < self.n_layers and hasattr(self.layers[l_i], "linear_attn")
        )
        c998_acts_batch: List[float] = [0.0] * n_arms
        late_dn_out_in: Dict[int, torch.Tensor] = {}
        final_in_batch: Dict[str, torch.Tensor] = {}

        hooks = []
        try:
            for l_i in active_dn_layers:
                dn_mod = self.layers[l_i].linear_attn
                d_v = int(dn_mod.head_v_dim)
                n_vh = int(dn_mod.num_v_heads)
                # Build per-arm head scale map for layer l_i
                layer_arm_edits: List[Tuple[int, int, float]] = []
                for b_idx, m in enumerate(arm_dn_maps):
                    for (ml, mh), sc in m.items():
                        if ml == l_i and 0 <= mh < n_vh:
                            layer_arm_edits.append((b_idx, mh, sc))

                def make_dn_pre_batch(
                    lc: int, edits: List[Tuple[int, int, float]], dv: int
                ):
                    def _pre(mod, args):
                        z_in = args[0]
                        if edits:
                            z_in = z_in.clone()
                            for b_i, h_k, sc_val in edits:
                                z_in[b_i, t, h_k * dv : (h_k + 1) * dv] *= sc_val
                        if return_l19_counterfactual and lc in (20, 21, 22):
                            late_dn_out_in[lc] = z_in[:, t, :].detach().float()
                        return (z_in,) + args[1:]
                    return _pre

                hooks.append(
                    dn_mod.out_proj.register_forward_pre_hook(
                        make_dn_pre_batch(l_i, layer_arm_edits, d_v)
                    )
                )

            def _l19_batch_hook(mod, args, out):
                h_out = out[0] if isinstance(out, tuple) else out
                h_cl = h_out.clone()
                dh_cast = dh_l19_h04.to(h_cl.dtype)
                for b_i, sc in enumerate(l19_scales):
                    if abs(sc - 1.0) > 1e-6:
                        h_cl[b_i, t] = h_cl[b_i, t] + (sc - 1.0) * dh_cast
                return (h_cl,) + out[1:] if isinstance(out, tuple) else h_cl

            if hasattr(self.layers[l19_ref], "self_attn"):
                hooks.append(self.layers[l19_ref].self_attn.register_forward_hook(_l19_batch_hook))

            if dh_l23_coathook_proj is not None and hasattr(self.layers[l23_ref], "self_attn"):
                def _l23_batch_hook(mod, args, out):
                    h_out = out[0] if isinstance(out, tuple) else out
                    h_cl = h_out.clone()
                    dh23_cast = dh_l23_coathook_proj.to(h_cl.dtype)
                    for b_i, active_23 in enumerate(l23_coathook_active):
                        if active_23:
                            h_cl[b_i, t] = h_cl[b_i, t] + dh23_cast
                    return (h_cl,) + out[1:] if isinstance(out, tuple) else h_cl

                hooks.append(self.layers[l23_ref].self_attn.register_forward_hook(_l23_batch_hook))

            l16_ref = min(16, self.n_layers - 1)
            c998_ref = min(998, int(self.layers[l16_ref].mlp.down_proj.weight.shape[1]) - 1)

            def _l16_down_batch_pre(mod, args):
                act_in = args[0].clone()
                for b_i in range(n_arms):
                    c998_acts_batch[b_i] = float(act_in[b_i, t, c998_ref].item())
                    if abs(c0998_scales[b_i] - 1.0) > 1e-6:
                        act_in[b_i, t, c998_ref] = act_in[b_i, t, c998_ref] * c0998_scales[b_i]
                return (act_in,) + args[1:]

            hooks.append(
                self.layers[l16_ref].mlp.down_proj.register_forward_pre_hook(_l16_down_batch_pre)
            )

            # For arm 7 (hybrid_seam_synergy), also damp the companion SwiGLU arsonists when in bounds
            companion_mlp_cols = [(18, 1261), (20, 1111), (22, 11), (23, 66)]
            for ml_i, col_i in companion_mlp_cols:
                if not (0 <= ml_i < self.n_layers):
                    continue
                if not (0 <= col_i < int(self.layers[ml_i].mlp.down_proj.weight.shape[1])):
                    continue
                def make_mlp_col_hook(ci: int):
                    def _m_pre(mod, args):
                        act_in = args[0].clone()
                        act_in[7, t, ci] = 0.0
                        return (act_in,) + args[1:]
                    return _m_pre
                hooks.append(
                    self.layers[ml_i].mlp.down_proj.register_forward_pre_hook(
                        make_mlp_col_hook(col_i)
                    )
                )

            if return_l19_counterfactual and self.final_norm_mod is not None:
                def _fpre_b(mod, args):
                    final_in_batch["h"] = args[0][:, t, :].detach().float()
                hooks.append(self.final_norm_mod.register_forward_pre_hook(_fpre_b))

            batch_ids = input_ids_1.expand(n_arms, -1).contiguous()
            out_b = self.model(input_ids=batch_ids, use_cache=False)
            logits_b = out_b.logits[:, t, :].float()
        finally:
            for hk in hooks:
                hk.remove()

        results: Dict[str, Dict[str, float]] = {}
        for b_i, name in enumerate(arm_names):
            lg = logits_b[b_i]
            margin_c = float(
                (lg[self.wait_tok_id] - lg[self.think_end_tok_id]).item()
            )
            pair_probs = F.softmax(
                torch.stack([lg[self.wait_tok_id], lg[self.think_end_tok_id]]),
                dim=0,
            )
            p_close = float(pair_probs[1].item())
            results[name] = {
                "logit_margin": margin_c,
                "p_close_vs_wait": p_close,
                "closes_stream": 1.0 if margin_c < 0.0 else 0.0,
                "c0998_activation": c998_acts_batch[b_i],
            }

        if not return_l19_counterfactual:
            return results

        # Compute exact L19.H04 counterfactual DLA shift on L20..L22 heads (row 5 vs row 0)
        eps_final = _get_norm_eps(self.final_norm_mod, model=self.model)
        h_fin_0 = final_in_batch["h"][0]
        h_fin_5 = final_in_batch["h"][5]
        rms_0 = float(torch.sqrt(torch.mean(h_fin_0 * h_fin_0) + eps_final).item())
        rms_5 = float(torch.sqrt(torch.mean(h_fin_5 * h_fin_5) + eps_final).item())
        u_dla_0 = (
            self.w_u_eff[self.wait_tok_id] - self.w_u_eff[self.think_end_tok_id]
        ).to(self.device) / rms_0
        u_dla_5 = (
            self.w_u_eff[self.wait_tok_id] - self.w_u_eff[self.think_end_tok_id]
        ).to(self.device) / rms_5

        cf_shifts: Dict[str, float] = {}
        for l_i in (20, 21, 22):
            if l_i not in late_dn_out_in or not (0 <= l_i < self.n_layers) or not hasattr(self.layers[l_i], "linear_attn"):
                continue
            dn_mod = self.layers[l_i].linear_attn
            w_out = dn_mod.out_proj.weight.detach().float()
            z_0 = late_dn_out_in[l_i][0]
            z_5 = late_dn_out_in[l_i][5]
            d_v = int(dn_mod.head_v_dim)
            for h_k in range(int(dn_mod.num_v_heads)):
                w_h = w_out[:, h_k * d_v : (h_k + 1) * d_v]
                dla_0 = float(torch.dot(w_h @ z_0[h_k * d_v : (h_k + 1) * d_v], u_dla_0).item())
                dla_5 = float(torch.dot(w_h @ z_5[h_k * d_v : (h_k + 1) * d_v], u_dla_5).item())
                cf_shifts[f"L{l_i:02d}.DH{h_k:02d}"] = dla_5 - dla_0

        return results, cf_shifts


# =============================================================================
# HIGH-RESOLUTION MULTI-PANEL `.png` RENDERERS
