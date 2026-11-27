"""Step kinematics and sublayer microcircuit attribution."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import torch
import torch.nn.functional as F

from ...model_hooks import (
    _get_norm_eps,
    _resolve_language_config,
    reconstruct_gqa_layer_head_writes,
)
from .records import (
    AttentionHeadDLARecord,
    MLPNeuronDLARecord,
    MicroAttributionReport,
    ReasoningStep,
    SublayerDLARow,
    UnsupervisedKinematicsReport,
)


class _StepAttribution:
    # =========================================================================
    # TRACK 3A: OFF-THE-SHELF `scikit-learn` (`PCA` + `cosine_similarity`) KINEMATICS
    # =========================================================================

    @torch.no_grad()
    def analyze_step_kinematics(
        self,
        full_text: str,
        steps: Sequence[ReasoningStep],
        layer_idx: int = 15,
        hidden_states: Optional[Sequence[torch.Tensor]] = None,
    ) -> UnsupervisedKinematicsReport:
        """
        Compute off-the-shelf `sklearn.metrics.pairwise.cosine_similarity` step recurrence matrix
        `R_{s, s'}` and `sklearn.decomposition.PCA(n_components=2)` trajectory on `1024-D` states.
        """
        if hidden_states is None:
            enc = self.tokenizer(
                full_text, return_tensors="pt", add_special_tokens=False
            ).to(self.device)
            out = self.model(
                input_ids=enc.input_ids, output_hidden_states=True, use_cache=False
            )
            hidden_states = out.hidden_states[1:]

        l_use = max(0, min(int(layer_idx), self.n_layers - 1))
        h_layer = hidden_states[l_use][0].float()
        seq_len = int(h_layer.shape[0])

        step_vecs: List[torch.Tensor] = []
        step_labels: List[str] = []
        step_tags: List[str] = []
        step_top1: List[str] = []

        for s_i, st in enumerate(steps):
            t_idx = max(
                0,
                min(
                    st.pre_step_tok_idx if s_i > 0 else st.end_step_tok_idx,
                    seq_len - 1,
                ),
            )
            h_v = h_layer[t_idx]
            step_vecs.append(h_v)
            short_t = st.text.replace("\n", " ")[:24]
            step_labels.append(f"S{st.step_idx}:{short_t}")
            step_tags.append(st.posthoc_tag)

            h_2d = h_v.unsqueeze(0)
            if self.final_norm_mod is not None:
                normed = self.final_norm_mod(
                    h_2d.to(next(self.final_norm_mod.parameters()).dtype)
                ).float()
            else:
                normed = h_2d
            logits_1d = (normed @ self.w_u.T)[0]
            step_top1.append(self.top_ascii_token_str(logits_1d))

        if not step_vecs:
            step_vecs = [h_layer[-1]]
            step_labels = ["S0"]
            step_tags = ["prompt"]
            step_top1 = [""]

        mat = torch.stack(step_vecs, dim=0)  # [S, d_model]
        norms = torch.linalg.norm(mat, dim=-1) + 1e-12
        mat_np = mat.cpu().numpy().astype(np.float64)

        # Off-the-shelf `sklearn.metrics.pairwise.cosine_similarity`
        rec_mat = cosine_similarity(mat_np)

        n_s = len(step_vecs)
        adj_cos: List[float] = []
        lag2_cos: List[float] = []
        jump_deg: List[float] = []
        dark_fracs: List[float] = []

        for s_i in range(n_s):
            if s_i == 0:
                adj_cos.append(0.0)
                lag2_cos.append(0.0)
                jump_deg.append(90.0)
                dark_fracs.append(float(self.dark_energy_fraction(mat[0]).item()))
            else:
                c1 = float(np.clip(rec_mat[s_i, s_i - 1], -1.0, 1.0))
                adj_cos.append(c1)
                c2 = float(np.clip(rec_mat[s_i, s_i - 2], -1.0, 1.0)) if s_i >= 2 else c1
                lag2_cos.append(c2)
                jump_deg.append(float(np.degrees(np.arccos(c1))))
                delta_h = mat[s_i] - mat[s_i - 1]
                dark_fracs.append(float(self.dark_energy_fraction(delta_h).item()))

        # Off-the-shelf `sklearn.decomposition.PCA` on unit-normalized 1024-D vectors
        unit_np = mat_np / (np.linalg.norm(mat_np, axis=-1, keepdims=True) + 1e-12)
        if n_s >= 2:
            n_comp = min(2, n_s)
            pca = PCA(n_components=n_comp)
            coords_2d = pca.fit_transform(unit_np)
            if n_comp == 1:
                coords_2d = np.column_stack([coords_2d[:, 0], np.zeros(n_s)])
            var_ratios = [float(v) for v in pca.explained_variance_ratio_]
            while len(var_ratios) < 2:
                var_ratios.append(0.0)

            centered = unit_np - unit_np.mean(axis=0, keepdims=True)
            _, s_svd, _ = np.linalg.svd(centered, full_matrices=False)
            eigvals = s_svd**2
            d_eff = float((np.sum(eigvals) ** 2) / (np.sum(eigvals**2) + 1e-12))
            pca_2d = [(float(r[0]), float(r[1])) for r in coords_2d]
        else:
            d_eff = 1.0
            var_ratios = [1.0, 0.0]
            pca_2d = [(0.0, 0.0) for _ in range(n_s)]

        off_diag_vals = adj_cos[2:] + lag2_cos[3:]
        max_off_rec = float(max(off_diag_vals)) if off_diag_vals else 0.0
        limit_cycle = bool(
            max_off_rec >= 0.92
            or sum(1 for t in step_tags if t in ("backtrack_clause", "repeat_orbit")) >= 2
        )

        return UnsupervisedKinematicsReport(
            layer=l_use,
            num_steps=n_s,
            step_labels=step_labels,
            step_posthoc_tags=step_tags,
            step_top1_decoded=step_top1,
            recurrence_matrix=rec_mat.tolist(),
            adjacent_cosine_sim=adj_cos,
            lag2_cosine_sim=lag2_cos,
            step_angular_jump_deg=jump_deg,
            dark_velocity_fraction=dark_fracs,
            residual_norms=norms.cpu().tolist(),
            effective_dim_participation_ratio=d_eff,
            pca_explained_variance_ratio=var_ratios,
            pca_coords_2d=pca_2d,
            limit_cycle_detected=limit_cycle,
            max_off_diag_recurrence=max_off_rec,
        )

    # =========================================================================
    # TRACK 3B: `TransformerLens` DIRECT LOGIT ATTRIBUTION (`DLA`) & NEURON DECOMPOSITION
    # =========================================================================

    @torch.no_grad()
    def attribute_step_microcircuit(
        self,
        full_text: str,
        token_pos: int,
        cand_a_id: Optional[int] = None,
        cand_b_id: Optional[int] = None,
        top_k_columns: int = 25,
        top_k_heads: int = 8,
    ) -> MicroAttributionReport:
        """
        Standard Google DeepMind `TransformerLens` (Neel Nanda) Direct Logit Attribution (`DLA`):
        Decomposes the final logit difference `logit(cand_a) - logit(cand_b)` at position `t`
        into exact linear additive contributions from:
          - `embed` (`h_0`),
          - Each sublayer `L_l.Attn` and `L_l.MLP` (`l in 0..L-1`),
          - Each individual SwiGLU MLP column `L_l.c_k` (`a_{l,k}(t) * <W_down[:,k], u_dla>`),
          - Each Full-GQA attention head `L_l.H_h` (`<Δh_head, u_dla>`) + its attended source tokens.
        Also records coordinate-free `1024-D` Euclidean write norms `||a_{l,k}(t) W_down[:,k]||_2`.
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

        attn_delta_box: Dict[int, torch.Tensor] = {}
        mlp_delta_box: Dict[int, torch.Tensor] = {}
        mlp_in_box: Dict[int, torch.Tensor] = {}
        sa_in_box: Dict[int, Tuple[torch.Tensor, Any]] = {}
        final_in_box: Dict[str, torch.Tensor] = {}

        handles = []
        try:
            for l_idx in range(self.n_layers):
                layer_mod = self.layers[l_idx]
                attn_mod = (
                    layer_mod.linear_attn
                    if hasattr(layer_mod, "linear_attn")
                    else layer_mod.self_attn
                )

                def make_attn_hook(l_cur: int):
                    def _hook(mod, args, out):
                        h = out[0] if isinstance(out, tuple) else out
                        attn_delta_box[l_cur] = h[0, t].detach().float()
                    return _hook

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
                handles.append(layer_mod.mlp.register_forward_pre_hook(make_mlp_pre(l_idx)))
                handles.append(layer_mod.mlp.register_forward_hook(make_mlp_hook(l_idx)))

                if l_idx in self.pointer_gqa_layers and hasattr(layer_mod, "self_attn"):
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

            out = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        all_hs = out.hidden_states
        h_embed = all_hs[0][0, t].float()
        h_final_t = final_in_box.get("h_final", all_hs[-1][0, t].float())
        eps_final = _get_norm_eps(self.final_norm_mod, model=self.model)
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())

        # Exact TransformerLens Direct Logit Attribution readout direction:
        # `u_dla = (gamma_final * (W_U[aid] - W_U[bid])) / rms_final`
        u_dla = ((self.w_u_eff[aid] - self.w_u_eff[bid]).to(self.device) / rms_final)
        embed_dla = float(torch.dot(h_embed, u_dla).item())

        sublayer_rows: List[SublayerDLARow] = []
        all_neuron_records: List[MLPNeuronDLARecord] = []
        peak_dla_val = -1e9
        peak_dla_layer = self.n_layers - 1

        for l_idx in range(self.n_layers):
            h_prev = all_hs[l_idx][0, t].float()
            h_cur = all_hs[l_idx + 1][0, t].float()
            dh_attn = attn_delta_box[l_idx]
            dh_mlp = mlp_delta_box[l_idx]

            norm_prev = float(torch.linalg.norm(h_prev).item()) + 1e-12
            norm_cur = float(torch.linalg.norm(h_cur).item()) + 1e-12
            norm_a = float(torch.linalg.norm(dh_attn).item())
            norm_m = float(torch.linalg.norm(dh_mlp).item())

            cos_layer = float(
                torch.clamp(torch.dot(h_cur, h_prev) / (norm_cur * norm_prev), -1.0, 1.0).item()
            )
            ang_deg = float(np.degrees(np.arccos(cos_layer))) if l_idx > 0 else 0.0

            dla_a = float(torch.dot(dh_attn, u_dla).item())
            dla_m = float(torch.dot(dh_mlp, u_dla).item())
            tot_dla = dla_a + dla_m

            if l_idx >= 6 and tot_dla > peak_dla_val:
                peak_dla_val = tot_dla
                peak_dla_layer = l_idx

            dark_a = float(self.dark_energy_fraction(dh_attn).item())
            dark_m = float(self.dark_energy_fraction(dh_mlp).item())

            sublayer_rows.append(
                SublayerDLARow(
                    layer=l_idx,
                    layer_type=self.layer_types[l_idx],
                    attn_dla=dla_a,
                    mlp_dla=dla_m,
                    total_layer_dla=tot_dla,
                    attn_write_norm=norm_a,
                    mlp_write_norm=norm_m,
                    mlp_to_attn_ratio=norm_m / (norm_a + 1e-12),
                    rel_mlp_write=norm_m / norm_prev,
                    layer_angular_velocity_deg=ang_deg,
                    dark_fraction_attn=dark_a,
                    dark_fraction_mlp=dark_m,
                )
            )

            # Individual SwiGLU column DLA & 1024-D write norms
            x_in = mlp_in_box[l_idx]
            mlp_mod = self.layers[l_idx].mlp
            w_gate = mlp_mod.gate_proj.weight.detach().float()
            w_up = mlp_mod.up_proj.weight.detach().float()
            w_down = mlp_mod.down_proj.weight.detach().float()

            gate_pre = w_gate @ x_in
            up_pre = w_up @ x_in
            act = F.silu(gate_pre) * up_pre  # [d_ff]
            col_norms = torch.linalg.norm(w_down, dim=0)
            write_norms_1024d = torch.abs(act) * col_norms

            u_mlp_turn = dh_mlp / (norm_m + 1e-12)
            proj_turn = act * (w_down.T @ u_mlp_turn)
            dla_cols = act * (w_down.T @ u_dla)  # exact neuron DLA!

            top_pos_i = torch.topk(dla_cols, k=min(15, dla_cols.shape[0])).indices.tolist()
            top_neg_i = torch.topk(
                dla_cols, k=min(15, dla_cols.shape[0]), largest=False
            ).indices.tolist()

            for c_i in set(top_pos_i + top_neg_i):
                act_v = float(act[c_i].item())
                sign_i = 1 if act_v >= 0.0 else -1
                cache_key = (l_idx, int(c_i), sign_i)
                if cache_key not in self._posthoc_col_token_cache:
                    col_vec = w_down[:, c_i] * float(sign_i)
                    self._posthoc_col_token_cache[cache_key] = self.decode_vector_top_tokens(
                        col_vec, k=3
                    )
                push_toks = self._posthoc_col_token_cache[cache_key]

                all_neuron_records.append(
                    MLPNeuronDLARecord(
                        layer=l_idx,
                        layer_type=self.layer_types[l_idx],
                        col_idx=int(c_i),
                        neuron_label=f"L{l_idx:02d}.c{int(c_i):04d}",
                        dla_score=float(dla_cols[c_i].item()),
                        write_norm_1024d=float(write_norms_1024d[c_i].item()),
                        proj_onto_mlp_turn=float(proj_turn[c_i].item()),
                        activation=act_v,
                        gate_pre=float(gate_pre[c_i].item()),
                        up_pre=float(up_pre[c_i].item()),
                        down_col_norm=float(col_norms[c_i].item()),
                        top3_vocab_tokens=push_toks,
                    )
                )

        top_pos_neurons = sorted(all_neuron_records, key=lambda r: r.dla_score, reverse=True)[
            :top_k_columns
        ]
        top_neg_neurons = sorted(all_neuron_records, key=lambda r: r.dla_score)[:top_k_columns]
        peak_layer_neurons = sorted(
            [r for r in all_neuron_records if r.layer == peak_dla_layer],
            key=lambda r: r.dla_score,
            reverse=True,
        )[:10]

        # Per-Head Direct Logit Attribution (`DLA`) & Source Token Pointers
        head_records: List[AttentionHeadDLARecord] = []
        tok_id_list = input_ids[0, : t + 1].tolist()
        decoded_tokens = [
            self.tokenizer.decode([tid]).replace("\n", "\\n") for tid in tok_id_list
        ]

        cfg = _resolve_language_config(self.model)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
        kv_groups = max(1, n_heads // n_kv_heads)

        for l_idx in self.pointer_gqa_layers:
            if l_idx not in sa_in_box:
                continue
            sa = self.layers[l_idx].self_attn
            x_sa_in, pos_emb = sa_in_box[l_idx]
            gqa_layer = reconstruct_gqa_layer_head_writes(
                sa,
                x_sa_in,
                pos_emb,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                t=t,
                device=self.device,
            )
            probs_per_head = gqa_layer["probs_per_head"]
            gate_sig = gqa_layer["gate_sig"]
            dh_per_head = gqa_layer["dh_per_head"]

            for h in range(n_heads):
                h_kv = h // kv_groups
                probs_h = probs_per_head[h]
                dh_head = dh_per_head[h]

                h_dla = float(torch.dot(dh_head, u_dla).item())
                h_write_norm = float(torch.linalg.norm(dh_head).item())

                top_p, top_pos = torch.topk(probs_h, k=min(4, t + 1))
                top_toks: List[Dict[str, Any]] = []
                for p_v, pos_i in zip(top_p.tolist(), top_pos.tolist()):
                    pos_int = int(pos_i)
                    top_toks.append(
                        {
                            "pos": pos_int,
                            "token_str": decoded_tokens[pos_int],
                            "attn_prob": float(p_v),
                            "rel_dist": int(t - pos_int),
                        }
                    )

                head_records.append(
                    AttentionHeadDLARecord(
                        layer=l_idx,
                        head_idx=h,
                        kv_head_idx=h_kv,
                        head_label=f"L{l_idx:02d}.H{h:02d}",
                        dla_score=h_dla,
                        head_write_norm_1024d=h_write_norm,
                        gate_sigmoid_mean=float(gate_sig[h].mean().item()),
                        top_attended_tokens=top_toks,
                    )
                )

        head_records.sort(key=lambda r: abs(r.dla_score), reverse=True)
        total_summed_dla = embed_dla + sum(r.total_layer_dla for r in sublayer_rows)

        return MicroAttributionReport(
            token_pos=t,
            cand_a_token=a_str,
            cand_b_token=b_str,
            embed_dla=embed_dla,
            total_summed_dla=total_summed_dla,
            peak_dla_layer=peak_dla_layer,
            sublayer_rows=sublayer_rows,
            top_positive_dla_neurons=top_pos_neurons,
            top_negative_dla_neurons=top_neg_neurons,
            top_peak_layer_neurons=peak_layer_neurons,
            top_attention_heads_dla=head_records[:top_k_heads],
        )
