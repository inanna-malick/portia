from __future__ import annotations

from .. import head_and_patchscope as _pkg
from . import (
    Any,
    DeltaNetHeadRecord,
    Dict,
    List,
    Optional,
    Sequence,
    SourceTokenAttributionItem,
    Tuple,
    ValueWeightedGQAHeadRecord,
    torch,
)


class _HeadRecords:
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
        cfg = _pkg._resolve_language_config(self.model)
        n_heads = int(cfg.num_attention_heads)
        n_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))
        kv_groups = max(1, n_heads // n_kv_heads)

        records: List[ValueWeightedGQAHeadRecord] = []

        for l_idx in self.full_gqa_layers:
            if l_idx not in sa_in_box:
                continue
            sa = self.layers[l_idx].self_attn
            x_sa_in, pos_emb = sa_in_box[l_idx]
            gqa_layer = _pkg.reconstruct_gqa_layer_head_writes(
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
            v_states = gqa_layer["v_states"]
            gate_sig = gqa_layer["gate_sig"]
            w_o = gqa_layer["w_o"]
            dh_per_head = gqa_layer["dh_per_head"]

            for h in range(n_heads):
                h_kv = h // kv_groups
                probs_h = probs_per_head[h]  # [t + 1]
                v_h = v_states[:, h_kv, :]   # [t + 1, head_dim]
                g_h = gate_sig[h]            # [head_dim]
                w_o_h = w_o[:, h * head_dim : (h + 1) * head_dim]  # [d_model, head_dim]
                dh_head = dh_per_head[h]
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
                        _pkg.SourceTokenAttributionItem(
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
                    _pkg.ValueWeightedGQAHeadRecord(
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
                g_vec = -dn_mod.A_log.float().exp() * _pkg.F.softplus(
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
                    _pkg.DeltaNetHeadRecord(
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
        *,
        input_ids_override: Optional[Sequence[int]] = None,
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
            input_ids_override=input_ids_override,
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
