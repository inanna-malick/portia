from __future__ import annotations

from .. import head_and_patchscope as _pkg
from . import Any, Dict, List, Optional, Sequence, Tuple, torch


class _HeadAttribution:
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
        *,
        input_ids_override: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """
        In a single forward pass on `full_text` (or exact `input_ids_override`) at fork position `token_pos` (`t*`), computes:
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
        if input_ids_override is not None:
            input_ids = torch.tensor([[int(x) for x in input_ids_override]], dtype=torch.long, device=self.device)
        else:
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
        try:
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
        finally:
            for h in handles:
                h.remove()

        all_hs = out.hidden_states
        h_embed = all_hs[0][0, t].float()
        h_final_t = final_in_box.get("h_final", all_hs[-1][0, t].float())
        eps_final = _pkg._get_norm_eps(self.final_norm_mod, model=self.model)
        rms_final = float(torch.sqrt(torch.mean(h_final_t * h_final_t) + eps_final).item())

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
                x_cand_proj = x_cand.to(dtype=mlp_cand.gate_proj.weight.dtype)
                act_cand = _pkg.F.silu(mlp_cand.gate_proj(x_cand_proj).float()) * mlp_cand.up_proj(x_cand_proj).float()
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
