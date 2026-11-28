"""Layer visits against shared-prefix and per-lane KV storage."""
from __future__ import annotations

import torch

from .. import radix_siblings as _pkg


class _RadixVisits:
    def _forward_attn_and_post_conv(
        self,
        ctx: _pkg.VisitCallContext,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
    ) -> torch.Tensor:
        b_act, q_len, _ = q_in.shape
        if q_len != 1:
            raise ValueError(f"SharedPrefixRadixBranchCache expects q_len == 1 during decode, got {q_len}")
        if ctx.visit_idx == 0:
            active_max = max((self._delta_lens_py[k] for k in self._active_sibling_tuple()), default=0)
            if active_max >= self.max_delta_tokens:
                raise RuntimeError(
                    f"Sibling delta length exceeded max_delta_tokens={self.max_delta_tokens}"
                )
            if active_max + 1 > self._allocated_delta_cap:
                self._ensure_delta_capacity(active_max + 1)

        c_idx = ctx.cache_layer_idx
        lyr = ctx.decoder_layer
        attn = lyr.self_attn
        pos_ids = ctx.position_ids
        dtype = q_in.dtype
        h_q = int(attn.num_heads)
        h_kv = int(attn.num_key_value_heads)
        d_h = int(attn.head_dim)
        groups = h_q // h_kv
        scaling = float(attn.scaling)

        q_states = attn.q_proj(q_in, pos_ids)  # [B_act, H_q, 1, d_h]
        k_lin = attn.k_proj.linear(k_in)
        v_lin = attn.v_proj.linear(v_in)

        k_prev = self._read_active_conv(c_idx, 0)
        v_prev = self._read_active_conv(c_idx, 1)
        if attn.is_sliding:
            k_scv, k_next = _pkg._step_static_short_conv_1tok(attn.k_proj.sconv, k_lin, k_prev)
            v_scv, v_next = _pkg._step_static_short_conv_1tok(attn.v_proj.sconv, v_lin, v_prev)
        else:
            k_scv, k_next = _pkg._step_dynamic_short_conv_1tok(attn.k_proj.sconv, k_lin, k_in, k_prev)
            v_scv, v_next = _pkg._step_dynamic_short_conv_1tok(attn.v_proj.sconv, v_lin, v_in, v_prev)
        self._save_and_write_active_conv(c_idx, 0, k_next)
        self._save_and_write_active_conv(c_idx, 1, v_next)

        k_states = attn.k_proj.norm(k_scv.view(b_act, 1, h_kv, d_h)).transpose(1, 2).to(dtype=self.kv_dtype)
        v_states = attn.v_proj.norm(v_scv.view(b_act, 1, h_kv, d_h)).transpose(1, 2).to(dtype=self.kv_dtype)

        rel_mod = attn.relative_position_bias
        rel_states = rel_mod.linear(q_in).view(b_act, 1, h_q, -1)
        rel_states = rel_mod.norm(rel_states, pos_ids)
        rel_logits = (rel_states @ rel_mod.proj).transpose(1, 2).float()  # [B_act, H_q, 1, rel_ext]
        sink_logit = attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1).float()  # [B_act, H_q, 1, 1]

        if attn.is_sliding:
            attn_out_f32 = self._attend_swa_slot(
                c_idx,
                q_states.float(),
                k_states,
                v_states,
                rel_logits,
                sink_logit,
                scaling=scaling,
            )
        else:
            attn_out_f32 = self._attend_global_split_lse_slot(
                c_idx,
                q_states.float(),
                k_states,
                v_states,
                pos_ids,
                rel_logits,
                sink_logit,
                scaling=scaling,
            )

        attn_flat = attn_out_f32.to(dtype=dtype).transpose(1, 2).reshape(b_act, 1, h_q * d_h).contiguous()
        o_out = attn.o_proj(attn_flat, q_in)
        p_prev = self._read_active_conv(c_idx, 2)
        post_attn, p_next = _pkg._step_static_short_conv_1tok(lyr.post_attention_convolution, o_out, p_prev)
        self._save_and_write_active_conv(c_idx, 2, p_next)
        return post_attn

    def _attend_swa_slot(
        self,
        c_idx: int,
        q_f32: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        rel_logits: torch.Tensor,
        sink_logit: torch.Tensor,
        *,
        scaling: float,
    ) -> torch.Tensor:
        swa = self.swa_slots[c_idx]
        p_ring = swa.prefix_ring_len
        b_act, h_q, _, d_h = q_f32.shape
        h_kv = int(k_new.shape[1])
        w = self.sliding_window

        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            w_pos = self.delta_lens[k : k + 1] + p_ring
            idx_4d = w_pos.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
            swa.ring_k[k : k + 1].scatter_(2, idx_4d, k_new)
            swa.ring_v[k : k + 1].scatter_(2, idx_4d, v_new)
            new_end = w_pos + 1  # [1]
            s_cap = p_ring + self._delta_lens_py[k] + 1
            k_slice = swa.ring_k[k : k + 1, :, :s_cap, :]
            v_slice = swa.ring_v[k : k + 1, :, :s_cap, :]
        elif self._mode_active_indices is None:
            w_pos = self.delta_lens + p_ring
            idx_4d = w_pos.view(self.k_siblings, 1, 1, 1).expand(self.k_siblings, h_kv, 1, d_h)
            swa.ring_k.scatter_(2, idx_4d, k_new)
            swa.ring_v.scatter_(2, idx_4d, v_new)
            new_end = w_pos + 1  # [K]
            s_cap = p_ring + self._max_delta_used + 1
            k_slice = swa.ring_k[:, :, :s_cap, :]
            v_slice = swa.ring_v[:, :, :s_cap, :]
        else:
            ends: list[torch.Tensor] = []
            max_used_sub = 0
            for local_i, k in enumerate(self._mode_active_indices):
                w_pos_k = self.delta_lens[k : k + 1] + p_ring
                idx_4d_k = w_pos_k.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
                swa.ring_k[k : k + 1].scatter_(2, idx_4d_k, k_new[local_i : local_i + 1])
                swa.ring_v[k : k + 1].scatter_(2, idx_4d_k, v_new[local_i : local_i + 1])
                ends.append(w_pos_k + 1)
                max_used_sub = max(max_used_sub, self._delta_lens_py[k] + 1)
            new_end = _pkg.torch.cat(ends, dim=0)
            s_cap = p_ring + max_used_sub
            k_slice = _pkg.torch.cat([swa.ring_k[k : k + 1, :, :s_cap, :] for k in self._mode_active_indices], dim=0)
            v_slice = _pkg.torch.cat([swa.ring_v[k : k + 1, :, :s_cap, :] for k in self._mode_active_indices], dim=0)

        col_idx = _pkg.torch.arange(s_cap, device=self.device, dtype=_pkg.torch.long).unsqueeze(0)  # [1, s_cap]
        dist = (new_end.unsqueeze(1) - 1) - col_idx  # [B_act, s_cap]
        in_win = (dist >= 0) & (dist < w)
        gather_idx = dist.clamp(0, w - 1)[:, None, :].expand(b_act, h_q, s_cap)
        bias_swa = rel_logits.squeeze(2).gather(-1, gather_idx)
        bias_swa = bias_swa.masked_fill(~in_win[:, None, :], float("-inf"))

        out_swa, lse_swa = _pkg._attention_per_sibling_kv_out_and_lse(
            q_f32, k_slice, v_slice, bias_swa, scaling=scaling
        )
        zeros_out = _pkg.torch.zeros_like(out_swa)
        neg_inf_lse = _pkg.torch.full_like(lse_swa, float("-inf"))
        merged_out, _ = _pkg.combine_split_lse(out_swa, lse_swa, zeros_out, neg_inf_lse, sink_logit=sink_logit)
        return merged_out

    def _attend_global_split_lse_slot(
        self,
        c_idx: int,
        q_f32: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_ids: torch.Tensor,
        rel_logits: torch.Tensor,
        sink_logit: torch.Tensor,
        *,
        scaling: float,
    ) -> torch.Tensor:
        slot = self.global_slots[c_idx]
        b_act, h_q, _, d_h = q_f32.shape
        h_kv = int(k_new.shape[1])
        groups = h_q // h_kv
        rel_ext = self.rel_extent

        # 1. Shared immutable prefix (`[1, H_kv, L_0, d_h]`, single GQA pass grouped by KV head):
        if self.prefix_len > 0:
            q_by_kv = q_f32.reshape(b_act, h_kv, groups, d_h).permute(1, 0, 2, 3).reshape(1, h_kv, b_act * groups, d_h)
            far_split = max(0, self.prefix_len - rel_ext)

            if far_split > 0:
                out_far, lse_far = _pkg._attention_segment_out_and_lse_grouped_gqa(
                    q_by_kv,
                    slot.prefix_k[:, :, :far_split, :],
                    slot.prefix_v[:, :, :far_split, :],
                    bias_grouped=None,
                    scaling=scaling,
                    b_act=b_act,
                    h_kv=h_kv,
                    groups=groups,
                    d_h=d_h,
                )
            else:
                out_far = _pkg.torch.zeros((b_act, h_q, 1, d_h), dtype=_pkg.torch.float32, device=self.device)
                lse_far = _pkg.torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=_pkg.torch.float32, device=self.device)

            near_prefix_len = self.prefix_len - far_split
            if near_prefix_len > 0:
                kv_pos = _pkg.torch.arange(far_split, self.prefix_len, device=self.device, dtype=_pkg.torch.long).unsqueeze(0)
                dist_pref = pos_ids.long() - kv_pos  # [B_act, near_prefix_len]
                in_rel_pref = (dist_pref >= 0) & (dist_pref < rel_ext)
                g_pref = dist_pref.clamp(0, rel_ext - 1)[:, None, :].expand(b_act, h_q, near_prefix_len)
                bias_pref = rel_logits.squeeze(2).gather(-1, g_pref).masked_fill(~in_rel_pref[:, None, :], 0.0)
                bias_pref_grp = (
                    bias_pref.reshape(b_act, h_kv, groups, near_prefix_len)
                    .permute(1, 0, 2, 3)
                    .reshape(1, h_kv, b_act * groups, near_prefix_len)
                )
                out_near_pref, lse_near_pref = _pkg._attention_segment_out_and_lse_grouped_gqa(
                    q_by_kv,
                    slot.prefix_k[:, :, far_split : self.prefix_len, :],
                    slot.prefix_v[:, :, far_split : self.prefix_len, :],
                    bias_grouped=bias_pref_grp,
                    scaling=scaling,
                    b_act=b_act,
                    h_kv=h_kv,
                    groups=groups,
                    d_h=d_h,
                )
                out_prefix, lse_prefix = _pkg.combine_split_lse(out_far, lse_far, out_near_pref, lse_near_pref)
            else:
                out_prefix, lse_prefix = out_far, lse_far
        else:
            out_prefix = _pkg.torch.zeros((b_act, h_q, 1, d_h), dtype=_pkg.torch.float32, device=self.device)
            lse_prefix = _pkg.torch.full((b_act, h_q, 1, 1), float("-inf"), dtype=_pkg.torch.float32, device=self.device)

        # 2. Per-sibling delta KV (`[B_act, H_kv, S_d, d_h]`):
        if self._mode_single_idx is not None:
            k = self._mode_single_idx
            w_pos = self.delta_lens[k : k + 1]
            idx_4d = w_pos.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
            slot.delta_k[k : k + 1].scatter_(2, idx_4d, k_new)
            slot.delta_v[k : k + 1].scatter_(2, idx_4d, v_new)
            new_d_lens = w_pos + 1
            s_d = self._delta_lens_py[k] + 1
            dk_slice = slot.delta_k[k : k + 1, :, :s_d, :]
            dv_slice = slot.delta_v[k : k + 1, :, :s_d, :]
        elif self._mode_active_indices is None:
            w_pos = self.delta_lens
            idx_4d = w_pos.view(self.k_siblings, 1, 1, 1).expand(self.k_siblings, h_kv, 1, d_h)
            slot.delta_k.scatter_(2, idx_4d, k_new)
            slot.delta_v.scatter_(2, idx_4d, v_new)
            new_d_lens = w_pos + 1
            s_d = self._max_delta_used + 1
            dk_slice = slot.delta_k[:, :, :s_d, :]
            dv_slice = slot.delta_v[:, :, :s_d, :]
        else:
            d_lens_list: list[torch.Tensor] = []
            s_d = 0
            for local_i, k in enumerate(self._mode_active_indices):
                w_pos_k = self.delta_lens[k : k + 1]
                idx_4d_k = w_pos_k.view(1, 1, 1, 1).expand(1, h_kv, 1, d_h)
                slot.delta_k[k : k + 1].scatter_(2, idx_4d_k, k_new[local_i : local_i + 1])
                slot.delta_v[k : k + 1].scatter_(2, idx_4d_k, v_new[local_i : local_i + 1])
                d_lens_list.append(w_pos_k + 1)
                s_d = max(s_d, self._delta_lens_py[k] + 1)
            new_d_lens = _pkg.torch.cat(d_lens_list, dim=0)
            dk_slice = _pkg.torch.cat([slot.delta_k[k : k + 1, :, :s_d, :] for k in self._mode_active_indices], dim=0)
            dv_slice = _pkg.torch.cat([slot.delta_v[k : k + 1, :, :s_d, :] for k in self._mode_active_indices], dim=0)

        d_col = _pkg.torch.arange(s_d, device=self.device, dtype=_pkg.torch.long).unsqueeze(0)  # [1, s_d]
        valid_d = d_col < new_d_lens.unsqueeze(1)
        dist_d = (new_d_lens.unsqueeze(1) - 1) - d_col
        in_rel_d = (dist_d >= 0) & (dist_d < rel_ext)
        g_d = dist_d.clamp(0, rel_ext - 1)[:, None, :].expand(b_act, h_q, s_d)
        bias_d = rel_logits.squeeze(2).gather(-1, g_d).masked_fill(~in_rel_d[:, None, :], 0.0)
        bias_d = bias_d.masked_fill(~valid_d[:, None, :], float("-inf"))

        out_delta, lse_delta = _pkg._attention_per_sibling_kv_out_and_lse(
            q_f32, dk_slice, dv_slice, bias_d, scaling=scaling
        )

        # 3. Exact associative fp32 Split-LSE merge across shared prefix + per-sibling delta + sink:
        merged_out, _ = _pkg.combine_split_lse(
            out_prefix,
            lse_prefix,
            out_delta,
            lse_delta,
            sink_logit=sink_logit,
        )
        return merged_out

    def _forward_post_mlp_conv(self, ctx: _pkg.VisitCallContext, mlp_raw: torch.Tensor) -> torch.Tensor:
        c_idx = ctx.cache_layer_idx
        m_prev = self._read_active_conv(c_idx, 3)
        post_mlp, m_next = _pkg._step_static_short_conv_1tok(ctx.decoder_layer.post_mlp_convolution, mlp_raw, m_prev)
        self._save_and_write_active_conv(c_idx, 3, m_next)
        if ctx.visit_idx == self.total_visits - 1:
            self._advance_step_counters_after_visit47()
        return post_mlp

    def execute_layer_visit(self, ctx: _pkg.VisitCallContext) -> _pkg.LayerVisitResult:
        """`layer_executor` callback for `run_48_visit_pass`."""
        return _pkg.execute_visit_subblocks(
            ctx,
            attn_and_post_conv_fn=self._forward_attn_and_post_conv,
            post_mlp_conv_fn=self._forward_post_mlp_conv,
        )
