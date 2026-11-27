"""Branchless PyTorch Declarative Tensor-Register VM (`worker_common.tensor_vm`)."""
from __future__ import annotations
import json, torch, torch.nn.functional as F
from pathlib import Path
from typing import NamedTuple
from safetensors.torch import load_file
NUM_LIMBS, FRAC_LIMBS, STACK_DEPTH, STACK_WIDTH, MAX_EMIT = 10, 2, 16, 12, 128
MODES, DIVS, DYCKS, SEPS = {"arithmetic": 0, "boolean": 1, "dyck": 2, "sequence_sort": 3}, {"exact_decimal": 0, "floor_integer": 1}, {"complete_closing": 0, "valid_invalid": 1}, {"space": 0, "comma_space": 1}
LATCH_SPECS = ((1, 1, 0), (2, 2, 4), (4, 4, 2), (8, 8, 32), (16, 16, 0), (32, 32, 8), (64, 64, 0), (128, 128, 0))
TensorVmStepOut = NamedTuple("TensorVmStepOut", [("emit_active", torch.Tensor), ("emitted_tokens", torch.Tensor), ("layout_state", torch.Tensor), ("kw_state", torch.Tensor), ("counters", torch.Tensor), ("kw_counters", torch.Tensor), ("constraint_mask", torch.Tensor), ("residual_delta", torch.Tensor | None), ("emit_logit_delta", torch.Tensor)])
def _norm_zero(v: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.where((v[:, 1:] == 0).all(-1), torch.ones_like(v[:, 0]), v[:, 0])[:, None], v[:, 1:]], -1)
def _cmp_ge(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ge = torch.ones_like(a[..., 0], dtype=torch.bool)
    for k in range(a.shape[-1]):
        ge = torch.where(a[..., k] != b[..., k], a[..., k] > b[..., k], ge)
    return ge
def _carry1000(t: torch.Tensor, c0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    c, cols = torch.zeros_like(t[..., 0]) if c0 is None else c0, []
    for k in range(t.shape[-1]):
        cur = t[..., k] + c
        cols.append(cur % 1000)
        c = cur // 1000
    return torch.stack(cols, -1), c
def _borrow1000(dm: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    bw, cols = torch.zeros_like(hi[:, 0]), []
    for k in range(hi.shape[-1]):
        di = (hi[:, k] - lo[:, k] - bw + 1000).clamp(0, 2999)
        bw = 1 - dm[di, 0]
        cols.append(dm[di, 1])
    return torch.stack(cols, -1)

class TorchTensorVm:
    """COMPLIANCE-legal branchless tensor-register VM with zero-copy `(norm, lm_head)` writes."""
    def __init__(self, bundle_dir: str | Path, batch_size: int = 1, device: str | torch.device = "cpu", norm_weight: torch.Tensor | None = None, lm_head_weight: torch.Tensor | None = None) -> None:
        bdir = Path(bundle_dir)
        self.manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        cfg, self.dev, self.B, self.V = self.manifest["config"], torch.device(device), max(1, int(batch_size)), int(self.manifest["vocab_size"])
        self.mode, self.div_mode, self.dyck_out, self.sort_sep = MODES[cfg["mode"]], DIVS[cfg["division_mode"]], DYCKS[cfg["dyck_output"]], SEPS[cfg["sort_separator"]]
        self.one_plus_norm, self.res_scale, self.emit_bias, self.c_spec, self.norm_weight, self.lm_head_weight = cfg["norm_kind"] == "one_plus_offset", float(cfg["residual_write_scale"]), float(cfg["emit_logit_bias"]), cfg["constraints"], norm_weight, lm_head_weight
        self.step_prompt, self.enable_latches, self.has_static_mw, self.static_mw = bool(cfg.get("step_prompt_tokens", False)), bool(cfg.get("enable_ifeval_prompt_latches", False)), self.c_spec["max_words"] is not None, int(self.c_spec["max_words"] or 0)
        self.asst_imstart_st, self.asst_locked_st, self.json_inv_st = int(self.manifest.get("turn_asst_after_imstart_state", 75)), int(self.manifest.get("turn_asst_locked_state", 94)), int(self.manifest.get("json_invalid_state", 1))
        self.tbl = {k: v.to(device=self.dev, dtype=torch.long) for k, v in load_file(str(bdir / "tables.safetensors"), device="cpu").items()}
        self.min_kw, self.cands10 = torch.tensor(self.c_spec["min_keyword_counts_before_stop"], device=self.dev, dtype=torch.long), torch.arange(10, device=self.dev, dtype=torch.long)
        self.static_fb, self.min_w, self.min_s, self.init_u = (1 if self.c_spec["ban_commas"] else 0) | (2 if self.c_spec["ban_forbidden_chars"] else 0), int(self.c_spec["min_words_before_stop"] or 0), int(self.c_spec["min_sentences_before_stop"] or 0), (0 if self.mode == 2 else 1)
        self.reset()
    def reset(self) -> None:
        z = lambda *s: torch.zeros(s, device=self.dev, dtype=torch.long)
        self.stack_ram, self.regs, self.emit_queue, self.acc = z(self.B, STACK_DEPTH, STACK_WIDTH), z(self.B, 9), z(self.B, MAX_EMIT), torch.cat([torch.ones((self.B, 1), device=self.dev, dtype=torch.long), z(self.B, NUM_LIMBS)], -1)
        self.regs[:, 3], self.bool_kw, self.emit_len, self.emit_pos, self.draining, self.last_emit = self.init_u, z(self.B), z(self.B), z(self.B), z(self.B), torch.full((self.B,), -1, device=self.dev, dtype=torch.long)
        self.layout_state, self.kw_state, self.struct_state, self.json_state, self.counters, self.kw_counters = z(self.B), z(self.B), z(self.B), z(self.B), z(self.B, int(self.manifest.get("num_layout_counters", 12))), z(self.B, max(1, int(self.manifest["num_keywords"])))
        self.turn_state, self.in_assistant = torch.full((self.B,), 0 if (self.step_prompt and self.enable_latches) else self.asst_locked_st, device=self.dev, dtype=torch.long), torch.full((self.B,), 0 if (self.step_prompt and self.enable_latches) else 1, device=self.dev, dtype=torch.long)
        self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags = z(self.B), z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_min_paragraphs, self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights = z(self.B), z(self.B), z(self.B), z(self.B), z(self.B), z(self.B), z(self.B)
    def _reset_lanes(self, m: torch.Tensor) -> None:
        z_acc, z_regs = torch.zeros_like(self.acc), torch.zeros_like(self.regs)
        z_acc[:, 0], z_regs[:, 3] = 1, self.init_u
        self.stack_ram, self.acc, self.regs = torch.where(m[:, None, None], torch.zeros_like(self.stack_ram), self.stack_ram), torch.where(m[:, None], z_acc, self.acc), torch.where(m[:, None], z_regs, self.regs)
    def _clear_gen(self, m: torch.Tensor) -> None:
        self._reset_lanes(m)
        self.bool_kw, self.layout_state, self.kw_state, self.struct_state, self.json_state = torch.where(m, 0, self.bool_kw), torch.where(m, 0, self.layout_state), torch.where(m, 0, self.kw_state), torch.where(m, 0, self.struct_state), torch.where(m, 0, self.json_state)
        self.counters, self.kw_counters, self.emit_queue = torch.where(m[:, None], 0, self.counters), torch.where(m[:, None], 0, self.kw_counters), torch.where(m[:, None], 0, self.emit_queue)
        self.emit_len, self.emit_pos, self.draining, self.last_emit = torch.where(m, 0, self.emit_len), torch.where(m, 0, self.emit_pos), torch.where(m, 0, self.draining), torch.where(m, -1, self.last_emit)
    def _enter_asst(self, m: torch.Tensor) -> None:
        self._clear_gen(m)
        if self.enable_latches:
            wq, prow = (self.latch_flags & 8) != 0, self.tbl["ifeval_emit_prefixes"][torch.where((self.latch_flags & 8) != 0, 0, 1)]
            hp = m & (wq | ((self.latch_flags & 32) != 0))
            plen = torch.where(hp, prow[:, 0].clamp(0, 4), 0)
            act_p = plen > 0
            self.emit_queue[:, :4] = torch.where(hp[:, None], prow[:, 1:5], self.emit_queue[:, :4])
            self.emit_len, self.emit_pos, self.draining, self.last_emit = torch.where(m, plen, self.emit_len), torch.where(m, act_p.long(), self.emit_pos), torch.where(m, act_p.long(), self.draining), torch.where(m, torch.where(act_p, prow[:, 1], -1), self.last_emit)
    def _apply_prompt_hits(self, in_p: torch.Tensor, hits: torch.Tensor) -> None:
        for bit, s_m, c_m in LATCH_SPECS:
            self.latch_flags = torch.where(in_p & ((hits & bit) != 0), (self.latch_flags & (~c_m)) | s_m, self.latch_flags)
        n, np, mx, mn = self.last_prompt_int, in_p & (self.last_prompt_int > 0), lambda c, f, v: torch.where(f, torch.maximum(c, v), c), lambda c, f, v: torch.where(f, torch.where(c > 0, torch.minimum(c, v), v), c)
        n1, exb = (n + 1).clamp(max=99999), np & ((hits & 65536) != 0)
        self.dyn_min_words, self.dyn_max_words = mx(mx(self.dyn_min_words, np & ((hits & 256) != 0), n), np & ((hits & 512) != 0), n1), mn(mn(self.dyn_max_words, np & ((hits & 1024) != 0), (n - 1).clamp(min=1)), np & ((hits & 2048) != 0), n.clamp(min=1))
        self.dyn_min_sentences, self.dyn_min_paragraphs = mx(mx(self.dyn_min_sentences, np & ((hits & 4096) != 0), n), np & ((hits & 8192) != 0), n1), mx(self.dyn_min_paragraphs, np & ((hits & 16384) != 0), n)
        self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights = mx(self.dyn_min_bullets, exb | (np & ((hits & 32768) != 0)), n), mn(self.dyn_max_bullets, exb, n), mx(self.dyn_min_highlights, np & ((hits & 131072) != 0), n)
    def _add_b1000(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        same, ge = a[:, 0] == b[:, 0], _cmp_ge(a[:, 1:], b[:, 1:])
        out_add, c_add = _carry1000(a[:, 1:] + b[:, 1:])
        out_sub = _borrow1000(self.tbl["alu_div_mod_3000"], torch.where(ge[:, None], a[:, 1:], b[:, 1:]), torch.where(ge[:, None], b[:, 1:], a[:, 1:]))
        return _norm_zero(torch.cat([torch.where(same, a[:, 0], torch.where(ge, a[:, 0], b[:, 0]))[:, None], torch.where(same[:, None], out_add, out_sub)], -1)), same & (c_add > 0)
    def _mul_b1000(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prod = torch.zeros((self.B, NUM_LIMBS * 2), device=self.dev, dtype=torch.long)
        for i in range(NUM_LIMBS):
            prod[:, i : i + NUM_LIMBS] += a[:, 1 + i : 2 + i] * b[:, 1:]
        conv, carry = _carry1000(prod)
        return _norm_zero(torch.cat([(a[:, 0] * b[:, 0])[:, None], conv[:, FRAC_LIMBS : FRAC_LIMBS + NUM_LIMBS]], -1)), (carry > 0) | (conv[:, FRAC_LIMBS + NUM_LIMBS :] != 0).any(-1)
    def _div_mod_b1000(self, a: torch.Tensor, b: torch.Tensor, op: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bz, dm = (b[:, 1:] == 0).all(-1), self.tbl["alu_div_mod_3000"]
        sb = torch.where(bz[:, None], torch.ones_like(b[:, 1:]), b[:, 1:])
        p_t = [torch.cat([pl, cp[..., None]], -1) for sc in (100, 10, 1) for pl, cp in (_carry1000(sb[:, None, :] * (self.cands10 * sc)[None, :, None]),)]
        div12, rem, rem10, q_list = torch.cat([torch.zeros((self.B, 2), device=self.dev, dtype=torch.long), a[:, 1:]], -1), torch.zeros((self.B, 11), device=self.dev, dtype=torch.long), a[:, 1:], []
        for idx in range(11, -1, -1):
            rem, qk = torch.cat([div12[:, idx : idx + 1], rem[:, :10]], -1), torch.zeros_like(a[:, 0])
            for sc, pt in zip((100, 10, 1), p_t):
                dg = (_cmp_ge(rem[:, None, :], pt).long().sum(-1) - 1).clamp(0, 9)
                qk, rem = qk + dg * sc, _borrow1000(dm, rem, pt.gather(1, dg[:, None, None].expand(-1, 1, 11)).squeeze(1))
            rem10 = rem[:, :NUM_LIMBS] if idx == 2 else rem10
            q_list.append(qk)
        q12, opp = torch.stack(q_list[::-1], -1), (a[:, 1:] != 0).any(-1) & (a[:, 0] != b[:, 0])
        adj = opp & (rem10 != 0).any(-1)
        (q10, _), (sub_b, _) = _carry1000(q12[:, 2:], adj.long()), self._add_b1000(torch.cat([torch.ones_like(b[:, :1]), sb], -1), torch.cat([-torch.ones_like(b[:, :1]), rem10], -1))
        rem10, use_dec, is_mod = torch.where(adj[:, None], sub_b[:, 1:], rem10), (op == 6) & (self.div_mode == 0), op == 8
        res_dec, res_mod, res_flr = _norm_zero(torch.cat([(a[:, 0] * b[:, 0])[:, None], q12[:, :NUM_LIMBS]], -1)), _norm_zero(torch.cat([b[:, :1], rem10], -1)), _norm_zero(torch.cat([torch.where(opp, -1, 1)[:, None], torch.zeros((self.B, FRAC_LIMBS), device=self.dev, dtype=torch.long), q10[:, : NUM_LIMBS - FRAC_LIMBS]], -1))
        ovf = bz | torch.where(use_dec, (q12[:, NUM_LIMBS:] != 0).any(-1), torch.where(is_mod, torch.zeros_like(bz), (q10[:, NUM_LIMBS - FRAC_LIMBS :] != 0).any(-1)))
        return torch.where(bz[:, None], torch.cat([torch.ones_like(b[:, :1]), torch.zeros_like(b[:, 1:])], -1), torch.where(use_dec[:, None], res_dec, torch.where(is_mod[:, None], res_mod, res_flr))), ovf
    def _push(self, m: torch.Tensor, sp_col: int, lo: int, hi: int, val: torch.Tensor, ovf_col: int = 6) -> None:
        sp = self.regs[:, sp_col]
        self.regs[:, ovf_col], ok = torch.where(m & (sp >= STACK_DEPTH), 1, self.regs[:, ovf_col]), m & (sp < STACK_DEPTH)
        self.stack_ram[:, :, lo:hi], self.regs[:, sp_col] = torch.where(ok[:, None, None] & F.one_hot(sp.clamp(0, STACK_DEPTH - 1), STACK_DEPTH).bool()[:, :, None], val[:, None, :], self.stack_ram[:, :, lo:hi]), torch.where(ok, sp + 1, sp)
    def _pop(self, m: torch.Tensor, sp_col: int, lo: int, hi: int, z_val: torch.Tensor) -> torch.Tensor:
        sp = self.regs[:, sp_col]
        self.regs[:, 6], ok = torch.where(m & (sp <= 0), 1, self.regs[:, 6]), m & (sp > 0)
        nsp = torch.where(ok, sp - 1, sp)
        top, self.regs[:, sp_col] = torch.einsum("bs,bsw->bw", F.one_hot(nsp.clamp(0, STACK_DEPTH - 1), STACK_DEPTH).to(torch.long), self.stack_ram[:, :, lo:hi]), nsp
        return torch.where(ok[:, None], top, z_val)
    def _reduce(self, m: torch.Tensor, min_prec: torch.Tensor | int) -> None:
        top_op = torch.where(self.regs[:, 1] > 0, torch.einsum("bs,bs->b", F.one_hot((self.regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1), STACK_DEPTH).to(torch.long), self.stack_ram[:, :, 11]), 0)
        prec = self.tbl["alu_op_prec"][top_op.clamp(0, 8)]
        do, z_op, z_v = m & (prec >= min_prec) & (prec > 0) & (self.regs[:, 0] >= 2), torch.zeros((self.B, 1), device=self.dev, dtype=torch.long), torch.cat([torch.ones((self.B, 1), device=self.dev, dtype=torch.long), torch.zeros((self.B, NUM_LIMBS), device=self.dev, dtype=torch.long)], -1)
        op, rhs, lhs = self._pop(do, 1, 11, 12, z_op).squeeze(-1), self._pop(do, 0, 0, 11, z_v), self._pop(do, 0, 0, 11, z_v)
        if self.mode == 1:
            self._push(do, 0, 0, 11, torch.cat([torch.where(op == 3, torch.maximum(lhs[:, 0], rhs[:, 0]), torch.minimum(lhs[:, 0], rhs[:, 0]))[:, None], lhs[:, 1:]], -1))
            return
        (r_add, o_add), (r_mul, o_mul) = self._add_b1000(lhs, _norm_zero(torch.cat([torch.where(op == 4, -rhs[:, 0], rhs[:, 0])[:, None], rhs[:, 1:]], -1))), self._mul_b1000(lhs, rhs)
        (r_div, o_div), is_as, is_m = (self._div_mod_b1000(lhs, rhs, op) if self.mode == 0 else (r_add, o_add)), (op == 3) | (op == 4), op == 5
        self.regs[:, 6] = torch.where(do & torch.where(is_as, o_add, torch.where(is_m, o_mul, (op >= 6) & o_div)), 1, self.regs[:, 6])
        self._push(do, 0, 0, 11, torch.where(is_as[:, None], r_add, torch.where(is_m[:, None], r_mul, r_div)))
    def _append_int_frac(self, m_int: torch.Tensor, m_frac: torch.Tensor, val: torch.Tensor, d: torch.Tensor) -> None:
        cols, c = _carry1000(self.acc[:, 1 + FRAC_LIMBS :] * self.tbl["alu_pow10"][d.clamp(0, 4)][:, None], val)
        self.acc, self.regs[:, 6] = torch.where(m_int[:, None], torch.cat([self.acc[:, : 1 + FRAC_LIMBS], cols], -1), self.acc), torch.where(m_int & (c > 0), 1, self.regs[:, 6])
        avail, dc = (6 - self.regs[:, 7]).clamp(0, 6), d.clamp(1, 4)
        do_f, used = m_frac & (avail > 0), torch.minimum(dc, avail)
        cf = self.acc[:, 2] * 1000 + self.acc[:, 1] + (val // self.tbl["alu_pow10"][(dc - used).clamp(0, 4)]) * self.tbl["alu_frac_scale"][(self.regs[:, 7] + used).clamp(0, 6)]
        self.acc, self.regs[:, 7] = torch.where(do_f[:, None], torch.cat([self.acc[:, :1], (cf % 1000)[:, None], ((cf // 1000) % 1000)[:, None], self.acc[:, 3:]], -1), self.acc), torch.where(do_f, self.regs[:, 7] + used, self.regs[:, 7])
    def _append_emit(self, m: torch.Tensor, rows: torch.Tensor, cur_len: torch.Tensor) -> torch.Tensor:
        n = torch.where(m, rows[:, 0].clamp(0, 4), 0)
        for k in range(4):
            self.emit_queue = torch.where((m & (k < n) & ((cur_len + k) < MAX_EMIT))[:, None] & F.one_hot((cur_len + k).clamp(0, MAX_EMIT - 1), MAX_EMIT).bool(), rows[:, 1 + k : 2 + k], self.emit_queue)
        return (cur_len + n).clamp(0, MAX_EMIT)
    def _queue_num(self, m: torch.Tensor, val: torch.Tensor, need_sp: torch.Tensor, cur_len: torch.Tensor) -> torch.Tensor:
        v, sym, msb = _norm_zero(val), self.tbl["emit_symbols"], torch.full((self.B,), FRAC_LIMBS, device=self.dev, dtype=torch.long)
        neg = m & (v[:, 0] < 0)
        cur_len = self._append_emit(neg, sym[torch.where(need_sp, 1, 0)], cur_len)
        for k in range(FRAC_LIMBS + 1, NUM_LIMBS):
            msb = torch.where(v[:, 1 + k] != 0, k, msb)
        hv = v[:, 1:].gather(1, msb[:, None]).squeeze(1).clamp(0, 999)
        cur_len = self._append_emit(m, torch.where((need_sp & (~neg))[:, None], self.tbl["emit_head_space"][hv], self.tbl["emit_head_nospace"][hv]), cur_len)
        for k in range(NUM_LIMBS - 1, FRAC_LIMBS - 1, -1):
            cur_len = self._append_emit(m & (k < msb), self.tbl["emit_full3"][v[:, 1 + k].clamp(0, 999)], cur_len)
        has_f, l0_nz, l1 = m & ((v[:, 1] != 0) | (v[:, 2] != 0)), m & (v[:, 1] != 0), v[:, 2].clamp(0, 999)
        cur_len = self._append_emit(has_f, sym[2].unsqueeze(0).expand(self.B, -1), cur_len)
        return self._append_emit(l0_nz, self.tbl["emit_frac_tail"][v[:, 1].clamp(0, 999)], self._append_emit(has_f, torch.where(l0_nz[:, None], self.tbl["emit_full3"][l1], self.tbl["emit_frac_tail"][l1]), cur_len))
    def _step_uop(self, m: torch.Tensor, kind: torch.Tensor, a0: torch.Tensor, a1: torch.Tensor) -> None:
        z_acc, z_op, sym = torch.cat([torch.ones_like(self.acc[:, :1]), torch.zeros_like(self.acc[:, 1:])], -1), torch.zeros((self.B, 1), device=self.dev, dtype=torch.long), self.tbl["emit_symbols"]
        if self.mode in (0, 1):
            mw = m & (kind == 17)
            self.bool_kw, m = torch.where(mw, self.tbl["bool_kw_trans"][self.bool_kw, a0.clamp(0, self.tbl["bool_kw_trans"].shape[1] - 1)], self.bool_kw), m & (~mw)
            if self.mode == 0:
                in_id = m & (self.bool_kw != 0)
                keep_id = in_id & ((kind == 3) | (kind == 4) | (kind == 7))
                self.bool_kw, m = torch.where(keep_id, 18, torch.where(in_id, 0, self.bool_kw)), m & (~keep_id)
                self._reset_lanes(mw | in_id)
            else:
                kw, st = self.bool_kw.clone(), self.regs[:, 2].clone()
                fl, st01 = m & (kw != 0), (st == 0) | (st == 1)
                self.bool_kw, tf, nt, ao = torch.where(fl, 0, self.bool_kw), fl & ((kw == 4) | (kw == 9)), fl & (kw == 17), fl & ((kw == 12) | (kw == 14))
                self._reset_lanes((tf & (~st01)) | (nt & (~st01)) | (ao & (st != 5)) | (fl & (~tf) & (~nt) & (~ao)))
                bsgn, ao_ok, bop_c = torch.where(kw == 4, 1, -1), ao & (st == 5), torch.where(kw == 12, torch.full_like(kw, 5), torch.full_like(kw, 3))
                self.acc = torch.where(tf[:, None], torch.cat([torch.where(st01, bsgn * self.regs[:, 3], bsgn)[:, None], z_acc[:, 1:3], torch.ones_like(z_acc[:, :1]), z_acc[:, 4:]], -1), self.acc)
                self.regs[:, 3], self.regs[:, 5], self.regs[:, 2] = torch.where(tf & st01, 1, torch.where(nt & st01, -self.regs[:, 3], torch.where(nt, -1, self.regs[:, 3]))), torch.where(nt, 1, self.regs[:, 5]), torch.where(tf, 5, torch.where(nt, 1, self.regs[:, 2]))
                self._push(ao_ok, 0, 0, 11, self.acc)
                for _ in (0, 1):
                    self._reduce(ao_ok, self.tbl["alu_op_prec"][bop_c])
                self._push(ao_ok, 1, 11, 12, bop_c[:, None])
                self.regs[:, 5], self.regs[:, 3], self.regs[:, 2] = torch.where(ao_ok, 1, self.regs[:, 5]), torch.where(ao_ok, 1, self.regs[:, 3]), torch.where(ao_ok, 1, self.regs[:, 2])
            fin = m & (self.mode == 0) & ((kind == 1) | ((kind >= 6) & (kind <= 12)) | (kind == 14)) & ((self.regs[:, 2] == 2) | (self.regs[:, 2] == 4))
            self.acc, self.regs[:, 3], self.regs[:, 2] = torch.where(fin[:, None], _norm_zero(torch.cat([self.regs[:, 3:4], self.acc[:, 1:]], -1)), self.acc), torch.where(fin, 1, self.regs[:, 3]), torch.where(fin, 5, self.regs[:, 2])
            top_op = torch.where(self.regs[:, 1] > 0, torch.einsum("bs,bs->b", F.one_hot((self.regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1), STACK_DEPTH).to(torch.long), self.stack_ram[:, :, 11]), 0)
            ctrl = ((((self.regs[:, 2].clamp(0, 6) * 2 + (self.regs[:, 3] < 0).long()) * 2 + (self.regs[:, 4] > 0).long()) * 2 + (self.regs[:, 5] != 0).long()) * 2) + ((self.regs[:, 8] == 1) & (top_op == 6)).long()
            act = self.tbl["alu_uop_fsm"][ctrl, (kind * 2 + (a0 == 1).long()).clamp(0, 37)]
            self._reset_lanes(m & (act[:, 0] != 0))
            self.acc, self.regs[:, 7] = torch.where((m & (act[:, 1] == 1))[:, None], z_acc, self.acc), torch.where(m & (act[:, 1] > 0), 0, self.regs[:, 7])
            self._append_int_frac(m & (act[:, 2] == 1), m & (act[:, 2] == 2), a0, a1)
            oa, opc = act[:, 3], (kind - 3).clamp(0, 8)
            mrp, bop, meq, cand, r_prec = m & (oa == 3), m & (oa == 4), m & (oa == 5), (m & (oa == 5)) & (self.regs[:, 6] == 0), torch.where(m & (oa == 4), self.tbl["alu_op_prec"][opc], 1)
            self._pop(m & (oa == 1), 1, 11, 12, z_op)
            self._push(mrp | bop | cand, 0, 0, 11, self.acc)
            for _ in (0, 1):
                self._reduce(mrp | bop | cand, r_prec)
            self._push(m & ((oa == 1) | (oa == 2) | (oa == 4)), 1, 11, 12, torch.where(oa == 1, 7, torch.where(oa == 2, torch.where(act[:, 4] != 0, 2, 1), opc))[:, None])
            lp_c, popped_v = self._pop(mrp, 1, 11, 12, z_op).squeeze(-1), self._pop(mrp | cand, 0, 0, 11, z_acc)
            self.acc, win = torch.where(mrp[:, None], _norm_zero(torch.cat([torch.where(lp_c == 2, -popped_v[:, 0], popped_v[:, 0])[:, None], popped_v[:, 1:]], -1)), self.acc), cand & (self.regs[:, 6] == 0) & (self.regs[:, 0] == 0) & (self.regs[:, 1] == 0)
            self.emit_queue = torch.where(win[:, None], torch.zeros_like(self.emit_queue), self.emit_queue)
            q_len = self._append_emit(win, sym[torch.where(popped_v[:, 0] > 0, torch.where(a0 == 0, 4, 3), torch.where(a0 == 0, 6, 5))], torch.zeros_like(self.emit_len)) if self.mode == 1 else self._queue_num(win, popped_v, a0 == 0, torch.zeros_like(self.emit_len))
            self.acc, self.emit_len, self.emit_pos, self.draining = torch.where(win[:, None], popped_v, self.acc), torch.where(win, q_len, self.emit_len), torch.where(win, 0, self.emit_pos), torch.where(win, (q_len > 0).long(), self.draining)
            self._reset_lanes(meq & (~win))
            mp, ns, ua, ha = m & ~(meq & (~win)), act[:, 5], act[:, 6], act[:, 8] & 3
            self.regs[:, 2], self.regs[:, 4], self.regs[:, 8] = torch.where(mp & (ns >= 0), ns, self.regs[:, 2]), torch.where(mp, self.regs[:, 4] + act[:, 7], self.regs[:, 4]), torch.where(mp, (act[:, 8] >> 2) & 1, self.regs[:, 8])
            self.regs[:, 3], self.regs[:, 5] = torch.where(mp & (ua == 1), 1, torch.where(mp & (ua == 2), -self.regs[:, 3], self.regs[:, 3])), torch.where(mp & (ha == 1), 1, torch.where(mp & (ha == 2), 0, self.regs[:, 5]))
        elif self.mode == 2:
            mlp, mrp, meq, sp = m & (kind == 13), m & (kind == 14), m & (kind == 12), self.regs[:, 0].clone()
            self.regs[:, 5] = torch.where(mlp | mrp, 1, self.regs[:, 5])
            self._push(mlp, 0, 0, 1, a0[:, None], ovf_col=3)
            sp = self.regs[:, 0]
            top = torch.einsum("bs,bs->b", F.one_hot((sp - 1).clamp(0, STACK_DEPTH - 1), STACK_DEPTH).to(torch.long), self.stack_ram[:, :, 0])
            ok_r, ok_e = mrp & (sp > 0) & (top == a0), meq & (self.regs[:, 5] == 1)
            self.regs[:, 3], self.regs[:, 0] = torch.where(mrp & (~ok_r), 1, self.regs[:, 3]), torch.where(ok_r, sp - 1, sp)
            self.emit_queue, q_len, sp_e = torch.where(ok_e[:, None], torch.zeros_like(self.emit_queue), self.emit_queue), torch.zeros_like(self.emit_len), self.regs[:, 0].clone()
            for idx in range(STACK_DEPTH - 1, -1, -1) if self.dyck_out == 0 else ():
                act, code, nsp = ok_e & (self.regs[:, 3] == 0) & (idx < sp_e), self.stack_ram[:, idx, 0], (idx == (sp_e - 1)) & (a0 == 0)
                q_len = self._append_emit(act, sym[torch.where(code == 1, torch.where(nsp, 8, 7), torch.where(code == 2, torch.where(nsp, 10, 9), torch.where(nsp, 12, 11)))], q_len)
            q_len = self._append_emit(ok_e, sym[torch.where((self.regs[:, 3] == 0) & (sp_e == 0), torch.where(a0 == 0, 14, 13), torch.where(a0 == 0, 16, 15))], q_len) if self.dyck_out != 0 else q_len
            self._reset_lanes(meq | (m & (kind != 1) & (kind != 12) & (kind != 13) & (kind != 14)))
            self.emit_len, self.emit_pos, self.draining = torch.where(ok_e, q_len, self.emit_len), torch.where(ok_e, 0, self.emit_pos), torch.where(ok_e, (q_len > 0).long(), self.draining)
        else:
            mc, ms, md, meq = m & ((kind == 1) | (kind == 14) | (kind == 15) | (kind == 12)) & (self.regs[:, 2] == 2), m & (kind == 7), m & (kind == 3), m & (kind == 12)
            self._push(mc, 0, 0, 11, _norm_zero(torch.cat([self.regs[:, 3:4], self.acc[:, 1:]], -1)))
            self.acc, self.regs[:, 3], self.regs[:, 2], self.regs[:, 5] = torch.where(mc[:, None], z_acc, self.acc), torch.where(mc, 1, self.regs[:, 3]), torch.where(mc, 0, self.regs[:, 2]), torch.where(mc, 1, self.regs[:, 5])
            self.regs[:, 3] = torch.where(ms & (self.regs[:, 2] == 0), -self.regs[:, 3], self.regs[:, 3])
            self._reset_lanes((m & (kind == 13) & ~((self.regs[:, 0] == 0) & (self.regs[:, 2] == 0))) | (ms & (self.regs[:, 2] != 0)))
            self.acc, self.regs[:, 2] = torch.where((md & (self.regs[:, 2] != 2))[:, None], z_acc, self.acc), torch.where(md, 2, self.regs[:, 2])
            self._append_int_frac(md, torch.zeros_like(md), a0, a1)
            ok_s, sp_s = meq & (self.regs[:, 0] > 0) & (self.regs[:, 6] == 0), self.regs[:, 0].clone()
            for stage in range(STACK_DEPTH):
                ia = torch.arange(stage & 1, STACK_DEPTH - 1, 2, device=self.dev)
                va, vb, vala, valb = self.stack_ram[:, ia, :11], self.stack_ram[:, ia + 1, :11], ia[None, :] < sp_s[:, None], (ia + 1)[None, :] < sp_s[:, None]
                sw = ok_s[:, None] & ((~vala & valb) | (vala & valb & torch.where(va[:, :, 0] != vb[:, :, 0], va[:, :, 0] > vb[:, :, 0], torch.where(va[:, :, 0] > 0, ~_cmp_ge(vb[:, :, 1:], va[:, :, 1:]), ~_cmp_ge(va[:, :, 1:], vb[:, :, 1:])))))
                self.stack_ram[:, ia, :11], self.stack_ram[:, ia + 1, :11] = torch.where(sw[:, :, None], vb, va), torch.where(sw[:, :, None], va, vb)
            self.emit_queue, q_len = torch.where(ok_s[:, None], torch.zeros_like(self.emit_queue), self.emit_queue), torch.zeros_like(self.emit_len)
            for idx in range(STACK_DEPTH):
                act, iv = ok_s & (idx < sp_s), self.stack_ram[:, idx, :11]
                q_len = self._append_emit(act, sym[17].unsqueeze(0).expand(self.B, -1), q_len) if (idx > 0 and self.sort_sep == 1) else q_len
                q_len = self._queue_num(act, iv, (a0 == 0) if idx == 0 else (torch.ones_like(act) if self.sort_sep == 0 else torch.zeros_like(act)), q_len)
            self._reset_lanes(meq | (m & (kind != 1) & (kind != 3) & (kind != 7) & (kind != 12) & (kind != 13) & (kind != 14) & (kind != 15)))
            self.emit_len, self.emit_pos, self.draining = torch.where(ok_s, q_len, self.emit_len), torch.where(ok_s, 0, self.emit_pos), torch.where(ok_s, (q_len > 0).long(), self.draining)
    def current_step_output(self) -> TensorVmStepOut:
        in_a, lf, q = self.in_assistant != 0, self.latch_flags, self.counters[:, 5]
        emit_act = in_a & (self.draining != 0)
        emit_tok, wq, ej, et, e2 = torch.where(emit_act, self.last_emit.clamp(0, self.V - 1), 0), (lf & 8) != 0, (lf & 32) != 0, (lf & 64) != 0, (lf & 128) != 0
        ecq, eps, min_w, min_s = wq | bool(self.c_spec["require_closed_quotes_on_stop"]), ((lf & 16) != 0) | bool(self.c_spec["require_postscript_before_stop"]), self.dyn_min_words.clamp(min=self.min_w), self.dyn_min_sentences.clamp(min=self.min_s)
        blk = (ecq & ((q & 1) != 0)) | (wq & (q <= 0)) | (eps & (self.counters[:, 6] <= 0)) | ((min_w > 0) & (self.counters[:, 0] < min_w)) | ((min_s > 0) & ((self.counters[:, 1] + self.tbl["layout_stop_sentence_bonus"][self.layout_state]) < min_s)) | ((self.dyn_min_paragraphs > 0) & (self.counters[:, 2] < self.dyn_min_paragraphs))
        blk = blk | ((self.dyn_min_bullets > 0) & (self.counters[:, 3] < self.dyn_min_bullets)) | ((self.dyn_min_highlights > 0) & (self.counters[:, 9] < self.dyn_min_highlights)) | (et & (self.counters[:, 10] < 1)) | (e2 & (self.counters[:, 11] != 1)) | (ej & (self.tbl["json_valid_stop"][self.json_state] == 0)) | ((self.kw_counters[:, : self.min_kw.numel()] < self.min_kw[None, :]).any(-1) if self.min_kw.numel() > 0 else torch.zeros_like(in_a))
        fb, tbits, lcls, icls = torch.full((self.B,), self.static_fb, device=self.dev, dtype=torch.long) | torch.where((lf & 1) != 0, 1, 0) | torch.where((lf & 2) != 0, 8, 0) | torch.where((lf & 4) != 0, 16, 0) | torch.where(blk, 4, 0), self.tbl["tok_constraint_bits"], self.tbl["lexer_table"][:, 22], self.tbl["tok_ifeval_cls"]
        cmask, ld_lane, has_mw, smw = (tbits[None, :] & fb[:, None]) == 0, self.tbl["layout_deltas"][self.layout_state], (self.dyn_max_words > 0) | self.has_static_mw, torch.full_like(self.dyn_max_words, self.static_mw)
        raw_mw = torch.where((self.dyn_max_words > 0) & self.has_static_mw, torch.minimum(self.dyn_max_words, smw), torch.where(self.dyn_max_words > 0, self.dyn_max_words, smw))
        cmask = cmask & (~has_mw[:, None] | ((self.counters[:, 0:1] + ld_lane[:, :, 0][:, lcls]) <= torch.maximum(raw_mw, min_w)[:, None])) & (~(self.dyn_max_bullets > 0)[:, None] | ((self.counters[:, 3:4] + ld_lane[:, :, 3][:, lcls]) <= torch.maximum(self.dyn_max_bullets, self.dyn_min_bullets)[:, None]))
        cmask = torch.where(in_a[:, None], cmask & (~(e2 & (self.counters[:, 11] >= 1))[:, None] | (self.tbl["struct_deltas"][self.struct_state, :, 2][:, icls[:, 0]] <= 0)) & (~((ej & (self.json_state != self.json_inv_st))[:, None] & ((tbits & 4) == 0)[None, :]) | (self.tbl["json_next_state"][self.json_state][:, icls[:, 1]] != self.json_inv_st)), torch.ones_like(cmask))
        res_delta, z_l = None, torch.zeros((self.B, self.V), device=self.dev, dtype=torch.float32)
        if self.norm_weight is not None and self.lm_head_weight is not None:
            s = (self.norm_weight.float() + 1.0) if self.one_plus_norm else self.norm_weight.float()
            w_t = self.lm_head_weight.index_select(0, emit_tok).float() * torch.where(s.abs() > 1e-6, 1.0 / s, torch.zeros_like(s))[None, :]
            res_delta = torch.where(emit_act[:, None], (w_t * (self.res_scale * torch.rsqrt((w_t * w_t).sum(-1, keepdim=True) + 1e-12))).to(self.lm_head_weight.dtype), torch.zeros((self.B, self.norm_weight.shape[0]), device=self.dev, dtype=self.lm_head_weight.dtype))
        emit_l = torch.where(emit_act[:, None] & F.one_hot(emit_tok, self.V).bool(), torch.full_like(z_l, self.emit_bias), z_l)
        return TensorVmStepOut(emit_act, emit_tok, self.layout_state.clone(), self.kw_state.clone(), self.counters.clone(), self.kw_counters.clone(), cmask, res_delta, emit_l)
    def begin_assistant_turn(self, lane_mask: torch.Tensor | None = None) -> TensorVmStepOut:
        m = torch.ones((self.B,), device=self.dev, dtype=torch.bool) if lane_mask is None else lane_mask.to(device=self.dev, dtype=torch.bool)
        self.turn_state, self.in_assistant = torch.where(m, self.asst_imstart_st, self.turn_state), torch.where(m, 1, self.in_assistant)
        self._enter_asst(m)
        return self.current_step_output()
    def step_batch(self, token_ids: torch.Tensor) -> TensorVmStepOut:
        tids = token_ids.to(device=self.dev, dtype=torch.long)
        row, ic = self.tbl["lexer_table"][tids], self.tbl["tok_ifeval_cls"][tids]
        prev_tf, tevt, nxt_ts = self.tbl["turn_state_flags"][self.turn_state], self.tbl["turn_events"][self.turn_state, ic[:, 2]], self.tbl["turn_next_state"][self.turn_state, ic[:, 2]]
        self.turn_state, now_tf = nxt_ts, self.tbl["turn_state_flags"][nxt_ts]
        now_a, in_p, self.in_assistant = (now_tf & 1) != 0, ((prev_tf & 2) != 0) & ((now_tf & 2) != 0) & (tevt == 0), ((now_tf & 1) != 0).long()
        if self.enable_latches:
            ia, hits, pd, fd, cd = self.tbl["prompt_int_act"][self.p_int_st, ic[:, 3]], self.tbl["prompt_latch_rule_hits"][self.p_latch_st, ic[:, 4]], row[:, 19] > 0, (row[:, 18] != 0) | (self.p_int_st == 0), (row[:, 18] == 0) & (self.p_int_st == 1)
            cv, nst = (self.p_dig_acc * self.tbl["alu_pow10"][row[:, 19].clamp(0, 4)] + row[:, 20]).clamp(0, 99999), torch.where(pd, torch.where(fd | cd, 1, 2), ia[:, 0])
            self.last_prompt_int = torch.where(in_p & torch.where(pd, fd | cd, ia[:, 3] >= 0), torch.where(pd, torch.where(fd, row[:, 20], cv), (self.p_dig_acc * ia[:, 3] + ia[:, 4]).clamp(0, 99999)), self.last_prompt_int)
            self.p_dig_acc, self.p_int_st, self.p_latch_st = torch.where(in_p, torch.where(pd, torch.where(fd, row[:, 20], torch.where(cd, cv, 0)), (self.p_dig_acc * ia[:, 1] + ia[:, 2]).clamp(0, 99999)), self.p_dig_acc), torch.where(in_p, nst, self.p_int_st), torch.where(in_p, self.tbl["prompt_latch_next_state"][self.p_latch_st, ic[:, 4]], self.p_latch_st)
            self._apply_prompt_hits(in_p, hits)
        ek, eth, ab = (tevt == 1) | (tevt == 2), tevt == 3, now_a & ~((tevt == 1) | (tevt == 2) | (tevt == 3))
        self._enter_asst(ek)
        self._clear_gen(eth)
        self.counters[:, :9], self.layout_state = torch.where(ab[:, None], self.counters[:, :9] + self.tbl["layout_deltas"][self.layout_state, row[:, 22]], self.counters[:, :9]), torch.where(ab, self.tbl["layout_next_state"][self.layout_state, row[:, 22]], self.layout_state)
        self.counters[:, 9:], self.struct_state, self.json_state = torch.where(ab[:, None], self.counters[:, 9:] + self.tbl["struct_deltas"][self.struct_state, ic[:, 0]], self.counters[:, 9:]), torch.where(ab, self.tbl["struct_next_state"][self.struct_state, ic[:, 0]], self.struct_state), torch.where(ab, self.tbl["json_next_state"][self.json_state, ic[:, 1]], self.json_state)
        self.kw_counters, self.kw_state = torch.where(ab[:, None], self.kw_counters + self.tbl["kw_deltas"][self.kw_state, row[:, 23]], self.kw_counters), torch.where(ab, self.tbl["kw_next_state"][self.kw_state, row[:, 23]], self.kw_state)
        in_dr, echo = ab & (self.draining != 0), ab & (self.draining != 0) & (tids == self.last_emit)
        echo_more, echo_tok = echo & (self.emit_pos < self.emit_len), self.emit_queue.gather(1, self.emit_pos.clamp(0, MAX_EMIT - 1)[:, None]).squeeze(1)
        self.emit_pos, self.last_emit, self.draining = torch.where(echo_more, self.emit_pos + 1, self.emit_pos), torch.where(echo_more, echo_tok, torch.where(echo, -1, self.last_emit)), torch.where(echo & (~echo_more), 0, self.draining)
        self.regs[:, 2], mis = torch.where(echo & (~echo_more) & (self.regs[:, 2] == 6), 5, self.regs[:, 2]), in_dr & (~echo)
        self.draining, self.emit_pos, self.emit_len, self.last_emit = torch.where(mis, 0, self.draining), torch.where(mis, 0, self.emit_pos), torch.where(mis, 0, self.emit_len), torch.where(mis, -1, self.last_emit)
        if not self.enable_latches:
            self._reset_lanes(mis)
            run_alu = ab & (~echo)
            for s in range(6):
                kind, a0, a1 = row[:, s], row[:, 6 + s], row[:, 12 + s]
                m, mid_c = run_alu & (kind != 0), run_alu & (kind != 0) & (self.draining != 0)
                self.draining, self.emit_pos, self.emit_len = torch.where(mid_c, 0, self.draining), torch.where(mid_c, 0, self.emit_pos), torch.where(mid_c, 0, self.emit_len)
                self._reset_lanes(mid_c)
                self._step_uop(m, kind, a0, a1)
            st_dr, first_tok = run_alu & (self.draining != 0) & (self.emit_pos < self.emit_len), self.emit_queue.gather(1, self.emit_pos.clamp(0, MAX_EMIT - 1)[:, None]).squeeze(1)
            self.emit_pos, self.draining, self.last_emit = torch.where(st_dr, self.emit_pos + 1, self.emit_pos), torch.where(run_alu, st_dr.long(), self.draining), torch.where(run_alu, torch.where(st_dr, first_tok, -1), self.last_emit)
        return self.current_step_output()
