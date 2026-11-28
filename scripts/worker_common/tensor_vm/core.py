"""Pure functional SSA state-transition kernels & process-cached `torch.compile` builder (`worker_common.tensor_vm.core`)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable


def ensure_triton_cuda_env() -> None:
    if "TRITON_LIBCUDA_PATH" not in os.environ and Path("/run/opengl-driver/lib/libcuda.so.1").is_file():
        os.environ["TRITON_LIBCUDA_PATH"] = "/run/opengl-driver/lib"
    cache_root = Path.home() / ".cache"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "portia_torchinductor"))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "portia_triton"))
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")


ensure_triton_cuda_env()

import torch  # noqa: E402

from .alu import (
    FRAC_LIMBS,
    MAX_EMIT,
    NUM_LIMBS,
    RAT_MAX_DEN,
    RAT_MAX_NUM,
    STACK_DEPTH,
    _arith_pre_guards_ssa,
    _b1000_to_rat_ssa,
    _carry1000,
    _cmp_ge,
    _fast_add_b1000,
    _fast_div_mod_b1000,
    _fast_mul_b1000,
    _norm_zero,
    _rat_to_b1000_ssa,
    _reduce_rat_ssa,
)

LATCH_SPECS = ((1, 1, 0), (2, 2, 4), (4, 4, 2), (8, 8, 32), (16, 16, 0), (32, 32, 8), (64, 64, 0), (128, 128, 0))
_COMPILED_PRE_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}
_COMPILED_UOP_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}
_COMPILED_POST_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}


def _set_cols(regs: torch.Tensor, updates: dict[int, torch.Tensor]) -> torch.Tensor:
    return torch.stack([updates[i] if i in updates else regs[:, i] for i in range(14)], -1)


def _reset_lanes_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, acc: torch.Tensor, regs: torch.Tensor, z_acc: torch.Tensor, z_regs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.where(m[:, None, None], 0, stack_ram),
        torch.where(m[:, None], z_acc, acc),
        torch.where(m[:, None], z_regs, regs),
    )


def _clear_gen_ssa(
    m: torch.Tensor,
    stack_ram: torch.Tensor,
    acc: torch.Tensor,
    regs: torch.Tensor,
    bool_kw: torch.Tensor,
    layout_state: torch.Tensor,
    kw_state: torch.Tensor,
    struct_state: torch.Tensor,
    json_state: torch.Tensor,
    counters: torch.Tensor,
    kw_counters: torch.Tensor,
    emit_queue: torch.Tensor,
    emit_len: torch.Tensor,
    emit_pos: torch.Tensor,
    draining: torch.Tensor,
    last_emit: torch.Tensor,
    z_acc: torch.Tensor,
    z_regs: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    stack_ram, acc, regs = _reset_lanes_ssa(m, stack_ram, acc, regs, z_acc, z_regs)
    return (
        stack_ram,
        acc,
        regs,
        torch.where(m, 0, bool_kw),
        torch.where(m, 0, layout_state),
        torch.where(m, 0, kw_state),
        torch.where(m, 0, struct_state),
        torch.where(m, 0, json_state),
        torch.where(m[:, None], 0, counters),
        torch.where(m[:, None], 0, kw_counters),
        torch.where(m[:, None], 0, emit_queue),
        torch.where(m, 0, emit_len),
        torch.where(m, 0, emit_pos),
        torch.where(m, 0, draining),
        torch.where(m, -1, last_emit),
    )


def _push_ssa(
    m: torch.Tensor,
    stack_ram: torch.Tensor,
    regs: torch.Tensor,
    sp_col: int,
    lo: int,
    hi: int,
    val: torch.Tensor,
    idx16: torch.Tensor,
    ovf_col: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    sp = regs[:, sp_col]
    ok = m & (sp < STACK_DEPTH)
    ovf = torch.where(m & (sp >= STACK_DEPTH), 1, regs[:, ovf_col])
    nsp = torch.where(ok, sp + 1, sp)
    sel = ok[:, None, None] & (idx16[None, :, None] == sp.clamp(0, STACK_DEPTH - 1)[:, None, None])
    mid = torch.where(sel, val[:, None, :], stack_ram[:, :, lo:hi])
    stack_ram = torch.cat([stack_ram[:, :, :lo], mid, stack_ram[:, :, hi:]], -1)
    return stack_ram, _set_cols(regs, {sp_col: nsp, ovf_col: ovf})


def _pop_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor, sp_col: int, lo: int, hi: int, z_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sp = regs[:, sp_col]
    ok = m & (sp > 0)
    ovf = torch.where(m & (sp <= 0), 1, regs[:, 6])
    nsp = torch.where(ok, sp - 1, sp)
    idx = nsp.clamp(0, STACK_DEPTH - 1)[:, None, None].expand(-1, 1, hi - lo)
    top = stack_ram[:, :, lo:hi].gather(1, idx).squeeze(1)
    return torch.where(ok[:, None], top, z_val), _set_cols(regs, {sp_col: nsp, 6: ovf})


def _push_val_rat_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor, val: torch.Tensor, rat: torch.Tensor, idx16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sp = regs[:, 0]
    ok = m & (sp < STACK_DEPTH)
    ovf = torch.where(m & (sp >= STACK_DEPTH), 1, regs[:, 6])
    sel = ok[:, None, None] & (idx16[None, :, None] == sp.clamp(0, STACK_DEPTH - 1)[:, None, None])
    v_mid = torch.where(sel, val[:, None, :], stack_ram[:, :, :11])
    r_mid = torch.where(sel, rat[:, None, :], stack_ram[:, :, 12:14])
    return torch.cat([v_mid, stack_ram[:, :, 11:12], r_mid], -1), _set_cols(regs, {0: torch.where(ok, sp + 1, sp), 6: ovf})


def _pop_val_rat_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor, z_acc: torch.Tensor, z_rat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sp = regs[:, 0]
    ok = m & (sp > 0)
    ovf = torch.where(m & (sp <= 0), 1, regs[:, 6])
    nsp = torch.where(ok, sp - 1, sp)
    c_nsp = nsp.clamp(0, STACK_DEPTH - 1)[:, None, None]
    top_v = stack_ram[:, :, :11].gather(1, c_nsp.expand(-1, 1, 11)).squeeze(1)
    top_r = stack_ram[:, :, 12:14].gather(1, c_nsp.expand(-1, 1, 2)).squeeze(1)
    return torch.where(ok[:, None], top_v, z_acc), torch.where(ok[:, None], top_r, z_rat), _set_cols(regs, {0: nsp, 6: ovf})


def _append_emit_ssa(
    m: torch.Tensor, emit_queue: torch.Tensor, rows: torch.Tensor, cur_len: torch.Tensor, idx128: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n = torch.where(m, rows[:, 0].clamp(0, 4), 0)
    off = idx128[None, :] - cur_len[:, None]
    sel = m[:, None] & (off >= 0) & (off < n[:, None])
    picked = rows[:, 1:5].gather(1, off.clamp(0, 3))
    return torch.where(sel, picked, emit_queue), (cur_len + n).clamp(0, MAX_EMIT)


def _queue_num_ssa(
    m: torch.Tensor,
    emit_queue: torch.Tensor,
    val: torch.Tensor,
    need_sp: torch.Tensor,
    cur_len: torch.Tensor,
    idx128: torch.Tensor,
    sym: torch.Tensor,
    emit_head_space: torch.Tensor,
    emit_head_nospace: torch.Tensor,
    emit_full3: torch.Tensor,
    emit_frac_tail: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    v = _norm_zero(val)
    b_sz = v.shape[0]
    msb = torch.full((b_sz,), FRAC_LIMBS, device=v.device, dtype=torch.long)
    neg = m & (v[:, 0] < 0)
    emit_queue, cur_len = _append_emit_ssa(neg, emit_queue, sym[torch.where(need_sp, 1, 0)], cur_len, idx128)
    for k in range(FRAC_LIMBS + 1, NUM_LIMBS):
        msb = torch.where(v[:, 1 + k] != 0, k, msb)
    hv = v[:, 1:].gather(1, msb[:, None]).squeeze(1).clamp(0, 999)
    h_rows = torch.where((need_sp & (~neg))[:, None], emit_head_space[hv], emit_head_nospace[hv])
    emit_queue, cur_len = _append_emit_ssa(m, emit_queue, h_rows, cur_len, idx128)
    for k in range(NUM_LIMBS - 1, FRAC_LIMBS - 1, -1):
        emit_queue, cur_len = _append_emit_ssa(m & (k < msb), emit_queue, emit_full3[v[:, 1 + k].clamp(0, 999)], cur_len, idx128)
    has_f, l0_nz, l1 = m & ((v[:, 1] != 0) | (v[:, 2] != 0)), m & (v[:, 1] != 0), v[:, 2].clamp(0, 999)
    emit_queue, cur_len = _append_emit_ssa(has_f, emit_queue, sym[2].unsqueeze(0).expand(b_sz, -1), cur_len, idx128)
    f1_rows = torch.where(l0_nz[:, None], emit_full3[l1], emit_frac_tail[l1])
    emit_queue, cur_len = _append_emit_ssa(has_f, emit_queue, f1_rows, cur_len, idx128)
    return _append_emit_ssa(l0_nz, emit_queue, emit_frac_tail[v[:, 1].clamp(0, 999)], cur_len, idx128)


def _append_int_frac_ssa(
    m_int: torch.Tensor,
    m_frac: torch.Tensor,
    val: torch.Tensor,
    d: torch.Tensor,
    acc: torch.Tensor,
    regs: torch.Tensor,
    alu_pow10: torch.Tensor,
    alu_frac_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cols, c = _carry1000(acc[:, 1 + FRAC_LIMBS :] * alu_pow10[d.clamp(0, 4)][:, None], val)
    acc = torch.where(m_int[:, None], torch.cat([acc[:, : 1 + FRAC_LIMBS], cols], -1), acc)
    r6 = torch.where(m_int & (c > 0), 1, regs[:, 6])
    avail, dc = (6 - regs[:, 7]).clamp(0, 6), d.clamp(1, 4)
    do_f, used = m_frac & (avail > 0), torch.minimum(dc, avail)
    cf = acc[:, 2] * 1000 + acc[:, 1] + (val // alu_pow10[(dc - used).clamp(0, 4)]) * alu_frac_scale[(regs[:, 7] + used).clamp(0, 6)]
    f_acc = torch.cat([acc[:, :1], (cf % 1000)[:, None], ((cf // 1000) % 1000)[:, None], acc[:, 3:]], -1)
    acc = torch.where(do_f[:, None], f_acc, acc)
    r7 = torch.where(do_f, regs[:, 7] + used, regs[:, 7])
    return acc, _set_cols(regs, {6: r6, 7: r7})


def make_pre_fn(vocab_size: int, enable_latches: bool) -> Callable[..., tuple[torch.Tensor, ...]]:
    def _pre_fn(
        tids: torch.Tensor,
        act_m: torch.Tensor,
        stack_ram: torch.Tensor,
        regs: torch.Tensor,
        acc: torch.Tensor,
        bool_kw: torch.Tensor,
        emit_queue: torch.Tensor,
        emit_len: torch.Tensor,
        emit_pos: torch.Tensor,
        draining: torch.Tensor,
        last_emit: torch.Tensor,
        layout_state: torch.Tensor,
        kw_state: torch.Tensor,
        struct_state: torch.Tensor,
        json_state: torch.Tensor,
        counters: torch.Tensor,
        kw_counters: torch.Tensor,
        turn_state: torch.Tensor,
        in_assistant: torch.Tensor,
        p_latch_st: torch.Tensor,
        p_int_st: torch.Tensor,
        p_dig_acc: torch.Tensor,
        last_prompt_int: torch.Tensor,
        latch_flags: torch.Tensor,
        dyn_min_w: torch.Tensor,
        dyn_max_w: torch.Tensor,
        dyn_min_s: torch.Tensor,
        dyn_min_p: torch.Tensor,
        dyn_min_b: torch.Tensor,
        dyn_max_b: torch.Tensor,
        dyn_min_h: torch.Tensor,
        z_acc: torch.Tensor,
        z_regs: torch.Tensor,
        lexer_table: torch.Tensor,
        tok_ifeval_cls: torch.Tensor,
        turn_state_flags: torch.Tensor,
        turn_events: torch.Tensor,
        turn_next_state: torch.Tensor,
        layout_deltas: torch.Tensor,
        layout_next_state: torch.Tensor,
        struct_deltas: torch.Tensor,
        struct_next_state: torch.Tensor,
        json_next_state: torch.Tensor,
        kw_deltas: torch.Tensor,
        kw_next_state: torch.Tensor,
        alu_pow10: torch.Tensor,
        prompt_int_act: torch.Tensor,
        prompt_latch_rule_hits: torch.Tensor,
        prompt_latch_next_state: torch.Tensor,
        ifeval_emit_prefixes: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        in_v = act_m & (tids >= 0) & (tids < vocab_size)
        oob_dr = act_m & (~in_v) & (draining != 0)
        safe_tids = torch.where(in_v, tids, 0)
        row, ic = lexer_table[safe_tids], tok_ifeval_cls[safe_tids]
        prev_tf, tevt, nxt_ts = turn_state_flags[turn_state], turn_events[turn_state, ic[:, 2]], turn_next_state[turn_state, ic[:, 2]]
        turn_state = torch.where(in_v, nxt_ts, turn_state)
        now_tf = turn_state_flags[turn_state]
        raw_now_a = (now_tf & 1) != 0
        in_assistant = torch.where(in_v, raw_now_a.long(), in_assistant)
        now_a = in_v & raw_now_a
        in_p = in_v & ((prev_tf & 2) != 0) & ((now_tf & 2) != 0) & (tevt == 0)
        if enable_latches:
            ia, hits = prompt_int_act[p_int_st, ic[:, 3]], prompt_latch_rule_hits[p_latch_st, ic[:, 4]]
            pd, fd, cd = row[:, 19] > 0, (row[:, 18] != 0) | (p_int_st == 0), (row[:, 18] == 0) & (p_int_st == 1)
            cv = (p_dig_acc * alu_pow10[row[:, 19].clamp(0, 4)] + row[:, 20]).clamp(0, 99999)
            nst = torch.where(pd, torch.where(fd | cd, 1, 2), ia[:, 0])
            last_prompt_int = torch.where(
                in_p & torch.where(pd, fd | cd, ia[:, 3] >= 0),
                torch.where(pd, torch.where(fd, row[:, 20], cv), (p_dig_acc * ia[:, 3] + ia[:, 4]).clamp(0, 99999)),
                last_prompt_int,
            )
            p_dig_acc = torch.where(
                in_p,
                torch.where(pd, torch.where(fd, row[:, 20], torch.where(cd, cv, 0)), (p_dig_acc * ia[:, 1] + ia[:, 2]).clamp(0, 99999)),
                p_dig_acc,
            )
            p_int_st = torch.where(in_p, nst, p_int_st)
            p_latch_st = torch.where(in_p, prompt_latch_next_state[p_latch_st, ic[:, 4]], p_latch_st)
            for bit, s_m, c_m in LATCH_SPECS:
                latch_flags = torch.where(in_p & ((hits & bit) != 0), (latch_flags & (~c_m)) | s_m, latch_flags)
            n, np = last_prompt_int, in_p & (last_prompt_int > 0)
            mx = lambda c, f, v: torch.where(f, torch.maximum(c, v), c)
            mn = lambda c, f, v: torch.where(f, torch.where(c > 0, torch.minimum(c, v), v), c)
            n1, exb = (n + 1).clamp(max=99999), np & ((hits & 65536) != 0)
            dyn_min_w = mx(mx(dyn_min_w, np & ((hits & 256) != 0), n), np & ((hits & 512) != 0), n1)
            dyn_max_w = mn(mn(dyn_max_w, np & ((hits & 1024) != 0), (n - 1).clamp(min=1)), np & ((hits & 2048) != 0), n.clamp(min=1))
            dyn_min_s = mx(mx(dyn_min_s, np & ((hits & 4096) != 0), n), np & ((hits & 8192) != 0), n1)
            dyn_min_p = mx(dyn_min_p, np & ((hits & 16384) != 0), n)
            dyn_min_b = mx(dyn_min_b, exb | (np & ((hits & 32768) != 0)), n)
            dyn_max_b = mn(dyn_max_b, exb, n)
            dyn_min_h = mx(dyn_min_h, np & ((hits & 131072) != 0), n)
        ek, eth = in_v & ((tevt == 1) | (tevt == 2)), in_v & (tevt == 3)
        ab = now_a & ~((tevt == 1) | (tevt == 2) | (tevt == 3))
        (
            stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, json_state,
            counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit,
        ) = _clear_gen_ssa(
            ek, stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, json_state,
            counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
        )
        if enable_latches:
            wq = (latch_flags & 8) != 0
            prow = ifeval_emit_prefixes[torch.where(wq, 0, 1)]
            hp = ek & (wq | ((latch_flags & 32) != 0))
            plen = torch.where(hp, prow[:, 0].clamp(0, 4), 0)
            act_p = plen > 0
            emit_queue = torch.cat([torch.where(hp[:, None], prow[:, 1:5], emit_queue[:, :4]), emit_queue[:, 4:]], -1)
            emit_len = torch.where(ek, plen, emit_len)
            emit_pos = torch.where(ek, act_p.long(), emit_pos)
            draining = torch.where(ek, act_p.long(), draining)
            last_emit = torch.where(ek, torch.where(act_p, prow[:, 1], -1), last_emit)
        (
            stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, json_state,
            counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit,
        ) = _clear_gen_ssa(
            eth, stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, json_state,
            counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
        )
        c_lo = torch.where(ab[:, None], counters[:, :9] + layout_deltas[layout_state, row[:, 22]], counters[:, :9])
        c_hi = torch.where(ab[:, None], counters[:, 9:] + struct_deltas[struct_state, ic[:, 0]], counters[:, 9:])
        counters = torch.cat([c_lo, c_hi], -1)
        layout_state = torch.where(ab, layout_next_state[layout_state, row[:, 22]], layout_state)
        struct_state = torch.where(ab, struct_next_state[struct_state, ic[:, 0]], struct_state)
        json_state = torch.where(ab, json_next_state[json_state, ic[:, 1]], json_state)
        kw_counters = torch.where(ab[:, None], kw_counters + kw_deltas[kw_state, row[:, 23]], kw_counters)
        kw_state = torch.where(ab, kw_next_state[kw_state, row[:, 23]], kw_state)
        in_dr = ab & (draining != 0)
        echo = in_dr & (safe_tids == last_emit)
        echo_more = echo & (emit_pos < emit_len)
        echo_tok = emit_queue.gather(1, emit_pos.clamp(0, MAX_EMIT - 1)[:, None]).squeeze(1)
        emit_pos = torch.where(echo_more, emit_pos + 1, emit_pos)
        last_emit = torch.where(echo_more, echo_tok, torch.where(echo, -1, last_emit))
        draining = torch.where(echo & (~echo_more), 0, draining)
        regs = _set_cols(regs, {2: torch.where(echo & (~echo_more) & (regs[:, 2] == 6), 5, regs[:, 2])})
        mis = in_dr & (~echo)
        draining = torch.where(mis, 0, draining)
        emit_pos = torch.where(mis, 0, emit_pos)
        emit_len = torch.where(mis, 0, emit_len)
        last_emit = torch.where(mis, -1, last_emit)
        if not enable_latches:
            stack_ram, acc, regs = _reset_lanes_ssa(mis, stack_ram, acc, regs, z_acc, z_regs)
        else:
            draining = torch.where(oob_dr, 0, draining)
            emit_pos = torch.where(oob_dr, 0, emit_pos)
            emit_len = torch.where(oob_dr, 0, emit_len)
            last_emit = torch.where(oob_dr, -1, last_emit)
            stack_ram, acc, regs = _reset_lanes_ssa(oob_dr, stack_ram, acc, regs, z_acc, z_regs)
        run_alu = ab & (~echo)
        return (
            row, run_alu, oob_dr, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, json_state, counters, kw_counters, turn_state, in_assistant,
            p_latch_st, p_int_st, p_dig_acc, last_prompt_int, latch_flags,
            dyn_min_w, dyn_max_w, dyn_min_s, dyn_min_p, dyn_min_b, dyn_max_b, dyn_min_h,
        )

    return _pre_fn


def make_uop_fn(mode: int, div_mode: int, dyck_out: int, sort_sep: int) -> Callable[..., tuple[torch.Tensor, ...]]:
    def _reduce_ssa(
        m: torch.Tensor,
        min_prec: torch.Tensor | int,
        stack_ram: torch.Tensor,
        regs: torch.Tensor,
        z_op: torch.Tensor,
        z_acc: torch.Tensor,
        z_rat: torch.Tensor,
        idx16: torch.Tensor,
        p6: torch.Tensor,
        cands32: torch.Tensor,
        alu_op_prec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_op = torch.where(
            regs[:, 1] > 0,
            stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1),
            0,
        )
        prec = alu_op_prec[top_op.clamp(0, 8)]
        do = m & (prec >= min_prec) & (prec > 0) & (regs[:, 0] >= 2)
        op_t, regs = _pop_ssa(do, stack_ram, regs, 1, 11, 12, z_op)
        op = op_t.squeeze(-1)
        if mode == 1:
            rhs, regs = _pop_ssa(do, stack_ram, regs, 0, 0, 11, z_acc)
            lhs, regs = _pop_ssa(do, stack_ram, regs, 0, 0, 11, z_acc)
            b_v = torch.where(op == 3, torch.maximum(lhs[:, 0], rhs[:, 0]), torch.minimum(lhs[:, 0], rhs[:, 0]))
            return _push_ssa(do, stack_ram, regs, 0, 0, 11, torch.cat([b_v[:, None], lhs[:, 1:]], -1), idx16)
        rhs, r_rat, regs = _pop_val_rat_ssa(do, stack_ram, regs, z_acc, z_rat)
        lhs, l_rat, regs = _pop_val_rat_ssa(do, stack_ram, regs, z_acc, z_rat)
        rhs_s = _norm_zero(torch.cat([torch.where(op == 4, -rhs[:, 0], rhs[:, 0])[:, None], rhs[:, 1:]], -1))
        (r_add, o_add), (r_mul, o_mul) = _fast_add_b1000(lhs, rhs_s, p6), _fast_mul_b1000(lhs, rhs, p6)
        r_div, o_div = _fast_div_mod_b1000(lhs, rhs, op, div_mode, p6, cands32) if mode == 0 else (r_add, o_add)
        is_as, is_m = (op == 3) | (op == 4), op == 5
        ovf_any = torch.where(is_as, o_add, torch.where(is_m, o_mul, (op >= 6) & o_div))
        regs = _set_cols(regs, {6: torch.where(do & ovf_any, 1, regs[:, 6])})
        res_v = torch.where(is_as[:, None], r_add, torch.where(is_m[:, None], r_mul, r_div))
        l_rn, l_rd, r_rn, r_rd = l_rat[:, 0], l_rat[:, 1], r_rat[:, 0], r_rat[:, 1]
        rat_ok = (l_rd > 0) & (r_rd > 0) & (l_rn.abs() <= RAT_MAX_NUM) & (r_rn.abs() <= RAT_MAX_NUM) & (l_rd <= RAT_MAX_DEN) & (r_rd <= RAT_MAX_DEN)
        use_rat = (op == 3) | (op == 4) | (op == 5) | ((op == 6) & (div_mode == 0))
        sl_rn, sl_rd = torch.where(rat_ok, l_rn, 0), torch.where(rat_ok, l_rd, 1)
        sr_rn, sr_rd = torch.where(rat_ok, r_rn, 0), torch.where(rat_ok, r_rd, 1)
        rsgn = torch.where(sr_rn < 0, -torch.ones_like(sr_rn), torch.ones_like(sr_rn))
        raw_n = torch.where(
            op == 3, sl_rn * sr_rd + sr_rn * sl_rd,
            torch.where(op == 4, sl_rn * sr_rd - sr_rn * sl_rd, torch.where(op == 5, sl_rn * sr_rn, sl_rn * sr_rd * rsgn)),
        )
        raw_d = torch.where(op == 6, sl_rd * sr_rn.abs().clamp(min=1), sl_rd * sr_rd)
        rn_op, rd_op = _reduce_rat_ssa(raw_n, raw_d, (~ovf_any) & use_rat & rat_ok & ((op != 6) | (sr_rn != 0)))
        res_v = torch.where((rd_op > 0)[:, None], _rat_to_b1000_ssa(rn_op, rd_op, p6), res_v)
        fb_rn, fb_rd = _b1000_to_rat_ssa(res_v, p6)
        use_fb = (~ovf_any) & (~(use_rat & rat_ok))
        out_rn = torch.where(ovf_any, 0, torch.where(use_rat & rat_ok, rn_op, torch.where(use_fb, fb_rn, 0)))
        out_rd = torch.where(ovf_any, 0, torch.where(use_rat & rat_ok, rd_op, torch.where(use_fb, fb_rd, 0)))
        return _push_val_rat_ssa(do, stack_ram, regs, res_v, torch.stack([out_rn, out_rd], -1), idx16)

    def _uop_fn(
        run_alu: torch.Tensor,
        kind: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        stack_ram: torch.Tensor,
        regs: torch.Tensor,
        acc: torch.Tensor,
        bool_kw: torch.Tensor,
        emit_queue: torch.Tensor,
        emit_len: torch.Tensor,
        emit_pos: torch.Tensor,
        draining: torch.Tensor,
        z_acc: torch.Tensor,
        z_regs: torch.Tensor,
        z_op: torch.Tensor,
        idx16: torch.Tensor,
        idx128: torch.Tensor,
        p6: torch.Tensor,
        cands32: torch.Tensor,
        alu_pow10: torch.Tensor,
        alu_frac_scale: torch.Tensor,
        alu_op_prec: torch.Tensor,
        alu_uop_fsm: torch.Tensor,
        bool_kw_trans: torch.Tensor,
        sym: torch.Tensor,
        emit_head_space: torch.Tensor,
        emit_head_nospace: torch.Tensor,
        emit_full3: torch.Tensor,
        emit_frac_tail: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        b_sz = stack_ram.shape[0]
        z_rat = z_regs[:, 12:14] * 0
        m = run_alu & (kind != 0)
        mid_c = m & (draining != 0)
        draining, emit_pos, emit_len = torch.where(mid_c, 0, draining), torch.where(mid_c, 0, emit_pos), torch.where(mid_c, 0, emit_len)
        stack_ram, acc, regs = _reset_lanes_ssa(mid_c, stack_ram, acc, regs, z_acc, z_regs)
        if mode != 0:
            sym_cur = m & (((kind == 1) & (a0 >= 2)) | (((kind == 8) | (kind == 9)) & (a0 == 2)))
            kind, a0 = torch.where(sym_cur, 17, kind), torch.where(sym_cur, 1, a0)
        if mode in (0, 1):
            if mode == 0:
                m, kind, a0, stack_ram, regs, acc, bool_kw = _arith_pre_guards_ssa(
                    m, kind, a0, a1, stack_ram, regs, acc, bool_kw, z_acc, z_regs, idx16, bool_kw_trans
                )
            else:
                mw = m & (kind == 17)
                b_st = torch.where((bool_kw >= 0) & (bool_kw <= 18), bool_kw, 0)
                bool_kw = torch.where(mw, bool_kw_trans[b_st, a0.clamp(0, bool_kw_trans.shape[1] - 1)], bool_kw)
                m = m & (~mw)
                kw, st = bool_kw, regs[:, 2]
                fl, st01 = m & (kw != 0), (st == 0) | (st == 1)
                bool_kw, tf, nt, ao = torch.where(fl, 0, bool_kw), fl & ((kw == 4) | (kw == 9)), fl & (kw == 17), fl & ((kw == 12) | (kw == 14))
                rst_m = (tf & (~st01)) | (nt & (~st01)) | (ao & (st != 5)) | (fl & (~tf) & (~nt) & (~ao))
                stack_ram, acc, regs = _reset_lanes_ssa(rst_m, stack_ram, acc, regs, z_acc, z_regs)
                bsgn, ao_ok, bop_c = torch.where(kw == 4, 1, -1), ao & (st == 5), torch.where(kw == 12, torch.full_like(kw, 5), torch.full_like(kw, 3))
                tf_acc = torch.cat([torch.where(st01, bsgn * regs[:, 3], bsgn)[:, None], z_acc[:, 1:3], torch.ones_like(z_acc[:, :1]), z_acc[:, 4:]], -1)
                acc = torch.where(tf[:, None], tf_acc, acc)
                regs = _set_cols(
                    regs,
                    {
                        2: torch.where(tf, 5, torch.where(nt, 1, regs[:, 2])),
                        3: torch.where(tf & st01, 1, torch.where(nt & st01, -regs[:, 3], torch.where(nt, -1, regs[:, 3]))),
                        5: torch.where(nt, 1, regs[:, 5]),
                    },
                )
                stack_ram, regs = _push_ssa(ao_ok, stack_ram, regs, 0, 0, 11, acc, idx16)
                for _ in (0, 1):
                    stack_ram, regs = _reduce_ssa(ao_ok, alu_op_prec[bop_c], stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
                stack_ram, regs = _push_ssa(ao_ok, stack_ram, regs, 1, 11, 12, bop_c[:, None], idx16)
                regs = _set_cols(regs, {2: torch.where(ao_ok, 1, regs[:, 2]), 3: torch.where(ao_ok, 1, regs[:, 3]), 5: torch.where(ao_ok, 1, regs[:, 5])})
            fin = m & (mode == 0) & ((kind == 1) | ((kind >= 6) & (kind <= 12)) | (kind == 14)) & ((regs[:, 2] == 2) | (regs[:, 2] == 4))
            acc = torch.where(fin[:, None], _norm_zero(torch.cat([regs[:, 3:4], acc[:, 1:]], -1)), acc)
            fin_rn, fin_rd = _b1000_to_rat_ssa(acc, p6)
            regs = _set_cols(
                regs,
                {
                    2: torch.where(fin, 5, regs[:, 2]),
                    3: torch.where(fin, 1, regs[:, 3]),
                    9: torch.where(fin, 0, regs[:, 9]),
                    10: torch.where(fin, 0, regs[:, 10]),
                    12: torch.where(fin, fin_rn, regs[:, 12]),
                    13: torch.where(fin, fin_rd, regs[:, 13]),
                },
            )
            top_op = torch.where(regs[:, 1] > 0, stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1), 0)
            ctrl = ((((regs[:, 2].clamp(0, 6) * 2 + (regs[:, 3] < 0).long()) * 2 + (regs[:, 4] > 0).long()) * 2 + (regs[:, 5] != 0).long()) * 2) + ((regs[:, 8] == 1) & (top_op == 6)).long()
            act = alu_uop_fsm[ctrl, (kind * 2 + (a0 == 1).long()).clamp(0, 37)]
            stack_ram, acc, regs = _reset_lanes_ssa(m & (act[:, 0] != 0), stack_ram, acc, regs, z_acc, z_regs)
            acc = torch.where((m & (act[:, 1] == 1))[:, None], z_acc, acc)
            d_new = m & (mode == 0) & (kind == 3) & (act[:, 1] == 1)
            d_cnt = m & (mode == 0) & (kind == 3) & (act[:, 1] == 0) & (act[:, 2] == 1) & (regs[:, 9] == 0)
            dot_c = m & (mode == 0) & (kind == 4) & (act[:, 1] > 0)
            regs = _set_cols(
                regs,
                {
                    7: torch.where(m & (act[:, 1] > 0), 0, regs[:, 7]),
                    9: torch.where(d_new | dot_c, 0, regs[:, 9]),
                    10: torch.where(d_new, a1.clamp(1, 4), torch.where(d_cnt, (regs[:, 10] + a1.clamp(1, 4)).clamp(max=4), torch.where(dot_c, 0, regs[:, 10]))),
                    12: torch.where(m & (mode == 0) & (act[:, 1] == 1), 0, regs[:, 12]),
                    13: torch.where(m & (mode == 0) & (act[:, 1] == 1), 1, regs[:, 13]),
                },
            )
            acc, regs = _append_int_frac_ssa(m & (act[:, 2] == 1), m & (act[:, 2] == 2), a0, a1, acc, regs, alu_pow10, alu_frac_scale)
            oa, opc = act[:, 3], (kind - 3).clamp(0, 8)
            mrp, bop, meq = m & (oa == 3), m & (oa == 4), m & (oa == 5)
            cand, r_prec = meq & (regs[:, 6] == 0), torch.where(bop, alu_op_prec[opc], 1)
            _, regs = _pop_ssa(m & (oa == 1), stack_ram, regs, 1, 11, 12, z_op)
            stack_ram, regs = _push_val_rat_ssa(mrp | bop | cand, stack_ram, regs, acc, regs[:, 12:14], idx16)
            for _ in (0, 1):
                stack_ram, regs = _reduce_ssa(mrp | bop | cand, r_prec, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
            pop_v = torch.where(oa == 1, 7, torch.where(oa == 2, torch.where(act[:, 4] != 0, 2, 1), opc))[:, None]
            stack_ram, regs = _push_ssa(m & ((oa == 1) | (oa == 2) | (oa == 4)), stack_ram, regs, 1, 11, 12, pop_v, idx16)
            lp_t, regs = _pop_ssa(mrp, stack_ram, regs, 1, 11, 12, z_op)
            lp_c = lp_t.squeeze(-1)
            popped_v, popped_r, regs = _pop_val_rat_ssa(mrp | cand, stack_ram, regs, z_acc, z_rat)
            acc = torch.where(mrp[:, None], _norm_zero(torch.cat([torch.where(lp_c == 2, -popped_v[:, 0], popped_v[:, 0])[:, None], popped_v[:, 1:]], -1)), acc)
            mrp_rn = torch.where((lp_c == 2) & (popped_r[:, 0] != 0), -popped_r[:, 0], popped_r[:, 0])
            win = cand & (regs[:, 6] == 0) & (regs[:, 0] == 0) & (regs[:, 1] == 0)
            emit_queue = torch.where(win[:, None], 0, emit_queue)
            if mode == 1:
                b_rows = sym[torch.where(popped_v[:, 0] > 0, torch.where(a0 == 0, 4, 3), torch.where(a0 == 0, 6, 5))]
                emit_queue, q_len = _append_emit_ssa(win, emit_queue, b_rows, torch.zeros_like(emit_len), idx128)
            else:
                emit_queue, q_len = _queue_num_ssa(
                    win, emit_queue, popped_v, a0 == 0, torch.zeros_like(emit_len), idx128,
                    sym, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail,
                )
            acc = torch.where(win[:, None], popped_v, acc)
            win_rn, win_rd = _b1000_to_rat_ssa(popped_v, p6)
            emit_len, emit_pos, draining = torch.where(win, q_len, emit_len), torch.where(win, 0, emit_pos), torch.where(win, (q_len > 0).long(), draining)
            stack_ram, acc, regs = _reset_lanes_ssa(meq & (~win), stack_ram, acc, regs, z_acc, z_regs)
            mp, ns, ua, ha = m & ~(meq & (~win)), act[:, 5], act[:, 6], act[:, 8] & 3
            regs = _set_cols(
                regs,
                {
                    2: torch.where(mp & (ns >= 0), ns, regs[:, 2]),
                    3: torch.where(mp & (ua == 1), 1, torch.where(mp & (ua == 2), -regs[:, 3], regs[:, 3])),
                    4: torch.where(mp, regs[:, 4] + act[:, 7], regs[:, 4]),
                    5: torch.where(mp & (ha == 1), 1, torch.where(mp & (ha == 2), 0, regs[:, 5])),
                    8: torch.where(mp, (act[:, 8] >> 2) & 1, regs[:, 8]),
                    11: torch.where(mp & (mode == 0) & (kind == 1) & (a0 == 3), 1, regs[:, 11]),
                    12: torch.where(mrp, mrp_rn, torch.where(win, win_rn, regs[:, 12])),
                    13: torch.where(mrp, popped_r[:, 1], torch.where(win, win_rd, regs[:, 13])),
                },
            )
        elif mode == 2:
            mlp, mrp, meq = m & (kind == 13), m & (kind == 14), m & (kind == 12)
            regs = _set_cols(regs, {5: torch.where(mlp | mrp, 1, regs[:, 5])})
            stack_ram, regs = _push_ssa(mlp, stack_ram, regs, 0, 0, 1, a0[:, None], idx16, ovf_col=3)
            sp = regs[:, 0]
            top = stack_ram[:, :, 0].gather(1, (sp - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1)
            ok_r, ok_e = mrp & (sp > 0) & (top == a0), meq & (regs[:, 5] == 1)
            regs = _set_cols(regs, {0: torch.where(ok_r, sp - 1, sp), 3: torch.where(mrp & (~ok_r), 1, regs[:, 3])})
            emit_queue, q_len, sp_e = torch.where(ok_e[:, None], 0, emit_queue), torch.zeros_like(emit_len), regs[:, 0]
            for idx in range(STACK_DEPTH - 1, -1, -1) if dyck_out == 0 else ():
                act_d, code, nsp = ok_e & (regs[:, 3] == 0) & (idx < sp_e), stack_ram[:, idx, 0], (idx == (sp_e - 1)) & (a0 == 0)
                s_idx = torch.where(code == 1, torch.where(nsp, 8, 7), torch.where(code == 2, torch.where(nsp, 10, 9), torch.where(nsp, 12, 11)))
                emit_queue, q_len = _append_emit_ssa(act_d, emit_queue, sym[s_idx], q_len, idx128)
            if dyck_out != 0:
                s_vi = torch.where((regs[:, 3] == 0) & (sp_e == 0), torch.where(a0 == 0, 14, 13), torch.where(a0 == 0, 16, 15))
                emit_queue, q_len = _append_emit_ssa(ok_e, emit_queue, sym[s_vi], q_len, idx128)
            stack_ram, acc, regs = _reset_lanes_ssa(
                meq | (m & (kind != 1) & (kind != 12) & (kind != 13) & (kind != 14)), stack_ram, acc, regs, z_acc, z_regs
            )
            emit_len, emit_pos, draining = torch.where(ok_e, q_len, emit_len), torch.where(ok_e, 0, emit_pos), torch.where(ok_e, (q_len > 0).long(), draining)
        else:
            mc = m & ((kind == 1) | (kind == 14) | (kind == 15) | (kind == 12)) & (regs[:, 2] == 2)
            ms, md, meq = m & (kind == 7), m & (kind == 3), m & (kind == 12)
            stack_ram, regs = _push_ssa(mc, stack_ram, regs, 0, 0, 11, _norm_zero(torch.cat([regs[:, 3:4], acc[:, 1:]], -1)), idx16)
            acc = torch.where(mc[:, None], z_acc, acc)
            r2_mc, r3_mc = torch.where(mc, 0, regs[:, 2]), torch.where(mc, 1, regs[:, 3])
            regs = _set_cols(regs, {2: r2_mc, 3: torch.where(ms & (r2_mc == 0), -r3_mc, r3_mc), 5: torch.where(mc, 1, regs[:, 5])})
            rst_s = (m & (kind == 13) & ~((regs[:, 0] == 0) & (regs[:, 2] == 0))) | (ms & (regs[:, 2] != 0))
            stack_ram, acc, regs = _reset_lanes_ssa(rst_s, stack_ram, acc, regs, z_acc, z_regs)
            acc = torch.where((md & (regs[:, 2] != 2))[:, None], z_acc, acc)
            regs = _set_cols(regs, {2: torch.where(md, 2, regs[:, 2])})
            acc, regs = _append_int_frac_ssa(md, torch.zeros_like(md), a0, a1, acc, regs, alu_pow10, alu_frac_scale)
            ok_s, sp_s = meq & (regs[:, 0] > 0) & (regs[:, 6] == 0), regs[:, 0]
            s11 = stack_ram[:, :, :11]
            for stage in range(STACK_DEPTH):
                if (stage & 1) == 0:
                    pairs = s11.reshape(b_sz, 8, 2, 11)
                    ia = idx16[0::2]
                else:
                    pairs = s11[:, 1:15, :].reshape(b_sz, 7, 2, 11)
                    ia = idx16[1:15:2]
                va, vb = pairs[:, :, 0, :], pairs[:, :, 1, :]
                vala, valb = ia[None, :] < sp_s[:, None], (ia + 1)[None, :] < sp_s[:, None]
                gt_ab = torch.where(
                    va[:, :, 0] != vb[:, :, 0],
                    va[:, :, 0] > vb[:, :, 0],
                    torch.where(va[:, :, 0] > 0, ~_cmp_ge(vb[:, :, 1:], va[:, :, 1:]), ~_cmp_ge(va[:, :, 1:], vb[:, :, 1:])),
                )
                sw = ok_s[:, None] & ((~vala & valb) | (vala & valb & gt_ab))
                na, nb = torch.where(sw[:, :, None], vb, va), torch.where(sw[:, :, None], va, vb)
                merged = torch.stack([na, nb], 2).reshape(b_sz, -1, 11)
                s11 = merged if (stage & 1) == 0 else torch.cat([s11[:, :1, :], merged, s11[:, 15:, :]], 1)
            stack_ram = torch.cat([s11, stack_ram[:, :, 11:]], -1)
            emit_queue, q_len = torch.where(ok_s[:, None], 0, emit_queue), torch.zeros_like(emit_len)
            for idx in range(STACK_DEPTH):
                act_s, iv = ok_s & (idx < sp_s), stack_ram[:, idx, :11]
                if idx > 0 and sort_sep == 1:
                    emit_queue, q_len = _append_emit_ssa(act_s, emit_queue, sym[17].unsqueeze(0).expand(b_sz, -1), q_len, idx128)
                nsp_s = (a0 == 0) if idx == 0 else (torch.ones_like(act_s) if sort_sep == 0 else torch.zeros_like(act_s))
                emit_queue, q_len = _queue_num_ssa(
                    act_s, emit_queue, iv, nsp_s, q_len, idx128, sym, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail
                )
            rst_end = meq | (m & (kind != 1) & (kind != 3) & (kind != 7) & (kind != 12) & (kind != 13) & (kind != 14) & (kind != 15))
            stack_ram, acc, regs = _reset_lanes_ssa(rst_end, stack_ram, acc, regs, z_acc, z_regs)
            emit_len, emit_pos, draining = torch.where(ok_s, q_len, emit_len), torch.where(ok_s, 0, emit_pos), torch.where(ok_s, (q_len > 0).long(), draining)
        return stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining

    return _uop_fn


def post_uop_ssa(
    run_alu: torch.Tensor,
    oob_dr: torch.Tensor,
    stack_ram: torch.Tensor,
    acc: torch.Tensor,
    regs: torch.Tensor,
    emit_queue: torch.Tensor,
    emit_len: torch.Tensor,
    emit_pos: torch.Tensor,
    draining: torch.Tensor,
    last_emit: torch.Tensor,
    z_acc: torch.Tensor,
    z_regs: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    st_dr = run_alu & (draining != 0) & (emit_pos < emit_len)
    first_tok = emit_queue.gather(1, emit_pos.clamp(0, MAX_EMIT - 1)[:, None]).squeeze(1)
    emit_pos = torch.where(st_dr, emit_pos + 1, emit_pos)
    draining = torch.where(run_alu, st_dr.long(), draining)
    last_emit = torch.where(run_alu, torch.where(st_dr, first_tok, -1), last_emit)
    draining = torch.where(oob_dr, 0, draining)
    emit_pos = torch.where(oob_dr, 0, emit_pos)
    emit_len = torch.where(oob_dr, 0, emit_len)
    last_emit = torch.where(oob_dr, -1, last_emit)
    stack_ram, acc, regs = _reset_lanes_ssa(oob_dr, stack_ram, acc, regs, z_acc, z_regs)
    return stack_ram, acc, regs, emit_len, emit_pos, draining, last_emit

