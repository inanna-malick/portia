"""Branchless PyTorch SSA kernels for Boolean & 32-deep Dyck stack micro-ops (`worker_common.tensor_vm.symbolic`)."""
from __future__ import annotations

import torch

from .alu import (
    MAX_EMIT,
    STACK_DEPTH,
    _pop_ssa,
    _push_ssa,
    _reduce_arith_bool_ssa,
    _rst_ssa,
    _set_cols,
)


def _append_emit_ssa(
    m: torch.Tensor, emit_queue: torch.Tensor, rows: torch.Tensor, cur_len: torch.Tensor, idx128: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n = torch.where(m, rows[:, 0].clamp(0, 4), 0)
    off = idx128[None, :] - cur_len[:, None]
    sel = m[:, None] & (off >= 0) & (off < n[:, None])
    picked = rows[:, 1:5].gather(1, off.clamp(0, 3))
    return torch.where(sel, picked, emit_queue), (cur_len + n).clamp(0, MAX_EMIT)


def _rst_bool_dyck_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, acc: torch.Tensor, regs: torch.Tensor, z_acc: torch.Tensor, z_regs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    stack_ram, acc, regs = _rst_ssa(m, stack_ram, acc, regs, z_acc, z_regs)
    z0 = torch.where(m[:, None], torch.zeros_like(acc), acc)
    return stack_ram, z0, _set_cols(regs, {3: torch.where(m, 0, regs[:, 3])})


def _step_bool_uop_ssa(
    m_in: torch.Tensor,
    kind: torch.Tensor,
    a0: torch.Tensor,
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
    z_rat: torch.Tensor,
    idx16: torch.Tensor,
    idx128: torch.Tensor,
    p6: torch.Tensor,
    cands32: torch.Tensor,
    alu_op_prec: torch.Tensor,
    bool_kw_trans: torch.Tensor,
    sym: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = m_in & (kind != 0)
    sym_cur = m & (((kind == 1) & (a0 >= 2)) | (((kind == 8) | (kind == 9)) & (a0 == 2)))
    kind, a0 = torch.where(sym_cur, 17, kind), torch.where(sym_cur, 1, a0)
    n_bcls = bool_kw_trans.shape[1]

    mw = m & (kind == 17)
    nbk = bool_kw_trans[bool_kw.clamp(0, 28), a0.clamp(0, n_bcls - 1)]
    mw_is = mw & (regs[:, 14] == 0) & (nbk == 28) & (regs[:, 5] == 1) & (regs[:, 2] == 5) & (regs[:, 4] == 0) & (regs[:, 6] == 0)
    bool_kw = torch.where(mw_is, 0, torch.where(mw, nbk, bool_kw))
    stack_ram, regs = _push_ssa(mw_is, stack_ram, regs, 0, 0, 11, acc, idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(1, 0, mw_is, 1, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    is_pop, regs = _pop_ssa(mw_is, stack_ram, regs, 0, 0, 11, z_acc)
    win_is = mw_is & (regs[:, 6] == 0) & (regs[:, 0] == 0) & (regs[:, 1] == 0)
    emit_queue = torch.where(win_is[:, None], 0, emit_queue)
    is_rows = sym[torch.where(is_pop[:, 0] != 0, 4, 6)]
    emit_queue, is_qlen = _append_emit_ssa(win_is, emit_queue, is_rows, torch.zeros_like(emit_len), idx128)
    acc = torch.where(win_is[:, None], is_pop, acc)
    regs = _set_cols(
        regs,
        {
            2: torch.where(win_is, 6, regs[:, 2]),
            3: torch.where(win_is, 0, regs[:, 3]),
            5: torch.where(win_is, 0, regs[:, 5]),
            14: torch.where(win_is, 0, regs[:, 14]),
        },
    )
    emit_len = torch.where(win_is, is_qlen, emit_len)
    emit_pos = torch.where(win_is, 0, emit_pos)
    draining = torch.where(win_is, (is_qlen > 0).long(), draining)
    stack_ram, acc, regs = _rst_bool_dyck_ssa(mw_is & (~win_is), stack_ram, acc, regs, z_acc, z_regs)

    m = m & (~mw)
    kw = bool_kw
    fl = m & (kw != 0)
    bool_kw = torch.where(fl, 0, bool_kw)
    fl_a = fl & (regs[:, 14] != 1)
    st = regs[:, 2]
    st01 = (st == 0) | (st == 1)
    tf, nt, ao = fl_a & ((kw == 4) | (kw == 9)), fl_a & (kw == 17), fl_a & ((kw == 12) | (kw == 14))
    oth = fl_a & (~(tf | nt | ao))
    was_w_ao = regs[:, 14] == 2
    in_act_oth = (st != 0) | (regs[:, 4] > 0)
    ao_ok, ao_bad = ao & (st == 5), ao & (st != 5)
    stack_ram, acc, regs = _rst_bool_dyck_ssa((tf & (~st01)) | (nt & (~st01)) | ao_bad | oth, stack_ram, acc, regs, z_acc, z_regs)
    raw_b = (kw == 4).long()
    tf_val = torch.where(st01, raw_b ^ regs[:, 3], raw_b)
    tf_acc = torch.cat([tf_val[:, None], torch.zeros_like(acc[:, 1:])], -1)
    acc = torch.where(tf[:, None], tf_acc, acc)
    regs = _set_cols(
        regs,
        {
            2: torch.where(tf, 5, torch.where(nt, 1, regs[:, 2])),
            3: torch.where(tf, 0, torch.where(nt & st01, regs[:, 3] ^ 1, torch.where(nt, 1, regs[:, 3]))),
            5: torch.where(nt, 1, regs[:, 5]),
            14: torch.where(
                tf | nt,
                0,
                torch.where(ao_bad, torch.where(was_w_ao, 1, 0), torch.where(oth, torch.where(in_act_oth, 1, 2), regs[:, 14])),
            ),
        },
    )
    bop_c = torch.where(kw == 12, torch.full_like(kw, 5), torch.full_like(kw, 3))
    stack_ram, regs = _push_ssa(ao_ok, stack_ram, regs, 0, 0, 11, acc, idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(1, 0, ao_ok, alu_op_prec[bop_c], stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    stack_ram, regs = _push_ssa(ao_ok, stack_ram, regs, 1, 11, 12, bop_c[:, None], idx16)
    regs = _set_cols(
        regs,
        {
            2: torch.where(ao_ok, 1, regs[:, 2]),
            3: torch.where(ao_ok, 0, regs[:, 3]),
            5: torch.where(ao_ok, 1, regs[:, 5]),
            14: torch.where(ao_ok, 0, regs[:, 14]),
        },
    )

    ps1 = m & (regs[:, 14] == 1)
    ps1_ign = ps1 & ((kind == 1) | (kind == 13) | (kind == 14))
    stack_ram, acc, regs = _rst_bool_dyck_ssa(ps1 & (~ps1_ign), stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~ps1)

    mlp, mrp, meq = m & (kind == 13), m & (kind == 14), m & (kind == 12)
    mlp_ok, mlp_bad = mlp & (a0 == 1), mlp & (a0 != 1)
    mlp_pre = mlp_ok & (~((regs[:, 2] == 0) | (regs[:, 2] == 1)))
    stack_ram, acc, regs = _rst_bool_dyck_ssa(mlp_bad | mlp_pre, stack_ram, acc, regs, z_acc, z_regs)
    lp_neg = regs[:, 3] != 0
    lp_op = torch.where(lp_neg, 2, 1)[:, None]
    stack_ram, regs = _push_ssa(mlp_ok, stack_ram, regs, 1, 11, 12, lp_op, idx16)
    regs = _set_cols(
        regs,
        {
            2: torch.where(mlp_ok, 1, regs[:, 2]),
            3: torch.where(mlp_ok, 0, regs[:, 3]),
            4: torch.where(mlp_ok, regs[:, 4] + 1, regs[:, 4]),
            5: torch.where(mlp_ok & lp_neg, 1, regs[:, 5]),
            14: torch.where(mlp_ok, 0, regs[:, 14]),
        },
    )

    was_w_rp = regs[:, 14] == 2
    mrp_ok = mrp & (a0 == 1) & (regs[:, 4] > 0) & (regs[:, 2] == 5)
    mrp_bad = mrp & (~mrp_ok)
    stack_ram, acc, regs = _rst_bool_dyck_ssa(mrp_bad, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {14: torch.where(mrp_bad, torch.where(was_w_rp, 1, 0), torch.where(mrp_ok, 0, regs[:, 14]))})
    stack_ram, regs = _push_ssa(mrp_ok, stack_ram, regs, 0, 0, 11, acc, idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(1, 0, mrp_ok, 1, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    lp_t, regs = _pop_ssa(mrp_ok, stack_ram, regs, 1, 11, 12, z_op)
    in_v, regs = _pop_ssa(mrp_ok, stack_ram, regs, 0, 0, 11, z_acc)
    in_b = in_v[:, 0] ^ (lp_t.squeeze(-1) == 2).long()
    acc = torch.where(mrp_ok[:, None], torch.cat([in_b[:, None], in_v[:, 1:]], -1), acc)
    regs = _set_cols(regs, {2: torch.where(mrp_ok, 5, regs[:, 2]), 4: torch.where(mrp_ok, regs[:, 4] - 1, regs[:, 4])})

    cand = meq & (regs[:, 2] == 5) & (regs[:, 4] == 0) & (regs[:, 6] == 0)
    stack_ram, regs = _push_ssa(cand, stack_ram, regs, 0, 0, 11, acc, idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(1, 0, cand, 1, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    eq_pop, regs = _pop_ssa(cand, stack_ram, regs, 0, 0, 11, z_acc)
    win = cand & (regs[:, 6] == 0) & (regs[:, 0] == 0) & (regs[:, 1] == 0)
    emit_queue = torch.where(win[:, None], 0, emit_queue)
    eq_rows = sym[torch.where(eq_pop[:, 0] != 0, torch.where(a0 == 0, 4, 3), torch.where(a0 == 0, 6, 5))]
    emit_queue, q_len = _append_emit_ssa(win, emit_queue, eq_rows, torch.zeros_like(emit_len), idx128)
    acc = torch.where(win[:, None], eq_pop, acc)
    regs = _set_cols(
        regs,
        {
            2: torch.where(win, 6, regs[:, 2]),
            3: torch.where(win, 0, regs[:, 3]),
            5: torch.where(win, 0, regs[:, 5]),
            14: torch.where(win, 0, regs[:, 14]),
        },
    )
    emit_len = torch.where(win, q_len, emit_len)
    emit_pos = torch.where(win, 0, emit_pos)
    draining = torch.where(win, (q_len > 0).long(), draining)
    m_oth = m & (kind != 1) & (kind != 12) & (kind != 13) & (kind != 14)
    stack_ram, acc, regs = _rst_bool_dyck_ssa((meq & (~win)) | m_oth, stack_ram, acc, regs, z_acc, z_regs)
    return stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining


def _emit_dyck32_ssa(
    ok_e: torch.Tensor,
    need_sp0: torch.Tensor,
    dyck_out: int,
    stack_ram: torch.Tensor,
    acc: torch.Tensor,
    regs: torch.Tensor,
    bool_kw: torch.Tensor,
    emit_queue: torch.Tensor,
    emit_len: torch.Tensor,
    emit_pos: torch.Tensor,
    draining: torch.Tensor,
    z_acc: torch.Tensor,
    z_regs: torch.Tensor,
    idx16: torch.Tensor,
    idx128: torch.Tensor,
    cands32: torch.Tensor,
    sym: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sp_e = regs[:, 0]
    if dyck_out != 1:
        b_sz = stack_ram.shape[0]
        flat_st = stack_ram[:, :, :2].reshape(b_sz, 32)
        s = (sp_e[:, None] - 1 - cands32[None, :]).clamp(0, 31)
        act_k = ok_e[:, None] & (regs[:, 3:4] == 0) & (cands32[None, :] < sp_e[:, None])
        code_k = flat_st.gather(1, s)
        nsp_k = ((cands32[None, :] > 0) | need_sp0[:, None]) if dyck_out == 2 else ((cands32[None, :] == 0) & need_sp0[:, None])
        s_idx_k = torch.where(
            code_k == 1,
            torch.where(nsp_k, 8, 7),
            torch.where(code_k == 2, torch.where(nsp_k, 10, 9), torch.where(code_k == 3, torch.where(nsp_k, 12, 11), torch.where(nsp_k, 19, 18))),
        )
        rows_k = sym[s_idx_k]
        cnt_k = torch.where(act_k, rows_k[:, :, 0].clamp(0, 4), 0)
        off_k = cnt_k.cumsum(dim=1) - cnt_k
        c4 = idx16[:4]
        valid_kc = (c4[None, None, :] < cnt_k[:, :, None]) & ((off_k[:, :, None] + c4[None, None, :]) < MAX_EMIT)
        dst_pad = torch.where(valid_kc, (off_k[:, :, None] + c4[None, None, :]).clamp(0, MAX_EMIT - 1), MAX_EMIT).reshape(b_sz, 128)
        tok_pad = torch.where(valid_kc, rows_k[:, :, 1:5], 0).reshape(b_sz, 128)
        q_buf = torch.zeros((b_sz, MAX_EMIT + 1), device=emit_queue.device, dtype=emit_queue.dtype).scatter(1, dst_pad, tok_pad)
        emit_queue = torch.where(ok_e[:, None], q_buf[:, :MAX_EMIT], emit_queue)
        q_len = cnt_k.sum(dim=1).clamp(0, MAX_EMIT)
    else:
        emit_queue = torch.where(ok_e[:, None], 0, emit_queue)
        s_vi = torch.where((regs[:, 3] == 0) & (sp_e == 0), torch.where(need_sp0, 14, 13), torch.where(need_sp0, 16, 15))
        emit_queue, q_len = _append_emit_ssa(ok_e, emit_queue, sym[s_vi], torch.zeros_like(emit_len), idx128)
    stack_ram, acc, regs = _rst_bool_dyck_ssa(ok_e, stack_ram, acc, regs, z_acc, z_regs)
    bool_kw = torch.where(ok_e, 0, bool_kw)
    emit_len = torch.where(ok_e, q_len, emit_len)
    emit_pos = torch.where(ok_e, 0, emit_pos)
    draining = torch.where(ok_e, (q_len > 0).long(), draining)
    return stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining


def _step_dyck_uop_ssa(
    m_in: torch.Tensor,
    dyck_out: int,
    kind: torch.Tensor,
    a0: torch.Tensor,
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
    idx16: torch.Tensor,
    idx128: torch.Tensor,
    cands32: torch.Tensor,
    bool_kw_trans: torch.Tensor,
    sym: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = m_in & (kind != 0)
    n_bcls = bool_kw_trans.shape[1]
    sym_cur = m & (((kind == 1) & (a0 >= 2)) | (((kind == 8) | (kind == 9)) & (a0 == 2)))
    sc_s = sym_cur & (regs[:, 14] >= 2)
    sc_u = sym_cur & (regs[:, 14] < 2)
    stack_ram, acc, regs = _rst_bool_dyck_ssa(sc_u, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {14: torch.where(sc_s, 2, regs[:, 14])})
    bool_kw = torch.where(sym_cur, 0, bool_kw)
    m = m & (~sym_cur)

    sealed = m & (regs[:, 14] >= 2)
    sw, ssp, scol, sstp = sealed & (kind == 17), sealed & (kind == 1), sealed & (kind == 16), sealed & (kind == 18)
    soth = sealed & (~(sw | ssp | scol | sstp))
    nbk_s = bool_kw_trans[bool_kw.clamp(0, 28), a0.clamp(0, n_bcls - 1)]
    trig_is = sw & (regs[:, 14] == 3) & (nbk_s == 28)
    keep_3 = sw & (~trig_is) & (regs[:, 14] == 3) & (nbk_s == 23)
    sw_oth = sw & (~(trig_is | keep_3))
    to_3 = ssp & (regs[:, 14] == 2) & (bool_kw == 22)
    stay_3 = ssp & (regs[:, 14] == 3) & (bool_kw == 0)
    re_inp = scol & (a0 == 1) & (bool_kw == 27)
    stack_ram, acc, regs = _rst_bool_dyck_ssa(re_inp | sstp, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(
        regs,
        {
            14: torch.where(
                re_inp,
                1,
                torch.where(
                    to_3 | stay_3,
                    3,
                    torch.where(sw_oth | (ssp & (~(to_3 | stay_3))) | (scol & (~re_inp)) | soth, 2, regs[:, 14]),
                ),
            )
        },
    )
    bool_kw = torch.where(keep_3 | sw_oth, nbk_s, torch.where(ssp | scol | sstp | soth, 0, bool_kw))
    m = m & (~sealed)

    msp, mw, mcol = m & (kind == 1), m & (kind == 17), m & (kind == 16)
    mlp, mrp, mnl, meq = m & (kind == 13), m & (kind == 14), m & (kind == 2), m & (kind == 12)
    m_oth = m & (~(msp | mw | mcol | mlp | mrp | mnl | meq))

    prev_kw = torch.where(regs[:, 14] == 1, 0, bool_kw).clamp(0, 28)
    was_inp = mcol & (a0 == 1) & (bool_kw == 27)
    stack_ram, acc, regs = _rst_bool_dyck_ssa(mw | mcol | m_oth, stack_ram, acc, regs, z_acc, z_regs)
    bool_kw = torch.where(mw, bool_kw_trans[prev_kw, a0.clamp(0, n_bcls - 1)], torch.where(m & (~mw), 0, bool_kw))
    regs = _set_cols(regs, {14: torch.where(was_inp, 1, regs[:, 14])})

    sp = regs[:, 0]
    ok_lp = mlp & (sp < STACK_DEPTH * 2)
    ovf_lp = torch.where(mlp & (sp >= STACK_DEPTH * 2), 1, regs[:, 3])
    r_lp, c_lp = sp.clamp(0, STACK_DEPTH * 2 - 1) // 2, sp.clamp(0, STACK_DEPTH * 2 - 1) % 2
    sel0 = ok_lp[:, None] & (idx16[None, :] == r_lp[:, None]) & (c_lp[:, None] == 0)
    sel1 = ok_lp[:, None] & (idx16[None, :] == r_lp[:, None]) & (c_lp[:, None] == 1)
    col0 = torch.where(sel0, a0[:, None], stack_ram[:, :, 0])
    col1 = torch.where(sel1, a0[:, None], stack_ram[:, :, 1])
    stack_ram = torch.cat([col0[:, :, None], col1[:, :, None], stack_ram[:, :, 2:]], -1)
    regs = _set_cols(regs, {0: torch.where(ok_lp, sp + 1, sp), 3: ovf_lp, 5: torch.where(mlp | mrp, 1, regs[:, 5])})

    sp_r = regs[:, 0]
    top_idx = (sp_r - 1).clamp(0, STACK_DEPTH * 2 - 1)
    r_rp, c_rp = top_idx // 2, top_idx % 2
    top0 = stack_ram[:, :, 0].gather(1, r_rp[:, None]).squeeze(1)
    top1 = stack_ram[:, :, 1].gather(1, r_rp[:, None]).squeeze(1)
    top_v = torch.where(c_rp == 0, top0, top1)
    ok_rp = mrp & (sp_r > 0) & (top_v == a0)
    regs = _set_cols(regs, {0: torch.where(ok_rp, sp_r - 1, sp_r), 3: torch.where(mrp & (~ok_rp), 1, regs[:, 3])})

    seal_ok = mnl & (regs[:, 14] == 1) & (regs[:, 5] == 1) & (regs[:, 3] == 0) & ((regs[:, 0] > 0) | (dyck_out == 1))
    stack_ram, acc, regs = _rst_bool_dyck_ssa(mnl & (~seal_ok), stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {14: torch.where(seal_ok, 2, regs[:, 14])})

    ok_eq = meq & (regs[:, 5] == 1)
    do_emit = trig_is | ok_eq
    stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining = _emit_dyck32_ssa(
        do_emit, trig_is | (a0 == 0), dyck_out, stack_ram, acc, regs, bool_kw,
        emit_queue, emit_len, emit_pos, draining, z_acc, z_regs, idx16, idx128, cands32, sym,
    )
    stack_ram, acc, regs = _rst_bool_dyck_ssa(meq & (~ok_eq), stack_ram, acc, regs, z_acc, z_regs)
    return stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining
