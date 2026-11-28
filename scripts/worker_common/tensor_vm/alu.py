"""Branchless vectorized Base-1000 / Radix-10^18 ALU primitives (`worker_common.tensor_vm.alu`)."""
from __future__ import annotations

import torch

NUM_LIMBS, FRAC_LIMBS, STACK_DEPTH, STACK_WIDTH, MAX_EMIT = 10, 2, 16, 12, 128
RAT_MAX_NUM, RAT_MAX_DEN = 2_000_000_000, 1_000_000_000
_RAT_PRIMES = (1000, 100, 10, 2, 2, 2, 3, 3, 5, 5, 7, 11, 13)
_RAT_DEC_PRIMES = (1000, 100, 10, 2, 2, 2, 5, 5)
_R18, _R15, _R12, _R9 = 10**18, 10**15, 10**12, 10**9
_P6_TUPLE = (1, 1000, 1_000_000, 1_000_000_000, 1_000_000_000_000, 1_000_000_000_000_000)


def _reduce_rat_ssa(rn: torch.Tensor, rd: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    v = valid & (rd > 0)
    z, one = torch.zeros_like(rn), torch.ones_like(rd)
    is_z = v & (rn == 0)
    sgn = torch.where(rn < 0, -one, one)
    an, ad = torch.where(v, rn.abs(), z), torch.where(v, rd, one)
    ex = (an > 0) & ((an % ad) == 0)
    an, ad = torch.where(ex, an // ad, an), torch.where(ex, one, ad)
    for p in _RAT_PRIMES:
        db = (~ex) & (ad > 1) & ((an % p) == 0) & ((ad % p) == 0)
        an, ad = torch.where(db, an // p, an), torch.where(db, ad // p, ad)
    ok = v & (an <= RAT_MAX_NUM) & (ad <= RAT_MAX_DEN)
    return torch.where(is_z, z, torch.where(ok, sgn * an, z)), torch.where(is_z, one, torch.where(ok, ad, z))


def _rat_to_b1000_ssa(rn: torch.Tensor, rd: torch.Tensor, p6: torch.Tensor) -> torch.Tensor:
    ok = (rd > 0) & (rn != 0)
    sr = torch.where(rd > 0, rd, torch.ones_like(rd))
    sc = torch.where(ok, (rn.abs() * 1_000_000 + (sr // 2)) // sr, torch.zeros_like(rn))
    sgn = torch.where(ok & (sc > 0) & (rn < 0), -torch.ones_like(rn), torch.ones_like(rn))
    lo6 = (sc[:, None] // p6) % 1000
    hi4 = torch.zeros((rn.shape[0], 4), device=rn.device, dtype=torch.long)
    return torch.cat([sgn[:, None], lo6, hi4], -1)


def _b1000_to_rat_ssa(v: torch.Tensor, p6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    small = (v[:, 7:] == 0).all(-1)
    mag = (v[:, 1:7] * p6).sum(-1)
    z, one = torch.zeros_like(mag), torch.ones_like(mag)
    is_z = small & (mag == 0)
    an = torch.where(small, mag, z)
    ad = torch.where(small, torch.full_like(mag, 1_000_000), one)
    ex = (an > 0) & ((an % ad) == 0)
    an, ad = torch.where(ex, an // ad, an), torch.where(ex, one, ad)
    for p in _RAT_DEC_PRIMES:
        db = (~ex) & (ad > 1) & ((an % p) == 0) & ((ad % p) == 0)
        an, ad = torch.where(db, an // p, an), torch.where(db, ad // p, ad)
    ok = small & (an <= RAT_MAX_NUM) & (ad <= RAT_MAX_DEN)
    return torch.where(is_z, z, torch.where(ok, v[:, 0] * an, z)), torch.where(is_z, one, torch.where(ok, ad, z))


def _set_cols(regs: torch.Tensor, updates: dict[int, torch.Tensor]) -> torch.Tensor:
    return torch.stack([updates[i] if i in updates else regs[:, i] for i in range(15)], -1)


def _rst_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, acc: torch.Tensor, regs: torch.Tensor, z_acc: torch.Tensor, z_regs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.where(m[:, None, None], 0, stack_ram), torch.where(m[:, None], z_acc, acc), torch.where(m[:, None], z_regs, regs)


def _push_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor, sp_col: int, lo: int, hi: int, val: torch.Tensor, idx16: torch.Tensor, ovf_col: int = 6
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


def _reduce_arith_bool_ssa(
    mode: int, div_mode: int, m: torch.Tensor, min_prec: torch.Tensor | int, stack_ram: torch.Tensor, regs: torch.Tensor,
    z_op: torch.Tensor, z_acc: torch.Tensor, z_rat: torch.Tensor, idx16: torch.Tensor, p6: torch.Tensor, cands32: torch.Tensor, alu_op_prec: torch.Tensor,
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


def _commit_mul_ssa(
    div_mode: int, m_cm: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor, acc: torch.Tensor,
    z_op: torch.Tensor, z_acc: torch.Tensor, z_rat: torch.Tensor, idx16: torch.Tensor, p6: torch.Tensor, cands32: torch.Tensor, alu_op_prec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_sz = stack_ram.shape[0]
    stack_ram, regs = _push_val_rat_ssa(m_cm, stack_ram, regs, acc, regs[:, 12:14], idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(0, div_mode, m_cm, 2, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    stack_ram, regs = _push_ssa(m_cm, stack_ram, regs, 1, 11, 12, torch.full((b_sz, 1), 5, device=regs.device, dtype=torch.long), idx16)
    regs = _set_cols(regs, {2: torch.where(m_cm, 1, regs[:, 2]), 3: torch.where(m_cm, 1, regs[:, 3]), 5: torch.where(m_cm, 1, regs[:, 5]), 8: torch.where(m_cm, 0, regs[:, 8])})
    return stack_ram, regs


def _arith_pre_guards_ssa(
    div_mode: int,
    m: torch.Tensor,
    kind: torch.Tensor,
    a0: torch.Tensor,
    a1: torch.Tensor,
    stack_ram: torch.Tensor,
    regs: torch.Tensor,
    acc: torch.Tensor,
    bool_kw: torch.Tensor,
    z_acc: torch.Tensor,
    z_regs: torch.Tensor,
    z_op: torch.Tensor,
    z_rat: torch.Tensor,
    idx16: torch.Tensor,
    p6: torch.Tensor,
    cands32: torch.Tensor,
    alu_op_prec: torch.Tensor,
    bool_kw_trans: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_sz = stack_ram.shape[0]
    prev_c3 = m & (regs[:, 11] != 0)
    regs = _set_cols(regs, {11: torch.where(m, 0, regs[:, 11])})
    split_md = m & ((kind == 8) | (kind == 9)) & (a0 == 2)
    kind = torch.where(split_md & (~prev_c3), 17, kind)
    a0 = torch.where(split_md & prev_c3, 0, torch.where(split_md & (~prev_c3), 1, a0))
    a1 = torch.where(split_md & (~prev_c3), 0, a1)
    bad_c3 = prev_c3 & (~split_md)
    bool_kw = torch.where(bad_c3 & (bool_kw < 31), 18, bool_kw)
    stack_ram, acc, regs = _rst_ssa(bad_c3, stack_ram, acc, regs, z_acc, z_regs)
    is_cur, is_c3s = (kind == 1) & (a0 == 2), (kind == 1) & (a0 == 3)
    in_57, in_56 = m & (bool_kw == 57), m & (bool_kw == 56)
    p56_dc = in_56 & ((kind == 4) | (kind == 15))
    bool_kw = torch.where(in_57, 0, torch.where(p56_dc, 57, torch.where(in_56, 0, bool_kw)))
    stack_ram, acc, regs = _rst_ssa(p56_dc, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~p56_dc)
    in_pdot = m & (bool_kw == 32)
    pdot_clr = in_pdot & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18)) & (~is_cur)
    bool_kw = torch.where(pdot_clr, 0, torch.where(in_pdot, 31, bool_kw))
    stack_ram, acc, regs = _rst_ssa(pdot_clr, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(pdot_clr & is_c3s, 1, regs[:, 11])})
    m = m & (~pdot_clr)
    in_pcls = m & (bool_kw == 31)
    pcls_end = in_pcls & ((kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18))
    bool_kw = torch.where(in_pcls & ((kind == 4) | (kind == 15)), 32, torch.where(pcls_end, 0, bool_kw))
    stack_ram, acc, regs = _rst_ssa(in_pcls, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~in_pcls)
    in_pg = m & (bool_kw >= 48) & (bool_kw <= 55)
    pbk, sp_pl = bool_kw, (kind == 1) & (~is_cur)
    pg_end = in_pg & ((kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18))
    pg_cma = in_pg & (~pg_end) & (kind == 15)
    pg_r, dig_dot, lp1_pg = in_pg & (~(pg_end | pg_cma)), (kind == 3) | (kind == 4), (kind == 13) & (a0 == 1)
    n48 = torch.where((kind == 17) | (kind == 7) | (kind == 9), pbk, torch.where(sp_pl, pbk + 1, torch.where(dig_dot | is_cur, 52, 31)))
    n49 = torch.where(kind == 1, pbk, torch.where(dig_dot, 52, torch.where(kind == 17, torch.where(pbk == 49, 50, 18), 31)))
    n52 = torch.where(dig_dot | is_cur, 52, torch.where(sp_pl, 54, torch.where(kind == 17, 55, 31)))
    n53 = torch.where(kind == 3, 52, torch.where(sp_pl, 0, 31))
    n54 = torch.where(sp_pl, 54, torch.where(kind == 17, 55, 31))
    pg55_go = pg_r & (pbk == 55) & (dig_dot | is_cur | lp1_pg)
    n55 = torch.where((kind == 17) | sp_pl, 55, torch.where(dig_dot | is_cur | lp1_pg, 0, 31))
    nxt_pg = torch.where(
        (pbk == 48) | (pbk == 50), n48,
        torch.where((pbk == 49) | (pbk == 51), n49, torch.where(pbk == 52, n52, torch.where(pbk == 53, n53, torch.where(pbk == 54, n54, n55)))),
    )
    bool_kw = torch.where(pg_end, 0, torch.where(pg_cma, torch.where(pbk == 52, 53, 32), torch.where(pg_r, nxt_pg, bool_kw)))
    stack_ram, acc, regs = _rst_ssa(in_pg, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(pg_r & sp_pl & is_c3s, 1, regs[:, 11])})
    m = m & (~(in_pg & (~pg55_go)))
    ps1 = m & (regs[:, 14] == 1)
    pmod = ps1 & ((kind == 3) | ((kind == 13) & (a0 == 1)))
    regs = _set_cols(regs, {14: torch.where(pmod, 0, regs[:, 14])})
    stack_ram, regs = _push_val_rat_ssa(pmod, stack_ram, regs, acc, regs[:, 12:14], idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(0, div_mode, pmod, 2, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    stack_ram, regs = _push_ssa(pmod, stack_ram, regs, 1, 11, 12, torch.full((b_sz, 1), 8, device=regs.device, dtype=torch.long), idx16)
    regs = _set_cols(
        regs,
        {
            2: torch.where(pmod, 1, regs[:, 2]),
            3: torch.where(pmod, 1, regs[:, 3]),
            5: torch.where(pmod, 1, regs[:, 5]),
            8: torch.where(pmod, 0, regs[:, 8]),
        },
    )
    ps1_r = ps1 & (~pmod)
    ps1_t = ps1_r & ((kind == 2) | (kind == 4) | (kind == 5) | (kind == 15) | (kind == 16) | (kind == 18) | ((kind == 13) & (a0 != 1)))
    ps1_x = ps1_r & (~ps1_t)
    top_p1 = torch.where(regs[:, 1] > 0, stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1), 0)
    tv_idx = (regs[:, 0] - 1).clamp(0, STACK_DEPTH - 1)[:, None, None].expand(-1, 1, 11)
    tv_row = stack_ram[:, :, :11].gather(1, tv_idx).squeeze(1)
    tv_small = (regs[:, 0] > 0) & (tv_row[:, 0] == 1) & (tv_row[:, 3] >= 1) & (tv_row[:, 3] <= 19) & (tv_row[:, 1:3] == 0).all(-1) & (tv_row[:, 4:] == 0).all(-1)
    acc_int1 = (acc[:, 0] == 1) & (acc[:, 1:3] == 0).all(-1) & (acc[:, 4:] == 0).all(-1)
    mul_100p = ps1_x & (top_p1 == 5) & acc_int1 & ((acc[:, 3] == 100) | (tv_small & (tv_row[:, 3] * acc[:, 3] < 100)))
    if div_mode != 0:
        bool_kw = torch.where(ps1_x, torch.where(kind == 12, 0, 31), bool_kw)
        stack_ram, acc, regs = _rst_ssa(ps1_x, stack_ram, acc, regs, z_acc, z_regs)
        regs = _set_cols(regs, {14: torch.where(ps1_t, 0, regs[:, 14])})
        m = m & (~ps1_x)
    else:
        bool_kw = torch.where(mul_100p, torch.where(kind == 12, 0, 31), bool_kw)
        stack_ram, acc, regs = _rst_ssa(mul_100p, stack_ram, acc, regs, z_acc, z_regs)
        m = m & (~mul_100p)
        ps1_x = ps1_x & (~mul_100p)
        sh_hi = torch.cat([acc[:, 2:], torch.zeros_like(acc[:, :1])], -1)
        sc_v = _norm_zero(torch.cat([acc[:, :1], (sh_hi % 100) * 10 + (acc[:, 1:] // 100)], -1))
        rn0, rd0 = regs[:, 12], regs[:, 13]
        rok = (rd0 > 0) & (rn0.abs() <= RAT_MAX_NUM) & (rd0 <= (RAT_MAX_DEN // 100))
        orn, ord_ = _reduce_rat_ssa(rn0, rd0 * 100, rok)
        use_or = rok & (ord_ > 0)
        sc_v = torch.where(use_or[:, None], _rat_to_b1000_ssa(orn, ord_, p6), sc_v)
        brn, brd = _b1000_to_rat_ssa(sc_v, p6)
        acc = torch.where(ps1_x[:, None], sc_v, acc)
        regs = _set_cols(
            regs,
            {
                12: torch.where(ps1_x, torch.where(use_or, orn, brn), regs[:, 12]),
                13: torch.where(ps1_x, torch.where(use_or, ord_, brd), regs[:, 13]),
                14: torch.where(ps1_t, 0, torch.where(ps1_x, 2, regs[:, 14])),
            },
        )
    ps2 = m & (regs[:, 14] == 2)
    top_p2 = torch.where(regs[:, 1] > 0, stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1), 0)
    top_as = (top_p2 == 3) | (top_p2 == 4)
    p2_sp = ps2 & (kind == 1)
    p2_rp, p2_eq = ps2 & (kind == 14), ps2 & (kind == 12)
    p2_x = ps2 & (kind == 17) & (~top_as) & (a1 == 1)
    p2_u = ps2 & (kind == 17) & ((top_p2 == 5) | (top_p2 == 6) | (top_p2 == 7)) & (a1 >= 2)
    p2_pg = ps2 & (kind == 17) & (~(p2_x | p2_u)) & (top_p2 == 0)
    p2_bad = ps2 & ((kind == 6) | (kind == 7) | (kind == 11) | ((kind == 17) & (~(p2_x | p2_u | p2_pg))))
    rp_v = p2_rp & (a0 == 1) & (regs[:, 4] > 0) & (regs[:, 2] == 5)
    rp_psn, eq_psn = rp_v & top_as, p2_eq & top_as
    rp_k2 = rp_v & (~top_as) & ((top_p2 == 1) | (top_p2 == 2))
    bool_kw = torch.where(
        p2_x, 33, torch.where(p2_u, 35, torch.where(p2_pg, 48, torch.where(rp_psn | p2_bad, 31, torch.where(eq_psn, 0, bool_kw))))
    )
    stack_ram, acc, regs = _rst_ssa(p2_pg | rp_psn | eq_psn | p2_bad, stack_ram, acc, regs, z_acc, z_regs)
    p2_clr = ps2 & (~(p2_sp | p2_pg | rp_psn | eq_psn | p2_bad))
    regs = _set_cols(
        regs,
        {
            8: torch.where(p2_sp, 0, regs[:, 8]),
            11: torch.where(p2_sp & is_c3s, 1, regs[:, 11]),
            14: torch.where(p2_clr, torch.where(rp_k2, 2, 0), regs[:, 14]),
        },
    )
    m = m & (~(p2_sp | p2_x | p2_u | p2_pg | rp_psn | eq_psn | p2_bad))
    in_g1 = m & (bool_kw == 58)
    g1_w2 = in_g1 & (kind == 17) & (a1 >= 1)
    g1_end = in_g1 & ((kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18))
    g1_dot = in_g1 & (~(g1_w2 | g1_end)) & ((kind == 4) | (kind == 15))
    g1_psn = in_g1 & (~(g1_w2 | g1_end | g1_dot))
    bool_kw = torch.where(g1_w2, 35, torch.where(g1_end, 0, torch.where(g1_dot, 32, torch.where(g1_psn, 31, bool_kw))))
    stack_ram, acc, regs = _rst_ssa(in_g1 & (~g1_w2), stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~in_g1)
    bk0 = bool_kw
    in_23, in_24 = m & (bk0 == 33), m & (bk0 == 34)
    in_uw = m & (bk0 >= 35) & (bk0 <= 45) & ((bk0 & 1) == 1)
    in_us = m & (bk0 >= 36) & (bk0 <= 46) & ((bk0 & 1) == 0)
    lp1, rp1 = (kind == 13) & (a0 == 1), (kind == 14) & (a0 == 1)
    end_k = (kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18)
    x23_sp = in_23 & (kind == 1) & (~is_cur)
    x23_go = in_23 & (is_cur | lp1)
    x23_uw = in_23 & (kind == 17) & (a1 >= 1)
    x23_id = in_23 & (((kind == 17) & (a1 == 0)) | (kind == 3) | (kind == 4))
    x23_clr = in_23 & end_k
    x23_psn = in_23 & (~(x23_sp | x23_go | x23_uw | x23_id | x23_clr))
    x24_sp = in_24 & (kind == 1)
    x24_go = in_24 & ((kind == 3) | (kind == 4) | (kind == 7) | lp1)
    x24_clr = in_24 & end_k
    x24_psn = in_24 & (~(x24_sp | x24_go | x24_clr))
    uw_cont = in_uw & (((kind == 17) & (a1 >= 1)) | (kind == 7) | (kind == 9))
    uw_badw = in_uw & (((kind == 17) & (a1 == 0)) | (kind == 3))
    uw_sp = in_uw & (kind == 1) & (~is_cur)
    uw_op = in_uw & ((kind == 6) | (kind == 8) | (kind == 9) | (kind == 10) | (kind == 12) | rp1)
    uw_oth = in_uw & (~(uw_cont | uw_badw | uw_sp | uw_op))
    uw_oth_keep = uw_oth & (is_cur | lp1)
    us_sp = in_us & (kind == 1) & (~is_cur)
    us_x = in_us & (kind == 17) & (a1 == 1)
    us_w = in_us & (kind == 17) & (a1 >= 2) & (bk0 < 46)
    us_w_ovf = in_us & (kind == 17) & (~(us_x | us_w))
    us_op = in_us & ((kind == 6) | (kind == 7) | (kind == 8) | (kind == 9) | (kind == 10) | (kind == 12) | rp1)
    us_fresh = in_us & ((kind == 3) | (kind == 4) | is_cur | lp1)
    us_end = in_us & (~(us_sp | us_x | us_w | us_w_ovf | us_op | us_fresh))
    ovf_b_cls = bool_kw_trans[0, a0.clamp(0, bool_kw_trans.shape[1] - 1)]
    bool_kw = torch.where(
        x23_sp | x24_sp,
        34,
        torch.where(
            x23_id | uw_badw,
            18,
            torch.where(
                x23_psn | x24_psn,
                31,
                torch.where(
                    uw_sp | us_w,
                    bk0 + 1,
                    torch.where(
                        us_x,
                        33,
                        torch.where(
                            x23_uw,
                            35,
                            torch.where(
                                us_w_ovf,
                                ovf_b_cls,
                                torch.where(
                                    x23_go | x23_clr | x24_go | x24_clr | uw_op | uw_oth | us_op | us_fresh | us_end,
                                    0,
                                    bool_kw,
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    rst_xu = x23_id | x23_clr | x23_psn | x24_clr | x24_psn | uw_badw | uw_oth | us_w_ovf | us_fresh | us_end
    stack_ram, acc, regs = _rst_ssa(rst_xu, stack_ram, acc, regs, z_acc, z_regs)
    c3_xu = (x23_sp | x24_sp | uw_sp | us_sp) & is_c3s
    regs = _set_cols(regs, {11: torch.where(c3_xu, 1, regs[:, 11])})
    stack_ram, regs = _commit_mul_ssa(div_mode, x23_go | x24_go, stack_ram, regs, acc, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    cons_xu = (
        x23_sp | x23_uw | x23_id | x23_clr | x23_psn
        | x24_sp | x24_clr | x24_psn
        | uw_cont | uw_badw | uw_sp | (uw_oth & (~uw_oth_keep))
        | us_sp | us_x | us_w | us_w_ovf | us_end
    )
    m = m & (~cons_xu)
    mw = m & (kind == 17)
    mw_b0 = mw & (bool_kw == 0)
    enter_x = mw_b0 & (regs[:, 2] == 5) & (a1 == 1)
    enter_u_aft = mw_b0 & (regs[:, 2] == 5) & (a1 >= 2)
    enter_u_glu = mw_b0 & ((regs[:, 2] == 2) | (regs[:, 2] == 4)) & ((regs[:, 9] == 0) | (regs[:, 9] == 4)) & (a1 >= 2)
    top_mw = torch.where(regs[:, 1] > 0, stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1), 0)
    enter_u_sl = (
        mw_b0 & (regs[:, 2] == 1) & (regs[:, 3] == 1) & (regs[:, 8] > 0)
        & (regs[:, 6] == 0) & (regs[:, 0] > 0) & (regs[:, 1] > 0) & (top_mw == 6) & (a1 >= 2)
    )
    glu_acc = _norm_zero(torch.cat([regs[:, 3:4], acc[:, 1:]], -1))
    glu_rn, glu_rd = _b1000_to_rat_ssa(glu_acc, p6)
    acc = torch.where(enter_u_glu[:, None], glu_acc, acc)
    regs = _set_cols(
        regs,
        {
            2: torch.where(enter_u_glu, 5, regs[:, 2]),
            3: torch.where(enter_u_glu, 1, regs[:, 3]),
            9: torch.where(enter_u_glu, 0, regs[:, 9]),
            10: torch.where(enter_u_glu, 0, regs[:, 10]),
            12: torch.where(enter_u_glu, glu_rn, regs[:, 12]),
            13: torch.where(enter_u_glu, glu_rd, regs[:, 13]),
        },
    )
    sl_prev_hop = regs[:, 8] - 1
    _, regs = _pop_ssa(enter_u_sl, stack_ram, regs, 1, 11, 12, z_op)
    sl_v, sl_r, regs = _pop_val_rat_ssa(enter_u_sl, stack_ram, regs, z_acc, z_rat)
    acc = torch.where(enter_u_sl[:, None], sl_v, acc)
    regs = _set_cols(
        regs,
        {
            2: torch.where(enter_u_sl, 5, regs[:, 2]),
            5: torch.where(enter_u_sl, sl_prev_hop, regs[:, 5]),
            8: torch.where(enter_u_sl, 0, regs[:, 8]),
            12: torch.where(enter_u_sl, sl_r[:, 0], regs[:, 12]),
            13: torch.where(enter_u_sl, sl_r[:, 1], regs[:, 13]),
        },
    )
    enter_u = enter_u_aft | enter_u_glu | enter_u_sl
    enter_u_g1 = (enter_u_glu | enter_u_sl) & (a1 == 3)
    mw_rst = mw & (~(enter_x | enter_u))
    b_st = torch.where((bool_kw >= 0) & (bool_kw <= 28), bool_kw, 0)
    bool_kw = torch.where(
        enter_x, 33, torch.where(enter_u_g1, 58, torch.where(enter_u, 35, torch.where(mw_rst, bool_kw_trans[b_st, a0.clamp(0, bool_kw_trans.shape[1] - 1)], bool_kw)))
    )
    stack_ram, acc, regs = _rst_ssa(mw_rst, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~mw)
    in_id, in_ws, in_wm = m & (bool_kw >= 1) & (bool_kw <= 28), m & (bool_kw == 29), m & (bool_kw == 30)
    is_bop_ns = (kind == 6) | ((kind >= 8) & (kind <= 11))
    id_keep = in_id & ((kind == 3) | (kind == 4) | (kind == 7) | is_cur)
    id_sp, id_psn = in_id & (kind == 1) & (~is_cur), in_id & is_bop_ns
    bool_kw = torch.where(id_keep, 18, torch.where(id_sp, 29, torch.where(id_psn, 31, torch.where(in_id, 0, bool_kw))))
    stack_ram, acc, regs = _rst_ssa(in_id, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(id_sp & is_c3s, 1, regs[:, 11])})
    m = m & (~(id_keep | id_sp | id_psn))
    ws_sp, ws_sub, ws_psn = in_ws & (kind == 1), in_ws & (kind == 7), in_ws & is_bop_ns
    bool_kw = torch.where(
        ws_sp & is_cur, 0, torch.where(ws_sp, 29, torch.where(ws_sub, 30, torch.where(ws_psn, 31, torch.where(in_ws, 0, bool_kw))))
    )
    stack_ram, acc, regs = _rst_ssa(ws_psn, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(ws_sp & is_c3s, 1, regs[:, 11])})
    m = m & (~(ws_sp | ws_psn))
    wm_psn = in_wm & (kind == 1) & (~is_cur)
    bool_kw = torch.where(wm_psn, 31, torch.where(in_wm, 0, bool_kw))
    stack_ram, acc, regs = _rst_ssa(wm_psn, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~wm_psn)
    top_op0 = torch.where(regs[:, 1] > 0, stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1), 0)
    fdiv_up = m & (kind == 9) & (regs[:, 8] > 0) & (regs[:, 2] == 1) & (regs[:, 3] == 1) & (top_op0 == 6)
    f_sel = fdiv_up[:, None, None] & (idx16[None, :, None] == (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None, None])
    op_col = torch.where(f_sel, torch.full((b_sz, 1, 1), 7, device=regs.device, dtype=torch.long), stack_ram[:, :, 11:12])
    stack_ram = torch.cat([stack_ram[:, :, :11], op_col, stack_ram[:, :, 12:]], -1)
    regs = _set_cols(regs, {8: torch.where(m, 0, regs[:, 8])})
    m = m & (~fdiv_up)
    fdot = m & (regs[:, 2] == 3) & (kind != 3)
    stack_ram, acc, regs = _rst_ssa(fdot, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(fdot & is_c3s, 1, regs[:, 11])})
    m = m & (~(fdot & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 16)) & (~is_cur)))
    gs = regs[:, 9]
    in_grp = m & (regs[:, 2] == 2) & (gs != 0)
    gs5 = in_grp & (gs == 5)
    gs5_ok = gs5 & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18)) & (~is_cur)
    bool_kw = torch.where(gs5 & (~gs5_ok), 31, bool_kw)
    stack_ram, acc, regs = _rst_ssa(gs5, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(gs5_ok & is_c3s, 1, regs[:, 11])})
    m = m & (~gs5)
    gs13, dc_g = in_grp & (gs >= 1) & (gs <= 3), a1.clamp(1, 4)
    gs13_dok = gs13 & (kind == 3) & (dc_g <= (4 - gs))
    gs1_ws = gs13 & (gs == 1) & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 16)) & (~is_cur)
    gs13_end = gs13 & (~gs1_ws) & ((kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18))
    gs13_psn = gs13 & (~(gs13_dok | gs1_ws | gs13_end))
    regs = _set_cols(regs, {9: torch.where(gs13_dok, gs + dc_g, regs[:, 9])})
    bool_kw = torch.where(gs13_psn, 31, bool_kw)
    stack_ram, acc, regs = _rst_ssa(gs1_ws | gs13_end | gs13_psn, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {11: torch.where(gs1_ws & is_c3s, 1, regs[:, 11])})
    m = m & (~(gs1_ws | gs13_end | gs13_psn))
    gs4 = in_grp & (gs == 4)
    gs4_cma, gs4_dig = gs4 & (kind == 15), gs4 & (kind == 3)
    gs4_fin = gs4 & (~(gs4_cma | gs4_dig))
    bool_kw = torch.where(gs4_dig, 31, bool_kw)
    stack_ram, acc, regs = _rst_ssa(gs4_dig, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {9: torch.where(gs4_cma, 1, torch.where(gs4_fin, 0, regs[:, 9])), 10: torch.where(gs4_fin, 0, regs[:, 10])})
    m = m & (~(gs4_cma | gs4_dig))
    cma_int = m & (kind == 15) & (regs[:, 2] == 2)
    cma_val = cma_int & (regs[:, 10] >= 1) & (regs[:, 10] <= 3) & (acc[:, 1:] != 0).any(-1)
    regs = _set_cols(regs, {9: torch.where(cma_val, 1, torch.where(cma_int, 5, regs[:, 9]))})
    m = m & (~cma_int)
    pct_ent = m & (kind == 11) & ((regs[:, 2] == 2) | (regs[:, 2] == 4))
    ent_acc = _norm_zero(torch.cat([regs[:, 3:4], acc[:, 1:]], -1))
    acc = torch.where(pct_ent[:, None], ent_acc, acc)
    ern, erd = _b1000_to_rat_ssa(acc, p6)
    regs = _set_cols(
        regs,
        {
            2: torch.where(pct_ent, 5, regs[:, 2]),
            3: torch.where(pct_ent, 1, regs[:, 3]),
            8: torch.where(pct_ent, 0, regs[:, 8]),
            9: torch.where(pct_ent, 0, regs[:, 9]),
            10: torch.where(pct_ent, 0, regs[:, 10]),
            12: torch.where(pct_ent, ern, regs[:, 12]),
            13: torch.where(pct_ent, erd, regs[:, 13]),
            14: torch.where(pct_ent, 1, regs[:, 14]),
        },
    )
    m_rem = m & (~pct_ent)
    imp_lp = m_rem & (kind == 13) & (a0 == 1) & ((regs[:, 2] == 2) | (regs[:, 2] == 4))
    imp_acc = _norm_zero(torch.cat([regs[:, 3:4], acc[:, 1:]], -1))
    acc = torch.where(imp_lp[:, None], imp_acc, acc)
    irn, ird = _b1000_to_rat_ssa(acc, p6)
    regs = _set_cols(
        regs,
        {
            2: torch.where(imp_lp, 5, regs[:, 2]),
            3: torch.where(imp_lp, 1, regs[:, 3]),
            9: torch.where(imp_lp, 0, regs[:, 9]),
            10: torch.where(imp_lp, 0, regs[:, 10]),
            12: torch.where(imp_lp, irn, regs[:, 12]),
            13: torch.where(imp_lp, ird, regs[:, 13]),
        },
    )
    stack_ram, regs = _commit_mul_ssa(div_mode, imp_lp, stack_ram, regs, acc, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    return m_rem, kind, a0, stack_ram, regs, acc, bool_kw


def _norm_zero(v: torch.Tensor) -> torch.Tensor:
    sgn = torch.where((v[:, 1:] == 0).all(-1), torch.ones_like(v[:, 0]), v[:, 0])
    return torch.cat([sgn[:, None], v[:, 1:]], -1)


def _cmp_ge(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w = 1 << torch.arange(a.shape[-1], device=a.device, dtype=torch.long)
    return (((a > b).long() - (a < b).long()) * w).sum(-1) >= 0


def _carry1000(t: torch.Tensor, c0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    z = torch.zeros_like(t[..., :1])
    x = t if c0 is None else torch.cat([t[..., :1] + c0[..., None], t[..., 1:]], -1)
    r1, q1 = x % 1000, x // 1000
    t1 = r1 + torch.cat([z, q1[..., :-1]], -1)
    r2, q2 = t1 % 1000, t1 // 1000
    t2 = r2 + torch.cat([z, q2[..., :-1]], -1)
    k = t2.shape[-1]
    sh = torch.arange(k, device=t.device, dtype=torch.long)
    w = 1 << sh
    p, g = (t2 == 999).long(), (t2 >= 1000).long()
    s = ((p + g) * w).sum(-1) + (g * w).sum(-1)
    cur = t2 + (((s[..., None] >> sh) & 1) ^ p)
    return torch.where(cur >= 1000, cur - 1000, cur), q1[..., -1] + q2[..., -1] + ((s >> k) & 1)


def _borrow1000(dm: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    _ = dm
    k = hi.shape[-1]
    sh = torch.arange(k, device=hi.device, dtype=torch.long)
    w = 1 << sh
    u, v = (hi > lo).long(), (hi < lo).long()
    d = ((1 << k) + (u * w).sum(-1) - (v * w).sum(-1))[..., None]
    res = hi - lo - (((d >> sh) & 1) ^ u ^ v)
    return torch.where(res < 0, res + 1000, res)


def _unpack10(lo: torch.Tensor, hi: torch.Tensor, p6: torch.Tensor) -> torch.Tensor:
    return torch.cat([(lo[:, None] // p6) % 1000, (hi[:, None] // p6[:4]) % 1000], -1)


def _fast_add_b1000(a: torch.Tensor, b: torch.Tensor, p6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    alo, ahi = (a[:, 1:7] * p6).sum(-1), (a[:, 7:] * p6[:4]).sum(-1)
    blo, bhi = (b[:, 1:7] * p6).sum(-1), (b[:, 7:] * p6[:4]).sum(-1)
    same, ge = a[:, 0] == b[:, 0], (ahi > bhi) | ((ahi == bhi) & (alo >= blo))
    slo = alo + blo
    ca = (slo >= _R18).long()
    ahi_s = ahi + bhi + ca
    hlo, llo = torch.where(ge, alo, blo), torch.where(ge, blo, alo)
    hhi, lhi = torch.where(ge, ahi, bhi), torch.where(ge, bhi, ahi)
    dlo = hlo - llo
    bw = (dlo < 0).long()
    olo = torch.where(same, slo - ca * _R18, dlo + bw * _R18)
    ohi = torch.where(same, ahi_s % _R12, hhi - lhi - bw)
    raw_s = torch.where(same, a[:, 0], torch.where(ge, a[:, 0], b[:, 0]))
    sgn = torch.where((olo == 0) & (ohi == 0), torch.ones_like(raw_s), raw_s)
    return torch.cat([sgn[:, None], _unpack10(olo, ohi, p6)], -1), same & (ahi_s >= _R12)


def _fast_mul_b1000(a: torch.Tensor, b: torch.Tensor, p6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p3 = p6[:3]
    a4 = torch.stack([(a[:, 1:4] * p3).sum(-1), (a[:, 4:7] * p3).sum(-1), (a[:, 7:10] * p3).sum(-1), a[:, 10]], -1)
    b4 = torch.stack([(b[:, 1:4] * p3).sum(-1), (b[:, 4:7] * p3).sum(-1), (b[:, 7:10] * p3).sum(-1), b[:, 10]], -1)
    ab = a4[:, :, None] * b4[:, None, :]
    cs = (
        ab[:, 0, 0],
        ab[:, 0, 1] + ab[:, 1, 0],
        ab[:, 0, 2] + ab[:, 1, 1] + ab[:, 2, 0],
        ab[:, 0, 3] + ab[:, 1, 2] + ab[:, 2, 1] + ab[:, 3, 0],
        ab[:, 1, 3] + ab[:, 2, 2] + ab[:, 3, 1],
        ab[:, 2, 3] + ab[:, 3, 2],
        ab[:, 3, 3],
    )
    cy = torch.zeros_like(cs[0])
    out4: list[torch.Tensor] = []
    for ck in cs:
        cur = ck + cy
        out4.append(cur % _R9)
        cy = cur // _R9
    limbs20 = torch.cat([*((x[:, None] // p3) % 1000 for x in out4[:6]), (out4[6][:, None] // p3[:2]) % 1000], -1)
    carry = cy + (out4[6] // 1_000_000)
    res = _norm_zero(torch.cat([(a[:, 0] * b[:, 0])[:, None], limbs20[:, FRAC_LIMBS : FRAC_LIMBS + NUM_LIMBS]], -1))
    return res, (carry > 0) | (limbs20[:, FRAC_LIMBS + NUM_LIMBS :] != 0).any(-1)


def _fast_div_mod_b1000(
    a: torch.Tensor,
    b: torch.Tensor,
    op: torch.Tensor,
    div_mode: int,
    p6: torch.Tensor,
    cands32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = a.shape[0]
    blo, bhi = (b[:, 1:7] * p6).sum(-1), (b[:, 7:] * p6[:4]).sum(-1)
    bz = (blo == 0) & (bhi == 0)
    sblo, sbhi = torch.where(bz, p6.sum(), blo), torch.where(bz, p6[:4].sum(), bhi)
    sb0, sb1 = sblo % _R9, sblo // _R9
    pts: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for sc in (32, 1):
        m = (cands32 * sc)[None, :]
        p0 = sb0[:, None] * m
        p1 = sb1[:, None] * m + (p0 // _R9)
        pts.append((sc, (p1 % _R9) * _R9 + (p0 % _R9), sbhi[:, None] * m + (p1 // _R9)))
    div12 = torch.cat([torch.zeros((n, 2), device=a.device, dtype=torch.long), a[:, 1:]], -1)
    rlo = torch.zeros((n,), device=a.device, dtype=torch.long)
    rhi, r10_lo, r10_hi, q_list = torch.zeros_like(rlo), rlo, rlo, []
    for idx in range(11, -1, -1):
        rhi, rlo = rhi * 1000 + (rlo // _R15), (rlo % _R15) * 1000 + div12[:, idx]
        qk = torch.zeros_like(rlo)
        for sc, plo, phi in pts:
            dg = (((rhi[:, None] > phi) | ((rhi[:, None] == phi) & (rlo[:, None] >= plo))).long().sum(-1) - 1).clamp(0, 31)
            slo, shi = plo.gather(1, dg[:, None]).squeeze(1), phi.gather(1, dg[:, None]).squeeze(1)
            dlo = rlo - slo
            bw = (dlo < 0).long()
            rlo, rhi = dlo + bw * _R18, rhi - shi - bw
            qk = qk + dg * sc
        if idx == 2:
            r10_lo, r10_hi = rlo, rhi
        q_list.append(qk)
    q12 = torch.stack(q_list[::-1], -1)
    alo, ahi = (a[:, 1:7] * p6).sum(-1), (a[:, 7:] * p6[:4]).sum(-1)
    opp = ((alo != 0) | (ahi != 0)) & (a[:, 0] != b[:, 0])
    adj = opp & ((r10_lo != 0) | (r10_hi != 0))
    q10_lo = (q12[:, 2:8] * p6).sum(-1) + adj.long()
    c_q = (q10_lo >= _R18).long()
    q10_lo, q10_hi = q10_lo - c_q * _R18, (q12[:, 8:] * p6[:4]).sum(-1) + c_q
    d_sub = sblo - r10_lo
    bw_sub = (d_sub < 0).long()
    rem10 = _unpack10(torch.where(adj, d_sub + bw_sub * _R18, r10_lo), torch.where(adj, sbhi - r10_hi - bw_sub, r10_hi), p6)
    q10 = _unpack10(q10_lo, q10_hi % _R12, p6)
    use_dec, is_mod = (op == 6) & (div_mode == 0), op == 8
    res_dec = _norm_zero(torch.cat([(a[:, 0] * b[:, 0])[:, None], q12[:, :NUM_LIMBS]], -1))
    res_mod = _norm_zero(torch.cat([b[:, :1], rem10], -1))
    z_frac = torch.zeros((n, FRAC_LIMBS), device=a.device, dtype=torch.long)
    res_flr = _norm_zero(torch.cat([torch.where(opp, -1, 1)[:, None], z_frac, q10[:, : NUM_LIMBS - FRAC_LIMBS]], -1))
    ovf_flr = (q10[:, NUM_LIMBS - FRAC_LIMBS :] != 0).any(-1) | (q10_hi >= _R12)
    ovf = bz | torch.where(use_dec, (q12[:, NUM_LIMBS:] != 0).any(-1), torch.where(is_mod, torch.zeros_like(bz), ovf_flr))
    z_out = torch.cat([torch.ones_like(b[:, :1]), torch.zeros_like(b[:, 1:])], -1)
    return torch.where(bz[:, None], z_out, torch.where(use_dec[:, None], res_dec, torch.where(is_mod[:, None], res_mod, res_flr))), ovf


