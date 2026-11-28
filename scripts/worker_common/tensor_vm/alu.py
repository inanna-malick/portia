"""Branchless vectorized Base-1000 / Radix-10^18 ALU primitives (`worker_common.tensor_vm.alu`)."""
from __future__ import annotations

import torch

NUM_LIMBS, FRAC_LIMBS, STACK_DEPTH, STACK_WIDTH, MAX_EMIT = 10, 2, 16, 12, 128
RAT_MAX_NUM, RAT_MAX_DEN = 2_000_000_000, 1_000_000_000
_RAT_PRIMES = (1000, 100, 10, 2, 2, 2, 3, 3, 5, 5, 7, 11, 13)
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
    sm = torch.where(mag == 0, torch.zeros_like(mag), v[:, 0] * mag)
    return _reduce_rat_ssa(sm, torch.full_like(mag, 1_000_000), small)


def _set_cols_14(regs: torch.Tensor, updates: dict[int, torch.Tensor]) -> torch.Tensor:
    return torch.stack([updates[i] if i in updates else regs[:, i] for i in range(14)], -1)


def _rst_ssa(
    m: torch.Tensor, stack_ram: torch.Tensor, acc: torch.Tensor, regs: torch.Tensor, z_acc: torch.Tensor, z_regs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.where(m[:, None, None], 0, stack_ram), torch.where(m[:, None], z_acc, acc), torch.where(m[:, None], z_regs, regs)


def _arith_pre_guards_ssa(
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
    idx16: torch.Tensor,
    bool_kw_trans: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_sz = stack_ram.shape[0]
    prev_c3 = m & (regs[:, 11] != 0)
    regs = _set_cols_14(regs, {11: torch.where(m, 0, regs[:, 11])})
    split_md = m & ((kind == 8) | (kind == 9)) & (a0 == 2)
    kind = torch.where(split_md & (~prev_c3), 17, kind)
    a0 = torch.where(split_md & prev_c3, 0, torch.where(split_md & (~prev_c3), 1, a0))
    bad_c3 = prev_c3 & (~split_md)
    bool_kw = torch.where(bad_c3 & (bool_kw < 21), 18, bool_kw)
    stack_ram, acc, regs = _rst_ssa(bad_c3, stack_ram, acc, regs, z_acc, z_regs)
    is_cur, is_c3s = (kind == 1) & (a0 == 2), (kind == 1) & (a0 == 3)
    in_pdot = m & (bool_kw == 22)
    pdot_clr = in_pdot & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18)) & (~is_cur)
    bool_kw = torch.where(pdot_clr, 0, torch.where(in_pdot, 21, bool_kw))
    stack_ram, acc, regs = _rst_ssa(pdot_clr, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {11: torch.where(pdot_clr & is_c3s, 1, regs[:, 11])})
    m = m & (~pdot_clr)
    in_pcls = m & (bool_kw == 21)
    pcls_end = in_pcls & ((kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18))
    bool_kw = torch.where(in_pcls & (kind == 4), 22, torch.where(pcls_end, 0, bool_kw))
    stack_ram, acc, regs = _rst_ssa(in_pcls, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~in_pcls)
    mw = m & (kind == 17)
    b_st = torch.where((bool_kw >= 0) & (bool_kw <= 18), bool_kw, 0)
    bool_kw = torch.where(mw, bool_kw_trans[b_st, a0.clamp(0, bool_kw_trans.shape[1] - 1)], bool_kw)
    stack_ram, acc, regs = _rst_ssa(mw, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~mw)
    in_id, in_ws, in_wm = m & (bool_kw >= 1) & (bool_kw <= 18), m & (bool_kw == 19), m & (bool_kw == 20)
    is_bop_ns = (kind == 6) | ((kind >= 8) & (kind <= 11))
    id_keep = in_id & ((kind == 3) | (kind == 4) | (kind == 7) | is_cur)
    id_sp, id_psn = in_id & (kind == 1) & (~is_cur), in_id & is_bop_ns
    bool_kw = torch.where(id_keep, 18, torch.where(id_sp, 19, torch.where(id_psn, 21, torch.where(in_id, 0, bool_kw))))
    stack_ram, acc, regs = _rst_ssa(in_id, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {11: torch.where(id_sp & is_c3s, 1, regs[:, 11])})
    m = m & (~(id_keep | id_sp | id_psn))
    ws_sp, ws_sub, ws_psn = in_ws & (kind == 1), in_ws & (kind == 7), in_ws & is_bop_ns
    bool_kw = torch.where(
        ws_sp & is_cur, 0, torch.where(ws_sp, 19, torch.where(ws_sub, 20, torch.where(ws_psn, 21, torch.where(in_ws, 0, bool_kw))))
    )
    stack_ram, acc, regs = _rst_ssa(ws_psn, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {11: torch.where(ws_sp & is_c3s, 1, regs[:, 11])})
    m = m & (~(ws_sp | ws_psn))
    wm_psn = in_wm & (kind == 1) & (~is_cur)
    bool_kw = torch.where(wm_psn, 21, torch.where(in_wm, 0, bool_kw))
    stack_ram, acc, regs = _rst_ssa(wm_psn, stack_ram, acc, regs, z_acc, z_regs)
    m = m & (~wm_psn)
    top_op0 = torch.where(regs[:, 1] > 0, stack_ram[:, :, 11].gather(1, (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None]).squeeze(1), 0)
    fdiv_up = m & (kind == 9) & (regs[:, 8] == 1) & (regs[:, 2] == 1) & (regs[:, 3] == 1) & (top_op0 == 6)
    f_sel = fdiv_up[:, None, None] & (idx16[None, :, None] == (regs[:, 1] - 1).clamp(0, STACK_DEPTH - 1)[:, None, None])
    op_col = torch.where(f_sel, torch.full((b_sz, 1, 1), 7, device=regs.device, dtype=torch.long), stack_ram[:, :, 11:12])
    stack_ram = torch.cat([stack_ram[:, :, :11], op_col, stack_ram[:, :, 12:]], -1)
    regs = _set_cols_14(regs, {8: torch.where(m, 0, regs[:, 8])})
    m = m & (~fdiv_up)
    fdot = m & (regs[:, 2] == 3) & (kind != 3)
    stack_ram, acc, regs = _rst_ssa(fdot, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {11: torch.where(fdot & is_c3s, 1, regs[:, 11])})
    m = m & (~(fdot & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 16)) & (~is_cur)))
    gs = regs[:, 9]
    in_grp = m & (regs[:, 2] == 2) & (gs != 0)
    gs5 = in_grp & (gs == 5)
    gs5_ok = gs5 & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18)) & (~is_cur)
    bool_kw = torch.where(gs5 & (~gs5_ok), 21, bool_kw)
    stack_ram, acc, regs = _rst_ssa(gs5, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {11: torch.where(gs5_ok & is_c3s, 1, regs[:, 11])})
    m = m & (~gs5)
    gs13, dc_g = in_grp & (gs >= 1) & (gs <= 3), a1.clamp(1, 4)
    gs13_dok = gs13 & (kind == 3) & (dc_g <= (4 - gs))
    gs1_ws = gs13 & (gs == 1) & ((kind == 1) | (kind == 2) | (kind == 5) | (kind == 16)) & (~is_cur)
    gs13_end = gs13 & (~gs1_ws) & ((kind == 2) | (kind == 5) | (kind == 12) | (kind == 16) | (kind == 18))
    gs13_psn = gs13 & (~(gs13_dok | gs1_ws | gs13_end))
    regs = _set_cols_14(regs, {9: torch.where(gs13_dok, gs + dc_g, regs[:, 9])})
    bool_kw = torch.where(gs13_psn, 21, bool_kw)
    stack_ram, acc, regs = _rst_ssa(gs1_ws | gs13_end | gs13_psn, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {11: torch.where(gs1_ws & is_c3s, 1, regs[:, 11])})
    m = m & (~(gs1_ws | gs13_end | gs13_psn))
    gs4 = in_grp & (gs == 4)
    gs4_cma, gs4_dig = gs4 & (kind == 15), gs4 & (kind == 3)
    gs4_fin = gs4 & (~(gs4_cma | gs4_dig))
    bool_kw = torch.where(gs4_dig, 21, bool_kw)
    stack_ram, acc, regs = _rst_ssa(gs4_dig, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols_14(regs, {9: torch.where(gs4_cma, 1, torch.where(gs4_fin, 0, regs[:, 9])), 10: torch.where(gs4_fin, 0, regs[:, 10])})
    m = m & (~(gs4_cma | gs4_dig))
    cma_int = m & (kind == 15) & (regs[:, 2] == 2)
    cma_val = cma_int & (regs[:, 10] >= 1) & (regs[:, 10] <= 3) & (acc[:, 1:] != 0).any(-1)
    regs = _set_cols_14(regs, {9: torch.where(cma_val, 1, torch.where(cma_int, 5, regs[:, 9]))})
    return m & (~cma_int), kind, a0, stack_ram, regs, acc, bool_kw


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
