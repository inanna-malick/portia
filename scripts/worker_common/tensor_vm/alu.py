"""Branchless vectorized Base-1000 / Radix-10^18 ALU primitives (`worker_common.tensor_vm.alu`)."""
from __future__ import annotations

import torch

NUM_LIMBS, FRAC_LIMBS, STACK_DEPTH, STACK_WIDTH, MAX_EMIT = 10, 2, 16, 12, 128
_R18, _R15, _R12, _R9 = 10**18, 10**15, 10**12, 10**9
_P6_TUPLE = (1, 1000, 1_000_000, 1_000_000_000, 1_000_000_000_000, 1_000_000_000_000_000)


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
