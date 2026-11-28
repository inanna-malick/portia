"""Branchless PyTorch SSA kernels for IFEval prompt rule-latches, 17-counter masks, & EOS rescue (`worker_common.tensor_vm.ifeval`)."""
from __future__ import annotations

import torch

WORD_HASH_MOD = 32_749
MAX_FORBID_WORDS = 8
HASH_AND = 1_251
HASH_OR = 453


def _min_pos(cur: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    return torch.where(cur > 0, torch.minimum(cur, cap), cap)


def _push_forbid_ssa(
    do_push: torch.Tensor,
    w: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    idx8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = do_push & (w > 0)
    dup = ((forbid_hashes == w[:, None]) & (idx8[None, :] < forbid_cnt[:, None])).any(-1)
    ins = valid & (~dup) & (forbid_cnt < MAX_FORBID_WORDS)
    sel = ins[:, None] & (idx8[None, :] == forbid_cnt[:, None])
    return torch.where(sel, w[:, None], forbid_hashes), torch.where(ins, forbid_cnt + 1, forbid_cnt)


def _commit_forbid_ssa(
    m_c: torch.Tensor,
    fm_c: torch.Tensor,
    w_c: torch.Tensor,
    has_comma: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    idx8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_conj = (w_c == HASH_AND) | (w_c == HASH_OR)
    is_3 = fm_c == 3
    forbid_hashes, forbid_cnt = _push_forbid_ssa(m_c & is_3 & (~is_conj), w_c, forbid_hashes, forbid_cnt, idx8)
    nxt_3 = torch.where(has_comma | is_conj, 2, 4)
    nxt_5 = torch.where(is_conj, 2, 0)
    nxt = torch.where(is_3, nxt_3, nxt_5)
    return torch.where(m_c, nxt, fm_c), forbid_hashes, forbid_cnt


def flush_prompt_captures_ssa(
    m: torch.Tensor,
    p_forbid_mode: torch.Tensor,
    p_cur_word_hash: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    p_ban_letter_mode: torch.Tensor,
    p_letter_hash: torch.Tensor,
    p_letter_mask_acc: torch.Tensor,
    dyn_ban_letter_mask: torch.Tensor,
    idx8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    fl_fw = m & (p_forbid_mode == 3) & (p_cur_word_hash > 0) & (p_cur_word_hash != HASH_AND) & (p_cur_word_hash != HASH_OR)
    forbid_hashes, forbid_cnt = _push_forbid_ssa(fl_fw, p_cur_word_hash, forbid_hashes, forbid_cnt, idx8)
    p_forbid_mode = torch.where(m, 0, p_forbid_mode)
    p_cur_word_hash = torch.where(m, 0, p_cur_word_hash)

    sh = (p_letter_hash - 1).clamp(0, 25)
    bit = torch.bitwise_left_shift(torch.ones_like(sh), sh)
    ok_l = m & (p_ban_letter_mode == 3) & (p_letter_hash >= 1) & (p_letter_hash <= 26) & (p_letter_mask_acc == bit)
    dyn_ban_letter_mask = torch.where(ok_l, dyn_ban_letter_mask | bit, dyn_ban_letter_mask)
    p_ban_letter_mode = torch.where(m, 0, p_ban_letter_mode)
    p_letter_hash = torch.where(m, 0, p_letter_hash)
    p_letter_mask_acc = torch.where(m, 0, p_letter_mask_acc)
    return (
        p_forbid_mode,
        p_cur_word_hash,
        forbid_hashes,
        forbid_cnt,
        p_ban_letter_mode,
        p_letter_hash,
        p_letter_mask_acc,
        dyn_ban_letter_mask,
    )


def step_ifeval_prompt_ssa(
    in_p: torch.Tensor,
    row: torch.Tensor,
    ic: torch.Tensor,
    tbits_tok: torch.Tensor,
    p_latch_st: torch.Tensor,
    p_int_st: torch.Tensor,
    p_dig_acc: torch.Tensor,
    last_prompt_int: torch.Tensor,
    latch_flags: torch.Tensor,
    dyn_min_w: torch.Tensor,
    dyn_max_w: torch.Tensor,
    dyn_min_s: torch.Tensor,
    dyn_max_s: torch.Tensor,
    dyn_min_p: torch.Tensor,
    dyn_max_p: torch.Tensor,
    dyn_star_p: torch.Tensor,
    dyn_cand_sec: torch.Tensor,
    dyn_min_b: torch.Tensor,
    dyn_max_b: torch.Tensor,
    dyn_min_h: torch.Tensor,
    dyn_min_ph: torch.Tensor,
    dyn_min_cap: torch.Tensor,
    dyn_max_cap: torch.Tensor,
    dyn_ban_let: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    p_layout_st: torch.Tensor,
    p_word_idx: torch.Tensor,
    p_num_word_idx: torch.Tensor,
    p_cmp_kind: torch.Tensor,
    in_cap_cls: torch.Tensor,
    in_hl_cls: torch.Tensor,
    p_fm: torch.Tensor,
    p_cwh: torch.Tensor,
    p_lm: torch.Tensor,
    p_lh: torch.Tensor,
    p_lma: torch.Tensor,
    idx8: torch.Tensor,
    layout_deltas: torch.Tensor,
    layout_next_state: torch.Tensor,
    alu_pow10: torch.Tensor,
    prompt_int_act: torch.Tensor,
    prompt_latch_rule_hits: torch.Tensor,
    prompt_latch_next_state: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    amask = ic[:, 4]
    packed_la = ic[:, 5]
    lmul = packed_la & 0x7FFF
    ladd = (packed_la >> 15) & 0x7FFF
    thash = (ic[:, 1] >> 15) & 0x7FFF
    pi_cls = ic[:, 3] & 0x7FFF
    pl_cls = (ic[:, 3] >> 15) & 0x7FFF
    starts_a = (tbits_tok & 256) != 0
    ends_a = (tbits_tok & 512) != 0
    has_comma = (tbits_tok & 1) != 0
    clause_end = (tbits_tok & 2048) != 0

    # 1. Step forbidden-word LL(1) list capture:
    af = in_p & (p_fm != 0)
    f1 = af & (p_fm == 1)
    f1_ret = f1 & starts_a
    f1_ns = f1 & (~starts_a)
    f1_ne = f1_ret & (~ends_a)
    fm = torch.where(f1_ns, 2, torch.where(f1_ne, torch.where(clause_end, 0, 2), p_fm))
    cwh = torch.where(f1_ns | f1_ne, 0, p_cwh)
    f1_th = f1_ne & (thash > 0) & (fm == 2)
    fm = torch.where(f1_th, 3, fm)
    cwh = torch.where(f1_th, thash, cwh)

    af2 = af & (~f1_ret)
    fl_bnd = af2 & ((fm == 3) | (fm == 5)) & (~starts_a)
    fm, forbid_hashes, forbid_cnt = _commit_forbid_ssa(fl_bnd, fm, cwh, torch.zeros_like(has_comma), forbid_hashes, forbid_cnt, idx8)
    cwh = torch.where(fl_bnd, 0, cwh)
    fm = torch.where(af2 & (fm == 4) & has_comma, 2, fm)

    has_la = af2 & (fm != 0) & (ladd > 0)
    cont_a = ((fm == 3) | (fm == 5)) & starts_a
    w_mode = torch.where(cont_a, fm, torch.where(fm == 2, 3, 5))
    comb = torch.where(cont_a, (cwh * lmul + ladd) % WORD_HASH_MOD, ladd)
    fin_w = has_la & ((thash > 0) | (~ends_a))
    keep_w = has_la & (~fin_w)
    fm_fin, forbid_hashes, forbid_cnt = _commit_forbid_ssa(fin_w, w_mode, comb, has_comma, forbid_hashes, forbid_cnt, idx8)
    fm = torch.where(fin_w, fm_fin, torch.where(keep_w, w_mode, fm))
    cwh = torch.where(fin_w, 0, torch.where(keep_w, comb, cwh))
    has_th = fin_w & (fm != 0) & (thash > 0)
    t_mode = torch.where(fm == 2, 3, 5)
    th_end = has_th & ends_a
    th_fin = has_th & (~ends_a)
    fm_th, forbid_hashes, forbid_cnt = _commit_forbid_ssa(th_fin, t_mode, thash, torch.zeros_like(has_comma), forbid_hashes, forbid_cnt, idx8)
    fm = torch.where(th_end, t_mode, torch.where(th_fin, fm_th, fm))
    cwh = torch.where(th_end, thash, cwh)

    ce_f = af2 & clause_end
    ce_f3 = ce_f & (fm == 3) & (cwh > 0)
    _, forbid_hashes, forbid_cnt = _commit_forbid_ssa(ce_f3, torch.full_like(fm, 3), cwh, torch.zeros_like(has_comma), forbid_hashes, forbid_cnt, idx8)
    fm = torch.where(ce_f, 0, fm)
    cwh = torch.where(ce_f, 0, cwh)
    p_fm = torch.where(in_p, fm, p_fm)
    p_cwh = torch.where(in_p, cwh, p_cwh)

    # 2. Step single-letter zero-frequency capture:
    al = in_p & (p_lm != 0)
    l1 = al & (p_lm == 1)
    l1_ret = l1 & starts_a
    l1_ns = l1 & (~starts_a)
    l1_ne = l1_ret & (~ends_a)
    lm = torch.where(l1_ns, 2, torch.where(l1_ne, torch.where(clause_end, 0, 2), p_lm))
    lh = torch.where(l1_ns | l1_ne, 0, p_lh)
    lma = torch.where(l1_ns | l1_ne, 0, p_lma)

    al2 = al & (~l1_ret)
    lbnd = al2 & (lm == 3) & (~starts_a)
    b_sh = (lh - 1).clamp(0, 25)
    b_bit = torch.bitwise_left_shift(torch.ones_like(b_sh), b_sh)
    dyn_ban_let = torch.where(lbnd & (lh >= 1) & (lh <= 26) & (lma == b_bit), dyn_ban_let | b_bit, dyn_ban_let)
    lm = torch.where(lbnd, 0, lm)

    lla = al2 & (lm != 0) & (ladd > 0)
    lcont = (lm == 3) & starts_a
    nh = torch.where(lcont, (lh * lmul + ladd) % WORD_HASH_MOD, ladd)
    nm = torch.where(lcont, lma | amask, amask)
    lfin = lla & ((~ends_a) | (thash > 0))
    lkeep = lla & (~lfin)
    n_sh = (nh - 1).clamp(0, 25)
    n_bit = torch.bitwise_left_shift(torch.ones_like(n_sh), n_sh)
    ok_lf = lfin & (thash == 0) & (nh >= 1) & (nh <= 26) & (nm == n_bit)
    dyn_ban_let = torch.where(ok_lf, dyn_ban_let | n_bit, dyn_ban_let)
    lm = torch.where(lfin, 0, torch.where(lkeep, 3, lm))
    lh = torch.where(lkeep, nh, lh)
    lma = torch.where(lkeep, nm, lma)

    lce = al2 & clause_end & (lm != 0)
    c_sh = (lh - 1).clamp(0, 25)
    c_bit = torch.bitwise_left_shift(torch.ones_like(c_sh), c_sh)
    dyn_ban_let = torch.where(lce & (lm == 3) & (lh >= 1) & (lh <= 26) & (lma == c_bit), dyn_ban_let | c_bit, dyn_ban_let)
    lm = torch.where(lce, 0, lm)
    p_lm = torch.where(in_p, lm, p_lm)
    p_lh = torch.where(in_p, lh, p_lh)
    p_lma = torch.where(in_p, lma, p_lma)

    # 3. Step prompt word index & integer parser:
    pl_lcls = row[:, 22]
    d_pwords = layout_deltas[p_layout_st, pl_lcls, 0]
    p_layout_st = torch.where(in_p, layout_next_state[p_layout_st, pl_lcls], p_layout_st)
    p_word_idx = torch.where(in_p, p_word_idx + d_pwords, p_word_idx)

    ia = prompt_int_act[p_int_st, pi_cls]
    pd = row[:, 19] > 0
    fd = (row[:, 18] != 0) | (p_int_st == 0)
    cd = (row[:, 18] == 0) & (p_int_st == 1)
    cv = (p_dig_acc * alu_pow10[row[:, 19].clamp(0, 4)] + row[:, 20]).clamp(0, 99999)
    nst = torch.where(pd, torch.where(fd | cd, 1, 2), ia[:, 0])
    upd_num = in_p & torch.where(pd, fd | cd, ia[:, 3] >= 0)
    last_prompt_int = torch.where(
        upd_num,
        torch.where(pd, torch.where(fd, row[:, 20], cv), (p_dig_acc * ia[:, 3] + ia[:, 4]).clamp(0, 99999)),
        last_prompt_int,
    )
    p_num_word_idx = torch.where(upd_num, torch.where(pd, p_word_idx, p_word_idx - d_pwords), p_num_word_idx)
    p_dig_acc = torch.where(
        in_p,
        torch.where(pd, torch.where(fd, row[:, 20], torch.where(cd, cv, 0)), (p_dig_acc * ia[:, 1] + ia[:, 2]).clamp(0, 99999)),
        p_dig_acc,
    )
    p_int_st = torch.where(in_p, nst, p_int_st)

    # 4. Step prompt rule-latch Mealy & apply factored hits:
    hits = prompt_latch_rule_hits[p_latch_st, pl_cls]
    p_latch_st = torch.where(in_p, prompt_latch_next_state[p_latch_st, pl_cls], p_latch_st)
    h = lambda bit_idx: in_p & ((hits & (1 << bit_idx)) != 0)

    latch_flags = torch.where(h(0), latch_flags | 1, latch_flags)
    latch_flags = torch.where(h(1), (latch_flags & (~4)) | 2, latch_flags)
    latch_flags = torch.where(h(2) & (in_cap_cls == 0), (latch_flags & (~2)) | 4, latch_flags)
    latch_flags = torch.where(h(11), latch_flags & (~4), latch_flags)
    in_cap_cls = torch.where(h(11), 1, in_cap_cls)
    in_hl_cls = torch.where(h(30), 1, in_hl_cls)
    latch_flags = torch.where(h(3), (latch_flags & (~32)) | 8, latch_flags)
    latch_flags = torch.where(h(4), latch_flags | 16, latch_flags)
    latch_flags = torch.where(h(5), latch_flags | (16 | 256), latch_flags)
    latch_flags = torch.where(h(6), (latch_flags & (~8)) | 32, latch_flags)
    latch_flags = torch.where(h(7), latch_flags | 64, latch_flags)
    latch_flags = torch.where(h(8), (latch_flags & (~512)) | 128, latch_flags)
    dyn_star_p = torch.where(h(8), 0, dyn_star_p)

    sp_hit = h(9) & ((latch_flags & 128) == 0)
    latch_flags = torch.where(sp_hit, latch_flags | 512, latch_flags)
    sp_cand = torch.where(dyn_min_p > 0, dyn_min_p, dyn_cand_sec)
    sp_set = sp_hit & (sp_cand > 0)
    dyn_star_p = torch.where(sp_set, sp_cand, dyn_star_p)
    dyn_min_p = torch.where(sp_set, 0, dyn_min_p)

    latch_flags = torch.where(h(10), latch_flags | 1024, latch_flags)
    dyn_max_p = torch.where(h(10) & (dyn_min_p > 0), dyn_min_p, dyn_max_p)

    init_m = torch.where(ends_a, 1, 2)
    p_fm = torch.where(h(12), init_m, p_fm)
    p_cwh = torch.where(h(12), 0, p_cwh)
    p_lm = torch.where(h(13), init_m, p_lm)
    p_lh = torch.where(h(13), 0, p_lh)
    p_lma = torch.where(h(13), 0, p_lma)
    in_cap_cls = torch.where(h(13), 0, in_cap_cls)

    for c_bit, c_val in ((14, 1), (15, 2), (16, 3), (17, 4), (18, 5)):
        p_cmp_kind = torch.where(h(c_bit), c_val, p_cmp_kind)

    n = last_prompt_int
    np = n > 0
    n1 = (n + 1).clamp(max=99999)
    nm1_1 = (n - 1).clamp(min=1)
    nc1 = n.clamp(min=1)
    dist = p_word_idx - p_num_word_idx
    d4 = np & (dist <= 4)
    d3 = np & (dist <= 3)
    cmp = p_cmp_kind

    pgw, plw, pls = h(27) & d4, h(28) & d4, h(29) & d4
    dyn_min_w = torch.where(pgw, torch.maximum(dyn_min_w, n), dyn_min_w)
    dyn_max_w = torch.where(plw, _min_pos(dyn_max_w, nc1), dyn_max_w)
    dyn_max_s = torch.where(pls, _min_pos(dyn_max_s, nc1), dyn_max_s)
    p_cmp_kind = torch.where(pgw | plw | pls, 0, p_cmp_kind)

    uhl = h(24) & d4
    dyn_min_h = torch.where(uhl, torch.maximum(dyn_min_h, n), dyn_min_h)
    dyn_cand_sec = torch.where(uhl & (dyn_cand_sec == n) & ((latch_flags & 512) == 0), 0, dyn_cand_sec)
    in_hl_cls = torch.where(uhl, 0, in_hl_cls)
    p_cmp_kind = torch.where(uhl, 0, p_cmp_kind)
    cmp = p_cmp_kind

    uw = h(19) & d3 & (cmp != 0)
    dyn_min_w = torch.where(uw & ((cmp == 1) | (cmp >= 5)), torch.maximum(dyn_min_w, n), torch.where(uw & (cmp == 2), torch.maximum(dyn_min_w, n1), dyn_min_w))
    dyn_max_w = torch.where(uw & (cmp == 3), _min_pos(dyn_max_w, nm1_1), torch.where(uw & (cmp >= 4), _min_pos(dyn_max_w, nc1), dyn_max_w))
    p_cmp_kind = torch.where(uw, 0, p_cmp_kind)
    cmp = p_cmp_kind

    us = h(20) & d3
    dyn_min_s = torch.where(us & (cmp == 2), torch.maximum(dyn_min_s, n1), torch.where(us & ((cmp != 3) & (cmp != 4)), torch.maximum(dyn_min_s, n), dyn_min_s))
    dyn_max_s = torch.where(us & (cmp == 3), _min_pos(dyn_max_s, nm1_1), torch.where(us & ((cmp == 4) | (cmp == 5)), _min_pos(dyn_max_s, nc1), dyn_max_s))
    p_cmp_kind = torch.where(us, 0, p_cmp_kind)
    cmp = p_cmp_kind

    up = h(21) & d3
    up_star = up & ((latch_flags & 512) != 0)
    up_nl = up & (~up_star)
    dyn_star_p = torch.where(up_star, torch.maximum(dyn_star_p, n), dyn_star_p)
    dyn_min_p = torch.where(up_nl, torch.maximum(dyn_min_p, n), dyn_min_p)
    dyn_max_p = torch.where(up_nl & ((latch_flags & 1024) != 0), dyn_min_p, dyn_max_p)
    p_cmp_kind = torch.where(up, 0, p_cmp_kind)
    cmp = p_cmp_kind

    usec = h(22) & d3
    usec_hl = usec & (in_hl_cls != 0)
    usec_c = usec & (~usec_hl) & (dyn_cand_sec == 0)
    dyn_min_h = torch.where(usec_hl, torch.maximum(dyn_min_h, n), dyn_min_h)
    in_hl_cls = torch.where(usec_hl, 0, in_hl_cls)
    dyn_cand_sec = torch.where(usec_c, n, dyn_cand_sec)
    dyn_star_p = torch.where(usec_c & ((latch_flags & 512) != 0) & (dyn_star_p == 0), n, dyn_star_p)
    p_cmp_kind = torch.where(usec, 0, p_cmp_kind)
    cmp = p_cmp_kind

    ub = h(23) & d3
    dyn_min_b = torch.where(ub, torch.maximum(dyn_min_b, n), dyn_min_b)
    dyn_max_b = torch.where(ub & (cmp != 1) & (cmp != 2), _min_pos(dyn_max_b, n), dyn_max_b)
    p_cmp_kind = torch.where(ub, 0, p_cmp_kind)
    cmp = p_cmp_kind

    uph = h(25) & d3
    dyn_min_ph = torch.where(uph, torch.maximum(dyn_min_ph, n), dyn_min_ph)
    p_cmp_kind = torch.where(uph, 0, p_cmp_kind)
    cmp = p_cmp_kind

    ut = h(26) & d3 & (in_cap_cls != 0)
    dyn_min_cap = torch.where(ut & ((cmp == 1) | (cmp == 5)), torch.maximum(dyn_min_cap, n), torch.where(ut & (cmp == 2), torch.maximum(dyn_min_cap, n1), dyn_min_cap))
    ut_lt = ut & (cmp == 3)
    latch_flags = torch.where(ut_lt & (n <= 1), latch_flags | 2, latch_flags)
    dyn_max_cap = torch.where(ut_lt & (n > 1), _min_pos(dyn_max_cap, n - 1), torch.where(ut & (cmp == 4), _min_pos(dyn_max_cap, nc1), dyn_max_cap))
    in_cap_cls = torch.where(ut, 0, in_cap_cls)
    p_cmp_kind = torch.where(ut, 0, p_cmp_kind)

    ce_end = in_p & clause_end
    p_cmp_kind = torch.where(ce_end, 0, p_cmp_kind)
    p_num_word_idx = torch.where(ce_end, -100, p_num_word_idx)
    in_cap_cls = torch.where(ce_end, 0, in_cap_cls)
    in_hl_cls = torch.where(ce_end, 0, in_hl_cls)

    return (
        p_latch_st, p_int_st, p_dig_acc, last_prompt_int, latch_flags,
        dyn_min_w, dyn_max_w, dyn_min_s, dyn_max_s, dyn_min_p, dyn_max_p, dyn_star_p, dyn_cand_sec,
        dyn_min_b, dyn_max_b, dyn_min_h, dyn_min_ph, dyn_min_cap, dyn_max_cap, dyn_ban_let,
        forbid_hashes, forbid_cnt, p_layout_st, p_word_idx, p_num_word_idx, p_cmp_kind,
        in_cap_cls, in_hl_cls, p_fm, p_cwh, p_lm, p_lh, p_lma,
    )


def eval_ifeval_cmask_ssa(
    in_a: torch.Tensor,
    post_dg: torch.Tensor,
    emit_act: torch.Tensor,
    emit_tok: torch.Tensor,
    layout_state: torch.Tensor,
    struct_state: torch.Tensor,
    aux_state: torch.Tensor,
    json_state: torch.Tensor,
    counters: torch.Tensor,
    kw_counters: torch.Tensor,
    latch_flags: torch.Tensor,
    dyn_min_w: torch.Tensor,
    dyn_max_w: torch.Tensor,
    dyn_min_s: torch.Tensor,
    dyn_max_s: torch.Tensor,
    dyn_min_p: torch.Tensor,
    dyn_max_p: torch.Tensor,
    dyn_star_p: torch.Tensor,
    dyn_min_b: torch.Tensor,
    dyn_max_b: torch.Tensor,
    dyn_min_h: torch.Tensor,
    dyn_min_ph: torch.Tensor,
    dyn_min_cap: torch.Tensor,
    dyn_max_cap: torch.Tensor,
    dyn_ban_let: torch.Tensor,
    cur_wh: torch.Tensor,
    forbid_hashes: torch.Tensor,
    static_fb: int,
    min_w_cfg: int,
    has_static_mw: bool,
    static_mw: int,
    min_s_cfg: int,
    req_cq: bool,
    req_ps: bool,
    has_min_kw: bool,
    min_kw: torch.Tensor,
    json_inv_st: int,
    tbl: dict[str, torch.Tensor],
) -> torch.Tensor:
    lf = latch_flags
    wq, epps = (lf & 8) != 0, (lf & 256) != 0
    eps, ej, et, e2 = ((lf & 16) != 0) | req_ps, (lf & 32) != 0, (lf & 64) != 0, (lf & 128) != 0
    ecq = req_cq
    eff_star_p = torch.where(e2, 0, dyn_star_p)

    eff_min_w = dyn_min_w.clamp(min=min_w_cfg)
    eff_min_s = dyn_min_s.clamp(min=min_s_cfg)
    l_flags = tbl["layout_state_flags"][layout_state]
    st_flags = tbl["struct_state_flags"][struct_state]
    has_txt_star = (st_flags & 1) != 0
    aux_sb = tbl["aux_stop_bonuses"][aux_state]
    ps_b, pps_b, cap_b, last_q = aux_sb[:, 0], aux_sb[:, 1], aux_sb[:, 2], aux_sb[:, 3] != 0

    q = counters[:, 5]
    cur_w, cur_s, cur_p, cur_b = counters[:, 0], counters[:, 1], counters[:, 2], counters[:, 3]
    cur_sd, cur_cap = counters[:, 12], counters[:, 16]

    ps_tot = counters[:, 6] + counters[:, 13] + counters[:, 14] + ps_b + pps_b
    kw_blk = (kw_counters[:, : min_kw.shape[0]] < min_kw[None, :]).any(-1) if has_min_kw else torch.zeros_like(in_a)
    need_txt = (
        (epps & ((counters[:, 14] + pps_b) <= 0))
        | (eps & (~epps) & (ps_tot <= 0))
        | ((eff_min_w > 0) & (cur_w < eff_min_w))
        | ((eff_min_s > 0) & ((cur_s + tbl["layout_stop_sentence_bonus"][layout_state]) < eff_min_s))
        | ((dyn_min_p > 0) & (cur_p < dyn_min_p))
        | ((eff_star_p > 0) & (((cur_sd + has_txt_star.long()) < eff_star_p) | (~has_txt_star)))
        | ((dyn_min_b > 0) & (cur_b < dyn_min_b))
        | ((dyn_min_h > 0) & (counters[:, 9] < dyn_min_h))
        | ((dyn_min_ph > 0) & (counters[:, 15] < dyn_min_ph))
        | ((dyn_min_cap > 0) & ((cur_cap + cap_b) < dyn_min_cap))
        | (et & (counters[:, 10] < 1))
        | (e2 & (counters[:, 11] != 1))
        | kw_blk
    )
    q_unsat = (ecq & ((q & 1) != 0)) | (wq & ((q < 2) | (~last_q)))
    j_unsat = ej & (tbl["json_valid_stop"][json_state] == 0)
    blk = need_txt | q_unsat | j_unsat

    eff_max_s = torch.maximum(dyn_max_s, eff_min_s)
    hold_sent_punct = (dyn_max_s > 0) & ((l_flags & 1) != 0) & ((cur_s + 1) >= eff_max_s) & (cur_w < eff_min_w)
    has_bul_rule = (dyn_min_b > 0) | (dyn_max_b > 0)
    after_bul = has_bul_rule & ((l_flags & 2) != 0)
    at_bul_mark = has_bul_rule & ((l_flags & 4) != 0)

    raw_fb = (
        torch.full((in_a.shape[0],), static_fb, device=in_a.device, dtype=torch.long)
        | torch.where((lf & 1) != 0, 1, 0)
        | torch.where((lf & 2) != 0, 8, 0)
        | torch.where((lf & 4) != 0, 16, 0)
        | torch.where(blk, 4, 0)
        | torch.where(post_dg, 32, 0)
        | torch.where(after_bul, 64, 0)
        | torch.where(hold_sent_punct, 128, 0)
        | torch.where(at_bul_mark, 4096, 0)
    )
    fb = torch.where(in_a, raw_fb, 0)
    tbits = tbl["tok_constraint_bits"]
    lcls = tbl["lexer_table"][:, 22]
    icls = tbl["tok_ifeval_cls"]
    cmask = (tbits[None, :] & fb[:, None]) == 0

    ld_lane = tbl["layout_deltas"][layout_state]
    ln_lane = tbl["layout_next_state"][layout_state]
    has_mw = in_a & ((dyn_max_w > 0) | has_static_mw)
    smw = torch.full_like(dyn_max_w, static_mw)
    raw_mw = torch.where((dyn_max_w > 0) & has_static_mw, torch.minimum(dyn_max_w, smw), torch.where(dyn_max_w > 0, dyn_max_w, smw))
    wd = ld_lane[:, :, 0]
    ok_w_cls = (~has_mw[:, None]) | (wd <= 0) | ((cur_w[:, None] + wd) <= torch.maximum(raw_mw, eff_min_w)[:, None])

    has_ms = in_a & (dyn_max_s > 0) & ((~need_txt) | (cur_s < eff_max_s))
    sd = ld_lane[:, :, 1]
    nxt_open = (tbl["layout_state_flags"][ln_lane] & 1) != 0
    ok_s_cls = (~has_ms[:, None]) | ((sd <= 0) & (~nxt_open)) | ((cur_s[:, None] + sd + nxt_open.long()) <= eff_max_s[:, None])

    eff_max_p = torch.maximum(dyn_max_p, dyn_min_p)
    has_mp = in_a & (dyn_max_p > 0) & ((~need_txt) | (cur_p < eff_max_p))
    pd_l = ld_lane[:, :, 2]
    ok_p_cls = (~has_mp[:, None]) | (pd_l <= 0) | ((cur_p[:, None] + pd_l) <= eff_max_p[:, None])

    has_mb = in_a & (dyn_max_b > 0)
    bd = ld_lane[:, :, 3]
    ok_b_cls = (~has_mb[:, None]) | (bd <= 0) | ((cur_b[:, None] + bd) <= torch.maximum(dyn_max_b, dyn_min_b)[:, None])

    cmask = cmask & (ok_w_cls & ok_s_cls & ok_p_cls & ok_b_cls)[:, lcls]

    st_cls_v = icls[:, 0] & 0x7FFF
    a_cls_v = (icls[:, 0] >> 15) & 0x7FFF
    j_cls_v = icls[:, 1] & 0x7FFF
    thash_v = (icls[:, 1] >> 15) & 0x7FFF
    amask_v = icls[:, 4]
    lmul_v = icls[:, 5] & 0x7FFF
    ladd_v = (icls[:, 5] >> 15) & 0x7FFF
    is_stop_v = (tbits & 4) != 0

    eff_max_cap = torch.maximum(dyn_max_cap, dyn_min_cap)
    has_mc = in_a & (dyn_max_cap > 0)
    ad_cap = tbl["aux_deltas"][aux_state, :, 3]
    an_lane = tbl["aux_next_state"][aux_state]
    nxt_cb = tbl["aux_stop_bonuses"][:, 2][an_lane]
    ok_cap_cls = (~has_mc[:, None]) | ((ad_cap <= 0) & (nxt_cb <= cap_b[:, None])) | ((cur_cap[:, None] + ad_cap + nxt_cb) <= eff_max_cap[:, None])
    cmask = cmask & (is_stop_v[None, :] | ok_cap_cls[:, a_cls_v])

    sd_lane = tbl["struct_deltas"][struct_state]
    sn_lane = tbl["struct_next_state"][struct_state]
    nxt_ge3 = (tbl["struct_state_flags"][sn_lane] & 2) != 0
    ban_2sep = in_a & e2 & (counters[:, 11] >= 1)
    ban_xstar = in_a & (eff_star_p > 0) & (cur_sd >= (eff_star_p - 1)) & has_txt_star
    ok_st_cls = ((~ban_2sep[:, None]) | (sd_lane[:, :, 2] <= 0)) & ((~ban_xstar[:, None]) | ((sd_lane[:, :, 3] <= 0) & (~nxt_ge3)))
    cmask = cmask & ok_st_cls[:, st_cls_v]

    ok_js_cls = tbl["json_next_state"][json_state] != json_inv_st
    need_js = (in_a & ej & (json_state != json_inv_st))[:, None] & (~is_stop_v)[None, :]
    cmask = cmask & ((~need_js) | ok_js_cls[:, j_cls_v])

    eff_bl = torch.where(in_a, dyn_ban_let, 0)
    cmask = cmask & ((amask_v[None, :] & eff_bl[:, None]) == 0)

    starts_a_v = (tbits & 256) != 0
    has_la_v = (ladd_v != 0) | (thash_v != 0)
    h1 = torch.where(starts_a_v[None, :] & (cur_wh[:, None] > 0), (cur_wh[:, None] * lmul_v[None, :] + ladd_v[None, :]) % WORD_HASH_MOD, ladd_v[None, :])
    bad_fw = torch.zeros_like(cmask)
    for k in range(MAX_FORBID_WORDS):
        fh = torch.where(in_a, forbid_hashes[:, k], 0)[:, None]
        bad_fw = bad_fw | ((fh > 0) & has_la_v[None, :] & ((h1 == fh) | ((thash_v[None, :] > 0) & (thash_v[None, :] == fh))))
    cmask = cmask & (~bad_fw)

    if cmask.shape[1] > 0:
        cmask = cmask.clone()
        cmask.scatter_(1, emit_tok[:, None], torch.where(emit_act[:, None], torch.ones_like(emit_act[:, None]), cmask.gather(1, emit_tok[:, None])))
    return cmask


def arm_eos_rescue_ssa(
    raw_logits: torch.Tensor,
    alive_mask: torch.Tensor,
    in_assistant: torch.Tensor,
    draining: torch.Tensor,
    layout_state: torch.Tensor,
    struct_state: torch.Tensor,
    aux_state: torch.Tensor,
    counters: torch.Tensor,
    kw_counters: torch.Tensor,
    latch_flags: torch.Tensor,
    dyn_min_w: torch.Tensor,
    dyn_min_s: torch.Tensor,
    dyn_min_p: torch.Tensor,
    dyn_star_p: torch.Tensor,
    dyn_min_b: torch.Tensor,
    dyn_min_h: torch.Tensor,
    dyn_min_ph: torch.Tensor,
    dyn_min_cap: torch.Tensor,
    emit_queue: torch.Tensor,
    emit_len: torch.Tensor,
    emit_pos: torch.Tensor,
    last_emit: torch.Tensor,
    vocab_size: int,
    min_w_cfg: int,
    min_s_cfg: int,
    req_cq: bool,
    req_ps: bool,
    has_min_kw: bool,
    min_kw: torch.Tensor,
    tbl: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lim = min(int(raw_logits.shape[-1]), vocab_size)
    if lim <= 0:
        return emit_queue, emit_len, emit_pos, draining, last_emit
    best_tid = torch.argmax(raw_logits[:, :lim].detach(), dim=-1).to(device=in_assistant.device, dtype=torch.long)
    top_is_stop = (tbl["tok_constraint_bits"][best_tid] & 4) != 0
    cand_lane = alive_mask.to(device=in_assistant.device, dtype=torch.bool) & (in_assistant != 0) & (draining == 0) & top_is_stop

    lf = latch_flags
    eb_up, eb_lo = (lf & 2) != 0, (lf & 4) != 0
    wq, epps = (lf & 8) != 0, (lf & 256) != 0
    eps, ej, et, e2 = ((lf & 16) != 0) | req_ps, (lf & 32) != 0, (lf & 64) != 0, (lf & 128) != 0
    ecq = req_cq

    st_flags = tbl["struct_state_flags"][struct_state]
    has_txt_star = (st_flags & 1) != 0
    aux_sb = tbl["aux_stop_bonuses"][aux_state]
    ps_b, pps_b, cap_b, last_q = aux_sb[:, 0], aux_sb[:, 1], aux_sb[:, 2], aux_sb[:, 3] != 0

    eff_min_w = dyn_min_w.clamp(min=min_w_cfg)
    eff_min_s = dyn_min_s.clamp(min=min_s_cfg)
    s_bonus = tbl["layout_stop_sentence_bonus"][layout_state]
    kw_unsat = (kw_counters[:, : min_kw.shape[0]] < min_kw[None, :]).any(-1) if has_min_kw else torch.zeros_like(cand_lane)
    other_unsat = (
        ((eff_min_w > 0) & (counters[:, 0] < eff_min_w))
        | ((eff_min_s > 0) & ((counters[:, 1] + s_bonus) < eff_min_s))
        | ((dyn_min_p > 0) & (counters[:, 2] < dyn_min_p))
        | ((dyn_star_p > 0) & (((counters[:, 12] + has_txt_star.long()) < dyn_star_p) | (~has_txt_star)))
        | ((dyn_min_cap > 0) & ((counters[:, 16] + cap_b) < dyn_min_cap))
        | (e2 & (counters[:, 11] != 1))
        | kw_unsat
    )
    q = counters[:, 5]
    need_q = ((ecq & ((q & 1) != 0)) | (wq & ((q < 2) | (~last_q)))) & (~other_unsat)

    r_idx = torch.full_like(in_assistant, -1)
    r_idx = torch.where(need_q, 0, r_idx)
    ps_row = torch.where(eb_up & (~eb_lo), 3, 2)
    pps_row = torch.where(eb_up & (~eb_lo), 5, 4)
    ps_tot = counters[:, 6] + counters[:, 13] + counters[:, 14] + ps_b + pps_b
    r_idx = torch.where(eps & (~epps) & (ps_tot <= 0), ps_row, r_idx)
    r_idx = torch.where(epps & ((counters[:, 14] + pps_b) <= 0), pps_row, r_idx)
    r_idx = torch.where((dyn_min_h > 0) & (counters[:, 9] < dyn_min_h), 10, r_idx)
    r_idx = torch.where((dyn_min_ph > 0) & (counters[:, 15] < dyn_min_ph), 9, r_idx)
    r_idx = torch.where((dyn_min_b > 0) & (counters[:, 3] < dyn_min_b), 8, r_idx)
    r_idx = torch.where(et & (counters[:, 10] < 1), 11, r_idx)
    r_idx = torch.where((dyn_star_p > 0) & (~e2) & has_txt_star & ((counters[:, 12] + 1) < dyn_star_p), 7, r_idx)
    r_idx = torch.where(e2 & (counters[:, 11] == 0), 6, r_idx)
    r_idx = torch.where(ej, -1, r_idx)

    do_arm = cand_lane & (r_idx >= 0)
    prow = tbl["ifeval_emit_prefixes"][r_idx.clamp(0, tbl["ifeval_emit_prefixes"].shape[0] - 1)]
    plen = torch.where(do_arm, prow[:, 0].clamp(0, 4), 0)
    act_p = plen > 0
    emit_queue = torch.cat([torch.where(act_p[:, None], prow[:, 1:5], emit_queue[:, :4]), emit_queue[:, 4:]], -1)
    emit_len = torch.where(act_p, plen, emit_len)
    emit_pos = torch.where(act_p, 1, emit_pos)
    draining = torch.where(act_p, 1, draining)
    last_emit = torch.where(act_p, prow[:, 1], last_emit)
    return emit_queue, emit_len, emit_pos, draining, last_emit
