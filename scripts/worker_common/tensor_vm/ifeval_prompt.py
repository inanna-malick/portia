"""Branchless PyTorch SSA kernels for IFEval v4 prompt word/letter/integer captures (`worker_common.tensor_vm.ifeval_prompt`)."""
from __future__ import annotations

import torch

WORD_HASH_MOD = 32_749
MAX_FORBID_WORDS = 16
HASH_AND = 1_251
HASH_OR = 453
HASH_ETC = 4_788

CFLAG_WORD_CNT = 1
CFLAG_SENT_CNT = 2
CFLAG_PER_ITEM = 4
CFLAG_SEPARATE_VERB = 8


def _min_pos(cur: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    return torch.where(cur > 0, torch.minimum(cur, cap), cap)


def _set_v4(v4: torch.Tensor, updates: dict[int, torch.Tensor]) -> torch.Tensor:
    cols = [updates[i] if i in updates else v4[:, i] for i in range(v4.shape[1])]
    return torch.stack(cols, dim=-1)


def _push_forbid_ssa(
    do_push: torch.Tensor,
    w: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    idx_fw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = do_push & (w > 0)
    dup = ((forbid_hashes == w[:, None]) & (idx_fw[None, :] < forbid_cnt[:, None])).any(-1)
    ins = valid & (~dup) & (forbid_cnt < MAX_FORBID_WORDS)
    sel = ins[:, None] & (idx_fw[None, :] == forbid_cnt[:, None])
    return torch.where(sel, w[:, None], forbid_hashes), torch.where(ins, forbid_cnt + 1, forbid_cnt)


def _commit_forbid_ssa(
    m_c: torch.Tensor,
    fm_c: torch.Tensor,
    w_c: torch.Tensor,
    has_comma: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    idx_fw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_conj = (w_c == HASH_AND) | (w_c == HASH_OR)
    is_etc = w_c == HASH_ETC
    is_3 = fm_c == 3
    forbid_hashes, forbid_cnt = _push_forbid_ssa(
        m_c & is_3 & (~is_conj) & (~is_etc), w_c, forbid_hashes, forbid_cnt, idx_fw
    )
    nxt_3 = torch.where(is_etc, 4, torch.where(has_comma | is_conj, 2, 4))
    nxt_5 = torch.where(is_conj, 2, 0)
    nxt = torch.where(is_3, nxt_3, nxt_5)
    return torch.where(m_c, nxt, fm_c), forbid_hashes, forbid_cnt


def _flush_neg_let_ssa(
    m_fl: torch.Tensor,
    let_neg: torch.Tensor,
    let_act: torch.Tensor,
    dyn_ban_let: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sh = (let_act - 1).clamp(0, 25)
    bit = torch.bitwise_left_shift(torch.ones_like(sh), sh)
    do_or = m_fl & (let_neg != 0) & (let_act >= 1) & (let_act <= 26)
    dyn_ban_let = torch.where(do_or, dyn_ban_let | bit, dyn_ban_let)
    return (
        torch.where(m_fl, 0, let_neg),
        torch.where(m_fl, 0, let_act),
        dyn_ban_let,
    )


def _latch_kw_freq_ssa(
    do_m: torch.Tensor,
    w_hash: torch.Tensor,
    min_v: torch.Tensor,
    max_v: torch.Tensor,
    commit_toks: torch.Tensor,
    dyn_kw_hash: torch.Tensor,
    dyn_kw_min: torch.Tensor,
    dyn_kw_max: torch.Tensor,
    p_stlen: torch.Tensor,
    dyn_kw_toks: torch.Tensor,
    tok_constraint_bits: torch.Tensor,
    ifeval_emit_prefixes: torch.Tensor,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ok_kw = do_m & (w_hash > 0) & ((dyn_kw_hash == 0) | (dyn_kw_hash == w_hash))
    dyn_kw_hash = torch.where(ok_kw, w_hash, dyn_kw_hash)
    dyn_kw_min = torch.where(ok_kw & (min_v > 0), torch.maximum(dyn_kw_min, min_v), dyn_kw_min)
    dyn_kw_max = torch.where(ok_kw & (max_v > 0), _min_pos(dyn_kw_max, max_v), dyn_kw_max)

    ok_ct = ok_kw & commit_toks & (min_v > 0) & (p_stlen >= 1) & (p_stlen <= 3)
    t0, t1, t2 = dyn_kw_toks[:, 5], dyn_kw_toks[:, 6], dyn_kw_toks[:, 7]
    in_b0 = (t0 >= 0) & (t0 < vocab_size)
    safe_t0 = torch.where(in_b0, t0, 0)
    has_lead_sp = in_b0 & ((tok_constraint_bits[safe_t0] & (1 << 19)) != 0)
    z0 = torch.zeros_like(t0)
    row_lead = torch.stack(
        [p_stlen, t0, torch.where(p_stlen >= 2, t1, z0), torch.where(p_stlen >= 3, t2, z0), z0],
        dim=-1,
    )
    if ifeval_emit_prefixes.shape[0] >= 14:
        sp_ok = (ifeval_emit_prefixes[13, 0] == 1).expand_as(ok_ct)
        sp_tid = ifeval_emit_prefixes[13, 1].expand_as(t0)
    else:
        sp_ok = torch.zeros_like(ok_ct)
        sp_tid = z0
    row_sp = torch.stack(
        [p_stlen + 1, sp_tid, t0, torch.where(p_stlen >= 2, t1, z0), torch.where(p_stlen >= 3, t2, z0)],
        dim=-1,
    )
    upd_lead = ok_ct & has_lead_sp
    upd_sp = ok_ct & (~has_lead_sp) & sp_ok
    head5 = torch.where(upd_lead[:, None], row_lead, torch.where(upd_sp[:, None], row_sp, dyn_kw_toks[:, :5]))
    dyn_kw_toks = torch.cat([head5, dyn_kw_toks[:, 5:]], dim=-1)
    return dyn_kw_hash, dyn_kw_min, dyn_kw_max, dyn_kw_toks


def flush_prompt_captures_ssa(
    m: torch.Tensor,
    latch_flags: torch.Tensor,
    dyn_star_p: torch.Tensor,
    p_forbid_mode: torch.Tensor,
    p_cur_word_hash: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    p_ban_letter_mode: torch.Tensor,
    p_letter_hash: torch.Tensor,
    p_letter_mask_acc: torch.Tensor,
    dyn_ban_letter_mask: torch.Tensor,
    v4_regs: torch.Tensor,
    idx_fw: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    fl_fw = (
        m
        & (p_forbid_mode == 3)
        & (p_cur_word_hash > 0)
        & (p_cur_word_hash != HASH_AND)
        & (p_cur_word_hash != HASH_OR)
        & (p_cur_word_hash != HASH_ETC)
    )
    forbid_hashes, forbid_cnt = _push_forbid_ssa(fl_fw, p_cur_word_hash, forbid_hashes, forbid_cnt, idx_fw)
    p_forbid_mode = torch.where(m, 0, p_forbid_mode)
    p_cur_word_hash = torch.where(m, 0, p_cur_word_hash)

    let_neg, let_act = v4_regs[:, 10], v4_regs[:, 11]
    sh = (p_letter_hash - 1).clamp(0, 25)
    bit = torch.bitwise_left_shift(torch.ones_like(sh), sh)
    ok_l3 = m & (p_ban_letter_mode == 3) & (p_letter_hash >= 1) & (p_letter_hash <= 26) & (p_letter_mask_acc == bit)
    let_act = torch.where(ok_l3, p_letter_hash, let_act)
    let_neg, let_act, dyn_ban_letter_mask = _flush_neg_let_ssa(m, let_neg, let_act, dyn_ban_letter_mask)
    p_ban_letter_mode = torch.where(m, 0, p_ban_letter_mode)
    p_letter_hash = torch.where(m, 0, p_letter_hash)
    p_letter_mask_acc = torch.where(m, 0, p_letter_mask_acc)

    p_cflags, p_sdiv = v4_regs[:, 18], v4_regs[:, 19]
    infer_sp = m & ((latch_flags & 512) != 0) & ((latch_flags & 128) == 0) & (dyn_star_p == 0)
    dyn_star_p = torch.where(
        infer_sp & (p_sdiv >= 2),
        p_sdiv + 1,
        torch.where(infer_sp & (p_sdiv == 1) & ((p_cflags & CFLAG_SEPARATE_VERB) != 0), 2, dyn_star_p),
    )

    z = torch.zeros_like(let_neg)
    v4_regs = _set_v4(
        v4_regs,
        {
            10: let_neg,
            11: let_act,
            12: torch.where(m, z, v4_regs[:, 12]),
            13: torch.where(m, z, v4_regs[:, 13]),
            14: torch.where(m, z, v4_regs[:, 14]),
            15: torch.where(m, z, v4_regs[:, 15]),
            16: torch.where(m, z, v4_regs[:, 16]),
            17: torch.where(m, z, v4_regs[:, 17]),
            18: torch.where(m, z, v4_regs[:, 18]),
            19: torch.where(m, z, v4_regs[:, 19]),
            20: torch.where(m, z, v4_regs[:, 20]),
            21: torch.where(m, z, v4_regs[:, 21]),
        },
    )
    return (
        dyn_star_p,
        p_forbid_mode,
        p_cur_word_hash,
        forbid_hashes,
        forbid_cnt,
        p_ban_letter_mode,
        p_letter_hash,
        p_letter_mask_acc,
        dyn_ban_letter_mask,
        v4_regs,
    )


def _step_prompt_captures_ssa(
    in_p: torch.Tensor,
    safe_tids: torch.Tensor,
    row: torch.Tensor,
    ic: torch.Tensor,
    tbits_tok: torch.Tensor,
    struct_state: torch.Tensor,
    p_int_st: torch.Tensor,
    p_dig_acc: torch.Tensor,
    last_prompt_int: torch.Tensor,
    forbid_hashes: torch.Tensor,
    forbid_cnt: torch.Tensor,
    p_layout_st: torch.Tensor,
    p_word_idx: torch.Tensor,
    p_num_word_idx: torch.Tensor,
    p_cmp_kind: torch.Tensor,
    p_fm: torch.Tensor,
    p_cwh: torch.Tensor,
    p_lm: torch.Tensor,
    p_lh: torch.Tensor,
    p_lma: torch.Tensor,
    let_neg: torch.Tensor,
    let_act: torch.Tensor,
    p_sm: torch.Tensor,
    p_sw1: torch.Tensor,
    p_sw2: torch.Tensor,
    p_stlen: torch.Tensor,
    p_rlo: torch.Tensor,
    p_rarm: torch.Tensor,
    p_sdiv: torch.Tensor,
    hits: torch.Tensor,
    dyn_kw_toks: torch.Tensor,
    idx_fw: torch.Tensor,
    layout_deltas: torch.Tensor,
    layout_next_state: torch.Tensor,
    struct_deltas: torch.Tensor,
    struct_next_state: torch.Tensor,
    alu_pow10: torch.Tensor,
    prompt_int_act: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    st_cls = ic[:, 0] & 0x7FFF
    p_sdiv = torch.where(in_p, p_sdiv + struct_deltas[struct_state, st_cls, 3], p_sdiv)
    struct_state = torch.where(in_p, struct_next_state[struct_state, st_cls], struct_state)

    amask = ic[:, 4]
    packed_la = ic[:, 5]
    lmul = packed_la & 0x7FFF
    ladd = (packed_la >> 15) & 0x7FFF
    thash = (ic[:, 1] >> 15) & 0x7FFF
    pi_cls = ic[:, 3] & 0x7FFF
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
    fm, forbid_hashes, forbid_cnt = _commit_forbid_ssa(
        fl_bnd, fm, cwh, torch.zeros_like(has_comma), forbid_hashes, forbid_cnt, idx_fw
    )
    cwh = torch.where(fl_bnd, 0, cwh)
    fm = torch.where(af2 & (fm == 4) & has_comma, 2, fm)

    has_la = af2 & (fm != 0) & (ladd > 0)
    cont_a = ((fm == 3) | (fm == 5)) & starts_a
    w_mode = torch.where(cont_a, fm, torch.where(fm == 2, 3, 5))
    comb = torch.where(cont_a, (cwh * lmul + ladd) % WORD_HASH_MOD, ladd)
    fin_w = has_la & ((thash > 0) | (~ends_a))
    keep_w = has_la & (~fin_w)
    fm_fin, forbid_hashes, forbid_cnt = _commit_forbid_ssa(
        fin_w, w_mode, comb, has_comma, forbid_hashes, forbid_cnt, idx_fw
    )
    fm = torch.where(fin_w, fm_fin, torch.where(keep_w, w_mode, fm))
    cwh = torch.where(fin_w, 0, torch.where(keep_w, comb, cwh))
    has_th = fin_w & (fm != 0) & (thash > 0)
    t_mode = torch.where(fm == 2, 3, 5)
    th_end = has_th & ends_a
    th_fin = has_th & (~ends_a)
    fm_th, forbid_hashes, forbid_cnt = _commit_forbid_ssa(
        th_fin, t_mode, thash, torch.zeros_like(has_comma), forbid_hashes, forbid_cnt, idx_fw
    )
    fm = torch.where(th_end, t_mode, torch.where(th_fin, fm_th, fm))
    cwh = torch.where(th_end, thash, cwh)

    ce_f = af2 & clause_end
    ce_f3 = ce_f & (fm == 3) & (cwh > 0)
    _, forbid_hashes, forbid_cnt = _commit_forbid_ssa(
        ce_f3, torch.full_like(fm, 3), cwh, torch.zeros_like(has_comma), forbid_hashes, forbid_cnt, idx_fw
    )
    fm = torch.where(ce_f, 0, fm)
    cwh = torch.where(ce_f, 0, cwh)
    p_fm = torch.where(in_p, fm, p_fm)
    p_cwh = torch.where(in_p, cwh, p_cwh)

    # 2. Step single-letter target capture:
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
    ok_lb = (lh >= 1) & (lh <= 26) & (lma == b_bit)
    let_act = torch.where(lbnd, torch.where(ok_lb, lh, 0), let_act)
    let_neg = torch.where(lbnd & (~ok_lb), 0, let_neg)
    lm = torch.where(lbnd, 0, lm)

    lla = al2 & (lm != 0) & (ladd > 0)
    lcont = (lm == 3) & starts_a
    nh = torch.where(lcont, (lh * lmul + ladd) % WORD_HASH_MOD, ladd)
    nm = torch.where(lcont, lma | amask, amask)
    lfin = lla & ((~ends_a) | (thash > 0))
    lkeep = lla & (~lfin)
    n_sh = (nh - 1).clamp(0, 25)
    n_bit = torch.bitwise_left_shift(torch.ones_like(n_sh), n_sh)
    ok_lf = (thash == 0) & (nh >= 1) & (nh <= 26) & (nm == n_bit)
    let_act = torch.where(lfin, torch.where(ok_lf, nh, 0), let_act)
    let_neg = torch.where(lfin & (~ok_lf), 0, let_neg)
    lm = torch.where(lfin, 0, torch.where(lkeep, 3, lm))
    lh = torch.where(lkeep, nh, lh)
    lma = torch.where(lkeep, nm, lma)

    lce = al2 & clause_end & (lm != 0)
    c_sh = (lh - 1).clamp(0, 25)
    c_bit = torch.bitwise_left_shift(torch.ones_like(c_sh), c_sh)
    ok_lc = (lm == 3) & (lh >= 1) & (lh <= 26) & (lma == c_bit)
    let_act = torch.where(lce, torch.where(ok_lc, lh, 0), let_act)
    let_neg = torch.where(lce & (~ok_lc), 0, let_neg)
    lm = torch.where(lce, 0, lm)
    p_lm = torch.where(in_p, lm, p_lm)
    p_lh = torch.where(in_p, lh, p_lh)
    p_lma = torch.where(in_p, lma, p_lma)

    # 3. Step subject-word capture:
    asub = in_p & (p_sm != 0) & (p_sm != 7)
    s1 = asub & (p_sm == 1)
    s1_ret = s1 & starts_a
    s1_ns = s1 & (~starts_a)
    s1_ne = s1_ret & (~ends_a)
    sm = torch.where(s1_ns, 2, torch.where(s1_ne, torch.where(clause_end, 0, 2), p_sm))
    s1_th = s1_ne & (thash > 0) & (sm == 2)
    sm = torch.where(s1_th, 3, sm)
    sw1 = torch.where(s1_th, thash, p_sw1)
    sw2 = p_sw2
    stlen = torch.where(s1_th, 99, p_stlen)

    asub2 = asub & (~s1_ret)
    ns_b = asub2 & (~starts_a)
    sm_ns = torch.where(
        sm == 3,
        4,
        torch.where(sm == 8, torch.where(sw2 == HASH_AND, 5, 7), torch.where(sm == 6, 7, sm)),
    )
    sw2 = torch.where(ns_b & (sm == 8), 0, sw2)
    sm = torch.where(ns_b, sm_ns, sm)

    sla = asub2 & (((sm >= 2) & (sm <= 6)) | (sm == 8)) & (ladd > 0)
    b_w1 = sla & ((sm == 2) | ((sm == 3) & starts_a))
    b_and = sla & (~b_w1) & ((sm == 4) | ((sm == 8) & starts_a))
    b_w2 = sla & (~b_w1) & (~b_and) & ((sm == 5) | ((sm == 6) & starts_a))

    comb1 = torch.where((sm == 3) & starts_a, (sw1 * lmul + ladd) % WORD_HASH_MOD, ladd)
    cur_tl = torch.where(sm == 2, 0, stlen)
    ok_tl = b_w1 & (thash == 0) & ends_a & (cur_tl >= 0) & (cur_tl < 3)
    kt5 = torch.where(ok_tl & (cur_tl == 0), safe_tids, dyn_kw_toks[:, 5])
    kt6 = torch.where(ok_tl & (cur_tl == 1), safe_tids, dyn_kw_toks[:, 6])
    kt7 = torch.where(ok_tl & (cur_tl == 2), safe_tids, dyn_kw_toks[:, 7])
    dyn_kw_toks = torch.cat([dyn_kw_toks[:, :5], torch.stack([kt5, kt6, kt7], dim=-1)], dim=-1)
    stlen = torch.where(b_w1, torch.where(ok_tl, cur_tl + 1, 99), stlen)
    sw1 = torch.where(b_w1, comb1, sw1)
    w1_fin = (thash > 0) | (~ends_a)
    sm_w1_th = torch.where(thash == HASH_AND, torch.where(ends_a, 8, 5), 7)
    sw2 = torch.where(b_w1 & (thash == HASH_AND), torch.where(ends_a, HASH_AND, 0), sw2)
    sm_w1 = torch.where(w1_fin, torch.where(thash > 0, sm_w1_th, 4), 3)

    cand_and = torch.where((sm == 8) & starts_a, (sw2 * lmul + ladd) % WORD_HASH_MOD, ladd)
    and_fin = (thash > 0) | (~ends_a)
    is_and = cand_and == HASH_AND
    sw2_and = torch.where(and_fin, torch.where(is_and & (thash > 0), thash, 0), cand_and)
    sm_and = torch.where(
        and_fin, torch.where(is_and, torch.where(thash > 0, torch.where(ends_a, 6, 7), 5), 7), 8
    )
    sw2 = torch.where(b_and, sw2_and, sw2)

    comb2 = torch.where((sm == 6) & starts_a, (sw2 * lmul + ladd) % WORD_HASH_MOD, ladd)
    sw2 = torch.where(b_w2, comb2, sw2)
    sm_w2 = torch.where((thash > 0) | (~ends_a), 7, 6)

    sm = torch.where(b_w1, sm_w1, torch.where(b_and, sm_and, torch.where(b_w2, sm_w2, sm)))
    ce_s8 = asub2 & clause_end & (sm == 8)
    sw2 = torch.where(ce_s8, 0, sw2)
    sm = torch.where(ce_s8, 7, sm)
    p_sm = torch.where(in_p, sm, p_sm)
    p_sw1 = torch.where(in_p, sw1, p_sw1)
    p_sw2 = torch.where(in_p, sw2, p_sw2)
    p_stlen = torch.where(in_p, stlen, p_stlen)

    # 4. Step prompt word index & integer/range parser:
    pl_lcls = row[:, 22]
    d_pwords = layout_deltas[p_layout_st, pl_lcls, 0]
    p_layout_st = torch.where(in_p, layout_next_state[p_layout_st, pl_lcls], p_layout_st)
    p_word_idx = torch.where(in_p, p_word_idx + d_pwords, p_word_idx)

    prev_num_widx = p_num_word_idx
    h_rng = in_p & ((hits & (1 << 41)) != 0) & (last_prompt_int > 0) & (((p_word_idx - d_pwords) - prev_num_widx) <= 1)
    p_rlo = torch.where(h_rng, last_prompt_int, p_rlo)
    p_rarm = torch.where(h_rng, 1, p_rarm)

    ia = prompt_int_act[p_int_st, pi_cls]
    pd = row[:, 19] > 0
    fd = (row[:, 18] != 0) | (p_int_st == 0)
    cd = (row[:, 18] == 0) & (p_int_st == 1)
    cv = (p_dig_acc * alu_pow10[row[:, 19].clamp(0, 4)] + row[:, 20]).clamp(0, 99999)

    m_fd = in_p & pd & fd
    ok_rng_d = (p_rarm != 0) & ((p_word_idx - prev_num_widx) <= 2)
    p_cmp_kind = torch.where(m_fd, torch.where(ok_rng_d, 6, torch.where(p_cmp_kind == 6, 0, p_cmp_kind)), p_cmp_kind)
    p_rlo = torch.where(m_fd & (~ok_rng_d), 0, p_rlo)
    p_rarm = torch.where(m_fd, 0, p_rarm)

    new_widx = p_word_idx - d_pwords
    m_wd = in_p & (~pd) & (ia[:, 3] >= 0) & (p_int_st != 1)
    ok_rng_w = (p_rarm != 0) & ((new_widx - prev_num_widx) <= 2)
    p_cmp_kind = torch.where(m_wd, torch.where(ok_rng_w, 6, torch.where(p_cmp_kind == 6, 0, p_cmp_kind)), p_cmp_kind)
    p_rlo = torch.where(m_wd & (~ok_rng_w), 0, p_rlo)
    p_rarm = torch.where(m_wd, 0, p_rarm)

    nst = torch.where(pd, torch.where(fd | cd, 1, 2), ia[:, 0])
    upd_num = in_p & torch.where(pd, fd | cd, ia[:, 3] >= 0)
    last_prompt_int = torch.where(
        upd_num,
        torch.where(pd, torch.where(fd, row[:, 20], cv), (p_dig_acc * ia[:, 3] + ia[:, 4]).clamp(0, 99999)),
        last_prompt_int,
    )
    p_num_word_idx = torch.where(upd_num, torch.where(pd, p_word_idx, new_widx), p_num_word_idx)
    p_dig_acc = torch.where(
        in_p,
        torch.where(pd, torch.where(fd, row[:, 20], torch.where(cd, cv, 0)), (p_dig_acc * ia[:, 1] + ia[:, 2]).clamp(0, 99999)),
        p_dig_acc,
    )
    p_int_st = torch.where(in_p, nst, p_int_st)

    return (
        struct_state,
        p_int_st,
        p_dig_acc,
        last_prompt_int,
        forbid_hashes,
        forbid_cnt,
        p_layout_st,
        p_word_idx,
        p_num_word_idx,
        p_cmp_kind,
        p_fm,
        p_cwh,
        p_lm,
        p_lh,
        p_lma,
        let_neg,
        let_act,
        p_sm,
        p_sw1,
        p_sw2,
        p_stlen,
        p_rlo,
        p_rarm,
        p_sdiv,
        dyn_kw_toks,
    )
