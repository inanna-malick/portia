"""Branchless PyTorch SSA kernels for 47-rule IFEval v4 prompt latch dispatch (`worker_common.tensor_vm.ifeval_rules`)."""
from __future__ import annotations

import torch

from .ifeval_prompt import (
    CFLAG_PER_ITEM,
    CFLAG_SENT_CNT,
    CFLAG_SEPARATE_VERB,
    CFLAG_WORD_CNT,
    _flush_neg_let_ssa,
    _latch_kw_freq_ssa,
    _min_pos,
    _push_forbid_ssa,
    _set_v4,
    _step_prompt_captures_ssa,
)


def step_ifeval_prompt_ssa(
    in_p: torch.Tensor,
    safe_tids: torch.Tensor,
    row: torch.Tensor,
    ic: torch.Tensor,
    tbits_tok: torch.Tensor,
    struct_state: torch.Tensor,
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
    v4_regs: torch.Tensor,
    dyn_kw_toks: torch.Tensor,
    idx_fw: torch.Tensor,
    vocab_size: int,
    tok_constraint_bits: torch.Tensor,
    layout_deltas: torch.Tensor,
    layout_next_state: torch.Tensor,
    struct_deltas: torch.Tensor,
    struct_next_state: torch.Tensor,
    alu_pow10: torch.Tensor,
    prompt_int_act: torch.Tensor,
    prompt_latch_rule_hits: torch.Tensor,
    prompt_latch_next_state: torch.Tensor,
    ifeval_emit_prefixes: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    dyn_let_idx, dyn_let_min, dyn_let_max = v4_regs[:, 1], v4_regs[:, 2], v4_regs[:, 3]
    dyn_kw_hash, dyn_kw_min, dyn_kw_max = v4_regs[:, 5], v4_regs[:, 6], v4_regs[:, 7]
    let_neg, let_act = v4_regs[:, 10], v4_regs[:, 11]
    p_sm, p_sw1, p_sw2, p_stlen = v4_regs[:, 12], v4_regs[:, 13], v4_regs[:, 14], v4_regs[:, 15]
    p_rlo, p_rarm, p_cflags, p_sdiv = v4_regs[:, 16], v4_regs[:, 17], v4_regs[:, 18], v4_regs[:, 19]
    p_last_wb, p_prev_wb = v4_regs[:, 20], v4_regs[:, 21]

    pl_cls = (ic[:, 3] >> 15) & 0x7FFF
    hits = prompt_latch_rule_hits[p_latch_st, pl_cls]
    p_latch_st = torch.where(in_p, prompt_latch_next_state[p_latch_st, pl_cls], p_latch_st)

    (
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
    ) = _step_prompt_captures_ssa(
        in_p,
        safe_tids,
        row,
        ic,
        tbits_tok,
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
        hits,
        dyn_kw_toks,
        idx_fw,
        layout_deltas,
        layout_next_state,
        struct_deltas,
        struct_next_state,
        alu_pow10,
        prompt_int_act,
    )

    ends_a = (tbits_tok & 512) != 0
    clause_end = (tbits_tok & 2048) != 0
    h = lambda bit_idx: in_p & ((hits & (1 << bit_idx)) != 0)

    latch_flags = torch.where(h(0), latch_flags | 1, latch_flags)
    latch_flags = torch.where(h(1), (latch_flags & (~4)) | 2, latch_flags)
    latch_flags = torch.where(h(2) & (in_cap_cls == 0), (latch_flags & (~2)) | 4, latch_flags)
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

    p_cflags = torch.where(h(42), p_cflags | CFLAG_WORD_CNT, p_cflags)
    p_cflags = torch.where(h(43), p_cflags | CFLAG_SENT_CNT, p_cflags)
    p_cflags = torch.where(h(44), p_cflags | CFLAG_PER_ITEM, p_cflags)
    p_cflags = torch.where(h(46), p_cflags | CFLAG_SEPARATE_VERB, p_cflags)

    init_m = torch.where(ends_a, 1, 2)
    h_fw = h(12)
    h_sw = (~h_fw) & h(32) & (p_fm == 0)
    let_neg, let_act, dyn_ban_let = _flush_neg_let_ssa(h_fw | h_sw, let_neg, let_act, dyn_ban_let)
    p_lm = torch.where(h_fw | h_sw, 0, p_lm)
    p_fm = torch.where(h_fw, init_m, p_fm)
    p_cwh = torch.where(h_fw, 0, p_cwh)
    p_sm = torch.where(h_fw, 0, torch.where(h_sw, init_m, p_sm))
    p_sw1 = torch.where(h_fw | h_sw, 0, p_sw1)
    p_sw2 = torch.where(h_fw | h_sw, 0, p_sw2)
    p_stlen = torch.where(h_fw | h_sw, 0, p_stlen)

    h_bl = h(13)
    h_pl = (~h_bl) & h(31) & (p_lm == 0)
    let_neg, let_act, dyn_ban_let = _flush_neg_let_ssa(h_bl | h_pl, let_neg, let_act, dyn_ban_let)
    p_lm = torch.where(h_bl | h_pl, init_m, p_lm)
    p_lh = torch.where(h_bl | h_pl, 0, p_lh)
    p_lma = torch.where(h_bl | h_pl, 0, p_lma)
    let_neg = torch.where(h_bl, 1, let_neg)
    in_cap_cls = torch.where(h_bl | h_pl, 0, in_cap_cls)
    p_sm = torch.where(h_bl | h_pl, 0, p_sm)
    p_sw1 = torch.where(h_bl | h_pl, 0, p_sw1)
    p_sw2 = torch.where(h_bl | h_pl, 0, p_sw2)
    p_stlen = torch.where(h_bl | h_pl, 0, p_stlen)

    h_sneg = h(33) & (p_sw1 > 0)
    forbid_hashes, forbid_cnt = _push_forbid_ssa(h_sneg, p_sw1, forbid_hashes, forbid_cnt, idx_fw)
    forbid_hashes, forbid_cnt = _push_forbid_ssa(
        h_sneg & (p_sw2 > 0) & (p_sm != 8), p_sw2, forbid_hashes, forbid_cnt, idx_fw
    )
    p_sm = torch.where(h_sneg, 0, p_sm)
    p_sw1 = torch.where(h_sneg, 0, p_sw1)
    p_sw2 = torch.where(h_sneg, 0, p_sw2)
    p_stlen = torch.where(h_sneg, 0, p_stlen)

    for c_bit, c_val in ((14, 1), (15, 2), (16, 3), (17, 4), (18, 5)):
        p_cmp_kind = torch.where(h(c_bit), c_val, p_cmp_kind)

    h_cap = h(11)
    let_neg, let_act, dyn_ban_let = _flush_neg_let_ssa(h_cap, let_neg, let_act, dyn_ban_let)
    latch_flags = torch.where(h_cap, latch_flags & (~4), latch_flags)
    in_cap_cls = torch.where(h_cap, 1, in_cap_cls)
    cap_rb = h_cap & (p_last_wb != 0)
    rb_min = p_last_wb & 0xFFFF
    rb_max = (p_last_wb >> 16) & 0xFFFF
    dyn_min_w = torch.where(cap_rb, p_prev_wb & 0xFFFF, dyn_min_w)
    dyn_max_w = torch.where(cap_rb, (p_prev_wb >> 16) & 0xFFFF, dyn_max_w)
    dyn_min_cap = torch.where(cap_rb & (rb_min > 0), torch.maximum(dyn_min_cap, rb_min), dyn_min_cap)
    dyn_max_cap = torch.where(cap_rb & (rb_max > 0), _min_pos(dyn_max_cap, rb_max), dyn_max_cap)
    p_last_wb = torch.where(cap_rb, 0, p_last_wb)
    in_cap_cls = torch.where(cap_rb, 0, in_cap_cls)

    cn = last_prompt_int
    cap_dir = h_cap & (~cap_rb) & (cn > 0) & ((p_word_idx - p_num_word_idx) <= 4) & (p_cmp_kind != 0)
    ccmp = p_cmp_kind
    cn1 = (cn + 1).clamp(max=99999)
    cnc1 = cn.clamp(min=1)
    cap_rng_ok = (p_rlo > 0) & (cn >= p_rlo)
    dyn_min_cap = torch.where(
        cap_dir & ((ccmp == 1) | (ccmp == 5)),
        torch.maximum(dyn_min_cap, cn),
        torch.where(
            cap_dir & (ccmp == 2),
            torch.maximum(dyn_min_cap, cn1),
            torch.where(cap_dir & (ccmp == 6) & cap_rng_ok, torch.maximum(dyn_min_cap, p_rlo), dyn_min_cap),
        ),
    )
    latch_flags = torch.where(cap_dir & (ccmp == 3) & (cn <= 1), latch_flags | 2, latch_flags)
    dyn_max_cap = torch.where(
        cap_dir & (ccmp == 3) & (cn > 1),
        _min_pos(dyn_max_cap, cn - 1),
        torch.where(
            cap_dir & ((ccmp == 4) | (ccmp == 5)),
            _min_pos(dyn_max_cap, cnc1),
            torch.where(cap_dir & (ccmp == 6) & cap_rng_ok, _min_pos(dyn_max_cap, cn), dyn_max_cap),
        ),
    )
    p_cmp_kind = torch.where(cap_dir, 0, p_cmp_kind)
    in_cap_cls = torch.where(cap_dir, 0, in_cap_cls)

    z = torch.zeros_like(let_act)
    q_has = torch.zeros_like(in_p)
    q_min, q_max, q_gt = z, z, torch.zeros_like(in_p)
    for rbit, qmn, qmx, qg in (
        (40, 3, 2, True),
        (39, 2, 1, True),
        (38, 0, 2, False),
        (37, 1, 1, False),
        (36, 0, 1, False),
        (35, 2, 0, False),
        (34, 1, 0, False),
    ):
        hr = h(rbit)
        q_has = q_has | hr
        q_min = torch.where(hr, qmn, q_min)
        q_max = torch.where(hr, qmx, q_max)
        q_gt = torch.where(hr, torch.full_like(q_gt, qg), q_gt)

    q_let = q_has & (let_act >= 1) & (let_act <= 26)
    dyn_let_idx = torch.where(q_let, let_act - 1, dyn_let_idx)
    ql_neg_gt = q_let & (let_neg != 0) & q_gt
    ql_else = q_let & (~ql_neg_gt)
    dyn_let_min = torch.where(
        ql_else & (q_min > 0) & ~((q_min == 1) & (q_max == 1)),
        torch.maximum(dyn_let_min, q_min),
        dyn_let_min,
    )
    dyn_let_max = torch.where(
        ql_neg_gt | (ql_else & (q_max > 0) & ((~q_gt) | (let_neg != 0))),
        _min_pos(dyn_let_max, q_max),
        dyn_let_max,
    )
    let_neg = torch.where(q_let, 0, let_neg)
    p_cmp_kind = torch.where(q_let, 0, p_cmp_kind)

    q_sw = q_has & (~q_let) & (p_sw1 > 0)
    eff_qmax_sw = torch.where(q_gt, 0, q_max)
    dyn_kw_hash, dyn_kw_min, dyn_kw_max, dyn_kw_toks = _latch_kw_freq_ssa(
        q_sw, p_sw1, q_min, eff_qmax_sw, torch.ones_like(q_sw),
        dyn_kw_hash, dyn_kw_min, dyn_kw_max, p_stlen, dyn_kw_toks,
        tok_constraint_bits, ifeval_emit_prefixes, vocab_size,
    )
    p_sm = torch.where(q_sw, 7, p_sm)
    p_cmp_kind = torch.where(q_sw, 0, p_cmp_kind)

    n = last_prompt_int
    np = n > 0
    n1 = (n + 1).clamp(max=99999)
    nm1_1 = (n - 1).clamp(min=1)
    nc1 = n.clamp(min=1)
    dist = p_word_idx - p_num_word_idx
    d4 = np & (dist <= 4)
    d3 = np & (dist <= 3)

    pom = h(45) & d3
    pom_wc = pom & ((p_cflags & CFLAG_WORD_CNT) != 0) & (~h(27))
    dyn_min_w = torch.where(pom_wc, torch.maximum(dyn_min_w, n), dyn_min_w)
    p_cmp_kind = torch.where(pom_wc, 0, torch.where(pom & (~pom_wc), 1, p_cmp_kind))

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

    rng_ok = (p_rlo > 0) & (n >= p_rlo)

    uw = h(19) & d3 & (cmp != 0)
    prev_wb_cur = dyn_min_w.clamp(0, 0xFFFF) | torch.bitwise_left_shift(dyn_max_w.clamp(0, 0xFFFF), 16)
    uw_rng = uw & (cmp == 6) & rng_ok
    uw_ex = uw & (cmp != 1) & (cmp != 2) & (cmp != 3) & (cmp != 4) & (cmp != 6)
    app_min_w = torch.where(
        cmp == 1, n, torch.where(cmp == 2, n1, torch.where(cmp == 6, torch.where(rng_ok, p_rlo, 0), torch.where((cmp == 3) | (cmp == 4), 0, n)))
    )
    app_max_w = torch.where(
        cmp == 3, nm1_1, torch.where(cmp == 4, nc1, torch.where(cmp == 6, torch.where(rng_ok, nc1, 0), torch.where((cmp == 1) | (cmp == 2), 0, nc1)))
    )
    dyn_min_w = torch.where(
        uw & ((cmp == 1) | uw_ex),
        torch.maximum(dyn_min_w, n),
        torch.where(uw & (cmp == 2), torch.maximum(dyn_min_w, n1), torch.where(uw_rng, torch.maximum(dyn_min_w, p_rlo), dyn_min_w)),
    )
    dyn_max_w = torch.where(
        uw & (cmp == 3),
        _min_pos(dyn_max_w, nm1_1),
        torch.where(uw & ((cmp == 4) | uw_ex | uw_rng), _min_pos(dyn_max_w, nc1), dyn_max_w),
    )
    p_prev_wb = torch.where(uw, prev_wb_cur, p_prev_wb)
    p_last_wb = torch.where(
        uw, app_min_w.clamp(0, 0xFFFF) | torch.bitwise_left_shift(app_max_w.clamp(0, 0xFFFF), 16), p_last_wb
    )
    p_cmp_kind = torch.where(uw, 0, p_cmp_kind)

    us = h(20) & d3 & ((p_cflags & CFLAG_PER_ITEM) == 0)
    us_rng = us & (cmp == 6)
    us_def = us & (cmp != 2) & (cmp != 3) & (cmp != 4) & (cmp != 5) & (cmp != 6)
    dyn_min_s = torch.where(
        us & (cmp == 2),
        torch.maximum(dyn_min_s, n1),
        torch.where(
            us & ((cmp == 5) | us_def),
            torch.maximum(dyn_min_s, n),
            torch.where(us_rng & rng_ok, torch.maximum(dyn_min_s, p_rlo), dyn_min_s),
        ),
    )
    dyn_max_s = torch.where(
        us & (cmp == 3),
        _min_pos(dyn_max_s, nm1_1),
        torch.where(us & ((cmp == 4) | (cmp == 5) | (us_rng & rng_ok)), _min_pos(dyn_max_s, nc1), dyn_max_s),
    )
    p_cmp_kind = torch.where(us, 0, p_cmp_kind)

    up = h(21) & d3
    up_star = up & ((latch_flags & 512) != 0)
    up_nl = up & (~up_star)
    dyn_star_p = torch.where(up_star, torch.maximum(dyn_star_p, n), dyn_star_p)
    dyn_min_p = torch.where(up_nl, torch.maximum(dyn_min_p, n), dyn_min_p)
    dyn_max_p = torch.where(up_nl & ((latch_flags & 1024) != 0), dyn_min_p, dyn_max_p)
    p_cmp_kind = torch.where(up, 0, p_cmp_kind)

    usec = h(22) & d3
    usec_hl = usec & (in_hl_cls != 0)
    usec_c = usec & (~usec_hl) & (dyn_cand_sec == 0)
    dyn_min_h = torch.where(usec_hl, torch.maximum(dyn_min_h, n), dyn_min_h)
    in_hl_cls = torch.where(usec_hl, 0, in_hl_cls)
    dyn_cand_sec = torch.where(usec_c, n, dyn_cand_sec)
    dyn_star_p = torch.where(usec_c & ((latch_flags & 512) != 0) & (dyn_star_p == 0), n, dyn_star_p)
    p_cmp_kind = torch.where(usec, 0, p_cmp_kind)

    ub = h(23) & d3
    dyn_min_b = torch.where(ub, torch.maximum(dyn_min_b, n), dyn_min_b)
    dyn_max_b = torch.where(ub & (cmp != 1) & (cmp != 2), _min_pos(dyn_max_b, n), dyn_max_b)
    p_cmp_kind = torch.where(ub, 0, p_cmp_kind)

    uph = h(25) & d3
    dyn_min_ph = torch.where(uph, torch.maximum(dyn_min_ph, n), dyn_min_ph)
    p_cmp_kind = torch.where(uph, 0, p_cmp_kind)

    ut_all = h(26) & d3
    ut_cap = ut_all & (in_cap_cls != 0)
    ut_let = ut_all & (~ut_cap) & (let_act >= 1) & (let_act <= 26)
    ut_kw = ut_all & (~ut_cap) & (~ut_let) & (p_sw1 > 0) & (cmp != 0)

    dyn_min_cap = torch.where(
        ut_cap & ((cmp == 1) | (cmp == 5)),
        torch.maximum(dyn_min_cap, n),
        torch.where(
            ut_cap & (cmp == 2),
            torch.maximum(dyn_min_cap, n1),
            torch.where(ut_cap & (cmp == 6) & rng_ok, torch.maximum(dyn_min_cap, p_rlo), dyn_min_cap),
        ),
    )
    latch_flags = torch.where(ut_cap & (cmp == 3) & (n <= 1), latch_flags | 2, latch_flags)
    dyn_max_cap = torch.where(
        ut_cap & (cmp == 3) & (n > 1),
        _min_pos(dyn_max_cap, n - 1),
        torch.where(
            ut_cap & ((cmp == 4) | (cmp == 5)),
            _min_pos(dyn_max_cap, nc1),
            torch.where(ut_cap & (cmp == 6) & rng_ok, _min_pos(dyn_max_cap, n), dyn_max_cap),
        ),
    )
    in_cap_cls = torch.where(ut_cap, 0, in_cap_cls)

    ul_neg_gt = ut_let & (let_neg != 0) & (cmp == 2)
    ul_pos = ut_let & (~ul_neg_gt)
    ul_set_idx = ul_neg_gt | (
        ul_pos & (((cmp >= 1) & (cmp <= 5) & ~((cmp == 3) & (n <= 1))) | ((cmp == 6) & rng_ok))
    )
    dyn_let_idx = torch.where(ul_set_idx, let_act - 1, dyn_let_idx)
    ul_sh = (let_act - 1).clamp(0, 25)
    ul_bit = torch.bitwise_left_shift(torch.ones_like(ul_sh), ul_sh)
    dyn_ban_let = torch.where(ul_pos & (cmp == 3) & (n <= 1), dyn_ban_let | ul_bit, dyn_ban_let)
    dyn_let_min = torch.where(
        ul_pos & ((cmp == 1) | (cmp == 5)),
        torch.maximum(dyn_let_min, n),
        torch.where(
            ul_pos & (cmp == 2),
            torch.maximum(dyn_let_min, n1),
            torch.where(ul_pos & (cmp == 6) & rng_ok, torch.maximum(dyn_let_min, p_rlo), dyn_let_min),
        ),
    )
    dyn_let_max = torch.where(
        ul_neg_gt | (ul_pos & ((cmp == 4) | (cmp == 5))),
        _min_pos(dyn_let_max, nc1),
        torch.where(
            ul_pos & (cmp == 3) & (n > 1),
            _min_pos(dyn_let_max, n - 1),
            torch.where(ul_pos & (cmp == 6) & rng_ok, _min_pos(dyn_let_max, n), dyn_max_cap * 0 + dyn_let_max),
        ),
    )
    let_neg = torch.where(ut_let, 0, let_neg)

    kw_ban0 = ut_kw & (cmp == 3) & (n <= 1)
    forbid_hashes, forbid_cnt = _push_forbid_ssa(kw_ban0, p_sw1, forbid_hashes, forbid_cnt, idx_fw)
    kw_do = ut_kw & (~kw_ban0) & (((cmp >= 1) & (cmp <= 5)) | ((cmp == 6) & rng_ok))
    kw_min_v = torch.where(cmp == 1, n, torch.where(cmp == 2, n1, torch.where(cmp == 5, n, torch.where(cmp == 6, p_rlo, 0))))
    kw_max_v = torch.where(cmp == 3, n - 1, torch.where((cmp == 4) | (cmp == 5), nc1, torch.where(cmp == 6, n, 0)))
    kw_ct = (cmp == 1) | (cmp == 2) | (cmp == 5) | (cmp == 6)
    dyn_kw_hash, dyn_kw_min, dyn_kw_max, dyn_kw_toks = _latch_kw_freq_ssa(
        kw_do, p_sw1, kw_min_v, kw_max_v, kw_ct,
        dyn_kw_hash, dyn_kw_min, dyn_kw_max, p_stlen, dyn_kw_toks,
        tok_constraint_bits, ifeval_emit_prefixes, vocab_size,
    )
    p_sm = torch.where(ut_kw, 7, p_sm)
    p_cmp_kind = torch.where(ut_cap | ut_let | ut_kw, 0, p_cmp_kind)

    ce_end = in_p & clause_end
    ce_cap = ce_end & (in_cap_cls != 0) & (p_cmp_kind != 0) & (last_prompt_int > 0) & ((p_word_idx - p_num_word_idx) <= 2)
    ce_ccmp = p_cmp_kind
    ce_crng = (p_rlo > 0) & (last_prompt_int >= p_rlo)
    dyn_min_cap = torch.where(
        ce_cap & ((ce_ccmp == 1) | (ce_ccmp == 5)),
        torch.maximum(dyn_min_cap, last_prompt_int),
        torch.where(
            ce_cap & (ce_ccmp == 2),
            torch.maximum(dyn_min_cap, (last_prompt_int + 1).clamp(max=99999)),
            torch.where(ce_cap & (ce_ccmp == 6) & ce_crng, torch.maximum(dyn_min_cap, p_rlo), dyn_min_cap),
        ),
    )
    latch_flags = torch.where(ce_cap & (ce_ccmp == 3) & (last_prompt_int <= 1), latch_flags | 2, latch_flags)
    dyn_max_cap = torch.where(
        ce_cap & (ce_ccmp == 3) & (last_prompt_int > 1),
        _min_pos(dyn_max_cap, last_prompt_int - 1),
        torch.where(
            ce_cap & ((ce_ccmp == 4) | (ce_ccmp == 5)),
            _min_pos(dyn_max_cap, last_prompt_int.clamp(min=1)),
            torch.where(ce_cap & (ce_ccmp == 6) & ce_crng, _min_pos(dyn_max_cap, last_prompt_int), dyn_max_cap),
        ),
    )
    ce_rng = ce_end & (~ce_cap) & (p_cmp_kind == 6) & (p_rlo > 0) & (last_prompt_int >= p_rlo)
    ce_s_rng = ce_rng & ((p_cflags & CFLAG_SENT_CNT) != 0)
    ce_w_rng = ce_rng & (~ce_s_rng) & ((p_cflags & CFLAG_WORD_CNT) != 0)
    dyn_min_s = torch.where(ce_s_rng, torch.maximum(dyn_min_s, p_rlo), dyn_min_s)
    dyn_max_s = torch.where(ce_s_rng, _min_pos(dyn_max_s, last_prompt_int), dyn_max_s)
    dyn_min_w = torch.where(ce_w_rng, torch.maximum(dyn_min_w, p_rlo), dyn_min_w)
    dyn_max_w = torch.where(ce_w_rng, _min_pos(dyn_max_w, last_prompt_int), dyn_max_w)

    let_neg, let_act, dyn_ban_let = _flush_neg_let_ssa(ce_end, let_neg, let_act, dyn_ban_let)
    p_sm = torch.where(ce_end, 0, p_sm)
    p_sw1 = torch.where(ce_end, 0, p_sw1)
    p_sw2 = torch.where(ce_end, 0, p_sw2)
    p_stlen = torch.where(ce_end, 0, p_stlen)
    p_rlo = torch.where(ce_end, 0, p_rlo)
    p_rarm = torch.where(ce_end, 0, p_rarm)
    p_cflags = torch.where(ce_end, p_cflags & CFLAG_SEPARATE_VERB, p_cflags)
    p_last_wb = torch.where(ce_end, 0, p_last_wb)
    p_prev_wb = torch.where(ce_end, 0, p_prev_wb)
    p_cmp_kind = torch.where(ce_end, 0, p_cmp_kind)
    p_num_word_idx = torch.where(ce_end, -100, p_num_word_idx)
    in_cap_cls = torch.where(ce_end, 0, in_cap_cls)
    in_hl_cls = torch.where(ce_end, 0, in_hl_cls)

    v4_regs = _set_v4(
        v4_regs,
        {
            1: dyn_let_idx,
            2: dyn_let_min,
            3: dyn_let_max,
            5: dyn_kw_hash,
            6: dyn_kw_min,
            7: dyn_kw_max,
            10: let_neg,
            11: let_act,
            12: p_sm,
            13: p_sw1,
            14: p_sw2,
            15: p_stlen,
            16: p_rlo,
            17: p_rarm,
            18: p_cflags,
            19: p_sdiv,
            20: p_last_wb,
            21: p_prev_wb,
        },
    )
    return (
        struct_state,
        p_latch_st,
        p_int_st,
        p_dig_acc,
        last_prompt_int,
        latch_flags,
        dyn_min_w,
        dyn_max_w,
        dyn_min_s,
        dyn_max_s,
        dyn_min_p,
        dyn_max_p,
        dyn_star_p,
        dyn_cand_sec,
        dyn_min_b,
        dyn_max_b,
        dyn_min_h,
        dyn_min_ph,
        dyn_min_cap,
        dyn_max_cap,
        dyn_ban_let,
        forbid_hashes,
        forbid_cnt,
        p_layout_st,
        p_word_idx,
        p_num_word_idx,
        p_cmp_kind,
        in_cap_cls,
        in_hl_cls,
        p_fm,
        p_cwh,
        p_lm,
        p_lh,
        p_lma,
        v4_regs,
        dyn_kw_toks,
    )
