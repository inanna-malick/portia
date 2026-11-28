"""Branchless PyTorch SSA kernels for IFEval v4 17-counter masks, cadence steering, & EOS rescue (`worker_common.tensor_vm.ifeval`)."""
from __future__ import annotations

import torch

from .ifeval_prompt import (
    MAX_FORBID_WORDS,
    WORD_HASH_MOD,
    _set_v4,
    flush_prompt_captures_ssa,
)
from .ifeval_rules import step_ifeval_prompt_ssa

EOS_RESCUE_DYN_KW_ROW = 100
MAX_THINK_BUDGET_TOKENS = 512

__all__ = [
    "EOS_RESCUE_DYN_KW_ROW",
    "MAX_FORBID_WORDS",
    "MAX_THINK_BUDGET_TOKENS",
    "WORD_HASH_MOD",
    "_load_vm_tables",
    "arm_eos_rescue_ssa",
    "eval_ifeval_cmask_ssa",
    "flush_prompt_captures_ssa",
    "has_any_prompt_latch_ssa",
    "step_ifeval_prompt_ssa",
]


def _load_vm_tables(raw_st: dict[str, torch.Tensor], dev: torch.device, vocab_size: int) -> dict[str, torch.Tensor]:
    tbl: dict[str, torch.Tensor] = {}
    for k, v in raw_st.items():
        if k in ("prompt_latch_hit_idx", "prompt_latch_hit_palette"):
            continue
        tbl[k] = v.to(device=dev, dtype=torch.uint8 if k == "token_letter_counts" else torch.long)
    if "prompt_latch_hit_idx" in raw_st and "prompt_latch_hit_palette" in raw_st:
        pal = raw_st["prompt_latch_hit_palette"].to(dtype=torch.long)
        pal64 = (pal[:, 0] & 0x7FFFFFFF) | ((pal[:, 1] & 0x7FFFFFFF) << 31)
        tbl["prompt_latch_rule_hits"] = pal64[raw_st["prompt_latch_hit_idx"].to(dtype=torch.long)].to(device=dev, dtype=torch.long)
    elif "prompt_latch_rule_hits" in tbl and tbl["prompt_latch_rule_hits"].ndim == 3:
        rh = tbl["prompt_latch_rule_hits"]
        tbl["prompt_latch_rule_hits"] = (rh[:, :, 0] & 0x7FFFFFFF) | ((rh[:, :, 1] & 0x7FFFFFFF) << 31)
    if "token_letter_counts" not in tbl:
        tbl["token_letter_counts"] = torch.zeros((26, vocab_size), device=dev, dtype=torch.uint8)
    return tbl


def has_any_prompt_latch_ssa(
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
    forbid_cnt: torch.Tensor,
    v4_regs: torch.Tensor,
) -> torch.Tensor:
    return (
        (latch_flags != 0)
        | (dyn_min_w > 0)
        | (dyn_max_w > 0)
        | (dyn_min_s > 0)
        | (dyn_max_s > 0)
        | (dyn_min_p > 0)
        | (dyn_max_p > 0)
        | (dyn_star_p > 0)
        | (dyn_min_b > 0)
        | (dyn_max_b > 0)
        | (dyn_min_h > 0)
        | (dyn_min_ph > 0)
        | (dyn_min_cap > 0)
        | (dyn_max_cap > 0)
        | (dyn_ban_let != 0)
        | (forbid_cnt > 0)
        | (v4_regs[:, 2] > 0)
        | (v4_regs[:, 3] > 0)
        | (v4_regs[:, 5] > 0)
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
    v4_regs: torch.Tensor,
    enable_latches: bool,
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
    eb_up = (lf & 2) != 0
    wq, epps = (lf & 8) != 0, (lf & 256) != 0
    eps, ej, et, e2 = ((lf & 16) != 0) | req_ps, (lf & 32) != 0, (lf & 64) != 0, (lf & 128) != 0
    star_para_mode = ((lf & 512) != 0) & (~e2)
    ecq = req_cq
    eff_star_p = torch.where(e2, 0, dyn_star_p)

    c_letter = v4_regs[:, 0]
    let_idx = v4_regs[:, 1].clamp(0, 25)
    let_bit = torch.bitwise_left_shift(torch.ones_like(let_idx), let_idx)
    eff_let_min = torch.where((dyn_ban_let & let_bit) != 0, 0, v4_regs[:, 2])
    dyn_let_max = v4_regs[:, 3]
    eff_let_max = torch.maximum(dyn_let_max, eff_let_min)

    kw_word_cnt, dyn_kw_hash = v4_regs[:, 4], v4_regs[:, 5]
    kw_bonus = ((dyn_kw_hash > 0) & (cur_wh == dyn_kw_hash)).long()
    eff_kw_min = torch.where(dyn_kw_hash > 0, v4_regs[:, 6], 0)
    dyn_kw_max = v4_regs[:, 7]
    eff_kw_max = torch.maximum(dyn_kw_max, eff_kw_min)
    eos_n = v4_regs[:, 9] != 0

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
        | ((eff_let_min > 0) & (c_letter < eff_let_min))
        | ((eff_kw_min > 0) & ((kw_word_cnt + kw_bonus) < eff_kw_min))
        | (et & (counters[:, 10] < 1))
        | (e2 & (counters[:, 11] != 1))
        | kw_blk
    )
    q_unsat = (ecq & ((q & 1) != 0)) | (wq & ((q < 2) | (~last_q)))
    j_unsat = ej & (tbl["json_valid_stop"][json_state] == 0)
    blk = need_txt | q_unsat | j_unsat

    eff_max_s = torch.maximum(dyn_max_s, eff_min_s)
    in_w_now = (l_flags & 8) != 0
    hold_sent_punct = (dyn_max_s > 0) & ((l_flags & 1) != 0) & ((cur_s + 1) >= eff_max_s) & (cur_w < eff_min_w)
    hold_sym_spam = hold_sent_punct & (~in_w_now)
    done_sents_non_ws = (dyn_max_s > 0) & (cur_s >= eff_max_s) & (~blk) & (~ej)
    ban_emoji_sup = blk | (dyn_max_s > 0)

    forbid_3s = star_para_mode & ((~has_txt_star) | ((eff_star_p > 0) & (cur_sd >= (eff_star_p - 1))))
    forbid_2s = forbid_3s & ((st_flags & 4) != 0)
    forbid_1s = forbid_3s & ((st_flags & 10) != 0)

    has_bul_rule = (dyn_min_b > 0) | (dyn_max_b > 0)
    after_bul = has_bul_rule & ((l_flags & 2) != 0)
    at_bul_mark = has_bul_rule & ((l_flags & 4) != 0)

    raw_fb = (
        torch.full((in_a.shape[0],), static_fb, device=in_a.device, dtype=torch.long)
        | torch.where((lf & 1) != 0, 1, 0)
        | torch.where(eb_up, 8, 0)
        | torch.where((lf & 4) != 0, 16, 0)
        | torch.where(blk, 4, 0)
        | torch.where(post_dg, 32, 0)
        | torch.where(after_bul, 64, 0)
        | torch.where(hold_sent_punct, 128, 0)
        | torch.where(at_bul_mark, 4096, 0)
        | torch.where(ban_emoji_sup, 8192, 0)
        | torch.where(forbid_1s, 16384, 0)
        | torch.where(forbid_2s, 32768, 0)
        | torch.where(forbid_3s, 65536, 0)
        | torch.where(done_sents_non_ws, 131072, 0)
        | torch.where(hold_sym_spam, 262144, 0)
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
    raw_mw = torch.where(
        (dyn_max_w > 0) & has_static_mw,
        torch.minimum(dyn_max_w, smw),
        torch.where(dyn_max_w > 0, dyn_max_w, smw),
    )
    eff_mw = torch.maximum(raw_mw, eff_min_w)
    wd = ld_lane[:, :, 0]
    ok_w_cls = (~has_mw[:, None]) | (wd <= 0) | ((cur_w[:, None] + wd) <= eff_mw[:, None])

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

    if enable_latches:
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
        ok_cap_cls = (
            (~has_mc[:, None])
            | ((ad_cap <= 0) & (nxt_cb <= cap_b[:, None]))
            | ((cur_cap[:, None] + ad_cap + nxt_cb) <= eff_max_cap[:, None])
        )
        cmask = cmask & (is_stop_v[None, :] | ok_cap_cls[:, a_cls_v])

        sd_lane = tbl["struct_deltas"][struct_state]
        sn_lane = tbl["struct_next_state"][struct_state]
        nxt_ge3 = (tbl["struct_state_flags"][sn_lane] & 2) != 0
        ban_2sep = in_a & e2 & (counters[:, 11] >= 1)
        ban_xstar = in_a & (eff_star_p > 0) & (cur_sd >= (eff_star_p - 1)) & has_txt_star
        forbid_3s_a = in_a & forbid_3s
        ok_st_cls = (
            ((~ban_2sep[:, None]) | (sd_lane[:, :, 2] <= 0))
            & ((~ban_xstar[:, None]) | (sd_lane[:, :, 3] <= 0))
            & ((~(ban_xstar | forbid_3s_a)[:, None]) | (~nxt_ge3))
        )
        cmask = cmask & ok_st_cls[:, st_cls_v]

        ok_js_cls = tbl["json_next_state"][json_state] != json_inv_st
        need_js = (in_a & ej & (json_state != json_inv_st))[:, None] & (~is_stop_v)[None, :]
        cmask = cmask & ((~need_js) | ok_js_cls[:, j_cls_v])

        eff_bl = torch.where(in_a, dyn_ban_let, 0).to(dtype=torch.int32)
        cmask = cmask & ((amask_v.to(dtype=torch.int32)[None, :] & eff_bl[:, None]) == 0)

        tlc_lane = tbl["token_letter_counts"][let_idx]
        has_let_max = in_a & (dyn_let_max > 0)
        rem_let_ok = c_letter <= eff_let_max
        rem_let_u8 = (eff_let_max - c_letter).clamp(0, 255).to(dtype=torch.uint8)
        cmask = cmask & (
            (~has_let_max[:, None])
            | (tlc_lane == 0)
            | (rem_let_ok[:, None] & (tlc_lane <= rem_let_u8[:, None]))
        )

        starts_a_v = (tbits & 256) != 0
        ladd_32 = ladd_v.to(dtype=torch.int32)
        thash_32 = thash_v.to(dtype=torch.int32)
        lmul_32 = lmul_v.to(dtype=torch.int32)
        cur_wh_32 = cur_wh.to(dtype=torch.int32)
        has_la_v = (ladd_32 != 0) | (thash_32 != 0)
        h1_32 = torch.where(
            starts_a_v[None, :] & (cur_wh_32[:, None] > 0),
            (cur_wh_32[:, None] * lmul_32[None, :] + ladd_32[None, :]) % WORD_HASH_MOD,
            ladd_32[None, :],
        )
        fh_all = torch.where(in_a[:, None], forbid_hashes, 0).to(dtype=torch.int32)
        bad_fw = torch.zeros_like(cmask)
        for k in range(MAX_FORBID_WORDS):
            fh = fh_all[:, k : k + 1]
            bad_fw = bad_fw | ((fh > 0) & has_la_v[None, :] & ((h1_32 == fh) | ((thash_32[None, :] > 0) & (thash_32[None, :] == fh))))
        cmask = cmask & (~bad_fw)

        has_kw_max = in_a & (dyn_kw_hash > 0) & (dyn_kw_max > 0)
        kw_h_32 = dyn_kw_hash.to(dtype=torch.int32)[:, None]
        add_kw = (
            ((~starts_a_v[None, :]) & (cur_wh_32[:, None] == kw_h_32)).to(dtype=torch.int16)
            + ((ladd_32[None, :] != 0) & (h1_32 == kw_h_32)).to(dtype=torch.int16)
            + ((thash_32[None, :] > 0) & (thash_32[None, :] == kw_h_32)).to(dtype=torch.int16)
        )
        rem_kw_max = (eff_kw_max - kw_word_cnt).clamp(-10, 30000).to(dtype=torch.int16)
        cmask = cmask & (
            (~has_kw_max[:, None])
            | is_stop_v[None, :]
            | (add_kw <= 0)
            | (add_kw <= rem_kw_max[:, None])
        )

        # Deadlock-immune cadence steering for lower-bound letter, ALL-CAPS word, & keyword counts:
        w_delta_v = wd[:, lcls]
        need_let = in_a & (eff_let_min > 0) & (c_letter < eff_let_min) & (~ej)
        tight_let_w = has_mw & ((eff_mw - cur_w) <= ((eff_let_min - c_letter) * 2 + 4))
        steer_let = need_let & (
            eos_n | tight_let_w | ((eff_let_min >= 15) & ((cur_w & 1) == 1)) | ((cur_w >= 8) & ((cur_w & 3) == 3))
        )
        has_l_v = tlc_lane > 0
        drop_let = steer_let[:, None] & (((w_delta_v > 0) & (~has_l_v)) | ((eos_n & (~in_w_now))[:, None] & (~has_l_v)))
        cand_let = cmask & (~drop_let)
        cmask = torch.where((steer_let & cand_let.any(dim=-1))[:, None], cand_let, cmask)

        need_cap = in_a & (dyn_min_cap > 0) & ((cur_cap + cap_b) < dyn_min_cap) & (~eb_up) & (~ej)
        steer_cap_s = need_cap & (eos_n | ((cur_w >= 6) & ((cur_w & 3) == 2)))
        steer_cap_c = need_cap & (cap_b > 0) & (eos_n | ((cur_w >= 6) & ((cur_w & 3) == 3)))
        pure_up_v = ((tbits & 8) != 0) & ((tbits & 16) == 0)
        no_low_v = (tbits & 16) == 0
        bad_s = steer_cap_s[:, None] & (
            ((w_delta_v > 0) & (~pure_up_v[None, :]))
            | ((eos_n & (~in_w_now) & (cap_b == 0))[:, None] & (~pure_up_v[None, :]))
        )
        bad_c = steer_cap_c[:, None] & (~no_low_v[None, :])
        cand_cap = cmask & (~(bad_s | bad_c))
        cmask = torch.where(((steer_cap_s | steer_cap_c) & cand_cap.any(dim=-1))[:, None], cand_cap, cmask)

        steer_kw = in_a & (eff_kw_min > 0) & ((kw_word_cnt + kw_bonus) < eff_kw_min) & eos_n & (~ej)
        kw_match_v = (
            (ladd_32[None, :] == kw_h_32)
            & (thash_32[None, :] == 0)
            & ((~starts_a_v[None, :]) | (~in_w_now[:, None]))
        )
        cand_kw = cmask & kw_match_v
        cmask = torch.where((steer_kw & cand_kw.any(dim=-1))[:, None], cand_kw, cmask)

    if cmask.shape[1] > 0:
        cmask = cmask.clone()
        cmask.scatter_(
            1,
            emit_tok[:, None],
            torch.where(emit_act[:, None], torch.ones_like(emit_act[:, None]), cmask.gather(1, emit_tok[:, None])),
        )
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
    dyn_max_w: torch.Tensor,
    dyn_min_s: torch.Tensor,
    dyn_max_s: torch.Tensor,
    dyn_min_p: torch.Tensor,
    dyn_star_p: torch.Tensor,
    dyn_min_b: torch.Tensor,
    dyn_min_h: torch.Tensor,
    dyn_min_ph: torch.Tensor,
    dyn_min_cap: torch.Tensor,
    dyn_ban_let: torch.Tensor,
    cur_wh: torch.Tensor,
    v4_regs: torch.Tensor,
    dyn_kw_toks: torch.Tensor,
    emit_queue: torch.Tensor,
    emit_len: torch.Tensor,
    emit_pos: torch.Tensor,
    last_emit: torch.Tensor,
    vocab_size: int,
    static_fb: int,
    min_w_cfg: int,
    has_static_mw: bool,
    static_mw: int,
    min_s_cfg: int,
    req_cq: bool,
    req_ps: bool,
    has_min_kw: bool,
    min_kw: torch.Tensor,
    tbl: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lim = min(int(raw_logits.shape[-1]), vocab_size)
    if lim <= 0:
        return emit_queue, emit_len, emit_pos, draining, last_emit, v4_regs
    best_tid = torch.argmax(raw_logits[:, :lim].detach(), dim=-1).to(device=in_assistant.device, dtype=torch.long)
    top_is_stop = (tbl["tok_constraint_bits"][best_tid] & 4) != 0
    cand_lane = alive_mask.to(device=in_assistant.device, dtype=torch.bool) & (in_assistant != 0) & (draining == 0) & top_is_stop

    lf = latch_flags
    eb_up, eb_lo = (lf & 2) != 0, (lf & 4) != 0
    wq, epps = (lf & 8) != 0, (lf & 256) != 0
    eps, ej, et, e2 = ((lf & 16) != 0) | req_ps, (lf & 32) != 0, (lf & 64) != 0, (lf & 128) != 0
    ecq = req_cq

    c_letter = v4_regs[:, 0]
    let_idx = v4_regs[:, 1].clamp(0, 25)
    let_bit = torch.bitwise_left_shift(torch.ones_like(let_idx), let_idx)
    eff_let_min = torch.where((dyn_ban_let & let_bit) != 0, 0, v4_regs[:, 2])
    kw_word_cnt, dyn_kw_hash = v4_regs[:, 4], v4_regs[:, 5]
    kw_bonus = ((dyn_kw_hash > 0) & (cur_wh == dyn_kw_hash)).long()
    eff_kw_have = kw_word_cnt + kw_bonus
    eff_kw_min = torch.where(dyn_kw_hash > 0, v4_regs[:, 6], 0)

    eff_min_w = dyn_min_w.clamp(min=min_w_cfg)
    eff_min_s = dyn_min_s.clamp(min=min_s_cfg)
    l_flags = tbl["layout_state_flags"][layout_state]
    st_flags = tbl["struct_state_flags"][struct_state]
    has_txt_star = (st_flags & 1) != 0
    aux_sb = tbl["aux_stop_bonuses"][aux_state]
    ps_b, pps_b, cap_b, last_q = aux_sb[:, 0], aux_sb[:, 1], aux_sb[:, 2], aux_sb[:, 3] != 0

    # `can_drain_kw_toks_lane`:
    kw_len = dyn_kw_toks[:, 0].clamp(0, 4)
    rem_kw = dyn_kw_hash.clamp(0, 1) * (v4_regs[:, 6] - eff_kw_have)
    has_mw = (dyn_max_w > 0) | has_static_mw
    smw = torch.full_like(dyn_max_w, static_mw)
    raw_mw = torch.where(
        (dyn_max_w > 0) & has_static_mw,
        torch.minimum(dyn_max_w, smw),
        torch.where(dyn_max_w > 0, dyn_max_w, smw),
    )
    ok_mw = (~has_mw) | ((counters[:, 0] + 1) <= torch.maximum(raw_mw, eff_min_w))
    eff_ms = torch.maximum(dyn_max_s, eff_min_s)
    ok_ms = (dyn_max_s <= 0) | (counters[:, 1] < eff_ms) | ((l_flags & 1) != 0)
    case_fb = (
        torch.where(((lf & 1) != 0) | ((static_fb & 1) != 0), 1, 0)
        | torch.where(eb_up, 8, 0)
        | torch.where(eb_lo, 16, 0)
    )
    can_kw = (kw_len > 0) & (dyn_kw_hash > 0) & (v4_regs[:, 6] > 0) & (rem_kw >= 1) & (rem_kw <= 10) & ok_mw & ok_ms
    for k in range(4):
        need_k = k < kw_len
        kt = dyn_kw_toks[:, 1 + k]
        in_bk = (kt >= 0) & (kt < vocab_size)
        safe_kt = torch.where(in_bk, kt, 0)
        can_kw = can_kw & ((~need_k) | (in_bk & ((tbl["tok_constraint_bits"][safe_kt] & case_fb) == 0)))

    s_bonus = tbl["layout_stop_sentence_bonus"][layout_state]
    kw_unsat = (kw_counters[:, : min_kw.shape[0]] < min_kw[None, :]).any(-1) if has_min_kw else torch.zeros_like(cand_lane)
    other_unsat = (
        ((eff_min_w > 0) & (counters[:, 0] < eff_min_w))
        | ((eff_min_s > 0) & ((counters[:, 1] + s_bonus) < eff_min_s))
        | ((dyn_min_p > 0) & (counters[:, 2] < dyn_min_p))
        | ((dyn_star_p > 0) & (((counters[:, 12] + has_txt_star.long()) < dyn_star_p) | (~has_txt_star)))
        | ((dyn_min_cap > 0) & ((counters[:, 16] + cap_b) < dyn_min_cap))
        | ((eff_let_min > 0) & (c_letter < eff_let_min))
        | ((eff_kw_min > 0) & (eff_kw_have < eff_kw_min))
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
    r_idx = torch.where(can_kw & (eff_kw_min > 0) & (eff_kw_have < eff_kw_min), EOS_RESCUE_DYN_KW_ROW, r_idx)
    r_idx = torch.where((dyn_min_h > 0) & (counters[:, 9] < dyn_min_h), 10, r_idx)
    r_idx = torch.where((dyn_min_ph > 0) & (counters[:, 15] < dyn_min_ph), 9, r_idx)
    r_idx = torch.where((dyn_min_b > 0) & (counters[:, 3] < dyn_min_b), 8, r_idx)
    r_idx = torch.where(et & (counters[:, 10] < 1), 11, r_idx)
    r_idx = torch.where((dyn_star_p > 0) & (~e2) & has_txt_star & ((counters[:, 12] + 1) < dyn_star_p), 7, r_idx)
    r_idx = torch.where(e2 & (counters[:, 11] == 0), 6, r_idx)
    r_idx = torch.where(ej, -1, r_idx)

    do_arm = cand_lane & (r_idx >= 0)
    tbl_prow = tbl["ifeval_emit_prefixes"][r_idx.clamp(0, tbl["ifeval_emit_prefixes"].shape[0] - 1)]
    prow = torch.where((r_idx == EOS_RESCUE_DYN_KW_ROW)[:, None], dyn_kw_toks[:, :5], tbl_prow)
    plen = torch.where(do_arm, prow[:, 0].clamp(0, 4), 0)
    act_p = plen > 0
    emit_queue = torch.cat([torch.where(act_p[:, None], prow[:, 1:5], emit_queue[:, :4]), emit_queue[:, 4:]], -1)
    emit_len = torch.where(act_p, plen, emit_len)
    emit_pos = torch.where(act_p, 1, emit_pos)
    draining = torch.where(act_p, 1, draining)
    last_emit = torch.where(act_p, prow[:, 1], last_emit)

    nudge_cond = (
        cand_lane
        & (r_idx < 0)
        & (~ej)
        & (
            ((eff_let_min > 0) & (c_letter < eff_let_min))
            | ((dyn_min_cap > 0) & ((counters[:, 16] + cap_b) < dyn_min_cap))
            | ((eff_kw_min > 0) & (eff_kw_have < eff_kw_min))
        )
    )
    v4_regs = _set_v4(v4_regs, {9: torch.where(nudge_cond, 1, v4_regs[:, 9])})
    return emit_queue, emit_len, emit_pos, draining, last_emit, v4_regs
