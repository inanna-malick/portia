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
    STACK_DEPTH,
    _arith_pre_guards_ssa,
    _b1000_to_rat_ssa,
    _carry1000,
    _cmp_ge,
    _norm_zero,
    _pop_ssa,
    _pop_val_rat_ssa,
    _push_ssa,
    _push_val_rat_ssa,
    _reduce_arith_bool_ssa,
    _rst_ssa as _reset_lanes_ssa,
    _set_cols,
)
from .ifeval import WORD_HASH_MOD, flush_prompt_captures_ssa, step_ifeval_prompt_ssa
from .symbolic import _append_emit_ssa, _rst_bool_dyck_ssa, _step_bool_uop_ssa, _step_dyck_uop_ssa

_COMPILED_STEP_CACHE: dict[tuple[Any, ...], Callable[..., Any]] = {}


def _reset_lanes_by_mode_ssa(
    m: torch.Tensor,
    lane_mode: torch.Tensor,
    stack_ram: torch.Tensor,
    acc: torch.Tensor,
    regs: torch.Tensor,
    z_acc: torch.Tensor,
    z_regs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_bd = (lane_mode == 1) | (lane_mode == 2)
    m_ar, m_bd = m & (~is_bd), m & is_bd
    stack_ram, acc, regs = _reset_lanes_ssa(m_ar, stack_ram, acc, regs, z_acc, z_regs)
    return _rst_bool_dyck_ssa(m_bd, stack_ram, acc, regs, z_acc, z_regs)


def _clear_gen_ssa(
    m: torch.Tensor,
    lane_mode: torch.Tensor,
    stack_ram: torch.Tensor,
    acc: torch.Tensor,
    regs: torch.Tensor,
    bool_kw: torch.Tensor,
    layout_state: torch.Tensor,
    kw_state: torch.Tensor,
    struct_state: torch.Tensor,
    aux_state: torch.Tensor,
    json_state: torch.Tensor,
    cur_word_hash: torch.Tensor,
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
    keep_dyck = m & (lane_mode == 2) & (regs[:, 14] >= 2)
    full_rst = m & (~keep_dyck)
    stack_ram, acc, regs = _reset_lanes_by_mode_ssa(full_rst, lane_mode, stack_ram, acc, regs, z_acc, z_regs)
    regs = _set_cols(regs, {14: torch.where(keep_dyck, 2, regs[:, 14])})
    return (
        stack_ram,
        acc,
        regs,
        torch.where(m, 0, bool_kw),
        torch.where(m, 0, layout_state),
        torch.where(m, 0, kw_state),
        torch.where(m, 0, struct_state),
        torch.where(m, 0, aux_state),
        torch.where(m, 0, json_state),
        torch.where(m, 0, cur_word_hash),
        torch.where(m[:, None], 0, counters),
        torch.where(m[:, None], 0, kw_counters),
        torch.where(full_rst[:, None], 0, emit_queue),
        torch.where(m, 0, emit_len),
        torch.where(m, 0, emit_pos),
        torch.where(m, 0, draining),
        torch.where(m, -1, last_emit),
    )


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


def make_pre_fn(vocab_size: int, enable_latches: bool, mode: int = 0) -> Callable[..., tuple[torch.Tensor, ...]]:
    if not enable_latches:
        def _pre_slim_fn(
            tids: torch.Tensor, act_m: torch.Tensor, lane_mode: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor,
            acc: torch.Tensor, bool_kw: torch.Tensor, emit_queue: torch.Tensor, emit_len: torch.Tensor, emit_pos: torch.Tensor,
            draining: torch.Tensor, last_emit: torch.Tensor, layout_state: torch.Tensor, kw_state: torch.Tensor,
            struct_state: torch.Tensor, aux_state: torch.Tensor, json_state: torch.Tensor, cur_word_hash: torch.Tensor,
            counters: torch.Tensor, kw_counters: torch.Tensor, turn_state: torch.Tensor, in_assistant: torch.Tensor,
            p_latch_st: torch.Tensor, z_acc: torch.Tensor, z_regs: torch.Tensor, lexer_table: torch.Tensor,
            tok_constraint_bits: torch.Tensor, tok_ifeval_cls: torch.Tensor, turn_state_flags: torch.Tensor,
            turn_events: torch.Tensor, turn_next_state: torch.Tensor, layout_deltas: torch.Tensor,
            layout_next_state: torch.Tensor, struct_deltas: torch.Tensor, struct_next_state: torch.Tensor,
            aux_deltas: torch.Tensor, aux_next_state: torch.Tensor, json_next_state: torch.Tensor,
            kw_deltas: torch.Tensor, kw_next_state: torch.Tensor, prompt_latch_rule_hits: torch.Tensor,
            prompt_latch_next_state: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            in_v = act_m & (tids >= 0) & (tids < vocab_size)
            oob_dr = act_m & (~in_v) & (draining != 0)
            safe_tids = torch.where(in_v, tids, 0)
            row = lexer_table[safe_tids]
            ic = tok_ifeval_cls[safe_tids]
            tbits_tok = tok_constraint_bits[safe_tids]
            prev_tf = turn_state_flags[turn_state]
            tevt = turn_events[turn_state, ic[:, 2]]
            nxt_ts = turn_next_state[turn_state, ic[:, 2]]
            turn_state = torch.where(in_v, nxt_ts, turn_state)
            now_tf = turn_state_flags[turn_state]
            raw_now_a = (now_tf & 1) != 0
            in_assistant = torch.where(in_v, raw_now_a.long(), in_assistant)
            now_a = in_v & raw_now_a
            in_p = in_v & ((prev_tf & 2) != 0) & ((now_tf & 2) != 0) & (tevt == 0)
            if mode == 4:
                pl_cls = (ic[:, 3] >> 15) & 0x7FFF
                hits = prompt_latch_rule_hits[p_latch_st, pl_cls]
                p_latch_st = torch.where(in_p, prompt_latch_next_state[p_latch_st, pl_cls], p_latch_st)
                to_dy = in_p & ((hits & 2) != 0) & (lane_mode != 2)
                to_bl = in_p & (~to_dy) & ((hits & 1) != 0) & (lane_mode == 0)
                sw_m = to_dy | to_bl
                lane_mode = torch.where(to_dy, 2, torch.where(to_bl, 1, lane_mode))
                stack_ram, acc, regs = _rst_bool_dyck_ssa(sw_m, stack_ram, acc, regs, z_acc, z_regs)
                bool_kw = torch.where(sw_m, 0, bool_kw)
                emit_queue = torch.where(sw_m[:, None], 0, emit_queue)
                emit_len = torch.where(sw_m, 0, emit_len)
                emit_pos = torch.where(sw_m, 0, emit_pos)
                draining = torch.where(sw_m, 0, draining)
                last_emit = torch.where(sw_m, -1, last_emit)
            ek_or_eth = in_v & ((tevt == 1) | (tevt == 2) | (tevt == 3))
            ab = now_a & (~ek_or_eth)
            (
                stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, aux_state, json_state,
                cur_word_hash, counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit,
            ) = _clear_gen_ssa(
                ek_or_eth, lane_mode, stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, aux_state, json_state,
                cur_word_hash, counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
            )
            st_cls, a_cls = ic[:, 0] & 0x7FFF, (ic[:, 0] >> 15) & 0x7FFF
            j_cls, thash = ic[:, 1] & 0x7FFF, (ic[:, 1] >> 15) & 0x7FFF
            lmul, ladd = ic[:, 5] & 0x7FFF, (ic[:, 5] >> 15) & 0x7FFF
            d_all = torch.cat([layout_deltas[layout_state, row[:, 22]], struct_deltas[struct_state, st_cls], aux_deltas[aux_state, a_cls]], -1)
            counters = torch.where(ab[:, None], counters + d_all, counters)
            layout_state = torch.where(ab, layout_next_state[layout_state, row[:, 22]], layout_state)
            struct_state = torch.where(ab, struct_next_state[struct_state, st_cls], struct_state)
            aux_state = torch.where(ab, aux_next_state[aux_state, a_cls], aux_state)
            json_state = torch.where(ab, json_next_state[json_state, j_cls], json_state)
            kw_counters = torch.where(ab[:, None], kw_counters + kw_deltas[kw_state, row[:, 23]], kw_counters)
            kw_state = torch.where(ab, kw_next_state[kw_state, row[:, 23]], kw_state)
            nxt_wh = torch.where((tbits_tok & 512) == 0, 0, torch.where(thash != 0, thash, (cur_word_hash * lmul + ladd) % WORD_HASH_MOD))
            cur_word_hash = torch.where(ab, nxt_wh, cur_word_hash)
            act_alu = ab | (in_p & (lane_mode == 2))
            in_dr = act_alu & (draining != 0)
            echo = in_dr & (safe_tids == last_emit)
            echo_more = echo & (emit_pos < emit_len)
            echo_tok = emit_queue.gather(1, emit_pos.clamp(0, MAX_EMIT - 1)[:, None]).squeeze(1)
            emit_pos = torch.where(echo_more, emit_pos + 1, emit_pos)
            last_emit = torch.where(echo_more, echo_tok, torch.where(echo, -1, last_emit))
            draining = torch.where(echo & (~echo_more), 0, draining)
            regs = _set_cols(regs, {2: torch.where(echo & (~echo_more) & (lane_mode != 0) & (regs[:, 2] == 6), 5, regs[:, 2])})
            mis = in_dr & (~echo)
            draining, emit_pos, emit_len = torch.where(mis, 0, draining), torch.where(mis, 0, emit_pos), torch.where(mis, 0, emit_len)
            last_emit = torch.where(mis, -1, last_emit)
            stack_ram, acc, regs = _reset_lanes_by_mode_ssa(mis, lane_mode, stack_ram, acc, regs, z_acc, z_regs)
            run_alu = act_alu & (~echo)
            from_dr6 = run_alu & (lane_mode == 0) & (regs[:, 2] == 6)
            regs = _set_cols(regs, {2: torch.where(from_dr6, 5, regs[:, 2])})
            bool_kw = torch.where(from_dr6 & (bool_kw == 0), 56, bool_kw)
            return (
                row, run_alu, oob_dr, lane_mode, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining, last_emit,
                layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash, counters, kw_counters, turn_state, in_assistant, p_latch_st,
            )

        return _pre_slim_fn

    def _pre_fn(
        tids: torch.Tensor, act_m: torch.Tensor, lane_mode: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor,
        acc: torch.Tensor, bool_kw: torch.Tensor, emit_queue: torch.Tensor, emit_len: torch.Tensor, emit_pos: torch.Tensor,
        draining: torch.Tensor, last_emit: torch.Tensor, layout_state: torch.Tensor, kw_state: torch.Tensor,
        struct_state: torch.Tensor, aux_state: torch.Tensor, json_state: torch.Tensor, cur_word_hash: torch.Tensor,
        counters: torch.Tensor, kw_counters: torch.Tensor, turn_state: torch.Tensor, in_assistant: torch.Tensor,
        p_latch_st: torch.Tensor, p_int_st: torch.Tensor, p_dig_acc: torch.Tensor, last_prompt_int: torch.Tensor,
        latch_flags: torch.Tensor, dyn_min_w: torch.Tensor, dyn_max_w: torch.Tensor, dyn_min_s: torch.Tensor,
        dyn_max_s: torch.Tensor, dyn_min_p: torch.Tensor, dyn_max_p: torch.Tensor, dyn_star_p: torch.Tensor,
        dyn_cand_sec: torch.Tensor, dyn_min_b: torch.Tensor, dyn_max_b: torch.Tensor, dyn_min_h: torch.Tensor,
        dyn_min_ph: torch.Tensor, dyn_min_cap: torch.Tensor, dyn_max_cap: torch.Tensor, dyn_ban_let: torch.Tensor,
        forbid_hashes: torch.Tensor, forbid_cnt: torch.Tensor, p_layout_st: torch.Tensor, p_word_idx: torch.Tensor,
        p_num_word_idx: torch.Tensor, p_cmp_kind: torch.Tensor, in_cap_cls: torch.Tensor, in_hl_cls: torch.Tensor,
        p_fm: torch.Tensor, p_cwh: torch.Tensor, p_lm: torch.Tensor, p_lh: torch.Tensor, p_lma: torch.Tensor,
        z_acc: torch.Tensor, z_regs: torch.Tensor, idx8: torch.Tensor, lexer_table: torch.Tensor,
        tok_constraint_bits: torch.Tensor, tok_ifeval_cls: torch.Tensor, turn_state_flags: torch.Tensor,
        turn_events: torch.Tensor, turn_next_state: torch.Tensor, layout_deltas: torch.Tensor,
        layout_next_state: torch.Tensor, struct_deltas: torch.Tensor, struct_next_state: torch.Tensor,
        aux_deltas: torch.Tensor, aux_next_state: torch.Tensor, json_next_state: torch.Tensor,
        kw_deltas: torch.Tensor, kw_next_state: torch.Tensor, alu_pow10: torch.Tensor, prompt_int_act: torch.Tensor,
        prompt_latch_rule_hits: torch.Tensor, prompt_latch_next_state: torch.Tensor, ifeval_emit_prefixes: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        in_v = act_m & (tids >= 0) & (tids < vocab_size)
        oob_dr = act_m & (~in_v) & (draining != 0)
        safe_tids = torch.where(in_v, tids, 0)
        row = lexer_table[safe_tids]
        ic = tok_ifeval_cls[safe_tids]
        tbits_tok = tok_constraint_bits[safe_tids]
        prev_tf = turn_state_flags[turn_state]
        tevt = turn_events[turn_state, ic[:, 2]]
        nxt_ts = turn_next_state[turn_state, ic[:, 2]]
        turn_state = torch.where(in_v, nxt_ts, turn_state)
        now_tf = turn_state_flags[turn_state]
        raw_now_a = (now_tf & 1) != 0
        in_assistant = torch.where(in_v, raw_now_a.long(), in_assistant)
        now_a = in_v & raw_now_a
        in_p = in_v & ((prev_tf & 2) != 0) & ((now_tf & 2) != 0) & (tevt == 0)

        if enable_latches:
            (
                p_latch_st, p_int_st, p_dig_acc, last_prompt_int, latch_flags,
                dyn_min_w, dyn_max_w, dyn_min_s, dyn_max_s, dyn_min_p, dyn_max_p, dyn_star_p, dyn_cand_sec,
                dyn_min_b, dyn_max_b, dyn_min_h, dyn_min_ph, dyn_min_cap, dyn_max_cap, dyn_ban_let,
                forbid_hashes, forbid_cnt, p_layout_st, p_word_idx, p_num_word_idx, p_cmp_kind,
                in_cap_cls, in_hl_cls, p_fm, p_cwh, p_lm, p_lh, p_lma,
            ) = step_ifeval_prompt_ssa(
                in_p, row, ic, tbits_tok, p_latch_st, p_int_st, p_dig_acc, last_prompt_int, latch_flags,
                dyn_min_w, dyn_max_w, dyn_min_s, dyn_max_s, dyn_min_p, dyn_max_p, dyn_star_p, dyn_cand_sec,
                dyn_min_b, dyn_max_b, dyn_min_h, dyn_min_ph, dyn_min_cap, dyn_max_cap, dyn_ban_let,
                forbid_hashes, forbid_cnt, p_layout_st, p_word_idx, p_num_word_idx, p_cmp_kind,
                in_cap_cls, in_hl_cls, p_fm, p_cwh, p_lm, p_lh, p_lma, idx8,
                layout_deltas, layout_next_state, alu_pow10, prompt_int_act,
                prompt_latch_rule_hits, prompt_latch_next_state,
            )
        elif mode == 4:
            pl_cls = (ic[:, 3] >> 15) & 0x7FFF
            hits = prompt_latch_rule_hits[p_latch_st, pl_cls]
            p_latch_st = torch.where(in_p, prompt_latch_next_state[p_latch_st, pl_cls], p_latch_st)
            to_dy = in_p & ((hits & 2) != 0) & (lane_mode != 2)
            to_bl = in_p & (~to_dy) & ((hits & 1) != 0) & (lane_mode == 0)
            sw_m = to_dy | to_bl
            lane_mode = torch.where(to_dy, 2, torch.where(to_bl, 1, lane_mode))
            stack_ram, acc, regs = _rst_bool_dyck_ssa(sw_m, stack_ram, acc, regs, z_acc, z_regs)
            bool_kw = torch.where(sw_m, 0, bool_kw)
            emit_queue = torch.where(sw_m[:, None], 0, emit_queue)
            emit_len = torch.where(sw_m, 0, emit_len)
            emit_pos = torch.where(sw_m, 0, emit_pos)
            draining = torch.where(sw_m, 0, draining)
            last_emit = torch.where(sw_m, -1, last_emit)

        ek = in_v & ((tevt == 1) | (tevt == 2))
        eth = in_v & (tevt == 3)
        ab = now_a & ~((tevt == 1) | (tevt == 2) | (tevt == 3))
        if enable_latches:
            p_fm, p_cwh, forbid_hashes, forbid_cnt, p_lm, p_lh, p_lma, dyn_ban_let = flush_prompt_captures_ssa(
                ek | eth, p_fm, p_cwh, forbid_hashes, forbid_cnt, p_lm, p_lh, p_lma, dyn_ban_let, idx8
            )
        (
            stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, aux_state, json_state,
            cur_word_hash, counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit,
        ) = _clear_gen_ssa(
            ek, lane_mode, stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, aux_state, json_state,
            cur_word_hash, counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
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
            stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, aux_state, json_state,
            cur_word_hash, counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit,
        ) = _clear_gen_ssa(
            eth, lane_mode, stack_ram, acc, regs, bool_kw, layout_state, kw_state, struct_state, aux_state, json_state,
            cur_word_hash, counters, kw_counters, emit_queue, emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
        )

        st_cls = ic[:, 0] & 0x7FFF
        a_cls = (ic[:, 0] >> 15) & 0x7FFF
        j_cls = ic[:, 1] & 0x7FFF
        thash = (ic[:, 1] >> 15) & 0x7FFF
        lmul = ic[:, 5] & 0x7FFF
        ladd = (ic[:, 5] >> 15) & 0x7FFF

        c_lo = torch.where(ab[:, None], counters[:, :9] + layout_deltas[layout_state, row[:, 22]], counters[:, :9])
        c_mid = torch.where(ab[:, None], counters[:, 9:13] + struct_deltas[struct_state, st_cls], counters[:, 9:13])
        c_hi = torch.where(ab[:, None], counters[:, 13:17] + aux_deltas[aux_state, a_cls], counters[:, 13:17])
        counters = torch.cat([c_lo, c_mid, c_hi], -1)
        layout_state = torch.where(ab, layout_next_state[layout_state, row[:, 22]], layout_state)
        struct_state = torch.where(ab, struct_next_state[struct_state, st_cls], struct_state)
        aux_state = torch.where(ab, aux_next_state[aux_state, a_cls], aux_state)
        json_state = torch.where(ab, json_next_state[json_state, j_cls], json_state)
        kw_counters = torch.where(ab[:, None], kw_counters + kw_deltas[kw_state, row[:, 23]], kw_counters)
        kw_state = torch.where(ab, kw_next_state[kw_state, row[:, 23]], kw_state)

        ends_a_ab = (tbits_tok & 512) != 0
        nxt_wh = torch.where(~ends_a_ab, 0, torch.where(thash != 0, thash, (cur_word_hash * lmul + ladd) % WORD_HASH_MOD))
        cur_word_hash = torch.where(ab, nxt_wh, cur_word_hash)

        p_dyck_step = in_p & (not enable_latches) & (lane_mode == 2)
        act_alu = ab | p_dyck_step
        in_dr = act_alu & (draining != 0)
        echo = in_dr & (safe_tids == last_emit)
        echo_more = echo & (emit_pos < emit_len)
        echo_tok = emit_queue.gather(1, emit_pos.clamp(0, MAX_EMIT - 1)[:, None]).squeeze(1)
        emit_pos = torch.where(echo_more, emit_pos + 1, emit_pos)
        last_emit = torch.where(echo_more, echo_tok, torch.where(echo, -1, last_emit))
        draining = torch.where(echo & (~echo_more), 0, draining)
        regs = _set_cols(
            regs,
            {2: torch.where(echo & (~echo_more) & (lane_mode != 0) & (regs[:, 2] == 6), 5, regs[:, 2])},
        )
        mis = in_dr & (~echo)
        draining = torch.where(mis, 0, draining)
        emit_pos = torch.where(mis, 0, emit_pos)
        emit_len = torch.where(mis, 0, emit_len)
        last_emit = torch.where(mis, -1, last_emit)
        if not enable_latches:
            stack_ram, acc, regs = _reset_lanes_by_mode_ssa(mis, lane_mode, stack_ram, acc, regs, z_acc, z_regs)
        else:
            draining = torch.where(oob_dr, 0, draining)
            emit_pos = torch.where(oob_dr, 0, emit_pos)
            emit_len = torch.where(oob_dr, 0, emit_len)
            last_emit = torch.where(oob_dr, -1, last_emit)
            stack_ram, acc, regs = _reset_lanes_by_mode_ssa(oob_dr, lane_mode, stack_ram, acc, regs, z_acc, z_regs)
        run_alu = act_alu & (~echo)
        from_dr6 = run_alu & (lane_mode == 0) & (regs[:, 2] == 6)
        regs = _set_cols(regs, {2: torch.where(from_dr6, 5, regs[:, 2])})
        bool_kw = torch.where(from_dr6 & (bool_kw == 0), 56, bool_kw)
        return (
            row, run_alu, oob_dr, lane_mode, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash, counters, kw_counters, turn_state, in_assistant,
            p_latch_st, p_int_st, p_dig_acc, last_prompt_int, latch_flags,
            dyn_min_w, dyn_max_w, dyn_min_s, dyn_max_s, dyn_min_p, dyn_max_p, dyn_star_p, dyn_cand_sec,
            dyn_min_b, dyn_max_b, dyn_min_h, dyn_min_ph, dyn_min_cap, dyn_max_cap, dyn_ban_let,
            forbid_hashes, forbid_cnt, p_layout_st, p_word_idx, p_num_word_idx, p_cmp_kind,
            in_cap_cls, in_hl_cls, p_fm, p_cwh, p_lm, p_lh, p_lma,
        )

    return _pre_fn


def _step_arith_uop_ssa(
    m_in: torch.Tensor,
    div_mode: int,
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
    z_rat: torch.Tensor,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m = m_in & (kind != 0)
    m, kind, a0, stack_ram, regs, acc, bool_kw = _arith_pre_guards_ssa(
        div_mode, m, kind, a0, a1, stack_ram, regs, acc, bool_kw,
        z_acc, z_regs, z_op, z_rat, idx16, p6, cands32, alu_op_prec, bool_kw_trans,
    )
    fin = m & ((kind == 1) | ((kind >= 6) & (kind <= 12)) | (kind == 14)) & ((regs[:, 2] == 2) | (regs[:, 2] == 4))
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
    ctrl = ((((regs[:, 2].clamp(0, 6) * 2 + (regs[:, 3] < 0).long()) * 2 + (regs[:, 4] > 0).long()) * 2 + (regs[:, 5] != 0).long()) * 2) + ((regs[:, 8] > 0) & (top_op == 6)).long()
    act = alu_uop_fsm[ctrl, (kind * 2 + (a0 == 1).long()).clamp(0, 37)]
    stack_ram, acc, regs = _reset_lanes_ssa(m & (act[:, 0] != 0), stack_ram, acc, regs, z_acc, z_regs)
    prev_hop_col = (regs[:, 5] != 0).long()
    acc = torch.where((m & (act[:, 1] == 1))[:, None], z_acc, acc)
    d_new = m & (kind == 3) & (act[:, 1] == 1)
    d_cnt = m & (kind == 3) & (act[:, 1] == 0) & (act[:, 2] == 1) & (regs[:, 9] == 0)
    dot_c = m & (kind == 4) & (act[:, 1] > 0)
    regs = _set_cols(
        regs,
        {
            7: torch.where(m & (act[:, 1] > 0), 0, regs[:, 7]),
            9: torch.where(d_new | dot_c, 0, regs[:, 9]),
            10: torch.where(d_new, a1.clamp(1, 4), torch.where(d_cnt, (regs[:, 10] + a1.clamp(1, 4)).clamp(max=4), torch.where(dot_c, 0, regs[:, 10]))),
            12: torch.where(m & (act[:, 1] == 1), 0, regs[:, 12]),
            13: torch.where(m & (act[:, 1] == 1), 1, regs[:, 13]),
        },
    )
    acc, regs = _append_int_frac_ssa(m & (act[:, 2] == 1), m & (act[:, 2] == 2), a0, a1, acc, regs, alu_pow10, alu_frac_scale)
    oa, opc = act[:, 3], (kind - 3).clamp(0, 8)
    mrp, bop, meq = m & (oa == 3), m & (oa == 4), m & (oa == 5)
    cand, r_prec = meq & (regs[:, 6] == 0), torch.where(bop, alu_op_prec[opc], 1)
    _, regs = _pop_ssa(m & (oa == 1), stack_ram, regs, 1, 11, 12, z_op)
    stack_ram, regs = _push_val_rat_ssa(mrp | bop | cand, stack_ram, regs, acc, regs[:, 12:14], idx16)
    for _ in (0, 1):
        stack_ram, regs = _reduce_arith_bool_ssa(0, div_mode, mrp | bop | cand, r_prec, stack_ram, regs, z_op, z_acc, z_rat, idx16, p6, cands32, alu_op_prec)
    pop_v = torch.where(oa == 1, 7, torch.where(oa == 2, torch.where(act[:, 4] != 0, 2, 1), opc))[:, None]
    stack_ram, regs = _push_ssa(m & ((oa == 1) | (oa == 2) | (oa == 4)), stack_ram, regs, 1, 11, 12, pop_v, idx16)
    lp_t, regs = _pop_ssa(mrp, stack_ram, regs, 1, 11, 12, z_op)
    lp_c = lp_t.squeeze(-1)
    popped_v, popped_r, regs = _pop_val_rat_ssa(mrp | cand, stack_ram, regs, z_acc, z_rat)
    acc = torch.where(mrp[:, None], _norm_zero(torch.cat([torch.where(lp_c == 2, -popped_v[:, 0], popped_v[:, 0])[:, None], popped_v[:, 1:]], -1)), acc)
    mrp_rn = torch.where((lp_c == 2) & (popped_r[:, 0] != 0), -popped_r[:, 0], popped_r[:, 0])
    win = cand & (regs[:, 6] == 0) & (regs[:, 0] == 0) & (regs[:, 1] == 0)
    emit_queue = torch.where(win[:, None], 0, emit_queue)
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
            8: torch.where(mp, torch.where(((act[:, 8] >> 2) & 1) != 0, 1 + prev_hop_col, 0), regs[:, 8]),
            11: torch.where(mp & (kind == 1) & (a0 == 3), 1, regs[:, 11]),
            12: torch.where(mrp, mrp_rn, torch.where(win, win_rn, regs[:, 12])),
            13: torch.where(mrp, popped_r[:, 1], torch.where(win, win_rd, regs[:, 13])),
        },
    )
    return stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining


def make_uop_fn(mode: int, div_mode: int, dyck_out: int, sort_sep: int) -> Callable[..., tuple[torch.Tensor, ...]]:
    def _uop_fn(
        run_alu: torch.Tensor,
        lane_mode: torch.Tensor,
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
        m = run_alu & (kind != 0) & ((lane_mode <= 2) if mode == 4 else torch.ones_like(run_alu))
        mid_c = m & (draining != 0)
        draining, emit_pos, emit_len = torch.where(mid_c, 0, draining), torch.where(mid_c, 0, emit_pos), torch.where(mid_c, 0, emit_len)
        stack_ram, acc, regs = _reset_lanes_by_mode_ssa(mid_c, lane_mode, stack_ram, acc, regs, z_acc, z_regs)

        if mode == 4:
            stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining = _step_arith_uop_ssa(
                m & (lane_mode == 0), div_mode, kind, a0, a1, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, z_op, z_rat, idx16, idx128, p6, cands32, alu_pow10, alu_frac_scale, alu_op_prec,
                alu_uop_fsm, bool_kw_trans, sym, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail,
            )
            stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining = _step_bool_uop_ssa(
                m & (lane_mode == 1), kind, a0, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, z_op, z_rat, idx16, idx128, p6, cands32, alu_op_prec, bool_kw_trans, sym,
            )
            return _step_dyck_uop_ssa(
                m & (lane_mode == 2), dyck_out, kind, a0, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, idx16, idx128, cands32, bool_kw_trans, sym,
            )
        if mode == 0:
            return _step_arith_uop_ssa(
                m, div_mode, kind, a0, a1, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, z_op, z_rat, idx16, idx128, p6, cands32, alu_pow10, alu_frac_scale, alu_op_prec,
                alu_uop_fsm, bool_kw_trans, sym, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail,
            )
        if mode == 1:
            return _step_bool_uop_ssa(
                m, kind, a0, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, z_op, z_rat, idx16, idx128, p6, cands32, alu_op_prec, bool_kw_trans, sym,
            )
        if mode == 2:
            return _step_dyck_uop_ssa(
                m, dyck_out, kind, a0, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, idx16, idx128, cands32, bool_kw_trans, sym,
            )

        sym_cur = m & (((kind == 1) & (a0 >= 2)) | (((kind == 8) | (kind == 9)) & (a0 == 2)))
        kind, a0 = torch.where(sym_cur, 17, kind), torch.where(sym_cur, 1, a0)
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
    lane_mode: torch.Tensor,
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
    stack_ram, acc, regs = _reset_lanes_by_mode_ssa(oob_dr, lane_mode, stack_ram, acc, regs, z_acc, z_regs)
    return stack_ram, acc, regs, emit_len, emit_pos, draining, last_emit


def _compose_step_slim_fn(
    pre_fn: Callable[..., tuple[torch.Tensor, ...]],
    uop_fn: Callable[..., tuple[torch.Tensor, ...]],
    post_fn: Callable[..., tuple[torch.Tensor, ...]],
) -> Callable[..., tuple[torch.Tensor, ...]]:
    def _step_slim_fn(
        tids: torch.Tensor, act_m: torch.Tensor, lane_mode: torch.Tensor, stack_ram: torch.Tensor, regs: torch.Tensor,
        acc: torch.Tensor, bool_kw: torch.Tensor, emit_queue: torch.Tensor, emit_len: torch.Tensor, emit_pos: torch.Tensor,
        draining: torch.Tensor, last_emit: torch.Tensor, layout_state: torch.Tensor, kw_state: torch.Tensor,
        struct_state: torch.Tensor, aux_state: torch.Tensor, json_state: torch.Tensor, cur_word_hash: torch.Tensor,
        counters: torch.Tensor, kw_counters: torch.Tensor, turn_state: torch.Tensor, in_assistant: torch.Tensor,
        p_latch_st: torch.Tensor, z_acc: torch.Tensor, z_regs: torch.Tensor, z_op: torch.Tensor, idx16: torch.Tensor,
        idx128: torch.Tensor, p6: torch.Tensor, cands32: torch.Tensor, lexer_table: torch.Tensor,
        tok_constraint_bits: torch.Tensor, tok_ifeval_cls: torch.Tensor, turn_state_flags: torch.Tensor,
        turn_events: torch.Tensor, turn_next_state: torch.Tensor, layout_deltas: torch.Tensor,
        layout_next_state: torch.Tensor, struct_deltas: torch.Tensor, struct_next_state: torch.Tensor,
        aux_deltas: torch.Tensor, aux_next_state: torch.Tensor, json_next_state: torch.Tensor,
        kw_deltas: torch.Tensor, kw_next_state: torch.Tensor, prompt_latch_rule_hits: torch.Tensor,
        prompt_latch_next_state: torch.Tensor, alu_pow10: torch.Tensor, alu_frac_scale: torch.Tensor,
        alu_op_prec: torch.Tensor, alu_uop_fsm: torch.Tensor, bool_kw_trans: torch.Tensor,
        emit_symbols: torch.Tensor, emit_head_space: torch.Tensor, emit_head_nospace: torch.Tensor,
        emit_full3: torch.Tensor, emit_frac_tail: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        (
            row, run_alu, oob_dr, lane_mode, stack_ram, regs, acc, bool_kw,
            emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
        ) = pre_fn(
            tids, act_m, lane_mode, stack_ram, regs, acc, bool_kw,
            emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
            z_acc, z_regs,
            lexer_table, tok_constraint_bits, tok_ifeval_cls, turn_state_flags, turn_events, turn_next_state,
            layout_deltas, layout_next_state, struct_deltas, struct_next_state, aux_deltas, aux_next_state,
            json_next_state, kw_deltas, kw_next_state, prompt_latch_rule_hits, prompt_latch_next_state,
        )
        for s in range(6):
            ks, a0s, a1s = row[:, s].contiguous(), row[:, 6 + s].contiguous(), row[:, 12 + s].contiguous()
            stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining = uop_fn(
                run_alu, lane_mode, ks, a0s, a1s,
                stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, z_op, idx16, idx128, p6, cands32,
                alu_pow10, alu_frac_scale, alu_op_prec, alu_uop_fsm, bool_kw_trans,
                emit_symbols, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail,
            )
        stack_ram, acc, regs, emit_len, emit_pos, draining, last_emit = post_fn(
            run_alu, oob_dr, lane_mode, stack_ram, acc, regs, emit_queue,
            emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
        )
        return (
            lane_mode, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
        )

    return _step_slim_fn


def make_step_fn(
    vocab_size: int, mode: int, div_mode: int, dyck_out: int, sort_sep: int,
) -> Callable[..., tuple[torch.Tensor, ...]]:
    return _compose_step_slim_fn(
        make_pre_fn(vocab_size, False, mode),
        make_uop_fn(mode, div_mode, dyck_out, sort_sep),
        post_uop_ssa,
    )


def _compose_ro_step_slim_fn(
    pre_fn: Callable[..., tuple[torch.Tensor, ...]],
    uop_fn: Callable[..., tuple[torch.Tensor, ...]],
    post_fn: Callable[..., tuple[torch.Tensor, ...]],
) -> Callable[..., tuple[torch.Tensor, ...]]:
    mark_step = torch.compiler.cudagraph_mark_step_begin

    def _ro_step_slim_fn(*all_args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        (
            tids, act_m, lane_mode, stack_ram, regs, acc, bool_kw,
            emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
            z_acc, z_regs, z_op, idx16, idx128, p6, cands32,
            lexer_table, tok_constraint_bits, tok_ifeval_cls, turn_state_flags, turn_events, turn_next_state,
            layout_deltas, layout_next_state, struct_deltas, struct_next_state, aux_deltas, aux_next_state,
            json_next_state, kw_deltas, kw_next_state, prompt_latch_rule_hits, prompt_latch_next_state,
            alu_pow10, alu_frac_scale, alu_op_prec, alu_uop_fsm, bool_kw_trans,
            emit_symbols, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail,
        ) = all_args
        mark_step()
        pre_out = pre_fn(
            tids, act_m, lane_mode, stack_ram, regs, acc, bool_kw,
            emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
            z_acc, z_regs,
            lexer_table, tok_constraint_bits, tok_ifeval_cls, turn_state_flags, turn_events, turn_next_state,
            layout_deltas, layout_next_state, struct_deltas, struct_next_state, aux_deltas, aux_next_state,
            json_next_state, kw_deltas, kw_next_state, prompt_latch_rule_hits, prompt_latch_next_state,
        )
        (
            row, run_alu, oob_dr, lane_mode, stack_ram, regs, acc, bool_kw,
            emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
        ) = tuple(x.clone() for x in pre_out)
        for s in range(6):
            ks, a0s, a1s = row[:, s].contiguous(), row[:, 6 + s].contiguous(), row[:, 12 + s].contiguous()
            mark_step()
            u_out = uop_fn(
                run_alu, lane_mode, ks, a0s, a1s,
                stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining,
                z_acc, z_regs, z_op, idx16, idx128, p6, cands32,
                alu_pow10, alu_frac_scale, alu_op_prec, alu_uop_fsm, bool_kw_trans,
                emit_symbols, emit_head_space, emit_head_nospace, emit_full3, emit_frac_tail,
            )
            stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining = tuple(x.clone() for x in u_out)
        mark_step()
        p_out = post_fn(
            run_alu, oob_dr, lane_mode, stack_ram, acc, regs, emit_queue,
            emit_len, emit_pos, draining, last_emit, z_acc, z_regs,
        )
        stack_ram, acc, regs, emit_len, emit_pos, draining, last_emit = tuple(x.clone() for x in p_out)
        return (
            lane_mode, stack_ram, regs, acc, bool_kw, emit_queue, emit_len, emit_pos, draining, last_emit,
            layout_state, kw_state, struct_state, aux_state, json_state, cur_word_hash,
            counters, kw_counters, turn_state, in_assistant, p_latch_st,
        )

    return _ro_step_slim_fn


def build_compiled_cuda_step_fn(
    vocab_size: int, mode: int, div_mode: int, dyck_out: int, sort_sep: int,
    step_key: tuple[Any, ...], sample_dyn: tuple[torch.Tensor, ...], const_args: tuple[torch.Tensor, ...],
) -> Callable[..., tuple[torch.Tensor, ...]]:
    ensure_triton_cuda_env()
    cached = _COMPILED_STEP_CACHE.get(step_key)
    if cached is not None:
        return cached
    is_cuda = sample_dyn[0].device.type == "cuda"
    comp_mode = "reduce-overhead" if is_cuda else "default"
    c_pre = torch.compile(make_pre_fn(vocab_size, False, mode), mode=comp_mode, dynamic=False)
    c_uop = torch.compile(make_uop_fn(mode, div_mode, dyck_out, sort_sep), mode=comp_mode, dynamic=False)
    c_post = torch.compile(post_uop_ssa, mode=comp_mode, dynamic=False)
    comp_fn = _compose_ro_step_slim_fn(c_pre, c_uop, c_post) if is_cuda else _compose_step_slim_fn(c_pre, c_uop, c_post)
    with torch.no_grad():
        for _ in range(3 if is_cuda else 1):
            _ = comp_fn(*sample_dyn, *const_args)
    _COMPILED_STEP_CACHE[step_key] = comp_fn
    return comp_fn
