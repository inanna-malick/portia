"""Branchless PyTorch Declarative Tensor-Register VM (`worker_common.tensor_vm`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple

from safetensors.torch import load_file
import torch

from .alu import FRAC_LIMBS, MAX_EMIT, NUM_LIMBS, STACK_DEPTH, STACK_WIDTH, _P6_TUPLE, _borrow1000, _carry1000, _cmp_ge, _norm_zero
from .core import _COMPILED_POST_CACHE, _COMPILED_PRE_CACHE, _COMPILED_UOP_CACHE, _clear_gen_ssa, _reset_lanes_by_mode_ssa, ensure_triton_cuda_env, make_pre_fn, make_uop_fn, post_uop_ssa
from .ifeval import MAX_FORBID_WORDS, arm_eos_rescue_ssa, eval_ifeval_cmask_ssa, flush_prompt_captures_ssa

MODES = {"arithmetic": 0, "boolean": 1, "dyck": 2, "sequence_sort": 3, "auto": 4}
DIVS = {"exact_decimal": 0, "floor_integer": 1}
DYCKS = {"complete_closing": 0, "valid_invalid": 1, "complete_closing_spaced": 2}
SEPS = {"space": 0, "comma_space": 1}

TensorVmStepOut = NamedTuple(
    "TensorVmStepOut",
    [(k, torch.Tensor) for k in ("emit_active", "emitted_tokens", "layout_state", "kw_state", "counters", "kw_counters", "constraint_mask")]
    + [("residual_delta", torch.Tensor | None), ("emit_logit_delta", torch.Tensor)],
)


class TorchTensorVm:
    """COMPLIANCE-legal branchless tensor-register VM with zero-copy `(norm, lm_head)` writes."""

    def __init__(
        self, bundle_dir: str | Path, batch_size: int = 1, device: str | torch.device = "cpu",
        norm_weight: torch.Tensor | None = None, lm_head_weight: torch.Tensor | None = None,
    ) -> None:
        bdir = Path(bundle_dir)
        self.manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        cfg = self.manifest["config"]
        self.dev, self.B, self.V = torch.device(device), max(1, int(batch_size)), int(self.manifest["vocab_size"])
        self.mode, self.div_mode = MODES[cfg["mode"]], DIVS[cfg["division_mode"]]
        self.dyck_out, self.sort_sep = DYCKS[cfg["dyck_output"]], SEPS[cfg["sort_separator"]]
        self.one_plus_norm = cfg["norm_kind"] == "one_plus_offset"
        self.res_scale, self.emit_bias = float(cfg["residual_write_scale"]), float(cfg["emit_logit_bias"])
        self.c_spec, self.norm_weight, self.lm_head_weight = cfg["constraints"], norm_weight, lm_head_weight
        self.step_prompt = bool(cfg.get("step_prompt_tokens", False))
        self.enable_latches = bool(cfg.get("enable_ifeval_prompt_latches", False))
        self.has_static_mw = self.c_spec["max_words"] is not None
        self.static_mw = int(self.c_spec["max_words"] or 0)
        self.asst_imstart_st = int(self.manifest.get("turn_asst_after_imstart_state", 75))
        self.asst_locked_st = int(self.manifest.get("turn_asst_locked_state", 94))
        self.json_inv_st = int(self.manifest.get("json_invalid_state", 1))
        self.tbl = {k: v.to(device=self.dev, dtype=torch.long) for k, v in load_file(str(bdir / "tables.safetensors"), device="cpu").items()}
        self.min_kw = torch.tensor(self.c_spec["min_keyword_counts_before_stop"], device=self.dev, dtype=torch.long)
        self.has_min_kw = int(self.min_kw.numel()) > 0
        self.cands10 = torch.arange(10, device=self.dev, dtype=torch.long)
        self.static_fb = (1 if self.c_spec["ban_commas"] else 0) | (2 if self.c_spec["ban_forbidden_chars"] else 0)
        self.min_w = int(self.c_spec["min_words_before_stop"] or 0)
        self.min_s = int(self.c_spec["min_sentences_before_stop"] or 0)
        self.req_cq = bool(self.c_spec["require_closed_quotes_on_stop"])
        self.req_ps = bool(self.c_spec["require_postscript_before_stop"])
        self._has_cmask_rules = bool(
            self.enable_latches or self.has_static_mw or self.static_fb != 0
            or self.req_cq or self.req_ps or self.min_w > 0 or self.min_s > 0 or self.has_min_kw
        )
        self.init_lane_mode = 0 if self.mode == 4 else self.mode
        self.init_u = 0 if self.init_lane_mode in (1, 2) else 1
        self.p6 = torch.tensor(_P6_TUPLE, device=self.dev, dtype=torch.long)
        self.cands32 = torch.arange(32, device=self.dev, dtype=torch.long)
        self.idx8 = torch.arange(MAX_FORBID_WORDS, device=self.dev, dtype=torch.long)
        self.idx16 = torch.arange(STACK_DEPTH, device=self.dev, dtype=torch.long)
        self.idx128 = torch.arange(MAX_EMIT, device=self.dev, dtype=torch.long)
        self._z_acc = torch.cat([torch.ones((self.B, 1), device=self.dev, dtype=torch.long), torch.zeros((self.B, NUM_LIMBS), device=self.dev, dtype=torch.long)], -1)
        self._z_regs = torch.zeros((self.B, 15), device=self.dev, dtype=torch.long)
        self._z_regs[:, 3], self._z_regs[:, 13] = 1, 1
        self._z_op = torch.zeros((self.B, 1), device=self.dev, dtype=torch.long)
        self._all_true_b = torch.ones((self.B,), device=self.dev, dtype=torch.bool)
        self._all_true_cmask = torch.ones((self.B, self.V), device=self.dev, dtype=torch.bool)
        self._post_dg_allow = ((self.tbl["tok_constraint_bits"] & 32) == 0).unsqueeze(0).expand(self.B, self.V)
        self._bias_f32 = torch.full((self.B,), self.emit_bias, device=self.dev, dtype=torch.float32)
        self._zero_f32 = torch.zeros((self.B,), device=self.dev, dtype=torch.float32)
        raw_pre = make_pre_fn(self.V, self.enable_latches, self.mode)
        sub_modes = (0, 1, 2) if self.mode == 4 else (self.mode,)
        raw_uops = tuple((sm, make_uop_fn(sm, self.div_mode, self.dyck_out, self.sort_sep)) for sm in sub_modes)
        self._pre_fn, self._uop_fns, self._post_fn = raw_pre, raw_uops, post_uop_ssa
        self.reset()
        if self.dev.type == "cuda" and not self.enable_latches and os.environ.get("PORTIA_DISABLE_TORCH_COMPILE") != "1":
            ensure_triton_cuda_env()
            pre_key = (str(self.dev), self.B, self.V, self.mode, tuple((k, tuple(v.shape)) for k, v in sorted(self.tbl.items())))
            nbk = int(self.tbl["bool_kw_trans"].shape[1])
            post_key = (str(self.dev), self.B)
            try:
                with torch.no_grad():
                    c_pre = _COMPILED_PRE_CACHE.get(pre_key) or torch.compile(raw_pre, dynamic=False)
                    c_uops = tuple(
                        (sm, _COMPILED_UOP_CACHE.get((str(self.dev), self.B, sm, self.div_mode, self.dyck_out, self.sort_sep, nbk)) or torch.compile(fn, dynamic=False))
                        for sm, fn in raw_uops
                    )
                    c_post = _COMPILED_POST_CACHE.get(post_key) or torch.compile(post_uop_ssa, dynamic=False)
                    self._pre_fn, self._uop_fns, self._post_fn = c_pre, c_uops, c_post
                    self._run_step_core(self._z_op[:, 0].contiguous(), self._all_true_b)
                    _COMPILED_PRE_CACHE[pre_key], _COMPILED_POST_CACHE[post_key] = c_pre, c_post
                    for sm, cfn in c_uops:
                        _COMPILED_UOP_CACHE[(str(self.dev), self.B, sm, self.div_mode, self.dyck_out, self.sort_sep, nbk)] = cfn
            except Exception:
                self._pre_fn, self._uop_fns, self._post_fn = raw_pre, raw_uops, post_uop_ssa
            self.reset()

    def reset(self) -> None:
        z = lambda *s: torch.zeros(s, device=self.dev, dtype=torch.long)
        self.lane_mode = torch.full((self.B,), self.init_lane_mode, device=self.dev, dtype=torch.long)
        self.stack_ram, self.emit_queue = z(self.B, STACK_DEPTH, 14), z(self.B, MAX_EMIT)
        self.regs = self._z_regs.clone()
        self.regs[:, 3] = self.init_u
        self.acc = z(self.B, 1 + NUM_LIMBS) if self.init_u == 0 else self._z_acc.clone()
        self.bool_kw, self.emit_len, self.emit_pos, self.draining = z(self.B), z(self.B), z(self.B), z(self.B)
        self.last_emit = torch.full((self.B,), -1, device=self.dev, dtype=torch.long)
        self.layout_state, self.kw_state, self.struct_state, self.aux_state, self.json_state = z(self.B), z(self.B), z(self.B), z(self.B), z(self.B)
        self.cur_word_hash = z(self.B)
        self.counters = z(self.B, int(self.manifest.get("num_layout_counters", 17)))
        self.kw_counters = z(self.B, max(1, int(self.manifest["num_keywords"])))
        start_p = self.step_prompt and (self.enable_latches or self.mode in (2, 4))
        self.turn_state = torch.full((self.B,), 0 if start_p else self.asst_locked_st, device=self.dev, dtype=torch.long)
        self.in_assistant = torch.full((self.B,), 0 if start_p else 1, device=self.dev, dtype=torch.long)
        self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags = z(self.B), z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_max_sentences = z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_paragraphs, self.dyn_max_paragraphs, self.dyn_star_paragraphs, self.dyn_cand_sections = z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights, self.dyn_min_placeholders = z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_cap_words, self.dyn_max_cap_words, self.dyn_ban_letter_mask = z(self.B), z(self.B), z(self.B)
        self.forbid_hashes, self.forbid_cnt = z(self.B, MAX_FORBID_WORDS), z(self.B)
        self.p_layout_state, self.p_word_idx = z(self.B), z(self.B)
        self.p_num_word_idx = torch.full((self.B,), -100, device=self.dev, dtype=torch.long)
        self.p_cmp_kind, self.in_cap_freq_clause, self.in_highlight_clause = z(self.B), z(self.B), z(self.B)
        self.p_forbid_mode, self.p_cur_word_hash = z(self.B), z(self.B)
        self.p_ban_letter_mode, self.p_letter_hash, self.p_letter_mask_acc = z(self.B), z(self.B), z(self.B)

    def _reset_lanes(self, m: torch.Tensor) -> None:
        self.stack_ram, self.acc, self.regs = _reset_lanes_by_mode_ssa(m, self.lane_mode, self.stack_ram, self.acc, self.regs, self._z_acc, self._z_regs)

    def _enter_asst(self, m: torch.Tensor) -> None:
        if self.enable_latches:
            (
                self.p_forbid_mode, self.p_cur_word_hash, self.forbid_hashes, self.forbid_cnt,
                self.p_ban_letter_mode, self.p_letter_hash, self.p_letter_mask_acc, self.dyn_ban_letter_mask,
            ) = flush_prompt_captures_ssa(
                m, self.p_forbid_mode, self.p_cur_word_hash, self.forbid_hashes, self.forbid_cnt,
                self.p_ban_letter_mode, self.p_letter_hash, self.p_letter_mask_acc, self.dyn_ban_letter_mask, self.idx8,
            )
        (
            self.stack_ram, self.acc, self.regs, self.bool_kw, self.layout_state, self.kw_state,
            self.struct_state, self.aux_state, self.json_state, self.cur_word_hash, self.counters, self.kw_counters,
            self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit,
        ) = _clear_gen_ssa(
            m, self.lane_mode, self.stack_ram, self.acc, self.regs, self.bool_kw, self.layout_state, self.kw_state,
            self.struct_state, self.aux_state, self.json_state, self.cur_word_hash, self.counters, self.kw_counters,
            self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit, self._z_acc, self._z_regs,
        )
        if self.enable_latches:
            wq = (self.latch_flags & 8) != 0
            prow = self.tbl["ifeval_emit_prefixes"][torch.where(wq, 0, 1)]
            hp = m & (wq | ((self.latch_flags & 32) != 0))
            plen = torch.where(hp, prow[:, 0].clamp(0, 4), 0)
            act_p = plen > 0
            self.emit_queue = torch.cat([torch.where(hp[:, None], prow[:, 1:5], self.emit_queue[:, :4]), self.emit_queue[:, 4:]], -1)
            self.emit_len, self.emit_pos = torch.where(m, plen, self.emit_len), torch.where(m, act_p.long(), self.emit_pos)
            self.draining, self.last_emit = torch.where(m, act_p.long(), self.draining), torch.where(m, torch.where(act_p, prow[:, 1], -1), self.last_emit)

    @torch.no_grad()
    def current_step_output(self) -> TensorVmStepOut:
        in_a = self.in_assistant != 0
        emit_act = in_a & (self.draining != 0)
        emit_tok = torch.where(emit_act, self.last_emit.clamp(0, self.V - 1), 0)
        post_dg = (self.lane_mode == 0) & in_a & (self.draining == 0) & ((self.regs[:, 2] == 6) | (self.bool_kw == 57))
        if not self._has_cmask_rules:
            cmask = torch.where(post_dg[:, None], self._post_dg_allow, self._all_true_cmask) if self.mode in (0, 4) else self._all_true_cmask
        else:
            cmask = eval_ifeval_cmask_ssa(
                in_a, post_dg, emit_act, emit_tok, self.layout_state, self.struct_state, self.aux_state, self.json_state,
                self.counters, self.kw_counters, self.latch_flags, self.dyn_min_words, self.dyn_max_words,
                self.dyn_min_sentences, self.dyn_max_sentences, self.dyn_min_paragraphs, self.dyn_max_paragraphs,
                self.dyn_star_paragraphs, self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights,
                self.dyn_min_placeholders, self.dyn_min_cap_words, self.dyn_max_cap_words, self.dyn_ban_letter_mask,
                self.cur_word_hash, self.forbid_hashes, self.static_fb, self.min_w, self.has_static_mw, self.static_mw,
                self.min_s, self.req_cq, self.req_ps, self.has_min_kw, self.min_kw, self.json_inv_st, self.tbl,
            )
        res_delta = None
        if self.norm_weight is not None and self.lm_head_weight is not None:
            s = (self.norm_weight.float() + 1.0) if self.one_plus_norm else self.norm_weight.float()
            w_t = self.lm_head_weight.index_select(0, emit_tok).float() * torch.where(s.abs() > 1e-6, 1.0 / s, torch.zeros_like(s))[None, :]
            scaled = (w_t * (self.res_scale * torch.rsqrt((w_t * w_t).sum(-1, keepdim=True) + 1e-12))).to(self.lm_head_weight.dtype)
            res_delta = torch.where(emit_act[:, None], scaled, torch.zeros((self.B, self.norm_weight.shape[0]), device=self.dev, dtype=self.lm_head_weight.dtype))
        emit_l = torch.zeros((self.B, self.V), device=self.dev, dtype=torch.float32)
        emit_l.scatter_(1, emit_tok[:, None], torch.where(emit_act, self._bias_f32, self._zero_f32)[:, None])
        return TensorVmStepOut(emit_act, emit_tok, self.layout_state.clone(), self.kw_state.clone(), self.counters.clone(), self.kw_counters.clone(), cmask, res_delta, emit_l)

    @torch.no_grad()
    def arm_eos_rescue_from_logits(self, raw_logits: torch.Tensor, alive_mask: torch.Tensor | None = None) -> TensorVmStepOut:
        if self.enable_latches:
            am = self._all_true_b if alive_mask is None else alive_mask
            self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit = arm_eos_rescue_ssa(
                raw_logits, am, self.in_assistant, self.draining, self.layout_state, self.struct_state, self.aux_state,
                self.counters, self.kw_counters, self.latch_flags, self.dyn_min_words, self.dyn_min_sentences,
                self.dyn_min_paragraphs, self.dyn_star_paragraphs, self.dyn_min_bullets, self.dyn_min_highlights,
                self.dyn_min_placeholders, self.dyn_min_cap_words, self.emit_queue, self.emit_len, self.emit_pos,
                self.last_emit, self.V, self.min_w, self.min_s, self.req_cq, self.req_ps, self.has_min_kw, self.min_kw, self.tbl,
            )
        return self.current_step_output()

    def begin_assistant_turn(self, lane_mask: torch.Tensor | None = None) -> TensorVmStepOut:
        m = self._all_true_b if lane_mask is None else lane_mask.to(device=self.dev, dtype=torch.bool)
        self.turn_state = torch.where(m, self.asst_imstart_st, self.turn_state)
        self.in_assistant = torch.where(m, 1, self.in_assistant)
        self._enter_asst(m)
        return self.current_step_output()

    @torch.no_grad()
    def _run_step_core(self, tids: torch.Tensor, act_m: torch.Tensor) -> None:
        t = self.tbl
        if self.enable_latches:
            (
                row, run_alu, oob_dr, self.lane_mode, self.stack_ram, self.regs, self.acc, self.bool_kw,
                self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit,
                self.layout_state, self.kw_state, self.struct_state, self.aux_state, self.json_state, self.cur_word_hash,
                self.counters, self.kw_counters, self.turn_state, self.in_assistant,
                self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags,
                self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_max_sentences,
                self.dyn_min_paragraphs, self.dyn_max_paragraphs, self.dyn_star_paragraphs, self.dyn_cand_sections,
                self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights, self.dyn_min_placeholders,
                self.dyn_min_cap_words, self.dyn_max_cap_words, self.dyn_ban_letter_mask,
                self.forbid_hashes, self.forbid_cnt, self.p_layout_state, self.p_word_idx, self.p_num_word_idx,
                self.p_cmp_kind, self.in_cap_freq_clause, self.in_highlight_clause,
                self.p_forbid_mode, self.p_cur_word_hash, self.p_ban_letter_mode, self.p_letter_hash, self.p_letter_mask_acc,
            ) = self._pre_fn(
                tids, act_m, self.lane_mode, self.stack_ram, self.regs, self.acc, self.bool_kw,
                self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit,
                self.layout_state, self.kw_state, self.struct_state, self.aux_state, self.json_state, self.cur_word_hash,
                self.counters, self.kw_counters, self.turn_state, self.in_assistant,
                self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags,
                self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_max_sentences,
                self.dyn_min_paragraphs, self.dyn_max_paragraphs, self.dyn_star_paragraphs, self.dyn_cand_sections,
                self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights, self.dyn_min_placeholders,
                self.dyn_min_cap_words, self.dyn_max_cap_words, self.dyn_ban_letter_mask,
                self.forbid_hashes, self.forbid_cnt, self.p_layout_state, self.p_word_idx, self.p_num_word_idx,
                self.p_cmp_kind, self.in_cap_freq_clause, self.in_highlight_clause,
                self.p_forbid_mode, self.p_cur_word_hash, self.p_ban_letter_mode, self.p_letter_hash, self.p_letter_mask_acc,
                self._z_acc, self._z_regs, self.idx8,
                t["lexer_table"], t["tok_constraint_bits"], t["tok_ifeval_cls"], t["turn_state_flags"], t["turn_events"], t["turn_next_state"],
                t["layout_deltas"], t["layout_next_state"], t["struct_deltas"], t["struct_next_state"], t["aux_deltas"], t["aux_next_state"],
                t["json_next_state"], t["kw_deltas"], t["kw_next_state"], t["alu_pow10"], t["prompt_int_act"],
                t["prompt_latch_rule_hits"], t["prompt_latch_next_state"], t["ifeval_emit_prefixes"],
            )
            return
        (
            row, run_alu, oob_dr, self.lane_mode, self.stack_ram, self.regs, self.acc, self.bool_kw,
            self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit,
            self.layout_state, self.kw_state, self.struct_state, self.aux_state, self.json_state, self.cur_word_hash,
            self.counters, self.kw_counters, self.turn_state, self.in_assistant, self.p_latch_st,
        ) = self._pre_fn(
            tids, act_m, self.lane_mode, self.stack_ram, self.regs, self.acc, self.bool_kw,
            self.emit_queue, self.emit_len, self.emit_pos, self.draining, self.last_emit,
            self.layout_state, self.kw_state, self.struct_state, self.aux_state, self.json_state, self.cur_word_hash,
            self.counters, self.kw_counters, self.turn_state, self.in_assistant, self.p_latch_st,
            self._z_acc, self._z_regs,
            t["lexer_table"], t["tok_constraint_bits"], t["tok_ifeval_cls"], t["turn_state_flags"], t["turn_events"], t["turn_next_state"],
            t["layout_deltas"], t["layout_next_state"], t["struct_deltas"], t["struct_next_state"], t["aux_deltas"], t["aux_next_state"],
            t["json_next_state"], t["kw_deltas"], t["kw_next_state"], t["prompt_latch_rule_hits"], t["prompt_latch_next_state"],
        )
        for s in range(6):
            for sm, ufn in self._uop_fns:
                m_uop = (run_alu & (self.lane_mode == sm)) if self.mode == 4 else run_alu
                (
                    self.stack_ram, self.regs, self.acc, self.bool_kw,
                    self.emit_queue, self.emit_len, self.emit_pos, self.draining,
                ) = ufn(
                    m_uop, self.lane_mode, row[:, s], row[:, 6 + s], row[:, 12 + s],
                    self.stack_ram, self.regs, self.acc, self.bool_kw,
                    self.emit_queue, self.emit_len, self.emit_pos, self.draining,
                    self._z_acc, vm_z_regs := self._z_regs, self._z_op, self.idx16, self.idx128, self.p6, self.cands32,
                    t["alu_pow10"], t["alu_frac_scale"], t["alu_op_prec"], t["alu_uop_fsm"], t["bool_kw_trans"],
                    t["emit_symbols"], t["emit_head_space"], t["emit_head_nospace"], t["emit_full3"], t["emit_frac_tail"],
                )
        (
            self.stack_ram, self.acc, self.regs, self.emit_len, self.emit_pos, self.draining, self.last_emit,
        ) = self._post_fn(
            run_alu, oob_dr, self.lane_mode, self.stack_ram, self.acc, self.regs, self.emit_queue,
            self.emit_len, self.emit_pos, self.draining, self.last_emit, self._z_acc, vm_z_regs,
        )

    def step_batch(
        self,
        token_ids: torch.Tensor,
        *,
        lane_mask: torch.Tensor | None = None,
        compute_output: bool = True,
    ) -> TensorVmStepOut | None:
        tids = token_ids.to(device=self.dev, dtype=torch.long).contiguous()
        act_m = self._all_true_b if lane_mask is None else lane_mask.to(device=self.dev, dtype=torch.bool).contiguous()
        self._run_step_core(tids, act_m)
        if not compute_output:
            return None
        return self.current_step_output()
