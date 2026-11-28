"""Branchless PyTorch Declarative Tensor-Register VM (`worker_common.tensor_vm`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NamedTuple

from safetensors.torch import load_file
import torch

from .alu import (
    FRAC_LIMBS,
    MAX_EMIT,
    NUM_LIMBS,
    STACK_DEPTH,
    STACK_WIDTH,
    _P6_TUPLE,
    _borrow1000,
    _carry1000,
    _cmp_ge,
    _norm_zero,
)
from .core import (
    LATCH_SPECS,
    _COMPILED_POST_CACHE,
    _COMPILED_PRE_CACHE,
    _COMPILED_UOP_CACHE,
    _clear_gen_ssa,
    _reset_lanes_ssa,
    ensure_triton_cuda_env,
    make_pre_fn,
    make_uop_fn,
    post_uop_ssa,
)

MODES = {"arithmetic": 0, "boolean": 1, "dyck": 2, "sequence_sort": 3}
DIVS = {"exact_decimal": 0, "floor_integer": 1}
DYCKS = {"complete_closing": 0, "valid_invalid": 1, "complete_closing_spaced": 2}
SEPS = {"space": 0, "comma_space": 1}

TensorVmStepOut = NamedTuple(
    "TensorVmStepOut",
    [
        ("emit_active", torch.Tensor),
        ("emitted_tokens", torch.Tensor),
        ("layout_state", torch.Tensor),
        ("kw_state", torch.Tensor),
        ("counters", torch.Tensor),
        ("kw_counters", torch.Tensor),
        ("constraint_mask", torch.Tensor),
        ("residual_delta", torch.Tensor | None),
        ("emit_logit_delta", torch.Tensor),
    ],
)


class TorchTensorVm:
    """COMPLIANCE-legal branchless tensor-register VM with zero-copy `(norm, lm_head)` writes."""

    def __init__(
        self,
        bundle_dir: str | Path,
        batch_size: int = 1,
        device: str | torch.device = "cpu",
        norm_weight: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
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
        self.init_u = 0 if self.mode == 2 else 1
        self.p6 = torch.tensor(_P6_TUPLE, device=self.dev, dtype=torch.long)
        self.cands32 = torch.arange(32, device=self.dev, dtype=torch.long)
        self.idx16 = torch.arange(STACK_DEPTH, device=self.dev, dtype=torch.long)
        self.idx128 = torch.arange(MAX_EMIT, device=self.dev, dtype=torch.long)
        self._z_acc = torch.cat([torch.ones((self.B, 1), device=self.dev, dtype=torch.long), torch.zeros((self.B, NUM_LIMBS), device=self.dev, dtype=torch.long)], -1)
        self._z_regs = torch.zeros((self.B, 15), device=self.dev, dtype=torch.long)
        self._z_regs[:, 3], self._z_regs[:, 13] = self.init_u, 1
        self._z_op = torch.zeros((self.B, 1), device=self.dev, dtype=torch.long)
        self._all_true_b = torch.ones((self.B,), device=self.dev, dtype=torch.bool)
        self._all_true_cmask = torch.ones((self.B, self.V), device=self.dev, dtype=torch.bool)
        self._bias_f32 = torch.full((self.B,), self.emit_bias, device=self.dev, dtype=torch.float32)
        self._zero_f32 = torch.zeros((self.B,), device=self.dev, dtype=torch.float32)
        raw_pre = make_pre_fn(self.V, self.enable_latches, self.mode)
        raw_uop = make_uop_fn(self.mode, self.div_mode, self.dyck_out, self.sort_sep)
        self._pre_fn, self._uop_fn, self._post_fn = raw_pre, raw_uop, post_uop_ssa
        self.reset()
        if self.dev.type == "cuda" and os.environ.get("PORTIA_DISABLE_TORCH_COMPILE") != "1":
            ensure_triton_cuda_env()
            pre_key = (str(self.dev), self.B, self.V, self.enable_latches, self.mode, tuple((k, tuple(v.shape)) for k, v in sorted(self.tbl.items())))
            uop_key = (str(self.dev), self.B, self.mode, self.div_mode, self.dyck_out, self.sort_sep, int(self.tbl["bool_kw_trans"].shape[1]))
            post_key = (str(self.dev), self.B)
            try:
                with torch.no_grad():
                    c_pre = _COMPILED_PRE_CACHE.get(pre_key) or torch.compile(raw_pre, dynamic=False)
                    c_uop = raw_uop if self.enable_latches else (_COMPILED_UOP_CACHE.get(uop_key) or torch.compile(raw_uop, dynamic=False))
                    c_post = post_uop_ssa if self.enable_latches else (_COMPILED_POST_CACHE.get(post_key) or torch.compile(post_uop_ssa, dynamic=False))
                    self._pre_fn, self._uop_fn, self._post_fn = c_pre, c_uop, c_post
                    self._run_step_core(self._z_op[:, 0].contiguous(), self._all_true_b)
                    _COMPILED_PRE_CACHE[pre_key] = c_pre
                    if not self.enable_latches:
                        _COMPILED_UOP_CACHE[uop_key], _COMPILED_POST_CACHE[post_key] = c_uop, c_post
            except Exception:
                self._pre_fn, self._uop_fn, self._post_fn = raw_pre, raw_uop, post_uop_ssa
            self.reset()

    def reset(self) -> None:
        z = lambda *s: torch.zeros(s, device=self.dev, dtype=torch.long)
        self.stack_ram, self.regs, self.emit_queue = z(self.B, STACK_DEPTH, 14), self._z_regs.clone(), z(self.B, MAX_EMIT)
        self.acc = self._z_acc.clone()
        self.bool_kw, self.emit_len, self.emit_pos, self.draining = z(self.B), z(self.B), z(self.B), z(self.B)
        self.last_emit = torch.full((self.B,), -1, device=self.dev, dtype=torch.long)
        self.layout_state, self.kw_state, self.struct_state, self.json_state = z(self.B), z(self.B), z(self.B), z(self.B)
        self.counters = z(self.B, int(self.manifest.get("num_layout_counters", 12)))
        self.kw_counters = z(self.B, max(1, int(self.manifest["num_keywords"])))
        init_ts = 0 if (self.step_prompt and self.enable_latches) else self.asst_locked_st
        init_ia = 0 if (self.step_prompt and self.enable_latches) else 1
        self.turn_state = torch.full((self.B,), init_ts, device=self.dev, dtype=torch.long)
        self.in_assistant = torch.full((self.B,), init_ia, device=self.dev, dtype=torch.long)
        self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags = z(self.B), z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_min_paragraphs = z(self.B), z(self.B), z(self.B), z(self.B)
        self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights = z(self.B), z(self.B), z(self.B)

    def _reset_lanes(self, m: torch.Tensor) -> None:
        self.stack_ram, self.acc, self.regs = _reset_lanes_ssa(m, self.stack_ram, self.acc, self.regs, self._z_acc, self._z_regs)

    def _enter_asst(self, m: torch.Tensor) -> None:
        (
            self.stack_ram, self.acc, self.regs, self.bool_kw, self.layout_state, self.kw_state,
            self.struct_state, self.json_state, self.counters, self.kw_counters, self.emit_queue,
            self.emit_len, self.emit_pos, self.draining, self.last_emit,
        ) = _clear_gen_ssa(
            m, self.stack_ram, self.acc, self.regs, self.bool_kw, self.layout_state, self.kw_state,
            self.struct_state, self.json_state, self.counters, self.kw_counters, self.emit_queue,
            self.emit_len, self.emit_pos, self.draining, self.last_emit, self._z_acc, self._z_regs,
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
        post_dg = (self.mode == 0) & in_a & (self.draining == 0) & (self.regs[:, 2] == 6)
        if not self._has_cmask_rules:
            cmask = ((self.tbl["tok_constraint_bits"][None, :] & torch.where(post_dg, 32, 0)[:, None]) == 0) if self.mode == 0 else self._all_true_cmask
        else:
            lf, q = self.latch_flags, self.counters[:, 5]
            wq, ej, et, e2 = (lf & 8) != 0, (lf & 32) != 0, (lf & 64) != 0, (lf & 128) != 0
            ecq, eps = wq | self.req_cq, ((lf & 16) != 0) | self.req_ps
            min_w, min_s = self.dyn_min_words.clamp(min=self.min_w), self.dyn_min_sentences.clamp(min=self.min_s)
            blk = (ecq & ((q & 1) != 0)) | (wq & (q <= 0)) | (eps & (self.counters[:, 6] <= 0)) | ((min_w > 0) & (self.counters[:, 0] < min_w))
            blk = blk | ((min_s > 0) & ((self.counters[:, 1] + self.tbl["layout_stop_sentence_bonus"][self.layout_state]) < min_s)) | ((self.dyn_min_paragraphs > 0) & (self.counters[:, 2] < self.dyn_min_paragraphs))
            kw_blk = (self.kw_counters[:, : self.min_kw.shape[0]] < self.min_kw[None, :]).any(-1) if self.has_min_kw else torch.zeros_like(in_a)
            blk = (
                blk
                | ((self.dyn_min_bullets > 0) & (self.counters[:, 3] < self.dyn_min_bullets))
                | ((self.dyn_min_highlights > 0) & (self.counters[:, 9] < self.dyn_min_highlights))
                | (et & (self.counters[:, 10] < 1))
                | (e2 & (self.counters[:, 11] != 1))
                | (ej & (self.tbl["json_valid_stop"][self.json_state] == 0))
                | kw_blk
            )
            raw_fb = (
                torch.full((self.B,), self.static_fb, device=self.dev, dtype=torch.long)
                | torch.where((lf & 1) != 0, 1, 0)
                | torch.where((lf & 2) != 0, 8, 0)
                | torch.where((lf & 4) != 0, 16, 0)
                | torch.where(blk, 4, 0)
                | torch.where(post_dg, 32, 0)
            )
            fb = torch.where(in_a, raw_fb, 0)
            tbits, lcls, icls = self.tbl["tok_constraint_bits"], self.tbl["lexer_table"][:, 22], self.tbl["tok_ifeval_cls"]
            cmask = (tbits[None, :] & fb[:, None]) == 0
            ld_lane = self.tbl["layout_deltas"][self.layout_state]
            has_mw = in_a & ((self.dyn_max_words > 0) | self.has_static_mw)
            smw = torch.full_like(self.dyn_max_words, self.static_mw)
            raw_mw = torch.where((self.dyn_max_words > 0) & self.has_static_mw, torch.minimum(self.dyn_max_words, smw), torch.where(self.dyn_max_words > 0, self.dyn_max_words, smw))
            ok_w_cls = (~has_mw[:, None]) | ((self.counters[:, 0:1] + ld_lane[:, :, 0]) <= torch.maximum(raw_mw, min_w)[:, None])
            has_mb = in_a & (self.dyn_max_bullets > 0)
            ok_b_cls = (~has_mb[:, None]) | ((self.counters[:, 3:4] + ld_lane[:, :, 3]) <= torch.maximum(self.dyn_max_bullets, self.dyn_min_bullets)[:, None])
            cmask = cmask & (ok_w_cls & ok_b_cls)[:, lcls]
            if self.enable_latches:
                ok_st_cls = (~(in_a & e2 & (self.counters[:, 11] >= 1))[:, None]) | (self.tbl["struct_deltas"][self.struct_state, :, 2] <= 0)
                ok_js_cls = self.tbl["json_next_state"][self.json_state] != self.json_inv_st
                need_js = (in_a & ej & (self.json_state != self.json_inv_st))[:, None] & ((tbits & 4) == 0)[None, :]
                cmask = cmask & ok_st_cls[:, icls[:, 0]] & ((~need_js) | ok_js_cls[:, icls[:, 1]])
        res_delta = None
        if self.norm_weight is not None and self.lm_head_weight is not None:
            s = (self.norm_weight.float() + 1.0) if self.one_plus_norm else self.norm_weight.float()
            w_t = self.lm_head_weight.index_select(0, emit_tok).float() * torch.where(s.abs() > 1e-6, 1.0 / s, torch.zeros_like(s))[None, :]
            scaled = (w_t * (self.res_scale * torch.rsqrt((w_t * w_t).sum(-1, keepdim=True) + 1e-12))).to(self.lm_head_weight.dtype)
            res_delta = torch.where(emit_act[:, None], scaled, torch.zeros((self.B, self.norm_weight.shape[0]), device=self.dev, dtype=self.lm_head_weight.dtype))
        emit_l = torch.zeros((self.B, self.V), device=self.dev, dtype=torch.float32)
        emit_l.scatter_(1, emit_tok[:, None], torch.where(emit_act, self._bias_f32, self._zero_f32)[:, None])
        return TensorVmStepOut(emit_act, emit_tok, self.layout_state.clone(), self.kw_state.clone(), self.counters.clone(), self.kw_counters.clone(), cmask, res_delta, emit_l)

    def begin_assistant_turn(self, lane_mask: torch.Tensor | None = None) -> TensorVmStepOut:
        m = self._all_true_b if lane_mask is None else lane_mask.to(device=self.dev, dtype=torch.bool)
        self.turn_state = torch.where(m, self.asst_imstart_st, self.turn_state)
        self.in_assistant = torch.where(m, 1, self.in_assistant)
        self._enter_asst(m)
        return self.current_step_output()

    @torch.no_grad()
    def _run_step_core(self, tids: torch.Tensor, act_m: torch.Tensor) -> None:
        t = self.tbl
        (
            row, run_alu, oob_dr, self.stack_ram, self.regs, self.acc, self.bool_kw, self.emit_queue,
            self.emit_len, self.emit_pos, self.draining, self.last_emit, self.layout_state, self.kw_state,
            self.struct_state, self.json_state, self.counters, self.kw_counters, self.turn_state, self.in_assistant,
            self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags,
            self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_min_paragraphs,
            self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights,
        ) = self._pre_fn(
            tids, act_m, self.stack_ram, self.regs, self.acc, self.bool_kw, self.emit_queue,
            self.emit_len, self.emit_pos, self.draining, self.last_emit, self.layout_state, self.kw_state,
            self.struct_state, self.json_state, self.counters, self.kw_counters, self.turn_state, self.in_assistant,
            self.p_latch_st, self.p_int_st, self.p_dig_acc, self.last_prompt_int, self.latch_flags,
            self.dyn_min_words, self.dyn_max_words, self.dyn_min_sentences, self.dyn_min_paragraphs,
            self.dyn_min_bullets, self.dyn_max_bullets, self.dyn_min_highlights, self._z_acc, self._z_regs,
            t["lexer_table"], t["tok_ifeval_cls"], t["turn_state_flags"], t["turn_events"], t["turn_next_state"],
            t["layout_deltas"], t["layout_next_state"], t["struct_deltas"], t["struct_next_state"], t["json_next_state"],
            t["kw_deltas"], t["kw_next_state"], t["alu_pow10"], t["prompt_int_act"], t["prompt_latch_rule_hits"],
            t["prompt_latch_next_state"], t["ifeval_emit_prefixes"],
        )
        if not self.enable_latches:
            for s in range(6):
                (
                    self.stack_ram, self.regs, self.acc, self.bool_kw,
                    self.emit_queue, self.emit_len, self.emit_pos, self.draining,
                ) = self._uop_fn(
                    run_alu, row[:, s], row[:, 6 + s], row[:, 12 + s],
                    self.stack_ram, self.regs, self.acc, self.bool_kw,
                    self.emit_queue, self.emit_len, self.emit_pos, self.draining,
                    self._z_acc, self._z_regs, self._z_op, self.idx16, self.idx128, self.p6, self.cands32,
                    t["alu_pow10"], t["alu_frac_scale"], t["alu_op_prec"], t["alu_uop_fsm"], t["bool_kw_trans"],
                    t["emit_symbols"], t["emit_head_space"], t["emit_head_nospace"], t["emit_full3"], t["emit_frac_tail"],
                )
            (
                self.stack_ram, self.acc, self.regs, self.emit_len, self.emit_pos, self.draining, self.last_emit,
            ) = self._post_fn(
                run_alu, oob_dr, self.stack_ram, self.acc, self.regs, self.emit_queue,
                self.emit_len, self.emit_pos, self.draining, self.last_emit, self._z_acc, self._z_regs,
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
