"""Apply the conditional plan gear shift and generate constrained payload tokens."""
from __future__ import annotations

from .. import step_batcher as _pkg

from collections import deque
from typing import Any

from worker_common.utf8_stream import IncrementalUtf8Decoder
from ..tml_native_bash import decode_tml_native_bash_siblings, decode_tml_native_bash_turn
from .lookahead import _sample_markdown_token


class _OptionCPayload:
    def decode(self):
        if self.is_tml_native_bash:
            yield from decode_tml_native_bash_turn(self)
            return
        # Beat 3 (Conditional Intra-CoT Gear-Shift + Post-Plan Opcode Re-Sample):
        from ...engine import TOK_END_MESSAGE, TOK_MESSAGE_MODEL

        tentative_gear = self.tentative_branch.plan_gear_shift
        # Budget exhaustion can leave a partial heading, fence or UTF-8 sequence.
        # Such a prefix keeps its truncation receipt and cannot take a plan header.
        if (
            tentative_gear is not None and self.open_thinking_envelope and self.tip_ckpt is not None
            and not self.orient_truncated and self.thinking_matcher.is_accepting()
        ):
            self.executed_plan_gear = tentative_gear
            _pkg.crop_tip_exact(self.slot, 2, self.tip_ckpt, topology=self.eng.topology)
            if self.clause_mass_acc is not None and self.pre_lookahead_clause_mass is not None:
                self.clause_mass_acc.copy_(self.pre_lookahead_clause_mass)
            self.resolved_plan_bank = self.eff_sb.resolve_bank_key(self.executed_plan_gear.plan_bank)
            if self.executed_plan_gear.arm_visit41_deflator and self.deflator is not None:
                self.deflator.arm(reset_window_budget=(self.raw_deflator_spec is None))
            elif self.raw_deflator_spec is None and self.deflator is not None:
                self.deflator.disarm_explicit()

            self.plan_hdr_token_ids = self.eng.plain_codec.encode_plain(self.executed_plan_gear.section_header_markdown)
            if self.plan_hdr_token_ids:
                if not self.thinking_matcher.consume_tokens(self.plan_hdr_token_ids):
                    raise ValueError("plan header is not a legal continuation of MarkdownDoc")
                _, anc_plan_hdr = yield from self._forward_chunk_on_slot(
                    self.resolved_plan_bank,
                    self.plan_hdr_token_ids,
                    want_anchor=(self.need_anchors and "cot_mid_realization" not in self.captured_anchors_by_kind),
                )
                if anc_plan_hdr is not None and "cot_mid_realization" not in self.captured_anchors_by_kind:
                    self.captured_anchors_by_kind["cot_mid_realization"] = anc_plan_hdr

            plan_utf8 = _pkg.IncrementalUtf8Decoder()
            plan_pieces: list[str] = []
            saw_end_plan = self.executed_plan_gear.max_plan_tokens == 0
            for _ in range(self.executed_plan_gear.max_plan_tokens):
                p_logits = self.slot.last_logits.detach().float().clone()
                pl_tid = _sample_markdown_token(
                    self.eng, self.thinking_matcher, p_logits, self.slot.bitmask_slot_idx,
                    self.generator, self.temperature, self.min_p, TOK_END_MESSAGE,
                )
                if pl_tid == TOK_END_MESSAGE:
                    saw_end_plan = True
                    break
                self.plan_body_token_ids.append(pl_tid)
                plan_pieces.append(plan_utf8.push_token_bytes(self.eng._raw_token_bytes(pl_tid), final=False))
                yield _pkg.BatchStepCursor(
                    slot=self.slot,
                    token_id=pl_tid,
                    resolved_bank=self.resolved_plan_bank,
                    record_token=True,
                    sidecar_bank=self.eff_sb,
                    active_thinking=True,
                    deflator=self.deflator,
                    clause_token_spans=self.clause_spans,
                    clause_mass_acc=self.clause_mass_acc,
                )

            tail = plan_utf8.push_token_bytes(b"", final=True)
            if saw_end_plan:
                plan_pieces.append(tail)
            plan_body_text = "".join(plan_pieces)
            plan_truncated = (not saw_end_plan) and (self.executed_plan_gear.max_plan_tokens > 0)
            self.thinking_truncated = self.budget_policy.close(
                plan_truncated, "PlanBody", self.executed_plan_gear.max_plan_tokens, self.slot_id
            )
            if self.plan_hdr_token_ids or self.plan_body_token_ids:
                self.plan_section_md = self.executed_plan_gear.section_header_markdown + plan_body_text

            post_plan_think = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
            cs_re_orient, anc_re_handoff = yield from self._forward_chunk_on_slot(
                self.resolved_orient_bank,
                post_plan_think,
                cap_sites=self.capture_sites,
                cap_res=self.capture_residual,
                want_anchor=self.need_anchors,
            )
            if cs_re_orient:
                self.captured_sites_final.update(cs_re_orient)
            if anc_re_handoff is not None:
                self.captured_anchors_by_kind[_pkg.AnchorKind.COT_END_HANDOFF.value] = anc_re_handoff

            self.handoff_logits_snapshot = self.slot.last_logits.detach().clone() if self.slot.last_logits is not None else None
            self.chosen_branch = _pkg._sample_branch_from_logits(
                self.eng,
                self.branches,
                self.slot.last_logits,
                temperature=self.temperature,
                min_p=self.min_p,
                generator=self.generator,
            )

        # Forward single-token `ExoChannel` opcode (`ModeLabel`) under `OrientTrunk`:
        chosen_tok_id = self.chosen_branch.token_id
        if _pkg.AnchorKind.COT_END_HANDOFF.value in self.captured_anchors_by_kind:
            self.captured_anchors_by_kind[_pkg.AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(
                chosen_tok_id
            )
        want_hinge_anchor = self.need_anchors and "code_fence_hinge" in self.parsed_anchor_kinds
        mode_step_res = yield _pkg.BatchStepCursor(
            slot=self.slot,
            token_id=chosen_tok_id,
            resolved_bank=self.resolved_orient_bank,
            record_token=True,
            sidecar_bank=self.eff_sb,
            clause_token_spans=self.clause_spans,
            clause_mass_acc=self.clause_mass_acc,
            anchor_site_steps=self.anchor_site_steps if want_hinge_anchor else None,
            anchor_named_spans=self.anchor_named_spans if want_hinge_anchor else None,
        )
        if want_hinge_anchor and (packed_mode := self._pack_step_anchor(mode_step_res)) is not None:
            self.captured_anchors_by_kind["code_fence_hinge"] = packed_mode

        # Beat 4 (Direct Held-Karp Payload):
        self.resolved_payload_bank = self.eff_sb.resolve_bank_key(self.chosen_branch.payload_bank)
        matcher = self.eng.grammar_cache.acquire_matcher(self.chosen_branch.payload_grammar)
        self.hud_token_ids: list[int] = []
        self.injected_hud: str | None = None
        if self.chosen_branch.prefill_hud_text is not None:
            self.hud_token_ids = self.eng.plain_codec.encode_plain(self.chosen_branch.prefill_hud_text)
            if self.hud_token_ids:
                if matcher is not None:
                    matcher = self.eng.grammar_cache.fast_forward_prefix(
                        matcher,
                        header_prefix_text=self.chosen_branch.prefill_hud_text,
                        header_token_ids=self.hud_token_ids,
                        ll_tokenizer=self.eng.ll_tokenizer,
                    )
                _, anc_hud = yield from self._forward_chunk_on_slot(
                    self.resolved_payload_bank,
                    self.hud_token_ids,
                    want_anchor=want_hinge_anchor,
                )
                if anc_hud is not None:
                    self.captured_anchors_by_kind["code_fence_hinge"] = anc_hud
                self.injected_hud = self.chosen_branch.prefill_hud_text

        self.payload_token_ids: list[int] = []
        payload_utf8 = _pkg.IncrementalUtf8Decoder()
        payload_pieces: list[str] = []
        self.closed_with_end_msg = False
        require_non_ws = matcher is None
        has_non_ws_payload = False
        recorded_unforced_hinge = False

        while len(self.payload_token_ids) < self.chosen_branch.max_payload_tokens:
            if (
                matcher is not None
                and not matcher.is_accepting()
                and hasattr(matcher, "compute_ff_tokens")
            ):
                rem_budget = self.chosen_branch.max_payload_tokens - len(self.payload_token_ids)
                ff_raw = [
                    int(t)
                    for t in _pkg.itertools.takewhile(
                        lambda tok: 0 <= int(tok) < self.eng.natural_vocab_limit,
                        matcher.compute_ff_tokens(),
                    )
                ]
                if 0 < len(ff_raw) <= rem_budget:
                    ff_tids = ff_raw
                    if not matcher.consume_tokens(ff_tids):
                        raise RuntimeError(
                            f"llguidance matcher rejected ff_tokens {ff_tids}: {matcher.get_error()}"
                        )
                    for ft in ff_tids:
                        piece = payload_utf8.push_token_bytes(self.eng._raw_token_bytes(ft), final=False)
                        if piece.strip():
                            has_non_ws_payload = True
                        payload_pieces.append(piece)
                    self.payload_token_ids.extend(ff_tids)
                    _, anc_ff = yield from self._forward_chunk_on_slot(
                        self.resolved_payload_bank,
                        ff_tids,
                        want_anchor=(want_hinge_anchor and not recorded_unforced_hinge),
                    )
                    if anc_ff is not None and not recorded_unforced_hinge:
                        self.captured_anchors_by_kind["code_fence_hinge"] = anc_ff
                    continue

            step_idx = len(self.payload_token_ids)
            p_logits = self.slot.last_logits.detach().float().clone()
            if require_non_ws and not has_non_ws_payload:
                self.eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                    p_logits,
                    allow_stop=False,
                    legal_stop_token_ids=(TOK_END_MESSAGE,),
                    slot_idx=self.slot.bitmask_slot_idx,
                )
                for ws_str in (" ", "\t", "\n", "\r"):
                    if step_idx == self.chosen_branch.max_payload_tokens - 1:
                        for ws_tid in self.eng.plain_codec.encode_plain(ws_str):
                            if 0 <= ws_tid < int(p_logits.shape[-1]):
                                p_logits[ws_tid] = float("-inf")
            else:
                self.eng.bitmask_buffer.apply_matcher_mask_inplace(
                    matcher,
                    p_logits,
                    legal_stop_token_ids=(TOK_END_MESSAGE,),
                    slot_idx=self.slot.bitmask_slot_idx,
                )
            p_tid = self.eng._sample_from_logits(
                p_logits,
                temperature=self.temperature,
                min_p=self.min_p,
                generator=self.generator,
                empty_error="No legal payload tokens remain under payload_grammar",
            )
            if p_tid == TOK_END_MESSAGE:
                self.closed_with_end_msg = True
                break
            if matcher is not None:
                if not matcher.consume_token(p_tid):
                    payload_utf8.reset()
                    self.slot.utf8_decoder.reset()
                    raise RuntimeError(
                        f"llguidance matcher rejected payload token {p_tid}: {matcher.get_error()}"
                    )
            recorded_unforced_hinge = True
            self.payload_token_ids.append(p_tid)
            piece = payload_utf8.push_token_bytes(self.eng._raw_token_bytes(p_tid), final=False)
            if piece.strip():
                has_non_ws_payload = True
            payload_pieces.append(piece)
            yield _pkg.BatchStepCursor(
                slot=self.slot,
                token_id=p_tid,
                resolved_bank=self.resolved_payload_bank,
                record_token=True,
                sidecar_bank=self.eff_sb,
                clause_token_spans=self.clause_spans,
                clause_mass_acc=self.clause_mass_acc,
            )

        payload_pieces.append(payload_utf8.push_token_bytes(b"", final=True))
        self.raw_payload = "".join(payload_pieces)
        self.payload_truncated = not self.closed_with_end_msg


class _SiblingsPayload:
    def decode(self):
        if self.is_tml_native_bash:
            decode_tml_native_bash_siblings(self)
            return
        # ── Beat 2 Opcode Latch across `K` siblings ──────────────────────────────────────────────────
        from ...engine import TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING

        for k in range(self.k_siblings):
            self.handoff_logits_per_sib[k] = self.cur_logits[k].detach().clone()
        self.tentative_branches: list[Any] = [
            _pkg._sample_branch_from_logits(
                self.eng,
                self.branches,
                self.cur_logits[k],
                temperature=self.temperature,
                min_p=self.min_p,
                generator=self.lookahead_generators[k],
            )
            for k in range(self.k_siblings)
        ]
        self.chosen_branches: list[Any] = list(self.tentative_branches)
        self.executed_plan_gears: list[Any] = [None for _ in range(self.k_siblings)]

        # ── Beat 3 Conditional Intra-CoT Gear-Shift (`crop_sibling_tip(k, 2)`) + Re-Sample ──────────
        self.plan_hdr_tokens_per_sib: list[list[int]] = [[] for _ in range(self.k_siblings)]
        self.plan_body_tokens_per_sib: list[list[int]] = [[] for _ in range(self.k_siblings)]
        self.plan_section_md_per_sib: list[str | None] = [None for _ in range(self.k_siblings)]
        self.resolved_plan_bank_per_sib: list[str] = [_pkg.BASE_BANK for _ in range(self.k_siblings)]

        gear_sibs = [
            k
            for k in range(self.k_siblings)
            if self.open_thinking_envelope and self.tentative_branches[k].plan_gear_shift is not None
            and not self.orient_truncated_per_sib[k] and self.thinking_matchers[k].is_accepting()
        ]
        if gear_sibs:
            for k in gear_sibs:
                self.radix_cache.crop_sibling_tip(k, 2)
                if self.clause_mass_per_sib is not None and self.pre_lookahead_clause_mass is not None:
                    self.clause_mass_per_sib[k].copy_(self.pre_lookahead_clause_mass[k])
                gear_k = self.tentative_branches[k].plan_gear_shift
                assert gear_k is not None
                self.executed_plan_gears[k] = gear_k
                self.resolved_plan_bank_per_sib[k] = self.eff_sb.resolve_bank_key(gear_k.plan_bank)
                self.plan_hdr_tokens_per_sib[k] = self.eng.plain_codec.encode_plain(gear_k.section_header_markdown)
                if not self.thinking_matchers[k].consume_tokens(self.plan_hdr_tokens_per_sib[k]):
                    raise ValueError("plan header is not a legal continuation of MarkdownDoc")
                if gear_k.arm_visit41_deflator:
                    self.steppers[k].max_tokens = max(self.steppers[k].max_tokens, gear_k.max_plan_tokens)
                    self.steppers[k].arm(reset_window_budget=True)
                else:
                    self.steppers[k].disarm_explicit()

            max_hdr_steps = max((len(self.plan_hdr_tokens_per_sib[k]) for k in gear_sibs), default=0)
            for h_pos in range(max_hdr_steps):
                hdr_sibs = [k for k in gear_sibs if h_pos < len(self.plan_hdr_tokens_per_sib[k])]
                hdr_tids = [self.plan_hdr_tokens_per_sib[k][h_pos] for k in hdr_sibs]
                hdr_banks = [self.resolved_plan_bank_per_sib[k] for k in hdr_sibs]
                hdr_anc_mask = [
                    self.need_anchors
                    and (h_pos == len(self.plan_hdr_tokens_per_sib[k]) - 1)
                    and (_pkg.AnchorKind.COT_MID_REALIZATION.value not in self.captured_anchors_per_sib[k])
                    for k in hdr_sibs
                ]
                _, anc_hdr = self._step_radix_1tok(
                    hdr_sibs,
                    hdr_tids,
                    hdr_banks,
                    anchor_mask=hdr_anc_mask,
                )
                for local_i, sib_k in enumerate(hdr_sibs):
                    if (
                        anc_hdr[local_i] is not None
                        and _pkg.AnchorKind.COT_MID_REALIZATION.value not in self.captured_anchors_per_sib[sib_k]
                    ):
                        self.captured_anchors_per_sib[sib_k][_pkg.AnchorKind.COT_MID_REALIZATION.value] = (
                            anc_hdr[local_i]  # type: ignore[assignment]
                        )

            plan_utf8s = {k: _pkg.IncrementalUtf8Decoder() for k in gear_sibs}
            plan_pieces_map: dict[int, list[str]] = {k: [] for k in gear_sibs}
            saw_end_plan = {
                k: (self.executed_plan_gears[k].max_plan_tokens == 0) for k in gear_sibs
            }
            max_gear_budget = max(
                (self.executed_plan_gears[k].max_plan_tokens for k in gear_sibs),
                default=0,
            )
            for _ in range(max_gear_budget):
                act_plan = [
                    k
                    for k in gear_sibs
                    if not saw_end_plan[k]
                    and len(self.plan_body_tokens_per_sib[k]) < self.executed_plan_gears[k].max_plan_tokens
                ]
                if not act_plan:
                    break
                fwd_p_sibs: list[int] = []
                fwd_p_tids: list[int] = []
                for k in act_plan:
                    p_logits = self.cur_logits[k].clone()
                    pl_tid = _sample_markdown_token(
                        self.eng, self.thinking_matchers[k], p_logits, k,
                        self.generators[k], self.temperature, self.min_p, TOK_END_MESSAGE,
                    )
                    if pl_tid == TOK_END_MESSAGE:
                        saw_end_plan[k] = True
                    else:
                        self.plan_body_tokens_per_sib[k].append(pl_tid)
                        plan_pieces_map[k].append(
                            plan_utf8s[k].push_token_bytes(self.eng._raw_token_bytes(pl_tid), final=False)
                        )
                        fwd_p_sibs.append(k)
                        fwd_p_tids.append(pl_tid)
                if not fwd_p_sibs:
                    break
                self._step_radix_1tok(
                    fwd_p_sibs,
                    fwd_p_tids,
                    [self.resolved_plan_bank_per_sib[k] for k in fwd_p_sibs],
                    active_steppers=[
                        self.steppers[k] if self.executed_plan_gears[k].arm_visit41_deflator else None
                        for k in fwd_p_sibs
                    ],
                    passive_steppers=[
                        None if self.executed_plan_gears[k].arm_visit41_deflator else self.steppers[k]
                        for k in fwd_p_sibs
                    ],
                )

            for k in gear_sibs:
                gear_k = self.executed_plan_gears[k]
                assert gear_k is not None
                tail = plan_utf8s[k].push_token_bytes(b"", final=True)
                if saw_end_plan[k]:
                    plan_pieces_map[k].append(tail)
                plan_body_txt = "".join(plan_pieces_map[k])
                plan_trunc_k = (not saw_end_plan[k]) and (gear_k.max_plan_tokens > 0)
                self.thinking_truncated[k] = self.budget_policy.close(
                    plan_trunc_k, "PlanBody", gear_k.max_plan_tokens,
                    self.target_kv_slots[k] if self.target_kv_slots else self.slot_id,
                )
                if self.plan_hdr_tokens_per_sib[k] or self.plan_body_tokens_per_sib[k]:
                    self.plan_section_md_per_sib[k] = gear_k.section_header_markdown + plan_body_txt

            self._step_radix_1tok(
                gear_sibs,
                [TOK_END_MESSAGE] * len(gear_sibs),
                [self.resolved_orient_bank] * len(gear_sibs),
            )
            cs_re_b3, anc_re_b3 = self._step_radix_1tok(
                gear_sibs,
                [TOK_MESSAGE_MODEL] * len(gear_sibs),
                [self.resolved_orient_bank] * len(gear_sibs),
                want_site_capture=bool(self.site_target_map),
                anchor_mask=[self.need_anchors] * len(gear_sibs),
            )
            for local_i, sib_k in enumerate(gear_sibs):
                if cs_re_b3[local_i]:
                    self.captured_sites_per_sib[sib_k].update(cs_re_b3[local_i])
                if anc_re_b3[local_i] is not None:
                    self.captured_anchors_per_sib[sib_k][_pkg.AnchorKind.COT_END_HANDOFF.value] = (
                        anc_re_b3[local_i]  # type: ignore[assignment]
                    )
                self.handoff_logits_per_sib[sib_k] = self.cur_logits[sib_k].detach().clone()
                self.chosen_branches[sib_k] = _pkg._sample_branch_from_logits(
                    self.eng,
                    self.branches,
                    self.cur_logits[sib_k],
                    temperature=self.temperature,
                    min_p=self.min_p,
                    generator=self.generators[sib_k],
                )

        # ── ModeLabel (`[K, 1, D]` Batched across all `K` siblings) ──────────────────────────────────
        for k in range(self.k_siblings):
            if _pkg.AnchorKind.COT_END_HANDOFF.value in self.captured_anchors_per_sib[k]:
                self.captured_anchors_per_sib[k][_pkg.AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(
                    self.chosen_branches[k].token_id
                )
        _, anc_mode = self._step_radix_1tok(
            self.all_sibs,
            [int(self.chosen_branches[k].token_id) for k in range(self.k_siblings)],
            [self.resolved_orient_bank] * self.k_siblings,
            anchor_mask=[self.want_hinge_anchor] * self.k_siblings,
        )
        for k in range(self.k_siblings):
            if self.want_hinge_anchor and anc_mode[k] is not None:
                self.captured_anchors_per_sib[k][_pkg.AnchorKind.CODE_FENCE_HINGE.value] = anc_mode[k]  # type: ignore[assignment]

        # ── Beat 4 Direct Held-Karp Payload (`[B <= K, 1, D]` Batched across `K` siblings) ───────────
        self.resolved_payload_banks = [
            self.eff_sb.resolve_bank_key(self.chosen_branches[k].payload_bank)
            for k in range(self.k_siblings)
        ]
        matchers = [
            self.eng.grammar_cache.acquire_matcher(self.chosen_branches[k].payload_grammar)
            for k in range(self.k_siblings)
        ]
        self.hud_tokens_per_sib: list[list[int]] = [[] for _ in range(self.k_siblings)]
        self.injected_hud_per_sib: list[str | None] = [None for _ in range(self.k_siblings)]
        for k in range(self.k_siblings):
            hud_txt = self.chosen_branches[k].prefill_hud_text
            if hud_txt is not None:
                h_tids = self.eng.plain_codec.encode_plain(hud_txt)
                if h_tids:
                    self.hud_tokens_per_sib[k] = h_tids
                    self.injected_hud_per_sib[k] = hud_txt
                    if matchers[k] is not None:
                        matchers[k] = self.eng.grammar_cache.fast_forward_prefix(
                            matchers[k],
                            header_prefix_text=hud_txt,
                            header_token_ids=h_tids,
                            ll_tokenizer=self.eng.ll_tokenizer,
                        )

        max_hud_steps = max((len(self.hud_tokens_per_sib[k]) for k in range(self.k_siblings)), default=0)
        for h_pos in range(max_hud_steps):
            h_sibs = [k for k in range(self.k_siblings) if h_pos < len(self.hud_tokens_per_sib[k])]
            h_tids = [self.hud_tokens_per_sib[k][h_pos] for k in h_sibs]
            h_banks = [self.resolved_payload_banks[k] for k in h_sibs]
            h_anc_mask = [self.want_hinge_anchor and (h_pos == len(self.hud_tokens_per_sib[k]) - 1) for k in h_sibs]
            _, anc_hud_list = self._step_radix_1tok(
                h_sibs,
                h_tids,
                h_banks,
                anchor_mask=h_anc_mask,
            )
            for local_i, sib_k in enumerate(h_sibs):
                if self.want_hinge_anchor and anc_hud_list[local_i] is not None:
                    self.captured_anchors_per_sib[sib_k][_pkg.AnchorKind.CODE_FENCE_HINGE.value] = (
                        anc_hud_list[local_i]  # type: ignore[assignment]
                    )

        self.payload_tokens_per_sib: list[list[int]] = [[] for _ in range(self.k_siblings)]
        payload_utf8s: list[IncrementalUtf8Decoder] = [
            _pkg.IncrementalUtf8Decoder() for _ in range(self.k_siblings)
        ]
        payload_pieces_per_sib: list[list[str]] = [[] for _ in range(self.k_siblings)]
        self.closed_with_end_msg: list[bool] = [False for _ in range(self.k_siblings)]
        payload_done: list[bool] = [False for _ in range(self.k_siblings)]
        has_non_ws_payload: list[bool] = [False for _ in range(self.k_siblings)]
        recorded_unforced_hinge: list[bool] = [False for _ in range(self.k_siblings)]
        pending_ff_queues: list[deque[tuple[int, bool]]] = [_pkg.deque() for _ in range(self.k_siblings)]

        while True:
            active_pay: list[int] = [
                k
                for k in range(self.k_siblings)
                if not payload_done[k]
                and (
                    bool(pending_ff_queues[k])
                    or len(self.payload_tokens_per_sib[k]) < self.chosen_branches[k].max_payload_tokens
                )
            ]
            if not active_pay:
                break

            fwd_pay_sibs: list[int] = []
            fwd_pay_tids: list[int] = []
            fwd_pay_anc: list[bool] = []

            for k in active_pay:
                if pending_ff_queues[k]:
                    ff_tok, want_ff_anc = pending_ff_queues[k].popleft()
                    fwd_pay_sibs.append(k)
                    fwd_pay_tids.append(ff_tok)
                    fwd_pay_anc.append(want_ff_anc)
                    continue

                m_k = matchers[k]
                max_p_toks = self.chosen_branches[k].max_payload_tokens
                if (
                    m_k is not None
                    and not m_k.is_accepting()
                    and hasattr(m_k, "compute_ff_tokens")
                ):
                    rem_budget = max_p_toks - len(self.payload_tokens_per_sib[k])
                    ff_raw = [
                        int(t)
                        for t in _pkg.itertools.takewhile(
                            lambda tok: 0 <= int(tok) < self.eng.natural_vocab_limit,
                            m_k.compute_ff_tokens(),
                        )
                    ]
                    if 0 < len(ff_raw) <= rem_budget:
                        ff_tids = ff_raw
                        if not m_k.consume_tokens(ff_tids):
                            raise RuntimeError(
                                f"llguidance matcher rejected ff_tokens {ff_tids}: {m_k.get_error()}"
                            )
                        for ft in ff_tids:
                            piece = payload_utf8s[k].push_token_bytes(
                                self.eng._raw_token_bytes(ft), final=False
                            )
                            if piece.strip():
                                has_non_ws_payload[k] = True
                            payload_pieces_per_sib[k].append(piece)
                        self.payload_tokens_per_sib[k].extend(ff_tids)
                        want_last_ff_anc = self.want_hinge_anchor and not recorded_unforced_hinge[k]
                        for idx_ff, ft in enumerate(ff_tids):
                            is_last_ff = idx_ff == len(ff_tids) - 1
                            if idx_ff == 0:
                                fwd_pay_sibs.append(k)
                                fwd_pay_tids.append(ft)
                                fwd_pay_anc.append(want_last_ff_anc and is_last_ff)
                            else:
                                pending_ff_queues[k].append((ft, want_last_ff_anc and is_last_ff))
                        continue

                step_idx = len(self.payload_tokens_per_sib[k])
                p_logits = self.cur_logits[k].clone()
                if m_k is None and not has_non_ws_payload[k]:
                    self.eng.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                        p_logits,
                        allow_stop=False,
                        legal_stop_token_ids=(TOK_END_MESSAGE,),
                        slot_idx=k,
                    )
                    if step_idx == max_p_toks - 1:
                        for ws_str in (" ", "\t", "\n", "\r"):
                            for ws_tid in self.eng.plain_codec.encode_plain(ws_str):
                                if 0 <= ws_tid < int(p_logits.shape[-1]):
                                    p_logits[ws_tid] = float("-inf")
                else:
                    self.eng.bitmask_buffer.apply_matcher_mask_inplace(
                        m_k,
                        p_logits,
                        legal_stop_token_ids=(TOK_END_MESSAGE,),
                        slot_idx=k,
                    )
                p_tid = self.eng._sample_from_logits(
                    p_logits,
                    temperature=self.temperature,
                    min_p=self.min_p,
                    generator=self.generators[k],
                    empty_error=f"No legal payload tokens remain under payload_grammar on sibling {k}",
                )
                if p_tid == TOK_END_MESSAGE:
                    self.closed_with_end_msg[k] = True
                    payload_done[k] = True
                    continue
                if m_k is not None and not m_k.consume_token(p_tid):
                    raise RuntimeError(
                        f"llguidance matcher rejected payload token {p_tid} on sibling {k}: {m_k.get_error()}"
                    )
                recorded_unforced_hinge[k] = True
                self.payload_tokens_per_sib[k].append(p_tid)
                piece = payload_utf8s[k].push_token_bytes(self.eng._raw_token_bytes(p_tid), final=False)
                if piece.strip():
                    has_non_ws_payload[k] = True
                payload_pieces_per_sib[k].append(piece)
                fwd_pay_sibs.append(k)
                fwd_pay_tids.append(p_tid)
                fwd_pay_anc.append(False)

            if not fwd_pay_sibs:
                break
            _, anc_pay = self._step_radix_1tok(
                fwd_pay_sibs,
                fwd_pay_tids,
                [self.resolved_payload_banks[k] for k in fwd_pay_sibs],
                anchor_mask=fwd_pay_anc,
            )
            for local_i, sib_k in enumerate(fwd_pay_sibs):
                if fwd_pay_anc[local_i] and anc_pay[local_i] is not None:
                    self.captured_anchors_per_sib[sib_k][_pkg.AnchorKind.CODE_FENCE_HINGE.value] = (
                        anc_pay[local_i]  # type: ignore[assignment]
                    )

        self.raw_payloads: list[str] = []
        self.payload_truncated_per_sib: list[bool] = []
        for k in range(self.k_siblings):
            payload_pieces_per_sib[k].append(payload_utf8s[k].push_token_bytes(b"", final=True))
            self.raw_payloads.append("".join(payload_pieces_per_sib[k]))
            self.payload_truncated_per_sib.append(not self.closed_with_end_msg[k])

        for close_token in (TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING):
            self._step_radix_1tok(
                self.all_sibs,
                [close_token] * self.k_siblings,
                [_pkg.BASE_BANK] * self.k_siblings,
            )
