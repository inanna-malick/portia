"""Surgical single-turn actuation (`SeededThink` and `GuidedReplay`) for Option-C `GenerateSpan`."""
from __future__ import annotations

from .. import step_batcher as _pkg

from typing import Any

import torch

from .capture import _CapturedAnchorPayload
from .lookahead import MARKDOWN_DOC_LARK, _sample_markdown_token
from ..tml_native_bash import decode_tml_native_bash_guided_replay


class _OptionCInject:
    """Mixin extending `_OptionCTurn` with `SeededThink` stem prefill and `GuidedReplay` teacher-forcing."""

    def prepare(self) -> None:
        super().prepare()  # type: ignore[misc]
        self.turn_origin = "stock"
        self.turn_actuation_mode: str | None = None

        raw_act = self.req.get("turn_actuation")
        if raw_act is None:
            return
        if not isinstance(raw_act, dict):
            raise ValueError("ExoIsaTurnRequestSpec.turn_actuation must be a JSON object when present")

        mode = raw_act.get("mode")
        if mode == "seeded_think":
            self._prepare_seeded_think(raw_act)
        elif mode == "guided_replay":
            self._prepare_guided_replay(raw_act)
        else:
            raise ValueError(f"Unsupported turn_actuation.mode {mode!r}; expected 'seeded_think' or 'guided_replay'")

    def _prepare_seeded_think(self, raw_act: dict[str, Any]) -> None:
        stem_md = raw_act.get("stem_markdown")
        if not isinstance(stem_md, str) or not stem_md:
            raise ValueError("seeded_think requires non-empty string stem_markdown")
        if "\x00" in stem_md or "\r" in stem_md:
            raise ValueError("seeded_think stem_markdown must not contain NUL or bare CR bytes")
        if not self.open_thinking_envelope or self.max_orient_tokens <= 0:
            raise ValueError("seeded_think requires open_thinking_envelope=True and max_orient_thinking_tokens > 0")

        raw_ids = raw_act.get("stem_token_ids")
        if isinstance(raw_ids, list) and raw_ids:
            stem_ids = self.eng.plain_codec.validate_plain_ids(raw_ids)
        else:
            stem_ids = self.eng.plain_codec.encode_plain(stem_md)

        if not stem_ids:
            raise ValueError("seeded_think stem encoded to 0 plain BPE tokens")
        if len(stem_ids) >= self.max_orient_tokens:
            raise ValueError(
                f"seeded_think stem length ({len(stem_ids)}) must be < max_orient_thinking_tokens ({self.max_orient_tokens})"
            )

        matcher = None if self.is_tml_native_bash else self.eng.grammar_cache.acquire_matcher(MARKDOWN_DOC_LARK)
        if matcher is not None and (not matcher.consume_tokens(stem_ids) or matcher.is_error()):
            raise ValueError(f"MarkdownDoc rejected seeded_think stem tokens: {matcher.get_error()}")

        self.turn_actuation_mode = "seeded_think"
        self.turn_origin = "seeded_think"
        self._seeded_stem_md = stem_md
        self._seeded_stem_ids = stem_ids
        self._seeded_matcher = matcher

    def _prepare_guided_replay(self, raw_act: dict[str, Any]) -> None:
        target_ch = str(raw_act.get("channel", ""))
        branch = next((b for b in self.branches if b.channel == target_ch), None)
        if branch is None:
            raise ValueError(f"guided_replay channel {target_ch!r} is not present in legal GenerateSpan branches")

        orient_md = str(raw_act.get("orient_thinking_md", ""))
        plan_body_md = raw_act.get("plan_body_md")
        raw_payload = str(raw_act.get("raw_payload", ""))
        if "\x00" in orient_md or "\x00" in raw_payload or (isinstance(plan_body_md, str) and "\x00" in plan_body_md):
            raise ValueError("guided_replay fields must not contain NUL bytes")

        raw_orient_ids = raw_act.get("orient_token_ids")
        if isinstance(raw_orient_ids, list) and (raw_orient_ids or not orient_md):
            orient_ids = self.eng.plain_codec.validate_plain_ids(raw_orient_ids)
        else:
            orient_ids = self.eng.plain_codec.encode_plain(orient_md)

        if not self.open_thinking_envelope and (orient_ids or orient_md or plan_body_md is not None):
            raise ValueError("guided_replay cannot include thinking or plan when open_thinking_envelope is False")

        gear = None
        plan_hdr_ids: list[int] = []
        plan_body_ids: list[int] = []
        if plan_body_md is not None:
            if not isinstance(plan_body_md, str):
                raise ValueError("guided_replay plan_body_md must be a string or null")
            if branch.plan_gear_shift is None:
                raise ValueError(f"guided_replay plan_body_md not allowed on workhorse channel {target_ch!r}")
            gear = branch.plan_gear_shift
            plan_hdr_ids = self.eng.plain_codec.encode_plain(gear.section_header_markdown)
            raw_plan_ids = raw_act.get("plan_body_token_ids")
            if isinstance(raw_plan_ids, list) and (raw_plan_ids or not plan_body_md):
                plan_body_ids = self.eng.plain_codec.validate_plain_ids(raw_plan_ids)
            else:
                plan_body_ids = self.eng.plain_codec.encode_plain(plan_body_md)

        if self.open_thinking_envelope:
            if len(orient_ids) >= self.max_orient_tokens:
                raise ValueError(
                    f"guided_replay orient token count ({len(orient_ids)}) must be < max_orient_thinking_tokens ({self.max_orient_tokens})"
                )
            md_m = None if self.is_tml_native_bash else self.eng.grammar_cache.acquire_matcher(MARKDOWN_DOC_LARK)
            if md_m is not None:
                if orient_ids and (not md_m.consume_tokens(orient_ids) or md_m.is_error()):
                    raise ValueError(f"MarkdownDoc rejected guided_replay orient tokens: {md_m.get_error()}")
                if not md_m.is_accepting():
                    raise ValueError("MarkdownDoc rejected guided_replay orient_thinking_md: incomplete construct at end")
                if gear is not None:
                    if len(plan_body_ids) >= gear.max_plan_tokens:
                        raise ValueError(
                            f"guided_replay plan token count ({len(plan_body_ids)}) must be < max_plan_tokens ({gear.max_plan_tokens})"
                        )
                    if plan_hdr_ids and (not md_m.consume_tokens(plan_hdr_ids) or md_m.is_error()):
                        raise ValueError(f"MarkdownDoc rejected guided_replay plan header: {md_m.get_error()}")
                    if plan_body_ids and (not md_m.consume_tokens(plan_body_ids) or md_m.is_error()):
                        raise ValueError(f"MarkdownDoc rejected guided_replay plan tokens: {md_m.get_error()}")
                    if not md_m.is_accepting():
                        raise ValueError("MarkdownDoc rejected guided_replay plan_body_md: incomplete construct at end")

        hud_ids = (
            self.eng.plain_codec.encode_plain(branch.prefill_hud_text)
            if branch.prefill_hud_text is not None
            else []
        )
        raw_payload_ids = raw_act.get("payload_token_ids")
        if isinstance(raw_payload_ids, list) and (raw_payload_ids or not raw_payload):
            payload_ids = self.eng.plain_codec.validate_plain_ids(raw_payload_ids)
        else:
            payload_ids = self.eng.plain_codec.encode_plain(raw_payload)

        if branch.max_payload_tokens > 0 and len(payload_ids) > branch.max_payload_tokens:
            raise ValueError(
                f"guided_replay payload token count ({len(payload_ids)}) exceeds max_payload_tokens ({branch.max_payload_tokens})"
            )

        pl_m = self.eng.grammar_cache.acquire_matcher(branch.payload_grammar)
        if pl_m is not None:
            if hud_ids:
                pl_m = self.eng.grammar_cache.fast_forward_prefix(
                    pl_m,
                    header_prefix_text=branch.prefill_hud_text or "",
                    header_token_ids=hud_ids,
                    ll_tokenizer=self.eng.ll_tokenizer,
                )
            if payload_ids and (not pl_m.consume_tokens(payload_ids) or pl_m.is_error()):
                raise ValueError(f"Payload grammar rejected guided_replay tokens for {target_ch!r}: {pl_m.get_error()}")
            if not pl_m.is_accepting():
                raise ValueError(f"Payload grammar rejected guided_replay payload for {target_ch!r}: incomplete at end")
        elif not raw_payload.strip():
            raise ValueError(f"guided_replay unconstrained payload for {target_ch!r} must contain non-whitespace text")

        self.turn_actuation_mode = "guided_replay"
        self.turn_origin = "guided_replay"
        self._guided_branch = branch
        self._guided_orient_md = orient_md
        self._guided_orient_ids = orient_ids
        self._guided_gear = gear
        self._guided_plan_body_md = plan_body_md
        self._guided_plan_hdr_ids = plan_hdr_ids
        self._guided_plan_body_ids = plan_body_ids
        self._guided_hud_ids = hud_ids
        self._guided_raw_payload = raw_payload
        self._guided_payload_ids = payload_ids

    def _init_orient_common(self) -> bool:
        from ...engine import TOK_MESSAGE_TOOL

        if self.slot.cache is None:
            self.slot.cache = _pkg.create_inkling_loop_cache(self.eng.text_config, device=self.eng.device)
        self.seq_len_before = int(self.slot.cache.get_seq_length())
        if self.open_thinking_envelope and self.budget_policy is _pkg.ThinkingBudgetPolicy.ABORT:
            gear_width = max(
                (
                    len(self.eng.plain_codec.encode_plain(g.section_header_markdown)) + g.max_plan_tokens
                    for branch in self.branches
                    if (g := branch.plan_gear_shift) is not None
                ),
                default=0,
            )
            self.pre_turn_role = self.slot.role_bank
            self.pre_turn_matcher = self.slot.active_ll_matcher
            self.pre_turn_span_key = self.slot.active_grammar_span_key
            self.abort_checkpoint = _pkg.capture_tip_crop_checkpoint(
                self.slot, max_crop_tokens=4 + self.max_orient_tokens + gear_width, topology=self.eng.topology
            )
        has_prior_tool_msg = any(
            int(t) == TOK_MESSAGE_TOOL for t in self.slot.session_token_ids[: self.seq_len_before]
        )
        self.slot.active_ll_matcher = None
        self.slot.active_grammar_span_key = None

        pre_snap_id = self.req.get("save_pre_turn_snapshot")
        if pre_snap_id is not None and str(pre_snap_id).strip():
            self.slot.snapshots.save_snapshot(str(pre_snap_id), self.slot)
        if "role_stance_bank" in self.req and self.req.get("role_stance_bank") is not None:
            self.slot.role_bank = self.resolved_role_bank

        self.clause_mass_acc = (
            _pkg.torch.zeros((len(self.clause_spans),), dtype=_pkg.torch.float64, device=self.eng.device)
            if self.clause_spans
            else None
        )
        self.emit_states_blob = bool(self.req.get("emit_states_blob", False))
        raw_states_out = self.req.get("states_safetensors_out")
        self.states_out_path = (
            _pkg.Path(str(raw_states_out))
            if raw_states_out is not None and str(raw_states_out).strip()
            else None
        )
        if self.states_out_path is not None:
            self.states_out_path.parent.mkdir(parents=True, exist_ok=True)
        self.need_anchors = bool(self.parsed_anchor_kinds) or (self.states_out_path is not None) or self.emit_states_blob
        if self.need_anchors and not self.parsed_anchor_kinds:
            if self.is_tml_native_bash:
                self.parsed_anchor_kinds = (
                    [_pkg.AnchorKind.TURN_OPEN_THINK.value] if self.open_thinking_envelope else []
                ) + [
                    _pkg.AnchorKind.COT_END_HANDOFF.value,
                    _pkg.AnchorKind.COMMAND_HEAD.value,
                    _pkg.AnchorKind.SUBCOMMAND_HEAD.value,
                ]
            else:
                self.parsed_anchor_kinds = ["turn_open_think" if self.open_thinking_envelope else "cot_end_handoff"]
        raw_explicit_anchor_steps = self.req.get("anchor_site_steps")
        self.anchor_site_steps = (
            [int(s) for s in raw_explicit_anchor_steps]
            if (self.need_anchors and raw_explicit_anchor_steps)
            else (
                _pkg.resolve_anchor_site_steps(
                    self.states_out_path,
                    self.capture_sites,
                    self.eng.topology.total_visit_steps,
                    self.eng.topology,
                )
                if self.need_anchors
                else None
            )
        )
        self.anchor_named_spans = (
            _pkg._discover_semantic_spans_from_tokens(
                self.slot.session_token_ids[: self.seq_len_before], self.clause_spans
            )
            if self.need_anchors
            else None
        )
        self.captured_anchors_by_kind = {}

        self.raw_deflator_spec = self.req.get("visit41_deflator")
        deflator_budget = (
            max(0, int(self.raw_deflator_spec.get("stem_tokens", _pkg.DEFAULT_DEFLATOR_STEM_TOKENS)))
            if isinstance(self.raw_deflator_spec, dict)
            else _pkg.DEFAULT_DEFLATOR_STEM_TOKENS
        )
        prior_v41_hist = list(self.slot.visit41_turn_history)
        slot_pin_q = getattr(self.slot, "visit41_pin_basis_cpu", None)
        slot_prompt_rows = getattr(self.slot, "visit41_prompt_rows_cpu", None)
        if self.raw_deflator_spec is not None:
            self.deflator = _pkg.GpuVisit41DeflationStepper.from_wire_spec(
                self.raw_deflator_spec,
                d_model=self.eng.d_model,
                device=self.eng.device,
                max_tokens=deflator_budget,
                stem_tokens=deflator_budget,
                prior_turn_history=prior_v41_hist,
                pin_q=slot_pin_q,
                prompt_rows=slot_prompt_rows,
                blob_store=getattr(self.eng, "blob_store", None),
            )
        else:
            self.deflator = _pkg.GpuVisit41DeflationStepper(
                mu_bg=_pkg.torch.zeros((self.eng.d_model,), dtype=_pkg.torch.float64, device=self.eng.device),
                q_k=_pkg.torch.empty((self.eng.d_model, 0), dtype=_pkg.torch.float64, device=self.eng.device),
                gamma=1.0,
                max_tokens=deflator_budget,
                stem_tokens=deflator_budget,
                rut_cosine_threshold=0.98,
                auto_deflate_on_rut=True,
                max_rut_lag=_pkg.DEFAULT_MAX_RUT_LAG,
                prior_turn_history=prior_v41_hist,
                pin_q=slot_pin_q,
                prompt_rows=slot_prompt_rows,
                device=self.eng.device,
                armed=False,
            )

        self.orient_token_ids = []
        self.orient_thinking_md = ""
        self.plan_hdr_token_ids = []
        self.plan_body_token_ids = []
        self.plan_section_md = None
        self.resolved_plan_bank = _pkg.BASE_BANK
        self.thinking_truncated = False
        self.handoff_logits_snapshot = None
        return (
            self.need_anchors
            and _pkg.AnchorKind.POST_PROBE_DIGEST.value in self.parsed_anchor_kinds
            and has_prior_tool_msg
        )

    def orient(self):
        if self.turn_actuation_mode is None:
            yield from super().orient()  # type: ignore[misc]
            return
        if self.turn_actuation_mode == "seeded_think":
            yield from self._orient_seeded_think()
            return
        yield from self._orient_guided_replay()

    def _orient_seeded_think(self):
        from ...engine import TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL

        want_digest_anchor = self._init_orient_common()
        open_think = [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
        _, anc_open = yield from self._forward_chunk_on_slot(
            self.resolved_role_bank,
            open_think,
            active_think_last=True,
            want_anchor=self.need_anchors,
        )
        if anc_open is not None:
            self.captured_anchors_by_kind[_pkg.AnchorKind.TURN_OPEN_THINK.value] = anc_open
            if want_digest_anchor:
                self.captured_anchors_by_kind[_pkg.AnchorKind.POST_PROBE_DIGEST.value] = anc_open

        self.thinking_matcher = self._seeded_matcher
        think_utf8 = _pkg.IncrementalUtf8Decoder()
        think_pieces: list[str] = []
        orient_anchor_snapshots: list[_CapturedAnchorPayload] = []
        want_mid_anchor = self.need_anchors and "cot_mid_realization" in self.parsed_anchor_kinds

        for s_tid in self._seeded_stem_ids:
            self.orient_token_ids.append(s_tid)
            think_pieces.append(think_utf8.push_token_bytes(self.eng._raw_token_bytes(s_tid), final=False))
        _, anc_stem = yield from self._forward_chunk_on_slot(
            self.resolved_role_bank,
            self._seeded_stem_ids,
            active_think_last=True,
            want_anchor=want_mid_anchor,
        )
        if want_mid_anchor and anc_stem is not None:
            orient_anchor_snapshots.append(anc_stem)

        rem_budget = self.max_orient_tokens - len(self._seeded_stem_ids)
        saw_end_orient = rem_budget == 0
        for _ in range(rem_budget):
            t_logits = self.slot.last_logits.detach().float().clone()
            t_tid = _sample_markdown_token(
                self.eng,
                self.thinking_matcher,
                t_logits,
                self.slot.bitmask_slot_idx,
                self.generator,
                self.temperature,
                self.min_p,
                TOK_END_MESSAGE,
            )
            if t_tid == TOK_END_MESSAGE:
                saw_end_orient = True
                break
            self.orient_token_ids.append(t_tid)
            think_pieces.append(think_utf8.push_token_bytes(self.eng._raw_token_bytes(t_tid), final=False))
            step_r = yield _pkg.BatchStepCursor(
                slot=self.slot,
                token_id=t_tid,
                resolved_bank=self.resolved_role_bank,
                record_token=True,
                sidecar_bank=self.eff_sb,
                active_thinking=True,
                deflator=self.deflator,
                clause_token_spans=self.clause_spans,
                clause_mass_acc=self.clause_mass_acc,
                anchor_site_steps=self.anchor_site_steps if want_mid_anchor else None,
                anchor_named_spans=self.anchor_named_spans if want_mid_anchor else None,
            )
            if want_mid_anchor and (packed_mid := self._pack_step_anchor(step_r)) is not None:
                orient_anchor_snapshots.append(packed_mid)

        if want_mid_anchor and orient_anchor_snapshots:
            self.captured_anchors_by_kind["cot_mid_realization"] = orient_anchor_snapshots[
                len(orient_anchor_snapshots) // 2
            ]
        orient_anchor_snapshots.clear()

        tail = think_utf8.push_token_bytes(b"", final=True)
        if saw_end_orient:
            think_pieces.append(tail)
        self.orient_thinking_md = "".join(think_pieces)
        self.orient_truncated = (not saw_end_orient) and (self.max_orient_tokens > 0)
        self.thinking_truncated = self.budget_policy.close(
            self.orient_truncated, "ThinkingBody", self.max_orient_tokens, self.slot_id
        )

        self.tip_ckpt = (
            _pkg.capture_tip_crop_checkpoint(self.slot, max_crop_tokens=2, topology=self.eng.topology)
            if not self.orient_truncated
            else None
        )
        self.pre_lookahead_clause_mass = self.clause_mass_acc.clone() if self.clause_mass_acc is not None else None
        post_think = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
        cs_orient, anc_handoff = yield from self._forward_chunk_on_slot(
            self.resolved_orient_bank,
            post_think,
            cap_sites=self.capture_sites,
            cap_res=self.capture_residual,
            want_anchor=self.need_anchors,
        )
        if cs_orient:
            self.captured_sites_final.update(cs_orient)
        if anc_handoff is not None:
            self.captured_anchors_by_kind[_pkg.AnchorKind.COT_END_HANDOFF.value] = anc_handoff

        self.handoff_logits_snapshot = (
            self.slot.last_logits.detach().clone() if self.slot.last_logits is not None else None
        )
        self.tentative_branch = (
            self.branches[0]
            if self.is_tml_native_bash
            else _pkg._sample_branch_from_logits(
                self.eng, self.branches, self.slot.last_logits, temperature=self.temperature, min_p=self.min_p,
                generator=self.lookahead_generator if self.lookahead_generator is not None else self.generator,
            )
        )
        self.chosen_branch = self.tentative_branch
        self.executed_plan_gear = None

    def _orient_guided_replay(self):
        from ...engine import TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL

        want_digest_anchor = self._init_orient_common()
        self.orient_truncated = False
        self.tip_ckpt = None
        self.pre_lookahead_clause_mass = None
        self.tentative_branch = self._guided_branch
        self.chosen_branch = self._guided_branch
        self.executed_plan_gear = None

        if self.open_thinking_envelope:
            open_think = [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
            _, anc_open = yield from self._forward_chunk_on_slot(
                self.resolved_role_bank,
                open_think,
                active_think_last=True,
                want_anchor=self.need_anchors,
            )
            if anc_open is not None:
                self.captured_anchors_by_kind[_pkg.AnchorKind.TURN_OPEN_THINK.value] = anc_open
                if want_digest_anchor:
                    self.captured_anchors_by_kind[_pkg.AnchorKind.POST_PROBE_DIGEST.value] = anc_open

            want_mid_anchor = self.need_anchors and "cot_mid_realization" in self.parsed_anchor_kinds
            if self._guided_orient_ids:
                if want_mid_anchor and len(self._guided_orient_ids) >= 2:
                    mid = len(self._guided_orient_ids) // 2
                    _, anc_mid = yield from self._forward_chunk_on_slot(
                        self.resolved_role_bank,
                        self._guided_orient_ids[: mid + 1],
                        active_think_last=True,
                        want_anchor=True,
                    )
                    if anc_mid is not None:
                        self.captured_anchors_by_kind["cot_mid_realization"] = anc_mid
                    if mid + 1 < len(self._guided_orient_ids):
                        yield from self._forward_chunk_on_slot(
                            self.resolved_role_bank,
                            self._guided_orient_ids[mid + 1 :],
                            active_think_last=True,
                            want_anchor=False,
                        )
                else:
                    _, anc_mid = yield from self._forward_chunk_on_slot(
                        self.resolved_role_bank,
                        self._guided_orient_ids,
                        active_think_last=True,
                        want_anchor=want_mid_anchor,
                    )
                    if want_mid_anchor and anc_mid is not None:
                        self.captured_anchors_by_kind["cot_mid_realization"] = anc_mid
            self.orient_token_ids = list(self._guided_orient_ids)
            self.orient_thinking_md = self._guided_orient_md

            if self._guided_gear is None:
                post_think = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
                cs_orient, anc_handoff = yield from self._forward_chunk_on_slot(
                    self.resolved_orient_bank,
                    post_think,
                    cap_sites=self.capture_sites,
                    cap_res=self.capture_residual,
                    want_anchor=self.need_anchors,
                )
                if cs_orient:
                    self.captured_sites_final.update(cs_orient)
                if anc_handoff is not None:
                    self.captured_anchors_by_kind[_pkg.AnchorKind.COT_END_HANDOFF.value] = anc_handoff
                self.handoff_logits_snapshot = (
                    self.slot.last_logits.detach().clone() if self.slot.last_logits is not None else None
                )
        else:
            open_turn = [TOK_MESSAGE_MODEL]
            cs_orient, anc_open = yield from self._forward_chunk_on_slot(
                self.resolved_orient_bank,
                open_turn,
                cap_sites=self.capture_sites,
                cap_res=self.capture_residual,
                active_think_last=(self.raw_deflator_spec is not None),
                passive_v41=(self.raw_deflator_spec is None),
                want_anchor=self.need_anchors,
            )
            if cs_orient:
                self.captured_sites_final.update(cs_orient)
            if anc_open is not None:
                self.captured_anchors_by_kind[_pkg.AnchorKind.COT_END_HANDOFF.value] = anc_open
                if want_digest_anchor:
                    self.captured_anchors_by_kind[_pkg.AnchorKind.POST_PROBE_DIGEST.value] = anc_open
            self.handoff_logits_snapshot = (
                self.slot.last_logits.detach().clone() if self.slot.last_logits is not None else None
            )

    def decode(self):
        if self.turn_actuation_mode != "guided_replay":
            yield from super().decode()  # type: ignore[misc]
            return
        yield from self._decode_guided_replay()

    def _decode_guided_replay(self):
        if self.is_tml_native_bash:
            yield from decode_tml_native_bash_guided_replay(self)
            return
        from ...engine import TOK_END_MESSAGE, TOK_MESSAGE_MODEL

        if self._guided_gear is not None:
            self.executed_plan_gear = self._guided_gear
            self.resolved_plan_bank = self.eff_sb.resolve_bank_key(self.executed_plan_gear.plan_bank)
            if self.executed_plan_gear.arm_visit41_deflator and self.deflator is not None:
                self.deflator.arm(reset_window_budget=(self.raw_deflator_spec is None))
            elif self.raw_deflator_spec is None and self.deflator is not None:
                self.deflator.disarm_explicit()

            self.plan_hdr_token_ids = list(self._guided_plan_hdr_ids)
            if self.plan_hdr_token_ids:
                _, anc_plan_hdr = yield from self._forward_chunk_on_slot(
                    self.resolved_plan_bank,
                    self.plan_hdr_token_ids,
                    want_anchor=(self.need_anchors and "cot_mid_realization" not in self.captured_anchors_by_kind),
                )
                if anc_plan_hdr is not None and "cot_mid_realization" not in self.captured_anchors_by_kind:
                    self.captured_anchors_by_kind["cot_mid_realization"] = anc_plan_hdr

            self.plan_body_token_ids = list(self._guided_plan_body_ids)
            if self.plan_body_token_ids:
                yield from self._forward_chunk_on_slot(
                    self.resolved_plan_bank,
                    self.plan_body_token_ids,
                    active_think_last=True,
                    want_anchor=False,
                )
            if self.plan_hdr_token_ids or self.plan_body_token_ids:
                self.plan_section_md = self.executed_plan_gear.section_header_markdown + (
                    self._guided_plan_body_md or ""
                )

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
            self.handoff_logits_snapshot = (
                self.slot.last_logits.detach().clone() if self.slot.last_logits is not None else None
            )

        chosen_tok_id = self.chosen_branch.token_id
        if _pkg.AnchorKind.COT_END_HANDOFF.value in self.captured_anchors_by_kind:
            self.captured_anchors_by_kind[_pkg.AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(chosen_tok_id)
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

        self.resolved_payload_bank = self.eff_sb.resolve_bank_key(self.chosen_branch.payload_bank)
        self.hud_token_ids = list(self._guided_hud_ids)
        self.injected_hud = None
        if self.hud_token_ids:
            _, anc_hud = yield from self._forward_chunk_on_slot(
                self.resolved_payload_bank,
                self.hud_token_ids,
                want_anchor=want_hinge_anchor,
            )
            if anc_hud is not None:
                self.captured_anchors_by_kind["code_fence_hinge"] = anc_hud
            self.injected_hud = self.chosen_branch.prefill_hud_text

        self.payload_token_ids = list(self._guided_payload_ids)
        if self.payload_token_ids:
            _, anc_pl = yield from self._forward_chunk_on_slot(
                self.resolved_payload_bank,
                self.payload_token_ids[:1],
                want_anchor=(want_hinge_anchor and "code_fence_hinge" not in self.captured_anchors_by_kind),
            )
            if anc_pl is not None and "code_fence_hinge" not in self.captured_anchors_by_kind:
                self.captured_anchors_by_kind["code_fence_hinge"] = anc_pl
            if len(self.payload_token_ids) > 1:
                yield from self._forward_chunk_on_slot(
                    self.resolved_payload_bank,
                    self.payload_token_ids[1:],
                    want_anchor=False,
                )

        self.raw_payload = self._guided_raw_payload
        self.closed_with_end_msg = True
        self.payload_truncated = False

    def finish(self):
        out = yield from super().finish()  # type: ignore[misc]
        if self.turn_origin != "stock":
            out["turn_origin"] = self.turn_origin
        return out
