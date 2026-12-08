"""Subblock-Split `ContinuousStepBatcher` (`[B, 1, D]`) and concurrent Option-C `4`-beat
`GenerateSpanBatch` scheduler (`SHELF.md §2.4`, `ADR-06`, `ADR-10`, `D1`, `D4`, `D5`).

Executes `1` shared `[B, 1, D]` batched pass through `embed_tokens`, `BlockAttnRes`, `MessageGate`,
`RMSNorm`, `128`-expert `SparseMoeBlock` + `SidecarMoEWrapper`, and `lm_head`, while stepping each
slot `b`'s `self_attn` (`SwaRingAttention` / `SplitLseGlobalAttention`) and `ShortConv` against its
own unpadded `bsz = 1, q_len = 1` `slot_b.cache`.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict, deque
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
import copy
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any

import torch
import torch.nn.functional as F

from worker_common.banks import (
    BASE_BANK,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    LoopSiteKey,
    _normalize_kv_slot_id,
    coord_to_visit_step,
    visit_step_to_coord,
)
from worker_common.inkling_loop_pass import (
    LayerVisitResult,
    VISIT_41_COMMITMENT_IDX,
    VisitCallContext,
    execute_visit_subblocks,
    run_48_visit_pass,
    upgrade_inkling_cache_inplace,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder

from ...deflation import DEFAULT_MAX_RUT_LAG, EMPIRICAL_OUTLIER_COORDS
from ...kv_snapshots import (
    capture_tip_crop_checkpoint,
    create_inkling_loop_cache,
    crop_tip_exact,
    enforce_no_record_past,
)
from ...sidecar_banks import SidecarMoEWrapper, sidecars_share_identical_pack
from ..gpu_deflator import (
    DEFAULT_DEFLATOR_STEM_TOKENS,
    GpuVisit41DeflationStepper,
    append_cgs2_orthonormal_column,
    save_deflation_basis_safetensors,
)
from ..radix_siblings import SharedPrefixRadixBranchCache
from ..tml_native_bash import (
    build_tml_native_bash_span_records,
    compute_tml_native_bash_coda_margin_and_map,
    compute_tml_native_tools_coda_margin_and_map,
    is_tml_native_bash_profile,
    is_tml_native_tools_profile,
    is_tml_native_v0_profile,
    resolve_profile_min_p,
)

from .batch_loop import (
    BatchStepCursor,
    BatchStepResult,
    DEFAULT_DEFLATED_SIBLING_GAMMA,
    MAX_DEFLATED_SIBLINGS,
    MAX_DEFLATED_SIBLING_STEM_TOKENS,
    _BatchLoop,
    _CANONICAL_ANCHOR_KINDS,
    _TURN_EFFORT_PRESETS,
    parse_tml_effort,
    ThinkingBudgetAborted,
    ThinkingBudgetPolicy,
    _sample_branch_from_logits,
    _slot_lease_guard,
    compute_lane_basis_sha256,
    normalize_anchor_kind,
)
from ..captured_lm_head import harvest_d1_captured_lm_head_rows, persist_turn_anchor_states_and_blob
from .capture import (
    L23_CLAUSE_ATTN_KEY_CHUNK_TOKENS,
    L23_CLAUSE_ATTN_QUERY_CHUNK_TOKENS,
    STATES_SAFETENSORS_CACHE_CAP,
    _CapturedAnchorPayload,
    _STATES_SAFETENSORS_CACHE,
    _STATES_SAFETENSORS_LOCK,
    _StatesStreamBuffer,
    _compute_13_opcode_margin_and_map,
    _compute_per_head_global_span_mass_1tok,
    _discover_semantic_spans_from_tokens,
    _load_states_buffer_from_disk,
    _materialize_anchor_d1_telemetry,
    _parse_metadata_site_visits,
    _save_turn_state_tensors,
    _stat_file_sig,
    _tensor_raw_bytes,
    _write_states_buffer_to_disk,
    append_turn_anchor_states_safetensors,
    clear_turn_anchor_states_cache,
    compute_l23_post_sink_clause_mass_step,
    flush_turn_anchor_states_safetensors,
    parse_clause_token_spans,
    resolve_anchor_site_steps,
    write_turn_anchor_states_blob_file,
)
from .inject import _OptionCInject
from .lookahead import (
    _OptionCOrient,
    _SiblingsOrient,
    _make_lookahead_generator,
    _make_seeded_generator,
)
from .payload import _OptionCPayload, _SiblingsPayload
from .radix import _SiblingsRadixStep, _SiblingsRequest
from .receipts import _SiblingsReceipts, _build_option_c_span_records


class _OptionCRequest:
    def prepare(self):
        from ...engine import (
            DEFAULT_EXO_MAX_TURN_TOKENS,
            DEFAULT_EXO_MIN_P,
            DEFAULT_EXO_TEMPERATURE,
            _parse_site_coord_item,
        )

        self.eng = self.batcher.engine
        if hasattr(self.eng, "_assert_slot_not_poisoned"):
            self.eng._assert_slot_not_poisoned(self.slot_id)
        cancel_fn = getattr(self.eng, "_check_slot_cancelled", None)
        if callable(cancel_fn):
            cancel_fn(self.slot_id)
        if self.slot_id not in self.eng._kv_slots:
            self.eng._kv_slots[self.slot_id] = self.eng._new_slot_state()
        self.slot = self.eng._kv_slots[self.slot_id]
        self.eng._ensure_slot_resident(self.slot)

        raw_branches = self.req.get("branches")
        if not isinstance(raw_branches, list) or not raw_branches:
            raise ValueError("generate_span requires non-empty ExoIsaTurnRequestSpec.branches")
        self.branches = []
        seen_channels: set[str] = set()
        for raw_b in raw_branches:
            parsed_b = self.eng._parse_exo_isa_branch(raw_b)
            if parsed_b.channel in seen_channels:
                raise ValueError(f"Duplicate ExoChannel {parsed_b.channel!r} in GenerateSpan branches")
            seen_channels.add(parsed_b.channel)
            self.branches.append(parsed_b)

        raw_wp = self.req.get("wire_profile")
        self.is_tml_native_tools = is_tml_native_tools_profile(raw_wp)
        self.is_tml_native_bash = is_tml_native_v0_profile(raw_wp)
        self.tml_close_tokens_forwarded = False
        self.tml_post_think_blocks = []
        self.eff_sb = self.eng.resolve_slot_sidecar_bank(self.slot, req=self.req)
        if not self.is_tml_native_bash:
            self.eng._guard_exo_isa_branches_ready(
                self.branches,
                allow_unpatched_override=bool(self.req.get("allow_unpatched_exo_isa", False)),
                sidecar_bank=self.eff_sb,
            )
        self.resolved_role_bank = self.eff_sb.resolve_bank_key(self.req.get("role_stance_bank", BASE_BANK))
        self.resolved_orient_bank = self.eff_sb.resolve_bank_key(self.req.get("orient_bank", ORIENT_TRUNK_BANK))

        sampling = self.req.get("sampling") if isinstance(self.req.get("sampling"), dict) else {}
        self.temperature = float(
            sampling["temperature"]
            if "temperature" in sampling and sampling["temperature"] is not None
            else (
                self.req["temperature"]
                if "temperature" in self.req and self.req["temperature"] is not None
                else DEFAULT_EXO_TEMPERATURE
            )
        )
        self.min_p = resolve_profile_min_p(
            sampling,
            self.req,
            is_tml_native_bash=self.is_tml_native_bash,
            default_exo_min_p=DEFAULT_EXO_MIN_P,
        )
        seed = sampling.get("seed", self.req.get("seed"))
        self.generator = _make_seeded_generator(int(seed), self.eng.device) if seed is not None else None
        self.lookahead_generator = _make_lookahead_generator(seed, self.eng.device)

        self.budget_policy = ThinkingBudgetPolicy(self.req.get("thinking_budget_policy", "abort_on_budget"))
        parsed_effort = parse_tml_effort(self.req.get("effort"))
        raw_open_env = self.req.get("open_thinking_envelope")
        if parsed_effort == 0.0:
            self.max_orient_tokens = 0
            self.open_thinking_envelope = False
        elif raw_open_env is False:
            self.max_orient_tokens = 0
            self.open_thinking_envelope = False
        else:
            self.max_orient_tokens = max(0, int(self.req.get("max_orient_thinking_tokens", DEFAULT_EXO_MAX_TURN_TOKENS)))
            self.open_thinking_envelope = (
                bool(raw_open_env)
                if raw_open_env is not None
                else (self.max_orient_tokens > 0 or any(b.plan_gear_shift is not None for b in self.branches))
            )

        self.capture_sites = [_parse_site_coord_item(x) for x in (self.req.get("capture_sites") or [])]
        self.capture_residual = bool(self.req.get("capture_residual", False))
        self.captured_sites_final: dict[str, dict[str, list[float]]] = {}

        self.clause_spans = parse_clause_token_spans(self.req.get("clause_token_spans"))
        raw_anchor_kinds = self.req.get("capture_anchor_kinds") or self.req.get("anchor_kinds") or []
        self.parsed_anchor_kinds = [normalize_anchor_kind(k) for k in raw_anchor_kinds]

        if hasattr(self.eng, "_begin_slot_lease"):
            self.eng._begin_slot_lease(self.slot, self.slot_id)


class _OptionCReceipt:
    def finish(self):
        # NEVER capture `post_probe_digest` on `close_tokens = [200010, 200006]` EOS before tool execution!
        from ...engine import (
            EXO_CHANNEL_TOKEN_IDS,
            TOK_CONTENT_TEXT,
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MODEL_END_SAMPLING,
        )

        if not getattr(self, "tml_close_tokens_forwarded", False):
            close_tokens = [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
            yield from self._forward_chunk_on_slot(BASE_BANK, close_tokens, want_anchor=False)

        v41_max_lag4_cos: float | None = None
        if self.deflator is not None:
            summary = self.deflator.read_turn_summary_cpu()
            v41_max_lag4_cos = summary.v41_whitened_max_lag4_cos
            if summary.turn_vector_cpu is not None:
                self.slot.visit41_turn_history.append(summary.turn_vector_cpu)
                if len(self.slot.visit41_turn_history) > 16:
                    del self.slot.visit41_turn_history[: len(self.slot.visit41_turn_history) - 16]
            if getattr(self.slot, "visit41_pin_basis_cpu", None) is None and int(self.deflator.pin_q.shape[1]) > 0:
                self.slot.visit41_pin_basis_cpu = (
                    self.deflator.pin_q.detach().to(device="cpu", dtype=self.eng.torch.float64).contiguous()
                )
            self.eng.last_visit41_telemetry = {
                "steps_applied": summary.steps_applied,
                "rut_events": summary.rut_events,
                "max_adjacent_cosine": (
                    summary.v41_whitened_max_lag4_cos
                    if summary.v41_whitened_max_lag4_cos is not None
                    else -1.0
                ),
                "prior_turn_max_lag4_cos": summary.prior_turn_max_lag4_cos,
                "intra_turn_max_lag4_cos": summary.intra_turn_max_lag4_cos,
                "v41_whitened_max_lag4_cos": v41_max_lag4_cos,
            }

        self.eng._save_auto_boundary_snapshot(self.slot)
        post_snap_id = self.req.get("save_post_turn_snapshot")
        if post_snap_id is not None and str(post_snap_id).strip():
            self.slot.snapshots.save_snapshot(str(post_snap_id), self.slot)

        if self.is_tml_native_tools:
            opcode_margin_logits, opcode_logits_13 = compute_tml_native_tools_coda_margin_and_map(
                self.handoff_logits_snapshot, engine=self.eng, branches=self.branches, tok_content_text=TOK_CONTENT_TEXT
            )
        elif self.is_tml_native_bash:
            opcode_margin_logits, opcode_logits_13 = compute_tml_native_bash_coda_margin_and_map(
                self.handoff_logits_snapshot,
                engine=self.eng,
                tok_content_text=TOK_CONTENT_TEXT,
            )
        else:
            opcode_margin_logits, opcode_logits_13 = _compute_13_opcode_margin_and_map(
                self.handoff_logits_snapshot, EXO_CHANNEL_TOKEN_IDS
            )

        visit41_anchor_id: int | None = None
        visit41_valid = False
        states_blob_sha256: str | None = None
        present_anchor_kinds: list[str] = []
        anchor_valid_mask: list[bool] = []
        anchor_mask_dict: dict[str, bool] = {}
        anchor_ids_by_kind: dict[str, int] = {}
        anchor_token_indices: dict[str, int] = {}
        anchor_emitted_token_ids: dict[str, int] = {}
        top8_expert_fires: list[dict[str, Any]] = []
        attn_spans_out: list[dict[str, Any]] = []
        anchor_opcode_margins: dict[str, float | None] = {}

        if self.need_anchors and self.anchor_site_steps is not None:
            anchor_valid_mask = [kind in self.captured_anchors_by_kind for kind in self.parsed_anchor_kinds]
            anchor_mask_dict = {kind: (kind in self.captured_anchors_by_kind) for kind in self.parsed_anchor_kinds}
            seen_present: set[str] = set()
            for kind in self.parsed_anchor_kinds:
                if kind in self.captured_anchors_by_kind and kind not in seen_present:
                    seen_present.add(kind)
                    present_anchor_kinds.append(kind)

            if present_anchor_kinds:
                base_aid, states_blob_sha256 = persist_turn_anchor_states_and_blob(
                    engine=self.eng,
                    sidecar_bank=self.eff_sb,
                    captured_by_kind=self.captured_anchors_by_kind,
                    present_kinds=present_anchor_kinds,
                    anchor_site_steps=self.anchor_site_steps,
                    states_out_path=self.states_out_path,
                    emit_states_blob=self.emit_states_blob,
                    blob_prefix=".turn_states_",
                    append_fn=append_turn_anchor_states_safetensors,
                    write_blob_fn=write_turn_anchor_states_blob_file,
                )

                for idx_p, kind in enumerate(present_anchor_kinds):
                    anchor_ids_by_kind[kind] = int(base_aid + idx_p)
                    cap_item = self.captured_anchors_by_kind[kind]
                    if cap_item.tok_idx is not None:
                        anchor_token_indices[kind] = int(cap_item.tok_idx)
                    if cap_item.emitted_token_id is not None:
                        anchor_emitted_token_ids[kind] = int(cap_item.emitted_token_id)
                    if not visit41_valid and kind in (
                        AnchorKind.TURN_OPEN_THINK.value,
                        AnchorKind.COT_END_HANDOFF.value,
                    ):
                        visit41_anchor_id = int(base_aid + idx_p)
                        visit41_valid = True

                top8_expert_fires, attn_spans_out, anchor_opcode_margins = _materialize_anchor_d1_telemetry(
                    present_kinds=present_anchor_kinds,
                    base_aid=base_aid,
                    captured_by_kind=self.captured_anchors_by_kind,
                    anchor_site_steps=self.anchor_site_steps,
                    topology=self.eng.topology,
                    handoff_opcode_margin=opcode_margin_logits,
                )

        spans = (
            build_tml_native_bash_span_records(
                open_thinking_envelope=self.open_thinking_envelope,
                thinking_budget_forced=self.thinking_truncated,
                resolved_role_bank=self.resolved_role_bank,
                resolved_orient_bank=self.resolved_orient_bank,
                resolved_payload_bank=self.resolved_payload_bank,
                orient_token_ids=self.orient_token_ids,
                orient_thinking_md=self.orient_thinking_md,
                blocks=self.tml_post_think_blocks,
                tok_message_model=TOK_MESSAGE_MODEL,
                tok_content_thinking=TOK_CONTENT_THINKING,
                tok_end_message=TOK_END_MESSAGE,
                tok_model_end_sampling=TOK_MODEL_END_SAMPLING,
            )
            if self.is_tml_native_bash
            else _build_option_c_span_records(
                thinking_budget_forced=self.thinking_truncated,
                open_thinking_envelope=self.open_thinking_envelope,
                resolved_role_bank=self.resolved_role_bank,
                resolved_orient_bank=self.resolved_orient_bank,
                resolved_plan_bank=self.resolved_plan_bank,
                resolved_payload_bank=self.resolved_payload_bank,
                orient_token_ids=self.orient_token_ids,
                orient_thinking_md=self.orient_thinking_md,
                gear=self.executed_plan_gear,
                plan_hdr_token_ids=self.plan_hdr_token_ids,
                plan_body_token_ids=self.plan_body_token_ids,
                plan_section_md=self.plan_section_md,
                chosen_branch=self.chosen_branch,
                hud_token_ids=self.hud_token_ids,
                injected_hud=self.injected_hud,
                payload_token_ids=self.payload_token_ids,
                raw_payload=self.raw_payload,
                closed_with_end_msg=self.closed_with_end_msg,
                tok_message_model=TOK_MESSAGE_MODEL,
                tok_content_thinking=TOK_CONTENT_THINKING,
                tok_end_message=TOK_END_MESSAGE,
                tok_model_end_sampling=TOK_MODEL_END_SAMPLING,
            )
        )

        seq_len_after = int(self.slot.cache.get_seq_length())
        span_tok_total = sum(len(sp["token_ids"]) for sp in spans)
        if seq_len_after - self.seq_len_before != span_tok_total:
            raise RuntimeError(
                f"KV/span token conservation violated on slot {self.slot_id!r}: "
                f"seq_len_after ({seq_len_after}) - seq_len_before ({self.seq_len_before}) != span_tokens ({span_tok_total})"
            )
        if len(self.slot.session_token_ids) != seq_len_after:
            raise RuntimeError(
                f"session_token_ids length ({len(self.slot.session_token_ids)}) != seq_len_after ({seq_len_after}) on slot {self.slot_id!r}"
            )
        if hasattr(self.eng, "_commit_slot_lease"):
            self.eng._commit_slot_lease(self.slot, self.slot_id)

        out: dict[str, Any] = {
            "channel": self.chosen_branch.channel,
            "orient_thinking_md": self.orient_thinking_md,
            "raw_payload": self.raw_payload,
            "thinking_budget_forced": self.thinking_truncated,
            "thinking_truncated": self.thinking_truncated,
            "payload_truncated": self.payload_truncated,
            "spans": spans,
            "seq_len_after": seq_len_after,
        }
        if self.executed_plan_gear is not None and self.tentative_branch.channel != self.chosen_branch.channel:
            out["pre_plan_channel"] = self.tentative_branch.channel
        if self.plan_section_md is not None:
            out["plan_section_md"] = self.plan_section_md
        if self.injected_hud is not None:
            out["injected_hud"] = self.injected_hud
        if opcode_margin_logits is not None:
            out["opcode_margin_logits"] = float(opcode_margin_logits)
        if opcode_logits_13:
            out["opcode_logits_13"] = opcode_logits_13
        if self.captured_sites_final:
            out["captured_sites"] = self.captured_sites_final
        if self.clause_mass_acc is not None:
            out["l23_clause_attn_mass"] = [float(v) for v in self.clause_mass_acc.detach().to(device="cpu").tolist()]
        if v41_max_lag4_cos is not None:
            out["v41_whitened_max_lag4_cos"] = float(v41_max_lag4_cos)
        if self.need_anchors:
            out["visit41_valid"] = bool(visit41_valid)
            out["captured_anchor_kinds"] = present_anchor_kinds
            out["anchor_valid_mask"] = anchor_valid_mask
            out["anchor_mask"] = anchor_mask_dict
            out["anchor_ids_by_kind"] = anchor_ids_by_kind
            if anchor_token_indices:
                out["anchor_token_indices"] = anchor_token_indices
            if anchor_emitted_token_ids:
                out["anchor_emitted_token_ids"] = anchor_emitted_token_ids
            out["top8_expert_fires"] = top8_expert_fires
            out["attn_spans"] = attn_spans_out
            out["anchor_opcode_margins"] = anchor_opcode_margins
        if visit41_anchor_id is not None:
            out["visit41_anchor_id"] = int(visit41_anchor_id)
        if states_blob_sha256 is not None:
            out["states_blob_sha256"] = states_blob_sha256
        return out


class _SiblingTurn(_SiblingsRequest, _SiblingsRadixStep, _SiblingsOrient, _SiblingsPayload, _SiblingsReceipts):
    """Per-invocation working state; never shared between requests."""


class _OptionCTurn(_OptionCInject, _OptionCRequest, _OptionCOrient, _OptionCPayload, _OptionCReceipt):
    """Per-invocation working state; never shared between requests."""


class ContinuousStepBatcher(_BatchLoop):
    """Subblock-split `[B, 1, D]` continuous decode batcher sharing `SparseMoeBlock` + `SidecarMoEWrapper`
    + `lm_head` weights once per step across $B$ unpadded per-slot `DynamicCache` instances (`D4`)."""

    def _drive_option_c_turn_coroutine(
        self,
        req: dict[str, Any],
        slot_id: str,
    ) -> Generator[BatchStepCursor, BatchStepResult, dict[str, Any]]:
        """Coroutine driving 1 Option-C `4`-beat turn on `slot_id`, yielding `BatchStepCursor` on every
        `1`-token step so $B$ concurrent slots batch through `step_decode_batch` (`[B, 1, D]`)."""
        turn = _OptionCTurn()
        turn.batcher = self
        turn.req = req
        turn.slot_id = slot_id
        turn.prepare()
        try:
            try:
                yield from turn.orient()
                yield from turn.decode()
            except ThinkingBudgetAborted:
                removed = len(turn.slot.session_token_ids) - turn.abort_checkpoint.token_len
                crop_tip_exact(turn.slot, removed, turn.abort_checkpoint, topology=turn.eng.topology)
                turn.slot.role_bank = turn.pre_turn_role
                turn.slot.active_ll_matcher = turn.pre_turn_matcher
                turn.slot.active_grammar_span_key = turn.pre_turn_span_key
                turn.eng._commit_slot_lease(turn.slot, slot_id)
                raise
            return (yield from turn.finish())
        except ThinkingBudgetAborted:
            raise
        except BaseException as exc:
            reason = (
                f"generate_span aborted ({type(exc).__name__}: {exc})"
                if str(exc)
                else f"generate_span aborted ({type(exc).__name__})"
            )
            if hasattr(turn.eng, "_poison_slot"):
                turn.eng._poison_slot(turn.slot, reason)
            elif hasattr(turn.slot, "mark_poisoned"):
                turn.slot.mark_poisoned(reason)
            raise

    def run_single_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Drive 1 Option-C turn via `_drive_option_c_turn_coroutine` and attach `status = 'generated_span'`."""
        req_slot = req.get("kv_slot")
        eff_slot = _normalize_kv_slot_id(req_slot if req_slot is not None else kv_slot)
        if hasattr(self.engine, "_assert_slot_not_poisoned"):
            self.engine._assert_slot_not_poisoned(eff_slot)
        self.engine.select_kv_slot(eff_slot)
        coro = self._drive_option_c_turn_coroutine(req, eff_slot)
        try:
            demand = next(coro)
            while True:
                res = self.step_decode_batch([demand])[0]
                demand = coro.send(res)
        except StopIteration as stop:
            return {"status": "generated_span", **stop.value}
        except ThinkingBudgetAborted as aborted:
            return aborted.wire("status")
        finally:
            with suppress(Exception):
                coro.close()

    def generate_span_batch(
        self,
        specs: list[dict[str, Any]],
        *,
        default_kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Drive $B$ concurrent Option-C `4`-beat turns across $B$ distinct `kv_slot`s via
        `step_decode_batch` (`[B, 1, D]`), returning `{'status': 'generated_span_batch', 'outputs': [...]}`."""
        if not isinstance(specs, list):
            raise ValueError("generate_span_batch requires a list of ExoIsaTurnRequestSpec objects")
        if not specs:
            return {"status": "generated_span_batch", "outputs": []}

        slot_ids: list[str] = []
        seen_slots: set[str] = set()
        for idx, spec in enumerate(specs):
            if not isinstance(spec, dict):
                raise ValueError(f"generate_span_batch specs[{idx}] must be a JSON object")
            raw_s = spec.get("kv_slot")
            sid = _normalize_kv_slot_id(raw_s if raw_s is not None else default_kv_slot)
            if sid in seen_slots:
                raise ValueError(
                    f"generate_span_batch requires distinct kv_slot IDs across specs; duplicate {sid!r}"
                )
            seen_slots.add(sid)
            slot_ids.append(sid)

        for sid in slot_ids:
            if hasattr(self.engine, "_assert_slot_not_poisoned"):
                self.engine._assert_slot_not_poisoned(sid)
            cancel_fn = getattr(self.engine, "_check_slot_cancelled", None)
            if callable(cancel_fn):
                cancel_fn(sid)

        prev_active_slot = self.engine._active_kv_slot_id
        b_total = len(specs)
        outputs: list[dict[str, Any] | None] = [None] * b_total
        aborted_members: dict[int, dict[str, Any]] = {}
        active_coros: list[tuple[int, Generator[BatchStepCursor, BatchStepResult, dict[str, Any]], BatchStepCursor]] = []

        try:
            for idx, (spec, sid) in enumerate(zip(specs, slot_ids)):
                coro = self._drive_option_c_turn_coroutine(spec, sid)
                try:
                    first_demand = next(coro)
                    active_coros.append((idx, coro, first_demand))
                except StopIteration as stop:
                    outputs[idx] = stop.value
                except ThinkingBudgetAborted as aborted:
                    aborted_members[idx] = aborted.wire("outcome")

            while active_coros:
                batch_demands = [item[2] for item in active_coros]
                batch_results = self.step_decode_batch(batch_demands)
                next_active: list[
                    tuple[int, Generator[BatchStepCursor, BatchStepResult, dict[str, Any]], BatchStepCursor]
                ] = []
                for idx_ac, ((idx, coro, _), step_res) in enumerate(zip(active_coros, batch_results)):
                    try:
                        next_demand = coro.send(step_res)
                        next_active.append((idx, coro, next_demand))
                    except StopIteration as stop:
                        outputs[idx] = stop.value
                    except ThinkingBudgetAborted as aborted:
                        aborted_members[idx] = aborted.wire("outcome")
                    except BaseException:
                        for _, rem_coro, _ in next_active:
                            with suppress(Exception):
                                rem_coro.close()
                        for _, rem_coro, _ in active_coros[idx_ac + 1 :]:
                            with suppress(Exception):
                                rem_coro.close()
                        active_coros = []
                        raise
                active_coros = next_active
        finally:
            for _, rem_coro, _ in active_coros:
                with suppress(Exception):
                    rem_coro.close()
            self.engine._active_kv_slot_id = prev_active_slot

        if aborted_members:
            outcomes = [
                aborted_members[idx] if idx in aborted_members else
                {"outcome": "committed", "slot_id": slot_ids[idx], "output": out}
                for idx, out in enumerate(outputs)
            ]
            return {"status": "generated_span_batch_partial", "outcomes": outcomes}
        final_outputs: list[dict[str, Any]] = []
        for idx, item_out in enumerate(outputs):
            if item_out is None:
                raise RuntimeError(f"generate_span_batch coroutine {idx} exited without output")
            final_outputs.append(item_out)
        return {
            "status": "generated_span_batch",
            "outputs": final_outputs,
        }

    def generate_deflated_siblings(
        self,
        req: dict[str, Any],
        *,
        default_kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Execute two-stage `GenerateDeflatedSiblings` (`ADR-03`, `ADR-10`, `D1`, `D4`, `D5`) over
        `SharedPrefixRadixBranchCache`:
        - Stage A (`0..stem_tokens` sequential stems): harvest orthogonal `Visit-41` (`17@2` `resid_post`)
          commitment vectors via `GpuVisit41DeflationStepper` + `fp64` `CGS2`, leaving `slot.cache` untouched.
        - Stage B (`[B <= K, 1, D]` batched continuation): complete all `K` siblings' Option-C `4`-beat turns."""
        turn = _SiblingTurn()
        turn.batcher = self
        turn.req = req
        turn.default_kv_slot = default_kv_slot
        turn.prepare()
        with _slot_lease_guard(turn.eng, turn.slot, turn.slot_id, op_name="generate_deflated_siblings"), torch.no_grad():
            turn.open_radix()
            try:
                turn.orient()
                turn.decode()
            except ThinkingBudgetAborted as aborted:
                return aborted.wire("status")
            return turn.finish()
