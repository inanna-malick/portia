"""Orient and latch the tentative opcode for isolated and sibling turns."""
from __future__ import annotations

from .. import step_batcher as _pkg

from importlib.resources import files
from typing import Any

import torch

from ..gpu_deflator import GpuVisit41DeflationStepper
from ..tml_native_tools import (
    apply_read_echopraxia_spring_inplace,
    resolve_active_read_echopraxia_spring,
)
from .batch_loop import BatchStepResult
from .capture import _CapturedAnchorPayload
from worker_common.banks import LoopSiteKey
from worker_common.utf8_stream import IncrementalUtf8Decoder


MARKDOWN_DOC_LARK = files("inkling_worker").joinpath("markdown_doc.lark").read_text(encoding="utf-8")


def _sample_markdown_token(
    engine: Any, matcher: Any, logits: torch.Tensor, slot_idx: int,
    generator: torch.Generator | None, temperature: float, min_p: float | None, end_token: int,
) -> int:
    """Sample one natural token or a legal ISA close, advancing just this lane's document."""
    engine.bitmask_buffer.apply_matcher_mask_inplace(
        matcher, logits, legal_stop_token_ids=(end_token,), slot_idx=slot_idx
    )
    token = engine._sample_from_logits(logits, temperature=temperature, min_p=min_p, generator=generator)
    if matcher is not None:
        if token == end_token:
            if not matcher.is_accepting():
                raise RuntimeError("MarkdownDoc ended before its current construct was complete")
        elif not matcher.consume_token(token):
            raise RuntimeError(f"MarkdownDoc rejected thinking token {token}: {matcher.get_error()}")
    return token


def _make_seeded_generator(seed_u64: int, device: torch.device) -> torch.Generator:
    """Create a `torch.Generator` seeded with `(seed_u64 % 2^64)`."""
    masked = int(seed_u64) % (1 << 64)
    try:
        gen = _pkg.torch.Generator(device=device)
    except RuntimeError:
        gen = _pkg.torch.Generator(device="cpu")
    gen.manual_seed(masked)
    return gen


def _make_lookahead_generator(seed: Any, device: torch.device) -> torch.Generator | None:
    """Isolate Beat-2 lookahead RNG as `(seed + 503) % 2^64` so lookahead never perturbs main RNG."""
    if seed is None:
        return None
    return _pkg._make_seeded_generator((int(seed) + 503) % (1 << 64), device)


class _OptionCOrient:
    def _pack_step_anchor(self, step_res: BatchStepResult) -> _CapturedAnchorPayload | None:
        if step_res.anchor_mlp_in_bf16 is None or step_res.anchor_resid_post_bf16 is None:
            return None
        return _pkg._CapturedAnchorPayload(
            mlp_in_bf16=step_res.anchor_mlp_in_bf16,
            resid_post_bf16=step_res.anchor_resid_post_bf16,
            router_ids_i32=step_res.anchor_router_ids_i32,
            router_weights_f32=step_res.anchor_router_weights_f32,
            global_attn_f32=step_res.anchor_global_attn_f32,
            global_visits=step_res.anchor_global_visits,
            named_spans=tuple(self.anchor_named_spans or ()),
            tok_idx=int(step_res.tok_idx),
            emitted_token_id=int(step_res.token_id),
        )

    def _forward_chunk_on_slot(
        self,
        bank_key: str,
        chunk_ids: list[int],
        *,
        cap_sites: list[LoopSiteKey] | None = None,
        cap_res: bool = False,
        active_think_last: bool = False,
        passive_v41: bool = False,
        want_anchor: bool = False,
    ) -> tuple[dict[str, dict[str, list[float]]], _CapturedAnchorPayload | None]:
        if not chunk_ids:
            return {}, None
        chk_fn = getattr(self.eng, "_check_slot_cancelled", None)
        if chk_fn is not None:
            chk_fn(self.slot_id)
        if len(chunk_ids) == 1:
            step_res = yield _pkg.BatchStepCursor(
                slot=self.slot,
                token_id=chunk_ids[0],
                resolved_bank=bank_key,
                record_token=True,
                sidecar_bank=self.eff_sb,
                capture_sites=cap_sites,
                capture_residual=cap_res,
                active_thinking=active_think_last,
                deflator=self.deflator,
                observe_passive_v41=passive_v41,
                clause_token_spans=self.clause_spans,
                clause_mass_acc=self.clause_mass_acc,
                anchor_site_steps=self.anchor_site_steps if want_anchor else None,
                anchor_named_spans=self.anchor_named_spans if want_anchor else None,
            )
            return step_res.captured_sites, (self._pack_step_anchor(step_res) if want_anchor else None)

        if want_anchor and len(chunk_ids) > 1:
            self.eng._forward_tokens(
                bank_key,
                chunk_ids[:-1],
                slot=self.slot,
                slot_id=self.slot_id,
                sidecar_bank=self.eff_sb,
                clause_token_spans=self.clause_spans,
                clause_mass_acc=self.clause_mass_acc,
            )
            step_res_last = yield _pkg.BatchStepCursor(
                slot=self.slot,
                token_id=chunk_ids[-1],
                resolved_bank=bank_key,
                record_token=True,
                sidecar_bank=self.eff_sb,
                capture_sites=cap_sites,
                capture_residual=cap_res,
                active_thinking=active_think_last,
                deflator=self.deflator,
                observe_passive_v41=passive_v41,
                clause_token_spans=self.clause_spans,
                clause_mass_acc=self.clause_mass_acc,
                anchor_site_steps=self.anchor_site_steps,
                anchor_named_spans=self.anchor_named_spans,
            )
            return step_res_last.captured_sites, self._pack_step_anchor(step_res_last)

        cs_out, _ = self.eng._forward_tokens(
            bank_key,
            chunk_ids,
            slot=self.slot,
            slot_id=self.slot_id,
            sidecar_bank=self.eff_sb,
            capture_sites=cap_sites,
            capture_residual=cap_res,
            active_thinking=active_think_last,
            deflator=self.deflator if (active_think_last or passive_v41) else None,
            deflator_last_token_only=True,
            observe_passive_v41=passive_v41 and not active_think_last,
            clause_token_spans=self.clause_spans,
            clause_mass_acc=self.clause_mass_acc,
        )
        return cs_out, None

    def orient(self):
        from ...engine import TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MESSAGE_TOOL

        if self.slot.cache is None:
            self.slot.cache = _pkg.create_inkling_loop_cache(self.eng.text_config, device=self.eng.device)
        self.seq_len_before = int(self.slot.cache.get_seq_length())
        if self.open_thinking_envelope and self.budget_policy is _pkg.ThinkingBudgetPolicy.ABORT:
            gear_width = max((
                len(self.eng.plain_codec.encode_plain(g.section_header_markdown)) + g.max_plan_tokens
                for branch in self.branches if (g := branch.plan_gear_shift) is not None
            ), default=0)
            self.pre_turn_role = self.slot.role_bank
            self.pre_turn_matcher = self.slot.active_ll_matcher
            self.pre_turn_span_key = self.slot.active_grammar_span_key
            self.abort_checkpoint = _pkg.capture_tip_crop_checkpoint(
                self.slot, max_crop_tokens=4 + self.max_orient_tokens + gear_width, topology=self.eng.topology
            )
        has_prior_tool_msg = any(
            int(t) == TOK_MESSAGE_TOOL for t in self.slot.session_token_ids[:self.seq_len_before]
        )
        self.slot.active_ll_matcher = None
        self.slot.active_grammar_span_key = None

        pre_snap_id = self.req.get("save_pre_turn_snapshot")
        if pre_snap_id is not None and str(pre_snap_id).strip():
            self.slot.snapshots.save_snapshot(str(pre_snap_id), self.slot)
        if "role_stance_bank" in self.req and self.req.get("role_stance_bank") is not None:
            self.slot.role_bank = self.resolved_role_bank

        self.clause_mass_acc: torch.Tensor | None = (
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
            self.parsed_anchor_kinds = ["turn_open_think" if self.open_thinking_envelope else "cot_end_handoff"]
        raw_explicit_anchor_steps = self.req.get("anchor_site_steps")
        self.anchor_site_steps: list[int] | None = (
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
        self.anchor_named_spans: list[tuple[str, int, int]] | None = (
            _pkg._discover_semantic_spans_from_tokens(self.slot.session_token_ids[:self.seq_len_before], self.clause_spans)
            if self.need_anchors
            else None
        )
        self.captured_anchors_by_kind: dict[str, _CapturedAnchorPayload] = {}
        orient_anchor_snapshots: list[_CapturedAnchorPayload] = []

        self.raw_deflator_spec = self.req.get("visit41_deflator")
        if isinstance(self.raw_deflator_spec, dict):
            deflator_budget = max(0, int(self.raw_deflator_spec.get("stem_tokens", _pkg.DEFAULT_DEFLATOR_STEM_TOKENS)))
        else:
            deflator_budget = _pkg.DEFAULT_DEFLATOR_STEM_TOKENS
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

        self.orient_token_ids: list[int] = []
        self.orient_thinking_md = ""
        self.plan_hdr_token_ids: list[int] = []
        self.plan_body_token_ids: list[int] = []
        self.plan_section_md: str | None = None
        self.resolved_plan_bank = _pkg.BASE_BANK
        self.thinking_truncated = False


        want_digest_anchor = (
            self.need_anchors
            and _pkg.AnchorKind.POST_PROBE_DIGEST.value in self.parsed_anchor_kinds
            and has_prior_tool_msg
        )
        self.handoff_logits_snapshot: torch.Tensor | None = None

        if self.open_thinking_envelope:

            # Beat 1 (Orient): prefill `<|message_model|><|content_thinking|>` under `role_stance_bank`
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

            self.thinking_matcher = (
                None if self.is_tml_native_bash else self.eng.grammar_cache.acquire_matcher(MARKDOWN_DOC_LARK)
            )
            think_utf8 = _pkg.IncrementalUtf8Decoder()
            think_pieces: list[str] = []
            saw_end_orient = self.max_orient_tokens == 0
            want_mid_anchor = self.need_anchors and "cot_mid_realization" in self.parsed_anchor_kinds
            read_spring = resolve_active_read_echopraxia_spring(
                self.eng, self.req, self.slot.session_token_ids[: self.seq_len_before]
            )
            for step_idx in range(self.max_orient_tokens):
                t_logits = self.slot.last_logits.detach().float().clone()
                apply_read_echopraxia_spring_inplace(
                    t_logits, step_idx=step_idx, spring=read_spring, tok_end_message=TOK_END_MESSAGE
                )
                t_tid = _sample_markdown_token(
                    self.eng, self.thinking_matcher, t_logits, self.slot.bitmask_slot_idx,
                    self.generator, self.temperature, self.min_p, TOK_END_MESSAGE,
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

            # Beat 2 (Lookahead Opcode Latch): checkpoint tip, forward `[200010, 200001]`, sample legal `ExoChannel`
            self.tip_ckpt = (
                _pkg.capture_tip_crop_checkpoint(self.slot, max_crop_tokens=2, topology=self.eng.topology)
                if not self.orient_truncated else None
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
        else:
            self.orient_truncated = False
            self.tip_ckpt = None
            self.pre_lookahead_clause_mass = None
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

        self.handoff_logits_snapshot = self.slot.last_logits.detach().clone() if self.slot.last_logits is not None else None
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


class _SiblingsOrient:
    def orient(self):
        from ...engine import TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL
        from worker_common.banks import DiscoveryArm
        from worker_common.deflation import sample_sham_orthonormal_basis

        q_deflate = self.q_prior.clone()
        self.q_siblings = _pkg.torch.empty((self.d_model, 0), dtype=_pkg.torch.float64, device=self.dev)
        self.steppers: list[GpuVisit41DeflationStepper] = []
        self.commitment_vecs: list[torch.Tensor] = []
        self.stem_counts: list[int] = [0 for _ in range(self.k_siblings)]
        self.lane_basis_f32_per_sib: list[torch.Tensor] = []
        self.lane_basis_vecs_per_sib: list[list[list[float]]] = []
        self.lane_basis_sha_per_sib: list[str] = []

        def _quantize_lane_basis_f32(q_mat_64: torch.Tensor) -> tuple[torch.Tensor, list[list[float]], str, torch.Tensor]:
            if int(q_mat_64.shape[1]) == 0:
                empty_f32 = _pkg.torch.empty((0, self.d_model), dtype=_pkg.torch.float32)
                return (
                    empty_f32,
                    [],
                    _pkg.compute_lane_basis_sha256(empty_f32),
                    _pkg.torch.empty((self.d_model, 0), dtype=_pkg.torch.float64, device=self.dev),
                )
            rows_f32 = q_mat_64.detach().T.to(device="cpu", dtype=_pkg.torch.float32).contiguous()
            rows_f32 = _pkg.torch.where(rows_f32 == 0.0, _pkg.torch.zeros_like(rows_f32), rows_f32).contiguous()
            q_back_64 = rows_f32.T.to(device=self.dev, dtype=_pkg.torch.float64).contiguous()
            return rows_f32, rows_f32.tolist(), _pkg.compute_lane_basis_sha256(rows_f32), q_back_64

        self.orient_token_ids: list[list[int]] = [[] for _ in range(self.k_siblings)]
        think_utf8s: list[IncrementalUtf8Decoder] = [_pkg.IncrementalUtf8Decoder() for _ in range(self.k_siblings)]
        think_pieces: list[list[str]] = [[] for _ in range(self.k_siblings)]
        self.orient_thinking_md: list[str] = ["" for _ in range(self.k_siblings)]
        saw_end_orient: list[bool] = [self.max_orient_tokens == 0 for _ in range(self.k_siblings)]
        self.thinking_truncated: list[bool] = [False for _ in range(self.k_siblings)]

        self.all_sibs = list(range(self.k_siblings))
        eff_stem = min(self.stem_tokens, self.max_orient_tokens) if self.open_thinking_envelope else 0

        # ── Stage A (`0..stem_tokens` Sequential Orthogonal Stems on `SharedPrefixRadixBranchCache`) ──
        if self.open_thinking_envelope:
            self.thinking_matchers = (
                [None for _ in self.all_sibs]
                if self.is_tml_native_bash
                else [self.eng.grammar_cache.acquire_matcher(MARKDOWN_DOC_LARK) for _ in self.all_sibs]
            )
            sib_read_spring = resolve_active_read_echopraxia_spring(
                self.eng, self, self.slot.session_token_ids[: self.shared_prefix_seq_len]
            )
            # Forward `TOK_MESSAGE_MODEL` once across all `K` siblings (`[K, 1, D]`):
            self._step_radix_1tok(
                self.all_sibs,
                [TOK_MESSAGE_MODEL] * self.k_siblings,
                [self.resolved_role_bank] * self.k_siblings,
            )

            for k in range(self.k_siblings):
                if self.arm_mode == DiscoveryArm.RANDOM.value:
                    q_lane_basis = _pkg.torch.empty((self.d_model, 0), dtype=_pkg.torch.float64, device=self.dev)
                elif self.arm_mode == DiscoveryArm.SHAM_DEFLATE.value:
                    keep_m = _pkg.torch.ones((self.d_model,), dtype=_pkg.torch.float64, device=self.dev)
                    for oc in (
                        self.explicit_outlier_coords
                        if self.explicit_outlier_coords is not None
                        else (() if self.d_model != 2304 else _pkg.EMPIRICAL_OUTLIER_COORDS)
                    ):
                        if 0 <= int(oc) < self.d_model:
                            keep_m[int(oc)] = 0.0
                    q_lane_basis = sample_sham_orthonormal_basis(
                        self.d_model,
                        k + int(self.q_prior.shape[1]),
                        seed_base=self.effective_seed_base,
                        lane_idx=k,
                        keep_mask=keep_m,
                        device=self.dev,
                    )
                else:
                    q_lane_basis = q_deflate
                lb_f32, lb_vecs, lb_sha, q_lane_quant = _quantize_lane_basis_f32(q_lane_basis)
                self.lane_basis_f32_per_sib.append(lb_f32)
                self.lane_basis_vecs_per_sib.append(lb_vecs)
                self.lane_basis_sha_per_sib.append(lb_sha)
                stepper_k = _pkg.GpuVisit41DeflationStepper(
                    mu_bg=self.mu_dev,
                    q_k=q_lane_quant,
                    gamma=self.gamma,
                    target_visit=_pkg.VISIT_41_COMMITMENT_IDX,
                    max_tokens=eff_stem + 1,
                    stem_tokens=eff_stem + 1,
                    outlier_coords=self.explicit_outlier_coords,
                    sigma_inv_sqrt=self.sigma_inv_sqrt_dev,
                    sigma_inv_is_identity=self.sigma_inv_is_identity,
                    max_rut_lag=self.eff_max_rut_lag,
                    prior_turn_history=self.prior_v41_hist,
                    pin_q=self.slot_pin_q,
                    prompt_rows=self.slot_prompt_rows,
                    device=self.dev,
                    armed=True,
                    assume_orthonormal_q=False,
                )
                self.steppers.append(stepper_k)

                # Deflate right at `<|content_thinking|>` (`turn_open_think`) so sibling `k >= 1` diverges from token 0:
                _, anc_open_list = self._step_radix_1tok(
                    [k],
                    [TOK_CONTENT_THINKING],
                    [self.resolved_role_bank],
                    active_steppers=[stepper_k],
                    anchor_mask=[self.need_anchors],
                )
                if anc_open_list and anc_open_list[0] is not None:
                    self.captured_anchors_per_sib[k][_pkg.AnchorKind.TURN_OPEN_THINK.value] = anc_open_list[0]
                    if self.want_digest_anchor:
                        self.captured_anchors_per_sib[k][_pkg.AnchorKind.POST_PROBE_DIGEST.value] = anc_open_list[0]

                for step_idx in range(eff_stem):
                    t_logits = self.cur_logits[k].clone()
                    apply_read_echopraxia_spring_inplace(
                        t_logits, step_idx=step_idx, spring=sib_read_spring, tok_end_message=TOK_END_MESSAGE
                    )
                    t_tid = _sample_markdown_token(
                        self.eng, self.thinking_matchers[k], t_logits, k,
                        self.generators[k], self.temperature, self.min_p, TOK_END_MESSAGE,
                    )
                    if t_tid == TOK_END_MESSAGE:
                        saw_end_orient[k] = True
                        break
                    self.orient_token_ids[k].append(t_tid)
                    self.stem_counts[k] += 1
                    think_pieces[k].append(
                        think_utf8s[k].push_token_bytes(self.eng._raw_token_bytes(t_tid), final=False)
                    )
                    _, anc_mid_list = self._step_radix_1tok(
                        [k],
                        [t_tid],
                        [self.resolved_role_bank],
                        active_steppers=[stepper_k],
                        anchor_mask=[self.want_mid_anchor],
                    )
                    if self.want_mid_anchor and anc_mid_list and anc_mid_list[0] is not None:
                        self.orient_mid_snaps_per_sib[k].append(anc_mid_list[0])

                v_commit_k = stepper_k.harvest_commitment_unit_vector()
                self.commitment_vecs.append(v_commit_k)
                prev_deflate_cols = int(q_deflate.shape[1])
                q_deflate = _pkg.append_cgs2_orthonormal_column(
                    q_deflate,
                    v_commit_k,
                    outlier_keep_mask=stepper_k.outlier_keep_mask,
                )
                if int(q_deflate.shape[1]) > prev_deflate_cols:
                    self.q_siblings = _pkg.append_cgs2_orthonormal_column(
                        self.q_siblings,
                        q_deflate[:, -1],
                        outlier_keep_mask=stepper_k.outlier_keep_mask,
                    )

            # ── Stage B Part 1: Batched `[B <= K, 1, D]` remaining OrientThinking + Beat 2 Lookahead ──
            for step_idx in range(eff_stem, self.max_orient_tokens):
                active_orient = [k for k in range(self.k_siblings) if not saw_end_orient[k]]
                if not active_orient:
                    break
                fwd_sibs: list[int] = []
                fwd_tids: list[int] = []
                for k in active_orient:
                    t_logits = self.cur_logits[k].clone()
                    apply_read_echopraxia_spring_inplace(
                        t_logits, step_idx=step_idx, spring=sib_read_spring, tok_end_message=TOK_END_MESSAGE
                    )
                    t_tid = _sample_markdown_token(
                        self.eng, self.thinking_matchers[k], t_logits, k,
                        self.generators[k], self.temperature, self.min_p, TOK_END_MESSAGE,
                    )
                    if t_tid == TOK_END_MESSAGE:
                        saw_end_orient[k] = True
                    else:
                        self.orient_token_ids[k].append(t_tid)
                        think_pieces[k].append(
                            think_utf8s[k].push_token_bytes(self.eng._raw_token_bytes(t_tid), final=False)
                        )
                        fwd_sibs.append(k)
                        fwd_tids.append(t_tid)
                if not fwd_sibs:
                    break
                _, anc_mids = self._step_radix_1tok(
                    fwd_sibs,
                    fwd_tids,
                    [self.resolved_role_bank] * len(fwd_sibs),
                    passive_steppers=[self.steppers[k] for k in fwd_sibs],
                    anchor_mask=[self.want_mid_anchor] * len(fwd_sibs),
                )
                if self.want_mid_anchor:
                    for local_i, sib_k in enumerate(fwd_sibs):
                        if anc_mids[local_i] is not None:
                            self.orient_mid_snaps_per_sib[sib_k].append(anc_mids[local_i])  # type: ignore[arg-type]

            self.orient_truncated_per_sib: list[bool] = [False for _ in range(self.k_siblings)]
            for k in range(self.k_siblings):
                if self.want_mid_anchor and self.orient_mid_snaps_per_sib[k]:
                    snaps_k = self.orient_mid_snaps_per_sib[k]
                    self.captured_anchors_per_sib[k][_pkg.AnchorKind.COT_MID_REALIZATION.value] = snaps_k[
                        len(snaps_k) // 2
                    ]
                self.orient_mid_snaps_per_sib[k].clear()
                tail = think_utf8s[k].push_token_bytes(b"", final=True)
                if saw_end_orient[k]:
                    think_pieces[k].append(tail)
                self.orient_thinking_md[k] = "".join(think_pieces[k])
                self.orient_truncated_per_sib[k] = (not saw_end_orient[k]) and (self.max_orient_tokens > 0)
                self.thinking_truncated[k] = self.budget_policy.close(
                    self.orient_truncated_per_sib[k], "ThinkingBody", self.max_orient_tokens,
                    self.target_kv_slots[k] if self.target_kv_slots else self.slot_id,
                )

            self.pre_lookahead_clause_mass: list[torch.Tensor] | None = (
                [self.clause_mass_per_sib[k].clone() for k in range(self.k_siblings)]
                if self.clause_mass_per_sib is not None
                else None
            )
            self._step_radix_1tok(
                self.all_sibs,
                [TOK_END_MESSAGE] * self.k_siblings,
                [self.resolved_orient_bank] * self.k_siblings,
            )
            cs_b2, anc_b2 = self._step_radix_1tok(
                self.all_sibs,
                [TOK_MESSAGE_MODEL] * self.k_siblings,
                [self.resolved_orient_bank] * self.k_siblings,
                want_site_capture=bool(self.site_target_map),
                anchor_mask=[self.need_anchors] * self.k_siblings,
            )
            for k in range(self.k_siblings):
                if cs_b2[k]:
                    self.captured_sites_per_sib[k].update(cs_b2[k])
                if anc_b2[k] is not None:
                    self.captured_anchors_per_sib[k][_pkg.AnchorKind.COT_END_HANDOFF.value] = anc_b2[k]  # type: ignore[assignment]
        else:
            self.orient_truncated_per_sib = [False for _ in range(self.k_siblings)]
            self.pre_lookahead_clause_mass = None
            for k in range(self.k_siblings):
                if self.arm_mode == DiscoveryArm.RANDOM.value:
                    q_lane_basis = _pkg.torch.empty((self.d_model, 0), dtype=_pkg.torch.float64, device=self.dev)
                elif self.arm_mode == DiscoveryArm.SHAM_DEFLATE.value:
                    keep_m = _pkg.torch.ones((self.d_model,), dtype=_pkg.torch.float64, device=self.dev)
                    for oc in (
                        self.explicit_outlier_coords
                        if self.explicit_outlier_coords is not None
                        else (() if self.d_model != 2304 else _pkg.EMPIRICAL_OUTLIER_COORDS)
                    ):
                        if 0 <= int(oc) < self.d_model:
                            keep_m[int(oc)] = 0.0
                    q_lane_basis = sample_sham_orthonormal_basis(
                        self.d_model,
                        k + int(self.q_prior.shape[1]),
                        seed_base=self.effective_seed_base,
                        lane_idx=k,
                        keep_mask=keep_m,
                        device=self.dev,
                    )
                else:
                    q_lane_basis = q_deflate
                lb_f32, lb_vecs, lb_sha, q_lane_quant = _quantize_lane_basis_f32(q_lane_basis)
                self.lane_basis_f32_per_sib.append(lb_f32)
                self.lane_basis_vecs_per_sib.append(lb_vecs)
                self.lane_basis_sha_per_sib.append(lb_sha)
                stepper_k = _pkg.GpuVisit41DeflationStepper(
                    mu_bg=self.mu_dev,
                    q_k=q_lane_quant,
                    gamma=self.gamma,
                    target_visit=_pkg.VISIT_41_COMMITMENT_IDX,
                    max_tokens=1,
                    stem_tokens=1,
                    outlier_coords=self.explicit_outlier_coords,
                    sigma_inv_sqrt=self.sigma_inv_sqrt_dev,
                    sigma_inv_is_identity=self.sigma_inv_is_identity,
                    max_rut_lag=self.eff_max_rut_lag,
                    prior_turn_history=self.prior_v41_hist,
                    pin_q=self.slot_pin_q,
                    prompt_rows=self.slot_prompt_rows,
                    device=self.dev,
                    armed=True,
                    assume_orthonormal_q=False,
                )
                self.steppers.append(stepper_k)
                cs_open_k, anc_open_k = self._step_radix_1tok(
                    [k],
                    [TOK_MESSAGE_MODEL],
                    [self.resolved_orient_bank],
                    active_steppers=[stepper_k],
                    want_site_capture=bool(self.site_target_map),
                    anchor_mask=[self.need_anchors],
                )
                if cs_open_k and cs_open_k[0]:
                    self.captured_sites_per_sib[k].update(cs_open_k[0])
                if anc_open_k and anc_open_k[0] is not None:
                    self.captured_anchors_per_sib[k][_pkg.AnchorKind.COT_END_HANDOFF.value] = anc_open_k[0]
                    if self.want_digest_anchor:
                        self.captured_anchors_per_sib[k][_pkg.AnchorKind.POST_PROBE_DIGEST.value] = anc_open_k[0]

                v_commit_k = stepper_k.harvest_commitment_unit_vector()
                self.commitment_vecs.append(v_commit_k)
                prev_deflate_cols = int(q_deflate.shape[1])
                q_deflate = _pkg.append_cgs2_orthonormal_column(
                    q_deflate,
                    v_commit_k,
                    outlier_keep_mask=stepper_k.outlier_keep_mask,
                )
                if int(q_deflate.shape[1]) > prev_deflate_cols:
                    self.q_siblings = _pkg.append_cgs2_orthonormal_column(
                        self.q_siblings,
                        q_deflate[:, -1],
                        outlier_keep_mask=stepper_k.outlier_keep_mask,
                    )
