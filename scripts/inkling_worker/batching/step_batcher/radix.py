"""Validate sibling requests and execute shared-prefix radix steps."""
from __future__ import annotations

from .. import step_batcher as _pkg


import torch

from ..gpu_deflator import GpuVisit41DeflationStepper
from ..tml_native_bash import is_tml_native_tools_profile, is_tml_native_v0_profile, resolve_profile_min_p
from .capture import _CapturedAnchorPayload
from worker_common.inkling_loop_pass import LayerVisitResult, VisitCallContext


class _SiblingsRequest:
    def _vec_1d(self, t_1d: torch.Tensor) -> list[float]:
        return [float(x) for x in t_1d.detach().to("cpu", dtype=_pkg.torch.float32).tolist()]

    def prepare(self):
        from worker_common.deflation import validate_discovery_arm_and_gamma
        from ...engine import (
            DEFAULT_EXO_MAX_TURN_TOKENS,
            DEFAULT_EXO_MIN_P,
            DEFAULT_EXO_TEMPERATURE,
            TOK_MESSAGE_TOOL,
            _parse_site_coord_item,
        )
        from worker_common.banks import DiscoveryArm

        if not isinstance(self.req, dict):
            raise ValueError("generate_deflated_siblings requires a JSON request object")
        self.inner = self.req["request"] if isinstance(self.req.get("request"), dict) else self.req

        self.base_turn = self.inner.get("base_turn")
        if not isinstance(self.base_turn, dict):
            raise ValueError("generate_deflated_siblings requires a JSON object in 'base_turn'")

        if "k_siblings" not in self.inner or self.inner["k_siblings"] is None:
            raise ValueError("generate_deflated_siblings requires 'k_siblings'")
        self.k_siblings = int(self.inner["k_siblings"])
        if not 1 <= self.k_siblings <= _pkg.MAX_DEFLATED_SIBLINGS:
            raise ValueError(
                f"ExoDeflatedSiblingsRequest.k_siblings ({self.k_siblings}) must be in 1..={_pkg.MAX_DEFLATED_SIBLINGS}"
            )

        stem_raw = self.inner.get("stem_tokens", _pkg.DEFAULT_DEFLATOR_STEM_TOKENS)
        self.stem_tokens = int(_pkg.DEFAULT_DEFLATOR_STEM_TOKENS if stem_raw is None else stem_raw)
        if not 1 <= self.stem_tokens <= _pkg.MAX_DEFLATED_SIBLING_STEM_TOKENS:
            raise ValueError(
                f"ExoDeflatedSiblingsRequest.stem_tokens ({self.stem_tokens}) must be in 1..={_pkg.MAX_DEFLATED_SIBLING_STEM_TOKENS}"
            )


        arm_raw = self.inner.get("arm", self.req.get("arm"))
        arm_alias = str(arm_raw).strip().lower() if arm_raw is not None else DiscoveryArm.DEFLATED.value
        if arm_alias == "active":
            arm_alias = DiscoveryArm.DEFLATED.value
        elif arm_alias == "sham":
            arm_alias = DiscoveryArm.SHAM_DEFLATE.value
        gamma_raw = self.inner.get(
            "gamma",
            0.0
            if arm_alias == DiscoveryArm.RANDOM.value
            else _pkg.DEFAULT_DEFLATED_SIBLING_GAMMA,
        )
        if arm_alias == DiscoveryArm.SHAM_DEFLATE.value and gamma_raw is not None:
            gamma_f = float(gamma_raw)
            if not _pkg.math.isfinite(gamma_f) or not 0.0 <= gamma_f <= 2.0:
                raise ValueError(
                    f"ExoDeflatedSiblingsRequest: gamma ({gamma_raw!r}) for sham_deflate must lie in [0.0, 2.0]"
                )
            if gamma_f == 0.0:
                self.arm_mode, self.gamma = DiscoveryArm.SHAM_DEFLATE.value, 0.0
            else:
                try:
                    self.arm_mode, self.gamma = validate_discovery_arm_and_gamma(arm_alias, gamma_raw)
                except ValueError as exc:
                    raise ValueError(f"ExoDeflatedSiblingsRequest: {exc}") from exc
        else:
            try:
                self.arm_mode, self.gamma = validate_discovery_arm_and_gamma(arm_alias, gamma_raw)
            except ValueError as exc:
                raise ValueError(f"ExoDeflatedSiblingsRequest: {exc}") from exc

        self.whitener_spec = self.inner.get("whitener_spec")
        if self.whitener_spec is not None:
            if not isinstance(self.whitener_spec, dict):
                raise ValueError("ExoDeflatedSiblingsRequest.whitener_spec must be a JSON object or null")
            ws_gamma = float(self.whitener_spec.get("gamma", 1.0))
            if not _pkg.math.isfinite(ws_gamma) or ws_gamma < 0.0:
                raise ValueError(f"whitener_spec.gamma ({ws_gamma}) must be finite and >= 0.0")
            ws_lag = int(self.whitener_spec.get("max_rut_lag", _pkg.DEFAULT_MAX_RUT_LAG))
            if ws_lag < 1:
                raise ValueError("whitener_spec.max_rut_lag must be >= 1")
            ws_thresh = self.whitener_spec.get("rut_cosine_threshold")
            if ws_thresh is not None and not _pkg.math.isfinite(float(ws_thresh)):
                raise ValueError("whitener_spec.rut_cosine_threshold must be finite")
            for row in self.whitener_spec.get("prior_whitened_vectors") or ():
                if not isinstance(row, (list, tuple)) or any(not _pkg.math.isfinite(float(v)) for v in row):
                    raise ValueError("whitener_spec.prior_whitened_vectors contains non-finite value")

        raw_branches = self.base_turn.get("branches")
        if not isinstance(raw_branches, list) or not raw_branches:
            raise ValueError("generate_deflated_siblings requires non-empty base_turn.branches")

        self.eng = self.batcher.engine
        self.branches = []
        seen_channels: set[str] = set()
        for raw_b in raw_branches:
            parsed_b = self.eng._parse_exo_isa_branch(raw_b)
            if parsed_b.channel in seen_channels:
                raise ValueError(
                    f"Duplicate ExoChannel {parsed_b.channel!r} in ExoDeflatedSiblingsRequest.base_turn.branches"
                )
            seen_channels.add(parsed_b.channel)
            self.branches.append(parsed_b)

        raw_wp = self.base_turn.get("wire_profile", self.inner.get("wire_profile", self.req.get("wire_profile")))
        self.is_tml_native_tools = is_tml_native_tools_profile(raw_wp)
        self.is_tml_native_bash = is_tml_native_v0_profile(raw_wp)
        self.tml_post_think_blocks_per_sib = [[] for _ in range(self.k_siblings)]

        sampling = self.base_turn.get("sampling") if isinstance(self.base_turn.get("sampling"), dict) else {}
        self.temperature = float(
            sampling["temperature"]
            if "temperature" in sampling and sampling["temperature"] is not None
            else (
                self.base_turn["temperature"]
                if "temperature" in self.base_turn and self.base_turn["temperature"] is not None
                else DEFAULT_EXO_TEMPERATURE
            )
        )
        if not _pkg.math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"base_turn.sampling.temperature ({self.temperature}) must be finite and >= 0.0")
        self.min_p: float | None = resolve_profile_min_p(
            sampling,
            self.base_turn,
            is_tml_native_bash=self.is_tml_native_bash,
            default_exo_min_p=DEFAULT_EXO_MIN_P,
        )
        if self.min_p is not None and (not _pkg.math.isfinite(self.min_p) or not 0.0 <= self.min_p <= 1.0):
            raise ValueError(f"base_turn.sampling.min_p ({self.min_p}) must be finite and in 0.0..=1.0")

        raw_slot = (
            self.base_turn.get("kv_slot")
            if self.base_turn.get("kv_slot") is not None
            else (
                self.inner.get("kv_slot")
                if self.inner.get("kv_slot") is not None
                else self.req.get("kv_slot", self.default_kv_slot)
            )
        )
        self.slot_id = _pkg._normalize_kv_slot_id(raw_slot)
        if hasattr(self.eng, "_assert_slot_not_poisoned"):
            self.eng._assert_slot_not_poisoned(self.slot_id)
        cancel_fn = getattr(self.eng, "_check_slot_cancelled", None)
        if callable(cancel_fn):
            cancel_fn(self.slot_id)

        raw_target_slots = self.inner.get("target_kv_slots") or []
        if not isinstance(raw_target_slots, list):
            raise ValueError("ExoDeflatedSiblingsRequest.target_kv_slots must be a list of slot IDs")
        self.target_kv_slots: list[str] = []
        if raw_target_slots:
            if len(raw_target_slots) != self.k_siblings:
                raise ValueError(
                    f"ExoDeflatedSiblingsRequest.target_kv_slots len ({len(raw_target_slots)}) != k_siblings ({self.k_siblings})"
                )
            seen_targets: set[str] = set()
            for idx_ts, raw_ts in enumerate(raw_target_slots):
                if raw_ts is None or not str(raw_ts).strip():
                    raise ValueError(f"ExoDeflatedSiblingsRequest.target_kv_slots[{idx_ts}] must be non-empty")
                norm_ts = _pkg._normalize_kv_slot_id(raw_ts)
                if norm_ts in seen_targets:
                    raise ValueError(f"Duplicate target_kv_slot {norm_ts!r} in ExoDeflatedSiblingsRequest")
                seen_targets.add(norm_ts)
                if hasattr(self.eng, "_assert_slot_not_poisoned"):
                    self.eng._assert_slot_not_poisoned(norm_ts)
                if callable(cancel_fn):
                    cancel_fn(norm_ts)
                self.target_kv_slots.append(norm_ts)

        self.raw_baseline_spans = self.inner.get("baseline_turn_spans") or []
        if not isinstance(self.raw_baseline_spans, list):
            raise ValueError("ExoDeflatedSiblingsRequest.baseline_turn_spans must be a list of span objects")
        if self.slot_id not in self.eng._kv_slots:
            self.eng._kv_slots[self.slot_id] = self.eng._new_slot_state()
        self.slot = self.eng._kv_slots[self.slot_id]
        self.eng._ensure_slot_resident(self.slot)
        self.eff_sb = self.eng.resolve_slot_sidecar_bank(
            self.slot,
            req=(
                self.base_turn
                if any(
                    k in self.base_turn
                    for k in ("cartridge_overlay", "cartridge_blob_sha256", "overlay_cartridge_blob_sha256", "use_stock_overlay")
                )
                else self.inner
            ),
        )
        if not self.is_tml_native_bash:
            self.eng._guard_exo_isa_branches_ready(
                self.branches,
                allow_unpatched_override=bool(
                    self.base_turn.get("allow_unpatched_exo_isa", self.inner.get("allow_unpatched_exo_isa", False))
                ),
                sidecar_bank=self.eff_sb,
            )

        self.shared_prefix_seq_len = int(self.slot.cache.get_seq_length()) if self.slot.cache is not None else 0
        has_prior_tool_msg = any(
            int(t) == TOK_MESSAGE_TOOL for t in self.slot.session_token_ids[:self.shared_prefix_seq_len]
        )
        self.dev = self.eng.device
        self.topo = self.eng.topology
        self.total_steps = self.topo.total_visit_steps
        self.d_model = self.eng.d_model
        self.dtype = next(self.eng.text_model.parameters()).dtype

        self.resolved_role_bank = self.eff_sb.resolve_bank_key(self.base_turn.get("role_stance_bank", _pkg.BASE_BANK))
        self.resolved_orient_bank = self.eff_sb.resolve_bank_key(
            self.base_turn.get("orient_bank", _pkg.ORIENT_TRUNK_BANK)
        )

        self.budget_policy = _pkg.ThinkingBudgetPolicy(self.base_turn.get("thinking_budget_policy", "abort_on_budget"))
        parsed_effort = _pkg.parse_tml_effort(
            self.base_turn.get("effort", self.inner.get("effort", self.req.get("effort")))
        )
        raw_open_env = self.base_turn.get("open_thinking_envelope")
        if parsed_effort == 0.0:
            self.max_orient_tokens = 0
            self.open_thinking_envelope = False
        elif raw_open_env is False:
            self.max_orient_tokens = 0
            self.open_thinking_envelope = False
        else:
            self.max_orient_tokens = max(
                0, int(self.base_turn.get("max_orient_thinking_tokens", DEFAULT_EXO_MAX_TURN_TOKENS))
            )
            self.open_thinking_envelope = (
                bool(raw_open_env)
                if raw_open_env is not None
                else (self.max_orient_tokens > 0 or any(b.plan_gear_shift is not None for b in self.branches))
            )

        self.capture_sites = [_parse_site_coord_item(x) for x in (self.base_turn.get("capture_sites") or [])]
        self.site_target_map: dict[int, str] = {
            _pkg.coord_to_visit_step(coord, self.topo): coord.to_canonical_wire_key() for coord in self.capture_sites
        }
        self.capture_residual = bool(self.base_turn.get("capture_residual", False))
        self.clause_spans = _pkg.parse_clause_token_spans(self.base_turn.get("clause_token_spans"))

        raw_anchor_kinds = (
            self.base_turn.get("capture_anchor_kinds") or self.base_turn.get("anchor_kinds") or []
        )
        self.parsed_anchor_kinds = [_pkg.normalize_anchor_kind(k) for k in raw_anchor_kinds]
        self.emit_states_blob = bool(self.base_turn.get("emit_states_blob", False))
        raw_states_out = self.base_turn.get("states_safetensors_out")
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
                self.parsed_anchor_kinds = [
                    _pkg.AnchorKind.TURN_OPEN_THINK.value
                    if self.open_thinking_envelope
                    else _pkg.AnchorKind.COT_END_HANDOFF.value
                ]
        raw_explicit_anchor_steps = self.base_turn.get("anchor_site_steps")
        self.anchor_site_steps: list[int] | None = (
            [int(s) for s in raw_explicit_anchor_steps]
            if (self.need_anchors and raw_explicit_anchor_steps)
            else (
                _pkg.resolve_anchor_site_steps(self.states_out_path, self.capture_sites, self.total_steps, self.topo)
                if self.need_anchors
                else None
            )
        )
        self.anchor_step_pos: dict[int, int] | None = (
            {int(s): i for i, s in enumerate(self.anchor_site_steps)} if self.anchor_site_steps else None
        )
        self.want_mid_anchor = self.need_anchors and _pkg.AnchorKind.COT_MID_REALIZATION.value in self.parsed_anchor_kinds
        self.want_hinge_anchor = self.need_anchors and _pkg.AnchorKind.CODE_FENCE_HINGE.value in self.parsed_anchor_kinds
        self.want_digest_anchor = (
            self.need_anchors
            and _pkg.AnchorKind.POST_PROBE_DIGEST.value in self.parsed_anchor_kinds
            and has_prior_tool_msg
        )
        self.anchor_named_spans = (
            _pkg._discover_semantic_spans_from_tokens(
                self.slot.session_token_ids[:self.shared_prefix_seq_len], self.clause_spans
            )
            if self.need_anchors
            else []
        )

        max_plan_hdr_len = 0
        max_plan_budget = 0
        max_hud_len = 0
        max_payload_budget = 0
        for b in self.branches:
            if b.plan_gear_shift is not None:
                max_plan_budget = max(max_plan_budget, b.plan_gear_shift.max_plan_tokens)
                max_plan_hdr_len = max(
                    max_plan_hdr_len,
                    len(self.eng.plain_codec.encode_plain(b.plan_gear_shift.section_header_markdown)),
                )
            if b.prefill_hud_text is not None:
                max_hud_len = max(max_hud_len, len(self.eng.plain_codec.encode_plain(b.prefill_hud_text)))
            max_payload_budget = max(max_payload_budget, b.max_payload_tokens)

        self.max_delta_tokens = max(
            32,
            2
            + self.max_orient_tokens
            + 2
            + max_plan_hdr_len
            + max_plan_budget
            + 2
            + 1
            + max_hud_len
            + max_payload_budget
            + 4,
        )

        raw_seed_base = self.inner.get("seed_base")
        if raw_seed_base is None:
            raw_seed_base = sampling.get("seed", self.base_turn.get("seed"))
        self.effective_seed_base = int(raw_seed_base) if raw_seed_base is not None else (int(_pkg.torch.seed()) & 0x7FFF_FFFF)

        self.generators: list[torch.Generator] = []
        self.lookahead_generators: list[torch.Generator] = []
        self.lane_seeds: list[int] = []
        for k in range(self.k_siblings):
            lane_seed_k = (self.effective_seed_base + k) % (1 << 64)
            self.lane_seeds.append(lane_seed_k)
            self.generators.append(_pkg._make_seeded_generator(lane_seed_k, self.dev))
            self.lookahead_generators.append(
                _pkg._make_seeded_generator((lane_seed_k + 503) % (1 << 64), self.dev)
            )

        self.prior_v41_hist = list(self.slot.visit41_turn_history)
        self.slot_pin_q = getattr(self.slot, "visit41_pin_basis_cpu", None)
        self.slot_prompt_rows = getattr(self.slot, "visit41_prompt_rows_cpu", None)
        self.has_custom_whitener = False
        self.mu_dev = _pkg.torch.zeros((self.d_model,), dtype=_pkg.torch.float64, device=self.dev)
        self.sigma_inv_sqrt_dev: torch.Tensor | None = None
        self.sigma_inv_is_identity = True
        self.explicit_outlier_coords: tuple[int, ...] | None = None
        self.eff_max_rut_lag = _pkg.DEFAULT_MAX_RUT_LAG
        self.q_prior = _pkg.torch.empty((self.d_model, 0), dtype=_pkg.torch.float64, device=self.dev)

        if self.whitener_spec is not None:
            tmpl = _pkg.GpuVisit41DeflationStepper.from_wire_spec(
                self.whitener_spec,
                d_model=self.d_model,
                device=self.dev,
                max_tokens=self.stem_tokens,
                stem_tokens=self.stem_tokens,
                prior_turn_history=self.prior_v41_hist,
                blob_store=getattr(self.eng, "blob_store", None),
            )
            assert tmpl is not None
            self.mu_dev = tmpl.mu_bg
            self.sigma_inv_sqrt_dev = tmpl.sigma_inv_sqrt
            self.sigma_inv_is_identity = tmpl.sigma_inv_is_identity
            self.explicit_outlier_coords = tmpl._explicit_outlier_coords
            self.eff_max_rut_lag = tmpl.max_rut_lag
            self.q_prior = tmpl.q_eff
            self.has_custom_whitener = bool(
                self.whitener_spec.get("safetensors_path")
                or self.whitener_spec.get("safetensors_blob_sha256")
            )


class _SiblingsRadixStep:
    def _step_radix_1tok(
        self,
        active_sibs: list[int],
        token_ids: list[int],
        resolved_banks: list[str],
        *,
        active_steppers: list[GpuVisit41DeflationStepper | None] | None = None,
        passive_steppers: list[GpuVisit41DeflationStepper | None] | None = None,
        want_site_capture: bool = False,
        anchor_mask: list[bool] | None = None,
    ) -> tuple[
        list[dict[str, dict[str, list[float]]]],
        list[_CapturedAnchorPayload | None],
    ]:
        b_act = len(active_sibs)
        if b_act == 0:
            return [], []
        eff_model = self.eff_sb.effective_model(self.eng.model, bank=resolved_banks[0])
        if b_act > 1:
            groups: dict[int, list[int]] = {}
            for local_i, b_key in enumerate(resolved_banks):
                groups.setdefault(id(self.eff_sb.effective_model(self.eng.model, bank=b_key)), []).append(local_i)
            if len(groups) > 1:
                caps_out: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(b_act)]
                ancs_out: list[_CapturedAnchorPayload | None] = [None] * b_act
                for idxs in groups.values():
                    sub_caps, sub_ancs = self._step_radix_1tok(
                        [active_sibs[i] for i in idxs],
                        [token_ids[i] for i in idxs],
                        [resolved_banks[i] for i in idxs],
                        active_steppers=[active_steppers[i] for i in idxs] if active_steppers is not None else None,
                        passive_steppers=[passive_steppers[i] for i in idxs] if passive_steppers is not None else None,
                        want_site_capture=want_site_capture,
                        anchor_mask=[anchor_mask[i] for i in idxs] if anchor_mask is not None else None,
                    )
                    for out_i, sc, sa in zip(idxs, sub_caps, sub_ancs, strict=True):
                        caps_out[out_i] = sc
                        ancs_out[out_i] = sa
                return caps_out, ancs_out
        cancel_fn = getattr(self.eng, "_check_slot_cancelled", None)
        if cancel_fn is not None:
            cancel_fn(self.slot_id)
        if b_act > self.batcher.max_observed_batch_size:
            self.batcher.max_observed_batch_size = b_act
        self.batcher.total_batched_steps += 1
        pre_step_tok_idx = [
            self.shared_prefix_seq_len + self.radix_cache.sibling_delta_len(sib_k)
            for sib_k in active_sibs
        ]

        if b_act == 1:
            self.radix_cache.set_single_sibling_mode(active_sibs[0])
            inp_batch = _pkg.torch.full((1, 1), int(token_ids[0]), dtype=_pkg.torch.long, device=self.dev)
        else:
            self.radix_cache.set_batched_siblings_mode(active_sibs)
            inp_batch = _pkg.torch.cat(
                [_pkg.torch.full((1, 1), int(tid), dtype=_pkg.torch.long, device=self.dev) for tid in token_ids],
                dim=0,
            )

        step_site_caps: list[dict[str, dict[str, list[float]]]] = [{} for _ in range(b_act)]
        anc_z_list: list[torch.Tensor | None] = [None] * b_act
        anc_h_list: list[torch.Tensor | None] = [None] * b_act
        anc_ri_list: list[torch.Tensor | None] = [None] * b_act
        anc_rw_list: list[torch.Tensor | None] = [None] * b_act
        anc_ga_list: list[torch.Tensor | None] = [None] * b_act
        any_want_anchor = False
        if self.anchor_step_pos is not None and anchor_mask is not None:
            n_anc = len(self.anchor_step_pos)
            for local_i, want_a in enumerate(anchor_mask):
                if want_a:
                    any_want_anchor = True
                    anc_z_list[local_i] = _pkg.torch.empty((n_anc, self.d_model), dtype=_pkg.torch.bfloat16, device=self.dev)
                    anc_h_list[local_i] = _pkg.torch.empty((n_anc, self.d_model), dtype=_pkg.torch.bfloat16, device=self.dev)
                    anc_ri_list[local_i] = _pkg.torch.full((n_anc, 8), 255, dtype=_pkg.torch.int32, device=self.dev)
                    anc_rw_list[local_i] = _pkg.torch.zeros((n_anc, 8), dtype=_pkg.torch.float32, device=self.dev)
                    if self.anchor_named_spans and self.global_visits_tuple:
                        anc_ga_list[local_i] = _pkg.torch.zeros(
                            (len(self.global_visits_tuple), self.n_global_heads, len(self.anchor_named_spans)),
                            dtype=_pkg.torch.float32,
                            device=self.dev,
                        )

        def _sidecar_hook(
            v_step: int,
            layer_idx: int,
            post_mlp: torch.Tensor,
            z_pre: torch.Tensor,
        ) -> torch.Tensor:
            return self.batcher._apply_batched_sidecar_at_visit(
                v_step,
                layer_idx,
                post_mlp,
                z_pre,
                resolved_banks,
                slot_sidecar_banks=[self.eff_sb] * b_act,
            )

        def _exec_radix_visit(ctx: VisitCallContext) -> LayerVisitResult:
            want_r = any_want_anchor and self.anchor_step_pos is not None and ctx.visit_idx in self.anchor_step_pos
            v_res = _pkg.execute_visit_subblocks(
                ctx,
                attn_and_post_conv_fn=self.radix_cache._forward_attn_and_post_conv,
                post_mlp_conv_fn=self.radix_cache._forward_post_mlp_conv,
                post_mlp_hook=_sidecar_hook,
                capture_router=want_r,
            )
            v_step = ctx.visit_idx
            h_out = v_res.hidden_states
            z_pre = v_res.mlp_in
            assert z_pre is not None

            if v_step == _pkg.VISIT_41_COMMITMENT_IDX:
                if active_steppers is not None:
                    h_cloned: torch.Tensor | None = None
                    for local_i, stp in enumerate(active_steppers):
                        if stp is None:
                            continue
                        upd = stp.step_visit(v_step, h_out[local_i : local_i + 1], active_thinking=True)
                        if upd is not h_out[local_i : local_i + 1]:
                            if h_cloned is None:
                                h_cloned = h_out.clone()
                            h_cloned[local_i : local_i + 1] = upd
                    if h_cloned is not None:
                        h_out = h_cloned
                        v_res.hidden_states = h_out
                if passive_steppers is not None:
                    for local_i, stp in enumerate(passive_steppers):
                        if stp is not None and (
                            active_steppers is None or active_steppers[local_i] is None
                        ):
                            stp.observe_passive_turn_vector(h_out[local_i : local_i + 1])

            if want_site_capture and v_step in self.site_target_map:
                w_key = self.site_target_map[v_step]
                for local_i in range(b_act):
                    rec: dict[str, list[float]] = {"pre_mlp": self._vec_1d(z_pre[local_i, 0])}
                    if self.capture_residual:
                        rec["residual"] = self._vec_1d(h_out[local_i, 0])
                    step_site_caps[local_i][w_key] = rec

            if self.anchor_step_pos is not None and v_step in self.anchor_step_pos:
                anc_pos = self.anchor_step_pos[v_step]
                for local_i in range(b_act):
                    z_b = anc_z_list[local_i]
                    h_b = anc_h_list[local_i]
                    if z_b is not None and h_b is not None:
                        z_b[anc_pos].copy_(z_pre[local_i, 0].detach().to(dtype=_pkg.torch.bfloat16))
                        h_b[anc_pos].copy_(h_out[local_i, 0].detach().to(dtype=_pkg.torch.bfloat16))
                        ri_buf = anc_ri_list[local_i]
                        rw_buf = anc_rw_list[local_i]
                        if (
                            ri_buf is not None
                            and rw_buf is not None
                            and v_res.router_indices is not None
                            and v_res.router_weights is not None
                        ):
                            ri_row = v_res.router_indices.view(b_act, -1)[local_i]
                            rw_row = v_res.router_weights.view(b_act, -1)[local_i]
                            k_cp = min(8, int(ri_row.shape[0]))
                            ri_buf[anc_pos, :k_cp].copy_(ri_row[:k_cp].to(dtype=_pkg.torch.int32))
                            rw_buf[anc_pos, :k_cp].copy_(rw_row[:k_cp].to(dtype=_pkg.torch.float32))

            g_pos = self.global_visit_pos.get(v_step)
            if (
                any_want_anchor
                and g_pos is not None
                and self.anchor_named_spans
                and v_res.q_in is not None
            ):
                gslot_a = self.radix_cache.global_slots[ctx.cache_layer_idx]
                for local_i, sib_k in enumerate(active_sibs):
                    ga_buf = anc_ga_list[local_i]
                    if ga_buf is None:
                        continue
                    d_len = self.radix_cache.sibling_delta_len(sib_k)
                    dk_sib = gslot_a.delta_k[sib_k : sib_k + 1, :, :d_len, :]
                    full_k_sib = (
                        _pkg.torch.cat([gslot_a.prefix_k, dk_sib], dim=2)
                        if int(gslot_a.prefix_k.shape[2]) > 0
                        else dk_sib
                    )
                    _pkg._compute_per_head_global_span_mass_1tok(
                        ctx.decoder_layer.self_attn,
                        v_res.q_in[local_i : local_i + 1],
                        ctx.position_ids[local_i : local_i + 1],
                        full_k_sib,
                        self.anchor_named_spans,
                        ga_buf[g_pos],
                    )

            if (
                v_step == self.total_steps - 1
                and self.clause_spans
                and self.clause_mass_per_sib is not None
                and v_res.q_in is not None
            ):
                gslot = self.radix_cache.global_slots[ctx.cache_layer_idx]
                for local_i, sib_k in enumerate(active_sibs):
                    d_len = self.radix_cache.sibling_delta_len(sib_k)
                    dk_sib = gslot.delta_k[sib_k : sib_k + 1, :, :d_len, :]
                    full_k_sib = (
                        _pkg.torch.cat([gslot.prefix_k, dk_sib], dim=2)
                        if int(gslot.prefix_k.shape[2]) > 0
                        else dk_sib
                    )
                    _pkg.compute_l23_post_sink_clause_mass_step(
                        ctx.decoder_layer.self_attn,
                        v_res.q_in[local_i : local_i + 1],
                        ctx.position_ids[local_i : local_i + 1],
                        full_k_sib,
                        self.clause_spans,
                        self.clause_mass_per_sib[sib_k],
                    )

            return v_res

        out_pass = _pkg.run_48_visit_pass(
            eff_model,
            inp_batch,
            cache=self.radix_cache,
            use_cache=True,
            logits_to_keep=1,
            return_logits=True,
            layer_executor=_exec_radix_visit,
            build_hf_masks=False,
            embed_overlay_fn=self.eff_sb.embed_overlay_fn,
            unembed_overlay_fn=self.eff_sb.unembed_overlay_fn,
            topology=self.topo,
        )
        assert out_pass.logits is not None
        for local_i, sib_k in enumerate(active_sibs):
            self.cur_logits[sib_k] = out_pass.logits[local_i, 0, :].detach().float()

        anc_pairs: list[_CapturedAnchorPayload | None] = []
        for local_i in range(b_act):
            z_b = anc_z_list[local_i]
            h_b = anc_h_list[local_i]
            if z_b is not None and h_b is not None:
                anc_pairs.append(
                    _pkg._CapturedAnchorPayload(
                        mlp_in_bf16=z_b,
                        resid_post_bf16=h_b,
                        router_ids_i32=anc_ri_list[local_i],
                        router_weights_f32=anc_rw_list[local_i],
                        global_attn_f32=anc_ga_list[local_i],
                        global_visits=self.global_visits_tuple if anc_ga_list[local_i] is not None else (),
                        named_spans=tuple(self.anchor_named_spans),
                        tok_idx=int(pre_step_tok_idx[local_i]),
                        emitted_token_id=int(token_ids[local_i]),
                    )
                )
            else:
                anc_pairs.append(None)
        return step_site_caps, anc_pairs

    def open_radix(self):
        if self.slot.cache is None:
            self.slot.cache = _pkg.create_inkling_loop_cache(self.eng.text_config, device=self.eng.device)
        else:
            _pkg.upgrade_inkling_cache_inplace(self.slot.cache, self.eng.text_config, device=self.eng.device)
        _pkg.enforce_no_record_past(self.slot.cache)
        pre_snap_id = self.base_turn.get("save_pre_turn_snapshot")
        if pre_snap_id is not None and str(pre_snap_id).strip():
            self.slot.snapshots.save_snapshot(str(pre_snap_id), self.slot)
        self.radix_cache = _pkg.SharedPrefixRadixBranchCache.from_prefilled_cache(
            self.slot.cache,
            self.eng.text_config,
            k_siblings=self.k_siblings,
            max_delta_tokens=self.max_delta_tokens,
            device=self.dev,
            kv_dtype=self.dtype,
            topology=self.topo,
            max_crop_history=4,
        )

        self.cur_logits: list[torch.Tensor] = [
            _pkg.torch.zeros((self.eng.unpadded_vocab_size,), dtype=_pkg.torch.float32, device=self.dev)
            for _ in range(self.k_siblings)
        ]
        self.captured_sites_per_sib: list[dict[str, dict[str, list[float]]]] = [
            {} for _ in range(self.k_siblings)
        ]
        self.clause_mass_per_sib: list[torch.Tensor] | None = (
            [_pkg.torch.zeros((len(self.clause_spans),), dtype=_pkg.torch.float64, device=self.dev) for _ in range(self.k_siblings)]
            if self.clause_spans
            else None
        )
        self.captured_anchors_per_sib: list[dict[str, _CapturedAnchorPayload]] = [
            {} for _ in range(self.k_siblings)
        ]
        self.orient_mid_snaps_per_sib: list[list[_CapturedAnchorPayload]] = [
            [] for _ in range(self.k_siblings)
        ]
        self.handoff_logits_per_sib: list[torch.Tensor | None] = [None for _ in range(self.k_siblings)]
        self.global_visits_tuple = tuple(
            v_i
            for v_i in range(self.total_steps)
            if not getattr(
                self.eng.text_model.layers[_pkg.visit_step_to_coord(v_i, self.topo).layer].self_attn,
                "is_sliding",
                False,
            )
        )
        self.global_visit_pos = {v_i: idx for idx, v_i in enumerate(self.global_visits_tuple)}
        self.n_global_heads = int(getattr(self.eng.text_config, "num_attention_heads", 4))
