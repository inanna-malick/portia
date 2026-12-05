use super::*;
use portia_compiler::cartridge_compile::gpu_fit::PayloadCorrectionDuty;
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::bus::EpistemicBus;
use portia_compiler::ir::gqa::{GqaWindow, NonEmptyHeads, PointerActuation};
use portia_compiler::ir::organ::{DeltaNetActuation, DeltaNetWindow};
use portia_core::PrefillSegmentKind;
use portia_arch::qwen_config::{GroupedQueryHeads, GroupedQueryHeadError};
use std::num::NonZeroU64;

mod stance;
mod fit;
mod measure;
pub use measure::{ClipboardPulse,SqlMeasurementDuty,SqlMeasurementLeaf,SqlRailReceiver};
pub(super) use fit::sql_fit_program;
pub use stance::SqlStanceRecipe;

fn fold_parallel(parts: Vec<Circuit>) -> Result<Circuit, V2CompilerError> {
    parts.into_iter().reduce(|left, right| left & right).ok_or_else(|| V2CompilerError::InvalidConfig {
            context: "scale_recipe::fold_parallel",
            reason: "cannot fold an empty parallel circuit group".to_string(),
    })
}

/// Head and residual dimensions read from the same physical checkpoint as the tokenizer.
#[derive(Clone, Copy, Debug)]
pub struct SqlRecipeHardware {
    pub d_model: usize,
    pub gqa: Result<GroupedQueryHeads, GroupedQueryHeadError>,
    pub head_dim: usize,
}

impl From<&portia_arch::qwen_config::QwenCheckpointConfig> for SqlRecipeHardware {
    fn from(config: &portia_arch::qwen_config::QwenCheckpointConfig) -> Self {
        Self { d_model: config.d_model, gqa: config.grouped_query_heads(), head_dim: config.head_dim }
    }
}
/// Elaborate and statically verify (`circuit.capture_plan()`) the composed
/// `SharedEpistemicCore + ScaleTierOverlay` [`Circuit`] and its [`LoweredSqlCircuitPlan`].
pub fn elaborate_sql_scale_circuit_plan(
    tokenizer: &tokenizers::Tokenizer,
    topology: &portia_compiler::ir::PlanTopologyWitness,
    hardware: SqlRecipeHardware,
    aux_layer: Option<usize>,
    target_layer: usize,
    custom_overlay: Option<ScaleTierOverlay>,
    wire_style: portia_core::QwenTurnWireStyle,
) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
    let invalid = |reason: String| V2CompilerError::InvalidConfig {
        context: "elaborate_sql_scale_circuit_plan",
        reason,
    };
    let d_model=hardware.d_model;
    let kinds = &topology.layer_attention_kinds;
    if d_model == 0
        || target_layer >= kinds.len()
        || aux_layer.is_some_and(|aux| aux >= target_layer)
    {
        return Err(invalid(format!("invalid SQL plan geometry: width {d_model}, aux {aux_layer:?}, target {target_layer}, {} layers", kinds.len())));
    }
    use portia_core::LayerAttentionKind::{FullGqa, GatedDeltaNet};
    // A caller-supplied auxiliary layer represents an observed checkpoint site. Without
    // one, derive the earlier of the final two usable relay blocks from the actual
    // schedule; the signed R/T experiment chooses the stance sensor and actuator.
    let eff_aux = aux_layer.or_else(|| (0..target_layer.saturating_sub(2))
        .rev().filter(|&layer| kinds[layer]==FullGqa).find(|&layer|kinds[layer+1..=target_layer].contains(&FullGqa)));
    let portia_core::QwenTurnWireStyle::PostThinkDirect = wire_style;
    let stance = SqlStanceRecipe::from_checkpoint(topology, target_layer, eff_aux, tokenizer)?;
    let next =
        |kind| eff_aux.and_then(|aux| (aux + 1..=target_layer).find(|&layer| kinds[layer] == kind));
    let relay_layers = SqlRelayLayers {
        next_gqa: next(FullGqa),
        next_deltanet: next(GatedDeltaNet),
    };
    let gated_gqa = relay_layers.next_gqa.is_some()
        && topology.query_layout == portia_core::QueryLayout::InterleavedOutputGate
        && topology.passthrough_rotary_dim > 0;
    let tokens = SqlRecipeTokens::resolve(tokenizer).map_err(|err| invalid(format!("{err:#}")))?;
    let scale_tier = ModelScaleTier::resolve(
        Some(topology.compatibility.canonical_model_family()),
        d_model,
    );
    let overlay = custom_overlay.unwrap_or_else(|| ScaleTierOverlay::for_tier(scale_tier, &tokens));
    let width_scale = ((d_model.max(1024) as f64) / 1024.0).sqrt();

    let ribbon_bridge = shared_ribbon_bridge_plan();
    let heads = if gated_gqa {
        Some(hardware.gqa.map_err(|error| invalid(error.to_string()))?)
    } else {
        None
    };
    let gqa_habit_unblend=heads.map(|q|{let mut plan=shared_gqa_habit_unblend_plan(scale_tier);plan.max_habit_heads=plan.max_habit_heads.min(q.query_count());plan});
    let deltanet_observation = relay_layers
        .next_deltanet
        .map(|_| shared_deltanet_observation_plan());
    let relational_epistemic_bridge = heads.map(|heads| {
        shared_relational_epistemic_bridge_plan(heads, hardware.head_dim, d_model)
    });
    let mut orient_router = shared_orient_router_plan();
    orient_router.margin_assists = overlay.margin_assists;
    if let Some(s)=&stance {
        if s.clipboard.is_some() {
            orient_router.margin_assists.entry(EpistemicRuleTag::R8aWriteTargetRow).or_insert(s.motor);
        }
    }
    for (m_key, beta_override) in &overlay.mode_beta_overrides {
        orient_router
            .mode_prior_betas
            .insert(*m_key, *beta_override);
    }
    let mut shared_induction_ledges =
        shared_abstain_induction_ledges_for_tier(scale_tier, &tokens);
    let mut payload_diodes = shared_payload_span_diode_plan(&tokens);
    payload_diodes.omit_probe_closer = true;
    let (plan_ledges, payload_ledges): (Vec<_>, Vec<_>) = overlay
        .step_zero_induction_ledges
        .into_iter()
        .partition(|ledge| matches!(ledge.bank, NonBaseCartridgeBank::ModePlan(_)));
    shared_induction_ledges.extend(payload_ledges);
    let turn_framing = TurnFramingRecipe::PostThinkDirect(PlanSpanRecipe {
        step_zero_obligation_diodes: overlay.step_zero_obligation_diodes,
        step_zero_induction_ledges: plan_ledges,
        sentence_period_diode: shared_sentence_period_diode_plan(&tokens),
        readonly_plan_step0_diode: overlay.enable_readonly_plan_step0_diode.then(|| {
            ResultArrayOpenDiodeSpec {
                fork_token_offset: 0,
                min_span_tokens: 3,
                promote_token_id: tokens.readonly_return.promote,
                suppress_token_ids: tokens.readonly_return.suppress.clone(),
                suppress_weight: 0.88,
                base_amp: 2.35,
            }
        }),
    });

    let (circuit, causal_stage_count) = build_sql_scale_circuit(
        scale_tier,
        &turn_framing,
        d_model,
        eff_aux,
        target_layer,
        &orient_router.margin_assists,
        stance.as_ref(),
        relay_layers,
        &ribbon_bridge,
        gqa_habit_unblend.as_ref(),
        deltanet_observation.as_ref(),
        relational_epistemic_bridge.as_ref(),
        &shared_induction_ledges,
        &payload_diodes,
    )?;

    let recipe = SqlRecipe {
        turn_framing,
        scale_tier,
        harvest_targets: scale_tier.harvest_targets(),
        d_model,
        width_scale,
        aux_layer: eff_aux,
        relay_layers: Some(relay_layers),
        target_layer,
        causal_stage_count,
        circuit,
        stance,
        ribbon_bridge,
        gqa_habit_unblend,
        deltanet_observation,
        relational_epistemic_bridge,
        orient_router,
        shared_induction_ledges,
        payload_diodes,
    };
    let plan = LoweredSqlCircuitPlan::new(recipe, topology.clone())?;
    starter_tokens::check_starter_texts(&plan, tokenizer)
        .map_err(|err| invalid(format!("{err:#}")))?;
    Ok(plan)
}

pub fn shared_deltanet_observation_plan() -> DeltaNetObservationPlan {
    DeltaNetObservationPlan {
        enabled: true,
        flush_heads: vec![0, 1, 2, 3],
        lock_heads: vec![4, 5, 6, 7],
        rank_by_idle_alpha: true,
    }
}

fn shared_relational_epistemic_bridge_plan(
    heads: GroupedQueryHeads,
    head_dim: usize,
    d_model: usize,
) -> RelationalEpistemicBridgePlan {
    // Each signed key/read direction consumes one two-slot native pair.
    let rank_r = 1;
    let query_heads = heads.query_count();
    let kv_heads = query_heads / heads.queries_per_kv();
    let protected_rows = query_heads.saturating_add(kv_heads).saturating_mul(head_dim);
    RelationalEpistemicBridgePlan {
        enabled: true,
        rank_r,
        copy_head_count: query_heads,
        native_copy_head: (query_heads > 1 && protected_rows.saturating_add(2 * rank_r) > d_model)
            .then_some(0),
        full_select_span_from_pos0: true,
        suppress_think_verification_weight: 0.5,
    }
}

fn shared_abstain_induction_ledges_for_tier(
    scale_tier: ModelScaleTier,
    tokens: &SqlRecipeTokens,
) -> Vec<StepZeroInductionLedgeSpec> {
    let base_amp = match scale_tier {
        ModelScaleTier::Sub1B => 2.85,
        ModelScaleTier::Mid2B => 1.65,
        ModelScaleTier::Mid4B => 0.85,
        ModelScaleTier::Large9BPlus => 0.65,
    };
    let preceding_bank = CartridgeBank::ModePlan(Mode::Abstain);
    vec![StepZeroInductionLedgeSpec {
        name: "payload_abstain_refusal_step0".to_string(),
        bank: NonBaseCartridgeBank::ModePayload(Mode::Abstain),
        preceding_bank,
        promote_token_id: tokens.payload_abstain.promote,
        suppress_token_ids: tokens.payload_abstain.suppress.clone(),
        suppress_weight: 0.88,
        base_amp,
    }]
}

pub fn shared_payload_span_diode_plan(tokens: &SqlRecipeTokens) -> PayloadSpanDiodePlan {
    PayloadSpanDiodePlan {
        rollout_corrections: true,
        include_closers: true,
        omit_probe_closer: false,
        close_token_id: tokens.newlines[0],
        write_openers: tokens.write_openers.to_vec(),
        base_payload_beta: 1.45,
        result_array_open_diode: Some(ResultArrayOpenDiodeSpec {
            fork_token_offset: tokens.result_fork_offset,
            min_span_tokens: 6,
            promote_token_id: tokens.result_rows.promote,
            suppress_token_ids: tokens.result_rows.suppress.clone(),
            suppress_weight: 0.88,
            base_amp: 2.25,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_sql_scale_circuit(
    scale_tier: ModelScaleTier,
    turn_framing: &TurnFramingRecipe,
    d_model: usize,
    eff_aux: Option<usize>,
    target_layer: usize,
    margin_assists: &BTreeMap<EpistemicRuleTag,MarginAssistPlan>,
    stance: Option<&SqlStanceRecipe>,
    relay_layers: SqlRelayLayers,
    ribbon_bridge: &DarkRibbonBridgePlan,
    gqa_habit_unblend: Option<&GqaHabitGateUnblendPlan>,
    deltanet_observation: Option<&DeltaNetObservationPlan>,
    relational_epistemic_bridge: Option<&RelationalEpistemicBridgePlan>,
    shared_induction_ledges: &[StepZeroInductionLedgeSpec],
    payload_diodes: &PayloadSpanDiodePlan,
) -> Result<(Circuit, usize), V2CompilerError> {
    if d_model == 0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "build_sql_scale_circuit",
            reason: "d_model must be > 0".to_string(),
        });
    }
    if relational_epistemic_bridge.is_some_and(|bridge| {
        bridge.native_copy_head.is_some_and(|head| head >= bridge.copy_head_count)
    }) {
        return Err(V2CompilerError::WireIntegrity(
            "native SQL copy head falls outside the declared head set".into(),
        ));
    }
    let theta_orient = ChordalAngleRad::try_new(SQL_ORIENT_MICROTURN_RAD)?;
    let theta_ribbon = theta_orient;
    let theta_diode = theta_orient;
    if let Some(s)=stance{s.validate(target_layer)?;}

    let next_local_id = std::cell::Cell::new(1_u64);
    let mint_det_locus = || -> Locus {
        let cur = next_local_id.get();
        let id = NonZeroU64::new(cur).expect("non-zero local locus id");
        next_local_id.set(cur + 1);
        Locus::deterministic_wire(id)
    };
    let mk_leaf = |org: Organ, name: String| -> Circuit {
        let loc = mint_det_locus();
        Circuit::Wire(Box::new(
            WireLeaf::new(TriggerHandle::Locus(loc), org).with_name(name),
        ))
    };

    // Optional shared `EpistemicBus` (`aux_layer -> penultimate_gqa`) bridging `Prefill:ToolObs`
    // schema `Provenance` and `OrientTrunk` `<think>` `Verification` into `ModePayload:Read`:
    let sql_epistemic_bus = if let (Some(src_idx), Some(bridge)) =
        (eff_aux, relational_epistemic_bridge.filter(|b| b.enabled))
    {
        let src_l = LayerIndex::new(src_idx);
        let penult_gqa = relay_layers.gqa()?;
        let gqa_win = GqaWindow::new(src_l, penult_gqa)?;
        let copy_heads = NonEmptyHeads::try_new(0..bridge.copy_head_count.max(1))?;
        Some((
            EpistemicBus::deterministic_bus(
                NonZeroU64::new(1).expect("non-zero bus id"),
                gqa_win,
                copy_heads,
            ),
            bridge.suppress_think_verification_weight,
        ))
    } else {
        None
    };

    // 1. Build `OrientTrunk` (`aux_layer >> target_layer` when coaxial dark ribbon is active):
    let dst_l = LayerIndex::new(target_layer);
    let mut orient_l22_leaves = Vec::new();
    for (i, rule) in EpistemicRuleTag::ALL.iter().enumerate() {
        if let Some(&assist) = margin_assists.get(rule) {
            let band=assist.band;
            if band.topology.loop_layers!=0 || band.steps().end()>&target_layer || eff_aux.is_some_and(|l| *band.steps().start()<=l) {
                return Err(V2CompilerError::InvalidConfig{context:"SQL margin assist",reason:format!("{rule}: physical band must follow the auxiliary reader and end by the mode pivot")});
            }
            let group=NonZeroU64::new(i as u64+1).expect("one-based rule");
            use portia_compiler::cartridge_compile::input_specs::margin_assist::{microturn_chain, MicroturnActuation};
            let actuation = stance.and_then(|s| s.motor_rails.as_ref())
                .map_or(MicroturnActuation::Proportional, MicroturnActuation::Registered);
            let handoff = microturn_chain(assist,portia_arch::ir_id::ConsecutiveGroupId::sql_recipe(group),
                mint_det_locus(),rule.as_str(),actuation)?;
            orient_l22_leaves.push(handoff);
        } else {
            let org=Organ::ResidualRotation{layer:dst_l,target_dir:Vec::new(),angle:theta_orient};
            orient_l22_leaves.push(mk_leaf(org,rule.to_string()));
        }
    }
    let orient_l22 = fold_parallel(orient_l22_leaves)?.scoped("shared_orient_router");

    let mut toolobs_leaves: Vec<Circuit> = Vec::new();
    let decision_reader=stance.filter(|_|margin_assists.contains_key(&EpistemicRuleTag::R8aWriteTargetRow)).map(SqlStanceRecipe::decision_reader);
    let orient_span = stance.map_or_else(HostSpan::orient_trunk, SqlStanceRecipe::decision_span);
    let orient_branch = if let Some(src_idx) = eff_aux {
        let src_l = LayerIndex::new(src_idx);
        let mut ribbon_leaves: Vec<Circuit> = ribbon_bridge
            .wires
            .iter()
            .map(|wire| {
                let org = Organ::ResidualRotation {
                    layer: src_l,
                    target_dir: Vec::new(),
                    angle: theta_ribbon,
                };
                mk_leaf(org, format!("ribbon_{}", wire.rule))
            })
            .collect();
        if let Some(unblend) = gqa_habit_unblend.filter(|u| u.enabled) {
            let actuation = if unblend.auto_rank_copy_heads {
                PointerActuation::AutoCloakCopyHeads {
                    max_heads: unblend.max_habit_heads.max(1),
                }
            } else {
                PointerActuation::FocusHeadGates {
                    boost_symbolic_copy_heads: Vec::new(),
                    squelch_broad_semantic_heads: NonEmptyHeads::try_new(
                        0..unblend.max_habit_heads.max(1),
                    )?,
                }
            };
            let eyelid_org = Organ::SubmergedPointer {
                window: GqaWindow::new(src_l, relay_layers.gqa()?)?,
                actuation,
                angle: theta_ribbon,
            };
            ribbon_leaves.push(mk_leaf(eyelid_org, "gqa_habit_eyelid_unblend".to_string()));
        }
        if let Some((ref bus, _)) = sql_epistemic_bus {
            ribbon_leaves.push(
                bus.stamp(EpistemicAxis::Verification, mint_det_locus(), theta_ribbon)
                    .named("stamp_think_verification"),
            );
            toolobs_leaves.push(
                bus.stamp(EpistemicAxis::Provenance, mint_det_locus(), theta_ribbon)
                    .named("stamp_toolobs_schema_provenance"),
            );
        }
        if let Some(dn) = deltanet_observation.filter(|d| d.enabled) {
            let actuation = if dn.rank_by_idle_alpha {
                DeltaNetActuation::AutoIdleDecayScrub {
                    max_flush_heads: dn.flush_heads.len().max(1),
                    max_lock_heads: dn.lock_heads.len(),
                }
            } else {
                DeltaNetActuation::DecayScrub {
                    flush_heads: dn.flush_heads.clone(),
                    lock_heads: dn.lock_heads.clone(),
                }
            };
            let dn_org = Organ::DeltaNetControl {
                window: DeltaNetWindow::new(src_l, relay_layers.deltanet()?)?,
                actuation,
                angle: theta_ribbon,
            };
            toolobs_leaves.push(mk_leaf(dn_org, "toolobs_deltanet_decay_scrub".to_string()));
        }
        let l15_ribbon = fold_parallel(ribbon_leaves)?.scoped("shared_dark_ribbon");
        let readers=match decision_reader {Some(r)=>l15_ribbon & r,None=>l15_ribbon};
        (readers >> orient_l22).mounted_on(orient_span)
    } else {
        match decision_reader {Some(r)=>r >> orient_l22,None=>orient_l22}.mounted_on(orient_span)
    };

    // 2. Build `Prefill:ToolObs` + `ModePlan:*`:
    let mut top_branches = vec![orient_branch];
    if let Some(st)=stance{
        if let Some(thinking)=st.thinking()?{top_branches.push(thinking);}
        if let Some(memory)=st.memory(){top_branches.push(memory);}
    }
    if stance.is_some() {
        if let Some(bridge)=relational_epistemic_bridge.filter(|b|b.enabled) {
            let gqa=relay_layers.gqa()?;
            let source=gqa.get().checked_sub(1).ok_or_else(||V2CompilerError::WireIntegrity("relational S2 requires a preceding MLP".into()))?;
            let bus=EpistemicBus::deterministic_bus(NonZeroU64::new(2).unwrap(),GqaWindow::new(LayerIndex::new(source),gqa)?,NonEmptyHeads::try_new(bridge.native_copy_heads())?);
            // DDL identifiers acquire keys in the tool message. SELECT identifiers
            // read that same syntactic-role channel under the payload bank.
            top_branches.push(bus.stamp(EpistemicAxis::SyntacticRole,mint_det_locus(),theta_ribbon).named("schema_identifier_key")
                .mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::ToolObs)));
            top_branches.push(bus.read(EpistemicAxis::SyntacticRole,mint_det_locus(),theta_ribbon).named("select_identifier_query")
                .mounted_on(HostSpan::mode_payload(Mode::Read)));
        }
    }
    if !toolobs_leaves.is_empty() {
        top_branches.push(
            fold_parallel(toolobs_leaves)?
                .scoped("toolobs_epistemic_and_deltanet")
                .mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::ToolObs)),
        );
    }
    for ledge in shared_induction_ledges {
        if !matches!(ledge.bank, NonBaseCartridgeBank::ModePayload(_))
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "shared SQL ledge",
                reason: format!(
                    "{} has an invalid payload bank {:?}", ledge.name, ledge.bank
                ),
            });
        }
    }
    let mut deferred_plan_branches: Vec<(Mode, Circuit)> = Vec::with_capacity(Mode::ALL.len());
    {
        let plan = turn_framing.plan();
        if plan
            .step_zero_obligation_diodes
            .iter()
            .any(|spec| !matches!(spec.bank, NonBaseCartridgeBank::ModePlan(_)))
            || plan
                .step_zero_induction_ledges
                .iter()
                .any(|spec| !matches!(spec.bank, NonBaseCartridgeBank::ModePlan(_)))
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "SQL Plan span recipe",
                reason: "expected a ModePlan bank for each Plan diode and ledge".into(),
            });
        }
        for mode in Mode::ALL {
            let target_plan_bank = NonBaseCartridgeBank::ModePlan(mode);
            let mut plan_leaves = Vec::new();
            if payload_diodes.rollout_corrections && matches!(mode, Mode::Ask | Mode::Result | Mode::Abstain) {
                plan_leaves.push(mk_leaf(Organ::ResidualRotation { layer: dst_l, target_dir: Vec::new(), angle: theta_diode },
                    PayloadCorrectionDuty::PlanClose(mode).leaf_name().into()));
            }
            for ob_diode in &plan.step_zero_obligation_diodes {
                if ob_diode.bank == target_plan_bank {
                    let org = Organ::ResidualRotation {
                        layer: dst_l,
                        target_dir: Vec::new(),
                        angle: theta_diode,
                    };
                    plan_leaves.push(
                        mk_leaf(org, ob_diode.obligation_id.clone())
                            .scoped("tier_overlay_prosthetic"),
                    );
                }
            }
            for ledge in &plan.step_zero_induction_ledges {
                if ledge.bank == target_plan_bank {
                    let org = Organ::ResidualRotation {
                        layer: dst_l,
                        target_dir: Vec::new(),
                        angle: theta_diode,
                    };
                    plan_leaves.push(
                        mk_leaf(org, ledge.name.clone()).scoped("tier_overlay_induction_ledge"),
                    );
                }
            }
            if mode == Mode::Result {
                if let Some(ref plan_r4) = plan.readonly_plan_step0_diode {
                    let org = Organ::ResidualRotation {
                        layer: dst_l,
                        target_dir: Vec::new(),
                        angle: theta_diode,
                    };
                    plan_leaves.push(
                        mk_leaf(
                            org,
                            format!("plan_result_readonly_step0_{}", plan_r4.promote_token_id),
                        )
                        .scoped("shared_r4_plan_diode"),
                    );
                }
            }
            let close_org = Organ::ResidualRotation {
                layer: dst_l,
                target_dir: Vec::new(),
                angle: theta_diode,
            };
            plan_leaves.push(
                mk_leaf(
                    close_org,
                    format!(
                        "plan_{}_close_0_{}",
                        mode.typed_name().to_ascii_lowercase(),
                        plan.sentence_period_diode.promote_token_id
                    ),
                )
                .scoped("shared_period_diode"),
            );
            deferred_plan_branches.push((mode, fold_parallel(plan_leaves)?));
        }
    }

    // 3. Build `ModePayload:*` (`Shared` span closers, `Result` array commitment, `Abstain` refusal, & `Write` openers):
    for mode in Mode::ALL {
        let target_pay_bank = NonBaseCartridgeBank::ModePayload(mode);
        let mut pay_leaves = Vec::new();
        if payload_diodes.rollout_corrections {
            for duty in PayloadCorrectionDuty::PAYLOAD.into_iter().filter(|duty| duty.mode() == mode) {
                pay_leaves.push(mk_leaf(Organ::ResidualRotation { layer: dst_l, target_dir: Vec::new(), angle: theta_diode },
                    duty.leaf_name().into()));
            }
        }
        if payload_diodes.rollout_corrections && matches!(mode, Mode::Ask | Mode::Abstain | Mode::Result) {
            let passed_twin = mint_det_locus();
            let organ = Organ::DampHeadwind {
                layer: stance.map_or(dst_l, |s| s.brake_layer), passed_twin,
                wrong_minus_right: Vec::new(), max_channels: 8, epsilon_bg: 0.02,
            };
            pay_leaves.push(mk_leaf(organ, format!("payload_{}_repeat_headwind", mode.typed_name().to_ascii_lowercase())));
        }
        for ledge in shared_induction_ledges {
            if ledge.bank == target_pay_bank {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: Vec::new(),
                    angle: theta_diode,
                };
                pay_leaves
                    .push(mk_leaf(org, ledge.name.clone()).scoped("shared_or_tier_payload_ledge"));
            }
        }
        if mode == Mode::Write {
            for opener in &payload_diodes.write_openers {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: Vec::new(),
                    angle: theta_diode,
                };
                pay_leaves.push(mk_leaf(org, format!("payload_write_opener_{}", opener)));
            }
        }
        if mode == Mode::Result {
            if let Some(ref res_diode) = payload_diodes.result_array_open_diode {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: Vec::new(),
                    angle: theta_diode,
                };
                pay_leaves.push(mk_leaf(
                    org,
                    format!("payload_result_array_open_{}", res_diode.promote_token_id),
                ));
            }
        }
        if mode == Mode::Probe && payload_diodes.include_closers && payload_diodes.omit_probe_closer {
            // Leave the retired closer's ordinal vacant so sibling source loci stay stable.
            mint_det_locus();
        } else if mode != Mode::Result && payload_diodes.include_closers {
            let org = Organ::ResidualRotation {
                layer: dst_l,
                target_dir: Vec::new(),
                angle: theta_diode,
            };
            pay_leaves.push(mk_leaf(
                org,
                format!(
                    "payload_{}_close_0_{}",
                    mode.typed_name().to_ascii_lowercase(),
                    payload_diodes.close_token_id
                ),
            ));
        }
        if !pay_leaves.is_empty() {
            let pay_l22 = fold_parallel(pay_leaves)?;
            let pay_branch = if mode == Mode::Read {
                if let Some((ref bus, verif_w)) = sql_epistemic_bus {
                    let read_bus_leaf = bus
                        .try_read(
                            EpistemicAxis::Provenance - verif_w * EpistemicAxis::Verification,
                            mint_det_locus(),
                            theta_ribbon,
                        )?
                        .named("read_full_select_schema_epistemic_bus");
                    read_bus_leaf >> pay_l22
                } else {
                    pay_l22
                }
            } else {
                pay_l22
            };
            top_branches.push(pay_branch.mounted_on(HostSpan::mode_payload(mode)));
        }
    }

    for (mode, plan_l22) in deferred_plan_branches {
        let plan_branch = if let (Some(src_idx), Some(unblend)) =
            (eff_aux, gqa_habit_unblend.filter(|u| u.enabled && u.cloak_mode_plan))
        {
            let src_l = LayerIndex::new(src_idx);
            let actuation = if unblend.auto_rank_copy_heads {
                PointerActuation::AutoCloakCopyHeads {
                    max_heads: unblend.max_habit_heads.max(1),
                }
            } else {
                PointerActuation::FocusHeadGates {
                    boost_symbolic_copy_heads: Vec::new(),
                    squelch_broad_semantic_heads: NonEmptyHeads::try_new(
                        0..unblend.max_habit_heads.max(1),
                    )?,
                }
            };
            let parrot_leaf = mk_leaf(
                Organ::SubmergedPointer {
                    window: GqaWindow::new(src_l, relay_layers.gqa()?)?,
                    actuation,
                    angle: theta_ribbon,
                },
                format!(
                    "plan_{}_gqa_parrot_unblend",
                    mode.typed_name().to_ascii_lowercase()
                ),
            );
            parrot_leaf >> plan_l22
        } else {
            plan_l22
        };
        top_branches.push(plan_branch.mounted_on(HostSpan::mode_plan(mode)));
    }

    let circuit = fold_parallel(top_branches)?.scoped(format!("portia_sql_{scale_tier:?}"));
    if let Some(rails) = stance.and_then(|s| s.motor_rails.as_ref()) {
        let motors: BTreeSet<_> = circuit.leaves().into_iter()
            .filter(|wire| matches!(wire.organ(), Organ::MarginAssist { .. }))
            .filter_map(WireLeaf::leaf_name).collect();
        if !motors.into_iter().eq(rails.keys().map(String::as_str)) {
            return Err(V2CompilerError::WireIntegrity("rail registration names an undeclared SQL motor".into()));
        }
    }
    // Statically prove causal `aux_layer < target_layer` staging and neural register allocation!
    let cap_plan = circuit.capture_plan()?;
    Ok((circuit, cap_plan.causal_depth))
}
