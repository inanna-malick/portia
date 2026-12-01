use super::*;
use portia_compiler::discovery::gqa_bus::EpistemicAxis;
use portia_compiler::ir::bus::EpistemicBus;
use portia_compiler::ir::gqa::{GqaWindow, NonEmptyHeads, PointerActuation};
use portia_compiler::ir::organ::{DeltaNetActuation, DeltaNetWindow};
use portia_core::PrefillSegmentKind;
use std::num::NonZeroU64;

fn unit_axis(d_model: usize, coord: usize) -> Vec<f64> {
    let d = d_model.max(8);
    let mut v = vec![0.0; d];
    v[coord % d] = 1.0;
    v
}

fn fold_parallel(mut parts: Vec<Circuit>) -> Result<Circuit, V2CompilerError> {
    let Some(first) = parts.drain(..1).next() else {
        return Err(V2CompilerError::InvalidConfig {
            context: "scale_recipe::fold_parallel",
            reason: "cannot fold an empty parallel circuit group".to_string(),
        });
    };
    Ok(parts.into_iter().fold(first, |acc, next| acc & next))
}

/// Elaborate and statically verify (`circuit.capture_plan()`) the composed
/// `SharedEpistemicCore + ScaleTierOverlay` [`Circuit`] and its [`LoweredSqlCircuitPlan`].
pub fn elaborate_sql_scale_circuit_plan(
    model_family: Option<&str>,
    d_model: usize,
    aux_layer: Option<usize>,
    target_layer: usize,
    custom_overlay: Option<ScaleTierOverlay>,
) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
    let wire_style = resolve_recipe_wire_style(model_family);
    elaborate_sql_scale_circuit_plan_with_wire_style(
        model_family,
        d_model,
        aux_layer,
        target_layer,
        custom_overlay,
        wire_style,
    )
}

/// Elaborate and statically verify (`circuit.capture_plan()`) the composed
/// `SharedEpistemicCore + ScaleTierOverlay` [`Circuit`] under an explicit [`portia_core::QwenTurnWireStyle`].
pub fn elaborate_sql_scale_circuit_plan_with_wire_style(
    model_family: Option<&str>,
    d_model: usize,
    aux_layer: Option<usize>,
    target_layer: usize,
    custom_overlay: Option<ScaleTierOverlay>,
    wire_style: portia_core::QwenTurnWireStyle,
) -> Result<LoweredSqlCircuitPlan, V2CompilerError> {
    if d_model == 0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "elaborate_sql_scale_circuit_plan",
            reason: "d_model must be > 0".to_string(),
        });
    }
    let eff_aux = aux_layer.filter(|&a| a < target_layer).or_else(|| {
        (target_layer >= 8).then(|| {
            let cand = ((target_layer * 2 / 3) / 4) * 4 + 3;
            if cand < target_layer {
                cand
            } else {
                target_layer / 2
            }
        })
    });

    let scale_tier = ModelScaleTier::resolve(model_family, d_model);
    let overlay = custom_overlay.unwrap_or_else(|| ScaleTierOverlay::for_tier(scale_tier));
    let width_scale = ((d_model.max(1024) as f64) / 1024.0).sqrt();

    let ribbon_bridge = shared_ribbon_bridge_plan();
    let gqa_habit_unblend = eff_aux.map(|_| shared_gqa_habit_unblend_plan(scale_tier));
    let deltanet_observation = eff_aux.map(|_| shared_deltanet_observation_plan());
    let relational_epistemic_bridge =
        eff_aux.map(|_| shared_relational_epistemic_bridge_plan(scale_tier));
    let mut orient_router = shared_orient_router_plan();
    orient_router.margin_assists = overlay.margin_assists;
    for (m_key, beta_override) in &overlay.mode_beta_overrides {
        orient_router.mode_prior_betas.insert(*m_key, *beta_override);
    }
    let sentence_period_diode = shared_sentence_period_diode_plan();
    let shared_induction_ledges =
        shared_abstain_induction_ledges_for_tier_and_style(scale_tier, wire_style);
    let mut payload_diodes = shared_payload_span_diode_plan();
    if wire_style.is_post_think() || !overlay.enable_readonly_plan_step0_diode {
        payload_diodes.readonly_plan_step0_diode = None;
    }
    let step_zero_obligation_diodes: Vec<StepZeroObligationDiodeSpec> =
        if wire_style.is_post_think() {
            overlay
                .step_zero_obligation_diodes
                .into_iter()
                .filter(|d| !matches!(d.bank, NonBaseCartridgeBank::ModePlan(_)))
                .collect()
        } else {
            overlay.step_zero_obligation_diodes
        };
    let step_zero_induction_ledges: Vec<StepZeroInductionLedgeSpec> =
        if wire_style.is_post_think() {
            overlay
                .step_zero_induction_ledges
                .into_iter()
                .filter(|l| !matches!(l.bank, NonBaseCartridgeBank::ModePlan(_)))
                .collect()
        } else {
            overlay.step_zero_induction_ledges
        };
    let mut all_ledges = shared_induction_ledges.clone();
    all_ledges.extend(step_zero_induction_ledges.iter().cloned());
    if wire_style.is_post_think() {
        if let Some(ledge) = all_ledges
            .iter()
            .find(|ledge| matches!(ledge.preceding_bank, CartridgeBank::ModePlan(_)))
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "elaborate_sql_scale_circuit_plan",
                reason: format!(
                    "PostThinkDirect ledge {} references omitted preceding bank {:?}",
                    ledge.name, ledge.preceding_bank
                ),
            });
        }
    }

    let (circuit, causal_stage_count) = build_sql_scale_circuit(
        scale_tier,
        wire_style,
        d_model,
        eff_aux,
        target_layer,
        &orient_router.margin_assists,
        &ribbon_bridge,
        gqa_habit_unblend.as_ref(),
        deltanet_observation.as_ref(),
        relational_epistemic_bridge.as_ref(),
        &step_zero_obligation_diodes,
        &all_ledges,
        &sentence_period_diode,
        &payload_diodes,
    )?;

    Ok(LoweredSqlCircuitPlan {
        schema_version: SQL_CIRCUIT_PLAN_SCHEMA_VERSION.to_string(),
        wire_style,
        scale_tier,
        harvest_targets: scale_tier.harvest_targets(),
        d_model,
        width_scale,
        aux_layer: eff_aux,
        target_layer,
        causal_stage_count,
        circuit,
        ribbon_bridge,
        gqa_habit_unblend,
        deltanet_observation,
        relational_epistemic_bridge,
        orient_router,
        step_zero_obligation_diodes,
        shared_induction_ledges,
        step_zero_induction_ledges,
        sentence_period_diode,
        payload_diodes,
    })
}

pub fn shared_deltanet_observation_plan() -> DeltaNetObservationPlan {
    DeltaNetObservationPlan {
        enabled: true,
        flush_heads: vec![0, 1, 2, 3],
        lock_heads: vec![4, 5, 6, 7],
    }
}

pub fn shared_relational_epistemic_bridge_plan(
    scale_tier: ModelScaleTier,
) -> RelationalEpistemicBridgePlan {
    let rank_r = match scale_tier {
        ModelScaleTier::Sub1B => 3,
        ModelScaleTier::Mid2B | ModelScaleTier::Mid4B | ModelScaleTier::Large9BPlus => 4,
    };
    RelationalEpistemicBridgePlan {
        enabled: true,
        rank_r,
        copy_head_count: 3,
        full_select_span_from_pos0: true,
        suppress_think_verification_weight: 0.5,
    }
}

pub fn shared_abstain_induction_ledges() -> Vec<StepZeroInductionLedgeSpec> {
    shared_abstain_induction_ledges_for_tier_and_style(
        ModelScaleTier::Sub1B,
        portia_core::QwenTurnWireStyle::PreThinkWithPlan,
    )
}

pub(super) fn shared_abstain_induction_ledges_for_tier_and_style(
    scale_tier: ModelScaleTier,
    wire_style: portia_core::QwenTurnWireStyle,
) -> Vec<StepZeroInductionLedgeSpec> {
    let base_amp = match scale_tier {
        ModelScaleTier::Sub1B => 2.85,
        ModelScaleTier::Mid2B => 1.65,
        ModelScaleTier::Mid4B => 0.85,
        ModelScaleTier::Large9BPlus => 0.65,
    };
    let preceding_bank = if wire_style.is_post_think() {
        CartridgeBank::OrientTrunk
    } else {
        CartridgeBank::ModePlan(Mode::Abstain)
    };
    vec![StepZeroInductionLedgeSpec {
        name: "payload_abstain_refusal_step0".to_string(),
        bank: NonBaseCartridgeBank::ModePayload(Mode::Abstain),
        preceding_bank,
        promote_token_id: starter_tokens::PAYLOAD_ABSTAIN.promote.id,
        suppress_token_ids: starter_tokens::PAYLOAD_ABSTAIN.suppress_ids(),
        suppress_weight: 0.88,
        base_amp,
    }]
}

pub fn shared_payload_span_diode_plan() -> PayloadSpanDiodePlan {
    PayloadSpanDiodePlan {
        include_closers: true,
        base_payload_beta: 1.45,
        result_array_open_diode: Some(ResultArrayOpenDiodeSpec {
            fork_token_offset: 1,
            min_span_tokens: 6,
            promote_token_id: starter_tokens::RESULT_ROWS.promote.id,
            suppress_token_ids: starter_tokens::RESULT_ROWS.suppress_ids(),
            suppress_weight: 0.88,
            base_amp: 2.25,
        }),
        readonly_plan_step0_diode: Some(ResultArrayOpenDiodeSpec {
            fork_token_offset: 0,
            min_span_tokens: 3,
            promote_token_id: starter_tokens::READONLY_RETURN.promote.id,
            suppress_token_ids: starter_tokens::READONLY_RETURN.suppress_ids(),
            suppress_weight: 0.88,
            base_amp: 2.35,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_sql_scale_circuit(
    scale_tier: ModelScaleTier,
    wire_style: portia_core::QwenTurnWireStyle,
    d_model: usize,
    eff_aux: Option<usize>,
    target_layer: usize,
    margin_assists: &BTreeMap<EpistemicRuleTag,MarginAssistPlan>,
    ribbon_bridge: &DarkRibbonBridgePlan,
    gqa_habit_unblend: Option<&GqaHabitGateUnblendPlan>,
    deltanet_observation: Option<&DeltaNetObservationPlan>,
    relational_epistemic_bridge: Option<&RelationalEpistemicBridgePlan>,
    step_zero_obligation_diodes: &[StepZeroObligationDiodeSpec],
    step_zero_induction_ledges: &[StepZeroInductionLedgeSpec],
    sentence_period_diode: &SentencePeriodDiodePlan,
    payload_diodes: &PayloadSpanDiodePlan,
) -> Result<(Circuit, usize), V2CompilerError> {
    if d_model == 0 {
        return Err(V2CompilerError::InvalidConfig {
            context: "build_sql_scale_circuit",
            reason: "d_model must be > 0".to_string(),
        });
    }
    let theta_orient = ChordalAngleRad::try_new(SQL_ORIENT_MICROTURN_RAD)?;
    let theta_ribbon = ChordalAngleRad::try_new(0.36)?;
    let theta_diode = ChordalAngleRad::try_new(0.42)?;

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
        let penult_gqa = LayerIndex::new((src_idx + 4).min(target_layer));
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
            orient_l22_leaves.push(portia_compiler::cartridge_compile::input_specs::margin_assist::margin_assist_chain(
                assist,group,mint_det_locus(),rule.as_str())?);
        } else {
            let org=Organ::ResidualRotation{layer:dst_l,target_dir:unit_axis(d_model,i),angle:theta_orient};
            orient_l22_leaves.push(mk_leaf(org,rule.to_string()));
        }
    }
    let orient_l22 = fold_parallel(orient_l22_leaves)?.scoped("shared_orient_router");

    let mut toolobs_leaves: Vec<Circuit> = Vec::new();
    let orient_branch = if let Some(src_idx) = eff_aux {
        let src_l = LayerIndex::new(src_idx);
        let penult_gqa = LayerIndex::new((src_idx + 4).min(target_layer));
        let next_dn = LayerIndex::new((src_idx + 1).min(target_layer));
        let mut ribbon_leaves: Vec<Circuit> = ribbon_bridge
            .wires
            .iter()
            .enumerate()
            .map(|(w_i, wire)| {
                let org = Organ::ResidualRotation {
                    layer: src_l,
                    target_dir: unit_axis(d_model, 32 + w_i),
                    angle: theta_ribbon,
                };
                mk_leaf(org, format!("ribbon_{}", wire.rule))
            })
            .collect();
        if let Some(unblend) = gqa_habit_unblend.filter(|u| u.enabled) {
            let eyelid_org = Organ::SubmergedPointer {
                window: GqaWindow::new(src_l, penult_gqa)?,
                actuation: PointerActuation::FocusHeadGates {
                    boost_symbolic_copy_heads: Vec::new(),
                    squelch_broad_semantic_heads: NonEmptyHeads::try_new(
                        0..unblend.max_habit_heads.max(1),
                    )?,
                },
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
            let dn_org = Organ::DeltaNetControl {
                window: DeltaNetWindow::new(src_l, next_dn)?,
                actuation: DeltaNetActuation::DecayScrub {
                    flush_heads: dn.flush_heads.clone(),
                    lock_heads: dn.lock_heads.clone(),
                },
                angle: theta_ribbon,
            };
            toolobs_leaves.push(mk_leaf(dn_org, "toolobs_deltanet_decay_scrub".to_string()));
        }
        let l15_ribbon = fold_parallel(ribbon_leaves)?.scoped("shared_dark_ribbon");
        (l15_ribbon >> orient_l22).mounted_on(HostSpan::orient_trunk())
    } else {
        orient_l22.mounted_on(HostSpan::orient_trunk())
    };

    // 2. Build `Prefill:ToolObs` + `ModePlan:*`:
    let mut top_branches = vec![orient_branch];
    if !toolobs_leaves.is_empty() {
        top_branches.push(
            fold_parallel(toolobs_leaves)?
                .scoped("toolobs_epistemic_and_deltanet")
                .mounted_on(HostSpan::prefill_segment(PrefillSegmentKind::ToolObs)),
        );
    }
    if !wire_style.is_post_think() {
        for (m_i, mode) in Mode::ALL.into_iter().enumerate() {
            let target_plan_bank = NonBaseCartridgeBank::ModePlan(mode);
            let mut plan_leaves = Vec::new();
            for ob_diode in step_zero_obligation_diodes {
                if ob_diode.bank == target_plan_bank {
                    let org = Organ::ResidualRotation {
                        layer: dst_l,
                        target_dir: unit_axis(d_model, 64 + m_i),
                        angle: theta_diode,
                    };
                    plan_leaves
                        .push(mk_leaf(org, ob_diode.obligation_id.clone()).scoped("tier_overlay_prosthetic"));
                }
            }
            for ledge in step_zero_induction_ledges {
                if ledge.bank == target_plan_bank {
                    let org = Organ::ResidualRotation {
                        layer: dst_l,
                        target_dir: unit_axis(d_model, 80 + m_i),
                        angle: theta_diode,
                    };
                    plan_leaves.push(mk_leaf(org, ledge.name.clone()).scoped("tier_overlay_induction_ledge"));
                }
            }
            if mode == Mode::Result {
                if let Some(ref plan_r4) = payload_diodes.readonly_plan_step0_diode {
                    let org = Organ::ResidualRotation {
                        layer: dst_l,
                        target_dir: unit_axis(d_model, 88),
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
                target_dir: unit_axis(d_model, 96 + m_i),
                angle: theta_diode,
            };
            plan_leaves.push(
                mk_leaf(
                    close_org,
                    format!(
                        "plan_{}_close_0_{}",
                        mode.as_str().to_lowercase(),
                        sentence_period_diode.promote_token_id
                    ),
                )
                .scoped("shared_period_diode"),
            );
            top_branches.push(fold_parallel(plan_leaves)?.mounted_on(HostSpan::mode_plan(mode)));
        }
    }

    // 3. Build `ModePayload:*` (`Shared` span closers, `Result` array commitment, `Abstain` refusal, & `Write` openers):
    for (m_i, mode) in Mode::ALL.into_iter().enumerate() {
        let target_pay_bank = NonBaseCartridgeBank::ModePayload(mode);
        let mut pay_leaves = Vec::new();
        for ledge in step_zero_induction_ledges {
            if ledge.bank == target_pay_bank {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: unit_axis(d_model, 104 + m_i),
                    angle: theta_diode,
                };
                pay_leaves.push(mk_leaf(org, ledge.name.clone()).scoped("shared_or_tier_payload_ledge"));
            }
        }
        if mode == Mode::Write {
            for (v_i, opener) in starter_tokens::WRITE_OPENERS.into_iter().enumerate() {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: unit_axis(d_model, 112 + v_i),
                    angle: theta_diode,
                };
                pay_leaves.push(mk_leaf(org, format!("payload_write_opener_{}", opener.id)));
            }
        }
        if mode == Mode::Result {
            if let Some(ref res_diode) = payload_diodes.result_array_open_diode {
                let org = Organ::ResidualRotation {
                    layer: dst_l,
                    target_dir: unit_axis(d_model, 120),
                    angle: theta_diode,
                };
                pay_leaves.push(mk_leaf(
                    org,
                    format!("payload_result_array_open_{}", res_diode.promote_token_id),
                ));
            }
        }
        if mode != Mode::Result && payload_diodes.include_closers {
            let org = Organ::ResidualRotation {
                layer: dst_l,
                target_dir: unit_axis(d_model, 128 + m_i),
                angle: theta_diode,
            };
            pay_leaves.push(mk_leaf(
                org,
                format!("payload_{}_close_0_{}", mode.as_str().to_lowercase(), starter_tokens::NEWLINES[0].id),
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

    let circuit = fold_parallel(top_branches)?.scoped(format!("portia_sql_{scale_tier:?}"));
    // Statically prove causal `aux_layer < target_layer` staging and neural register allocation!
    let cap_plan = circuit.capture_plan()?;
    Ok((circuit, cap_plan.causal_depth))
}
