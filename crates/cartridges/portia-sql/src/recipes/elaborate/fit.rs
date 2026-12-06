//! Bind solver operations to the physical leaves that consume their tensors.
use super::*;
use portia_compiler::cartridge_compile::gpu_fit::{
    FitKernel, FitProgram, FitReceiver, PlannedKernel,
};

fn operation(
    key: String,
    layer: LayerIndex,
    kernel: FitKernel,
    receivers: Vec<FitReceiver>,
) -> PlannedKernel {
    let inputs = kernel
        .inputs()
        .iter()
        .map(|&port| (port.to_owned(), format!("operands.{key}.{port}")))
        .collect();
    PlannedKernel {
        key,
        layer,
        kernel,
        inputs,
        receivers,
        depends_on: Vec::new(),
    }
}

pub(in crate::recipes) fn sql_fit_program(
    recipe: &SqlRecipe,
    require_all_leaves: bool,
) -> Result<FitProgram, V2CompilerError> {
    let mut kernels = Vec::new();
    if let Some(source) = recipe.aux_layer {
        let paired: Vec<_> = recipe
            .ribbon_bridge
            .wires
            .iter()
            .filter(|w| {
                w.dual_seat_at_target && !recipe.orient_router.margin_assists.contains_key(&w.rule)
            })
            .collect();
        // A d-dimensional model cannot measure more than d orthogonal columns
        // at once. Retain every paired seat in successive finite-rank solves.
        for (batch, group) in paired.chunks(recipe.d_model.clamp(1, 48)).enumerate() {
            let mut receivers = Vec::new();
            for (column, wire) in group.iter().enumerate() {
                receivers.push(FitReceiver::Transport {
                    leaf: format!("ribbon_{}", wire.rule),
                    column,
                    at_destination: false,
                });
                receivers.push(FitReceiver::Transport {
                    leaf: wire.rule.to_string(),
                    column,
                    at_destination: true,
                });
            }
            kernels.push(operation(
                format!("sql_laminar_{batch}"),
                LayerIndex::new(source),
                FitKernel::LaminarTransport {
                    dst_layer: LayerIndex::new(recipe.target_layer),
                    channels: group.len(),
                    probe_rank: recipe.d_model.min(48),
                    fd_eps: 0.05,
                },
                receivers,
            ));
        }
    }
    if recipe.stance.is_some() {
        if let Some(bridge) = recipe
            .relational_epistemic_bridge
            .as_ref()
            .filter(|b| b.enabled)
        {
            if bridge.rank_r != 1 {
                return Err(V2CompilerError::WireIntegrity(
                    "SQL S2 requires one physical key and query pair per rank".into(),
                ));
            }
            let gqa = recipe
                .relay_layers
                .ok_or_else(|| {
                    V2CompilerError::WireIntegrity("SQL S2 lacks measured relay topology".into())
                })?
                .gqa()?;
            let source = gqa.get().checked_sub(1).ok_or_else(|| {
                V2CompilerError::WireIntegrity("SQL S2 requires a preceding native MLP".into())
            })?;
            kernels.push(operation(
                "sql_schema_nope".into(),
                LayerIndex::new(source),
                FitKernel::NopeRelationalBridge {
                    rank: 1,
                    gqa_layer: gqa,
                    copy_heads: bridge.native_copy_heads(),
                },
                vec![
                    FitReceiver::Key {
                        leaf: "schema_identifier_key".into(),
                        channel: 0,
                    },
                    FitReceiver::Query {
                        leaf: "select_identifier_query".into(),
                        channel: 0,
                    },
                ],
            ));
        }
    }
    if let Some(clipboard) = recipe.stance.as_ref().and_then(|stance| stance.clipboard.as_ref()) {
        let mut document = portia_compiler::ir::IrDocument::new();
        document.serialize_circuit_json(&recipe.circuit)
            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
        for slot in &clipboard.slots {
            let published = document.published_id(slot.id).ok_or_else(|| {
                V2CompilerError::WireIntegrity("SQL clipboard declaration is outside its circuit".into())
            })?;
            kernels.push(operation(
                format!("sql_clipboard_{}", published.symbol()),
                clipboard.layer,
                FitKernel::SemanticDarkControl { ridge: 1e-6, margin: 2. },
                vec![FitReceiver::Clipboard { leaf: "obligation_clipboard".into(), slot: published }],
            ));
        }
    }
    let authored = recipe.native_measurement_duties();
    let capture_plan = recipe.circuit.capture_plan()?;
    let candidate_rules: BTreeSet<&str> = capture_plan
        .candidates
        .iter()
        .map(|candidate| candidate.rule.as_str())
        .collect();
    for leaf in &authored {
        let is_thinking_subcone_stage = matches!(
            leaf.duty,
            Some(
                SqlMeasurementDuty::ThinkingSubconeSensor { .. }
                    | SqlMeasurementDuty::ThinkingSubconeHandoff { .. }
                    | SqlMeasurementDuty::PrecommitmentHabit {
                        habit: portia_core::domain::epistemic::CognitiveHabit::InspectBeforeCommitting,
                    }
            )
        );
        if is_thinking_subcone_stage && !candidate_rules.contains(leaf.scoped.as_str()) {
            return Err(V2CompilerError::WireIntegrity(format!(
                "SQL thinking subcone stage {} is absent from capture candidates",
                leaf.scoped
            )));
        }
        if matches!(
            leaf.duty,
            Some(SqlMeasurementDuty::ThinkingSubconeHandsOffGuard { .. })
        ) {
            return Err(V2CompilerError::WireIntegrity(format!(
                "Sub-cone B hands-off guard {} must remain 0.0-gain and never allocate write slots",
                leaf.scoped
            )));
        }
    }
    if let Some(guard) = recipe.thinking_subcone_hands_off_guard() {
        if candidate_rules.contains(guard.scoped.as_str()) {
            return Err(V2CompilerError::WireIntegrity(format!(
                "Sub-cone B hands-off guard {} collided with an active capture stage",
                guard.scoped
            )));
        }
    }
    for (index,kernel) in kernels.iter_mut().enumerate() {
        if require_all_leaves {
            // The kernel declaration already binds its scoped receiver and port names.
            // Tensor keys address independent arrays within this one content-bound program.
            for (port,address) in &mut kernel.inputs { *address=format!("fit.{index}.{port}"); }
        }
        for receiver in &mut kernel.receivers {
            let name = match receiver {
                FitReceiver::Transport { leaf, .. } | FitReceiver::Key { leaf, .. }
                | FitReceiver::Query { leaf, .. } | FitReceiver::Clipboard { leaf, .. } => leaf,
            };
            let mut matches = authored.iter().filter(|d| &d.name == name);
            let leaf = matches.next().filter(|_| matches.next().is_none()).ok_or_else(||
                V2CompilerError::WireIntegrity(format!("SQL analytical receiver {name} must resolve to one declared leaf"))
            )?;
            name.clone_from(&leaf.scoped);
        }
    }
    let required_stages = if require_all_leaves {
        Default::default()
    } else {
        capture_plan
            .candidates
            .into_iter()
            .map(|candidate| candidate.rule)
            .chain(kernels.iter().map(|kernel| kernel.key.clone()))
            .collect()
    };
    Ok(FitProgram {
        require_all_leaves,
        required_stages,
        required_packs: ["original", "logbook", "journal", "docket"]
            .map(str::to_owned)
            .into(),
        kernels,
        grammar_only: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipes::tests::test_plan;
    use portia_compiler::lowering::online::OnlineLayout;
    use portia_compiler::wire::fitting::CompilationMode;
    use portia_core::domain::epistemic::{CognitiveHabit, ThinkingSubcone};
    use portia_core::MountPolicy;

    #[test]
    fn three_subcone_thinking_choreography_enforces_subcone_union_and_hands_off_guard() {
        let plan = test_plan(Some("Qwen/Qwen3.5-0.8B"), 1024, Some(15), 22, None)
            .expect("elaborate 0.8B plan");
        let thinking_mount = MountPolicy::DynamicBank(CartridgeBank::ThinkingStance);
        let duties = plan.native_measurement_duties();

        // 1. Existing `thinking_entry` and `thinking_exit` leaves remain 100% intact:
        for preserved in [
            "portia_sql_Sub1B/thinking_entry/cold_uninspected_headwind",
            "portia_sql_Sub1B/thinking_entry/collaborate_when_underdetermined",
            "portia_sql_Sub1B/thinking_entry/hold_on_hard_blocker",
            "portia_sql_Sub1B/thinking_entry/isolate_distractors",
            "portia_sql_Sub1B/thinking_entry/trust_verified_outliers",
            "portia_sql_Sub1B/thinking_exit/release_runaway_thought",
            "portia_sql_Sub1B/thinking_exit/recognize_completed_thought",
            "portia_sql_Sub1B/thinking_exit/emit_think_close/turn_0",
            "portia_sql_Sub1B/thinking_exit/emit_think_close/turn_1",
        ] {
            assert!(
                duties.iter().any(|leaf| leaf.scoped == preserved && leaf.mount == thinking_mount),
                "missing preserved thinking leaf {preserved}"
            );
        }

        // 2. Sub-cone A (`UninspectedSpeculationToScout`) + `InspectBeforeCommitting`:
        let inspect_leaf = duties
            .iter()
            .find(|leaf| leaf.scoped == "portia_sql_Sub1B/thinking_entry/inspect_before_committing")
            .expect("inspect_before_committing precommitment leaf");
        assert_eq!(inspect_leaf.mount, thinking_mount);
        assert_eq!(
            inspect_leaf.duty,
            Some(SqlMeasurementDuty::PrecommitmentHabit {
                habit: CognitiveHabit::InspectBeforeCommitting,
            })
        );

        let subcone_a_sensor = duties
            .iter()
            .find(|leaf| {
                leaf.scoped == "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_sensor"
            })
            .expect("Sub-cone A sensor leaf");
        assert_eq!(subcone_a_sensor.mount, thinking_mount);
        assert_eq!(
            subcone_a_sensor.duty,
            Some(SqlMeasurementDuty::ThinkingSubconeSensor {
                subcone: ThinkingSubcone::UninspectedSpeculationToScout,
            })
        );

        let subcone_a_handoff = duties
            .iter()
            .find(|leaf| {
                leaf.scoped
                    == "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_to_scout"
            })
            .expect("Sub-cone A handoff leaf");
        assert_eq!(subcone_a_handoff.mount, thinking_mount);
        assert_eq!(
            subcone_a_handoff.duty,
            Some(SqlMeasurementDuty::ThinkingSubconeHandoff {
                subcone: ThinkingSubcone::UninspectedSpeculationToScout,
            })
        );

        // 3. Sub-cone B (`FreshEvidenceHandsOff`): explicit 0.0-gain guard duty, zero active write leaves:
        let guard = plan
            .thinking_subcone_hands_off_guard()
            .expect("Sub-cone B hands-off guard descriptor");
        assert_eq!(
            guard.scoped,
            "portia_sql_Sub1B/thinking_choreography/fresh_evidence_hands_off"
        );
        assert_eq!(guard.mount, thinking_mount);
        assert_eq!(guard.duty, Some(SqlMeasurementDuty::FRESH_EVIDENCE_HANDS_OFF));
        let guard_duty = guard.duty.as_ref().unwrap();
        assert!(guard_duty.is_hands_off_guard());
        assert_eq!(
            guard_duty.thinking_subcone(),
            Some(ThinkingSubcone::FreshEvidenceHandsOff)
        );
        assert_eq!(guard_duty.target_rotation_rad(), Some(0.0));
        assert!(
            !duties.iter().any(|leaf| leaf.name == guard.name || leaf.scoped == guard.scoped),
            "Sub-cone B must not allocate an active write leaf"
        );

        // 4. Sub-cone C (`PostSettlementCircularHandoff`): distinct sensor + handoff leaves:
        let subcone_c_sensor = duties
            .iter()
            .find(|leaf| {
                leaf.scoped == "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_sensor"
            })
            .expect("Sub-cone C sensor leaf");
        assert_eq!(subcone_c_sensor.mount, thinking_mount);
        assert_eq!(
            subcone_c_sensor.duty,
            Some(SqlMeasurementDuty::ThinkingSubconeSensor {
                subcone: ThinkingSubcone::PostSettlementCircularHandoff,
            })
        );

        let subcone_c_handoff = duties
            .iter()
            .find(|leaf| {
                leaf.scoped
                    == "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_handoff"
            })
            .expect("Sub-cone C handoff leaf");
        assert_eq!(subcone_c_handoff.mount, thinking_mount);
        assert_eq!(
            subcone_c_handoff.duty,
            Some(SqlMeasurementDuty::ThinkingSubconeHandoff {
                subcone: ThinkingSubcone::PostSettlementCircularHandoff,
            })
        );

        // 5. SubconeUnion: Sub-cone A and Sub-cone C triggers are strictly disjoint Locus handles:
        let wire_by_name = |name: &str| {
            plan.circuit
                .leaves()
                .into_iter()
                .find(|w| w.leaf_name() == Some(name))
                .expect("named circuit wire")
        };
        let loci: BTreeSet<_> = [
            "inspect_before_committing",
            "uninspected_speculation_sensor",
            "uninspected_speculation_to_scout",
            "post_settlement_circular_sensor",
            "post_settlement_circular_handoff",
            "recognize_completed_thought",
            "emit_think_close/turn_0",
        ]
        .into_iter()
        .map(|name| wire_by_name(name).trigger())
        .collect();
        assert_eq!(
            loci.len(),
            7,
            "every thinking subcone sensor and handoff must own a distinct unimodal Locus"
        );

        // 6. Stage registration in `sql_fit_program` & proportional `MarginAssist` rail promotion:
        let enumerated = sql_fit_program(&plan, false).expect("enumerated fit program");
        for stage in [
            "portia_sql_Sub1B/thinking_entry/inspect_before_committing",
            "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_sensor",
            "portia_sql_Sub1B/thinking_choreography/uninspected_speculation_to_scout",
            "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_sensor",
            "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_handoff",
        ] {
            assert!(
                enumerated.required_stages.contains(stage),
                "missing deterministic stage registration {stage}"
            );
        }
        assert!(!enumerated.required_stages.contains(&guard.scoped));

        use portia_compiler::cartridge_compile::gpu_fit::{
            EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence,
        };
        use portia_compiler::lowering::{CaptureBankSpan, CaptureHistory};
        let compact_plan = test_plan(Some("Qwen/Qwen3.5-0.8B"), 1024, None, 7, None)
            .expect("elaborate compact no-aux plan");
        let mut sparse_evidence = FitEvidence::default();
        let router_leaf = "portia_sql_Sub1B/shared_orient_router/R1_probe_catalog_initial";
        let mut rows = Vec::new();
        let mut tape_ids = Vec::new();
        for (idx, (world, fold, role)) in [
            ("w0", EvidenceFold::Fit, EvidenceRole::Positive),
            ("w0", EvidenceFold::Fit, EvidenceRole::Negative),
            ("w1", EvidenceFold::Guard, EvidenceRole::Positive),
            ("w1", EvidenceFold::Guard, EvidenceRole::Negative),
        ]
        .into_iter()
        .enumerate()
        {
            sparse_evidence.physical_histories.tapes.push(CaptureHistory {
                world_id: world.into(),
                pack: "original".into(),
                fold,
                role,
                spans: vec![CaptureBankSpan {
                    requested_bank: CartridgeBank::OrientTrunk,
                    bank: CartridgeBank::Base,
                    token_ids: vec![idx as u32 + 1],
                }],
                intervention: None,
            });
            rows.push(EvidenceRow {
                world_id: world.into(),
                pack: "original".into(),
                fold,
                role,
                row: idx,
            });
            tape_ids.push(Some(idx));
        }
        sparse_evidence.stages.insert(router_leaf.into(), rows);
        sparse_evidence
            .physical_histories
            .rows
            .insert(router_leaf.into(), tape_ids);
        let layout = OnlineLayout::for_plan(
            compact_plan.lowered(),
            &sparse_evidence,
            "test-revision",
            64,
            128,
            None,
        )
        .expect("online layout")
        .expect("dynamic SQL layout");
        let inventory = sql_fit_program(&compact_plan, true)
            .expect("require_all_leaves fit program")
            .required_inventory(&layout.allocation);
        assert!(
            inventory.contains("portia_sql_Sub1B/thinking_choreography/uninspected_speculation_to_scout")
                && inventory.contains(
                    "portia_sql_Sub1B/thinking_choreography/post_settlement_circular_handoff"
                )
        );
        // WindTunnelRapid retains the inhabited Orient stage while gracefully omitting all
        // unpopulated subcone sensors and handoffs (emitting zero placement probes):
        let pending = layout
            .pending_placement(CompilationMode::WindTunnelRapid, &Default::default())
            .expect("rapid pending placement")
            .expect("profile-guided SQL stance");
        assert!(
            pending.candidates().probes.is_empty(),
            "unpopulated subcone leaves must emit zero placement probes in WindTunnelRapid"
        );

        let mut railed = plan.clone();
        let pivot = LayerIndex::new(plan.target_layer);
        railed
            .record_motor_rails(
                [
                    ("uninspected_speculation_to_scout".to_owned(), pivot),
                    ("post_settlement_circular_handoff".to_owned(), pivot),
                ]
                .into(),
            )
            .expect("promote subcone handoffs to proportional MarginAssist");
        for promoted in [
            "uninspected_speculation_to_scout",
            "post_settlement_circular_handoff",
        ] {
            let leaf = railed
                .native_measurement_duties()
                .into_iter()
                .find(|d| d.name == promoted)
                .expect("promoted leaf");
            assert_eq!(leaf.rail_receiver, Some(SqlRailReceiver::Motor));
        }
        assert!(
            railed
                .record_motor_rails(
                    [("post_settlement_circular_handoff".to_owned(), LayerIndex::new(0))].into(),
                )
                .is_err(),
            "out-of-band rail layer must fail closed"
        );
    }
}
