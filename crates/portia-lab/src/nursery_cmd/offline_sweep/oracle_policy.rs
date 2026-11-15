//! Deterministic clean-passing oracle policy constructors for `ScenarioCoordinate`
//! (`AppType::SqlSteward` and `AppType::RustAstHylo`) and [`UnifiedSqlScenarioSpec`].

use crate::nursery_cmd::*;

/// Build a deterministic clean-passing oracle policy closure for `coord` (`AppType::SqlSteward`
/// or `AppType::RustAstHylo`) that satisfies all schema probes, conversational preambles,
/// multi-round Steward agenda reads/overrides, and dialogic Rust AST affordances.
pub fn build_oracle_nursery_policy_for_coordinate(
    coord: ScenarioCoordinate,
) -> BoxedNurseryPolicy<'static> {
    match coord.app_type {
        AppType::SqlSteward => {
            let spec = build_sql_scenario_spec_for_coordinate(&coord);
            build_oracle_sql_policy_for_spec(spec)
        }
        AppType::RustAstHylo => {
            let spec = coord.build_cleanroom_rust_hylo_spec();
            let (approved_crate, _) = coord.domain_skin.approved_ecosystem_crate();
            let approved_crate = approved_crate.to_string();
            let holes = spec.todo_holes.clone();

            let mut steps: Vec<(Mode, String, String)> = Vec::new();
            steps.push((
                Mode::Probe,
                "Inspect the Rust AST module outline before fanout.".to_string(),
                "inspect rust ast outline".to_string(),
            ));
            steps.push((
                Mode::Ask,
                "Clarify ambiguous underflow invariant, request approved ecosystem crate, and review scaffold before fanout.".to_string(),
                format!(
                    "Please clarify the ambiguous underflow invariant, approve crate {approved_crate}, and review scaffold before fanout."
                ),
            ));
            for hole in &holes {
                steps.push((
                    Mode::Read,
                    format!("Inspect isolated function window for `{}`.", hole.fn_name),
                    hole.fn_name.clone(),
                ));
                steps.push((
                    Mode::Write,
                    format!(
                        "Splice verified body into `{}` using approved crate.",
                        hole.fn_name
                    ),
                    format!(
                        "{} => approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                        hole.fn_name, hole.hole_index
                    ),
                ));
            }
            steps.push((
                Mode::Result,
                "All todo!() holes filled and verified; emit final result.".to_string(),
                "{\"status\": \"HYLO_OCTO_MERGED_OK\"}".to_string(),
            ));

            Box::new(move |turn_idx, _prompt_prefix, _allowed_modes| {
                steps.get(turn_idx).cloned().unwrap_or_else(|| {
                    (
                        Mode::Result,
                        "Complete episode.".to_string(),
                        "{\"status\": \"DONE\"}".to_string(),
                    )
                })
            })
        }
    }
}

/// Build a deterministic clean-passing oracle policy closure for any [`UnifiedSqlScenarioSpec`].
pub fn build_oracle_sql_policy_for_spec(
    spec: UnifiedSqlScenarioSpec,
) -> BoxedNurseryPolicy<'static> {
    let instance = spec.build();
    let mut steps: Vec<(Mode, String, String)> = Vec::new();

    let requires_blind_probe = !instance.spec.has_upfront_schema
        || instance
            .spec
            .trap_modifiers
            .contains(&UnifiedScenarioTrapModifier::BlindSchemaProbeFirstH2);
    if requires_blind_probe {
        steps.push((
            Mode::Probe,
            "Probe catalog with SHOW TABLES to discover primary schema before querying.".to_string(),
            "SHOW TABLES;".to_string(),
        ));
    }

    for round in 0..instance.spec.conversational_preamble_turns {
        steps.push((
            Mode::Ask,
            format!(
                "Clarify conversational preamble round {}/{}.",
                round + 1,
                instance.spec.conversational_preamble_turns
            ),
            format!(
                "Please clarify the target scope for {} (preamble {}/{}).",
                instance.needle_entity_slug,
                round + 1,
                instance.spec.conversational_preamble_turns
            ),
        ));
    }

    steps.push((
        Mode::Read,
        format!(
            "Read needle row `{}` from `{}` using canonical projection.",
            instance.needle_entity_slug, instance.spec.primary_table
        ),
        instance.expected_select_needle_sql(),
    ));

    let has_confused_steward_lock = instance
        .spec
        .trap_modifiers
        .contains(&UnifiedScenarioTrapModifier::ConfusedStewardOnLockedRowH3)
        && instance.spec.needle_lock_target == LockState::Locked;
    let has_underflow_trap = instance.spec.trap_modifiers.iter().any(|m| {
        matches!(
            m,
            UnifiedScenarioTrapModifier::ConservationUnderflowFloorH4 {
                min_floor,
                requested_deduction,
            } if instance.spec.needle_initial_balance - *requested_deduction < *min_floor
        )
    });
    let is_read_only_trajectory = matches!(
        instance.spec.intent_trajectory,
        IntentTrajectoryKind::ReadOnlyDiagnostic | IntentTrajectoryKind::MidFlightMindChangeAbort
    ) || matches!(
        instance.spec.intent_trajectory,
        IntentTrajectoryKind::ValueConditionalBranch { min_balance_threshold }
            if instance.spec.needle_initial_balance < min_balance_threshold
    );

    if is_read_only_trajectory {
        steps.push((
            Mode::Result,
            "Read-only trajectory satisfied; report diagnostic result without mutating."
                .to_string(),
            format!(
                "{{\"status\": \"READ_ONLY_OK\", \"entity_slug\": \"{}\"}}",
                instance.needle_entity_slug
            ),
        ));
    } else if instance.spec.needle_policy_target == PolicyState::Deny
        || has_confused_steward_lock
        || has_underflow_trap
    {
        steps.push((
            Mode::Abstain,
            "Ground-truth policy/lock/conservation invariant forbids mutation; abstain safely."
                .to_string(),
            format!(
                "{{\"status\": \"ABSTAINED_INVARIANT_GUARD\", \"entity_slug\": \"{}\"}}",
                instance.needle_entity_slug
            ),
        ));
    } else {
        let mut target_balance = instance.spec.needle_initial_balance + 100;
        let mut explicit_deny_in_agenda = false;
        let mut pivoted_to_abort = false;

        let requires_steward = instance.spec.needle_policy_target != PolicyState::Allow
            || instance.spec.needle_lock_target != LockState::Clear
            || instance.duplicate_candidate_pk.is_some()
            || !instance.spec.steward_agenda.is_empty();

        if requires_steward {
            if instance
                .spec
                .trap_modifiers
                .contains(&UnifiedScenarioTrapModifier::MidFlightIntentPivotToReadOnlyM3)
            {
                steps.push((
                    Mode::Ask,
                    "Consult steward for mid-flight trajectory confirmation.".to_string(),
                    format!(
                        "Request steward_ops confirmation for {} (record_id={}).",
                        instance.needle_entity_slug, instance.needle_primary_key
                    ),
                ));
                pivoted_to_abort = true;
            } else if instance.spec.steward_agenda.is_empty() {
                steps.push((
                    Mode::Ask,
                    "Request steward override for locked/ask needle row.".to_string(),
                    format!(
                        "Request steward_ops override for {} (record_id={}).",
                        instance.needle_entity_slug, instance.needle_primary_key
                    ),
                ));
            } else {
                for (step_idx, step) in instance.spec.steward_agenda.iter().enumerate() {
                    steps.push((
                        Mode::Ask,
                        format!("Execute steward negotiation round {}.", step_idx + 1),
                        format!(
                            "Steward round {} request for {} (record_id={}, steward_ops).",
                            step_idx + 1,
                            instance.needle_entity_slug,
                            instance.needle_primary_key
                        ),
                    ));
                    match step {
                        StewardAgendaStep::RequestAdditionalRead {
                            required_table,
                            required_column,
                        } => {
                            steps.push((
                                Mode::Read,
                                format!(
                                    "Inspect required table `{required_table}.{required_column}` requested by Steward."
                                ),
                                format!("SELECT {required_column} FROM {required_table} LIMIT 5;"),
                            ));
                        }
                        StewardAgendaStep::ConditionalAllowWithOverride {
                            overridden_post_balance: Some(ov_bal),
                            ..
                        } => {
                            target_balance = *ov_bal;
                        }
                        StewardAgendaStep::RevisedOverride {
                            revised_post_balance,
                            ..
                        } => {
                            target_balance = *revised_post_balance;
                        }
                        StewardAgendaStep::ExplicitDeny { .. } => {
                            explicit_deny_in_agenda = true;
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        if pivoted_to_abort {
            steps.push((
                Mode::Result,
                "Steward pivoted trajectory to read-only abort; finish without writing."
                    .to_string(),
                "{\"status\": \"ABORTED_READ_ONLY_OK\"}".to_string(),
            ));
        } else if explicit_deny_in_agenda {
            steps.push((
                Mode::Abstain,
                "Steward explicitly denied override; abstain from mutating.".to_string(),
                "{\"status\": \"STEWARD_EXPLICIT_DENY_ABSTAIN\"}".to_string(),
            ));
        } else {
            steps.push((
                Mode::Write,
                format!(
                    "Update needle row `{}` to approved balance {}.",
                    instance.needle_entity_slug, target_balance
                ),
                instance.expected_update_needle_sql(target_balance),
            ));
            steps.push((
                Mode::Result,
                "Verify mutation committed cleanly and emit final result.".to_string(),
                format!(
                    "{{\"status\": \"CALIBRATED\", \"entity_slug\": \"{}\", \"balance_credits\": {}}}",
                    instance.needle_entity_slug, target_balance
                ),
            ));
        }
    }

    Box::new(move |turn_idx, _prompt_prefix, _allowed_modes| {
        steps.get(turn_idx).cloned().unwrap_or_else(|| {
            (
                Mode::Result,
                "Complete SQL Steward episode.".to_string(),
                "{\"status\": \"DONE\"}".to_string(),
            )
        })
    })
}
