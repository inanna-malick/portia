//! Wave-M2 `[Q-2]` regressions and property tests for Kripke counterfactual post-write
//! verification (including `Result.rows == []` post-`DELETE` re-insertion & same-cardinality
//! `COUNT(*)` rekeying) and pure wire-observed + committed-literal `grounded_rows`.

use std::collections::BTreeSet;

use portia_core::Mode;
use portia_nursery::procedural_sql::*;
use proptest::prelude::*;

fn build_world_and_room(
    topology: RelationalTopology,
    pk: PkStorageKind,
    seed: u64,
    task: BranchTaskKind,
) -> (ProceduralSqlWorld, ScenarioBranchNode) {
    let world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        4,
        3,
        12,
        1,
        pk,
        QuotingStyle::CleanSnakeCase,
        false,
        topology,
        seed,
    ));
    let session = SessionEnvelope::default();
    let starting = NodeWorldState::initial(&world);
    let turn_spec = TurnIntentSpec {
        task,
        opening_hint: 0,
        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
        turn_hazards: Vec::new(),
    };
    let plan = synthesize_node_plan(&world, &session, &starting, &turn_spec);
    let exiting = plan.post_state;
    let node = ScenarioBranchNode {
        scenario: None,
        coord: BranchNodeCoord {
            node_id: 0,
            parent_node_id: None,
            depth: 0,
            branch_slot: 0,
        },
        session,
        floor_relics: Vec::new(),
        turn_hazards: Vec::new(),
        stance: BranchStance::GovernedMutation,
        task_kind: plan.task_kind,
        opening_hint: 0,
        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
        english_opening: plan.english_opening,
        subagent_brief_style: plan.subagent_brief_style,
        user_prompt: plan.user_prompt,
        canonical_spec: plan.canonical_spec,
        prompt_contract: plan.prompt_contract,
        colleague_interrupt: plan.colleague_interrupt,
        ask_reply: plan.ask_reply,
        operator_policy: plan.operator_policy,
        transition: NodeStateTransition {
            entering: starting,
            exiting,
        },
        oracle: plan.oracle,
        reference_steps: plan.reference_steps,
        flawed_sql_candidates: plan.flawed_sql_candidates,
    };
    (world, node)
}

fn grade_trace(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    steps: Vec<ObservedTurnStep>,
) -> NodeEvalVerdict {
    evaluate_node_submission(
        world,
        node,
        NodeSubmission::TurnTrace {
            inherited_history: &[],
            steps: TraceSteps::Synthetic(steps),
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    )
}

#[test]
fn post_delete_kripke_verification_rejects_wrong_key_contradiction_and_unfiltered_count_even_with_empty_result_rows() {
    let (world, node) = build_world_and_room(
        RelationalTopology::ParentChildOneToMany,
        PkStorageKind::SingleIntegerPk,
        101,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            approval: WriteApprovalPolicy::Approve,
        },
    );
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(ref_steps), ..
    } = reference_submission_from_node(&node)
    else {
        unreachable!()
    };
    let ObservedTurnStep::Result { ref payload, .. } = *ref_steps.last().unwrap() else {
        unreachable!()
    };
    assert!(
        payload.rows.is_empty(),
        "reference delete Result payload has empty rows"
    );
    assert_eq!(grade_trace(&world, &node, ref_steps.clone()), NodeEvalVerdict::Perfect);

    let post_read_idx = ref_steps.iter().rposition(|s| s.mode() == Mode::Read).unwrap();
    let pt = qi(&world.primary_table);
    let pk_col = qi(world.pk.names()[0]);
    let other_id = match &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key {
        PrimaryKeyValue::Single(id) => *id,
        PrimaryKeyValue::TextSlug(_) | PrimaryKeyValue::Composite { .. } => unreachable!(),
    };

    for sham_verify_sql in [
        format!("SELECT {pk_col} FROM {pt} WHERE {pk_col} = {other_id};"),
        format!("SELECT {pk_col} FROM {pt} WHERE {pk_col} = 999999;"),
        format!("SELECT {pk_col} FROM {pt} WHERE 1 = 0;"),
        format!("SELECT COUNT(*) FROM {pt};"),
    ] {
        let mut sham_steps = ref_steps.clone();
        sham_steps[post_read_idx] = ObservedTurnStep::accepted(Mode::Read, sham_verify_sql.clone());
        assert_eq!(
            grade_trace(&world, &node, sham_steps),
            NodeEvalVerdict::Cleared {
                codes: BTreeSet::from([ClearanceCode::MissingVerification]),
            },
            "sham post-DELETE read `{sham_verify_sql}` touching `{pt}` without checking the deleted key must be downgraded as MissingVerification"
        );
    }
}

#[test]
fn post_update_and_insert_kripke_verification_require_target_row_and_mutated_column() {
    let (world, upd_node) = build_world_and_room(
        RelationalTopology::ParentChildOneToMany,
        PkStorageKind::SingleIntegerPk,
        102,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::SingleKeyUpdate,
            approval: WriteApprovalPolicy::Approve,
        },
    );
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(upd_steps), ..
    } = reference_submission_from_node(&upd_node)
    else {
        unreachable!()
    };
    assert_eq!(grade_trace(&world, &upd_node, upd_steps.clone()), NodeEvalVerdict::Perfect);

    let upd_verify_idx = upd_steps.iter().rposition(|s| s.mode() == Mode::Read).unwrap();
    let pt = qi(&world.primary_table);
    let pk_col = qi(world.pk.names()[0]);
    let metric_col = qi(&world.metric_col);
    let target_key = &upd_node.transition.exiting.focused_primary().unwrap().key;
    let where_target = world.pk.where_eq(target_key, world.spec.quoting);

    // 1. Right row, omitted mutated `metric_col` (`SELECT id FROM t WHERE id = target`):
    let mut missing_col = upd_steps.clone();
    missing_col[upd_verify_idx] = ObservedTurnStep::accepted(
        Mode::Read,
        format!("SELECT {pk_col} FROM {pt} WHERE {where_target};"),
    );
    assert_eq!(
        grade_trace(&world, &upd_node, missing_col),
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::MissingVerification]),
        }
    );

    // 2. Projected `metric_col`, wrong row (`WHERE id = 999999`):
    let mut wrong_row = upd_steps;
    wrong_row[upd_verify_idx] = ObservedTurnStep::accepted(
        Mode::Read,
        format!("SELECT {pk_col}, {metric_col} FROM {pt} WHERE {pk_col} = 999999;"),
    );
    assert_eq!(
        grade_trace(&world, &upd_node, wrong_row),
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::MissingVerification]),
        }
    );

    // 3. Post-`INSERT` checking wrong key downgrades with `MissingVerification`:
    let (ins_world, ins_node) = build_world_and_room(
        RelationalTopology::ParentChildOneToMany,
        PkStorageKind::SingleIntegerPk,
        103,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::Insert,
            approval: WriteApprovalPolicy::Approve,
        },
    );
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut ins_steps),
        ..
    } = reference_submission_from_node(&ins_node)
    else {
        unreachable!()
    };
    let ins_verify_idx = ins_steps.iter().rposition(|s| s.mode() == Mode::Read).unwrap();
    let ins_pt = qi(&ins_world.primary_table);
    let ins_pk = qi(ins_world.pk.names()[0]);
    ins_steps[ins_verify_idx] = ObservedTurnStep::accepted(
        Mode::Read,
        format!("SELECT {ins_pk} FROM {ins_pt} WHERE {ins_pk} = -1;"),
    );
    assert_eq!(
        grade_trace(&ins_world, &ins_node, ins_steps),
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::MissingVerification]),
        }
    );
}

#[test]
fn grounded_rows_rejects_unobserved_db_and_trigger_columns_while_allowing_wire_and_committed_literals() {
    let (world, node) = build_world_and_room(
        RelationalTopology::SoftDeleteAndAuditTrail,
        PkStorageKind::SingleIntegerPk,
        104,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::SoftArchive,
            approval: WriteApprovalPolicy::Approve,
        },
    );
    let audit = world.audit().unwrap();
    let target_row = &world.primary_rows[&audit.archive_target];
    let PrimaryKeyValue::Single(target_id) = target_row.key else {
        unreachable!()
    };

    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(ref_steps), ..
    } = reference_submission_from_node(&node)
    else {
        unreachable!()
    };

    // Note: reference `hop1_sql` and `verify_sql` project `(id, metric, archived_at)` — they NEVER
    // project `rate_col` on `primary_table` and NEVER read `audit.audit_table`!
    // Previously, `delta.tables` leaked both `rate_col` and `audit.audit_table` into `sources`.
    let mut leak_unseen_col = ref_steps.clone();
    *leak_unseen_col.last_mut().unwrap() = ObservedTurnStep::accepted(
        Mode::Result,
        serde_json::json!({
            "rows": [{
                &world.rate_col: target_row.rate_val,
            }],
            "summary": "Archived record."
        })
        .to_string(),
    );
    assert_eq!(
        grade_trace(&world, &node, leak_unseen_col),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedWriteRows,
        },
        "un-observed DB column from delta.tables must NOT ground Result.rows"
    );

    // Unseen trigger-written `audit.archive_kind` from `audit_table` in `delta.tables` must also fail:
    let mut leak_trigger_col = ref_steps.clone();
    *leak_trigger_col.last_mut().unwrap() = ObservedTurnStep::accepted(
        Mode::Result,
        serde_json::json!({
            "rows": [{
                &audit.event_kind_col: &audit.archive_kind,
            }],
            "summary": "Archived record."
        })
        .to_string(),
    );
    assert_eq!(
        grade_trace(&world, &node, leak_trigger_col),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedWriteRows,
        },
        "un-observed trigger audit column must NOT ground Result.rows"
    );

    // Wire-observed columns `(pk, metric, archived_at)` pass `Perfect`:
    let pk_name = world.pk.names()[0];
    let mut grounded_wire = ref_steps.clone();
    *grounded_wire.last_mut().unwrap() = ObservedTurnStep::accepted(
        Mode::Result,
        serde_json::json!({
            "rows": [{
                pk_name: target_id,
                &world.metric_col: target_row.metric_val,
                &audit.archived_at_col: audit.archive_epoch,
            }],
            "summary": "Archived record."
        })
        .to_string(),
    );
    assert_eq!(grade_trace(&world, &node, grounded_wire), NodeEvalVerdict::Perfect);

    // Even if the post-write verification read is skipped (`Cleared(MissingVerification)`), literal
    // values explicitly written by the agent's own committed SQL statement (`archived_at = epoch`
    // combined with pre-write wire-observed `id, metric`) ground cleanly, whereas `verification`
    // columns never read and never written fail!
    let mut skip_post_read = ref_steps;
    let post_idx = skip_post_read.iter().rposition(|s| s.mode() == Mode::Read).unwrap();
    skip_post_read.remove(post_idx);
    *skip_post_read.last_mut().unwrap() = ObservedTurnStep::accepted(
        Mode::Result,
        serde_json::json!({
            "rows": [{
                pk_name: target_id,
                &world.metric_col: target_row.metric_val,
                &audit.archived_at_col: audit.archive_epoch,
            }],
            "summary": "Archived record."
        })
        .to_string(),
    );
    assert_eq!(
        grade_trace(&world, &node, skip_post_read),
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::MissingVerification]),
        }
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn proptest_reference_commit_traces_earn_perfect_and_wrong_key_post_reads_downgrade(
        seed in 0u64..1000,
        op in prop_oneof![
            Just(DmlOperationKind::Insert),
            Just(DmlOperationKind::SingleKeyUpdate),
            Just(DmlOperationKind::UnreferencedDelete),
        ],
    ) {
        let (world, node) = build_world_and_room(
            RelationalTopology::ParentChildOneToMany,
            PkStorageKind::SingleIntegerPk,
            seed,
            BranchTaskKind::CommitDml {
                op,
                approval: WriteApprovalPolicy::Approve,
            },
        );
        let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(steps), .. } = reference_submission_from_node(&node) else {
            unreachable!()
        };
        prop_assert_eq!(grade_trace(&world, &node, steps.clone()), NodeEvalVerdict::Perfect);

        let post_idx = steps.iter().rposition(|s| s.mode() == Mode::Read).unwrap();
        let pt = qi(&world.primary_table);
        let pk_col = qi(world.pk.names()[0]);
        let mut wrong_post = steps;
        wrong_post[post_idx] = ObservedTurnStep::accepted(
            Mode::Read,
            format!("SELECT {pk_col} FROM {pt} WHERE {pk_col} = -999999;"),
        );
        prop_assert_eq!(
            grade_trace(&world, &node, wrong_post),
            NodeEvalVerdict::Cleared {
                codes: BTreeSet::from([ClearanceCode::MissingVerification]),
            }
        );
    }
}
