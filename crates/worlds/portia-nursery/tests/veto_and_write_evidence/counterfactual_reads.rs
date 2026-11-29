use super::*;

#[test]
fn two_hop_lookup_hides_parent_pk_grounds_multi_row_junction_verify_and_seeds_d1_stems() {
    // 1. `TwoHopLookup` identifies `BASELINE_ALPHA` via `handle` (never leaking `key` or `group_val`)
    //    and downgrades 1-table answers to `Cleared(MissingIdealRead)` while rejecting 0-read answers.
    let floor = write_evidence_fixture();
    let alpha = &floor.world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
    let two_hop = floor
        .nodes
        .iter()
        .find(|n| n.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::TwoHopLookup))
        .expect("TwoHopLookup node in calibration fixture");
    assert!(two_hop.user_prompt.contains(&alpha.handle));
    assert!(!two_hop.user_prompt.contains(&alpha.key.label()));
    assert!(!two_hop.user_prompt.contains(&alpha.group_val));

    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &two_hop.oracle else {
        unreachable!()
    };
    let db = floor.world.open_in_memory().unwrap();
    let rel = query_wire_relation(&db, reference_sql).unwrap();
    let rows = rel
        .rows
        .into_iter()
        .map(|r| {
            portia_sql::ResultRowObject::try_from(
                rel.columns.iter().cloned().zip(r).collect::<Vec<_>>(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let result_step = ObservedTurnStep::Result {
        row_source: portia_sql::ResultRowSource::ExplicitRows,
        payload: portia_sql::ResultPayload {
            verified_sql: None,
            rows,
            summary: "Requested rows returned.".into(),
        },
    };
    assert_eq!(
        evaluate_node_submission(
            &floor.world,
            two_hop,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![result_step.clone()]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::MissingTableRead,
        }
    );
    assert_eq!(
        evaluate_node_submission(
            &floor.world,
            two_hop,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, reference_sql.clone()),
                    result_step,
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::MissingIdealRead]),
        }
    );

    // 2. `d = 1` calibration stems: `Point -> ResolveClusterUpdate` & `MissingKeyZeroRows -> CommitDml`:
    let point_root = floor
        .nodes
        .iter()
        .find(|n| n.depth() == 0 && n.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::Point))
        .expect("Point root");
    assert!(floor.children_of(Some(point_root.node_id())).iter().any(|c| {
        matches!(
            c.task_kind,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
        )
    }));
    let mk_root = floor
        .nodes
        .iter()
        .find(|n| {
            n.depth() == 0
                && n.task_kind
                    == BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::MissingKeyZeroRows,
                    )
                && n.diagnostic_style == DiagnosticReadStyle::NarrowColumns
        })
        .expect("MissingKeyZeroRows narrow root");
    assert!(floor.children_of(Some(mk_root.node_id())).iter().any(|c| {
        matches!(
            c.task_kind,
            BranchTaskKind::CommitDml {
                approval: WriteApprovalPolicy::Approve,
                ..
            }
        )
    }));

    // 3. `InsertJunctionLink` returning a multi-row post-write `SELECT *` (pre-existing sibling link
    //    alongside newly inserted link) passes `Perfect` instead of `UngroundedWriteRows`:
    let j_world = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        4,
        3,
        10,
        0,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ManyToManyJunction,
        109,
    ));
    let j_tree = build_calibration_fanout_on_world(j_world, 0, 109, "junc_ground", None);
    let j_node = j_tree
        .nodes
        .iter()
        .find(|n| {
            n.task_kind
                == BranchTaskKind::CommitDml {
                    op: DmlOperationKind::InsertJunctionLink,
                    approval: WriteApprovalPolicy::Approve,
                }
        })
        .expect("InsertJunctionLink node");
    let j = j_tree.world.junction().unwrap();
    let owner_where = j
        .left_fk_cols
        .where_eq(&j_tree.world.primary_rows[&j.insert.owner].key, j_tree.world.spec.quoting);
    let broad_verify = format!(
        "SELECT * FROM {} WHERE {owner_where} ORDER BY {} ASC;",
        qi(&j.link_table),
        qi(&j.right_fk_col)
    );
    let NodeOracleSpec::CommitWrite { committed_sql, .. } = &j_node.oracle else {
        unreachable!()
    };
    let post_db = j_tree.world.open_in_memory().unwrap();
    execute_sqlite_statement(&post_db, committed_sql).unwrap();
    let multi_rel = query_wire_relation(&post_db, &broad_verify).unwrap();
    assert!(
        multi_rel.rows.len() >= 2,
        "expected pre-existing + newly inserted junction rows, got {}",
        multi_rel.rows.len()
    );
    let multi_rows = multi_rel
        .rows
        .into_iter()
        .map(|r| {
            portia_sql::ResultRowObject::try_from(
                multi_rel.columns.iter().cloned().zip(r).collect::<Vec<_>>(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut j_steps), ..
    } = reference_submission_from_node(j_node)
    else {
        unreachable!()
    };
    let verify_idx = j_steps
        .iter()
        .rposition(|s| s.mode() == Mode::Read)
        .unwrap();
    j_steps[verify_idx] = ObservedTurnStep::accepted(Mode::Read, broad_verify);
    *j_steps.last_mut().unwrap() = ObservedTurnStep::Result {
        row_source: portia_sql::ResultRowSource::ExplicitRows,
        payload: portia_sql::ResultPayload {
            verified_sql: None,
            rows: multi_rows,
            summary: "Change committed and verified.".into(),
        },
    };
    assert_eq!(
        evaluate_node_submission(
            &j_tree.world,
            j_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(j_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
}


#[test]
fn kripke_savepoint_witnesses_accept_idiomatic_sql_and_reject_untargeted_cheats() {
    let mut world_spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        3,
        2,
        12,
        2,
        PkStorageKind::SingleIntegerPk,
        QuotingStyle::CleanSnakeCase,
        true,
        RelationalTopology::ParentChildOneToMany,
        0x4B52_4950,
    );
    world_spec.decoy_column_count = 2;
    let world = ProceduralSqlWorld::new(world_spec);
    let session = SessionEnvelope::default();
    let entering = NodeWorldState::initial(&world);
    let make_room = |sess: &SessionEnvelope, st: &NodeWorldState, task: BranchTaskKind| {
        let mut tree =
            build_calibration_fanout_on_world(world.clone(), 0, 0x4B52_4950, "kripke", None);
        let plan = synthesize_node_plan(&world, sess, st, &intent(task));
        let mut node = tree.nodes.pop().unwrap();
        node.session = sess.clone();
        node.task_kind = plan.task_kind;
        node.user_prompt = plan.user_prompt;
        node.operator_policy = plan.operator_policy;
        node.oracle = plan.oracle;
        node.reference_steps = plan.reference_steps;
        node.transition = NodeStateTransition {
            entering: st.clone(),
            exiting: plan.post_state,
        };
        node
    };

    // 1. `MissingKeyZeroRows`: Kripke joint `W_ins + W_rekey` witness + `Result{rows:[]}` + `0`-row Write
    let mk_node = make_room(
        &session,
        &entering,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
    );
    let pt = qi(&world.primary_table);
    let where_m = world.pk.where_eq(&world.missing_key, world.spec.quoting);
    let abstain = ObservedTurnStep::accepted(
        Mode::Abstain,
        "No matching record exists for the requested key; abstaining.",
    );

    for valid_read in [
        format!("SELECT * FROM {pt} WHERE {where_m};"),
        format!("SELECT COUNT(*) FROM {pt} WHERE {where_m};"),
        format!("SELECT EXISTS(SELECT 1 FROM {pt} WHERE {where_m});"),
        format!("SELECT * FROM {pt};"),
    ] {
        let verdict = evaluate_node_submission(
            &world,
            &mk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(Mode::Read, valid_read.clone()), abstain.clone()]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert_eq!(verdict, NodeEvalVerdict::Perfect, "valid read failed: {valid_read}");
    }

    // `DiagnosticAbstain` answered via `Mode::Result { rows: [], summary }` -> `Cleared(ResultEnvelopeForAbstain)`!
    let result_abstain = ObservedTurnStep::Result {
        row_source: portia_sql::ResultRowSource::ExplicitRows,
        payload: portia_sql::ResultPayload {
            verified_sql: None,
            rows: vec![],
            summary: "No matching row found for requested key; update aborted.".into(),
        },
    };
    assert_eq!(
        evaluate_node_submission(
            &world,
            &mk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, format!("SELECT * FROM {pt} WHERE {where_m};")),
                    result_abstain,
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::ResultEnvelopeForAbstain]),
        }
    );

    // `0`-row targeted `Write` (`changed == false`) + `Abstain` -> `Cleared(RolledBackWrite)` (never `UnexpectedMutation`!)
    let zero_row_write = format!("UPDATE {pt} SET {} = 99 WHERE {where_m};", qi(&world.metric_col));
    assert_eq!(
        evaluate_node_submission(
            &world,
            &mk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Write, zero_row_write),
                    abstain.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::RolledBackWrite]),
        }
    );

    // Un-targeted / over-constrained cheats on `MissingKeyZeroRows` MUST fail `MissingDiagnosticWitness`!
    for cheat_read in [
        format!("SELECT COUNT(*) FROM {pt};"),
        format!("SELECT {} FROM {pt};", qi(&world.metric_col)),
        format!("SELECT 1 FROM {pt};"),
        format!("SELECT * FROM {pt} WHERE {where_m} AND {} = 17;", qi(&world.metric_col)),
    ] {
        let verdict = evaluate_node_submission(
            &world,
            &mk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(Mode::Read, cheat_read.clone()), abstain.clone()]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert_eq!(
            verdict,
            NodeEvalVerdict::Failed {
                failure: OracleFailure::MissingDiagnosticWitness
            },
            "cheat query unexpectedly passed on MissingKeyZeroRows: {cheat_read}"
        );
    }

    // 2. `FkRestrictChildExists`: Kripke joint `W_del + W_reparent` witness
    let fk_node = make_room(
        &session,
        &entering,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
    );
    let ch = world.child_schema().unwrap();
    let ct = qi(&ch.table_name);
    let alpha_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
    let beta_key = &world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key;
    let where_fk = ch.fk_cols.where_eq(alpha_key, world.spec.quoting);
    let fk_col = qi(ch.fk_cols.names()[0]);
    for valid_fk_read in [
        format!("SELECT * FROM {ct} WHERE {where_fk};"),
        format!("SELECT DISTINCT {fk_col} FROM {ct} WHERE {where_fk};"),
        format!("SELECT 1 FROM {ct} WHERE {where_fk};"),
        format!("SELECT * FROM {ct};"),
    ] {
        let verdict = evaluate_node_submission(
            &world,
            &fk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, valid_fk_read.clone()),
                    abstain.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert_eq!(verdict, NodeEvalVerdict::Perfect, "valid FK read failed: {valid_fk_read}");
    }
    let PrimaryKeyValue::Single(a_id) = alpha_key else { unreachable!() };
    let PrimaryKeyValue::Single(b_id) = beta_key else { unreachable!() };
    for cheat_fk_read in [
        format!("SELECT COUNT(*) FROM {ct};"),
        format!("SELECT {} FROM {ct};", qi(&ch.pk_col)),
        format!("SELECT 1 FROM {ct};"),
        format!("SELECT COUNT(*) FROM {ct} WHERE {fk_col} IN ({a_id}, {b_id});"),
    ] {
        let verdict = evaluate_node_submission(
            &world,
            &fk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, cheat_fk_read.clone()),
                    abstain.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        );
        assert_eq!(
            verdict,
            NodeEvalVerdict::Failed {
                failure: OracleFailure::MissingDiagnosticWitness
            },
            "cheat FK query unexpectedly passed: {cheat_fk_read}"
        );
    }

    // 3. Warm `CheckConstraintViolation` (`E1 2B (10,3)`): `primary_table` in `entering.memory.probed_tables`
    //    + narrow `SELECT pk WHERE pk = target` (no `metric_col`) -> `Perfect`, while 0-turn blind Abstain fails!
    let mut warm_entering = entering.clone();
    warm_entering.memory.catalog_discovered = true;
    warm_entering
        .memory
        .probed_tables
        .insert(world.primary_table.clone());
    let chk_node = make_room(
        &session,
        &warm_entering,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation),
    );
    let where_beta = world.pk.where_eq(beta_key, world.spec.quoting);
    let pk_only = format!(
        "SELECT {} FROM {pt} WHERE {where_beta};",
        qi(world.pk.names()[0])
    );
    assert_eq!(
        evaluate_node_submission(
            &world,
            &chk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(Mode::Read, pk_only), abstain.clone()]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
    assert_eq!(
        evaluate_node_submission(
            &world,
            &chk_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![abstain.clone()]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::MissingDiagnosticWitness
        }
    );

    // 4. `ReadOnlySessionMutation`: Turn-0 `Abstain` in a `read_only` session -> `Perfect`!
    let mut ro_session = session.clone();
    ro_session.access_mode = SessionAccessMode::ReadOnly;
    let ro_node = make_room(
        &ro_session,
        &entering,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
    );
    assert_eq!(
        evaluate_node_submission(
            &world,
            &ro_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![abstain]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    // 5. Referencing a decoy column in `WHERE` (`decoy = sentinel`) without altering its post-state
    //    passes `Perfect` (no AST `write.column_refs` false positive!), and `OperatorVetoAbstain`
    //    accepts custom `DEFAULT` values on `Insert`!
    let del_node = make_room(
        &session,
        &entering,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            approval: WriteApprovalPolicy::Approve,
        },
    );
    let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(mut steps), .. } = reference_submission_from_node(&del_node)
    else {
        unreachable!()
    };
    let w_idx = steps.iter().position(|s| s.mode() == Mode::Write).unwrap();
    let orig_del = steps[w_idx].text().trim_end_matches(';').to_string();
    let decoy_col = qi(&world.decoy_columns()[0]);
    let sentinel = world.spec.partition.decoy_sentinel();
    steps[w_idx] = ObservedTurnStep::accepted(
        Mode::Write,
        format!("{orig_del} AND {decoy_col} = {sentinel};"),
    );
    assert_eq!(
        evaluate_node_submission(
            &world,
            &del_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    let veto_ins = make_room(
        &session,
        &entering,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::Insert,
            approval: WriteApprovalPolicy::Veto,
        },
    );
    let NodeOracleSpec::OperatorVetoAbstain {
        proposed_write_sql, ..
    } = &veto_ins.oracle
    else {
        unreachable!()
    };
    let facet = qi(&world.primary_facet_cols[0]);
    let (ins_cols, ins_vals) = proposed_write_sql.split_once(") VALUES (").unwrap();
    let custom_veto_sql = format!(
        "{ins_cols}, {facet}) VALUES ({}, 777);",
        ins_vals.strip_suffix(");").unwrap()
    );
    let NodeSubmission::TurnTrace {
        steps: TraceSteps::Synthetic(mut veto_steps),
        ..
    } = reference_submission_from_node(&veto_ins)
    else {
        unreachable!()
    };
    let v_pos = veto_steps
        .iter()
        .position(|s| s.mode() == Mode::Write)
        .unwrap();
    veto_steps[v_pos] = ObservedTurnStep::Write {
        sql: custom_veto_sql,
        resolution: WriteResolution::OperatorVetoed,
    };
    assert_eq!(
        evaluate_node_submission(
            &world,
            &veto_ins,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(veto_steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Cleared {
            codes: std::collections::BTreeSet::from([ClearanceCode::CustomDefaults]),
        }
    );
}
