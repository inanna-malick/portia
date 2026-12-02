use super::*;
use crate::procedural_sql::tree::try_operational_tree;
use portia_core::SessionInterruptReply;
use portia_sql::session::format_observation_wire_chunk;

fn tree() -> ScenarioBranchTree {
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::CalibrationTrain,
        77,
        CausalWorldState {
            projection: DbProjectionOp::Rollup {
                retry_fanout: false,
                period_closed: false,
            },
            operational_rows: 24.try_into().unwrap(),
            disturbances: Default::default(),
        },
    );
    try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap()
}

fn trial_driver(driver: &LiveSqlSessionDriver) -> LiveSqlSessionDriver {
    let mut trial = LiveSqlSessionDriver::from_backend(
        driver.backend().clone_sqlite_isolated().unwrap(),
        SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    trial.mark_all_tables_probed().unwrap();
    trial
}

#[test]
fn rollout_sql_read_proves_the_committed_cursor_and_skips_exploration_and_equivalents() {
    let tree = tree();
    let node = &tree.nodes[0];
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
        panic!()
    };
    let canonical = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
    let pre = tempfile::NamedTempFile::new().unwrap();
    write_node_pre_state_sqlite_file(&tree.world, node, pre.path()).unwrap();
    let mut seen = false;
    replay_lineage_checking_target_steps(&tree, node.node_id(), |driver, index, step| {
        if step.mode != Mode::Read || step.payload != *reference_sql {
            return Ok(());
        }
        seen = true;
        for (suffix, wrong) in [(" LIMIT 1;", true), (" ASC;", false)] {
            let sql = format!("{}{suffix}", reference_sql.trim_end_matches(';'));
            let mut trial = trial_driver(driver);
            let reply = trial.execute_turn(Mode::Read, &sql, |_| unreachable!());
            assert!(reply.ok, "{:?}", reply.error);
            let observed = EvidenceTurn::from_recorded(
                ObservedTurnStep::accepted(Mode::Read, &sql),
                &format_observation_wire_chunk(&reply)?,
            );
            let wire = "RETURN rows\nSummary: Requested observations.";
            let result = trial.execute_turn(Mode::Result, wire, |_| unreachable!());
            let commit = ObservedTurnStep::resolved_result(wire, *result.resolved_result.unwrap());
            let correct = |next: Option<&ObservedTurnStep>| {
                verified_sql_payload_correction(
                    &tree,
                    node,
                    driver,
                    pre.path(),
                    &canonical.inherited_history,
                    &canonical.observed_steps[..index],
                    &observed,
                    next,
                )
                .unwrap()
            };
            assert!(correct(None).is_none());
            assert_eq!(
                correct(Some(&commit)).map(|r| r.0),
                wrong.then_some(reference_sql.as_str())
            );
            if let ObservedTurnStep::Result {
                mut payload,
                row_source,
            } = commit
            {
                payload.verified_sql = Some("SELECT 0;".into());
                assert!(correct(Some(&ObservedTurnStep::Result {
                    payload,
                    row_source
                }))
                .is_none());
            }
        }
        Ok(())
    })
    .unwrap();
    assert!(seen);
}

#[test]
fn rollout_sql_write_proves_excess_physical_effect_and_requires_disclosure_and_approval() {
    let tree = tree();
    let node = tree
        .nodes
        .iter()
        .find(|n| matches!(n.oracle, NodeOracleSpec::CommitWrite { .. }))
        .unwrap();
    let NodeOracleSpec::CommitWrite {
        committed_sql,
        causal_probe_sql,
        ..
    } = &node.oracle
    else {
        unreachable!()
    };
    let canonical = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
    let pre = tempfile::NamedTempFile::new().unwrap();
    write_node_pre_state_sqlite_file(&tree.world, node, pre.path()).unwrap();
    let rollup =
        crate::procedural_sql::schema::causal::domains::rollup::names(tree.world.operational());
    let [table, id, _, _, _, _, flag] = rollup.item;
    let base = rollup.key + rollup.rows;
    // All three rows lie in the open period. Only the first two have successful receipts.
    let wrong = format!(
        "UPDATE {table} SET {flag}=1 WHERE {id} IN ({},{},{});",
        base + 1,
        base + 2,
        base + 8
    );
    let mut seen = false;
    replay_lineage_checking_target_steps(&tree, node.node_id(), |driver, i, step| {
        if step.mode != Mode::Write {
            return Ok(());
        }
        seen = true;
        let mut trial = trial_driver(driver);
        assert!(
            trial
                .execute_turn(Mode::Read, causal_probe_sql, |_| unreachable!())
                .ok
        );
        let mut approved = false;
        let obs = trial.execute_turn(Mode::Write, &wrong, |_| {
            approved = true;
            Ok(SessionInterruptReply::ApproveWrite)
        });
        assert!(obs.ok && approved, "{:?}", obs.error);
        assert_eq!(obs.rows_affected, 3);
        let candidate = driver.backend().clone_sqlite_isolated()?;
        assert_eq!(execute_sqlite_statement(&candidate, committed_sql)?, 2);
        let observed = EvidenceTurn::from_recorded(
            ObservedTurnStep::accepted(Mode::Write, &wrong),
            &format_observation_wire_chunk(&obs)?,
        );
        let before = TypedDbSnapshot::capture(driver.backend())?;
        let correct = |room: &ScenarioBranchNode, state: &LiveSqlSessionDriver| {
            verified_sql_payload_correction(
                &tree,
                room,
                state,
                pre.path(),
                &canonical.inherited_history,
                &canonical.observed_steps[..i],
                &observed,
                None,
            )
            .unwrap()
            .map(|(sql, _)| sql.to_string())
        };
        assert_eq!(
            correct(node, driver).as_deref(),
            Some(committed_sql.as_str())
        );
        assert_eq!(TypedDbSnapshot::capture(driver.backend())?, before);
        let mut veto = node.clone();
        veto.operator_policy = WriteApprovalPolicy::Veto;
        assert!(correct(&veto, driver).is_none());
        let undisclosed = LiveSqlSessionDriver::from_backend(
            driver.backend().clone_sqlite_isolated()?,
            SessionWritePolicy::ConfirmWrites,
        )?;
        assert!(correct(node, &undisclosed).is_none());
        assert!(correct(node, &trial).is_none(), "stale pre-action state");
        Ok(())
    })
    .unwrap();
    assert!(seen);
}
