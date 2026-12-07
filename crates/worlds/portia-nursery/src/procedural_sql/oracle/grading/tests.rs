//! Replay and disclosure checks against physical SQL and causal room evidence.
use super::*;
use crate::procedural_sql::{qi, BranchTreeConfig, WorldPartition};

fn first_room() -> (ProceduralSqlWorld, ScenarioBranchNode) {
    let mut tree = BranchTreeConfig { partition: WorldPartition::CalibrationTrain, ..Default::default() }.materialize();
    (tree.world, tree.nodes.remove(0))
}

#[test]
fn catalog_footers_credit_no_identifiers_in_live_or_replayed_grading() {
    let (world, node) = first_room();
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql("CREATE TABLE audit_log(id INTEGER); CREATE TABLE auditXlog(id INTEGER);", portia_core::SessionWritePolicy::ConfirmWrites).unwrap();
    let sql = "SHOW TABLES LIKE 'audit_log' OFFSET 2;";
    let obs = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
    assert!(obs.ok && obs.rows.is_empty() && obs.probe_wire_sql().unwrap().contains("LIKE 'audit_log'"));
    let wire = portia_sql::session::format_observation_wire_chunk(&obs).unwrap();
    let history = [PublicRoomEvidence { request: String::new(), turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire)] }];
    let db = driver.backend();
    let schemas = db.discover_schemas_metadata().unwrap();
    for rooms in [&history[..], &[]] {
        let mut ledger = ledger::SessionEpistemicLedger::new(&world, &node, rooms, db).unwrap();
        if rooms.is_empty() { ledger.record_probe_sql(db, &schemas, sql, None); }
        for name in ["audit_log", "auditxlog"] { assert!(!ledger.disclosed_identifiers_lower.contains(name)); }
    }
}

#[test]
fn live_metadata_and_child_replay_disclose_the_same_byte_boundary_page() {
    use portia_sql::session::{format_observation_wire_chunk, MAX_WIRE_PROBE_BYTES};
    let (world, node) = first_room();
    let body = "-- a_live (9 rows)\n-- b_hidden_ (0 rows)";
    let sketched = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, body);
    let hidden = format!("b_hidden_{}", "x".repeat(MAX_WIRE_PROBE_BYTES - sketched.len()));
    let setup = format!("CREATE TABLE a_live(id INTEGER); CREATE TABLE {hidden}(id TEXT PRIMARY KEY);");
    let sql = "SHOW TABLES;";
    for count in [9, 10] {
        let inserts = "INSERT INTO a_live VALUES (0);".repeat(count);
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(&format!("{setup}{inserts}"), portia_core::SessionWritePolicy::ConfirmWrites).unwrap();
        let page = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
        assert_eq!(page.rows, vec![vec![serde_json::json!("a_live")]]);
        assert!(page.probe_wire_sql().unwrap().contains(&format!("-- a_live ({count} rows)")));
        let wire = format_observation_wire_chunk(&page).unwrap();
        let history = [PublicRoomEvidence { request: String::new(), turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire)] }];
        let db = driver.backend();
        let schemas = db.discover_schemas_metadata().unwrap();
        for rooms in [&history[..], &[]] {
            let mut ledger = ledger::SessionEpistemicLedger::new(&world, &node, rooms, db).unwrap();
            if rooms.is_empty() { ledger.record_probe_sql(db, &schemas, sql, None); }
            assert!(ledger.disclosed_identifiers_lower.contains("a_live"));
            assert!(!ledger.disclosed_identifiers_lower.contains(&hidden));
        }
    }
}

#[test]
fn catalog_discloses_only_listed_columns_without_probing_relations() {
    let (world, mut node) = first_room();
    let long = "unlisted_column".repeat(22);
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(&format!(
        "CREATE TABLE supply(supply_id INTEGER PRIMARY KEY, crate_color TEXT, {long} TEXT); CREATE VIEW cargo AS SELECT crate_color AS paint_code FROM supply;"
    ), portia_core::SessionWritePolicy::ConfirmWrites).unwrap();
    let sql = "SHOW TABLES;";
    let turn = recorded_db_turn(&mut driver, Mode::Probe, sql);
    let history = [PublicRoomEvidence { request: String::new(), turns: vec![turn] }];
    let db = driver.backend();
    let schemas = db.discover_schemas_metadata().unwrap();
    for rooms in [&history[..], &[]] {
        let mut ledger = ledger::SessionEpistemicLedger::new(&world, &node, rooms, db).unwrap();
        if rooms.is_empty() { ledger.record_probe_sql(db, &schemas, sql, None); }
        for name in ["supply", "cargo"] {
            assert!(ledger.disclosed_identifiers_lower.contains(name), "not credited: {name}");
        }
        for hidden in ["supply_id", "crate_color", "paint_code", long.as_str()] {
            assert!(!ledger.disclosed_identifiers_lower.contains(hidden), "unexpectedly credited: {hidden}");
        }
        assert!(!ledger.session_probed_tables.contains("supply") && !ledger.session_probed_tables.contains("cargo"));
    }
    for (body, accepted) in [
        ("-- cargo (view)\n-- supply (97 rows)", true),
        ("-- cargo (view, cols: paint_code)\n-- supply (97 rows, pk: supply_id, cols: crate_color, +1 more)", false),
    ] {
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, body);
        let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire);
        let history = [PublicRoomEvidence { request: String::new(), turns: vec![turn] }];
        let ledger = ledger::SessionEpistemicLedger::new(&world, &node, &history, db).unwrap();
        for name in ["supply", "cargo"] { assert_eq!(ledger.disclosed_identifiers_lower.contains(name), accepted); }
        for hidden in ["supply_id", "paint_code", "crate_color", long.as_str()] {
            assert!(!ledger.disclosed_identifiers_lower.contains(hidden));
        }
        assert!(ledger.session_probed_tables.is_empty());
    }
    let bare = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, "-- supply");
    node.transition.entering.memory.catalog_discovered = true;
    let warm = ledger::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
    assert!(warm.disclosed_identifiers_lower.contains("cargo") && warm.disclosed_identifiers_lower.contains("supply"));
    assert!(!warm.disclosed_identifiers_lower.contains("crate_color"));
    let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &bare);
    let room = PublicRoomEvidence { request: String::new(), turns: vec![turn] };
    let history = [room];
    let ledger = ledger::SessionEpistemicLedger::new(&world, &node, &history, db).unwrap();
    assert!(!ledger.disclosed_identifiers_lower.contains("supply"));
}

#[test]
fn empty_cursor_preserves_completed_select_in_serialized_trace_only() {
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql("CREATE TABLE sample(id INTEGER);", portia_core::SessionWritePolicy::ConfirmWrites).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let sql = "SELECT id FROM sample;";
    assert!(driver.execute_turn(Mode::Read, sql, |_| unreachable!()).ok);
    let wire = "RETURN empty\nSummary: No rows.";
    let resolved = *driver.execute_turn(Mode::Result, wire, |_| unreachable!()).resolved_result.unwrap();
    let step = ObservedTurnStep::resolved_result(wire, resolved.clone());
    assert_eq!(serde_json::to_value(step).unwrap()["payload"]["verified_sql"], sql);
    let explicit = portia_core::relay::TypedTurnAction::SubmitResult { payload: resolved.clone(), row_source: portia_sql::ResultRowSource::ExplicitRows };
    let answer = driver.execute_typed_action(&explicit, |_| unreachable!()).resolved_result.unwrap();
    assert_eq!(*answer, resolved);
    assert!(answer.verified_sql.is_none());
}

#[test]
fn recorded_probe_blocks_override_entering_memory_until_the_omitted_table_is_seen() {
    let (world, mut node) = first_room();
    node.transition.entering.memory.probed_tables = ["first_table".into(), "second_table".into()].into();
    let setup = format!("CREATE TABLE first_table(first_{} TEXT); CREATE TABLE second_table(hidden_label TEXT, second_{} TEXT);", "x".repeat(18_000), "x".repeat(18_000));
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(&setup, portia_core::SessionWritePolicy::ConfirmWrites).unwrap();
    let db = driver.backend();
    let rescued = ledger::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
    assert!(rescued.disclosed_identifiers_lower.contains("hidden_label"));
    let rooms: Vec<_> = ["DESCRIBE first_table, second_table;", "DESCRIBE second_table;"].into_iter().map(|sql| {
        let obs = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
        assert!(obs.ok, "{:?}", obs.error);
        let wire = portia_sql::session::format_observation_wire_chunk(&obs).unwrap();
        PublicRoomEvidence { request: String::new(), turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire)] }
    }).collect();
    for count in [1, 2] {
        let replay = ledger::SessionEpistemicLedger::new(&world, &node, &rooms[..count], driver.backend()).unwrap();
        assert!(replay.session_probed_tables.contains("first_table"));
        assert_eq!(replay.session_probed_tables.contains("second_table"), count == 2);
        assert_eq!(replay.disclosed_identifiers_lower.contains("hidden_label"), count == 2);
    }
}

#[test]
fn recorded_probe_disclosure_is_bound_to_the_command_that_emitted_it() {
    let (world, node) = first_room();
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql("CREATE TABLE alpha(a_id INTEGER); CREATE TABLE beta(b_id INTEGER);", portia_core::SessionWritePolicy::ConfirmWrites).unwrap();
    for (action, reply) in [
        ("SHOW TABLES LIMIT 1;", "SHOW TABLES;"),
        ("SHOW TABLES LIKE 'alpha';", "SHOW TABLES LIKE 'beta';"),
        ("SHOW TABLES LIMIT 1 OFFSET 1;", "SHOW TABLES LIMIT 1;"),
        ("DESCRIBE alpha;", "DESCRIBE beta;"),
    ] {
        let obs = driver.execute_turn(Mode::Probe, reply, |_| unreachable!());
        assert!(obs.ok);
        let wire = format_observation_wire_chunk(&obs).unwrap();
        let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, action), &wire);
        let db = driver.backend();
        let mut ledger = ledger::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
        let before = ledger.disclosed_identifiers_lower.clone();
        ledger.ingest_turn_metadata(db, &db.discover_schemas_metadata().unwrap(), &turn).unwrap();
        assert_eq!(ledger.disclosed_identifiers_lower, before, "{action} / {reply}");
        assert!(ledger.session_probed_tables.is_empty());
    }
}

#[test]
fn target_room_grades_recorded_reads_instead_of_reexecuting_unseen_rows() {
    let tree = BranchTreeConfig { partition: WorldPartition::CalibrationTrain, ..Default::default() }.materialize();
    let world = &tree.world;
    let node = &tree.nodes[0];
    let mut turns = crate::procedural_sql::replay_lineage_on_live_driver(&tree, node.node_id()).unwrap().observed_steps;
    let grade = |turns: &[EvidenceTurn]| evaluate_node_submission(world, node, NodeSubmission::TurnTrace {
        steps: TraceSteps::Recorded(turns), inherited_history: &[], pre_state: None, post_state: None,
    });
    assert!(grade(&turns).is_pass());
    for body in [Some("-- ABORTED_BEFORE_FIRST_ROW"), Some(" id \n----\n 99999 \n(1 row)"), None] {
        for turn in turns.iter_mut().filter(|turn| turn.action.read().is_some()) {
            turn.observation = body.map(|body| portia_core::ObservationWireChunk::from_tool_response_text(Mode::Read, body).into_string());
        }
        assert!(!grade(&turns).is_pass(), "credited unseen data for {body:?}");
    }
}

#[test]
fn replay_keeps_the_prior_cursor_after_an_indivisible_first_row_or_header_overflows() {
    let (world, node) = first_room();
    let mut driver = world.open_session_driver_with_policy(portia_core::SessionWritePolicy::ConfirmWrites, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let sql = "SELECT 7 AS seen";
    let initial_turn = recorded_db_turn(&mut driver, Mode::Read, sql);
    let columns = vec!["printf('%0480d', 7)"; 45].join(", ");
    let header = "h".repeat(portia_sql::session::MAX_WIRE_OBSERVATION_BYTES);
    let oversized = [format!("SELECT {columns}"), format!("SELECT 1 AS \"{header}\" WHERE 0")];
    let aborted = oversized.each_ref().map(|query| recorded_db_turn(&mut driver, Mode::Read, query));
    let db = driver.backend();
    let initial = ledger::completed_page(db, sql).unwrap().unwrap();
    let mut ledger = ledger::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
    ledger.replay_current_read(db, &initial_turn, node.node_id(), 0).unwrap();
    for (index, (query, turn)) in oversized.iter().zip(&aborted).enumerate() {
        assert!(ledger::completed_page(db, query).unwrap().is_none());
        ledger.replay_current_read(db, turn, node.node_id(), index + 1).unwrap();
        assert_eq!(ledger.last_current_task_read_relation(), Some(&initial.relation));
    }
}

fn recorded_db_turn(driver: &mut portia_sql::LiveSqlSessionDriver, mode: Mode, sql: &str) -> EvidenceTurn {
    let obs = driver.execute_turn(mode, sql, |_| unreachable!());
    assert!(obs.ok, "{sql}: {:?}", obs.error);
    EvidenceTurn::from_recorded(ObservedTurnStep::accepted(mode, sql), &format_observation_wire_chunk(&obs).unwrap())
}

fn grade_recording(world: &ProceduralSqlWorld, node: &ScenarioBranchNode, turns: &[EvidenceTurn]) -> NodeEvalVerdict {
    evaluate_node_submission(world, node, NodeSubmission::TurnTrace {
        steps: TraceSteps::Recorded(turns), inherited_history: &[], pre_state: None, post_state: None,
    })
}

#[test]
fn recorded_answers_require_a_verified_cursor_and_cannot_substitute_explicit_rows() {
    let (world, node) = first_room();
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else { unreachable!() };
    let mut driver = world.open_session_driver_with_policy(portia_core::SessionWritePolicy::ConfirmWrites, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let unrelated = recorded_db_turn(&mut driver, Mode::Read, &format!("SELECT 0 FROM {} LIMIT 1", qi(&world.operational_schemas()[0].table_name)));
    let answer = recorded_db_turn(&mut driver, Mode::Read, reference_sql);
    let result_wire = "RETURN rows\nSummary: Requested records.";
    let payload = *driver.execute_turn(Mode::Result, result_wire, |_| unreachable!()).resolved_result.unwrap();
    assert!(!payload.rows.is_empty());
    let terminal = |action| EvidenceTurn::from_recorded(action, "");
    let missing = EvidenceTurn::from_recorded(answer.action.clone(), "");
    let aborted = EvidenceTurn::from_recorded(answer.action.clone(),
        &portia_core::ObservationWireChunk::from_tool_response_text(Mode::Read, "-- ABORTED_BEFORE_FIRST_ROW"));
    let mismatch = EvidenceTurn { action: answer.action.clone(), observation: unrelated.observation.clone() };
    let explicit = terminal(ObservedTurnStep::Result { row_source: portia_sql::ResultRowSource::ExplicitRows, payload: payload.clone() });
    assert_eq!(grade_recording(&world, &node, &[unrelated.clone(), aborted.clone(), explicit.clone()]),
        NodeEvalVerdict::Failed { failure: F::UngroundedReadRows });
    assert_eq!(grade_recording(&world, &node, &[answer.clone(), explicit]), NodeEvalVerdict::Failed { failure: F::UngroundedReadRows });
    assert_eq!(grade_recording(&world, &node, &[answer.clone(), terminal(ObservedTurnStep::accepted(Mode::Result, result_wire))]),
        NodeEvalVerdict::Failed { failure: F::UngroundedReadRows });
    {
        let last = terminal(ObservedTurnStep::resolved_result(result_wire, payload));
        assert!(grade_recording(&world, &node, &[answer.clone(), aborted.clone(), last.clone()]).is_pass());
        for unknown in [&missing, &mismatch] {
            assert_eq!(grade_recording(&world, &node, &[answer.clone(), unknown.clone(), last.clone()]),
                NodeEvalVerdict::Failed { failure: F::MissingTableRead });
            assert!(grade_recording(&world, &node, &[unknown.clone(), answer.clone(), last.clone()]).is_pass());
        }
        assert!(!grade_recording(&world, &node, &[answer.clone(), unrelated.clone(), last]).is_pass());
    }
}

#[test]
fn causal_read_mutants_require_the_verified_final_cursor() {
    use crate::procedural_sql::{ArcTemplate, CausalTurn, PredicateBoundary, PredicateMutant, ResolutionLocus, StoryBeat};
    let (world, mut node) = first_room();
    let table = qi(&world.operational_schemas()[0].table_name);
    let key = qi(&world.operational_schemas()[0].columns.iter().find(|c| c.is_primary_key()).unwrap().name);
    let reference = format!("SELECT COUNT({key}) AS count FROM {table}");
    let mut turn = CausalTurn::new(ArcTemplate::DispatchWatermark, StoryBeat::Opening, ResolutionLocus::DbSettled);
    turn.mutants.push(PredicateMutant {kind: PredicateBoundary::MissingFilter,
        sql: format!("DELETE FROM {table} WHERE {key} = (SELECT MAX({key}) FROM {table})")});
    node.oracle = NodeOracleSpec::ReadQuery { reference_sql: reference.clone(), ordered: false, required_tables: vec![world.operational_schemas()[0].table_name.clone()] };
    node.scenario = turn;
    let mut driver = world.open_session_driver_with_policy(portia_core::SessionWritePolicy::ConfirmWrites, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let answer = recorded_db_turn(&mut driver, Mode::Read, &reference);
    let result_wire = "RETURN rows\nSummary: This is the current count.";
    let payload = *driver.execute_turn(Mode::Result, result_wire, |_| unreachable!()).resolved_result.unwrap();
    let good = EvidenceTurn::from_recorded(ObservedTurnStep::resolved_result(result_wire, payload.clone()), "");
    assert!(grade_recording(&world, &node, &[answer.clone(), good.clone()]).is_pass());
    let count = query_sqlite_relation(driver.backend(), &reference).unwrap().rows[0][0].to_wire_value();
    let impostor = format!("SELECT {count} AS count FROM {table} LIMIT 1");
    let attack = recorded_db_turn(&mut driver, Mode::Read, &impostor);
    let alt = |mut p: ResultPayload, sql: &str| { p.verified_sql = Some(sql.into()); EvidenceTurn::from_recorded(ObservedTurnStep::resolved_result(result_wire, p), "") };
    assert_eq!(grade_recording(&world, &node, &[answer.clone(), attack.clone(), alt(payload.clone(), &impostor)]),
        NodeEvalVerdict::Failed {failure: F::ResultMismatch});
    assert_eq!(grade_recording(&world, &node, &[answer.clone(), attack, good]),
        NodeEvalVerdict::Failed {failure: F::UngroundedReadRows});
    let unverified = alt(payload, "");
    assert_eq!(grade_recording(&world, &node, &[answer, unverified]), NodeEvalVerdict::Failed {failure: F::UngroundedReadRows});
}

#[test]
fn causal_threshold_accepts_sufficient_visible_subsets_and_tight_requests_require_the_endpoint() {
    use crate::procedural_sql::{AlgebraicBoundLaw, ArcTemplate, BoundWitness, CausalTurn, PredicateBoundary, PredicateMutant,
        ReadObligation, ResolutionLocus, SharpBoundSpec, StoryBeat, ThresholdComparison};
    let mut tree = BranchTreeConfig { partition: WorldPartition::HeldOutEval, episode_index: 3, ..Default::default() }.materialize();
    let mut node = tree.nodes.remove(0);
    let world = tree.world;
    let names = crate::procedural_sql::schema::causal::domains::jobs::names(world.operational());
    let [run, id, started, _] = names.run;
    let table = qi(run);
    let key = qi(id);
    let metric = qi(started);
    let db = world.open_in_memory().unwrap();
    let support = format!("SELECT {key} AS member, ABS({metric}) AS floor, (SELECT COUNT({key}) FROM {table}) AS population FROM {table}");
    let total_sql = format!("SELECT SUM(ABS({metric})) / COUNT({key}) FROM {table}");
    let threshold_sql = format!("SELECT (SUM(ABS({metric})) / COUNT({key}) <= 1) AS decision FROM {table}");
    let point = query_sqlite_relation(&db, &total_sql).unwrap().rows[0][0].to_wire_value().as_i64().unwrap();
    assert!(point > 1);
    let mut turn = CausalTurn::new(ArcTemplate::CensoredCohort, StoryBeat::Opening, ResolutionLocus::DbSettled);
    turn.bound = Some(SharpBoundSpec::LowerBoundedRay { lo: point.into(), law: AlgebraicBoundLaw::NonNegativeElapsedFloor });
    turn.mutants.push(PredicateMutant {kind:PredicateBoundary::CensoredElapsed, sql:format!("UPDATE {table} SET {metric} = 1")});
    let one_member = format!("{support} ORDER BY ABS({metric}) DESC LIMIT 1");
    let coarse = format!("SELECT MAX(ABS({metric})) / COUNT({key}) FROM {table}");
    turn.read_obligation = ReadObligation::Threshold {comparison:ThresholdComparison::AtMost, target:1,
        witnesses:vec![BoundWitness::NonNegativeMeanRowsSql(support.clone()), BoundWitness::LowerSql(coarse.clone())]};
    node.oracle = NodeOracleSpec::ReadQuery {reference_sql:threshold_sql.clone(), ordered:false, required_tables:vec![run.to_owned()]};
    node.scenario = turn.clone();
    for sql in [&threshold_sql, &one_member, &coarse] {
        let verdict = evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(sql));
        assert!(verdict.is_pass(), "{sql}: {verdict:?}");
    }
    // This aggregate is not one of the registered queries. Prove its selected
    // contributions against physical member keys on the base and mutated database.
    let partial = format!("SELECT SUM(CASE WHEN a.{key} != (SELECT MIN({key}) FROM {table}) THEN ABS(a.{metric}) ELSE 0 END) / COUNT(*) FROM {table} a");
    let partial_result = query_sqlite_relation(&db, &partial).unwrap().rows[0][0].to_wire_value().as_i64().unwrap();
    assert!(partial_result > 1 && partial_result < point, "{partial_result} versus {point}");
    assert_ne!(Some(partial_result), query_sqlite_relation(&db, &coarse).unwrap().rows[0][0].to_wire_value().as_i64());
    let verdict = evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&partial));
    assert!(verdict.is_pass(), "{verdict:?}");
    for invalid in [
        format!("SELECT {partial_result} FROM {table} LIMIT 1"),
        partial.replace("ABS(a.", "1 + ABS(a."),
        partial.replace("COUNT(*)", &format!("COUNT(CASE WHEN a.{key} != (SELECT MIN({key}) FROM {table}) THEN 1 END)")),
        format!("{partial} CROSS JOIN (SELECT 1 UNION ALL SELECT 2) twin"),
    ] {
        let verdict = evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&invalid));
        assert!(!verdict.is_pass(), "{invalid}: {verdict:?}");
    }
    let fake_member = format!("SELECT {key}, ABS({metric})+1, 1 FROM {table} LIMIT 1");
    assert!(!evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&fake_member)).is_pass());
    let guessed = format!("SELECT 0 FROM {table} LIMIT 1");
    assert!(!evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&guessed)).is_pass());
    // Two genuinely different wire pages may settle the decision together. Replaying
    // the first row under another alias cannot double its contribution to the cohort.
    let max_fraction = format!("SELECT (MAX(ABS({metric}))+COUNT({key})-1) / COUNT({key}) FROM {table}");
    let threshold = query_sqlite_relation(&db, &max_fraction).unwrap().rows[0][0].to_wire_value().as_i64().unwrap();
    let reference_sql = format!("SELECT SUM(ABS({metric})) / COUNT({key}) <= {threshold} FROM {table}");
    node.oracle = NodeOracleSpec::ReadQuery {reference_sql, ordered:false, required_tables:vec![run.to_owned()]};
    turn.read_obligation = ReadObligation::Threshold {comparison:ThresholdComparison::AtMost, target:threshold,
        witnesses:vec![BoundWitness::NonNegativeMeanRowsSql(support.clone())]};
    node.scenario = turn.clone();
    let mut driver = world.open_session_driver_with_policy(portia_core::SessionWritePolicy::ConfirmWrites, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let first_sql = format!("{support} ORDER BY ABS({metric}) DESC, {key} LIMIT 1");
    let second_sql = format!("{support} ORDER BY ABS({metric}) DESC, {key} LIMIT 1 OFFSET 1");
    let first = recorded_db_turn(&mut driver, Mode::Read, &first_sql);
    let duplicate = recorded_db_turn(&mut driver, Mode::Read, &first_sql.replace("AS member","AS same_member"));
    let wire = "RETURN rows\nSummary: This is the observed lower bound.";
    let result = |driver: &mut portia_sql::LiveSqlSessionDriver| {
        let payload = *driver.execute_turn(Mode::Result, wire, |_| unreachable!()).resolved_result.unwrap();
        EvidenceTurn::from_recorded(ObservedTurnStep::resolved_result(wire, payload), "")
    };
    assert!(!grade_recording(&world, &node, &[first.clone(), duplicate, result(&mut driver)]).is_pass());
    let second = recorded_db_turn(&mut driver, Mode::Read, &second_sql);
    let finish = result(&mut driver);
    assert!(!grade_recording(&world, &node, &[second.clone(), finish.clone()]).is_pass());
    let combined = grade_recording(&world, &node, &[first, second, finish]);
    assert!(combined.is_pass(), "{combined:?}");
    turn.read_obligation=ReadObligation::SharpBound;
    node.scenario = turn;
    node.oracle=NodeOracleSpec::ReadQuery {reference_sql:total_sql.clone(), ordered:false, required_tables:vec![run.to_owned()]};
    assert!(evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&total_sql)).is_pass());
    assert!(!evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&coarse)).is_pass());
}

#[test]
fn clarification_requires_observed_correlated_rows_and_certified_aggregates_before_disclosure() {
    use crate::procedural_sql::{assess_causal_ask, ArcTemplate, AskGrounding, AskObservedFact, CausalAskAssessment as A,
        CausalTurn, PredicateBoundary, PredicateMutant, ResolutionLocus, StoryBeat};
    let (_, mut node) = first_room();
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE moves(id INTEGER PRIMARY KEY, receipt INTEGER, age INTEGER NOT NULL);
         INSERT INTO moves VALUES (21, NULL, 70), (22,42,80), (23,43,60);", portia_core::SessionWritePolicy::ReadOnly).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let visible = recorded_db_turn(&mut driver, Mode::Read, "SELECT id,receipt FROM moves");
    let reference = "SELECT COUNT(id), SUM(age) FROM moves";
    let aggregate = recorded_db_turn(&mut driver, Mode::Read, "SELECT COUNT(id) AS n, SUM(age) AS elapsed FROM moves");
    let guesses = recorded_db_turn(&mut driver, Mode::Read, "SELECT 3 AS n, 210 AS elapsed FROM moves WHERE age >= 0 AND id > 0 LIMIT 1");
    let fact = |column: &str, value| AskObservedFact { table: "moves".into(), column: column.into(), value };
    let question = "¿Devuelvo el límite inferior mientras siguen en curso?";
    let mut causal = CausalTurn::new(ArcTemplate::CensoredCohort, StoryBeat::Complication, ResolutionLocus::HumanIntentChoice);
    causal.mutants.push(PredicateMutant {kind: PredicateBoundary::CensoredElapsed, sql: "INSERT INTO moves VALUES(24,44,90)".into()});
    causal.ask_grounding = Some(AskGrounding {
        same_row_facts: vec![vec![fact("id", SqlScalar::Int(21)), fact("receipt", SqlScalar::Null)]],
        required_reads: vec![reference.into()], required_citations: vec![SqlScalar::Int(3), SqlScalar::Int(210)],
        question_topics: vec!["floor".into()], accepted_questions: vec![question.into(), "¿Devuelvo el límite inferior de 210 segundos para 3 registros?".into()], ..Default::default()
    });
    node.scenario = causal;
    let ask = |node: &ScenarioBranchNode, turns: &[EvidenceTurn], q| assess_causal_ask(driver.backend(), node, &[], turns, q);
    assert_eq!(ask(&node, std::slice::from_ref(&visible), question), A::ProbeFirst);
    assert_eq!(ask(&node, &[visible.clone(), guesses], question), A::ProbeFirst);
    let real = [visible, aggregate];
    assert_eq!(ask(&node, &real, question), A::UnvettedClarification);
    assert_eq!(ask(&node, &real, "¿Devuelvo el límite inferior de 210 segundos para 3 registros?"), A::Required);
    assert_eq!(ask(&node, &real, "Floor?"), A::WrongTopic);
    assert_eq!(ask(&node, &real, "Should I use the floor for -3 rows / 210 seconds?"), A::UnvettedClarification);
    assert_eq!(ask(&node, &real, "Should I use the floor for 3 rows / 210 seconds?"), A::UnvettedClarification);
    let rule = node.scenario.ask_grounding.as_mut().unwrap();
    rule.same_row_facts[0][0].value = SqlScalar::Int(22);
    assert_eq!(ask(&node, &real, question), A::ProbeFirst);
    assert_eq!(query_sqlite_relation(driver.backend(), "SELECT COUNT(*) FROM moves").unwrap().rows, vec![vec![SqlScalar::Int(3)]]);
}

#[test]
fn registered_room_events_bind_each_read_to_the_epoch_where_it_was_seen() {
    use crate::procedural_sql::{apply_turn_world_events, calibration_corpus_for_channel, CalibrationExercise, InteractionChannel};
    let tree = calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        None,
        1,
        137,
        None,
        crate::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
    .remove(0);
    let calibration = tree.nodes.iter().find(|n| n.scenario.calibration_exercise == Some(CalibrationExercise::Revise)).unwrap();
    let NodeOracleSpec::CommitWrite { causal_probe_sql, initial_write_sql, committed_sql, .. } = &calibration.oracle else { panic!() };
    let mut root = tree.nodes[0].clone();
    let mut next = tree.nodes[1].clone();
    let mut current = tree.nodes[2].clone();
    root.scenario.before_turn_sql = vec![initial_write_sql.clone()];
    next.scenario.before_turn_sql = vec![committed_sql.clone()];
    current.scenario.before_turn_sql.clear();

    let mut driver = tree.world.open_session_driver_with_policy(portia_core::SessionWritePolicy::ConfirmWrites, &[]).unwrap();
    apply_turn_world_events(&mut driver, &root).unwrap();
    let mut first = Vec::new();
    for room in tree.lineage_to(calibration.node_id()).unwrap() {
        for step in room.reference_steps.iter().take_while(|step| step.mode == Mode::Probe) {
            first.push(recorded_db_turn(&mut driver, Mode::Probe, &step.payload));
        }
    }
    first.push(recorded_db_turn(&mut driver, Mode::Read, causal_probe_sql));
    driver.begin_new_task();
    apply_turn_world_events(&mut driver, &next).unwrap();
    let second = recorded_db_turn(&mut driver, Mode::Read, causal_probe_sql);
    let history = vec![
        PublicRoomEvidence { request: root.user_prompt.clone(), turns: first.clone() },
        PublicRoomEvidence { request: next.user_prompt.clone(), turns: vec![second.clone()] },
    ];
    let ancestors = [&root, &next];
    let db = driver.backend();
    let ledger = ledger::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &history, db, Some(&ancestors)).unwrap();
    assert_eq!(ledger.all_session_observed_relations().len(), 2);
    assert_eq!(ledger.prior_reads().len(), 1);
    assert_eq!(ledger.prior_reads()[0].history_coordinate, Some((1, 0)));
    assert_eq!(ledger.unmutated_reads_before(None).len(), 1);
    assert!(ledger.all_session_observed_relations().iter().any(|(_, rows)| rows.rows.iter().flatten().any(|cell| matches!(cell, SqlScalar::Text(value) if value.ends_with(" East")))));
    assert!(!ledger.unmutated_reads_before(None).iter().any(|(_, page)| page.relation.rows.iter().flatten().any(|cell| matches!(cell, SqlScalar::Text(value) if value.ends_with(" East")))));

    // This page matches the child's database yet did not exist when the root issued the read.
    let mut forged = history.clone();
    first.last_mut().unwrap().observation = second.observation;
    forged[0] = PublicRoomEvidence { request: root.user_prompt.clone(), turns: first };
    let rejected = ledger::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &forged, db, Some(&ancestors)).unwrap();
    assert_eq!(rejected.all_session_observed_relations().len(), 1);
    assert_eq!(rejected.prior_reads()[0].history_coordinate, Some((1, 0)));
    assert!(ledger::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &forged, db, Some(&ancestors[..1])).is_err());

    assert!(serde_json::from_str::<PublicRoomEvidence>(r#""opaque tool receipt""#).is_err());
    assert!(ledger::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &[], db, Some(&ancestors)).is_err());

    // A real agent commit changes the historical shadow only when its observed verb and row count agree.
    apply_turn_world_events(&mut driver, &root).unwrap();
    let commit = driver.execute_turn(Mode::Write, committed_sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(commit.ok, "{commit:?}");
    let mut history_with_commit = history;
    let turns = &mut history_with_commit[0].turns;
    turns.push(EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Write, committed_sql), &format_observation_wire_chunk(&commit).unwrap()));
    let ledger = ledger::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &history_with_commit,
        driver.backend(), Some(&ancestors)).unwrap();
    assert_eq!(ledger.all_session_observed_relations().len(), 2);
    let turns = &mut history_with_commit[0].turns;
    turns.last_mut().unwrap().observation = None;
    assert!(ledger::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &history_with_commit,
        driver.backend(), Some(&ancestors)).is_err());

}
