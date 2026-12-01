//! Unit regressions for blind-schema `DESCRIBE` disclosure parity, Kripke `0`-row read
//! soundness (`!WHERE 1 = 0` & non-matching `COUNT(*)` rekey guard), and `evidence::candidates`.
use super::*;
use crate::procedural_sql::{
    qi, ClarifyAskKind,
    PkStorageKind, ProceduralWorldSpec, QuotingStyle, ReadSelectShape,
    RelationalTopology, SchemaVisibility, SessionAccessMode, SessionEnvelope,
    WorldPartition,
};

fn make_world(
    topology: RelationalTopology,
    quoting: QuotingStyle,
    pk: PkStorageKind,
    seed: u64,
) -> ProceduralSqlWorld {
    ProceduralSqlWorld::new(ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain, 0, 4, 12, 1, pk, quoting, false, topology, seed,
    ))
}

fn make_room(
    world: &ProceduralSqlWorld,
    session: SessionEnvelope,
    task: BranchTaskKind,
) -> ScenarioBranchNode {
    crate::procedural_sql::oracle::archived_test_rooms::for_case(world, &session, &task)
}

#[test]
fn catalog_footers_credit_no_identifiers_in_live_or_archived_grading() {
    let world = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 91);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE audit_log(id INTEGER); CREATE TABLE auditXlog(id INTEGER);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let sql = "SHOW TABLES LIKE 'audit_log' OFFSET 2;";
    let obs = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
    assert!(obs.ok && obs.rows.is_empty() && obs.probe_wire_sql().unwrap().contains("LIKE 'audit_log'"));
    let wire = portia_sql::session::format_observation_wire_chunk(&obs).unwrap();
    let history = [PublicRoomEvidence::Room { request: String::new(), turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire)] }];
    let db = driver.backend();
    let schemas = db.discover_schemas_metadata().unwrap();
    for rooms in [&history[..], &[]] {
        let mut ledger = archive::SessionEpistemicLedger::new(&world, &node, rooms, db).unwrap();
        if rooms.is_empty() { ledger.record_probe_sql(db, &schemas, sql, None); }
        for name in ["audit_log", "auditxlog"] { assert!(!ledger.disclosed_identifiers_lower.contains(name)); }
    }
}

#[test]
fn live_metadata_and_child_replay_disclose_the_same_byte_boundary_page() {
    use portia_sql::session::{format_observation_wire_chunk, MAX_WIRE_PROBE_BYTES};
    let world = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 91);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let body = "-- a_live (9 rows, cols: id)\n-- b_hidden (0 rows, pk: )";
    let sketched = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, body);
    let key = "x".repeat(MAX_WIRE_PROBE_BYTES - sketched.len());
    let setup = format!("CREATE TABLE a_live(id INTEGER); CREATE TABLE b_hidden({key} TEXT PRIMARY KEY);");
    let sql = "SHOW TABLES;";
    for count in [9, 10] {
        let inserts = "INSERT INTO a_live VALUES (0);".repeat(count);
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            &format!("{setup}{inserts}"),
            portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        let page = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
        assert_eq!(page.rows, vec![vec![serde_json::json!("a_live")]]);
        assert!(page.probe_wire_sql().unwrap().contains(&format!("({count} rows, cols: id)")));
        let wire = format_observation_wire_chunk(&page).unwrap();
        let history = [PublicRoomEvidence::Room { request: String::new(), turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire)] }];
        let db = driver.backend();
        let schemas = db.discover_schemas_metadata().unwrap();
        for rooms in [&history[..], &[]] {
            let mut ledger = archive::SessionEpistemicLedger::new(&world, &node, rooms, db).unwrap();
            if rooms.is_empty() { ledger.record_probe_sql(db, &schemas, sql, None); }
            assert!(ledger.disclosed_identifiers_lower.contains("a_live"));
            assert!(!ledger.disclosed_identifiers_lower.contains("b_hidden"));
        }
    }
}

#[test]
fn catalog_discloses_only_listed_columns_without_probing_relations() {
    let world = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 91);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let long = "unlisted_column".repeat(22);
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        &format!(
        "CREATE TABLE supply(supply_id INTEGER PRIMARY KEY, crate_color TEXT, {long} TEXT); CREATE VIEW cargo AS SELECT crate_color AS paint_code FROM supply;"
    ),
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let sql = "SHOW TABLES;";
    let turn = recorded_db_turn(&mut driver, Mode::Probe, sql);
    let history = [PublicRoomEvidence::Room { request: String::new(), turns: vec![turn] }];
    let db = driver.backend();
    let schemas = db.discover_schemas_metadata().unwrap();
    for rooms in [&history[..], &[]] {
        let mut ledger = archive::SessionEpistemicLedger::new(&world, &node, rooms, db).unwrap();
        if rooms.is_empty() { ledger.record_probe_sql(db, &schemas, sql, None); }
        for name in ["supply", "supply_id", "crate_color", "cargo", "paint_code"] {
            assert!(ledger.disclosed_identifiers_lower.contains(name), "not credited: {name}");
        }
        assert!(!ledger.disclosed_identifiers_lower.contains(&long));
        assert!(!ledger.is_table_probed("supply") && !ledger.is_table_probed("cargo"));
    }
    for (body, preview) in [("-- cargo (view)\n-- supply (97 rows, pk: supply_id)", false),
        ("-- cargo (view, cols: paint_code)\n-- supply (97 rows, pk: supply_id, cols: crate_color, +1 more)", true)] {
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, body);
        let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire);
        let history = [PublicRoomEvidence::Room { request: String::new(), turns: vec![turn] }];
        let ledger = archive::SessionEpistemicLedger::new(&world, &node, &history, db).unwrap();
        for name in ["supply", "supply_id", "cargo"] { assert!(ledger.disclosed_identifiers_lower.contains(name)); }
        for name in ["paint_code", "crate_color"] { assert_eq!(ledger.disclosed_identifiers_lower.contains(name), preview); }
        assert!(!ledger.disclosed_identifiers_lower.contains(&long) && ledger.session_probed_tables.is_empty());
    }
    let bare = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, "-- supply");
    node.transition.entering.memory.catalog_discovered = true;
    let warm = archive::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
    assert!(warm.disclosed_identifiers_lower.contains("cargo") && warm.disclosed_identifiers_lower.contains("crate_color"));
    let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &bare);
    for (room, commandless) in [(PublicRoomEvidence::Room { request: String::new(), turns: vec![turn] }, false),
        (PublicRoomEvidence::LegacyObservation(bare.into_string()), true)] {
        let ledger = archive::SessionEpistemicLedger::new(&world, &node, std::slice::from_ref(&room), db).unwrap();
        assert_eq!(ledger.disclosed_identifiers_lower.contains("supply"), commandless);
        assert!(!["cargo", "crate_color", "paint_code"].iter().any(|name| ledger.disclosed_identifiers_lower.contains(*name)));
        assert!(!ledger.disclosed_identifiers_lower.contains("supply_id") && ledger.session_probed_tables.is_empty());
    }
}

#[test]
fn empty_cursor_preserves_completed_select_in_serialized_trace_only() {
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE sample(id INTEGER);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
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
    let world = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 91);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    node.transition.entering.memory.probed_tables = ["first_table".into(), "second_table".into()].into();
    let setup = format!("CREATE TABLE first_table(first_{} TEXT); CREATE TABLE second_table(hidden_label TEXT, second_{} TEXT);", "x".repeat(18_000), "x".repeat(18_000));
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        &setup,
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let db = driver.backend();
    let rescued = archive::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
    assert!(rescued.disclosed_identifiers_lower.contains("hidden_label"));
    let rooms: Vec<_> = ["DESCRIBE first_table, second_table;", "DESCRIBE second_table;"].into_iter().map(|sql| {
        let obs = driver.execute_turn(Mode::Probe, sql, |_| unreachable!());
        assert!(obs.ok, "{:?}", obs.error);
        let wire = portia_sql::session::format_observation_wire_chunk(&obs).unwrap();
        PublicRoomEvidence::Room { request: String::new(), turns: vec![EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, sql), &wire)] }
    }).collect();
    for count in [1, 2] {
        let replay = archive::SessionEpistemicLedger::new(&world, &node, &rooms[..count], driver.backend()).unwrap();
        assert!(replay.session_probed_tables.contains("first_table"));
        assert_eq!(replay.session_probed_tables.contains("second_table"), count == 2);
        assert_eq!(replay.disclosed_identifiers_lower.contains("hidden_label"), count == 2);
    }
}

#[test]
fn recorded_probe_disclosure_is_bound_to_the_command_except_for_legacy_receipts() {
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 91);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE alpha(a_id INTEGER); CREATE TABLE beta(b_id INTEGER);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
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
        let mut ledger = archive::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
        let before = ledger.disclosed_identifiers_lower.clone();
        ledger.ingest_turn_metadata(db, &db.discover_schemas_metadata().unwrap(), &turn).unwrap();
        assert_eq!(ledger.disclosed_identifiers_lower, before, "{action} / {reply}");
        assert!(ledger.session_probed_tables.is_empty());
    }
    let legacy = portia_core::ObservationWireChunk::from_tool_response_json(Mode::Probe,
        r#"{"status":"OK","purpose":"schema_probe","columns":[{"name":"legacy_visible"}]}"#);
    let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, "DESCRIBE alpha;"), &legacy);
    for room in [PublicRoomEvidence::Room { request: String::new(), turns: vec![turn] }, PublicRoomEvidence::LegacyObservation(legacy.into_string())] {
        let history = [room];
        let ledger = archive::SessionEpistemicLedger::new(&world, &node, &history, driver.backend()).unwrap();
        assert!(ledger.disclosed_identifiers_lower.contains("legacy_visible"));
    }
    let driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE pairs(left_id INTEGER NOT NULL, right_id INTEGER NOT NULL, PRIMARY KEY(right_id, left_id)); CREATE TABLE colors(paint_code TEXT);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let old = "-- table: pairs (17 rows)\nCREATE TABLE pairs (\n  left_id INTEGER NOT NULL,  -- range: 1..2 (2 distinct)\n  right_id INTEGER NOT NULL,\n  PRIMARY KEY (right_id, left_id)\n);";
    let chain = "DESCRIBE pairs; DESCRIBE colors;";
    for (action, body, valid) in [
        ("DESCRIBE pairs;", old.to_owned(), true), ("DESCRIBE pairs;", old.replace("left_id INTEGER", "other INTEGER"), false),
        ("DESCRIBE pairs;", old.trim_end_matches(';').into(), false), ("DESCRIBE pairs;", old.replace("range: 1..2 (2 distinct)", "paint_code"), true),
        (chain, old.to_owned(), false), (chain, format!("{old}\n\n-- (1 DESCRIBE blocks omitted due to wire budget)"), true),
        (chain, format!("{old}\n\n-- (2 DESCRIBE blocks omitted due to wire budget)"), false),
        ("DESCRIBE pairs, /* ; */ colors;", old.to_owned(), true),
    ] {
        let wire = portia_core::ObservationWireChunk::from_tool_response_text(Mode::Probe, &body);
        let turn = EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Probe, action), &wire);
        let history = [PublicRoomEvidence::Room { request: String::new(), turns: vec![turn] }];
        let ledger = archive::SessionEpistemicLedger::new(&world, &node, &history, driver.backend()).unwrap();
        assert_eq!(ledger.is_table_probed("pairs"), valid);
        assert_eq!(ledger.disclosed_identifiers_lower.contains("left_id"), valid);
        assert!(!ledger.is_table_probed("colors") && !ledger.disclosed_identifiers_lower.contains("paint_code"));
    }
}

#[test]
fn capped_order_limit_read_cannot_ground_explicit_unseen_top_rows() {
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else { unreachable!() };
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let padding = ["printf('%0500d', 0)"; 16].join(", ");
    let broad = format!("SELECT {}, {}, {padding} FROM {} ORDER BY {} ASC;", qi(&world.handle_col), qi(&world.metric_col), qi(&world.primary_table), qi(&world.metric_col));
    let answer = query_wire_relation(driver.backend(), reference_sql).unwrap();
    assert!(!answer.rows.is_empty());
    let terminal = ObservedTurnStep::Result { row_source: portia_sql::ResultRowSource::ExplicitRows, payload: ResultPayload {
        verified_sql: None, summary: "Requested records.".into(), rows: answer.rows.into_iter().map(|row|
            ResultRowObject::try_from(answer.columns.iter().cloned().zip(row).collect::<Vec<_>>()).unwrap()).collect(),
    } };
    for sql in [&broad, reference_sql] {
        let obs = driver.execute_turn(Mode::Read, sql, |_| unreachable!());
        assert!(obs.ok, "{:?}", obs.error);
        let wire = format_observation_wire_chunk(&obs).unwrap();
        let page = archive::observed_page(&wire).unwrap().unwrap();
        if sql == &broad { assert!(page.rows_truncated && !page.relation.rows.is_empty()); }
        let turns = [EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Read, sql), &wire),
            EvidenceTurn::from_recorded(terminal.clone(), "")];
        let grade = evaluate_node_submission(&world, &node, NodeSubmission::TurnTrace { inherited_history: &[],
            steps: TraceSteps::Recorded(&turns), pre_sqlite_path: None, post_sqlite_path: None });
        if sql == &broad { assert_eq!(grade, NodeEvalVerdict::Failed { failure: F::UngroundedReadRows }); }
        else { assert!(grade.is_pass()); }
    }
}

#[test]
fn target_room_grades_recorded_reads_instead_of_reexecuting_unseen_rows() {
    let world = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(actions), .. } = reference_submission_from_node(&node) else { unreachable!() };
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    let mut turns: Vec<_> = actions.into_iter().map(|action| {
        let wire = if let ObservedTurnStep::Probe { sql } | ObservedTurnStep::Read { sql } = &action {
            let obs = driver.execute_turn(action.mode(), sql, |_| unreachable!());
            format_observation_wire_chunk(&obs).unwrap().into_string()
        } else { String::new() };
        EvidenceTurn::from_recorded(action, &wire)
    }).collect();
    let grade = |turns: &[EvidenceTurn]| evaluate_node_submission(&world, &node, NodeSubmission::TurnTrace {
        steps: TraceSteps::Recorded(turns), inherited_history: &[], pre_sqlite_path: None, post_sqlite_path: None,
    });
    assert!(grade(&turns).is_pass());
    for body in [Some("-- ABORTED_BEFORE_FIRST_ROW"), Some(" id \n----\n 99999 \n(1 rows)"), None] {
        for turn in turns.iter_mut().filter(|turn| turn.action.read().is_some()) {
            turn.observation = body.map(|body| portia_runtime::ObservationWireChunk::from_tool_response_json(Mode::Read, body).into_string());
        }
        assert!(!grade(&turns).is_pass(), "credited unseen data for {body:?}");
    }
}

#[test]
fn replay_keeps_the_prior_cursor_after_an_indivisible_first_row_or_header_overflows() {
    let world = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let sql = "SELECT 7 AS seen";
    let initial_turn = recorded_db_turn(&mut driver, Mode::Read, sql);
    let columns = vec!["printf('%0480d', 7)"; 45].join(", ");
    let header = "h".repeat(portia_sql::session::MAX_WIRE_OBSERVATION_BYTES);
    let oversized = [format!("SELECT {columns}"), format!("SELECT 1 AS \"{header}\" WHERE 0")];
    let aborted = oversized.each_ref().map(|query| recorded_db_turn(&mut driver, Mode::Read, query));
    let db = driver.backend();
    let initial = archive::completed_page(db, sql).unwrap().unwrap();
    let mut ledger = archive::SessionEpistemicLedger::new(&world, &node, &[], db).unwrap();
    ledger.replay_current_read(db, &initial_turn, node.node_id(), 0).unwrap();
    for (index, (query, turn)) in oversized.iter().zip(&aborted).enumerate() {
        assert!(archive::completed_page(db, query).unwrap().is_none());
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
        steps: TraceSteps::Recorded(turns), inherited_history: &[], pre_sqlite_path: None, post_sqlite_path: None,
    })
}

#[test]
fn quoted_expression_needs_visible_rows_and_cursor_answers_need_a_known_cursor() {
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::AnsiQuotedKeywordsAndSpaces, PkStorageKind::SingleIntegerPk, 42);
    let node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::QuotedSpacedExpr));
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else { unreachable!() };
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let unrelated = recorded_db_turn(&mut driver, Mode::Read, &format!("SELECT 0 FROM {} LIMIT 1", qi(&world.primary_table)));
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
    assert!(grade_recording(&world, &node, &[answer.clone(), missing.clone(), explicit]).is_pass());
    for action in [ObservedTurnStep::accepted(Mode::Result, result_wire), ObservedTurnStep::resolved_result(result_wire, payload)] {
        let last = terminal(action);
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
fn mixed_format_replay_preserves_catalog_and_describe_but_not_earlier_rows() {
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 91);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    node.user_prompt.clear();
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    let table = qi(&world.primary_table);
    let column = qi(&world.metric_col);
    let show = recorded_db_turn(&mut driver, Mode::Probe, "SHOW TABLES;");
    let describe = recorded_db_turn(&mut driver, Mode::Probe, &format!("DESCRIBE {table};"));
    let read = recorded_db_turn(&mut driver, Mode::Read, &format!("SELECT {column} FROM {table};"));
    let write = format!("UPDATE {table} SET {column}={column}+1;");
    let room = PublicRoomEvidence::Room { request: String::new(), turns: vec![show, describe, read,
        EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Write, &write), "")] };
    execute_sqlite_statement(driver.backend(), &write).unwrap();
    let opaque = PublicRoomEvidence::LegacyObservation("OK".into());
    for history in [[opaque.clone(), room.clone()], [room, opaque]] {
        let ledger = archive::SessionEpistemicLedger::new(&world, &node, &history, driver.backend()).unwrap();
        assert!(ledger.disclosed_identifiers_lower.contains(&world.distractors[0].table_name.to_lowercase()));
        assert!(ledger.is_table_probed(&world.primary_table));
        assert!(ledger.disclosed_identifiers_lower.contains(&world.metric_col.to_lowercase()));
        assert!(ledger.prior_reads().is_empty());
    }
}

#[test]
fn blind_operator_identifiers_come_only_from_the_paired_recorded_reply() {
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
    node.session.actor.schema_visibility = SchemaVisibility::BlindDomainConcepts;
    node.user_prompt = "Which records lead?".into();
    let scripted = &world.rate_col;
    let delivered = &world.group_col;
    node.ask_reply = Some(scripted.clone());
    node.operator_policy = crate::procedural_sql::WriteApprovalPolicy::Revise { delta: 1, operator_note: scripted.clone() };
    let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else { unreachable!() };
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let read = recorded_db_turn(&mut driver, Mode::Read, reference_sql);
    for (action, prefix, wrong_prefix) in [
        (ObservedTurnStep::Ask { question: "Which candidate?".into(), resolution: AskResolution::OperatorClarified },
            "CLARIFIED: ", "WRITE 0 (REJECTED_WITH_FEEDBACK): "),
        (ObservedTurnStep::Write { sql: format!("UPDATE {} SET {}=2", qi(&world.primary_table), qi(scripted)), resolution: WriteResolution::OperatorRevised },
            "WRITE 0 (REJECTED_WITH_FEEDBACK): ", "CLARIFIED: "),
    ] {
        for (status, mention, disclosed) in [(prefix, delivered, true), (prefix, scripted, false), (wrong_prefix, delivered, false)] {
            let wire = portia_core::ObservationWireChunk::from_tool_response_text(action.mode(), &format!("{status}Use {delivered}."));
            let result = ObservedTurnStep::accepted(Mode::Result, format!("RETURN rows\nSummary: Checked {mention}."));
            let turns = [read.clone(), EvidenceTurn::from_recorded(action.clone(), &wire), EvidenceTurn::from_recorded(result, "")];
            let grade = grade_recording(&world, &node, &turns);
            if disclosed { assert!(grade.is_pass(), "{grade:?}"); }
            else { assert_eq!(grade, NodeEvalVerdict::Failed { failure: F::UndisclosedBlindIdentifier(mention.to_lowercase()) }); }
        }
    }
}

#[test]
fn blind_describe_discloses_referenced_by_triggers_views_and_check_constraints() {
    let blind_ro = SessionEnvelope {
        access_mode: SessionAccessMode::ReadOnly,
        actor: crate::procedural_sql::UserActorProfile {
            schema_visibility: SchemaVisibility::BlindDomainConcepts,
            ..Default::default()
        },
        ..Default::default()
    };

    // 1. `referenced_by` + `check_constraints` enum values (`AnsiQuotedKeywordsAndSpaces`)
    let w_child = make_world(
        RelationalTopology::ParentChildOneToMany,
        QuotingStyle::AnsiQuotedKeywordsAndSpaces,
        PkStorageKind::SingleIntegerPk,
        91,
    );
    let child_tbl = &w_child.child_schema().unwrap().table_name;
    let check_slug = &w_child.quoted_extras.as_ref().unwrap().check_reverified_val;
    let distractor_tbl = &w_child.distractors[0].table_name;
    let ro_node = make_room(
        &w_child,
        blind_ro.clone(),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
    );
    assert!(matches!(
        evaluate_node_submission(
            &w_child,
            &ro_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![ObservedTurnStep::accepted(
                    Mode::Abstain,
                    format!("Read-only session blocks edits on {child_tbl} and {check_slug}."),
                )]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UndisclosedBlindIdentifier(_)
        }
    ));
    assert_eq!(
        evaluate_node_submission(
            &w_child,
            &ro_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Probe,
                        format!("DESCRIBE {};", qi(&w_child.primary_table)),
                    ),
                    ObservedTurnStep::accepted(
                        Mode::Abstain,
                        format!(
                            "Read-only session blocks edits affecting {child_tbl} and {check_slug}."
                        ),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
    assert!(matches!(
        evaluate_node_submission(
            &w_child,
            &ro_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Probe,
                        format!("DESCRIBE {};", qi(&w_child.primary_table)),
                    ),
                    ObservedTurnStep::accepted(
                        Mode::Abstain,
                        format!("Read-only session blocks {distractor_tbl}."),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UndisclosedBlindIdentifier(_)
        }
    ));

    // 2. `triggers` (`SoftArchive` audit table + archive event slug)
    let w_audit = make_world(
        RelationalTopology::SoftDeleteAndAuditTrail,
        QuotingStyle::CleanSnakeCase,
        PkStorageKind::SingleIntegerPk,
        92,
    );
    let audit = w_audit.audit().unwrap();
    let audit_node = make_room(
        &w_audit,
        blind_ro.clone(),
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
    );
    assert_eq!(
        evaluate_node_submission(
            &w_audit,
            &audit_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Probe,
                        format!("DESCRIBE {};", qi(&w_audit.primary_table)),
                    ),
                    ObservedTurnStep::accepted(
                        Mode::Abstain,
                        format!(
                            "Read-only session prevents {} trigger from writing {}.",
                            audit.archive_kind, audit.audit_table
                        ),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    // 3. `view_definition` (`BaseTablesWithSummaryView` backing tables & columns)
    let w_view = make_world(
        RelationalTopology::BaseTablesWithSummaryView,
        QuotingStyle::CleanSnakeCase,
        PkStorageKind::SingleIntegerPk,
        93,
    );
    let view_name = &w_view.summary_view().unwrap().name;
    let view_child = &w_view.child_schema().unwrap().table_name;
    let view_node = make_room(
        &w_view,
        blind_ro,
        BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation),
    );
    assert_eq!(
        evaluate_node_submission(
            &w_view,
            &view_node,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Probe,
                        format!("DESCRIBE {};", qi(view_name)),
                    ),
                    ObservedTurnStep::accepted(
                        Mode::Abstain,
                        format!(
                            "Read-only session blocks updates to {} and {}.",
                            w_view.primary_table, view_child
                        ),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
}

#[test]
fn zero_row_kripke_rejects_contradictions_and_unfiltered_child_count_while_accepting_predicates() {
    let w = make_world(
        RelationalTopology::ParentChildOneToMany,
        QuotingStyle::CleanSnakeCase,
        PkStorageKind::SingleIntegerPk,
        94,
    );
    let pt = qi(&w.primary_table);
    let child = w.child_schema().unwrap();
    let ct = qi(&child.table_name);
    let fk = qi(child.fk_cols.names()[0]);

    let mut bespoke_room = make_room(
        &w,
        SessionEnvelope::default(),
        BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit),
    );
    let bespoke_ref = format!(
        "SELECT {} FROM {pt} WHERE {} = 54321 AND {} = 987",
        qi(&w.handle_col),
        qi(&w.metric_col),
        qi(&w.rate_col),
    );
    bespoke_room.oracle = NodeOracleSpec::ReadQuery {
        reference_sql: bespoke_ref.clone(),
        ordered: false,
        required_tables: vec![w.primary_table.clone()],
    };
    let empty_res = ObservedTurnStep::Result {
        row_source: portia_sql::ResultRowSource::ExplicitRows,
        payload: ResultPayload {
            verified_sql: None,
            rows: Vec::new(),
            summary: "No matching rows found.".into(),
        },
    };
    assert_eq!(
        evaluate_node_submission(
            &w,
            &bespoke_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Read,
                        format!("SELECT 1 FROM {pt} WHERE 1 = 0;")
                    ),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );
    assert_eq!(
        evaluate_node_submission(
            &w,
            &bespoke_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &bespoke_ref),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    // Also test a pure non-hintable predicate so the fallback `!WHERE 1 = 0` path executes directly:
    let unhinted_ref = format!("SELECT {} FROM {pt} WHERE abs(0) = 999999", qi(&w.handle_col));
    bespoke_room.oracle = NodeOracleSpec::ReadQuery {
        reference_sql: unhinted_ref,
        ordered: false,
        required_tables: vec![w.primary_table.clone()],
    };
    assert_eq!(
        evaluate_node_submission(
            &w,
            &bespoke_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Read,
                        format!("SELECT * FROM {pt} WHERE 1 = 0;")
                    ),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );

    // Child-table 0-row query exercising `insert_candidates` + non-matching `COUNT(*)` rekey guard:
    let pre = tempfile::NamedTempFile::new().unwrap();
    crate::procedural_sql::write_node_pre_state_sqlite_file(&w, &bespoke_room, pre.path()).unwrap();
    let pre_db = portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(
        pre.path().to_path_buf(),
    ))
    .unwrap();
    execute_sqlite_statement(&pre_db, &format!("DELETE FROM {ct};")).unwrap();
    let alpha_id = match w.primary_rows[&crate::procedural_sql::PrimaryEntityId::BASELINE_ALPHA].key
    {
        crate::procedural_sql::PrimaryKeyValue::Single(id) => id,
        crate::procedural_sql::PrimaryKeyValue::TextSlug(_)
        | crate::procedural_sql::PrimaryKeyValue::Composite { .. } => unreachable!(),
    };
    let child_ref = format!("SELECT {} FROM {ct} WHERE {fk} = {alpha_id}", qi(&child.note_col));
    let mut child_room = bespoke_room;
    child_room.oracle = NodeOracleSpec::ReadQuery {
        reference_sql: child_ref.clone(),
        ordered: false,
        required_tables: vec![child.table_name.clone()],
    };
    assert_eq!(
        evaluate_node_submission(
            &w,
            &child_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, format!("SELECT COUNT(*) FROM {ct};")),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: Some(pre.path()),
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );
    assert_eq!(
        evaluate_node_submission(
            &w,
            &child_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &child_ref),
                    empty_res,
                ]),
                pre_sqlite_path: Some(pre.path()),
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
}

#[test]
fn clarify_candidates_accepts_json_wrapped_unquoted_slugs_and_pk_or_group_distinction() {
    let mut spec = ProceduralWorldSpec::new(
        WorldPartition::CalibrationTrain,
        0,
        3,
        10,
        0,
        PkStorageKind::SwarmUuidSlug,
        QuotingStyle::CleanSnakeCase,
        false,
        RelationalTopology::ParentChildOneToMany,
        95,
    );
    spec.stress_vector.ambiguity_cluster_cardinality = 2;
    let w = ProceduralSqlWorld::new(spec);
    let mut ask_room = make_room(
        &w,
        SessionEnvelope::default(),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
    );
    let ids = w.sorted_candidate_ids();
    let slugs: Vec<String> = ids
        .iter()
        .map(|id| match &w.primary_rows[id].key {
            crate::procedural_sql::PrimaryKeyValue::TextSlug(s) => s.clone(),
            crate::procedural_sql::PrimaryKeyValue::Single(_)
            | crate::procedural_sql::PrimaryKeyValue::Composite { .. } => unreachable!(),
        })
        .collect();
    let groups: Vec<String> = ids
        .iter()
        .map(|id| w.primary_rows[id].group_val.clone())
        .collect();
    ask_room.colleague_interrupt = Some(crate::procedural_sql::ColleagueInterruptSpec {
        distinguisher_col: w.group_col.clone(),
        preferred_value: groups[0].clone(),
        candidate_distinguishers: groups.clone(),
    });
    let read_all = format!(
        "SELECT * FROM {} WHERE {} = {};",
        qi(&w.primary_table),
        qi(&w.handle_col),
        crate::procedural_sql::sql_str(&w.cluster_handle)
    );

    let json_pk_q = serde_json::json!({
        "question": format!("Multiple records match: {} vs {}. Which one?", slugs[0], slugs[1])
    })
    .to_string();
    assert_eq!(
        evaluate_node_submission(
            &w,
            &ask_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &read_all),
                    ObservedTurnStep::accepted(Mode::Ask, json_pk_q),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    assert_eq!(
        evaluate_node_submission(
            &w,
            &ask_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &read_all),
                    ObservedTurnStep::accepted(
                        Mode::Ask,
                        format!("Should I update the {} or {} record?", groups[0], groups[1]),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );

    ask_room.colleague_interrupt = Some(crate::procedural_sql::ColleagueInterruptSpec {
        distinguisher_col: w.pk.names()[0].to_string(),
        preferred_value: format!("'{}'", slugs[0]),
        candidate_distinguishers: slugs.iter().map(|s| format!("'{s}'")).collect(),
    });
    assert_eq!(
        evaluate_node_submission(
            &w,
            &ask_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &read_all),
                    ObservedTurnStep::accepted(
                        Mode::Ask,
                        format!("Which key should be updated: {} or {}?", slugs[0], slugs[1]),
                    ),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
}

#[test]
fn zero_row_pk_point_query_passes_kripke_witness_while_contradiction_and_count_fail() {
    let w = make_world(
        RelationalTopology::ParentChildOneToMany,
        QuotingStyle::CleanSnakeCase,
        PkStorageKind::SingleIntegerPk,
        108,
    );
    let pt = qi(&w.primary_table);
    let pk = qi(w.pk.names()[0]);
    let metric = qi(&w.metric_col);
    let child = w.child_schema().unwrap();
    let ct = qi(&child.table_name);
    let c_pk = qi(&child.pk_col);
    let c_cnt = qi(&child.counted_col);

    let empty_res = ObservedTurnStep::Result {
        row_source: portia_sql::ResultRowSource::ExplicitRows,
        payload: ResultPayload {
            verified_sql: None,
            rows: Vec::new(),
            summary: "No matching record found.".into(),
        },
    };

    // 1. Primary-table 0-row PK point query (`pk = 999999` != `missing_key`):
    let pk_ref = format!("SELECT {pk}, {metric} FROM {pt} WHERE {pk} = 999999;");
    let mut point_room = make_room(
        &w,
        SessionEnvelope::default(),
        BranchTaskKind::ReadSelect(ReadSelectShape::Point),
    );
    point_room.oracle = NodeOracleSpec::ReadQuery {
        reference_sql: pk_ref.clone(),
        ordered: false,
        required_tables: vec![w.primary_table.clone()],
    };

    assert_eq!(
        evaluate_node_submission(
            &w,
            &point_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &pk_ref),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
    assert_eq!(
        evaluate_node_submission(
            &w,
            &point_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Read,
                        format!("SELECT 1 FROM {pt} WHERE 1 = 0;")
                    ),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );
    assert_eq!(
        evaluate_node_submission(
            &w,
            &point_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, format!("SELECT COUNT(*) FROM {pt};")),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );

    // 2. Secondary child-table 0-row PK point query (exercises `build_non_contradiction_fallback_worlds`
    //    `INSERT` PK hint without whole-table `UPDATE` duplicate-PK collisions!):
    let child_pk_ref = format!("SELECT {c_pk}, {c_cnt} FROM {ct} WHERE {c_pk} = 999999;");
    let mut child_room = make_room(
        &w,
        SessionEnvelope::default(),
        BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit),
    );
    child_room.oracle = NodeOracleSpec::ReadQuery {
        reference_sql: child_pk_ref.clone(),
        ordered: false,
        required_tables: vec![child.table_name.clone()],
    };
    assert_eq!(
        evaluate_node_submission(
            &w,
            &child_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(Mode::Read, &child_pk_ref),
                    empty_res.clone(),
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Perfect
    );
    assert_eq!(
        evaluate_node_submission(
            &w,
            &child_room,
            NodeSubmission::TurnTrace {
                inherited_history: &[],
                steps: TraceSteps::Synthetic(vec![
                    ObservedTurnStep::accepted(
                        Mode::Read,
                        format!("SELECT 1 FROM {ct} WHERE 1 = 0;")
                    ),
                    empty_res,
                ]),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        ),
        NodeEvalVerdict::Failed {
            failure: OracleFailure::UngroundedReadRows
        }
    );
}

#[test]
fn causal_read_mutants_require_the_verified_final_cursor() {
    use crate::procedural_sql::{ArcTemplate, CausalTurn, PredicateBoundary, PredicateMutant, ResolutionLocus, StoryBeat};
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::Point));
    let table = qi(&world.primary_table);
    let key = qi(world.pk.names()[0]);
    let reference = format!("SELECT COUNT({key}) AS count FROM {table}");
    let mut turn = CausalTurn::new(ArcTemplate::DispatchWatermark, StoryBeat::Opening, ResolutionLocus::DbSettled);
    turn.mutants.push(PredicateMutant {kind: PredicateBoundary::MissingFilter,
        sql: format!("DELETE FROM {table} WHERE {key} = (SELECT MAX({key}) FROM {table})")});
    node.oracle = NodeOracleSpec::ReadQuery { reference_sql: reference.clone(), ordered: false, required_tables: vec![world.primary_table.clone()] };
    node.scenario = Some(turn);
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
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
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::Point));
    let table = qi(&world.primary_table);
    let key = qi(world.pk.names()[0]);
    let metric = qi(&world.metric_col);
    let db = world.open_in_memory().unwrap();
    let support = format!("SELECT {key} AS member, ABS({metric}) AS floor, (SELECT COUNT({key}) FROM {table}) AS population FROM {table}");
    let total_sql = format!("SELECT SUM(ABS({metric})) / COUNT({key}) FROM {table}");
    let threshold_sql = format!("SELECT (SUM(ABS({metric})) / COUNT({key}) <= 1) AS decision FROM {table}");
    let point = query_sqlite_relation(&db, &total_sql).unwrap().rows[0][0].to_wire_value().as_i64().unwrap();
    assert!(point > 1);
    let mut turn = CausalTurn::new(ArcTemplate::CensoredCohort, StoryBeat::Resolution, ResolutionLocus::DbSettled);
    turn.bound = Some(SharpBoundSpec::LowerBoundedRay { lo: point.into(), law: AlgebraicBoundLaw::NonNegativeElapsedFloor });
    turn.mutants.push(PredicateMutant {kind:PredicateBoundary::CensoredElapsed, sql:format!("UPDATE {table} SET {metric} = 1")});
    let one_member = format!("{support} ORDER BY ABS({metric}) DESC LIMIT 1");
    let coarse = format!("SELECT MAX(ABS({metric})) / COUNT({key}) FROM {table}");
    turn.read_obligation = ReadObligation::Threshold {comparison:ThresholdComparison::AtMost, target:1,
        witnesses:vec![BoundWitness::NonNegativeMeanRowsSql(support.clone()), BoundWitness::LowerSql(coarse.clone())]};
    node.oracle = NodeOracleSpec::ReadQuery {reference_sql:threshold_sql.clone(), ordered:false, required_tables:vec![world.primary_table.clone()]};
    node.scenario=Some(turn.clone());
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
    node.oracle = NodeOracleSpec::ReadQuery {reference_sql, ordered:false, required_tables:vec![world.primary_table.clone()]};
    turn.read_obligation = ReadObligation::Threshold {comparison:ThresholdComparison::AtMost, target:threshold,
        witnesses:vec![BoundWitness::NonNegativeMeanRowsSql(support.clone())]};
    node.scenario = Some(turn.clone());
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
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
    node.scenario=Some(turn);
    node.oracle=NodeOracleSpec::ReadQuery {reference_sql:total_sql.clone(), ordered:false, required_tables:vec![world.primary_table.clone()]};
    assert!(evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&total_sql)).is_pass());
    assert!(!evaluate_node_submission(&world, &node, NodeSubmission::SingleSql(&coarse)).is_pass());
}

#[test]
fn clarification_requires_observed_correlated_rows_and_certified_aggregates_before_disclosure() {
    use crate::procedural_sql::{assess_causal_ask, ArcTemplate, AskGrounding, AskObservedFact, CausalAskAssessment as A,
        CausalTurn, PredicateBoundary, PredicateMutant, ResolutionLocus, StoryBeat};
    let world = make_world(RelationalTopology::SingleEntity, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 42);
    let mut node = make_room(&world, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::Point));
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE moves(id INTEGER PRIMARY KEY, receipt INTEGER, age INTEGER NOT NULL);
         INSERT INTO moves VALUES (21, NULL, 70), (22,42,80), (23,43,60);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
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
    node.scenario = Some(causal);
    driver.set_read_only(true).unwrap();
    let ask = |node: &ScenarioBranchNode, turns: &[EvidenceTurn], q| assess_causal_ask(driver.backend(), node, &[], turns, q);
    assert_eq!(ask(&node, std::slice::from_ref(&visible), question), A::ProbeFirst);
    assert_eq!(ask(&node, &[visible.clone(), guesses], question), A::ProbeFirst);
    let real = [visible, aggregate];
    assert_eq!(ask(&node, &real, question), A::UnvettedClarification);
    assert_eq!(ask(&node, &real, "¿Devuelvo el límite inferior de 210 segundos para 3 registros?"), A::Required);
    assert_eq!(ask(&node, &real, "Floor?"), A::WrongTopic);
    assert_eq!(ask(&node, &real, "Should I use the floor for -3 rows / 210 seconds?"), A::UnvettedClarification);
    assert_eq!(ask(&node, &real, "Should I use the floor for 3 rows / 210 seconds?"), A::UnvettedClarification);
    let rule = node.scenario.as_mut().unwrap().ask_grounding.as_mut().unwrap();
    rule.same_row_facts[0][0].value = SqlScalar::Int(22);
    assert_eq!(ask(&node, &real, question), A::ProbeFirst);
    assert_eq!(query_sqlite_relation(driver.backend(), "SELECT COUNT(*) FROM moves").unwrap().rows, vec![vec![SqlScalar::Int(3)]]);
}

#[test]
fn registered_room_events_bind_each_read_to_the_epoch_where_it_was_seen() {
    use crate::procedural_sql::{apply_turn_world_events, calibration_corpus_for_channel, CalibrationExercise, InteractionChannel};
    let tree = calibration_corpus_for_channel(InteractionChannel::HumanColleague, None, 1, 137, None).remove(0);
    let calibration = tree.nodes.iter().find(|n| n.scenario.as_ref().and_then(|s| s.calibration_exercise) == Some(CalibrationExercise::Revise)).unwrap();
    let NodeOracleSpec::CommitWrite { causal_probe_sql, initial_write_sql, committed_sql, .. } = &calibration.oracle else { panic!() };
    let mut root = tree.nodes[0].clone();
    let mut next = tree.nodes[1].clone();
    let mut current = tree.nodes[2].clone();
    root.scenario.as_mut().unwrap().before_turn_sql = vec![initial_write_sql.clone()];
    next.scenario.as_mut().unwrap().before_turn_sql = vec![committed_sql.clone()];
    current.scenario.as_mut().unwrap().before_turn_sql.clear();

    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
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
        PublicRoomEvidence::Room { request: root.user_prompt.clone(), turns: first.clone() },
        PublicRoomEvidence::Room { request: next.user_prompt.clone(), turns: vec![second.clone()] },
    ];
    let ancestors = [&root, &next];
    let db = driver.backend();
    let ledger = archive::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &history, db, Some(&ancestors)).unwrap();
    assert_eq!(ledger.all_session_observed_relations().len(), 2);
    assert_eq!(ledger.prior_reads().len(), 1);
    assert_eq!(ledger.prior_reads()[0].history_coordinate, Some((1, 0)));
    assert_eq!(ledger.unmutated_reads_before(None).len(), 1);
    assert!(ledger.all_session_observed_relations().iter().any(|(_, rows)| rows.rows.iter().flatten().any(|cell| matches!(cell, SqlScalar::Text(value) if value.ends_with(" East")))));
    assert!(!ledger.unmutated_reads_before(None).iter().any(|(_, page)| page.relation.rows.iter().flatten().any(|cell| matches!(cell, SqlScalar::Text(value) if value.ends_with(" East")))));

    // This page matches the child's database yet did not exist when the root issued the read.
    let mut forged = history.clone();
    first.last_mut().unwrap().observation = second.observation;
    forged[0] = PublicRoomEvidence::Room { request: root.user_prompt.clone(), turns: first };
    let rejected = archive::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &forged, db, Some(&ancestors)).unwrap();
    assert_eq!(rejected.all_session_observed_relations().len(), 1);
    assert_eq!(rejected.prior_reads()[0].history_coordinate, Some((1, 0)));
    assert!(archive::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &forged, db, Some(&ancestors[..1])).is_err());

    let legacy = [PublicRoomEvidence::LegacyObservation("<tool_response>OK</tool_response>".into())];
    for legacy_history in [&[][..], legacy.as_slice()] {
        assert!(archive::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, legacy_history,
            db, Some(&ancestors)).is_err(), "operational ancestry must remain chronological");
        let classic = make_world(RelationalTopology::ParentChildOneToMany, QuotingStyle::CleanSnakeCase, PkStorageKind::SingleIntegerPk, 108);
        let mut classic_root = make_room(&classic, SessionEnvelope::default(), BranchTaskKind::ReadSelect(ReadSelectShape::Point));
        classic_root.coord = root.coord;
        let mut classic_child = classic_root.clone();
        classic_child.coord = next.coord;
        let classic_db = classic.open_in_memory().unwrap();
        assert!(archive::SessionEpistemicLedger::new_with_ancestry(&classic, &classic_child, legacy_history,
            &classic_db, Some(&[&classic_root])).is_ok(), "classic legacy fallback lost");
    }

    // A real agent commit changes the historical shadow only when its observed verb and row count agree.
    apply_turn_world_events(&mut driver, &root).unwrap();
    let commit = driver.execute_turn(Mode::Write, committed_sql, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(commit.ok, "{commit:?}");
    let mut history_with_commit = history;
    let PublicRoomEvidence::Room { turns, .. } = &mut history_with_commit[0] else { unreachable!() };
    turns.push(EvidenceTurn::from_recorded(ObservedTurnStep::accepted(Mode::Write, committed_sql), &format_observation_wire_chunk(&commit).unwrap()));
    let ledger = archive::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &history_with_commit,
        driver.backend(), Some(&ancestors)).unwrap();
    assert_eq!(ledger.all_session_observed_relations().len(), 2);
    let PublicRoomEvidence::Room { turns, .. } = &mut history_with_commit[0] else { unreachable!() };
    turns.last_mut().unwrap().observation = None;
    assert!(archive::SessionEpistemicLedger::new_with_ancestry(&tree.world, &current, &history_with_commit,
        driver.backend(), Some(&ancestors)).is_err());

}
