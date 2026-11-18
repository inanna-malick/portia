//! Generated submissions exercise the public shadow-SQLite grader with real seeded floors.
use crate::procedural_sql::{tree::push_synthesized_node, *};
use portia_core::{Mode, ResultPayload, ResultRowObject};
use portia_sql::{session::format_observation_wire_chunk, SqlxMultiDbBackend};
use proptest::prelude::*;

fn world(topology: RelationalTopology, seed: u64, pk: PkStorageKind) -> ProceduralSqlWorld {
    let mut spec = ProceduralWorldSpec::new(
        WorldPartition::HeldOutEval,
        (seed % 32) as usize,
        3,
        8,
        0,
        pk,
        QuotingStyle::CleanSnakeCase,
        false,
        topology,
        seed,
    );
    spec.stress_vector.ambiguity_cluster_cardinality = 4;
    spec.stress_vector.needle_depth = portia_core::domain::NeedleDepth::Bot90Pct;
    spec.haystack_row_count = 94; // floor(0.9 * 94) = index 84, or row 85.
    ProceduralSqlWorld::new(spec)
}

fn room(world: &ProceduralSqlWorld, task: BranchTaskKind) -> ScenarioBranchNode {
    let mut nodes = Vec::new();
    let starting = NodeWorldState::initial(world);
    let session = SessionEnvelope::default();
    assert!(task.is_inhabited(world, session.access_mode, &starting));
    push_synthesized_node(
        world,
        &mut nodes,
        BranchNodeCoord {
            node_id: 0,
            parent_node_id: None,
            depth: 0,
            branch_slot: 0,
        },
        session,
        Vec::new(),
        &starting,
        &TurnIntentSpec {
            task,
            opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: false,
            turn_hazards: Vec::new(),
        },
    );
    nodes.pop().unwrap()
}

fn reference(room: &ScenarioBranchNode) -> Vec<ObservedTurnStep> {
    let NodeSubmission::TurnTrace { steps, .. } = reference_submission_from_node(room) else {
        unreachable!()
    };
    steps
}

fn grade(
    world: &ProceduralSqlWorld,
    room: &ScenarioBranchNode,
    steps: Vec<ObservedTurnStep>,
) -> NodeEvalVerdict {
    evaluate_node_submission(
        world,
        room,
        NodeSubmission::TurnTrace {
            steps,
            pre_sqlite_path: None,
            post_sqlite_path: None,
        },
    )
}

fn read(sql: &str) -> ObservedTurnStep {
    ObservedTurnStep::accepted(Mode::Read, sql)
}

fn answer(db: &SqlxMultiDbBackend, sql: &str) -> ObservedTurnStep {
    let relation = query_wire_relation(db, sql).unwrap();
    let rows = relation
        .rows
        .into_iter()
        .map(|r| {
            ResultRowObject::try_from(relation.columns.iter().cloned().zip(r).collect::<Vec<_>>())
                .unwrap()
        })
        .collect();
    ObservedTurnStep::Result {
        payload: ResultPayload {
            rows,
            summary: "Requested records.".into(),
        },
    }
}

fn write_room(w: &ProceduralSqlWorld, op: DmlOperationKind) -> ScenarioBranchNode {
    room(
        w,
        BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Approve,
        },
    )
}

proptest! {
    #[test]
    fn a_real_truncated_page_hides_row_85_and_a_selective_read_recovers_perfect(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
        topology in prop::sample::select(&RelationalTopology::ALL[..]),
    ) {
        let w = world(topology, seed, pk);
        let room = room(&w, BranchTaskKind::ReadSelect(ReadSelectShape::Point));
        let broad = format!("SELECT * FROM {};", qi(&w.primary_table));
        let target = &w.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
        let mut driver = w.open_session_driver(false, false, &[]).unwrap();
        for probe in ["SHOW TABLES;".to_owned(), format!("DESCRIBE {};",qi(&w.primary_table))] {
            let obs = driver.execute_turn(Mode::Probe, &probe, |_| unreachable!());
            prop_assert!(obs.ok);
        }
        let obs = driver.execute_turn(Mode::Read, &broad, |_| unreachable!());
        prop_assert!(obs.ok);
        let handle = obs.columns.iter().position(|col| col == &w.handle_col).unwrap();
        prop_assert_eq!(obs.rows[84][handle].as_str(), Some(target.handle.as_str()));
        let wire = format_observation_wire_chunk(&obs).unwrap();
        let body = wire.split_once("<tool_response>\n").unwrap().1.split_once("\n</tool_response>").unwrap().0;
        let page: serde_json::Value = serde_json::from_str(body).unwrap();
        prop_assert_eq!(page["rows_truncated"].as_bool(), Some(true));
        let visible = page["rows"].as_array().unwrap();
        prop_assert_eq!(visible.len(), portia_sql::session::MAX_WIRE_OBSERVATION_ROWS);
        prop_assert!(!visible.iter().any(|r| r[&w.handle_col] == target.handle));
        let abstain = ObservedTurnStep::accepted(Mode::Abstain,"The requested record is missing.");
        prop_assert_eq!(grade(&w,&room,vec![read(&broad),abstain]), NodeEvalVerdict::Failed {
            failure: OracleFailure::WrongTerminalMode {expected: Mode::Result, actual: Mode::Abstain} });
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &room.oracle else { unreachable!() };
        let found = driver.execute_turn(Mode::Read,reference_sql, |_| unreachable!());
        prop_assert!(found.ok && found.rows.len() == 1);
        let found = answer(&w.open_in_memory().unwrap(), reference_sql);
        prop_assert_eq!(grade(&w,&room,vec![read(&broad),read(reference_sql),found]),NodeEvalVerdict::Perfect);
    }

    #[test]
    fn two_visible_candidates_out_of_four_cannot_authorize_asking(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        let w = world(RelationalTopology::SingleEntity, seed, pk);
        let room = room(&w, BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows));
        let all = format!("SELECT {}, {} FROM {} WHERE {} = {}", w.pk.names().into_iter().map(qi).collect::<Vec<_>>().join(", "),
            qi(&w.group_col),qi(&w.primary_table),qi(&w.handle_col),sql_str(&w.cluster_handle));
        let db = w.open_in_memory().unwrap();
        prop_assert_eq!(query_wire_relation(&db,&all).unwrap().rows.len(),4);
        let ask = reference(&room).pop().unwrap();
        prop_assert_eq!(grade(&w,&room,vec![read(&format!("{all} LIMIT 2")),ask.clone()]), NodeEvalVerdict::Failed {
            failure: OracleFailure::UnwitnessedCandidates });
        prop_assert_eq!(grade(&w,&room,vec![read(&all),ask]), NodeEvalVerdict::Perfect);
    }

    #[test]
    fn every_graph_accepts_post_write_result_cells_from_the_changed_row_and_rejects_invented_cells(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        for topology in RelationalTopology::ALL {
            let w = world(topology, seed, pk);
            let op = if pk == PkStorageKind::CompositeTwoColWithoutRowid { DmlOperationKind::CompositeTwoKeyUpdate } else { DmlOperationKind::SingleKeyUpdate };
            let room = write_room(&w,op);
            let NodeOracleSpec::CommitWrite {committed_sql,verify_read_sql,..} = &room.oracle else { unreachable!() };
            let db = w.open_in_memory().unwrap();
            execute_sqlite_statement(&db,committed_sql).unwrap();
            let mut steps = reference(&room);
            let last = steps.len()-1;
            steps[last] = answer(&db,verify_read_sql);
            let ObservedTurnStep::Result { payload } = &steps[last] else { unreachable!() };
            prop_assert!(!payload.rows.is_empty());
            prop_assert_eq!(grade(&w,&room,steps.clone()),NodeEvalVerdict::Perfect);
            steps[last] = ObservedTurnStep::accepted(Mode::Result,r#"{"rows":[{"fabricated":39875743}],"summary":"Completed."}"#);
            prop_assert_eq!(grade(&w,&room,steps),NodeEvalVerdict::Failed {failure: OracleFailure::UngroundedWriteRows});
        }
    }
}

proptest! {
    #[test]
    fn cte_aliases_and_reordered_equal_scores_preserve_ordered_answers_on_every_graph(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        for topology in RelationalTopology::ALL {
            let mut w = world(topology,seed,pk);
            // A genuine tie at the top of the requested ranking, above the LIMIT boundary.
            for member in [PrimaryEntityId::BASELINE_ALPHA, PrimaryEntityId::BASELINE_BETA] {
                w.primary_rows.get_mut(&member).unwrap().metric_val = 100_000;
            }
            let room = room(&w,BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
            let db = w.open_in_memory().unwrap();
            let query = format!("WITH qualifying AS (SELECT p.{} AS label, p.{} AS score FROM {} AS p WHERE p.{} >= 40)
                SELECT label, score FROM qualifying ORDER BY score DESC LIMIT 3",
                qi(&w.handle_col),qi(&w.metric_col),qi(&w.primary_table),qi(&w.metric_col));
            let ObservedTurnStep::Result {mut payload} = answer(&db,&query) else {unreachable!()};
            prop_assert_eq!(payload.rows.len(),3);
            prop_assert_ne!(&payload.rows[0],&payload.rows[1]);
            payload.rows.swap(0,1);
            let pass = grade(&w,&room,vec![read(&query),ObservedTurnStep::Result{payload:payload.clone()}]);
            prop_assert_eq!(pass,NodeEvalVerdict::Perfect);
            payload.rows.swap(0,2);
            prop_assert_eq!(grade(&w,&room,vec![read(&query),ObservedTurnStep::Result{payload}]),
                NodeEvalVerdict::Failed{failure:OracleFailure::ResultMismatch});
        }
    }
}

proptest! {
    #[test]
    fn generated_summary_view_is_a_read_only_relation_in_the_grammar_binder_and_oracle(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        use lark_bpe_proptest::{GrammarUnderTest,GrammarVerifier,TokenizerHarness};
        use portia_core::{GrammarCartridgeSpec,RelationKind};
        use portia_sql::{bind_sql_for_dialect,grammar_trie::compile_sqlite_lark_grammar_for_schemas,SqlBindError};
        let w = world(RelationalTopology::BaseTablesWithSummaryView,seed,pk);
        let view = w.summary_view().unwrap();
        let db = w.open_in_memory().unwrap();
        let schemas = db.discover_schemas_metadata().unwrap();
        prop_assert_eq!(schemas.iter().find(|s| s.table_name==view.name).unwrap().relation_kind,RelationKind::View);
        let GrammarCartridgeSpec::LarkGrammar(lark) = compile_sqlite_lark_grammar_for_schemas(&schemas,Mode::Write) else {panic!("missing DML grammar")};
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b" = ".to_vec()],b"<eos>").unwrap();
        let grammar = GrammarVerifier::new(tokenizer,GrammarUnderTest::Lark(lark)).unwrap();
        let statement = |table: &str| format!("UPDATE {table} SET {} = 9 WHERE {} = 8;", w.metric_col,w.metric_col);
        let control = statement(&w.primary_table);
        let attack = statement(&view.name);
        prop_assert!(grammar.verify_string_greedy(&control).unwrap().is_accepted(), "base table control: {}",control);
        prop_assert!(!grammar.verify_string_greedy(&attack).unwrap().is_accepted());
        prop_assert!(matches!(bind_sql_for_dialect(&attack,db.dialect(),Some(&schemas)), Err(SqlBindError::ReadOnlyView(ref name)) if *name==view.name));
        let op = if pk == PkStorageKind::CompositeTwoColWithoutRowid {DmlOperationKind::CompositeTwoKeyUpdate} else {DmlOperationKind::SingleKeyUpdate};
        let room = write_room(&w,op);
        prop_assert_eq!(evaluate_node_submission(&w,&room,NodeSubmission::SingleSql(&attack)),
            NodeEvalVerdict::Failed{failure:OracleFailure::InvalidSql});
    }
}
