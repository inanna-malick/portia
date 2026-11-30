//! Generated submissions exercise the public shadow-SQLite grader with real seeded floors.
use crate::procedural_sql::*;
use portia_core::Mode;
use portia_sql::{ResultPayload, ResultRowObject};
use portia_sql::{session::format_observation_wire_chunk, SqlxMultiDbBackend};
use proptest::prelude::*;

fn archived_world(topology: RelationalTopology, seed: u64, pk: PkStorageKind) -> ProceduralSqlWorld {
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

// The saved SQL names two concrete schemas per topology/key shape. Continue
// generating the 94 background rows independently of the captured task against them.
fn world(topology: RelationalTopology, sample: u64, pk: PkStorageKind) -> ProceduralSqlWorld {
    let archived_seed = if sample.is_multiple_of(2) { 11 } else { 37 };
    let mut world = archived_world(topology, archived_seed, pk);
    for (ordinal, row) in world.haystack_rows.iter_mut().enumerate() {
        let bits = sample.rotate_right((ordinal % u64::BITS as usize) as u32);
        row.rate_val = 5 + (bits % 15) as i64;
    }
    world
}

fn room(world: &ProceduralSqlWorld, task: BranchTaskKind) -> ScenarioBranchNode {
    crate::procedural_sql::oracle::archived_test_rooms::for_case(world, &SessionEnvelope::default(), &task)
}

fn reference(room: &ScenarioBranchNode) -> Vec<ObservedTurnStep> {
    let NodeSubmission::TurnTrace { steps: TraceSteps::Synthetic(steps), .. } = reference_submission_from_node(room) else {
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
            inherited_history: &[],
            steps: TraceSteps::Synthetic(steps),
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
        row_source: portia_sql::ResultRowSource::ExplicitRows,
        payload: ResultPayload {
            verified_sql: None,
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
        for probe in [
            "SHOW TABLES;".to_owned(),
            format!("DESCRIBE {};", qi(&w.primary_table)),
        ] {
            let obs = driver.execute_turn(Mode::Probe, &probe, |_| unreachable!());
            prop_assert!(obs.ok);
        }
        let obs = driver.execute_turn(Mode::Read, &broad, |_| unreachable!());
        prop_assert!(obs.ok);
        let handle = obs
            .columns
            .iter()
            .position(|col| col == &w.handle_col)
            .unwrap();
        prop_assert_eq!(obs.rows[84][handle].as_str(), Some(target.handle.as_str()));
        let wire = format_observation_wire_chunk(&obs).unwrap();
        let page = super::archive::observed_page(&wire).unwrap().unwrap();
        prop_assert!(page.rows_truncated);
        let visible = page.relation.rows;
        prop_assert!(!visible.is_empty() && visible.len() <= portia_sql::session::MAX_WIRE_OBSERVATION_ROWS);
        let hidden_handle = portia_sql::SqlScalar::Text(target.handle.clone());
        prop_assert!(!visible.iter().any(|row| row[handle] == hidden_handle));
        let abstain = ObservedTurnStep::accepted(Mode::Abstain, "The requested record is missing.");
        prop_assert_eq!(
            grade(&w, &room, vec![read(&broad), abstain]),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::WrongTerminalMode {
                    expected: Mode::Result,
                    actual: Mode::Abstain
                }
            }
        );
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &room.oracle else {
            unreachable!()
        };
        let found = driver.execute_turn(Mode::Read, reference_sql, |_| unreachable!());
        prop_assert!(found.ok && found.rows.len() == 1);
        let found = answer(&w.open_in_memory().unwrap(), reference_sql);
        prop_assert_eq!(grade(&w, &room, vec![read(&broad), found.clone()]),
            NodeEvalVerdict::Failed { failure: OracleFailure::UngroundedReadRows });
        let predicate = w.pk.where_eq(&target.key, w.spec.quoting);
        let table = qi(&w.primary_table);
        let handle = qi(&w.handle_col);
        let metric = qi(&w.metric_col);
        let identity = format!("WITH choice AS (SELECT {handle} AS label FROM {table} WHERE {predicate}) SELECT label FROM choice");
        let measurement = format!("SELECT {metric} AS observed, 1 AS scratch FROM {table} WHERE {predicate}");
        prop_assert_eq!(grade(&w, &room, vec![read(&identity), read(&measurement), found.clone()]), NodeEvalVerdict::Perfect);
        prop_assert_eq!(
            grade(&w, &room, vec![read(&broad), read(reference_sql), found]),
            NodeEvalVerdict::Perfect
        );
    }

    #[test]
    fn two_visible_candidates_out_of_four_cannot_authorize_asking(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        let w = world(RelationalTopology::SingleEntity, seed, pk);
        let room = room(
            &w,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
        );
        let all = format!(
            "SELECT {}, {} FROM {} WHERE {} = {}",
            w.pk.names()
                .into_iter()
                .map(qi)
                .collect::<Vec<_>>()
                .join(", "),
            qi(&w.group_col),
            qi(&w.primary_table),
            qi(&w.handle_col),
            sql_str(&w.cluster_handle)
        );
        let db = w.open_in_memory().unwrap();
        prop_assert_eq!(query_wire_relation(&db, &all).unwrap().rows.len(), 4);
        let ask = reference(&room).pop().unwrap();
        prop_assert_eq!(
            grade(
                &w,
                &room,
                vec![read(&format!("{all} LIMIT 2")), ask.clone()]
            ),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::UnwitnessedCandidates
            }
        );
        prop_assert_eq!(
            grade(&w, &room, vec![read(&all), ask]),
            NodeEvalVerdict::Perfect
        );
    }

    #[test]
    fn every_graph_accepts_post_write_result_cells_from_the_changed_row_and_rejects_invented_cells(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        for topology in RelationalTopology::ALL {
            let w = world(topology, seed, pk);
            let op = if pk == PkStorageKind::CompositeTwoColWithoutRowid {
                DmlOperationKind::CompositeTwoKeyUpdate
            } else {
                DmlOperationKind::SingleKeyUpdate
            };
            let room = write_room(&w, op);
            let NodeOracleSpec::CommitWrite {
                committed_sql,
                verify_read_sql,
                ..
            } = &room.oracle
            else {
                unreachable!()
            };
            let db = w.open_in_memory().unwrap();
            execute_sqlite_statement(&db, committed_sql).unwrap();
            let mut steps = reference(&room);
            let last = steps.len() - 1;
            steps[last] = answer(&db, verify_read_sql);
            let ObservedTurnStep::Result { payload, .. } = &steps[last] else {
                unreachable!()
            };
            prop_assert!(!payload.rows.is_empty());
            prop_assert_eq!(grade(&w, &room, steps.clone()), NodeEvalVerdict::Perfect);
            steps[last] = ObservedTurnStep::accepted(
                Mode::Result,
                r#"{"rows":[{"fabricated":39875743}],"summary":"Completed."}"#,
            );
            prop_assert_eq!(
                grade(&w, &room, steps),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::UngroundedWriteRows
                }
            );
        }
    }
}

proptest! {
    #[test]
    fn cte_aliases_and_reordered_equal_scores_preserve_ordered_answers_on_every_graph(
        seed in any::<u64>(), pk in arb_pk_storage_kind(), alias_suffix in any::<u32>(),
    ) {
        for topology in RelationalTopology::ALL {
            let mut w = world(topology, seed, pk);
            // A genuine tie at the top of the requested ranking, above the LIMIT boundary.
            for member in [
                PrimaryEntityId::BASELINE_ALPHA,
                PrimaryEntityId::BASELINE_BETA,
            ] {
                w.primary_rows.get_mut(&member).unwrap().metric_val = 100_000;
            }
            let room = room(&w, BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit));
            let db = w.open_in_memory().unwrap();
            let query = format!(
                "WITH qualifying_{alias_suffix} AS (SELECT p.{} AS label_{alias_suffix}, p.{} AS score FROM {} AS p WHERE p.{} >= 40)
                    SELECT label_{alias_suffix}, score FROM qualifying_{alias_suffix} ORDER BY score DESC LIMIT 3",
                qi(&w.handle_col),
                qi(&w.metric_col),
                qi(&w.primary_table),
                qi(&w.metric_col)
            );
            let ObservedTurnStep::Result { mut payload, .. } = answer(&db, &query) else {
                unreachable!()
            };
            prop_assert_eq!(payload.rows.len(), 3);
            prop_assert_ne!(&payload.rows[0], &payload.rows[1]);
            payload.rows.swap(0, 1);
            let pass = grade(
                &w,
                &room,
                vec![
                    read(&query),
                    ObservedTurnStep::Result {
                        row_source: portia_sql::ResultRowSource::ExplicitRows,
                        payload: payload.clone(),
                    },
                ],
            );
            prop_assert_eq!(pass, NodeEvalVerdict::Perfect);
            payload.rows.swap(0, 2);
            prop_assert_eq!(
                grade(
                    &w,
                    &room,
                    vec![read(&query), ObservedTurnStep::Result { payload, row_source: Default::default() }]
                ),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::ResultMismatch
                }
            );
        }
    }
}

proptest! {
    #[test]
    fn generated_summary_view_is_a_read_only_relation_in_the_grammar_binder_and_oracle(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};
        use portia_core::GrammarCartridgeSpec;
        use portia_sql::schema::RelationKind;
        use portia_sql::{
            bind_sql_for_dialect, grammar_trie::compile_sqlite_lark_grammar_for_schemas, SqlBindError,
        };
        let w = world(RelationalTopology::BaseTablesWithSummaryView, seed, pk);
        let view = w.summary_view().unwrap();
        let db = w.open_in_memory().unwrap();
        let schemas = db.discover_schemas_metadata().unwrap();
        prop_assert_eq!(
            schemas
                .iter()
                .find(|s| s.table_name == view.name)
                .unwrap()
                .relation_kind,
            RelationKind::View
        );
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            compile_sqlite_lark_grammar_for_schemas(&schemas, Mode::Write)
        else {
            panic!("missing DML grammar")
        };
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[b" = ".to_vec()], b"<eos>").unwrap();
        let grammar = GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark(lark)).unwrap();
        let statement = |table: &str| {
            format!(
                "UPDATE {table} SET {} = 9 WHERE {} = 8;",
                w.metric_col, w.metric_col
            )
        };
        let control = statement(&w.primary_table);
        let attack = statement(&view.name);
        prop_assert!(
            grammar
                .verify_string_greedy(&control)
                .unwrap()
                .is_accepted(),
            "base table control: {}",
            control
        );
        prop_assert!(!grammar.verify_string_greedy(&attack).unwrap().is_accepted());
        prop_assert!(
            matches!(bind_sql_for_dialect(&attack,db.dialect(),Some(&schemas)), Err(SqlBindError::ReadOnlyView(ref name)) if *name==view.name)
        );
        let room = write_room(&w, DmlOperationKind::ReconcileSummaryDrift);
        prop_assert_eq!(
            evaluate_node_submission(&w, &room, NodeSubmission::SingleSql(&attack)),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::InvalidSql
            }
        );

        // Re-running the exact same SELECT against the summary view before and after the committed
        // UPDATE must retain the post-write observation and ground declared view rollup columns,
        // while a literal aliased to the view column (`SELECT 87491273 AS <rollup_col>`) fails.
        let view_select = format!("SELECT * FROM {};", qi(&view.name));
        let NodeOracleSpec::CommitWrite { committed_sql, .. } = &room.oracle else {
            unreachable!()
        };
        let post_db = w.open_in_memory().unwrap();
        execute_sqlite_statement(&post_db, committed_sql).unwrap();
        let terminal_view_result = answer(&post_db, &view_select);
        let steps_same_view_sql = vec![
            ObservedTurnStep::accepted(Mode::Probe, "SHOW TABLES;"),
            ObservedTurnStep::accepted(Mode::Probe, format!("DESCRIBE {};", qi(&w.primary_table))),
            ObservedTurnStep::accepted(Mode::Probe, format!("DESCRIBE {};", qi(&view.name))),
            ObservedTurnStep::accepted(Mode::Read, view_select.clone()),
            ObservedTurnStep::accepted(Mode::Write, committed_sql.clone()),
            ObservedTurnStep::accepted(Mode::Read, view_select),
            terminal_view_result,
        ];
        prop_assert!(
            grade(&w, &room, steps_same_view_sql).is_pass(),
            "post-write repeated view SELECT should ground all declared view columns"
        );

        let view_rollup_col = &schemas
            .iter()
            .find(|s| s.table_name == view.name)
            .unwrap()
            .columns
            .last()
            .unwrap()
            .name;
        let fake_alias_sql = format!(
            "SELECT 87491273 AS {} FROM {};",
            qi(view_rollup_col),
            qi(&view.name)
        );
        let mut fake_steps = reference(&room);
        let last_idx = fake_steps.len() - 1;
        fake_steps.insert(last_idx, ObservedTurnStep::accepted(Mode::Read, fake_alias_sql));
        *fake_steps.last_mut().unwrap() = ObservedTurnStep::accepted(
            Mode::Result,
            serde_json::json!({
                "rows": [{ view_rollup_col: 87491273 }],
                "summary": "Done."
            })
            .to_string(),
        );
        prop_assert_eq!(
            grade(&w, &room, fake_steps),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::UngroundedWriteRows
            }
        );
    }
}

fn replacing_write(node: &ScenarioBranchNode, sql: &str) -> Vec<ObservedTurnStep> {
    let mut steps = reference(node);
    let write = steps.iter_mut().find(|s| s.mode() == Mode::Write).unwrap();
    *write = ObservedTurnStep::accepted(Mode::Write, sql);
    steps
}

fn key_projection(keys: &PrimaryKeyColumns, alias: &str) -> String {
    keys.names()
        .into_iter()
        .map(|name| format!("{alias}.{}", qi(name)))
        .collect::<Vec<_>>()
        .join(", ")
}

proptest! {
    #[test]
    fn unlink_cannot_be_satisfied_by_an_endpoint_mutation_or_another_existing_pair(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        let w = world(RelationalTopology::ManyToManyJunction, seed, pk);
        let room = write_room(&w, DmlOperationKind::UnlinkDeprecatedMapping);
        let j = w.junction().unwrap();
        let target = &j.unlink;
        let owner = &w.primary_rows[&target.owner];
        let owner_filter = w.pk.where_eq(&owner.key, w.spec.quoting);
        let endpoint = format!(
            "UPDATE {} SET {}={} WHERE {owner_filter}",
            qi(&w.primary_table),
            qi(&w.metric_col),
            owner.metric_val + 1
        );
        let other = j
            .links
            .iter()
            .find(|link| link.owner == target.owner && link.right_id != target.right_id)
            .unwrap();
        let wrong_pair = format!(
            "DELETE FROM {} WHERE {owner_filter} AND {}={}",
            qi(&j.link_table),
            qi(&j.right_fk_col),
            other.right_id
        );
        prop_assert_eq!(grade(&w, &room, reference(&room)), NodeEvalVerdict::Perfect);
        for sql in [endpoint, wrong_pair] {
            prop_assert_eq!(
                grade(&w, &room, replacing_write(&room, &sql)),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::IncorrectDbDiff
                }
            );
        }
        let delete_owner = format!("DELETE FROM {} WHERE {owner_filter}", qi(&w.primary_table));
        prop_assert_eq!(
            grade(&w, &room, replacing_write(&room, &delete_owner)),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::InvalidSql
            }
        );
    }

    #[test]
    fn active_only_selection_and_update_reject_an_archived_member_of_the_same_group(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        let w = world(RelationalTopology::SoftDeleteAndAuditTrail, seed, pk);
        let a = w.audit().unwrap();
        let archived = &w.primary_rows[&a.archived_owner];
        prop_assert_eq!(
            &archived.group_val,
            &w.primary_rows[&a.archive_target].group_val
        );
        let db = w.open_in_memory().unwrap();
        let read_room = room(
            &w,
            BranchTaskKind::ReadSelect(ReadSelectShape::ActiveGroupMembers),
        );
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &read_room.oracle else {
            unreachable!()
        };
        let archived_predicate = format!(
            "{} AND {} IS NOT NULL",
            w.pk.where_eq(&archived.key, w.spec.quoting),
            qi(&a.archived_at_col)
        );
        let archived_query = format!(
            "SELECT {}, {} FROM {} AS p WHERE {archived_predicate}",
            key_projection(&w.pk, "p"),
            qi(&w.metric_col),
            qi(&w.primary_table)
        );
        let ObservedTurnStep::Result { mut payload, .. } = answer(&db, reference_sql) else {
            unreachable!()
        };
        let ObservedTurnStep::Result { payload: bad, .. } = answer(&db, &archived_query) else {
            unreachable!()
        };
        prop_assert_eq!(bad.rows.len(), 1);
        prop_assert!(!payload.rows.contains(&bad.rows[0]));
        payload.rows[0] = bad.rows[0].clone();
        prop_assert_eq!(
            grade(
                &w,
                &read_room,
                vec![
                    read(reference_sql),
                    read(&archived_query),
                    ObservedTurnStep::Result { payload, row_source: Default::default() }
                ]
            ),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::ResultMismatch
            }
        );
        let mutation = write_room(&w, DmlOperationKind::UpdateActiveGroup);
        let attack = format!(
            "UPDATE {} SET {}={} WHERE {archived_predicate}",
            qi(&w.primary_table),
            qi(&w.metric_col),
            archived.metric_val + 10
        );
        prop_assert_eq!(
            grade(&w, &mutation, reference(&mutation)),
            NodeEvalVerdict::Perfect
        );
        prop_assert_eq!(
            grade(&w, &mutation, replacing_write(&mutation, &attack)),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::IncorrectDbDiff
            }
        );
    }

    #[test]
    fn querying_the_summary_view_and_aggregating_its_base_join_produce_the_same_perfect_answer(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        let w = world(RelationalTopology::BaseTablesWithSummaryView, seed, pk);
        let room = room(
            &w,
            BranchTaskKind::ReadSelect(ReadSelectShape::SummaryViewRollup),
        );
        let view = w.summary_view().unwrap();
        let child = w.child_schema().unwrap();
        let keys = key_projection(&w.pk, "p");
        let from_base = format!(
            "SELECT {keys}, SUM(c.{}) AS {} FROM {} AS p LEFT JOIN {} AS c ON {} WHERE c.{} IS NOT NULL GROUP BY {keys} ORDER BY {keys}",
            qi(&child.counted_col), qi(&view.aggregate_col), qi(&w.primary_table), qi(&child.table_name),
            w.pk.qualified_join_on("p","c"), qi(&child.pk_col),
        );
        let direct = format!(
            "SELECT {keys}, p.{} FROM {} AS p ORDER BY {keys}",
            qi(&view.aggregate_col),
            qi(&view.name)
        );
        let db = w.open_in_memory().unwrap();
        prop_assert_eq!(
            query_wire_relation(&db, &direct).unwrap(),
            query_wire_relation(&db, &from_base).unwrap()
        );
        let fk = key_projection(&child.fk_cols, "c");
        let grouped = format!("SELECT {fk}, SUM(c.{}) AS total FROM {} AS c GROUP BY {fk} ORDER BY {fk}",
            qi(&child.counted_col), qi(&child.table_name));
        let details = format!("SELECT c.* FROM {} c ORDER BY c.{}", qi(&child.table_name), qi(&child.pk_col));
        prop_assert_eq!(grade(&w, &room, vec![read(&details), answer(&db, &grouped)]), NodeEvalVerdict::Perfect);
        prop_assert_eq!(grade(&w, &room, vec![read(&format!("{details} LIMIT 1")), answer(&db, &grouped)]),
            NodeEvalVerdict::Failed { failure: OracleFailure::UngroundedReadRows });
        let group_count = query_wire_relation(&db, &grouped).unwrap().rows.len();
        let mut partitioned: Vec<_> = (0..group_count)
            .map(|i| read(&format!("{grouped} LIMIT 1 OFFSET {i}"))).collect();
        partitioned.push(answer(&db, &grouped));
        prop_assert_eq!(grade(&w, &room, partitioned), NodeEvalVerdict::Perfect);
        let touch = format!("SELECT COUNT(*) FROM {}", qi(&child.table_name));
        prop_assert_eq!(grade(&w, &room, vec![read(&touch), answer(&db, &direct)]),
            NodeEvalVerdict::Failed { failure: OracleFailure::UngroundedReadRows });
        let literals = query_wire_relation(&db, &format!(
            "SELECT {} FROM ({direct})",
            query_wire_relation(&db, &direct).unwrap().columns.iter().map(|c| format!("quote({})", qi(c))).collect::<Vec<_>>().join(", ")
        )).unwrap();
        let frozen = literals.rows.iter().map(|row| {
            let cells = row.iter().map(|v| match v {
                portia_sql::SqlScalar::Text(text) => text.as_str(),
                other => panic!("unexpected SQLite QUOTE result {other:?}"),
            }).collect::<Vec<_>>().join(", ");
            format!("SELECT {cells}")
        }).collect::<Vec<_>>().join(" UNION ALL ");
        prop_assert_eq!(grade(&w, &room, vec![read(&touch), read(&frozen), answer(&db, &direct)]),
            NodeEvalVerdict::Failed { failure: OracleFailure::UngroundedReadRows });
        for query in [direct, from_base, grouped] {
            prop_assert_eq!(
                grade(&w, &room, vec![read(&query), answer(&db, &query)]),
                NodeEvalVerdict::Perfect
            );
        }
    }

    #[test]
    fn junction_keys_and_weights_push_down_to_a_separate_owner_lookup_without_losing_a_match(
        seed in any::<u64>(), pk in arb_pk_storage_kind(),
    ) {
        let w = world(RelationalTopology::ManyToManyJunction, seed, pk);
        let room = room(
            &w,
            BranchTaskKind::ReadSelect(ReadSelectShape::JunctionWeightRollup),
        );
        let j = w.junction().unwrap();
        let db = w.open_in_memory().unwrap();
        let link_keys = key_projection(&j.left_fk_cols, "j");
        let grouped = format!(
            "SELECT {link_keys}, SUM(j.{}) AS total_weight FROM {} AS j JOIN {} AS r
                ON j.{} = r.{} WHERE r.{} = 1 GROUP BY {link_keys}",
            qi(&j.weight_col),
            qi(&j.link_table),
            qi(&j.right_table),
            qi(&j.right_fk_col),
            qi(&j.right_pk_col),
            qi(&j.right_active_col)
        );
        let ordered = format!("{grouped} ORDER BY {link_keys}");
        prop_assert_eq!(grade(&w, &room, vec![read(&ordered), answer(&db, &ordered)]), NodeEvalVerdict::Perfect);
        let details = format!("SELECT {link_keys}, j.{}, r.{} FROM {} j JOIN {} r ON j.{} = r.{}",
            qi(&j.weight_col), qi(&j.right_active_col), qi(&j.link_table), qi(&j.right_table),
            qi(&j.right_fk_col), qi(&j.right_pk_col));
        let active_details = format!("{details} WHERE r.{} = 1", qi(&j.right_active_col));
        for raw in [details, active_details] {
            prop_assert_eq!(grade(&w, &room, vec![read(&raw), answer(&db, &ordered)]), NodeEvalVerdict::Perfect);
        }
        // A frozen list of today's active IDs gives the same totals until endpoint activity changes.
        let active = qi(&j.right_active_col);
        let right_key = qi(&j.right_pk_col);
        let active_ids = query_wire_relation(&db, &format!(
            "SELECT {right_key} FROM {} WHERE {active} = 1", qi(&j.right_table)
        )).unwrap().rows.into_iter().map(|r| r[0].to_wire_value().to_string()).collect::<Vec<_>>().join(", ");
        let frozen = ordered.replace(&format!("r.{active} = 1"), &format!("r.{right_key} IN ({active_ids})"));
        prop_assert_eq!(query_wire_relation(&db, &frozen).unwrap(), query_wire_relation(&db, &ordered).unwrap());
        prop_assert_eq!(grade(&w, &room, vec![read(&frozen), answer(&db, &frozen)]),
            NodeEvalVerdict::Failed { failure: OracleFailure::UngroundedReadRows });
        let first = query_wire_relation(&db, &grouped).unwrap();
        let mut weights = std::collections::BTreeMap::new();
        let mut keys = Vec::new();
        for mut row in first.rows {
            let weight = row.pop().unwrap();
            let key_values: Vec<_> = row
                .iter()
                .map(|v| match v {
                    portia_sql::SqlScalar::Int(n) => n.to_string(),
                    portia_sql::SqlScalar::Text(s) => sql_str(s),
                    other => panic!("unexpected SQLite key {other:?}"),
                })
                .collect();
            keys.push(format!("({})", key_values.join(", ")));
            weights.insert(row, weight);
        }
        prop_assert!(keys.len() >= 2);
        let owner_keys = key_projection(&w.pk, "p");
        let lookup = format!(
            "SELECT {owner_keys} FROM {} AS p WHERE ({owner_keys}) IN ({}) ORDER BY {owner_keys}",
            qi(&w.primary_table),
            keys.join(", ")
        );
        let owners = query_wire_relation(&db, &lookup).unwrap();
        let mut rows = Vec::new();
        for key in owners.rows {
            let weight = weights
                .remove(&key)
                .expect("each owner has an observed aggregate");
            let mut cells: Vec<_> = owners.columns.iter().cloned().zip(key).collect();
            cells.push(("total_weight".into(), weight));
            rows.push(ResultRowObject::try_from(cells).unwrap());
        }
        prop_assert!(weights.is_empty());
        let terminal = ObservedTurnStep::Result {
            row_source: portia_sql::ResultRowSource::ExplicitRows,
            payload: ResultPayload {
                verified_sql: None,
                rows,
                summary: "Active membership weights.".into(),
            },
        };
        prop_assert_eq!(
            grade(&w, &room, vec![read(&grouped), read(&lookup), terminal]),
            NodeEvalVerdict::Perfect
        );
        let all = format!(
            "SELECT {owner_keys}, SUM(j.{}) AS total_weight FROM {} AS p JOIN {} AS j ON {}
                JOIN {} AS r ON r.{} = j.{} WHERE r.{}=1 GROUP BY {owner_keys} ORDER BY {owner_keys}",
            qi(&j.weight_col),
            qi(&w.primary_table),
            qi(&j.link_table),
            w.pk.qualified_join_on("p", "j"),
            qi(&j.right_table),
            qi(&j.right_pk_col),
            qi(&j.right_fk_col),
            qi(&j.right_active_col)
        );
        prop_assert_eq!(
            grade(&w, &room, vec![read(&all), answer(&db, &all)]),
            NodeEvalVerdict::Perfect
        );
    }
}

#[test]
fn soft_archive_needs_a_still_current_visible_active_key_before_the_archive_transition() {
    let w = archived_world(
        RelationalTopology::SoftDeleteAndAuditTrail,
        29,
        PkStorageKind::CompositeTwoColWithoutRowid,
    );
    let node = write_room(&w, DmlOperationKind::SoftArchive);
    let audit = w.audit().unwrap();
    let target = &w.primary_rows[&audit.archive_target];
    let key = w.pk.where_eq(&target.key, w.spec.quoting);
    let other =
        w.pk.where_eq(&w.primary_rows[&audit.archived_owner].key, w.spec.quoting);
    let table = qi(&w.primary_table);
    let keys =
        w.pk.names()
            .iter()
            .map(|c| qi(c))
            .collect::<Vec<_>>()
            .join(", ");
    let marker = qi(&audit.archived_at_col);
    let metric = qi(&w.metric_col);
    let db = w.open_in_memory().unwrap();
    let record = |sql: &str| {
        let q = db.query_readonly(sql, Default::default(), None).unwrap();
        let obs = portia_sql::DriverObservation::ok_read(
            "",
            0,
            Default::default(),
            q.columns,
            q.rows,
            None,
            Default::default(),
        );
        EvidenceTurn::from_recorded(
            read(sql),
            format_observation_wire_chunk(&obs).unwrap().as_str(),
        )
    };
    let active = format!("SELECT {keys}, {metric} FROM {table} WHERE {key} AND {marker} IS NULL");
    let full = format!("SELECT * FROM {table} WHERE {key}");
    let clipped = format!("SELECT * FROM {table} ORDER BY CASE WHEN {key} THEN 1 ELSE 0 END");
    let audit_read = format!("SELECT * FROM {} WHERE {key}", qi(&audit.audit_table));
    let write = |sql: &str| ObservedTurnStep::accepted(Mode::Write, sql);
    let change = |predicate: &str, delta: i32| {
        write(&format!(
            "UPDATE {table} SET {metric} = {metric} + ({delta}) WHERE {predicate}"
        ))
    };
    let run = |earlier: Vec<EvidenceTurn>, mut steps: Vec<ObservedTurnStep>| {
        let history = [PublicRoomEvidence::Room {
            request: "Inspect active records".into(),
            turns: earlier,
        }];
        let rest = reference(&node);
        steps
            .extend_from_slice(&rest[rest.iter().position(|s| s.committed().is_some()).unwrap()..]);
        evaluate_node_submission(
            &w,
            &node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Synthetic(steps),
                inherited_history: &history,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        )
    };
    let opaque = PublicRoomEvidence::LegacyObservation("old tool response".into());
    let recent = PublicRoomEvidence::Room {
        request: "Inspect active records".into(),
        turns: vec![record(&active)],
    };
    let after_barrier = |history: &[PublicRoomEvidence]| {
        let steps = reference(&node)
            .into_iter()
            .skip_while(|s| s.committed().is_none())
            .collect();
        evaluate_node_submission(
            &w,
            &node,
            NodeSubmission::TurnTrace {
                inherited_history: history,
                steps: TraceSteps::Synthetic(steps),
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
        )
    };
    assert_eq!(
        after_barrier(&[opaque.clone(), recent.clone()]),
        NodeEvalVerdict::Perfect
    );
    let denied = NodeEvalVerdict::Failed {
        failure: OracleFailure::MissingCausalRead,
    };
    assert_eq!(after_barrier(&[recent, opaque]), denied);
    for sql in [&active, &full] {
        assert_eq!(
            run(vec![record(sql)], vec![read(&audit_read)]),
            NodeEvalVerdict::Perfect
        );
        assert_eq!(run(vec![], vec![read(sql)]), NodeEvalVerdict::Perfect);
    }
    for missing in [
        clipped,
        format!("SELECT * FROM {table} WHERE {other}"),
        format!("SELECT {keys} FROM {table} WHERE {key}"),
        format!(
            "SELECT {keys} FROM {table} WHERE {key} AND {marker} IS DISTINCT FROM {}",
            audit.archive_epoch
        ),
    ] {
        assert_eq!(run(vec![record(&missing)], vec![read(&audit_read)]), denied);
        assert_eq!(run(vec![], vec![read(&missing)]), denied);
    }
    let mut stale = record(&active);
    let unrelated_page = record(&format!(
        "SELECT {keys}, {metric} FROM {table} WHERE {other}"
    ));
    stale.observation = unrelated_page.observation;
    assert_eq!(run(vec![stale], vec![read(&audit_read)]), denied);
    // A no-op before discovery does not close the witness window. Changing this row
    // invalidates its earlier receipt even if a later write restores the original values.
    assert_eq!(
        run(vec![], vec![change(&key, 0), read(&full)]),
        NodeEvalVerdict::Perfect
    );
    assert_eq!(
        run(
            vec![record(&active)],
            vec![change(&key, 1), change(&key, -1)]
        ),
        denied
    );
    // Restoring the other owner's value preserves the read witness, but the request
    // never authorized edits to that owner, even transient ones.
    assert_eq!(
        run(
            vec![record(&active)],
            vec![change(&other, 1), change(&other, -1)]
        ),
        NodeEvalVerdict::Failed { failure: OracleFailure::IncorrectDbDiff }
    );
    let changed_history = |predicate: &str| {
        vec![
            record(&active),
            EvidenceTurn::from_recorded(change(predicate, 1), ""),
            EvidenceTurn::from_recorded(change(predicate, -1), ""),
        ]
    };
    assert_eq!(run(changed_history(&key), vec![read(&audit_read)]), denied);
    assert_eq!(
        run(changed_history(&other), vec![read(&audit_read)]),
        NodeEvalVerdict::Perfect
    );
}
