//! Wave-M2 comprehensive integration and property-test suite across `portia-sql`:
//! - `[S-3]` Cascading FK & multi-hop trigger `mutated_tables` + `pending_write_verifications`
//! - `[S-4a]` `ReadCompleteness` monotonic `PriorReadState` & sealed `Mode::Result` on `AbortedBeforeFirstRow`
//! - `[Q-1]` Dialect-invariant `ColumnGenerationPolicy` `.lark` (`llguidance` BPE verifier) & `bound_sql`
//! - `[Q-3a]` Zero `<tool_response>` coaching hints (`hint` deleted; veto messages clean)
//! - `[Q-4b]` `> 10,000`-row SQLite exact `O(affected_rows)` write delta + `(epoch, schema_version)` catalog cache

use std::sync::Arc;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use lark_bpe_proptest::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::{EpisodeObservation, GrammarCartridgeSpec, Mode, PayloadGrammarAutomaton, PriorReadState, ReadCompleteness, SessionInterruptReply, SessionWritePolicy, WriteConfirmState};
use portia_sql::schema::{ColumnConstraint, ColumnGenerationPolicy, ColumnSchema, TableSchema};
use portia_runtime::CachedTurnGrammar;
use portia_sql::bound_sql::bind_sql_for_dialect;
use portia_sql::grammar_trie::compile_portable_lark_grammar_for_schemas_for_dialect;
use portia_sql::session::{
    format_observation_wire_chunk, LiveSqlSessionDriver, ObservationOperation, ReadPurpose,
    SqlExecutionBudget,
};
use portia_sql::{
    DbTarget, QualifiedTableRef, SqlDialectKind, SqlWriteOp, SqlxMultiDbBackend,
    TableName,
};
use proptest::prelude::*;

fn assert_turn_grammar_matches_independent_mode_queries(driver: &LiveSqlSessionDriver) {
    let prepared = CachedTurnGrammar::new(driver).unwrap();
    let expected_modes = driver.legal_modes().unwrap();
    assert_eq!(prepared.legal_mode_set(), &expected_modes);
    for &mode in expected_modes.as_slice() {
        assert_eq!(
            prepared.grammar_cartridge_spec(mode),
            driver.payload_grammar_spec(mode).unwrap(),
        );
    }
}

fn synthetic_tokenizer() -> TokenizerHarness {
    let merges: Vec<Vec<u8>> = [
        "SELECT", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "FROM", "WHERE", "AND",
    ]
    .into_iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").expect("synthetic tokenizer")
}

fn parse_wire_resp(wire: &str) -> portia_sql::session::ParsedSqlToolResponse {
    portia_sql::session::parse_sql_tool_response_wire(wire).expect("valid SQL tool_response wire")
}

#[test]
fn inherited_verification_excludes_only_the_pending_mutation_target() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE a(id INTEGER PRIMARY KEY); CREATE TABLE b(id INTEGER PRIMARY KEY); INSERT INTO a VALUES(1); INSERT INTO b VALUES(1);",
        SessionWritePolicy::YoloWrites,
    ).unwrap();
    // Training wheels off: Turn-0 Read and Write on never-described relations are legal,
    // while inherited write-verification closure still excludes the unverified target.
    let first = driver.execute_turn(Mode::Read, "SELECT id FROM a;", |_| unreachable!());
    assert!(first.ok, "{:?}", first.error);
    assert_eq!(first.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Candidate)));
    let b_write = driver.execute_turn(Mode::Write, "UPDATE b SET id=id WHERE id=1;", |_| unreachable!());
    assert!(b_write.write_committed(), "{:?}", b_write.error);
    let b_verify = driver.execute_turn(Mode::Read, "SELECT id FROM b;", |_| unreachable!());
    assert!(b_verify.ok, "{:?}", b_verify.error);
    assert_eq!(b_verify.operation, Some(ObservationOperation::SqlRead(ReadPurpose::Verification)));
    assert!(!driver.has_unverified_writes());

    let a_write = driver.execute_turn(Mode::Write, "UPDATE a SET id=id WHERE id=1;", |_| unreachable!());
    assert!(a_write.write_committed(), "{:?}", a_write.error);
    assert!(driver.has_unverified_writes());
    driver.begin_new_task();

    // `a` is excluded by its inherited pending verification; undescribed `b` stays open.
    let GrammarCartridgeSpec::LarkGrammar(grammar) = driver.payload_grammar_spec(Mode::Write).unwrap()
        else { panic!("expected writable grammar"); };
    let verifier = GrammarVerifier::new(synthetic_tokenizer(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(grammar))).unwrap();
    for (table, allowed) in [("a", false), ("b", true)] {
        let sql = format!("DELETE FROM {table} WHERE id = 1;\n</sql>");
        assert_eq!(verifier.verify_string_greedy(&sql).unwrap().is_accepted(), allowed, "{sql}");
    }
}
#[test]
fn s3_sqlite_cascade_and_trigger_mutated_tables_drive_verification() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE routers (router_id INTEGER PRIMARY KEY, hostname TEXT NOT NULL);
         CREATE TABLE flap_events (
             flap_id INTEGER PRIMARY KEY,
             router_id INTEGER NOT NULL REFERENCES routers(router_id) ON DELETE CASCADE,
             severity INTEGER NOT NULL
         );
         CREATE TABLE untouched_children (
             child_id INTEGER PRIMARY KEY,
             router_id INTEGER NOT NULL REFERENCES routers(router_id) ON DELETE CASCADE
         );
         CREATE TABLE flap_audit (
             audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
             deleted_flap_id INTEGER NOT NULL
         );
         CREATE TRIGGER trg_flap_del AFTER DELETE ON flap_events BEGIN
             INSERT INTO flap_audit (deleted_flap_id) VALUES (OLD.flap_id);
         END;
         INSERT INTO routers VALUES (1, 'edge-01'), (2, 'edge-02');
         INSERT INTO flap_events VALUES (10, 1, 3), (11, 1, 5);
         INSERT INTO untouched_children VALUES (99, 2);",
        SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();
    driver.execute_turn(Mode::Read, "SELECT * FROM routers;", |_| unreachable!());

    let ok_del = driver.execute_turn(
        Mode::Write,
        "DELETE FROM routers WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert!(ok_del.ok, "{:?}", ok_del.error);
    assert_eq!(ok_del.rows_affected, 5);
    assert_eq!(driver.db_version(), 1);
    assert_eq!(ok_del.table_versions[&TableName::from("routers")], 1);
    assert_eq!(ok_del.table_versions[&TableName::from("flap_events")], 1);
    assert_eq!(ok_del.table_versions[&TableName::from("flap_audit")], 1);
    assert_eq!(
        ok_del.table_versions[&TableName::from("untouched_children")],
        0,
        "un-mutated cascade neighbor with 0 matching rows must remain at table_version 0"
    );

    assert_turn_grammar_matches_independent_mode_queries(&driver);

    assert_eq!(
        driver.write_ledger().pending_write_verifications,
        ["flap_audit", "flap_events", "routers"].map(TableName::from).to_vec()
    );
    let cand = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM untouched_children;",
        |_| unreachable!(),
    );
    assert_eq!(
        cand.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    assert!(driver.has_unverified_writes());
    for verify_tbl in ["flap_events", "flap_audit", "routers"] {
        let v_obs = driver.execute_turn(
            Mode::Read,
            &format!("SELECT * FROM {verify_tbl};"),
            |_| unreachable!(),
        );
        assert_eq!(
            v_obs.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification)),
            "incorrect purpose for `{verify_tbl}`"
        );
        assert_eq!(driver.has_unverified_writes(), verify_tbl != "routers");
    }

    // Direct `execute_guarded_write` also populates exact `GuardedWriteOutcome.mutated_tables`:
    let backend = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    backend
        .execute_raw_setup(
            "CREATE TABLE p (id INTEGER PRIMARY KEY);
             CREATE TABLE c (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p(id) ON DELETE CASCADE);
             CREATE TABLE idle (id INTEGER PRIMARY KEY, pid INTEGER REFERENCES p(id) ON DELETE CASCADE);
             INSERT INTO p VALUES (1);
             INSERT INTO c VALUES (10, 1);",
        )
        .unwrap();
    let out = backend
        .execute_guarded_write(
            "DELETE FROM p WHERE id = 1",
            "p",
            SqlWriteOp::Delete,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(
        out.mutated_tables,
        BTreeSet::from([
            QualifiedTableRef {
                schema: None,
                table: "p".into()
            },
            QualifiedTableRef {
                schema: None,
                table: "c".into()
            },
        ])
    );
    // `ON UPDATE CASCADE` + `ON DELETE SET NULL` (`pre.count == post.count`) also affect the receipt count
    // and populate `mutated_tables`:
    let set_null_db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    set_null_db
        .execute_raw_setup(
            "CREATE TABLE teams (id INTEGER PRIMARY KEY, code TEXT UNIQUE NOT NULL);
             CREATE TABLE members (
                 id INTEGER PRIMARY KEY,
                 team_id INTEGER REFERENCES teams(id) ON DELETE SET NULL ON UPDATE CASCADE
             );
             INSERT INTO teams VALUES (1, 'core');
             INSERT INTO members VALUES (10, 1), (11, 1);",
        )
        .unwrap();
    let ok_set_null = set_null_db
        .execute_guarded_write(
            "DELETE FROM teams WHERE id = 1",
            "teams",
            SqlWriteOp::Delete,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap();
    assert_eq!(ok_set_null.rows_affected, 3);
    assert_eq!(
        ok_set_null.mutated_tables,
        BTreeSet::from([
            QualifiedTableRef {
                schema: None,
                table: "teams".into()
            },
            QualifiedTableRef {
                schema: None,
                table: "members".into()
            },
        ])
    );


}

#[test]
fn s4a_and_q3a_incomplete_reads_seal_result_preserve_prior_witness_and_emit_clean_wire() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE logs (id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
         INSERT INTO logs VALUES (1, printf('%0256d', 1)), (2, printf('%0256d', 2));",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();

    // 1. First read aborts before row 0 (`RowByteBudget` limit = 16 bytes < 256-byte row 0):
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 100,
        max_materialized_bytes: 16,
        max_elapsed: Duration::from_secs(5),
    });
    let aborted = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM logs ORDER BY id;",
        |_| unreachable!(),
    );
    assert!(aborted.ok);
    assert!(aborted.rows.is_empty());
    assert!(matches!(
        aborted.read_completeness,
        Some(ReadCompleteness::AbortedBeforeFirstRow { .. })
    ));
    assert_eq!(
        driver.task_epistemic_phase().prior_read,
        PriorReadState::OnlyAbortedBeforeFirstRow
    );

    // `Mode::Result` MUST stay sealed (never allowing `"rows":[]`!), while `Mode::Read` & `Mode::Abstain` are legal:
    let legal = driver.legal_modes().unwrap();
    assert!(!legal.as_slice().contains(&Mode::Result));
    assert!(legal.as_slice().contains(&Mode::Read));
    assert!(legal.as_slice().contains(&Mode::Abstain));
    assert!(driver.payload_grammar_spec(Mode::Result).is_err());

    let forced_result = driver.execute_turn(
        Mode::Result,
        r#"{"rows":[],"summary":"Table appears empty."}"#,
        |_| unreachable!(),
    );
    assert!(!forced_result.ok);

    let aborted_wire = format_observation_wire_chunk(&aborted).unwrap();
    assert!(matches!(
        parse_wire_resp(&aborted_wire),
        portia_sql::session::ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. }
    ));

    // 2. Retry with a budget permitting 1 row (`TruncatedAfterRows`) -> unseals `Mode::Result` (`NonEmpty`),
    //    and a subsequent `AbortedBeforeFirstRow` does NOT clobber `PriorReadState::Read(NonEmpty)`!
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 1,
        max_materialized_bytes: 1024 * 1024,
        max_elapsed: Duration::from_secs(5),
    });
    let trunc = driver.execute_turn(
        Mode::Read,
        "SELECT id, payload FROM logs ORDER BY id;",
        |_| unreachable!(),
    );
    assert_eq!(trunc.rows.len(), 1);
    assert!(matches!(
        parse_wire_resp(&format_observation_wire_chunk(&trunc).unwrap()),
        portia_sql::session::ParsedSqlToolResponse::ReadOk {
            rows_truncated: true,
            ..
        }
    ));
    assert!(driver.task_epistemic_phase().prior_read.is_last_read_non_empty());
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Result));

    // Subsequent `AbortedBeforeFirstRow` keeps `Read(NonEmpty)` intact:
    driver.set_execution_budget(SqlExecutionBudget {
        max_materialized_rows: 0,
        max_materialized_bytes: 1024 * 1024,
        max_elapsed: Duration::from_secs(5),
    });
    let second_abort = driver.execute_turn(
        Mode::Read,
        "SELECT id FROM logs WHERE id = 2;",
        |_| unreachable!(),
    );
    assert!(matches!(
        second_abort.read_completeness,
        Some(ReadCompleteness::AbortedBeforeFirstRow { .. })
    ));
    assert!(driver.task_epistemic_phase().prior_read.is_last_read_non_empty());
    assert_eq!(
        driver.task().last_read.as_ref().unwrap().rows.len(),
        1,
        "AbortedBeforeFirstRow must not overwrite prior non-aborted ReadPreviewSnapshot"
    );

    // 3. Complete reads emit un-truncated `R2_psql` pipe tables:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let complete = driver.execute_turn(Mode::Read, "SELECT id FROM logs;", |_| unreachable!());
    assert!(matches!(
        parse_wire_resp(&format_observation_wire_chunk(&complete).unwrap()),
        portia_sql::session::ParsedSqlToolResponse::ReadOk {
            rows_truncated: false,
            ..
        }
    ));

    // 4. Vetoed `Ask` and `Result` error messages contain zero `use Mode::Abstain` coaching:
    let veto_obs = driver.execute_turn(
        Mode::Write,
        "DELETE FROM logs WHERE id = 1;",
        |_| Ok(SessionInterruptReply::VetoWrite),
    );
    assert!(veto_obs.ok);
    for mode in [Mode::Ask, Mode::Result] {
        let err_obs = driver.execute_turn(mode, "test", |_| unreachable!());
        assert!(!err_obs.ok);
        assert!(!err_obs.error.as_deref().unwrap_or("").contains("Mode::Abstain"));
    }
}

#[test]
fn q1_column_generation_policy_enforces_dialect_invariant_lark_and_binder_rules() {
    let schemas = vec![
        TableSchema::new(
            "ident_always",
            vec![
                ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey)
                    .with_generation(ColumnGenerationPolicy::GeneratedAlwaysIdentity),
                ColumnSchema::new("title", "TEXT", ColumnConstraint::NotNull),
                ColumnSchema::new("title_len", "INTEGER", ColumnConstraint::NotNull)
                    .with_generation(ColumnGenerationPolicy::GeneratedExpression { stored: true }),
            ],
        ),
        TableSchema::new(
            "manual_pk",
            vec![
                ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey)
                    .with_generation(ColumnGenerationPolicy::None),
                ColumnSchema::new("note", "TEXT", ColumnConstraint::NotNull),
            ],
        ),
        TableSchema::new(
            "by_default_pk",
            vec![
                ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey)
                    .with_generation(ColumnGenerationPolicy::GeneratedByDefaultIdentity),
                ColumnSchema::new("note", "TEXT", ColumnConstraint::NotNull),
            ],
        ),
        TableSchema::new(
            "immutable_gen_only",
            vec![
                ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey)
                    .with_generation(ColumnGenerationPolicy::GeneratedAlwaysIdentity),
                ColumnSchema::new("doubled", "INTEGER", ColumnConstraint::NotNull)
                    .with_generation(ColumnGenerationPolicy::GeneratedExpression { stored: false }),
            ],
        ),
    ];

    // Identical `.lark` acceptance/rejection across all 3 dialects (`0` `sqlite_auto_rowid_pk` special-casing!):
    for dialect in [
        SqlDialectKind::Sqlite,
        SqlDialectKind::Postgres,
        SqlDialectKind::MySql,
    ] {
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Write, dialect)
        else {
            panic!("expected LarkGrammar");
        };
        let must_accept = vec![
            "INSERT INTO ident_always (title) VALUES ('hello');".to_string(),
            "INSERT INTO manual_pk (id, note) VALUES (1, 'explicit');".to_string(),
            "INSERT INTO manual_pk VALUES (1, 'positional');".to_string(),
            "INSERT INTO by_default_pk (note) VALUES ('auto');".to_string(),
            "INSERT INTO by_default_pk (id, note) VALUES (7, 'override');".to_string(),
            "INSERT INTO by_default_pk VALUES (7, 'pos_override');".to_string(),
            // `id` (GeneratedAlwaysIdentity) and `title_len` (GeneratedExpression) remain readable in WHERE / SET RHS!
            "UPDATE ident_always SET title = 'patched' WHERE id = 1 AND title_len > 0;".to_string(),
            "DELETE FROM immutable_gen_only WHERE id = 1 AND doubled = 2;".to_string(),
        ];
        let must_reject = vec![
            // Explicit insert into GeneratedAlwaysIdentity or GeneratedExpression is forbidden:
            "INSERT INTO ident_always (id, title) VALUES (1, 'no');".to_string(),
            "INSERT INTO ident_always (title, title_len) VALUES ('no', 2);".to_string(),
            // Positional VALUES on table with GeneratedAlwaysIdentity / GeneratedExpression is suppressed:
            "INSERT INTO ident_always VALUES (1, 'no', 2);".to_string(),
            "INSERT INTO ident_always VALUES ('no');".to_string(),
            // `manual_pk.id` has `generation == None` -> required even on SQLite!
            "INSERT INTO manual_pk (note) VALUES ('missing_pk');".to_string(),
            // UPDATE SET on GeneratedAlwaysIdentity / GeneratedExpression is forbidden:
            "UPDATE ident_always SET id = 2 WHERE id = 1;".to_string(),
            "UPDATE ident_always SET title_len = 5 WHERE id = 1;".to_string(),
            // `immutable_gen_only` has 0 updatable and 0 insertable columns -> UPDATE and INSERT sealed!
            "UPDATE immutable_gen_only SET id = 2 WHERE id = 1;".to_string(),
            "UPDATE immutable_gen_only SET doubled = 4 WHERE id = 1;".to_string(),
            "INSERT INTO immutable_gen_only (id) VALUES (1);".to_string(),
        ];

        let suite = GrammarAuditSuite {
            name: format!("wave_m2_q1_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(Arc::unwrap_or_clone(lark)),
            must_accept: must_accept.clone(),
            must_reject: must_reject.clone(),
            max_step_micros_budget: 250_000,
        };
        GrammarVerifier::new(synthetic_tokenizer(), suite.grammar.clone())
            .unwrap()
            .verify_batch_suite(&suite)
            .unwrap();

        for ok_sql in &must_accept {
            assert!(
                bind_sql_for_dialect(ok_sql, dialect, Some(&schemas)).is_ok(),
                "bound_sql must accept grammar-accepted `{ok_sql}` on {dialect:?}"
            );
        }
        for bad_dml in [
            "INSERT INTO ident_always (id, title) VALUES (1, 'no');",
            "INSERT INTO ident_always (title, title_len) VALUES ('no', 2);",
            "INSERT INTO ident_always VALUES (1, 'no', 2);",
            "UPDATE ident_always SET id = 2 WHERE id = 1;",
            "UPDATE ident_always SET title_len = 5 WHERE id = 1;",
        ] {
            assert!(
                bind_sql_for_dialect(bad_dml, dialect, Some(&schemas)).is_err(),
                "bound_sql must reject `{bad_dml}` on {dialect:?}"
            );
        }
    }
}

#[test]
fn q1_values_only_insert_targets_coexist_with_select_sources() {
    use portia_sql::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};

    let generated = ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey)
        .with_generation(ColumnGenerationPolicy::GeneratedAlwaysIdentity);
    let schemas = [
        TableSchema::new("generated_ids", vec![generated]),
        TableSchema::new("open_table", vec![]),
        TableSchema::new(
            "manual_ids",
            vec![
                ColumnSchema::new("id", "INTEGER", ColumnConstraint::PrimaryKey)
                    .with_generation(ColumnGenerationPolicy::None),
            ],
        ),
    ];
    for dialect in [
        SqlDialectKind::Sqlite,
        SqlDialectKind::Postgres,
        SqlDialectKind::MySql,
    ] {
        for tier in [
            ReadGrammarTier::StrictContextFree,
            ReadGrammarTier::AnalyticalWithCteAndAliases,
        ] {
            let GrammarCartridgeSpec::LarkGrammar(source) =
                specialize_portable_lark_for_schemas_with_tier(
                    &schemas,
                    "start: (update_stmt | insert_stmt | delete_stmt) \";\"",
                    Mode::Write,
                    dialect,
                    &[],
                    None,
                    tier,
                )
            else {
                panic!("expected Write Lark")
            };
            let verifier = GrammarVerifier::new(
                synthetic_tokenizer(),
                GrammarUnderTest::Lark(Arc::unwrap_or_clone(source)),
            )
            .unwrap();
            let analytical = tier == ReadGrammarTier::AnalyticalWithCteAndAliases;
            for (sql, valid) in [
                ("INSERT INTO generated_ids VALUES (DEFAULT);", dialect != SqlDialectKind::Sqlite),
                ("INSERT INTO generated_ids VALUES (1);", false),
                ("INSERT INTO generated_ids SELECT id FROM manual_ids;", false),
                ("INSERT INTO open_table (x, y) VALUES (1, 2), (3, 4);", true),
                ("INSERT INTO open_table SELECT id FROM manual_ids;", analytical),
                ("INSERT INTO manual_ids (id) VALUES (1);", true),
                ("INSERT INTO manual_ids (id) SELECT id FROM manual_ids;", analytical),
                ("WITH ids AS (SELECT id FROM manual_ids) INSERT INTO manual_ids (id) SELECT id FROM ids;", analytical && dialect != SqlDialectKind::MySql),
                ("WITH ids AS (SELECT id FROM manual_ids) INSERT INTO generated_ids VALUES (DEFAULT);", analytical && dialect == SqlDialectKind::Postgres),
            ] {
                let trace = verifier.verify_string_greedy(sql).unwrap();
                assert_eq!(trace.is_accepted(), valid, "{dialect:?} {tier:?} {sql}: {trace:?}");
            }
        }
    }
}

#[test]
fn q4b_above_10k_rows_sqlite_delta_has_zero_cliff_and_turn_catalog_cache_runs_once() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let seed_db =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
            .unwrap();
    seed_db
        .execute_raw_setup(
            "CREATE TABLE big_ledger (id INTEGER PRIMARY KEY, balance INTEGER NOT NULL, tag TEXT NOT NULL);
             WITH RECURSIVE seq(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM seq WHERE x < 15000)
             INSERT INTO big_ledger SELECT x, x * 10, 'tier_' || (x % 5) FROM seq;",
        )
        .unwrap();
    drop(seed_db);

    let mut driver = LiveSqlSessionDriver::open(
        portia_sql::DbTarget::SqliteFile(tmp.path().into()),
        SessionWritePolicy::YoloWrites,
    )
    .unwrap();
    // Constructor discovered catalog once (`1` call) and populated the `(epoch, schema_version)` cache:
    assert_eq!(driver.backend().catalog_discovery_calls(), 1);

    assert_turn_grammar_matches_independent_mode_queries(&driver);
    driver.mark_all_tables_probed().unwrap();
    assert_eq!(
        driver.backend().catalog_discovery_calls(),
        1,
        "mark_all_tables_probed must hit the warm catalog cache"
    );

    assert_turn_grammar_matches_independent_mode_queries(&driver);
    assert_eq!(
        driver.backend().catalog_discovery_calls(),
        1,
        "Turn grammar preparation must execute 0 extra catalog queries on warm cache"
    );

    // Value-idempotent `UPDATE` on a 15,000-row table (`> 10,000` old cliff!) preserves `db_version == 0`:
    driver.execute_turn(
        Mode::Read,
        "SELECT id, balance FROM big_ledger WHERE id = 12345;",
        |_| unreachable!(),
    );
    let idem = driver.execute_turn(
        Mode::Write,
        "UPDATE big_ledger SET balance = 123450, tag = 'tier_0' WHERE id = 12345;",
        |_| unreachable!(),
    );
    assert!(idem.ok, "{:?}", idem.error);
    assert_eq!(idem.rows_affected, 1);
    assert_eq!(
        driver.db_version(),
        0,
        "value-idempotent UPDATE on 15,000-row table must keep db_version == 0 without 10,000-row cliff"
    );

    // Non-idempotent `UPDATE` on row 12,345 advances `db_version` and `table_versions["big_ledger"]` to `1`:
    assert!(driver.execute_turn(Mode::Read,
        "SELECT balance FROM big_ledger WHERE id = 12345;", |_| unreachable!()).ok);
    let real_upd = driver.execute_turn(
        Mode::Write,
        "UPDATE big_ledger SET balance = 999999 WHERE id = 12345;",
        |_| unreachable!(),
    );
    assert!(real_upd.ok);
    assert_eq!(driver.db_version(), 1);
    assert_eq!(real_upd.table_versions[&TableName::from("big_ledger")], 1);
    assert_eq!(
        driver.backend().catalog_discovery_calls(),
        1,
        "DML commit updates cached db_version without re-discovering unchanged schema"
    );

    // Direct `CREATE TABLE` on the underlying backend bumps `PRAGMA schema_version` -> invalidates cache immediately:
    driver
        .backend()
        .execute_raw_setup("CREATE TABLE added_table (id INTEGER PRIMARY KEY);")
        .unwrap();
    let refreshed = driver.inspect_schema_metadata().unwrap();
    assert!(refreshed.iter().any(|s| s.table_name == "added_table"));
    assert_eq!(driver.backend().catalog_discovery_calls(), 2);

    // External SQLite connection commit advances `PRAGMA data_version` / file change counter -> syncs cleanly:
    let ext_conn =
        SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(tmp.path().to_path_buf()), false)
            .unwrap();
    ext_conn
        .execute_raw_setup("INSERT INTO added_table VALUES (1);")
        .unwrap();
    drop(ext_conn);
    assert!(driver.db_version() >= 2);
    assert!(driver.sync_external_mutations());
}

#[derive(Debug, Clone, Copy)]
enum ReadStepSpec {
    AbortBeforeFirstRow,
    TruncatedNonEmpty,
    CompleteEmpty,
    CompleteNonEmpty,
}

#[derive(Debug, Clone)]
enum EpochWriteOp {
    Insert { key: i64, val: i64 },
    Update { key: i64, val: i64 },
    Delete { key: i64 },
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn proptest_read_completeness_monotonicity_and_result_sealing(
        steps in proptest::collection::vec(
            prop_oneof![
                Just(ReadStepSpec::AbortBeforeFirstRow),
                Just(ReadStepSpec::TruncatedNonEmpty),
                Just(ReadStepSpec::CompleteEmpty),
                Just(ReadStepSpec::CompleteNonEmpty),
            ],
            1..12
        )
    ) {
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
             INSERT INTO items VALUES (1, printf('%0128d', 1)), (2, printf('%0128d', 2));",
            SessionWritePolicy::ConfirmWrites,
        )
        .unwrap();
        driver.mark_all_tables_probed().unwrap();

        let mut model_prior = PriorReadState::Unread;
        for step in steps {
            let (budget, sql) = match step {
                ReadStepSpec::AbortBeforeFirstRow => (
                    SqlExecutionBudget {
                        max_materialized_rows: 0,
                        max_materialized_bytes: 1024 * 1024,
                        max_elapsed: Duration::from_secs(5),
                    },
                    "SELECT id, body FROM items ORDER BY id;",
                ),
                ReadStepSpec::TruncatedNonEmpty => (
                    SqlExecutionBudget {
                        max_materialized_rows: 1,
                        max_materialized_bytes: 1024 * 1024,
                        max_elapsed: Duration::from_secs(5),
                    },
                    "SELECT id, body FROM items ORDER BY id;",
                ),
                ReadStepSpec::CompleteEmpty => (
                    SqlExecutionBudget::default(),
                    "SELECT id, body FROM items WHERE id = 999;",
                ),
                ReadStepSpec::CompleteNonEmpty => (
                    SqlExecutionBudget::default(),
                    "SELECT id, body FROM items WHERE id = 1;",
                ),
            };
            driver.set_execution_budget(budget);
            let obs = driver.execute_turn(Mode::Read, sql, |_| unreachable!());
            prop_assert!(obs.ok);
            let rc = obs.read_completeness.expect("Mode::Read observation carries ReadCompleteness");
            model_prior = model_prior.record_read(rc);

            prop_assert_eq!(driver.task_epistemic_phase().prior_read, model_prior);
            let legal = driver.legal_modes().unwrap();
            let expect_result_legal = !model_prior.is_only_aborted_before_first_row();
            prop_assert_eq!(legal.as_slice().contains(&Mode::Result), expect_result_legal);
            prop_assert!(legal.as_slice().contains(&Mode::Abstain));

            let parsed_wire = parse_wire_resp(&format_observation_wire_chunk(&obs).unwrap());
            let wire_matches_rc = match rc {
                ReadCompleteness::AbortedBeforeFirstRow { .. } => matches!(
                    parsed_wire,
                    portia_sql::session::ParsedSqlToolResponse::ReadAbortedBeforeFirstRow { .. }
                ),
                ReadCompleteness::TruncatedAfterRows { .. } => matches!(
                    parsed_wire,
                    portia_sql::session::ParsedSqlToolResponse::ReadOk {
                        rows_truncated: true,
                        ..
                    }
                ),
                ReadCompleteness::CompleteEmpty | ReadCompleteness::CompleteRows { .. } => matches!(
                    parsed_wire,
                    portia_sql::session::ParsedSqlToolResponse::ReadOk {
                        rows_truncated: false,
                        ..
                    }
                ),
            };
            prop_assert!(wire_matches_rc);
        }
    }

    #[test]
    fn proptest_sqlite_hook_delta_matches_shadow_map_on_rowid_and_without_rowid(
        without_rowid in any::<bool>(),
        ops in proptest::collection::vec(
            prop_oneof![
                (1i64..6, 0i64..4).prop_map(|(key, val)| EpochWriteOp::Insert { key, val }),
                (1i64..6, 0i64..4).prop_map(|(key, val)| EpochWriteOp::Update { key, val }),
                (1i64..6).prop_map(|key| EpochWriteOp::Delete { key }),
            ],
            1..18
        )
    ) {
        let ddl = if without_rowid {
            "CREATE TABLE kv (k INT PRIMARY KEY, v INT NOT NULL) WITHOUT ROWID;"
        } else {
            "CREATE TABLE kv (k INTEGER PRIMARY KEY, v INT NOT NULL);"
        };
        let mut driver = LiveSqlSessionDriver::from_setup_sql(
            ddl,
            SessionWritePolicy::YoloWrites,
        )
        .unwrap();
        driver.mark_all_tables_probed().unwrap();

        let mut shadow: BTreeMap<i64, i64> = BTreeMap::new();
        let mut expected_version = 0u64;

        for op in ops {
            let sql = match op {
                EpochWriteOp::Insert { key, val } => {
                    format!("INSERT INTO kv (k, v) VALUES ({key}, {val});")
                }
                EpochWriteOp::Update { key, val } => {
                    format!("UPDATE kv SET v = {val} WHERE k = {key};")
                }
                EpochWriteOp::Delete { key } => {
                    format!("DELETE FROM kv WHERE k = {key};")
                }
            };
            let obs = driver.execute_turn(Mode::Write, &sql, |_| unreachable!());
            match op {
                EpochWriteOp::Insert { key, val } => {
                    if let std::collections::btree_map::Entry::Vacant(e) = shadow.entry(key) {
                        e.insert(val);
                        expected_version += 1;
                        prop_assert!(obs.ok);
                    } else {
                        prop_assert!(!obs.ok);
                    }
                }
                EpochWriteOp::Update { key, val } => {
                    prop_assert!(obs.ok);
                    if let Some(cur) = shadow.get_mut(&key) {
                        if *cur != val {
                            *cur = val;
                            expected_version += 1;
                        }
                    }
                }
                EpochWriteOp::Delete { key } => {
                    prop_assert!(obs.ok);
                    if shadow.remove(&key).is_some() {
                        expected_version += 1;
                    }
                }
            }
            prop_assert_eq!(driver.db_version(), expected_version);
            if obs.write_committed() {
                prop_assert!(driver.execute_turn(Mode::Read, "SELECT k, v FROM kv;", |_| unreachable!()).ok);
            }
        }
    }
}

#[test]
fn ddl_sketch_and_tabular_result_end_to_end_contracts() {
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier};
    use portia_core::GrammarCartridgeSpec;

    let setup = "PRAGMA foreign_keys = ON;
        CREATE TABLE dive_sites (
            site_code TEXT PRIMARY KEY,
            region TEXT NOT NULL
        );
        CREATE TABLE dives (
            dive_id INTEGER PRIMARY KEY,
            site_code TEXT NOT NULL REFERENCES dive_sites(site_code) ON DELETE RESTRICT,
            max_depth_m INTEGER NOT NULL CHECK (max_depth_m >= 40),
            tag_literal TEXT
        );
        CREATE TABLE empty_notes (
            note_id INTEGER PRIMARY KEY,
            body TEXT NOT NULL
        );
        CREATE VIEW v_deep_dives AS SELECT dive_id, site_code, max_depth_m FROM dives WHERE max_depth_m >= 100;
        INSERT INTO dive_sites VALUES ('KELP-1', 'North'), ('TRENCH-9', 'Abyss');
        INSERT INTO dives VALUES
            (101, 'KELP-1', 42, 'NULL'),
            (102, 'KELP-1', 55, '16361'),
            (103, 'KELP-1', 68, NULL),
            (104, 'TRENCH-9', 95, 'ok'),
            (105, 'TRENCH-9', 120, 'ok'),
            (106, 'TRENCH-9', 150, 'ok'),
            (107, 'TRENCH-9', 233, 'ok');";

    let mut driver =
        LiveSqlSessionDriver::from_setup_sql(setup, SessionWritePolicy::YoloWrites)
            .unwrap();
    let harness = synthetic_tokenizer();

    // 1. Turn-0 `SHOW TABLES;` renders clean `.sql` catalog lines (`-- <table> (<count> rows)` / `-- <view> (view)`):
    let show_obs = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(show_obs.ok);
    let show_wire = format_observation_wire_chunk(&show_obs).unwrap();
    assert!(!show_wire.contains("{\"columns\""), "{show_wire}");
    assert!(show_wire.contains("-- dive_sites (2 rows)"), "{show_wire}");
    assert!(show_wire.contains("-- dives (7 rows)"), "{show_wire}");
    assert!(show_wire.contains("-- empty_notes (0 rows)"), "{show_wire}");
    assert!(show_wire.contains("-- v_deep_dives (view)"), "{show_wire}");

    // 2. Batched `DESCRIBE dive_sites, dives, empty_notes;` is accepted by `.lark` AND executes in 1 turn,
    //    keeping `PriorReadState::Unread` and `DiscoveryPhase::Probing` unchanged while obeying Rule 1A & 1B:
    let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
        driver.payload_grammar_spec(Mode::Probe).unwrap()
    else {
        panic!("expected Probe LarkGrammar");
    };
    let probe_v = GrammarVerifier::new(harness.clone(), GrammarUnderTest::Lark(Arc::unwrap_or_clone(probe_lark))).unwrap();
    assert!(probe_v
        .verify_string_greedy("DESCRIBE dive_sites, dives, empty_notes;\n</sql>")
        .unwrap()
        .is_accepted());

    let batch_obs = driver.execute_turn(
        Mode::Probe,
        "DESCRIBE dive_sites, dives, empty_notes;",
        |_| unreachable!(),
    );
    assert!(batch_obs.ok);
    assert_eq!(driver.task_probes_executed(), 2);
    assert_eq!(driver.task_epistemic_phase().prior_read, PriorReadState::Unread);
    let ddl_wire = format_observation_wire_chunk(&batch_obs).unwrap();
    // Rule 1B: no duplicate `(N rows, pk: ..., fk: ...)` catalog skeleton above `CREATE TABLE`:
    assert!(!ddl_wire.contains("pk: dive_id, fk:"), "{ddl_wire}");
    assert!(ddl_wire.contains("-- table: dives (7 rows)\nCREATE TABLE dives ("), "{ddl_wire}");
    assert!(ddl_wire.contains("-- table: empty_notes (0 rows)"), "{ddl_wire}");
    // Inline S2_ddl_sketch value/range comments:
    assert!(ddl_wire.contains("-- pk, 0 distinct, 0 nulls"), "{ddl_wire}");
    assert!(ddl_wire.contains("-- pk, referenced key, 2 distinct, 0 nulls"), "{ddl_wire}");
    assert!(ddl_wire.contains("-- fk -> dive_sites.site_code, 2 distinct, 0 nulls"), "{ddl_wire}");
    assert!(!ddl_wire.contains("KELP-1") && !ddl_wire.contains("TRENCH-9"), "{ddl_wire}");
    assert!(ddl_wire.contains("-- vals: 'Abyss', 'North'"), "{ddl_wire}");
    assert!(ddl_wire.contains("-- range: 42..233 (7 distinct)"), "{ddl_wire}");
    // Rule 1A: `CHECK (...)` and `FOREIGN KEY (...)` appear as trailing table-level constraint lines:
    let col_pos = ddl_wire.find("max_depth_m INTEGER NOT NULL,").expect("max_depth_m column line");
    let chk_pos = ddl_wire.find("  CHECK (max_depth_m >= 40)").expect("trailing CHECK line");
    let fk_pos = ddl_wire
        .find("  FOREIGN KEY (site_code) REFERENCES dive_sites(site_code) ON DELETE RESTRICT")
        .expect("trailing FOREIGN KEY line");
    assert!(col_pos < chk_pos && chk_pos <= fk_pos, "{ddl_wire}");

    // 3. Un-gagged Read #2 + TEXT-only string functions:
    //    After Read #1 on `dives` (while `dive_sites` and `empty_notes` remain unread!), Read #2 on `dives`
    //    stays legal without forcing a JOIN, while `rtrim(dive_id)` on INTEGER PK is rejected by `.lark`:
    let r1 = driver.execute_turn(
        Mode::Read,
        "SELECT dive_id, max_depth_m, tag_literal FROM dives WHERE dive_id <= 103 ORDER BY dive_id;",
        |_| unreachable!(),
    );
    assert!(r1.ok && r1.rows.len() == 3);
    let r1_wire = format_observation_wire_chunk(&r1).unwrap();
    // Lossless `NULL` vs `'NULL'` and `16361` vs `'16361'` in `R2_psql_regress_out`:
    assert!(r1_wire.contains(" 101 | 42 | 'NULL' "), "{r1_wire}");
    assert!(r1_wire.contains(" 102 | 55 | '16361' "), "{r1_wire}");
    assert!(r1_wire.contains(" 103 | 68 | NULL "), "{r1_wire}");
    assert!(r1_wire.contains("\n(3 rows)\n"), "{r1_wire}");
    let portia_sql::session::ParsedSqlToolResponse::ReadOk { relation, .. } =
        parse_wire_resp(&r1_wire)
    else {
        panic!("expected ReadOk");
    };
    assert_eq!(relation.rows[0][2], portia_sql::SqlScalar::Text("NULL".into()));
    assert_eq!(relation.rows[1][2], portia_sql::SqlScalar::Text("16361".into()));
    assert_eq!(relation.rows[2][2], portia_sql::SqlScalar::Null);

    let GrammarCartridgeSpec::LarkGrammar(read2_lark) =
        driver.payload_grammar_spec(Mode::Read).unwrap()
    else {
        panic!("expected Read #2 LarkGrammar");
    };
    let read2_v = GrammarVerifier::new(harness, GrammarUnderTest::Lark(Arc::unwrap_or_clone(read2_lark))).unwrap();
    assert!(
        read2_v
            .verify_string_greedy("SELECT dive_id, site_code FROM dives WHERE max_depth_m >= 100;\n</sql>")
            .unwrap()
            .is_accepted(),
        "Read #2 on primary_table must NOT be prematurely gagged into an unread-table JOIN"
    );
    assert!(
        !read2_v
            .verify_string_greedy("SELECT rtrim(dive_id) FROM dives;\n</sql>")
            .unwrap()
            .is_accepted(),
        "TEXT-only string functions must reject rtrim(int_pk)"
    );
    assert!(
        read2_v
            .verify_string_greedy("SELECT rtrim(site_code) FROM dives;\n</sql>")
            .unwrap()
            .is_accepted(),
        "TEXT-only string functions must accept rtrim(text_col)"
    );

    // 4. cursor-based `Mode::Result` (`RETURN rows\n...`) attaches verified `last_read` rows at H = 0:
    let res_obs = driver.execute_turn(
        Mode::Result,
        "RETURN rows\nSummary: Returned 3 shallow dives.",
        |_| unreachable!(),
    );
    assert!(res_obs.ok);
    let resolved = *res_obs.resolved_result.expect("driver materialized resolved_result");
    assert_eq!(resolved.rows.len(), 3);
    assert_eq!(resolved.summary, "Returned 3 shallow dives.");
    assert_eq!(serde_json::json!(resolved.rows[0])["tag_literal"], "NULL");
    assert_eq!(serde_json::json!(resolved.rows[2])["tag_literal"], serde_json::Value::Null);

    // 5. Sympathetic FK write diagnostics + crisp `UPDATE N (APPLIED)` wire:
    driver.begin_new_task();
    driver.mark_all_tables_probed().unwrap();
    let fk_del = driver.execute_turn(
        Mode::Write,
        "DELETE FROM dive_sites WHERE site_code = 'KELP-1';",
        |_| unreachable!(),
    );
    assert!(!fk_del.ok);
    let fk_del_wire = format_observation_wire_chunk(&fk_del).unwrap();
    assert!(
        fk_del_wire.contains("(referenced by dives.site_code -> site_code)"),
        "{fk_del_wire}"
    );
    let fk_ins = driver.execute_turn(
        Mode::Write,
        "INSERT INTO dives VALUES (999, 'MISSING', 60, NULL);",
        |_| unreachable!(),
    );
    assert!(!fk_ins.ok);
    let fk_ins_wire = format_observation_wire_chunk(&fk_ins).unwrap();
    assert!(
        fk_ins_wire.contains("(outgoing fk site_code -> dive_sites.site_code)"),
        "{fk_ins_wire}"
    );

    let ok_upd = driver.execute_turn(
        Mode::Write,
        "UPDATE dives SET max_depth_m = 60 WHERE dive_id = 102;",
        |_| unreachable!(),
    );
    assert!(ok_upd.ok);
    let upd_wire = format_observation_wire_chunk(&ok_upd).unwrap();
    assert!(upd_wire.contains("<tool_response>\nUPDATE 1 (APPLIED)\n</tool_response>"), "{upd_wire}");

}

#[cfg(feature = "compiler-bridge")]
#[test]
#[ignore = "requires cached Qwen3 and Qwen3.5 checkpoints"]
fn abstain_ledge_uses_checkpoint_payload_starters() -> anyhow::Result<()> {
    use portia_sql::recipes::{
        elaborate_sql_scale_circuit_plan, resolve_recipe_wire_style, SqlRecipeSnapshot,
    };

    for family in ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3.5-0.8B-Base"] {
        let snapshot = SqlRecipeSnapshot::cached(family)?;
        let plan = elaborate_sql_scale_circuit_plan(
            &snapshot.tokenizer,
            &snapshot.topology,
            (&snapshot.config).into(),
            None,
            snapshot.config.resolve_router_layer(None)?,
            None,
            resolve_recipe_wire_style(Some(family)),
        )?;
        let ledge = plan
            .shared_induction_ledges
            .iter()
            .find(|ledge| ledge.name == "payload_abstain_refusal_step0")
            .expect("Abstain payload starter ledge");
        let first_token = |s: &str| {
            let encoding = snapshot.tokenizer.encode(s, false).expect("encode starter");
            encoding.get_ids()[0]
        };
        assert_eq!(ledge.promote_token_id.get(), first_token("The"), "{family}");
        assert_eq!(
            ledge.suppress_token_ids.iter().map(|id| id.get()).collect::<Vec<_>>(),
            ["SELECT", "UPDATE", "INSERT", "DELETE"].map(first_token),
            "{family}"
        );
    }
    Ok(())
}
