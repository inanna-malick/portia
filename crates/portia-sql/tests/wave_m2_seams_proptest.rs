//! Wave-M2 comprehensive integration and property-test suite across `portia-sql`:
//! - `[S-3]` Cascading FK & multi-hop trigger `mutated_tables` + `pending_write_verifications`
//! - `[S-4a]` `ReadCompleteness` monotonic `PriorReadState` & sealed `Mode::Result` on `AbortedBeforeFirstRow`
//! - `[Q-1]` Dialect-invariant `ColumnGenerationPolicy` `.lark` (`llguidance` BPE verifier) & `bound_sql`
//! - `[Q-3a]` Zero `<tool_response>` coaching hints (`hint` deleted; veto messages clean)
//! - `[Q-4b]` `> 10,000`-row SQLite exact `O(affected_rows)` write delta + `(epoch, schema_version)` catalog cache

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::time::Duration;

use lark_bpe_proptest::{GrammarAuditSuite, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_core::{
    ColumnConstraint, ColumnGenerationPolicy, ColumnSchema, GrammarCartridgeSpec, Mode,
    PayloadGrammarAutomaton, PriorReadState, ReadCompleteness, SessionInterruptReply,
    SessionWritePolicy, TableSchema, WriteConfirmState,
};
use portia_runtime::CachedTurnGrammar;
use portia_sql::bound_sql::bind_sql_for_dialect;
use portia_sql::grammar_trie::compile_portable_lark_grammar_for_schemas_for_dialect;
use portia_sql::session::{
    format_observation_wire_chunk, LiveSqlSessionDriver, ObservationOperation, ReadPurpose,
    SqlExecutionBudget,
};
use portia_sql::{
    DbTarget, GuardedWriteError, QualifiedTableRef, SqlDialectKind, SqlWriteOp, SqlxMultiDbBackend,
    TableName,
};
use proptest::prelude::*;

fn synthetic_tokenizer() -> TokenizerHarness {
    let merges: Vec<Vec<u8>> = [
        "SELECT", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "FROM", "WHERE", "AND",
    ]
    .into_iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").expect("synthetic tokenizer")
}

fn parse_wire_json(wire: &str) -> serde_json::Value {
    let body = wire
        .split("<tool_response>\n")
        .nth(1)
        .expect("tool_response open tag")
        .split("\n</tool_response>")
        .next()
        .expect("tool_response close tag");
    serde_json::from_str(body).expect("valid tool_response JSON")
}

#[test]
fn s3_sqlite_cascade_and_trigger_mutated_tables_drive_verification_and_row_caps() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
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
        SessionWritePolicy::YoloWrites {
            max_write_rows: NonZeroUsize::new(2).unwrap(),
        },
    )
    .unwrap();
    driver.mark_all_tables_probed().unwrap();
    driver.execute_turn(Mode::Read, "SELECT * FROM routers;", |_| unreachable!());

    // 1 router + 2 cascaded flap_events + 2 triggered flap_audit = 5 affected rows > max_write_rows=2:
    let capped = driver.execute_turn(
        Mode::Write,
        "DELETE FROM routers WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert!(!capped.ok);
    assert_eq!(driver.db_version(), 0);

    driver.set_max_write_rows(10).unwrap();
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

    // Reading `untouched_children` is Candidate, while reading `flap_events` AND `flap_audit` are Verification:
    let cand = driver.execute_turn(
        Mode::Read,
        "SELECT * FROM untouched_children;",
        |_| unreachable!(),
    );
    assert_eq!(
        cand.operation,
        Some(ObservationOperation::SqlRead(ReadPurpose::Candidate))
    );
    for verify_tbl in ["flap_events", "flap_audit", "routers"] {
        let v_obs = driver.execute_turn(
            Mode::Read,
            &format!("SELECT * FROM {verify_tbl};"),
            |_| unreachable!(),
        );
        assert_eq!(
            v_obs.operation,
            Some(ObservationOperation::SqlRead(ReadPurpose::Verification)),
            "expected Verification purpose on cascaded/triggered table `{verify_tbl}`"
        );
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
            10,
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
    // `ON UPDATE CASCADE` + `ON DELETE SET NULL` (`pre.count == post.count`) also count toward `max_write_rows`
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
    let cap_err = set_null_db
        .execute_guarded_write(
            "DELETE FROM teams WHERE id = 1",
            "teams",
            SqlWriteOp::Delete,
            2,
            WriteConfirmState::Ready,
            None,
        )
        .unwrap_err();
    assert!(matches!(
        cap_err,
        GuardedWriteError::WriteRowCapExceeded {
            affected: 3,
            max_write_rows: 2
        }
    ));
    let ok_set_null = set_null_db
        .execute_guarded_write(
            "DELETE FROM teams WHERE id = 1",
            "teams",
            SqlWriteOp::Delete,
            3,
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

    assert!(matches!(
        GuardedWriteError::NonTransactionalEngine {
            table: "legacy".into(),
            engine: "MyISAM".into()
        }
        .to_string()
        .as_str(),
        s if s.contains("NonTransactionalEngine") && s.contains("MyISAM")
    ));
}

#[test]
fn s4a_and_q3a_incomplete_reads_seal_result_preserve_prior_witness_and_emit_clean_wire() {
    let mut driver = LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE logs (id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
         INSERT INTO logs VALUES (1, printf('%0256d', 1)), (2, printf('%0256d', 2));",
        5,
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
    let aborted_json = parse_wire_json(&aborted_wire);
    assert_eq!(
        aborted_json["completeness"],
        serde_json::json!("aborted_before_first_row")
    );
    assert!(aborted_json.get("hint").is_none());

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
    let trunc_json = parse_wire_json(&format_observation_wire_chunk(&trunc).unwrap());
    assert_eq!(
        trunc_json["completeness"],
        serde_json::json!("truncated_after_rows")
    );
    assert!(trunc_json.get("hint").is_none());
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

    // 3. Complete reads omit `"completeness"` and `"hint"` for exact calibration wire parity:
    driver.set_execution_budget(SqlExecutionBudget::default());
    let complete = driver.execute_turn(Mode::Read, "SELECT id FROM logs;", |_| unreachable!());
    let complete_json = parse_wire_json(&format_observation_wire_chunk(&complete).unwrap());
    assert!(complete_json.get("completeness").is_none());
    assert!(complete_json.get("hint").is_none());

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
            grammar: GrammarUnderTest::Lark(lark),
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

    let mut driver = LiveSqlSessionDriver::open_with_policy(
        tmp.path(),
        SessionWritePolicy::YoloWrites {
            max_write_rows: NonZeroUsize::new(10).unwrap(),
        },
    )
    .unwrap();
    // Constructor discovered catalog once (`1` call) and populated the `(epoch, schema_version)` cache:
    assert_eq!(driver.backend().catalog_discovery_calls(), 1);

    driver.mark_all_tables_probed().unwrap();
    assert_eq!(
        driver.backend().catalog_discovery_calls(),
        1,
        "mark_all_tables_probed must hit the warm catalog cache"
    );

    // `prepare_all_legal_mode_grammars` AND `CachedTurnGrammar::new(&driver)` (`legal_modes` + 6 modes)
    // must match identically and perform `0` additional catalog queries!
    let single_pass = driver.prepare_all_legal_mode_grammars().unwrap();
    let multi_call = CachedTurnGrammar::new(&driver).unwrap();
    assert_eq!(single_pass, multi_call);
    for mode in [
        Mode::Probe,
        Mode::Read,
        Mode::Write,
        Mode::Ask,
        Mode::Result,
        Mode::Abstain,
    ] {
        assert_eq!(
            single_pass.grammar_cartridge_spec(mode),
            multi_call.grammar_cartridge_spec(mode)
        );
    }
    assert_eq!(
        driver.backend().catalog_discovery_calls(),
        1,
        "7-call turn grammar preparation must execute 0 extra catalog queries on warm cache"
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
            5,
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

            let wire_json = parse_wire_json(&format_observation_wire_chunk(&obs).unwrap());
            prop_assert!(wire_json.get("hint").is_none());
            if rc.is_complete() {
                prop_assert!(wire_json.get("completeness").is_none());
            } else {
                prop_assert!(wire_json.get("completeness").is_some());
            }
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
        let mut driver = LiveSqlSessionDriver::from_setup_sql_with_policy(
            ddl,
            SessionWritePolicy::YoloWrites {
                max_write_rows: NonZeroUsize::new(10).unwrap(),
            },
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
        }
    }
}
