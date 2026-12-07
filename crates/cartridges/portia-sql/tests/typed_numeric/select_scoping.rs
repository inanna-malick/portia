use super::*;

fn check_physical_qualifiers(tokenizer: TokenizerHarness) {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = [
        "shipments",
        "dispatches",
        "freight_bins",
        "routes",
        "drivers",
        "depots",
    ]
    .into_iter()
    .map(|name| {
        TableSchema::new(
            name,
            vec![col_pk("id", "INTEGER"), col_nn("weight", "INTEGER")],
        )
    })
    .collect();
    for tier in [
        ReadGrammarTier::StrictContextFree,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ] {
        let grammar = specialize_portable_lark_for_schemas_with_tier(
            &schemas,
            "start: select_stmt \";\"",
            Mode::Read,
            SqlDialectKind::Sqlite,
            &[],
            None,
            tier,
        );
        {
            let lark = extract_lark(grammar);
            eprintln!("{tier:?} six-relation grammar: {} bytes", lark.len());
            let verifier = GrammarVerifier::with_limits(
                tokenizer.clone(),
                GrammarUnderTest::Lark(lark),
                lark_bpe_proptest::worker_parser_limits(),
            )
            .unwrap();
            // Six relations exceed the native qualifier budget, so the grammar
            // stops tracking frame membership and defers those names to the
            // binder. It must still accept every query the binder accepts; an
            // over-wide grammar is safe because the binder runs before SQLite.
            for (sql, binds) in [
                ("SELECT freight_bins.weight FROM shipments JOIN dispatches ON shipments.id = dispatches.id JOIN freight_bins ON dispatches.id = freight_bins.id;", true),
                ("SELECT freight_bins.weight FROM shipments JOIN dispatches ON shipments.id = dispatches.id;", false),
                ("SELECT shipments.id FROM shipments JOIN dispatches ON shipments.id = dispatches.id WHERE freight_bins.weight = 2;", false),
                ("SELECT shipments.id FROM shipments JOIN dispatches ON freight_bins.id = dispatches.id JOIN freight_bins ON dispatches.id = freight_bins.id;", false),
                ("SELECT freight_bins.weight FROM shipments;", false),
                ("SELECT ABS(-shipments.weight+dispatches.weight) FROM shipments JOIN dispatches ON shipments.id=dispatches.id;", true),
                ("SELECT ABS(-shipments.weight+dispatches.weight) FROM shipments;", false),
                ("SELECT SUM(shipments.weight*dispatches.weight+freight_bins.weight) AS total FROM shipments JOIN dispatches ON shipments.id=dispatches.id JOIN freight_bins ON dispatches.id=freight_bins.id;", true),
                ("SELECT SUM(shipments.weight*dispatches.weight+freight_bins.weight) AS total FROM shipments JOIN dispatches ON shipments.id=dispatches.id;", false),
                ("SELECT freight_bins.weight FROM shipments s JOIN dispatches d ON s.id = d.id;", false),
                ("SELECT s.id FROM shipments s JOIN dispatches d ON s.id = d.id WHERE \"FREIGHT_BINS\".weight = 2;", false),
            ] {
                assert_eq!(portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), binds, "{sql}");
                let verdict = verifier.verify_str_with_item_ceiling(sql, lark_bpe_proptest::worker_parser_limits().step_max_items).unwrap_or_else(|err| panic!("{tier:?} {sql}: {err}"));
                eprintln!("{tier:?} {sql}: {verdict:?}");
                if binds {
                    assert!(verdict.is_accepted(), "{tier:?} {sql}: {verdict:?}");
                }
            }
        }
    }
}

#[test]
fn physical_qualifiers_follow_the_visible_from_frame() {
    check_physical_qualifiers(synthetic_sql_tokenizer());
}

#[test]
fn physical_qualifiers_follow_the_visible_from_frame_under_qwen_masks() {
    if let Some((path, tokenizer)) = cached_qwen35_tokenizer() {
        eprintln!("Physical qualifier matcher tokenizer {}", path.display());
        check_physical_qualifiers(tokenizer);
    } else {
        assert!(
            std::env::var_os("PORTIA_REQUIRE_QWEN_TOKENIZER").is_none(),
            "Qwen tokenizer fixture required"
        );
    }
}

/// Keep the fifth disclosure from narrowing valid SQL. Source checks for a
/// complex projected expression move to the binder on this boundary.
#[test]
fn fifth_disclosure_keeps_direct_owners_and_binds_arithmetic_before_execution() {
    let missing = "SELECT SUM(t1.v*t3.v) FROM t1 JOIN t2 ON t1.id=t2.id;";
    let late_join = "SELECT SUM(t1.v*t3.v) FROM t1 JOIN t2 ON t1.id=t2.id JOIN t3 ON t2.id=t3.id;";
    let (_, closing) = portia_core::relay::format_assistant_turn_payload_framing("", Mode::Read, "", "");

    for count in [4, 5] {
        let ddl = (1..=count)
            .map(|i| format!(
                "CREATE TABLE t{i}(id INTEGER PRIMARY KEY, v INTEGER NOT NULL); INSERT INTO t{i} VALUES(1,{i});"
            ))
            .collect::<String>();
        let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
            &ddl, portia_core::SessionWritePolicy::ConfirmWrites,
        ).unwrap();
        driver.mark_all_tables_probed().unwrap();
        let (_, schemas) = driver.inspect_epistemic_schema_state().unwrap();
        assert_eq!(schemas.len(), count);
        let source = extract_lark(driver.payload_grammar_spec(Mode::Read).unwrap());
        let limits = lark_bpe_proptest::worker_parser_limits();
        let verifier = GrammarVerifier::with_limits(
            synthetic_sql_tokenizer(), GrammarUnderTest::Lark(source), limits.clone(),
        ).unwrap();
        // Above the native qualifier budget the grammar stops speculating
        // frame membership and leaves those names to the SQL binder.
        let wide = count > 4;
        for (sql, binds) in [
            (missing, false),
            (late_join, true),
            ("SELECT t3.v FROM t1 JOIN t2 ON t1.id=t2.id;", false),
            ("SELECT t1.v,t3.v FROM t1 JOIN t2 ON t1.id=t2.id;", false),
            ("SELECT t3.v,t1.v FROM t1 JOIN t2 ON t1.id=t2.id;", false),
            ("SELECT t1.v,t3.v FROM t1 JOIN t2 ON t1.id=t2.id JOIN t3 ON t2.id=t3.id;", true),
            ("SELECT t3.* FROM t1 JOIN t2 ON t1.id=t2.id;", false),
            ("SELECT SUM(t1.v*t3.unknown_field) FROM t1 JOIN t3 ON t1.id=t3.id;", false),
            ("SELECT t1.v FROM t1 JOIN t2 ON t3.id=t2.id JOIN t3 ON t2.id=t3.id;", false),
        ] {
            assert_eq!(
                portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
                binds, "tables={count} {sql}",
            );
            let body = format!("{sql}{closing}");
            let verdict = verifier.verify_str_with_item_ceiling(&body, limits.step_max_items).unwrap();
            // A frame inside the native budget must reject an out-of-frame
            // name. A wider frame defers it to the binder, which still refuses
            // to execute, so only the binder-legal direction is mandatory.
            if binds || !wide {
                assert!(verdict.is_accepted() == binds, "tables={count} {sql}: {verdict:?}");
            }
            if sql.contains("unknown_field") {
                assert!(!verdict.is_accepted(), "tables={count} {sql}: {verdict:?}");
            }
        }
        assert!(portia_sql::bind_sql_for_dialect(missing, SqlDialectKind::Sqlite, Some(&schemas)).is_err());
        if wide {
            // A deferred frame name still has to survive the binder.
            for deferred in [
                "SELECT t3.v FROM t1 JOIN t2 ON t1.id=t2.id;",
                "SELECT t1.v,t3.v FROM t1 JOIN t2 ON t1.id=t2.id;",
                "SELECT t3.v,t1.v FROM t1 JOIN t2 ON t1.id=t2.id;",
                "SELECT t3.* FROM t1 JOIN t2 ON t1.id=t2.id;",
                "SELECT t1.v FROM t1 JOIN t2 ON t3.id=t2.id JOIN t3 ON t2.id=t3.id;",
            ] {
                assert!(
                    portia_sql::bind_sql_for_dialect(deferred, SqlDialectKind::Sqlite, Some(&schemas)).is_err(),
                    "{deferred}",
                );
            }
        }
        let rejected = driver.execute_turn(Mode::Read, missing, |_| unreachable!());
        assert!(!rejected.ok);
        assert!(rejected.error.unwrap().starts_with("GrammarTrieValidationError:"));
        assert_eq!(driver.task_db_reads_executed(), 0);

        let accepted = driver.execute_turn(Mode::Read, late_join, |_| unreachable!());
        assert!(accepted.ok, "{accepted:?}");
        assert_eq!(driver.task_db_reads_executed(), 1);
        assert_eq!(driver.session_last_read_rows(), &[vec![serde_json::json!(3)]]);
    }
}

#[test]
fn inferred_cte_keeps_the_single_source_of_a_computed_projection() {
    let mut schemas: Vec<_> = ["entries", "labels", "routes", "events", "notes"]
        .into_iter()
        .map(|name| TableSchema::new(name, vec![col_pk("id", "INTEGER")]))
        .collect();
    schemas[0].columns.push(col_nn("caption", "TEXT"));
    let grammar = compile_portable_lark_grammar_for_schemas_for_dialect(
        &schemas, Mode::Read, SqlDialectKind::Sqlite,
    );
    let verifier = build_sql_verifier(grammar);
    for (source, comparison, accepted) in [
        ("entries", ">0", true),
        ("entries", "> 0", true),
        ("labels", ">0", false),
    ] {
        let sql = format!(
            "WITH ranks AS (SELECT caption AS label,CASE WHEN instr(lower('draft'),lower(caption)){comparison} THEN 1 ELSE NULL END AS priority FROM {source} WHERE id>0) SELECT label,priority FROM ranks;"
        );
        assert_eq!(
            portia_sql::bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
            accepted, "{sql}",
        );
        let verdict = verifier.verify_string_greedy(&sql).unwrap();
        // Five relations defer CTE projection ownership to the binder, which
        // rejects the wrong source. The grammar must keep the legal one.
        if accepted {
            assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
        }
    }
}

#[test]
fn fifth_disclosure_defers_projected_correlation_ownership_to_the_binder() {
    let mut driver = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE t1(id INTEGER PRIMARY KEY,v INTEGER,outer_value INTEGER);
         CREATE TABLE t2(id INTEGER PRIMARY KEY,v INTEGER);
         CREATE TABLE t3(id INTEGER PRIMARY KEY,v INTEGER);
         CREATE TABLE t4(id INTEGER PRIMARY KEY,v INTEGER);
         CREATE TABLE t5(id INTEGER PRIMARY KEY,v INTEGER,outer_value INTEGER);
         INSERT INTO t1 VALUES(1,2,7);
         INSERT INTO t2 VALUES(1,10);
         INSERT INTO t3 VALUES(1,7),(2,11);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let (_, schemas) = driver.inspect_epistemic_schema_state().unwrap();
    let source = extract_lark(driver.payload_grammar_spec(Mode::Read).unwrap());
    let (_, close) = portia_core::relay::format_assistant_turn_payload_framing("", Mode::Read, "", "");
    let cases = [
        ("outer_value", Some(14)),
        ("t1.outer_value", Some(14)),
        ("t5.outer_value", None),
        ("t3.v", Some(22)),
    ].map(|(operand, result)| {
        let sql = format!("SELECT SUM(t1.v*(SELECT MAX(t3.v) FROM t3 WHERE t3.v={operand})) FROM t1 JOIN t2 ON t1.id=t2.id;");
        assert_eq!(portia_sql::bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), result.is_some(), "{sql}");
        let actual = driver.backend().query_readonly(&sql, Default::default(), None);
        match result {
            Some(value) => assert_eq!(actual.unwrap().rows, vec![vec![serde_json::json!(value)]], "{sql}"),
            None => {
                assert!(actual.is_err(), "{sql}");
                let response = driver.execute_turn(Mode::Read, &sql, |_| unreachable!());
                assert!(!response.ok, "{sql}");
                assert!(response.error.unwrap().starts_with("GrammarTrieValidationError:"));
                assert_eq!(driver.task_db_reads_executed(), 0);
            }
        }
        format!("{sql}{close}")
    });
    let mut tokenizers = vec![synthetic_sql_tokenizer()];
    if let Some((_, qwen)) = cached_qwen35_tokenizer() {
        tokenizers.push(qwen);
    } else {
        assert!(std::env::var_os("PORTIA_REQUIRE_QWEN_TOKENIZER").is_none(), "Qwen tokenizer fixture required");
    }
    let limits = lark_bpe_proptest::worker_parser_limits();
    for tokenizer in tokenizers {
        let verifier = GrammarVerifier::with_limits(tokenizer, GrammarUnderTest::Lark(source.clone()), limits.clone()).unwrap();
        for sql in &cases {
            let verdict = verifier.verify_str_with_item_ceiling(sql, limits.step_max_items).unwrap();
            assert!(verdict.is_accepted(), "{sql}: {verdict:?}");
        }
    }
}

#[test]
fn multi_operand_physical_projection_qwen_masks() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier::*};
    let Some((path, tokenizer)) = cached_qwen35_tokenizer() else {
        assert!(
            std::env::var_os("PORTIA_REQUIRE_QWEN_TOKENIZER").is_none(),
            "Qwen tokenizer fixture required"
        );
        return;
    };
    eprintln!("multi-operand tokenizer {}", path.display());
    let schemas: Vec<_> = ["t1", "t2", "t3", "t4", "Invoice", "InvoiceLine"]
        .into_iter()
        .map(|name| {
            let mut columns = vec![
                col_pk("id", "INTEGER"),
                col_nn("a", "INTEGER"),
                col_nn("b", "INTEGER"),
            ];
            if matches!(name, "Invoice" | "InvoiceLine") {
                columns.push(col_nn("InvoiceId", "INTEGER"));
            }
            if name == "InvoiceLine" {
                columns.extend([
                    col_nn("UnitPrice", "NUMERIC"),
                    col_nn("Quantity", "INTEGER"),
                ]);
            }
            TableSchema::new(name, columns)
        })
        .collect();
    let ddl: String = schemas
        .iter()
        .map(|table| {
            let cols: Vec<_> = table
                .columns
                .iter()
                .map(|c| {
                    let constraint = if c.constraint.is_primary_key() {
                        "PRIMARY KEY"
                    } else {
                        "NOT NULL"
                    };
                    format!("{} {} {constraint}", c.name, c.col_type)
                })
                .collect();
            format!("CREATE TABLE {}({});", table.table_name, cols.join(","))
        })
        .collect();
    let mut session = portia_sql::LiveSqlSessionDriver::from_setup_sql(
        &ddl,
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    session.mark_all_tables_probed().unwrap();
    let started = std::time::Instant::now();
    let mounted = session.payload_grammar_spec(Mode::Read).unwrap();
    let cold_us = started.elapsed().as_micros();
    let started = std::time::Instant::now();
    let warm = session.payload_grammar_spec(Mode::Read).unwrap();
    let warm_us = started.elapsed().as_micros();
    assert_eq!(mounted, warm);
    eprintln!("six-table live payload_grammar_spec cold {cold_us} us, repeat {warm_us} us");
    let mut failed = vec![];
    for tier in [StrictContextFree, AnalyticalWithCteAndAliases] {
        let specialization = std::time::Instant::now();
        let grammar = specialize_portable_lark_for_schemas_with_tier(
            &schemas,
            "start: select_stmt \";\"",
            Mode::Read,
            SqlDialectKind::Sqlite,
            &[],
            None,
            tier,
        );
        let source = extract_lark(grammar);
        let source_micros = specialization.elapsed().as_micros();
        eprintln!("multi-operand {tier:?} source_bytes {}", source.len());
        if let Ok(dir) = std::env::var("PORTIA_SQL_TEST_GRAMMAR_DUMP") {
            std::fs::write(
                std::path::Path::new(&dir).join(format!("anneal-six-{tier:?}.lark")),
                &source,
            )
            .unwrap();
        }
        let limits = lark_bpe_proptest::worker_parser_limits();
        let matcher_init = std::time::Instant::now();
        let verifier = GrammarVerifier::with_limits(
            tokenizer.clone(),
            GrammarUnderTest::Lark(source),
            limits.clone(),
        )
        .unwrap();
        let init_micros = matcher_init.elapsed().as_micros();
        eprintln!("multi-operand {tier:?} six-table source generation {source_micros} us, two native Rust parsers {init_micros} us");
        for (name, sql, valid, grammatical) in [
            (
                "product",
                "SELECT SUM(t1.a*t2.b) FROM t1 JOIN t2 ON t1.id=t2.id;",
                true,
                true,
            ),
            (
                "naked_difference",
                "SELECT t1.a-t2.b FROM t1 JOIN t2 ON t1.id=t2.id;",
                true, true,
            ),
            (
                "invoice_aliased_product",
                "SELECT SUM(il.UnitPrice*il.Quantity) FROM InvoiceLine il JOIN Invoice i ON il.InvoiceId=i.InvoiceId;",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            (
                "strict_then_analytical_union",
                "SELECT t1.a FROM t1 UNION ALL SELECT x.b FROM t2 AS x;",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            (
                "analytical_then_strict_union",
                "SELECT x.b FROM t2 AS x UNION ALL SELECT t1.a FROM t1;",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            (
                "derived_strict_core",
                "SELECT * FROM (SELECT t1.a FROM t1);",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            // Six relations exceed MAX_SCOPED_QUALIFIER_RELATIONS (4), so analytical
            // derived/CTE projections defer frame membership to bind_sql_for_dialect
            // (matching `missing` below); the 4-relation scoped check below asserts mask rejection.
            (
                "derived_missing",
                "SELECT * FROM (SELECT t3.a FROM t1);",
                false,
                tier == AnalyticalWithCteAndAliases,
            ),
            (
                "cte_missing",
                "WITH operands AS (SELECT t1.a AS x,t3.b AS y FROM t1 JOIN t2 ON t1.id=t2.id) SELECT SUM(x*y) FROM operands;",
                false,
                tier == AnalyticalWithCteAndAliases,
            ),
            (
                "cte_unnamed_aggregate",
                "WITH measures AS (SELECT SUM(t1.a*t2.b) FROM t1 JOIN t2 ON t1.id=t2.id) SELECT * FROM measures;",
                true,false,
            ),
            (
                "cte_declared_aggregate",
                "WITH measures(amount) AS (SELECT SUM(t1.a*t2.b) FROM t1 JOIN t2 ON t1.id=t2.id) SELECT * FROM measures;",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            (
                "cte_alias_control",
                "WITH operands AS (SELECT lhs.a AS x,rhs.b AS y FROM t1 AS lhs JOIN t2 AS rhs ON lhs.id=rhs.id) SELECT SUM(operands.x*operands.y) FROM operands;",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            (
                "cte_product",
                "WITH operands AS (SELECT t1.a AS x,t2.b AS y FROM t1 JOIN t2 ON t1.id=t2.id) SELECT SUM(x*y) FROM operands;",
                true, tier == AnalyticalWithCteAndAliases,
            ),
            (
                "difference",
                "SELECT SUM(t1.a)-SUM(t2.b) FROM t1 JOIN t2 ON t1.id=t2.id;",
                true,
                true,
            ),
            (
                "same_table_aliased",
                "SELECT SUM(x.a*x.b) FROM t1 AS x JOIN t2 AS y ON x.id=y.id;",
                true,
                tier == AnalyticalWithCteAndAliases,
            ),
            (
                "same_table",
                "SELECT SUM(t1.a*t1.b) FROM t1 JOIN t2 ON t1.id=t2.id;",
                true,
                true,
            ),
            (
                "coalesce",
                "SELECT COALESCE(t1.a,t2.b) FROM t1 JOIN t2 ON t1.id=t2.id;",
                true,
                true,
            ),
            (
                "missing",
                "SELECT SUM(t1.a*t3.b) FROM t1 JOIN t2 ON t1.id=t2.id;",
                false,
                true,
            ),
            (
                "late_join",
                "SELECT SUM(t1.a*t3.b) FROM t1 JOIN t2 ON t1.id=t2.id JOIN t3 ON t2.id=t3.id;",
                true,
                true,
            ),
        ] {
            assert_eq!(
                portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
                valid,
                "{name}"
            );
            let started = std::time::Instant::now();
            let trace = verifier.verify_str_with_item_ceiling(sql, limits.step_max_items);
            eprintln!(
                "projection {}",
                serde_json::json!({"tier":format!("{tier:?}"),"case":name,"sql":sql,"expected_accept":grammatical,"binder_accepts":valid,
                    "wall_us":started.elapsed().as_micros() as u64,"trace":trace.as_ref().map_err(ToString::to_string)})
            );
            if !trace.is_ok_and(|t| t.is_accepted() == grammatical) {
                failed.push((tier, name));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
    let limits = lark_bpe_proptest::worker_parser_limits();
    let scoped = specialize_portable_lark_for_schemas_with_tier(
        &schemas[..4],
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        AnalyticalWithCteAndAliases,
    );
    let scoped_verifier = GrammarVerifier::with_limits(
        tokenizer,
        GrammarUnderTest::Lark(extract_lark(scoped)),
        limits.clone(),
    )
    .unwrap();
    for rejected in [
        "SELECT * FROM (SELECT t3.a FROM t1);",
        "WITH operands AS (SELECT t1.a AS x,t3.b AS y FROM t1 JOIN t2 ON t1.id=t2.id) SELECT SUM(x*y) FROM operands;",
        "SELECT SUM(t1.a*t3.b) FROM t1 JOIN t2 ON t1.id=t2.id;",
    ] {
        let trace = scoped_verifier
            .verify_str_with_item_ceiling(rejected, limits.step_max_items)
            .unwrap();
        assert!(!trace.is_accepted(), "4-table scoped mask accepted {rejected}: {trace:?}");
    }
}

#[test]
fn joined_numeric_literals_preserve_suffixes_and_column_scope() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};

    let schemas: Vec<_> = ["shipments", "dispatches", "depots"]
        .into_iter()
        .map(|table| {
            TableSchema::new(
                table,
                vec![col_pk("id", "INTEGER"), col_nn("weight", "NUMERIC")],
            )
        })
        .collect();
    let grammar = specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    );
    let physical = "FROM shipments JOIN dispatches ON shipments.id=dispatches.id";
    let aliased = "FROM shipments AS s JOIN dispatches AS d ON s.id=d.id";
    let suite = GrammarAuditSuite {
        name: "joined_numeric_literals".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(grammar)),
        must_accept: vec![
            format!("SELECT ABS(-42 * 17), dispatches.weight {physical};"),
            format!("SELECT ABS(-42 * 17) AS amount, dispatches.weight {physical};"),
            format!("SELECT ABS(-42 * 17), SUM(dispatches.weight) {physical} GROUP BY shipments.id;"),
            format!("SELECT ABS(-shipments.weight+dispatches.weight) {physical};"),
            format!("SELECT shipments.weight*(.5e+2+dispatches.weight) {physical};"),
            format!("SELECT s.weight {aliased} WHERE s.weight>=(5e-2) AND d.weight=(5.+s.weight);"),
            format!("SELECT SUM(s.weight*(1e+2+d.weight)) {aliased};"),
            format!("SELECT SUM(CASE WHEN shipments.weight>0 THEN shipments.weight ELSE dispatches.weight END*((1e-1+dispatches.weight))) {physical};"),
            format!("SELECT SUM(dispatches.weight)+((1*SUM(shipments.weight))) {physical};"),
            format!("SELECT shipments.weight+(dispatches.weight) {physical};"),
            format!("SELECT shipments.weight+(ABS(dispatches.weight)) {physical};"),
            format!("SELECT shipments.weight+((dispatches.weight)) {physical};"),
            format!("SELECT shipments.weight*(-dispatches.weight) {physical};"),
            format!("SELECT shipments.weight,dispatches.weight {physical} ORDER BY shipments.weight;"),
            format!("SELECT shipments.weight {physical} UNION SELECT dispatches.weight {physical};"),
            format!("SELECT * FROM (SELECT shipments.weight {physical} UNION SELECT dispatches.weight {physical});"),
            format!("SELECT MAX(NOT -shipments.weight) {physical};"),
            format!("SELECT MAX(shipments.weight,dispatches.weight) {physical};"),
        ],
        must_reject: vec![
            format!("SELECT ABS(-42 * 17), depots.weight {physical};"),
            format!("SELECT ABS(-42 * 17) AS amount, depots.weight {physical};"),
            format!("SELECT ABS(-42 * 17), SUM(dispatches.weight) {physical};"),
            format!("SELECT ABS(-shipments.weight+depots.weight) {physical};"),
            format!("SELECT shipments.weight*(.5e+2+depots.weight) {physical};"),
            format!("SELECT MAX(shipments.weight,depots.weight) {physical};"),
            format!("SELECT shipments.weight {physical} ORDER BY shipments.weight UNION SELECT dispatches.weight {physical};"),
            format!("SELECT * FROM (SELECT shipments.weight {physical} ORDER BY shipments.weight UNION SELECT dispatches.weight {physical});"),
            format!("SELECT s.weight {aliased} WHERE d.weight=(5.+shipments.weight);"),
            format!("SELECT shipments.weight*(1e+) {physical};"),
            format!("SELECT shipments.weight+((*dispatches.weight)) {physical};"),
        ],
        max_step_micros_budget: 200_000,
    };
    verify_suite_on_synthetic_and_qwen35(&suite);
}

#[test]
fn wide_physical_scopes_remain_binder_checked() {
    let schemas: Vec<_> = (0..7)
        .map(|n| TableSchema::new(format!("relation_{n}"), vec![col_pk("id", "INTEGER")]))
        .collect();
    for (sql, valid) in [
        (
            "SELECT other.id FROM relation_0 a JOIN relation_1 other ON other.id = a.id;",
            true,
        ),
        (
            "SELECT relation_6.id FROM relation_0 a JOIN relation_1 b ON b.id = a.id;",
            false,
        ),
        ("SELECT relation_0.id FROM relation_0 a;", false),
        ("SELECT relation_6.id FROM relation_0 AS relation_6;", true),
    ] {
        assert_eq!(
            portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
            valid,
            "{sql}"
        );
    }
}

#[test]
fn catalog_spelling_aliases_use_standard_grouped_projection_states() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};

    let schemas = [
        TableSchema::new("entries", vec![col_pk("id", "INTEGER"), col_nn("v", "INTEGER")]),
        TableSchema::new("labels", vec![col_pk("id", "INTEGER"), col_nn("label", "TEXT")]),
    ];
    let tokenizer = cached_qwen35_tokenizer().map_or_else(synthetic_sql_tokenizer, |(_, tok)| tok);
    for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::Postgres] {
        let lark = specialize_portable_lark_for_schemas_with_tier(
            &schemas, "start: select_stmt \";\"", Mode::Read, dialect, &[], None,
            ReadGrammarTier::AnalyticalWithCteAndAliases,
        );
        let limits = lark_bpe_proptest::worker_parser_limits();
        let verifier = GrammarVerifier::with_limits(
            tokenizer.clone(), GrammarUnderTest::Lark(extract_lark(lark)), limits.clone(),
        ).unwrap();
        for (sql, accepted) in [
            ("SELECT ABS(labels.v)+1 FROM entries AS labels;", true),
            ("SELECT ABS(fresh.v)+1 FROM entries AS fresh;", true),
            ("SELECT COUNT(labels.v) FROM entries AS labels;", true),
            ("SELECT labels.v,COUNT(labels.v) FROM entries AS labels GROUP BY labels.v;", true),
            ("SELECT fresh.v,COUNT(fresh.v) FROM entries AS fresh GROUP BY fresh.v;", true),
            ("SELECT labels.v,COUNT(labels.v) FROM entries AS labels;", false),
            ("SELECT COUNT(labels.v),labels.v FROM entries AS labels;", false),
            ("SELECT fresh.v,COUNT(fresh.v) FROM entries AS fresh;", false),
            ("SELECT labels.label FROM entries AS labels;", false),
            ("SELECT ABS(labels.v)+1 FROM entries AS fresh;", false),
        ] {
            let verdict = verifier.verify_str_with_item_ceiling(sql, limits.step_max_items)
                .unwrap_or_else(|err| panic!("{dialect:?} {sql}: {err}"));
            assert_eq!(verdict.is_accepted(), accepted, "{dialect:?} {sql}: {verdict:?}");
            if accepted {
                portia_sql::bind_sql_for_dialect(sql, dialect, Some(&schemas)).unwrap();
            }
        }
    }
}

#[test]
fn postgres_folded_physical_names_cannot_enter_as_fresh_aliases() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = ["shipments", "freight_bins"]
        .into_iter()
        .map(|name| TableSchema::new(name, vec![col_pk("id", "INTEGER")]))
        .collect();
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Postgres,
        &[],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    for (sql, valid) in [
        ("SELECT FrEiGhT_BiNs.id FROM shipments s;", false),
        ("SELECT \"freight_bins\".id FROM shipments s;", false),
        ("SELECT cargo.id FROM freight_bins AS cargo;", true),
        ("SELECT FREIGHT_BINS.id FROM freight_bins;", true),
    ] {
        assert_eq!(
            portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Postgres, Some(&schemas)).is_ok(),
            valid,
            "{sql}"
        );
        assert_eq!(
            verifier
                .verify_str_with_item_ceiling(sql, 35_000)
                .unwrap()
                .is_accepted(),
            valid,
            "{sql}"
        );
    }
}

#[test]
fn nested_physical_qualifiers_respect_correlation_and_alias_hiding() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = ["shipments", "dispatches", "freight_bins"]
        .into_iter()
        .map(|name| {
            TableSchema::new(
                name,
                vec![
                    col_pk("id", "INTEGER"),
                    col_nn(&format!("{name}_only"), "INTEGER"),
                ],
            )
        })
        .collect();
    let grammar = specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    );
    let verifier = build_sql_verifier(grammar);
    for (sql, valid) in [
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches WHERE dispatches.id = shipments.id);", true),
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches ORDER BY dispatches.id DESC,dispatches.dispatches_only ASC LIMIT 1);", true),
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches ORDER BY dispatches.id DESC,freight_bins.id ASC LIMIT 1);", false),
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches WHERE ABS(dispatches.id) > 0 AND dispatches.id = shipments.id);", true),
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches WHERE dispatches.id = freight_bins.id);", false),
        ("SELECT s.id FROM shipments s WHERE EXISTS (SELECT 1 FROM dispatches WHERE dispatches.id = shipments.id);", false),
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches WHERE EXISTS (SELECT 1 FROM freight_bins WHERE freight_bins.id = shipments.id));", true),
        ("SELECT (SELECT freight_bins.id FROM dispatches) FROM shipments;", false),
        ("SELECT shipments.id FROM shipments WHERE EXISTS (SELECT 1 FROM dispatches JOIN freight_bins ON dispatches.id = freight_bins.id WHERE id = shipments.id);", false),
        ("SELECT freight_bins.id FROM shipments a JOIN dispatches b ON a.id = b.id;", false),
        ("SELECT freight_bins.id FROM shipments AS freight_bins;", true),
        ("SELECT ABS(freight_bins.shipments_only) FROM shipments AS freight_bins;", true),
        ("SELECT freight_bins.freight_bins_only FROM shipments AS freight_bins;", false),
        ("WITH freight_bins AS (SELECT id FROM shipments) SELECT freight_bins.id FROM freight_bins;", false),
        ("WITH readings AS (SELECT id FROM shipments) SELECT freight_bins.id FROM readings;", false),
        ("WITH ranks AS (SELECT shipments_only AS value_key,CASE WHEN shipments_only>0 THEN 1 ELSE NULL END AS priority FROM shipments WHERE shipments_only>0) SELECT value_key,priority FROM ranks;", true),
        ("WITH ranks AS (SELECT shipments_only AS value_key,CASE WHEN shipments_only>0 THEN 1 ELSE NULL END AS priority FROM dispatches WHERE dispatches_only>0) SELECT value_key,priority FROM ranks;", false),
    ] {
        assert_eq!(portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), valid, "{sql}");
        let verdict = verifier.verify_str_with_item_ceiling(sql, 35_000).unwrap();
        assert_eq!(verdict.is_accepted(), valid, "{sql}: {verdict:?}");
    }
}

#[test]
fn analytical_join_hops_are_bounded_per_select_scope() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    use std::fmt::Write;

    let schemas = (0..=6)
        .map(|idx| TableSchema::new(format!("t{idx}"), vec![col_pk("id", "INTEGER")]))
        .collect::<Vec<_>>();
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    let mut from = String::from("FROM t0");
    for count in 1..=6 {
        write!(from, " JOIN t{count} ON t0.id=t{count}.id").unwrap();
        let sql = format!("SELECT t0.id {from};");
        let verdict = verifier.verify_string_greedy(&sql).unwrap();
        assert_eq!(verdict.is_accepted(), count <= 4, "{sql}: {verdict:?}");
    }
}

#[test]
fn analytical_self_joins_are_bounded_per_select_scope() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    use std::fmt::Write;

    let schemas = fermentation_schema();
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    let mut from = String::from("FROM t AS x");
    for count in 1..=3 {
        write!(from, " JOIN t AS j{count} ON 1=1").unwrap();
        for stmt in [
            format!("SELECT x.record_id {from};"),
            format!("SELECT COUNT(*) {from};"),
            format!("WITH q(k) AS (SELECT x.record_id {from}) SELECT q.k FROM q;"),
            format!("SELECT x.record_id FROM t AS x WHERE EXISTS (SELECT j1.record_id {from});"),
        ] {
            assert_eq!(
                portia_sql::bind_sql_for_dialect(&stmt, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
                count == 1,
                "{stmt}"
            );
            let verdict = verifier.verify_string_greedy(&stmt).unwrap();
            assert_eq!(verdict.is_accepted(), count == 1, "{stmt}: {verdict:?}");
        }
    }
}

#[test]
fn material_join_sources_reject_repeated_physical_names() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier::*};

    let schemas = ["t", "u"].map(|name| TableSchema::new(name, vec![col_pk("id", "INTEGER")]));
    for tier in [StrictContextFree, AnalyticalWithCteAndAliases] {
        let spec = specialize_portable_lark_for_schemas_with_tier(
            &schemas,
            "start: select_stmt \";\"",
            Mode::Read,
            SqlDialectKind::Sqlite,
            &[],
            None,
            tier,
        );
        let verifier = build_sql_verifier(spec);
        let mut cases = vec![
            ("SELECT * FROM t JOIN t ON 1=1;", false),
            (r#"SELECT * FROM "T" JOIN t ON 1=1;"#, false),
            ("SELECT id FROM t JOIN t USING (id);", false),
            ("SELECT id FROM t JOIN u USING (id);", true),
            (
                "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t JOIN t ON 1=1);",
                false,
            ),
            (
                "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t JOIN t USING (id));",
                false,
            ),
            (
                "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM t JOIN u USING (id));",
                true,
            ),
            ("SELECT COUNT(*) FROM t JOIN u ON 1=1 JOIN t ON 1=1;", false),
            ("SELECT * FROM t JOIN u ON 1=1;", true),
        ];
        if tier == AnalyticalWithCteAndAliases {
            cases.extend([
                ("SELECT a.id FROM t a JOIN t b ON a.id=b.id;", true),
                ("SELECT a.id FROM u AS a JOIN t ON 1=1 JOIN t ON 1=1;", false),
                ("SELECT a.id FROM u AS a JOIN t ON 1=1 JOIN t AS x ON 1=1;", true),
                ("WITH q(k) AS (SELECT COUNT(*) FROM t JOIN t ON 1=1) SELECT q.k FROM q;", false),
                ("WITH q(k) AS (SELECT COUNT(*) FROM t JOIN u ON 1=1 JOIN t ON 1=1) SELECT q.k FROM q;", false),
                ("WITH q(k) AS (SELECT COUNT(*) FROM t JOIN t AS a ON 1=1) SELECT q.k FROM q;", true),
                ("WITH t AS (SELECT id FROM u) SELECT t.id FROM t;", false),
                ("WITH t AS (SELECT id FROM u) SELECT * FROM t JOIN u ON 1=1;", false),
            ]);
        }
        for (sql, valid) in cases {
            let bound = portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas));
            if valid {
                assert!(bound.is_ok(), "{sql}: {bound:?}");
            } else {
                let error = bound.unwrap_err().to_string();
                assert!(
                    error.contains("Duplicate correlation name")
                        || error.contains("shadows physical table"),
                    "{sql}: {error}"
                );
            }
            let verdict = verifier
                .verify_string_greedy(sql)
                .unwrap_or_else(|err| panic!("{tier:?} {sql}: {err}"));
            assert_eq!(verdict.is_accepted(), valid, "{tier:?} {sql}: {verdict:?}");
        }
    }
}

#[test]
fn pair_specific_using_hops_declare_each_extra_relation_once() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};

    let schemas = [("t", "k"), ("u", "k"), ("v", "v_id"), ("w", "w_id")]
        .map(|(table, key)| TableSchema::new(table, vec![col_pk(key, "INTEGER")]));
    let spec = specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    );
    let verifier = build_sql_verifier(spec);
    for (source, valid) in [
        ("t JOIN u USING (k) JOIN v ON 1=1 JOIN w ON 1=1", true),
        ("t JOIN u USING (k) JOIN v ON 1=1 JOIN v ON 1=1", false),
        ("v JOIN t ON 1=1 JOIN u USING (k) JOIN w ON 1=1", true),
        ("v JOIN t ON 1=1 JOIN u USING (k) JOIN v ON 1=1", false),
    ] {
        for sql in [
            format!("SELECT k FROM {source};"),
            format!("SELECT v_id FROM v WHERE EXISTS (SELECT 1 FROM {source});"),
        ] {
            assert_eq!(
                portia_sql::bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(),
                valid,
                "{sql}"
            );
            let verdict = verifier.verify_string_greedy(&sql).unwrap();
            assert_eq!(verdict.is_accepted(), valid, "{sql}: {verdict:?}");
        }
    }
}

#[test]
fn unread_join_frames_keep_distinct_names_within_join_cap() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let dialect = SqlDialectKind::Sqlite;
    let schemas: Vec<_> = ["ra", "rb", "rc", "u", "v", "w"]
        .map(|name| TableSchema::new(name, vec![col_pk("id", "INTEGER")]))
        .into();
    let unread = ["u", "v", "w"]
        .map(|name| portia_sql::TableName::for_dialect(name, dialect))
        .into_iter()
        .collect();
    let grammar = specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        dialect,
        &[],
        Some(&unread),
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    );
    let verifier = build_sql_verifier(grammar);
    for (sql, valid) in [
        ("SELECT * FROM u JOIN u ON 1=1;",false),
        ("SELECT id FROM u JOIN u USING (id);",false),
        ("SELECT * FROM ra JOIN rb ON 1=1;",false),
        ("SELECT * FROM ra JOIN rb ON 1=1 JOIN rc ON 1=1 JOIN u ON 1=1 JOIN v ON 1=1;",true),
        ("SELECT * FROM ra JOIN rb ON 1=1 JOIN rc ON 1=1 JOIN u ON 1=1 JOIN v ON 1=1 JOIN w ON 1=1;",false),
        ("SELECT id FROM ra JOIN rb USING (id) JOIN rc USING (id) JOIN u USING (id) JOIN v USING (id);",true),
        ("SELECT id FROM ra JOIN rb USING (id) JOIN rc USING (id) JOIN u USING (id) JOIN v USING (id) JOIN w USING (id);",false),
        ("SELECT id FROM ra JOIN rb USING (id) JOIN rc USING (id) JOIN u USING (id) JOIN u USING (id);",false),
    ] {
        let verdict = verifier.verify_string_greedy(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(verdict.is_accepted(),valid,"{sql}: {verdict:?}");
    }
}

#[test]
fn closed_self_aliases_consume_both_physical_table_occurrences() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    use portia_sql::schema::{ForeignKeyDeleteRule, ForeignKeyEdge};
    let dialect = SqlDialectKind::Sqlite;
    let employee = TableSchema::new(
        "emp",
        vec![col_pk("id", "INTEGER"), col_nn("manager", "INTEGER")],
    )
    .with_foreign_keys(vec![ForeignKeyEdge {
        constraint_id: None,
        column_order: 0,
        child_table: "emp".into(),
        child_fk_column: "manager".into(),
        parent_table: "emp".into(),
        parent_pk_column: "id".into(),
        on_delete: ForeignKeyDeleteRule::Restrict,
    }]);
    let schemas = [
        employee,
        TableSchema::new("unit", vec![col_pk("unit_id", "INTEGER")]),
    ];
    let spec = specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        dialect,
        &[],
        None,
        ReadGrammarTier::StrictContextFree,
    );
    let verifier = build_sql_verifier(spec);
    let root = "SELECT * FROM emp AS self_a JOIN emp AS self_b ON 1=1";
    for (tail, valid) in [
        (";", true),
        (" JOIN emp ON 1=1;", false),
        (" JOIN unit ON 1=1;", true),
    ] {
        let sql = format!("{root}{tail}");
        assert_eq!(
            portia_sql::bind_sql_for_dialect(&sql, dialect, Some(&schemas)).is_ok(),
            valid
        );
        assert_eq!(
            verifier.verify_string_greedy(&sql).unwrap().is_accepted(),
            valid,
            "{sql}"
        );
    }
}

#[test]
fn select_scoping_word_boundaries_dml_aggregates_and_required_text_pk() {
    let schemas = vec![
        TableSchema::new(
            "t1",
            vec![
                col_pk("id", "INTEGER")
                    .with_generation(portia_sql::schema::ColumnGenerationPolicy::GeneratedByDefaultIdentity),
                col_nn("t1_only_num", "INTEGER"),
                col_nn("t1_only_txt", "TEXT"),
            ],
        ),
        TableSchema::new(
            "t2",
            vec![
                col_pk("id", "INTEGER"),
                col_nn("t2_only_num", "INTEGER"),
                col_nn("t2_only_txt", "TEXT"),
            ],
        ),
    ];

    // The native mask knows the catalog spelling following an arbitrary
    // qualifier. The AST binder resolves that qualifier against this FROM.
    let unresolved_alias = "SELECT absent.id FROM t1 a JOIN t2 b ON a.id = b.id;";
    assert!(portia_sql::bind_sql_for_dialect(unresolved_alias, SqlDialectKind::Sqlite, Some(&schemas)).is_err());

    let read_suite = GrammarAuditSuite {
        name: "select_scoping_and_word_boundaries_read".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &schemas,
            Mode::Read,
            portia_sql::SqlDialectKind::Sqlite,
        ))),
        must_accept: vec![
            unresolved_alias.into(),
            "SELECT id, t1_only_num, t1_only_txt FROM t1 WHERE (id = 1) OR (t1_only_num = 2);".into(),
            "SELECT t1.id, t1_only_num, t2_only_txt FROM t1 JOIN t2 ON t1.id = t2.id WHERE t1.id > 0;".into(),
            "SELECT t1.t1_only_txt, SUM(t2.t2_only_num) FROM t1 JOIN t2 USING (id) GROUP BY t1.t1_only_txt HAVING SUM(t2.t2_only_num) >= 1;".into(),
            "SELECT id FROM t1 WHERE NOT EXISTS (SELECT 1 FROM t2 WHERE t2.id = t1.id);".into(),
            "SELECT * FROM (SELECT * FROM t1);".into(),
            "SELECT COUNT (*) FROM t1;".into(),
            "SELECT CAST (id AS TEXT) FROM t1;".into(),
            "SELECT a.id, t1_only_txt, b.t2_only_num FROM t1 a JOIN t2 b ON a.id = b.id;".into(),
            "SELECT id FROM t1 a JOIN t2 b USING (id);".into(),
            "SELECT a.t1_only_num FROM t1 a JOIN t1 b ON a.id = b.id;".into(),
            "SELECT a.id FROM t1 a JOIN t2 b ON a.id=b.id UNION ALL SELECT id FROM t2;".into(),
            "SELECT e.* FROM t1 AS e;".into(),
            "SELECT id FROM t1 UNION ALL SELECT id FROM t2;".into(),
            "SELECT id FROM t1 WHERE id = 9223372036854775807;".into(),
            "SELECT id FROM t1 WHERE id = -9223372036854775808;".into(),
        ],
        must_reject: vec![
            // At most one set operator.
            "SELECT id FROM t1 UNION ALL SELECT id FROM t2 UNION ALL SELECT id FROM t1;".into(),
            // Mandatory ON / USING on JOIN (0 comma cross-joins, 0 CROSS/NATURAL/unconstrained JOIN):
            "SELECT t1.id, t2.t2_only_txt FROM t1, t2 WHERE t1.id = t2.id;".into(),
            "SELECT t1.id, t2.t2_only_txt FROM t1 CROSS JOIN t2;".into(),
            "SELECT t1.id, t2.t2_only_txt FROM t1 NATURAL JOIN t2;".into(),
            "SELECT t1.id, t2.t2_only_txt FROM t1 JOIN t2;".into(),
            // Leading literal projections (`proj_lit_lhs`) banned:
            "SELECT 13054 FROM t1;".into(),
            "SELECT 1 + t1_only_num FROM t1;".into(),
            // Function openers reject extra whitespace and mixed-case keyword spellings:
            "SELECT SUM   (t1_only_num) FROM t1;".into(),
            "SELECT cOuNt(*) FROM t1;".into(),
            "SELECT cAsT(id AS TEXT) FROM t1;".into(),
            "SELECT id FROM t1 WHERE EXISTS  (SELECT 1 FROM t2 WHERE t2.id = t1.id);".into(),
            // The integer part is bounded even with a following exponent.
            "SELECT * FROM t1 WHERE id = 10000000000000000000;".into(),
            // Open-class table aliases, CTEs, derived tables, and Postgres-invalid HAVING column_alias:
            "SELECT net_read.id FROM t1;".into(),
            "SELECT * FROM (t1 JOIN t2 ON t1.id = t2.id);".into(),
            "SELECT COUNT(*) AS cnt FROM t1 GROUP BY 1;".into(),
            "SELECT COUNT(*) AS cnt FROM t1 GROUP BY 'const';".into(),
            "WITH c AS (SELECT * FROM t1) SELECT * FROM c;".into(),
            "SELECT id, COUNT(*) AS cnt FROM t1 GROUP BY id HAVING cnt > 1;".into(),
            // Wildcard ALIAS_DOT_PREFIX "*" ([21] SELECT counted.*, SELECT e.*):
            "SELECT counted.* FROM t1;".into(),
            // Bare literal SELECT 1 outside EXISTS remains banned:
            "SELECT 1 FROM t1;".into(),
            "SELECT (SELECT 1 FROM t2) FROM t1;".into(),
            // Cross-table column mixed into 1-table SELECT / WHERE ([09]):
            "SELECT t1_only_num, t2_only_txt FROM t1;".into(),
            "SELECT * FROM t1 WHERE t2_only_num = 5;".into(),
            // Wrong explicit table qualifier:
            "SELECT t1.t2_only_num FROM t1 JOIN t2 ON t1.id = t2.id;".into(),
            "SELECT t1_only_num FROM t1 a JOIN t1 b ON a.id = b.id;".into(),
            "SELECT a.id FROM t1 a JOIN t1 b ON t1_only_num = b.t1_only_num;".into(),
            "SELECT id FROM t1 a JOIN t2 b ON a.id = b.id;".into(),
            "SELECT a.id FROM t1 a JOIN t2 b ON id = b.id;".into(),
            "SELECT 1, id FROM t1 a JOIN t2 b ON a.id = b.id;".into(),
            "SELECT a.id FROM t1 a JOIN t2 b ON a.id = b.id WHERE id = 1;".into(),
            "SELECT a.id + SUM(b.t2_only_num) FROM t1 a JOIN t2 b ON a.id = b.id GROUP BY id;".into(),
            "SELECT SUM(b.t2_only_num) FROM t1 a JOIN t2 b ON a.id = b.id GROUP BY a.id HAVING id > 0;".into(),
            "SELECT a.t1_only_txt FROM t1 a JOIN t2 b ON a.id = b.id ORDER BY id;".into(),
            // Unqualified shared column `id` in JOIN ([30]):
            "SELECT id, t1_only_num, t2_only_txt FROM t1 JOIN t2 ON t1.id = t2.id;".into(),
            "SELECT t1.id FROM t1 JOIN t2 ON id = t2.id;".into(),
            // Word-bounded SQL keywords & scannerless lexeme glue:
            "SELECT * FROM t1\nJOINt2;".into(),
            "SELECT * FROM t1\nJOINother;".into(),
            "SELECT * FROM t1\nORDERBY;".into(),
            "SELECT * FROM t1 LIMIT100;".into(),
            "WITH c AS (SELECT * FROM t1) SELECT * FROM c\nUPDATEXCEPT SELECT * FROM c;".into(),
            "SELECT * FROM t1 WHERE id = 1\nORDERBY100.id = 1;".into(),
            "SELECT * FROM t1 WHERE (id = 1)OR(id = 2);".into(),
            "SELECT * FROM t1 WHERE (id = 1)AND(id = 2);".into(),
            // Unbounded digit spin (>20 int digits) & >3 compound ops:
            "SELECT * FROM t1 WHERE id = 1000000000000000000000;".into(),
            "SELECT id FROM t1 UNION ALL SELECT id FROM t1 UNION ALL SELECT id FROM t1 UNION ALL SELECT id FROM t1 UNION ALL SELECT id FROM t1;".into(),
        ],
        max_step_micros_budget: 200_000,
    };
    verify_suite_on_synthetic_and_qwen35(&read_suite);

    // Audit the catalog-only grammar's closed self-join branch independently.
    let catalog_read = |schemas: &[TableSchema], dialect| {
        portia_sql::specialize_portable_lark_for_schemas_with_tier(
            schemas, "start: select_stmt \";\"", Mode::Read, dialect, &[], None,
            portia_sql::ReadGrammarTier::StrictContextFree,
        )
    };
    let single_no_self_fk = vec![schemas[0].clone()];
    let single_lark = extract_lark(catalog_read(
        &single_no_self_fk,
        SqlDialectKind::Sqlite,
    ));
    assert!(
        !single_lark.contains("select_join_multi"),
        "1-table schema without self-FK must emit `select_core : select_single_core` only"
    );
    let no_self_fk_verifier = GrammarVerifier::new(
        synthetic_sql_tokenizer(),
        GrammarUnderTest::Lark(single_lark),
    )
    .unwrap();
    assert!(!no_self_fk_verifier
        .verify_string_greedy("SELECT a.id, b.t1_only_txt FROM t1 a JOIN t1 b ON a.id = b.id;")
        .unwrap()
        .is_accepted());
    assert!(!no_self_fk_verifier
        .verify_string_greedy(
            "SELECT self_a.id, self_b.t1_only_txt FROM t1 AS self_a JOIN t1 AS self_b ON self_a.id = self_b.id;"
        )
        .unwrap()
        .is_accepted());

    // Closed Self-FK Escape Hatch: accepted strictly when `fk.parent_table == sc.table_name`,
    // and `self_a.` / `self_b.` binds strictly to that exact table's columns:
    let self_fk_table = TableSchema::new(
        "emp",
        vec![
            col_pk("emp_id", "INTEGER"),
            col_nn("mgr_id", "INTEGER"),
            col_nn("emp_name", "TEXT"),
        ],
    )
    .with_foreign_keys(vec![portia_sql::schema::ForeignKeyEdge {
        child_table: "emp".into(),
        constraint_id: None,
        column_order: 0,
        child_fk_column: "mgr_id".into(),
        parent_table: "emp".into(),
        parent_pk_column: "emp_id".into(),
        on_delete: portia_sql::schema::ForeignKeyDeleteRule::Restrict,
    }]);
    for dialect in SqlDialectKind::ALL {
        let self_fk_suite = GrammarAuditSuite {
            name: format!("closed_self_fk_1tbl_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(extract_lark(
                catalog_read(
                    std::slice::from_ref(&self_fk_table),
                    dialect,
                ),
            )),
            must_accept: vec![
                "SELECT emp_id, emp_name FROM emp WHERE mgr_id = 1;".into(),
                "SELECT self_a.emp_id, self_b.emp_name FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;".into(),
                "SELECT self_a.* FROM emp AS self_a LEFT JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id WHERE self_b.emp_id IS NULL;".into(),
            ],
            must_reject: vec![
                "SELECT emp_id FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;".into(),
                "SELECT emp.emp_id FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;".into(),
                "SELECT emp.emp_id FROM emp JOIN emp ON emp.mgr_id = emp.emp_id;".into(),
                "SELECT a.emp_id, b.emp_name FROM emp AS a JOIN emp AS b ON a.mgr_id = b.emp_id;".into(),
                "SELECT self_a.emp_id FROM emp AS self_a;".into(),
            ],
            max_step_micros_budget: 200_000,
        };
        if dialect == SqlDialectKind::Sqlite {
            verify_suite_on_synthetic_and_qwen35(&self_fk_suite);
        } else {
            GrammarVerifier::new(synthetic_sql_tokenizer(), self_fk_suite.grammar.clone())
                .unwrap()
                .verify_batch_suite(&self_fk_suite)
                .unwrap();
        }
    }

    let mixed_self_fk_schemas = vec![self_fk_table, schemas[1].clone()];
    let mixed_self_fk_verifier = build_sql_verifier(catalog_read(
        &mixed_self_fk_schemas,
        SqlDialectKind::Sqlite,
    ));
    assert!(mixed_self_fk_verifier
        .verify_string_greedy(
            "SELECT self_a.emp_name, t2.t2_only_txt FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id JOIN t2 ON t2.id = self_a.emp_id;"
        )
        .unwrap()
        .is_accepted());
    assert!(!mixed_self_fk_verifier
        .verify_string_greedy(
            "SELECT self_a.t2_only_txt FROM emp AS self_a JOIN emp AS self_b ON self_a.mgr_id = self_b.emp_id;"
        )
        .unwrap()
        .is_accepted());

    // Mode::Write per-table scalar expressions (0 ALIAS_DOT_PREFIX, 0 top-level aggregates, subquery preserved)
    // + 2-state unseen/seen required non-Integer !has_default PK in INSERT:
    let write_schemas = vec![
        schemas[0].clone(),
        schemas[1].clone(),
        TableSchema::new(
            "text_pk_rules",
            vec![
                col_pk("rule_key", "TEXT"),
                col_nn("owner_slug", "TEXT"),
                col_nn("quota_cap", "INTEGER"),
            ],
        ),
    ];
    let write_suite = GrammarAuditSuite {
        name: "dml_scalar_and_required_text_pk_write".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &write_schemas,
            Mode::Write,
            portia_sql::SqlDialectKind::Sqlite,
        ))),
        must_accept: vec![
            "UPDATE t1 SET t1_only_num = t1.t1_only_num + 1 WHERE t1.id = 1;".into(),
            "DELETE FROM t1 WHERE id IN (SELECT MAX(id) FROM t2);".into(),
            "INSERT INTO text_pk_rules (rule_key, owner_slug, quota_cap) VALUES ('rk-1', 'west', 10);".into(),
            "INSERT INTO text_pk_rules (owner_slug, rule_key) VALUES ('west', 'rk-1');".into(),
            "INSERT INTO t1 (t1_only_num, t1_only_txt) VALUES (5, 'auto_rowid_ok');".into(),
        ],
        must_reject: vec![
            "UPDATE t1 SET t1_only_num = t2.t2_only_num WHERE id = 1;".into(),
            "UPDATE t1 SET t1_only_num = MIN(t1_only_num);".into(),
            "DELETE FROM t1 WHERE COUNT(*) = 0;".into(),
            "UPDATE t1 SET id = id\nORDERBY100.id = 1;".into(),
            "UPDATE t1 SET t1_only_num = 1;".into(),
            "DELETE FROM t1;".into(),
            "UPDATE t1 SET t1_only_num = ABS (1) WHERE id = 1;".into(),
            "INSERT INTO t1 (t1_only_num, t1_only_txt) VALUES (5, LOWER ('ok'));".into(),
            "UPDATE t1 SET t1_only_num = 1, t1_only_txt = 'a', id = 1, t1_only_num = 2, t1_only_txt = 'b' WHERE id = 1;".into(),
            "INSERT INTO text_pk_rules (owner_slug, quota_cap) VALUES ('west', 10);".into(),
            "INSERT INTO text_pk_rules (owner_slug) VALUES ('west');".into(),
        ],
        max_step_micros_budget: 200_000,
    };
    assert!(portia_sql::bind_sql_for_dialect(
        "UPDATE t1 SET t1_only_num = a.t1_only_num WHERE id = 1;",
        SqlDialectKind::Sqlite, Some(&write_schemas),
    ).is_err());
    verify_suite_on_synthetic_and_qwen35(&write_suite);
}

#[test]
fn using_pair_scoping_ungrouped_agg_ban_kleene_bounds_and_postgres_boolean_hold() {
    let three_tables = vec![
        TableSchema::new(
            "accounts",
            vec![
                col_pk("acct_id", "INTEGER"),
                col_nn("label", "TEXT"),
                col_nn("active", "BOOLEAN"),
            ],
        ),
        TableSchema::new(
            "events",
            vec![
                col_pk("evt_id", "INTEGER"),
                col_nn("acct_id", "INTEGER"),
                col_nn("delta", "INTEGER"),
            ],
        ),
        TableSchema::new(
            "unrelated_notes",
            vec![col_pk("note_id", "INTEGER"), col_nn("body", "TEXT")],
        ),
    ];

    let sqlite_read_suite = GrammarAuditSuite {
        name: "room3_three_table_using_agg_and_bounds_sqlite".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &three_tables,
            Mode::Read,
            portia_sql::SqlDialectKind::Sqlite,
        ))),
        must_accept: vec![
            // 2-of-3 table USING on shared column `acct_id` (both with and without projecting `acct_id`):
            "SELECT acct_id, label, delta FROM accounts JOIN events USING (acct_id);".into(),
            "SELECT accounts.label, SUM(events.delta) FROM accounts JOIN events USING (acct_id) GROUP BY accounts.label;".into(),
            "SELECT COUNT(*), COUNT(acct_id), COALESCE(SUM(delta), 0.0) AS sum_d FROM accounts JOIN events USING (acct_id);".into(),
            // Ungrouped aggregate wrappers:
            "SELECT COALESCE(SUM(delta), 0), ROUND(100.0 * SUM(delta) / NULLIF(COUNT(*), 0), 2) AS pct FROM events WHERE delta > 0;".into(),
            "SELECT label, COUNT(*) FROM accounts GROUP BY label;".into(),
            // SQLite still allows numeric boolean comparison:
            "SELECT label FROM accounts WHERE active = 1;".into(),
            "SELECT label FROM accounts WHERE acct_id = 1 AND acct_id = 2 AND acct_id = 3 AND acct_id = 4 AND acct_id = 5 AND acct_id = 6 AND acct_id = 7 AND acct_id = 8 AND acct_id = 9;".into(),
            "SELECT label, label, label, label, label, label, label, label, label, label FROM accounts;".into(),
        ],
        must_reject: vec![
            // Arbitrary unshared USING columns rejected across 2-table and 3-table joins:
            "SELECT accounts.label FROM accounts JOIN events USING (label);".into(),
            "SELECT accounts.label FROM accounts JOIN unrelated_notes USING (acct_id);".into(),
            "SELECT accounts.label FROM accounts JOIN unrelated_notes USING (note_id);".into(),
            // Mixing bare columns with aggregates without GROUP BY rejected:
            "SELECT label, COUNT(*) FROM accounts;".into(),
            "SELECT COUNT(*), label FROM accounts;".into(),
            "SELECT COALESCE(label, 'x'), SUM(acct_id) FROM accounts;".into(),
            "SELECT acct_id, SUM(delta) FROM accounts JOIN events USING (acct_id);".into(),
            "SELECT label FROM accounts WHERE acct_id IN (SELECT acct_id, COUNT(*) FROM events);".into(),
            // At most eight AND operators and ten projection entries.
            "SELECT label FROM accounts WHERE acct_id = 1 AND acct_id = 2 AND acct_id = 3 AND acct_id = 4 AND acct_id = 5 AND acct_id = 6 AND acct_id = 7 AND acct_id = 8 AND acct_id = 9 AND acct_id = 10;".into(),
            "SELECT label, label, label, label, label, label, label, label, label, label, label FROM accounts;".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&sqlite_read_suite);

    let pg_read_suite = GrammarAuditSuite {
        name: "room3_postgres_boolean_read".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(
            compile_portable_lark_grammar_for_schemas_for_dialect(
                &three_tables,
                Mode::Read,
                SqlDialectKind::Postgres,
            ),
        )),
        must_accept: vec![
            "SELECT label, active FROM accounts WHERE active = TRUE AND active IS NOT FALSE;".into(),
            "SELECT label FROM accounts WHERE TRUE = active OR NOT active;".into(),
            "SELECT active, COUNT(active) FROM accounts GROUP BY active ORDER BY active ASC;".into(),
            "SELECT label FROM accounts WHERE active IN (TRUE, FALSE);".into(),
            "SELECT label FROM accounts WHERE EXISTS (SELECT 1 FROM accounts WHERE accounts.active = TRUE);".into(),
        ],
        must_reject: vec![
            "SELECT label FROM accounts WHERE active = 1;".into(),
            "SELECT label FROM accounts WHERE active = 0;".into(),
            "SELECT label FROM accounts WHERE 1 = active;".into(),
            "SELECT label FROM accounts WHERE accounts.active = 1;".into(),
            "SELECT label FROM accounts WHERE active > 0;".into(),
            "SELECT active + 1 FROM accounts;".into(),
            "SELECT SUM(active) FROM accounts;".into(),
            "SELECT label FROM accounts WHERE EXISTS (SELECT 1 FROM accounts WHERE accounts.active = 1);".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    GrammarVerifier::new(synthetic_sql_tokenizer(), pg_read_suite.grammar.clone())
        .unwrap()
        .verify_batch_suite(&pg_read_suite)
        .unwrap();

    let pg_write_suite = GrammarAuditSuite {
        name: "room3_postgres_boolean_write".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(
            compile_portable_lark_grammar_for_schemas_for_dialect(
                &three_tables[..1],
                Mode::Write,
                SqlDialectKind::Postgres,
            ),
        )),
        must_accept: vec![
            "UPDATE accounts SET active = FALSE WHERE acct_id = 1;".into(),
            "UPDATE accounts SET active = NOT active, label = 'x' WHERE active = TRUE;".into(),
            "INSERT INTO accounts VALUES (1, 'ok', TRUE);".into(),
            "DELETE FROM accounts WHERE active IS FALSE;".into(),
        ],
        must_reject: vec![
            "UPDATE accounts SET active = 1 WHERE acct_id = 1;".into(),
            "UPDATE accounts SET active = 'true' WHERE acct_id = 1;".into(),
            "UPDATE accounts SET acct_id = active WHERE acct_id = 1;".into(),
            "UPDATE accounts SET label = 'x' WHERE active = 1;".into(),
            "INSERT INTO accounts VALUES (1, 'ok', 1);".into(),
            "DELETE FROM accounts WHERE active = 0;".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    GrammarVerifier::new(synthetic_sql_tokenizer(), pg_write_suite.grammar.clone())
        .unwrap()
        .verify_batch_suite(&pg_write_suite)
        .unwrap();
}

#[test]
fn using_where_having_scalar_funcs_five_plus_tables_three_table_chains_and_subqueries_hold() {
    let fk_edge = |child: &str, fk_col: &str, parent: &str, pk_col: &str| {
        portia_sql::schema::ForeignKeyEdge {
            child_table: child.into(),
            constraint_id: None,
            column_order: 0,
            child_fk_column: fk_col.into(),
            parent_table: parent.into(),
            parent_pk_column: pk_col.into(),
            on_delete: portia_sql::schema::ForeignKeyDeleteRule::Restrict,
        }
    };

    // 6-table schema (`>= 5` probed relations: `left_nodes`, `node_links`, `right_targets`,
    // `leaf_details`, plus 2 distractors) covering `ThreeTableHierarchy`, `ManyToManyJunction`,
    // `MainGame`/`XHard` distractor tables, and `JunctionNoActiveLinks` correlated `NOT EXISTS`:
    let six_tables = vec![
        TableSchema::new(
            "left_nodes",
            vec![
                col_pk("left_id", "INTEGER"),
                col_nn("left_label", "TEXT"),
                col_nn("shared_note", "TEXT"),
            ],
        ),
        TableSchema::new(
            "node_links",
            vec![
                col_pk("left_id", "INTEGER"),
                col_pk("right_id", "INTEGER"),
                col_nn("link_weight", "INTEGER"),
                col_nn("shared_note", "TEXT"),
            ],
        )
        .with_foreign_keys(vec![
            fk_edge("node_links", "left_id", "left_nodes", "left_id"),
            fk_edge("node_links", "right_id", "right_targets", "right_id"),
        ]),
        TableSchema::new(
            "right_targets",
            vec![
                col_pk("right_id", "INTEGER"),
                col_nn("right_slug", "TEXT"),
                col_nn("target_cap", "INTEGER"),
            ],
        ),
        TableSchema::new(
            "leaf_details",
            vec![
                col_pk("leaf_id", "INTEGER"),
                col_nn("right_id", "INTEGER"),
                col_nn("leaf_score", "INTEGER"),
            ],
        )
        .with_foreign_keys(vec![fk_edge(
            "leaf_details",
            "right_id",
            "right_targets",
            "right_id",
        )]),
        TableSchema::new(
            "distractor_alpha",
            vec![col_pk("alpha_id", "INTEGER"), col_nn("alpha_txt", "TEXT")],
        ),
        TableSchema::new(
            "distractor_beta",
            vec![col_pk("beta_id", "INTEGER"), col_nn("beta_val", "INTEGER")],
        ),
    ];

    let read_suite = GrammarAuditSuite {
        name: "using_all_four_dead_ends_6tbl_read".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &six_tables,
            Mode::Read,
            portia_sql::SqlDialectKind::Sqlite,
        ))),
        must_accept: vec![
            // (a) & (b): Unqualified `USING (left_id)` in `WHERE`, `HAVING`, `ORDER BY`, and scalar/agg functions with `>= 5` tables probed:
            "SELECT COALESCE(left_id, 0) AS lid, left_label, link_weight FROM left_nodes JOIN node_links USING (left_id) WHERE left_id >= 10 AND COALESCE(left_id, 0) > 0 ORDER BY left_id DESC;".into(),
            "SELECT left_id, COALESCE(SUM(link_weight), 0) AS total_w FROM left_nodes LEFT JOIN node_links USING (left_id) WHERE left_id > 0 GROUP BY left_id HAVING COUNT(left_id) >= 1 AND left_id < 500 ORDER BY left_id ASC;".into(),
            // (c): 3-table join continuation after `USING` (`USING` -> `ON`, `ON` -> `USING`, and `USING` -> `USING` junction chain):
            "SELECT left_id, left_label, right_targets.right_slug FROM left_nodes JOIN node_links USING (left_id) JOIN right_targets ON node_links.right_id = right_targets.right_id WHERE left_id = 1;".into(),
            "SELECT left_nodes.left_label, right_id, right_slug FROM left_nodes JOIN node_links ON left_nodes.left_id = node_links.left_id JOIN right_targets USING (right_id) WHERE right_id = 5;".into(),
            "SELECT left_id, right_id, left_label, right_slug FROM left_nodes JOIN node_links USING (left_id) JOIN right_targets USING (right_id) WHERE left_id = 1 AND right_id = 5;".into(),
            // (d): `USING` on shared FK/PK columns inside `exists_subquery_stmt` and `subquery_stmt` when `>= 3` (here `6`) tables are probed:
            "SELECT left_id, left_label FROM left_nodes WHERE NOT EXISTS (SELECT 1 FROM node_links JOIN right_targets USING (right_id) WHERE node_links.left_id = left_nodes.left_id AND right_targets.target_cap > 0);".into(),
            "SELECT left_id FROM left_nodes WHERE left_id IN (SELECT node_links.left_id FROM node_links JOIN right_targets USING (right_id) WHERE right_targets.right_slug = 'LIVE');".into(),
        ],
        must_reject: vec![
            // Non-USING homonym `shared_note` must remain rejected unqualified even under `USING (left_id)`:
            "SELECT left_id, shared_note FROM left_nodes JOIN node_links USING (left_id);".into(),
            "SELECT left_id FROM left_nodes JOIN node_links USING (left_id) WHERE shared_note = 'x';".into(),
            // Unqualified `left_id` without `USING (left_id)` (`ON` join) must still be rejected:
            "SELECT left_id, left_label FROM left_nodes JOIN node_links ON left_nodes.left_id = node_links.left_id;".into(),
            "SELECT left_nodes.left_label FROM left_nodes JOIN node_links ON left_nodes.left_id = node_links.left_id WHERE left_id = 1;".into(),
            // Unshared `USING` column rejected both top-level and inside `EXISTS` subquery:
            "SELECT left_nodes.left_label FROM left_nodes JOIN right_targets USING (right_id);".into(),
            "SELECT left_id FROM left_nodes WHERE EXISTS (SELECT 1 FROM left_nodes JOIN right_targets USING (right_id));".into(),
            // Numeric typing preserved on unqualified `USING` column (`left_id = 'str'` rejected):
            "SELECT left_id FROM left_nodes JOIN node_links USING (left_id) WHERE left_id = 'not_int';".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&read_suite);
}

#[test]
fn wide_insert_above_32_cols_kleene_values_and_composite_integer_pks_hold() {
    let make_wide_table = |name: &str, ncols: usize| {
        let mut cols = Vec::with_capacity(ncols);
        cols.push(col_pk("row_id", "INTEGER"));
        for idx in 1..ncols {
            cols.push(col_nn(&format!("c{idx:02}"), "INTEGER").with_generation(portia_sql::schema::ColumnGenerationPolicy::DefaultExpr));
        }
        TableSchema::new(name, cols)
    };

    let wide_36 = make_wide_table("deep_dungeon_36", 36);
    let wide_55 = make_wide_table("boss_floor_55", 55);
    let wide_85 = make_wide_table("mega_overflow_85", 85);
    let mut heap = make_wide_table("heap", 82);
    heap.columns[0] = col_nn("row_id", "INTEGER");
    let compound = TableSchema::new(
        "compound",
        ["a", "b", "c", "d", "e"].map(|name| col_pk(name, "TEXT")).to_vec(),
    );
    let composite_without_rowid = TableSchema::new(
        "composite_kv",
        vec![
            col_pk("k1_slug", "TEXT"),
            col_pk("k2_epoch", "INTEGER"),
            col_nn("payload", "TEXT").with_generation(portia_sql::schema::ColumnGenerationPolicy::DefaultExpr),
        ],
    );
    let pure_junction = TableSchema::new(
        "link_junction",
        vec![col_pk("left_id", "INTEGER"), col_pk("right_id", "INTEGER")],
    );

    let schemas = vec![
        wide_36,
        wide_55,
        wide_85,
        heap,
        compound,
        composite_without_rowid,
        pure_junction,
    ];
    let write_lark = extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
        &schemas,
        Mode::Write,
        portia_sql::SqlDialectKind::Sqlite,
    ));
    assert!(
        !write_lark.contains("{0,15}") && !write_lark.contains("{1,16}"),
        "DML grammar must use Kleene `*` / right-recursive chains instead of `{{0,15}}` counter unrolling"
    );

    let explicit_cols = |n: usize| -> String {
        let mut names = vec!["row_id".to_string()];
        for idx in 1..n {
            names.push(format!("c{idx:02}"));
        }
        names.join(", ")
    };
    let explicit_vals = |n: usize| -> String {
        (1..=n)
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let eighteen_tuples = (1..=18)
        .map(|k| format!("('slug-{k}', {k}, 'ok')"))
        .collect::<Vec<_>>()
        .join(", ");

    let suite = GrammarAuditSuite {
        name: "wide_insert_kleene_and_composite_pk_write".into(),
        grammar: GrammarUnderTest::Lark(write_lark),
        must_accept: vec![
            format!("INSERT INTO heap ({}) VALUES ({});", explicit_cols(80), explicit_vals(80)),
            format!("INSERT INTO heap ({}) VALUES ({});", explicit_cols(81), explicit_vals(81)),
            format!("INSERT INTO heap ({}) VALUES ({});", explicit_cols(82), explicit_vals(82)),
            "INSERT INTO compound(e,d,c,b,a) VALUES ('e','d','c','b','a');".into(),
            // 36-col (`DeepDungeon`) & 55-col (`ExtremeBossFloor`) positional and explicit INSERTs:
            format!(
                "INSERT INTO deep_dungeon_36 VALUES ({});",
                explicit_vals(36)
            ),
            format!(
                "INSERT INTO deep_dungeon_36 ({}) VALUES ({});",
                explicit_cols(36),
                explicit_vals(36)
            ),
            format!(
                "INSERT INTO boss_floor_55 ({}) VALUES ({});",
                explicit_cols(52),
                explicit_vals(52)
            ),
            format!("INSERT INTO boss_floor_55 VALUES ({});", explicit_vals(55)),
            // 85-col (`> 80` overflow) explicit & positional INSERTs:
            format!(
                "INSERT INTO mega_overflow_85 ({}) VALUES ({});",
                explicit_cols(85),
                explicit_vals(85)
            ),
            // Kleene `*` multi-row `VALUES` (`18 > 16` rows):
            format!(
                "INSERT INTO composite_kv (k1_slug, k2_epoch, payload) VALUES {eighteen_tuples};"
            ),
            // Composite PK `(k1_slug TEXT, k2_epoch INTEGER)` requires BOTH PK cols in any order:
            "INSERT INTO composite_kv (k1_slug, k2_epoch) VALUES ('a', 1);".into(),
            "INSERT INTO composite_kv (payload, k2_epoch, k1_slug) VALUES ('v', 1, 'a');".into(),
            // Junction `(left_id INTEGER, right_id INTEGER)` requires BOTH integer PK cols:
            "INSERT INTO link_junction (left_id, right_id) VALUES (10, 20);".into(),
            "INSERT INTO link_junction (right_id, left_id) VALUES (20, 10);".into(),
        ],
        must_reject: vec![
            // Exact column/value arity mismatch on `> 32`-col tables (`36` cols vs `35` or `40` vals, `52` cols vs `48` vals):
            format!(
                "INSERT INTO deep_dungeon_36 ({}) VALUES ({});",
                explicit_cols(36),
                explicit_vals(35)
            ),
            format!(
                "INSERT INTO deep_dungeon_36 ({}) VALUES ({});",
                explicit_cols(36),
                explicit_vals(40)
            ),
            format!(
                "INSERT INTO boss_floor_55 ({}) VALUES ({});",
                explicit_cols(52),
                explicit_vals(48)
            ),
            // CompositeWithoutRowid missing `INTEGER` PK member `k2_epoch`, missing `k1_slug`, or duplicating `k1_slug`:
            "INSERT INTO composite_kv (k1_slug, payload) VALUES ('a', 'v');".into(),
            "INSERT INTO composite_kv (k2_epoch, payload) VALUES (1, 'v');".into(),
            "INSERT INTO composite_kv (k1_slug, k1_slug, payload) VALUES ('a', 'b', 'v');".into(),
            // Junction table missing either integer PK column or duplicating one:
            "INSERT INTO link_junction (left_id) VALUES (10);".into(),
            "INSERT INTO link_junction (right_id) VALUES (20);".into(),
            "INSERT INTO link_junction (left_id, left_id) VALUES (10, 10);".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&suite);
}

#[test]
fn four_table_using_left_composite_collision_eight_table_all_shared_and_non_sqlite_int_pk_hold() {
    let fk_edge = |child: &str, fk_col: &str, parent: &str, pk_col: &str| {
        portia_sql::schema::ForeignKeyEdge {
            child_table: child.into(),
            constraint_id: None,
            column_order: 0,
            child_fk_column: fk_col.into(),
            parent_table: parent.into(),
            parent_pk_column: pk_col.into(),
            on_delete: portia_sql::schema::ForeignKeyDeleteRule::Restrict,
        }
    };

    // 1. `[P1-4a]` 4-table left-composite duplicate `USING` hazard:
    //    `t_lead(lead_id, c_key)`, `t0(a_key, lead_id)`, `t1(a_key, c_key)`, `t3(c_key, v_num)`:
    //    both `t_lead` and `t1` carry `c_key`, so `(t_lead JOIN t0 ON ... JOIN t1 USING (a_key)) JOIN t3 USING (c_key)`
    //    and `(t0 JOIN t1 USING (a_key) JOIN t_lead ON ...) JOIN t3 USING (c_key)` MUST be rejected!
    let four_tables = vec![
        TableSchema::new(
            "t_lead",
            vec![col_pk("lead_id", "INTEGER"), col_nn("c_key", "INTEGER")],
        ),
        TableSchema::new(
            "t0",
            vec![col_pk("a_key", "INTEGER"), col_nn("lead_id", "INTEGER")],
        )
        .with_foreign_keys(vec![fk_edge("t0", "lead_id", "t_lead", "lead_id")]),
        TableSchema::new(
            "t1",
            vec![col_pk("a_key", "INTEGER"), col_nn("c_key", "INTEGER")],
        )
        .with_foreign_keys(vec![
            fk_edge("t1", "a_key", "t0", "a_key"),
            fk_edge("t1", "c_key", "t3", "c_key"),
        ]),
        TableSchema::new(
            "t3",
            vec![col_pk("c_key", "INTEGER"), col_nn("v_num", "INTEGER")],
        ),
    ];
    let four_suite = GrammarAuditSuite {
        name: "four_table_using_left_composite_collision".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &four_tables,
            Mode::Read,
            portia_sql::SqlDialectKind::Sqlite,
        ))),
        must_accept: vec![
            // Non-colliding 3-table 2-USING chain (`t0` lacks `c_key`, `t3` lacks `a_key`):
            "SELECT a_key, c_key, v_num FROM t0 JOIN t1 USING (a_key) JOIN t3 USING (c_key) WHERE v_num > 0;".into(),
            // Same-key 3-table USING chain (`t_lead`, `t1`, `t3` all coalesce `c_key` to 1 copy):
            "SELECT c_key, v_num FROM t_lead JOIN t1 USING (c_key) JOIN t3 USING (c_key);".into(),
            // Subquery 3-table 2-USING chain:
            "SELECT lead_id FROM t_lead WHERE EXISTS (SELECT 1 FROM t0 JOIN t1 USING (a_key) JOIN t3 USING (c_key) WHERE t3.v_num > 0);".into(),
        ],
        must_reject: vec![
            "SELECT t3.v_num FROM t_lead JOIN t0 ON t_lead.lead_id = t0.lead_id JOIN t1 USING (a_key) JOIN t3 USING (c_key);".into(),
            "SELECT t3.v_num FROM t0 JOIN t1 USING (a_key) JOIN t_lead ON t_lead.lead_id = t0.lead_id JOIN t3 USING (c_key);".into(),
            "SELECT lead_id FROM t_lead WHERE EXISTS (SELECT 1 FROM t_lead JOIN t0 ON t_lead.lead_id = t0.lead_id JOIN t1 USING (a_key) JOIN t3 USING (c_key));".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    verify_suite_on_synthetic_and_qwen35(&four_suite);

    // 2. `[P1-4b]` `>= 7` tables (`8` tables, `\binom{8}{2} = 28 > 16`) all sharing `org_id`:
    //    high-index pair `(tbl_6, tbl_7)` works with unqualified & qualified `org_id` and in subqueries,
    //    while `ON` followed by `USING (org_id)` (`(tbl_0 JOIN tbl_1 ON ...) JOIN tbl_2 USING (org_id)`) is rejected:
    let eight_shared: Vec<TableSchema> = (0..8)
        .map(|i| {
            TableSchema::new(
                format!("tbl_{i}"),
                vec![
                    col_pk(&format!("pk_{i}"), "INTEGER"),
                    col_nn("org_id", "INTEGER"),
                    col_nn(&format!("val_{i}"), "INTEGER"),
                ],
            )
        })
        .collect();
    let eight_suite = GrammarAuditSuite {
        name: "eight_tables_all_shared_using".into(),
        grammar: GrammarUnderTest::Lark(extract_lark(compile_portable_lark_grammar_for_schemas_for_dialect(
            &eight_shared,
            Mode::Read,
            portia_sql::SqlDialectKind::Sqlite,
        ))),
        must_accept: vec![
            "SELECT org_id, val_6, val_7 FROM tbl_6 JOIN tbl_7 USING (org_id) WHERE org_id = 42;".into(),
            "SELECT tbl_6.val_6, tbl_7.val_7, tbl_2.val_2 FROM tbl_6 JOIN tbl_7 USING (org_id) JOIN tbl_2 ON tbl_7.val_7 = tbl_2.val_2;".into(),
            "SELECT pk_0 FROM tbl_0 WHERE EXISTS (SELECT 1 FROM tbl_6 JOIN tbl_7 USING (org_id) WHERE tbl_7.val_7 > 0);".into(),
        ],
        must_reject: vec![
            // `ON` leaves 2 copies of `org_id` in `(tbl_0 ⋈ tbl_1)`, so trailing `USING (org_id)` fails on SQLite/Postgres:
            "SELECT tbl_0.val_0 FROM tbl_0 JOIN tbl_1 ON tbl_0.val_0 = tbl_1.val_1 JOIN tbl_2 USING (org_id);".into(),
            // After a trailing `ON tbl_2`, `org_id` appears in both `(tbl_6 ⋈ tbl_7)` and `tbl_2`, so unqualified `org_id` is ambiguous:
            "SELECT org_id, val_6 FROM tbl_6 JOIN tbl_7 USING (org_id) JOIN tbl_2 ON tbl_7.val_7 = tbl_2.val_2;".into(),
        ],
        max_step_micros_budget: 250_000,
    };
    GrammarVerifier::new(synthetic_sql_tokenizer(), eight_suite.grammar.clone())
        .unwrap()
        .verify_batch_suite(&eight_suite)
        .unwrap();

    // 3. `[P1-5]` Non-SQLite (`Postgres` / `MySql`) single-column `!has_default` `INTEGER PRIMARY KEY`
    //    must NOT be omitted in `INSERT`, while `has_default = true` may be omitted:
    let pg_pk_tables = vec![
        TableSchema::new(
            "manual_items",
            vec![col_pk("id", "INTEGER"), col_nn("label", "TEXT")],
        ),
        TableSchema::new(
            "serial_items",
            vec![
                col_pk("id", "INTEGER").with_generation(portia_sql::schema::ColumnGenerationPolicy::DefaultExpr),
                col_nn("label", "TEXT"),
            ],
        ),
    ];
    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let write_suite = GrammarAuditSuite {
            name: format!("non_sqlite_int_pk_insert_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(extract_lark(
                compile_portable_lark_grammar_for_schemas_for_dialect(
                    &pg_pk_tables,
                    Mode::Write,
                    dialect,
                ),
            )),
            must_accept: vec![
                "INSERT INTO manual_items (id, label) VALUES (1, 'explicit');".into(),
                "INSERT INTO manual_items VALUES (1, 'explicit');".into(),
                "INSERT INTO serial_items (label) VALUES ('auto_default');".into(),
            ],
            must_reject: vec!["INSERT INTO manual_items (label) VALUES ('missing_pk');".into()],
            max_step_micros_budget: 250_000,
        };
        GrammarVerifier::new(synthetic_sql_tokenizer(), write_suite.grammar.clone())
            .unwrap()
            .verify_batch_suite(&write_suite)
            .unwrap();
    }
}

#[test]
fn physical_using_keys_at_the_discovery_limit() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};

    // Six disjoint composite pair keys and two all-schema keys exercise every
    // distinct key public discovery accepts from a four-relation catalog.
    // Composite primary-key membership makes each pair prefer its own two keys
    // to the shared ones.
    let mut schemas: Vec<_> = (0..4)
        .map(|i| {
            TableSchema::new(
                format!("rel{i}"),
                vec![col_nn("global_a", "INTEGER"), col_nn("global_b", "INTEGER")],
            )
        })
        .collect();
    let pairs = (0..4).flat_map(|i| (i + 1..4).map(move |j| (i, j)));
    for (group, (i, j)) in pairs.enumerate() {
        for column in [format!("local_{group}_a"), format!("local_{group}_b")] {
            for idx in [i, j] {
                schemas[idx].columns.push(col_pk(&column, "INTEGER"));
            }
        }
    }
    // Root the physical FROM and predicate for rel2 JOIN rel3 directly. Its
    // possible frames are ON, the composite pair it shares, or the shared pair.
    // This keeps unrelated SELECT branches out of this native check, and the
    // frames are read back from the emitted grammar so no packed bit layout is
    // hardcoded here.
    let emitted = extract_lark(specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        "start: select_stmt \";\"",
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::StrictContextFree,
    ));
    let mut frames: Vec<String> = Vec::new();
    let mut rest = emitted.as_str();
    while let Some(at) = rest.find("pn_src_12_") {
        rest = &rest[at + "pn_src_12_".len()..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && rest[digits..].starts_with("_0") {
            let frame = rest[..digits + 2].to_owned();
            if !frames.contains(&frame) {
                frames.push(frame);
            }
        }
    }
    assert!(
        frames.iter().any(|frame| frame.as_str() == "0_0"),
        "no ON frame for rel2 JOIN rel3: {frames:?}"
    );
    let cases: Vec<_> = frames
        .iter()
        .map(|frame| format!("pn_src_12_{frame} K_WHERE pn_pred_12_{frame}"))
        .collect();
    let start = format!(
        "start: K_SELECT \"*\" K_FROM ( {} ) \";\"",
        cases.join(" | ")
    );
    let grammar = specialize_portable_lark_for_schemas_with_tier(
        &schemas,
        &start,
        Mode::Read,
        SqlDialectKind::Sqlite,
        &[],
        None,
        ReadGrammarTier::StrictContextFree,
    );
    let verifier = build_sql_verifier(grammar);
    for (condition, operand, accepted) in [
        ("USING (local_5_a,local_5_b)", "local_5_b", true),
        ("USING (local_5_a,local_5_b)", "global_b", false),
        ("USING (global_a,global_b)", "global_b", true),
        ("USING (global_a,global_b)", "local_5_b", false),
        ("ON rel2.global_b=rel3.global_b", "global_b", false),
        ("ON rel2.global_b=rel3.global_b", "rel2.global_b", true),
    ] {
        let sql = format!("SELECT * FROM rel2 JOIN rel3 {condition} WHERE {operand}=1;");
        assert_eq!(
            verifier.verify_string_greedy(&sql).unwrap().is_accepted(),
            accepted,
            "{sql}"
        );
    }
}

#[test]
fn analytical_inner_scalar_coalesce_rejects_ungrouped_column_fallback() {
    let schemas = vec![
        TableSchema::new(
            "parent",
            vec![col_pk("id", "INTEGER"), col_nn("label", "TEXT")],
        ),
        TableSchema::new(
            "junction",
            vec![col_pk("id", "INTEGER"), col_nn("pid", "INTEGER")],
        ),
    ];
    for dialect in [SqlDialectKind::Sqlite, SqlDialectKind::Postgres] {
        let suite = GrammarAuditSuite {
            name: format!("anal_inner_scalar_coalesce_{dialect:?}"),
            grammar: GrammarUnderTest::Lark(extract_lark(
                compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Read, dialect),
            )),
            must_accept: vec![
                "SELECT (SELECT COALESCE(SUM(j.pid), 0) FROM junction j) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(j.pid), 0) FROM junction j WHERE j.pid = p.id) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(pid), 0) FROM junction WHERE pid = p.id) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(j.pid), COUNT(*)) FROM junction j WHERE j.pid = p.id) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(j.pid), j.id) FROM junction j WHERE j.pid = p.id GROUP BY j.id LIMIT 1) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(pid), id) FROM junction WHERE pid = p.id GROUP BY id LIMIT 1) FROM parent p;".into(),
                "SELECT id FROM parent WHERE id IN (SELECT COALESCE(SUM(j.pid), 0) FROM junction j);".into(),
                "SELECT id FROM parent WHERE id IN (SELECT COALESCE(SUM(j.pid), j.id) FROM junction j GROUP BY j.id);".into(),
            ],
            must_reject: vec![
                "SELECT COALESCE(SUM(j.pid), j.id) FROM junction j;".into(),
                "SELECT (SELECT COALESCE(SUM(j.pid), j.id) FROM junction j) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(j.pid), j.id) FROM junction j WHERE j.pid = p.id) FROM parent p;".into(),
                "SELECT p.id, (SELECT COALESCE(SUM(pid), id) FROM junction WHERE pid = p.id) FROM parent p;".into(),
                "SELECT id FROM parent WHERE id IN (SELECT COALESCE(SUM(j.pid), j.id) FROM junction j);".into(),
            ],
            max_step_micros_budget: 250_000,
        };
        if dialect == SqlDialectKind::Sqlite {
            verify_suite_on_synthetic_and_qwen35(&suite);
        } else {
            GrammarVerifier::new(synthetic_sql_tokenizer(), suite.grammar.clone())
                .unwrap()
                .verify_batch_suite(&suite)
                .unwrap();
        }
    }
}

#[test]
fn wide_post_from_qualifiers_follow_the_join_prefix() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = (0..9)
        .map(|i| TableSchema::new(format!("rel{i}"), vec![col_nn(&format!("val{i}"), "INTEGER")]))
        .collect();
    let grammar = specialize_portable_lark_for_schemas_with_tier(
        &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None,
        ReadGrammarTier::StrictContextFree,
    );
    let verifier = build_sql_verifier(grammar);
    for (sql, accepted) in [
        ("SELECT rel0.val0 FROM rel0 JOIN rel1 ON rel0.val0=rel1.val1;", true),
        ("SELECT rel0.val0 FROM rel0 JOIN rel1 ON rel2.val2=rel1.val1 JOIN rel2 ON rel2.val2=rel1.val1;", false),
        ("SELECT rel0.val0 FROM rel0 JOIN rel1 ON rel0.val0=rel1.val1 WHERE rel2.val2=1;", false),
        ("SELECT rel0.val0 FROM rel0 JOIN rel1 ON rel0.val0=rel1.val1 ORDER BY rel2.val2;", false),
        ("SELECT rel0.val0 FROM rel0 ORDER BY rel2.val2;", false),
        ("SELECT rel0.val0 FROM rel0 ORDER BY rel0.val0;", true),
        ("SELECT rel0.val0 FROM rel0 WHERE EXISTS (SELECT 1 FROM rel1 WHERE rel1.val1=rel0.val0);", true),
        ("SELECT rel0.val0 FROM rel0 WHERE EXISTS (SELECT 1 FROM rel1 WHERE rel1.val1=rel2.val2);", false),
        ("SELECT rel0.val0 FROM rel0 WHERE EXISTS (SELECT 1 FROM rel1 JOIN rel2 ON rel0.val0=rel2.val2 WHERE rel1.val1=rel0.val0);", true),
        ("SELECT rel0.val0 FROM rel0 WHERE EXISTS (SELECT 1 FROM rel1 JOIN rel2 ON rel3.val3=rel2.val2);", false),
        ("SELECT rel0.val0 FROM rel0 JOIN rel2 ON rel0.val0=rel2.val2 WHERE EXISTS (SELECT 1 FROM rel1 JOIN rel0 ON rel0.val0=rel1.val1 WHERE rel2.val2=rel1.val1);", true),
        ("SELECT rel0.val0 FROM rel0 WHERE EXISTS (SELECT 1 FROM rel1 JOIN rel1 ON rel1.val1=rel0.val0);", false),
    ] {
        assert_eq!(portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), accepted, "{sql}");
        let verdict = verifier.verify_string_greedy(sql).unwrap();
        assert_eq!(verdict.is_accepted(), accepted, "{sql}: {verdict:?}");
    }
}

#[test]
fn wide_post_from_masks_the_unjoined_qualifier_at_its_discriminating_token() {
    use lark_bpe_proptest::TraceVerdict;
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let mut schemas = vec![
        TableSchema::new("Invoice", vec![col_pk("InvoiceId", "INTEGER")]),
        TableSchema::new("InvoiceLine", vec![col_nn("InvoiceId", "INTEGER"), col_nn("TrackId", "INTEGER")]),
        TableSchema::new("Track", vec![col_pk("TrackId", "INTEGER")]),
    ];
    schemas.extend((0..6).map(|i| TableSchema::new(format!("other{i}"), vec![col_nn(&format!("v{i}"), "INTEGER")])));
    let mut tokenizers = vec![synthetic_sql_tokenizer()];
    if let Some((_, qwen)) = cached_qwen35_tokenizer() {
        tokenizers.push(qwen);
    } else {
        assert!(std::env::var_os("PORTIA_REQUIRE_QWEN_TOKENIZER").is_none(), "Qwen tokenizer fixture required");
    }
    for tier in [ReadGrammarTier::StrictContextFree, ReadGrammarTier::AnalyticalWithCteAndAliases] {
        let lark = extract_lark(specialize_portable_lark_for_schemas_with_tier(
            &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None, tier,
        ));
        for tokenizer in &tokenizers {
            let limits = lark_bpe_proptest::worker_parser_limits();
            let verifier = GrammarVerifier::with_limits(tokenizer.clone(), GrammarUnderTest::Lark(lark.clone()), limits.clone()).unwrap();
            for before in [
                "SELECT Invoice.InvoiceId FROM Invoice INNER JOIN InvoiceLine ON ",
                "SELECT Invoice.InvoiceId FROM Invoice JOIN InvoiceLine ON Invoice.InvoiceId=InvoiceLine.InvoiceId WHERE ",
                "SELECT Invoice.InvoiceId FROM Invoice JOIN InvoiceLine ON Invoice.InvoiceId=InvoiceLine.InvoiceId GROUP BY ",
                "SELECT Invoice.InvoiceId FROM Invoice JOIN InvoiceLine ON Invoice.InvoiceId=InvoiceLine.InvoiceId GROUP BY Invoice.InvoiceId HAVING ",
                "SELECT Invoice.InvoiceId FROM Invoice JOIN InvoiceLine ON Invoice.InvoiceId=InvoiceLine.InvoiceId ORDER BY ",
            ] {
                let bad = format!("{before}Track.");
                let tokens = tokenizer.tokenize_str(&bad);
                for verdict in [verifier.verify_token_sequence(&tokens).unwrap(), verifier.verify_token_sequence_canonical(&tokens).unwrap()] {
                    let TraceVerdict::MaskRejectedAtStep { step_index, token_id, .. } = verdict else {
                        panic!("{tier:?} must mask the qualifier by its dot: {bad}: {verdict:?}")
                    };
                    let trie = tokenizer.tok_env().tok_trie();
                    let end: usize = tokens[..=step_index].iter().map(|id| trie.token(*id).len()).sum();
                    assert!(end > before.len() && end <= bad.len(), "masked an earlier valid prefix of {bad} at {end}");
                    eprintln!("{tier:?} {bad} blocked token {token_id} at byte {end}");
                }
                let good = if before.ends_with("HAVING ") || before.ends_with("ON ") || before.ends_with("WHERE ") {
                    format!("{before}Invoice.InvoiceId=InvoiceLine.InvoiceId;")
                } else {
                    format!("{before}Invoice.InvoiceId;")
                };
                let verdict = verifier.verify_str_with_item_ceiling(&good, limits.step_max_items).unwrap();
                assert!(verdict.is_accepted(), "{tier:?} {good}: {verdict:?}");
            }
        }
    }
}

#[test]
fn wide_post_from_uses_the_final_native_bit_and_retains_the_65_table_fallback() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    for count in [63, 64, 65] {
        let schemas: Vec<_> = (0..count).map(|i| TableSchema::new(
            format!("t{i:02}"), vec![col_nn(&format!("v{i:02}"), "INTEGER")],
        )).collect();
        let last = count - 1;
        let present = format!("SELECT t00.v00 FROM t00 JOIN t{last:02} ON t00.v00=t{last:02}.v{last:02} ORDER BY t{last:02}.v{last:02};");
        let absent = format!("SELECT t00.v00 FROM t00 JOIN t01 ON t00.v00=t01.v01 WHERE t{last:02}.v{last:02}=1;");
        let nested = format!("SELECT t{last:02}.v{last:02} FROM t{last:02} WHERE EXISTS (SELECT t01.v01,t00.v00 FROM t00 JOIN t01 ON t00.v00=t01.v01 WHERE t{last:02}.v{last:02}=t00.v00);");
        let tiers: &[ReadGrammarTier] = if count == 63 {
            &[ReadGrammarTier::StrictContextFree]
        } else {
            &[ReadGrammarTier::StrictContextFree, ReadGrammarTier::AnalyticalWithCteAndAliases]
        };
        for &tier in tiers {
            let grammar = specialize_portable_lark_for_schemas_with_tier(
                &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None, tier,
            );
            let verifier = build_sql_verifier(grammar);
            for (sql, binds, accepted) in [(&present, true, true), (&nested, true, true), (&absent, false, count == 65)] {
                assert_eq!(portia_sql::bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), binds);
                let verdict = verifier.verify_string_greedy(sql).unwrap();
                assert_eq!(verdict.is_accepted(), accepted, "{tier:?} {sql}: {verdict:?}");
            }
        }
    }
}

#[test]
fn wide_post_from_correlated_alias_can_shadow_an_enclosing_source() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = (0..7)
        .map(|i| TableSchema::new(format!("r{i}"), vec![col_nn(&format!("v{i}"), "INTEGER")]))
        .collect();
    let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
        &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ));
    for (operand, valid) in [("r2.v2", true), ("r3.v3", false)] {
        let sql = format!("SELECT r0.v0 FROM r0 JOIN r2 ON r0.v0=r2.v2 WHERE EXISTS (SELECT 1 FROM r1 AS x JOIN r0 ON r0.v0=x.v1 WHERE {operand}=x.v1);");
        assert_eq!(portia_sql::bind_sql_for_dialect(&sql, SqlDialectKind::Sqlite, Some(&schemas)).is_ok(), valid);
        let verdict = verifier.verify_string_greedy(&sql).unwrap();
        assert_eq!(verdict.is_accepted(), valid, "{sql}: {verdict:?}");
    }
}

#[test]
fn wide_post_from_requires_the_disclosed_table_even_when_its_fields_are_unknown() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas: Vec<_> = (0..7).map(|i| TableSchema::new(format!("r{i}"), vec![])).collect();
    for tier in [ReadGrammarTier::StrictContextFree, ReadGrammarTier::AnalyticalWithCteAndAliases] {
        let verifier = build_sql_verifier(specialize_portable_lark_for_schemas_with_tier(
            &schemas, "start: select_stmt \";\"", Mode::Read, SqlDialectKind::Sqlite, &[], None, tier,
        ));
        for (operand, valid) in [("r0.unknown", true), ("r2.unknown", false)] {
            let sql = format!("SELECT * FROM r0 JOIN r1 ON {operand}=r1.unknown;");
            let verdict = verifier.verify_string_greedy(&sql).unwrap();
            assert_eq!(verdict.is_accepted(), valid, "{tier:?} {sql}: {verdict:?}");
            if tier == ReadGrammarTier::AnalyticalWithCteAndAliases {
                let cte = format!("WITH sample_rows(v) AS (SELECT r0.unknown FROM r0 JOIN r1 ON {operand}=r1.unknown) SELECT v FROM sample_rows;");
                let verdict = verifier.verify_string_greedy(&cte).unwrap();
                assert_eq!(verdict.is_accepted(), valid, "{tier:?} {cte}: {verdict:?}");
            }
        }
    }
}


/// Five disclosed relations stay in the wide frame with one qualifier bit per
/// relation. A correlated subquery that redeclares a visible table must enter
/// its FROM frame without multiplying Earley items: the inner frame masks
/// inherited counters and counts local occurrences in bits `n..2*n`, so no
/// `outer_shadow_entries` permutation runs on the subquery `FROM`.
#[test]
fn goldhill_wide_five_relation_subquery_stays_under_worker_item_limit() {
    use portia_sql::grammar_trie::{specialize_portable_lark_for_schemas_with_tier, ReadGrammarTier};
    let schemas = vec![
        TableSchema::new(
            "client_workspaces_access_review_history",
            vec![
                col_pk("workspace_key", "INTEGER"),
                col_nn("workspace_key_access_review_at_min", "TEXT"),
            ],
        ),
        TableSchema::new(
            "client_workspaces",
            vec![
                col_pk("workspace_key", "INTEGER"),
                col_nn("workspace_slug", "TEXT"),
            ],
        ),
        TableSchema::new(
            "account_invoices",
            vec![
                col_pk("workspace_key", "INTEGER"),
                col_nn("invoice_total", "INTEGER"),
            ],
        ),
        TableSchema::new(
            "client_workspace_members",
            vec![
                col_pk("workspace_key", "INTEGER"),
                col_nn("member_email", "TEXT"),
            ],
        ),
        TableSchema::new(
            "account_ledger_entries",
            vec![
                col_pk("workspace_key", "INTEGER"),
                col_nn("entry_amount", "INTEGER"),
            ],
        ),
    ];
    let accepted = "SELECT workspace_key, workspace_key_access_review_at_min FROM client_workspaces_access_review_history JOIN client_workspaces USING (workspace_key) JOIN account_invoices USING (workspace_key) WHERE workspace_key=(SELECT workspace_key FROM client_workspaces WHERE workspace_slug='Goldhill Labs');";
    let outside = "SELECT workspace_key FROM client_workspaces JOIN account_invoices USING (workspace_key) WHERE account_ledger_entries.entry_amount = 1 AND workspace_key=(SELECT workspace_key FROM client_workspaces WHERE workspace_slug='Goldhill Labs');";
    let inside = "SELECT workspace_key FROM client_workspaces JOIN account_invoices USING (workspace_key) WHERE workspace_key=(SELECT workspace_key FROM client_workspaces WHERE account_ledger_entries.entry_amount = 1);";
    let limits = lark_bpe_proptest::worker_parser_limits();
    let ceiling = limits.step_max_items;
    for tier in [
        ReadGrammarTier::StrictContextFree,
        ReadGrammarTier::AnalyticalWithCteAndAliases,
    ] {
        let lark = extract_lark(specialize_portable_lark_for_schemas_with_tier(
            &schemas,
            "start: select_stmt \";\"",
            Mode::Read,
            SqlDialectKind::Sqlite,
            &[],
            None,
            tier,
        ));
        eprintln!("{tier:?} five-relation wide grammar: {} bytes", lark.len());
        let verifier = GrammarVerifier::with_limits(
            synthetic_sql_tokenizer(),
            GrammarUnderTest::Lark(lark),
            limits.clone(),
        )
        .expect("compile the five-relation wide Lark");
        let verdict = verifier
            .verify_str_with_item_ceiling(accepted, ceiling)
            .unwrap_or_else(|err| panic!("{tier:?} Goldhill Labs subquery: {err}"));
        eprintln!("{tier:?} Goldhill Labs subquery: {verdict:?}");
        assert!(verdict.is_accepted(), "{tier:?} Goldhill Labs subquery: {verdict:?}");
        // The wide frame must stay far inside the worker budget, not just pass.
        let quarter = ceiling / 4;
        let tight = verifier
            .verify_str_with_item_ceiling(accepted, quarter)
            .unwrap_or_else(|err| panic!("{tier:?} Goldhill Labs subquery under {quarter} items: {err}"));
        assert!(tight.is_accepted(), "{tier:?} Goldhill Labs subquery under {quarter} items: {tight:?}");
        for sql in [outside, inside] {
            let masked = verifier
                .verify_str_with_item_ceiling(sql, ceiling)
                .unwrap_or_else(|err| panic!("{tier:?} {sql}: {err}"));
            eprintln!("{tier:?} {sql}: {masked:?}");
            assert!(
                !masked.is_accepted(),
                "{tier:?} unjoined account_ledger_entries must stay masked: {sql}"
            );
        }
    }
    assert!(
        portia_sql::bind_sql_for_dialect(outside, SqlDialectKind::Sqlite, Some(&schemas)).is_err(),
        "binder must reject the unjoined relation outside the subquery"
    );
    assert!(
        portia_sql::bind_sql_for_dialect(inside, SqlDialectKind::Sqlite, Some(&schemas)).is_err(),
        "binder must reject the unjoined relation inside the subquery"
    );
}
