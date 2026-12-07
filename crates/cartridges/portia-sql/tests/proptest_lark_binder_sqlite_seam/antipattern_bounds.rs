use super::*;
use lark_bpe_proptest::{worker_parser_limits, TraceVerdict};
use portia_sql::ReadGrammarTier::{AnalyticalWithCteAndAliases, StrictContextFree};

fn schemas_at(width: usize) -> Vec<TableSchema> {
    let (_, mut schemas) = setup_fixture(SchemaProfile::GuardedMixed);
    for index in schemas.len()..width {
        schemas.push(TableSchema::new(
            format!("t{index}"),
            vec![ColumnSchema::new(
                "id",
                CanonicalSqlType::Integer,
                ColumnConstraint::NotNull,
            )],
        ));
    }
    schemas
}

fn worker_verifier(
    schemas: &[TableSchema],
    mode: Mode,
    harness: TokenizerHarness,
) -> GrammarVerifier {
    GrammarVerifier::with_limits(
        harness,
        GrammarUnderTest::Lark(lark_for(schemas, mode)),
        worker_parser_limits(),
    )
    .unwrap()
}

fn byte_tokens() -> TokenizerHarness {
    TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap()
}

fn byte_verifier(schemas: &[TableSchema], mode: Mode) -> GrammarVerifier {
    worker_verifier(schemas, mode, byte_tokens())
}

fn check(verifier: &GrammarVerifier, sql: &str, accept: bool) {
    let verdict = verifier
        .verify_str_with_item_ceiling(sql, worker_parser_limits().step_max_items)
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert!(
        matches!(
            (&verdict, accept),
            (TraceVerdict::Accepted { .. }, true)
                | (TraceVerdict::MaskRejectedAtStep { .. }, false)
        ),
        "{sql}: {verdict:?}"
    );
}

#[test]
fn projected_exists_preserves_outer_qualifier_and_remaining_scalar_depth() {
    // A catalog wider than the native qualifier budget defers an unbound outer
    // qualifier to the SQL binder instead of masking it in the Lark grammar.
    for width in [3, 6] {
        let native = width <= 4;
        let schemas = schemas_at(width);
        for tier in [StrictContextFree, AnalyticalWithCteAndAliases] {
            let verifier = GrammarVerifier::with_limits(
                byte_tokens(),
                analytical_read_lark(&schemas, SqlDialectKind::Sqlite, tier),
                worker_parser_limits(),
            )
            .unwrap();
            for (sql, accept) in [
            ("SELECT EXISTS (SELECT 1 FROM t2 WHERE accounts.score=1) FROM accounts;", true),
            ("SELECT EXISTS (SELECT 1 FROM t2 WHERE accounts.score=1) FROM events;", !native),
            ("SELECT EXISTS (SELECT 1 FROM t2 WHERE events.delta=1) FROM events;", true),
            ("SELECT EXISTS (SELECT 1 FROM t2 WHERE events.delta=1) FROM accounts;", !native),
            ("SELECT CAST(EXISTS(SELECT 1 FROM events WHERE ABS(events.delta)=1) AS INTEGER) FROM accounts;", true),
            ("SELECT CAST(CAST(EXISTS(SELECT 1 FROM events WHERE ABS(events.delta)=1) AS INTEGER) AS INTEGER) FROM accounts;", false),
        ] {
            check(&verifier, sql, accept);
        }
            if !native {
                for sql in [
                    "SELECT EXISTS (SELECT 1 FROM t2 WHERE accounts.score=1) FROM events;",
                    "SELECT EXISTS (SELECT 1 FROM t2 WHERE events.delta=1) FROM accounts;",
                ] {
                    assert!(
                        bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(&schemas)).is_err(),
                        "{sql}",
                    );
                }
            }
            if width == 6 {
                for first_join in ["USING (acct_id)", "ON 1=1"] {
                    let inner = format!("SELECT 1 FROM events JOIN accounts {first_join} JOIN t2 ON 1=1 JOIN t3 ON 1=1 JOIN t4 ON 1=1");
                    let outer = "SELECT * FROM accounts WHERE EXISTS";
                    check(&verifier, &format!("{outer} ({inner});"), true);
                    check(
                        &verifier,
                        &format!("{outer} ({inner} JOIN t5 ON 1=1);"),
                        false,
                    );
                }
            }
        }
    }
}

fn check_binding(schemas: &[TableSchema], sql: &str, expected_error: Option<&str>) {
    let result = bind_sql_for_dialect(sql, SqlDialectKind::Sqlite, Some(schemas));
    if let Some(reason) = expected_error {
        let error = result.unwrap_err();
        assert!(
            matches!(&error, portia_sql::SqlBindError::Schema(detail) if detail.contains(reason)),
            "{sql}: {error}"
        );
    } else {
        result.unwrap_or_else(|error| panic!("{sql}: {error}"));
    }
}

fn check_arithmetic(
    verifier: &GrammarVerifier,
    schemas: &[TableSchema],
    sql: &str,
    accepted: bool,
) {
    if accepted {
        check(verifier, sql, true);
        check_binding(schemas, sql, None);
    } else {
        check_binding(schemas, sql, Some("binary arithmetic"));
    }
}

#[test]
fn binder_enforces_arithmetic_concatenation_and_case_budgets_on_compact_grammar() {
    let schemas = schemas_at(2);
    let read = byte_verifier(&schemas, Mode::Read);
    let write = byte_verifier(&schemas, Mode::Write);
    let strict = GrammarVerifier::with_limits(
        byte_tokens(),
        analytical_read_lark(&schemas, SqlDialectKind::Sqlite, StrictContextFree),
        worker_parser_limits(),
    )
    .unwrap();
    for count in [4, 5, 20] {
        for (column, operator) in [("delta", " - "), ("note", " || ")] {
            let expr = joined(column, operator, count + 1);
            let select = format!("SELECT {expr} FROM events;");
            let update = format!("UPDATE events SET {column}={expr} WHERE ev_id=1;");
            // Compact .lark accepts flat repeated tails; expr_binder enforces <= 4 binary ops.
            check(&read, &select, true);
            check(&write, &update, true);
            check_binding(&schemas, &select, (count > 4).then_some("binary arithmetic"));
            check_binding(&schemas, &update, (count > 4).then_some("binary arithmetic"));
        }
    }
    for verifier in [&read, &strict] {
        for (expr, accepted) in [
            ("delta + delta || delta + delta * delta", true),
            ("delta + delta || delta + delta * delta - delta", false),
            ("SUM(delta) + 1 + 1 + 1 + 1", true),
            ("SUM(delta) + 1 + 1 + 1 + 1 + 1", false),
            ("ABS(1 + SUM(delta) + 1 + 1 + 1)", true),
            ("ABS(1 + SUM(delta) + 1 + 1 + 1 + 1)", false),
        ] {
            let sql = format!("SELECT {expr} FROM events;");
            check(verifier, &sql, true);
            check_binding(&schemas, &sql, (!accepted).then_some("binary arithmetic"));
        }
    }
    for (tail, accepted) in [("", true), (" - 1", false)] {
        let update = format!("UPDATE events SET note=note || 1 + delta * delta / 2{tail} WHERE ev_id=1;");
        check(&write, &update, true);
        check_binding(&schemas, &update, (!accepted).then_some("binary arithmetic"));
        for expr in ["delta + 1 + SUM(delta) + 1 + 1", "SUM(delta) + 1 + delta + 1 + 1"] {
            let grouped = format!("SELECT {expr}{tail} FROM events GROUP BY delta;");
            check(&read, &grouped, true);
            check_binding(&schemas, &grouped, (!accepted).then_some("binary arithmetic"));
        }
    }

    let check_case = |expr: &str, mask_accepts: bool, expected_error: Option<&str>| {
        let select = format!("SELECT {expr} FROM events;");
        let update = format!("UPDATE events SET delta={expr} WHERE ev_id=1;");
        for (verifier, sql) in [(&read, &select), (&write, &update)] {
            check(verifier, sql, mask_accepts);
            check_binding(&schemas, sql, expected_error);
        }
    };
    for count in [4, 5] {
        let branches = " WHEN delta>0 THEN delta".repeat(count);
        check_case(
            &format!("CASE{branches} ELSE 0 END"),
            true,
            (count > 4).then_some("at most 4 WHEN branches"),
        );
    }
    let inner = "CASE WHEN delta>0 THEN delta ELSE 0 END";
    for (expr, nested) in [
        ("CASE delta WHEN 1 THEN delta ELSE 0 END".into(), false),
        (format!("CASE {inner} WHEN 1 THEN delta ELSE 0 END"), true),
        ("CASE WHEN ABS(delta)>0 THEN ABS(delta) ELSE 0 END".into(), false),
        (format!("CASE WHEN delta>0 THEN {inner} ELSE 0 END"), true),
        (format!("CASE WHEN delta>0 THEN 0 ELSE {inner} END"), true),
        (format!("CASE WHEN {inner}>0 THEN delta ELSE 0 END"), true),
        (format!("CASE WHEN delta>0 THEN ABS({inner}) ELSE 0 END"), true),
        (format!("CASE WHEN delta>0 THEN ({inner}) ELSE 0 END"), true),
    ] {
        check_case(&expr, true, nested.then_some("Nested CASE"));
    }
    for (expr, mask_accepts, nested) in [
        ("CASE WHEN delta>0 THEN (SELECT MAX(delta) FROM events) ELSE 0 END".into(), true, false),
        ("CASE WHEN EXISTS (SELECT 1 FROM accounts WHERE accounts.acct_id=events.acct_id AND accounts.score>0) THEN delta ELSE 0 END".into(), true, false),
        ("CASE WHEN EXISTS (SELECT 1 FROM accounts WHERE accounts.acct_id=events.acct_id AND (CASE WHEN accounts.score>0 THEN 1 ELSE 0 END)=1) THEN delta ELSE 0 END".into(), false, true),
        (format!("CASE WHEN delta>0 THEN (SELECT {inner} FROM events) ELSE 0 END"), true, true),
    ] {
        let sql = format!("SELECT {expr} FROM events;");
        check(&read, &sql, mask_accepts);
        check_binding(&schemas, &sql, nested.then_some("Nested CASE"));
    }
    let siblings = format!("SELECT {inner}, {inner} FROM events;");
    check(&read, &siblings, true);
    check_binding(&schemas, &siblings, None);
}

#[test]
fn antipattern_2_compound_set_ops_cap_at_single_tail() {
    let schemas = schemas_at(2);
    let strict = GrammarVerifier::with_limits(
        byte_tokens(),
        analytical_read_lark(&schemas, SqlDialectKind::Sqlite, StrictContextFree),
        worker_parser_limits(),
    )
    .unwrap();
    for op in ["UNION", "UNION ALL", "INTERSECT", "EXCEPT"] {
        let pair = format!("SELECT acct_id FROM accounts {op} SELECT acct_id FROM events");
        check(&strict, &format!("{pair};"), true);
        check(
            &strict,
            &format!("{pair} {op} SELECT acct_id FROM accounts;"),
            false,
        );
    }
    let verifier = byte_verifier(&schemas, Mode::Read);
    let schemas_five = schemas_at(5);
    let verifier_five = byte_verifier(&schemas_five, Mode::Read);
    let outer_arm = "SELECT x FROM c";
    for (cat, mask) in [(&schemas, &verifier), (&schemas_five, &verifier_five)] {
        for (cte, head) in [
            ("c", "SELECT delta AS x FROM events"),
            ("c(x)", "SELECT events.delta FROM events JOIN accounts USING (acct_id)"),
        ] {
            let outer = format!("{outer_arm} UNION ALL {outer_arm}");
            let legal = format!("WITH {cte} AS ({head} ORDER BY events.delta LIMIT 1) {outer};");
            check(mask, &legal, true);
            check_binding(cat, &legal, None);
            let inner = format!("{head} UNION ALL SELECT acct_id FROM accounts");
            let doubled = format!("WITH {cte} AS ({inner}) {outer};");
            check(mask, &doubled, false);
            check_binding(cat, &doubled, Some("at most one set operator"));
        }
    }
    let derived = "SELECT * FROM (SELECT acct_id FROM accounts UNION SELECT acct_id FROM events) u";
    check(&verifier, &format!("{derived};"), true);
    check(
        &verifier,
        &format!("{derived} EXCEPT SELECT acct_id FROM events;"),
        false,
    );
    for head in [
        "SELECT acct_id FROM accounts",
        "SELECT e.acct_id FROM events e",
        "SELECT e.acct_id + COUNT(*) FROM events e JOIN accounts a ON e.acct_id = a.acct_id GROUP BY e.acct_id",
        "WITH q AS (SELECT acct_id FROM accounts) SELECT acct_id FROM q",
    ] {
        for op in ["UNION", "UNION ALL", "INTERSECT", "EXCEPT"] {
            let pair = format!("{head} {op} SELECT acct_id FROM events");
            check(&verifier, &format!("{pair};"), true);
            check(&verifier, &format!("{pair} {op} SELECT acct_id FROM accounts;"), false);
        }
    }
}

#[test]
fn outer_select_blocks_unprobed_free_identifiers_and_admits_shared_physical_columns() {
    use portia_sql::schema::{ForeignKeyDeleteRule, ForeignKeyEdge};

    let subscribers = TableSchema::new(
        "hosting_subscribers",
        vec![
            ColumnSchema::new("subscriber_key", CanonicalSqlType::Integer, ColumnConstraint::PrimaryKey),
            ColumnSchema::new("tenant_name", CanonicalSqlType::Text, ColumnConstraint::NotNull),
        ],
    );
    let mut invoices = TableSchema::new(
        "usage_invoices",
        vec![
            ColumnSchema::new("invoice_key", CanonicalSqlType::Integer, ColumnConstraint::PrimaryKey),
            ColumnSchema::new("subscriber_key", CanonicalSqlType::Integer, ColumnConstraint::NotNull),
            ColumnSchema::new("meter_blocks", CanonicalSqlType::Integer, ColumnConstraint::NotNull),
            ColumnSchema::new("invoiced_cents", CanonicalSqlType::Integer, ColumnConstraint::NotNull),
        ],
    );
    invoices.foreign_keys.push(ForeignKeyEdge {
        constraint_id: None,
        column_order: 0,
        child_table: "usage_invoices".into(),
        child_fk_column: "subscriber_key".into(),
        parent_table: "hosting_subscribers".into(),
        parent_pk_column: "subscriber_key".into(),
        on_delete: ForeignKeyDeleteRule::Restrict,
    });
    let mut postings = TableSchema::new(
        "usage_invoice_postings",
        vec![
            ColumnSchema::new("posting_id", CanonicalSqlType::Integer, ColumnConstraint::PrimaryKey),
            ColumnSchema::new("invoice_key", CanonicalSqlType::Integer, ColumnConstraint::NotNull),
            ColumnSchema::new("posting_exception_reason", CanonicalSqlType::Text, ColumnConstraint::Nullable),
        ],
    );
    postings.foreign_keys.push(ForeignKeyEdge {
        constraint_id: None,
        column_order: 0,
        child_table: "usage_invoice_postings".into(),
        child_fk_column: "invoice_key".into(),
        parent_table: "usage_invoices".into(),
        parent_pk_column: "invoice_key".into(),
        on_delete: ForeignKeyDeleteRule::Restrict,
    });

    // 1. Only `hosting_subscribers` probed: purely probed derived queries remain closed over
    // disclosed columns, while open-identifier partial catalogs admit derived queries over unprobed sources.
    let single_verifier = GrammarVerifier::with_limits(
        byte_tokens(),
        analytical_read_lark(std::slice::from_ref(&subscribers), SqlDialectKind::Sqlite, AnalyticalWithCteAndAliases),
        worker_parser_limits(),
    )
    .unwrap();
    let single_open_verifier = byte_verifier(std::slice::from_ref(&subscribers), Mode::Read);
    check(&single_verifier, "SELECT subscriber_key, tenant_name FROM hosting_subscribers;", true);
    check(&single_open_verifier, "SELECT subscriber_key, tenant_name FROM hosting_subscribers;", true);
    for closed_probed in [
        "SELECT invoice_key FROM (SELECT subscriber_key FROM hosting_subscribers);",
        "SELECT _invoice_key FROM (SELECT subscriber_key FROM hosting_subscribers);",
        "SELECT u.invoice_key FROM (SELECT subscriber_key FROM hosting_subscribers) u;",
    ] {
        check(&single_verifier, closed_probed, false);
        check(&single_open_verifier, closed_probed, false);
    }
    for open_unprobed in [
        "SELECT invoice_key FROM (SELECT subscriber_key FROM unprobed_subscribers);",
        "SELECT u.invoice_key FROM (SELECT subscriber_key FROM unprobed_subscribers) u;",
    ] {
        check(&single_verifier, open_unprobed, false);
        check(&single_open_verifier, open_unprobed, true);
    }

    // 2. Shared physical column `invoice_key` across `usage_invoices` + `usage_invoice_postings`
    // across bounded (3, 6) and wide (8) disclosed catalogs:
    for width in [3, 6, 8] {
        let mut catalog = vec![subscribers.clone(), invoices.clone(), postings.clone()];
        for idx in catalog.len()..width {
            catalog.push(TableSchema::new(
                format!("aux_rel_{idx}"),
                vec![ColumnSchema::new(format!("aux_id_{idx}"), CanonicalSqlType::Integer, ColumnConstraint::PrimaryKey)],
            ));
        }
        let verifier = GrammarVerifier::with_limits(
            byte_tokens(),
            analytical_read_lark(&catalog, SqlDialectKind::Sqlite, AnalyticalWithCteAndAliases),
            worker_parser_limits(),
        )
        .unwrap();
        let open_verifier = byte_verifier(&catalog, Mode::Read);
        for legal in [
            "SELECT invoice_key, meter_blocks, invoiced_cents FROM usage_invoices;",
            "SELECT invoice_key, meter_blocks, invoiced_cents FROM usage_invoices u;",
            "SELECT invoice_key, meter_blocks, invoiced_cents, posting_exception_reason FROM usage_invoices JOIN usage_invoice_postings USING (invoice_key);",
            "SELECT invoice_key, u.meter_blocks, p.posting_exception_reason FROM usage_invoices u JOIN usage_invoice_postings p USING (invoice_key);",
        ] {
            check(&verifier, legal, true);
            check(&open_verifier, legal, true);
        }
        let open_derived = "SELECT unprobed_col FROM (SELECT invoice_key FROM unprobed_invoices) u;";
        check(&verifier, open_derived, false);
        check(&open_verifier, open_derived, true);
        for rejected in [
            "SELECT _invoice_key FROM (SELECT invoice_key FROM usage_invoices);",
            "SELECT unprobed_col FROM (SELECT invoice_key FROM usage_invoices);",
            "SELECT u.unprobed_col FROM (SELECT invoice_key FROM usage_invoices) u;",
        ] {
            check(&verifier, rejected, false);
            check(&open_verifier, rejected, false);
        }
    }
}

#[test]
fn antipattern_1_derived_table_stratification_accepts_single_flat_and_rejects_all_cycles() {
    for width in [2, 6, 15] {
        let verifier = byte_verifier(&schemas_at(width), Mode::Read);
        for sql in [
            "SELECT * FROM (SELECT ev_id, delta FROM events WHERE delta > 0) d WHERE d.delta > 1;",
            "SELECT d.ev_id, a.label FROM (SELECT ev_id, acct_id FROM events) AS d JOIN accounts AS a ON d.acct_id = a.acct_id;",
            "SELECT * FROM (SELECT acct_id FROM accounts UNION SELECT acct_id FROM events) u;",
        ] { check(&verifier, sql, true); }
        for sql in [
            "SELECT * FROM (SELECT * FROM (SELECT * FROM events));",
            "SELECT * FROM (SELECT * FROM (SELECT * FROM events) d1) d2;",
            "SELECT ev_id FROM events WHERE EXISTS (SELECT 1 FROM (SELECT ev_id FROM events) d);",
            "SELECT (SELECT d.ev_id FROM (SELECT ev_id FROM events) d LIMIT 1) FROM events;",
            "WITH c AS (SELECT * FROM (SELECT * FROM events) d) SELECT * FROM c;",
            "SELECT a.ev_id FROM (SELECT ev_id FROM events) a JOIN (SELECT ev_id FROM events) b ON a.ev_id = b.ev_id;",
        ] { check(&verifier, sql, false); }
    }
}

#[test]
fn antipattern_3_join_hops_self_join_multiplicity_and_cte_shadowing_fail_closed() {
    for width in [2, 6, 7, 15] {
        let schemas = schemas_at(width);
        let verifier = byte_verifier(&schemas, Mode::Read);
        if width >= 6 {
            let joins = "SELECT * FROM events JOIN accounts ON 1=1 JOIN t2 ON 1=1 JOIN t3 ON 1=1 JOIN t4 ON 1=1";
            check(&verifier, &format!("{joins};"), true);
            check(&verifier, &format!("{joins} JOIN t5 ON 1=1;"), false);
        }
        let pair = "SELECT * FROM events e1 JOIN events e2 ON e1.acct_id = e2.acct_id";
        for (sql, accepted) in [
            (format!("{pair};"), true),
            (format!("{pair} JOIN accounts a ON a.acct_id = e2.acct_id;"), true),
            (format!("{pair} WHERE EXISTS (SELECT 1 FROM events e3 WHERE e3.acct_id = e1.acct_id);"), true),
            (format!("{pair} JOIN events e3 ON e2.acct_id = e3.acct_id;"), false),
            ("SELECT * FROM events JOIN events e2 ON events.acct_id = e2.acct_id JOIN events e3 ON e2.acct_id = e3.acct_id;".into(), false),
            ("WITH events AS (SELECT acct_id FROM accounts) SELECT * FROM events;".into(), false),
            ("WITH EVENTS AS (SELECT acct_id FROM accounts) SELECT * FROM EVENTS;".into(), false),
            ("WITH summary AS (SELECT acct_id FROM accounts) SELECT * FROM summary;".into(), true),
        ] { check(&verifier, &sql, accepted); }
    }
}

fn joined(item: &str, separator: &str, count: usize) -> String {
    vec![item; count].join(separator)
}

#[test]
fn antipattern_4_5_6_projection_arithmetic_boolean_and_dml_cte_bounds() {
    for width in [2, 15] {
        let mut schemas = schemas_at(width);
        for index in 1..=11 {
            schemas
                .iter_mut()
                .find(|s| s.table_name == "events")
                .unwrap()
                .columns
                .push(ColumnSchema::new(
                    format!("c{index}"),
                    CanonicalSqlType::Integer,
                    ColumnConstraint::NotNull,
                ));
        }
        let verifier = byte_verifier(&schemas, Mode::Read);
        for (value, accepted) in [("((delta))", true), ("(((delta)))", false)] {
            check(&verifier, &format!("SELECT {value} FROM events;"), accepted);
            check(
                &verifier,
                &format!("SELECT * FROM events WHERE {value} > 0;"),
                accepted,
            );
        }
        for (value, accepted) in [("((SUM(delta)))", true), ("(((SUM(delta))))", false)] {
            check(&verifier, &format!("SELECT {value} FROM events;"), accepted);
        }
        for count in [10, 11] {
            let columns = (1..=count)
                .map(|n| format!("c{n}"))
                .collect::<Vec<_>>()
                .join(", ");
            let aliases = (1..count)
                .map(|n| format!("1 AS k{n}"))
                .collect::<Vec<_>>()
                .join(", ");
            for sql in [
                format!("SELECT {columns} FROM events;"),
                format!("SELECT ev_id, {aliases} FROM events e;"),
                format!(
                    "SELECT {};",
                    joined("(SELECT MAX(delta) FROM events)", ", ", count)
                ),
            ] {
                check(&verifier, &sql, count == 10);
            }
        }
        for (expr, accepted) in [
            ("delta - delta + delta * delta / 2", true),
            ("-delta - delta - delta - delta - delta", true),
            ("(delta + delta + delta) - (delta + delta)", true),
            ("(delta + delta + delta) - (delta + delta + delta)", false),
            ("delta - delta - delta - delta - delta - delta", false),
            ("-delta - delta - delta - delta - delta - delta", false),
            (
                "((((delta - delta) - delta) - delta) - delta) - delta",
                false,
            ),
        ] {
            check_arithmetic(
                &verifier,
                &schemas,
                &format!("SELECT {expr} FROM events;"),
                accepted,
            );
        }
        for (prefix, suffix) in [
            ("SELECT * FROM events WHERE ", ";"),
            ("SELECT * FROM accounts JOIN events ON ", ";"),
            ("SELECT * FROM accounts WHERE EXISTS (SELECT 1 FROM events WHERE accounts.acct_id = events.acct_id AND ", ");"),
        ] {
            let correlated = suffix == ");";
            for (separator, cap) in [(" AND ", 8), (" OR ", 3)] {
                let terms = cap + 1 - usize::from(correlated && separator == " AND ");
                for (n, accepted) in [(terms, true), (terms + 1, false)] {
                    check(&verifier, &format!("{prefix}{}{suffix}", joined("events.ev_id > 0", separator, n)), accepted);
                }
            }
            for terms in [4, 5] {
                let group = joined("events.delta=1", " AND ", terms);
                check(&verifier, &format!("{prefix}({group}){suffix}"), terms == 4);
            }
            for (ands, ors, accepted) in [(8, 3, true), (9, 3, false), (8, 4, false)] {
                let left = joined("events.ev_id=1", " AND ", ands + 1 - usize::from(correlated));
                let right = joined("events.delta=2", " OR ", ors);
                check(&verifier, &format!("{prefix}{left} OR {right}{suffix}"), accepted);
            }
            for (pred, accepted) in [
                ("(events.ev_id > 0 AND events.delta > 0) AND (events.acct_id = 1 OR events.note IS NULL)", true),
                ("((events.ev_id = 1 AND events.delta = 2) OR events.acct_id = 3)", false),
                ("(events.ev_id=1 AND events.ev_id=2 AND events.ev_id=3) AND (events.ev_id=4 AND events.ev_id=5 AND events.ev_id=6) AND (events.ev_id=7 AND events.ev_id=8 AND events.ev_id=9) AND (events.ev_id=10 AND events.ev_id=11)", false),
            ] { check(&verifier, &format!("{prefix}{pred}{suffix}"), accepted); }
        }
    }
    let schemas = schemas_at(2);
    let write = byte_verifier(&schemas, Mode::Write);
    check_write_scalar_parentheses(&write);
    for count in [4, 5] {
        let expr = joined("1", " + ", count + 1);
        let sql = format!("INSERT INTO events (ev_id, acct_id, delta) VALUES (20, 1, {expr});");
        check_arithmetic(&write, &schemas, &sql, count == 4);
    }
    for count in [8, 9] {
        let tail = joined("delta < 0", " AND ", count);
        check(&write, &format!("WITH c(k) AS (SELECT acct_id FROM accounts) DELETE FROM events WHERE acct_id IN (SELECT k FROM c) AND {tail};"), count == 8);
    }
    for (sql, accepted) in [
        ("WITH c(k) AS (SELECT acct_id FROM accounts WHERE score = 0) DELETE FROM events WHERE acct_id IN (SELECT k FROM c) AND delta < 0;", true),
        ("WITH c1 AS (SELECT acct_id FROM accounts), c2 AS (SELECT acct_id FROM c1) DELETE FROM events WHERE acct_id IN (SELECT acct_id FROM c2);", false),
        ("WITH events AS (SELECT acct_id FROM accounts) DELETE FROM events WHERE acct_id = 1;", false),
    ] { check(&write, sql, accepted); }
}

fn check_write_scalar_parentheses(verifier: &GrammarVerifier) {
    for (value, accepted) in [("((1))", true), ("(((1)))", false)] {
        let insert = format!("INSERT INTO events (ev_id, acct_id, delta) VALUES (20, 1, {value});");
        check(verifier, &insert, accepted);
        let delete = format!("DELETE FROM events WHERE delta = {value};");
        check(verifier, &delete, accepted);
    }
}

#[test]
fn postgres_write_preserves_boolean_cte_comparisons_and_scalar_parentheses() {
    let mut schemas = schemas_at(2);
    for table in &mut schemas {
        table.columns.push(ColumnSchema::new(
            "flag",
            CanonicalSqlType::Boolean,
            ColumnConstraint::NotNull,
        ));
    }
    let dialect = SqlDialectKind::Postgres;
    let GrammarCartridgeSpec::LarkGrammar(grammar) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&schemas, Mode::Write, dialect)
    else {
        panic!("expected Postgres Write grammar");
    };
    let verifier = GrammarVerifier::with_limits(
        byte_tokens(),
        GrammarUnderTest::Lark(Arc::unwrap_or_clone(grammar)),
        worker_parser_limits(),
    )
    .unwrap();
    check_write_scalar_parentheses(&verifier);
    let sql = "WITH c AS (SELECT flag FROM accounts) DELETE FROM events WHERE flag = (SELECT flag FROM c);";
    check(&verifier, sql, true);
    assert!(matches!(
        bind_sql_for_dialect(sql, dialect, Some(&schemas)).unwrap(),
        BoundSqlStatement::Write(_)
    ));
}

const MERGES: [&str; 11] = [
    ") FROM (",
    "FROM (",
    "UNION ALL",
    "JOIN ",
    " AS ",
    ", 1 AS",
    " - ",
    " AND ",
    "((",
    "WITH ",
    " OR ",
];

// Reserve one delimiter token and randomly partition the bytes on both sides.
fn straddled_partition(
    harness: &TokenizerHarness,
    sql: &str,
    delimiter: &str,
    runner: &mut proptest::test_runner::TestRunner,
) -> Vec<u32> {
    let (prefix, suffix) = sql.rsplit_once(delimiter).unwrap();
    let delimiter_token = harness.tokenize_str(delimiter);
    assert_eq!(delimiter_token.len(), 1);
    let mut partition = |text: &str| {
        arb_token_partition_for_bytes(harness.clone(), text.as_bytes().to_vec())
            .new_tree(runner)
            .unwrap()
            .current()
    };
    let mut tokens = partition(prefix);
    tokens.extend(delimiter_token);
    tokens.extend(partition(suffix));
    tokens
}

fn check_partition(
    verifier: &GrammarVerifier,
    harness: &TokenizerHarness,
    sql: &str,
    delimiter: &str,
    accepted: bool,
    runner: &mut proptest::test_runner::TestRunner,
) {
    let tokens = straddled_partition(harness, sql, delimiter, runner);
    let verdict = verifier
        .verify_string_under_partition(sql, &tokens)
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    assert!(
        matches!(
            (&verdict, accepted),
            (TraceVerdict::Accepted { .. }, true)
                | (TraceVerdict::MaskRejectedAtStep { .. }, false)
        ),
        "{sql}: {verdict:?}"
    );
}

fn write_partition_cases(
    verifier: &GrammarVerifier,
    harness: &TokenizerHarness,
    runner: &mut proptest::test_runner::TestRunner,
) {
    let cte = "WITH c AS (SELECT acct_id FROM accounts)";
    let delete = "DELETE FROM events WHERE acct_id IN (SELECT acct_id FROM c)";
    for (sql, valid) in [
        (format!("{cte} {delete};"), true),
        (format!("{cte}, d AS (SELECT acct_id FROM c) {delete};"), false),
        ("WITH events AS (SELECT acct_id FROM accounts) DELETE FROM events WHERE acct_id IN (SELECT acct_id FROM events);".into(), false),
    ] {
        check_partition(verifier, harness, &sql, "WITH ", valid, runner);
    }
    for (delimiter, cap) in [(" AND ", 8), (" OR ", 3)] {
        for count in [cap, cap + 1] {
            let tail = joined("delta < 0", delimiter, count);
            let sql = format!("{cte} {delete}{delimiter}{tail};");
            check_partition(verifier, harness, &sql, delimiter, count == cap, runner);
        }
    }
    for (predicate, valid) in [
        ("(delta > 0 OR delta < 0)", true),
        ("((delta > 0 OR delta < 0) AND delta = 1)", false),
    ] {
        let sql = format!("{cte} {delete} AND {predicate};");
        check_partition(verifier, harness, &sql, " OR ", valid, runner);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    #[test]
    fn prop_antipattern_mutants_rejected_under_straddled_bpe(
        seed in any::<[u8; 32]>(),
        mut merges in arb_adversarial_bpe_merges(MERGES.iter().map(|s| s.as_bytes().to_vec()).collect(), 10),
    ) {
        use proptest::test_runner::{RngAlgorithm, TestRng, TestRunner};
        let mut runner = TestRunner::new_with_rng(ProptestConfig::default(), TestRng::from_seed(RngAlgorithm::ChaCha, &seed));
        merges.extend(["FROM (", "UNION ALL", "JOIN ", ", 1 AS", " - ", " AND ", " OR ", "WITH "].map(|s| s.as_bytes().to_vec()));
        let harness = TokenizerHarness::synthetic_byte_bpe(&merges, b"<eos>").unwrap();
        let schemas = schemas_at(2);
        let verifier = worker_verifier(&schemas, Mode::Read, harness.clone());
        let write = worker_verifier(&schemas, Mode::Write, harness.clone());
        write_partition_cases(&write, &harness, &mut runner);
        for count in [4, 5] {
            let sql = format!("SELECT {} FROM events;", joined("delta", " - ", count + 1));
            check_partition(&verifier, &harness, &sql, " - ", true, &mut runner);
            check_arithmetic(&verifier, &schemas, &sql, count == 4);
        }
        let projection = |n| (1..=n).map(|i| format!(", 1 AS c{i}")).collect::<String>();
        for (delimiter, good, bad) in [
            ("FROM (", "SELECT * FROM (SELECT * FROM events) d;".into(), "SELECT * FROM (SELECT * FROM (SELECT * FROM events) e) d;".into()),
            ("UNION ALL", "SELECT acct_id FROM accounts UNION ALL SELECT acct_id FROM events;".into(), "SELECT acct_id FROM accounts UNION ALL SELECT acct_id FROM events UNION ALL SELECT acct_id FROM accounts;".into()),
            ("UNION ALL", "WITH c AS (SELECT delta AS x FROM events) SELECT x FROM c UNION ALL SELECT x FROM c;".into(), "WITH c AS (SELECT delta AS x FROM events UNION ALL SELECT acct_id FROM accounts) SELECT x FROM c UNION ALL SELECT x FROM c;".into()),
            ("JOIN ", "SELECT * FROM events e1 JOIN events e2 ON 1=1;".into(), "SELECT * FROM events e1 JOIN events e2 ON 1=1 JOIN events e3 ON 1=1;".into()),
            (", 1 AS", format!("SELECT ev_id{} FROM events e;", projection(9)), format!("SELECT ev_id{} FROM events e;", projection(10))),
            (" AND ", format!("SELECT * FROM events WHERE {};", joined("ev_id=1", " AND ", 9)), format!("SELECT * FROM events WHERE {};", joined("ev_id=1", " AND ", 10))),
        ] {
            for (sql, accept) in [(good, true), (bad, false)] {
                check_partition(&verifier, &harness, &sql, delimiter, accept, &mut runner);
            }
        }
    }
}
