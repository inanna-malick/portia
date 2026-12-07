use portia_core::relay::PayloadGrammarAutomaton;
use portia_core::{GrammarCartridgeSpec, Mode};
use sqlx::Executor as _;

use crate::backend::{LiveSqlxPool, SqlDialectKind, SqlxMultiDbBackend};

use super::{col_new, verify_lark_suite, *};

#[test]
fn sql_keyword_and_special_identifier_grammars_align_with_sqlite_parser() {
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "CREATE TABLE \"order\" (
            \"index\" INTEGER PRIMARY KEY,
            \"select\" TEXT NOT NULL,
            \"where\" INTEGER NOT NULL,
            \"limit\" INTEGER NOT NULL,
            \"values\" TEXT NOT NULL,
            key TEXT NOT NULL,
            \"a\"\"b\" TEXT NOT NULL
        );
        CREATE TABLE \"group\" (
            \"index\" INTEGER PRIMARY KEY,
            \"table\" TEXT NOT NULL,
            \"order\" INTEGER NOT NULL
        );
        CREATE TABLE view (
            row INTEGER PRIMARY KEY,
            plan TEXT NOT NULL
        );
        INSERT INTO \"order\" VALUES (1, 'alpha', 10, 5, 'v1', 'k1', 'q1');
        INSERT INTO \"group\" VALUES (1, 'tbl_ref', 99);
        INSERT INTO view VALUES (1, 'fast');",
    )
    .unwrap();

    let schemas = inspect_all_table_schemas(&conn).unwrap();
    assert_eq!(schemas.len(), 3);
    let LiveSqlxPool::Sqlite(sqlite_pool) = conn.pool() else {
        panic!("expected sqlite pool");
    };

    for probe_sql in [
        "DESCRIBE \"order\";",
        "DESCRIBE \"group\";",
        "DESCRIBE \"view\";",
    ] {
        for dialect in SqlDialectKind::ALL {
            assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, probe_sql, &schemas)
                    .is_ok(),
                "expected DESCRIBE to pass on {dialect}: {probe_sql}"
            );
        }
    }
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Sqlite,
        "DESCRIBE view;",
        &schemas,
    )
    .is_ok());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Postgres,
        "DESCRIBE view;",
        &schemas,
    )
    .is_err());

    for valid_sql in [
        "SELECT \"select\", \"where\", \"key\", \"a\"\"b\" FROM \"order\" JOIN \"group\" ON \"order\".\"index\" = \"group\".\"index\" WHERE \"limit\" >= 1 ORDER BY \"group\".\"order\" DESC LIMIT 5;",
        "SELECT \"row\", \"plan\" FROM \"view\" WHERE \"row\" = 1;",
        "UPDATE \"order\" SET \"values\" = 'v2', \"key\" = 'k2' WHERE \"index\" = 1;",
    ] {
        for dialect in SqlDialectKind::ALL {
            assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, valid_sql, &schemas)
                    .is_ok(),
                "expected valid SQL to pass schema validation on {dialect}: {valid_sql}"
            );
        }
        for sqlparser_dialect in [
            &sqlparser::dialect::SQLiteDialect {} as &dyn sqlparser::dialect::Dialect,
            &sqlparser::dialect::PostgreSqlDialect {},
            &sqlparser::dialect::AnsiDialect {},
            SqlDialectKind::MySql.sqlparser_dialect(),
        ] {
            sqlparser::parser::Parser::parse_sql(sqlparser_dialect, valid_sql)
                .unwrap_or_else(|e| panic!("sqlparser rejected {valid_sql}: {e}"));
        }
        conn.runtime
            .block_on(sqlite_pool.prepare(valid_sql))
            .unwrap_or_else(|e| panic!("SQLite rejected {valid_sql}: {e}"));
    }

    assert!(
        validate_completed_sql_against_schemas("PRAGMA table_info(\"order\");", &schemas).is_err()
    );
    for invalid_sql in ["SELECT select FROM \"order\";", "SELECT * FROM order;"] {
        assert!(validate_completed_sql_against_schemas(invalid_sql, &schemas).is_err());
        assert!(conn
            .runtime
            .block_on(sqlite_pool.prepare(invalid_sql))
            .is_err());
    }
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::MySql,
        "SELECT key FROM \"order\";",
        &schemas,
    )
    .is_err());
}

#[test]
fn portable_sql_keyword_tables_and_lark_terminals_are_sorted_and_three_dialect_valid() {
    assert!(!PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR.trim().is_empty());
    assert!(SQLITE_RESERVED_KEYWORDS.windows(2).all(|w| w[0] < w[1]));
    assert!(PORTABLE_SQL_RESERVED_KEYWORDS
        .windows(2)
        .all(|w| w[0] < w[1]));
    for sqlite_kw in SQLITE_RESERVED_KEYWORDS {
        assert!(is_portable_sql_reserved_keyword(sqlite_kw));
    }
    for must_quote in [
        "order", "group", "select", "where", "user", "check", "table", "index", "key", "lag",
        "true", "false", "separator",
    ] {
        assert!(is_portable_sql_reserved_keyword(must_quote));
    }

    let mut k_count = 0usize;
    for line in PORTABLE_SQL_EXPR_CORE_LARK_GRAMMAR.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("K_") {
            if let Some((name, _rhs)) = rest.split_once(':') {
                let kw = name.trim().to_ascii_lowercase();
                k_count += 1;
                assert!(is_portable_sql_reserved_keyword(&kw), "missing portable keyword for K_{name}");
            }
        }
    }
    assert!((35..=50).contains(&k_count), "got {k_count}");
    assert_eq!(crate::SqlIdent::new("match").render_sql(), "\"match\"");
    assert_eq!(crate::SqlIdent::new("separator").render_sql(), "\"separator\"");
    assert_eq!(
        crate::SqlIdent::new("materialized").render_sql(),
        "\"materialized\""
    );
}

#[test]
fn mixed_case_coexistence_mysql_exact_case_alias_shadowing_and_cte_lexical_scope() {
    let upper_items = TableSchema::new(
        "Items",
        vec![
            col_new("id", "INTEGER", true),
            col_new("upper_only_col", "TEXT", false),
        ],
    );
    let lower_items = TableSchema::new(
        "items",
        vec![
            col_new("id", "INTEGER", true),
            col_new("lower_only_col", "TEXT", false),
        ],
    );
    let all_names = vec!["Items".to_string(), "items".to_string()];
    let only_lower_probed = vec![lower_items.clone()];
    let both_schemas = vec![upper_items, lower_items];

    for dialect in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
        let cart = EpistemicSqlGrammarCartridge {
            dialect,
            has_unsurfaced_tables: false,
            surfaced_table_names: &all_names,
            catalog: CatalogDiscovery::Discovered {
                probed: &only_lower_probed,
            },
            phase: EpistemicPhaseState {
                discovery: DiscoveryPhase::Probing,
                ..Default::default()
            },
            mutability: SessionMutability::ReadWrite,
            executed_epoch_reads: &[],
            pending_write_targets: &[],
            rejected_epoch_writes: &[],
        };
        assert!(cart.probe_available());
        assert!(cart.legal_modes().contains(&Mode::Probe));
        let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
            compile_epistemic_span_grammar(&cart, Mode::Probe).unwrap()
        else {
            panic!("expected Probe LarkGrammar on {dialect}");
        };
        verify_lark_suite(
            format!("{dialect} closed mixed-case unprobed probe"),
            probe_lark,
            vec![
                "DESCRIBE \"Items\";\n</sql>".into(),
            ],
            vec![
                "SHOW TABLES;\n</sql>".into(),
                "DESCRIBE items;\n</sql>".into(),
                "DESCRIBE \"items\";\n</sql>".into(),
                "DESCRIBE order;\n</sql>".into(),
                "DESCRIBE `items`;\n</sql>".into(),
            ],
        );

        validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT lower_only_col FROM items;",
            &both_schemas,
        )
        .unwrap();
        validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT upper_only_col FROM \"Items\";",
            &both_schemas,
        )
        .unwrap();
        assert!(validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT upper_only_col FROM items;",
            &both_schemas,
        )
        .is_err());
        assert!(validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT lower_only_col FROM \"Items\";",
            &both_schemas,
        )
        .is_err());
    }

    let users_schema = [TableSchema::new(
        "users",
        vec![
            col_new("id", "INTEGER", true),
            col_new("name", "TEXT", false),
        ],
    )];
    let GrammarCartridgeSpec::LarkGrammar(mysql_read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(
            &users_schema,
            Mode::Read,
            SqlDialectKind::MySql,
        )
    else {
        panic!("expected MySQL Read LarkGrammar");
    };
    let GrammarCartridgeSpec::LarkGrammar(pg_read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(
            &users_schema,
            Mode::Read,
            SqlDialectKind::Postgres,
        )
    else {
        panic!("expected Postgres Read LarkGrammar");
    };

    verify_lark_suite(
        "mysql_mixed_case_read",
        mysql_read_lark,
        vec![
            "SELECT u.id FROM users AS u;".into(),
            "WITH cte_u AS (SELECT id FROM users) SELECT cte_u.id FROM cte_u;".into(),
            "SELECT id, CAST(id AS SIGNED), CAST(id AS UNSIGNED), CAST(id AS CHAR) FROM users;".into(),
            "SELECT COUNT(*), COUNT(DISTINCT id), SUM(id) FROM users;".into(),
            "SELECT COALESCE(name, 'x'), SUBSTR(name, 1, 3), REPLACE(name, 'a', 'b'), ROUND(id, 1) FROM users;".into(),
            "SELECT users.id FROM users;".into(),
            "SELECT id FROM USERS;".into(),
        ],
        vec![
            "SELECT name, COUNT(*) FROM users;".into(),
            "SELECT bogus_col FROM users;".into(),
            "SELECT id FROM `users`;".into(),
            "SELECT CAST(id AS TEXT) FROM users;".into(),
            "SELECT CAST(id AS SIGNED INTEGER) FROM users;".into(),
            "SELECT CAST(id AS UNSIGNED INTEGER) FROM users;".into(),
            "SELECT ABS() FROM users;".into(),
            "SELECT SUM(*) FROM users;".into(),
            "SELECT COALESCE(id) FROM users;".into(),
            "SELECT TRIM(name, ' ') FROM users;".into(),
            "SELECT ROUND(id, 1, 2) FROM users;".into(),
        ],
    );

    verify_lark_suite(
        "pg_mixed_case_read",
        pg_read_lark,
        vec![
            "WITH cte_u AS (SELECT id FROM users) SELECT * FROM cte_u;".into(),
            "SELECT u.id FROM users AS u;".into(),
            "SELECT id, CAST(id AS TEXT), CAST(id AS INTEGER) FROM USERS;".into(),
        ],
        vec![
            "SELECT CAST(id AS SIGNED) FROM users;".into(),
        ],
    );

    for dialect in SqlDialectKind::ALL {
        for sql in [
            "WITH users AS (SELECT id FROM users) SELECT id FROM users;",
            "WITH users AS (SELECT id FROM main.users) SELECT id FROM users;",
        ] {
            let error = validate_completed_sql_against_schemas_for_dialect(dialect, sql, &users_schema)
                .unwrap_err();
            assert!(error.contains("shadows physical table"), "{dialect}: {sql}: {error}");
        }
        validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "WITH cte_users AS (SELECT id FROM users) SELECT id FROM cte_users;",
            &users_schema,
        )
        .unwrap();

        for bad_sql in [
            "SELECT users.id FROM users AS u;",
            "SELECT users.* FROM users AS u;",
            "WITH invalid_projection AS (SELECT bogus_col FROM users) SELECT * FROM invalid_projection;",
            "SELECT id AS uid FROM users WHERE uid = 1;",
            "SELECT name, COUNT(*) AS cnt FROM users GROUP BY name HAVING cnt > 1;",
            "SELECT id;",
            "SELECT *;",
            "INSERT INTO users (id, name) VALUES (id, 'Ada');",
            "REPLACE INTO users (id, name) VALUES (1, 'Ada');",
        ] {
            assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, bad_sql, &users_schema)
                    .is_err(),
                "expected `{bad_sql}` to fail validation on {dialect}"
            );
        }
        let fwd_cte = "WITH a AS (SELECT * FROM b), b AS (SELECT id FROM users) SELECT * FROM a;";
        match dialect {
            SqlDialectKind::Sqlite => assert!(validate_completed_sql_against_schemas_for_dialect(
                dialect,
                fwd_cte,
                &users_schema
            )
            .is_ok()),
            SqlDialectKind::Postgres | SqlDialectKind::MySql => assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, fwd_cte, &users_schema)
                    .is_err()
            ),
        }
    }
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Postgres,
        "INSERT INTO users (id, name) VALUES (1, 'Ada') ON CONFLICT (id) DO UPDATE SET name = 'Ada';",
        &users_schema,
    )
    .is_err());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::MySql,
        "INSERT INTO users (id, name) VALUES (1, 'Ada') ON DUPLICATE KEY UPDATE name = 'Ada';",
        &users_schema,
    )
    .is_err());

    // Regression (`kw_02` / `kw_03`): reserved-keyword & spaced columns (`"group"`, `"order"`,
    // `"check"`, `"limit"`, `"Unit Cost (USD)"`) accept quoted aliases (`AS "row_count"`,
    // `AS "row count"`) while immediately rejecting unquoted keyword columns (`SELECT group`,
    // `SUM(limit)`, `WHERE check`, `GROUP BY group`), keyword-as-alias leaks (`WHERE;`, `AS FROM`),
    // and `INSERT INTO ... SELECT` masquerades:
    let dispatch_schemas = [TableSchema::new(
        "dispatch_queue_entries",
        vec![
            col_new("entry_id", "INTEGER", true),
            col_new("order", "INTEGER", false),
            col_new("group", "TEXT", false),
            col_new("user", "TEXT", false),
            col_new("check", "TEXT", false),
            col_new("limit", "INTEGER", false),
            col_new("Unit Cost (USD)", "INTEGER", false),
        ],
    )];
    let GrammarCartridgeSpec::LarkGrammar(dispatch_read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&dispatch_schemas, Mode::Read, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected Read LarkGrammar for dispatch_queue_entries");
    };
    verify_lark_suite(
        "dispatch_kw02_read",
        dispatch_read_lark,
        vec![
            "SELECT \"group\", COUNT(*) AS row_count, SUM(\"limit\") AS sum_limit FROM dispatch_queue_entries WHERE \"check\" = 'PASSED' GROUP BY \"group\" ORDER BY \"group\" ASC;".into(),
            "SELECT \"group\", COUNT(*) AS \"row_count\", SUM(\"limit\") AS \"sum_limit\" FROM dispatch_queue_entries WHERE \"check\" = 'PASSED' GROUP BY \"group\" ORDER BY \"group\" ASC;".into(),
            "SELECT \"group\", COUNT(*) AS \"row count\", SUM(\"limit\") AS \"sum of limit\" FROM dispatch_queue_entries WHERE \"check\" = 'PASSED' GROUP BY \"group\" ORDER BY \"group\" ASC;".into(),
            "SELECT \"group\", COUNT(*) AS count, SUM(\"limit\") AS sum FROM dispatch_queue_entries WHERE \"check\" = 'PASSED' GROUP BY \"group\" ORDER BY \"group\" ASC;".into(),
            "SELECT dispatch_queue_entries.\"group\", COUNT(*) AS row_count, SUM(dispatch_queue_entries.\"limit\") AS sum_limit FROM dispatch_queue_entries WHERE dispatch_queue_entries.\"check\" = 'PASSED' GROUP BY dispatch_queue_entries.\"group\" ORDER BY dispatch_queue_entries.\"group\" ASC;".into(),
            "SELECT d.\"group\", COUNT(*) AS row_count, SUM(d.\"limit\") AS sum_limit FROM dispatch_queue_entries AS d WHERE d.\"check\" = 'PASSED' GROUP BY d.\"group\" ORDER BY d.\"group\" ASC;".into(),
            "SELECT entry_id, \"user\", (\"limit\" * \"Unit Cost (USD)\") AS ceiling_usd FROM dispatch_queue_entries WHERE \"order\" <= 20 ORDER BY \"order\" ASC;".into(),
        ],
        vec![
            "SELECT group FROM dispatch_queue_entries;".into(),
            "SELECT \"group\", COUNT(*) AS row_count, SUM(limit) FROM dispatch_queue_entries;".into(),
            "SELECT \"group\" FROM dispatch_queue_entries WHERE check = 'PASSED';".into(),
            "SELECT \"group\" FROM dispatch_queue_entries GROUP BY group;".into(),
            "SELECT \"group\" FROM dispatch_queue_entries WHERE;".into(),
            "SELECT \"group\", COUNT(*) AS FROM dispatch_queue_entries;".into(),
            "SELECT \"group\", COUNT(*) AS select FROM dispatch_queue_entries;".into(),
            "SELECT \"group\", COUNT(*) AS order FROM dispatch_queue_entries;".into(),
        ],
    );
}

#[test]
fn shared_pk_join_using_and_consistent_case_keywords_prevent_bpe_alias_hijacks() {
    let org_schemas = vec![
        TableSchema::new(
            "organizations",
            vec![
                col_new("org_entity_key", "INTEGER", true),
                col_new("licensed_seat_cap", "INTEGER", false),
                col_new("auditor_remark", "TEXT", false),
            ],
        ),
        TableSchema::new(
            "org_memberships",
            vec![
                col_new("child_entry_key", "INTEGER", true),
                col_new("org_entity_key", "INTEGER", false),
                col_new("counted_quantity", "INTEGER", false),
                col_new("auditor_remark", "TEXT", false),
            ],
        )
        .with_foreign_keys(vec![crate::schema::ForeignKeyEdge {
            child_table: "org_memberships".into(),
            constraint_id: None,
            column_order: 0,
            child_fk_column: "org_entity_key".into(),
            parent_table: "organizations".into(),
            parent_pk_column: "org_entity_key".into(),
            on_delete: crate::schema::ForeignKeyDeleteRule::Restrict,
        }]),
    ];
    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(&org_schemas, Mode::Read, crate::SqlDialectKind::Sqlite)
    else {
        panic!("expected Read LarkGrammar for organizations + org_memberships");
    };
    verify_lark_suite(
        "shared_pk_join_using_and_case_lock",
        read_lark,
        vec![
            "SELECT org_entity_key, licensed_seat_cap, counted_quantity FROM organizations JOIN org_memberships USING (org_entity_key) WHERE counted_quantity > licensed_seat_cap ORDER BY org_entity_key ASC LIMIT 10;".into(),
            "SELECT org_entity_key, licensed_seat_cap, COALESCE(SUM(counted_quantity), 0) AS total_qty FROM organizations LEFT JOIN org_memberships USING (org_entity_key) GROUP BY org_entity_key, licensed_seat_cap ORDER BY org_entity_key ASC;".into(),
            "select org_entity_key, licensed_seat_cap from organizations order by licensed_seat_cap asc limit 5;".into(),
            "SELECT org_entity_key FROM organizations INTERSECT SELECT org_entity_key FROM org_memberships;".into(),
            "select org_entity_key from organizations intersect select org_entity_key from org_memberships;".into(),
        ],
        vec![
            // Unqualified shared column `org_entity_key` with `JOIN ... ON` would crash SQL with `ambiguous column name`:
            "SELECT org_entity_key, licensed_seat_cap, counted_quantity FROM organizations JOIN org_memberships ON organizations.org_entity_key = org_memberships.org_entity_key;".into(),
            // Non-USING homonym `auditor_remark` remains ambiguous unless table-qualified even under `USING (org_entity_key)`:
            "SELECT org_entity_key, auditor_remark FROM organizations JOIN org_memberships USING (org_entity_key);".into(),
            // SpongeBob table-alias BPE collisions (`" o"` -> `oRDER`, `" INTE"` -> `INTErsect`, `" c"` -> `cuRrEnt_Date` / `cAse`):
            "SELECT org_entity_key, licensed_seat_cap, COUNT(*) AS count FROM organizations oRDER BY licensed_seat_cap LIMIT 100;".into(),
            "SELECT org_entity_key FROM organizations INTErsect SELECT org_entity_key FROM org_memberships;".into(),
            "SELECT org_entity_key FROM organizations wHERE licensed_seat_cap > 0;".into(),
            "SELECT organizations.org_entity_key, COUNT(cuRrEnt_Date) FROM organizations LEFT JOIN org_memberships ON organizations.org_entity_key = org_memberships.org_entity_key GROUP BY organizations.org_entity_key;".into(),
            "SELECT cAse WHEN licensed_seat_cap > 0 THEN 1 ELSE 0 END FROM organizations;".into(),
        ],
    );
}
