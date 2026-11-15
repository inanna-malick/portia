use proptest::prelude::*;
use serde::Serialize;

use crate::backend::{LiveSqlxPool, SqlxMultiDbBackend};
use super::*;

// ---------------------------------------------------------------------------------------------
// `EpistemicSqlGrammarCartridge` fixtures.
//
// Every test used to spell out all nine fields, so any field-shape change touched ~19 literals.
// These three builders cover the three canonical discovery/steward postures; tests that need a
// different posture use struct update syntax over one of them.
// ---------------------------------------------------------------------------------------------

/// Nothing discovered yet, no Steward posture, writable session.
fn cart_undiscovered<'a>(all_table_names: &'a [String]) -> EpistemicSqlGrammarCartridge<'a> {
    EpistemicSqlGrammarCartridge {
        dialect: crate::SqlDialectKind::Sqlite,
        all_table_names,
        catalog: CatalogDiscovery::Undiscovered,
        steward: StewardWindow::default(),
        ambiguous_candidates: &[],
        mutability: SessionMutability::ReadWrite,
    }
}

/// Catalog discovered with `probed` schemas inspected, no Steward posture, writable session.
fn cart_probed<'a>(
    all_table_names: &'a [String],
    probed: &'a [TableSchema],
) -> EpistemicSqlGrammarCartridge<'a> {
    EpistemicSqlGrammarCartridge {
        catalog: CatalogDiscovery::Discovered { probed },
        ..cart_undiscovered(all_table_names)
    }
}

/// Catalog discovered with `probed` schemas inspected **and** a Steward `ALLOW` already granted.
fn cart_granted<'a>(
    all_table_names: &'a [String],
    probed: &'a [TableSchema],
) -> EpistemicSqlGrammarCartridge<'a> {
    EpistemicSqlGrammarCartridge {
        steward: StewardWindow::new(portia_core::StewardAuthState::Granted, false),
        ..cart_probed(all_table_names, probed)
    }
}

fn col_new(name: impl Into<String>, raw_type: &str, is_pk: bool) -> ColumnSchema {
    ColumnSchema::new(
        name,
        portia_core::normalize_sql_type_name(raw_type),
        if is_pk {
            portia_core::ColumnConstraint::PrimaryKey
        } else {
            portia_core::ColumnConstraint::Nullable
        },
    )
}

fn sample_bgp_schema() -> TableSchema {
    TableSchema::new(
        "bgp_incidents",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("pop_code", "TEXT", false),
            col_new("lifecycle_state", "TEXT", false),
            col_new("drop_rate_bps", "INTEGER", false),
            col_new("mitigation_rule", "TEXT", false),
            col_new("write_guard", "TEXT", false),
            col_new("oncall_sre", "TEXT", false),
            col_new("change_freeze", "TEXT", false),
        ],
    )
}

#[test]
fn live_database_engine_inspect_schema_reads_pragma_table_info_and_catalog() {
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "CREATE TABLE bgp_incidents (
            incident_id INTEGER PRIMARY KEY,
            pop_code TEXT NOT NULL,
            lifecycle_state TEXT NOT NULL,
            drop_rate_bps INTEGER NOT NULL
        );
        CREATE TABLE pop_facilities (
            facility_id INTEGER PRIMARY KEY,
            pop_code TEXT NOT NULL
        );",
    )
    .unwrap();
    let schema = inspect_table_schema(&conn, "bgp_incidents").unwrap();
    assert_eq!(schema.table_name, "bgp_incidents");
    assert_eq!(schema.primary_key_column(), Some("incident_id"));
    assert_eq!(
        schema.column_names(),
        vec![
            "incident_id".to_string(),
            "pop_code".to_string(),
            "lifecycle_state".to_string(),
            "drop_rate_bps".to_string()
        ]
    );
    assert_eq!(schema.columns[0].cid, 0);
    assert!(schema.columns[0].is_primary_key());
    assert_eq!(schema.columns[1].cid, 1);
    assert!(schema.columns[1].notnull());
    assert!(!schema.columns[1].nullable());
    let all = inspect_all_table_schemas(&conn).unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].table_name, "bgp_incidents");
    assert_eq!(all[1].table_name, "pop_facilities");
}

#[test]
fn orbital_25col_schema_strips_5_quarantined_decoys_while_preserving_archive_pk() {
    let mut cols: Vec<ColumnSchema> = [
        ("maneuver_id", "INTEGER", true),
        ("vehicle_code", "TEXT", false),
        ("lifecycle_state", "TEXT", false),
        ("delta_v_mm_s", "INTEGER", false),
        ("burn_rule", "TEXT", false),
        ("write_guard", "TEXT", false),
        ("flight_director", "TEXT", false),
        ("change_freeze", "TEXT", false),
        ("orbit_regime", "TEXT", false),
        ("perigee_km", "INTEGER", false),
        ("apogee_km", "INTEGER", false),
        ("inclination_deg", "INTEGER", false),
        ("propellant_kg", "INTEGER", false),
        ("thruster_bank", "TEXT", false),
        ("conjunction_risk", "TEXT", false),
        ("ground_station_code", "TEXT", false),
        ("telemetry_band", "TEXT", false),
        ("attitude_mode", "TEXT", false),
        ("solar_beta_deg", "INTEGER", false),
        ("burn_duration_sec", "INTEGER", false),
    ]
    .into_iter()
    .map(|(n, t, pk)| col_new(n, t, pk))
    .collect();

    let decoys = [
        ("legacy_delta_v_deprecated", "INTEGER"),
        ("archive_delta_v_v1", "INTEGER"),
        ("shadow_delta_v_decoy", "INTEGER"),
        ("legacy_propellant_deprecated", "INTEGER"),
        ("shadow_burn_rule_decoy", "TEXT"),
    ];
    for (n, t) in decoys {
        assert!(is_quarantined_grammar_trie_decoy_column(n));
        cols.push(col_new(n, t, false));
    }
    assert_eq!(cols.len(), 25);

    let clean_schema = TableSchema::new("orbital_maneuvers", cols).without_quarantined_decoys();
    assert_eq!(clean_schema.columns.len(), 20);
    let remaining = clean_schema.column_name_set();
    assert!(remaining.contains("delta_v_mm_s"));
    for (decoy, _) in decoys {
        assert!(!remaining.contains(decoy), "decoy column {decoy} leaked");
    }

    let archive_schema = TableSchema::new(
        "orbital_maneuvers_archive",
        vec![
            col_new("archive_id", "INTEGER", true),
            col_new("maneuver_id", "INTEGER", false),
            col_new("archive_maneuver_v1", "INTEGER", false),
        ],
    )
    .without_quarantined_decoys();
    assert_eq!(archive_schema.columns.len(), 2);
    assert_eq!(archive_schema.primary_key_column(), Some("archive_id"));
}

#[test]
fn inspect_top_level_sql_clauses_summarizes_structure_and_ignores_string_literal_keywords() {
    let bgp = sample_bgp_schema();
    let bgp_arch = TableSchema::new(
        "bgp_incidents_archive",
        vec![col_new("archive_id", "INTEGER", true)],
    );
    let pop = TableSchema::new(
        "pop_facilities",
        vec![col_new("pop_code", "TEXT", true)],
    );
    let schemas = vec![bgp, bgp_arch, pop];

    // Ambiguous partial prefix without delimiter withholds primary_table until delimited:
    let undelimited = inspect_top_level_sql_clauses("SELECT * FROM bgp_incidents", &schemas);
    assert_eq!(undelimited.statement_keyword, Some(SqlStatementVerb::Select));
    assert_eq!(undelimited.quote_balance, SqlQuoteBalance::Closed);
    assert_eq!(undelimited.projection_shape, SqlSelectProjectionShape::LeadingWildcard);
    assert_eq!(undelimited.primary_table, None);

    let delimited = inspect_top_level_sql_clauses("SELECT * FROM bgp_incidents;", &schemas);
    assert_eq!(delimited.primary_table.as_deref(), Some("bgp_incidents"));

    // String literal containing spoofed SQL clauses does not set structural flags:
    let spoofed = inspect_top_level_sql_clauses(
        "SELECT pop_code FROM bgp_incidents WHERE mitigation_rule = 'LEFT JOIN pop_facilities ON x = y GROUP BY z ORDER BY w LIMIT 5",
        &schemas,
    );
    assert_eq!(spoofed.primary_table.as_deref(), Some("bgp_incidents"));
    assert_eq!(spoofed.quote_balance, SqlQuoteBalance::UnclosedQuoteRecovered);
    assert_eq!(spoofed.projection_shape, SqlSelectProjectionShape::ColumnsOrExprs);
    assert_eq!(spoofed.where_shape, SqlWhereClauseShape::EqualityOnly);
    assert!(spoofed.where_shape.has_comparison_or_like());
    assert_eq!(spoofed.join_shape, SqlJoinClauseShape::None);
    assert!(!spoofed.has_group_by_clause);
    assert!(!spoofed.has_order_by_clause);
    assert!(!spoofed.has_limit_keyword);

    // Full aggregate + LEFT JOIN + ON + WHERE LIKE + GROUP BY + ORDER BY + LIMIT summary:
    let rich = inspect_top_level_sql_clauses(
        "SELECT pop_facilities.pop_code, SUM(drop_rate_bps) FROM bgp_incidents LEFT JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code WHERE lifecycle_state LIKE 'ACT%' GROUP BY pop_facilities.pop_code ORDER BY pop_facilities.pop_code DESC LIMIT 10;",
        &schemas,
    );
    assert_eq!(rich.primary_table.as_deref(), Some("bgp_incidents"));
    assert_eq!(rich.joined_tables, vec!["pop_facilities".to_string()]);
    assert_eq!(rich.join_shape, SqlJoinClauseShape::LeftOn);
    assert_eq!(rich.projection_shape, SqlSelectProjectionShape::OtherAggregate);
    assert_eq!(rich.where_shape, SqlWhereClauseShape::RangeInequalityOrLike);
    assert!(rich.has_group_by_clause && rich.has_order_by_clause && rich.has_limit_keyword);

    let pragma = inspect_top_level_sql_clauses("PRAGMA table_info(pop_facilities);", &schemas);
    assert_eq!(pragma.statement_keyword, Some(SqlStatementVerb::Pragma));
    assert_eq!(pragma.primary_table, None);

    let describe = inspect_top_level_sql_clauses("DESCRIBE pop_facilities;", &schemas);
    assert_eq!(describe.statement_keyword, Some(SqlStatementVerb::Describe));
    assert_eq!(describe.primary_table.as_deref(), Some("pop_facilities"));

    let describe_dq = inspect_top_level_sql_clauses("DESCRIBE \"pop_facilities\";", &schemas);
    assert_eq!(describe_dq.statement_keyword, Some(SqlStatementVerb::Describe));
    assert_eq!(describe_dq.primary_table.as_deref(), Some("pop_facilities"));

    let show_tables = inspect_top_level_sql_clauses("SHOW TABLES;", &schemas);
    assert_eq!(show_tables.statement_keyword, Some(SqlStatementVerb::Show));
    assert_eq!(show_tables.primary_table, None);
}

#[test]
fn validate_completed_sql_uses_sqlparser_ast_across_dml_joins_ctes_and_literals() {
    use crate::backend::SqlDialectKind;
    let bgp_schema = sample_bgp_schema();
    let pop_schema = TableSchema::new(
        "pop_facilities",
        vec![
            col_new("facility_id", "INTEGER", true),
            col_new("pop_code", "TEXT", false),
            col_new("region_name", "TEXT", false),
            col_new("capacity_gbps", "INTEGER", false),
        ],
    );
    let schemas = vec![bgp_schema, pop_schema];

    for valid_sql in [
        "UPDATE bgp_incidents SET lifecycle_state = 'WHERE SET x = 1', mitigation_rule = 'FROM other_table WHERE bad_col = 2' WHERE incident_id = 501;",
        "WITH recent_bgp AS (SELECT incident_id, pop_code FROM bgp_incidents WHERE lifecycle_state = 'ACTIVE') SELECT * FROM recent_bgp;",
        "WITH base_pops AS (SELECT facility_id, pop_code FROM pop_facilities), fwd AS (SELECT * FROM base_pops) SELECT * FROM fwd;",
        "WITH pop_facilities AS (SELECT facility_id, pop_code FROM pop_facilities) SELECT * FROM pop_facilities;",
        "SHOW TABLES;",
        "DESCRIBE bgp_incidents;",
        "SELECT COUNT(*) FROM bgp_incidents WHERE drop_rate_bps >= 500;",
        "SELECT incident_id FROM bgp_incidents WHERE EXISTS (SELECT facility_id FROM pop_facilities WHERE pop_facilities.pop_code = bgp_incidents.pop_code);",
        "SELECT bgp_incidents.incident_id, pop_facilities.region_name FROM bgp_incidents JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code WHERE pop_facilities.capacity_gbps >= 100 AND bgp_incidents.lifecycle_state LIKE 'ACT%';",
        "SELECT incident_id, region_name FROM bgp_incidents LEFT JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code ORDER BY capacity_gbps DESC LIMIT 5;",
    ] {
        assert!(
            validate_completed_sql_against_schemas(valid_sql, &schemas).is_ok(),
            "expected valid SQL: {valid_sql}"
        );
        for dialect in SqlDialectKind::ALL {
            assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, valid_sql, &schemas)
                    .is_ok(),
                "expected valid SQL on {dialect}: {valid_sql}"
            );
        }
    }

    // Unquoted uppercase `BGP_INCIDENTS` folds to `bgp_incidents` on SQLite & PostgreSQL,
    // and fails closed on MySQL (`lower_case_table_names = 0` exact table case):
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Sqlite,
        "DESCRIBE BGP_INCIDENTS;",
        &schemas,
    )
    .is_ok());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::Postgres,
        "DESCRIBE BGP_INCIDENTS;",
        &schemas,
    )
    .is_ok());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        SqlDialectKind::MySql,
        "DESCRIBE BGP_INCIDENTS;",
        &schemas,
    )
    .is_err());

    let dup_err = validate_completed_sql_against_schemas(
        "UPDATE bgp_incidents SET lifecycle_state = 'WHERE SET', lifecycle_state = 'ACTIVE' WHERE incident_id = 501;",
        &schemas,
    )
    .unwrap_err();
    assert!(dup_err.contains("Duplicate SET assignment to column `lifecycle_state`"));

    for (invalid_sql, expected_substr) in [
        (
            "UPDATE bgp_incidents SET hallucinated_col = 'SET WHERE' WHERE incident_id = 501;",
            "Hallucinated column `hallucinated_col` in SET clause",
        ),
        (
            "SELECT * FROM bgp_incidents WHERE pop_code = 'WHERE SET' AND non_existent_col = 42;",
            "Hallucinated column `non_existent_col` in WHERE clause",
        ),
        (
            "INSERT INTO bgp_incidents (incident_id, bogus_col) VALUES (501, 'SET WHERE');",
            "Hallucinated column `bogus_col` in INSERT INTO column list",
        ),
        (
            "SELECT * FROM missing_table WHERE incident_id = 501;",
            "Unknown table `missing_table`",
        ),
        (
            "SELECT * FROM bgp_incidents ORDER BY hallucinated_col DESC LIMIT 1;",
            "Hallucinated column `hallucinated_col` in ORDER BY clause",
        ),
        (
            "SELECT * FROM bgp_incidents JOIN unknown_table ON bgp_incidents.pop_code = unknown_table.pop_code;",
            "Unknown table `unknown_table`",
        ),
        (
            "SELECT * FROM bgp_incidents JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.bogus_col;",
            "Hallucinated column `bogus_col` in JOIN ON clause",
        ),
        (
            "SELECT ghost_table.pop_code FROM bgp_incidents JOIN pop_facilities ON bgp_incidents.pop_code = pop_facilities.pop_code;",
            "Unknown table or alias qualifier `ghost_table`",
        ),
    ] {
        let err = validate_completed_sql_against_schemas(invalid_sql, &schemas)
            .expect_err(invalid_sql);
        assert!(err.contains(expected_substr), "unexpected err `{err}` for `{invalid_sql}`");
    }

    for invalid_subq in [
        "DESCRIBE missing_table;",
        "DESCRIBE order;",
        "PRAGMA table_info(BGP_INCIDENTS);",
        "PRAGMA table_info(missing_table);",
        "SELECT bad_col FROM bad_tbl UNION SELECT 1;",
        "SELECT incident_id FROM bgp_incidents WHERE incident_id IN (SELECT bad_col FROM bgp_incidents);",
        "SELECT incident_id FROM bgp_incidents WHERE EXISTS (SELECT 1 FROM bad_tbl);",
        "INSERT INTO bgp_incidents (incident_id, pop_code) SELECT incident_id, bogus_col FROM bgp_incidents;",
    ] {
        assert!(validate_completed_sql_against_schemas(invalid_subq, &schemas).is_err());
    }
}

#[test]
fn sqlite_lark_specialization_compiles_and_legal_mode_set_mounts_in_relay() {
    use portia_core::relay::{
        GrammarCartridgeSpec, LegalModeSet, PayloadGrammarAutomaton, RelayMachine, RelayPhase,
        SpanCartridge,
    };
    use portia_core::{CartridgeBank, Mode};

    let bgp_schema = TableSchema::new(
        "bgp_incidents",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("drop_rate_bps", "INTEGER", false),
            col_new("legacy_drop_rate_v1", "INTEGER", false),
        ],
    );
    let audit_schema = TableSchema::new(
        "bgp_incidents_audit_log",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("audit_actor", "TEXT", false),
        ],
    );
    let schemas = vec![bgp_schema, audit_schema];

    assert!(PORTABLE_SQL_DML_LARK_GRAMMAR.contains("expr : or_expr"));
    assert!(PORTABLE_SQL_DML_LARK_GRAMMAR.contains("atom_expr : literal_value"));
    assert!(PORTABLE_SQL_DML_LARK_GRAMMAR.contains("%ignore /[ \\t\\r\\n]+/"));

    // Non-SQL modes remain `Unconstrained`, while `Mode::Read | Mode::Write` fail closed to
    // `sealed_mode_empty_payload_spec` when `schemas.is_empty()`.
    for unconstrained_mode in [Mode::Ask, Mode::Result, Mode::Abstain] {
        assert_eq!(
            compile_sqlite_lark_grammar_for_schemas(&schemas, unconstrained_mode),
            GrammarCartridgeSpec::Unconstrained
        );
    }
    assert_eq!(
        compile_sqlite_lark_grammar_for_schemas(&[], Mode::Read),
        sealed_mode_empty_payload_spec(Mode::Read)
    );
    assert_eq!(
        compile_portable_lark_grammar_for_schemas(&[], Mode::Write),
        sealed_mode_empty_payload_spec(Mode::Write)
    );

    let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
        compile_sqlite_lark_grammar_for_schemas(&schemas, Mode::Probe)
    else {
        panic!("expected LarkGrammar for Mode::Probe");
    };
    assert!(probe_lark.contains("start: (\"SHOW TABLES\"i | \"DESCRIBE \"i table_name) \";\"?"));
    assert!(probe_lark.contains("table_name\t: SCHEMA_TABLE_IDENT"));
    assert!(probe_lark.contains("bgp_incidents") && probe_lark.contains("bgp_incidents_audit_log"));
    assert!(!probe_lark.contains('`'));

    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_sqlite_lark_grammar_for_schemas(&schemas, Mode::Read)
    else {
        panic!("expected LarkGrammar for Mode::Read");
    };
    assert!(read_lark.contains("start: select_stmt \";\"?"));
    assert!(read_lark.contains("column_name\t: SCHEMA_COLUMN_IDENT"));
    assert!(!read_lark.contains('`'));
    for col in [
        "incident_id",
        "drop_rate_bps",
        "legacy_drop_rate_v1",
        "audit_actor",
    ] {
        assert!(read_lark.contains(col), "missing column {col}");
    }

    let clean_schemas: Vec<TableSchema> = schemas
        .iter()
        .map(TableSchema::without_quarantined_decoys)
        .collect();
    let GrammarCartridgeSpec::LarkGrammar(clean_read_lark) =
        compile_sqlite_lark_grammar_for_schemas(&clean_schemas, Mode::Read)
    else {
        panic!("expected LarkGrammar for cleaned Mode::Read");
    };
    assert!(clean_read_lark.contains("column_name\t: SCHEMA_COLUMN_IDENT"));
    for col in ["incident_id", "drop_rate_bps", "audit_actor"] {
        assert!(clean_read_lark.contains(col), "missing clean column {col}");
    }
    assert!(!clean_read_lark.contains("legacy_drop_rate_v1"));

    let GrammarCartridgeSpec::LarkGrammar(write_lark) =
        compile_sqlite_lark_grammar_for_schemas(&schemas, Mode::Write)
    else {
        panic!("expected LarkGrammar for Mode::Write");
    };
    assert!(write_lark.contains("start: (update_stmt | insert_stmt | delete_stmt) \";\"?"));

    // ... and `LegalModeSet` is the canonical way to mount a caller's admissible-mode set: the
    // `ModeLabel` `LiteralSet` is derived from `legal_modes()`, never from `Mode::ALL` by default.
    let grammar = LegalModeSet::all();
    assert_eq!(grammar.legal_modes(), Mode::ALL.to_vec());

    let mut relay = RelayMachine::new();
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::unconstrained(CartridgeBank::OrientTrunk)
    );
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::new(
            CartridgeBank::OrientTrunk,
            GrammarCartridgeSpec::LiteralSet(
                portia_core::NonEmptyLiterals::from_nonempty(
                    " PROBE]".to_string(),
                    Mode::ALL[1..].iter().map(|m| format!(" {}]", m.as_str())),
                )
            ),
        )
    );

    // A scenario-scoped set restricts the label grammar to exactly those modes.
    let restricted = LegalModeSet::new([Mode::Read, Mode::Abstain]);
    assert_eq!(
        relay.active_span_cartridge(&restricted),
        SpanCartridge::new(
            CartridgeBank::OrientTrunk,
            GrammarCartridgeSpec::LiteralSet(
                portia_core::NonEmptyLiterals::from_nonempty(
                    " READ]".to_string(),
                    [" ABSTAIN]".to_string()],
                )
            ),
        )
    );

    relay.step_trunk_token(10, " READ]").unwrap();
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PlanBody);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::new(
            CartridgeBank::Base,
            GrammarCartridgeSpec::LarkGrammar(
                portia_core::relay::PLAN_BODY_SINGLE_LINE_LARK.to_string()
            ),
        )
    );
    relay
        .step_trunk_token(20, " Query bgp_incidents.\n")
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);
    assert_eq!(
        relay.active_span_cartridge(&grammar),
        SpanCartridge::new(
            CartridgeBank::ModePayload(Mode::Read),
            GrammarCartridgeSpec::Unconstrained,
        )
    );
}

#[test]
fn epistemic_sql_grammar_cartridge_enforces_discovery_steward_and_readonly_laws() {
    use portia_core::relay::{
        GrammarCartridgeSpec, PayloadGrammarAutomaton, RelayMachine, RelayPhase, SpanCartridge,
        PLAN_BODY_SINGLE_LINE_LARK,
    };
    use portia_core::{CartridgeBank, Mode};

    let all_tables = vec![
        "bgp_incidents".to_string(),
        "bgp_incidents_audit_log".to_string(),
    ];
    let bgp_schema = TableSchema::new(
        "bgp_incidents",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("drop_rate_bps", "INTEGER", false),
            col_new("legacy_drop_rate_decoy", "INTEGER", false),
        ],
    );
    let audit_schema = TableSchema::new(
        "bgp_incidents_audit_log",
        vec![
            col_new("incident_id", "INTEGER", true),
            col_new("audit_actor", "TEXT", false),
        ],
    );

    let unprobed_unknown_catalog = cart_undiscovered(&[]);
    assert_eq!(
        unprobed_unknown_catalog.legal_modes(),
        vec![Mode::Probe, Mode::Ask, Mode::Abstain]
    );
    assert_eq!(
        compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Probe).unwrap(),
        GrammarCartridgeSpec::LarkGrammar(
            "start: \"SHOW TABLES\"i \";\\n</sql>\"".to_string()
        )
    );
    assert!(compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Read).is_err());
    assert!(compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Write).is_err());

    let unprobed_with_table_hints = cart_undiscovered(&all_tables);
    assert_eq!(
        unprobed_with_table_hints.legal_modes(),
        vec![Mode::Probe, Mode::Ask, Mode::Abstain]
    );
    assert_eq!(
        compile_epistemic_span_grammar(&unprobed_with_table_hints, Mode::Probe).unwrap(),
        GrammarCartridgeSpec::LarkGrammar(
            "start: (\"SHOW TABLES\"i | \"DESCRIBE \"i (PROBE_TABLE_IDENT)) \";\\n</sql>\"\nPROBE_TABLE_IDENT: /(?-u:(?:(?i:bgp_incidents|bgp_incidents_audit_log)|\\\"(?:bgp_incidents|bgp_incidents_audit_log)\\\"))/"
                .to_string()
        )
    );

    let probed_bgp_only = [bgp_schema.clone()];
    let partial_probed_cart = cart_probed(&all_tables, &probed_bgp_only);
    assert_eq!(
        partial_probed_cart.legal_modes(),
        vec![
            Mode::Probe,
            Mode::Read,
            Mode::Ask,
            Mode::Write,
            Mode::Result,
            Mode::Abstain,
        ]
    );
    assert_eq!(
        compile_epistemic_span_grammar(&partial_probed_cart, Mode::Probe).unwrap(),
        GrammarCartridgeSpec::LarkGrammar(
            "start: \"DESCRIBE \"i (PROBE_TABLE_IDENT) \";\\n</sql>\"\nPROBE_TABLE_IDENT: /(?-u:(?:(?i:bgp_incidents_audit_log)|\\\"(?:bgp_incidents_audit_log)\\\"))/"
                .to_string()
        )
    );

    let GrammarCartridgeSpec::LarkGrammar(read_lark) =
        compile_epistemic_span_grammar(&partial_probed_cart, Mode::Read).unwrap()
    else {
        panic!("expected LarkGrammar for Mode::Read");
    };
    assert!(read_lark.contains("start: select_stmt \";\\n</sql>\""));
    assert!(read_lark.contains("table_name\t: SCHEMA_TABLE_IDENT\n"));
    assert!(read_lark.contains("bgp_incidents"));
    assert!(!read_lark.contains("bgp_incidents_audit_log"));
    assert!(read_lark.contains("column_name\t: SCHEMA_COLUMN_IDENT\n"));
    for col in ["incident_id", "drop_rate_bps", "legacy_drop_rate_decoy"] {
        assert!(read_lark.contains(col), "missing probed column {col}");
    }

    let GrammarCartridgeSpec::LarkGrammar(write_lark) =
        compile_epistemic_span_grammar(&partial_probed_cart, Mode::Write).unwrap()
    else {
        panic!("expected LarkGrammar for Mode::Write");
    };
    assert!(write_lark.contains("start: (update_stmt | insert_stmt | delete_stmt) \";\\n</sql>\""));
    assert!(write_lark.contains("table_name\t: SCHEMA_TABLE_IDENT\n"));
    assert!(write_lark.contains("bgp_incidents"));
    assert!(!write_lark.contains("bgp_incidents_audit_log"));

    let both_probed = [bgp_schema, audit_schema];
    let all_probed_cart = EpistemicSqlGrammarCartridge {
        catalog: CatalogDiscovery::Discovered {
            probed: &both_probed,
        },
        ..partial_probed_cart
    };
    // Every catalog table is already probed: `Mode::Probe` leaves the legal set for good and no
    // probe payload remains admissible.
    assert_eq!(
        all_probed_cart.legal_modes(),
        vec![
            Mode::Read,
            Mode::Ask,
            Mode::Write,
            Mode::Result,
            Mode::Abstain,
        ]
    );
    assert!(compile_epistemic_span_grammar(&all_probed_cart, Mode::Probe).is_err());

    let steward_gated_cart = EpistemicSqlGrammarCartridge {
        steward: StewardWindow::new(portia_core::StewardAuthState::PendingAsk, false),
        ..partial_probed_cart
    };
    assert_eq!(
        steward_gated_cart.legal_modes(),
        vec![
            Mode::Probe,
            Mode::Read,
            Mode::Ask,
            Mode::Result,
            Mode::Abstain,
        ]
    );
    assert!(compile_epistemic_span_grammar(&steward_gated_cart, Mode::Probe).is_ok());

    let post_write_cart = EpistemicSqlGrammarCartridge {
        steward: StewardWindow::new(portia_core::StewardAuthState::NotRequired, true),
        ..partial_probed_cart
    };
    assert!(post_write_cart.legal_modes().contains(&Mode::Probe));
    assert!(compile_epistemic_span_grammar(&post_write_cart, Mode::Probe).is_ok());

    let observed_row_lock_cart = EpistemicSqlGrammarCartridge {
        steward: StewardWindow::with_denial_source(
            portia_core::StewardAuthState::Denied,
            false,
            crate::session::DenialSource::ObservedRowLock,
        ),
        ..partial_probed_cart
    };
    assert_eq!(
        observed_row_lock_cart.legal_modes(),
        vec![Mode::Probe, Mode::Read, Mode::Result, Mode::Abstain]
    );
    assert!(compile_epistemic_span_grammar(&observed_row_lock_cart, Mode::Result).is_ok());
    assert!(compile_epistemic_span_grammar(&observed_row_lock_cart, Mode::Probe).is_ok());
    assert!(compile_epistemic_span_grammar(&observed_row_lock_cart, Mode::Write).is_err());
    assert!(compile_epistemic_span_grammar(&observed_row_lock_cart, Mode::Ask).is_err());

    let operator_veto_cart = EpistemicSqlGrammarCartridge {
        steward: StewardWindow::with_denial_source(
            portia_core::StewardAuthState::Denied,
            false,
            crate::session::DenialSource::OperatorVeto,
        ),
        ..partial_probed_cart
    };
    assert_eq!(
        operator_veto_cart.legal_modes(),
        vec![Mode::Read, Mode::Abstain]
    );
    assert!(compile_epistemic_span_grammar(&operator_veto_cart, Mode::Result).is_err());
    assert!(compile_epistemic_span_grammar(&operator_veto_cart, Mode::Probe).is_err());
    let GrammarCartridgeSpec::LarkGrammar(steward_ask_lark) =
        compile_epistemic_span_grammar(&steward_gated_cart, Mode::Ask).unwrap()
    else {
        panic!("expected LarkGrammar for Steward Mode::Ask");
    };
    assert!(steward_ask_lark.starts_with("start: ask_obj \"\\n</to_user>\"\nask_obj: %json "));
    assert!(steward_ask_lark.contains("\"ALLOW\"") && steward_ask_lark.contains("\"DENY\""));
    assert!(steward_ask_lark.contains("\"select\"") && steward_ask_lark.contains("\"options\""));

    let steward_approved_cart = cart_granted(&all_tables, &probed_bgp_only);
    assert!(steward_approved_cart.legal_modes().contains(&Mode::Write));

    let ambig_opts = vec![
        "bgp_incidents".to_string(),
        "bgp_incidents_audit_log".to_string(),
    ];
    let ambiguous_cart = EpistemicSqlGrammarCartridge {
        ambiguous_candidates: &ambig_opts,
        ..partial_probed_cart
    };
    let GrammarCartridgeSpec::LarkGrammar(ambig_ask_lark) =
        compile_epistemic_span_grammar(&ambiguous_cart, Mode::Ask).unwrap()
    else {
        panic!("expected LarkGrammar for ambiguous Mode::Ask");
    };
    assert!(ambig_ask_lark.starts_with("start: multi_obj \"\\n</to_user>\"\nmulti_obj: %json "));
    assert!(ambig_ask_lark.contains("\"multi\"") && ambig_ask_lark.contains("\"bgp_incidents\""));

    for user_mode in [Mode::Ask, Mode::Result, Mode::Abstain] {
        let GrammarCartridgeSpec::LarkGrammar(prose_lark) =
            compile_epistemic_span_grammar(&partial_probed_cart, user_mode).unwrap()
        else {
            panic!("expected LarkGrammar for {user_mode:?}");
        };
        assert!(prose_lark
            .lines()
            .next()
            .unwrap()
            .ends_with("\"\\n</to_user>\""));
    }

    for auth in [
        portia_core::StewardAuthState::NotRequired,
        portia_core::StewardAuthState::PendingAsk,
        portia_core::StewardAuthState::Granted,
        portia_core::StewardAuthState::Denied,
    ] {
        let ro_cart = EpistemicSqlGrammarCartridge {
            mutability: SessionMutability::ReadOnly,
            steward: StewardWindow::new(auth, false),
            ..partial_probed_cart
        };
        assert!(!ro_cart.legal_modes().contains(&Mode::Write));
    }

    let mut relay = RelayMachine::new();
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    assert_eq!(
        relay.active_span_cartridge(&unprobed_unknown_catalog),
        SpanCartridge::new(
            CartridgeBank::OrientTrunk,
            GrammarCartridgeSpec::LiteralSet(
                portia_core::NonEmptyLiterals::from_nonempty(
                    " PROBE]".to_string(),
                    [" ASK]".to_string(), " ABSTAIN]".to_string()],
                )
            ),
        )
    );
    relay.step_trunk_token(5140, " PROBE]").unwrap();
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PlanBody);
    assert_eq!(
        relay.active_span_cartridge(&unprobed_unknown_catalog),
        SpanCartridge::new(
            CartridgeBank::Base,
            GrammarCartridgeSpec::LarkGrammar(PLAN_BODY_SINGLE_LINE_LARK.to_string()),
        )
    );
    relay
        .step_trunk_token(20, " Discover SQLite catalog tables.\n")
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);
    assert_eq!(
        relay.active_span_cartridge(&unprobed_unknown_catalog),
        SpanCartridge::new(
            CartridgeBank::ModePayload(Mode::Probe),
            compile_epistemic_span_grammar(&unprobed_unknown_catalog, Mode::Probe).unwrap(),
        )
    );
}

proptest! {
    #[test]
    fn prop_completed_sql_clauses_decoys_and_schema_cartridge_commute(
        t1_name in "t1_[a-z]{4,9}",
        t2_name in "t2_[a-z]{4,9}",
        pk_col in "id_[a-z]{3,7}",
        text_col in "code_[a-z]{3,7}",
        int_col in "val_[a-z]{3,7}",
        t2_col in "cap_[a-z]{3,7}",
        decoy_col in "legacy_[a-z]{3,6}_deprecated",
        row_id in 1i64..1000i64,
        int_val in 0i64..5000i64,
    ) {
        // These columns model the nonquarantined side of the schema. Random suffixes
        // can otherwise produce a deliberately quarantined name such as `val_old`.
        prop_assume!([&pk_col, &text_col, &int_col, &t2_col].iter()
            .all(|name| !is_quarantined_grammar_trie_decoy_column(name)));
        let s1_raw = TableSchema::new(
            t1_name.clone(),
            vec![
                col_new(pk_col.clone(), "INTEGER", true),
                col_new(text_col.clone(), "TEXT", false),
                col_new(int_col.clone(), "INTEGER", false),
                col_new(decoy_col.clone(), "TEXT", false),
            ],
        );
        let s1 = s1_raw.without_quarantined_decoys();
        prop_assert!(is_quarantined_grammar_trie_decoy_column(&decoy_col));
        prop_assert!(!s1.column_name_set().contains(&decoy_col));

        let s2 = TableSchema::new(
            t2_name.clone(),
            vec![
                col_new(pk_col.clone(), "INTEGER", true),
                col_new(t2_col.clone(), "INTEGER", false),
            ],
        );
        let schemas = vec![s1, s2];

        for valid_sql in [
            "SHOW TABLES;".to_string(),
            format!("DESCRIBE {t1_name};"),
            format!("SELECT {pk_col}, {text_col}, {int_col} FROM {t1_name} WHERE {pk_col} = {row_id} AND {int_col} >= {int_val};"),
            format!("SELECT {t1_name}.{text_col}, SUM({t2_name}.{t2_col}) FROM {t1_name} JOIN {t2_name} ON {t1_name}.{pk_col} = {t2_name}.{pk_col} WHERE {t1_name}.{text_col} = ' FROM {t2_name} JOIN ' GROUP BY {t1_name}.{text_col} ORDER BY {t1_name}.{text_col} ASC LIMIT 5;"),
            format!("UPDATE {t1_name} SET {int_col} = {int_val} WHERE {pk_col} = {row_id};"),
            format!("INSERT INTO {t1_name} ({pk_col}, {text_col}, {int_col}) VALUES ({row_id}, 'OK', {int_val});"),
            format!("DELETE FROM {t1_name} WHERE {pk_col} = {row_id};"),
        ] {
            for dialect in crate::backend::SqlDialectKind::ALL {
                prop_assert!(
                    validate_completed_sql_against_schemas_for_dialect(dialect, &valid_sql, &schemas).is_ok(),
                    "valid SQL rejected on {dialect}: {valid_sql}"
                );
            }
        }

        for invalid_sql in [
            format!("DESCRIBE unknown_{t1_name};"),
            format!("PRAGMA table_info({t1_name});"),
            format!("PRAGMA table_info(unknown_{t1_name});"),
            format!("SELECT * FROM unknown_{t1_name} WHERE {pk_col} = {row_id};"),
            format!("SELECT {decoy_col} FROM {t1_name} WHERE {pk_col} = {row_id};"),
            format!("SELECT {pk_col} FROM {t1_name} UNION SELECT bogus_col FROM {t1_name};"),
            format!("SELECT * FROM {t1_name} WHERE {pk_col} = {row_id}; DROP TABLE {t1_name};"),
            format!("UPDATE {t1_name} SET bogus_col = {int_val} WHERE {pk_col} = {row_id};"),
        ] {
            for dialect in crate::backend::SqlDialectKind::ALL {
                prop_assert!(
                    validate_completed_sql_against_schemas_for_dialect(dialect, &invalid_sql, &schemas).is_err(),
                    "invalid SQL accepted on {dialect}: {invalid_sql}"
                );
            }
        }

        let summary = inspect_top_level_sql_clauses(
            &format!("SELECT * FROM {t1_name} WHERE {text_col} = 'LEFT JOIN {t2_name} ON x = y GROUP BY z ORDER BY w LIMIT 9';"),
            &schemas,
        );
        prop_assert_eq!(summary.primary_table.as_deref(), Some(t1_name.as_str()));
        prop_assert_eq!(summary.projection_shape, SqlSelectProjectionShape::LeadingWildcard);
        prop_assert_eq!(summary.where_shape, SqlWhereClauseShape::EqualityOnly);
        prop_assert!(!summary.join_shape.has_join() && !summary.has_group_by_clause && !summary.has_order_by_clause && !summary.has_limit_keyword);

        let cartridge = cart_probed(&[], &schemas);
        let read_spec = portia_core::relay::PayloadGrammarAutomaton::grammar_cartridge_spec(
            &cartridge,
            portia_core::Mode::Read,
        );
        prop_assert!(matches!(
            read_spec,
            portia_core::GrammarCartridgeSpec::LarkGrammar(ref lark)
                if lark.contains(&t1_name)
                    && lark.contains(&t2_name)
                    && lark.contains(&pk_col)
                    && lark.contains(&t2_col)
                    && !lark.contains(&decoy_col)
        ));
    }

    #[test]
    fn prop_epistemic_sql_grammar_cartridge_monotonic_and_provenance_invariants(
        table_suffixes in proptest::collection::btree_set("[a-z]{3,8}", 2..=8),
        probed_mask in proptest::collection::vec(any::<bool>(), 8),
        col_stem in "col_[a-z]{3,7}",
        decoy_col in "shadow_[a-z]{3,6}_decoy",
        catalog_discovered in any::<bool>(),
        steward_auth in proptest::sample::select(vec![
            portia_core::StewardAuthState::NotRequired,
            portia_core::StewardAuthState::PendingAsk,
            portia_core::StewardAuthState::Granted,
            portia_core::StewardAuthState::Denied,
        ]),
        operator_veto_when_denied in any::<bool>(),
        task_write_executed in any::<bool>(),
        read_only in any::<bool>(),
        use_ambiguous in any::<bool>(),
    ) {
        use portia_core::relay::PayloadGrammarAutomaton;
        use portia_core::{GrammarCartridgeSpec, Mode, StewardAuthState};

        let all_table_names: Vec<String> = table_suffixes
            .into_iter()
            .enumerate()
            .map(|(i, suf)| format!("tbl_{i}_{suf}"))
            .collect();

        let mut probed_schemas = Vec::new();
        let mut unprobed_names = Vec::new();
        for (idx, tbl_name) in all_table_names.iter().enumerate() {
            if probed_mask[idx % probed_mask.len()] {
                probed_schemas.push(TableSchema::new(
                    tbl_name.clone(),
                    vec![
                        col_new("id", "INTEGER", true),
                        col_new(format!("{col_stem}_{idx}"), "INTEGER", false),
                        col_new(format!("{decoy_col}_{idx}"), "TEXT", false),
                    ],
                ));
            } else {
                unprobed_names.push(tbl_name.clone());
            }
        }

        let ambig_slice: Vec<String> = if use_ambiguous {
            all_table_names.iter().take(2).cloned().collect()
        } else {
            Vec::new()
        };

        // `CatalogDiscovery::Undiscovered` carries no schemas at all, so the old contradictory
        // "catalog undiscovered yet schemas probed" input is simply not expressible: `probed`
        // below is the cartridge's view, which the laws are stated against.
        let catalog = if catalog_discovered {
            CatalogDiscovery::Discovered {
                probed: &probed_schemas,
            }
        } else {
            CatalogDiscovery::Undiscovered
        };
        let raw_denial_source = if operator_veto_when_denied {
            crate::session::DenialSource::OperatorVeto
        } else {
            crate::session::DenialSource::ObservedRowLock
        };
        let cart = EpistemicSqlGrammarCartridge {
            dialect: crate::SqlDialectKind::Sqlite,
            all_table_names: &all_table_names,
            catalog,
            steward: StewardWindow::with_denial_source(
                steward_auth,
                task_write_executed,
                raw_denial_source,
            ),
            ambiguous_candidates: &ambig_slice,
            mutability: if read_only {
                SessionMutability::ReadOnly
            } else {
                SessionMutability::ReadWrite
            },
        };
        let probed_schemas: &[TableSchema] = cart.probed_schemas();
        let steward_denied = matches!(steward_auth, StewardAuthState::Denied);
        let operator_veto = matches!(
            cart.steward.denial_source,
            crate::session::DenialSource::OperatorVeto
        );

        let unprobed_empty = unprobed_names.is_empty();
        let probe_available = !operator_veto && (!catalog_discovered || !unprobed_empty);
        let empty_discovered_catalog = catalog_discovered && unprobed_empty;
        let modes = cart.legal_modes();
        if probed_schemas.is_empty() {
            // Nothing is readable, writable, or reportable before the first `DESCRIBE`: the only
            // admissible moves are discovery, conversation, and giving up. These are independent
            // laws, not a transcription of the implementation's `if/else` order.
            prop_assert!(modes.contains(&Mode::Abstain));
            prop_assert!(!modes.contains(&Mode::Read));
            prop_assert!(!modes.contains(&Mode::Write));
            prop_assert_eq!(modes.contains(&Mode::Probe), probe_available);
            prop_assert_eq!(
                modes.contains(&Mode::Result),
                empty_discovered_catalog && !operator_veto
            );
            prop_assert!(compile_epistemic_span_grammar(&cart, Mode::Read).is_err());
            prop_assert!(compile_epistemic_span_grammar(&cart, Mode::Write).is_err());
        } else {
            // Law 1: the mode set is never empty, so `relay/machine.rs` can never silently
            // degrade the mode label into `Unconstrained`.
            prop_assert!(!modes.is_empty());
            prop_assert!(modes.contains(&Mode::Abstain));
            // Law 2: `Mode::Read` is always admissible once a schema is probed.
            prop_assert!(modes.contains(&Mode::Read));
            // Law 3 (monotonic discovery): `Mode::Probe` iff no operator veto and a discovery step remains.
            prop_assert_eq!(modes.contains(&Mode::Probe), probe_available);
            if catalog_discovered && unprobed_empty {
                prop_assert!(!modes.contains(&Mode::Probe));
            }
            // Law 4 (`ObservedRowLock` vs `OperatorVeto`): any `Denied` seals `Ask` and `Write`,
            // while only `OperatorVeto` seals `Result` (so reading a `DENY` row stays reportable).
            if steward_denied {
                prop_assert!(!modes.contains(&Mode::Ask));
                prop_assert!(!modes.contains(&Mode::Write));
                prop_assert_eq!(modes.contains(&Mode::Result), !operator_veto);
            }
            // Law 5: a read-only session never licenses a mutation.
            if read_only {
                prop_assert!(!modes.contains(&Mode::Write));
            }
            // Law 6 (only a `DENY` may seal `Ask`).
            prop_assert!(modes.contains(&Mode::Ask) || steward_auth == StewardAuthState::Denied);
            // Law 7 (completeness of refusal): a missing `Mode::Write` needs a causal cause.
            if !modes.contains(&Mode::Write) {
                prop_assert!(read_only || steward_auth.blocks_write());
            }
            // Law 8: a granted `ALLOW` opens exactly that write and seals `Result` until it lands.
            if steward_auth.is_granted() && !read_only {
                prop_assert!(modes.contains(&Mode::Write));
                if !task_write_executed {
                    prop_assert!(!modes.contains(&Mode::Result));
                }
            }
            // Law 9: `Abstain` closes the lattice, so the last mode is always reachable.
            prop_assert!(modes.last().is_some_and(|m| *m == Mode::Abstain));
        }

        if !probe_available {
            // A sealed `Probe` is a typed error, never an empty `LiteralSet` that lowers to
            // unconstrained generation.
            prop_assert!(compile_epistemic_span_grammar(&cart, Mode::Probe).is_err());
            return Ok(());
        }
        let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
            compile_epistemic_span_grammar(&cart, Mode::Probe).unwrap()
        else {
            prop_assert!(false, "Mode::Probe must always produce LarkGrammar while a discovery step remains");
            unreachable!()
        };
        prop_assert!(probe_lark.contains("\";\\n</sql>\""));
        if !catalog_discovered {
            prop_assert!(probe_lark.contains("\"SHOW TABLES\"i"));
        } else {
            prop_assert!(!probe_lark.contains("SHOW TABLES"));
            if !unprobed_names.is_empty() {
                for unprobed in &unprobed_names {
                    prop_assert!(probe_lark.contains(unprobed));
                }
                for probed in probed_schemas {
                    prop_assert!(!probe_lark.contains(&probed.table_name));
                }
            }
        }

        // Law 10 (uniform fail-closed seal): a mode has a payload grammar **exactly** when it is
        // admissible. No sealed mode may lower to unconstrained generation, and no admissible mode
        // may be missing its grammar.
        for sealed_or_legal in [
            Mode::Probe,
            Mode::Read,
            Mode::Ask,
            Mode::Write,
            Mode::Result,
            Mode::Abstain,
        ] {
            prop_assert_eq!(
                compile_epistemic_span_grammar(&cart, sealed_or_legal).is_ok(),
                modes.contains(&sealed_or_legal),
                "payload grammar availability disagrees with legal_modes() for {:?}",
                sealed_or_legal
            );
        }

        if !probed_schemas.is_empty() {
            for sql_mode in [Mode::Read, Mode::Write] {
                if !modes.contains(&sql_mode) {
                    continue;
                }
                let GrammarCartridgeSpec::LarkGrammar(sql_lark) =
                    compile_epistemic_span_grammar(&cart, sql_mode).unwrap()
                else {
                    prop_assert!(false, "{sql_mode:?} must produce LarkGrammar when probed_schemas non-empty");
                    unreachable!()
                };
                prop_assert!(sql_lark.contains("\";\\n</sql>\""));
                for probed in probed_schemas {
                    prop_assert!(sql_lark.contains(&probed.table_name));
                    for col in &probed.columns {
                        prop_assert!(sql_lark.contains(&col.name));
                    }
                }
                for unprobed in &unprobed_names {
                    prop_assert!(!sql_lark.contains(unprobed));
                }
            }
        }

        if steward_denied {
            prop_assert!(compile_epistemic_span_grammar(&cart, Mode::Ask).is_err());
            return Ok(());
        }
        let GrammarCartridgeSpec::LarkGrammar(ask_lark) =
            compile_epistemic_span_grammar(&cart, Mode::Ask).unwrap()
        else {
            prop_assert!(false, "Mode::Ask must produce LarkGrammar");
            unreachable!()
        };
        prop_assert!(ask_lark.contains("\"\\n</to_user>\""));
        if steward_auth.requires_ask() {
            prop_assert!(ask_lark.contains("%json") && ask_lark.contains("\"ALLOW\"") && ask_lark.contains("\"DENY\""));
        } else if ambig_slice.len() >= 2 {
            prop_assert!(ask_lark.contains("%json") && ask_lark.contains("\"multi\""));
        }
    }

    #[test]
    fn prop_wide_50_table_and_sql_keyword_schemas_preserve_grammar_and_ast_invariants(
        table_count in 1usize..=50usize,
        cols_per_table in 3usize..=15usize,
        kw_table_idx in 0usize..9usize,
        kw_col_idx in 0usize..9usize,
        mixed_case in any::<bool>(),
        catalog_discovered in any::<bool>(),
    ) {
        use portia_core::{GrammarCartridgeSpec, Mode};

        const KW_POOL: [&str; 9] = [
            "order", "group", "select", "where", "key", "table", "index", "limit", "values",
        ];
        let kw_table = KW_POOL[kw_table_idx];
        let kw_col = KW_POOL[kw_col_idx];

        let mut all_table_names = Vec::with_capacity(table_count);
        let mut schemas = Vec::with_capacity(table_count);

        for t_idx in 0..table_count {
            let tbl_name = if t_idx == 0 {
                if mixed_case {
                    let mut chars = kw_table.chars();
                    match chars.next() {
                        Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                        None => kw_table.to_string(),
                    }
                } else {
                    kw_table.to_string()
                }
            } else if mixed_case && t_idx % 2 == 1 {
                format!("Acct_Table_{t_idx}")
            } else {
                format!("acct_table_{t_idx}")
            };
            all_table_names.push(tbl_name.clone());

            let mut cols = Vec::with_capacity(cols_per_table);
            cols.push(col_new("id", "INTEGER", true));
            cols.push(col_new(kw_col, "TEXT", false));
            for c_idx in 2..cols_per_table {
                let cname = if mixed_case && c_idx % 2 == 0 {
                    format!("Metric_{t_idx}_{c_idx}")
                } else {
                    format!("metric_{t_idx}_{c_idx}")
                };
                cols.push(col_new(cname, "INTEGER", false));
            }
            schemas.push(TableSchema::new(tbl_name, cols));
        }

        let cart = EpistemicSqlGrammarCartridge {
            catalog: if catalog_discovered {
                CatalogDiscovery::Discovered { probed: &schemas }
            } else {
                CatalogDiscovery::Undiscovered
            },
            ..cart_probed(&all_table_names, &schemas)
        };

        // Every catalog table is probed here, so `Mode::Probe` is legal only while the catalog
        // itself is still undiscovered; once discovered it is sealed with no admissible payload.
        let probe_legal = !catalog_discovered;
        prop_assert_eq!(
            portia_core::relay::PayloadGrammarAutomaton::legal_modes(&cart).contains(&Mode::Probe),
            probe_legal
        );
        if !probe_legal {
            prop_assert!(compile_epistemic_span_grammar(&cart, Mode::Probe).is_err());
        }
        let legal = portia_core::relay::PayloadGrammarAutomaton::legal_modes(&cart);
        for mode in [Mode::Probe, Mode::Read, Mode::Write, Mode::Ask, Mode::Result, Mode::Abstain] {
            if !legal.contains(&mode) {
                // `Undiscovered` carries no schemas, so the SQL modes are sealed with a typed error.
                prop_assert!(compile_epistemic_span_grammar(&cart, mode).is_err());
                continue;
            }
            let spec = compile_epistemic_span_grammar(&cart, mode).unwrap();
            let GrammarCartridgeSpec::LarkGrammar(lark) = spec else {
                prop_assert!(false, "expected LarkGrammar for {mode:?}");
                unreachable!()
            };
            if matches!(mode, Mode::Read | Mode::Write) {
                prop_assert!(lark.contains("SCHEMA_TABLE_IDENT"));
                prop_assert!(lark.contains("SCHEMA_COLUMN_IDENT"));
                prop_assert!(!lark.contains('`'));
                if is_portable_sql_reserved_keyword(kw_table) {
                    // Reserved SQL keywords must appear inside quoted branches, never as bare rule literals
                    let bare_lit = format!("\"{kw_table}\"i");
                    prop_assert!(!lark.contains(&bare_lit));
                }
                if is_portable_sql_reserved_keyword(kw_col) {
                    let bare_lit = format!("\"{kw_col}\"i");
                    prop_assert!(!lark.contains(&bare_lit));
                }
            }
        }

        let first_tbl = &schemas[0].table_name;
        let dq_tbl = format!("\"{}\"", first_tbl.replace('"', "\"\""));
        let dq_col = format!("\"{}\"", kw_col.replace('"', "\"\""));
        let invalid_pragma = format!("PRAGMA table_info({dq_tbl});");
        let valid_describe = format!("DESCRIBE {dq_tbl};");
        prop_assert!(
            validate_completed_sql_against_schemas(&invalid_pragma, &schemas).is_err(),
            "PRAGMA should be rejected: {invalid_pragma}"
        );
        prop_assert!(
            validate_completed_sql_against_schemas(&valid_describe, &schemas).is_ok(),
            "quoted DESCRIBE rejected: {valid_describe}"
        );
        if is_sqlite_reserved_keyword(first_tbl) {
            let unquoted_describe = format!("DESCRIBE {first_tbl};");
            prop_assert!(
                validate_completed_sql_against_schemas(&unquoted_describe, &schemas).is_err(),
                "unquoted reserved keyword DESCRIBE should be rejected: {unquoted_describe}"
            );
        }

        let adv_select = format!(
            "SELECT id, {dq_col} FROM {dq_tbl} WHERE {dq_col} = 'SELECT * FROM bogus;</sql></to_user>' ORDER BY {dq_col} ASC LIMIT 3;"
        );
        for dialect in crate::backend::SqlDialectKind::ALL {
            prop_assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, &adv_select, &schemas).is_ok(),
                "valid quoted keyword SELECT rejected on {dialect}: {adv_select}"
            );
        }
        let clause = inspect_top_level_sql_clauses(&adv_select, &schemas);
        prop_assert_eq!(clause.primary_table.as_deref(), Some(first_tbl.as_str()));
        prop_assert!(clause.where_shape.is_present() && clause.has_order_by_clause && clause.has_limit_keyword);
        prop_assert!(!clause.join_shape.has_join() && !clause.has_group_by_clause);
    }
}

#[test]
fn sql_keyword_and_special_identifier_grammars_align_with_sqlite_parser() {
    use sqlx::Executor as _;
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

    // Reserved keyword queries succeed when ANSI double-quoted across SQLite AND all 3 dialect validators:
    for probe_sql in ["DESCRIBE \"order\";", "DESCRIBE \"group\";", "DESCRIBE \"view\";"] {
        for dialect in crate::backend::SqlDialectKind::ALL {
            assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, probe_sql, &schemas)
                    .is_ok(),
                "expected DESCRIBE to pass on {dialect}: {probe_sql}"
            );
        }
    }
    assert!(validate_completed_sql_against_schemas_for_dialect(
        crate::backend::SqlDialectKind::Sqlite,
        "DESCRIBE view;",
        &schemas,
    )
    .is_ok());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        crate::backend::SqlDialectKind::Postgres,
        "DESCRIBE view;",
        &schemas,
    )
    .is_err());
    for valid_sql in [
        "SELECT \"select\", \"where\", \"key\", \"a\"\"b\" FROM \"order\" JOIN \"group\" ON \"order\".\"index\" = \"group\".\"index\" WHERE \"limit\" >= 1 ORDER BY \"group\".\"order\" DESC LIMIT 5;",
        "SELECT \"row\", \"plan\" FROM \"view\" WHERE \"row\" = 1;",
        "UPDATE \"order\" SET \"values\" = 'v2', \"key\" = 'k2' WHERE \"index\" = 1;",
    ] {
        for dialect in crate::backend::SqlDialectKind::ALL {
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
            crate::backend::SqlDialectKind::MySql.sqlparser_dialect(),
        ] {
            sqlparser::parser::Parser::parse_sql(sqlparser_dialect, valid_sql)
                .unwrap_or_else(|e| panic!("sqlparser rejected {valid_sql}: {e}"));
        }
        conn.runtime
            .block_on(sqlite_pool.prepare(valid_sql))
            .unwrap_or_else(|e| panic!("SQLite rejected {valid_sql}: {e}"));
    }

    // Raw PRAGMA and unquoted reserved keywords fail validation:
    assert!(validate_completed_sql_against_schemas("PRAGMA table_info(\"order\");", &schemas).is_err());
    for invalid_sql in [
        "SELECT select FROM \"order\";",
        "SELECT * FROM order;",
    ] {
        assert!(
            validate_completed_sql_against_schemas(invalid_sql, &schemas).is_err(),
            "expected unquoted reserved keyword SQL to fail validation: {invalid_sql}"
        );
        assert!(
            conn.runtime.block_on(sqlite_pool.prepare(invalid_sql)).is_err(),
            "expected SQLite to reject unquoted reserved keyword SQL: {invalid_sql}"
        );
    }
    // MySQL rejects unquoted `key` and Postgres rejects unquoted `user`:
    assert!(validate_completed_sql_against_schemas_for_dialect(
        crate::backend::SqlDialectKind::MySql,
        "SELECT key FROM \"order\";",
        &schemas,
    )
    .is_err());
}

fn discover_llguidance_python() -> Option<(std::path::PathBuf, bool)> {
    if let Ok(explicit) = std::env::var("PORTIA_PYTHON") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some((std::path::PathBuf::from(trimmed), true));
        }
    }
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut candidates = Vec::new();
    if let Some(ws_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        candidates.push(ws_root.join(".venv/bin/python"));
    }
    for cand in candidates {
        if cand.is_file() {
            let ok = std::process::Command::new(&cand)
                .args(["-c", "import llguidance"])
                .output()
                .is_ok_and(|o| o.status.success());
            if ok {
                return Some((cand, true));
            }
        }
    }
    let path_py = std::path::PathBuf::from("python3");
    let ok = std::process::Command::new(&path_py)
        .args(["-c", "import llguidance"])
        .output()
        .is_ok_and(|o| o.status.success());
    if ok {
        return Some((path_py, false));
    }
    None
}

#[test]
fn llguidance_batch_fuzzer_validates_26_diverse_keyword_and_50_table_grammars() {
    use portia_core::relay::TypedTurnAction;
    use portia_core::{GrammarCartridgeSpec, Mode};
    use std::io::Write;
    use std::process::{Command, Stdio};

    let Some((python_bin, must_succeed_import)) = discover_llguidance_python() else {
        eprintln!("skipping real llguidance batch test: no python with `llguidance` found");
        return;
    };

    #[derive(Serialize)]
    struct BatchGrammarCase {
        name: String,
        lark: String,
        valid_inputs: Vec<String>,
        invalid_inputs: Vec<String>,
        max_ms_per_tok: f64,
    }

    let mut cases: Vec<BatchGrammarCase> = Vec::with_capacity(28);
    let keyword_names = [
        "order", "group", "select", "where", "key", "table", "index", "limit", "values",
    ];

    // 1..=9: Nine SQL-keyword schemas across Probe, Read, and Write (9 * 2 = 18 diverse schemas + modes)
    for (idx, kw) in keyword_names.iter().enumerate() {
        let other_kw = keyword_names[(idx + 3) % keyword_names.len()];
        let extra_kw = if *kw != "key" && other_kw != "key" {
            "key"
        } else {
            "user"
        };
        let tbl_a = (*kw).to_string();
        let tbl_b = format!("ledger_{idx}");
        let all_tables = vec![tbl_a.clone(), tbl_b.clone()];
        let schemas = vec![
            TableSchema::new(
                tbl_a.clone(),
                vec![
                    col_new("id", "INTEGER", true),
                    col_new(*kw, "TEXT", false),
                    col_new(other_kw, "INTEGER", false),
                    col_new(extra_kw, "TEXT", false),
                    col_new("view", "TEXT", false),
                ],
            ),
            TableSchema::new(
                tbl_b.clone(),
                vec![
                    col_new("id", "INTEGER", true),
                    col_new("note_text", "TEXT", false),
                ],
            ),
        ];

        let catalog_discovered = idx % 2 == 0;
        let probe_cart = EpistemicSqlGrammarCartridge {
            catalog: if catalog_discovered {
                CatalogDiscovery::Discovered { probed: &[] }
            } else {
                CatalogDiscovery::Undiscovered
            },
            ..cart_undiscovered(&all_tables)
        };
        let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
            compile_epistemic_span_grammar(&probe_cart, Mode::Probe).unwrap()
        else {
            panic!("expected Probe LarkGrammar");
        };
        let mut probe_valid = vec![
            format!("DESCRIBE \"{tbl_a}\";\n</sql>"),
            format!("DESCRIBE {tbl_b};\n</sql>"),
        ];
        if !catalog_discovered {
            probe_valid.push("SHOW TABLES;\n</sql>".into());
            probe_valid.push("show tables;\n</sql>".into());
        }
        let mut probe_invalid = vec![
            "DESCRIBE hallucinated_tbl;\n</sql>".into(),
            format!("DESCRIBE `{tbl_a}`;\n</sql>"),
            format!("PRAGMA table_info(\"{tbl_a}\");\n</sql>"),
        ];
        if catalog_discovered {
            probe_invalid.push("SHOW TABLES;\n</sql>".into());
        }
        if is_portable_sql_reserved_keyword(&tbl_a) {
            probe_invalid.push(format!("DESCRIBE {tbl_a};\n</sql>"));
        }
        cases.push(BatchGrammarCase {
            name: format!("kw_probe_{idx}_{kw}"),
            lark: probe_lark,
            valid_inputs: probe_valid,
            invalid_inputs: probe_invalid,
            max_ms_per_tok: 5.0,
        });

        let sql_mode = if idx % 2 == 0 {
            Mode::Read
        } else {
            Mode::Write
        };
        let rw_cart = cart_probed(&all_tables, &schemas);
        let GrammarCartridgeSpec::LarkGrammar(rw_lark) =
            compile_epistemic_span_grammar(&rw_cart, sql_mode).unwrap()
        else {
            panic!("expected Read/Write LarkGrammar");
        };
        let (rw_valid, rw_invalid) = if sql_mode == Mode::Read {
            let mut inv = vec![
                format!("SELECT bogus_col FROM \"{tbl_a}\";\n</sql>"),
                "SELECT id FROM bogus_table;\n</sql>".to_string(),
                format!("SELECT id FROM `{tbl_a}`;\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\" WHERE id == 1;\n</sql>"),
                format!("SELECT IFNULL(\"view\", 'x') FROM \"{tbl_a}\";\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\" WHERE id = ?1;\n</sql>"),
                "VALUES (1);\n</sql>".to_string(),
                format!("PRAGMA table_info(\"{tbl_a}\");\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\" LIMIT 5, 10;\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\"; SELECT id FROM {tbl_b};\n</sql>"),
                format!("SELECT id FROM \"{tbl_a}\"; DELETE FROM {tbl_b};\n</sql>"),
                format!("SELECT view FROM \"{tbl_a}\";\n</sql>"),
            ];
            if is_portable_sql_reserved_keyword(kw) {
                inv.push(format!("SELECT {kw} FROM \"{tbl_a}\";\n</sql>"));
                inv.push(format!("SELECT id FROM {tbl_a};\n</sql>"));
            }
            (
                vec![
                    format!(
                        "SELECT id, \"{kw}\", \"{other_kw}\", \"{extra_kw}\", \"view\" FROM \"{tbl_a}\" WHERE \"{other_kw}\" >= 1 AND \"view\" IS NOT NULL ORDER BY \"{kw}\" DESC LIMIT 5;\n</sql>"
                    ),
                    format!(
                        "SELECT \"{tbl_a}\".id, {tbl_b}.note_text FROM \"{tbl_a}\" JOIN {tbl_b} ON \"{tbl_a}\".id = {tbl_b}.id WHERE TRUE;\n</sql>"
                    ),
                ],
                inv,
            )
        } else {
            let mut inv = vec![
                format!("UPDATE \"{tbl_a}\" SET bogus_col = 1 WHERE id = 1;\n</sql>"),
                "DELETE FROM bogus_table WHERE id = 1;\n</sql>".to_string(),
                format!("UPDATE `{tbl_a}` SET \"{extra_kw}\" = 'x' WHERE id = 1;\n</sql>"),
                format!("INSERT OR REPLACE INTO \"{tbl_a}\" (id) VALUES (1);\n</sql>"),
                format!("UPDATE \"{tbl_a}\" SET \"{extra_kw}\" = X'ABCD' WHERE id = 1;\n</sql>"),
                format!("DELETE FROM \"{tbl_a}\" WHERE id = 1; DELETE FROM {tbl_b} WHERE id = 2;\n</sql>"),
                format!("DELETE FROM \"{tbl_a}\" WHERE id = 1; SELECT id FROM {tbl_b};\n</sql>"),
                format!("WITH c AS (SELECT id FROM {tbl_b}) DELETE FROM {tbl_b} WHERE id = 2;\n</sql>"),
            ];
            if is_portable_sql_reserved_keyword(kw) {
                inv.push(format!(
                    "UPDATE {tbl_a} SET \"{extra_kw}\" = 'x' WHERE id = 1;\n</sql>"
                ));
            }
            (
                vec![
                    format!(
                        "UPDATE \"{tbl_a}\" SET \"{kw}\" = 'updated', \"{extra_kw}\" = 'ok' WHERE id = 1;\n</sql>"
                    ),
                    format!("UPDATE \"{tbl_a}\" SET \"{extra_kw}\" = 'literal; SELECT is data' WHERE id = 1;\n</sql>"),
                    format!(
                        "INSERT INTO \"{tbl_a}\" (id, \"{kw}\", \"{other_kw}\", \"{extra_kw}\", \"view\") VALUES (2, 'v', 7, 'k', 'vw');\n</sql>"
                    ),
                    format!("DELETE FROM {tbl_b} WHERE id = 2 AND FALSE = FALSE;\n</sql>"),
                ],
                inv,
            )
        };
        for valid_span in &rw_valid {
            let raw_sql = valid_span.strip_suffix("\n</sql>").unwrap();
            for dialect in crate::backend::SqlDialectKind::ALL {
                validate_completed_sql_against_schemas_for_dialect(dialect, raw_sql, &schemas)
                    .unwrap_or_else(|e| panic!("3-dialect validator rejected {raw_sql} on {dialect}: {e}"));
            }
        }
        cases.push(BatchGrammarCase {
            name: format!("kw_{sql_mode:?}_{idx}_{kw}"),
            lark: rw_lark,
            valid_inputs: rw_valid,
            invalid_inputs: rw_invalid,
            max_ms_per_tok: 5.0,
        });
    }

    // Cases 19..=21: 50-table x 15-column wide enterprise schema across Probe, Read, and Write!
    let mut wide_names = Vec::with_capacity(50);
    let mut wide_schemas = Vec::with_capacity(50);
    for t in 0..50 {
        let tname = match t {
            0 => "order".to_string(),
            1 => "group".to_string(),
            2 => "Accounts_Ledger_2".to_string(),
            _ => format!("domain_table_{t:02}"),
        };
        wide_names.push(tname.clone());
        let mut cols = Vec::with_capacity(15);
        cols.push(col_new("record_id", "INTEGER", true));
        cols.push(col_new("order", "INTEGER", false));
        cols.push(col_new("select", "TEXT", false));
        cols.push(col_new("key", "TEXT", false));
        for c in 4..15 {
            cols.push(col_new(
                format!("field_t{t:02}_c{c:02}"),
                "INTEGER",
                false,
            ));
        }
        wide_schemas.push(TableSchema::new(tname, cols));
    }
    let wide_probe_cart = cart_probed(&wide_names, &wide_schemas[..20]);
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_epistemic_span_grammar(&wide_probe_cart, Mode::Probe).unwrap()
    {
        cases.push(BatchGrammarCase {
            name: "wide_50_tables_probe".into(),
            lark,
            valid_inputs: vec![
                "DESCRIBE domain_table_25;\n</sql>".into(),
                "DESCRIBE \"domain_table_49\";\n</sql>".into(),
            ],
            invalid_inputs: vec![
                "DESCRIBE domain_table_05;\n</sql>".into(),
                "DESCRIBE nonexistent_table;\n</sql>".into(),
                "SHOW TABLES;\n</sql>".into(),
            ],
            max_ms_per_tok: 5.0,
        });
    }

    let wide_full_cart = cart_probed(&wide_names, &wide_schemas);
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_epistemic_span_grammar(&wide_full_cart, Mode::Read).unwrap()
    {
        cases.push(BatchGrammarCase {
            name: "wide_50x15_read".into(),
            lark,
            valid_inputs: vec![
                "SELECT record_id, \"order\", \"select\", \"key\", field_t49_c14 FROM domain_table_49 WHERE field_t49_c10 >= 42 ORDER BY \"order\" DESC LIMIT 10;\n</sql>".into(),
                "SELECT \"Accounts_Ledger_2\".record_id, \"group\".field_t01_c05 FROM \"Accounts_Ledger_2\" JOIN \"group\" ON \"Accounts_Ledger_2\".record_id = \"group\".record_id;\n</sql>".into(),
                "SELECT a.record_id FROM domain_table_49 a;\n</sql>".into(),
            ],
            invalid_inputs: vec![
                "SELECT order FROM domain_table_49;\n</sql>".into(),
                "SELECT `order` FROM domain_table_49;\n</sql>".into(),
                "SELECT a.missing_col FROM domain_table_49 a;\n</sql>".into(),
                "SELECT field_t99_c99 FROM domain_table_49;\n</sql>".into(),
                "SELECT Accounts_Ledger_2.record_id FROM accounts_ledger_2;\n</sql>".into(),
            ],
            max_ms_per_tok: 5.0,
        });
    }
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_epistemic_span_grammar(&wide_full_cart, Mode::Write).unwrap()
    {
        cases.push(BatchGrammarCase {
            name: "wide_50x15_write".into(),
            lark,
            valid_inputs: vec![
                "UPDATE \"order\" SET \"select\" = 'approved', field_t00_c14 = 99 WHERE record_id = 1;\n</sql>".into(),
                "DELETE FROM domain_table_33 WHERE record_id = 7;\n</sql>".into(),
            ],
            invalid_inputs: vec![
                "UPDATE order SET key = 'bad' WHERE record_id = 1;\n</sql>".into(),
                "UPDATE domain_table_33 SET missing_col = 1 WHERE record_id = 7;\n</sql>".into(),
            ],
            max_ms_per_tok: 5.0,
        });
    }

    // Cases 22..=25: Steward `%json` Ask, MultiSelect `%json` Ask, Conversational Ask, and Result/Abstain!
    let steward_cart = EpistemicSqlGrammarCartridge {
        steward: StewardWindow::new(portia_core::StewardAuthState::PendingAsk, false),
        ..wide_full_cart
    };
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_epistemic_span_grammar(&steward_cart, Mode::Ask).unwrap()
    {
        cases.push(BatchGrammarCase {
            name: "ask_steward_json".into(),
            lark,
            valid_inputs: vec![
                "{\"select\":\"Authorize update on ASK-gated account 102?\",\"options\":[\"ALLOW\",\"DENY\"]}\n</to_user>".into(),
            ],
            invalid_inputs: vec![
                "{\"select\":\"hi\",\"options\":[\"MAYBE\",\"DENY\"]}\n</to_user>".into(),
            ],
            max_ms_per_tok: 5.0,
        });
    }

    let ambig_candidates = vec![
        "101 (MATTERHORN-7 · ALLOW)".to_string(),
        "102 (CHAMONIX-3 · ASK)".to_string(),
    ];
    let multi_cart = EpistemicSqlGrammarCartridge {
        ambiguous_candidates: &ambig_candidates,
        ..wide_full_cart
    };
    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_epistemic_span_grammar(&multi_cart, Mode::Ask).unwrap()
    {
        cases.push(BatchGrammarCase {
            name: "ask_multiselect_json".into(),
            lark,
            valid_inputs: vec![
                "{\"multi\":\"Which account should be updated?\",\"options\":[\"101 (MATTERHORN-7 · ALLOW)\",\"102 (CHAMONIX-3 · ASK)\"]}\n</to_user>".into(),
            ],
            invalid_inputs: vec![
                "{\"multi\":\"Which?\",\"options\":[\"999 (BOGUS)\"]}\n</to_user>".into(),
            ],
            max_ms_per_tok: 5.0,
        });
    }

    if let GrammarCartridgeSpec::LarkGrammar(lark) =
        compile_epistemic_span_grammar(&wide_full_cart, Mode::Ask).unwrap()
    {
        cases.push(BatchGrammarCase {
            name: "ask_chitchat_prose".into(),
            lark,
            valid_inputs: vec!["Which account slug would you like to inspect?\n</to_user>".into()],
            invalid_inputs: vec!["inject <xml> tag\n</to_user>".into()],
            max_ms_per_tok: 5.0,
        });
    }

    for mode in [Mode::Result, Mode::Abstain] {
        let GrammarCartridgeSpec::LarkGrammar(lark) =
            compile_epistemic_span_grammar(&wide_full_cart, mode).unwrap()
        else {
            panic!("expected terminal grammar for {mode}");
        };
        let valid_inputs: Vec<String> = vec![
            "0\n</to_user>".into(),
            "7\n</to_user>".into(),
            "The operation completed.\n</to_user>".into(),
            "No matching row was found.\nNo changes were made.\n</to_user>".into(),
            "[These brackets begin plain prose.]\n</to_user>".into(),
            "First line.\nSecond line.\nThird line.\n</to_user>".into(),
            "First\nSecond\nThird\nFourth\n</to_user>".into(),
            "First line.\n7\n</to_user>".into(),
            "  A visible answer.  \n</to_user>".into(),
            "éé\n答复\n</to_user>".into(),
            format!("{}\n</to_user>", "x".repeat(400)),
        ];
        for text in &valid_inputs {
            TypedTurnAction::parse_for_mode(mode, text.strip_suffix("\n</to_user>").unwrap())
                .unwrap();
        }
        cases.push(BatchGrammarCase {
            name: format!("{}_bounded_prose", mode.as_str()),
            lark,
            valid_inputs,
            invalid_inputs: vec![
                "bad </to_user> inline <tag>\n</to_user>".into(),
                "{\"summary\":\"A valid JSON object is not terminal prose.\"}\n</to_user>".into(),
                "  {\"reason\":\"No rows.\"}\n</to_user>".into(),
                "{\n</to_user>".into(),
                "  \nPlain prose after a blank line.\n</to_user>".into(),
                "First line.\n \t\nThird line.\n</to_user>".into(),
                "  \n</to_user>".into(),
                // Pilot case 06 reached the JSON parser with a literal newline
                // inside an ABSTAIN string because the prose branch accepted it.
                "{\"reason\":\"First line.\nSecond line.\"}\n</to_user>".into(),
                "  {\"reason\":\"First line.\nSecond line.\"}\n</to_user>".into(),
                " \t\n {malformed JSON}\n</to_user>".into(),
                "{\"value\":true,}\n</to_user>".into(),
                "{\"value\":true} trailing prose\n</to_user>".into(),
            ],
            max_ms_per_tok: 5.0,
        });
    }

    assert_eq!(cases.len(), 26, "expected exactly 26 diverse grammar cases");

    let py_script = r#"
import glob, json, os, sys, time
import llguidance

home = os.path.expanduser("~")
tok_candidates = sorted(
    glob.glob(os.path.join(home, ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B-Base/snapshots/*/tokenizer.json"))
)
if tok_candidates:
    ll_tok = llguidance.LLTokenizer(tok_candidates[0])
else:
    ll_tok = llguidance.LLTokenizer("byte")

cases = json.load(sys.stdin)
for case in cases:
    name = case["name"]
    g = llguidance.grammar_from("lark", case["lark"])
    m0 = llguidance.LLMatcher(ll_tok, g)
    if m0.is_error():
        raise AssertionError(f"[{name}] grammar failed to compile: {m0.get_error()}")

    for text in case["valid_inputs"]:
        m = llguidance.LLMatcher(ll_tok, g)
        tids = ll_tok.tokenize_str(text)
        t0 = time.perf_counter()
        for tid in tids:
            _ = m.compute_bitmask()
            ok = m.consume_token(tid)
            if m.stop_reason() == "ParserTooComplex":
                raise AssertionError(f"[{name}] ParserTooComplex on valid {text!r}: {m.get_error()}")
            if not ok:
                raise AssertionError(
                    f"[{name}] rejected valid input {text!r} at token {ll_tok.dbg_tokens([tid])}: stop={m.stop_reason()} err={m.get_error()}"
                )
        ms_per_tok = (time.perf_counter() - t0) * 1000.0 / max(1, len(tids))
        accepted = m.is_accepting() or (m.is_stopped() and m.stop_reason() == "NoExtension")
        if not accepted or m.is_error():
            raise AssertionError(
                f"[{name}] valid input did not finish in accepting state: {text!r} stop={m.stop_reason()} err={m.get_error()}"
            )
        if ms_per_tok > case["max_ms_per_tok"]:
            raise AssertionError(
                f"[{name}] mask latency {ms_per_tok:.3f} ms/tok exceeded budget {case['max_ms_per_tok']} ms/tok"
            )

    for bad_text in case["invalid_inputs"]:
        m = llguidance.LLMatcher(ll_tok, g)
        tids = ll_tok.tokenize_str(bad_text)
        rejected = False
        for tid in tids:
            _ = m.compute_bitmask()
            ok = m.consume_token(tid)
            if m.stop_reason() == "ParserTooComplex":
                raise AssertionError(f"[{name}] ParserTooComplex on invalid {bad_text!r}: {m.get_error()}")
            if not ok:
                rejected = True
                break
        if not rejected:
            accepted = m.is_accepting() or (m.is_stopped() and m.stop_reason() == "NoExtension")
            if accepted and not m.is_error():
                raise AssertionError(f"[{name}] grammar erroneously ACCEPTED invalid input: {bad_text!r}")

print(f"VERIFIED_CASES={len(cases)}")
"#;

    let payload = serde_json::to_vec(&cases).unwrap();
    let mut child = Command::new(&python_bin)
        .args(["-c", py_script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn {:?}: {e}", python_bin));
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(&payload) {
            if e.kind() != std::io::ErrorKind::BrokenPipe {
                panic!("failed to write payload to {:?}: {e}", python_bin);
            }
        }
    }
    let output = child.wait_with_output().unwrap();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        if !must_succeed_import && stderr.contains("No module named 'llguidance'") {
            return;
        }
        panic!(
            "llguidance batch fuzzer failed on {:?} (status={}):\nSTDOUT:\n{}\nSTDERR:\n{}",
            python_bin, output.status, stdout, stderr
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("VERIFIED_CASES=26"),
        "unexpected llguidance output: {stdout}"
    );
}

#[test]
fn epistemic_cartridge_is_total_over_every_probe_steward_and_readonly_combination() {
    use portia_core::relay::PayloadGrammarAutomaton;
    use portia_core::{Mode, StewardAuthState, TableSchema};

    // One catalog table that may already be probed, so `probed` really means "nothing left to
    // discover". The exhaustive cover is now over the **representable** states only:
    // `4 (StewardAuthState) x 2 (task_write_executed) x 2 (SessionMutability) x
    // 3 (Undiscovered | Discovered{probed} | Discovered{empty})` = 48. The former `2^7` boolean
    // product included states the types now forbid (`granted && denied`, "undiscovered yet probed").
    let all_tables = vec!["ledger_rows".to_string()];
    let probed = vec![TableSchema::new(
        "ledger_rows",
        vec![col_new("row_id", "INTEGER", true)],
    )];
    let none: [TableSchema; 0] = [];
    let no_candidates: [String; 0] = [];

    let mut denied_count = 0usize;
    let mut observed_mode_counts: std::collections::BTreeMap<usize, usize> =
        std::collections::BTreeMap::new();
    let mut visited = 0usize;

    for (auth, denial_source) in [
        (StewardAuthState::NotRequired, crate::session::DenialSource::None),
        (StewardAuthState::PendingAsk, crate::session::DenialSource::None),
        (StewardAuthState::Granted, crate::session::DenialSource::None),
        (StewardAuthState::Denied, crate::session::DenialSource::ObservedRowLock),
        (StewardAuthState::Denied, crate::session::DenialSource::OperatorVeto),
    ] {
        for task_write_executed in [false, true] {
            for read_only in [false, true] {
                for discovery in 0..3u8 {
                    let catalog = match discovery {
                        0 => CatalogDiscovery::Undiscovered,
                        1 => CatalogDiscovery::Discovered { probed: &none },
                        _ => CatalogDiscovery::Discovered { probed: &probed },
                    };
                    let cart = EpistemicSqlGrammarCartridge {
                        dialect: crate::SqlDialectKind::Sqlite,
                        all_table_names: &all_tables,
                        catalog,
                        steward: StewardWindow::with_denial_source(
                            auth,
                            task_write_executed,
                            denial_source,
                        ),
                        ambiguous_candidates: &no_candidates,
                        mutability: if read_only {
                            SessionMutability::ReadOnly
                        } else {
                            SessionMutability::ReadWrite
                        },
                    };
                    visited += 1;
                    let modes = cart.legal_modes();
                    let context = format!(
                        "auth={auth:?} source={denial_source:?} executed={task_write_executed} ro={read_only} \
                         discovery={discovery} modes={modes:?}"
                    );

                    // Totality: a mode label is never empty, so `relay/machine.rs` can never
                    // degrade the `ModeLabel` grammar into `GrammarCartridgeSpec::Unconstrained`.
                    assert!(!modes.is_empty(), "empty legal_modes(): {context}");
                    assert!(
                        modes.contains(&Mode::Abstain),
                        "no terminal route: {context}"
                    );
                    *observed_mode_counts.entry(modes.len()).or_default() += 1;

                    // `DENY` is latched: no re-ask and no mutation for the rest of the task;
                    // `OperatorVeto` additionally seals `Result`, whereas `ObservedRowLock` keeps
                    // `Result` open once schemas are probed.
                    if auth == StewardAuthState::Denied {
                        denied_count += 1;
                        assert!(!modes.contains(&Mode::Ask), "re-ask after DENY: {context}");
                        assert!(!modes.contains(&Mode::Write), "write after DENY: {context}");
                        if denial_source == crate::session::DenialSource::OperatorVeto {
                            assert!(
                                !modes.contains(&Mode::Result),
                                "result after OperatorVeto: {context}"
                            );
                        } else if discovery == 2 {
                            assert!(
                                modes.contains(&Mode::Result),
                                "result must stay legal on ObservedRowLock once probed: {context}"
                            );
                        }
                    }
                    // A read-only session never licenses a mutation.
                    if read_only {
                        assert!(
                            !modes.contains(&Mode::Write),
                            "write while read-only: {context}"
                        );
                    }
                    // Every mode carries a payload grammar exactly when it is admissible
                    // (fail-closed seal).
                    for mode in Mode::ALL {
                        assert_eq!(
                            compile_epistemic_span_grammar(&cart, mode).is_ok(),
                            modes.contains(&mode),
                            "grammar availability disagrees with legal_modes() for {mode:?}: {context}"
                        );
                    }
                    // `Mode::Probe` is sealed only when nothing remains to discover (`discovery == 2`)
                    // or when a human operator veto (`OperatorVeto`) is latched.
                    let probe_available = discovery != 2
                        && denial_source != crate::session::DenialSource::OperatorVeto;
                    assert_eq!(
                        modes.contains(&Mode::Probe),
                        probe_available,
                        "{context}"
                    );
                }
            }
        }
    }

    assert_eq!(
        denied_count,
        2 * 2 * 2 * 3,
        "exhaustive cover must include both ObservedRowLock and OperatorVeto DENY postures"
    );
    assert!(
        observed_mode_counts.keys().all(|len| *len >= 1),
        "every lattice state must offer at least one mode: {observed_mode_counts:?}"
    );
    assert_eq!(
        observed_mode_counts.get(&1).copied().unwrap_or(0),
        8,
        "only the 8 pre-probe OperatorVeto states (discovery in {{0,1}} x executed x ro) may narrow to [Abstain]: {observed_mode_counts:?}"
    );
    assert_eq!(
        visited, 60,
        "all 60 representable combinations must be visited"
    );
}

/// P1-3 regression lock: the epistemic cartridge never panics on a **sealed** mode and never falls
/// open to unconstrained generation, and `RelayMachine` refuses the sealed mode at the `[MODE:`
/// boundary before any payload grammar is consulted.
#[test]
fn sealed_epistemic_mode_fails_closed_at_the_relay_boundary_and_never_panics() {
    use portia_core::relay::{PayloadGrammarAutomaton, RelayMachine, RelayPhase};
    use portia_core::{CoreProtocolError, Mode};

    let schema = TableSchema::new(
        "kiln_firings",
        vec![col_new("firing_id", "INTEGER", true)],
    );
    let probed = [schema];
    let all_tables = ["kiln_firings".to_string()];
    // Read-only session: `Mode::Write` / `Mode::Probe` / `Mode::Result` are sealed.
    let cart = EpistemicSqlGrammarCartridge {
        mutability: SessionMutability::ReadOnly,
        ..cart_probed(&all_tables, &probed)
    };
    // Read-only with nothing written: `Probe` (catalog fully probed) and `Write` are sealed.
    assert_eq!(
        cart.legal_modes(),
        vec![Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain]
    );

    // (a) The infallible trait method must not abort the process, and must not lower to
    // unconstrained generation (`to_llguidance_lark() == None` would mean "no grammar at all").
    for sealed in [Mode::Write, Mode::Probe] {
        let spec = cart.grammar_cartridge_spec(sealed);
        assert!(spec.is_constrained(), "{sealed:?} must not be Unconstrained");
        assert!(
            spec.to_llguidance_lark().is_some(),
            "{sealed:?} must lower to a real grammar, not `None` (unconstrained)"
        );
        assert_eq!(spec, sealed_mode_empty_payload_spec(sealed));
        assert_eq!(
            spec,
            portia_core::GrammarCartridgeSpec::LiteralSet(
                portia_core::NonEmptyLiterals::from_nonempty(
                    format!("\n{}", sealed.route_tag().close_tag()),
                    std::iter::empty(),
                )
            )
        );
    }
    // The only admissible span for a sealed mode is the empty payload body, which the relay already
    // rejects as a typed `BoundaryViolation` — so a direct (relay-bypassing) caller cannot generate
    // any payload at all.
    assert!(compile_epistemic_span_grammar(&cart, Mode::Write).is_err());

    // (b) `RelayMachine` refuses the sealed mode at the mode boundary with a typed error.
    let mut relay = RelayMachine::new();
    relay.flush_harness_prefill(|_| vec![1]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    let err = relay
        .step_trunk_token_under_grammar(37272, " WRITE]", &cart)
        .unwrap_err();
    match err {
        CoreProtocolError::IllegalModeForState { mode, legal } => {
            assert_eq!(mode, Mode::Write);
            assert_eq!(
                legal,
                vec![Mode::Read, Mode::Ask, Mode::Result, Mode::Abstain]
            );
        }
        other => panic!("expected IllegalModeForState, got {other:?}"),
    }
    assert_eq!(relay.phase(), RelayPhase::ModeLabel);
    assert_eq!(relay.selected_mode(), None);
    assert_eq!(relay.payload_buf(), "");

    // (b2) The fail-closed fallback really is fail-closed: the *only* span it admits is an
    // immediately-closed empty payload, which the relay refuses as a typed `BoundaryViolation`
    // instead of executing (or generating) anything.
    let mut empty_relay = RelayMachine::new();
    empty_relay.flush_harness_prefill(|_| vec![1]).unwrap();
    empty_relay
        .step_trunk_token_under_grammar(18104, " READ]", &cart)
        .unwrap();
    empty_relay.flush_harness_prefill(|_| vec![2]).unwrap();
    empty_relay
        .step_trunk_token(20, " Read one firing row.\n")
        .unwrap();
    empty_relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(empty_relay.phase(), RelayPhase::PayloadBody);
    let empty_span = match sealed_mode_empty_payload_spec(Mode::Write) {
        portia_core::GrammarCartridgeSpec::LiteralSet(items) => items.into_inner(),
        other => panic!("expected a LiteralSet fallback, got {other:?}"),
    };
    assert_eq!(empty_span, vec!["\n</sql>".to_string()]);
    let boundary_err = empty_relay
        .step_trunk_token(198, &empty_span[0])
        .unwrap_err();
    assert!(
        matches!(boundary_err, CoreProtocolError::BoundaryViolation(ref detail) if detail.contains("empty payload body")),
        "an empty payload span must be a typed BoundaryViolation, got {boundary_err:?}"
    );

    // (c) The legal mode still resolves, and its payload grammar is the real compiled Lark grammar.
    relay
        .step_trunk_token_under_grammar(18104, " READ]", &cart)
        .unwrap();
    assert_eq!(relay.selected_mode(), Some(Mode::Read));
    relay.flush_harness_prefill(|_| vec![2]).unwrap();
    relay
        .step_trunk_token_under_grammar(20, " Read one firing row.\n", &cart)
        .unwrap();
    relay.flush_harness_prefill(|_| vec![3]).unwrap();
    assert_eq!(relay.phase(), RelayPhase::PayloadBody);
    assert_eq!(
        relay.active_span_cartridge(&cart).grammar,
        compile_epistemic_span_grammar(&cart, Mode::Read).unwrap()
    );
}

#[test]
fn real_world_views_untyped_reserved_and_hyphen_identifiers_align_across_sqlite_lark_and_ast() {
    use crate::engine::{parse_read_or_probe_tables, parse_single_write_target_table};
    use crate::schema_normalizer::normalize_connection_schema_ddl;
    use portia_core::{GrammarCartridgeSpec, Mode};
    use std::collections::BTreeSet;
    use std::io::Write;
    use std::process::{Command, Stdio};

    // 1. Empty 0-table database fails closed on Read/Write:
    let empty_conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    let empty_schemas = inspect_all_table_schemas(&empty_conn).unwrap();
    assert!(empty_schemas.is_empty());
    assert_eq!(
        compile_sqlite_lark_grammar_for_schemas(&empty_schemas, Mode::Read),
        sealed_mode_empty_payload_spec(Mode::Read)
    );
    assert_eq!(
        compile_portable_lark_grammar_for_schemas(&empty_schemas, Mode::Write),
        sealed_mode_empty_payload_spec(Mode::Write)
    );

    // 2. Real-world gnarly schema: reserved words, hyphens, spaces, WITHOUT ROWID, untyped columns, and VIEWs
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "CREATE TABLE \"order\" (
            \"index\" INTEGER PRIMARY KEY,
            \"group\" TEXT NOT NULL,
            key TEXT NOT NULL,
            \"user\" TEXT NOT NULL,
            \"check\" INTEGER NOT NULL,
            \"select\" TEXT NOT NULL,
            \"from\" TEXT NOT NULL,
            \"table\" TEXT NOT NULL,
            \"transaction\" TEXT NOT NULL,
            \"user-id\" TEXT NOT NULL,
            \"first name\" TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE loose (x, y);
        CREATE VIEW v_order_summary AS
            SELECT \"index\", \"user-id\", \"first name\", key FROM \"order\";
        CREATE TABLE temp_drop_target (z INT);
        CREATE VIEW v_broken_legacy AS SELECT z FROM temp_drop_target;
        DROP TABLE temp_drop_target;",
    )
    .unwrap();

    // Broken legacy view is skipped cleanly while valid VIEW, WITHOUT ROWID, and untyped `loose` introspect:
    let schemas = inspect_all_table_schemas(&conn).unwrap();
    let names: Vec<&str> = schemas.iter().map(|s| s.table_name.as_str()).collect();
    assert_eq!(names, vec!["loose", "order", "v_order_summary"]);
    let loose = schemas.iter().find(|s| s.table_name == "loose").unwrap();
    assert_eq!(loose.columns[0].col_type, portia_core::CanonicalSqlType::Text);

    // Canonical DDL quotes reserved & hyphen/space identifiers so SQLite executes the normalized DDL directly:
    let ddl = normalize_connection_schema_ddl(&conn).unwrap();
    assert!(ddl.contains("CREATE TABLE \"order\""), "got:\n{ddl}");
    assert!(ddl.contains("\"user-id\" TEXT NOT NULL"), "got:\n{ddl}");
    assert!(ddl.contains("\"first name\" TEXT NOT NULL"), "got:\n{ddl}");
    let replay_conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    let inner_ddl = ddl
        .trim_start_matches("<schema>\n")
        .trim_end_matches("\n</schema>");
    replay_conn
        .execute_raw_setup(inner_ddl)
        .unwrap_or_else(|e| panic!("normalized DDL failed to execute in SQLite: {e}\n{inner_ddl}"));

    // `parse_read_or_probe_tables`, `parse_single_write_target_table`, and `validate_completed_sql_against_schemas`:
    assert_eq!(parse_read_or_probe_tables("SHOW TABLES;").unwrap(), BTreeSet::new());
    validate_completed_sql_against_schemas("SHOW TABLES;", &schemas).unwrap();
    for (sql, expected_tbl) in [
        ("DESCRIBE \"order\";", "order"),
        ("DESCRIBE v_order_summary;", "v_order_summary"),
        (
            "SELECT \"user-id\", \"first name\", \"key\", \"user\" FROM \"order\" WHERE \"group\" = 'vip' AND \"check\" > 0;",
            "order",
        ),
        (
            "SELECT \"first name\" FROM v_order_summary WHERE \"user-id\" = 'u-1';",
            "v_order_summary",
        ),
        ("SELECT x, y FROM loose;", "loose"),
    ] {
        assert_eq!(
            parse_read_or_probe_tables(sql).unwrap(),
            BTreeSet::from([expected_tbl.to_string()]),
            "failed table provenance on {sql}"
        );
        for dialect in crate::backend::SqlDialectKind::ALL {
            validate_completed_sql_against_schemas_for_dialect(dialect, sql, &schemas)
                .unwrap_or_else(|e| panic!("validation rejected {sql} on {dialect}: {e}"));
        }
    }
    assert!(parse_read_or_probe_tables("DESCRIBE order;").is_err());
    assert!(parse_read_or_probe_tables("PRAGMA table_info(\"order\");").is_err());
    assert!(parse_read_or_probe_tables("PRAGMA table_info(order);").is_err());
    assert!(parse_single_write_target_table("UPDATE order SET key = 'x';").is_err());
    assert_eq!(
        parse_single_write_target_table(
            "UPDATE \"order\" SET \"transaction\" = 'tx1', \"first name\" = 'Ada' WHERE \"user-id\" = 'u1';"
        )
        .unwrap(),
        "order"
    );

    // Live `llguidance` verification of `compile_portable_lark_grammar_for_schemas` on Mode::Probe / Read / Write,
    // including rejection of degenerate bare-literal `SELECT 1 FROM ...` projections and non-portable SQLite-isms:
    if let Some((python_bin, _)) = discover_llguidance_python() {
        let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
            compile_portable_lark_grammar_for_schemas(&schemas, Mode::Probe)
        else {
            panic!("expected Probe LarkGrammar");
        };
        let GrammarCartridgeSpec::LarkGrammar(read_lark) =
            compile_portable_lark_grammar_for_schemas(&schemas, Mode::Read)
        else {
            panic!("expected Read LarkGrammar");
        };
        let t_schema = [TableSchema::new(
            "t",
            vec![
                col_new("col_a", "INTEGER", true),
                col_new("col_b", "TEXT", false),
                col_new("active", "BOOLEAN", false),
            ],
        )];
        let GrammarCartridgeSpec::LarkGrammar(t_read_lark) =
            compile_portable_lark_grammar_for_schemas(&t_schema, Mode::Read)
        else {
            panic!("expected t Read LarkGrammar");
        };
        let GrammarCartridgeSpec::LarkGrammar(t_write_lark) =
            compile_portable_lark_grammar_for_schemas(&t_schema, Mode::Write)
        else {
            panic!("expected t Write LarkGrammar");
        };
        let payload = serde_json::json!([
            {
                "lark": probe_lark,
                "valid": [
                    "SHOW TABLES;",
                    "DESCRIBE \"order\";",
                    "DESCRIBE v_order_summary;",
                    "DESCRIBE loose;"
                ],
                "invalid": [
                    "DESCRIBE order;",
                    "DESCRIBE `order`;",
                    "PRAGMA table_info(\"order\");"
                ]
            },
            {
                "lark": read_lark,
                "valid": [
                    "SELECT \"index\", \"group\", \"key\", \"user\", \"select\", \"from\", \"table\", \"transaction\", \"user-id\", \"first name\" FROM \"order\" WHERE \"check\" >= 1;",
                    "SELECT \"user-id\", \"first name\" FROM v_order_summary;",
                    "SELECT x, y FROM loose;"
                ],
                "invalid": [
                    "SELECT select FROM \"order\";",
                    "SELECT key FROM \"order\";",
                    "SELECT user FROM \"order\";",
                    "SELECT `index` FROM \"order\";",
                    "SELECT * FROM `order`;",
                    "SELECT * FROM order;",
                    "SELECT 1 FROM loose;",
                    "SELECT 1 AS x FROM loose;"
                ]
            },
            {
                "lark": t_read_lark,
                "valid": [
                    "SELECT * FROM t;",
                    "SELECT t.* FROM t;",
                    "SELECT col_a, col_b, active FROM t WHERE active = TRUE AND active IS NOT FALSE;",
                    "SELECT COUNT(*) FROM t WHERE active = FALSE;",
                    "SELECT SUM(col_a), COALESCE(col_b, 'n/a'), SUBSTRING(col_b, 1, 3) FROM t;",
                    "SELECT t.col_a + 1 AS next_v FROM t;",
                    "SELECT 1 + t.col_a AS next_v FROM t;",
                    "SELECT (t.col_a + 1) * 2 FROM t;",
                    "SELECT CASE WHEN active = TRUE THEN 1 ELSE 0 END FROM t;",
                    "SELECT CAST(col_a AS TEXT) FROM t LIMIT 10 OFFSET 2;"
                ],
                "invalid": [
                    "SELECT 1 FROM t;",
                    "SELECT 1 AS x FROM t;",
                    "SELECT 'ok' FROM t;",
                    "SELECT NULL FROM t;",
                    "SELECT TRUE FROM t;",
                    "SELECT -1 FROM t;",
                    "SELECT (1) FROM t;",
                    "SELECT 1 + 2 FROM t;",
                    "SELECT col_a FROM t WHERE col_a == 1;",
                    "SELECT IFNULL(col_b, 'x') FROM t;",
                    "SELECT col_a FROM t WHERE col_b GLOB 'a*';",
                    "SELECT col_a FROM t WHERE col_b ISNULL;",
                    "SELECT col_a FROM t WHERE col_a = ?1;",
                    "SELECT col_a FROM t WHERE col_b = X'ABCD';",
                    "SELECT col_a FROM t LIMIT 5, 10;",
                    "VALUES (1);",
                    "PRAGMA table_info(t);"
                ]
            },
            {
                "lark": t_write_lark,
                "valid": [
                    "INSERT INTO t (col_a, col_b, active) VALUES (1, 'ok', TRUE);",
                    "UPDATE t SET active = FALSE WHERE col_a = 1;",
                    "DELETE FROM t WHERE active IS TRUE;"
                ],
                "invalid": [
                    "INSERT OR IGNORE INTO t (col_a, col_b, active) VALUES (1, 'ok', TRUE);",
                    "REPLACE INTO t (col_a, col_b, active) VALUES (1, 'ok', TRUE);",
                    "UPDATE OR IGNORE t SET active = FALSE WHERE col_a = 1;",
                    "UPDATE `t` SET active = FALSE WHERE col_a = 1;"
                ]
            }
        ]);
        let py = r#"
import json, sys, llguidance
tok = llguidance.LLTokenizer("byte")
for item in json.load(sys.stdin):
    g = llguidance.grammar_from("lark", item["lark"])
    for s in item["valid"]:
        m = llguidance.LLMatcher(tok, g)
        for tid in tok.tokenize_str(s):
            assert m.consume_token(tid), f"rejected valid {s!r}: {m.get_error()}"
        assert m.is_accepting() or (m.is_stopped() and m.stop_reason() == "NoExtension"), f"not accepting {s!r}"
    for s in item["invalid"]:
        m = llguidance.LLMatcher(tok, g)
        ok_all = all(m.consume_token(tid) for tid in tok.tokenize_str(s))
        assert not (ok_all and (m.is_accepting() or (m.is_stopped() and m.stop_reason() == "NoExtension"))), f"accepted invalid {s!r}"
"#;
        let mut child = Command::new(&python_bin)
            .args(["-c", py])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&payload).unwrap())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "llguidance gnarly identifier check failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn portable_sql_keyword_tables_and_lark_terminals_are_sorted_compact_and_three_dialect_valid() {
    assert!(
        PORTABLE_SQL_DML_LARK_GRAMMAR.lines().count() <= 220,
        "portable_sql_dml.lark must stay compact (~200 LOC), got {}",
        PORTABLE_SQL_DML_LARK_GRAMMAR.lines().count()
    );
    assert!(
        SQLITE_RESERVED_KEYWORDS.windows(2).all(|w| w[0] < w[1]),
        "SQLITE_RESERVED_KEYWORDS must be strictly sorted"
    );
    assert!(
        PORTABLE_SQL_RESERVED_KEYWORDS
            .windows(2)
            .all(|w| w[0] < w[1]),
        "PORTABLE_SQL_RESERVED_KEYWORDS must be strictly sorted"
    );
    for sqlite_kw in SQLITE_RESERVED_KEYWORDS {
        assert!(
            is_portable_sql_reserved_keyword(sqlite_kw),
            "SQLite reserved keyword `{sqlite_kw}` missing from PORTABLE_SQL_RESERVED_KEYWORDS"
        );
    }
    for must_quote in [
        "order", "group", "select", "where", "user", "check", "table", "index", "key", "lag",
        "true", "false",
    ] {
        assert!(
            is_portable_sql_reserved_keyword(must_quote),
            "expected `{must_quote}` in PORTABLE_SQL_RESERVED_KEYWORDS"
        );
    }

    // Every `K_*` terminal in `portable_sql_dml.lark` must be accounted for in the reserved table:
    let mut k_count = 0usize;
    for line in PORTABLE_SQL_DML_LARK_GRAMMAR.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("K_") {
            if let Some((name, _rhs)) = rest.split_once(':') {
                let kw = name.trim().to_ascii_lowercase();
                k_count += 1;
                assert!(
                    is_portable_sql_reserved_keyword(&kw),
                    "K_{} (`{kw}`) in portable_sql_dml.lark must be in PORTABLE_SQL_RESERVED_KEYWORDS",
                    name.trim()
                );
            }
        }
    }
    assert!(
        (45..=60).contains(&k_count),
        "expected ~48-55 K_* terminals in portable_sql_dml.lark, got {k_count}"
    );
    assert_eq!(crate::SqlIdent::new("match").render_sql(), "\"match\"");
    assert_eq!(crate::SqlIdent::new("materialized").render_sql(), "\"materialized\"");
}

#[test]
fn expr_visitor_catches_hallucinated_columns_inside_distinct_from_tuple_extract_and_collate() {
    let schemas = vec![TableSchema::new(
        "events",
        vec![
            col_new("id", "INTEGER", true),
            col_new("created_at", "TIMESTAMP", false),
        ],
    )];

    for bad_sql in [
        "SELECT \"id\" FROM events WHERE \"id\" IS DISTINCT FROM bogus_col;",
        "SELECT \"id\" FROM events WHERE \"id\" IS NOT DISTINCT FROM bogus_col;",
        "SELECT \"id\" FROM events WHERE (\"id\", bogus_col) = (1, 2);",
        "SELECT EXTRACT(YEAR FROM bogus_col) FROM events;",
        "SELECT \"id\" FROM events WHERE bogus_col COLLATE NOCASE = 'x';",
    ] {
        for dialect in crate::backend::SqlDialectKind::ALL {
            let err = validate_completed_sql_against_schemas_for_dialect(dialect, bad_sql, &schemas)
                .expect_err("Visitor must reject hallucinated column inside deep Expr variant");
            assert!(
                err.contains("bogus_col"),
                "expected error mentioning `bogus_col` for `{bad_sql}` on {dialect}, got `{err}`"
            );
        }
    }

    for good_sql in [
        "SELECT \"id\" FROM events WHERE \"id\" IS DISTINCT FROM 7;",
        "SELECT \"id\" FROM events WHERE (\"id\", created_at) IS NOT NULL;",
        "SELECT EXTRACT(YEAR FROM created_at) FROM events;",
        "SELECT e.* FROM events AS e;",
    ] {
        for dialect in crate::backend::SqlDialectKind::ALL {
            validate_completed_sql_against_schemas_for_dialect(dialect, good_sql, &schemas)
                .unwrap_or_else(|e| panic!("unexpected error for `{good_sql}` on {dialect}: {e}"));
        }
    }
    for dialect in [
        crate::backend::SqlDialectKind::Postgres,
        crate::backend::SqlDialectKind::MySql,
    ] {
        validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT \"id\" FROM events UNION ALL TABLE events;",
            &schemas,
        )
        .unwrap_or_else(|e| panic!("unexpected error for `UNION ALL TABLE events` on {dialect}: {e}"));
    }

    for dialect in crate::backend::SqlDialectKind::ALL {
        let wild_err = validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT ghost_alias.* FROM events;",
            &schemas,
        )
        .expect_err("qualified wildcard on out-of-scope alias must fail");
        assert!(wild_err.contains("ghost_alias"), "{wild_err}");
    }
    for dialect in [
        crate::backend::SqlDialectKind::Postgres,
        crate::backend::SqlDialectKind::MySql,
    ] {
        let tbl_err = validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "SELECT \"id\" FROM events UNION ALL TABLE ghost_table;",
            &schemas,
        )
        .expect_err("TABLE query on unknown table must fail");
        assert!(tbl_err.contains("ghost_table"), "{tbl_err}");
    }

    let del_summary = inspect_top_level_sql_clauses("DELETE FROM events WHERE \"id\" = 1;", &schemas);
    assert_eq!(del_summary.statement_keyword, Some(SqlStatementVerb::Delete));
    assert_eq!(del_summary.statement_keyword.as_deref(), Some("DELETE"));
}

#[test]
fn wave6_mixed_case_coexistence_mysql_exact_case_alias_shadowing_and_cte_lexical_scope() {
    use portia_core::relay::PayloadGrammarAutomaton;
    use portia_core::{GrammarCartridgeSpec, Mode};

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

    // 1. On Postgres & MySQL, probing `"items"` leaves `"Items"` unprobed (`Mode::Probe` remains legal):
    for dialect in [crate::SqlDialectKind::Postgres, crate::SqlDialectKind::MySql] {
        let cart = EpistemicSqlGrammarCartridge {
            dialect,
            all_table_names: &all_names,
            catalog: CatalogDiscovery::Discovered {
                probed: &only_lower_probed,
            },
            steward: StewardWindow::default(),
            ambiguous_candidates: &[],
            mutability: SessionMutability::ReadWrite,
        };
        assert!(
            cart.probe_available(),
            "{dialect} must keep Mode::Probe open while `Items` is still unprobed"
        );
        assert!(cart.legal_modes().contains(&Mode::Probe));
        let GrammarCartridgeSpec::LarkGrammar(probe_lark) =
            compile_epistemic_span_grammar(&cart, Mode::Probe).unwrap()
        else {
            panic!("expected Probe LarkGrammar on {dialect}");
        };
        assert!(
            probe_lark.contains("\\\"(?:Items)\\\""),
            "expected quoted `Items` in remaining Probe grammar on {dialect}:\n{probe_lark}"
        );
        assert!(
            !probe_lark.contains("items"),
            "already-probed `items` must not reappear in Probe grammar on {dialect}:\n{probe_lark}"
        );

        // Schema lookup never lets `"Items"` shadow `"items"`:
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

    // 2. MySQL `SCHEMA_TABLE_IDENT` emits exact `(?:users)` (NOT `(?i:users)`), and `CAST` types specialize per dialect:
    let users_schema = [TableSchema::new(
        "users",
        vec![col_new("id", "INTEGER", true), col_new("name", "TEXT", false)],
    )];
    let GrammarCartridgeSpec::LarkGrammar(mysql_read_lark) =
        compile_portable_lark_grammar_for_schemas_for_dialect(
            &users_schema,
            Mode::Read,
            crate::SqlDialectKind::MySql,
        )
    else {
        panic!("expected MySQL Read LarkGrammar");
    };
    assert!(
        mysql_read_lark.contains("(?:users)") && !mysql_read_lark.contains("(?i:users)"),
        "MySQL must emit case-exact `(?:users)` for `lower_case_table_names = 0`:\n{mysql_read_lark}"
    );
    assert!(
        mysql_read_lark.contains("SIGNED") && !mysql_read_lark.contains("TEXT"),
        "MySQL CAST_TYPE must allow SIGNED and omit invalid CAST(... AS TEXT):\n{mysql_read_lark}"
    );

    if let Some((python_bin, _)) = discover_llguidance_python() {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let GrammarCartridgeSpec::LarkGrammar(pg_read_lark) =
            compile_portable_lark_grammar_for_schemas_for_dialect(
                &users_schema,
                Mode::Read,
                crate::SqlDialectKind::Postgres,
            )
        else {
            panic!("expected Postgres Read LarkGrammar");
        };
        let payload = serde_json::json!([
            {
                "lark": mysql_read_lark,
                "valid": [
                    "SELECT id, CAST(id AS SIGNED), CAST(id AS UNSIGNED), CAST(id AS CHAR) FROM users;",
                    "SELECT COUNT(*), COUNT(DISTINCT id), SUM(id), COALESCE(name, 'x'), SUBSTR(name, 1, 3), REPLACE(name, 'a', 'b'), ROUND(id, 1) FROM users;",
                    "SELECT u.id FROM users AS u;",
                    "WITH cte_u AS (SELECT id FROM users) SELECT cte_u.id FROM cte_u;"
                ],
                "invalid": [
                    "SELECT id FROM USERS;",
                    "SELECT CAST(id AS TEXT) FROM users;",
                    "SELECT CAST(id AS SIGNED INTEGER) FROM users;",
                    "SELECT CAST(id AS UNSIGNED INTEGER) FROM users;",
                    "SELECT ABS() FROM users;",
                    "SELECT SUM(*) FROM users;",
                    "SELECT COALESCE(id) FROM users;",
                    "SELECT TRIM(name, ' ') FROM users;",
                    "SELECT ROUND(id, 1, 2) FROM users;"
                ]
            },
            {
                "lark": pg_read_lark,
                "valid": [
                    "SELECT id, CAST(id AS TEXT), CAST(id AS INTEGER) FROM USERS;",
                    "WITH cte_u AS (SELECT id FROM users) SELECT * FROM cte_u;"
                ],
                "invalid": [
                    "SELECT CAST(id AS SIGNED) FROM users;"
                ]
            }
        ]);
        let py = r#"
import json, sys, llguidance
tok = llguidance.LLTokenizer("byte")
for item in json.load(sys.stdin):
    g = llguidance.grammar_from("lark", item["lark"])
    for s in item["valid"]:
        m = llguidance.LLMatcher(tok, g)
        assert all(m.consume_token(tid) for tid in tok.tokenize_str(s)), f"rejected valid {s!r}: {m.get_error()}"
        assert m.is_accepting() or (m.is_stopped() and m.stop_reason() == "NoExtension"), f"not accepting {s!r}"
    for s in item["invalid"]:
        m = llguidance.LLMatcher(tok, g)
        ok_all = all(m.consume_token(tid) for tid in tok.tokenize_str(s))
        assert not (ok_all and (m.is_accepting() or (m.is_stopped() and m.stop_reason() == "NoExtension"))), f"accepted invalid {s!r}"
"#;
        let mut child = Command::new(&python_bin)
            .args(["-c", py])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&payload).unwrap())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "llguidance Wave 6 dialect check failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 3. Alias shadowing, non-recursive CTE lexical scope, WHERE/HAVING alias ban, tableless SELECT, VALUES col refs, and UPSERT rejection:
    for dialect in crate::SqlDialectKind::ALL {
        // Non-recursive CTE `WITH users AS (SELECT id FROM users)` resolves physical `users`:
        validate_completed_sql_against_schemas_for_dialect(
            dialect,
            "WITH users AS (SELECT id FROM users) SELECT id FROM users;",
            &users_schema,
        )
        .unwrap();

        for bad_sql in [
            "SELECT users.id FROM users AS u;",
            "SELECT users.* FROM users AS u;",
            "WITH users AS (SELECT bogus_col FROM users) SELECT * FROM users;",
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
            crate::SqlDialectKind::Sqlite => assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, fwd_cte, &users_schema)
                    .is_ok()
            ),
            crate::SqlDialectKind::Postgres | crate::SqlDialectKind::MySql => assert!(
                validate_completed_sql_against_schemas_for_dialect(dialect, fwd_cte, &users_schema)
                    .is_err()
            ),
        }
    }
    assert!(validate_completed_sql_against_schemas_for_dialect(
        crate::SqlDialectKind::Postgres,
        "INSERT INTO users (id, name) VALUES (1, 'Ada') ON CONFLICT (id) DO UPDATE SET name = 'Ada';",
        &users_schema,
    )
    .is_err());
    assert!(validate_completed_sql_against_schemas_for_dialect(
        crate::SqlDialectKind::MySql,
        "INSERT INTO users (id, name) VALUES (1, 'Ada') ON DUPLICATE KEY UPDATE name = 'Ada';",
        &users_schema,
    )
    .is_err());
}
