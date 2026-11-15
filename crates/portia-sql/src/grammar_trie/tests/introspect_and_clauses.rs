use crate::backend::SqlxMultiDbBackend;

use super::{col_new, sample_bgp_schema, *};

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
        ("tier_code", "TEXT", false),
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
    let pop = TableSchema::new("pop_facilities", vec![col_new("pop_code", "TEXT", true)]);
    let schemas = vec![bgp, bgp_arch, pop];

    let undelimited = inspect_top_level_sql_clauses("SELECT * FROM bgp_incidents", &schemas);
    assert_eq!(undelimited.statement_keyword, Some(SqlStatementVerb::Select));
    assert_eq!(undelimited.quote_balance, SqlQuoteBalance::Closed);
    assert_eq!(undelimited.projection_shape, SqlSelectProjectionShape::LeadingWildcard);
    assert_eq!(undelimited.primary_table, None);

    let delimited = inspect_top_level_sql_clauses("SELECT * FROM bgp_incidents;", &schemas);
    assert_eq!(delimited.primary_table.as_deref(), Some("bgp_incidents"));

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
    assert!(!spoofed.has_group_by_clause && !spoofed.has_order_by_clause && !spoofed.has_limit_keyword);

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
