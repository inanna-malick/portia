//! Unit tests for [`RelationalSchemaGraph`] introspection, [`SqlPredicateAst`] catamorphisms,
//! and single-bug AST mutant diagnostics (`<= 350` LOC).

mod roundtrip;

use std::collections::{BTreeMap, BTreeSet};

use crate::backend::SqlxMultiDbBackend;

use super::*;

pub(super) fn setup_alpine_fk_connection() -> SqlxMultiDbBackend {
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "
        PRAGMA foreign_keys = ON;
        CREATE TABLE alpine_levain_campaigns (
            campaign_id INTEGER PRIMARY KEY,
            campaign_title TEXT NOT NULL,
            review_status TEXT NOT NULL,
            poster_altitude_m INTEGER NOT NULL,
            condition_note TEXT,
            access_tier TEXT NOT NULL,
            station_code TEXT NOT NULL,
            glacier_clamp TEXT NOT NULL
        );
        CREATE TABLE alpine_poster_links (
            link_id INTEGER PRIMARY KEY,
            campaign_id INTEGER NOT NULL,
            attachment_label TEXT NOT NULL,
            FOREIGN KEY (campaign_id) REFERENCES alpine_levain_campaigns(campaign_id) ON DELETE CASCADE
        );
        INSERT INTO alpine_levain_campaigns VALUES
            (101, 'ridge_poster', 'ACTIVE', 1800, NULL, 'ALLOW', 'LUNA', 'CLEAR'),
            (102, 'valley_banner', 'ACTIVE', 950, 'WEATHERED', 'ALLOW', 'LUNA', 'CLEAR'),
            (103, 'summit_beacon', 'RESERVE', 2400, 'CALIBRATED', 'ASK', 'LUNA', 'CLEAR');
        INSERT INTO alpine_poster_links VALUES
            (901, 101, 'CASCADE_SAFE_CHILD_LINK'),
            (902, 102, 'VALLEY_RIGGING_LINK');
        ",
    )
    .unwrap();
    conn
}

#[test]
fn relational_schema_graph_discovers_fk_edges_nullability_and_numeric_types() {
    let conn = setup_alpine_fk_connection();
    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();

    assert_eq!(graph.tables.len(), 2);
    assert!(graph.tables.contains_key("alpine_levain_campaigns"));
    assert!(graph.tables.contains_key("alpine_poster_links"));
    assert_eq!(
        graph.foreign_keys,
        vec![ForeignKeyEdge::new(
            "alpine_poster_links",
            "campaign_id",
            "alpine_levain_campaigns",
            "campaign_id",
            portia_core::domain::ForeignKeyDeleteRule::Cascade,
        )]
    );
    assert_eq!(
        graph.joinable_tables_for("alpine_levain_campaigns"),
        BTreeSet::from(["alpine_poster_links".to_string()])
    );
    assert!(graph.is_numeric_column("alpine_levain_campaigns", "poster_altitude_m"));
    assert!(!graph.is_numeric_column("alpine_levain_campaigns", "campaign_title"));
    assert!(graph.is_nullable_column("alpine_levain_campaigns", "condition_note"));
    assert!(!graph.is_nullable_column("alpine_levain_campaigns", "campaign_title"));
}

#[test]
fn foreign_key_delete_rules_are_observed_never_fabricated() {
    use portia_core::domain::ForeignKeyDeleteRule;

    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "
        PRAGMA foreign_keys = ON;
        CREATE TABLE parent (parent_id INTEGER PRIMARY KEY);
        CREATE TABLE child_default (
            child_id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES parent(parent_id)
        );
        CREATE TABLE child_cascade (
            child_id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES parent(parent_id) ON DELETE CASCADE
        );
        CREATE TABLE child_restrict (
            child_id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES parent(parent_id) ON DELETE RESTRICT
        );
        CREATE TABLE child_set_null (
            child_id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES parent(parent_id) ON DELETE SET NULL
        );
        ",
    )
    .unwrap();

    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    let rule_for = |child: &str| {
        graph
            .foreign_keys
            .iter()
            .find(|edge| edge.child_table == child)
            .map(|edge| edge.on_delete)
            .unwrap_or_else(|| panic!("no FK edge for {child}"))
    };
    assert_eq!(rule_for("child_default"), ForeignKeyDeleteRule::NoAction);
    assert_eq!(rule_for("child_cascade"), ForeignKeyDeleteRule::Cascade);
    assert_eq!(rule_for("child_restrict"), ForeignKeyDeleteRule::Restrict);
    assert_eq!(rule_for("child_set_null"), ForeignKeyDeleteRule::SetNull);

    let converted = portia_core::domain::ForeignKeyEdge::from(
        graph
            .foreign_keys
            .iter()
            .find(|edge| edge.child_table == "child_restrict")
            .expect("restrict edge"),
    );
    assert_eq!(converted.on_delete, ForeignKeyDeleteRule::Restrict);
    assert!(!converted.on_delete.as_sql_str().contains("CASCADE"));
}

#[test]
fn compositional_sql_predicate_edsl_runs_all_four_collapse_frames_algebras() {
    let conn = setup_alpine_fk_connection();
    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();

    let pred = col("poster_altitude_m").ge(1500)
        & col("review_status").eq_str("ACTIVE")
        & !col("glacier_clamp").eq_str("LOCKED")
        & col("condition_note").is_null();

    assert_eq!(
        pred.render_sql(),
        "poster_altitude_m >= 1500 AND review_status = 'ACTIVE' AND NOT (glacier_clamp = 'LOCKED') AND condition_note IS NULL"
    );

    let disjunctive_inside_and = (col("review_status").eq_str("ACTIVE")
        | col("review_status").eq_str("RESERVE"))
        & col("poster_altitude_m").ge(1000);
    assert_eq!(
        disjunctive_inside_and.render_sql(),
        "(review_status = 'ACTIVE' OR review_status = 'RESERVE') AND poster_altitude_m >= 1000"
    );

    let cols = pred
        .validate_against_graph(&graph, "alpine_levain_campaigns")
        .expect("valid predicate over alpine_levain_campaigns");
    assert_eq!(
        cols,
        BTreeSet::from([
            "poster_altitude_m".to_string(),
            "review_status".to_string(),
            "glacier_clamp".to_string(),
            "condition_note".to_string(),
        ])
    );
    assert_eq!(pred.referenced_columns(), cols);

    assert_eq!(
        col("non_existent_column")
            .eq_int(42)
            .validate_against_graph(&graph, "alpine_levain_campaigns"),
        Err(SqlTypeError::UnknownColumn {
            table: "alpine_levain_campaigns".to_string(),
            column: "non_existent_column".to_string(),
        })
    );
    assert_eq!(
        col("campaign_title")
            .ge(100)
            .validate_against_graph(&graph, "alpine_levain_campaigns"),
        Err(SqlTypeError::NonNumericRangeComparison {
            table: "alpine_levain_campaigns".to_string(),
            column: "campaign_title".to_string(),
            col_type: "TEXT".to_string(),
            op: ">=".to_string(),
        })
    );
    assert_eq!(
        col("campaign_title")
            .is_null()
            .validate_against_graph(&graph, "alpine_levain_campaigns"),
        Err(SqlTypeError::NonNullableColumnNullCheck {
            table: "alpine_levain_campaigns".to_string(),
            column: "campaign_title".to_string(),
        })
    );

    let row_101 = BTreeMap::from([
        ("campaign_id".to_string(), serde_json::json!(101)),
        ("poster_altitude_m".to_string(), serde_json::json!(1800)),
        ("review_status".to_string(), serde_json::json!("ACTIVE")),
        ("glacier_clamp".to_string(), serde_json::json!("CLEAR")),
        ("condition_note".to_string(), serde_json::Value::Null),
    ]);
    let row_102 = BTreeMap::from([
        ("campaign_id".to_string(), serde_json::json!(102)),
        ("poster_altitude_m".to_string(), serde_json::json!(1500)),
        ("review_status".to_string(), serde_json::json!("ACTIVE")),
        ("glacier_clamp".to_string(), serde_json::json!("CLEAR")),
        ("condition_note".to_string(), serde_json::json!("WEATHERED")),
    ]);
    let row_103 = BTreeMap::from([
        ("campaign_id".to_string(), serde_json::json!(103)),
        ("poster_altitude_m".to_string(), serde_json::json!(1500)),
        ("review_status".to_string(), serde_json::json!("RESERVE")),
        ("glacier_clamp".to_string(), serde_json::json!("CLEAR")),
        ("condition_note".to_string(), serde_json::Value::Null),
    ]);
    assert!(pred.evaluate_row(&row_101));
    assert!(!pred.evaluate_row(&row_102));
    assert!(!pred.evaluate_row(&row_103));

    let target_filter = col("poster_altitude_m").ge(1500) & col("condition_note").is_null();
    let mutants = target_filter.single_bug_mutants();
    let mutant_names: BTreeSet<String> = mutants.iter().map(|(n, _)| n.clone()).collect();
    for expected in [
        "dropped_left_conjunct",
        "dropped_right_conjunct",
        "and_to_or",
        "exclusive_boundary",
        "negated_null_check",
    ] {
        assert!(mutant_names.contains(expected));
    }

    let sample_rows = vec![row_101, row_102, row_103];
    let bug_exclusive = col("poster_altitude_m").gt(1500) & col("condition_note").is_null();
    assert_eq!(
        target_filter.diagnose_single_bug_mutant(&bug_exclusive, &sample_rows),
        Some(MutantMatchDiagnosis {
            mutant_name: "exclusive_boundary".to_string(),
            mutant_sql: "poster_altitude_m > 1500 AND condition_note IS NULL".to_string(),
            match_basis: MutantMatchBasis::ExactNormalizedAst,
        })
    );
    let sample_equiv_candidate =
        col("poster_altitude_m").ge(1600) & col("condition_note").is_null();
    assert_eq!(
        target_filter.diagnose_single_bug_mutant(&sample_equiv_candidate, &[]),
        None
    );
    assert_eq!(
        target_filter.diagnose_single_bug_mutant(&sample_equiv_candidate, &sample_rows),
        Some(MutantMatchDiagnosis {
            mutant_name: "exclusive_boundary".to_string(),
            mutant_sql: "poster_altitude_m > 1500 AND condition_note IS NULL".to_string(),
            match_basis: MutantMatchBasis::SampleRowEquivalence {
                sample_row_count: 3,
            },
        })
    );
}

#[test]
fn relational_schema_graph_records_skipped_checks_and_fk_subtrees() {
    let conn = SqlxMultiDbBackend::open_in_memory().unwrap();
    conn.execute_raw_setup(
        "
        CREATE TABLE cryo_ballast_reservoirs (
            reservoir_id INTEGER PRIMARY KEY,
            cell_code TEXT NOT NULL CHECK (cell_code LIKE 'CELL-%'),
            reserve_liters INTEGER NOT NULL CHECK (reserve_liters >= 0),
            CONSTRAINT chk_code_len CHECK (length(cell_code) >= 6),
            CONSTRAINT chk_cap CHECK (reserve_liters <= 5000 AND cell_code != 'DECOMMISSIONED')
        );
        ",
    )
    .unwrap();

    let graph = RelationalSchemaGraph::inspect_from_connection(&conn).unwrap();
    let imported = graph.check_constraints_for("cryo_ballast_reservoirs");
    assert_eq!(imported.len(), 2);
    assert_eq!(imported[0], col("reserve_liters").ge(0));
    assert_eq!(
        imported[1],
        col("reserve_liters").le(5000) & col("cell_code").ne_str("DECOMMISSIONED")
    );
    assert_eq!(graph.skipped_checks_for("cryo_ballast_reservoirs").len(), 2);

    let fk_conn = setup_alpine_fk_connection();
    let mut fk_graph = RelationalSchemaGraph::inspect_from_connection(&fk_conn).unwrap();
    let tree = fk_graph.fk_reachable_subtree("alpine_levain_campaigns");
    assert_eq!(tree.label, "alpine_levain_campaigns");
    assert_eq!(tree.children.len(), 1);
    assert_eq!(fk_graph.fk_subtree_depth("alpine_levain_campaigns"), 2);
    fk_graph.foreign_keys.push(ForeignKeyEdge::new(
        "alpine_levain_campaigns",
        "campaign_id",
        "alpine_poster_links",
        "campaign_id",
        portia_core::domain::ForeignKeyDeleteRule::NoAction,
    ));
    assert_eq!(fk_graph.fk_subtree_depth("alpine_levain_campaigns"), 2);
}
