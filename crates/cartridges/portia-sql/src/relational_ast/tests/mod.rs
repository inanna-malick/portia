//! Schema introspection and compositional predicate rendering.

mod roundtrip;

use std::collections::BTreeSet;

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
        vec![ForeignKeyEdge { constraint_id: Some("0".into()), ..ForeignKeyEdge::new(
            "alpine_poster_links",
            "campaign_id",
            "alpine_levain_campaigns",
            "campaign_id",
            crate::schema::ForeignKeyDeleteRule::Cascade,
        ) }]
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
    use crate::schema::ForeignKeyDeleteRule;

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

    let converted = crate::schema::ForeignKeyEdge::from(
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
fn compositional_sql_predicate_renders_and_references_columns() {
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

    assert_eq!(
        pred.referenced_columns(),
        BTreeSet::from([
            "poster_altitude_m".to_string(),
            "review_status".to_string(),
            "glacier_clamp".to_string(),
            "condition_note".to_string(),
        ])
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
        crate::schema::ForeignKeyDeleteRule::NoAction,
    ));
    assert_eq!(fk_graph.fk_subtree_depth("alpine_levain_campaigns"), 2);
}
