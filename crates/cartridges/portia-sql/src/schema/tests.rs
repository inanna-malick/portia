use super::*;

#[test]
fn schema_primitives_roundtrip() {
    let live_col = ColumnSchema::new(
        "poster_altitude_m",
        CanonicalSqlType::Integer,
        ColumnConstraint::NotNull,
    );
    let decoy_col = ColumnSchema::new(
        "legacy_poster_altitude_m_deprecated",
        CanonicalSqlType::Integer,
        ColumnConstraint::Nullable,
    );
    assert!(!live_col.nullable());
    assert!(live_col.notnull());
    assert!(!live_col.is_primary_key());
    assert!(decoy_col.nullable());
    assert!(!decoy_col.notnull());
    assert_eq!(
        serde_json::from_str::<CanonicalSqlType>("\"VARCHAR(64)\"").unwrap(),
        CanonicalSqlType::Text
    );
    assert_eq!(
        serde_json::to_string(&CanonicalSqlType::Integer).unwrap(),
        "\"INTEGER\""
    );
    let schema = TableSchema::new("alpine_levain_campaigns", vec![live_col, decoy_col])
        .with_foreign_keys(vec![ForeignKeyEdge {
            child_table: "alpine_poster_links".to_string(),
            constraint_id: None,
            column_order: 0,
            child_fk_column: "campaign_id".to_string(),
            parent_table: "alpine_levain_campaigns".to_string(),
            parent_pk_column: "campaign_id".to_string(),
            on_delete: ForeignKeyDeleteRule::Restrict,
        }]);
    assert_eq!(
        schema.column_names(),
        ["poster_altitude_m", "legacy_poster_altitude_m_deprecated"]
    );
}
