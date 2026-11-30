use super::*;

#[test]
fn table_row_count_preserves_provenance_and_reads_old_schema_json() {
    use serde_json::json;
    let schema = TableSchema::new("t", vec![]);
    for (count, encoded, token) in [
        (TableRowCount::Unknown, json!({"kind":"unknown"}), "?"),
        (TableRowCount::Exact(0), json!({"kind":"exact","value":0}), "0"),
        (TableRowCount::Estimate(0), json!({"kind":"estimate","value":0}), "~0"),
        (TableRowCount::AtLeast(u64::MAX), json!({"kind":"at_least","value":u64::MAX}), ">=18446744073709551615"),
    ] {
        let table = schema.clone().with_row_count(count);
        let serialized = serde_json::to_value(&table).unwrap();
        assert_eq!(serialized["row_count"], encoded);
        assert_eq!(serde_json::from_value::<TableSchema>(serialized).unwrap(), table);
        assert_eq!(count.to_string(), token);
        assert_eq!(TableRowCount::from_wire_token(token), Some(count));
    }
    let mut old = json!({"table_name":"t","columns":[]});
    assert_eq!(serde_json::from_value::<TableSchema>(old.clone()).unwrap().row_count, TableRowCount::Unknown);
    for n in [0, 42, 100_000, u64::MAX] {
        old["row_count"] = json!(n);
        assert_eq!(serde_json::from_value::<TableSchema>(old.clone()).unwrap().row_count, TableRowCount::Unknown);
    }
    for invalid in ["", "??", "~", ">=-1", "01", "+1", ">= 1", "~00", "18446744073709551616"] {
        assert!(TableRowCount::from_wire_token(invalid).is_none(), "{invalid}");
    }
}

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
