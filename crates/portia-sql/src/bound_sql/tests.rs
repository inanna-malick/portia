//! Unit and property tests for single-pass [`bind_sql_for_dialect`] across all 3 dialects.

use std::collections::BTreeSet;

use portia_core::{ColumnSchema, TableSchema};
use proptest::prelude::*;

use crate::backend::SqlDialectKind;
use crate::TableName;

use super::{
    bind_sql_for_dialect, BoundSqlStatement, NormalizedProbeCommand, QualifiedTableRef,
    SqlBindError, SqlObjectNameError, SqlWriteOp, WriteScopeProbe,
};

fn sample_schemas() -> Vec<TableSchema> {
    let col = |name: &str| {
        ColumnSchema::new(
            name,
            portia_core::normalize_sql_type_name("INTEGER"),
            if name == "id" {
                portia_core::ColumnConstraint::PrimaryKey
            } else {
                portia_core::ColumnConstraint::NotNull
            },
        )
    };
    vec![
        TableSchema::new("orders", vec![col("id"), col("customer_id"), col("amount")]),
        TableSchema::new("Items", vec![col("id"), col("order_id"), col("qty")]),
        TableSchema::new("items", vec![col("id"), col("legacy_code")]),
    ]
}

#[test]
fn single_pass_binder_unifies_probe_read_write_and_cte_reachability() {
    let sc = sample_schemas();

    assert_eq!(
        bind_sql_for_dialect("/* comment */ SHOW TABLES;", SqlDialectKind::Postgres, Some(&sc))
            .unwrap(),
        BoundSqlStatement::Probe(NormalizedProbeCommand::ShowTables)
    );
    assert_eq!(
        bind_sql_for_dialect("PRAGMA table_info(orders);", SqlDialectKind::Sqlite, None),
        Err(SqlBindError::PragmaDenied)
    );

    // Unused CTE is schema-validated during the single walk, yet excluded from transitive provenance!
    let BoundSqlStatement::Read(read_unused) = bind_sql_for_dialect(
        "WITH unused AS (SELECT id FROM \"Items\") SELECT id FROM orders;",
        SqlDialectKind::Postgres,
        Some(&sc),
    )
    .unwrap() else {
        panic!("expected Read");
    };
    assert_eq!(
        read_unused.referenced_table_strings(SqlDialectKind::Postgres),
        BTreeSet::from(["orders".to_string()])
    );
    assert!(bind_sql_for_dialect(
        "WITH unused AS (SELECT ghost_col FROM \"Items\") SELECT id FROM orders;",
        SqlDialectKind::Postgres,
        Some(&sc),
    )
    .is_err());

    // Forward sibling CTE: legal on SQLite, lexical-error on Postgres & MySQL when `c2` is not a table.
    let fwd_cte = "WITH c1 AS (SELECT id FROM c2), c2 AS (SELECT id FROM orders) SELECT * FROM c1;";
    assert!(bind_sql_for_dialect(fwd_cte, SqlDialectKind::Sqlite, Some(&sc)).is_ok());
    assert!(bind_sql_for_dialect(fwd_cte, SqlDialectKind::Postgres, Some(&sc)).is_err());
    assert!(bind_sql_for_dialect(fwd_cte, SqlDialectKind::MySql, Some(&sc)).is_err());

    // Write scope probes + sqlite_* write guard strictly on SQLite:
    let BoundSqlStatement::Write(upd) = bind_sql_for_dialect(
        "UPDATE orders AS o SET amount = 42 WHERE o.id = 7;",
        SqlDialectKind::Postgres,
        Some(&sc),
    )
    .unwrap() else {
        panic!("expected Write");
    };
    assert_eq!(upd.op, SqlWriteOp::Update);
    assert_eq!(
        upd.target,
        QualifiedTableRef { schema: None, table: "orders".to_string() }
    );
    assert_eq!(
        upd.scope_probe,
        WriteScopeProbe::SingleTableWhere {
            alias: Some("o".to_string()),
            where_sql: Some("o.id = 7".to_string()),
        }
    );
    assert_eq!(
        bind_sql_for_dialect("DELETE FROM sqlite_audit;", SqlDialectKind::Sqlite, None),
        Err(SqlBindError::ObjectName(SqlObjectNameError::SystemTableNotWritable(
            "sqlite_audit".to_string()
        )))
    );
    assert!(bind_sql_for_dialect("DELETE FROM sqlite_audit;", SqlDialectKind::Postgres, None).is_ok());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_single_pass_binder_preserves_unused_cte_exclusion_across_dialects(
        dialect_idx in 0usize..3,
        include_used_cte in any::<bool>(),
        amount_lit in 1i64..10_000,
    ) {
        let dialect = SqlDialectKind::ALL[dialect_idx];
        let sc = sample_schemas();
        let sql = if include_used_cte {
            format!(
                "WITH unused_cte AS (SELECT id FROM \"Items\"), used_cte AS (SELECT id FROM orders WHERE amount > {amount_lit}) SELECT * FROM used_cte;"
            )
        } else {
            format!(
                "WITH unused_cte AS (SELECT id FROM \"Items\") SELECT id FROM orders WHERE amount = {amount_lit};"
            )
        };
        let BoundSqlStatement::Read(bound) = bind_sql_for_dialect(&sql, dialect, Some(&sc)).unwrap() else {
            panic!("expected BoundSqlStatement::Read");
        };
        prop_assert_eq!(
            bound.referenced_tables,
            BTreeSet::from([TableName::for_dialect("orders", dialect)])
        );
    }
}
