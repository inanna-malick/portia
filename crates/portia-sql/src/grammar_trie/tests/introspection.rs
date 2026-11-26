use crate::backend::SqlxMultiDbBackend;

use super::{inspect_all_table_schemas, inspect_table_schema};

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
