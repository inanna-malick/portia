//! Direct `LiveSqlSessionDriver` PostgreSQL 17 integration suite verifying `ON DELETE CASCADE`
//! table-version tracking, mixed-case `"Items"` + lowercase `items` coexistence, reserved
//! `"order"` identifiers without quote pollution, and non-recursive CTE shadow attribution.

mod pg_support;

use pg_support::PostgresTestCluster;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;

#[test]
fn live_postgres_17_driver_cascade_mixed_case_identifiers_and_cte_shadow() {
    let Some(cluster) = PostgresTestCluster::try_start() else {
        eprintln!("SKIP live_postgres_driver_suite: `initdb`/`pg_ctl` not on PATH");
        return;
    };
    let pg_url = cluster.url_with_secret("driver_secret_pw");

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let pool = PgPoolOptions::new()
            .max_connections(2)
            .connect(&pg_url)
            .await
            .unwrap();
        sqlx::raw_sql(
            "CREATE TABLE bgp_routers (router_id SERIAL PRIMARY KEY, hostname TEXT NOT NULL, asn INT8 NOT NULL);
             CREATE TABLE bgp_flap_events (
                flap_id SERIAL PRIMARY KEY,
                router_id INTEGER NOT NULL REFERENCES bgp_routers(router_id) ON DELETE CASCADE,
                mitigation_note TEXT NOT NULL
             );
             INSERT INTO bgp_routers VALUES (1, 'edge-nrt-01', 65101), (2, 'edge-fra-02', 65102);
             INSERT INTO bgp_flap_events VALUES (10, 1, 'drained'), (20, 2, 'active');",
        )
        .execute(&pool)
        .await
        .unwrap();
        pool.close().await;
    });

    // 1. `ON DELETE CASCADE` advances BOTH parent & child `table_versions` and marks child
    //    `bgp_flap_events` as touched. Each observed mutation target needs its own verification.
    let mut direct_pg = portia_cli::LiveSqlSessionDriver::open_connection(
        &pg_url,
        false,
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .expect("open direct LiveSqlSessionDriver on PostgreSQL");
    assert!(direct_pg.execute_turn(portia_core::Mode::Probe, "DESCRIBE bgp_routers, bgp_flap_events;", |_| unreachable!()).ok);
    // Verify out-of-context WriteSqlConfirm revise and separate yolo session on live PostgreSQL 17:
    let rev_obs = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "DELETE FROM bgp_routers WHERE router_id = 1;",
        |_| Ok(portia_core::SessionInterruptReply::ReviseWrite {operator_note:"verify cascade target before deleting router 1".into()}),
    );
    assert!(rev_obs.ok);
    assert_eq!(rev_obs.rows_affected, 0);
    let mut direct_pg = portia_cli::LiveSqlSessionDriver::open_connection(
        &pg_url, false, portia_core::SessionWritePolicy::YoloWrites,
    ).expect("open yolo LiveSqlSessionDriver on PostgreSQL");
    assert!(direct_pg.execute_turn(portia_core::Mode::Probe, "DESCRIBE bgp_routers, bgp_flap_events;", |_| unreachable!()).ok);
    let routers_key =
        portia_cli::TableName::for_dialect("bgp_routers", portia_sql::SqlDialectKind::Postgres);
    let flaps_key =
        portia_cli::TableName::for_dialect("bgp_flap_events", portia_sql::SqlDialectKind::Postgres);
    let cascade_obs = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "DELETE FROM bgp_routers WHERE router_id = 1;",
        |_| unreachable!("DELETE on bgp_routers requires no confirmation"),
    );
    assert!(
        cascade_obs.ok,
        "expected cascade DELETE to commit: {:?}",
        cascade_obs.error
    );
    assert_eq!(cascade_obs.rows_affected, 2);
    assert_eq!(cascade_obs.table_versions.get(&routers_key), Some(&1));
    assert_eq!(cascade_obs.table_versions.get(&flaps_key), Some(&1));

    let child_verify = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "SELECT flap_id FROM bgp_flap_events WHERE router_id = 1;",
        |_| unreachable!(),
    );
    assert!(
        child_verify.ok,
        "verification read failed: {:?}",
        child_verify.error
    );
    assert_eq!(
        child_verify.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );
    assert!(child_verify.rows.is_empty());
    assert!(direct_pg.has_unverified_writes());
    let target_read = direct_pg.execute_turn(portia_core::Mode::Read,
        "SELECT router_id FROM bgp_routers WHERE router_id = 1;", |_| unreachable!());
    assert!(target_read.ok && target_read.rows.is_empty());
    assert_eq!(target_read.operation, Some(portia_cli::driver::ObservationOperation::SqlRead(
        portia_cli::driver::ReadPurpose::Verification)));
    assert!(!direct_pg.has_unverified_writes());

    // 2. Mixed-case `"Items"` + lowercase `items` coexistence and reserved-keyword `"order"`
    //    `mutated_tables` without quote pollution on live PostgreSQL 17:
    direct_pg
        .execute_raw_setup(
            "CREATE TABLE \"Items\" (id INT PRIMARY KEY, upper_label TEXT NOT NULL);
             CREATE TABLE items (id INT PRIMARY KEY, lower_label TEXT NOT NULL);
             CREATE TABLE \"order\" (\"index\" INT PRIMARY KEY, status_note TEXT NOT NULL);
             INSERT INTO \"Items\" VALUES (1, 'UPPER-A');
             INSERT INTO items VALUES (1, 'lower-a');
             INSERT INTO \"order\" VALUES (7, 'queued');",
        )
        .expect("seed mixed-case Items/items and quoted order tables on PG17");
    direct_pg.clear_session_candidate_rows();

    let show_obs =
        direct_pg.execute_turn(portia_core::Mode::Probe, "SHOW TABLES;", |_| unreachable!());
    assert!(show_obs.ok, "{:?}", show_obs.error);
    let desc_lower = direct_pg.execute_turn(portia_core::Mode::Probe, "DESCRIBE items;", |_| {
        unreachable!()
    });
    assert!(desc_lower.ok, "{:?}", desc_lower.error);
    assert!(
        direct_pg
            .legal_modes()
            .unwrap()
            .as_slice()
            .contains(&portia_core::Mode::Probe),
        "probing lowercase `items` must NOT seal Mode::Probe while `\"Items\"` and `\"order\"` remain unprobed"
    );
    let desc_upper = direct_pg.execute_turn(
        portia_core::Mode::Probe,
        "DESCRIBE \"Items\";",
        |_| unreachable!(),
    );
    assert!(desc_upper.ok, "{:?}", desc_upper.error);
    let desc_order = direct_pg.execute_turn(
        portia_core::Mode::Probe,
        "DESCRIBE \"order\";",
        |_| unreachable!(),
    );
    assert!(desc_order.ok, "{:?}", desc_order.error);

    let upper_key =
        portia_cli::TableName::for_dialect("Items", portia_sql::SqlDialectKind::Postgres);
    let lower_key =
        portia_cli::TableName::for_dialect("items", portia_sql::SqlDialectKind::Postgres);
    let order_key =
        portia_cli::TableName::for_dialect("order", portia_sql::SqlDialectKind::Postgres);
    let quoted_order_ghost =
        portia_cli::TableName::for_dialect("\"order\"", portia_sql::SqlDialectKind::Postgres);

    let write_upper = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "UPDATE \"Items\" SET upper_label = 'UPPER-B' WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(write_upper.ok, "{:?}", write_upper.error);
    assert_eq!(write_upper.table_versions.get(&upper_key), Some(&1));
    assert_eq!(write_upper.table_versions.get(&lower_key), Some(&0));

    let verify_upper = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "SELECT upper_label FROM \"Items\" WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(verify_upper.ok, "{:?}", verify_upper.error);
    assert_eq!(verify_upper.rows, vec![vec![json!("UPPER-B")]]);
    assert_eq!(
        verify_upper.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );

    let write_order = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "UPDATE \"order\" SET status_note = 'shipped' WHERE \"index\" = 7;",
        |_| unreachable!(),
    );
    assert!(write_order.ok, "{:?}", write_order.error);
    assert_eq!(write_order.table_versions.get(&order_key), Some(&1));
    assert!(
        !write_order.table_versions.contains_key(&quoted_order_ghost),
        "GuardedWriteOutcome.mutated_tables must not insert quoted `\"order\"` ghost key"
    );
    let verify_order = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "SELECT status_note FROM \"order\" WHERE \"index\" = 7;",
        |_| unreachable!(),
    );
    assert!(verify_order.ok, "{:?}", verify_order.error);
    assert_eq!(
        verify_order.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );

    let write_lower = direct_pg.execute_turn(
        portia_core::Mode::Write,
        "UPDATE items SET lower_label = 'lower-b' WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(write_lower.ok, "{:?}", write_lower.error);
    let shadow = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "WITH items AS (SELECT id, lower_label FROM items) SELECT lower_label FROM items WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(!shadow.ok);
    assert!(shadow.error.as_deref().is_some_and(|error| error.contains("shadows physical table")), "{shadow:?}");
    let verify_cte = direct_pg.execute_turn(
        portia_core::Mode::Read,
        "WITH selected_items AS (SELECT id, lower_label FROM items) SELECT lower_label FROM selected_items WHERE id = 1;",
        |_| unreachable!(),
    );
    assert!(verify_cte.ok, "{:?}", verify_cte.error);
    assert_eq!(verify_cte.rows, vec![vec![json!("lower-b")]]);
    assert_eq!(
        verify_cte.operation,
        Some(portia_cli::driver::ObservationOperation::SqlRead(
            portia_cli::driver::ReadPurpose::Verification,
        ))
    );
}
