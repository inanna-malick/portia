use super::*;
use portia_sql::{DbTarget, SqlQueryBudget, SqlxMultiDbBackend};

fn database(t: &Tracer, seed: &str) -> SqlxMultiDbBackend {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
    db.execute_raw_setup(&format!("PRAGMA foreign_keys=ON;{}{}", t.ddl(), seed))
        .unwrap();
    assert!(db
        .query_readonly(
            "SELECT * FROM pragma_foreign_key_check",
            SqlQueryBudget::default(),
            None
        )
        .is_ok_and(|r| r.rows.is_empty()));
    db
}

fn first_page(db: &SqlxMultiDbBackend, t: &Tracer, tab: &str) -> Vec<Vec<serde_json::Value>> {
    db.query_readonly(
        &format!("SELECT * FROM {} ORDER BY 1 LIMIT 50", t.name(tab)),
        SqlQueryBudget::default(),
        None,
    )
    .unwrap()
    .rows
}

#[test]
fn dispatch_coverage_and_monotone_existence_prove_bounds_without_visible_leakage() {
    for partition in [
        WorldPartition::CalibrationTrain,
        WorldPartition::HeldOutEval,
    ] {
        let mut baseline = None;
        for frontier in [
            DispatchFrontier::ShiftComplete,
            DispatchFrontier::IngestLagging,
        ] {
            for observed_miss in [false, true] {
                let t = Tracer::new(
                    partition,
                    43,
                    DbProjectionOp::Dispatch {
                        frontier,
                        observed_miss,
                    },
                    155,
                );
                t.verify_fiber().unwrap();
                let lo = t.dispatch_completion(false);
                let hi = t.dispatch_completion(true);
                assert_eq!(
                    (lo.any_miss(), hi.any_miss()),
                    (
                        observed_miss,
                        observed_miss || frontier == DispatchFrontier::IngestLagging
                    )
                );
                // The identical setup bytes name every table, FK, index and row in the projection.
                let visible = dispatch::seed(&t, lo);
                assert_eq!(visible, dispatch::seed(&t, hi));
                let db = database(&t, &visible);
                let previews: Vec<_> = ["sites", "runs", "events", "frontiers"]
                    .map(|s| first_page(&db, &t, s))
                    .into();
                if let Some(prior) = &baseline {
                    assert_eq!(prior, &previews);
                } else {
                    baseline = Some(previews);
                }
            }
        }
    }
}

#[test]
fn same_sku_receipts_conserve_stock_and_unlinked_completions_project_identically() {
    for evidence in [
        ReceiptEvidence::LinkedPosted,
        ReceiptEvidence::LinkedMissing,
        ReceiptEvidence::UnlinkedMovement,
        ReceiptEvidence::OffDatabase,
    ] {
        let state = crate::procedural_sql::CausalWorldState {
            projection: DbProjectionOp::Receiving { evidence },
            disturbances: Default::default(),
            operational_rows: 156.try_into().unwrap(),
        };
        let world = crate::procedural_sql::ProceduralSqlWorld::from_causal(WorldPartition::CalibrationTrain, 15, state);
        let t = Tracer::from_world(world.operational().unwrap());
        t.verify_fiber().unwrap();
        let a = t.receipt_completion(false);
        let b = t.receipt_completion(true);
        let unresolved = matches!(
            evidence,
            ReceiptEvidence::UnlinkedMovement | ReceiptEvidence::OffDatabase
        );
        assert_eq!(a.receipt != b.receipt, unresolved);
        let seed = receiving::seed(&t, a);
        assert_eq!(seed, receiving::seed(&t, b));
        let db = database(&t, &seed);
        let n = t.tag;
        let sql=t.sql(&format!("SELECT (SELECT SUM($units) FROM $receipts WHERE $order_id={n} AND $shift=7),(SELECT SUM($units) FROM $movements WHERE $order_id={n} AND $shift=7);"));
        assert_eq!(
            db.query_readonly(&sql, SqlQueryBudget::default(), None)
                .unwrap()
                .rows,
            vec![vec![serde_json::json!(24), serde_json::json!(12)]]
        );
        let missing = if a.receipt == t.receipt_a() {
            t.receipt_b()
        } else {
            t.receipt_a()
        };
        let insert = t.sql(&format!(
            "INSERT INTO $movements VALUES ({},{missing},{n},{},7,12);",
            t.movement() + 1, t.site
        ));
        db.execute_raw_setup(&insert).unwrap();
        db.execute_raw_setup(&insert).unwrap();
        assert_eq!(
            db.query_readonly(&sql, SqlQueryBudget::default(), None)
                .unwrap()
                .rows,
            vec![vec![serde_json::json!(24), serde_json::json!(24)]]
        );
    }
}
