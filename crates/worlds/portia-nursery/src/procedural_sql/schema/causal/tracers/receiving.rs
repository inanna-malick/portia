use super::{DbProjectionOp, ReceiptEvidence, ReceiptHistory, Tracer};
use std::fmt::Write;

/// Authored physical identifiers for the registry, ledger, and service vocabularies.
pub(super) fn identifiers(role: &str) -> Option<[&'static str; 3]> {
    Some(match role {
        "bins" => ["unloading_bays", "intake_stations", "receiving_locations"],
        "bin" => ["unloading_bay_id", "intake_station_no", "location_ref"],
        "label" => ["bay_title", "intake_caption", "receiving_label"],
        "orders" => ["inbound_manifests", "purchase_dockets", "delivery_advices"],
        "order_id" => ["manifest_id", "docket_no", "advice_ref"],
        "sku" => ["manifest_sku", "article_code", "advised_sku"],
        "expected_units" => ["manifested_qty", "ordered_qty", "advised_qty"],
        "receipts" => ["unloading_tickets", "intake_entries", "received_loads"],
        "receipt" => ["unloading_ticket_id", "intake_entry_no", "received_load_ref"],
        "movements" => ["stock_postings", "warehouse_transfers", "putaway_journal"],
        "movement" => ["stock_post_id", "transfer_line_no", "putaway_ref"],
        "shift" => ["warehouse_shift", "receiving_rotation", "unloading_period"],
        "units" => ["stock_qty", "transfer_qty", "load_qty"],
        _ => return None,
    })
}

pub(super) fn ddl(t: &Tracer) -> String {
    t.sql("CREATE TABLE $bins ($bin INTEGER PRIMARY KEY, $label TEXT NOT NULL);
CREATE TABLE $orders ($order_id INTEGER PRIMARY KEY, $sku TEXT NOT NULL, $expected_units INTEGER NOT NULL);
CREATE TABLE $receipts ($receipt INTEGER PRIMARY KEY, $order_id INTEGER NOT NULL REFERENCES $orders($order_id), $bin INTEGER NOT NULL REFERENCES $bins($bin), $shift INTEGER NOT NULL, $units INTEGER NOT NULL CHECK($units>0));
CREATE TABLE $movements ($movement INTEGER PRIMARY KEY ON CONFLICT IGNORE, $receipt INTEGER UNIQUE ON CONFLICT IGNORE REFERENCES $receipts($receipt), $order_id INTEGER NOT NULL REFERENCES $orders($order_id), $bin INTEGER NOT NULL REFERENCES $bins($bin), $shift INTEGER NOT NULL, $units INTEGER NOT NULL CHECK($units>0));
")
}

pub(super) fn seed(t: &Tracer, history: ReceiptHistory) -> String {
    let DbProjectionOp::Receiving { evidence } = t.projection else {
        unreachable!()
    };
    let mut sql = String::new();
    let bin = t.site;
    let peer = t.peer();
    let target_order = t.tag;
    let n = t.rows;
    writeln!(
        sql,
        "INSERT INTO $bins VALUES ({bin},'Bay {bin}'),({peer},'Bay {peer}');"
    )
    .unwrap();
    for i in 1..n {
        // An unrelated five-unit SKU enters the same bay on the same shift.
        let other_sku_same_shift = i == n - 2;
        let units = if other_sku_same_shift {
            5
        } else {
            1 + (u32::from(i) + t.tag) % 40
        };
        // Same order on a different shift; a retry must not count this movement.
        let order_id = if i == n - 1 {
            target_order
        } else {
            u32::from(i)
        };
        let sku = if i == n - 1 {
            format!("PAL-{target_order}")
        } else {
            format!("CARGO-{}-{i}", t.tag)
        };
        let expected = if i == n - 1 { 24 } else { units };
        writeln!(
            sql,
            "INSERT INTO $orders VALUES ({order_id},'{sku}',{expected});"
        )
        .unwrap();
        let shift = if i == n - 1 { 6 } else { 7 };
        let dest = if i == n - 1 || other_sku_same_shift {
            bin
        } else {
            peer
        };
        writeln!(
            sql,
            "INSERT INTO $receipts VALUES ({i},{order_id},{dest},{shift},{units});"
        )
        .unwrap();
        writeln!(
            sql,
            "INSERT INTO $movements VALUES ({i},{i},{order_id},{dest},{shift},{units});"
        )
        .unwrap();
    }
    for receipt in [t.receipt_a(), t.receipt_b()] {
        writeln!(
            sql,
            "INSERT INTO $receipts VALUES ({receipt},{target_order},{bin},7,12);"
        )
        .unwrap();
    }
    let link = if matches!(
        evidence,
        ReceiptEvidence::LinkedPosted | ReceiptEvidence::LinkedMissing
    ) {
        history.receipt.to_string()
    } else {
        "NULL".to_owned()
    };
    writeln!(
        sql,
        "INSERT INTO $movements VALUES ({},{link},{target_order},{bin},7,12);",
        t.movement()
    )
    .unwrap();
    t.sql(&sql)
}
