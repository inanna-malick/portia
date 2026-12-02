use super::{DbProjectionOp, OperationalSqlWorld, ReceiptEvidence, ReceiptHistory, Tracer};
use std::fmt::Write;

/// Authored physical identifiers for the registry, ledger, and service vocabularies.
pub(super) fn identifiers(role: &str) -> Option<[[&'static str; 3]; 2]> {
    Some(match role {
        "bins" => [["cargo_platforms", "goods_docks", "unload_stands"], ["unloading_bays", "intake_stations", "receiving_locations"]],
        "bin" => [["platform_id", "goods_dock_no", "unload_stand_code"], ["unloading_bay_id", "intake_station_no", "location_ref"]],
        "label" => [["platform_name", "dock_description", "stand_caption"], ["bay_title", "intake_caption", "receiving_label"]],
        "orders" => [["cargo_papers", "goods_requisitions", "consignment_advices"], ["inbound_manifests", "purchase_dockets", "delivery_advices"]],
        "order_id" => [["cargo_paper_id", "requisition_no", "consignment_advice_code"], ["manifest_id", "docket_no", "advice_ref"]],
        "sku" => [["paper_article", "goods_sku", "consignment_item"], ["manifest_sku", "article_code", "advised_sku"]],
        "expected_units" => [["paper_quantity", "requested_pieces", "advised_pieces"], ["manifested_qty", "ordered_qty", "advised_qty"]],
        "receipts" => [["platform_tallies", "dock_landings", "unloading_slips"], ["unloading_tickets", "intake_entries", "received_loads"]],
        "receipt" => [["platform_tally_id", "landing_no", "unloading_slip_code"], ["unloading_ticket_id", "intake_entry_no", "received_load_ref"]],
        "movements" => [["cargo_stock_moves", "goods_postings", "consignment_entries"], ["stock_postings", "warehouse_transfers", "putaway_journal"]],
        "movement" => [["stock_move_id", "goods_posting_no", "consignment_entry_code"], ["stock_post_id", "transfer_line_no", "putaway_ref"]],
        "shift" => [["platform_watch", "dock_rota", "unloading_watch"], ["warehouse_shift", "receiving_rotation", "unloading_period"]],
        "units" => [["tallied_pieces", "landed_pieces", "consignment_pieces"], ["stock_qty", "transfer_qty", "load_qty"]],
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

/// SQLite's two UNIQUE conflict policies silently skip a colliding INSERT or
/// UPDATE. PostgreSQL keeps the physical keys and skips exactly those rows in a
/// BEFORE trigger. The statement lock serializes competing writers to this one
/// world's movements before any row is tested.
pub(in super::super) fn postgres_triggers(world: &OperationalSqlWorld) -> String {
    let t = Tracer::from_world(world);
    let table = t.name("movements");
    let movement = t.name("movement");
    let receipt = t.name("receipt");
    let order = t.name("order_id");
    let bin = t.name("bin");
    let shift = t.name("shift");
    let units = t.name("units");
    format!("CREATE FUNCTION serialize_movement_writes() RETURNS trigger LANGUAGE plpgsql AS $lock$
BEGIN
    PERFORM pg_advisory_xact_lock(TG_RELID::bigint);
    RETURN NULL;
END;
$lock$;
CREATE TRIGGER serialize_movement_writes BEFORE INSERT OR UPDATE ON {table}
    FOR EACH STATEMENT EXECUTE FUNCTION serialize_movement_writes();

CREATE FUNCTION ignore_duplicate_movement() RETURNS trigger LANGUAGE plpgsql AS $ignore$
BEGIN
    -- SQLite checks NOT NULL and CHECK before applying its UNIQUE conflict policy.
    IF NEW.{movement} IS NULL OR NEW.{order} IS NULL OR NEW.{bin} IS NULL OR
       NEW.{shift} IS NULL OR NEW.{units} IS NULL OR NEW.{units} <= 0 THEN
        RETURN NEW;
    END IF;
    IF EXISTS (SELECT 1 FROM {table} AS stored
               WHERE (stored.{movement} = NEW.{movement} OR stored.{receipt} = NEW.{receipt})
                 AND (TG_OP = 'INSERT' OR stored.{movement} <> OLD.{movement})) THEN
        RETURN NULL;
    END IF;
    RETURN NEW;
END;
$ignore$;
CREATE TRIGGER ignore_duplicate_movement BEFORE INSERT OR UPDATE ON {table}
    FOR EACH ROW EXECUTE FUNCTION ignore_duplicate_movement();")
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
