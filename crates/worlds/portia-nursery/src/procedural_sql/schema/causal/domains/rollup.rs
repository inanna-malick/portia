//! Unmarked QA, retries, voids and month-end boundaries distort a latency report.
use super::{dimensions, OperationalSqlWorld, WorldPartition};
/// A report ties the counted entity and grouping dimension to its actual minutes column.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DeliveryReport {
    ParcelTransit,
    CallbackDelivery,
}

impl DeliveryReport {
    pub(crate) fn entity_noun(self) -> &'static str {
        match self { Self::ParcelTransit => "delivered parcels", Self::CallbackDelivery => "delivered callbacks" }
    }

    pub(crate) fn group_noun(self) -> &'static str {
        match self { Self::ParcelTransit => "carrier lane", Self::CallbackDelivery => "route" }
    }

    pub(crate) fn mean_measure(self) -> &'static str {
        match self { Self::ParcelTransit => "mean parcel transit time in minutes", Self::CallbackDelivery => "mean callback delivery latency in minutes" }
    }

    fn group_columns(self) -> [&'static str; 3] {
        match self {
            Self::ParcelTransit => ["carrier_lanes", "lane_no", "lane_name"],
            Self::CallbackDelivery => ["message_routes", "route_key", "route_tag"],
        }
    }

    fn item_columns(self) -> [&'static str; 7] {
        match self {
            Self::ParcelTransit => ["parcel_transits", "parcel_no", "arrived_utc", "transit_minutes", "exception_code", "voided_utc", "exclude_test"],
            Self::CallbackDelivery => ["callback_deliveries", "delivery_key", "delivered_utc", "delivery_minutes", "resolution_code", "withdrawn_at", "synthetic_flag"],
        }
    }
}
pub(crate) struct Rollup {
    pub group: [&'static str; 3],
    pub source: [&'static str; 3],
    pub item: [&'static str; 7],
    pub period: [&'static str; 5],
    pub attempt: [&'static str; 3],
    pub slow: String,
    pub peer: String,
    pub production: &'static str,
    pub test: &'static str,
    pub report: DeliveryReport,
    pub accepted: &'static str,
    pub unsuccessful: &'static str,
    pub cancelled: &'static str,
    pub key: i64,
    pub rows: i64,
    pub base_minutes: i64,
}
pub(crate) fn names(w: &OperationalSqlWorld) -> Rollup {
    let (key, rows) = dimensions(w);
    let (
        report,
        source,
        attempt,
        a,
        b,
        production,
        test,
        accepted,
        cancelled,
        unsuccessful,
    ) = match w.partition {
        WorldPartition::CalibrationTrain => (
            DeliveryReport::ParcelTransit,
            ["booking_sources", "booking_no", "booking_origin"],
            ["scan_attempts", "scan_no", "scan_outcome"],
            "Air",
            "Rail",
            "dispatch_desk",
            "qa_booking",
            "accepted",
            "cancelled",
            "awaiting_rescan",
        ),
        WorldPartition::HeldOutEval => (
            DeliveryReport::CallbackDelivery,
            ["sender_profiles", "sender_key", "traffic_class"],
            ["delivery_attempts", "attempt_key", "delivery_result"],
            "Interactive",
            "Batch",
            "tenant",
            "load_generator",
            "confirmed",
            "withdrawn",
            "scheduled_for_retry",
        ),
    };
    let (a, b) = if w.seed & 1 == 0 { (a, b) } else { (b, a) };
    let (anodyne_a, anodyne_b) = match w.partition {
        WorldPartition::CalibrationTrain => ("fixture_lane_a", "fixture_lane_b"),
        WorldPartition::HeldOutEval => ("fixture_route_a", "fixture_route_b"),
    };
    let (anodyne_a, anodyne_b) = if w.seed & 1 == 0 {
        (anodyne_a, anodyne_b)
    } else {
        (anodyne_b, anodyne_a)
    };
    Rollup {
        report,
        group: w.physical_pack.select(report.group_columns(), [
            ["cargo_lanes", "cargo_lane_id", "cargo_lane_name"],
            ["shipment_corridors", "corridor_no", "corridor_title"],
            ["freight_itineraries", "itinerary_code", "itinerary_title"],
        ], [
            ["callback_channels", "channel_id", "channel_title"],
            ["notification_streams", "stream_no", "stream_caption"],
            ["outbound_routes", "outbound_route_ref", "outbound_route_label"],
        ]),
        source: w.physical_pack.select(source, [
            ["cargo_desks", "cargo_desk_id", "booking_class"],
            ["shipment_origins", "origin_no", "shipper_class"],
            ["freight_channels", "freight_channel_code", "booking_source_class"],
        ], [
            ["callback_producers", "producer_id", "producer_class"],
            ["publishing_accounts", "publisher_no", "publisher_category"],
            ["outbound_callers", "caller_ref", "caller_kind"],
        ]),
        item: w.physical_pack.select(report.item_columns(), [
            ["cargo_consignment_log", "consignment_tag", "arrival_stamp", "cargo_transit_minutes", "acceptance_flag", "revocation_date", "omit_trial"],
            ["shipment_waybills", "waybill_no", "arrival_stamp_utc", "journey_minutes", "shipment_condition", "cancellation_day", "trial_record"],
            ["freight_deliveries", "freight_delivery_code", "delivered_stamp", "carriage_mins", "delivery_condition", "withdrawn_date", "training_run"],
        ], [
            ["callback_transmissions", "transmission_id", "arrival_time", "transit_duration_min", "disposition_code", "recalled_date", "test_exclusion"],
            ["notification_dispatches", "dispatch_no", "completed_utc", "elapsed_min", "exception_state", "retracted_date", "omit_synthetic"],
            ["outbound_calls", "call_ref", "arrival_utc", "latency_min", "call_disposition", "annulled_on", "omit_probe"],
        ]),
        attempt: w.physical_pack.select(attempt, [
            ["cargo_scan_history", "scan_tag", "scan_verdict"],
            ["shipment_tracking_marks", "tracking_mark_no", "tracking_status"],
            ["freight_handovers", "handover_code", "handover_decision"],
        ], [
            ["transmission_receipts", "receipt_sequence", "receipt_state"],
            ["notification_retries", "retry_no", "attempt_status"],
            ["outbound_delivery_log", "delivery_try_ref", "outcome_code"],
        ]),
        period: w.physical_pack.select(match w.partition {
            WorldPartition::CalibrationTrain => ["lane_reporting_periods","lane_month","starts_at_utc","ends_at_utc","closed_day"],
            WorldPartition::HeldOutEval => ["route_statement_windows","statement_month_key","from_utc","until_utc","locked_on"],
        }, [
            ["cargo_closing_calendar", "cargo_month", "opening_stamp", "closing_stamp", "signed_off_day"],
            ["shipment_monthly_accounts", "waybill_month", "accounting_start", "accounting_end", "booked_on_day"],
            ["freight_period_book", "freight_month", "opened_at_stamp", "cutoff_stamp", "closed_at_day"],
        ], [
            ["channel_reporting_cycles", "cycle_month", "cycle_start_utc", "cycle_end_utc", "sealed_date"],
            ["stream_accounting_periods", "accounting_month", "period_open_utc", "period_limit_utc", "finalized_day"],
            ["outbound_reporting_windows", "report_month", "cutoff_start_utc", "cutoff_end_utc", "frozen_date"],
        ]),
        slow: w.public_label(a, '-', anodyne_a, 0, |key| format!("{a} {}", super::place(w.partition, key))),
        peer: w.public_label(b, '-', anodyne_b, 23, |key| format!("{b} {}", super::place(w.partition, key))),
        production,
        test,
        accepted,
        unsuccessful,
        cancelled,
        key,
        // Two background deliveries lack confirmations. Keep four confirmed comparators
        // per group so the long peer reverses the ranking only when its receipt is counted twice.
        rows: (rows - 8).max(10),
        base_minutes: 4 + (w.seed % 11) as i64,
    }
}
pub(in super::super) fn guard(b: &Rollup) -> super::super::trigger::UpdateGuard {
    let [_, gid, _] = b.group;
    let [i, _, stamp, _, _, _, qa] = b.item;
    let [period, _, from, until, closed] = b.period;
    super::super::trigger::UpdateGuard {
        name: format!("protect_{qa}"),
        table: i,
        column: qa,
        predicate: format!("NEW.{qa}<>OLD.{qa} AND EXISTS (SELECT 1 FROM {period} WHERE {gid}=OLD.{gid} AND OLD.{stamp}>={from} AND OLD.{stamp}<{until} AND {closed} IS NOT NULL)"),
        message: "reporting period closed",
    }
}

pub(super) fn ddl(w: &OperationalSqlWorld) -> String {
    let b = names(w);
    let [g, gid, label] = b.group;
    let [s, sid, origin] = b.source;
    let [i, iid, stamp, mins, status, voided, qa] = b.item;
    let [a, aid, outcome] = b.attempt;
    let [period, month, from, until, closed] = b.period;
    let guard = guard(&b).sqlite_sql();
    format!("CREATE TABLE {g} ({gid} INTEGER PRIMARY KEY,{label} TEXT UNIQUE NOT NULL);
CREATE TABLE {s} ({sid} INTEGER PRIMARY KEY,{origin} TEXT UNIQUE NOT NULL);
CREATE TABLE {i} ({iid} INTEGER PRIMARY KEY,{gid} INTEGER NOT NULL REFERENCES {g}({gid}),{sid} INTEGER NOT NULL REFERENCES {s}({sid}),{stamp} DATETIME NOT NULL,{mins} INTEGER NOT NULL CHECK({mins}>=0),{status} TEXT,{voided} DATE,{qa} INTEGER NOT NULL CHECK({qa} IN(0,1)));
CREATE TABLE {a} ({aid} INTEGER PRIMARY KEY,{iid} INTEGER NOT NULL REFERENCES {i}({iid}),{outcome} TEXT NOT NULL);
CREATE TABLE {period} ({gid} INTEGER NOT NULL REFERENCES {g}({gid}),{month} DATE NOT NULL,{from} DATETIME NOT NULL,{until} DATETIME NOT NULL,{closed} DATE,PRIMARY KEY({gid},{month}),CHECK({from}<{until}));
{guard}")
}
pub(super) fn seed(w: &OperationalSqlWorld, retries: bool, period_closed: bool) -> String {
    let b = names(w);
    let [g, _, _] = b.group;
    let [s, _, _] = b.source;
    let [i, iid, _, _, _, _, _] = b.item;
    let [a, _, _] = b.attempt;
    let k = b.key;
    let n = b.rows;
    let slot = ((w.seed >> 1) & 1) as i64;
    let slow_group = k + slot;
    let peer_group = k + 1 - slot;
    let [period, ..] = b.period;
    let (focal_close, peer_close) = if period_closed { ("'2026-11-02'","NULL") } else { ("NULL","'2026-11-02'") };
    let good = b.accepted;
    let unsuccessful = b.unsuccessful;
    let cancel = b.cancelled;
    let m = b.base_minutes;
    // Both logs contain the same number and kinds of receipts. Only the receipt's owner differs.
    // Two background deliveries have no receipt, balancing the two repeated scan entries.
    let repeated_item = if retries { 6 } else { 7 };
    let mut extra = String::new();
    let [_, _, _, _, status, _, _] = b.item;
    if w.state.disturbances.three_valued_null_exclusion {
        // This delivery's cancellation was withdrawn. The absence of an exception is SQL NULL.
        extra.push_str(&format!("UPDATE {i} SET {status}=NULL WHERE {iid}={k}+{n}+4;"));
    }
    if w.state.disturbances.join_fanout {
        // An initially unconfirmed delivery now has two independent successful attempts.
        extra.push_str(&format!("INSERT INTO {a} VALUES({k}+{n}+32,{k}+{n}+8,'{good}'),({k}+{n}+33,{k}+{n}+8,'{good}');"));
    }
    let retry = format!("INSERT INTO {a} VALUES ({k}+{n}+30,{k}+{n}+{repeated_item},'{good}'),({k}+{n}+31,{k}+{n}+{repeated_item},'{unsuccessful}');");
    format!("INSERT INTO {g} VALUES({slow_group},'{}'),({peer_group},'{}');INSERT INTO {s} VALUES({k},'{}'),({k}+1,'{}');
WITH RECURSIVE history(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM history WHERE x<{n})
INSERT INTO {period} SELECT {k}+(x%2),date('2026-10-01','-'||x||' months'),strftime('%Y-%m-%dT07:00:00Z','2026-10-01','-'||x||' months'),strftime('%Y-%m-%dT07:00:00Z','2026-10-01','-'||(x-1)||' months'),date('2026-10-02','-'||(x-1)||' months') FROM history;
INSERT INTO {period} VALUES({slow_group},'2026-10-01','2026-10-01T07:00:00Z','2026-11-01T07:00:00Z',{focal_close}),({peer_group},'2026-10-01','2026-10-01T07:00:00Z','2026-11-01T07:00:00Z',{peer_close});
WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n})
INSERT INTO {i} SELECT {k}+x,{k}+(x%2),{k},'2026-10-20T12:00:00Z',{m}+(x%3),NULL,NULL,0 FROM seq;
INSERT INTO {i} VALUES
 ({k}+{n}+1,{slow_group},{k}+1,'2026-11-01T06:59:59Z',9000,NULL,NULL,0),
 ({k}+{n}+2,{slow_group},{k}+1,'2026-10-15T08:00:00Z',8000,NULL,NULL,0),
 ({k}+{n}+3,{slow_group},{k}+1,'2026-11-01T07:00:00Z',9500,NULL,NULL,0),
 ({k}+{n}+4,{slow_group},{k}+1,'2026-10-20T00:00:00Z',9600,'{cancel}',NULL,0),
 ({k}+{n}+5,{slow_group},{k}+1,'2026-10-20T00:00:00Z',9750,NULL,'2026-10-21',0),
 ({k}+{n}+6,{peer_group},{k},'2026-10-20T00:00:00Z',10500,NULL,NULL,0),
 ({k}+{n}+7,{slow_group},{k}+1,'2026-10-20T00:00:00Z',9850,NULL,NULL,1),
 ({k}+{n}+8,{slow_group},{k}+1,'2026-10-20T00:00:00Z',9950,NULL,NULL,0);
INSERT INTO {a} SELECT {iid},{iid},CASE WHEN {iid}={k}+{n}+8 THEN '{unsuccessful}' ELSE '{good}' END FROM {i} WHERE {iid}>{k}+2 OR {iid}>{k}+{n};{retry}{extra}",b.slow,b.peer,b.production,b.test)
}
