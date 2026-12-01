use super::{DbProjectionOp, DispatchFrontier, DispatchHistory, Tracer};
use std::fmt::Write;

/// Authored physical identifiers for the registry, ledger, and service vocabularies.
pub(super) fn identifiers(role: &str) -> Option<[[&'static str; 3]; 2]> {
    Some(match role {
        "sites" => [["sort_yards", "cargo_depots", "transport_outposts"], ["terminal_directory", "sortation_centers", "carrier_stations"]],
        "site" => [["yard_key", "depot_number", "outpost_code"], ["terminal_id", "sort_center_no", "station_ref"]],
        "name" => [["yard_name", "depot_description", "outpost_title"], ["terminal_title", "center_caption", "station_label"]],
        "runs" => [["departure_boards", "despatch_dockets", "haul_schedules"], ["scheduled_departures", "sortation_waves", "route_services"]],
        "run" => [["board_line", "docket_line", "schedule_line"], ["departure_id", "sort_wave_no", "service_ref"]],
        "shift" => [["yard_rotation", "depot_shift", "operating_shift"], ["duty_rotation", "shift_slot", "duty_period"]],
        "due" => [["due_by_min", "scheduled_departure_min", "plan_due_minute"], ["departure_due_min", "planned_cutoff_min", "scheduled_min"]],
        "events" => [["yard_movements", "despatch_notices", "haul_callbacks"], ["departure_scans", "wave_event_log", "service_scans"]],
        "event" => [["yard_movement_id", "notice_number", "callback_entry"], ["departure_scan_id", "wave_event_no", "service_scan_ref"]],
        "source" => [["dispatcher_name", "notice_publisher", "reporting_feed"], ["feed_origin", "message_origin", "scan_provider"]],
        "kind" => [["movement_type", "despatch_class", "callback_category"], ["scan_category", "event_class", "notification_kind"]],
        "valid_min" => [["yard_event_min", "shifted_at_minute", "operation_min"], ["occurred_at_min", "business_minute", "service_minute"]],
        "recorded_min" => [["yard_log_min", "received_at_minute", "filing_min"], ["ingested_at_min", "ledger_minute", "arrival_minute"]],
        "frontiers" => [["yard_certificates", "depot_cutoffs", "haul_signoffs"], ["feed_attestations", "coverage_ledger", "feed_checkpoints"]],
        "batch" => [["certificate_line", "cutoff_number", "signoff_code"], ["attestation_id", "ledger_seq", "checkpoint_ref"]],
        "through_min" => [["signed_through_min", "last_complete_minute", "signoff_through_min"], ["certified_until_min", "complete_through_min", "coverage_end_min"]],
        "certified" => [["has_supervisor_seal", "cutoff_signed", "approved_signoff"], ["supervisor_signed", "coverage_attested", "checkpoint_verified"]],
        _ => return None,
    })
}

pub(super) fn ddl(t: &Tracer) -> String {
    t.sql("CREATE TABLE $sites ($site INTEGER PRIMARY KEY, $name TEXT NOT NULL);
CREATE TABLE $runs ($run INTEGER PRIMARY KEY, $site INTEGER NOT NULL REFERENCES $sites($site), $shift INTEGER NOT NULL, $due INTEGER NOT NULL);
CREATE TABLE $events ($event INTEGER PRIMARY KEY, $run INTEGER NOT NULL REFERENCES $runs($run), $source TEXT NOT NULL, $kind TEXT NOT NULL, $valid_min INTEGER NOT NULL, $recorded_min INTEGER NOT NULL);
CREATE TABLE $frontiers ($batch INTEGER PRIMARY KEY, $site INTEGER NOT NULL REFERENCES $sites($site), $source TEXT NOT NULL, $shift INTEGER NOT NULL, $through_min INTEGER NOT NULL, $certified INTEGER NOT NULL CHECK($certified IN (0,1)));
")
}

pub(super) fn seed(t: &Tracer, history: DispatchHistory) -> String {
    let DbProjectionOp::Dispatch { frontier, .. } = t.projection else {
        unreachable!()
    };
    let mut sql = String::new();
    let site = t.tag;
    let peer = t.peer();
    let n = t.rows;
    let cutoff = if frontier == DispatchFrontier::ShiftComplete {
        360
    } else {
        t.partial_cutoff()
    };
    writeln!(
        sql,
        "INSERT INTO $sites VALUES ({site},'Hub {site}'),({peer},'Hub {peer}');"
    )
    .unwrap();
    for i in 1..=n {
        let run_site = if i % 5 == 0 || i >= n - 2 { site } else { peer };
        let shift = if i == n - 1 { 8 } else { 7 };
        writeln!(
            sql,
            "INSERT INTO $runs VALUES ({i},{run_site},{shift},360);"
        )
        .unwrap();
        // A miss at another hub, a previous shift, and a test scanner never certify a real miss.
        let (source, kind, valid) = if i == n {
            (
                "$carrier",
                if history.observed_miss {
                    "$miss"
                } else {
                    "$scan"
                },
                75,
            )
        } else if i == n - 2 {
            ("$test", "$miss", 45)
        } else if i == n - 1 || run_site == peer {
            ("$carrier", "$miss", 30)
        } else {
            ("$carrier", "$scan", 40)
        };
        writeln!(
            sql,
            "INSERT INTO $events VALUES ({i},{i},'{source}','{kind}',{valid},{});",
            valid + 3
        )
        .unwrap();
        let (batch_site, batch_shift, batch_source, horizon, certified) = if i == n {
            (site, 7, "$carrier", cutoff, 1)
        } else if i == n - 1 {
            (site, 7, "$carrier", 360, 0)
        } else if i == n - 2 {
            (site, 7, "$test", 360, 1)
        } else {
            (peer, 7, "$carrier", 360, 1)
        };
        writeln!(sql, "INSERT INTO $frontiers VALUES ({i},{batch_site},'{batch_source}',{batch_shift},{horizon},{certified});").unwrap();
    }
    // Bank snapshot at minute 360. Late records actually project at a subsequent snapshot.
    if let Some(event) = history.late_miss {
        if event.recorded_minute <= 360 {
            writeln!(
                sql,
                "INSERT INTO $events VALUES ({},{n},'$carrier','$miss',{},{});",
                u32::from(n) + 1,
                event.valid_minute,
                event.recorded_minute
            )
            .unwrap();
        }
    }
    t.sql(&sql)
}
