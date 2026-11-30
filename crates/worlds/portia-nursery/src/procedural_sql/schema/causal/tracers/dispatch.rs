use super::{DbProjectionOp, DispatchFrontier, DispatchHistory, Tracer};
use std::fmt::Write;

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
