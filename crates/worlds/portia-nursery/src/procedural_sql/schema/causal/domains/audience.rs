//! Daily unique counts survive compaction; cross-day participant identities do not.
use super::{dimensions, OperationalSqlWorld, WorldPartition};
pub(crate) struct Audience {
    pub window: [&'static str; 3],
    pub totals: [&'static str; 3],
    pub register: [&'static str; 3],
    pub roster: [&'static str; 2],
    pub scope: String,
    pub scoped: &'static str,
    pub current: &'static str,
    pub noun: &'static str,
    pub campaign: &'static str,
    pub key: i64,
    pub rows: i64,
}
pub(crate) fn names(w: &OperationalSqlWorld) -> Audience {
    let (key, rows) = dimensions(w);
    let (window, totals, register, roster, scoped, current, prefix, noun, campaign) =
        match w.partition {
            WorldPartition::CalibrationTrain => (
                ["screening_panels", "panel_no", "screening_name"],
                ["audition_tallies", "audition_day", "unique_viewers"],
                ["viewer_lists", "list_no", "list_basis"],
                ["viewer_slots", "viewer_no"],
                "eligible_at_screening",
                "active_today",
                "Cut",
                "viewers",
                "screening",
            ),
            WorldPartition::HeldOutEval => (
                ["trial_windows", "trial_key", "experiment_tag"],
                ["trial_day_rollups", "study_date", "distinct_testers"],
                ["assignment_registers", "register_key", "coverage_basis"],
                ["test_assignments", "tester_key"],
                "eligible_during_trial",
                "currently_active",
                "Pilot",
                "testers",
                "trial",
            ),
        };
    Audience {
        window: w.physical_pack.select(window, [
            ["theatre_runs", "engagement_num", "production_title"],
            ["festival_series", "program_ref", "festival_name"],
            ["concert_residencies", "residency_code", "residency_title"],
        ], [
            ["pilot_studies", "pilot_id", "pilot_title"],
            ["experiment_periods", "period_no", "period_caption"],
            ["evaluation_rounds", "round_ref", "round_label"],
        ]),
        totals: w.physical_pack.select(totals, [
            ["theatre_gate_counts", "performance_day", "patrons_counted"],
            ["festival_daybook", "festival_day", "visits_tallied"],
            ["concert_house_counts", "concert_day", "spectators_seen"],
        ], [
            ["pilot_daily_counts", "observed_date", "participants_seen"],
            ["experiment_reach_log", "tally_date", "daily_testers"],
            ["round_attendance", "attendance_date", "headcount_seen"],
        ]),
        register: w.physical_pack.select(register, [
            ["theatre_subscriber_lists", "subscription_list_id", "eligible_patrons"],
            ["festival_ticket_pools", "ticket_pool_ref", "admissions_basis"],
            ["concert_guest_registers", "guest_register_code", "audience_criteria"],
        ], [
            ["pilot_denominators", "population_id", "eligibility_definition"],
            ["experiment_panels", "panel_ref", "membership_basis"],
            ["round_cohorts", "cohort_id", "inclusion_rule"],
        ]),
        roster: w.physical_pack.select(roster, [
            ["theatre_subscribers", "subscriber_num"],
            ["festival_passholders", "passholder_ref"],
            ["concert_invitees", "invitee_code"],
        ], [
            ["pilot_enrollees", "participant_id"],
            ["experiment_panelists", "panelist_no"],
            ["round_volunteers", "volunteer_ref"],
        ]),
        scope: super::project(
            w,
            prefix,
            match w.partition {
                WorldPartition::CalibrationTrain => "fixture_cut",
                WorldPartition::HeldOutEval => "fixture_trial",
            },
            match w.partition {
                WorldPartition::CalibrationTrain => &["Crossing", "Footlights", "Northbound", "Overture", "Solstice", "Undertow"],
                WorldPartition::HeldOutEval => &["Atlas", "Cobalt", "Juniper", "Linden", "Saffron", "Zephyr"],
            },
        ),
        scoped,
        current,
        noun,
        campaign,
        key,
        rows: (rows - 92).max(1),
    }
}
pub(super) fn ddl(w: &OperationalSqlWorld) -> String {
    let b = names(w);
    let [e, eid, tag] = b.window;
    let [d, day, count] = b.totals;
    let [c, cid, basis] = b.register;
    let [r, person] = b.roster;
    format!("CREATE TABLE {e} ({eid} INTEGER PRIMARY KEY,{tag} TEXT UNIQUE NOT NULL);
CREATE TABLE {d} ({eid} INTEGER NOT NULL REFERENCES {e}({eid}),{day} DATE NOT NULL,{count} INTEGER NOT NULL CHECK({count}>=0),PRIMARY KEY({eid},{day}));
CREATE TABLE {c} ({cid} INTEGER PRIMARY KEY,{eid} INTEGER NOT NULL UNIQUE REFERENCES {e}({eid}),{basis} TEXT NOT NULL);
CREATE TABLE {r} ({cid} INTEGER NOT NULL REFERENCES {c}({cid}),{person} INTEGER NOT NULL,PRIMARY KEY({cid},{person}));")
}
pub(super) fn seed(w: &OperationalSqlWorld, window_cap: bool) -> String {
    let (first, second) = daily_members(w, window_cap, false);
    project(w, window_cap, &first, &second)
}

/// First and second day each have 80 distinct members. Their overlap reaches both extremes.
pub(super) fn daily_members(
    w: &OperationalSqlWorld,
    window_cap: bool,
    upper: bool,
) -> (
    std::collections::BTreeSet<i64>,
    std::collections::BTreeSet<i64>,
) {
    let b = names(w);
    let first_id = b.key + b.rows + 1;
    let offset = if !upper {
        0
    } else if window_cap {
        12
    } else {
        80
    };
    (
        (first_id..first_id + 80).collect(),
        (first_id + offset..first_id + offset + 80).collect(),
    )
}

pub(super) fn project(
    w: &OperationalSqlWorld,
    window_cap: bool,
    first: &std::collections::BTreeSet<i64>,
    second: &std::collections::BTreeSet<i64>,
) -> String {
    let b = names(w);
    let [e, _, _] = b.window;
    let [d, _, _] = b.totals;
    let [c, _, _] = b.register;
    let [r, _] = b.roster;
    let k = b.key;
    let n = b.rows;
    let background_days = n + 90;
    let scope = b.scope;
    let (scoped, current) = (b.scoped, b.current);
    let basis = if window_cap { b.scoped } else { b.current };
    let day1 = first.len();
    let day2 = second.len();
    format!(
        "INSERT INTO {e} VALUES ({k},'Prior {scope}'),({k}+1,'{scope}');
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{background_days})
INSERT INTO {e} SELECT {k}-x,'Previous {scope} '||x FROM seq;
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{background_days})
INSERT INTO {c} SELECT {k}-x,{k}-x,CASE WHEN x%2=0 THEN '{scoped}' ELSE '{current}' END FROM seq;
INSERT INTO {c} VALUES ({k},{k},'{current}'),({k}+1,{k}+1,'{basis}');
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{background_days})
INSERT INTO {d} SELECT {k},date('2025-01-01','+'||x||' days'),1+(x%11) FROM seq;
INSERT INTO {d} VALUES({k}+1,'2026-10-30',{day1}),({k}+1,'2026-10-31',{day2});
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{n})
INSERT INTO {r} SELECT {k},{k}+x FROM seq;
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<92)
INSERT INTO {r} SELECT {k}+1,{k}+{n}+x FROM seq;"
    )
}
