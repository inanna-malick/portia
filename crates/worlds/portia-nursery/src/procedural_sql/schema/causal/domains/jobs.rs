//! Sealed launch cohorts contain both completed and right-censored jobs.
use super::{dimensions, OperationalSqlWorld, WorldPartition};

pub(crate) struct Jobs {
    pub release: [&'static str; 4], // table, key, unique label, observation time (Unix seconds)
    pub machine: [&'static str; 2],
    pub lease: [&'static str; 2],
    pub run: [&'static str; 4], // table, key, start and nullable finish
    pub scope: String,
    pub noun: &'static str,
    pub batch: &'static str,
    pub key: i64,
    pub rows: i64,
    pub launches: i64,
    pub clock: i64,
    pub sampled_epoch: i64,
    pub jitter: i64,
}
impl Jobs {
    pub(super) fn pending_finish_at(&self, seconds_after_sampling: u128) -> u128 {
        u128::try_from(self.sampled_epoch).expect("positive observation epoch") + seconds_after_sampling
    }
}

/// The telemetry watermark precedes wall time by one minute on a lagged snapshot.
pub(crate) fn telemetry_lag(world: &OperationalSqlWorld) -> i64 {
    if world.state.disturbances.lagging_frontier { 60 } else { 0 }
}
pub(crate) fn pending_floor(world: &OperationalSqlWorld) -> i64 {
    (3 * 120 + 2 * (3300 - telemetry_lag(world))) / 5
}
pub(crate) fn names(w: &OperationalSqlWorld) -> Jobs {
    let (key, rows) = dimensions(w);
    let (release, machine, lease, run, prefix, noun, batch) = match w.partition {
        WorldPartition::CalibrationTrain => (
            ["render_batches", "batch_no", "cut_name", "snapshot_second"],
            ["encoder_hosts", "encoder_no"],
            ["render_permits", "permit_no"],
            [
                "frame_renders",
                "render_no",
                "started_second",
                "delivered_second",
            ],
            "Reel",
            "render",
            "render batch",
        ),
        WorldPartition::HeldOutEval => (
            ["deployments", "release_key", "release_tag", "sampled_epoch"],
            ["build_agents", "agent_key"],
            ["queue_leases", "lease_key"],
            [
                "pipeline_jobs",
                "job_key",
                "launched_epoch",
                "finished_epoch",
            ],
            "Build",
            "job",
            "deployment",
        ),
    };
    let launches = if rows >= 150 { 100 } else { 10 };
    let clock = 1_790_000_000 + (w.seed % 90_000) as i64;
    Jobs {
        release: w.physical_pack.select(release, [
            ["screening_reels", "reel_id", "cut_label", "survey_tick"],
            ["transcode_projects", "project_ref", "assembly_title", "sampled_tick"],
            ["compositing_sequences", "seq_code", "sequence_name", "clock_at_review"],
        ], [
            ["rollout_manifests", "rollout_id", "rollout_title", "sampled_through_sec"],
            ["delivery_batches", "delivery_batch_no", "batch_caption", "measured_through_sec"],
            ["release_waves", "wave_ref", "wave_label", "observed_at_epoch"],
        ]),
        machine: w.physical_pack.select(machine, [
            ["render_nodes", "node_tag"],
            ["video_processors", "codec_id"],
            ["compositing_hosts", "workstation_code"],
        ], [
            ["execution_workers", "worker_id"],
            ["runner_instances", "instance_no"],
            ["build_executors", "executor_ref"],
        ]),
        lease: w.physical_pack.select(lease, [
            ["encoder_bookings", "booking_ticket"],
            ["codec_reservations", "slot_ticket"],
            ["render_allocations", "render_slot_code"],
        ], [
            ["worker_reservations", "reservation_id"],
            ["runner_assignments", "assignment_no"],
            ["executor_claims", "claim_ref"],
        ]),
        run: w.physical_pack.select(run, [
            ["frame_passes", "render_pass_tag", "submitted_tick", "saved_tick"],
            ["transcode_tasks", "encode_ref", "encoding_start", "encoding_end"],
            ["compositing_takes", "take_code", "render_in", "render_out"],
        ], [
            ["build_executions", "execution_id", "queued_start_sec", "execution_end_sec"],
            ["ci_task_log", "task_no", "invoked_at_sec", "exited_at_sec"],
            ["pipeline_invocations", "invocation_ref", "begun_epoch", "completed_epoch"],
        ]),
        scope: super::project(
            w,
            prefix,
            match w.partition {
                WorldPartition::CalibrationTrain => "fixture_reel",
                WorldPartition::HeldOutEval => "fixture_build",
            },
            match w.partition {
                WorldPartition::CalibrationTrain => &["Afterglow", "Crossfade", "Daybreak", "Nightfall", "Seabird", "Sunrise"],
                WorldPartition::HeldOutEval => &["Beacon", "Compass", "Lantern", "Meridian", "Orbit", "Relay"],
            },
        ),
        noun,
        batch,
        key,
        rows: (rows - launches).max(2 * launches / 5 + 1),
        launches,
        clock,
        sampled_epoch: clock - telemetry_lag(w),
        jitter: (w.seed % 23 + 1) as i64,
    }
}
pub(super) fn ddl(w: &OperationalSqlWorld) -> String {
    let b = names(w);
    let [d, did, tag, clock] = b.release;
    let [m, mid] = b.machine;
    let [l, lid] = b.lease;
    let [r, rid, start, end] = b.run;
    format!("CREATE TABLE {d} ({did} INTEGER PRIMARY KEY,{tag} TEXT NOT NULL UNIQUE,{clock} INTEGER NOT NULL);
CREATE TABLE {m} ({mid} INTEGER PRIMARY KEY);
CREATE TABLE {l} ({lid} INTEGER PRIMARY KEY,{mid} INTEGER NOT NULL REFERENCES {m}({mid}),{did} INTEGER NOT NULL REFERENCES {d}({did}));
CREATE TABLE {r} ({rid} INTEGER PRIMARY KEY,{lid} INTEGER NOT NULL REFERENCES {l}({lid}),{start} INTEGER NOT NULL,{end} INTEGER,CHECK({end} IS NULL OR {end}>={start}));")
}
pub(super) fn seed(w: &OperationalSqlWorld, unfinished: bool) -> String {
    project(w, unfinished, 0)
}

/// Pending jobs finish this many seconds after the snapshot. The completion receipt arrives
/// after the finish, including when a job finishes in the same second as the snapshot.
pub(super) fn project(w: &OperationalSqlWorld, unfinished: bool, extra_seconds: u128) -> String {
    let b = names(w);
    let [d, _, _, _] = b.release;
    let [m, _] = b.machine;
    let [l, _] = b.lease;
    let [r, _, _, _] = b.run;
    let k = b.key;
    let n = b.rows;
    let clock = b.clock;
    let watermark = b.sampled_epoch;
    let delta = b.jitter;
    let scope = &b.scope;
    let finished_at = b.pending_finish_at(extra_seconds);
    let receipt_at = finished_at + 1;
    let projected_finish = if receipt_at <= u128::try_from(watermark).expect("positive observation epoch") {
        finished_at.to_string()
    } else {
        "NULL".to_owned()
    };
    let launches = b.launches;
    let done = launches * 3 / 5;
    let pending = launches - done;
    let unrelated = n - pending;
    let (alternate_start, alternate_end) = if unfinished {
        (
            format!("{clock}-300"),
            format!("{clock}-180+(2*(x%2)-1)*{delta}"),
        )
    } else {
        (format!("{clock}-3300"), "NULL".to_owned())
    };
    let active = if unfinished {
        format!("x>{done}")
    } else {
        "0".into()
    };
    // Complete sessions have varying durations; their paired deviations sum to zero.
    // The focal/peer completion swap is beyond the preview and preserves every column marginal.
    format!("INSERT INTO {d} VALUES ({k},'{scope}',{watermark}),({k}+1,'Adjacent {scope}',{watermark});
INSERT INTO {m} VALUES({k}),({k}+1);
INSERT INTO {l} VALUES({k},{k},{k}),({k}+1,{k}+1,{k}),({k}+2,{k},{k}+1);
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{unrelated})
INSERT INTO {r} SELECT {k}+x,{k}+2,{clock}-87000,{clock}-86600 FROM seq;
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{launches})
INSERT INTO {r} SELECT {k}+{n}+x,{k}+(x%2),CASE WHEN {active} THEN {clock}-3300 ELSE {clock}-300 END,
CASE WHEN {active} THEN {projected_finish} ELSE {clock}-180+(2*(x%2)-1)*{delta} END FROM seq;
WITH RECURSIVE seq(x) AS(SELECT 1 UNION ALL SELECT x+1 FROM seq WHERE x<{pending})
INSERT INTO {r} SELECT {k}+{n}+{launches}+x,{k}+2,{alternate_start},{alternate_end} FROM seq;")
}
