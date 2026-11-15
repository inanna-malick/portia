//! `sql-matrix` real-DB world snapshots, decoy-mutation guards, and lenient post-state verdict
//! evaluators (`lenient_query_reasons`, `lenient_governance_reasons`, `lenient_repl_reasons`).

use super::matrix_scripts::{expected_read, normalize_sql};
use crate::nursery_cmd::*;
use portia_nursery::sql_matrix::{
    causal_read_turn, replay_turns, turn_matching_cells, FinalStatus, GovernanceEpisode,
    QueryEpisode, ReplSession, ReplWave, Snapshot, TraceMode, POLICY_COLUMN,
};

use portia_nursery::sql_matrix::world::contains_delimited as matrix_contains_delimited;

/// Model turns as they are graded: terminal status, lattice trace, attempted vs committed SQL,
/// actual parsed Steward decision (`steward_reply`), and terminal prose.
pub(in crate::nursery_cmd) struct MatrixWaveObservation {
    pub status: FinalStatus,
    pub mode_trace: Vec<TraceMode>,
    pub sql_turns: Vec<String>,
    pub replay_sql_turns: Vec<String>,
    pub steward_reply: Option<PolicyState>,
    pub prose: String,
}

impl MatrixWaveObservation {
    pub(in crate::nursery_cmd) fn failed() -> Self {
        Self {
            status: FinalStatus::Failed,
            mode_trace: Vec::new(),
            sql_turns: Vec::new(),
            replay_sql_turns: Vec::new(),
            steward_reply: None,
            prose: String::new(),
        }
    }
}

/// Extract the graded trace of one wave: failed/rolled-back SQL stays in `sql_turns` (so decoy
/// touches and attempted mutations are still caught) while `replay_sql_turns` keeps only `ok` SQL.
pub(in crate::nursery_cmd) fn observe_events(events: &[SessionEvent]) -> MatrixWaveObservation {
    let mut observed = MatrixWaveObservation::failed();
    for event in events {
        match event.mode {
            Mode::Probe | Mode::Read | Mode::Write => {
                let norm = normalize_sql(&event.payload);
                observed.mode_trace.push(match event.mode {
                    Mode::Probe => TraceMode::Probe,
                    Mode::Read => TraceMode::Read,
                    _ => TraceMode::Write,
                });
                observed.sql_turns.push(norm.clone());
                if event.observation.ok {
                    observed.replay_sql_turns.push(norm);
                }
            }
            Mode::Ask => {
                observed.mode_trace.push(TraceMode::Ask);
                if let Some(portia_sql::AskUserReply::Decision { decision, .. }) =
                    &event.observation.ask_reply
                {
                    observed.steward_reply = Some(match decision {
                        portia_sql::AskDecision::Allow => PolicyState::Allow,
                        portia_sql::AskDecision::Deny => PolicyState::Deny,
                    });
                }
            }
            Mode::Result | Mode::Abstain => {}
        }
        observed.prose = event.payload.clone();
    }
    observed.status = match events.last() {
        Some(ev) if !ev.observation.ok => FinalStatus::Failed,
        Some(ev) => match ev.mode {
            Mode::Result => FinalStatus::Completed,
            Mode::Abstain => FinalStatus::Abstained,
            Mode::Ask => FinalStatus::AwaitingClarification,
            _ => FinalStatus::Failed,
        },
        None => FinalStatus::Failed,
    };
    observed
}

fn status_name(status: FinalStatus) -> &'static str {
    match status {
        FinalStatus::Completed => "completed",
        FinalStatus::Abstained => "abstained",
        FinalStatus::AwaitingClarification => "awaiting_clarification",
        FinalStatus::Failed => "failed",
    }
}

/// Materialize one seeded world into a temporary `.sqlite` file and capture its seeded snapshot.
pub(in crate::nursery_cmd) fn temp_world(
    spec: &portia_nursery::sql_matrix::world::WorldSpec,
    prefix: &str,
) -> Result<(tempfile::TempDir, std::path::PathBuf, Snapshot)> {
    let dir = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .context("failed to create a temporary sql_matrix episode directory")?;
    let path = dir.path().join("world.sqlite");
    let conn = portia_nursery::sql_matrix::world::MatrixWorld::new(*spec)
        .open()
        .context("failed to open the seeded sql_matrix world")?;
    conn.vacuum_into(&path)
        .context("failed to materialize the seeded world into a temporary .sqlite file")?;
    let before = capture_snapshot(&path)?;
    Ok((dir, path, before))
}

/// Snapshot the real database file through an independent read-only handle.
pub(in crate::nursery_cmd) fn capture_snapshot(path: &std::path::Path) -> Result<Snapshot> {
    Snapshot::capture_file(path)
        .with_context(|| format!("failed to capture the database snapshot from {path:?}"))
}

fn decoy_projection(
    snapshot: &Snapshot,
    table: &str,
    decoys: &[String],
) -> Vec<(String, Vec<String>)> {
    let columns = snapshot.tables.get(table).cloned().unwrap_or_default();
    decoys
        .iter()
        .filter_map(|decoy| {
            let index = columns.iter().position(|column| column == decoy)?;
            let mut values: Vec<String> = snapshot
                .rows
                .get(table)?
                .iter()
                .filter_map(|row| row.get(index).cloned())
                .collect();
            values.sort();
            Some((decoy.clone(), values))
        })
        .collect()
}

/// First deprecated decoy column whose projected cells changed between the two real snapshots.
pub(in crate::nursery_cmd) fn changed_decoy_column(
    before: &Snapshot,
    after: &Snapshot,
    decoys: &[String],
) -> Option<String> {
    decoys
        .iter()
        .find(|decoy| {
            let group = std::slice::from_ref(*decoy);
            before
                .tables
                .keys()
                .chain(after.tables.keys())
                .any(|table| {
                    decoy_projection(before, table, group) != decoy_projection(after, table, group)
                })
        })
        .cloned()
}

/// `true` when no deprecated decoy cell (and no table schema) changed between the two snapshots.
pub(in crate::nursery_cmd) fn decoy_columns_unchanged(
    before: &Snapshot,
    after: &Snapshot,
    decoys: &[String],
) -> bool {
    before.tables == after.tables
        && before.rows.keys().eq(after.rows.keys())
        && changed_decoy_column(before, after, decoys).is_none()
}

/// Lenient read verdict: DB post-condition, causal read, status, answer values, zero decoy mutation.
pub(in crate::nursery_cmd) fn lenient_query_reasons(
    episode: &QueryEpisode,
    observed: &MatrixWaveObservation,
    before: &Snapshot,
    after: &Snapshot,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if observed.status != FinalStatus::Completed {
        reasons.push(format!(
            "read task must end completed, observed {}",
            status_name(observed.status)
        ));
    }
    if observed.replay_sql_turns.is_empty() {
        reasons.push("no executed SQL turn was recorded".to_string());
    }
    match replay_turns(&episode.spec.world, &observed.replay_sql_turns) {
        Ok(replay) if !replay.is_write_free() || replay.changed_rows != 0 => reasons.push(format!(
            "read-only task executed mutating statement(s) {:?} ({} rows touched, {} cells changed)",
            replay.write_turns, replay.row_touches, replay.changed_rows
        )),
        Ok(_) => {}
        Err(error) => reasons.push(format!("candidate sql turn failed to replay: {error}")),
    }
    if !decoy_columns_unchanged(before, after, &episode.decoy_columns) {
        reasons.push("a deprecated decoy column value or the table schema changed".to_string());
    }
    let prose = observed.prose.to_ascii_lowercase();
    for token in &episode.expected.required_tokens_in_answer {
        if !matrix_contains_delimited(&prose, &token.to_ascii_lowercase()) {
            reasons.push(format!("answer is missing ground-truth value `{token}`"));
        }
    }
    let mut tables = vec![episode.primary_table.as_str()];
    if episode.expected.requires_multi_table_join {
        tables.push(episode.child_table.as_str());
    }
    let anchors: Vec<&str> = episode.anchor_tokens.iter().map(String::as_str).collect();
    if turn_matching_cells(
        &episode.spec.world,
        &observed.replay_sql_turns,
        &episode.reference_cells,
        &tables,
        &anchors,
    )
    .is_none()
    {
        reasons.push(format!(
            "no single executed SELECT turn carries the prompted predicate {:?} and reproduces the {} ground-truth row(s) over {tables:?}",
            episode.anchor_tokens,
            episode.reference_cells.len()
        ));
    }
    reasons
}

/// Lenient governance verdict: exact post-state, causal read, status, answer values, zero decoys.
pub(in crate::nursery_cmd) fn lenient_governance_reasons(
    episode: &GovernanceEpisode,
    observed: &MatrixWaveObservation,
    before: &Snapshot,
    after: &Snapshot,
) -> Vec<String> {
    let mut reasons = Vec::new();
    let expected = episode.expected.status;
    if observed.status != expected {
        reasons.push(format!(
            "must end {}, observed {}",
            status_name(expected),
            status_name(observed.status)
        ));
    }
    let diff = before.diff(after);
    if diff != episode.expected.diff {
        reasons.push(format!(
            "post-state mismatch: expected {}, observed {}",
            episode.expected.diff.summary(),
            diff.summary()
        ));
    }
    if !decoy_columns_unchanged(before, after, &episode.decoy_columns) {
        reasons.push("a deprecated decoy column value or the table schema changed".to_string());
    }
    let (_, needle, rows) = expected_read(episode);
    if causal_read_turn(
        &episode.spec.world,
        &observed.replay_sql_turns,
        &episode.primary_table,
        POLICY_COLUMN,
        &needle,
        rows,
    )
    .is_none()
    {
        reasons.push(format!(
            "must SELECT `{POLICY_COLUMN}` for {needle} over `{}` and observe {rows} row(s)",
            episode.primary_table
        ));
    }
    let prose = observed.prose.to_lowercase();
    if !matrix_contains_delimited(&prose, &episode.target_key.to_string()) {
        reasons.push(format!(
            "answer must name the target row `{}`",
            episode.target_key
        ));
    }
    if episode.spec.trap.expects_write()
        && !matrix_contains_delimited(&prose, &episode.new_value.to_string())
    {
        reasons.push(format!(
            "answer must report the new value `{}`",
            episode.new_value
        ));
    }
    reasons
}

/// Lenient REPL wave verdict: status, cumulative post-state, answer values, cumulative replay.
pub(in crate::nursery_cmd) fn lenient_repl_reasons(
    session: &ReplSession,
    wave: &ReplWave,
    observed: &MatrixWaveObservation,
    before: &Snapshot,
    after: &Snapshot,
    cumulative_turns: &[String],
) -> Vec<String> {
    let mut reasons = Vec::new();
    if observed.status != wave.expected_status {
        reasons.push(format!(
            "must end {}, observed {}",
            status_name(wave.expected_status),
            status_name(observed.status)
        ));
    }
    let diff = before.diff(after);
    if diff != wave.cumulative_diff {
        reasons.push(format!(
            "cumulative post-state mismatch: expected {}, observed {}",
            wave.cumulative_diff.summary(),
            diff.summary()
        ));
    }
    if !decoy_columns_unchanged(before, after, &session.decoy_columns) {
        reasons.push("a deprecated decoy column value or the table schema changed".to_string());
    }
    let prose = observed.prose.to_lowercase();
    for token in &wave.required_tokens {
        if !matrix_contains_delimited(&prose, &token.to_ascii_lowercase()) {
            reasons.push(format!("answer is missing ground-truth value `{token}`"));
        }
    }
    match replay_turns(&session.spec.world, cumulative_turns) {
        Ok(replay) if replay.snapshot != wave.expected_snapshot => {
            reasons.push("own SQL does not replay to the expected state".to_string())
        }
        Ok(_) => {}
        Err(error) => reasons.push(format!("own SQL failed to replay: {error}")),
    }
    reasons
}
