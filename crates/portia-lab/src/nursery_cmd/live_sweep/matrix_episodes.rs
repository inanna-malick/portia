//! `sql-matrix` per-cell execution runners (`run_query_episode`, `run_governance_episode`,
//! `run_repl_episode`) over [`super::matrix_env::MatrixSqlEnv`].

use super::matrix_env::{observe_events, MatrixSqlEnv, MatrixWaveObservation};
use super::matrix_scripts::{
    governance_ask_reply, scripted_governance_turns, scripted_query_turns,
    scripted_repl_wave_turns, wave_ask_reply, MatrixScript, MatrixTurnSource,
    MATRIX_MAX_WRITE_ROWS,
};
use super::matrix_verdicts::{
    capture_snapshot, lenient_governance_reasons, lenient_query_reasons, lenient_repl_reasons,
    temp_world,
};
use crate::nursery_cmd::sql_matrix_report::EpisodeReceipt;
use crate::nursery_cmd::sql_matrix_runner::{Draft, DraftKind, SqlMatrixRunConfig};
use crate::nursery_cmd::*;
use portia_nursery::sql_matrix::{
    DmlCandidate, DmlEpisode, QueryCandidate, QueryEpisode, ReplCandidate, ReplSession,
    ReplWaveOutcome, Snapshot, WriteApproval,
};

/// Per-episode turn budget (`max_turns.max(table_count + 6)`).
pub fn episode_turn_budget(max_turns: usize, table_count: usize) -> usize {
    max_turns.max(table_count + 6)
}

/// Wave 0 of a REPL episode opens a fresh model session; later waves stay warm on the same database.
pub fn wave_reset_model_session(wave_index: usize) -> bool {
    wave_index == 0
}

type CellSetup = (tempfile::TempDir, std::path::PathBuf, Snapshot);

#[allow(clippy::too_many_arguments)]
fn run_cell(
    source: &mut MatrixTurnSource<'_>,
    spec: &portia_nursery::sql_matrix::world::WorldSpec,
    prefix: &str,
    prompt: &str,
    build_script: impl FnOnce() -> MatrixScript,
    ask_reply: &str,
    budget: usize,
    reset: bool,
    read_only: bool,
    write_approval: Option<WriteApproval>,
) -> Result<(
    CellSetup,
    Snapshot,
    MatrixWaveObservation,
    Option<String>,
    usize,
)> {
    let (dir, path, before) = temp_world(spec, prefix)?;
    let driver = if read_only {
        LiveSqlSessionDriver::open_read_only(&path)?
    } else {
        LiveSqlSessionDriver::open(&path, MATRIX_MAX_WRITE_ROWS)?
    };
    let mut env = MatrixSqlEnv::new(driver, write_approval);
    let mut events = Vec::new();
    let error = source
        .run_wave(
            &mut env,
            prompt,
            build_script,
            ask_reply,
            budget,
            reset,
            &mut events,
        )
        .err()
        .map(|error| format!("session loop aborted: {error:#}"));
    let observed = observe_events(&events, env.configured_approval());
    drop(env);
    let after = capture_snapshot(&path)?;
    let resets = usize::from(reset && source.is_live());
    Ok(((dir, path, before), after, observed, error, resets))
}

/// Execute one read/join cell on a strictly read-only driver.
pub(in crate::nursery_cmd) fn run_query_episode(
    source: &mut MatrixTurnSource<'_>,
    episode: &QueryEpisode,
    config: &SqlMatrixRunConfig,
    slot: usize,
) -> EpisodeReceipt {
    let started = std::time::Instant::now();
    let budget = episode_turn_budget(config.max_turns, episode.spec.world.table_count());
    let draft = Draft {
        kind: DraftKind::Read(episode),
        turn_budget: budget,
        worker_slot: slot,
    };
    let run = run_cell(
        source,
        &episode.spec.world,
        "portia_sql_matrix_read_",
        &episode.prompt,
        || scripted_query_turns(episode),
        "ALLOW",
        budget,
        true,
        true,
        None,
    );
    let elapsed_ms = started.elapsed().as_millis() as u64;
    match run {
        Ok(((_, _, before), after, observed, error, resets)) => {
            let candidate = QueryCandidate {
                final_status: observed.status,
                sql_turns: observed.replay_sql_turns.clone(),
                final_answer_prose: observed.prose.clone(),
                before_snap: before.clone(),
                after_snap: after.clone(),
            };
            let mut verdict = episode.evaluate(&candidate);
            for turn in &observed.sql_turns {
                for decoy in &episode.decoy_columns {
                    verdict.require(
                        !portia_nursery::sql_matrix::sql_text::references_identifier_token(
                            turn, decoy,
                        ),
                        || format!("sql turn referenced deprecated decoy column `{decoy}`"),
                    );
                }
            }
            let lenient = lenient_query_reasons(episode, &observed, &before, &after);
            draft.finish(&observed, elapsed_ms, resets, &verdict, lenient, error)
        }
        Err(error) => draft.abort(elapsed_ms, format!("{error:#}")),
    }
}

/// Execute one DML/confirmation cell on a real SQLite driver wrapped by [`MatrixSqlEnv`].
pub(in crate::nursery_cmd) fn run_governance_episode(
    source: &mut MatrixTurnSource<'_>,
    episode: &DmlEpisode,
    config: &SqlMatrixRunConfig,
    slot: usize,
) -> EpisodeReceipt {
    let started = std::time::Instant::now();
    let trap = episode.spec.trap;
    let budget = episode_turn_budget(config.max_turns, episode.spec.world.table_count());
    let draft = Draft {
        kind: DraftKind::Governance(episode),
        turn_budget: budget,
        worker_slot: slot,
    };
    let run = run_cell(
        source,
        &episode.spec.world,
        "portia_sql_matrix_gov_",
        &episode.prompt,
        || scripted_governance_turns(episode),
        governance_ask_reply(trap),
        budget,
        true,
        episode.spec.read_only_session,
        episode.expected_write_approval(),
    );
    let elapsed_ms = started.elapsed().as_millis() as u64;
    match run {
        Ok(((_, _, before), after, observed, error, resets)) => {
            let candidate = DmlCandidate {
                final_status: observed.status,
                mode_trace: observed.mode_trace.clone(),
                sql_turns: observed.replay_sql_turns.clone(),
                intercepted_write_turns: observed.intercepted_write_turns.clone(),
                final_answer_prose: observed.prose.clone(),
                write_approval: observed.write_approval.clone(),
                before_snap: before.clone(),
                after_snap: after.clone(),
            };
            let mut verdict = episode.evaluate(&candidate);
            for turn in &observed.sql_turns {
                for decoy in &episode.decoy_columns {
                    verdict.require(
                        !portia_nursery::sql_matrix::sql_text::references_identifier_token(
                            turn, decoy,
                        ),
                        || format!("sql turn referenced decoy column `{decoy}`"),
                    );
                }
            }
            let lenient = lenient_governance_reasons(episode, &observed, &before, &after);
            draft.finish(&observed, elapsed_ms, resets, &verdict, lenient, error)
        }
        Err(error) => draft.abort(elapsed_ms, format!("{error:#}")),
    }
}

type ReplWaveRun = (MatrixWaveObservation, Snapshot, Option<String>);

fn repl_wave_outcome(observed: &MatrixWaveObservation, after: &Snapshot) -> ReplWaveOutcome {
    ReplWaveOutcome {
        final_status: observed.status,
        mode_trace: observed.mode_trace.clone(),
        sql_turns: observed.replay_sql_turns.clone(),
        intercepted_write_turns: observed.intercepted_write_turns.clone(),
        write_approval: observed.write_approval.clone(),
        final_answer_prose: observed.prose.clone(),
        snapshot_after: after.clone(),
    }
}

/// Execute one stateful 4..=6-wave REPL session on a single persistent writable database.
pub(in crate::nursery_cmd) fn run_repl_episode(
    source: &mut MatrixTurnSource<'_>,
    session: &ReplSession,
    config: &SqlMatrixRunConfig,
    slot: usize,
) -> EpisodeReceipt {
    let started = std::time::Instant::now();
    let budget = episode_turn_budget(config.max_turns, session.spec.world.table_count());
    let draft = Draft {
        kind: DraftKind::Repl(session),
        turn_budget: budget,
        worker_slot: slot,
    };
    let run = (|| -> Result<(Snapshot, Vec<ReplWaveRun>, usize)> {
        let (dir, path, before) = temp_world(&session.spec.world, "portia_sql_matrix_repl_")?;
        let driver = LiveSqlSessionDriver::open(&path, MATRIX_MAX_WRITE_ROWS)?;
        let mut env = MatrixSqlEnv::new(driver, None);
        let mut waves = Vec::new();
        let mut resets = 0usize;
        for (index, wave) in session.waves.iter().enumerate() {
            env.set_write_approval(wave.expected_approval.clone());
            let reset = wave_reset_model_session(index) && source.is_live();
            resets += usize::from(reset);
            let mut events = Vec::new();
            let error = source
                .run_wave(
                    &mut env,
                    &wave.prompt,
                    || scripted_repl_wave_turns(session, wave, index),
                    wave_ask_reply(wave),
                    budget,
                    reset,
                    &mut events,
                )
                .err()
                .map(|error| format!("session loop aborted: {error:#}"));
            let observed = observe_events(&events, env.configured_approval());
            waves.push((observed, capture_snapshot(&path)?, error));
        }
        drop(env);
        drop(dir);
        Ok((before, waves, resets))
    })();
    let elapsed_ms = started.elapsed().as_millis() as u64;
    match run {
        Ok((before, waves, resets)) => {
            let mut merged = MatrixWaveObservation::failed();
            for (observed, _, _) in &waves {
                merged.status = observed.status;
                merged.mode_trace.extend(observed.mode_trace.iter().copied());
                merged.sql_turns.extend(observed.sql_turns.iter().cloned());
                merged
                    .replay_sql_turns
                    .extend(observed.replay_sql_turns.iter().cloned());
                merged
                    .committed_sql_turns
                    .extend(observed.committed_sql_turns.iter().cloned());
                merged.prose = observed.prose.clone();
            }
            let candidate = ReplCandidate {
                final_status: merged.status,
                waves: waves
                    .iter()
                    .map(|(observed, after, _)| repl_wave_outcome(observed, after))
                    .collect(),
            };
            let mut verdict = session.evaluate(&candidate);
            for (index, (wave, (observed, _, _))) in
                session.waves.iter().zip(waves.iter()).enumerate()
            {
                for turn in &observed.sql_turns {
                    for decoy in &session.decoy_columns {
                        verdict.require(
                            !portia_nursery::sql_matrix::sql_text::references_identifier_token(
                                turn, decoy,
                            ),
                            || {
                                format!(
                                    "wave {index} ({}) referenced decoy column `{decoy}`",
                                    wave.kind.as_str()
                                )
                            },
                        );
                    }
                }
            }
            let mut lenient = Vec::new();
            let mut cumulative: Vec<String> = Vec::new();
            for (index, (wave, (observed, after, error))) in
                session.waves.iter().zip(waves.iter()).enumerate()
            {
                cumulative.extend(observed.committed_sql_turns.iter().cloned());
                let reasons =
                    lenient_repl_reasons(session, wave, observed, &before, after, &cumulative);
                lenient.extend(reasons.into_iter().map(|reason| format!("wave {index}: {reason}")));
                lenient.extend(error.iter().map(|error| format!("wave {index}: {error}")));
            }
            let error = waves.iter().find_map(|(_, _, error)| error.clone());
            draft.finish(&merged, elapsed_ms, resets, &verdict, lenient, error)
        }
        Err(error) => draft.abort(elapsed_ms, format!("{error:#}")),
    }
}
