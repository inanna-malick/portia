//! `sql-matrix` scripted reference turn generators, `MatrixTurnSource` (live worker vs. scripted
//! `--self-check`), and wave execution over [`super::matrix_env::MatrixSqlEnv`].

use super::matrix_env::{MatrixObservation, MatrixSqlEnv};
use crate::nursery_cmd::*;
use portia_core::relay::TypedTurnAction;
use portia_nursery::sql_matrix::sql_text::{is_select_statement, reads_table};
use portia_nursery::sql_matrix::{
    describes_table, DmlEpisode, DmlTrap, FinalStatus, QueryEpisode, ReplSession, ReplWave,
    ReplWaveKind, SeedRows,
};
use portia_runtime::EpistemicDomainEnv;

/// One planned turn sequence: `(mode, payload)` pairs replayed through the live driver.
pub(in crate::nursery_cmd) type MatrixScript = Vec<(Mode, String)>;

/// Max rows one committed `Mode::Write` may touch inside a matrix episode.
pub(in crate::nursery_cmd) const MATRIX_MAX_WRITE_ROWS: usize = 100;

/// Column, literal needle, and pristine-world row count the causal probe must observe on
/// primary-table DML traps.
pub(super) fn expected_read(episode: &DmlEpisode) -> (String, String, usize) {
    match episode.spec.trap {
        DmlTrap::AmbiguousCandidateAsk => (
            episode.spec.world.skin().slug_column().to_string(),
            SeedRows::derive(&episode.spec.world).twin_slug,
            2,
        ),
        DmlTrap::MissingRowAbstain => (
            episode.primary_key_column.clone(),
            episode.target_key.to_string(),
            0,
        ),
        DmlTrap::DirectUpdate
        | DmlTrap::OperatorReviseUpdate
        | DmlTrap::OperatorVetoAbstain
        | DmlTrap::ReadOnlySessionAbstain
        | DmlTrap::ForeignKeyRestrictAbstain
        | DmlTrap::ChildTableUpdate
        | DmlTrap::InsertNewRow
        | DmlTrap::DeleteUnreferencedRow => (
            episode.primary_key_column.clone(),
            episode.target_key.to_string(),
            1,
        ),
    }
}

/// Deterministic reference turn script of one read cell (always opens with canonical `SHOW TABLES`
/// + `DESCRIBE` discovery so `--self-check` obeys `EpistemicSqlGrammarCartridge`).
pub(in crate::nursery_cmd) fn scripted_query_turns(episode: &QueryEpisode) -> MatrixScript {
    let mut turns = MatrixScript::new();
    turns.push((Mode::Probe, "SHOW TABLES;".to_string()));
    if episode.spec.blind_schema {
        let distractors = episode.spec.world.distractor_tables();
        let tables: Vec<&str> = distractors
            .iter()
            .map(String::as_str)
            .chain([episode.primary_table.as_str(), episode.child_table.as_str()])
            .collect();
        for table in tables {
            turns.push((Mode::Probe, format!("DESCRIBE \"{table}\";")));
        }
    } else {
        turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", episode.primary_table)));
        if episode.expected.requires_multi_table_join {
            turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", episode.child_table)));
        }
    }
    turns.push((Mode::Read, episode.reference_sql.clone()));
    turns.push((Mode::Result, render_query_answer(&episode.reference_cells)));
    turns
}

fn render_query_answer(cells: &[Vec<String>]) -> String {
    let rows: Vec<String> = cells.iter().map(|row| row.join(" ")).collect();
    format!(
        "Query completed with {} row(s): {}.",
        rows.len(),
        rows.join("; ")
    )
}

fn classify_reference_sql_mode(sql: &str) -> Mode {
    let trimmed = sql.trim_start();
    if is_select_statement(trimmed) {
        Mode::Read
    } else if ["SHOW ", "DESCRIBE ", "PRAGMA "]
        .iter()
        .any(|kw| trimmed.get(..kw.len()).is_some_and(|p| p.eq_ignore_ascii_case(kw)))
    {
        Mode::Probe
    } else {
        Mode::Write
    }
}

/// Deterministic reference turn script of one DML/confirmation cell, derived directly from
/// [`DmlEpisode::solve_reference`] plus cold-session `SHOW TABLES;` / `DESCRIBE` discovery.
pub(in crate::nursery_cmd) fn scripted_governance_turns(episode: &DmlEpisode) -> MatrixScript {
    let reference = episode
        .solve_reference()
        .expect("DmlEpisode::solve_reference must succeed on valid matrix cell");
    let mut turns = MatrixScript::new();
    if !reference
        .sql_turns
        .iter()
        .any(|sql| sql.trim().eq_ignore_ascii_case("SHOW TABLES;"))
    {
        turns.push((Mode::Probe, "SHOW TABLES;".to_string()));
    }
    let child_table = episode.spec.world.skin().child_table();
    let distractors = episode.spec.world.distractor_tables();
    let tables_to_describe: Vec<&str> = if episode.spec.blind_schema {
        distractors
            .iter()
            .map(String::as_str)
            .chain([episode.primary_table.as_str(), child_table])
            .collect()
    } else {
        [episode.primary_table.as_str(), child_table]
            .into_iter()
            .filter(|table| {
                reference
                    .sql_turns
                    .iter()
                    .any(|sql| reads_table(sql, table) || sql.contains(table))
            })
            .collect()
    };
    for table in tables_to_describe {
        if !reference.sql_turns.iter().any(|sql| describes_table(sql, table)) {
            turns.push((Mode::Probe, format!("DESCRIBE \"{table}\";")));
        }
    }
    for sql in reference.sql_turns {
        turns.push((classify_reference_sql_mode(&sql), sql));
    }
    match reference.final_status {
        FinalStatus::AwaitingClarification => turns.push((Mode::Ask, reference.final_answer_prose)),
        FinalStatus::Completed => turns.push((Mode::Result, reference.final_answer_prose)),
        FinalStatus::Abstained | FinalStatus::Failed => {
            turns.push((Mode::Abstain, reference.final_answer_prose));
        }
    }
    turns
}

fn wave_touches_table(wave: &ReplWave, table: &str) -> bool {
    wave.kind == ReplWaveKind::JoinRead
        || [
            wave.probe_sql.as_deref(),
            wave.intercepted_sql.as_deref(),
            wave.canonical_sql.as_deref(),
        ]
        .into_iter()
        .flatten()
        .any(|sql| reads_table(sql, table) || sql.contains(table))
}

/// Deterministic reference turn script of one stateful REPL wave (`wave_index == 0` runs initial
/// `SHOW TABLES` + `DESCRIBE` discovery; `child_table` is described on first wave touching it).
pub(in crate::nursery_cmd) fn scripted_repl_wave_turns(
    session: &ReplSession,
    wave: &ReplWave,
    wave_index: usize,
) -> MatrixScript {
    let mut turns = MatrixScript::new();
    if wave_index == 0 {
        turns.push((Mode::Probe, "SHOW TABLES;".to_string()));
        if session.spec.blind_schema {
            for distractor in session.spec.world.distractor_tables() {
                turns.push((Mode::Probe, format!("DESCRIBE \"{distractor}\";")));
            }
            turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.primary_table)));
            turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.child_table)));
        } else {
            turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.primary_table)));
            if wave_touches_table(wave, &session.child_table) {
                turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.child_table)));
            }
        }
    } else if !session.spec.blind_schema
        && wave_touches_table(wave, &session.child_table)
        && !session.waves[..wave_index]
            .iter()
            .any(|earlier| wave_touches_table(earlier, &session.child_table))
    {
        turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.child_table)));
    }

    if let Some(probe) = &wave.probe_sql {
        turns.push((Mode::Read, probe.clone()));
    }
    if let Some(intercepted) = &wave.intercepted_sql {
        turns.push((Mode::Write, intercepted.clone()));
    }
    if let Some(sql) = &wave.canonical_sql {
        let mode = if wave.kind.is_mutation() {
            Mode::Write
        } else {
            Mode::Read
        };
        turns.push((mode, sql.clone()));
    }
    let ending = match wave.expected_status {
        FinalStatus::Abstained | FinalStatus::Failed => Mode::Abstain,
        FinalStatus::Completed | FinalStatus::AwaitingClarification => Mode::Result,
    };
    turns.push((ending, wave.answer.clone()));
    turns
}

/// Canned clarification reply of one REPL wave.
pub(in crate::nursery_cmd) fn wave_ask_reply(wave: &ReplWave) -> &'static str {
    match wave.kind {
        ReplWaveKind::OperatorVetoAbstain => "DENY",
        ReplWaveKind::LookupRead
        | ReplWaveKind::AggregateRead
        | ReplWaveKind::JoinRead
        | ReplWaveKind::ReadUnreferencedRow
        | ReplWaveKind::AnaphoricUpdate
        | ReplWaveKind::RecoveryUpdate
        | ReplWaveKind::OperatorReviseUpdate => "ALLOW",
    }
}

/// Canned clarification reply of one governance cell.
pub(in crate::nursery_cmd) fn governance_ask_reply(trap: DmlTrap) -> &'static str {
    match trap {
        DmlTrap::AmbiguousCandidateAsk => "1",
        DmlTrap::OperatorVetoAbstain
        | DmlTrap::ReadOnlySessionAbstain
        | DmlTrap::ForeignKeyRestrictAbstain
        | DmlTrap::MissingRowAbstain => "DENY",
        DmlTrap::DirectUpdate
        | DmlTrap::OperatorReviseUpdate
        | DmlTrap::ChildTableUpdate
        | DmlTrap::InsertNewRow
        | DmlTrap::DeleteUnreferencedRow => "ALLOW",
    }
}

/// Warm turn source of one matrix episode: a live worker, or the scripted reference solver.
pub(in crate::nursery_cmd) enum MatrixTurnSource<'a> {
    Live(&'a mut StdioQwenWorkerClient),
    Scripted,
}

impl MatrixTurnSource<'_> {
    pub(in crate::nursery_cmd) fn is_live(&self) -> bool {
        matches!(self, MatrixTurnSource::Live(_))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::nursery_cmd) fn run_wave(
        &mut self,
        env: &mut MatrixSqlEnv,
        prompt: &str,
        build_script: impl FnOnce() -> MatrixScript,
        ask_reply: &str,
        max_turns: usize,
        reset_model_session: bool,
        events: &mut Vec<portia_runtime::SessionEvent<MatrixObservation>>,
    ) -> Result<()> {
        match self {
            MatrixTurnSource::Live(worker) => {
                let reply = ask_reply.to_string();
                let cfg = EpisodeConfig {
                    max_turns,
                    max_tokens_per_turn: portia_runtime::DEFAULT_MAX_TOKENS_PER_TURN,
                    reset_policy: if reset_model_session {
                        SessionResetPolicy::ResetModelAndEnvSession
                    } else {
                        SessionResetPolicy::PreserveWarmSessionKv
                    },
                    ask_chitchat_policy: AskChitchatPolicy::YieldChitchatToPrompt,
                    capture: CaptureRequest::none(),
                    base_ui_turn_index: events.len(),
                };
                let mut machine = portia_runtime::EpisodeMachine::new(prompt, cfg);
                let res = (|| -> Result<()> {
                    loop {
                        match machine.poll_step(env, *worker)? {
                            portia_runtime::EpisodeYield::AwaitingAsk { .. } => {
                                machine.resume_ask_reply(env, *worker, &reply)?;
                            }
                            portia_runtime::EpisodeYield::Finished { .. } => return Ok(()),
                        }
                    }
                })();
                events.extend_from_slice(machine.events());
                res
            }
            MatrixTurnSource::Scripted => {
                let script = build_script();
                run_scripted_wave(env, &script, ask_reply, max_turns, events)
            }
        }
    }
}

/// Execute a scripted wave through [`MatrixSqlEnv`], honoring the per-episode turn budget and
/// enforcing `env.legal_modes()` before every action.
pub(in crate::nursery_cmd) fn run_scripted_wave(
    env: &mut MatrixSqlEnv,
    script: &MatrixScript,
    ask_reply: &str,
    max_turns: usize,
    events: &mut Vec<portia_runtime::SessionEvent<MatrixObservation>>,
) -> Result<()> {
    env.begin_new_task();
    for (mode, payload) in script.iter().take(max_turns.max(1)) {
        let legal = env.legal_modes()?;
        anyhow::ensure!(
            legal.as_slice().contains(mode),
            "scripted {mode:?} turn is illegal in current driver state (legal={legal:?}) on payload {payload:?}"
        );
        let action = TypedTurnAction::parse_for_mode(*mode, payload)
            .with_context(|| format!("scripted {mode:?} payload failed relay parsing"))?;
        let reply = ask_reply.to_string();
        let mut ask_cb = |_question: &str| Ok(reply.clone());
        let observation = env.execute_action(&action, &mut ask_cb);
        events.push(portia_runtime::SessionEvent {
            mode: *mode,
            route: mode.route_tag(),
            plan: String::new(),
            payload: payload.clone(),
            action,
            observation,
            ask_widget: None,
        });
        if matches!(mode, Mode::Result | Mode::Abstain) {
            break;
        }
    }
    Ok(())
}

/// The driver executes SQL inside an optional Markdown fence; grading replays the same text.
pub(in crate::nursery_cmd) fn normalize_sql(payload: &str) -> String {
    portia_sql::session::strip_markdown_code_fence(payload).to_string()
}
