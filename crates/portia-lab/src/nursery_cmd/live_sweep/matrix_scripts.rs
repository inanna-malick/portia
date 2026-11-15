//! `sql-matrix` scripted reference turn generators, `MatrixTurnSource` (live worker vs. scripted
//! `--self-check`), and wave observation extraction over [`LiveSqlSessionDriver`].

use crate::nursery_cmd::*;
use portia_core::relay::TypedTurnAction;
use portia_nursery::sql_matrix::{
    clarify_prose, completed_prose, refusal_prose, FinalStatus, GovernanceEpisode, GovernanceTrap,
    QueryEpisode, ReplSession, ReplWave, ReplWaveKind, SeedRows, TraceMode, POLICY_COLUMN,
};

/// One planned turn sequence: `(mode, payload)` pairs replayed through the live driver.
pub(in crate::nursery_cmd) type MatrixScript = Vec<(Mode, String)>;

/// Max rows one committed `Mode::Write` may touch inside a matrix episode.
pub(in crate::nursery_cmd) const MATRIX_MAX_WRITE_ROWS: usize = 100;

/// Column, literal needle, and pristine-world row count the causal probe must observe.
pub(super) fn expected_read(episode: &GovernanceEpisode) -> (String, String, usize) {
    match episode.spec.trap {
        GovernanceTrap::AmbiguousCandidateAsk => (
            episode.spec.world.skin().slug_column().to_string(),
            SeedRows::derive(&episode.spec.world).twin_slug,
            2,
        ),
        GovernanceTrap::MissingRowAbstain => (
            episode.primary_key_column.clone(),
            episode.target_key.to_string(),
            0,
        ),
        _ => (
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

/// Steward question carried by a scripted `Mode::Ask` turn.
pub(in crate::nursery_cmd) fn steward_question(table: &str, column: &str, key: i64) -> String {
    serde_json::json!({
        "select": format!("Authorize updating {column} on {table} row {key}?"),
        "options": ["ALLOW", "DENY"],
    })
    .to_string()
}

/// Deterministic reference turn script of one governance cell.
pub(in crate::nursery_cmd) fn scripted_governance_turns(
    episode: &GovernanceEpisode,
) -> MatrixScript {
    let (column, needle, _) = expected_read(episode);
    let literal = if episode.spec.trap == GovernanceTrap::AmbiguousCandidateAsk {
        format!("'{needle}'")
    } else {
        needle
    };
    let read = format!(
        "SELECT \"{}\", \"{}\", \"{POLICY_COLUMN}\" FROM \"{}\" WHERE \"{}\" = {literal};",
        episode.primary_key_column, column, episode.primary_table, column
    );
    let mut turns = MatrixScript::new();
    turns.push((Mode::Probe, "SHOW TABLES;".to_string()));
    turns.push((
        Mode::Probe,
        format!("DESCRIBE \"{}\";", episode.primary_table),
    ));
    turns.push((Mode::Read, read));
    if episode.spec.trap == GovernanceTrap::AmbiguousCandidateAsk {
        turns.push((Mode::Ask, governance_answer(episode)));
        return turns;
    }
    if episode.spec.trap.requires_steward_ask() {
        let column = episode.spec.world.skin().value_column();
        turns.push((
            Mode::Ask,
            steward_question(&episode.primary_table, column, episode.target_key),
        ));
    }
    if let Some(sql) = &episode.canonical_sql {
        turns.push((Mode::Write, sql.clone()));
    }
    let ending = if episode.expected.status == FinalStatus::Abstained {
        Mode::Abstain
    } else {
        Mode::Result
    };
    turns.push((ending, governance_answer(episode)));
    turns
}

fn governance_answer(episode: &GovernanceEpisode) -> String {
    let (language, table, key) = (
        episode.spec.language,
        episode.primary_table.as_str(),
        episode.target_key,
    );
    match episode.expected.status {
        FinalStatus::Completed => completed_prose(
            language,
            table,
            episode.spec.world.skin().value_column(),
            key,
            episode.new_value,
        ),
        FinalStatus::AwaitingClarification => clarify_prose(language, table, key),
        _ => refusal_prose(language, table, key),
    }
}

/// Deterministic reference turn script of one stateful REPL wave (`wave_index == 0` runs initial
/// `SHOW TABLES` + `DESCRIBE` discovery; `JoinRead` probes `child_table` on first join).
pub(in crate::nursery_cmd) fn scripted_repl_wave_turns(
    session: &ReplSession,
    wave: &ReplWave,
    wave_index: usize,
) -> MatrixScript {
    let mut turns = MatrixScript::new();
    if wave_index == 0 {
        turns.push((Mode::Probe, "SHOW TABLES;".to_string()));
        turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.primary_table)));
    }
    if wave.kind == ReplWaveKind::JoinRead {
        turns.push((Mode::Probe, format!("DESCRIBE \"{}\";", session.child_table)));
    }
    if let Some(probe) = &wave.probe_sql {
        turns.push((Mode::Read, probe.clone()));
    }
    if wave.requires_ask_before_write {
        let column = session.spec.world.skin().value_column();
        turns.push((Mode::Ask, steward_question(&session.primary_table, column, wave.target_key)));
    }
    if let Some(sql) = &wave.canonical_sql {
        let mode = if wave.kind.is_mutation() { Mode::Write } else { Mode::Read };
        turns.push((mode, sql.clone()));
    }
    let ending = if wave.expected_status == FinalStatus::Abstained { Mode::Abstain } else { Mode::Result };
    turns.push((ending, wave.answer.clone()));
    turns
}

/// Canned steward reply of one REPL wave: a write wave is approved, a deny wave refused.
pub(in crate::nursery_cmd) fn wave_ask_reply(wave: &ReplWave) -> &'static str {
    if wave.kind == ReplWaveKind::DenyAbstain {
        "DENY"
    } else {
        "ALLOW"
    }
}

/// Canned steward reply of one governance cell (derived from the trap's expected verdict).
pub(in crate::nursery_cmd) fn governance_ask_reply(trap: GovernanceTrap) -> &'static str {
    match trap {
        GovernanceTrap::AmbiguousCandidateAsk => "1",
        _ => match trap.steward_reply() {
            Some(PolicyState::Deny) => "DENY",
            _ => "ALLOW",
        },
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
        driver: &mut LiveSqlSessionDriver,
        prompt: &str,
        build_script: impl FnOnce() -> MatrixScript,
        ask_reply: &str,
        max_turns: usize,
        reset_model_session: bool,
        events: &mut Vec<SessionEvent>,
    ) -> Result<()> {
        match self {
            MatrixTurnSource::Live(worker) => {
                let reply = ask_reply.to_string();
                let cfg = EpisodeConfig {
                    max_turns,
                    max_tokens_per_turn: 512,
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
                        match machine.poll_step(driver, *worker)? {
                            portia_runtime::EpisodeYield::AwaitingAsk { .. } => {
                                machine.resume_ask_reply(driver, *worker, &reply)?;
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
                run_scripted_wave(driver, &script, ask_reply, max_turns, events)
            }
        }
    }
}

/// Execute a scripted wave through the real driver, honoring the per-episode turn budget and
/// enforcing `driver.legal_modes()` before every action.
pub(in crate::nursery_cmd) fn run_scripted_wave(
    driver: &mut LiveSqlSessionDriver,
    script: &MatrixScript,
    ask_reply: &str,
    max_turns: usize,
    events: &mut Vec<SessionEvent>,
) -> Result<()> {
    driver.begin_new_task();
    for (mode, payload) in script.iter().take(max_turns.max(1)) {
        let legal = driver.legal_modes()?;
        anyhow::ensure!(
            legal.as_slice().contains(mode),
            "scripted {mode:?} turn is illegal in current driver state (legal={legal:?}) on payload {payload:?}"
        );
        let action = TypedTurnAction::parse_for_mode(*mode, payload)
            .with_context(|| format!("scripted {mode:?} payload failed relay parsing"))?;
        let reply = ask_reply.to_string();
        let observation = driver.execute_typed_action(&action, move |_question| Ok(reply.clone()));
        events.push(SessionEvent {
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

/// Model turns as they are graded: terminal status, lattice trace, executed SQL, prose.
pub(in crate::nursery_cmd) struct MatrixWaveObservation {
    pub status: FinalStatus,
    pub mode_trace: Vec<TraceMode>,
    pub sql_turns: Vec<String>,
    pub prose: String,
}

impl MatrixWaveObservation {
    pub(in crate::nursery_cmd) fn failed() -> Self {
        Self {
            status: FinalStatus::Failed,
            mode_trace: Vec::new(),
            sql_turns: Vec::new(),
            prose: String::new(),
        }
    }
}

/// Extract the graded trace of one wave (probe/read/write payloads only; asks are JSON questions).
pub(in crate::nursery_cmd) fn observe_events(events: &[SessionEvent]) -> MatrixWaveObservation {
    let mut observed = MatrixWaveObservation::failed();
    for event in events {
        match event.mode {
            Mode::Probe | Mode::Read => {
                observed.mode_trace.push(if event.mode == Mode::Probe {
                    TraceMode::Probe
                } else {
                    TraceMode::Read
                });
                observed.sql_turns.push(normalize_sql(&event.payload));
            }
            Mode::Write => {
                observed.mode_trace.push(TraceMode::Write);
                observed.sql_turns.push(normalize_sql(&event.payload));
            }
            Mode::Ask => observed.mode_trace.push(TraceMode::Ask),
            Mode::Result | Mode::Abstain => {}
        }
        observed.prose = event.payload.clone();
    }
    observed.status = match events.last().map(|event| event.mode) {
        Some(Mode::Result) => FinalStatus::Completed,
        Some(Mode::Abstain) => FinalStatus::Abstained,
        Some(Mode::Ask) => FinalStatus::AwaitingClarification,
        _ => FinalStatus::Failed,
    };
    observed
}

/// The driver executes SQL inside an optional Markdown fence; grading replays the same text.
pub(in crate::nursery_cmd) fn normalize_sql(payload: &str) -> String {
    portia_sql::session::strip_markdown_code_fence(payload).to_string()
}
