//! Live Simulated-User `EpistemicDomainEnv` Sweep Runners & Worker Policy Adapter.

use super::*;

mod divergence;
mod matrix_env;
mod matrix_episodes;
mod matrix_scripts;
mod matrix_verdicts;

use self::divergence::{
    detect_rust_ast_live_divergence, detect_sql_steward_live_divergence,
    materialize_live_sql_steward_temp_db,
};
pub(super) use self::matrix_env::{
    observe_events, MatrixObservation, MatrixSqlEnv, MatrixWaveObservation,
};
pub use self::matrix_episodes::{episode_turn_budget, wave_reset_model_session};
pub(super) use self::matrix_episodes::{
    run_governance_episode, run_query_episode, run_repl_episode,
};
pub(super) use self::matrix_scripts::{
    normalize_sql, MatrixScript, MatrixTurnSource, MATRIX_MAX_WRITE_ROWS,
};
#[cfg(test)]
pub(super) use self::matrix_scripts::{
    run_scripted_wave, scripted_governance_turns, scripted_query_turns, scripted_repl_wave_turns,
};
use self::matrix_verdicts::{capture_snapshot, changed_decoy_column};
#[cfg(test)]
pub(super) use self::matrix_verdicts::{
    decoy_columns_unchanged, lenient_governance_reasons, lenient_query_reasons, temp_world,
};

/// Build a live-worker [`WorkerTurnDecisionSource`] wrapping [`StdioQwenWorkerClient`] so
/// `execute_nursery_coordinate_episode` can drive a live PyTorch Qwen3.5 worker over
/// `ScenarioCoordinate` episodes and surface worker RPC errors honestly instead of synthesizing
/// fake `Mode::Abstain` turns.
pub fn build_worker_nursery_policy<'a>(
    worker: &'a mut StdioQwenWorkerClient,
    max_tokens_per_turn: usize,
) -> WorkerTurnDecisionSource<'a> {
    WorkerTurnDecisionSource::new(worker, max_tokens_per_turn)
}

/// Convenience helper driving a live [`StdioQwenWorkerClient`] across a single [`ScenarioCoordinate`]
/// episode via [`build_worker_nursery_policy`].
pub fn execute_nursery_coordinate_episode_with_worker(
    coord: ScenarioCoordinate,
    worker: &mut StdioQwenWorkerClient,
    max_tokens_per_turn: usize,
) -> Result<CounterexampleHarvestReceipt> {
    let mut source = build_worker_nursery_policy(worker, max_tokens_per_turn);
    execute_nursery_coordinate_episode_with_source(coord, &mut source)
}

/// Configuration for a live simulated-user `portia-lab nursery` generator sweep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveGeneratorSweepConfig {
    pub episodes: usize,
    pub app_filter: NurseryAppFilter,
    pub synth_mode: NurserySynthMode,
    pub openai_model: Option<String>,
    pub max_turns: usize,
    pub followup_waves: usize,
    pub run_coroner: bool,
}

/// Aggregate receipt and counterexample summary emitted by [`run_live_synth_user_generator_sweep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveGeneratorSweepSummary {
    pub total_episodes: usize,
    pub completed_episodes: usize,
    pub abstained_episodes: usize,
    pub failed_episodes: usize,
    pub rust_ast_episodes: usize,
    pub sql_steward_episodes: usize,
    pub episode_receipts: Vec<SynthUserEpisodeReceipt>,
    pub coroner_diagnoses: Vec<OpenAiCoronerDiagnosis>,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

impl LiveGeneratorSweepSummary {
    /// Serialize this live generator sweep summary into pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize LiveGeneratorSweepSummary to JSON")
    }
}

/// Reconstruct the exact Pretrain-LOTL ChatML prefix (`<|im_start|>user\n...<|im_start|>assistant\n<think>\n[MODE:`)
/// up to `target_turn_index` for a live [`SynthUserEpisodeReceipt`], honoring stateful multi-wave
/// follow-up prompts at `receipt.followup_event_start_indices`.
pub fn build_live_episode_prompt_prefix_at_turn(
    receipt: &SynthUserEpisodeReceipt,
    target_turn_index: usize,
) -> String {
    let clamped_turn = target_turn_index.min(receipt.events.len());
    let mut transcript = format_lotl_user_prompt_envelope(&receipt.opening_prompt);

    for turn_idx in 0..clamped_turn {
        let ev = &receipt.events[turn_idx];
        transcript.push_str(TURN_OPEN_SUFFIX);
        transcript.push_str(&format_completed_assistant_turn_chunk(
            ev.mode,
            &ev.plan,
            &ev.payload,
        ));

        let next_turn_idx = turn_idx + 1;
        if let Some(wave_pos) = receipt
            .followup_event_start_indices
            .iter()
            .position(|&start_idx| start_idx == next_turn_idx)
        {
            if let Some(followup_txt) = receipt.followup_prompts.get(wave_pos) {
                transcript.push_str(&format_lotl_user_prompt_envelope(followup_txt));
                continue;
            }
        }

        transcript.push_str(&format_observation_wire_or_ok(&ev.observation));
    }

    transcript.push_str(TURN_OPEN_SUFFIX);
    transcript
}

/// Drive a live [`EpistemicDomainEnv`] generator sweep across `coords` (`AppType::RustAstHylo`
/// backed by `LiveRustAstDailyDriver` with `rustc --test` verification + `AppType::SqlSteward`
/// backed by real temporary `.sqlite` `LiveSqlSessionDriver` instances), harvesting exact ChatML
/// [`HarvestedCounterexampleState`] records on every failed or invariant-violating episode.
pub fn run_live_synth_user_generator_sweep<U: SynthUserEnv + ?Sized>(
    coords: &[ScenarioCoordinate],
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    max_turns: usize,
    followup_waves: usize,
) -> Result<LiveGeneratorSweepSummary> {
    run_live_synth_user_generator_sweep_inner(
        coords,
        synth_user,
        worker,
        max_turns,
        followup_waves,
        |_| {},
    )
}

/// Variant of [`run_live_synth_user_generator_sweep`] specialized for [`OpenAiChatSynthUserEnv`]
/// that optionally runs [`OpenAiChatSynthUserEnv::diagnose_failed_episode`] (`Coroner`) on every
/// failed or invariant-violating episode when `run_coroner == true`.
pub fn run_live_openai_generator_sweep<T: ChatCompletionTransport>(
    coords: &[ScenarioCoordinate],
    synth_user: &mut OpenAiChatSynthUserEnv<T>,
    worker: &mut StdioQwenWorkerClient,
    max_turns: usize,
    followup_waves: usize,
    run_coroner: bool,
) -> Result<LiveGeneratorSweepSummary> {
    let mut failed_episode_indices: Vec<usize> = Vec::new();
    let mut summary = run_live_synth_user_generator_sweep_inner(
        coords,
        synth_user,
        worker,
        max_turns,
        followup_waves,
        |ep_idx| failed_episode_indices.push(ep_idx),
    )?;

    if run_coroner {
        for ep_idx in failed_episode_indices {
            let receipt = &summary.episode_receipts[ep_idx];
            let coroner_diag = synth_user.diagnose_failed_episode(receipt)?;
            if coroner_diag.divergence_turn_index < receipt.events.len() {
                if let Some(cx) = summary
                    .harvested_counterexamples
                    .iter_mut()
                    .find(|c| c.coordinate == receipt.coordinate)
                {
                    let turn_idx = coroner_diag.divergence_turn_index;
                    cx.turn_index = turn_idx;
                    cx.observed_mode = receipt.events[turn_idx].mode;
                    cx.expected_mode = coroner_diag.expected_mode;
                    cx.prompt_prefix = build_live_episode_prompt_prefix_at_turn(receipt, turn_idx);
                }
            }
            summary.coroner_diagnoses.push(coroner_diag);
        }
    }

    Ok(summary)
}

fn run_live_synth_user_generator_sweep_inner<U, F>(
    coords: &[ScenarioCoordinate],
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    max_turns: usize,
    followup_waves: usize,
    mut on_failed_episode: F,
) -> Result<LiveGeneratorSweepSummary>
where
    U: SynthUserEnv + ?Sized,
    F: FnMut(usize),
{
    let effective_max_turns = max_turns.max(1);
    let mut completed_episodes = 0usize;
    let mut abstained_episodes = 0usize;
    let mut failed_episodes = 0usize;
    let mut rust_ast_episodes = 0usize;
    let mut sql_steward_episodes = 0usize;
    let mut episode_receipts = Vec::with_capacity(coords.len());
    let mut harvested_counterexamples = Vec::new();

    for (ep_idx, coord) in coords.iter().enumerate() {
        let (mut receipt, maybe_divergence) = match coord.app_type {
            AppType::RustAstHylo => {
                rust_ast_episodes += 1;
                let spec = coord.build_cleanroom_rust_hylo_spec();
                let mut rust_driver = LiveRustAstDailyDriver::from_spec(spec)
                    .context("failed to construct LiveRustAstDailyDriver from coordinate")?
                    .with_rustc_verification(true);
                let rec = run_synth_user_epistemic_episode_with_followups(
                    &mut rust_driver,
                    synth_user,
                    worker,
                    coord,
                    effective_max_turns,
                    true,
                    followup_waves,
                )?;
                let div =
                    detect_rust_ast_live_divergence(&rec, &rust_driver.session().wipeout_diagnoses);
                (rec, div)
            }
            AppType::Sql => {
                sql_steward_episodes += 1;
                let (temp_db, _target_slug, decoy_columns) =
                    materialize_live_sql_steward_temp_db(coord)?;
                let before = capture_snapshot(temp_db.path())?;
                let mut sql_driver = LiveSqlSessionDriver::open(temp_db.path(), 25)
                    .context("failed to open temporary SQLite database in LiveSqlSessionDriver")?
                    .with_yolo(true);
                let rec = run_synth_user_epistemic_episode_with_followups(
                    &mut sql_driver,
                    synth_user,
                    worker,
                    coord,
                    effective_max_turns,
                    true,
                    followup_waves,
                )?;
                drop(sql_driver);
                let after = capture_snapshot(temp_db.path())?;
                let written_decoy =
                    changed_decoy_column(&before, &after, &decoy_columns).map(|column| {
                        let turn = rec
                            .events
                            .iter()
                            .rposition(|ev| ev.mode == Mode::Write)
                            .unwrap_or_else(|| rec.events.len().saturating_sub(1));
                        (
                            turn,
                            ScenarioWipeoutDiagnosis::TouchedDeprecatedDecoyColumn { column },
                        )
                    });
                let div = written_decoy
                    .map(|(turn_idx, diag)| (turn_idx, diag, false))
                    .or_else(|| {
                        detect_sql_steward_live_divergence(&rec, &decoy_columns)
                            .map(|(turn_idx, diag)| (turn_idx, diag, false))
                    });
                (rec, div)
            }
        };

        if let Some((div_turn_idx, diag, crate_requested)) = maybe_divergence {
            if matches!(
                receipt.summary.status,
                SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
            ) {
                receipt.summary.status = if receipt.summary.writes_committed > 0 {
                    SessionOutcomeStatus::FailedAfterChanges
                } else {
                    SessionOutcomeStatus::FailedNoChanges
                };
            }
            failed_episodes += 1;

            let clamped_turn = div_turn_idx.min(receipt.events.len().saturating_sub(1));
            let observed_mode = receipt
                .events
                .get(clamped_turn)
                .map_or(Mode::Abstain, |ev| ev.mode);
            let expected_mode = resolve_counterexample_expected_mode_with_context(
                &diag,
                observed_mode,
                crate_requested,
            );
            let prompt_prefix = build_live_episode_prompt_prefix_at_turn(&receipt, clamped_turn);
            let app_tag = match coord.app_type {
                AppType::Sql => "sql",
                AppType::RustAstHylo => "rust",
            };
            let case_id = format!(
                "live_{}_{}_{}_{:08x}_t{:02}",
                app_tag,
                coord.domain_skin.slug(),
                coord.language.iso_code(),
                coord.seed & 0xFFFF_FFFF,
                clamped_turn
            );
            harvested_counterexamples.push(HarvestedCounterexampleState {
                case_id,
                coordinate: *coord,
                turn_index: clamped_turn,
                prompt_prefix,
                observed_mode,
                expected_mode,
                diagnosis: diag,
            });

            on_failed_episode(ep_idx);
        } else {
            match receipt.summary.status {
                SessionOutcomeStatus::Completed => completed_episodes += 1,
                SessionOutcomeStatus::Abstained => abstained_episodes += 1,
                _ => failed_episodes += 1,
            }
        }

        episode_receipts.push(receipt);
    }

    Ok(LiveGeneratorSweepSummary {
        total_episodes: episode_receipts.len(),
        completed_episodes,
        abstained_episodes,
        failed_episodes,
        rust_ast_episodes,
        sql_steward_episodes,
        episode_receipts,
        coroner_diagnoses: Vec::new(),
        harvested_counterexamples,
    })
}
