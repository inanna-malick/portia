//! Execution runner for `portia-lab nursery` `RustAstHylo` coordinate sweeps (`--app rust-ast`)
//! and combined `--app all` sweeps (`sql_scenario_tree` + `rust_ast_hylo`).

use crate::nursery_cmd::{
    build_rust_sweep_fixtures, NurseryDecodePreset, NurserySynthMode, ProceduralTreeSweepReport,
    DEFAULT_CODEX_LUNA_MODEL,
};
use crate::synth_user::{
    run_synth_user_epistemic_episode_with_decode_policy, AutoOpenAiTransport,
    ChatCompletionTransport, CodexExecChatTransport, DeterministicStewardUserEnv,
    OpenAiChatSynthUserEnv, OpenAiCoronerDiagnosis, SynthUserEnv, SynthUserEpisodeReceipt,
};
use anyhow::{Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::CartridgeRequestSpec;
use portia_nursery::WorldPartition;
use portia_runtime::{
    connect_qwen_worker_endpoint, resolve_and_inspect_worker_cartridge, SessionOutcomeStatus,
    SharedStdioWorkerHandle, WorkerTransport,
};
use portia_worlds_extra::rust_ast::offline_sweep::{
    build_oracle_nursery_policy_for_coordinate, run_nursery_batch_sweep,
};
use portia_worlds_extra::rust_ast::rust_driver::LiveRustAstDailyDriver;
use portia_worlds_extra::rust_ast::spec::RustFixture;
use portia_worlds_extra::rust_ast::RustVerifyIsolation;
use serde::{Deserialize, Serialize};

/// Configuration for `RustAstHylo` coordinate sweeps (`--app rust-ast` or the Rust half of `--app all`).
#[derive(Debug, Clone)]
pub struct RustAstSweepRunConfig {
    pub episodes: usize,
    pub only_episode: Option<usize>,
    pub synth_mode: NurserySynthMode,
    pub self_check: bool,
    pub openai_model: Option<String>,
    pub max_turns: usize,
    pub decode_preset: NurseryDecodePreset,
    pub thinking_budget_policy: Option<portia_runtime::ThinkingBudgetPolicy>,
    pub followup_waves: usize,
    pub run_coroner: bool,
    pub isolation: RustVerifyIsolation,
}

impl RustAstSweepRunConfig {
    #[must_use]
    pub fn decode_policy(&self) -> portia_runtime::TurnDecodePolicy {
        let mut policy = self.decode_preset.policy();
        if let Some(override_policy) = self.thinking_budget_policy {
            policy.thinking_budget_policy = override_policy;
        }
        policy
    }
}

/// Live worker sweep summary for Rust AST episodes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RustAstLiveSweepSummary {
    pub total_episodes: usize,
    pub completed_episodes: usize,
    pub abstained_episodes: usize,
    pub failed_episodes: usize,
    pub episode_receipts: Vec<SynthUserEpisodeReceipt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coroner_diagnoses: Vec<OpenAiCoronerDiagnosis>,
}

/// Combined JSON report emitted when `--app all` runs both `scenario_tree` and `RustAstHylo`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombinedNurseryAllReport {
    pub sql_scenario_tree: ProceduralTreeSweepReport,
    pub rust_ast_hylo: serde_json::Value,
}

fn build_rust_ast_coords(episodes: usize, only_episode: Option<usize>) -> Vec<RustFixture> {
    let mut coords = build_rust_sweep_fixtures(WorldPartition::HeldOutEval, episodes.max(1));
    if let Some(ep_idx) = only_episode {
        coords = if let Some(c) = coords.get(ep_idx).copied() {
            vec![c]
        } else {
            build_rust_sweep_fixtures(WorldPartition::HeldOutEval, ep_idx + 1)
                .into_iter()
                .nth(ep_idx)
                .into_iter()
                .collect()
        };
    }
    coords
}

fn drive_rust_ast_coords_with_env<U, W>(
    coords: &[RustFixture],
    synth_user: &mut U,
    worker: &mut W,
    max_turns: usize,
    decode_policy: portia_runtime::TurnDecodePolicy,
    followup_waves: usize,
    isolation: RustVerifyIsolation,
) -> Result<(RustAstLiveSweepSummary, Vec<usize>)>
where
    U: SynthUserEnv + ?Sized,
    W: WorkerTransport + ?Sized,
{
    let effective_max_turns = max_turns.max(1);
    let mut completed_episodes = 0usize;
    let mut abstained_episodes = 0usize;
    let mut failed_episodes = 0usize;
    let mut failed_indices = Vec::new();
    let mut episode_receipts = Vec::with_capacity(coords.len());

    for (ep_idx, coord) in coords.iter().enumerate() {
        let spec = coord.build_cleanroom_rust_hylo_spec();
        let mut rust_driver = LiveRustAstDailyDriver::from_spec(spec)
            .context("failed constructing LiveRustAstDailyDriver")?
            .with_rustc_isolation(Some(isolation));
        let mut rec = run_synth_user_epistemic_episode_with_decode_policy(
            &mut rust_driver,
            synth_user,
            worker,
            coord,
            effective_max_turns,
            decode_policy,
            true,
            &mut false,
            followup_waves,
        )?;
        if !rust_driver.session().wipeout_diagnoses.is_empty()
            && matches!(
                rec.summary.status,
                SessionOutcomeStatus::Completed | SessionOutcomeStatus::Abstained
            )
        {
            rec.summary.status = if rec.summary.writes_committed > 0 {
                SessionOutcomeStatus::FailedAfterChanges
            } else {
                SessionOutcomeStatus::FailedNoChanges
            };
        }
        match rec.summary.status {
            SessionOutcomeStatus::Completed => completed_episodes += 1,
            SessionOutcomeStatus::Abstained => abstained_episodes += 1,
            SessionOutcomeStatus::FailedNoChanges
            | SessionOutcomeStatus::FailedAfterChanges
            | SessionOutcomeStatus::IncompleteTurnLimit => {
                failed_episodes += 1;
                failed_indices.push(ep_idx);
            }
        }
        episode_receipts.push(rec);
    }

    Ok((
        RustAstLiveSweepSummary {
            total_episodes: coords.len(),
            completed_episodes,
            abstained_episodes,
            failed_episodes,
            episode_receipts,
            coroner_diagnoses: Vec::new(),
        },
        failed_indices,
    ))
}

#[allow(clippy::too_many_arguments)]
fn drive_rust_ast_openai_env<T, W>(
    coords: &[RustFixture],
    synth_user: &mut OpenAiChatSynthUserEnv<T>,
    worker: &mut W,
    max_turns: usize,
    decode_policy: portia_runtime::TurnDecodePolicy,
    followup_waves: usize,
    run_coroner: bool,
    isolation: RustVerifyIsolation,
) -> Result<RustAstLiveSweepSummary>
where
    T: ChatCompletionTransport,
    W: WorkerTransport + ?Sized,
{
    let (mut summary, failed_indices) = drive_rust_ast_coords_with_env(
        coords,
        synth_user,
        worker,
        max_turns,
        decode_policy,
        followup_waves,
        isolation,
    )?;
    if run_coroner {
        for idx in failed_indices {
            let diag = synth_user.diagnose_failed_episode(&summary.episode_receipts[idx])?;
            summary.coroner_diagnoses.push(diag);
        }
    }
    Ok(summary)
}

pub(crate) fn run_rust_ast_nursery_sweep_value(
    cfg: &RustAstSweepRunConfig,
    model: &str,
    cartridge: &CartridgeRequestSpec,
    worker_endpoint: &portia_core::WorkerEndpointSpec,
    launch_options: &WorkerLaunchOptions,
) -> Result<serde_json::Value> {
    let coords = build_rust_ast_coords(cfg.episodes, cfg.only_episode);
    if cfg.self_check || cfg.synth_mode == NurserySynthMode::Oracle {
        let (_receipts, summary) = run_nursery_batch_sweep(&coords, |coord| {
            build_oracle_nursery_policy_for_coordinate(*coord)
        })?;
        return serde_json::to_value(summary).context("serialize NurseryBatchSweepSummary");
    }

    let resolved = resolve_and_inspect_worker_cartridge(model, cartridge, launch_options)?;
    let physical =
        connect_qwen_worker_endpoint(model, &resolved, worker_endpoint, launch_options)?;
    let mut worker = if physical.is_http() {
        let lane = SharedStdioWorkerHandle::qwen_job(physical, 0);
        if let Some(path) = launch_options.trace_jsonl.as_deref() {
            lane.set_trace_jsonl(path)?;
        }
        lane
    } else {
        SharedStdioWorkerHandle::new(physical, "default")
    };

    let decode_policy = cfg.decode_policy();
    let run_result = match cfg.synth_mode {
        NurserySynthMode::Oracle => unreachable!(),
        NurserySynthMode::Deterministic => {
            let mut det = DeterministicStewardUserEnv::new();
            drive_rust_ast_coords_with_env(
                &coords,
                &mut det,
                &mut worker,
                cfg.max_turns,
                decode_policy,
                cfg.followup_waves,
                cfg.isolation,
            )
            .map(|(summary, _)| summary)
        }
        NurserySynthMode::Luna => {
            let transport = CodexExecChatTransport::from_luna_env(cfg.openai_model.as_deref());
            let label = transport
                .model_override()
                .unwrap_or(DEFAULT_CODEX_LUNA_MODEL)
                .to_string();
            let mut env = OpenAiChatSynthUserEnv::new(transport, label);
            drive_rust_ast_openai_env(
                &coords,
                &mut env,
                &mut worker,
                cfg.max_turns,
                decode_policy,
                cfg.followup_waves,
                cfg.run_coroner,
                cfg.isolation,
            )
        }
        NurserySynthMode::OpenAi => {
            let transport = AutoOpenAiTransport::from_env(cfg.openai_model.as_deref())?;
            let label = transport.effective_model_label().to_string();
            let mut env = OpenAiChatSynthUserEnv::new(transport, label);
            drive_rust_ast_openai_env(
                &coords,
                &mut env,
                &mut worker,
                cfg.max_turns,
                decode_policy,
                cfg.followup_waves,
                cfg.run_coroner,
                cfg.isolation,
            )
        }
    };
    worker.close_slot();
    let summary = run_result?;
    serde_json::to_value(summary).context("serialize RustAstLiveSweepSummary")
}
