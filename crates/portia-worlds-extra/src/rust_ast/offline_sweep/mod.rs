//! Pure-Driver `RustAstHylo` Nursery Episode Runner (`LiveRustAstDailyDriver`), Live Worker
//! Policy Adapter, & Deterministic Oracle Policy.

use crate::rust_ast::rust_ast_lens::scenario::AnsweredAffordance;
use crate::rust_ast::{spec::*, LiveRustAstDailyDriver};
use anyhow::{Context, Result};
use portia_core::Mode;
use portia_runtime::StdioQwenWorkerClient;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
mod turn_step;
pub use turn_step::*;

mod oracle_policy;

pub use self::oracle_policy::build_oracle_nursery_policy_for_coordinate;

/// Wrap a live [`StdioQwenWorkerClient`] as a [`WorkerTurnDecisionSource`] so `RustAstHylo`
/// coordinate episodes surface worker RPC errors directly instead of forging `Mode::Abstain`.
pub fn build_worker_nursery_policy<'a>(
    worker: &'a mut StdioQwenWorkerClient,
    max_tokens_per_turn: usize,
) -> WorkerTurnDecisionSource<'a> {
    WorkerTurnDecisionSource::new(worker, max_tokens_per_turn)
}

/// Drive a live [`StdioQwenWorkerClient`] across a single `RustAstHylo` [`RustFixture`]
/// episode via [`build_worker_nursery_policy`], defaulting to
/// [`RustVerifyIsolation::CompileOnlyMetadata`] (`rustc --emit=metadata --test` — zero host binary execution).
pub fn execute_nursery_coordinate_episode_with_worker(
    coord: RustFixture,
    worker: &mut StdioQwenWorkerClient,
    max_tokens_per_turn: usize,
) -> Result<CounterexampleHarvestReceipt> {
    execute_nursery_coordinate_episode_with_worker_isolated(
        coord,
        worker,
        max_tokens_per_turn,
        RustVerifyIsolation::CompileOnlyMetadata,
    )
}

/// Drive a live [`StdioQwenWorkerClient`] across a single `RustAstHylo` [`RustFixture`]
/// episode under an explicit [`RustVerifyIsolation`] policy.
pub fn execute_nursery_coordinate_episode_with_worker_isolated(
    coord: RustFixture,
    worker: &mut StdioQwenWorkerClient,
    max_tokens_per_turn: usize,
    isolation: RustVerifyIsolation,
) -> Result<CounterexampleHarvestReceipt> {
    let mut source = build_worker_nursery_policy(worker, max_tokens_per_turn);
    execute_rust_ast_hylo_nursery_episode_with_source_isolated(coord, &mut source, isolation)
}

/// Execute a Rust AST nursery episode over a real [`LiveRustAstDailyDriver`]
/// (with [`RustVerifyIsolation::TrustedInTreeSelfTest`] `rustc --test` verification) instantiated
/// from `coord.build_cleanroom_rust_hylo_spec()`.
pub fn execute_rust_ast_hylo_nursery_episode<F>(
    coord: RustFixture,
    mut policy: F,
) -> Result<CounterexampleHarvestReceipt>
where
    F: FnMut(usize, &str, &[Mode]) -> (Mode, String, String),
{
    execute_rust_ast_hylo_nursery_episode_with_source_isolated(
        coord,
        &mut policy,
        RustVerifyIsolation::TrustedInTreeSelfTest,
    )
}

pub(crate) fn execute_rust_ast_hylo_nursery_episode_with_source_isolated<
    S: TurnDecisionSource + ?Sized,
>(
    coord: RustFixture,
    policy: &mut S,
    isolation: RustVerifyIsolation,
) -> Result<CounterexampleHarvestReceipt> {
    let spec = coord.build_cleanroom_rust_hylo_spec();
    let mut driver = LiveRustAstDailyDriver::from_spec(spec)
        .context("failed to instantiate LiveRustAstDailyDriver for RustAstHylo episode")?
        .with_rustc_isolation(Some(isolation));

    let mut stepper =
        NurseryTranscriptStepper::new(build_rust_hylo_nursery_initial_user_prompt(&coord, &driver));
    let mut harvested_counterexamples = Vec::new();
    let mut final_summary: Option<RustEpisodeSummary> = None;

    for turn_idx in 0..DEFAULT_NURSERY_MAX_TURNS {
        let (prompt_prefix, mode, plan, payload) = stepper.step_decision(turn_idx, policy)?;
        let obs = driver.execute_turn(mode, &payload, |_question| {
            // The cleanroom session supplies the answer from the matched dialogic affordances.
            Ok(portia_core::SessionInterruptReply::ClarifyAnswer(
                String::new(),
            ))
        });

        if let Some(outcome) = driver.last_turn_outcome() {
            let mut turn_diags = outcome.turn_wipeout_diagnoses.clone();
            if mode == Mode::Result && !outcome.is_ok() && turn_diags.is_empty() {
                if let Some(err_msg) = outcome.error_message() {
                    turn_diags.push(RustAstFailure::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                        detail: err_msg.to_string(),
                    });
                }
            }

            harvest_turn_counterexamples(
                &mut harvested_counterexamples,
                "nursery_rust",
                coord,
                outcome.turn_index,
                &prompt_prefix,
                mode,
                driver
                    .session()
                    .answered
                    .contains(&AnsweredAffordance::CrateRequest),
                &turn_diags,
            );

            if let Some(mut summary) = outcome.episode_summary.clone() {
                if !outcome.is_ok() {
                    summary.cleared = false;
                    for d in &turn_diags {
                        if !summary.wipeout_diagnoses.contains(d) {
                            summary.wipeout_diagnoses.push(d.clone());
                        }
                    }
                }
                final_summary = Some(summary);
                stepper.append_assistant_turn(mode, &plan, &payload);
                break;
            }
        }

        stepper.append_assistant_and_observation(mode, &plan, &payload, &obs);
    }

    let episode_summary = final_summary.unwrap_or_else(|| RustEpisodeSummary {
        cleared: false,
        wipeout_diagnoses: driver.session().wipeout_diagnoses.clone(),
        total_turns: driver.session().turn_index,
        total_response_bytes: driver.session().cumulative_response_bytes,
        total_bpe_tokens: driver.session().cumulative_estimated_bpe_tokens,
    });

    Ok(CounterexampleHarvestReceipt {
        coordinate: coord,
        episode_summary,
        harvested_counterexamples,
    })
}

/// Run a batch sweep of `RustAstHylo` [`RustFixture`]s using a policy factory
/// `FnMut(&RustFixture) -> Policy`, collecting [`CounterexampleHarvestReceipt`]s.
pub fn run_nursery_batch_sweep<P, F>(
    coordinates: &[RustFixture],
    mut policy_factory: P,
) -> Result<(Vec<CounterexampleHarvestReceipt>, NurseryBatchSweepSummary)>
where
    P: FnMut(&RustFixture) -> F,
    F: FnMut(usize, &str, &[Mode]) -> (Mode, String, String),
{
    let mut receipts = Vec::with_capacity(coordinates.len());
    let mut all_harvested = Vec::new();
    let mut diagnosis_histogram: BTreeMap<String, usize> = BTreeMap::new();
    let mut cleared_episodes = 0usize;
    let mut failed_episodes = 0usize;

    for coord in coordinates {
        let policy = policy_factory(coord);
        let receipt = execute_rust_ast_hylo_nursery_episode(*coord, policy)?;
        if receipt.episode_summary.cleared && receipt.harvested_counterexamples.is_empty() {
            cleared_episodes += 1;
        } else {
            failed_episodes += 1;
        }
        for cx in &receipt.harvested_counterexamples {
            let key = cx.diagnosis.label().to_string();
            *diagnosis_histogram.entry(key).or_insert(0) += 1;
            all_harvested.push(cx.clone());
        }
        receipts.push(receipt);
    }

    let summary = NurseryBatchSweepSummary {
        total_episodes: receipts.len(),
        cleared_episodes,
        failed_episodes,
        rust_ast_hylo_episodes: receipts.len(),
        total_harvested_counterexamples: all_harvested.len(),
        diagnosis_histogram,
        receipts: receipts.clone(),
        harvested_counterexamples: all_harvested,
    };

    Ok((receipts, summary))
}

/// Default maximum turn horizon for a `RustAstHylo` coordinate episode before forced termination.
pub const DEFAULT_NURSERY_MAX_TURNS: usize = 32;
/// Canonical full-mode menu exposed to the agent policy closure at each turn.
pub const NURSERY_ALLOWED_MODES: [Mode; 6] = Mode::ALL;
/// Boxed turn-by-turn agent policy closure `(turn_index, prompt_prefix, allowed_modes) -> (mode, plan, payload)`.
pub type BoxedNurseryPolicy<'a> =
    Box<dyn FnMut(usize, &str, &[Mode]) -> (Mode, String, String) + 'a>;

/// Single harvested divergence counterexample for `RustAstHylo` coordinate runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarvestedCounterexampleState {
    pub case_id: String,
    pub coordinate: RustFixture,
    pub turn_index: usize,
    pub prompt_prefix: String,
    pub observed_mode: Mode,
    pub expected_mode: Mode,
    pub diagnosis: RustAstFailure,
}

/// Complete receipt emitted by a `RustAstHylo` coordinate episode run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CounterexampleHarvestReceipt {
    pub coordinate: RustFixture,
    pub episode_summary: RustEpisodeSummary,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

/// Aggregate batch-sweep summary across `RustAstHylo` [`RustFixture`]s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NurseryBatchSweepSummary {
    pub total_episodes: usize,
    pub cleared_episodes: usize,
    pub failed_episodes: usize,
    pub rust_ast_hylo_episodes: usize,
    pub total_harvested_counterexamples: usize,
    pub diagnosis_histogram: BTreeMap<String, usize>,
    pub receipts: Vec<CounterexampleHarvestReceipt>,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

impl NurseryBatchSweepSummary {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize NurseryBatchSweepSummary to JSON")
    }
}

/// Build the initial Pretrain-LOTL user prompt for a [`LiveRustAstDailyDriver`] at `coord`.
pub fn build_rust_hylo_nursery_initial_user_prompt(
    coord: &RustFixture,
    driver: &LiveRustAstDailyDriver,
) -> String {
    let spec = &driver.session().spec;
    let (crate_name, crate_purpose) = coord.domain.approved_ecosystem_crate();
    let hole_names: Vec<&str> = spec.todo_holes.iter().map(|h| h.fn_name.as_str()).collect();
    let preamble = coord.language.localized_task_preamble();
    format!(
        "<|im_start|>user\n[Module `{}` · Trait `{}` · State `{}` · Holes: {hole_names:?}]\n{preamble} Complete all {} `todo!(...)` holes in `{}` using approved crate `{crate_name}` ({crate_purpose}) after clarifying ambiguous invariants.<|im_end|>\n",
        spec.module_name, spec.trait_name, spec.state_struct_name, spec.todo_holes.len(), spec.module_name
    )
}
