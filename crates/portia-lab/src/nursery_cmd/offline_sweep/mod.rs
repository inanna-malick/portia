//! Pure-Driver `RustAstHylo` Nursery Episode Runner (`LiveRustAstDailyDriver`), Live Worker
//! Policy Adapter, & Deterministic Oracle Policy.

use super::*;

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

/// Drive a live [`StdioQwenWorkerClient`] across a single `RustAstHylo` [`ScenarioCoordinate`]
/// episode via [`build_worker_nursery_policy`].
pub fn execute_nursery_coordinate_episode_with_worker(
    coord: ScenarioCoordinate,
    worker: &mut StdioQwenWorkerClient,
    max_tokens_per_turn: usize,
) -> Result<CounterexampleHarvestReceipt> {
    let mut source = build_worker_nursery_policy(worker, max_tokens_per_turn);
    execute_nursery_coordinate_episode_with_source(coord, &mut source)
}

/// Execute an `AppType::RustAstHylo` nursery episode over a real [`LiveRustAstDailyDriver`]
/// (with `rustc --test` verification enabled) instantiated from `coord.build_cleanroom_rust_hylo_spec()`.
pub fn execute_rust_ast_hylo_nursery_episode<F>(
    coord: ScenarioCoordinate,
    mut policy: F,
) -> Result<CounterexampleHarvestReceipt>
where
    F: FnMut(usize, &str, &[Mode]) -> (Mode, String, String),
{
    execute_rust_ast_hylo_nursery_episode_with_source(coord, &mut policy)
}

pub(crate) fn execute_rust_ast_hylo_nursery_episode_with_source<S: TurnDecisionSource + ?Sized>(
    coord: ScenarioCoordinate,
    policy: &mut S,
) -> Result<CounterexampleHarvestReceipt> {
    let spec = coord.build_cleanroom_rust_hylo_spec();
    let mut driver = LiveRustAstDailyDriver::from_spec(spec)
        .context("failed to instantiate LiveRustAstDailyDriver for RustAstHylo episode")?
        .with_rustc_verification(true);

    let mut stepper =
        NurseryTranscriptStepper::new(build_rust_hylo_nursery_initial_user_prompt(&coord, &driver));
    let mut harvested_counterexamples = Vec::new();
    let mut final_summary: Option<ScenarioEpisodeSummary> = None;

    for turn_idx in 0..DEFAULT_NURSERY_MAX_TURNS {
        let (prompt_prefix, mode, plan, payload) = stepper.step_decision(turn_idx, policy)?;
        let obs = driver.execute_turn(mode, &payload, |_question| {
            // The cleanroom session supplies the answer from the matched dialogic affordances.
            Ok(portia_core::SessionInterruptReply::ClarifyAnswer(String::new()))
        });

        if let Some(outcome) = driver.last_turn_outcome() {
            let mut turn_diags = outcome.turn_wipeout_diagnoses.clone();
            if mode == Mode::Result && !outcome.is_ok() && turn_diags.is_empty() {
                if let Some(err_msg) = outcome.error_message() {
                    turn_diags.push(
                        ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                            detail: err_msg.to_string(),
                        },
                    );
                }
            }

            harvest_turn_counterexamples(
                &mut harvested_counterexamples,
                "nursery_rust",
                coord,
                outcome.turn_index,
                &prompt_prefix,
                mode,
                driver.session().requested_ecosystem_crate,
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

    let episode_summary = final_summary.unwrap_or_else(|| ScenarioEpisodeSummary {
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

/// Run a batch sweep of `RustAstHylo` [`ScenarioCoordinate`]s using a policy factory
/// `FnMut(&ScenarioCoordinate) -> Policy`, collecting [`CounterexampleHarvestReceipt`]s.
pub fn run_nursery_batch_sweep<P, F>(
    coordinates: &[ScenarioCoordinate],
    mut policy_factory: P,
) -> Result<(Vec<CounterexampleHarvestReceipt>, NurseryBatchSweepSummary)>
where
    P: FnMut(&ScenarioCoordinate) -> F,
    F: FnMut(usize, &str, &[Mode]) -> (Mode, String, String),
{
    let mut receipts = Vec::with_capacity(coordinates.len());
    let mut all_harvested = Vec::new();
    let mut diagnosis_histogram: BTreeMap<String, usize> = BTreeMap::new();
    let mut cleared_episodes = 0usize;
    let mut failed_episodes = 0usize;
    let mut rust_ast_hylo_episodes = 0usize;

    for coord in coordinates {
        if coord.app_type == AppType::RustAstHylo {
            rust_ast_hylo_episodes += 1;
        }
        let policy = policy_factory(coord);
        let receipt = execute_nursery_coordinate_episode(*coord, policy)?;
        if receipt.episode_summary.cleared && receipt.harvested_counterexamples.is_empty() {
            cleared_episodes += 1;
        } else {
            failed_episodes += 1;
        }
        for cx in &receipt.harvested_counterexamples {
            let key = format!("{:?}", cx.diagnosis)
                .split(['{', '('])
                .next()
                .unwrap_or("Unknown")
                .trim()
                .to_string();
            *diagnosis_histogram.entry(key).or_insert(0) += 1;
            all_harvested.push(cx.clone());
        }
        receipts.push(receipt);
    }

    let summary = NurseryBatchSweepSummary {
        total_episodes: receipts.len(),
        cleared_episodes,
        failed_episodes,
        rust_ast_hylo_episodes,
        total_harvested_counterexamples: all_harvested.len(),
        diagnosis_histogram,
        receipts: receipts.clone(),
        harvested_counterexamples: all_harvested,
    };

    Ok((receipts, summary))
}
