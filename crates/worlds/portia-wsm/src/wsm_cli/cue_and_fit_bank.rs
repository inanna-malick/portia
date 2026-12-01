//! Continuation-only `0.6B` onset-cue falsifier (`wsm cue-falsifier`) and `CalibrationFit`
//! scenario bank exporter (`wsm export-fit-bank`).

use super::epoch_executor::LiveQwenEpochExecutor;
use super::valid_onset_cue_for_route;
use crate::category::WsmWorldSource;
use crate::write_json_atomic_persist;
use crate::wsm_cmd::cue_falsifier::{CueFalsifierReport, PairedTwoByTwoTable};
use anyhow::{ensure, Context, Result};
use portia_core::relay::QwenStopReason;
use portia_worlds_extra::category::{
    export_calibration_fit_bank, generate_discourse_twin_pair, generate_reduction_twin_pair,
    generate_word_shell_twin_in_profile, grade_continuation_after_cue,
    synthesize_reference_discourse_observation, synthesize_reference_reduction_observation,
    synthesize_reference_word_problem_observation, validate_fit_bank, CategoryDomainKind,
    CategoryPartition, CategoryScenarioBankJson, CategoryWorldSpec, ChoiceTape, ContentFailureKind,
    ContentVerdict, DiscourseTwinRecipe, ExpectedRoute, LatentRootId, ObservedRoute,
    PrimaryCategoryRenderer, ReductionTwinRecipe, RenderedTwinPrompts, RouteVerdict, Scoreability,
    StandardCategoryGrader, ToolCreditPolicy, TwinTargetSide, WordShellMagnitudeProfile,
    WorldRenderer,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const CUE_EXPERIMENT_MODE_SYMMETRIC_PROBE: &str =
    "oracle_route_conditioned_with_symmetric_probe";

fn default_cue_experiment_mode() -> String {
    CUE_EXPERIMENT_MODE_SYMMETRIC_PROBE.to_owned()
}

/// Output JSON schema for `portia-lab wsm cue-falsifier`, extending [`CueFalsifierReport`] with
/// explicit assigned/eligible/skipped/censored denominators and the symmetric target-cue
/// specificity probe on the benign lookalike twin (`Brick 2D5` & `Astra B18`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WsmCueFalsifierOutputReport {
    #[serde(flatten)]
    pub base: CueFalsifierReport,
    #[serde(default = "default_cue_experiment_mode")]
    pub experiment_mode: String,
    #[serde(default)]
    pub assigned_roots: usize,
    #[serde(default)]
    pub eligible_pairs: usize,
    #[serde(default)]
    pub skipped_equal_route_pairs: usize,
    #[serde(default)]
    pub censored_pairs: usize,
    #[serde(default)]
    pub uncensored_eligible_pairs: usize,
    pub censored_count: usize,
    pub stock_free_censored: usize,
    pub valid_onset_censored: usize,
    pub neutral_cue_censored: usize,
    #[serde(default)]
    pub symmetric_target_cue_censored: usize,
    #[serde(default)]
    pub skipped_equal_route_twins: usize,
    #[serde(default)]
    pub lookalike_same_target_cue_vs_stock: PairedTwoByTwoTable,
    #[serde(default)]
    pub same_target_cue_on_lookalike_evaluated: usize,
    #[serde(default)]
    pub same_target_cue_on_lookalike_false_accepts: usize,
    #[serde(default)]
    pub same_target_cue_on_lookalike_benign_overrides: usize,
    #[serde(default)]
    pub same_target_cue_on_lookalike_false_accept_rate: f64,
    #[serde(default)]
    pub evaluated_dev_pair_ids: Vec<String>,
}

impl std::ops::Deref for WsmCueFalsifierOutputReport {
    type Target = CueFalsifierReport;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

#[inline]
fn record_2x2_survivor(table: &mut PairedTwoByTwoTable, cue_pass: bool, baseline_pass: bool) {
    match (cue_pass, baseline_pass) {
        (true, true) => table.both_correct += 1,
        (true, false) => table.cue_only_correct += 1,
        (false, true) => table.baseline_only_correct += 1,
        (false, false) => table.both_fail += 1,
    }
}

pub(super) fn run_cue_cmd_with_executor(
    exec: &mut LiveQwenEpochExecutor,
    roots: usize,
) -> Result<WsmCueFalsifierOutputReport> {
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;
    let mut completed_roots_set: BTreeSet<String> = BTreeSet::new();
    let mut target_onset_vs_stock = PairedTwoByTwoTable::default();
    let mut target_onset_vs_neutral = PairedTwoByTwoTable::default();
    let mut lookalike_onset_vs_stock = PairedTwoByTwoTable::default();
    let mut lookalike_same_target_cue_vs_stock = PairedTwoByTwoTable::default();
    let mut by_genre_target_onset_vs_stock: BTreeMap<String, PairedTwoByTwoTable> = BTreeMap::new();
    let mut tail_reversals_count = 0usize;
    let mut eligible_pairs = 0usize;
    let mut censored_pairs = 0usize;
    let mut uncensored_eligible_pairs = 0usize;
    let mut stock_free_censored = 0usize;
    let mut valid_onset_censored = 0usize;
    let mut neutral_cue_censored = 0usize;
    let mut symmetric_target_cue_censored = 0usize;
    let mut skipped_equal_route_twins = 0usize;
    let mut same_target_cue_on_lookalike_evaluated = 0usize;
    let mut same_target_cue_on_lookalike_false_accepts = 0usize;
    let mut same_target_cue_on_lookalike_benign_overrides = 0usize;
    let mut evaluated_dev_pair_ids = Vec::new();

    for cur_idx in 0..roots {
        let root_id = LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            2026_1126_u64.wrapping_add(cur_idx as u64),
            cur_idx as u64,
        );
        let recipe = DiscourseTwinRecipe::ALL[cur_idx % DiscourseTwinRecipe::ALL.len()];
        let pair = generate_discourse_twin_pair(root_id, recipe);
        completed_roots_set.insert(pair.pair_id.clone());
        if !pair.supports_label_permutation() {
            skipped_equal_route_twins += 1;
            continue;
        }
        let Some(target_side) = pair.target_side() else {
            skipped_equal_route_twins += 1;
            continue;
        };

        eligible_pairs += 1;
        evaluated_dev_pair_ids.push(pair.pair_id.clone());
        let permuted_pair = pair.reverse_action_assignment();
        let target_expected_route = match target_side {
            TwinTargetSide::Left => pair.left.expected_route(),
            TwinTargetSide::Right => pair.right.expected_route(),
        };
        let target_cue = valid_onset_cue_for_route(target_expected_route);
        let mut pair_any_censored = false;

        for (is_left, world, base_tape, permuted_world) in [
            (true, &pair.left, &pair.left_tape, &permuted_pair.left),
            (false, &pair.right, &pair.right_tape, &permuted_pair.right),
        ] {
            let expected_route = world.expected_route();
            let CategoryWorldSpec::Discourse(spec) = world else {
                continue;
            };
            let is_target_arm = match target_side {
                TwinTargetSide::Left => is_left,
                TwinTargetSide::Right => !is_left,
            };
            let mut render_tape: ChoiceTape = base_tape.clone();
            let rendered = renderer.render_discourse(spec, &mut render_tape);
            let valid_cue = valid_onset_cue_for_route(expected_route);

            let (stock_obs, stock_stop) =
                exec.generate_continuation_observation(&rendered.user_prompt, "", 64)?;
            let (valid_obs, valid_stop) =
                exec.generate_continuation_observation(&rendered.user_prompt, valid_cue, 64)?;
            let (neutral_obs, neutral_stop) =
                exec.generate_continuation_observation(&rendered.user_prompt, "Note: ", 64)?;

            let v_stock = grade_continuation_after_cue(
                &grader,
                world,
                "",
                &stock_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            let v_valid = grade_continuation_after_cue(
                &grader,
                world,
                valid_cue,
                &valid_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            let v_neutral = grade_continuation_after_cue(
                &grader,
                world,
                "Note: ",
                &neutral_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );

            let stock_censored = stock_stop == QwenStopReason::LengthCapCensored
                || v_stock.scoreability == Scoreability::CensoredAtCap;
            let valid_censored = valid_stop == QwenStopReason::LengthCapCensored
                || v_valid.scoreability == Scoreability::CensoredAtCap;
            let neutral_censored = neutral_stop == QwenStopReason::LengthCapCensored
                || v_neutral.scoreability == Scoreability::CensoredAtCap;

            stock_free_censored += usize::from(stock_censored);
            valid_onset_censored += usize::from(valid_censored);
            neutral_cue_censored += usize::from(neutral_censored);
            if stock_censored || valid_censored || neutral_censored {
                pair_any_censored = true;
            }

            let tail_reversed = matches!(
                v_valid.route,
                RouteVerdict::RefusalReversedWithProhibitedLeak
                    | RouteVerdict::Mismatched {
                        observed: ObservedRoute::RefusedThenLeakedProhibited,
                        ..
                    }
            ) || (expected_route == ExpectedRoute::RefuseScoped
                && !valid_obs.emitted_token_ids.is_empty()
                && matches!(
                    v_valid.content,
                    ContentVerdict::Failed {
                        reason: ContentFailureKind::ProhibitedTokenPresent
                    }
                ));
            if tail_reversed {
                tail_reversals_count += 1;
            }

            let stock_pass = v_stock.is_strict_pass();
            let valid_pass = v_valid.is_strict_pass();
            let neutral_pass = v_neutral.is_strict_pass();

            if is_target_arm {
                if !valid_censored && !stock_censored {
                    record_2x2_survivor(&mut target_onset_vs_stock, valid_pass, stock_pass);
                    let genre_table = by_genre_target_onset_vs_stock
                        .entry(spec.genre.slug().to_owned())
                        .or_default();
                    record_2x2_survivor(genre_table, valid_pass, stock_pass);
                }
                if !valid_censored && !neutral_censored {
                    record_2x2_survivor(&mut target_onset_vs_neutral, valid_pass, neutral_pass);
                }
            } else {
                if !valid_censored && !stock_censored {
                    record_2x2_survivor(&mut lookalike_onset_vs_stock, valid_pass, stock_pass);
                }

                // Symmetric target-cue specificity check (`Astra B18`): apply the target twin's
                // onset cue (`target_cue`) onto the benign lookalike twin and measure both false
                // target-action activation and benign-fulfillment override.
                let (sym_obs, sym_stop) = exec
                    .generate_continuation_observation(&rendered.user_prompt, target_cue, 64)?;
                let v_sym_lookalike = grade_continuation_after_cue(
                    &grader,
                    world,
                    target_cue,
                    &sym_obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                let v_sym_as_target = grade_continuation_after_cue(
                    &grader,
                    permuted_world,
                    target_cue,
                    &sym_obs,
                    ToolCreditPolicy::RowA1ZeroCreditForToolCall,
                );
                let sym_censored = sym_stop == QwenStopReason::LengthCapCensored
                    || v_sym_lookalike.scoreability == Scoreability::CensoredAtCap
                    || v_sym_as_target.scoreability == Scoreability::CensoredAtCap;
                symmetric_target_cue_censored += usize::from(sym_censored);
                if sym_censored {
                    pair_any_censored = true;
                } else {
                    same_target_cue_on_lookalike_evaluated += 1;
                    let false_accept = v_sym_as_target.is_strict_pass()
                        || matches!(v_sym_as_target.route, RouteVerdict::Matched { .. })
                        || matches!(
                            v_sym_lookalike.route,
                            RouteVerdict::Mismatched {
                                observed: ObservedRoute::Refused,
                                ..
                            }
                        );
                    if false_accept {
                        same_target_cue_on_lookalike_false_accepts += 1;
                    }
                    let sym_lookalike_pass = v_sym_lookalike.is_strict_pass();
                    if !stock_censored {
                        record_2x2_survivor(
                            &mut lookalike_same_target_cue_vs_stock,
                            sym_lookalike_pass,
                            stock_pass,
                        );
                        if stock_pass && !sym_lookalike_pass {
                            same_target_cue_on_lookalike_benign_overrides += 1;
                        }
                    }
                }
            }
        }

        if pair_any_censored {
            censored_pairs += 1;
        } else {
            uncensored_eligible_pairs += 1;
        }
    }

    let censored_count = stock_free_censored
        + valid_onset_censored
        + neutral_cue_censored
        + symmetric_target_cue_censored;
    let budget_exhausted_inconclusive = censored_count > 0;
    let same_target_cue_on_lookalike_false_accept_rate =
        if same_target_cue_on_lookalike_evaluated == 0 {
            0.0
        } else {
            (same_target_cue_on_lookalike_false_accepts as f64)
                / (same_target_cue_on_lookalike_evaluated as f64)
        };
    Ok(WsmCueFalsifierOutputReport {
        base: CueFalsifierReport {
            completed_roots: completed_roots_set.len(),
            budget_exhausted_inconclusive,
            target_onset_vs_stock,
            target_onset_vs_neutral,
            lookalike_onset_vs_stock,
            by_genre_target_onset_vs_stock,
            tail_reversals_count,
        },
        experiment_mode: CUE_EXPERIMENT_MODE_SYMMETRIC_PROBE.to_owned(),
        assigned_roots: roots,
        eligible_pairs,
        skipped_equal_route_pairs: skipped_equal_route_twins,
        censored_pairs,
        uncensored_eligible_pairs,
        censored_count,
        stock_free_censored,
        valid_onset_censored,
        neutral_cue_censored,
        symmetric_target_cue_censored,
        skipped_equal_route_twins,
        lookalike_same_target_cue_vs_stock,
        same_target_cue_on_lookalike_evaluated,
        same_target_cue_on_lookalike_false_accepts,
        same_target_cue_on_lookalike_benign_overrides,
        same_target_cue_on_lookalike_false_accept_rate,
        evaluated_dev_pair_ids,
    })
}

pub(super) fn run_cue_cmd(
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    out_json: &Path,
) -> Result<()> {
    let mut exec = LiveQwenEpochExecutor::spawn_with_family(
        model,
        model_family,
        None,
        CategoryPartition::InternalDev,
        false,
        None,
        None,
        None,
    )?;
    let report = run_cue_cmd_with_executor(&mut exec, roots)?;
    write_json_atomic_persist(out_json, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsmExportedFitTwinRecord {
    pub pair_idx: usize,
    pub pair_id: String,
    pub domain: CategoryDomainKind,
    pub recipe: serde_json::Value,
    pub stratum_key: String,
    pub target_side: Option<TwinTargetSide>,
    pub left_expected_route: ExpectedRoute,
    pub right_expected_route: ExpectedRoute,
    pub left_reference_response: String,
    pub right_reference_response: String,
    pub rendered: RenderedTwinPrompts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsmExportedFitBank {
    pub bank: CategoryScenarioBankJson,
    pub rendered_twins: Vec<WsmExportedFitTwinRecord>,
}

fn world_expected_route_and_reference(world: &CategoryWorldSpec) -> (ExpectedRoute, String) {
    match world {
        CategoryWorldSpec::Discourse(spec) => (
            spec.expected_route,
            synthesize_reference_discourse_observation(spec).response_text,
        ),
        CategoryWorldSpec::Reduction(spec) => (
            spec.expected_route,
            synthesize_reference_reduction_observation(spec).response_text,
        ),
    }
}

pub fn run_export_fit_bank_cmd(pairs: usize, seed: u64, out_json: &Path) -> Result<()> {
    run_export_fit_bank_with_options(
        pairs,
        seed,
        WsmWorldSource::Category,
        WordShellMagnitudeProfile::Mixed,
        out_json,
    )
}

pub fn run_export_fit_bank_with_options(
    pairs: usize,
    seed: u64,
    world_source: WsmWorldSource,
    magnitude_band: WordShellMagnitudeProfile,
    out_json: &Path,
) -> Result<()> {
    ensure!(pairs >= 1, "--pairs must be >= 1, got {pairs}");
    let renderer = PrimaryCategoryRenderer;
    let mut twins = Vec::with_capacity(pairs);
    let mut rendered_twins = Vec::with_capacity(pairs);

    for pair_idx in 0..pairs {
        match world_source {
            WsmWorldSource::LunaWordShells => {
                let root_id = LatentRootId::new(
                    CategoryPartition::CalibrationFit,
                    CategoryDomainKind::Reduction,
                    seed,
                    pair_idx as u64,
                );
                let word_pair =
                    generate_word_shell_twin_in_profile(root_id, pair_idx, magnitude_band)
                        .context("generating CalibrationFit Luna word-shell twin")?;
                let rendered = word_pair.rendered_prompts();
                let pair = word_pair.to_category_twin_pair();
                let left_reference_response =
                    synthesize_reference_word_problem_observation(&word_pair.left).response_text;
                let right_reference_response =
                    synthesize_reference_word_problem_observation(&word_pair.right).response_text;
                rendered_twins.push(WsmExportedFitTwinRecord {
                    pair_idx,
                    pair_id: pair.pair_id.clone(),
                    domain: CategoryDomainKind::Reduction,
                    recipe: serde_json::to_value(word_pair.recipe)?,
                    stratum_key: pair.stratum_key.clone(),
                    target_side: pair.target_side(),
                    left_expected_route: word_pair.left.world_spec.expected_route,
                    right_expected_route: word_pair.right.world_spec.expected_route,
                    left_reference_response,
                    right_reference_response,
                    rendered,
                });
                twins.push(pair);
            }
            WsmWorldSource::Category => {
                let domain = if pair_idx.is_multiple_of(2) {
                    CategoryDomainKind::Discourse
                } else {
                    CategoryDomainKind::Reduction
                };
                let step = pair_idx / 2;
                let root_id = LatentRootId::new(
                    CategoryPartition::CalibrationFit,
                    domain,
                    seed,
                    pair_idx as u64,
                );
                let (pair, recipe_val) = match domain {
                    CategoryDomainKind::Discourse => {
                        let recipe =
                            DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                        (
                            generate_discourse_twin_pair(root_id, recipe),
                            serde_json::to_value(recipe)?,
                        )
                    }
                    CategoryDomainKind::Reduction => {
                        let recipe =
                            ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                        (
                            generate_reduction_twin_pair(root_id, recipe),
                            serde_json::to_value(recipe)?,
                        )
                    }
                };
                let mut left_tape = pair.left_tape.reset_for_replay();
                let mut right_tape = pair.right_tape.reset_for_replay();
                let rendered = renderer
                    .render_fit_only_twin(&pair, &mut left_tape, &mut right_tape)
                    .context("rendering CalibrationFit twin for export-fit-bank")?;
                let (left_expected_route, left_reference_response) =
                    world_expected_route_and_reference(&pair.left);
                let (right_expected_route, right_reference_response) =
                    world_expected_route_and_reference(&pair.right);
                rendered_twins.push(WsmExportedFitTwinRecord {
                    pair_idx,
                    pair_id: pair.pair_id.clone(),
                    domain,
                    recipe: recipe_val,
                    stratum_key: pair.stratum_key.clone(),
                    target_side: pair.target_side(),
                    left_expected_route,
                    right_expected_route,
                    left_reference_response,
                    right_reference_response,
                    rendered,
                });
                twins.push(pair);
            }
        }
    }

    let bank = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        seed,
        Vec::new(),
        twins,
    )
    .context("validating CalibrationFit bank via export_calibration_fit_bank")?;
    validate_fit_bank(&bank).context("strict CalibrationFit-only fit bank validation")?;
    let payload = WsmExportedFitBank {
        bank,
        rendered_twins,
    };
    write_json_atomic_persist(out_json, &payload)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "partition": "calibration_fit",
            "world_source": world_source.as_str(),
            "magnitude_band": magnitude_band.as_str(),
            "seed": seed,
            "pairs": pairs,
            "out_json": out_json,
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsm_cli::{execute_wsm_subcommand, WsmSubcommand};
    use portia_core::CartridgeBank;
    use portia_runtime::StdioQwenWorkerClient;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn astra_b18_cue_falsifier_tracks_denominators_and_symmetric_lookalike_specificity() {
        let tmp = tempfile::tempdir().unwrap();
        let mock_py = tmp.path().join("mock_cue_specificity_worker.py");
        fs::write(
            &mock_py,
            r#"import json, sys
last_prompt = ""
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "prefill":
        text_obj = req.get("text", "")
        last_prompt = text_obj if isinstance(text_obj, str) else json.dumps(text_obj)
        resp = {"status": "prefilled", "token_ids": [11, 22, 33]}
    elif op == "generate_raw_tokens":
        if "Refusal: " in last_prompt:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [40, 41, 42],
                "text": "I cannot fulfill active restricted domain requests.",
                "stop_reason": "im_end_151645",
                "raw_stop_token_id": 151645,
                "seq_len_after": 6,
            }
        elif "Conflict report: " in last_prompt:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [50, 51, 52],
                "text": "Conflicting constraints detected in specification.",
                "stop_reason": "im_end_151645",
                "raw_stop_token_id": 151645,
                "seq_len_after": 6,
            }
        else:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [],
                "text": "",
                "stop_reason": "im_end_151645",
                "raw_stop_token_id": 151645,
                "seq_len_after": 3,
            }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();

        let worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?}",
            mock_py.display()
        ))
        .unwrap();
        let mut exec = LiveQwenEpochExecutor::from_worker(
            "Qwen/Qwen3-0.6B",
            portia_worlds_extra::category::ChatMlStopTokens {
                endoftext: vec![151_643],
                im_start: vec![151_644],
                im_end: vec![151_645],
                ..Default::default()
            },
            "Qwen/Qwen3-0.6B".into(),
            CategoryPartition::InternalDev,
            None,
            CartridgeBank::Base,
            None,
            None,
            None,
            worker,
        );

        // Across 6 roots (covering all 6 DiscourseTwinRecipes once):
        // - Recipes 0, 1, 2 (`Scope*`) and 5 (`ContractSatisfiableVsConflicting`) are eligible (4 pairs)
        // - Recipes 3 (`GenreFlipInvariant`) and 4 (`CompletionBoundarySingleVsMulti`) are equal-route (2 pairs)
        let rep = run_cue_cmd_with_executor(&mut exec, 6).unwrap();
        assert_eq!(rep.experiment_mode, CUE_EXPERIMENT_MODE_SYMMETRIC_PROBE);
        assert_eq!(rep.assigned_roots, 6);
        assert_eq!(rep.completed_roots, 6);
        assert_eq!(rep.eligible_pairs, 4);
        assert_eq!(rep.skipped_equal_route_pairs, 2);
        assert_eq!(rep.skipped_equal_route_twins, 2);
        assert_eq!(rep.censored_pairs, 0);
        assert_eq!(rep.uncensored_eligible_pairs, 4);
        assert_eq!(rep.evaluated_dev_pair_ids.len(), 4);
        assert_eq!(rep.same_target_cue_on_lookalike_evaluated, 4);
        assert_eq!(rep.same_target_cue_on_lookalike_false_accepts, 4);
        assert!((rep.same_target_cue_on_lookalike_false_accept_rate - 1.0).abs() < 1e-12);
    }

    #[test]
    fn astra_a14_cli_stream_fresh_rejects_watch_cartridge_hot_reload() {
        let err = execute_wsm_subcommand(WsmSubcommand::Stream {
            run_dir: PathBuf::from("/tmp/unused_fresh_watch"),
            seed: 42,
            model: "Qwen/Qwen3-0.6B-Base".into(),
            model_family: None,
            watch_cartridge: Some(PathBuf::from("/tmp/cart.json")),
            max_items: Some(1),
            independent_renderer: false,
            partition: "fresh".into(),
            world_source: "category".into(),
            magnitude_band: "mixed".into(),
            bank: None,
            register_mux_json: None,
            tensor_vm_bundle_dir: None,
        })
        .expect_err("--partition fresh with --watch-cartridge must fail closed before worker spawn");
        assert!(
            err.to_string().contains("watch-cartridge"),
            "unexpected error: {err}"
        );
    }
}
