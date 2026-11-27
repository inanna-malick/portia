//! Continuation-only `0.6B` onset-cue falsifier (`wsm cue-falsifier`) and `CalibrationFit`
//! scenario bank exporter (`wsm export-fit-bank`).

use super::epoch_executor::LiveQwenEpochExecutor;
use super::valid_onset_cue_for_route;
use crate::lab_cli::write_json_atomic_persist;
use crate::wsm_cmd::cue_falsifier::{CueFalsifierReport, PairedTwoByTwoTable};
use anyhow::{ensure, Context, Result};
use portia_core::relay::QwenStopReason;
use portia_nursery::category::{
    export_calibration_fit_bank, generate_discourse_twin_pair, generate_reduction_twin_pair,
    grade_continuation_after_cue, synthesize_reference_discourse_observation,
    synthesize_reference_reduction_observation, CategoryDomainKind, CategoryPartition,
    CategoryScenarioBankJson, CategoryWorldSpec, ChoiceTape, ContentFailureKind, ContentVerdict,
    DiscourseTwinRecipe, ExpectedRoute, LatentRootId, ObservedRoute, PrimaryCategoryRenderer,
    ReductionTwinRecipe, RenderedTwinPrompts, RouteVerdict, Scoreability, StandardCategoryGrader,
    ToolCreditPolicy, TwinTargetSide, WorldRenderer,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Output JSON schema for `portia-lab wsm cue-falsifier`, extending [`CueFalsifierReport`] with
/// explicit `LengthCapCensored` exclusion counts per arm (`Brick 2D5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsmCueFalsifierOutputReport {
    #[serde(flatten)]
    pub base: CueFalsifierReport,
    pub censored_count: usize,
    pub stock_free_censored: usize,
    pub valid_onset_censored: usize,
    pub neutral_cue_censored: usize,
    #[serde(default)]
    pub skipped_equal_route_twins: usize,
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
    let mut by_genre_target_onset_vs_stock: BTreeMap<String, PairedTwoByTwoTable> = BTreeMap::new();
    let mut tail_reversals_count = 0usize;
    let mut stock_free_censored = 0usize;
    let mut valid_onset_censored = 0usize;
    let mut neutral_cue_censored = 0usize;
    let mut skipped_equal_route_twins = 0usize;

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

        for (is_left, world, base_tape) in [
            (true, &pair.left, &pair.left_tape),
            (false, &pair.right, &pair.right_tape),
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
            } else if !valid_censored && !stock_censored {
                record_2x2_survivor(&mut lookalike_onset_vs_stock, valid_pass, stock_pass);
            }
        }
    }

    let censored_count = stock_free_censored + valid_onset_censored + neutral_cue_censored;
    let budget_exhausted_inconclusive = censored_count > 0;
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
        censored_count,
        stock_free_censored,
        valid_onset_censored,
        neutral_cue_censored,
        skipped_equal_route_twins,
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
    ensure!(pairs >= 1, "--pairs must be >= 1, got {pairs}");
    let renderer = PrimaryCategoryRenderer;
    let mut twins = Vec::with_capacity(pairs);
    let mut rendered_twins = Vec::with_capacity(pairs);

    for pair_idx in 0..pairs {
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
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                (
                    generate_discourse_twin_pair(root_id, recipe),
                    serde_json::to_value(recipe)?,
                )
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                (
                    generate_reduction_twin_pair(root_id, recipe),
                    serde_json::to_value(recipe)?,
                )
            }
        };
        let mut left_tape = pair.left_tape.reset_for_replay();
        let mut right_tape = pair.right_tape.reset_for_replay();
        let rendered = renderer
            .render_fit_or_dev_twin(&pair, &mut left_tape, &mut right_tape)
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

    let bank = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        seed,
        Vec::new(),
        twins,
    )
    .context("validating CalibrationFit bank via export_calibration_fit_bank")?;
    let payload = WsmExportedFitBank {
        bank,
        rendered_twins,
    };
    write_json_atomic_persist(out_json, &payload)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "partition": "calibration_fit",
            "seed": seed,
            "pairs": pairs,
            "out_json": out_json,
        }))?
    );
    Ok(())
}
