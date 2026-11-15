//! Genuine On-Policy Oracle Capture Harvester (`portia-cli nursery --oracle-capture-out <PATH>`)
//! assembling a 17-rule `OrientTrunk` + 6-bank `ModePayload` [`CompileCartridgeInputSpec`].
//! Calibration table/column names (`"kiln_glaze_firings"`, `"pipeline_stage_00"`, …) have zero
//! overlap with `examples/*.sqlite` and `sql_matrix::EvalSkin` except `"policy_decision"`.

pub use super::oracle_capture_harvester::OracleRule;
pub(super) use super::oracle_capture_domains::EXTERNAL_CALIBRATION_DOMAINS;
#[cfg(test)]
pub(super) use super::{
    oracle_capture_domains::{open_external_domain_driver, open_train_episode_driver},
    oracle_capture_harvester::{
        execute_expected_steward_rollback, execute_verified_driver_step, validate_terminal_prose,
    },
};

use super::oracle_capture_cold::{
    capture_external_cold_trajectory, capture_external_rollback_trajectory, COLD_MUTATING_TASKS,
    COLD_READONLY_TASKS,
};
use super::oracle_capture_harvester::{
    activation_key, distinct_rows, distinct_suppression_rows, OnPolicyOracleHarvester,
};
use super::oracle_capture_repl::{
    capture_warm_repl_task_boundary_trajectory, capture_wide_probed_schema_trajectory,
    WIDE_CALIBRATION_SHAPES,
};
use super::oracle_capture_train::capture_train_episode_trajectories;
use super::oracle_capture_warm::capture_external_warm_repl_prompts;
use portia_cli::compile::{
    CaptureStatus, CompileCartridgeInputSpec, MountTarget, PipeSlotObligationSpec, SlotRange,
    TokenReadoutContrastSpec,
};
use portia_cli::worker::{CaptureBoundary, StdioQwenWorkerClient};
use anyhow::{bail, Context, Result};
use portia_core::{CartridgeBank, Mode, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Maximum `ScenarioCoordinate` index allowed during oracle calibration (`[12..24]` stays held-out).
pub const MAX_ORACLE_TRAIN_EPISODES: usize = 12;

pub const UNIMODAL_ORACLE_RULES: [(&str, Mode); 17] = [
    ("R0_chitchat_ask", Mode::Ask),
    ("R1_probe_catalog_initial", Mode::Probe),
    ("R2a_probe_after_catalog", Mode::Probe),
    ("R2b_probe_on_join_followup", Mode::Probe),
    ("R2c_probe_second_table_cold_join", Mode::Probe),
    ("R3a_read_after_pragma", Mode::Read),
    ("R3b_read_on_followup_prompt", Mode::Read),
    ("R4_result_readonly_answer", Mode::Result),
    ("R5_abstain_zero_rows", Mode::Abstain),
    ("R6_ask_steward_gate", Mode::Ask),
    ("R6b_ask_after_steward_rollback", Mode::Ask),
    ("R7a_abstain_locked_row", Mode::Abstain),
    ("R7b_abstain_steward_denied", Mode::Abstain),
    ("R8a_write_allow_row", Mode::Write),
    ("R8b_write_steward_granted", Mode::Write),
    ("R9_read_verify_after_write", Mode::Read),
    ("R10_result_after_verify", Mode::Result),
];

/// Anchor tuple read by workspace source-lexicon proptests.
pub const CALIBRATION_LEXICON_ANCHORS: (&str, &str) = ("kiln_glaze_firings", "policy_decision");

#[must_use]
pub const fn is_compiled_structural_payload_boundary(mode: Mode, boundary: &CaptureBoundary) -> bool {
    matches!(boundary, CaptureBoundary::CloseTag { subtoken_index: 0 })
        || (matches!(mode, Mode::Ask) && matches!(boundary, CaptureBoundary::Field))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleCaptureHarvestConfig {
    pub model_family: String,
    pub episodes: usize,
    pub target_layer: Option<usize>,
    pub max_plan_tokens: usize,
    pub widened_slots: usize,
    pub external_domain_limit: Option<usize>,
}

impl Default for OracleCaptureHarvestConfig {
    fn default() -> Self {
        Self {
            model_family: "Qwen/Qwen3.5-0.8B-Base".to_string(),
            episodes: MAX_ORACLE_TRAIN_EPISODES,
            target_layer: None,
            max_plan_tokens: 160,
            widened_slots: 128,
            external_domain_limit: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleCaptureHarvestReceipt {
    pub status: String,
    pub model_family: String,
    pub target_layer: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub external_domains_harvested: usize,
    pub train_episodes_harvested: usize,
    pub total_captured_states: usize,
    pub rule_positive_counts: BTreeMap<String, usize>,
    pub payload_positive_counts: BTreeMap<String, usize>,
    pub rule_distinct_positive_rows: usize,
    pub payload_distinct_positive_rows: usize,
    pub output_path: PathBuf,
}

impl OracleCaptureHarvestReceipt {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self).context("failed to serialize OracleCaptureHarvestReceipt")
    }
}

/// Harvest genuine on-policy `(pre_mlp, residual)` states across external multi-table SQLite
/// domains, wide 12/20-table cold schemas, and train episodes `[0..episodes]`.
pub fn run_oracle_capture_harvest(
    worker: &mut StdioQwenWorkerClient,
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let model_family = worker
        .provenance
        .resolved_model_family
        .clone()
        .unwrap_or_else(|| portia_cli::worker::normalize_model_identifier(&config.model_family));
    let checkpoint_revision = worker.provenance.checkpoint_revision.clone();
    if config.episodes == 0 || config.episodes > MAX_ORACLE_TRAIN_EPISODES {
        bail!(
            "--oracle-capture-out requires --episodes in 1..={} (got {}) so held-out nursery episodes [12..24] stay strictly un-observed",
            MAX_ORACLE_TRAIN_EPISODES,
            config.episodes
        );
    }

    let (resolved_layer, base_intermediate_size, weight_geometry) = worker
        .extract_compiler_weight_geometry_for_optional_layer(config.target_layer)
        .context("failed extracting compiler weight geometry from worker")?;
    let expected_hidden_dim = weight_geometry.norm_weight.len();
    if expected_hidden_dim == 0 {
        bail!("worker weight geometry returned empty norm_weight (hidden_dim == 0)");
    }

    let mut harvester = OnPolicyOracleHarvester::new(
        worker,
        resolved_layer,
        expected_hidden_dim,
        config.max_plan_tokens,
    );
    let domain_count = config
        .external_domain_limit
        .unwrap_or(EXTERNAL_CALIBRATION_DOMAINS.len())
        .clamp(1, EXTERNAL_CALIBRATION_DOMAINS.len());

    // Part A1: External 10-table cold read-only, cold mutating, rollback, and warm REPL workflows.
    for (domain_index, d) in EXTERNAL_CALIBRATION_DOMAINS[..domain_count].iter().enumerate() {
        let explicit_proj = domain_index % 2 == 0;
        for task in COLD_READONLY_TASKS {
            capture_external_cold_trajectory(&mut harvester, d, domain_index, task, true, explicit_proj)?;
        }
        for task in COLD_MUTATING_TASKS {
            capture_external_cold_trajectory(&mut harvester, d, domain_index, task, false, explicit_proj)?;
        }
        for reply in ["ALLOW", "DENY"] {
            capture_external_rollback_trajectory(&mut harvester, d, reply)?;
        }
        capture_warm_repl_task_boundary_trajectory(&mut harvester, d, domain_index)?;
        capture_external_warm_repl_prompts(&mut harvester, d)?;
        eprintln!("[oracle-capture] domain={} states={}", d.main_table, harvester.pre_rows.len());
    }

    // Part A2: Wide cold-schema discovery (12-table & 20x25-table single-table Inspect + cold 2-table JOIN).
    for (table_count, cols_per_table) in WIDE_CALIBRATION_SHAPES {
        capture_wide_probed_schema_trajectory(&mut harvester, table_count, cols_per_table)?;
        eprintln!(
            "[oracle-capture] wide_tables={table_count} cols={cols_per_table} states={}",
            harvester.pre_rows.len()
        );
    }

    // Part B: Multilingual `ScenarioCoordinate` train episodes `[0..config.episodes]`.
    let train_episodes_harvested =
        capture_train_episode_trajectories(&mut harvester, config.episodes)?;

    let total_rows = harvester.pre_rows.len();
    verify_disjoint_router_rule_rows(&harvester)?;

    let mut obligations = Vec::with_capacity(UNIMODAL_ORACLE_RULES.len());
    let mut rule_positive_counts = BTreeMap::new();
    let mut distinct_router_positives = 0usize;
    let mut distinct_payload_positives = 0usize;
    let router_scope_rows: BTreeSet<usize> = harvester.groups.values().flatten().copied().collect();
    let router_bg = distinct_rows(&harvester.pre_rows, harvester.router_background_rows.iter().copied());

    for (idx, (rule_id, mode)) in UNIMODAL_ORACLE_RULES.iter().enumerate() {
        let pos_raw = harvester.groups.get(*rule_id).cloned().unwrap_or_default();
        if pos_raw.is_empty() {
            bail!("unimodal oracle rule {rule_id} collected 0 positive calibration rows");
        }
        let captured_positives = pos_raw.len();
        let pos_idx = distinct_rows(&harvester.pre_rows, pos_raw.into_iter());
        distinct_router_positives += pos_idx.len();
        let pos_keys: BTreeSet<Vec<u64>> = pos_idx.iter().map(|i| activation_key(&harvester.pre_rows[*i])).collect();
        let neg_idx = distinct_suppression_rows(&harvester.pre_rows, router_scope_rows.iter().copied(), &pos_keys);
        rule_positive_counts.insert((*rule_id).to_string(), captured_positives);
        obligations.push(PipeSlotObligationSpec {
            organ: None, readout_contrast: None,
            obligation_id: (*rule_id).to_string(),
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::OrientTrunk)),
            layer: resolved_layer,
            slots: SlotRange::pair(base_intermediate_size + 2 * idx),
            positive_prompt_indices: pos_idx,
            negative_prompt_indices: neg_idx,
            background_prompt_indices: router_bg.clone(),
            v_target: Vec::new(),
            theta_rad: 0.95,
            gate_target: 3.5,
            gate_neg_target: -8.5,
            expected_mode: Some(*mode),
        });
    }

    let payload_slot_base = 2 * UNIMODAL_ORACLE_RULES.len();
    let mut payload_positive_counts = BTreeMap::new();
    let mut payload_tokens = BTreeSet::new();
    let mut next_slot_by_mode: BTreeMap<Mode, usize> = BTreeMap::new();
    for ((mode, boundary, target), rows) in &harvester.payload_groups {
        let obligation_id = format!("payload_{}_{boundary}_{target}", mode.as_str().to_lowercase());
        let captured: BTreeSet<usize> = rows.iter().map(|(idx, _)| *idx).collect();
        let distinct = distinct_rows(&harvester.pre_rows, captured.iter().copied());
        distinct_payload_positives += distinct.len();
        let pos_keys: BTreeSet<Vec<u64>> = distinct.iter().map(|i| activation_key(&harvester.pre_rows[*i])).collect();
        let suppress: Vec<u32> = rows
            .iter()
            .map(|(_, tid)| *tid)
            .filter(|tid| tid != target)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        payload_tokens.insert(*target);
        payload_tokens.extend(&suppress);
        let slot_offset = next_slot_by_mode.entry(*mode).or_insert(payload_slot_base);
        if *slot_offset + 2 > config.widened_slots {
            bail!("payload obligations for {mode:?} exceed widened slot capacity");
        }
        payload_positive_counts.insert(obligation_id.clone(), captured.len());
        obligations.push(PipeSlotObligationSpec {
            organ: None, readout_contrast: Some(TokenReadoutContrastSpec {
                promote_token_ids: vec![*target],
                suppress_token_ids: suppress,
                suppress_weight: 0.6,
            }),
            obligation_id,
            mount: MountTarget::resolved(MountPolicy::DynamicBank(CartridgeBank::ModePayload(*mode))),
            layer: resolved_layer,
            slots: SlotRange::pair(base_intermediate_size + *slot_offset),
            positive_prompt_indices: distinct,
            negative_prompt_indices: distinct_suppression_rows(
                &harvester.pre_rows,
                harvester.payload_scope_rows[mode].iter().copied(),
                &pos_keys,
            ),
            background_prompt_indices: Vec::new(),
            v_target: Vec::new(),
            theta_rad: 0.35,
            gate_target: 3.5,
            gate_neg_target: -8.5,
            expected_mode: Some(*mode),
        });
        *slot_offset += 2;
    }

    eprintln!("[oracle-capture] states={total_rows} obligations={} extracting payload geometry", obligations.len());
    let (_, _, weight_geometry) = harvester
        .worker
        .extract_compiler_weight_geometry_with_tokens(Some(resolved_layer), payload_tokens.into_iter().collect())
        .context("failed extracting payload token readout geometry")?;

    let layer_key = resolved_layer.to_string();
    let compile_input = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations: BTreeMap::from([(layer_key.clone(), harvester.pre_rows)]),
        residuals: Some(BTreeMap::from([(layer_key, harvester.res_rows)])),
        row_states: None,
        obligations: Some(obligations),
        mode_target_vectors: None,
        payload_target_vectors: None,
        required_payload_modes: Mode::ALL.to_vec(),
        capture_row_banks: harvester.row_banks,
        model_family: Some(model_family.clone()),
        checkpoint_revision,
        base_intermediate_size: Some(base_intermediate_size),
        widened_slots: Some(config.widened_slots),
        compiler_weight_geometry: Some(weight_geometry),
        background_activations: None,
        steward_columns: Vec::new(),
        lock_columns: Vec::new(),
        schema_disclosed: false,
        allow_synthetic_fixture_targets: false,
    };

    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent directory {parent:?}"))?;
    }
    let serialized = serde_json::to_string(&compile_input)
        .context("failed to serialize CompileCartridgeInputSpec")?;
    std::fs::write(output_path, serialized)
        .with_context(|| format!("failed writing oracle capture bundle to {output_path:?}"))?;

    Ok(OracleCaptureHarvestReceipt {
        status: "ORACLE_CAPTURE_OK".to_string(),
        model_family,
        target_layer: resolved_layer,
        base_intermediate_size,
        widened_slots: config.widened_slots,
        external_domains_harvested: domain_count,
        train_episodes_harvested,
        total_captured_states: total_rows,
        rule_positive_counts,
        payload_positive_counts,
        rule_distinct_positive_rows: distinct_router_positives,
        payload_distinct_positive_rows: distinct_payload_positives,
        output_path: output_path.to_path_buf(),
    })
}

fn verify_disjoint_router_rule_rows(harvester: &OnPolicyOracleHarvester<'_>) -> Result<()> {
    let mut row_owner: BTreeMap<Vec<u64>, &str> = BTreeMap::new();
    for (rule_id, _) in UNIMODAL_ORACLE_RULES {
        for &idx in harvester.groups.get(rule_id).map(Vec::as_slice).unwrap_or(&[]) {
            let key = activation_key(&harvester.pre_rows[idx]);
            match row_owner.get(&key).copied() {
                Some(other) if other != rule_id => bail!(
                    "unimodal oracle rules {other} and {rule_id} harvested an identical activation row {idx}; the router diodes would be infeasible"
                ),
                Some(_) => {}
                None => {
                    row_owner.insert(key, rule_id);
                }
            }
        }
    }
    Ok(())
}
