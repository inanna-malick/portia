//! Genuine On-Policy Oracle Capture Harvester (`portia-lab nursery --oracle-capture-out <PATH>`)
//! assembling a 17-rule `OrientTrunk` + 6-bank `ModePayload` [`CompileCartridgeInputSpec`].
//! Calibration table/column names (`"kiln_glaze_firings"`, `"pipeline_stage_00"`, …) have zero
//! overlap with `examples/*.sqlite` and `sql_matrix::EvalSkin` except `"policy_decision"`.

pub use super::oracle_rule::{
    is_compiled_structural_payload_boundary, OracleCaptureHarvestConfig,
    OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus, OracleRule,
    CALIBRATION_LEXICON_ANCHORS, MAX_ORACLE_TRAIN_EPISODES,
};
pub(super) use super::oracle_capture_domains::EXTERNAL_CALIBRATION_DOMAINS;
#[cfg(test)]
pub(super) use super::{
    oracle_capture_domains::{open_external_domain_driver, open_train_episode_driver},
    oracle_capture_harvester::{
        execute_expected_steward_rollback, execute_verified_driver_step,
        validate_alternating_chatml_roles, validate_terminal_prose,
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
use anyhow::{bail, Context, Result};
use portia_compiler::cartridge_compile::{
    CaptureStatus, CompileCartridgeInputSpec, CompilerWeightGeometrySpec, MountTarget,
    PipeSlotObligationSpec, SlotRange, TokenReadoutContrastSpec,
};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_compiler::{
    find_latest_hf_snapshot, write_f64_row_matrices_sidecar, CheckpointGeometryOptions,
    Qwen35CheckpointConfig,
};
use portia_core::{CartridgeBank, Mode, MountPolicy};
use portia_runtime::StdioQwenWorkerClient;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn resolve_checkpoint_dir(
    worker: &StdioQwenWorkerClient,
    config: &OracleCaptureHarvestConfig,
    normalized_family: &str,
) -> Result<PathBuf> {
    if let Some(ref explicit) = config.checkpoint_dir {
        if explicit.is_dir() {
            return Ok(explicit.clone());
        }
        bail!("explicit OracleCaptureHarvestConfig.checkpoint_dir {:?} does not exist", explicit);
    }
    if let Some(ref resolved) = worker.provenance.resolved_model_path {
        let p = PathBuf::from(resolved);
        if p.is_dir() {
            return Ok(p);
        }
    }
    let raw_model_path = Path::new(&config.model_family);
    if raw_model_path.is_dir() {
        return Ok(raw_model_path.to_path_buf());
    }
    find_latest_hf_snapshot(normalized_family)
        .or_else(|| find_latest_hf_snapshot(&config.model_family))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "unable to locate local `.safetensors` checkpoint directory for {:?} (pass a local checkpoint path or cache HF snapshot)",
                config.model_family
            )
        })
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
        .unwrap_or_else(|| normalize_model_identifier(&config.model_family));
    let checkpoint_revision = worker.provenance.checkpoint_revision.clone();
    if config.episodes == 0 || config.episodes > MAX_ORACLE_TRAIN_EPISODES {
        bail!(
            "--oracle-capture-out requires --episodes in 1..={} (got {}) so held-out nursery episodes [12..24] stay strictly un-observed",
            MAX_ORACLE_TRAIN_EPISODES,
            config.episodes
        );
    }

    let checkpoint_dir = resolve_checkpoint_dir(worker, config, &model_family)?;
    let qwen_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(&checkpoint_dir)
        .with_context(|| format!("failed reading Qwen3.5 config from {checkpoint_dir:?}"))?;
    let resolved_layer = qwen_cfg.resolve_router_layer(config.target_layer)?;
    let expected_hidden_dim = qwen_cfg.d_model;
    let base_intermediate_size = qwen_cfg.base_intermediate_size;
    if expected_hidden_dim == 0 {
        bail!("checkpoint config returned hidden_dim == 0 at {checkpoint_dir:?}");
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

    for (table_count, cols_per_table) in WIDE_CALIBRATION_SHAPES {
        capture_wide_probed_schema_trajectory(&mut harvester, table_count, cols_per_table)?;
        eprintln!(
            "[oracle-capture] wide_tables={table_count} cols={cols_per_table} states={}",
            harvester.pre_rows.len()
        );
    }

    let train_episodes_harvested =
        capture_train_episode_trajectories(&mut harvester, config.episodes)?;
    let total_rows = harvester.pre_rows.len();
    verify_disjoint_router_rule_rows(&harvester)?;

    let mut obligations = Vec::with_capacity(OracleRule::ALL.len());
    let mut rule_positive_counts = BTreeMap::new();
    let mut distinct_router_positives = 0usize;
    let mut distinct_payload_positives = 0usize;
    let router_scope_rows: BTreeSet<usize> = harvester.groups.values().flatten().copied().collect();
    let router_bg = distinct_rows(&harvester.pre_rows, harvester.router_background_rows.iter().copied());

    for (idx, rule) in OracleRule::ALL.into_iter().enumerate() {
        let mode = rule.expected_mode();
        let pos_raw = harvester.groups.get(&rule).cloned().unwrap_or_default();
        if pos_raw.is_empty() {
            bail!("unimodal oracle rule {rule} collected 0 positive calibration rows");
        }
        let captured_positives = pos_raw.len();
        let pos_idx = distinct_rows(&harvester.pre_rows, pos_raw.into_iter());
        distinct_router_positives += pos_idx.len();
        let pos_keys: BTreeSet<Vec<u64>> = pos_idx.iter().map(|i| activation_key(&harvester.pre_rows[*i])).collect();
        let neg_idx = distinct_suppression_rows(&harvester.pre_rows, router_scope_rows.iter().copied(), &pos_keys);
        rule_positive_counts.insert(rule, captured_positives);
        obligations.push(PipeSlotObligationSpec {
            organ: None,
            readout_contrast: None,
            obligation_id: rule.as_str().to_string(),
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
            expected_mode: Some(mode),
        });
    }

    let payload_slot_base = 2 * OracleRule::ALL.len();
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
            organ: None,
            readout_contrast: Some(TokenReadoutContrastSpec {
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

    let payload_token_vec: Vec<u32> = payload_tokens.into_iter().collect();
    eprintln!(
        "[oracle-capture] states={total_rows} obligations={} extracting pure-Rust checkpoint geometry",
        obligations.len()
    );
    let weight_geometry = CompilerWeightGeometrySpec::extract_from_checkpoint(
        &checkpoint_dir,
        &CheckpointGeometryOptions::new(Some(resolved_layer), &payload_token_vec),
    )
    .with_context(|| format!("failed extracting pure-Rust checkpoint geometry from {checkpoint_dir:?}"))?;

    let out_file_name = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("invalid oracle capture output_path {output_path:?}: missing filename")
        })?;
    let sidecar_file_name = format!("{out_file_name}.activations.safetensors");
    let sidecar_path = output_path.with_file_name(&sidecar_file_name);
    write_f64_row_matrices_sidecar(
        &sidecar_path,
        &BTreeMap::from([
            (format!("activations.{resolved_layer}"), harvester.pre_rows.as_slice()),
            (format!("residuals.{resolved_layer}"), harvester.res_rows.as_slice()),
        ]),
    )
    .with_context(|| format!("failed writing oracle activation sidecar {sidecar_path:?}"))?;

    let compile_input = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations_safetensors: Some(PathBuf::from(sidecar_file_name)),
        activations: BTreeMap::new(),
        residuals: None,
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
    let out_file = std::fs::File::create(output_path)
        .with_context(|| format!("failed creating oracle capture bundle {output_path:?}"))?;
    let mut writer = std::io::BufWriter::new(out_file);
    serde_json::to_writer(&mut writer, &compile_input)
        .context("failed to stream CompileCartridgeInputSpec JSON")?;
    std::io::Write::flush(&mut writer)
        .with_context(|| format!("failed flushing oracle capture bundle to {output_path:?}"))?;

    Ok(OracleCaptureHarvestReceipt {
        status: OracleCaptureHarvestStatus::Ok,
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
    let mut row_owner: BTreeMap<Vec<u64>, OracleRule> = BTreeMap::new();
    for rule in OracleRule::ALL {
        for &idx in harvester.groups.get(&rule).map(Vec::as_slice).unwrap_or(&[]) {
            let key = activation_key(&harvester.pre_rows[idx]);
            match row_owner.get(&key).copied() {
                Some(other) if other != rule => bail!(
                    "unimodal oracle rules {other} and {rule} harvested an identical activation row {idx}; the router diodes would be infeasible"
                ),
                Some(_) => {}
                None => {
                    row_owner.insert(key, rule);
                }
            }
        }
    }
    Ok(())
}
