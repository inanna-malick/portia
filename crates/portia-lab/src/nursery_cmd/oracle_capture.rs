//! Genuine On-Policy Oracle Capture Harvester (`portia-lab nursery --oracle-capture-out <PATH>`)
//! assembling a 20-rule `OrientTrunk` + 6-bank `ModePayload` [`CompileCartridgeInputSpec`].
//! Calibration table/column names (`"kiln_glaze_firings"`, `"pipeline_stage_00"`, …) have zero
//! overlap with `examples/*.sqlite` and `sql_matrix::EvalSkin` except `"write_guard"`.

pub use super::oracle_rule::{
    is_compiled_structural_payload_boundary, OracleCaptureHarvestConfig,
    OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus, OracleRule,
    CALIBRATION_LEXICON_ANCHORS, MAX_ORACLE_TRAIN_EPISODES,
};
pub(super) use super::oracle_capture_domains::EXTERNAL_CALIBRATION_DOMAINS;
#[cfg(test)]
pub(super) use super::{
    oracle_capture_domains::{
        open_external_domain_driver, open_plain_unguarded_domain_driver, open_train_episode_driver,
    },
    oracle_capture_harvester::{
        execute_expected_steward_rollback, execute_verified_driver_step,
        validate_alternating_chatml_roles, validate_terminal_prose,
    },
};

#[path = "oracle_capture_obligations.rs"]
pub(crate) mod obligations;
#[path = "oracle_capture_parallel.rs"]
pub(crate) mod parallel;
#[path = "oracle_capture_realworld.rs"]
pub(crate) mod realworld;

pub use parallel::{
    run_oracle_capture_harvest_configured, run_oracle_capture_harvest_with_factory,
};

use super::oracle_capture_harvester::{activation_key, OnPolicyOracleHarvester};
use anyhow::{bail, Context, Result};
use obligations::assemble_oracle_obligations;
use parallel::{
    build_canonical_work_units, execute_work_unit_into_shard, merge_shards_in_canonical_order,
};
use portia_compiler::cartridge_compile::{
    CaptureStatus, CompileCartridgeInputSpec, CompilerWeightGeometrySpec,
};
use portia_compiler::model_identity::normalize_model_identifier;
use portia_compiler::{
    find_latest_hf_snapshot, write_f64_row_matrices_sidecar, CheckpointGeometryOptions,
    Qwen35CheckpointConfig,
};
use portia_core::Mode;
use portia_runtime::StdioQwenWorkerClient;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(super) struct HarvestGeometrySetup {
    pub(super) model_family: String,
    pub(super) checkpoint_revision: Option<String>,
    pub(super) checkpoint_dir: PathBuf,
    pub(super) resolved_layer: usize,
    pub(super) expected_hidden_dim: usize,
    pub(super) base_intermediate_size: usize,
}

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

pub(super) fn prepare_harvest_geometry(
    worker: &StdioQwenWorkerClient,
    config: &OracleCaptureHarvestConfig,
) -> Result<HarvestGeometrySetup> {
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
    Ok(HarvestGeometrySetup {
        model_family,
        checkpoint_revision,
        checkpoint_dir,
        resolved_layer,
        expected_hidden_dim,
        base_intermediate_size,
    })
}

/// Harvest genuine on-policy `(pre_mlp, residual)` states across external multi-table SQLite
/// domains, plain/analytical/error-repair real-world roots, wide 12/20-table cold schemas, and
/// train episodes `[0..episodes]`.
pub fn run_oracle_capture_harvest(
    worker: &mut StdioQwenWorkerClient,
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let setup = prepare_harvest_geometry(worker, config)?;
    let domain_count = config
        .external_domain_limit
        .unwrap_or(EXTERNAL_CALIBRATION_DOMAINS.len())
        .clamp(1, EXTERNAL_CALIBRATION_DOMAINS.len());
    let (units, train_episodes_harvested) = build_canonical_work_units(domain_count, config.episodes);
    let mut shards = Vec::with_capacity(units.len());
    for unit in &units {
        shards.push(execute_work_unit_into_shard(
            worker,
            unit,
            setup.resolved_layer,
            setup.expected_hidden_dim,
            config.max_plan_tokens,
        )?);
    }
    let mut harvester = OnPolicyOracleHarvester::new(
        worker,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        config.max_plan_tokens,
    );
    merge_shards_in_canonical_order(&mut harvester, shards);
    finalize_oracle_capture_harvest(
        harvester,
        &setup,
        config,
        domain_count,
        train_episodes_harvested,
        output_path,
    )
}

pub(super) fn finalize_oracle_capture_harvest(
    harvester: OnPolicyOracleHarvester<'_>,
    setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    domain_count: usize,
    train_episodes_harvested: usize,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let total_rows = harvester.pre_rows.len();
    verify_disjoint_router_rule_rows(&harvester)?;
    let assembled = assemble_oracle_obligations(
        &harvester,
        setup.resolved_layer,
        setup.base_intermediate_size,
        config.widened_slots,
    )?;
    eprintln!(
        "[oracle-capture] states={total_rows} obligations={} extracting pure-Rust checkpoint geometry",
        assembled.obligations.len()
    );
    let weight_geometry = CompilerWeightGeometrySpec::extract_from_checkpoint(
        &setup.checkpoint_dir,
        &CheckpointGeometryOptions::new(Some(setup.resolved_layer), &assembled.payload_token_vec),
    )
    .with_context(|| {
        format!("failed extracting pure-Rust checkpoint geometry from {:?}", setup.checkpoint_dir)
    })?;

    let out_file_name = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid oracle capture output_path {output_path:?}"))?;
    let sidecar_file_name = format!("{out_file_name}.activations.safetensors");
    let sidecar_path = output_path.with_file_name(&sidecar_file_name);
    write_f64_row_matrices_sidecar(
        &sidecar_path,
        &BTreeMap::from([
            (format!("activations.{}", setup.resolved_layer), harvester.pre_rows.as_slice()),
            (format!("residuals.{}", setup.resolved_layer), harvester.res_rows.as_slice()),
        ]),
    )
    .with_context(|| format!("failed writing oracle activation sidecar {sidecar_path:?}"))?;

    let compile_input = CompileCartridgeInputSpec {
        status: CaptureStatus::Activations,
        activations_safetensors: Some(PathBuf::from(sidecar_file_name)),
        activations: BTreeMap::new(),
        residuals: None,
        row_states: None,
        obligations: Some(assembled.obligations),
        mode_target_vectors: None,
        payload_target_vectors: None,
        required_payload_modes: Mode::ALL.to_vec(),
        capture_row_banks: harvester.row_banks,
        model_family: Some(setup.model_family.clone()),
        checkpoint_revision: setup.checkpoint_revision.clone(),
        base_intermediate_size: Some(setup.base_intermediate_size),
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
        model_family: setup.model_family.clone(),
        target_layer: setup.resolved_layer,
        base_intermediate_size: setup.base_intermediate_size,
        widened_slots: config.widened_slots,
        external_domains_harvested: domain_count,
        train_episodes_harvested,
        total_captured_states: total_rows,
        rule_positive_counts: assembled.rule_positive_counts,
        payload_positive_counts: assembled.payload_positive_counts,
        rule_distinct_positive_rows: assembled.distinct_router_positives,
        payload_distinct_positive_rows: assembled.distinct_payload_positives,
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
