//! Genuine On-Policy Procedural Counterfactual Oracle Capture Harvester
//! (`portia-lab nursery --oracle-capture-out <PATH>`) assembling the unimodal `OrientTrunk`
//! (paired slots, `four-degree orientation target`) + 6-bank `ModePayload` + `ModePlan` [`CompileCartridgeInputSpec`]
//! strictly from `WorldPartition::CalibrationTrain`.

pub use self::harvester::{validate_calibration_payload, ValidatedCalibrationPayload};
pub use procedural::CalibrationTrajectoryVariant;
pub(in crate::nursery_cmd) use procedural::calibration_world_count;
pub use self::rule::{
    is_compiled_structural_payload_boundary, OracleCaptureHarvestConfig,
    OracleCaptureHarvestReceipt, OracleCaptureHarvestStatus,
    DEFAULT_ORACLE_CAPTURE_SEED, MAX_ORACLE_TRAIN_EPISODES,
};
#[cfg(test)]
pub(in crate::nursery_cmd) use self::harvester::{
    execute_verified_driver_step, validate_alternating_chatml_roles, validate_terminal_prose,
};

pub(crate) mod checkpoint;
pub use checkpoint::open_capture_tokenizer;
#[cfg(test)]
mod contract_tests;
pub(crate) mod isobar_bridge;
pub(crate) mod harvester;
pub(crate) mod obligations;
pub(crate) mod parallel;
pub(crate) mod procedural;
pub mod rebind;
pub(in crate::nursery_cmd) mod rule;

pub use parallel::{
    run_oracle_capture_harvest_configured, run_oracle_capture_harvest_with_factory,
};
pub use rebind::{rebind_oracle_capture_bundle, OracleCaptureRebindConfig};

use self::harvester::{evidence, OnPolicyOracleHarvester};
pub use self::harvester::evidence::RuleSupport;
use self::procedural::build_procedural_work_units;
use anyhow::{bail, ensure, Context, Result};
use obligations::assemble_oracle_obligations;
use parallel::merge_shards_in_canonical_order;
use portia_compiler::cartridge_compile::{
    CaptureScope, CaptureStatus, CompileCartridgeInputSpec, CompilerWeightGeometrySpec,
};
use portia_compiler::model_identity::{parse_recorded_model_family, RuntimeProvenance};
use portia_compiler::{
    find_latest_hf_snapshot, write_f64_sidecar_views, CheckpointGeometryOptions, SidecarRows,
    QwenCheckpointConfig,
};
use portia_core::{Mode, ModelFamily};
use portia_arch::wire::deployment::InstalledSubstrate;
use portia_runtime::{SharedStdioWorkerHandle, StdioQwenWorkerClient, WorkerTransport};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(crate) fn activation_sidecar_name(output_path: &Path) -> Result<String> {
    let name = output_path.file_name().and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid oracle capture output_path {output_path:?}"))?;
    Ok(format!("{name}.activations.safetensors"))
}

pub struct HarvestGeometrySetup {
    pub(super) model_family: String,
    pub(super) wire_style: portia_core::QwenTurnWireStyle,
    thinking_tokens: portia_core::bpe::QwenThinkingTokens,
    pub(super) checkpoint_revision: Option<String>,
    pub checkpoint_dir: PathBuf,
    physical_acquisition: Option<(portia_arch::wire::deployment::InstalledSubstrate,
        BTreeMap<u32, super::scenario_tree::RecordedSqlSource>)>,
    tokenizer: checkpoint::CaptureTokenizer,
    plan: portia_sql::recipes::LoweredSqlCircuitPlan,
    pub(super) aux_layer: Option<usize>,
    pub(super) resolved_layer: usize,
    pub(super) expected_hidden_dim: usize,
    pub(super) base_intermediate_size: usize,
}

/// Identity and tokenizer export belong to the physical producer. All model execution
/// goes through the slot-scoped WorkerTransport, including joint replay after acquisition.
pub trait CaptureWorker: WorkerTransport {
    fn capture_provenance(&mut self, model: &str) -> portia_runtime::Result<RuntimeProvenance>;
    fn bind_requested_model(&mut self, model: &str);
    fn effective_tokenizer_json(&mut self) -> portia_runtime::Result<Vec<u8>>;
    fn measured_installed_substrate(&mut self) -> portia_runtime::Result<InstalledSubstrate>;
    fn is_remote(&self) -> bool;
    fn is_http(&self) -> bool { false }
    fn launch_command(&self) -> Option<Vec<String>>;
}

impl CaptureWorker for StdioQwenWorkerClient {
    fn capture_provenance(&mut self, model: &str) -> portia_runtime::Result<RuntimeProvenance> {
        if self.provenance.effective_tokenizer_sha256.is_none() {
            self.handshake_runtime_metadata(model)?;
        }
        Ok(self.provenance.clone())
    }

    fn bind_requested_model(&mut self, model: &str) { self.provenance.requested_model = model.to_owned(); }
    fn effective_tokenizer_json(&mut self) -> portia_runtime::Result<Vec<u8>> { Self::effective_tokenizer_json(self) }
    fn measured_installed_substrate(&mut self) -> portia_runtime::Result<InstalledSubstrate> { Self::measured_installed_substrate(self) }
    fn is_remote(&self) -> bool { Self::is_remote(self) }
    fn launch_command(&self) -> Option<Vec<String>> { Self::launch_command(self).map(<[_]>::to_vec) }
}

impl CaptureWorker for SharedStdioWorkerHandle {
    fn capture_provenance(&mut self, model: &str) -> portia_runtime::Result<RuntimeProvenance> {
        self.physical().capture_provenance(model)
    }

    fn bind_requested_model(&mut self, model: &str) { self.physical().bind_requested_model(model); }
    fn effective_tokenizer_json(&mut self) -> portia_runtime::Result<Vec<u8>> { self.physical().effective_tokenizer_json() }
    fn measured_installed_substrate(&mut self) -> portia_runtime::Result<InstalledSubstrate> { self.physical().measured_installed_substrate() }
    fn is_remote(&self) -> bool { self.physical().is_remote() }
    fn is_http(&self) -> bool { self.physical().is_http() }
    fn launch_command(&self) -> Option<Vec<String>> { self.physical().launch_command() }
}

fn resolve_checkpoint_dir(
    provenance: &RuntimeProvenance,
    config: &OracleCaptureHarvestConfig,
    normalized_family: &str,
) -> Result<PathBuf> {
    if let Some(ref explicit) = config.checkpoint_dir {
        if explicit.is_dir() {
            return Ok(explicit.clone());
        }
        bail!(
            "explicit OracleCaptureHarvestConfig.checkpoint_dir {:?} does not exist",
            explicit
        );
    }
    if let Some(ref resolved) = provenance.resolved_model_path {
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

/// A legacy custom worker can omit its protocol identity. Keep the caller's hint on the
/// same provenance object used by capture, replay and thinking-token selection.
pub fn bind_capture_protocols<'a>(
    configured: &str,
    workers: impl IntoIterator<Item = &'a mut RuntimeProvenance>,
) -> Result<()> {
    let requested = parse_recorded_model_family(Some(configured))?
        .filter(|family| !matches!(family, ModelFamily::CustomRepo(_)));
    let mut anchor = None;
    for (slot, worker) in workers.into_iter().enumerate() {
        let actual = worker.protocol_family();
        if let Some(expected) = &requested {
            if let Some(actual) = &actual {
                ensure!(actual == expected,
                    "capture worker {slot} reports protocol family {actual} but capture requests {expected}");
            } else {
                worker.requested_model = expected.canonical_id();
            }
        }
        let effective = actual.or_else(|| requested.clone());
        if slot == 0 {
            anchor = effective;
        } else {
            ensure!(effective == anchor,
                "capture worker {slot} protocol family {effective:?} differs from the first worker {anchor:?}");
        }
    }
    Ok(())
}

pub fn prepare_harvest_geometry<'a, W: CaptureWorker + 'a>(
    workers: impl IntoIterator<Item = &'a mut W>,
    config: &OracleCaptureHarvestConfig,
) -> Result<HarvestGeometrySetup> {
    let mut workers: Vec<_> = workers.into_iter().collect();
    let mut sources = workers.iter_mut().map(|lane| lane.capture_provenance(&config.model_family))
        .collect::<Result<Vec<_>, _>>()?;
    bind_capture_protocols(&config.model_family, &mut sources)?;
    for (lane, source) in workers.iter_mut().zip(&sources) {
        lane.bind_requested_model(&source.requested_model);
    }
    let (worker, peers) = sources.split_first().context("oracle capture requires a worker")?;
    let digest = worker.effective_tokenizer_sha256.clone()
        .context("capture worker did not identify its effective tokenizer")?;
    for (i, peer) in peers.iter().enumerate() {
        ensure!(peer.effective_tokenizer_sha256.as_deref() == Some(&digest),
            "capture worker {} effective tokenizer differs from the first worker", i + 1);
    }
    let model_family = worker.resolved_model_family.clone()
        .or_else(|| worker.protocol_family())
        .map(|family| family.canonical_id())
        .context("capture requires an identified checkpoint family")?;
    let wire_style = worker.qwen_turn_wire_style();
    let checkpoint_revision = worker.checkpoint_revision.clone();
    let checkpoint_dir = resolve_checkpoint_dir(worker, config, &model_family)?;
    // Named lanes can share one resident PID. Authenticate each producer once against
    // the exact local shards used for topology and capture publication.
    let with_rollouts = !config.rollout_reports.is_empty();
    let mut producers = BTreeMap::new();
    for lane in &mut workers {
        if with_rollouts || lane.is_http() {
            let pid = lane.worker_pid().context("capture worker lacks physical PID")?;
            producers.entry(pid).or_insert(&mut **lane);
        }
    }
    let physical_acquisition = if producers.is_empty() { None } else {
        let path = checkpoint_dir.canonicalize()?;
        let target = InstalledSubstrate::read(&path)?;
        let mut checkpoints = BTreeMap::from([(path, target.clone())]);
        let mut sources = BTreeMap::new();
        for (pid, lane) in producers {
            let actual = if with_rollouts {
                let (source, actual) = super::scenario_tree::RecordedSqlSource::acquire(lane, &mut checkpoints)?;
                sources.insert(pid, source);
                actual
            } else {
                lane.measured_installed_substrate()?
            };
            ensure!(actual == target, "capture checkpoint shards differ from the installed weights on worker {pid}");
        }
        Some((target, sources))
    };
    let qwen_cfg = QwenCheckpointConfig::from_checkpoint_dir(&checkpoint_dir)
        .with_context(|| format!("failed reading Qwen checkpoint config from {checkpoint_dir:?}"))?;
    let resolved_layer = qwen_cfg.resolve_router_layer(config.target_layer)?;
    let expected_hidden_dim = qwen_cfg.d_model;
    let base_intermediate_size = qwen_cfg.base_intermediate_size;
    if expected_hidden_dim == 0 {
        bail!("checkpoint config returned hidden_dim == 0 at {checkpoint_dir:?}");
    }
    let tokenizer = checkpoint::CaptureTokenizer::from_export(
        workers[0].effective_tokenizer_json()?, digest, &checkpoint_dir,
    )?;
    let compute_dtype = |provenance: &RuntimeProvenance| -> Result<portia_core::ComputeDtype> {
        provenance.dtype.as_deref().map(portia_core::ComputeDtype::parse_canonical).transpose()?
            .or_else(|| provenance.compatibility_key.as_deref().map(|key| key.compute_dtype()))
            .context("capture worker must identify its compute dtype")
    };
    let worker_dtype = compute_dtype(worker)?;
    let compatibility = portia_compiler::model_identity::compute_snapshot_compatibility_key(
        &checkpoint_dir, Some(&model_family), worker_dtype, None,
    )?;
    for (slot, active) in sources.iter().enumerate() {
        ensure!(compute_dtype(active)? == worker_dtype &&
            active.checkpoint_revision == checkpoint_revision,
            "capture worker {slot} has different checkpoint revision or compute dtype");
        if !config.rollout_reports.is_empty() {
            let p = active;
            let first = worker;
            ensure!(p.cartridge_mounted == first.cartridge_mounted && p.cartridge_sha256 == first.cartridge_sha256
                && p.measured_hello.as_ref().and_then(|h| h.mounted_banks_sha256.as_ref())
                    == first.measured_hello.as_ref().and_then(|h| h.mounted_banks_sha256.as_ref()),
                "capture worker {slot} has a different original acquisition cartridge");
        }
        if let Some(expected) = active.compatibility_key.as_deref() {
            ensure!(expected.checkpoint_config_sha256() == compatibility.checkpoint_config_sha256()
                && expected.tokenizer_sha256() == compatibility.tokenizer_sha256()
                && expected.canonical_model_family() == compatibility.canonical_model_family()
                && expected.compute_dtype() == compatibility.compute_dtype(),
                "capture checkpoint differs from worker {slot} compatibility key");
        }
    }
    let topology = portia_compiler::ir::PlanTopologyWitness::from_checkpoint_config(compatibility, &qwen_cfg);
    let backend = tokenizers::Tokenizer::from_bytes(&tokenizer.bytes).map_err(anyhow::Error::msg)?;
    let plan = portia_sql::recipes::elaborate_sql_scale_circuit_plan(
        &backend, &topology, (&qwen_cfg).into(), None, resolved_layer, None, wire_style,
    ).context("elaborating SQL circuit plan from the worker tokenizer and checkpoint topology")?;
    Ok(HarvestGeometrySetup {
        thinking_tokens: worker.qwen_thinking_tokens(),
        physical_acquisition,
        aux_layer: plan.aux_layer,
        plan,
        tokenizer,
        model_family,
        wire_style,
        checkpoint_revision,
        checkpoint_dir,
        resolved_layer,
        expected_hidden_dim,
        base_intermediate_size,
    })
}

/// Harvest genuine on-policy `(pre_mlp, residual)` states directly from procedural counterfactual
/// `CalibrationTrain` scenario-trees (`1..=MAX_ORACLE_TRAIN_EPISODES`).
pub fn run_oracle_capture_harvest(
    worker: &mut StdioQwenWorkerClient,
    config: &OracleCaptureHarvestConfig,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let (units, train_episodes_harvested, branch_nodes_harvested) = build_procedural_work_units(
        config.channel,
        config.scale_band,
        config.episodes,
        config.seed,
        config.load_bank_trees.as_deref(),
        config.rewriter.as_ref(),
        config.luna_concurrency,
        config.blind_schema,
    )?;
    anyhow::ensure!(config.worker_sharing != crate::WorkerSharing::FrontierBatch,
        "frontier oracle capture requires a worker factory");
    let setup = prepare_harvest_geometry([&mut *worker], config)?;
    run_oracle_capture_harvest_with_units(
        worker,
        &setup,
        config,
        &units,
        train_episodes_harvested,
        branch_nodes_harvested,
        output_path,
    )
}

pub fn run_oracle_capture_harvest_with_units(
    worker: &mut impl CaptureWorker,
    setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    units: &[procedural::ProceduralHarvestWorkUnit],
    train_episodes_harvested: usize,
    branch_nodes_harvested: usize,
    output_path: &Path,
) -> Result<OracleCaptureHarvestReceipt> {
    let checkpoints = checkpoint::Checkpoints::open(output_path, setup, config, units, &parallel::frontier::ReferenceAcquisition::Scalar, [(0, &mut *worker)])?;
    let mut ordered_shards: Vec<Option<parallel::HarvesterShard>> =
        (0..units.len()).map(|_| None).collect();
    for group in procedural::partition_isobar_unit_groups(units) {
        for (idx, shard) in parallel::execute_unit_group_with_checkpoints(
            &checkpoints,
            setup,
            worker,
            0,
            units,
            &group,
            config.max_plan_tokens,
            config.max_thinking_tokens,
        )? {
            ordered_shards[idx] = Some(shard);
        }
    }
    let shards: Vec<_> = ordered_shards
        .into_iter()
        .enumerate()
        .map(|(idx, s)| s.with_context(|| format!("missing capture shard {idx}")))
        .collect::<Result<_>>()?;
    let mut harvester = OnPolicyOracleHarvester::new_with_aux_layer(
        &setup.tokenizer.harness, worker,
        setup.aux_layer,
        setup.resolved_layer,
        setup.expected_hidden_dim,
        config.max_plan_tokens,
    )?
    .with_wire_style(setup.wire_style)
    .with_max_thinking_tokens(config.max_thinking_tokens);
    merge_shards_in_canonical_order(&mut harvester, shards, false)?;
    let result = finalize_oracle_capture_harvest(
        harvester,
        setup,
        config,
        units,
        train_episodes_harvested,
        branch_nodes_harvested,
        &checkpoints,
        None,
    )?;
    checkpoints.finish()?;
    Ok(result)
}

#[derive(serde::Serialize)]
pub(super) struct OracleCaptureBundleJson {
    #[serde(flatten)]
    pub(super) compile_input: CompileCartridgeInputSpec,
    #[serde(flatten)]
    pub(super) tokenizer: checkpoint::TokenizerBinding,
    pub(super) reference_decode_policy: portia_runtime::TurnDecodePolicy,
    pub(super) operational_tape: harvester::tape::OperationalTape,
    pub(super) oracle_decisions: Vec<evidence::OracleDecision>,
    pub(super) router_mode_first_tokens: BTreeMap<u32, portia_core::Mode>,
    pub(super) calibration_worlds: Vec<procedural::CalibrationWorldFingerprint>,
    pub(super) room_counts_by_depth: BTreeMap<usize, usize>,
    pub(super) rule_support: BTreeMap<portia_sql_types::EpistemicRuleTag, RuleSupport>,
    pub(super) observation_fork_arms: BTreeMap<String, Vec<evidence::ObservationArm>>,
    pub(super) sibling_pairs: evidence::VerifiedPairs,
    pub(super) capture_row_token_ids: Vec<u32>,
    pub(super) empty_result_fork_rows: Vec<usize>,
    pub(super) nonempty_result_fork_rows: Vec<usize>,
}

impl<'de> serde::Deserialize<'de> for OracleCaptureBundleJson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error as _;
        let mut map = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
        fn take_required<E: serde::de::Error>(
            map: &mut serde_json::Map<String, serde_json::Value>,
            key: &'static str,
        ) -> std::result::Result<serde_json::Value, E> {
            map.remove(key).ok_or_else(|| E::missing_field(key))
        }
        fn decode_required<T: serde::de::DeserializeOwned, E: serde::de::Error>(
            map: &mut serde_json::Map<String, serde_json::Value>,
            key: &'static str,
        ) -> std::result::Result<T, E> {
            serde_json::from_value(take_required::<E>(map, key)?).map_err(E::custom)
        }
        let mut tok_map = serde_json::Map::with_capacity(2);
        tok_map.insert(
            "effective_tokenizer".into(),
            take_required::<D::Error>(&mut map, "effective_tokenizer")?,
        );
        tok_map.insert(
            "effective_tokenizer_sha256".into(),
            take_required::<D::Error>(&mut map, "effective_tokenizer_sha256")?,
        );
        let tokenizer: checkpoint::TokenizerBinding =
            serde_json::from_value(serde_json::Value::Object(tok_map)).map_err(D::Error::custom)?;
        let reference_decode_policy = decode_required::<_, D::Error>(&mut map, "reference_decode_policy")?;
        let operational_tape = decode_required::<_, D::Error>(&mut map, "operational_tape")?;
        let oracle_decisions = decode_required::<_, D::Error>(&mut map, "oracle_decisions")?;
        let router_mode_first_tokens = decode_required::<_, D::Error>(&mut map, "router_mode_first_tokens")?;
        let calibration_worlds = decode_required::<_, D::Error>(&mut map, "calibration_worlds")?;
        let room_counts_by_depth = decode_required::<_, D::Error>(&mut map, "room_counts_by_depth")?;
        let rule_support = decode_required::<_, D::Error>(&mut map, "rule_support")?;
        let observation_fork_arms = decode_required::<_, D::Error>(&mut map, "observation_fork_arms")?;
        let sibling_pairs = decode_required::<_, D::Error>(&mut map, "sibling_pairs")?;
        let capture_row_token_ids = decode_required::<_, D::Error>(&mut map, "capture_row_token_ids")?;
        let empty_result_fork_rows = decode_required::<_, D::Error>(&mut map, "empty_result_fork_rows")?;
        let nonempty_result_fork_rows = decode_required::<_, D::Error>(&mut map, "nonempty_result_fork_rows")?;
        let lowered_circuit_plan = match map.remove("lowered_circuit_plan") {
            None | Some(serde_json::Value::Null) => None,
            Some(plan_val) => Some(serde_json::value::to_raw_value(&plan_val).map_err(D::Error::custom)?),
        };
        let mut compile_input: CompileCartridgeInputSpec =
            serde_json::from_value(serde_json::Value::Object(map)).map_err(D::Error::custom)?;
        compile_input.lowered_circuit_plan = lowered_circuit_plan;
        Ok(Self {
            compile_input,
            tokenizer,
            reference_decode_policy,
            operational_tape,
            oracle_decisions,
            router_mode_first_tokens,
            calibration_worlds,
            room_counts_by_depth,
            rule_support,
            observation_fork_arms,
            sibling_pairs,
            capture_row_token_ids,
            empty_result_fork_rows,
            nonempty_result_fork_rows,
        })
    }
}

impl OracleCaptureBundleJson {
    pub(super) fn from_json_slice(bytes: &[u8]) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct OverlayFields {
            effective_tokenizer: String,
            effective_tokenizer_sha256: String,
            reference_decode_policy: portia_runtime::TurnDecodePolicy,
            operational_tape: harvester::tape::OperationalTape,
            oracle_decisions: Vec<evidence::OracleDecision>,
            router_mode_first_tokens: BTreeMap<u32, portia_core::Mode>,
            calibration_worlds: Vec<procedural::CalibrationWorldFingerprint>,
            room_counts_by_depth: BTreeMap<usize, usize>,
            rule_support: BTreeMap<portia_sql_types::EpistemicRuleTag, RuleSupport>,
            observation_fork_arms: BTreeMap<String, Vec<evidence::ObservationArm>>,
            sibling_pairs: evidence::VerifiedPairs,
            capture_row_token_ids: Vec<u32>,
            empty_result_fork_rows: Vec<usize>,
            nonempty_result_fork_rows: Vec<usize>,
        }
        let overlay: OverlayFields = serde_json::from_slice(bytes)?;
        let tokenizer: checkpoint::TokenizerBinding = serde_json::from_value(serde_json::json!({
            "effective_tokenizer": overlay.effective_tokenizer,
            "effective_tokenizer_sha256": overlay.effective_tokenizer_sha256,
        }))?;
        let mut compile_input: CompileCartridgeInputSpec = serde_json::from_slice(bytes)?;
        compile_input.sibling_pairs = None;
        compile_input.oracle_decisions.clear();
        Ok(Self {
            compile_input,
            tokenizer,
            reference_decode_policy: overlay.reference_decode_policy,
            operational_tape: overlay.operational_tape,
            oracle_decisions: overlay.oracle_decisions,
            router_mode_first_tokens: overlay.router_mode_first_tokens,
            calibration_worlds: overlay.calibration_worlds,
            room_counts_by_depth: overlay.room_counts_by_depth,
            rule_support: overlay.rule_support,
            observation_fork_arms: overlay.observation_fork_arms,
            sibling_pairs: overlay.sibling_pairs,
            capture_row_token_ids: overlay.capture_row_token_ids,
            empty_result_fork_rows: overlay.empty_result_fork_rows,
            nonempty_result_fork_rows: overlay.nonempty_result_fork_rows,
        })
    }
}

pub(super) fn capture_scope_for_rows(
    row_trajectory_ids: &[u32],
    tier: portia_sql::recipes::ModelScaleTier,
    model_family: &str,
    channel: portia_nursery::InteractionChannel,
    obligations: &[portia_compiler::cartridge_compile::PipeSlotObligationSpec],
    sibling_pairs: &evidence::VerifiedPairs,
    support: &BTreeMap<portia_sql_types::EpistemicRuleTag, RuleSupport>,
) -> CaptureScope {
    use portia_sql::recipes::ModelScaleTier;
    let worlds = row_trajectory_ids.iter().copied().collect::<std::collections::BTreeSet<_>>();
    let fit_worlds = worlds.iter().filter(|world| *world % 2 == 0).count();
    let mut scope = CaptureScope { independent_worlds: worlds.len(), fit_worlds, guard_worlds: worlds.len() - fit_worlds, reasons: Vec::new() };
    scope.reasons.extend(sibling_pairs.coverage_gaps());
    scope.reasons.extend(evidence::entry_coverage_gaps(support, channel));
    let required = match (tier, portia_core::ModelFamily::parse_flexible(model_family).is_ok_and(|family| family.is_qwen_base()), worlds.len()) {
        (ModelScaleTier::Sub1B, true, count) if count != 24 => Some("24"),
        (ModelScaleTier::Mid2B | ModelScaleTier::Mid4B, true, count)
            if !matches!(count, 12 | 24) => Some("12 or 24"),
        _ => None,
    };
    if let Some(required) = required {
        scope.reasons.push(format!("requires {required} independent worlds for {tier:?}; captured {}", worlds.len()));
    }
    if scope.fit_worlds == 0 || scope.guard_worlds == 0 {
        scope.reasons.push("both independent fit and guard folds are required".into());
    }
    for rule in portia_sql_types::EpistemicRuleTag::ALL {
        if channel.is_subagent() && rule == portia_sql_types::EpistemicRuleTag::R0ChitchatAsk { continue; }
        let positive = obligations.iter().find(|ob| ob.obligation_id == rule.as_str())
            .map_or(&[][..], |ob| ob.positive_prompt_indices.as_slice());
        for (parity, split) in [(0, "fit"), (1, "guard")] {
            if !positive.iter().any(|&row| row_trajectory_ids[row] % 2 == parity) {
                scope.reasons.push(format!("{rule} has no warranted positive on {split} worlds"));
            }
        }
    }
    scope
}

fn capture_scope(
    harvester: &OnPolicyOracleHarvester<'_>, setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    obligations: &[portia_compiler::cartridge_compile::PipeSlotObligationSpec],
    sibling_pairs: &evidence::VerifiedPairs,
    support: &BTreeMap<portia_sql_types::EpistemicRuleTag, RuleSupport>,
) -> CaptureScope {
    capture_scope_for_rows(
        &harvester.row_trajectory_ids,
        setup.plan.scale_tier,
        &setup.model_family,
        config.channel,
        obligations,
        sibling_pairs,
        support,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_oracle_capture_harvest(
    mut harvester: OnPolicyOracleHarvester<'_>,
    setup: &HarvestGeometrySetup,
    config: &OracleCaptureHarvestConfig,
    units: &[procedural::ProceduralHarvestWorkUnit],
    train_episodes_harvested: usize,
    branch_nodes_harvested: usize,
    checkpoints: &checkpoint::Checkpoints,
    frontier: Option<&portia_runtime::FrontierStdioWorker>,
) -> Result<OracleCaptureHarvestReceipt> {
    let output_path = &checkpoints.output;
    let reference_frontier_batch = frontier.map(crate::FrontierBatchReceipt::from);
    let rollout_rows = procedural::rollout::collect(&mut harvester, setup, units, &checkpoints.rollout_reports, &config.cartridge, frontier)?;
    let total_rows = harvester.pre_rows.len();
    anyhow::ensure!(
        harvester.row_token_ids.len() == total_rows,
        "capture_row_token_ids length ({}) drifted from captured pre_rows ({total_rows})",
        harvester.row_token_ids.len()
    );
    let assembled = assemble_oracle_obligations(
        &harvester,
        &rollout_rows,
        config.channel,
        setup.resolved_layer,
        setup.base_intermediate_size,
        config.widened_slots,
        &setup.plan,
        &setup.tokenizer.harness,
    )?;
    eprintln!(
        "[oracle-capture] states={total_rows} obligations={} extracting pure-Rust checkpoint geometry",
        assembled.obligations.len()
    );
    let mut readout_ids=assembled.payload_token_vec.clone();
    readout_ids.extend(rollout_rows.payload.fit_readout_ids(&harvester.row_trajectory_ids)?);
    if let Some(close)=setup.plan.stance.as_ref().and_then(|stance|stance.thinking_close) {
        readout_ids.push(close.get());
        for (world, prefix) in rollout_rows.forced_thoughts.keys() {
            if world.is_multiple_of(2) {
                readout_ids.extend(prefix.last().and_then(|span| span.token_ids.last()).copied());
            }
        }
        for decision in &harvester.evidence.decisions {
            if !harvester.row_trajectory_ids[decision.router_row].is_multiple_of(2) {continue;}
            if let Some(emission)=decision.post_think.as_ref().and_then(|t|t.model_emission.as_ref()) {
                if emission.stop_reason.is_some_and(|why|why.is_censored()){
                    readout_ids.extend(emission.token_ids.last().copied());
                }
            }
        }
    }
    readout_ids.sort_unstable();
    readout_ids.dedup();
    let mut weight_geometry = CompilerWeightGeometrySpec::extract_from_checkpoint(
        &setup.checkpoint_dir,
        &CheckpointGeometryOptions::new(Some(setup.resolved_layer), &readout_ids),
    )
    .with_context(|| {
        format!(
            "failed extracting pure-Rust checkpoint geometry from {:?}",
            setup.checkpoint_dir
        )
    })?;
    let geom_matrices = weight_geometry.take_safetensors_matrices();
    for decision in &mut harvester.evidence.decisions {
        decision.positive_router_row = assembled.positive_router_rows.get(&decision.router_row).copied();
    }
    harvester.evidence.tape.verify(&mut harvester.evidence.decisions,
        &setup.tokenizer.harness,
        &harvester.row_token_ids)?;
    let support = evidence::rule_support(&harvester.evidence.decisions, units)?;
    let mut sibling_pairs = evidence::verify_pairs(&harvester.evidence.candidates, &setup.tokenizer.harness)?;
    if config.shrink_failures && !sibling_pairs.records.is_empty() {
        let worker = harvester.worker.as_deref_mut().context("verified-pair replay requires the original worker")?;
        isobar_bridge::shrink_captured_pairs(
            worker, setup, config, units, &harvester.evidence.candidates, &mut sibling_pairs,
        )?;
    }
    if let Some(path) = &config.stance_probe {
        procedural::stance::collect(&mut harvester, setup, config, units, path)?;
    }
    let boundary_matrices = isobar_bridge::take_boundary_matrices(&mut sibling_pairs)?;
    let verified_observation_pairs = sibling_pairs.records.len();
    let scope = capture_scope(&harvester, setup, config, &assembled.obligations, &sibling_pairs, &support);
    let diagnostic = !scope.reasons.is_empty();

    let rejected = checkpoints.cold_entry_failures(units, &setup.tokenizer.harness, setup.thinking_tokens)?;
    let mut plan = setup.plan.clone();
    let mut fit_evidence=procedural::fit_evidence(units, &harvester, &assembled.obligations, &plan, &sibling_pairs, rejected, &rollout_rows)?;
    if let Some(path)=&config.receiver_rails {
        procedural::rails::attach(path,&setup.checkpoint_dir,&mut plan,&mut fit_evidence,output_path)?;
    }
    procedural::operands::bind(&plan, &mut fit_evidence, &geom_matrices, output_path)?;
    let mut slot_obligations=Vec::new();
    if let Some(registration)=&config.precommitment_files {
        portia_compiler::cartridge_compile::category_v2::stance_capture::precommitment::attach(
            registration,output_path.parent().unwrap_or(Path::new(".")),&plan.circuit,setup.checkpoint_revision.as_deref().context("missing checkpoint identity for thought-entry whitening")?,
            &mut fit_evidence,&mut slot_obligations)?;
    }
    let semantic_digest = fit_evidence.semantic_binding()?.map(|sha|vec![sha]);
    let sidecar_path = checkpoints.pending_sidecar();
    let mut sidecar_tensors: BTreeMap<String, SidecarRows<'_>> = BTreeMap::from([
        (
            format!("activations.{}", setup.resolved_layer),
            SidecarRows::Capture(&harvester.pre_rows),
        ),
        (
            format!("residuals.{}", setup.resolved_layer),
            SidecarRows::Capture(&harvester.res_rows),
        ),
    ]);
    if let Some(aux_l) = setup.aux_layer {
        if !harvester.aux_pre_rows.is_empty() && harvester.aux_pre_rows.len() == total_rows {
            sidecar_tensors.insert(
                format!("activations.{aux_l}"),
                SidecarRows::Capture(&harvester.aux_pre_rows),
            );
            sidecar_tensors.insert(
                format!("residuals.{aux_l}"),
                SidecarRows::Capture(&harvester.aux_res_rows),
            );
        }
    }
    // Reuse the measured pre-MLP row for each verified arm, keeping only row indices
    // while streaming optional pair tensors across both layers into the same archive.
    let pair_indices = [0, 1].map(|arm| sibling_pairs.router_rows.iter().map(|pair| pair[arm]).collect::<Vec<_>>());
    if verified_observation_pairs > 0 {
        for (layer, rows) in std::iter::once((setup.resolved_layer, &harvester.pre_rows)).chain(
            setup.aux_layer.filter(|_| harvester.aux_pre_rows.len() == total_rows)
                .map(|layer| (layer, &harvester.aux_pre_rows)),
        ) {
            for (indices, tag) in pair_indices.iter().zip(["pos", "neg"]) {
                sidecar_tensors.insert(format!("sibling_pairs.post_{tag}_mean.{layer}"), SidecarRows::Selected { rows, indices });
            }
        }
    }
    if let Some(binding)=&semantic_digest {
        sidecar_tensors.insert("semantic_history_sha256".into(),SidecarRows::Geometry(binding));
    }
    for (key, mat) in boundary_matrices.iter().chain(&geom_matrices) {
        sidecar_tensors.insert(key.clone(), SidecarRows::Geometry(mat.as_slice()));
    }
    let logical_capture_sha256 = write_f64_sidecar_views(&sidecar_path, &sidecar_tensors)
        .with_context(|| format!("failed writing oracle activation sidecar {sidecar_path:?}"))?;

    let sidecar_digest = portia_runtime::hash_local_file_sha256(&sidecar_path)?.0;
    let sidecar_file_name = checkpoints.sidecar_name(&sidecar_digest)?;
    let mut room_counts_by_depth = BTreeMap::new();
    for unit in units {
        for id in &unit.node_ids {
            *room_counts_by_depth.entry(unit.tree.nodes[*id].depth()).or_default() += 1;
        }
    }
    plan.bind_capture_sidecar(portia_compiler::ir::SidecarBindingReceipt {
        sidecar_rel_path: sidecar_file_name.clone(),
        raw_safetensors_sha256: sidecar_digest.clone(),
        logical_capture_sha256,
    })?;
    let tokenizer = setup.tokenizer.publish(output_path)?;
    if plan.lowered().bank_routing.is_some() || setup.physical_acquisition.is_some() {
        let published = portia_arch::wire::deployment::InstalledSubstrate::read(&setup.checkpoint_dir)?;
        ensure!(setup.physical_acquisition.as_ref().is_none_or(|(acquired, _)| *acquired == published),
            "checkpoint weights changed between the original acquisition and capture publication");
        fit_evidence.installed_substrate_sha256 = Some(published.sha256);
    }
    let acquisition_provenance = harvester.worker.as_ref().map(|w| w.provenance());
    let cartridge_path = acquisition_provenance.as_ref().and_then(|p| p.cartridge_path.clone());
    let cartridge_sha256 = acquisition_provenance.as_ref().and_then(|p| p.cartridge_sha256.clone());
    let bundle_json = OracleCaptureBundleJson {
        tokenizer,
        room_counts_by_depth,
        compile_input: CompileCartridgeInputSpec {
            fit_evidence,
            slot_obligations,
            capture_scope: Some(scope),
            placement_measurements: None,
            status: if diagnostic { CaptureStatus::DiagnosticActivations } else { CaptureStatus::Activations },
            activations_safetensors: Some(PathBuf::from(&sidecar_file_name)),
            activations_safetensors_sha256: Some(sidecar_digest),
            obligations: Some(assembled.obligations),
            required_payload_modes: Mode::ALL
                .into_iter()
                .filter(|mode| *mode != Mode::Result)
                .collect(),
            capture_row_banks: harvester.row_banks,
            row_trajectory_ids: harvester.row_trajectory_ids,
            lowered_circuit_plan: Some(serde_json::value::to_raw_value(&plan)?),
            model_family: Some(setup.model_family.clone()),
            checkpoint_revision: setup.checkpoint_revision.clone(),
            base_intermediate_size: Some(setup.base_intermediate_size),
            widened_slots: Some(config.widened_slots),
            compiler_weight_geometry: Some(weight_geometry),
            ..CompileCartridgeInputSpec::default()
        },
        calibration_worlds: units.iter().map(|unit| unit.fold.clone()).collect(),
        reference_decode_policy: harvester::reference_decode_policy(
            setup.wire_style, config.max_plan_tokens, config.max_thinking_tokens,
        ),
        operational_tape: harvester.evidence.tape,
        oracle_decisions: harvester.evidence.decisions,
        router_mode_first_tokens: harvester.mode_first,
        rule_support: support.clone(),
        observation_fork_arms: harvester.evidence.candidates,
        sibling_pairs,
        capture_row_token_ids: harvester.row_token_ids,
        empty_result_fork_rows: harvester.empty_result_fork_rows,
        nonempty_result_fork_rows: harvester.nonempty_result_fork_rows,
    };

    checkpoints.publish(&sidecar_file_name, &bundle_json)
        .with_context(|| format!("publishing oracle capture bundle {}", output_path.display()))?;

    let (reference_trees_acquired, reference_trees_reused) = checkpoints.reference_tree_counts();
    Ok(OracleCaptureHarvestReceipt {
        reference_trees_acquired,
        reference_trees_reused,
        reference_companion_trees_replayed: checkpoints.companion_trees_replayed(),
        reference_frontier_batch,
        frontier_batch: frontier.map(crate::FrontierBatchReceipt::from),
        trajectory_counts: harvester.trajectory_counts,
        diagnostic,
        rule_support: support,
        verified_observation_pairs,
        status: OracleCaptureHarvestStatus::Ok,
        channel: config.channel,
        model_family: setup.model_family.clone(),
        cartridge_path,
        cartridge_sha256,
        target_layer: setup.resolved_layer,
        base_intermediate_size: setup.base_intermediate_size,
        widened_slots: config.widened_slots,
        seed: config.seed,
        train_episodes_harvested,
        branch_nodes_harvested,
        total_captured_states: total_rows,
        rule_positive_counts: assembled.rule_positive_counts,
        payload_positive_counts: assembled.payload_positive_counts,
        rule_distinct_positive_rows: assembled.distinct_router_positives,
        payload_distinct_positive_rows: assembled.distinct_payload_positives,
        output_path: output_path.to_path_buf(),
    })
}
