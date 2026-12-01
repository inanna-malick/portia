//! Same-world multi-lane `CalibrationFit` sibling continuation harvester (`wsm harvest`) with
//! optional `--exact-bf16-zero` background-prefix sidecar capture.

mod boundary;
mod root_rows;
pub(super) mod supervision;
use supervision::{GateActivation, GateRows, HarvestPack, HarvestFitWitness, HarvestSupervisionMode};
mod twin_fallback;

use super::prompt::CheckpointChatTemplateStyle;
use super::harvest_support::{
    build_harvest_topology_witness, capture_harvest_bf16_background_rows,
    infer_snapshot_revision_from_dir, load_required_harvest_norm_weight, parse_dtype,
    resolve_effective_harvest_ckpt_dir, rows_bf16_separable, rows_l2_distinct,
    verify_and_load_world_sidecar, write_sidecar_atomic, WsmHarvestMetadata, WsmHarvestRootRecord,
};
use crate::category::WsmWorldSource;
use crate::write_json_atomic_persist;
use crate::wsm_cmd::bf16_gate::MIN_LIVE_BF16_SILENCE_PREFIXES;
use anyhow::{bail, ensure, Context, Result};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder};
use portia_compiler::cartridge_compile::category_v2::{
    CategoryCompileOptions, CategorySlotObligationSpec, CategoryV2CompileInputSpec, PlanInput,
};
use portia_compiler::cartridge_compile::MountTarget;
use portia_compiler::discovery::sibling_cov::{
    PostDivergenceMeanPair, SiblingCapture, SiblingPairObservation, StrictPreDecisionPair,
};
use portia_compiler::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
    LoweredCircuitPlan, StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_compiler::Qwen35CheckpointConfig;
use portia_core::relay::protocol::sibling_deflation::{
    partition_qwen_sibling_tokens, LayerHookPoint, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenSiblingTurnSpec, SiblingDivergenceVerdict,
    SiblingPairVerdictKind,
};
use portia_core::{
    CartridgeBank, ComputeDtype, LayerIndex, MountPolicy, NormalizedWireChunk, PenOwner,
};
use portia_runtime::{StdioQwenWorkerClient, WorkerRequest, WorkerResponse};
use portia_worlds_extra::category::reduction::quantitative::{generate_quantitative_twin, MagnitudeProfile};
use portia_worlds_extra::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair,
    CategoryDomainKind, CategoryGrader, CategoryPartition,
    DiscourseTwinRecipe, GenerationTokenBudget, LatentRootId, ModelObservation,
    PrimaryCategoryRenderer, ReductionTwinRecipe, Scoreability, StandardCategoryGrader,
    ToolCreditPolicy, TwinPair, TwinTargetSide,
    WorldRenderer,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

struct HarvestCapture<'a> {
    prompt_style: CheckpointChatTemplateStyle,
    stop_tokens: &'a portia_arch::model_identity::ResolvedStopProfile,
    inspect_layer: usize,
    seed: u64,
    lanes: usize,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    exact_bf16_zero: bool,
    protect_stock_pass_stems: bool,
    equation_trigger_cursor: bool,
    local_bpe: Option<&'a HfPlainBpeEncoder>,
    sidecar_dir: &'a Path,
}

struct HarvestRows {
    groups: BTreeMap<HarvestSupervisionMode, GateRows>,
    prompt_end_rows: Vec<Vec<f64>>,
    stock_pass_off_rows: Vec<Vec<f64>>,
    sibling_pairs: Vec<SiblingPairObservation>,
    root_records: Vec<WsmHarvestRootRecord>,
    zero_pass_roots: Vec<WsmHarvestRootRecord>,
    twin_fallback_candidates: Vec<(usize, TwinPair, bool, Option<GateActivation>)>,
}

pub(super) struct WsmHarvestConfig<'a> {
    pub guard_roots: usize,
    pub motor_turns: Option<u8>,
    pub stance_probe: Option<&'a Path>,
    pub model: &'a str,
    pub model_family: Option<&'a str>,
    pub roots: usize,
    pub lanes: usize,
    pub inspect_layer: usize,
    pub seed: u64,
    pub world_source: WsmWorldSource,
    pub magnitude_band: MagnitudeProfile,
    pub bf16_background_prefixes: Option<usize>,
    pub protect_stock_pass_stems: bool,
    pub equation_trigger_cursor: bool,
    pub out_spec_json: &'a Path,
    pub out_sidecar_safetensors: &'a Path,
}

pub(super) fn run_wsm_harvest(config: WsmHarvestConfig<'_>) -> Result<WsmHarvestMetadata> {
    let WsmHarvestConfig {
        guard_roots, motor_turns, stance_probe,
        model, model_family, roots, lanes, inspect_layer, seed, world_source, magnitude_band,
        bf16_background_prefixes, protect_stock_pass_stems, equation_trigger_cursor,
        out_spec_json, out_sidecar_safetensors,
    } = config;
    ensure!(roots >= 1, "--roots must be >= 1, got {roots}");
    ensure!(
        lanes >= 2,
        "--lanes must be >= 2 to pair same-world PASS vs FAIL continuations, got {lanes}"
    );
    if let Some(num_background_prefixes) = bf16_background_prefixes {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }

    let launch_opts = WorkerLaunchOptions {
        model_family: model_family.map(|family| family.trim().to_owned()),
        ..Default::default()
    };
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        model,
        &portia_core::CartridgeRequestSpec::UnpatchedBase,
        &launch_opts,
    )
    .with_context(|| format!("failed spawning worker for wsm harvest on {model:?}"))?;
    let exact_bf16_zero = bf16_background_prefixes.is_some();
    let effective_dtype = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.compute_dtype)
        .or_else(|| worker.provenance.dtype.as_deref().and_then(parse_dtype))
        .unwrap_or(ComputeDtype::Bfloat16);
    let effective_ckpt_dir = resolve_effective_harvest_ckpt_dir(&worker, model);
    let ckpt_dir = effective_ckpt_dir.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "wsm harvest requires a real local checkpoint snapshot directory (`resolved_model_path` or local `--model` with config.json) for {model:?}"
        )
    })?;
    let resolved_family = resolve_model_family(model, model_family)?
        .or_else(|| {
            ckpt_dir
                .to_str()
                .and_then(|s| resolve_model_family(s, model_family).ok().flatten())
        })
        .or_else(|| worker.provenance.resolved_model_family.clone())
        .map(String::from)
        .or_else(|| model_family.map(|s| s.trim().to_string()))
        .unwrap_or_else(|| model.to_owned());
    let installed = portia_arch::wire::deployment::InstalledSubstrate::read(ckpt_dir)?;
    let topo = build_harvest_topology_witness(ckpt_dir, &resolved_family, effective_dtype)?;
    let hosts = supervision::HarvestHosts::new(world_source, topo.layer_attention_kinds.len(), inspect_layer, motor_turns)?;
    let norm_vec = load_required_harvest_norm_weight(ckpt_dir)?;
    let checkpoint_revision = worker
        .provenance
        .checkpoint_revision
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| infer_snapshot_revision_from_dir(ckpt_dir));
    let (stop_tokens, local_bpe) = super::worker_tokenizer(
        &mut worker,
        model,
        true,
        super::RoleBoundaryRequirement::GradeDecoded,
    )?;
    let tmp_sc_dir = tempfile::tempdir().context("failed creating harvest sidecar tempdir")?;

    let measured_family = worker.measured_hello().map(|h| h.canonical_model_family.as_str());
    let capture = HarvestCapture {
        prompt_style: CheckpointChatTemplateStyle::from_profile(&stop_tokens, measured_family.or(Some(&resolved_family)))?,
        stop_tokens: &stop_tokens,
        inspect_layer,
        seed,
        lanes,
        world_source,
        magnitude_band,
        exact_bf16_zero,
        protect_stock_pass_stems,
        equation_trigger_cursor,
        local_bpe: local_bpe.as_ref(),
        sidecar_dir: tmp_sc_dir.path(),
    };
    let mut rows = capture.collect_root_rows(&mut worker, roots, CategoryPartition::CalibrationFit)?;
    let mut stance = if let Some(path) = stance_probe {
        use portia_compiler::{
            cartridge_compile::category_v2::stance_capture::{StanceCollector, StanceProbeConfig},
            discovery::epistemic::stance::StanceDomain,
        };
        ensure!(
            world_source == WsmWorldSource::Quantitative,
            "stance probe requires quantitative worlds"
        );
        Some(StanceCollector::new(
            StanceProbeConfig::read(path)?,
            StanceDomain::Math,
            checkpoint_revision
                .clone()
                .context("missing measured checkpoint revision")?,
            inspect_layer,
        )?)
    } else {
        None
    };
    let mut boundaries = capture.mine_quantitative_boundaries(
        &mut worker,
        rows.twin_fallback_candidates
            .iter()
            .map(|(_, pair, _, _)| pair),
        stance.as_mut(),
    )?;
    if let Some(mut stance) = stance {
        capture.collect_stance_guards(&mut worker, roots, &mut stance)?;
        stance.finish()?;
    }
    if rows.groups.is_empty() && world_source == WsmWorldSource::Category {
        capture.collect_twin_fallback(&mut worker, &mut rows)?;
    }
    let mut guard_root_records = Vec::new();
    if guard_roots > 0 {
        let mut guard = capture.collect_root_rows(&mut worker, guard_roots, CategoryPartition::InternalDev)?;
        let guard_boundaries = capture.mine_quantitative_boundaries(
            &mut worker, guard.twin_fallback_candidates.iter().map(|(_, pair, _, _)| pair), None,
        )?;
        if guard.groups.is_empty() && world_source == WsmWorldSource::Category {
            capture.collect_twin_fallback(&mut worker, &mut guard)?;
        }
        for (mode, group) in guard.groups {
            rows.groups.entry(mode).or_default().append(group);
        }
        guard_root_records = guard.root_records;
        rows.sibling_pairs.append(&mut guard.sibling_pairs);
        boundaries.append(guard_boundaries);
    }
    boundaries.add_gate_rows(&mut rows.groups, exact_bf16_zero);
    // A held-out failure alone cannot define a target direction. Its diagnostic
    // evidence remains in the root records and boundary receipts.
    rows.groups.retain(|_, g| g.provenance.iter().any(|row| row.root.partition.is_allowed_for_fit()));
    let HarvestRows { groups, prompt_end_rows, stock_pass_off_rows, sibling_pairs, root_records,
        zero_pass_roots, .. } = rows;
    ensure!(!groups.is_empty(), "wsm harvest found no distinct paired pre-decision activations across {roots} roots");
    let d = norm_vec.len();
    let background = if let Some(num_background_prefixes) = bf16_background_prefixes {
        capture_harvest_bf16_background_rows(
            &mut worker,
            &stop_tokens,
            inspect_layer,
            d,
            num_background_prefixes,
            tmp_sc_dir.path(),
        )?
    } else { Default::default() };
    let bg_rows = &background.rows;
    for (label, rows) in [
        ("prompt_end_activations", &prompt_end_rows),
        ("stock_pass_off_activations", &stock_pass_off_rows),
        ("background_activations", bg_rows),
        ("quantitative_boundary_pass", &boundaries.passes),
        ("quantitative_boundary_fail", &boundaries.failures),
    ] {
        for (idx, row) in rows.iter().enumerate() {
            ensure!(
                row.len() == d && row.iter().all(|v| v.is_finite()),
                "harvest {label}[{idx}] dimension/finiteness mismatch: len={} (expected {d})",
                row.len()
            );
        }
    }

    let protect_stems = protect_stock_pass_stems || equation_trigger_cursor;
    let (circuit, slot_obligations) = supervision::declare_subcones(&groups, hosts, d, exact_bf16_zero, protect_stems)?;
    let widened_slots = groups.len().checked_mul(2).context("WSM slot capacity overflow")?;
    let capture_stages = if hosts.sequence.is_some() {
        // The native placement compiler produces a physical capture schedule after calibration.
        Vec::new()
    } else { circuit.capture_plan()?.stages };
    let placement_request = hosts.sequence.map(|(band, _)| {
        circuit.placement_measurement_requests(band.topology, widened_slots, None)
    }).transpose()?;
    let inline_norm_weight = norm_vec.clone();
    let norm_mat = vec![norm_vec];
    let mut sidecar_map: BTreeMap<String, &[Vec<f64>]> = BTreeMap::new();
    sidecar_map.insert("geometry.norm_weight".to_string(), norm_mat.as_slice());
    let mut fit_evidence = supervision::fit_evidence(&groups);
    fit_evidence.installed_substrate_sha256 = Some(installed.sha256);
    let paired_means = supervision::paired_post_means(&groups, &sibling_pairs, inspect_layer)?;
    for (&mode, measured) in &paired_means {
        let key = mode.obligation();
        sidecar_map.insert(format!("{key}.post_positive_means"), &measured.positive);
        sidecar_map.insert(format!("{key}.post_negative_means"), &measured.negative);
        fit_evidence.paired_midpoints.insert(key.to_owned(), measured.pairs.clone());
    }
    for (&mode, group) in &groups {
        if !bg_rows.is_empty() {
            use portia_compiler::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, EvidenceRow};
            sidecar_map.insert(format!("{}.background_activations", mode.obligation()), bg_rows);
            sidecar_map.insert(format!("{}.background_residuals", mode.obligation()), &background.residuals);
            fit_evidence.stages.get_mut(mode.obligation()).context("missing measured WSM stage")?
                .extend(background.prefix_ids.iter().enumerate().map(|(row,id)| EvidenceRow {
                    world_id:id.clone(), pack:"neutral_bf16".into(), fold:EvidenceFold::Fit, role:EvidenceRole::Background, row,
                }));
        }
        sidecar_map.insert(format!("{}.positive_activations", mode.obligation()), group.on.as_slice());
        sidecar_map.insert(format!("{}.negative_activations", mode.obligation()), group.off.as_slice());
        sidecar_map.insert(format!("{}.positive_residuals", mode.obligation()), group.on_residuals.as_slice());
        sidecar_map.insert(format!("{}.negative_residuals", mode.obligation()), group.off_residuals.as_slice());
    }
    if !prompt_end_rows.is_empty() {
        sidecar_map.insert(
            "prompt_end_activations".to_string(),
            prompt_end_rows.as_slice(),
        );
    }
    if !stock_pass_off_rows.is_empty() {
        sidecar_map.insert(
            "stock_pass_off_activations".to_string(),
            stock_pass_off_rows.as_slice(),
        );
    }
    if !bg_rows.is_empty() {
        sidecar_map.insert("background_activations".to_string(), bg_rows.as_slice());
    }

    if !boundaries.receipts.is_empty() {
        sidecar_map.insert("quantitative_boundary_fail".into(), &boundaries.failures);
        sidecar_map.insert("quantitative_boundary_pass".into(), &boundaries.passes);
    }
    write_sidecar_atomic(out_sidecar_safetensors, &sidecar_map)?;
    let (mut binding_rcpt, _) =
        bind_and_verify_activation_sidecar(out_sidecar_safetensors, None, None)
            .map_err(|e| anyhow::anyhow!("failed binding harvest sidecar: {e}"))?;

    let sidecar_ref_path = if out_spec_json.parent() == out_sidecar_safetensors.parent() {
        out_sidecar_safetensors
            .file_name()
            .map(PathBuf::from)
            .unwrap_or_else(|| out_sidecar_safetensors.to_path_buf())
    } else {
        std::env::current_dir()
            .context("failed resolving current_dir for sidecar_ref_path")?
            .join(out_sidecar_safetensors)
    };
    binding_rcpt.sidecar_rel_path = sidecar_ref_path.to_string_lossy().into_owned();

    let has_post_midpoints = sibling_pairs.iter().any(|p| p.post_means.is_some());
    let mut domain_meta = BTreeMap::new();
    domain_meta.insert("total_roots".to_string(), roots.to_string());
    domain_meta.insert("lanes_per_root".to_string(), lanes.to_string());
    domain_meta.insert(
        "zero_pass_root_count".to_string(),
        zero_pass_roots.len().to_string(),
    );
    domain_meta.insert(
        "zero_pass_root_ids".to_string(),
        zero_pass_roots
            .iter()
            .map(|r| r.world_id.as_str())
            .collect::<Vec<_>>()
            .join(","),
    );
    domain_meta.insert("inspect_layer".to_string(), inspect_layer.to_string());
    domain_meta.insert("hook_point".to_string(), "pre_mlp_normalized".to_string());
    domain_meta.insert(
        "measured_capture_dtype".to_string(),
        effective_dtype.as_str().to_string(),
    );
    domain_meta.insert(
        "world_source".to_string(),
        world_source.as_str().to_string(),
    );
    domain_meta.insert(
        "magnitude_band".to_string(),
        magnitude_band.to_string(),
    );
    if exact_bf16_zero {
        domain_meta.insert("exact_bf16_zero".to_string(), "true".to_string());
        domain_meta.insert(
            "background_prefixes_captured".to_string(),
            background.prefixes_captured.to_string(),
        );
        domain_meta.insert(
            "background_activation_rows".to_string(),
            bg_rows.len().to_string(),
        );
    }

    let plan = LoweredCircuitPlan {
        fitting: Some(supervision::fit_program(world_source, hosts, equation_trigger_cursor)),
        bank_routing: None,
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots },
        },
        topology: Some(topo.clone()),
        domain_spec: CircuitDomainSpec::Custom {
            domain_name: "wsm_category_harvest".to_string(),
            metadata: domain_meta,
        },
        circuit: Some(circuit),
        capture_stages,
        sidecar_bindings: vec![binding_rcpt.clone()],
    };

    let base_inter = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.intermediate_size)
        .filter(|&m| m > 0)
        .or_else(|| {
            let ckpt_dir = effective_ckpt_dir.as_deref()?;
            Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir)
                .ok()
                .map(|c| c.base_intermediate_size)
                .filter(|&m| m > 0)
                .or_else(|| {
                    let cfg_bytes = fs::read(ckpt_dir.join("config.json")).ok()?;
                    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes).ok()?;
                    cfg_val
                        .get("intermediate_size")
                        .or_else(|| {
                            cfg_val
                                .get("text_config")
                                .and_then(|tc| tc.get("intermediate_size"))
                        })
                        .and_then(serde_json::Value::as_u64)
                        .map(|v| v as usize)
                        .filter(|&m| m > 0)
                })
        });

    let spec = CategoryV2CompileInputSpec {
        plan: PlanInput::Nested {
            lowered_circuit_plan_v2: plan,
        },
        options: CategoryCompileOptions {
            fit_evidence,
            model_family: Some(resolved_family),
            checkpoint_revision,
            base_intermediate_size: base_inter,
            widened_slots: Some(widened_slots),
            activations_safetensors: Some(sidecar_ref_path),
            activations_safetensors_sha256: Some(binding_rcpt.raw_safetensors_sha256.clone()),
            activations_logical_sha256: Some(binding_rcpt.logical_capture_sha256.clone()),
            sibling_cov_gamma: if has_post_midpoints { 1.0 } else { 0.0 },
            sibling_pairs: sibling_pairs.clone(),
            target_layer: Some(inspect_layer),
            norm_weight: inline_norm_weight,
            write_scale: supervision::MOTOR_ANGLE,
            protect_stock_pass_stems: protect_stems,
            slot_obligations,
            rmsnorm_convention: Some(topo.rmsnorm_convention),
            ..Default::default()
        },
    };

    let harvest_meta = WsmHarvestMetadata {
        placement_request,
        guard_roots: guard_root_records,
        total_roots: roots,
        lanes_per_root: lanes,
        inspect_layer,
        hook_point: LayerHookPoint::PreMlpNormalized,
        zero_pass_root_count: zero_pass_roots.len(),
        zero_pass_roots,
        roots: root_records,
        divergent_pairs_count: sibling_pairs.len(),
        quantitative_boundaries: boundaries.receipts,
        measured_capture_dtype: effective_dtype.as_str().to_string(),
        supervision: groups.into_iter().map(|(mode, rows)| rows.receipt(mode)).collect(),
        exact_bf16_zero,
        background_prefixes_captured: background.prefixes_captured,
        background_activation_rows: bg_rows.len(),
    };

    let mut spec_doc = serde_json::to_value(&spec)?;
    spec_doc["harvest_metadata"] = serde_json::to_value(&harvest_meta)?;

    let _: CategoryV2CompileInputSpec = serde_json::from_value(spec_doc.clone()).context(
        "internal error: generated harvest JSON failed CategoryV2CompileInputSpec round-trip",
    )?;
    write_json_atomic_persist(out_spec_json, &spec_doc)?;
    Ok(harvest_meta)
}
