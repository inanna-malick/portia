//! Same-world multi-lane `CalibrationFit` sibling continuation harvester (`wsm harvest`) with
//! optional `--exact-bf16-zero` background-prefix sidecar capture.

mod boundary;
mod root_rows;
mod twin_fallback;

use super::format_qwen3_wsm_prompt_with_family;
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
use portia_arch::bpe_encoder::{HfPlainBpeEncoder, PlainBpeEncoder};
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
    DiscourseTwinRecipe, GenerationTokenBudget, LatentRootId, ChatMlStopTokens,
    PrimaryCategoryRenderer, ReductionTwinRecipe, Scoreability, StandardCategoryGrader,
    ToolCreditPolicy, TwinPair, TwinTargetSide,
    WorldRenderer,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

struct HarvestCapture<'a> {
    model: &'a str,
    stop_tokens: &'a ChatMlStopTokens,
    family: Option<&'a str>,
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
    pos_rows: Vec<Vec<f64>>,
    neg_rows: Vec<Vec<f64>>,
    prompt_end_rows: Vec<Vec<f64>>,
    stock_pass_off_rows: Vec<Vec<f64>>,
    sibling_pairs: Vec<SiblingPairObservation>,
    root_records: Vec<WsmHarvestRootRecord>,
    zero_pass_roots: Vec<WsmHarvestRootRecord>,
    twin_fallback_candidates: Vec<(usize, TwinPair, bool, Option<Vec<f64>>)>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    run_wsm_harvest_with_worker_and_options(
        worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        false,
        MIN_LIVE_BF16_SILENCE_PREFIXES,
        out_spec_json,
        out_sidecar_safetensors,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker_and_options(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    run_wsm_harvest_with_worker_and_source(
        worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        WsmWorldSource::Category,
        MagnitudeProfile::Mixed,
        exact_bf16_zero,
        num_background_prefixes,
        out_spec_json,
        out_sidecar_safetensors,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker_and_source(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    run_wsm_harvest_with_worker_and_harvest_flags(
        worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        world_source,
        magnitude_band,
        exact_bf16_zero,
        num_background_prefixes,
        false,
        false,
        out_spec_json,
        out_sidecar_safetensors,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker_and_harvest_flags(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    protect_stock_pass_stems: bool,
    equation_trigger_cursor: bool,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    ensure!(roots >= 1, "--roots must be >= 1, got {roots}");
    ensure!(
        lanes >= 2,
        "--lanes must be >= 2 to pair same-world PASS vs FAIL continuations, got {lanes}"
    );
    if exact_bf16_zero {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }

    let effective_dtype = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.compute_dtype)
        .or_else(|| worker.provenance.dtype.as_deref().and_then(parse_dtype))
        .unwrap_or(ComputeDtype::Bfloat16);
    let effective_ckpt_dir = resolve_effective_harvest_ckpt_dir(worker, model);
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
    let topo = build_harvest_topology_witness(ckpt_dir, &resolved_family, effective_dtype)?;
    let norm_vec = load_required_harvest_norm_weight(ckpt_dir)?;
    let checkpoint_revision = worker
        .provenance
        .checkpoint_revision
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| infer_snapshot_revision_from_dir(ckpt_dir));
    let (stop_tokens, local_bpe) = super::worker_tokenizer(
        worker,
        model,
        true,
        super::RoleBoundaryRequirement::GradeDecoded,
    )?;
    let tmp_sc_dir = tempfile::tempdir().context("failed creating harvest sidecar tempdir")?;

    let capture = HarvestCapture {
        model,
        stop_tokens: &stop_tokens,
        family: model_family.or(Some(&resolved_family)),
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
    let mut rows = capture.collect_root_rows(worker, roots)?;
    let boundaries = capture.mine_quantitative_boundaries(worker,
        rows.twin_fallback_candidates.iter().map(|(_, pair, _, _)| pair))?;
    let supervision_source = if !rows.pos_rows.is_empty() {
        "same_world_pre_divergence"
    } else if world_source == WsmWorldSource::Quantitative {
        // The gate detects the measured failure. Its write direction is computed toward PASS below.
        for (fail, pass) in boundaries.failures.iter().zip(&boundaries.passes) {
            let distinct = if exact_bf16_zero {
                rows_bf16_separable(fail, pass)
            } else {
                rows_l2_distinct(fail, pass)
            };
            if distinct {
                rows.pos_rows.push(fail.clone());
                rows.neg_rows.push(pass.clone());
            }
        }
        "measured_quantitative_boundary"
    } else {
        capture.collect_twin_fallback(worker, &mut rows)?;
        "twin_prompt_end"
    };
    let HarvestRows {
        pos_rows,
        neg_rows,
        prompt_end_rows,
        stock_pass_off_rows,
        sibling_pairs,
        root_records,
        zero_pass_roots,
        ..
    } = rows;

    ensure!(
        !pos_rows.is_empty() && pos_rows.len() == neg_rows.len(),
        "wsm harvest found no distinct pre-decision (positive, negative) activation pairs across {roots} root(s)"
    );
    let d = norm_vec.len();
    let (background_prefixes_captured, bg_rows) = if exact_bf16_zero {
        let cap = capture_harvest_bf16_background_rows(
            worker,
            ckpt_dir,
            inspect_layer,
            d,
            num_background_prefixes,
            stop_tokens.im_start.first().copied(),
            tmp_sc_dir.path(),
        )?;
        (cap.prefixes_captured, cap.rows)
    } else {
        (0usize, Vec::new())
    };
    for (label, rows) in [
        ("positive_activations", &pos_rows),
        ("negative_activations", &neg_rows),
        ("prompt_end_activations", &prompt_end_rows),
        ("stock_pass_off_activations", &stock_pass_off_rows),
        ("background_activations", &bg_rows),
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

    let mut readout = vec![0.0_f64; d];
    let inv_n = 1.0 / (pos_rows.len() as f64);
    for (pr, nr) in pos_rows.iter().zip(neg_rows.iter()) {
        for (dst, (&p_i, &n_i)) in readout.iter_mut().zip(pr.iter().zip(nr.iter())) {
            *dst += (p_i - n_i) * inv_n;
        }
    }
    if supervision_source == "measured_quantitative_boundary" {
        for value in &mut readout { *value = -*value; }
    }
    let norm_r = readout.iter().map(|v| v * v).sum::<f64>().sqrt();
    ensure!(
        norm_r > 1e-12 && norm_r.is_finite(),
        "wsm harvest produced degenerate zero/near-zero pre-decision readout vector (norm={norm_r:.3e})"
    );
    for v in &mut readout {
        *v /= norm_r;
    }

    let inline_norm_weight = norm_vec.clone();
    let norm_mat = vec![norm_vec];
    let mut sidecar_map: BTreeMap<String, &[Vec<f64>]> = BTreeMap::new();
    sidecar_map.insert("geometry.norm_weight".to_string(), norm_mat.as_slice());
    sidecar_map.insert("positive_activations".to_string(), pos_rows.as_slice());
    sidecar_map.insert("negative_activations".to_string(), neg_rows.as_slice());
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
    domain_meta.insert(
        "supervision_source".to_string(),
        supervision_source.to_string(),
    );
    if exact_bf16_zero {
        domain_meta.insert("exact_bf16_zero".to_string(), "true".to_string());
        domain_meta.insert(
            "background_prefixes_captured".to_string(),
            background_prefixes_captured.to_string(),
        );
        domain_meta.insert(
            "background_activation_rows".to_string(),
            bg_rows.len().to_string(),
        );
    }

    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(topo.clone()),
        domain_spec: CircuitDomainSpec::Custom {
            domain_name: "wsm_category_harvest".to_string(),
            metadata: domain_meta,
        },
        circuit: None,
        capture_stages: Vec::new(),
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

    let all_pre_distinct = !sibling_pairs.is_empty()
        && sibling_pairs.iter().all(|p| {
            p.pre_decision().is_some_and(|rows| {
                if exact_bf16_zero {
                    rows_bf16_separable(&rows.positive, &rows.negative)
                } else {
                    rows_l2_distinct(&rows.positive, &rows.negative)
                }
            })
        });

    let protect_stems = protect_stock_pass_stems || equation_trigger_cursor;
    let slot_obligations = if exact_bf16_zero {
        vec![CategorySlotObligationSpec {
            obligation_id: "category_v2_slot_0".to_string(),
            layer_idx: inspect_layer,
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            stratum: None,
            pos0_activations: Vec::new(),
            positive_activations: Vec::new(),
            negative_activations: Vec::new(),
            background_activations: Vec::new(),
            target_readout_vector: readout.clone(),
            promote_unembed: None,
            suppress_unembed: None,
            write_scale: 0.25,
            require_exact_bf16_zero: Some(true),
            protect_stock_pass_stems: protect_stems.then_some(true),
            explicit_native_slot_index: None,
            ..Default::default()
        }]
    } else {
        Vec::new()
    };

    let spec = CategoryV2CompileInputSpec {
        plan: PlanInput::Nested {
            lowered_circuit_plan_v2: plan,
        },
        options: CategoryCompileOptions {
            model_family: Some(resolved_family),
            checkpoint_revision,
            base_intermediate_size: base_inter,
            widened_slots: Some(1),
            activations_safetensors: Some(sidecar_ref_path),
            activations_safetensors_sha256: Some(binding_rcpt.raw_safetensors_sha256.clone()),
            activations_logical_sha256: Some(binding_rcpt.logical_capture_sha256.clone()),
            use_strict_pre_divergence_cursors: all_pre_distinct,
            sibling_cov_gamma: if has_post_midpoints { 1.0 } else { 0.0 },
            sibling_pairs: sibling_pairs.clone(),
            target_layer: Some(inspect_layer),
            target_readout_vector: readout,
            norm_weight: inline_norm_weight,
            write_scale: 0.25,
            protect_stock_pass_stems: protect_stems,
            slot_obligations,
            rmsnorm_convention: Some(topo.rmsnorm_convention),
            ..Default::default()
        },
    };

    let harvest_meta = WsmHarvestMetadata {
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
        supervision_source: supervision_source.to_string(),
        exact_bf16_zero,
        background_prefixes_captured,
        background_activation_rows: bg_rows.len(),
    };

    let mut spec_doc = serde_json::to_value(&spec)?;
    let mut pairs_json = serde_json::to_value(&sibling_pairs)?;
    if let Some(arr) = pairs_json.as_array_mut() {
        for obj_val in arr {
            if let Some(map) = obj_val.as_object_mut() {
                map.insert("layer_idx".to_string(), serde_json::json!(inspect_layer));
                map.insert(
                    "hook_point".to_string(),
                    serde_json::to_value(LayerHookPoint::PreMlpNormalized)?,
                );
            }
        }
    }
    if !sibling_pairs.is_empty() {
        spec_doc["sibling_pairs"] = pairs_json;
    } else {
        spec_doc["harvested_sibling_pairs"] = pairs_json;
    }
    spec_doc["harvest_metadata"] = serde_json::to_value(&harvest_meta)?;

    let _: CategoryV2CompileInputSpec = serde_json::from_value(spec_doc.clone()).context(
        "internal error: generated harvest JSON failed CategoryV2CompileInputSpec round-trip",
    )?;
    write_json_atomic_persist(out_spec_json, &spec_doc)?;
    Ok(harvest_meta)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_wsm_harvest_cmd(
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    protect_stock_pass_stems: bool,
    equation_trigger_cursor: bool,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<()> {
    if exact_bf16_zero {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }
    let launch_opts = WorkerLaunchOptions {
        model_family: model_family.map(|s| s.trim().to_string()),
        ..Default::default()
    };
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        model,
        Some(Path::new("none")),
        &launch_opts,
    )
    .with_context(|| format!("failed spawning Qwen worker for wsm harvest on {model:?}"))?;
    let meta = run_wsm_harvest_with_worker_and_harvest_flags(
        &mut worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        world_source,
        magnitude_band,
        exact_bf16_zero,
        num_background_prefixes,
        protect_stock_pass_stems,
        equation_trigger_cursor,
        out_spec_json,
        out_sidecar_safetensors,
    )?;
    println!("{}", serde_json::to_string_pretty(&meta)?);
    Ok(())
}
