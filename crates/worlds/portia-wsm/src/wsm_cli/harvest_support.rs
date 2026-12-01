//! Sidecar I/O, topology witness, RMSNorm weight loading, and live `bf16` background-prefix
//! capture helpers for `portia-lab wsm harvest`.

use crate::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, static_silent_background_prefixes, MIN_LIVE_BF16_SILENCE_PREFIXES,
};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use portia_compiler::ir::lowered_plan::PlanTopologyWitness;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::{
    load_exact_safetensor_f64, read_activation_sidecar, resolve_checkpoint_layout,
    write_f64_row_matrices_sidecar, Qwen35CheckpointConfig,
};
use portia_core::relay::protocol::sibling_deflation::{InspectBf16ForwardRequest, LayerHookPoint};
use portia_core::{CartridgeBank, ComputeDtype, LayerIndex};
use portia_worlds_extra::category::CategoryDomainKind;
use portia_runtime::{StdioQwenWorkerClient, WorkerTransport};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Greedy, unassisted measurement made at exactly the attached seed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantitativeBoundaryEvidence {
    pub witness: portia_worlds_extra::category::reduction::quantitative::QuantitativeEvidence,
    pub reading: portia_core::domain::epistemic::EpistemicReading,
    pub prompt_token_ids: Vec<u32>,
    pub observation: portia_worlds_extra::category::ModelObservation,
    pub verdict: portia_worlds_extra::category::CategoryVerdict,
}

pub type QuantitativeBoundaryReceipt = portia_core::domain::epistemic::MinimalBoundaryTwin<
    portia_worlds_extra::category::reduction::quantitative::QuantitativeSeed,
    portia_worlds_extra::category::reduction::quantitative::QuantitativeTwinFamily,
    QuantitativeBoundaryEvidence,
>;

/// Per-root metadata retained in `wsm harvest` (`0`-pass roots explicitly preserved).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsmHarvestRootRecord {
    pub root_index: usize,
    pub world_id: String,
    pub domain: CategoryDomainKind,
    pub lanes_evaluated: usize,
    pub pass_lanes: usize,
    pub fail_lanes: usize,
    pub censored_or_unscored_lanes: usize,
    pub divergent_pairs_emitted: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsmHarvestMetadata {
    pub total_roots: usize,
    pub lanes_per_root: usize,
    pub inspect_layer: usize,
    pub hook_point: LayerHookPoint,
    pub zero_pass_root_count: usize,
    pub zero_pass_roots: Vec<WsmHarvestRootRecord>,
    pub roots: Vec<WsmHarvestRootRecord>,
    /// Receipt i binds row i of each quantitative_boundary_{pass,fail} sidecar matrix.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quantitative_boundaries: Vec<QuantitativeBoundaryReceipt>,
    pub divergent_pairs_count: usize,
    #[serde(default)]
    pub measured_capture_dtype: String,
    #[serde(default)]
    pub supervision_source: String,
    #[serde(default)]
    pub exact_bf16_zero: bool,
    #[serde(default)]
    pub background_prefixes_captured: usize,
    #[serde(default)]
    pub background_activation_rows: usize,
}

pub(super) struct CapturedBf16Background {
    pub prefixes_captured: usize,
    pub rows: Vec<Vec<f64>>,
}

pub(super) fn parse_dtype(raw: &str) -> Option<ComputeDtype> {
    ComputeDtype::parse_canonical(raw).ok()
}

pub(super) fn write_sidecar_atomic(
    out_sidecar: &Path,
    matrices: &BTreeMap<String, &[Vec<f64>]>,
) -> Result<()> {
    let parent = out_sidecar
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("failed creating sidecar parent dir {}", parent.display()))?;
    let fname = out_sidecar
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("sidecar.safetensors");
    let tmp_path = parent.join(format!(".{fname}.tmp.{}", std::process::id()));
    write_f64_row_matrices_sidecar(&tmp_path, matrices)
        .map_err(|e| anyhow::anyhow!("failed writing sidecar {}: {e}", tmp_path.display()))?;
    let f = fs::File::open(&tmp_path)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp_path, out_sidecar).with_context(|| {
        format!(
            "failed atomically renaming {} -> {}",
            tmp_path.display(),
            out_sidecar.display()
        )
    })?;
    Ok(())
}

pub(super) fn resolve_effective_harvest_ckpt_dir(
    worker: &StdioQwenWorkerClient,
    model: &str,
) -> Option<PathBuf> {
    worker
        .provenance
        .resolved_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.join("config.json").is_file())
        .or_else(|| {
            let fallback = Path::new(model.trim());
            fallback
                .join("config.json")
                .is_file()
                .then(|| fallback.to_path_buf())
        })
}

pub(super) fn infer_snapshot_revision_from_dir(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parent = path.parent()?.file_name()?.to_str()?;
    (parent == "snapshots" && name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_lowercase())
}

#[inline]
pub(super) fn rows_l2_distinct(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
            > 1e-6
}

#[inline]
pub(super) fn rows_bf16_separable(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let mut diff_sq = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xb = bf16::from_f64(x).to_f64();
        let yb = bf16::from_f64(y).to_f64();
        diff_sq += (xb - yb).powi(2);
        norm_a_sq += xb * xb;
        norm_b_sq += yb * yb;
    }
    let scale = norm_a_sq.sqrt().max(norm_b_sq.sqrt()).max(1.0);
    diff_sq.sqrt() > 2e-2 * scale
}

fn read_bf16_mlp_input_sidecar_rows(
    sidecar_path: &Path,
    inspect_layer: usize,
    expected_cols: usize,
) -> Result<Option<Vec<Vec<f64>>>> {
    if !sidecar_path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(sidecar_path).with_context(|| {
        format!(
            "failed reading harvest bf16 background sidecar {}",
            sidecar_path.display()
        )
    })?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| {
        anyhow::anyhow!(
            "corrupt harvest bf16 background sidecar {}: {e}",
            sidecar_path.display()
        )
    })?;
    let tensor_key = format!("mlp_input.{inspect_layer}");
    let Ok(view) = st.tensor(&tensor_key) else {
        return Ok(None);
    };
    ensure!(
        view.dtype() == Dtype::BF16 && view.shape().len() == 2 && view.shape()[1] == expected_cols,
        "harvest bf16 background tensor `{tensor_key}` in {} has unexpected dtype/shape ({:?}, {:?}; expected BF16 [T, {expected_cols}])",
        sidecar_path.display(),
        view.dtype(),
        view.shape()
    );
    let n_rows = view.shape()[0];
    let row_bytes = expected_cols
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("row byte overflow for cols={expected_cols}"))?;
    ensure!(
        view.data().len() == n_rows.saturating_mul(row_bytes),
        "harvest bf16 background tensor `{tensor_key}` byte length mismatch in {}",
        sidecar_path.display()
    );
    let mut rows = Vec::with_capacity(n_rows);
    for raw_row in view.data().chunks_exact(row_bytes) {
        let mut row = Vec::with_capacity(expected_cols);
        for pair in raw_row.chunks_exact(2) {
            let v = bf16::from_le_bytes([pair[0], pair[1]]).to_f64();
            ensure!(
                v.is_finite(),
                "non-finite bf16 activation in `{tensor_key}` from {}",
                sidecar_path.display()
            );
            row.push(v);
        }
        rows.push(row);
    }
    Ok(Some(rows))
}

pub(super) fn background_vocab_rows(worker: &StdioQwenWorkerClient, snapshot: Option<&Path>) -> Result<u32> {
    let width = worker.measured_hello().map(|hello| hello.vocab_size).or_else(|| {
        let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(snapshot?).ok()?;
        cfg.vocab_size
    }).filter(|&width| width > 0).context("BF16 background prefixes require the checkpoint vocabulary size")?;
    Ok(u32::try_from(width)?)
}

pub(super) fn capture_harvest_bf16_background_rows(
    worker: &mut StdioQwenWorkerClient,
    ckpt_dir: &Path,
    inspect_layer: usize,
    hidden_dim: usize,
    num_background_prefixes: usize,
    role_start: Option<u32>,
    tmp_dir: &Path,
) -> Result<CapturedBf16Background> {
    ensure!(
        num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
        "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
        MIN_LIVE_BF16_SILENCE_PREFIXES
    );
    let vocab_rows = background_vocab_rows(worker, Some(ckpt_dir))?;
    let mut batches = default_live_bf16_background_prefixes(num_background_prefixes, vocab_rows, role_start);
    batches.extend(static_silent_background_prefixes(vocab_rows, role_start));

    let lk = LayerIndex::new(inspect_layer);
    let mut bg_rows = Vec::new();
    for (idx, batch) in batches.iter().enumerate() {
        let sc_path = tmp_dir.join(format!("bg_prefix_{idx:04}.safetensors"));
        let reply = WorkerTransport::inspect_bf16_forward(
            worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: vec![inspect_layer],
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(sc_path.clone()),
                return_layer_inputs_inline: true,
                top_k_logits: 1,
            },
        )
        .with_context(|| {
            format!(
                "wsm harvest --exact-bf16-zero inspect_bf16_forward failed on background prefix {idx}"
            )
        })?;

        let batch_rows = if let Some(rows) =
            read_bf16_mlp_input_sidecar_rows(&sc_path, inspect_layer, hidden_dim)?
        {
            rows
        } else if let Some(inline_rows) = reply
            .layers
            .get(&lk)
            .filter(|l| !l.layer_inputs_f32.is_empty())
            .map(|l| &l.layer_inputs_f32)
        {
            let mut conv = Vec::with_capacity(inline_rows.len());
            for (r_idx, r) in inline_rows.iter().enumerate() {
                ensure!(
                    r.len() == hidden_dim && r.iter().all(|v| v.is_finite()),
                    "inline layer_inputs_f32[{r_idx}] dimension/finiteness mismatch on background prefix {idx}: len={} (expected {hidden_dim})",
                    r.len()
                );
                conv.push(r.iter().map(|&v| bf16::from_f32(v).to_f64()).collect());
            }
            conv
        } else {
            bail!(
                "worker inspect_bf16_forward on background prefix {idx} emitted neither `mlp_input.{inspect_layer}` sidecar nor inline `layer_inputs_f32`"
            );
        };
        ensure!(
            batch_rows.len() == batch.len(),
            "background prefix {idx} captured {} rows, expected {}",
            batch_rows.len(),
            batch.len()
        );
        bg_rows.extend(batch_rows);
    }
    Ok(CapturedBf16Background {
        prefixes_captured: batches.len(),
        rows: bg_rows,
    })
}

pub(super) fn verify_and_load_world_sidecar(
    world_sc_path: &Path,
    expected_sha256: Option<&str>,
    world_id: &str,
) -> Result<Option<BTreeMap<String, Vec<Vec<f64>>>>> {
    if let Some(exp_sha) = expected_sha256 {
        ensure!(
            world_sc_path.is_file(),
            "worker reported sidecar_sha256={exp_sha} on {world_id}, but sidecar file {} is missing",
            world_sc_path.display()
        );
        let disk_bytes = fs::read(world_sc_path).with_context(|| {
            format!(
                "failed reading harvest sidecar {} for SHA-256 verification",
                world_sc_path.display()
            )
        })?;
        let disk_sha = hex::encode(Sha256::digest(&disk_bytes));
        ensure!(
            disk_sha.eq_ignore_ascii_case(exp_sha.trim()),
            "harvest sidecar SHA-256 mismatch on {world_id} at {}: worker reported {}, disk has {disk_sha}",
            world_sc_path.display(),
            exp_sha.trim()
        );
    }
    if world_sc_path.is_file() {
        let mats = read_activation_sidecar(world_sc_path).with_context(|| {
            format!(
                "failed reading harvest activation sidecar {} on {world_id}",
                world_sc_path.display()
            )
        })?;
        Ok(Some(mats))
    } else {
        Ok(None)
    }
}

pub(super) fn build_harvest_topology_witness(
    ckpt_dir: &Path,
    resolved_family: &str,
    effective_dtype: ComputeDtype,
) -> Result<PlanTopologyWitness> {
    let compat = compute_snapshot_compatibility_key(
        ckpt_dir,
        Some(resolved_family),
        effective_dtype,
        None,
    )
    .with_context(|| {
        format!(
            "failed computing snapshot-framed compatibility key from harvest checkpoint {}",
            ckpt_dir.display()
        )
    })?;
    let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir).with_context(|| {
        format!(
            "failed reading Qwen checkpoint config from {}",
            ckpt_dir.display()
        )
    })?;
    let rotary_dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize;
    Ok(PlanTopologyWitness {
        compatibility: compat,
        rmsnorm_convention: cfg.rmsnorm_convention,
        query_layout: cfg.query_layout,
        layer_attention_kinds: cfg.layer_schedule,
        tie_word_embeddings: cfg.tie_word_embeddings,
        passthrough_rotary_dim: cfg.head_dim.saturating_sub(rotary_dim),
    })
}

pub(super) fn load_required_harvest_norm_weight(ckpt_dir: &Path) -> Result<Vec<f64>> {
    let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir).with_context(|| {
        format!(
            "failed reading checkpoint config for final RMSNorm weight in {}",
            ckpt_dir.display()
        )
    })?;
    let norm_vec = if let Ok(layout) = resolve_checkpoint_layout(ckpt_dir, &cfg) {
        load_exact_safetensor_f64(ckpt_dir, &layout.final_norm_tensor_key)
            .map(|(_, v)| v)
            .ok()
    } else {
        None
    }
    .or_else(|| {
        load_exact_safetensor_f64(ckpt_dir, "model.norm.weight")
            .or_else(|_| load_exact_safetensor_f64(ckpt_dir, "model.language_model.norm.weight"))
            .map(|(_, v)| v)
            .ok()
    })
    .ok_or_else(|| {
        anyhow::anyhow!(
            "missing required final RMSNorm weight tensor (`model.norm.weight`) in harvest checkpoint {}",
            ckpt_dir.display()
        )
    })?;
    ensure!(
        !norm_vec.is_empty() && norm_vec.iter().all(|v| v.is_finite()),
        "invalid or non-finite final RMSNorm weight tensor in {}",
        ckpt_dir.display()
    );
    Ok(norm_vec)
}
