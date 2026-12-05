//! Sidecar I/O, topology witness, RMSNorm weight loading, and live `bf16` background-prefix
//! capture helpers for `portia-lab wsm harvest`.

use portia_arch::model_identity::ResolvedStopProfile;

pub const MIN_LIVE_BF16_SILENCE_PREFIXES: usize = 16;
const DEFAULT_LIVE_SILENT_PREFIX_LEN: usize = 8;
const NUM_SILENT_PREFIXES: usize = 4;
const SILENT_PREFIX_LEN: usize = 4;

fn plain_background_ids(profile: &ResolvedStopProfile) -> Result<Vec<u32>> {
    let ids: Vec<_> = (0..profile.natural_vocab_ceiling().get())
        .filter(|&id| profile.is_plain(id))
        .collect();
    ensure!(!ids.is_empty(), "tokenizer has no plain background token");
    Ok(ids)
}

fn static_silent_background_prefixes(profile: &ResolvedStopProfile) -> Result<Vec<Vec<u32>>> {
    let ids = plain_background_ids(profile)?;
    let mut prefixes: Vec<Vec<u32>> = (0..NUM_SILENT_PREFIXES)
        .map(|p| {
            (0..SILENT_PREFIX_LEN)
                .map(|t| ids[(p * 7 + t * 3 + 1) % ids.len()])
                .collect()
        })
        .collect();
    if let Some(start) = profile.role_token_ids().next() {
        prefixes[0][0] = start;
    }
    Ok(prefixes)
}

fn default_live_bf16_background_prefixes(
    count: usize,
    profile: &ResolvedStopProfile,
) -> Result<Vec<Vec<u32>>> {
    let ids = plain_background_ids(profile)?;
    let n = count.max(MIN_LIVE_BF16_SILENCE_PREFIXES);
    let skip_zero = usize::from(ids[0] == 0 && ids.len() > 1);
    let pool = &ids[skip_zero..];
    let mut state = 0x2026_1126_02C5_BF16_u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let role_start = profile.role_token_ids().next();
    let batches = (0..n)
        .map(|idx| {
            let mut seq: Vec<u32> = (0..DEFAULT_LIVE_SILENT_PREFIX_LEN)
                .map(|_| pool[(next_u64() % pool.len() as u64) as usize])
                .collect();
            if let Some(start) = role_start {
                if idx % 2 == 0 {
                    seq[0] = start;
                } else if idx % 4 == 1 && seq.len() > 4 {
                    seq[4] = start;
                }
            }
            seq
        })
        .collect();
    Ok(batches)
}
use anyhow::{ensure, Context, Result};
use half::bf16;
use portia_compiler::ir::lowered_plan::PlanTopologyWitness;
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::{
    load_exact_safetensor_f64, read_activation_sidecar, resolve_checkpoint_layout,
    write_f64_row_matrices_sidecar, Qwen35CheckpointConfig,
};
use portia_core::relay::protocol::sibling_deflation::{InspectBf16ForwardRequest, LayerHookPoint};
use portia_core::{CartridgeBank, ComputeDtype};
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

/// A native task/control pair or an admissible rescue was unavailable for this root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantitativeStanceOmission {
    pub root: portia_worlds_extra::category::LatentRootId,
    pub habit: portia_core::domain::epistemic::CognitiveHabit,
    pub reason: QuantitativeStanceOmissionReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantitativeStanceOmissionReason {
    NoMatchedWarrantControl,
    NoQualifiedRescue,
    UnscoreableCompletion,
}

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
    pub guard_roots: Vec<WsmHarvestRootRecord>,
    /// The common fitter measures each allocated candidate with its exact predecessor mount.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_request: Option<portia_arch::wire::placement::PlacementMeasurementPlan>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quantitative_stance_omissions: Vec<QuantitativeStanceOmission>,
    pub divergent_pairs_count: usize,
    pub measured_capture_dtype: ComputeDtype,
    pub world_source: crate::category::WsmWorldSource,
    pub magnitude_band: portia_worlds_extra::category::reduction::quantitative::MagnitudeProfile,
    pub supervision: Vec<super::harvest_runner::supervision::HarvestSupervision>,
    #[serde(default)]
    pub exact_bf16_zero: bool,
    #[serde(default)]
    pub background_prefixes_captured: usize,
    #[serde(default)]
    pub background_activation_rows: usize,
}

#[derive(Default)]
pub(super) struct CapturedBf16Background {
    pub residuals: Vec<Vec<f64>>,
    pub prefix_ids: Vec<String>,
    pub cursor_tokens: Vec<Vec<u32>>,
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

fn read_bf16_sidecar_rows(
    st: &SafeTensors,
    sidecar_path: &Path,
    name: &str,
    inspect_layer: usize,
    expected_cols: usize,
) -> Result<Vec<Vec<f64>>> {
    let tensor_key = format!("{name}.{inspect_layer}");
    let view = st.tensor(&tensor_key)
        .with_context(|| format!("background archive {} lacks {tensor_key}", sidecar_path.display()))?;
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
    Ok(rows)
}

pub(super) fn capture_harvest_bf16_background_rows(
    worker: &mut StdioQwenWorkerClient,
    stops: &portia_arch::model_identity::ResolvedStopProfile,
    inspect_layer: usize,
    hidden_dim: usize,
    num_background_prefixes: usize,
    tmp_dir: &Path,
) -> Result<CapturedBf16Background> {
    ensure!(
        num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
        "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
        MIN_LIVE_BF16_SILENCE_PREFIXES
    );
    let mut batches = default_live_bf16_background_prefixes(num_background_prefixes, stops)?;
    batches.extend(static_silent_background_prefixes(stops)?);

    let mut captured = CapturedBf16Background { prefixes_captured: batches.len(), ..Default::default() };
    for (idx, batch) in batches.iter().enumerate() {
        let sc_path = tmp_dir.join(format!("bg_prefix_{idx:04}.safetensors"));
        WorkerTransport::inspect_bf16_forward(
            worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: vec![inspect_layer],
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(sc_path.clone()),
                return_layer_inputs_inline: false,
                top_k_logits: 1,
            },
        )
        .with_context(|| {
            format!(
                "wsm harvest --exact-bf16-zero inspect_bf16_forward failed on background prefix {idx}"
            )
        })?;

        let bytes = fs::read(&sc_path).with_context(|| format!("open background prefix {idx} sidecar"))?;
        let archive = SafeTensors::deserialize(&bytes)?;
        let batch_rows = read_bf16_sidecar_rows(&archive, &sc_path, "mlp_input", inspect_layer, hidden_dim)?;
        let residuals = read_bf16_sidecar_rows(&archive, &sc_path, "residual", inspect_layer, hidden_dim)?;
        ensure!(batch_rows.len() == batch.len() && residuals.len() == batch.len(),
            "background prefix {idx}: expected {} paired gate/residual rows", batch.len());
        use sha2::Digest;
        let mut hasher = sha2::Sha256::new();
        for token in batch { hasher.update(token.to_le_bytes()); }
        let id = format!("neutral-bpe/{:x}", hasher.finalize());
        captured.prefix_ids.extend(std::iter::repeat_n(id, batch_rows.len()));
        captured.cursor_tokens.extend((1..=batch.len()).map(|end| batch[..end].to_vec()));
        captured.rows.extend(batch_rows);
        captured.residuals.extend(residuals);
    }
    Ok(captured)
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
    Ok(PlanTopologyWitness::from_checkpoint_config(compat, &cfg))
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
