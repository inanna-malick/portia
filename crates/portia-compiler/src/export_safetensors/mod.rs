//! Bounded-memory (`< 12 MiB` RSS, zero Python/PyTorch) streaming `.safetensors` checkpoint
//! exporter powered by [`safetensors_surgeon`].
//!
//! Seamlessly exports both:
//! - **2D feed-forward `Qwen3` & `Qwen3.5` checkpoints** via [`MlpWidenPlan`] (`ActiveWiden` /
//!   `ZeroWidenIdentity`), [`NativeMlpSlotReplacePlan`] (`NativeSlotReplace`),
//!   [`TensorEdit::AddProjectedDense2D`], and `tie_word_embeddings`-verified `vocab_patches`
//!   (with `151659..=151664` FIM-row preservation on `Qwen3`), and
//! - **3D `Inkling-2-Mini` (`Inkling2Loop`) MoE checkpoints** via [`safetensors_surgeon::InklingMoEWidenPlan`]
//!   (`128 -> 128 + K` `MXFP8 1x32` / `NVFP4` / `BF16` routed experts, `/ g_i` `ShortConv` cursor
//!   precompensation, Modula-verified `15`-token `vocab_patches`, and optional zero-resize `tokenizer.json` patching).
//!
//! Every export stages shards, tokenizer rewrites, provenance, and receipts inside a sibling staging
//! directory before open-FD SHA-256 + header reload verification and no-clobber atomic publication (`R2-16`).

mod hf_config;
pub mod receipt;

pub use receipt::{
    EmittedTensorTargetReceipt, ExportSafetensorsReceipt, ProjectedDenseEditSpec,
    QwenExportPlacement, PORTIA_EXPORT_RECEIPT_SCHEMA_V1,
};

use crate::inkling::recipe::build_inkling_export_plan_filtered_internal;
use crate::inkling::{
    build_inkling_export_plan_from_skeleton, canonical_exo_isa_tokenizer_rewrite_specs,
    empirical_outlier_coords_for_dim, extract_inkling_skeleton, HydratedInklingSkeleton,
    ShortConvWeights, SCONV_KERNEL_SIZE,
};
use crate::model_identity::{
    compute_snapshot_compatibility_key, inspect_cartridge, is_inkling2_model_type,
    is_unpatched_base_cartridge_sentinel, resolve_model_family, InspectedCartridge,
    ModelIdentityError, RuntimeProvenance, SnapshotProvenanceError, WorkerLaunchOptions,
};
use crate::numerics::checkpoint::io::{
    checkpoint_declares_untied_embeddings, is_vocab_or_head_tensor_name,
    load_exact_selective_bf16_rows, resolve_checkpoint_layout, stream_exact_safetensor_2d_chunks_f64,
    verify_tied_vocab_tensors_equal, EMBED_TENSOR_CANDIDATES, LM_HEAD_TENSOR_CANDIDATES,
};
use crate::numerics::checkpoint::qwen_config::Qwen35CheckpointConfig;
use crate::numerics::checkpoint::tool_tokens::compute_qwen3_fim_rows_sha256;
use crate::numerics::StateMatrix;
use crate::wire::{WireCartridgeManifestJson, WireSiteCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use hf_config::{
    inspect_hf_config, stamp_entry_into_layer_buffers, validate_checkpoint_identity,
    write_exported_model_provenance, HfMlpConfigSummary, LayerAppendBuffers,
};
use portia_core::bpe::QWEN3_FIM_PROTECTED_IDS;
use portia_core::{ArtifactKind, ComputeDtype, OutputHeadBinding};
use safetensors_surgeon::inkling::patch_inkling_tokenizer_dir;
use safetensors_surgeon::{
    load_checkpoint_headers, read_checkpoint_tensor_f64, stage_checkpoint_patch_no_clobber,
    CheckpointPatchPlan, DenseDeltaSource2D, LayerMlpAppendSpec, LayerNativeMlpReplaceSpec,
    MlpWidenPlan, NativeMlpSlotReplacePlan, OutputStrategy, PatchReceipt, TensorEdit,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct ScopedTempFile(PathBuf);

impl ScopedTempFile {
    fn new(stem: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "portia_{stem}_{}_{nanos}_{seq}.safetensors",
            std::process::id()
        ));
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScopedTempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Options controlling `export-safetensors` provenance, placement mode, dense subspace projection,
/// dynamic-bank selection, and `Inkling` 3D export.
#[derive(Debug, Clone, Default)]
pub struct ExportSafetensorsOptions {
    /// Allow exporting only `permanent_static` (or `vocab_patches`) even when the cartridge declares dynamic `banks`.
    pub static_only: bool,
    /// Rewrite the `14` `Exo` ISA special tokens in `<out_dir>/tokenizer.json` & `tokenizer_config.json` (`0` resize).
    pub patch_exo_tokenizer: bool,
    /// Optional `inkling_skeleton.safetensors` path supplying `ShortConv` & `BlockAttnRes` reader queries on `Inkling2Loop` exports.
    pub skeleton_safetensors: Option<PathBuf>,
    /// Optional alignment multiple (`e.g. 8`) for appended `Inkling2Loop` routed experts.
    pub pad_experts_to_multiple: Option<usize>,
    /// Worker/model provenance override options (`allow_cartridge_model_mismatch` or `model_family`).
    pub launch_options: WorkerLaunchOptions,
    /// Optional explicit Qwen placement regime (`ActiveWiden`, `ZeroWidenIdentity`, or `NativeSlotReplace`).
    pub placement: Option<QwenExportPlacement>,
    /// Optional right-orthogonal subspace-projected 2D dense edits (`Delta = Delta_raw - (Delta_raw Q) Q^T`).
    pub projected_dense_edits: Vec<ProjectedDenseEditSpec>,
    /// Optional native-width (`tensor_byte_delta == 0`) SwiGLU slot replacements for `QwenExportPlacement::NativeSlotReplace`.
    pub native_slot_edits: Vec<LayerNativeMlpReplaceSpec>,
}

/// Serde wire representation of [`LayerNativeMlpReplaceSpec`] serialized under
/// `"native_slot_replacements"` in native-width category v2 cartridge manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireNativeMlpReplaceSpecJson {
    #[serde(alias = "layer_idx")]
    pub layer_index: usize,
    pub slot_indices: Vec<usize>,
    /// Shape `[slot_indices.len(), hidden_size]` row-major.
    pub gate_rows: Vec<f32>,
    /// Shape `[slot_indices.len(), hidden_size]` row-major.
    pub up_rows: Vec<f32>,
    /// Shape `[hidden_size, slot_indices.len()]` row-major.
    pub down_cols: Vec<f32>,
    /// SHA-256 witness over the pre-edit `(gate_row, up_row, down_col)` triplets on the host checkpoint (`Astra B11`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub expected_base_triplet_sha256: String,
}

impl From<WireNativeMlpReplaceSpecJson> for LayerNativeMlpReplaceSpec {
    fn from(wire: WireNativeMlpReplaceSpecJson) -> Self {
        Self {
            layer_index: wire.layer_index,
            slot_indices: wire.slot_indices,
            gate_rows: wire.gate_rows,
            up_rows: wire.up_rows,
            down_cols: wire.down_cols,
        }
    }
}

impl From<&LayerNativeMlpReplaceSpec> for WireNativeMlpReplaceSpecJson {
    fn from(spec: &LayerNativeMlpReplaceSpec) -> Self {
        Self {
            layer_index: spec.layer_index,
            slot_indices: spec.slot_indices.clone(),
            gate_rows: spec.gate_rows.clone(),
            up_rows: spec.up_rows.clone(),
            down_cols: spec.down_cols.clone(),
            expected_base_triplet_sha256: String::new(),
        }
    }
}

#[inline]
fn canonical_bf16_le_bytes(v: f64, ctx: &str) -> Result<[u8; 2]> {
    ensure!(v.is_finite(), "non-finite base triplet value ({v}) in {ctx}");
    let clean = if v == 0.0 { 0.0 } else { v };
    let b = bf16::from_f64(clean);
    ensure!(
        b.is_finite(),
        "non-finite bf16 rounded base triplet value ({b} from {v}) in {ctx}"
    );
    Ok(b.to_bits().to_le_bytes())
}

/// Compute a deterministic SHA-256 digest over the pre-edit `(gate_row, up_row, down_col)` witness
/// for `slot_indices` at `layer_index` (`Astra B11`).
pub fn compute_native_base_triplet_sha256(
    layer_index: usize,
    slot_indices: &[usize],
    hidden_size: usize,
    base_gate_rows: &[Vec<f64>],
    base_up_rows: &[Vec<f64>],
    base_down_cols: &[Vec<f64>],
) -> Result<String> {
    let k = slot_indices.len();
    ensure!(
        k > 0 && hidden_size > 0,
        "compute_native_base_triplet_sha256 requires non-empty slot_indices ({k}) and hidden_size ({hidden_size})"
    );
    ensure!(
        base_gate_rows.len() == k && base_up_rows.len() == k && base_down_cols.len() == k,
        "compute_native_base_triplet_sha256 triplet count mismatch: k={k}, gate={}, up={}, down={}",
        base_gate_rows.len(),
        base_up_rows.len(),
        base_down_cols.len()
    );
    let mut hasher = Sha256::new();
    hasher.update(b"portia-native-base-triplet-v1\0");
    hasher.update((layer_index as u64).to_le_bytes());
    hasher.update((hidden_size as u64).to_le_bytes());
    hasher.update((k as u64).to_le_bytes());
    for (i, &slot_idx) in slot_indices.iter().enumerate() {
        ensure!(
            base_gate_rows[i].len() == hidden_size
                && base_up_rows[i].len() == hidden_size
                && base_down_cols[i].len() == hidden_size,
            "compute_native_base_triplet_sha256 hidden_size mismatch at slot {slot_idx} (expected {hidden_size})"
        );
        hasher.update((slot_idx as u64).to_le_bytes());
        for &v in &base_gate_rows[i] {
            hasher.update(canonical_bf16_le_bytes(v, "base_gate_row")?);
        }
        for &v in &base_up_rows[i] {
            hasher.update(canonical_bf16_le_bytes(v, "base_up_row")?);
        }
        for &v in &base_down_cols[i] {
            hasher.update(canonical_bf16_le_bytes(v, "base_down_col")?);
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn verify_manifest_native_base_triplet_witnesses(
    checkpoint_dir: &Path,
    hf: &HfMlpConfigSummary,
    wire_specs: &[WireNativeMlpReplaceSpecJson],
) -> Result<()> {
    for spec in wire_specs {
        if spec.expected_base_triplet_sha256.is_empty() {
            continue;
        }
        let exp = spec.expected_base_triplet_sha256.trim();
        ensure!(
            exp.len() == 64 && exp.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "invalid expected_base_triplet_sha256 {:?} on layer {} in {}: expected 64-char lowercase hex SHA-256",
            spec.expected_base_triplet_sha256,
            spec.layer_index,
            checkpoint_dir.display()
        );
        ensure!(
            spec.layer_index < hf.num_layers,
            "native_slot_replacements layer_index {} out of bounds for num_layers {}",
            spec.layer_index,
            hf.num_layers
        );
        let pfx = format!("{}.{}", hf.layer_prefix, spec.layer_index);
        let gate_key = format!("{pfx}.mlp.gate_proj.weight");
        let up_key = format!("{pfx}.mlp.up_proj.weight");
        let down_key = format!("{pfx}.mlp.down_proj.weight");

        let gate_map =
            load_exact_selective_bf16_rows(checkpoint_dir, &gate_key, &spec.slot_indices)
                .with_context(|| {
                    format!(
                        "loading pre-edit `{gate_key}` witness rows {:?}",
                        spec.slot_indices
                    )
                })?;
        let up_map = load_exact_selective_bf16_rows(checkpoint_dir, &up_key, &spec.slot_indices)
            .with_context(|| {
                format!(
                    "loading pre-edit `{up_key}` witness rows {:?}",
                    spec.slot_indices
                )
            })?;

        let k = spec.slot_indices.len();
        let mut down_cols: Vec<Vec<f64>> = vec![vec![0.0_f64; hf.hidden_size]; k];
        for &sj in &spec.slot_indices {
            ensure!(
                sj < hf.intermediate_size,
                "native_slot_replacements slot_index {sj} out of bounds for intermediate_size {}",
                hf.intermediate_size
            );
        }
        let (d_rows, d_cols) = stream_exact_safetensor_2d_chunks_f64(
            checkpoint_dir,
            &down_key,
            None,
            256,
            |row_start, chunk_rows, ncols, chunk_f64| {
                if ncols != hf.intermediate_size {
                    return Err(crate::error::V2CompilerError::DimensionMismatch {
                        context: "verify_manifest_native_base_triplet_witnesses(down_proj_cols)",
                        expected: hf.intermediate_size,
                        actual: ncols,
                    });
                }
                for r_rel in 0..chunk_rows {
                    let r_abs = row_start + r_rel;
                    if r_abs >= hf.hidden_size {
                        return Err(crate::error::V2CompilerError::DimensionMismatch {
                            context: "verify_manifest_native_base_triplet_witnesses(down_proj_rows)",
                            expected: hf.hidden_size,
                            actual: r_abs + 1,
                        });
                    }
                    let row_slice = &chunk_f64[r_rel * ncols..(r_rel + 1) * ncols];
                    for (i, &sj) in spec.slot_indices.iter().enumerate() {
                        down_cols[i][r_abs] = row_slice[sj];
                    }
                }
                Ok(())
            },
        )
        .with_context(|| format!("streaming pre-edit `{down_key}` witness columns"))?;
        ensure!(
            d_rows == hf.hidden_size && d_cols == hf.intermediate_size,
            "`{down_key}` shape ({d_rows}, {d_cols}) != expected ({}, {})",
            hf.hidden_size,
            hf.intermediate_size
        );

        let mut gate_rows = Vec::with_capacity(k);
        let mut up_rows = Vec::with_capacity(k);
        for &sj in &spec.slot_indices {
            gate_rows.push(
                gate_map
                    .get(&sj)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("missing `{gate_key}` row {sj}"))?,
            );
            up_rows.push(
                up_map
                    .get(&sj)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("missing `{up_key}` row {sj}"))?,
            );
        }

        let actual_sha = compute_native_base_triplet_sha256(
            spec.layer_index,
            &spec.slot_indices,
            hf.hidden_size,
            &gate_rows,
            &up_rows,
            &down_cols,
        )?;
        if actual_sha != exp {
            bail!(
                "B11 pre-edit native slot triplet witness mismatch on layer {} slots {:?} in {}: expected_base_triplet_sha256={exp}, target_checkpoint_sha256={actual_sha}",
                spec.layer_index,
                spec.slot_indices,
                checkpoint_dir.display()
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
struct WireLowRankFactorsJson {
    rank: NonZeroUsize,
    left_rows_by_rank: Vec<f32>,
    right_rank_by_cols: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum WireDenseDeltaSourceJson {
    ExternallyTagged(WireDenseDeltaSourceExternalJson),
    InternallyTagged(WireDenseDeltaSourceTaggedJson),
    FlatRowMajor(Vec<f32>),
}

#[derive(Debug, Clone, Deserialize)]
enum WireDenseDeltaSourceExternalJson {
    #[serde(alias = "materialized_row_major")]
    MaterializedRowMajor(Vec<f32>),
    #[serde(alias = "low_rank_factors")]
    LowRankFactors(WireLowRankFactorsJson),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WireDenseDeltaSourceTaggedJson {
    #[serde(alias = "MaterializedRowMajor")]
    MaterializedRowMajor {
        #[serde(alias = "values", alias = "delta_row_major")]
        data: Vec<f32>,
    },
    #[serde(alias = "LowRankFactors")]
    LowRankFactors {
        rank: NonZeroUsize,
        left_rows_by_rank: Vec<f32>,
        right_rank_by_cols: Vec<f32>,
    },
}

impl From<WireDenseDeltaSourceJson> for DenseDeltaSource2D {
    fn from(wire: WireDenseDeltaSourceJson) -> Self {
        match wire {
            WireDenseDeltaSourceJson::ExternallyTagged(ext) => match ext {
                WireDenseDeltaSourceExternalJson::MaterializedRowMajor(v) => {
                    Self::MaterializedRowMajor(v)
                }
                WireDenseDeltaSourceExternalJson::LowRankFactors(lr) => Self::LowRankFactors {
                    rank: lr.rank,
                    left_rows_by_rank: lr.left_rows_by_rank,
                    right_rank_by_cols: lr.right_rank_by_cols,
                },
            },
            WireDenseDeltaSourceJson::InternallyTagged(tag) => match tag {
                WireDenseDeltaSourceTaggedJson::MaterializedRowMajor { data } => {
                    Self::MaterializedRowMajor(data)
                }
                WireDenseDeltaSourceTaggedJson::LowRankFactors {
                    rank,
                    left_rows_by_rank,
                    right_rank_by_cols,
                } => Self::LowRankFactors {
                    rank,
                    left_rows_by_rank,
                    right_rank_by_cols,
                },
            },
            WireDenseDeltaSourceJson::FlatRowMajor(v) => Self::MaterializedRowMajor(v),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum WireProtectedSubspaceJson {
    Subspace(crate::numerics::subspace::OrthonormalSubspace),
    BasisRows(Vec<Vec<f64>>),
}

#[derive(Debug, Clone, Deserialize)]
struct WireProjectedDenseEditJson {
    tensor_name: String,
    rows: usize,
    cols: usize,
    #[serde(default)]
    source: Option<WireDenseDeltaSourceJson>,
    #[serde(default)]
    delta_row_major: Option<Vec<f32>>,
    #[serde(default)]
    rank: Option<NonZeroUsize>,
    #[serde(default)]
    left_rows_by_rank: Option<Vec<f32>>,
    #[serde(default)]
    right_rank_by_cols: Option<Vec<f32>>,
    #[serde(default, alias = "protected_basis_rows")]
    protected_input_subspace: Option<WireProtectedSubspaceJson>,
    #[serde(default)]
    protected_input_basis_rows: Option<Vec<f64>>,
    #[serde(default)]
    q_rank: Option<usize>,
}

impl WireProjectedDenseEditJson {
    fn into_spec(self) -> Result<ProjectedDenseEditSpec> {
        let source = if let Some(src) = self.source {
            DenseDeltaSource2D::from(src)
        } else if let Some(flat) = self.delta_row_major {
            DenseDeltaSource2D::MaterializedRowMajor(flat)
        } else if let (Some(rank), Some(left_rows_by_rank), Some(right_rank_by_cols)) =
            (self.rank, self.left_rows_by_rank, self.right_rank_by_cols)
        {
            DenseDeltaSource2D::LowRankFactors {
                rank,
                left_rows_by_rank,
                right_rank_by_cols,
            }
        } else {
            bail!(
                "projected_dense_edits entry on {:?} missing `source` / `delta_row_major` / low-rank factors",
                self.tensor_name
            );
        };

        let protected_input_subspace = match self.protected_input_subspace {
            Some(WireProtectedSubspaceJson::Subspace(sub)) => sub,
            Some(WireProtectedSubspaceJson::BasisRows(rows_2d)) => {
                if rows_2d.is_empty() {
                    crate::numerics::subspace::OrthonormalSubspace::empty(self.cols)
                } else {
                    for r in &rows_2d {
                        if r.len() != self.cols {
                            bail!(
                                "projected_dense_edits on {:?}: basis row len ({}) != cols ({})",
                                self.tensor_name,
                                r.len(),
                                self.cols
                            );
                        }
                    }
                    let mat = StateMatrix::from_rows("projected_dense_edit_basis", &rows_2d)?;
                    crate::numerics::subspace::OrthonormalSubspace::from_row_space_svd(
                        "projected_dense_edit_basis",
                        &mat,
                        1e-9,
                        rows_2d.len().min(self.cols),
                    )?
                }
            }
            None => {
                if let Some(flat_basis) = self.protected_input_basis_rows {
                    if flat_basis.is_empty() {
                        crate::numerics::subspace::OrthonormalSubspace::empty(self.cols)
                    } else {
                        if self.cols == 0 || flat_basis.len() % self.cols != 0 {
                            bail!(
                                "projected_dense_edits on {:?}: protected_input_basis_rows len ({}) is not a multiple of cols ({})",
                                self.tensor_name,
                                flat_basis.len(),
                                self.cols
                            );
                        }
                        let inferred_r = flat_basis.len() / self.cols;
                        if let Some(qr) = self.q_rank {
                            if qr != inferred_r {
                                bail!(
                                    "projected_dense_edits on {:?}: q_rank ({qr}) != basis rows ({inferred_r})",
                                    self.tensor_name
                                );
                            }
                        }
                        let mat = StateMatrix::try_new(
                            "projected_dense_edit_basis_flat",
                            inferred_r,
                            self.cols,
                            flat_basis,
                        )?;
                        crate::numerics::subspace::OrthonormalSubspace::from_row_space_svd(
                            "projected_dense_edit_basis_flat",
                            &mat,
                            1e-9,
                            inferred_r.min(self.cols),
                        )?
                    }
                } else {
                    crate::numerics::subspace::OrthonormalSubspace::empty(self.cols)
                }
            }
        };

        Ok(ProjectedDenseEditSpec {
            tensor_name: self.tensor_name,
            rows: self.rows,
            cols: self.cols,
            source,
            protected_input_subspace,
        })
    }
}

fn infer_local_snapshot_revision(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parent = path.parent()?.file_name()?.to_str()?;
    (parent == "snapshots" && name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_lowercase())
}

fn inspect_native_slot_manifest_pre_widen_guard(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    raw_bytes: &[u8],
    raw_str: &str,
    launch_options: &WorkerLaunchOptions,
) -> Result<(RuntimeProvenance, WireCartridgeManifestJson)> {
    let model_str = checkpoint_dir.to_string_lossy();
    let family = resolve_model_family(&model_str, launch_options.model_family.as_deref())?;
    let local_revision = infer_local_snapshot_revision(checkpoint_dir);
    let compat_res = checkpoint_dir.is_dir().then(|| {
        compute_snapshot_compatibility_key(
            checkpoint_dir,
            family.as_deref(),
            ComputeDtype::Bfloat16,
            None,
        )
    });

    let manifest: WireCartridgeManifestJson = serde_json::from_str(raw_str)
        .with_context(|| format!("invalid cartridge JSON at {}", cartridge_json.display()))?;
    // Validate full schema integrity while relaxing `widened_slots == 0 && vocab_patches.is_empty()`
    // because native-slot replacements carry zero widened slots (`tensor_byte_delta == 0`).
    let mut schema_probe = manifest.clone();
    if schema_probe.widened_slots == 0 {
        schema_probe.widened_slots = 1;
    }
    schema_probe
        .verify_schema_integrity_allowing_identity()
        .with_context(|| format!("invalid cartridge manifest at {}", cartridge_json.display()))?;

    let artifact_family = manifest.model_family()?.map(str::to_string);
    let cart_compat = manifest.checkpoint_compatibility.clone();
    let cart_prov_rec = manifest.provenance_record.clone();
    let cart_rev_opt = manifest
        .header
        .as_ref()
        .and_then(|h| h.checkpoint_revision.clone());

    let mut result = RuntimeProvenance {
        requested_model: model_str.into_owned(),
        resolved_model_family: family.clone(),
        model_mismatch_override: launch_options.allow_cartridge_model_mismatch,
        checkpoint_revision: local_revision.clone(),
        resolved_model_path: checkpoint_dir
            .is_dir()
            .then(|| checkpoint_dir.to_string_lossy().into_owned()),
        ..Default::default()
    };

    let has_compat_attestation = cart_prov_rec.is_some() || cart_compat.is_some();
    result.compatibility_key = match compat_res {
        Some(Ok(key)) => Some(Box::new(key)),
        Some(Err(err))
            if !launch_options.allow_cartridge_model_mismatch && has_compat_attestation =>
        {
            return Err(err);
        }
        Some(Err(err))
            if !launch_options.allow_cartridge_model_mismatch
                && matches!(
                    err.downcast_ref::<SnapshotProvenanceError>(),
                    Some(
                        SnapshotProvenanceError::InvalidSafetensorsHeader { .. }
                            | SnapshotProvenanceError::InvalidWeightIndex { .. }
                            | SnapshotProvenanceError::MissingWeightShard { .. }
                    )
                ) =>
        {
            return Err(err);
        }
        Some(Err(_)) | None => None,
    };

    if !launch_options.allow_cartridge_model_mismatch {
        if family.is_none() {
            return Err(ModelIdentityError::UnknownModelFamily {
                model: checkpoint_dir.to_string_lossy().into_owned(),
            }
            .into());
        }
        if artifact_family != family {
            return Err(ModelIdentityError::CartridgeModelMismatch {
                requested: family,
                cartridge: artifact_family,
                path: cartridge_json.display().to_string(),
            }
            .into());
        }
        if let (Some(runtime_rev), Some(cart_rev)) =
            (local_revision.as_deref(), cart_rev_opt.as_deref())
        {
            if !cart_rev.trim().is_empty() && !runtime_rev.eq_ignore_ascii_case(cart_rev.trim()) {
                return Err(SnapshotProvenanceError::CartridgeRevisionMismatch {
                    runtime_rev: runtime_rev.to_string(),
                    cartridge_rev: cart_rev.to_string(),
                    path: cartridge_json.display().to_string(),
                }
                .into());
            }
        }
        if let Some(runtime_key) = result.compatibility_key.as_deref() {
            if let Some(record) = &cart_prov_rec {
                if record.artifact_kind() != ArtifactKind::CompiledCartridge {
                    bail!(
                        "cartridge provenance_record artifact_kind must be compiled_cartridge, got {}",
                        record.artifact_kind().as_str()
                    );
                }
                let cart_key = record
                    .attestation()
                    .require_compatibility()
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
                cart_key
                    .verify_compatible_with(runtime_key)
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
            if let Some(cart_key) = &cart_compat {
                cart_key
                    .verify_compatible_with(runtime_key)
                    .map_err(SnapshotProvenanceError::CartridgeRuntimeMismatch)?;
            }
        }
    }

    result.cartridge_path = Some(cartridge_json.display().to_string());
    result.cartridge_sha256 = Some(format!("{:x}", Sha256::digest(raw_bytes)));
    result.cartridge_model_family = artifact_family;
    Ok((result, manifest))
}

fn describe_tensor_edit(edit: &TensorEdit) -> &'static str {
    match edit {
        TensorEdit::AddDense2D { .. } => "add_dense_2d",
        TensorEdit::AddProjectedDense2D { .. } => "add_projected_dense_2d",
        TensorEdit::ReplaceRows2D { .. } => "replace_rows_2d",
        TensorEdit::ReplaceCols2D { .. } => "replace_cols_2d",
        TensorEdit::ReplaceMatrix2D { .. } => "replace_matrix_2d",
        TensorEdit::ReplaceVec1D { .. } => "replace_vec_1d",
        TensorEdit::ReplaceExperts3D { .. } => "replace_experts_3d",
        TensorEdit::AppendRows2D { .. } => "append_rows_2d",
        TensorEdit::AppendCols2D { .. } => "append_cols_2d",
        TensorEdit::AppendVec1D { .. } => "append_vec_1d",
        TensorEdit::AppendExperts3D { .. } => "append_experts_3d",
    }
}

fn collect_physical_targets(plan: &CheckpointPatchPlan) -> Vec<EmittedTensorTargetReceipt> {
    plan.edits()
        .iter()
        .map(|(name, edit)| EmittedTensorTargetReceipt {
            tensor_name: name.clone(),
            edit_kind: describe_tensor_edit(edit).to_string(),
        })
        .collect()
}

fn write_export_receipt_in_stage(
    stage_dir: &Path,
    receipt: &ExportSafetensorsReceipt,
) -> Result<()> {
    use std::io::Write;
    let path = stage_dir.join("portia_export_receipt.json");
    let payload = serde_json::to_vec_pretty(receipt)?;
    let mut file = std::fs::File::create(&path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    file.write_all(&payload)
        .with_context(|| format!("failed to write {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to fsync {}", path.display()))?;
    Ok(())
}

/// Export a pure `M -> M + widened_slots` zero-padded identity checkpoint (`zero-widen` control)
/// without requiring a cartridge manifest, verified and published atomically under `R2-16`.
pub fn export_zero_widen_checkpoint(
    checkpoint_dir: &Path,
    out_dir: &Path,
    widened_slots: NonZeroUsize,
    copy_unmodified_shards: bool,
) -> Result<ExportSafetensorsReceipt> {
    export_zero_widen_checkpoint_with_family(
        checkpoint_dir,
        out_dir,
        widened_slots,
        copy_unmodified_shards,
        None,
    )
}

/// Export a pure `M -> M + widened_slots` zero-padded identity checkpoint (`zero-widen` control)
/// with an optional explicit canonical `model_family` override for uncached local snapshots.
pub fn export_zero_widen_checkpoint_with_family(
    checkpoint_dir: &Path,
    out_dir: &Path,
    widened_slots: NonZeroUsize,
    copy_unmodified_shards: bool,
    explicit_family: Option<&str>,
) -> Result<ExportSafetensorsReceipt> {
    let hf = inspect_hf_config(checkpoint_dir)?;
    if hf.model_type.as_deref().is_some_and(is_inkling2_model_type) {
        bail!("export_zero_widen_checkpoint applies to 2D Qwen feed-forward checkpoints, not 3D MoE");
    }
    let is_tied_ckpt = !checkpoint_declares_untied_embeddings(checkpoint_dir);
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(checkpoint_dir)
            .context("pre-export tied vocabulary/head equality check failed")?;
    }
    let strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };
    let plan = MlpWidenPlan::zero_widen_identity(
        hf.layer_prefix,
        hf.num_layers,
        hf.hidden_size,
        hf.intermediate_size,
        widened_slots,
        strategy,
    )
    .into_patch_plan()
    .context("MlpWidenPlan::zero_widen_identity validation failed")?;

    let source_compatibility = compute_snapshot_compatibility_key(
        checkpoint_dir,
        explicit_family,
        ComputeDtype::Bfloat16,
        None,
    )
    .ok();
    let prov = RuntimeProvenance {
        requested_model: checkpoint_dir.display().to_string(),
        resolved_model_family: source_compatibility
            .as_ref()
            .map(|k| k.canonical_model_family().to_string()),
        ..Default::default()
    };
    let physical_targets = collect_physical_targets(&plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed")?;
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(staged.stage_dir())
            .context("post-stage tied vocabulary/head equality check failed")?;
    }
    write_exported_model_provenance(staged.stage_dir(), &prov, widened_slots.get(), &[])?;
    let mut export_receipt = ExportSafetensorsReceipt {
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: "zero_widen_identity".to_string(),
        emitted_banks: Vec::new(),
        source_compatibility,
        patch_receipt: staged.patch_receipt().clone(),
        physical_targets,
        qwen3_fim_rows_sha256_before: None,
        qwen3_fim_rows_sha256_after: None,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber checkpoint publication failed")?;
    Ok(export_receipt)
}

/// Stream-patch `checkpoint_dir` into `out_dir` with `< 12 MiB` bounded working memory.
pub fn export_cartridge_to_safetensors_dir(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_options(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        &ExportSafetensorsOptions::default(),
    )
}

/// Stream-patch `checkpoint_dir` into `out_dir` with explicit [`ExportSafetensorsOptions`].
pub fn export_cartridge_to_safetensors_dir_with_options(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_receipt(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        options,
    )
    .map(|r| r.patch_receipt)
}

fn load_partial_checkpoint_sconv_and_queries(
    checkpoint_dir: &Path,
    hidden_size: usize,
) -> Result<(BTreeMap<usize, ShortConvWeights>, BTreeMap<usize, StateMatrix>)> {
    let mut sconv_by_layer = BTreeMap::new();
    for l in 0..64usize {
        let cand_keys = [
            format!("model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            format!("model.language_model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
        ];
        if let Ok((_, vals)) = read_checkpoint_tensor_f64(checkpoint_dir, &cand_keys) {
            if vals.len() == hidden_size * SCONV_KERNEL_SIZE {
                let kmat = StateMatrix::try_new(
                    "export::post_mlp_sconv",
                    hidden_size,
                    SCONV_KERNEL_SIZE,
                    vals,
                )?;
                sconv_by_layer.insert(l, ShortConvWeights::from_kernel_d_by_4(&kmat)?);
            }
        }
    }

    let mut prot_by_layer = BTreeMap::new();
    let fin_q_cands = [
        "model.final_input.query",
        "model.language_model.final_input.query",
        "model.llm.attn_res.output_query",
    ];
    if let Ok((_, q_vals)) = read_checkpoint_tensor_f64(checkpoint_dir, &fin_q_cands) {
        if q_vals.len() == hidden_size {
            let q_mat = StateMatrix::try_new("export::final_q", 1, hidden_size, q_vals)?;
            for &l in sconv_by_layer.keys() {
                prot_by_layer.insert(l, q_mat.clone());
            }
        }
    }
    Ok((sconv_by_layer, prot_by_layer))
}

#[allow(clippy::too_many_arguments)]
fn export_inkling_3d_cartridge(
    checkpoint_dir: &Path,
    cart: &WireSiteCartridgeManifestJson,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
    hf: &HfMlpConfigSummary,
    prov: &RuntimeProvenance,
) -> Result<ExportSafetensorsReceipt> {
    if let Some(ref p) = options.placement {
        bail!(
            "QwenExportPlacement ({}) applies to 2D Qwen checkpoints, not 3D Inkling MoE",
            p.as_str()
        );
    }
    if !options.projected_dense_edits.is_empty() {
        bail!("projected_dense_edits are not supported on 3D Inkling MoE exports");
    }
    if !options.native_slot_edits.is_empty() {
        bail!("native_slot_edits apply to 2D Qwen checkpoints, not 3D Inkling MoE");
    }
    if options.static_only && !include_banks.is_empty() {
        bail!(
            "cannot specify --include-bank {:?} when static_only=true",
            include_banks
        );
    }

    let is_vocab_only = cart.widened_slots == 0
        && cart.banks.is_empty()
        && cart.permanent_static.is_empty()
        && !cart.vocab_patches.is_empty();
    if !is_vocab_only && cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint moe_intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }
    validate_checkpoint_identity(cart, hf)?;

    let mut seen_inkling_vocab = std::collections::BTreeSet::new();
    for vp in &cart.vocab_patches {
        if !seen_inkling_vocab.insert(vp.token_id) {
            bail!(
                "duplicate vocab_patches token_id={} (entry {:?}) in cartridge manifest",
                vp.token_id,
                vp.label
            );
        }
    }

    if !cart.banks.is_empty() && include_banks.is_empty() && !options.static_only {
        let available: Vec<String> = cart
            .banks
            .keys()
            .map(|k| k.0.wire_key().to_string())
            .collect();
        bail!(
            "cartridge declares dynamic banks {available:?}; pass explicit --include-bank or set static_only=true"
        );
    }

    let mut emitted_banks = Vec::new();
    if cart.permanent_static.values().any(|v| !v.is_empty()) {
        emitted_banks.push("permanent_static".to_string());
    }
    if !options.static_only {
        for raw_bank in include_banks {
            let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
                .map(portia_core::WireBankKey)
                .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
            let bank_map = cart.banks.get(&bank).ok_or_else(|| {
                anyhow::anyhow!("requested --include-bank {raw_bank:?} not found in cartridge")
            })?;
            if bank_map.values().all(Vec::is_empty) {
                bail!("requested --include-bank {raw_bank:?} contains zero slot entries");
            }
            let canonical = bank.0.wire_key().to_string();
            if !emitted_banks.contains(&canonical) {
                emitted_banks.push(canonical);
            }
        }
    }
    if !cart.vocab_patches.is_empty() {
        emitted_banks.push("vocab_patches".to_string());
    }

    let include_filter = (!include_banks.is_empty()).then_some(include_banks);
    let any_post_conv = cart
        .permanent_static
        .values()
        .flatten()
        .chain(
            cart.banks
                .iter()
                .filter(|(bk, _)| {
                    !options.static_only
                        && include_filter
                            .is_none_or(|ibs| ibs.iter().any(|b| b == bk.0.wire_key()))
                })
                .flat_map(|(_, sm)| sm.values().flatten()),
        )
        .any(|e| e.post_conv_calibrated);

    let export_plan = if let Some(ref skel_path) = options.skeleton_safetensors {
        let skel = HydratedInklingSkeleton::from_safetensors_path(skel_path)
            .with_context(|| format!("failed hydrating skeleton {}", skel_path.display()))?;
        build_inkling_export_plan_from_skeleton(
            cart,
            &skel,
            include_filter,
            options.static_only,
            options.pad_experts_to_multiple,
        )
        .context("build_inkling_export_plan_from_skeleton failed")?
    } else if any_post_conv {
        let tmp_skel = ScopedTempFile::new("auto_skeleton");
        let full_skel_opt = extract_inkling_skeleton(checkpoint_dir, tmp_skel.path())
            .ok()
            .and_then(|_| HydratedInklingSkeleton::from_safetensors_path(tmp_skel.path()).ok());
        if let Some(skel) = full_skel_opt {
            build_inkling_export_plan_from_skeleton(
                cart,
                &skel,
                include_filter,
                options.static_only,
                options.pad_experts_to_multiple,
            )
            .context("build_inkling_export_plan_from_skeleton failed")?
        } else {
            let (sconv_map, prot_map) =
                load_partial_checkpoint_sconv_and_queries(checkpoint_dir, hf.hidden_size)?;
            build_inkling_export_plan_filtered_internal(
                cart,
                (!sconv_map.is_empty()).then_some(&sconv_map),
                (!prot_map.is_empty()).then_some(&prot_map),
                empirical_outlier_coords_for_dim(hf.hidden_size),
                options.pad_experts_to_multiple,
                include_filter,
                options.static_only,
                Some(hf.hidden_size),
            )
            .context("build_inkling_export_plan_with_shortconv failed")?
        }
    } else {
        build_inkling_export_plan_filtered_internal(
            cart,
            None,
            None,
            empirical_outlier_coords_for_dim(hf.hidden_size),
            options.pad_experts_to_multiple,
            include_filter,
            options.static_only,
            Some(hf.hidden_size),
        )
        .context("build_inkling_export_plan failed")?
    };

    let widen_plan = export_plan
        .to_surgeon_widen_plan(copy_unmodified_shards)
        .context("lowering InklingCheckpointExportPlan to InklingMoEWidenPlan failed")?;
    let added_experts = widen_plan.added_experts;
    let patch_plan = widen_plan
        .into_patch_plan(checkpoint_dir)
        .context("safetensors-surgeon InklingMoEWidenPlan::into_patch_plan failed")?;

    let physical_targets = collect_physical_targets(&patch_plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed on Inkling checkpoint")?;

    if options.patch_exo_tokenizer {
        let specs = canonical_exo_isa_tokenizer_rewrite_specs()
            .context("building canonical Exo ISA tokenizer rewrite specs failed")?;
        patch_inkling_tokenizer_dir(staged.stage_dir(), staged.stage_dir(), &specs)
            .context("patch_inkling_tokenizer_dir on staged Inkling checkpoint failed")?;
    }

    write_exported_model_provenance(staged.stage_dir(), prov, added_experts, &emitted_banks)?;
    let mut export_receipt = ExportSafetensorsReceipt {
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: "inkling_moe_3d".to_string(),
        emitted_banks,
        source_compatibility: prov.compatibility_key.as_deref().cloned(),
        patch_receipt: staged.patch_receipt().clone(),
        physical_targets,
        qwen3_fim_rows_sha256_before: None,
        qwen3_fim_rows_sha256_after: None,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed on Inkling checkpoint")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber publication failed on Inkling checkpoint")?;
    Ok(export_receipt)
}

/// Stream-patch `checkpoint_dir` into `out_dir` under `R2-16` staged no-clobber publication,
/// returning the full [`ExportSafetensorsReceipt`] persisted at `<out_dir>/portia_export_receipt.json`.
pub fn export_cartridge_to_safetensors_dir_with_receipt(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<ExportSafetensorsReceipt> {
    let hf = inspect_hf_config(checkpoint_dir)?;
    let is_inkling_ckpt = hf.model_type.as_deref().is_some_and(is_inkling2_model_type);

    let mut manifest_wire_native_edits: Vec<WireNativeMlpReplaceSpecJson> = Vec::new();
    let mut manifest_native_slot_edits: Vec<LayerNativeMlpReplaceSpec> = Vec::new();
    let mut manifest_projected_dense_edits: Vec<ProjectedDenseEditSpec> = Vec::new();
    let mut manifest_declares_zero_widen_identity = false;
    let mut pre_inspected_native: Option<(RuntimeProvenance, WireCartridgeManifestJson)> = None;

    if !is_unpatched_base_cartridge_sentinel(cartridge_json) {
        if let Ok(raw_bytes) = std::fs::read(cartridge_json) {
            if let Ok(raw_str) = std::str::from_utf8(&raw_bytes) {
                if let Ok(raw_val) = serde_json::from_str::<serde_json::Value>(raw_str) {
                    if raw_val
                        .get("placement_kind")
                        .and_then(serde_json::Value::as_str)
                        == Some("zero_widen_identity")
                    {
                        manifest_declares_zero_widen_identity = true;
                    }
                    if let Some(pd_val) = raw_val
                        .get("projected_dense_edits")
                        .filter(|v| !v.is_null())
                    {
                        let parsed_pd: Vec<WireProjectedDenseEditJson> =
                            serde_json::from_value(pd_val.clone()).with_context(|| {
                                format!(
                                    "invalid `projected_dense_edits` in {}",
                                    cartridge_json.display()
                                )
                            })?;
                        manifest_projected_dense_edits = parsed_pd
                            .into_iter()
                            .map(WireProjectedDenseEditJson::into_spec)
                            .collect::<Result<Vec<_>>>()
                            .with_context(|| {
                                format!(
                                    "invalid `projected_dense_edits` entry in {}",
                                    cartridge_json.display()
                                )
                            })?;
                    }
                    if !is_inkling_ckpt {
                        if let Some(ns_val) = raw_val
                            .get("native_slot_replacements")
                            .filter(|v| !v.is_null())
                        {
                            let parsed_wire: Vec<WireNativeMlpReplaceSpecJson> =
                                serde_json::from_value(ns_val.clone()).with_context(|| {
                                    format!(
                                        "invalid `native_slot_replacements` in {}",
                                        cartridge_json.display()
                                    )
                                })?;
                            manifest_wire_native_edits = parsed_wire.clone();
                            manifest_native_slot_edits = parsed_wire
                                .into_iter()
                                .map(LayerNativeMlpReplaceSpec::from)
                                .collect();
                        }
                    }
                }
                if !is_inkling_ckpt {
                    let has_native_edits = !manifest_native_slot_edits.is_empty()
                        || !options.native_slot_edits.is_empty();
                    let has_proj_edits = !options.projected_dense_edits.is_empty()
                        || !manifest_projected_dense_edits.is_empty();
                    let is_native_placement = matches!(
                        options.placement,
                        Some(QwenExportPlacement::NativeSlotReplace)
                    ) || (options.placement.is_none()
                        && has_native_edits);
                    let is_zero_slot_aux_export = !matches!(
                        options.placement,
                        Some(QwenExportPlacement::ZeroWidenIdentity { .. })
                    ) && has_proj_edits;
                    if (is_native_placement && (has_native_edits || has_proj_edits))
                        || is_zero_slot_aux_export
                    {
                        let (prov, cart) = inspect_native_slot_manifest_pre_widen_guard(
                            checkpoint_dir,
                            cartridge_json,
                            &raw_bytes,
                            raw_str,
                            &options.launch_options,
                        )
                        .context(
                            "checkpoint <-> zero-widen-delta cartridge provenance verification failed before safetensors export",
                        )?;
                        pre_inspected_native = Some((prov, cart));
                    }
                }
            }
        }
    }

    let resolved_projected_dense_edits: Vec<ProjectedDenseEditSpec> =
        if !options.projected_dense_edits.is_empty() {
            options.projected_dense_edits.clone()
        } else {
            manifest_projected_dense_edits
        };

    if is_inkling_ckpt {
        if !resolved_projected_dense_edits.is_empty() {
            bail!("projected_dense_edits are not supported on 3D Inkling MoE exports");
        }
        let inspected = inspect_cartridge(
            &checkpoint_dir.to_string_lossy(),
            cartridge_json,
            &options.launch_options,
        )
        .context("checkpoint <-> cartridge provenance verification failed before safetensors export")?;
        let (prov, site_cart) = match inspected {
            InspectedCartridge::UnpatchedBase { .. } => {
                bail!("cannot export unpatched base sentinel `none` to safetensors")
            }
            InspectedCartridge::Site {
                provenance,
                manifest,
            } => (provenance, *manifest),
            InspectedCartridge::Layer {
                provenance,
                manifest,
            } => (provenance, WireSiteCartridgeManifestJson::from(&*manifest)),
        };
        return export_inkling_3d_cartridge(
            checkpoint_dir,
            &site_cart,
            out_dir,
            include_banks,
            copy_unmodified_shards,
            options,
            &hf,
            &prov,
        );
    }

    let (prov, cart) = if let Some(pair) = pre_inspected_native {
        pair
    } else {
        let inspected = inspect_cartridge(
            &checkpoint_dir.to_string_lossy(),
            cartridge_json,
            &options.launch_options,
        )
        .context(
            "checkpoint <-> cartridge provenance verification failed before safetensors export",
        )?;
        match inspected {
            InspectedCartridge::UnpatchedBase { .. } => {
                bail!("cannot export unpatched base sentinel `none` to safetensors")
            }
            InspectedCartridge::Site { .. } => {
                bail!(
                    "recurrent loop-visit WireSiteCartridgeManifestJson in {} cannot export onto a 2D feed-forward checkpoint",
                    cartridge_json.display()
                )
            }
            InspectedCartridge::Layer {
                provenance,
                manifest,
            } => (provenance, *manifest),
        }
    };

    validate_checkpoint_identity(&cart, &hf)?;
    if cart.base_intermediate_size != 0 && cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }

    if options.static_only && !include_banks.is_empty() {
        bail!(
            "cannot specify --include-bank {:?} when static_only=true",
            include_banks
        );
    }

    let mut validated_banks = Vec::with_capacity(include_banks.len());
    for raw_bank in include_banks {
        let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
            .map(portia_core::WireBankKey)
            .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
        let bank_map = cart.banks.get(&bank).ok_or_else(|| {
            anyhow::anyhow!("requested --include-bank {raw_bank:?} not found in cartridge")
        })?;
        if bank_map.values().all(Vec::is_empty) {
            bail!("requested --include-bank {raw_bank:?} contains zero slot entries (R2-16)");
        }
        validated_banks.push((bank, bank_map));
    }

    let placement = options.placement.clone().unwrap_or(
        if manifest_declares_zero_widen_identity {
            QwenExportPlacement::ZeroWidenIdentity {
                widened_slots: cart.widened_slots,
            }
        } else if !options.native_slot_edits.is_empty() || !manifest_native_slot_edits.is_empty() {
            QwenExportPlacement::NativeSlotReplace
        } else {
            QwenExportPlacement::ActiveWiden {
                widened_slots: cart.widened_slots,
            }
        },
    );
    if !options.native_slot_edits.is_empty()
        && !matches!(placement, QwenExportPlacement::NativeSlotReplace)
    {
        bail!(
            "native_slot_edits requires QwenExportPlacement::NativeSlotReplace, got {}",
            placement.as_str()
        );
    }

    let strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };

    let mut emitted_banks: Vec<String> = Vec::new();
    let mut by_layer: BTreeMap<usize, Vec<&WireSlotEntryJson>> = BTreeMap::new();
    if matches!(placement, QwenExportPlacement::ActiveWiden { .. }) {
        if !cart.banks.is_empty() && include_banks.is_empty() && !options.static_only {
            let available: Vec<String> = cart
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            bail!(
                "cartridge declares dynamic banks {available:?}; pass explicit --include-bank or set static_only=true"
            );
        }
        for (lk, entries) in &cart.permanent_static {
            if !entries.is_empty() {
                by_layer.entry(lk.get()).or_default().extend(entries.iter());
            }
        }
        if !by_layer.is_empty() {
            emitted_banks.push("permanent_static".to_string());
        }
        if !options.static_only {
            for (bank, bank_map) in validated_banks {
                for (lk, entries) in bank_map {
                    if !entries.is_empty() {
                        by_layer.entry(lk.get()).or_default().extend(entries.iter());
                    }
                }
                let canonical = bank.0.wire_key().to_string();
                if !emitted_banks.contains(&canonical) {
                    emitted_banks.push(canonical);
                }
            }
        }
    } else {
        if !include_banks.is_empty() {
            bail!(
                "--include-bank {:?} cannot be emitted under placement `{}`",
                include_banks,
                placement.as_str()
            );
        }
        if !cart.banks.is_empty() && !options.static_only {
            let available: Vec<String> = cart
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            bail!(
                "cartridge declares dynamic banks {available:?} which cannot be emitted under placement `{}`; set static_only=true or use ActiveWiden",
                placement.as_str()
            );
        }
        if cart.permanent_static.values().any(|v| !v.is_empty()) {
            bail!(
                "cartridge declares permanent_static widened slot entries which cannot be emitted under placement `{}`",
                placement.as_str()
            );
        }
    }

    let is_tied_ckpt = !checkpoint_declares_untied_embeddings(checkpoint_dir);
    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(checkpoint_dir)
            .context("pre-export tied vocabulary/head equality check failed")?;
    }

    let resolved_native_slot_edits: Vec<LayerNativeMlpReplaceSpec> =
        if !options.native_slot_edits.is_empty() {
            options.native_slot_edits.clone()
        } else if matches!(placement, QwenExportPlacement::NativeSlotReplace) {
            verify_manifest_native_base_triplet_witnesses(
                checkpoint_dir,
                &hf,
                &manifest_wire_native_edits,
            )
            .context("verifying B11 pre-edit native slot triplet witnesses before export")?;
            manifest_native_slot_edits.clone()
        } else {
            Vec::new()
        };

    let has_aux_edits =
        !resolved_projected_dense_edits.is_empty() || !cart.vocab_patches.is_empty();
    let (mut plan, exported_widened_slots) = match &placement {
        QwenExportPlacement::ZeroWidenIdentity { widened_slots } => {
            if !cart.vocab_patches.is_empty() {
                bail!(
                    "ZeroWidenIdentity forbids vocab_patches ({} present); zero-widen identity control must have strictly 0 delta",
                    cart.vocab_patches.len()
                );
            }
            if !resolved_projected_dense_edits.is_empty() {
                bail!(
                    "ZeroWidenIdentity forbids projected_dense_edits ({} present); zero-widen identity control must have strictly 0 delta",
                    resolved_projected_dense_edits.len()
                );
            }
            if !manifest_native_slot_edits.is_empty() {
                bail!(
                    "ZeroWidenIdentity forbids native_slot_replacements; zero-widen identity control must have strictly 0 delta"
                );
            }
            let Some(added_nz) = NonZeroUsize::new(*widened_slots) else {
                bail!("ZeroWidenIdentity widened_slots must be > 0");
            };
            let p = MlpWidenPlan::zero_widen_identity(
                hf.layer_prefix.clone(),
                hf.num_layers,
                hf.hidden_size,
                hf.intermediate_size,
                added_nz,
                strategy,
            )
            .into_patch_plan()
            .context("safetensors-surgeon MlpWidenPlan::zero_widen_identity failed")?;
            (p, *widened_slots)
        }
        QwenExportPlacement::NativeSlotReplace => {
            if resolved_native_slot_edits.is_empty() && !has_aux_edits {
                bail!(
                    "NativeSlotReplace requires non-empty native_slot_edits (`native_slot_replacements`), projected_dense_edits, or vocab_patches"
                );
            }
            let p = if resolved_native_slot_edits.is_empty() {
                let mut empty_p = CheckpointPatchPlan::default();
                empty_p.output_strategy = strategy;
                empty_p
            } else {
                NativeMlpSlotReplacePlan {
                    layer_prefix: hf.layer_prefix.clone(),
                    num_layers: hf.num_layers,
                    hidden_size: hf.hidden_size,
                    base_intermediate_size: hf.intermediate_size,
                    target_layers: resolved_native_slot_edits,
                    output_strategy: strategy,
                }
                .into_patch_plan()
                .context("safetensors-surgeon NativeMlpSlotReplacePlan failed")?
            };
            (p, 0usize)
        }
        QwenExportPlacement::ActiveWiden { widened_slots } => {
            let added_slots = *widened_slots;
            if added_slots == 0 {
                if !by_layer.is_empty() || !has_aux_edits {
                    bail!("cartridge widened_slots must be > 0 for ActiveWiden safetensors export");
                }
                let mut empty_p = CheckpointPatchPlan::default();
                empty_p.output_strategy = strategy;
                (empty_p, 0usize)
            } else {
                if by_layer.is_empty() && !has_aux_edits {
                    bail!("no slot entries found in permanent_static or requested --include-bank set");
                }
                let mut target_layers = Vec::with_capacity(by_layer.len());
                for (layer_index, entries) in by_layer {
                    let len = added_slots * hf.hidden_size;
                    let mut bufs = LayerAppendBuffers {
                        occupied: vec![false; added_slots],
                        gate_rows: vec![0.0_f32; len],
                        up_rows: vec![0.0_f32; len],
                        down_cols: vec![0.0_f32; len],
                    };
                    for e in entries {
                        stamp_entry_into_layer_buffers(e, &hf, added_slots, &mut bufs)?;
                    }
                    target_layers.push(LayerMlpAppendSpec {
                        layer_index,
                        gate_rows: bufs.gate_rows,
                        up_rows: bufs.up_rows,
                        down_cols: bufs.down_cols,
                    });
                }
                let p = MlpWidenPlan {
                    layer_prefix: hf.layer_prefix.clone(),
                    num_layers: hf.num_layers,
                    hidden_size: hf.hidden_size,
                    base_intermediate_size: hf.intermediate_size,
                    added_slots,
                    target_layers,
                    layer_scope: safetensors_surgeon::MlpWideningScope::UniformAllLayers,
                    output_strategy: strategy,
                }
                .into_patch_plan()
                .context("safetensors-surgeon MlpWidenPlan validation failed")?;
                (p, added_slots)
            }
        }
    };

    for proj in &resolved_projected_dense_edits {
        if proj.protected_input_subspace.hidden_dim() != proj.cols {
            bail!(
                "ProjectedDenseEditSpec on {:?}: protected_input_subspace dim ({}) != cols ({})",
                proj.tensor_name,
                proj.protected_input_subspace.hidden_dim(),
                proj.cols
            );
        }
        let (q_rank, basis_rows) = proj.basis_rows_flat();
        plan.expected_shapes
            .insert(proj.tensor_name.clone(), (proj.rows, proj.cols));
        plan.insert_edit(
            proj.tensor_name.clone(),
            TensorEdit::AddProjectedDense2D {
                rows: proj.rows,
                cols: proj.cols,
                source: proj.source.clone(),
                protected_input_basis_rows: basis_rows,
                q_rank,
            },
        )
        .with_context(|| format!("scheduling projected dense edit on {:?}", proj.tensor_name))?;
    }

    let dense_targets_vocab = resolved_projected_dense_edits
        .iter()
        .any(|p| is_vocab_or_head_tensor_name(&p.tensor_name));
    let is_qwen3_export = hf
        .model_type
        .as_deref()
        .is_some_and(crate::numerics::checkpoint::qwen_config::is_qwen3_dense_model_type);

    let mut qwen3_vocab_layout_and_fim_before = None;
    if !cart.vocab_patches.is_empty()
        || dense_targets_vocab
        || (is_qwen3_export && !resolved_projected_dense_edits.is_empty())
    {
        let qwen_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint_dir)
            .context("parsing Qwen config.json for vocab/FIM verification")?;
        let layout = resolve_checkpoint_layout(checkpoint_dir, &qwen_cfg)
            .context("resolving checkpoint head binding for vocab/FIM verification")?;

        if dense_targets_vocab && layout.output_head_binding == OutputHeadBinding::TiedToEmbed {
            let headers = load_checkpoint_headers(checkpoint_dir)
                .context("loading checkpoint headers for tied dense vocab edit verification")?;
            let embed_key = layout.embed_tensor_key.as_str();
            let embed_proj = resolved_projected_dense_edits
                .iter()
                .find(|p| p.tensor_name == embed_key);
            for p in &resolved_projected_dense_edits {
                if is_vocab_or_head_tensor_name(&p.tensor_name) && p.tensor_name != embed_key {
                    let Some(ep) = embed_proj else {
                        bail!(
                            "B2: tie_word_embeddings=true checkpoint forbids one-sided projected_dense_edits on {:?} without matching edit on `{embed_key}`",
                            p.tensor_name
                        );
                    };
                    if p.rows != ep.rows
                        || p.cols != ep.cols
                        || p.source != ep.source
                        || p.protected_input_subspace != ep.protected_input_subspace
                    {
                        bail!(
                            "B2: tie_word_embeddings=true checkpoint forbids divergent projected_dense_edits between `{embed_key}` and {:?}",
                            p.tensor_name
                        );
                    }
                }
            }
            if let Some(ep) = embed_proj {
                let (q_rank, basis_rows) = ep.basis_rows_flat();
                for dup_key in EMBED_TENSOR_CANDIDATES
                    .into_iter()
                    .chain(LM_HEAD_TENSOR_CANDIDATES)
                {
                    if dup_key != embed_key
                        && headers.contains_key(dup_key)
                        && !resolved_projected_dense_edits
                            .iter()
                            .any(|p| p.tensor_name == dup_key)
                    {
                        plan.expected_shapes
                            .insert(dup_key.to_string(), (ep.rows, ep.cols));
                        plan.insert_edit(
                            dup_key.to_string(),
                            TensorEdit::AddProjectedDense2D {
                                rows: ep.rows,
                                cols: ep.cols,
                                source: ep.source.clone(),
                                protected_input_basis_rows: basis_rows.clone(),
                                q_rank,
                            },
                        )
                        .with_context(|| {
                            format!(
                                "mirroring tied projected_dense_edits onto duplicate `{dup_key}`"
                            )
                        })?;
                    }
                }
            }
        }

        if qwen_cfg.is_qwen3_dense() {
            for vp in &cart.vocab_patches {
                if QWEN3_FIM_PROTECTED_IDS.contains(&vp.token_id) {
                    bail!(
                        "vocab_patches entry {:?} targets protected Qwen3 FIM token_id={} in 151659..=151664",
                        vp.label,
                        vp.token_id
                    );
                }
            }
            let fim_before = compute_qwen3_fim_rows_sha256(checkpoint_dir, &layout)
                .context("computing pre-export Qwen3 FIM rows SHA-256")?;
            qwen3_vocab_layout_and_fim_before = Some((layout.clone(), fim_before));
        }

        if !cart.vocab_patches.is_empty() {
            let headers = load_checkpoint_headers(checkpoint_dir)
                .context("loading checkpoint headers for vocab_patches export")?;
            let mut seen_patch_tokens = std::collections::BTreeSet::new();
            let mut embed_rows = BTreeMap::new();
            let mut untied_head_rows = BTreeMap::new();
            for vp in &cart.vocab_patches {
                if !seen_patch_tokens.insert(vp.token_id) {
                    bail!(
                        "duplicate vocab_patches token_id={} (entry {:?}) in cartridge manifest",
                        vp.token_id,
                        vp.label
                    );
                }
                let row_idx = vp.token_id as usize;
                match layout.output_head_binding {
                    OutputHeadBinding::TiedToEmbed => {
                        if let Some(ref u_row) = vp.unembed_row {
                            if u_row != &vp.embed_row {
                                bail!(
                                    "vocab_patches entry {:?} (token_id={}) specifies distinct embed_row vs unembed_row on a tie_word_embeddings=true checkpoint",
                                    vp.label,
                                    vp.token_id
                                );
                            }
                        }
                        embed_rows.insert(row_idx, vp.embed_row.clone());
                    }
                    OutputHeadBinding::Untied => {
                        embed_rows.insert(row_idx, vp.embed_row.clone());
                        let head_vec = vp
                            .unembed_row
                            .clone()
                            .unwrap_or_else(|| vp.embed_row.clone());
                        untied_head_rows.insert(row_idx, head_vec);
                    }
                }
            }

            plan.insert_edit(
                layout.embed_tensor_key.clone(),
                TensorEdit::ReplaceRows2D {
                    rows_by_index: embed_rows.clone(),
                },
            )
            .context("scheduling embed_tokens vocab_patches")?;

            match layout.output_head_binding {
                OutputHeadBinding::TiedToEmbed => {
                    for dup_key in EMBED_TENSOR_CANDIDATES
                        .into_iter()
                        .chain(LM_HEAD_TENSOR_CANDIDATES)
                    {
                        if dup_key != layout.embed_tensor_key && headers.contains_key(dup_key) {
                            plan.insert_edit(
                                dup_key.to_string(),
                                TensorEdit::ReplaceRows2D {
                                    rows_by_index: embed_rows.clone(),
                                },
                            )
                            .context("mirroring tied vocab_patches onto duplicate tied tensor")?;
                        }
                    }
                }
                OutputHeadBinding::Untied => {
                    plan.insert_edit(
                        layout.output_head_tensor_key.clone(),
                        TensorEdit::ReplaceRows2D {
                            rows_by_index: untied_head_rows,
                        },
                    )
                    .context("scheduling untied lm_head vocab_patches")?;
                }
            }
            emitted_banks.push("vocab_patches".to_string());
        }
    }

    let physical_targets = collect_physical_targets(&plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed")?;

    if is_tied_ckpt {
        verify_tied_vocab_tensors_equal(staged.stage_dir())
            .context("post-stage tied vocabulary/head equality check failed")?;
    }

    let (fim_before_opt, fim_after_opt) = if let Some((ref layout, ref fim_before)) =
        qwen3_vocab_layout_and_fim_before
    {
        let fim_after = compute_qwen3_fim_rows_sha256(staged.stage_dir(), layout)
            .context("computing post-stage Qwen3 FIM rows SHA-256")?;
        if &fim_after != fim_before {
            bail!(
                "R2-16 Qwen3 protected FIM rows (151659..=151664) mutated during export ({fim_before} -> {fim_after})"
            );
        }
        (Some(fim_before.clone()), Some(fim_after))
    } else {
        (None, None)
    };

    write_exported_model_provenance(
        staged.stage_dir(),
        &prov,
        exported_widened_slots,
        &emitted_banks,
    )?;
    let mut export_receipt = ExportSafetensorsReceipt {
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: placement.as_str().to_string(),
        emitted_banks,
        source_compatibility: prov.compatibility_key.as_deref().cloned(),
        patch_receipt: staged.patch_receipt().clone(),
        physical_targets,
        qwen3_fim_rows_sha256_before: fim_before_opt,
        qwen3_fim_rows_sha256_after: fim_after_opt,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber publication failed")?;
    Ok(export_receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::subspace::OrthonormalSubspace;
    use crate::wire::WireVocabChannelPatchJson;
    use half::bf16;
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
    use safetensors_surgeon::DenseDeltaSource2D;
    use serde_json::json;

    fn write_tiny_qwen3_ckpt(dir: &Path, d: usize, m: usize, vocab: usize) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "_name_or_path": "Qwen/Qwen3-0.6B-Base",
                "model_type": "qwen3",
                "hidden_size": d,
                "intermediate_size": m,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": vocab,
                "tie_word_embeddings": true
            }))
            .unwrap(),
        )
        .unwrap();
        let enc = |v: f32, n: usize| -> Vec<u8> {
            vec![bf16::from_f32(v); n]
                .into_iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect()
        };
        let embed = enc(0.125, vocab * d);
        let gate = enc(0.5, m * d);
        let up = enc(-0.5, m * d);
        let down = enc(0.25, d * m);
        let norm = enc(1.0, d);
        let tensors = vec![
            (
                "model.embed_tokens.weight",
                TensorView::new(Dtype::BF16, vec![vocab, d], &embed).unwrap(),
            ),
            (
                "model.norm.weight",
                TensorView::new(Dtype::BF16, vec![d], &norm).unwrap(),
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                TensorView::new(Dtype::BF16, vec![m, d], &gate).unwrap(),
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                TensorView::new(Dtype::BF16, vec![m, d], &up).unwrap(),
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                TensorView::new(Dtype::BF16, vec![d, m], &down).unwrap(),
            ),
            (
                "model.layers.1.mlp.gate_proj.weight",
                TensorView::new(Dtype::BF16, vec![m, d], &gate).unwrap(),
            ),
            (
                "model.layers.1.mlp.up_proj.weight",
                TensorView::new(Dtype::BF16, vec![m, d], &up).unwrap(),
            ),
            (
                "model.layers.1.mlp.down_proj.weight",
                TensorView::new(Dtype::BF16, vec![d, m], &down).unwrap(),
            ),
        ];
        serialize_to_file(tensors, None, &dir.join("model.safetensors")).unwrap();
    }

    #[test]
    fn manifest_driven_native_slot_replace_without_vocab_patches_and_strict_zero_widen_guards() {
        let tmp = tempfile::tempdir().unwrap();
        let (d, m, vocab) = (4usize, 6usize, 32usize);
        let ckpt_dir = tmp.path().join("ckpt");
        write_tiny_qwen3_ckpt(&ckpt_dir, d, m, vocab);

        // 1. NativeSlotReplace manifest with `widened_slots == 0` and empty `vocab_patches`:
        let native_json = json!({
            "model_id": "Qwen/Qwen3-0.6B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "banks": {},
            "native_slot_replacements": [{
                "layer_index": 1,
                "slot_indices": [2, 4],
                "gate_rows": [-100.0, -100.0, -100.0, -100.0, 3.0, 3.0, 3.0, 3.0],
                "up_rows": [1.5, 1.5, 1.5, 1.5, -2.0, -2.0, -2.0, -2.0],
                "down_cols": [0.75, -0.25, 0.75, -0.25, 0.75, -0.25, 0.75, -0.25]
            }]
        });
        let native_manifest_path = tmp.path().join("native_bundle.json");
        std::fs::write(
            &native_manifest_path,
            serde_json::to_vec_pretty(&native_json).unwrap(),
        )
        .unwrap();

        let out_native = tmp.path().join("out_native");
        let rec = export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &native_manifest_path,
            &out_native,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                ..Default::default()
            },
        )
        .expect("manifest-driven native_slot_replacements must succeed without dummy vocab_patches");
        assert_eq!(rec.placement_kind, "native_slot_replace");
        assert_eq!(rec.patch_receipt.tensor_byte_delta, 0);

        let (_, g1) =
            read_checkpoint_tensor_f64(&out_native, &["model.layers.1.mlp.gate_proj.weight"])
                .unwrap();
        let (_, d1) =
            read_checkpoint_tensor_f64(&out_native, &["model.layers.1.mlp.down_proj.weight"])
                .unwrap();
        assert_eq!(&g1[2 * d..3 * d], &[-100.0; 4]);
        assert_eq!(&g1[4 * d..5 * d], &[3.0; 4]);
        assert_eq!(g1[0], 0.5);
        assert_eq!(d1[2], 0.75);
        assert_eq!(d1[4], -0.25);

        // Wrong model family still fails closed when mismatch override is false:
        let bad_fam_json = json!({
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": m,
            "widened_slots": 0,
            "banks": {},
            "native_slot_replacements": native_json["native_slot_replacements"]
        });
        let bad_fam_path = tmp.path().join("bad_fam_native.json");
        std::fs::write(&bad_fam_path, serde_json::to_vec(&bad_fam_json).unwrap()).unwrap();
        assert!(export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &bad_fam_path,
            &tmp.path().join("out_bad_fam"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                ..Default::default()
            },
        )
        .is_err());

        // 2. ZeroWidenIdentity rejects vocab_patches and projected_dense_edits:
        let vp_cart = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: m,
            widened_slots: 4,
            vocab_patches: vec![WireVocabChannelPatchJson {
                label: "tok_5".into(),
                token_id: 5,
                token_str: "tok5".into(),
                donor_token_id: 1,
                embed_row: vec![0.25; d],
                unembed_row: None,
            }],
            ..Default::default()
        };
        let vp_path = tmp.path().join("zw_with_vp.json");
        std::fs::write(&vp_path, vp_cart.to_json_compact().unwrap()).unwrap();
        assert!(export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &vp_path,
            &tmp.path().join("out_zw_vp"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                ..Default::default()
            },
        )
        .is_err());

        let clean_zw_cart = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: m,
            widened_slots: 4,
            ..Default::default()
        };
        let clean_zw_path = tmp.path().join("zw_clean.json");
        std::fs::write(&clean_zw_path, clean_zw_cart.to_json_compact().unwrap()).unwrap();
        assert!(export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &clean_zw_path,
            &tmp.path().join("out_zw_proj"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                projected_dense_edits: vec![ProjectedDenseEditSpec {
                    tensor_name: "model.layers.0.mlp.down_proj.weight".into(),
                    rows: d,
                    cols: m,
                    source: DenseDeltaSource2D::MaterializedRowMajor(vec![0.1; d * m]),
                    protected_input_subspace: OrthonormalSubspace::empty(m),
                }],
                ..Default::default()
            },
        )
        .is_err());

        let ok_zw = export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &clean_zw_path,
            &tmp.path().join("out_zw_ok"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::ZeroWidenIdentity { widened_slots: 4 }),
                ..Default::default()
            },
        )
        .expect("clean ZeroWidenIdentity manifest must succeed");
        assert_eq!(ok_zw.placement_kind, "zero_widen_identity");
    }

    #[test]
    fn b2_tied_duplicate_lm_head_dense_edits_reject_onesided_and_mirror_canonical_embed() {
        let tmp = tempfile::tempdir().unwrap();
        let (d, m, vocab) = (4usize, 6usize, 151_668usize);
        let ckpt_dir = tmp.path().join("tied_dup_ckpt");
        std::fs::create_dir_all(&ckpt_dir).unwrap();
        std::fs::write(
            ckpt_dir.join("config.json"),
            serde_json::to_vec(&json!({
                "_name_or_path": "Qwen/Qwen3-0.6B-Base",
                "model_type": "qwen3",
                "hidden_size": d,
                "intermediate_size": m,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "vocab_size": vocab,
                "tie_word_embeddings": true
            }))
            .unwrap(),
        )
        .unwrap();
        let enc = |v: f32, n: usize| -> Vec<u8> {
            vec![bf16::from_f32(v); n]
                .into_iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect()
        };
        let embed = enc(0.25, vocab * d);
        let gate = enc(0.5, m * d);
        let up = enc(-0.5, m * d);
        let down = enc(0.125, d * m);
        let norm = enc(1.0, d);
        serialize_to_file(
            vec![
                (
                    "model.embed_tokens.weight",
                    TensorView::new(Dtype::BF16, vec![vocab, d], &embed).unwrap(),
                ),
                (
                    "lm_head.weight",
                    TensorView::new(Dtype::BF16, vec![vocab, d], &embed).unwrap(),
                ),
                (
                    "model.norm.weight",
                    TensorView::new(Dtype::BF16, vec![d], &norm).unwrap(),
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    TensorView::new(Dtype::BF16, vec![m, d], &gate).unwrap(),
                ),
                (
                    "model.layers.0.mlp.up_proj.weight",
                    TensorView::new(Dtype::BF16, vec![m, d], &up).unwrap(),
                ),
                (
                    "model.layers.0.mlp.down_proj.weight",
                    TensorView::new(Dtype::BF16, vec![d, m], &down).unwrap(),
                ),
            ],
            None,
            &ckpt_dir.join("model.safetensors"),
        )
        .unwrap();

        let cart = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
            base_intermediate_size: m,
            widened_slots: 0,
            ..Default::default()
        };
        let cart_path = tmp.path().join("empty_cart.json");
        std::fs::write(&cart_path, cart.to_json_compact().unwrap()).unwrap();

        // 1. One-sided `projected_dense_edits` on `lm_head.weight` MUST fail closed (`B2` witness).
        let mut delta = vec![0.0_f32; vocab * d];
        delta[2 * d] = 0.5;
        let err_onesided = export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &cart_path,
            &tmp.path().join("out_onesided_bad"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                projected_dense_edits: vec![ProjectedDenseEditSpec {
                    tensor_name: "lm_head.weight".into(),
                    rows: vocab,
                    cols: d,
                    source: DenseDeltaSource2D::MaterializedRowMajor(delta.clone()),
                    protected_input_subspace: OrthonormalSubspace::empty(d),
                }],
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err_onesided.to_string().contains("B2"), "{err_onesided:#}");

        // 2. Canonical `model.embed_tokens.weight` dense edit mirrors onto duplicate `lm_head.weight`.
        let out_mirrored = tmp.path().join("out_mirrored_ok");
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &cart_path,
            &out_mirrored,
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                projected_dense_edits: vec![ProjectedDenseEditSpec {
                    tensor_name: "model.embed_tokens.weight".into(),
                    rows: vocab,
                    cols: d,
                    source: DenseDeltaSource2D::MaterializedRowMajor(delta),
                    protected_input_subspace: OrthonormalSubspace::empty(d),
                }],
                ..Default::default()
            },
        )
        .expect("canonical embed_tokens dense edit must mirror onto duplicate lm_head");
        verify_tied_vocab_tensors_equal(&out_mirrored).unwrap();
        let (_, emb_after) =
            read_checkpoint_tensor_f64(&out_mirrored, &["model.embed_tokens.weight"]).unwrap();
        let (_, head_after) =
            read_checkpoint_tensor_f64(&out_mirrored, &["lm_head.weight"]).unwrap();
        assert_eq!(emb_after, head_after);
        assert!((emb_after[2 * d] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn b11_native_base_triplet_witness_verifies_host_and_rejects_mismatched_target() {
        let tmp = tempfile::tempdir().unwrap();
        let (d, m, vocab) = (4usize, 6usize, 16usize);
        let ckpt_dir = tmp.path().join("ckpt");
        write_tiny_qwen3_ckpt(&ckpt_dir, d, m, vocab);

        let matching_sha = compute_native_base_triplet_sha256(
            1,
            &[2],
            d,
            &[vec![0.5; d]],
            &[vec![-0.5; d]],
            &[vec![0.25; d]],
        )
        .unwrap();
        let wrong_sha = compute_native_base_triplet_sha256(
            1,
            &[2],
            d,
            &[vec![0.5; d]],
            &[vec![-0.5; d]],
            &[vec![0.0; d]], // B11 witness: supplied zero base down column vs 0.25 on host!
        )
        .unwrap();
        assert_ne!(matching_sha, wrong_sha);

        let mk_manifest = |sha: &str| {
            json!({
                "model_id": "Qwen/Qwen3-0.6B-Base",
                "base_intermediate_size": m,
                "widened_slots": 0,
                "banks": {},
                "native_slot_replacements": [{
                    "layer_index": 1,
                    "slot_indices": [2],
                    "gate_rows": [0.5, 0.5, 0.5, 0.5],
                    "up_rows": [-0.5, -0.5, -0.5, -0.5],
                    "down_cols": [0.0, 0.0, 0.0, 0.0],
                    "expected_base_triplet_sha256": sha,
                }]
            })
        };

        let ok_manifest = tmp.path().join("b11_ok.json");
        std::fs::write(&ok_manifest, serde_json::to_vec(&mk_manifest(&matching_sha)).unwrap())
            .unwrap();
        export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &ok_manifest,
            &tmp.path().join("out_b11_ok"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                ..Default::default()
            },
        )
        .expect("matching expected_base_triplet_sha256 must succeed");

        let bad_manifest = tmp.path().join("b11_bad.json");
        std::fs::write(&bad_manifest, serde_json::to_vec(&mk_manifest(&wrong_sha)).unwrap())
            .unwrap();
        let err = export_cartridge_to_safetensors_dir_with_receipt(
            &ckpt_dir,
            &bad_manifest,
            &tmp.path().join("out_b11_bad"),
            &[],
            true,
            &ExportSafetensorsOptions {
                placement: Some(QwenExportPlacement::NativeSlotReplace),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("B11"), "{err:#}");
    }
}
