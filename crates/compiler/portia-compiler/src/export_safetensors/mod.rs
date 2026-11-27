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

mod dense_edits;
use dense_edits::{inspect_manifest_edits, ManifestEdits};

mod staging;
use staging::{
    collect_physical_targets, export_inkling_3d_cartridge, write_export_receipt_in_stage,
};
pub use staging::{
    export_cartridge_to_safetensors_dir, export_cartridge_to_safetensors_dir_with_options,
    export_zero_widen_checkpoint, export_zero_widen_checkpoint_with_family,
};

mod qwen;
pub use qwen::export_cartridge_to_safetensors_dir_with_receipt;

#[cfg(test)]
mod tests;
