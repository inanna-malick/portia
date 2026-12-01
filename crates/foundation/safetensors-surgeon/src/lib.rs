//! `safetensors-surgeon` — Bounded-memory streaming `.safetensors` shard editor
//! for 2D row/column widening, untied 2D row replacement, 1D vector widening,
//! and 3D MoE expert surgery (`BF16`, `F16`, `F32`, `MXFP8`, `NVFP4`) without PyTorch.
//!
//! Input files and symlink targets must remain immutable throughout an operation:
//! external writes or truncation invalidate the safety of file-backed mappings.
//! Payload processing uses 8 MiB mappings and 1 MiB buffered writes, excluding
//! caller-owned edit vectors and checkpoint metadata from the working-memory bound.

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod checkpoint;
pub mod inkling;
mod mmap;
mod output;
mod plan;
mod projection;
mod read;
mod tensor;

pub use output::{publish_checkpoint_dir_no_clobber, StagedCheckpointPublication};
pub use plan::hybrid::{
    GroupedQueryHeadError, GroupedQueryHeads, Qwen35AttentionPayload, Qwen35DeltaPayload, Qwen35GeometryWitness, Qwen35GqaPayload,
    Qwen35HybridWidenPlan, Qwen35LayerType,
};
pub use projection::{
    compute_post_quant_input_subspace_leak_frob, project_dense_delta_right_orthogonal_f64,
};

pub use inkling::{
    decode_f8_e4m3fn, dequantize_mxfp8_1x32, detect_inkling_key_layout, encode_f8_e4m3fn,
    patch_inkling_tokenizer_dir, project_modula_embed_row, project_modula_unembed_row,
    project_sphere_f64_to_f32, quantize_mxfp8_1x32, verify_modula_vocab_patch_norms,
    AlcoveRouterBiasGate, ExoPatchableTokenId, ExpertIndex, GateUpPacking, InklingAlcovePatchPlan,
    InklingAlcovePayload, InklingDormantAlcoveSpec, InklingExpertPayload, InklingKeyLayout,
    InklingLayerExpertSpec, InklingMoEWidenPlan, L23AttentionGeodesicPatchSpec, LayerIndex,
    SpecialTokenRewriteSpec, VerifiedQuietAlcove, VocabRowPatchSpec, INKLING_IMAGE_TOKEN_ID,
    INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE, L23_LAW7_QUARTET_ALCOVES, MXFP8_BLOCK_SIZE,
    MXFP8_E4M3_MAX, MXFP8_NEUTRAL_SCALE_E8M0, UPSTREAM_QUIET_ALCOVES,
};
pub use read::{
    discover_checkpoint_shards, discover_safetensors_shards, load_checkpoint_headers,
    read_checkpoint_tensor_f64, read_checkpoint_tokenizer, read_checkpoint_tokenizer_value,
    read_safetensors_header, read_safetensors_header_bytes, resolve_checkpoint_tensor_shard,
    validate_effective_tokenizer, validate_shard_filename, DiscoveredCheckpointShards,
};

use safetensors::Dtype;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Errors returned during plan validation or streaming `.safetensors` surgery.
#[derive(Debug, Error)]
pub enum SurgeonError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("safetensors format error in {path}: {message}")]
    SafetensorsFormat { path: PathBuf, message: String },

    #[error("JSON error in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("unsafe shard filename in weight_map: {0:?}")]
    UnsafeShardFilename(String),

    #[error("tensor {name:?} not found in checkpoint")]
    MissingTensor { name: String },

    #[error("duplicate edit targeting tensor {name:?}")]
    DuplicateTensorTarget { name: String },

    #[error("unsupported dtype {dtype:?} for edit on tensor {name:?}")]
    UnsupportedDtype { name: String, dtype: Dtype },

    #[error("expected 2D tensor for {name:?}, found shape {actual:?}")]
    NotMatrix2D { name: String, actual: Vec<usize> },

    #[error("expected {expected_rank}D tensor for {name:?}, found shape {actual:?}")]
    UnexpectedRank {
        name: String,
        expected_rank: usize,
        actual: Vec<usize>,
    },

    #[error("row index {row_index} out of bounds for tensor {name:?} with {num_rows} rows")]
    RowIndexOutOfBounds {
        name: String,
        row_index: usize,
        num_rows: usize,
    },

    #[error("column index {col_index} out of bounds for tensor {name:?} with {num_cols} columns")]
    ColIndexOutOfBounds {
        name: String,
        col_index: usize,
        num_cols: usize,
    },

    #[error("destination directory already exists (no-clobber policy): {path}")]
    DestinationAlreadyExists { path: PathBuf },

    #[error("invalid protected subspace basis on tensor {name:?}: {detail}")]
    InvalidSubspaceBasis { name: String, detail: String },

    #[error("staged open-FD verification failed at {path}: {detail}")]
    OpenFdVerificationFailed { path: PathBuf, detail: String },

    #[error("dimension mismatch on tensor {name:?}: expected {expected:?}, got {actual:?}")]
    DimensionMismatch {
        name: String,
        expected: (usize, usize),
        actual: (usize, usize),
    },

    #[error("invalid edit buffer length for {name:?}: expected {expected} elements, got {actual}")]
    BufferLengthMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("non-finite value (NaN or Inf) in edit input or patched output on tensor {name:?} at ({row}, {col})")]
    NonFiniteResult {
        name: String,
        row: usize,
        col: usize,
    },

    #[error("config.json validation error: {0}")]
    ConfigMismatch(String),

    #[error("tokenizer rewrite validation error: {0}")]
    TokenizerMismatch(String),
}

/// Payload source when appending `K` rows (`[R, C] -> [R + K, C]`) or `K` 1D elements (`[N] -> [N + K]`).
#[derive(Debug, Clone, PartialEq)]
pub enum RowFill {
    /// Append `added_rows` zero-initialized rows/elements (`added_rows >= 1` by type).
    Zeros { added_rows: NonZeroUsize },
    /// Append `added_rows` explicit row-major `f32` values (`data.len() == added_rows * cols` or `added_rows`).
    Values {
        added_rows: NonZeroUsize,
        data: Vec<f32>,
    },
}

impl RowFill {
    #[inline]
    #[must_use]
    pub const fn added_rows(&self) -> NonZeroUsize {
        match self {
            Self::Zeros { added_rows } | Self::Values { added_rows, .. } => *added_rows,
        }
    }
}

/// Payload source when appending `K` columns to every row (`[R, C] -> [R, C + K]`).
#[derive(Debug, Clone, PartialEq)]
pub enum ColFill {
    /// Append `added_cols` zero-initialized columns to each row (`added_cols >= 1` by type).
    Zeros { added_cols: NonZeroUsize },
    /// Append `added_cols` explicit row-major `[rows, added_cols]` `f32` values (`data.len() == rows * added_cols`).
    Values {
        added_cols: NonZeroUsize,
        data: Vec<f32>,
    },
}

/// Payload source when appending `K` expert slices along axis 0 of a 3D tensor (`[E, D1, D2] -> [E + K, D1, D2]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawSliceFill {
    /// Append `added_experts` zero-initialized `[D1, D2]` slices without allocating payload RAM.
    Zeros { added_experts: NonZeroUsize },
    /// Append `added_experts` `[D1, D2]` slices filled with `byte` (e.g. `127` for `MXFP8` `E8M0` neutral scale).
    RepeatedByte {
        added_experts: NonZeroUsize,
        byte: u8,
    },
    /// Append `added_experts` explicit little-endian payload bytes (`data_bytes.len() == added_experts * D1 * D2 * elem_size`).
    Bytes {
        added_experts: NonZeroUsize,
        data_bytes: Vec<u8>,
    },
}

impl RawSliceFill {
    #[inline]
    #[must_use]
    pub const fn added_experts(&self) -> NonZeroUsize {
        match self {
            Self::Zeros { added_experts }
            | Self::RepeatedByte { added_experts, .. }
            | Self::Bytes { added_experts, .. } => *added_experts,
        }
    }
}

/// Source representation for a 2D additive delta before right-orthogonal subspace projection.
#[derive(Debug, Clone, PartialEq)]
pub enum DenseDeltaSource2D {
    /// Materialized row-major `[rows, cols]` `f32` buffer.
    MaterializedRowMajor(Vec<f32>),
    /// Factored low-rank `L * R` delta (`left_rows_by_rank: [rows, rank]`, `right_rank_by_cols: [rank, cols]`),
    /// avoiding `O(rows * cols)` RAM on `14B`/`32B` checkpoints.
    LowRankFactors {
        rank: NonZeroUsize,
        left_rows_by_rank: Vec<f32>,
        right_rank_by_cols: Vec<f32>,
    },
}

/// One run of original axis-zero rows followed by newly inserted rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis0SpliceBand {
    pub copy_rows_before: usize,
    pub insert: RowFill,
}

/// A single tensor transformation applied during streaming shard rewrite.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorEdit {
    /// Shape-preserving additive delta: `W'[r, c] = W[r, c] + delta[r * cols + c]`.
    AddDense2D {
        rows: usize,
        cols: usize,
        delta_row_major: Vec<f32>,
    },
    /// Shape-preserving right-orthogonal subspace-projected additive delta:
    /// `W' = round_dtype(W + Delta)` where `Delta = Delta_raw - (Delta_raw Q) Q^T` for an
    /// orthonormal protected input basis `Q` (`protected_input_basis_rows: [q_rank, cols]`).
    AddProjectedDense2D {
        rows: usize,
        cols: usize,
        source: DenseDeltaSource2D,
        protected_input_basis_rows: Vec<f64>,
        q_rank: usize,
    },
    /// Replace selected source rows before an optional append. Other source rows copy verbatim from mmap.
    ReplaceRows2D {
        rows_by_index: BTreeMap<usize, Vec<f32>>,
        append: Option<RowFill>,
    },
    /// Replace selected source columns before optionally appending columns to each row.
    /// Unmodified column spans copy verbatim from mmap.
    ReplaceCols2D {
        cols_by_index: BTreeMap<usize, Vec<f32>>,
        append: Option<ColFill>,
    },
    /// Shape-preserving 2D full-matrix raw-byte replacement (`BF16`, `F16`, `F32`, `F8_E4M3`, or `U8`).
    ReplaceMatrix2D {
        rows: usize,
        cols: usize,
        data_bytes: Vec<u8>,
    },
    /// Shape-preserving 1D sparse element replacement: copies unmodified spans verbatim from mmap.
    ReplaceVec1D {
        values_by_index: BTreeMap<usize, f32>,
    },
    /// Shape-preserving 3D axis-0 sparse expert replacement (`[E, D1, D2] -> [E, D1, D2]` over `BF16`, `F16`, `F32`, `F8_E4M3`, or `U8`).
    ReplaceExperts3D {
        slices_by_index: BTreeMap<usize, Vec<u8>>,
    },
    /// Widen contiguous axis-zero bands in source order.
    /// After the final insertion, copy `trailing_copy_rows` original rows unchanged.
    /// Trailing dimensions form one contiguous row (matrix or depthwise kernel).
    SpliceAxis0Bands {
        bands: Vec<Axis0SpliceBand>,
        trailing_copy_rows: usize,
    },
    /// Row-widening edit: `[R, C] -> [R + K, C]` (preserves `[0..R, 0..C]` bytes verbatim).
    AppendRows2D { fill: RowFill },
    /// Column-widening edit: `[R, C] -> [R, C + K]` (preserves each row's `[0..C]` bytes verbatim).
    AppendCols2D { fill: ColFill },
    /// 1D vector-widening edit: `[N] -> [N + K]` (preserves `[0..N]` bytes verbatim).
    AppendVec1D { fill: RowFill },
    /// 3D axis-0 expert-widening edit: `[E, D1, D2] -> [E + K, D1, D2]` (`BF16`, `F16`, `F32`, `F8_E4M3`, or `U8`).
    AppendExperts3D { fill: RawSliceFill },
}

impl TensorEdit {
    /// Construct a 3D axis-0 append from explicit raw little-endian payload bytes.
    #[inline]
    #[must_use]
    pub fn append_experts_bytes(added_experts: NonZeroUsize, data_bytes: Vec<u8>) -> Self {
        Self::AppendExperts3D {
            fill: RawSliceFill::Bytes {
                added_experts,
                data_bytes,
            },
        }
    }

    /// Construct a zero-allocation 3D axis-0 zero-padding edit.
    #[inline]
    #[must_use]
    pub const fn append_experts_zeros(added_experts: NonZeroUsize) -> Self {
        Self::AppendExperts3D {
            fill: RawSliceFill::Zeros { added_experts },
        }
    }

    /// Construct a zero-allocation 3D axis-0 constant-byte padding edit (e.g. `127` for `MXFP8` `E8M0`).
    #[inline]
    #[must_use]
    pub const fn append_experts_repeated_byte(added_experts: NonZeroUsize, byte: u8) -> Self {
        Self::AppendExperts3D {
            fill: RawSliceFill::RepeatedByte {
                added_experts,
                byte,
            },
        }
    }
}

/// Strategy for handling multi-shard files that contain zero edited tensors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputStrategy {
    /// Copy unmodified shards byte-for-byte.
    #[default]
    CopyUnmodifiedShards,
    /// Share immutable shards by hardlink, or reference a SHA-256-addressed source across filesystems.
    ShareUnmodifiedShards,
}

/// Optional `config.json` `intermediate_size` update applied alongside 2D MLP edits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigIntermediateSizeUpdate {
    pub expected_old_size: usize,
    pub new_size: usize,
}

/// Optional `config.json` expert-count update (`num_local_experts` / `n_routed_experts`) applied alongside 3D MoE edits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigNumExpertsUpdate {
    pub expected_old_experts: usize,
    pub new_experts: usize,
}

/// Complete declarative patch plan over a single-file or sharded `.safetensors` directory.
///
/// The `edits` map is sealed so callers must route mutations through [`Self::insert_edit`],
/// guaranteeing duplicate tensor targets fail closed instead of silently overwriting earlier edits.
#[derive(Debug, Clone, Default)]
pub struct CheckpointPatchPlan {
    pub(crate) edits: BTreeMap<String, TensorEdit>,
    /// Optional exact input matrix shapes, checked before any output is written.
    pub expected_shapes: BTreeMap<String, (usize, usize)>,
    pub output_strategy: OutputStrategy,
    pub config_intermediate_size: Option<ConfigIntermediateSizeUpdate>,
    pub config_num_experts: Option<ConfigNumExpertsUpdate>,
    pub(crate) qwen35: Option<plan::hybrid::SourceLayout>,
}

impl CheckpointPatchPlan {
    /// Read-only view of all scheduled per-tensor edits.
    #[inline]
    #[must_use]
    pub fn edits(&self) -> &BTreeMap<String, TensorEdit> {
        &self.edits
    }

    /// Insert an edit, failing closed with [`SurgeonError::DuplicateTensorTarget`] if `name` is
    /// already scheduled.
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use safetensors_surgeon::{CheckpointPatchPlan, RowFill, TensorEdit};
    ///
    /// let mut plan = CheckpointPatchPlan::default();
    /// plan.insert_edit("weight", TensorEdit::AppendRows2D {
    ///     fill: RowFill::Zeros { added_rows: NonZeroUsize::new(2).unwrap() },
    /// })?;
    /// assert_eq!(plan.edits().len(), 1);
    /// # Ok::<(), safetensors_surgeon::SurgeonError>(())
    /// ```
    pub fn insert_edit(
        &mut self,
        name: impl Into<String>,
        edit: TensorEdit,
    ) -> Result<(), SurgeonError> {
        match self.edits.entry(name.into()) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(edit);
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                Err(SurgeonError::DuplicateTensorTarget {
                    name: entry.key().clone(),
                })
            }
        }
    }
}

/// Explicit per-layer MLP slot bundle (`gate_proj`, `up_proj`, `down_proj`) for [`MlpWidenPlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayerMlpAppendSpec {
    pub layer_index: usize,
    /// Shape `[added_slots, hidden_size]` row-major.
    pub gate_rows: Vec<f32>,
    /// Shape `[added_slots, hidden_size]` row-major.
    pub up_rows: Vec<f32>,
    /// Shape `[hidden_size, added_slots]` row-major.
    pub down_cols: Vec<f32>,
}

/// Layer-widening regime for [`MlpWidenPlan`] (`|Type| == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlpWideningScope {
    /// Widen every layer `0..num_layers` uniformly (zero-padding non-target layers) and update
    /// `config.json` `intermediate_size`.
    UniformAllLayers,
    /// Widen only `target_layers` and leave non-target layers and global `config.json` untouched.
    TargetLayersOnly,
}

impl MlpWideningScope {
    #[inline]
    #[must_use]
    pub const fn is_uniform_all_layers(self) -> bool {
        matches!(self, Self::UniformAllLayers)
    }
}

/// High-level builder for `M -> M + K` HuggingFace SwiGLU MLP widening.
#[derive(Debug, Clone)]
pub struct MlpWidenPlan {
    /// Layer prefix up to `{layer_idx}` (e.g. `"model.layers"` or `"model.language_model.layers"`).
    pub layer_prefix: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub base_intermediate_size: usize,
    pub added_slots: usize,
    pub target_layers: Vec<LayerMlpAppendSpec>,
    pub layer_scope: MlpWideningScope,
    pub output_strategy: OutputStrategy,
}

impl MlpWidenPlan {
    /// Construct a uniform `M -> M + K` zero-padded identity widening plan (`zero-widen` control).
    #[must_use]
    pub fn zero_widen_identity(
        layer_prefix: impl Into<String>,
        num_layers: usize,
        hidden_size: usize,
        base_intermediate_size: usize,
        added_slots: NonZeroUsize,
        output_strategy: OutputStrategy,
    ) -> Self {
        Self {
            layer_prefix: layer_prefix.into(),
            num_layers,
            hidden_size,
            base_intermediate_size,
            added_slots: added_slots.get(),
            target_layers: Vec::new(),
            layer_scope: MlpWideningScope::UniformAllLayers,
            output_strategy,
        }
    }

    /// Lower this MLP widening specification into a validated [`CheckpointPatchPlan`].
    pub fn into_patch_plan(self) -> Result<CheckpointPatchPlan, SurgeonError> {
        plan::lower(self)
    }
}

/// Explicit per-layer native-width MLP slot replacement (`gate_proj`/`up_proj` rows + `down_proj` columns).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerNativeMlpReplaceSpec {
    pub layer_index: usize,
    /// Strictly in-bounds `< base_intermediate_size` physical neuron indices.
    pub slot_indices: Vec<usize>,
    /// Shape `[slot_indices.len(), hidden_size]` row-major.
    pub gate_rows: Vec<f32>,
    /// Shape `[slot_indices.len(), hidden_size]` row-major.
    pub up_rows: Vec<f32>,
    /// Shape `[hidden_size, slot_indices.len()]` row-major.
    pub down_cols: Vec<f32>,
}

/// High-level builder for zero-widening (`tensor_byte_delta == 0`) native SwiGLU slot replacement.
#[derive(Debug, Clone)]
pub struct NativeMlpSlotReplacePlan {
    pub layer_prefix: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub base_intermediate_size: usize,
    pub target_layers: Vec<LayerNativeMlpReplaceSpec>,
    pub output_strategy: OutputStrategy,
}

impl NativeMlpSlotReplacePlan {
    /// Compose sparse native edits with an existing, same-geometry MLP append plan.
    /// Validate every target before moving either the replacement or append buffers.
    pub fn apply_before_widen(self, plan: &mut CheckpointPatchPlan) -> Result<(), SurgeonError> {
        let native = self.into_patch_plan()?;
        for (name, edit) in &native.edits {
            if native.expected_shapes.get(name) != plan.expected_shapes.get(name)
                || !matches!(
                    (edit, plan.edits.get(name)),
                    (
                        TensorEdit::ReplaceRows2D { .. },
                        Some(TensorEdit::AppendRows2D { .. })
                    ) | (
                        TensorEdit::ReplaceCols2D { .. },
                        Some(TensorEdit::AppendCols2D { .. })
                    )
                )
            {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "native replacement and widening do not address the same source matrix {name}"
                )));
            }
        }
        for (name, edit) in native.edits {
            let combined = match (edit, plan.edits.remove(&name)) {
                (
                    TensorEdit::ReplaceRows2D { rows_by_index, .. },
                    Some(TensorEdit::AppendRows2D { fill }),
                ) => TensorEdit::ReplaceRows2D {
                    rows_by_index,
                    append: Some(fill),
                },
                (
                    TensorEdit::ReplaceCols2D { cols_by_index, .. },
                    Some(TensorEdit::AppendCols2D { fill }),
                ) => TensorEdit::ReplaceCols2D {
                    cols_by_index,
                    append: Some(fill),
                },
                _ => unreachable!("all shapes and edit pairs checked before mutation"),
            };
            plan.edits.insert(name, combined);
        }
        Ok(())
    }

    /// Lower this native-width MLP slot replacement specification into a validated [`CheckpointPatchPlan`].
    pub fn into_patch_plan(self) -> Result<CheckpointPatchPlan, SurgeonError> {
        plan::lower_native_replace(self)
    }
}

/// Physical disposition of an output shard emitted by [`apply_checkpoint_patch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardDisposition {
    Rewritten,
    UnmodifiedCopied,
    UnmodifiedHardlinked,
    UnmodifiedReferenced,
}

impl ShardDisposition {
    #[inline]
    #[must_use]
    pub const fn is_modified(self) -> bool {
        matches!(self, Self::Rewritten)
    }

    #[inline]
    #[must_use]
    pub const fn is_hardlinked(self) -> bool {
        matches!(self, Self::UnmodifiedHardlinked)
    }
}

/// Per-shard provenance emitted by [`apply_checkpoint_patch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardReceipt {
    pub filename: String,
    pub disposition: ShardDisposition,
    /// Entire input shard size, including its header.
    pub input_bytes: u64,
    /// Entire output shard size, including its header.
    pub bytes: u64,
    /// Signed change in the entire shard size (`bytes - input_bytes`).
    pub byte_delta: i64,
    pub sha256: String,
}

/// Checkpoint file layout discovered on disk (`|Type| == 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointTopology {
    /// Single `model.safetensors` file without `model.safetensors.index.json`.
    SingleFile,
    /// Multi-shard or indexed layout governed by `model.safetensors.index.json`.
    ShardedIndex,
}

impl CheckpointTopology {
    #[inline]
    #[must_use]
    pub const fn is_sharded(self) -> bool {
        matches!(self, Self::ShardedIndex)
    }
}

/// Deterministic cryptographic & structural receipt emitted after patching a checkpoint directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchReceipt {
    pub topology: CheckpointTopology,
    /// Sum of input tensor payload lengths, excluding headers.
    pub total_input_tensor_bytes: u64,
    pub total_tensor_bytes: u64,
    /// Signed change in total tensor payload bytes, excluding headers.
    pub tensor_byte_delta: i64,
    pub tensors_modified: usize,
    pub shards: Vec<ShardReceipt>,
}

/// Validate `plan` against `input_dir` and stream the patched checkpoint into `output_dir`.
///
/// Works on both single-file (`model.safetensors`) and multi-shard (`model.safetensors.index.json`)
/// HuggingFace directories with an 8 MiB input window and a 1 MiB output buffer.
/// Caller-owned edit vectors and checkpoint metadata are outside this working-memory bound.
/// The output directory must be absent or empty. Inputs, including symlink targets,
/// must remain immutable throughout the operation.
pub fn apply_checkpoint_patch(
    input_dir: &Path,
    output_dir: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<PatchReceipt, SurgeonError> {
    checkpoint::apply(input_dir, output_dir, plan)
}

/// Stage `plan` against `input_dir` into a sibling staging directory beside `output_dir` under a
/// strict no-clobber destination contract (`R2-16`).
///
/// Fails closed with [`SurgeonError::DestinationAlreadyExists`] before writing any bytes if
/// `output_dir` already exists. Callers may write additional metadata or tokenizer rewrites inside
/// [`StagedCheckpointPublication::stage_dir`], invoke
/// [`StagedCheckpointPublication::verify_open_fds_and_reload_headers`], and commit atomically via
/// [`StagedCheckpointPublication::publish_no_clobber`].
pub fn stage_checkpoint_patch_no_clobber(
    input_dir: &Path,
    output_dir: &Path,
    plan: &CheckpointPatchPlan,
) -> Result<StagedCheckpointPublication, SurgeonError> {
    checkpoint::stage_no_clobber(input_dir, output_dir, plan)
}
