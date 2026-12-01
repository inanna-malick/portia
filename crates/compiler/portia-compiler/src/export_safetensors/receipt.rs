//! Physical placement modes (`ActiveWiden`, `ZeroWidenIdentity`, `NativeSlotReplace`),
//! right-orthogonal projected dense edit specs, and persisted `R2-16` export receipts
//! (`export_safetensors::receipt`).

use crate::numerics::OrthonormalSubspace;
mod placement;
pub mod stage_forward;
pub mod shutter_probe;
pub use placement::{verify_dynamic_placement, PlacementCustody, PlacementExportUse};
pub(super) use placement::checked_placement_custody;
use portia_core::CheckpointCompatibilityKey;
use safetensors_surgeon::{DenseDeltaSource2D, PatchReceipt};
use serde::{Deserialize, Serialize};

/// Canonical schema version stamped into `<out_dir>/portia_export_receipt.json` (`R2-16`).
pub const PORTIA_EXPORT_RECEIPT_SCHEMA_V1: &str = "portia-export-safetensors-receipt-v1";

/// Physical placement regime for 2D Qwen (`Qwen3` / `Qwen3.5`) `.safetensors` exports (`phase2_coupler_lock.md` §1.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QwenExportPlacement {
    /// Default `M -> M + widened_slots` SwiGLU widening populated from compiled cartridge banks.
    ActiveWiden { widened_slots: usize },
    /// Pure `M -> M + widened_slots` zero-padded identity control (`w_gate = 0, w_up = 0, w_down = 0`).
    ZeroWidenIdentity { widened_slots: usize },
    /// Native-width (`tensor_byte_delta == 0`) slot replacement (`ReplaceRows2D` on `gate`/`up`, `ReplaceCols2D` on `down`).
    NativeSlotReplace,
}

impl QwenExportPlacement {
    #[inline]
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::ActiveWiden { .. } => "active_widen",
            Self::ZeroWidenIdentity { .. } => "zero_widen_identity",
            Self::NativeSlotReplace => "native_slot_replace",
        }
    }
}

/// Right-orthogonal subspace-projected 2D dense edit (`Delta = Delta_raw - (Delta_raw Q) Q^T`)
/// scheduled alongside or independently of MLP placement edits.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedDenseEditSpec {
    pub tensor_name: String,
    pub rows: usize,
    pub cols: usize,
    pub source: DenseDeltaSource2D,
    pub protected_input_subspace: OrthonormalSubspace,
}

impl ProjectedDenseEditSpec {
    /// Materialize the `[q_rank, cols]` row-major orthonormal basis expected by `safetensors-surgeon`.
    #[must_use]
    pub fn basis_rows_flat(&self) -> (usize, Vec<f64>) {
        let q_rank = self.protected_input_subspace.rank();
        let mut flat = Vec::with_capacity(q_rank * self.cols);
        for k in 0..q_rank {
            flat.extend_from_slice(self.protected_input_subspace.basis_col(k));
        }
        (q_rank, flat)
    }
}

/// Per-tensor audit entry recorded in [`ExportSafetensorsReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedTensorTargetReceipt {
    pub tensor_name: String,
    pub edit_kind: String,
}

/// Installed DeltaNet location of an obligation. Both head indices are absolute
/// within the widened layer. The address selects a key coordinate in that head.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClipboardSlotPlacement {
    pub id: portia_arch::ir_id::ClipboardSlotId,
    pub layer: portia_core::LayerIndex,
    pub key_head: usize,
    pub value_head: usize,
    pub address: usize,
}

/// Deterministic cryptographic & structural receipt persisted inside `<out_dir>/portia_export_receipt.json`
/// before open-FD verification and atomic no-clobber directory publication (`R2-16`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportSafetensorsReceipt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_custody: Option<PlacementCustody>,
    pub schema_version: String,
    pub placement_kind: String,
    pub emitted_banks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_compatibility: Option<CheckpointCompatibilityKey>,
    pub patch_receipt: PatchReceipt,
    /// Executable checkpoints with a tokenizer can serve as the native substrate for a later bank release.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_substrate: Option<portia_arch::wire::deployment::InstalledSubstrate>,
    pub physical_targets: Vec<EmittedTensorTargetReceipt>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clipboard_slots: Vec<ClipboardSlotPlacement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen3_fim_rows_sha256_before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qwen3_fim_rows_sha256_after: Option<String>,
}
