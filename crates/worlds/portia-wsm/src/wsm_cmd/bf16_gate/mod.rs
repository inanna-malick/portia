//! Physical `bf16` silent-prefix & `Delta x_0 + W_1(x_1 - x_0)` layer-restoration gate (`Brick 2B5` / `2C5` / `2D5`).

mod live_worker_gate;
mod manifest_and_sidecar;
mod physical_forward;
mod physical_gate;
#[cfg(test)]
mod tests;

use anyhow::{ensure, Result};
use portia_arch::model_identity::ResolvedStopProfile;
use portia_core::CartridgeBank;
use serde::{Deserialize, Serialize};

pub use live_worker_gate::{
    run_live_worker_bf16_silence_gate, run_live_worker_bf16_silence_gate_with_exported_checkpoint,
    run_live_worker_bf16_silence_gate_with_options, Bf16BackgroundPrefixes,
};
pub use physical_gate::run_bf16_physical_gate;

pub const MIN_LIVE_BF16_SILENCE_PREFIXES: usize = 16;
const DEFAULT_LIVE_SILENT_PREFIX_LEN: usize = 8;

pub(super) const NUM_SILENT_PREFIXES: usize = 4;
pub(super) const SILENT_PREFIX_LEN: usize = 4;
pub(super) const WU_STREAM_CHUNK_ROWS: usize = 4096;
pub(super) const POS0_TOL_1E5: f64 = 1e-5;
pub(super) const ZERO_WIDEN_MAX_LOGIT_TOL: f64 = 1e-5;
pub(super) const ACTIVE_SILENT_MAX_LOGIT_TOL: f64 = 5e-2;
pub(super) const PROTECTED_PROJ_FROB_TOL: f64 = 5e-2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16PhysicalGateArmReceipt {
    pub arm_name: String,
    pub max_abs_logit_diff_vs_control: f64,
    pub argmax_match_fraction: f64,
    /// Fraction of `pos == 0` positions with exact `0.0` byte and float identity (`Astra B4`).
    pub pos0_exact_zero_fraction: f64,
    /// Fraction of `pos == 0` positions within `<= 1e-5` max abs logit diff (`Astra B4`).
    #[serde(default)]
    pub pos0_tol_1e5_fraction: f64,
    /// Fraction of prefixes with identical canonical `[seq, vocab]` `BF16` logit `SHA-256` digests and `0.0` diff.
    #[serde(default)]
    pub exact_logits_sha256_match_fraction: f64,
    pub max_protected_proj_frob: f64,
    pub restored_input_direct_delta_l2: f64,
    pub upstream_drift_mediated_l2: f64,
    #[serde(default)]
    pub bit_identical_all_positions: bool,
    #[serde(default)]
    pub tolerance_gate_holds: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16PhysicalGateReport {
    pub prefixes_checked: usize,
    pub zero_widen_vs_stock: Bf16PhysicalGateArmReceipt,
    pub active_vs_zero_widen: Bf16PhysicalGateArmReceipt,
    pub sham_vs_zero_widen: Option<Bf16PhysicalGateArmReceipt>,
    #[serde(default)]
    pub bit_identical_all_positions: bool,
    #[serde(default)]
    pub tolerance_gate_holds: bool,
    pub gate_holds: bool,
}

/// Physical silence tolerances for [`run_live_worker_bf16_silence_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceGateThresholds {
    pub max_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_abs_logit_diff: f64,
    pub min_argmax_match_fraction: f64,
}

impl Default for Bf16SilenceGateThresholds {
    fn default() -> Self {
        Self {
            max_direct_slot_down_write_l2: ACTIVE_SILENT_MAX_LOGIT_TOL,
            max_end_to_end_slot_down_write_l2: ACTIVE_SILENT_MAX_LOGIT_TOL,
            max_abs_logit_diff: ACTIVE_SILENT_MAX_LOGIT_TOL,
            min_argmax_match_fraction: 0.99,
        }
    }
}

/// Per-layer real-kernel `bf16` silence and restored-input (`x_0` vs `x_1`) summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceLayerSummary {
    pub layer: usize,
    pub max_stock_down_write_l2: f64,
    pub max_restored_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_upstream_mediated_drift_l2: f64,
    pub max_appended_slot_gate: Option<f64>,
    pub min_exact_zero_fraction: f64,
}

/// Per-bank live-worker `bf16` silence summary across all inspected layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceBankSummary {
    pub bank: CartridgeBank,
    pub max_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_upstream_mediated_drift_l2: f64,
    pub max_abs_logit_diff: f64,
    pub argmax_match_fraction: f64,
    pub exact_logits_sha256_match_fraction: f64,
    pub per_layer: Vec<Bf16SilenceLayerSummary>,
    #[serde(default)]
    pub bit_identical_all_positions: bool,
    #[serde(default)]
    pub tolerance_gate_holds: bool,
    pub bank_holds: bool,
}

/// Independent worker that actually loaded the native checkpoint and mounted the bank manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeOverlayMountReceipt {
    pub worker_pid: u32,
    pub installed_sha256: String,
    pub overlay_sha256: String,
}

/// Live-worker `bf16` silence gate report across `>= 16` background prefixes (`Brick 2C5` / `2D5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16SilenceGateReport {
    pub worker_pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_overlay_mount: Option<NativeOverlayMountReceipt>,
    pub cartridge_sha256: String,
    pub active_bank: CartridgeBank,
    #[serde(default)]
    pub swept_banks: Vec<CartridgeBank>,
    #[serde(default)]
    pub per_bank: Vec<Bf16SilenceBankSummary>,
    pub compute_dtype: String,
    pub qualification_tier: String,
    pub prefixes_checked: usize,
    pub inspect_layers: Vec<usize>,
    pub max_direct_slot_down_write_l2: f64,
    pub max_end_to_end_slot_down_write_l2: f64,
    pub max_upstream_mediated_drift_l2: f64,
    pub max_abs_logit_diff: f64,
    pub argmax_match_fraction: f64,
    pub exact_logits_sha256_match_fraction: f64,
    pub per_layer: Vec<Bf16SilenceLayerSummary>,
    pub thresholds: Bf16SilenceGateThresholds,
    #[serde(default)]
    pub exercised_deployed_export: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_vs_mounted_max_abs_logit_diff: Option<f64>,
    #[serde(default)]
    pub bit_identical_all_positions: bool,
    #[serde(default)]
    pub tolerance_gate_holds: bool,
    #[serde(default)]
    pub production_bf16_qualified: bool,
    pub gate_holds: bool,
}

// Random rows must also exclude special tokens that overlap the backend model vocabulary.
fn plain_background_ids(profile: &ResolvedStopProfile) -> Result<Vec<u32>> {
    let ids: Vec<_> = (0..profile.natural_vocab_ceiling().get())
        .filter(|&id| profile.is_plain(id))
        .collect();
    ensure!(!ids.is_empty(), "tokenizer has no plain background token");
    Ok(ids)
}

/// Four deterministic prefixes shared by physical checkpoint evaluation and harvest.
pub(crate) fn static_silent_background_prefixes(
    profile: &ResolvedStopProfile,
) -> Result<Vec<Vec<u32>>> {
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

/// Include the checkpoint's role opener at alternating initial and mid-context positions.
pub fn default_live_bf16_background_prefixes(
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
