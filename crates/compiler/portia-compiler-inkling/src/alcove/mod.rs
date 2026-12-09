//! Globally quiet native MoE alcove compiler (`RUNG1_MXFP8_QUIET_ALCOVES`: `L20.e33`, `L21.e8`,
//! `L22.e113` on `MXFP8` Coda layers `L20..22`, rejecting `4`-bit `NVFP4` `L0..19` up front, plus
//! explicit `L23.{4, 39, 56, 122}` Law-7 Biorthogonal Quartet) and `CW-2/CW-3` geodesic `L23`
//! copy-head anti-tilt (`L23.self_attn.sink_proj` + `o_proj.gate_proj`) with zero-widening in-place
//! `.safetensors` export (`CLEAN_WINS_LEDGER.md`, `Plates 36–41`).

use super::jacobian::{
    InklingReaderQueryBank, MIN_STATIC_SCONV_CURSOR_GAIN, ShortConvWeights,
    collect_causal_downstream_queries, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, sigmoid_f64, site_feeds_cross_loop_messages, softcapped_swiglu,
};
use super::router_and_diode::{
    DeadlockedRouterBiasError, DiodeTargets, QUIET_ALCOVE_BG_LOGIT_CEILING, RouterSlotDisposition,
    StaticRouterOptions, effective_bg_logit_ceiling_against_tau8, kth_largest,
    select_strict_open_window_bias, simulate_inkling_topk_router, slice_rows,
    solve_shrinkage_fisher_gate, solve_up_vector, split_spherical_subcones,
};
use super::{INKLING_MOE_INTERMEDIATE_SIZE, InklingCompilerError};
use portia_arch::wire::WireVocabChannelPatchJson;
use portia_core::{ExpertIndex, LayerIndex, LoopSiteCoord};
use portia_numerics::{StateMatrix, dot_f64, l2_norm, normalize_unit_vec};
use safetensors_surgeon::VocabRowPatchSpec;
pub use safetensors_surgeon::inkling::{
    AlcoveRouterBiasGate, InklingAlcovePatchPlan, InklingAlcovePayload, InklingDormantAlcoveSpec,
    L23_LAW7_QUARTET_ALCOVES, L23AttentionGeodesicPatchSpec, UPSTREAM_QUIET_ALCOVES,
    VerifiedQuietAlcove, verify_modula_vocab_patch_norms,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

const fn const_core_expert(idx: u8) -> ExpertIndex {
    match ExpertIndex::from_parquet_u8(idx) {
        Some(e) => e,
        None => panic!("expert index 255 reserved for Parquet pad sentinel"),
    }
}

/// Canonical `L23` expert indices for the Law-7 Biorthogonal Quartet (`[4, 39, 56, 122]`).
/// Warning (`Plate 38A`): these `L23` experts fire `40%-91%` in Warm Conversation and Literary prose;
/// default behavioral alcove compilation uses [`DEFAULT_BEHAVIORAL_QUIET_ALCOVES`] (`RUNG1_MXFP8_QUIET_ALCOVES`).
pub const L23_LAW7_QUARTET_EXPERT_INDICES: [ExpertIndex; 4] = [
    const_core_expert(4),
    const_core_expert(39),
    const_core_expert(56),
    const_core_expert(122),
];

/// Rung-1 `MXFP8`-capable globally quiet Coda behavioral alcoves (`L20.e33`, `L21.e8`, `L22.e113` —
/// `0.0%-2.2%` duty across all 10 human & coding habitats, `Plate 38A`), excluding `4`-bit `NVFP4`
/// layers `L0..19` (`L18.{e4, e78}`) up front before export.
pub const RUNG1_MXFP8_QUIET_ALCOVES: [VerifiedQuietAlcove; 3] = [
    VerifiedQuietAlcove::L20Expert33,
    VerifiedQuietAlcove::L21Expert8,
    VerifiedQuietAlcove::L22Expert113,
];

/// Default globally quiet behavioral alcoves (`L20.e33`, `L21.e8`, `L22.e113` on `MXFP8` Coda layers `L20..22`).
pub const DEFAULT_BEHAVIORAL_QUIET_ALCOVES: [VerifiedQuietAlcove; 3] = RUNG1_MXFP8_QUIET_ALCOVES;

/// `L23` Self-Ventriloquism copy heads (`{H1, H3, H9, H12, H13}`) suppressed via small-angle (`1.5°-3.1°`)
/// geodesic $SO(d)$ rotation across `sink_proj` and `o_proj.gate_proj` (`CW-2/CW-3`).
pub const L23_SELF_VENTRILOQUISM_COPY_HEADS: [usize; 5] =
    portia_arch::wire::InklingBrakes::L23_COPY_HEADS;

/// Minimum geodesic anti-tilt rotation angle in degrees (`1.5°`).
pub const MIN_L23_GEODESIC_ANGLE_DEG: f64 = 1.5;

/// Maximum geodesic anti-tilt rotation angle in degrees (`3.1°`).
pub const MAX_L23_GEODESIC_ANGLE_DEG: f64 = 3.1;

/// Default geodesic anti-tilt rotation angle in degrees (`2.25°` inside `[1.5°, 3.1°]`).
pub const DEFAULT_L23_GEODESIC_ANGLE_DEG: f64 = 2.25;

/// `Plate 38A` ecological & `MXFP8` habitat guard preventing accidental overwrites of `NVFP4` (`L0..19`)
/// or high-duty `L23` Warm-Conversation / Literary experts (`L23.{4, 39, 56, 122}` fire `40%-91%` in human prose).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlcoveHabitatPolicy {
    /// Permit only verified `MXFP8` Coda quiet alcoves (`L20.e33`, `L21.e8`, `L22.e113`).
    #[default]
    UpstreamQuietOnly,
    /// Explicitly opt in to `L23.{4, 39, 56, 122}` in-place alcove replacement (`L >= 20`).
    ExplicitAllowHighDutyL23,
}

/// One behavioral room obligation targeting a native MoE expert index `expert_index` (`0..base_experts`).
#[derive(Debug, Clone, PartialEq)]
pub struct AlcoveRoomObligation {
    pub room_id: String,
    pub expert_index: ExpertIndex,
    pub x_pos: StateMatrix,
    pub readout_w_down: Vec<f64>,
    pub pos_group_ids: Option<Vec<usize>>,
    pub diode: DiodeTargets,
    pub dynamic_outlier_k: Option<usize>,
    pub post_conv_calibrated: bool,
    pub mxfp8_sconv_gains: Option<Vec<f64>>,
    pub mxfp8_causal_reader_queries: Vec<Vec<f64>>,
    pub mxfp8_protected_unembed_rows: Option<StateMatrix>,
}

impl AlcoveRoomObligation {
    #[must_use]
    pub fn new(
        room_id: impl Into<String>,
        expert_index: ExpertIndex,
        x_pos: StateMatrix,
        readout_w_down: Vec<f64>,
    ) -> Self {
        Self {
            room_id: room_id.into(),
            expert_index,
            x_pos,
            readout_w_down,
            pos_group_ids: None,
            diode: DiodeTargets::default(),
            dynamic_outlier_k: Some(12),
            post_conv_calibrated: true,
            mxfp8_sconv_gains: None,
            mxfp8_causal_reader_queries: Vec::new(),
            mxfp8_protected_unembed_rows: None,
        }
    }

    #[must_use]
    pub fn from_verified_alcove(
        alcove: VerifiedQuietAlcove,
        x_pos: StateMatrix,
        readout_w_down: Vec<f64>,
    ) -> Self {
        let expert_idx = ExpertIndex::try_new(alcove.expert_index().get())
            .expect("VerifiedQuietAlcove expert_index < 255");
        Self::new(alcove.label(), expert_idx, x_pos, readout_w_down)
    }
}

/// Post-fit Law-7 biorthogonal cross-talk, background leak, and native Top-8 preservation audit
/// across a jointly-patched in-place native MoE layer (`Plate 36A(ii) & 36B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Law7BiorthogonalLayerAudit {
    pub layer_index: LayerIndex,
    pub expert_indices: Vec<ExpertIndex>,
    pub router_biases: Vec<f64>,
    pub b_kth_untouched: f64,
    /// `crosstalk_top8_matrix[eval_room][fired_room]`: diagonal = recall, off-diagonal = cross-talk.
    pub crosstalk_top8_matrix: Vec<Vec<f64>>,
    pub diagonal_top8_rates: Vec<f64>,
    pub max_off_diagonal_crosstalk_rate: f64,
    pub green_neg_top8_rates: Vec<f64>,
    pub bg_top8_rates: Vec<f64>,
    pub native_top8_bg_preservation_rate: f64,
    pub max_off_diagonal_up_mean_abs_dot: f64,
    pub max_off_diagonal_swiglu_act: f64,
    pub law7_passed: bool,
}

/// Compiled zero-widening native MoE alcoves on a single layer + Law-7 biorthogonality audit.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledBiorthogonalLayerAlcoves {
    pub layer_index: LayerIndex,
    pub alcoves: Vec<InklingDormantAlcoveSpec>,
    pub audit: Law7BiorthogonalLayerAudit,
    pub patched_router_weight: StateMatrix,
    pub patched_router_bias: Vec<f64>,
}

mod mxfp8;
pub use mxfp8::{
    DEFAULT_MXFP8_W2_POLISH_SWEEPS, INKLING_MXFP8_CODA_END_LAYER, INKLING_MXFP8_EXPERT_START_LAYER,
    Mxfp8W2PolishReceipt, dequantize_mxfp8_alcove_payload_cols,
    extract_skeleton_protected_unembed_rows, is_mxfp8_expert_layer, is_nvfp4_expert_layer,
    mxfp8_dequant_nullspace_tol, quantize_and_polish_mxfp8_w2, roundtrip_mxfp8_1x32_row_f32,
};
mod router;
use router::compile_in_place_alcove_router_row;
mod biorthogonal;
pub use biorthogonal::{compile_biorthogonal_layer_alcoves, compile_law7_l23_quartet};
mod quiet;
pub use quiet::{QuietAlcoveObligation, compile_upstream_quiet_alcoves};
mod antitilt;
pub use antitilt::{
    L23CopyHeadAntitiltOptions, L23GeodesicAntitiltReceipt, compile_l23_geodesic_copy_head_antitilt,
};
mod patch_plan;
pub use patch_plan::{
    build_inkling_alcove_patch_plan, build_inkling_alcove_patch_plan_with_l23_antitilt,
};
mod w0_gadget;
pub use w0_gadget::*;
