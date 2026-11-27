//! Zero-widening in-place native MoE alcove surgeon (`InklingDormantAlcoveSpec`,
//! `InklingAlcovePatchPlan`) and exact Modula hypersphere ($S^{d-1}(1.0) \times S^{d-1}(\sqrt{d})$)
//! vocabulary row projection for `Inkling-2-Mini` (`Inkling2Loop`).

mod split_experts;

use crate::inkling::coords::{ExoPatchableTokenId, ExpertIndex, LayerIndex};
use crate::inkling::mxfp8::{quantize_mxfp8_1x32_into, MXFP8_BLOCK_SIZE, MXFP8_NEUTRAL_SCALE_E8M0};
use crate::inkling::plan::{
    check_finite_slice, detect_inkling_key_layout, encode_dense_row_into, lower_vocab_patches,
    validate_mxfp8_scale_header, GateUpPacking, InklingKeyLayout, ResolvedGateUpPacking, VocabRowPatchSpec,
};
use crate::read::{load_checkpoint_headers, read_checkpoint_tensor_f64};
use crate::{CheckpointPatchPlan, OutputStrategy, SurgeonError, TensorEdit};
use safetensors::{tensor::TensorInfo, Dtype};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::Path;

/// Project an `f64` vector onto the sphere of radius `target_radius` in `fp64` with a 1-step
/// `f32` norm polish so the resulting `Vec<f32>` satisfies `||v||_2 == target_radius` to `< 1e-6`.
pub fn project_sphere_f64_to_f32(
    row: &[f64],
    target_radius: f64,
    tensor_name: &str,
    row_idx: usize,
) -> Result<Vec<f32>, SurgeonError> {
    if row.is_empty() {
        return Err(SurgeonError::BufferLengthMismatch {
            name: tensor_name.to_owned(),
            expected: 1,
            actual: 0,
        });
    }
    if row.iter().any(|v| !v.is_finite()) {
        return Err(SurgeonError::NonFiniteResult {
            name: tensor_name.to_owned(),
            row: row_idx,
            col: row.iter().position(|v| !v.is_finite()).unwrap_or(0),
        });
    }
    let norm_sq: f64 = row.iter().map(|&v| v * v).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(SurgeonError::ConfigMismatch(format!(
            "cannot project near-zero vector onto S^{}({target_radius:.4}) for {tensor_name:?} row {row_idx}",
            row.len().saturating_sub(1)
        )));
    }
    let scale = target_radius / norm;
    let mut out: Vec<f32> = row.iter().map(|&v| (v * scale) as f32).collect();
    let norm2_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm2 = norm2_sq.sqrt();
    if norm2 > 1e-12 {
        let polish = target_radius / norm2;
        for v in &mut out {
            *v = (f64::from(*v) * polish) as f32;
        }
    }
    check_finite_slice(tensor_name, &out, out.len(), row_idx)?;
    Ok(out)
}

fn project_sphere_f32(
    row: &[f32],
    target_radius: f64,
    tensor_name: &str,
    row_idx: usize,
) -> Result<Vec<f32>, SurgeonError> {
    if row.is_empty() {
        return Err(SurgeonError::BufferLengthMismatch {
            name: tensor_name.to_owned(),
            expected: 1,
            actual: 0,
        });
    }
    check_finite_slice(tensor_name, row, row.len(), row_idx)?;
    let row_f64: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
    project_sphere_f64_to_f32(&row_f64, target_radius, tensor_name, row_idx)
}

/// Project an `unembed_row` onto the exact unit hypersphere $S^{d-1}(1.0)$ ($\|\mathbf{w}_U[v]\|_2 = 1.0000$).
pub fn project_modula_unembed_row(
    row: &[f32],
    tensor_name: &str,
    row_idx: usize,
) -> Result<Vec<f32>, SurgeonError> {
    project_sphere_f32(row, 1.0, tensor_name, row_idx)
}

/// Project a raw `embed_row` (before `embed_norm`) onto the Modula hypersphere $S^{d-1}(\sqrt{d})$
/// ($\|\mathbf{w}_E[v]\|_2 = \sqrt{d}$, i.e., `48.0000` at $d = 2304$).
pub fn project_modula_embed_row(
    row: &[f32],
    tensor_name: &str,
    row_idx: usize,
) -> Result<Vec<f32>, SurgeonError> {
    let target = (row.len() as f64).sqrt();
    project_sphere_f32(row, target, tensor_name, row_idx)
}

/// Verify that `spec` satisfies `Inkling-2-Mini`'s native Modula hypersphere norms:
/// $\|\mathbf{w}_E[v]\|_2 = \sqrt{d}$ and (when `Some`) $\|\mathbf{w}_U[v]\|_2 = 1.0$ within `rel_tol`.
pub fn verify_modula_vocab_patch_norms(
    spec: &VocabRowPatchSpec,
    hidden_size: usize,
    rel_tol: f64,
) -> Result<(), SurgeonError> {
    if hidden_size == 0 || !rel_tol.is_finite() || rel_tol < 0.0 {
        return Err(SurgeonError::ConfigMismatch(
            "hidden_size must be > 0 and rel_tol must be finite and >= 0".into(),
        ));
    }
    if spec.embed_row.len() != hidden_size {
        return Err(SurgeonError::BufferLengthMismatch {
            name: "embed.weight".into(),
            expected: hidden_size,
            actual: spec.embed_row.len(),
        });
    }
    let tid = spec.token_id.as_usize();
    check_finite_slice("embed.weight", &spec.embed_row, hidden_size, tid)?;
    let target_e = (hidden_size as f64).sqrt();
    let e_norm = spec
        .embed_row
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    if ((e_norm - target_e).abs() / target_e) > rel_tol {
        return Err(SurgeonError::ConfigMismatch(format!(
            "VocabRowPatchSpec token_id={} embed_row L2 norm {e_norm:.6} violates S^{}({target_e:.4}) (rel_tol={rel_tol:.2e})",
            spec.token_id,
            hidden_size - 1
        )));
    }
    if let Some(u_row) = &spec.unembed_row {
        if u_row.len() != hidden_size {
            return Err(SurgeonError::BufferLengthMismatch {
                name: "unembed.weight".into(),
                expected: hidden_size,
                actual: u_row.len(),
            });
        }
        check_finite_slice("unembed.weight", u_row, hidden_size, tid)?;
        let u_norm = u_row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if (u_norm - 1.0).abs() > rel_tol {
            return Err(SurgeonError::ConfigMismatch(format!(
                "VocabRowPatchSpec token_id={} unembed_row L2 norm {u_norm:.6} violates S^{}(1.0000) (rel_tol={rel_tol:.2e})",
                spec.token_id,
                hidden_size - 1
            )));
        }
    }
    Ok(())
}

impl VocabRowPatchSpec {
    /// Construct a Modula-projected vocabulary row patch with exact $\|\mathbf{w}_E\|_2 = \sqrt{d}$
    /// and optional $\|\mathbf{w}_U\|_2 = 1.0000$.
    pub fn new_modula_projected(
        token_id: ExoPatchableTokenId,
        embed_row: &[f32],
        unembed_row: Option<&[f32]>,
    ) -> Result<Self, SurgeonError> {
        let tid = token_id.as_usize();
        let e_proj = project_modula_embed_row(embed_row, "embed.weight", tid)?;
        let u_proj = match unembed_row {
            Some(ur) => Some(project_modula_unembed_row(ur, "unembed.weight", tid)?),
            None => None,
        };
        Ok(Self {
            token_id,
            embed_row: e_proj,
            unembed_row: u_proj,
        })
    }
}

/// Verified `0.0%`-duty and ultra-quiet native MoE alcoves on `thinkingmachines/Inkling-2-Mini`
/// (`CLEAN_WINS_LEDGER.md`, `Plates 36–41`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifiedQuietAlcove {
    /// `L18.experts[4]` (`1.3%` max global duty across 10 habitats).
    L18Expert4,
    /// `L18.experts[78]` (`1.4%` max global duty across 10 habitats).
    L18Expert78,
    /// `L20.experts[33]` (`0.0%` duty across all 10 human & coding habitats).
    L20Expert33,
    /// `L21.experts[8]` (`0.0%` duty across all 10 human & coding habitats).
    L21Expert8,
    /// `L22.experts[113]` (`2.2%` max global duty, `0.0%` on SWE; Sisyphus Creek-Tinkerer alcove).
    L22Expert113,
    /// `L23.experts[4]` (Law-7 Biorthogonal Quartet: Premise-Tapper).
    L23QuartetPremiseTapper4,
    /// `L23.experts[39]` (Law-7 Biorthogonal Quartet: Anti-Tilt Window-Opener).
    L23QuartetWindowOpener39,
    /// `L23.experts[56]` (Law-7 Biorthogonal Quartet: Turn-1 Look-First Scout).
    L23QuartetTurn1Scout56,
    /// `L23.experts[122]` (Law-7 Biorthogonal Quartet: Post-Edit Honest Tester).
    L23QuartetHonestTester122,
}

/// Canonical `L23` Law-7 Biorthogonal Quartet (`experts[{4, 39, 56, 122}]`).
pub const L23_LAW7_QUARTET_ALCOVES: [VerifiedQuietAlcove; 4] = [
    VerifiedQuietAlcove::L23QuartetPremiseTapper4,
    VerifiedQuietAlcove::L23QuartetWindowOpener39,
    VerifiedQuietAlcove::L23QuartetTurn1Scout56,
    VerifiedQuietAlcove::L23QuartetHonestTester122,
];

/// Globally quiet upstream alcoves (`L20.e33`, `L21.e8`, `L18.e4`, `L18.e78`, `L22.e113`)
/// preserving `100%` of `L23` Warm-Conversation and Literary voices (`Plate 38A`).
pub const UPSTREAM_QUIET_ALCOVES: [VerifiedQuietAlcove; 5] = [
    VerifiedQuietAlcove::L20Expert33,
    VerifiedQuietAlcove::L21Expert8,
    VerifiedQuietAlcove::L18Expert4,
    VerifiedQuietAlcove::L18Expert78,
    VerifiedQuietAlcove::L22Expert113,
];

impl VerifiedQuietAlcove {
    pub const ALL: [Self; 9] = [
        Self::L18Expert4,
        Self::L18Expert78,
        Self::L20Expert33,
        Self::L21Expert8,
        Self::L22Expert113,
        Self::L23QuartetPremiseTapper4,
        Self::L23QuartetWindowOpener39,
        Self::L23QuartetTurn1Scout56,
        Self::L23QuartetHonestTester122,
    ];

    #[inline]
    #[must_use]
    pub const fn layer_index(self) -> LayerIndex {
        LayerIndex::new(match self {
            Self::L18Expert4 | Self::L18Expert78 => 18,
            Self::L20Expert33 => 20,
            Self::L21Expert8 => 21,
            Self::L22Expert113 => 22,
            Self::L23QuartetPremiseTapper4
            | Self::L23QuartetWindowOpener39
            | Self::L23QuartetTurn1Scout56
            | Self::L23QuartetHonestTester122 => 23,
        })
    }

    #[inline]
    #[must_use]
    pub const fn expert_index(self) -> ExpertIndex {
        ExpertIndex::new_const(match self {
            Self::L18Expert4 | Self::L23QuartetPremiseTapper4 => 4,
            Self::L21Expert8 => 8,
            Self::L20Expert33 => 33,
            Self::L23QuartetWindowOpener39 => 39,
            Self::L23QuartetTurn1Scout56 => 56,
            Self::L18Expert78 => 78,
            Self::L22Expert113 => 113,
            Self::L23QuartetHonestTester122 => 122,
        })
    }

    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::L18Expert4 => "L18.e4",
            Self::L18Expert78 => "L18.e78",
            Self::L20Expert33 => "L20.e33",
            Self::L21Expert8 => "L21.e8",
            Self::L22Expert113 => "L22.e113_creek_tinkerer",
            Self::L23QuartetPremiseTapper4 => "L23.e4_premise_tapper",
            Self::L23QuartetWindowOpener39 => "L23.e39_window_opener",
            Self::L23QuartetTurn1Scout56 => "L23.e56_turn1_scout",
            Self::L23QuartetHonestTester122 => "L23.e122_honest_tester",
        }
    }
}

/// Subunit weight payload written into a single native MoE expert alcove (`[0..active_slices]`,
/// with unused trailing slices `active_slices..moe_inter` zeroed cleanly).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InklingAlcovePayload {
    /// One Zener-diode subunit (`w_gate: [d]`, `w_up: [d]`, `w_down: [d]`) in slice `0`.
    SingleSlot {
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    },
    /// `active_slices` (`1..=moe_inter`) subunits: `w_gate` & `w_up` row-major `[active_slices, d]`,
    /// `w_down` row-major `[d, active_slices]` (`down_proj[r, s]`).
    MultiSlice {
        active_slices: NonZeroUsize,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    },
}

/// Specification for furnishing one native MoE expert alcove `(layer_index, expert_index)` in-place
/// with zero parameter widening (`tensor_byte_delta == 0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingDormantAlcoveSpec {
    pub layer_index: LayerIndex,
    pub expert_index: ExpertIndex,
    pub router_row: Vec<f32>,
    pub router_bias: f32,
    pub payload: InklingAlcovePayload,
}

impl InklingDormantAlcoveSpec {
    /// Construct a 1-subunit alcove specification at `(layer_index, expert_index)`.
    #[must_use]
    pub fn single_slot(
        layer_index: LayerIndex,
        expert_index: ExpertIndex,
        router_row: Vec<f32>,
        router_bias: f32,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    ) -> Self {
        Self {
            layer_index,
            expert_index,
            router_row,
            router_bias,
            payload: InklingAlcovePayload::SingleSlot { w_gate, w_up, w_down },
        }
    }

    /// Construct a multi-subunit alcove specification (`active_slices <= moe_inter`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn multi_slice(
        layer_index: LayerIndex,
        expert_index: ExpertIndex,
        active_slices: NonZeroUsize,
        router_row: Vec<f32>,
        router_bias: f32,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    ) -> Self {
        Self {
            layer_index,
            expert_index,
            router_row,
            router_bias,
            payload: InklingAlcovePayload::MultiSlice {
                active_slices,
                w_gate,
                w_up,
                w_down,
            },
        }
    }

    /// Construct directly from a [`VerifiedQuietAlcove`] coordinate.
    #[must_use]
    pub fn from_verified_alcove(
        alcove: VerifiedQuietAlcove,
        router_row: Vec<f32>,
        router_bias: f32,
        payload: InklingAlcovePayload,
    ) -> Self {
        Self {
            layer_index: alcove.layer_index(),
            expert_index: alcove.expert_index(),
            router_row,
            router_bias,
            payload,
        }
    }
}

/// Post-sigmoid `Inkling2LoopTopKRouter` bias verification gate ($-1.0 < b_e < b_{(\text{top\_k})} - \varepsilon_{\text{bg}}$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AlcoveRouterBiasGate {
    pub top_k: usize,
    pub eps_bg: f64,
}

impl Default for AlcoveRouterBiasGate {
    fn default() -> Self {
        Self {
            top_k: 8,
            eps_bg: 0.005,
        }
    }
}

/// Zero-widening (`tensor_byte_delta == 0`) sparse 2D row replacement on full-attention
/// `sink_proj` (`[num_heads, d]`) and `o_proj.gate_proj` (`[num_heads * head_dim, d]`),
/// leaving `q_proj` and `k_proj` completely untouched (`0.0` `QK` perturbation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L23AttentionGeodesicPatchSpec {
    /// Full-attention layer index (`23` on `Inkling-2-Mini`).
    pub layer_index: usize,
    /// Replacement rows `[d]` keyed by head index `h` in `sink_proj.weight` (`[num_heads, d]`).
    pub sink_proj_rows: BTreeMap<usize, Vec<f32>>,
    /// Replacement rows `[d]` keyed by row index `r = h * head_dim + c` in `o_proj.gate_proj.weight` (`[num_heads * head_dim, d]`).
    pub o_gate_proj_rows: BTreeMap<usize, Vec<f32>>,
}

impl Default for L23AttentionGeodesicPatchSpec {
    fn default() -> Self {
        Self {
            layer_index: 23,
            sink_proj_rows: BTreeMap::new(),
            o_gate_proj_rows: BTreeMap::new(),
        }
    }
}

impl L23AttentionGeodesicPatchSpec {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sink_proj_rows.is_empty() && self.o_gate_proj_rows.is_empty()
    }
}

/// Zero-widening (`0` extra parameters, `config.json` unchanged) in-place native MoE alcove
/// and Modula vocabulary patch planner for `Inkling-2-Mini` (`MXFP8` + `BF16`, `Stacked3D` + `HfSplit`).
#[derive(Debug, Clone)]
pub struct InklingAlcovePatchPlan {
    /// Optional explicit key layout; when `None`, auto-detected from checkpoint headers.
    pub layout: Option<InklingKeyLayout>,
    /// Row-packing convention along axis 1 of fused `w13_weight` / `gate_up_proj`.
    pub gate_up_packing: GateUpPacking,
    /// Model hidden dimension `d` (`2304` on `Inkling-2-Mini`).
    pub hidden_size: usize,
    /// Optional expected `moe_intermediate_size`; verified against expert tensor shapes when `Some`.
    pub expected_moe_intermediate_size: Option<usize>,
    /// Native MoE alcoves `(layer_index, expert_index)` to furnish in-place.
    pub alcoves: Vec<InklingDormantAlcoveSpec>,
    /// Untied `embed` / optional `unembed` row replacements (`token_id < 200_058`, `token_id != 200_054`).
    pub vocab_patches: Vec<VocabRowPatchSpec>,
    /// Optional zero-widening `L23` geodesic attention (`sink_proj` + `o_proj.gate_proj`) row patches.
    pub l23_attention_patch: Option<L23AttentionGeodesicPatchSpec>,
    /// Verify Modula hypersphere norms ($\|\mathbf{w}_E\|_2 = \sqrt{d}$, $\|\mathbf{w}_U\|_2 = 1.0$) on `vocab_patches`.
    pub enforce_modula_vocab_norms: bool,
    /// Verify post-sigmoid router bias window ($-1.0 < b_e < b_{(\text{top\_k})} - \varepsilon_{\text{bg}}$) against untouched native biases.
    pub router_bias_gate: Option<AlcoveRouterBiasGate>,
    pub output_strategy: OutputStrategy,
}

impl InklingAlcovePatchPlan {
    /// Create a zero-widening alcove patch plan for `hidden_size` with Modula norm verification
    /// and post-sigmoid `Top-8` router bias verification enabled by default.
    #[must_use]
    pub fn new(hidden_size: usize) -> Self {
        Self {
            layout: None,
            gate_up_packing: GateUpPacking::AutoFromCheckpoint,
            hidden_size,
            expected_moe_intermediate_size: None,
            alcoves: Vec::new(),
            vocab_patches: Vec::new(),
            l23_attention_patch: None,
            enforce_modula_vocab_norms: true,
            router_bias_gate: Some(AlcoveRouterBiasGate::default()),
            output_strategy: OutputStrategy::default(),
        }
    }

    /// Inspect `checkpoint_dir` headers (plus 1D `router_bias` vectors when `router_bias_gate` is `Some`)
    /// and lower into a zero-widening [`CheckpointPatchPlan`] (`tensor_byte_delta == 0`).
    pub fn into_patch_plan(self, checkpoint_dir: &Path) -> Result<CheckpointPatchPlan, SurgeonError> {
        lower_alcove_plan(self, checkpoint_dir)
    }
}

mod layout;
pub(super) use layout::lower_l23_attention_geodesic_patch;
use layout::{
    detect_key_prefix, encode_2d_matrix_into, resolve_alcove_layer, validate_alcove_payload,
    verify_layer_router_biases, AlcoveExpertLayout, ValidatedAlcoveSlices,
};
mod lower;
use lower::lower_alcove_plan;
