//! Zero-widening in-place native MoE alcove surgeon (`InklingDormantAlcoveSpec`,
//! `InklingAlcovePatchPlan`) and exact Modula hypersphere ($S^{d-1}(1.0) \times S^{d-1}(\sqrt{d})$)
//! vocabulary row projection for `Inkling-2-Mini` (`Inkling2Loop`).

use crate::inkling::coords::{ExoPatchableTokenId, ExpertIndex, LayerIndex};
use crate::inkling::mxfp8::{quantize_mxfp8_1x32_into, MXFP8_BLOCK_SIZE, MXFP8_NEUTRAL_SCALE_E8M0};
use crate::inkling::plan::{
    check_finite_slice, detect_inkling_key_layout, encode_dense_row_into, lower_vocab_patches,
    validate_mxfp8_scale_header, GateUpPacking, InklingKeyLayout, ResolvedGateUpPacking,
    VocabRowPatchSpec,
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
            payload: InklingAlcovePayload::SingleSlot {
                w_gate,
                w_up,
                w_down,
            },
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
    pub fn into_patch_plan(
        self,
        checkpoint_dir: &Path,
    ) -> Result<CheckpointPatchPlan, SurgeonError> {
        lower_alcove_plan(self, checkpoint_dir)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedKeyPrefix {
    Standard(InklingKeyLayout),
    BareLayers,
}

impl ResolvedKeyPrefix {
    #[inline]
    #[must_use]
    const fn layer_prefix(self) -> &'static str {
        match self {
            Self::Standard(layout) => layout.layer_prefix(),
            Self::BareLayers => "layers",
        }
    }

    #[inline]
    #[must_use]
    const fn vocab_keys(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Standard(layout) => Some(layout.vocab_keys()),
            Self::BareLayers => None,
        }
    }
}

fn detect_key_prefix<'a>(
    explicit: Option<InklingKeyLayout>,
    tensor_names: impl IntoIterator<Item = &'a str>,
) -> Result<ResolvedKeyPrefix, SurgeonError> {
    if let Some(l) = explicit {
        return Ok(ResolvedKeyPrefix::Standard(l));
    }
    let names: Vec<&'a str> = tensor_names.into_iter().collect();
    if let Ok(std_layout) = detect_inkling_key_layout(names.iter().copied()) {
        return Ok(ResolvedKeyPrefix::Standard(std_layout));
    }
    if names.iter().any(|k| k.starts_with("layers.")) {
        return Ok(ResolvedKeyPrefix::BareLayers);
    }
    Err(SurgeonError::ConfigMismatch(
        "could not detect Inkling2Loop tensor key layout from checkpoint".into(),
    ))
}

enum AlcoveExpertLayout {
    /// 3D stacked experts `[E, 2*I, d]` + `[E, d, I]` (`TmlRaw` `w13_weight` or HF `gate_up_proj` / `.blocks`).
    Stacked3D {
        gu_data: String,
        gu_scale: Option<String>,
        dn_data: String,
        dn_scale: Option<String>,
        amax_gu: Option<String>,
        amax_dn: Option<String>,
    },
    /// 2D `HfSplit` fused per-expert `{p}.experts.{e}.gate_up_proj[.blocks]` `[2*I, d]` + `down_proj[.blocks]` `[d, I]`.
    HfSplitFused2D { uses_blocks_suffix: bool },
    /// 2D `HfSplit` separate per-expert `{p}.experts.{e}.{gate_proj,up_proj}[.blocks]` `[I, d]` + `down_proj[.blocks]` `[d, I]`.
    HfSplitSeparate2D { uses_blocks_suffix: bool },
}

struct ResolvedAlcoveLayer {
    router_weight: String,
    router_bias: String,
    base_experts: usize,
    expert_layout: AlcoveExpertLayout,
}

fn resolve_alcove_layer(
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
    layer_idx: usize,
    sample_expert: usize,
) -> Result<ResolvedAlcoveLayer, SurgeonError> {
    let p = format!("{layer_prefix}.{layer_idx}.mlp");
    let router_weight = format!("{p}.gate.weight");
    let rw_info = headers
        .get(&router_weight)
        .ok_or_else(|| SurgeonError::MissingTensor {
            name: router_weight.clone(),
        })?;
    let [base_experts, _] = rw_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: router_weight,
            actual: rw_info.shape.clone(),
        });
    };
    let base_experts = *base_experts;

    let bias_e = format!("{p}.gate.e_score_correction_bias");
    let bias_raw = format!("{p}.gate.bias");
    let router_bias = if headers.contains_key(&bias_e) {
        bias_e
    } else if headers.contains_key(&bias_raw) {
        bias_raw
    } else {
        return Err(SurgeonError::MissingTensor { name: bias_e });
    };

    // 1. Check 3D stacked families (`gate_up_proj[.blocks]` / `w13_weight[.blocks]`).
    let stacked_families: [(String, Vec<String>, String, Vec<String>); 4] = [
        (
            format!("{p}.experts.gate_up_proj.blocks"),
            vec![format!("{p}.experts.gate_up_proj.scales")],
            format!("{p}.experts.down_proj.blocks"),
            vec![format!("{p}.experts.down_proj.scales")],
        ),
        (
            format!("{p}.experts.w13_weight.blocks"),
            vec![format!("{p}.experts.w13_weight.scales")],
            format!("{p}.experts.w2_weight.blocks"),
            vec![format!("{p}.experts.w2_weight.scales")],
        ),
        (
            format!("{p}.experts.gate_up_proj"),
            vec![
                format!("{p}.experts.gate_up_proj_scale"),
                format!("{p}.experts.gate_up_proj_scale_inv"),
            ],
            format!("{p}.experts.down_proj"),
            vec![
                format!("{p}.experts.down_proj_scale"),
                format!("{p}.experts.down_proj_scale_inv"),
            ],
        ),
        (
            format!("{p}.experts.w13_weight"),
            vec![format!("{p}.experts.w13_weight_scale")],
            format!("{p}.experts.w2_weight"),
            vec![format!("{p}.experts.w2_weight_scale")],
        ),
    ];

    if let Some((gu_data, gu_sc_cands, dn_data, dn_sc_cands)) = stacked_families
        .into_iter()
        .find(|(gu, _, dn, _)| headers.contains_key(gu) && headers.contains_key(dn))
    {
        let gu_scale = gu_sc_cands.into_iter().find(|k| headers.contains_key(k));
        let dn_scale = dn_sc_cands.into_iter().find(|k| headers.contains_key(k));
        let per_exp_1d = |cands: &[String]| -> Option<String> {
            cands.iter().find_map(|k| {
                headers
                    .get(k)
                    .filter(|info| info.shape.as_slice() == [base_experts] && base_experts > 1)
                    .map(|_| k.clone())
            })
        };
        let amax_gu = per_exp_1d(&[
            format!("{p}.experts.w13_weight_amax"),
            format!("{p}.experts.gate_up_proj_amax"),
        ]);
        let amax_dn = per_exp_1d(&[
            format!("{p}.experts.w2_weight_amax"),
            format!("{p}.experts.down_proj_amax"),
        ]);
        return Ok(ResolvedAlcoveLayer {
            router_weight,
            router_bias,
            base_experts,
            expert_layout: AlcoveExpertLayout::Stacked3D {
                gu_data,
                gu_scale,
                dn_data,
                dn_scale,
                amax_gu,
                amax_dn,
            },
        });
    }

    // 2. Check 2D per-expert `HfSplit` layouts (`experts.{e}.gate_up_proj[.blocks]` or `experts.{e}.{gate_proj,up_proj}[.blocks]`).
    let ep = format!("{p}.experts.{sample_expert}");
    for uses_blocks in [true, false] {
        let suf = if uses_blocks { ".blocks" } else { "" };
        if headers.contains_key(&format!("{ep}.gate_up_proj{suf}"))
            && headers.contains_key(&format!("{ep}.down_proj{suf}"))
        {
            return Ok(ResolvedAlcoveLayer {
                router_weight,
                router_bias,
                base_experts,
                expert_layout: AlcoveExpertLayout::HfSplitFused2D {
                    uses_blocks_suffix: uses_blocks,
                },
            });
        }
        if headers.contains_key(&format!("{ep}.gate_proj{suf}"))
            && headers.contains_key(&format!("{ep}.up_proj{suf}"))
            && headers.contains_key(&format!("{ep}.down_proj{suf}"))
        {
            return Ok(ResolvedAlcoveLayer {
                router_weight,
                router_bias,
                base_experts,
                expert_layout: AlcoveExpertLayout::HfSplitSeparate2D {
                    uses_blocks_suffix: uses_blocks,
                },
            });
        }
    }

    Err(SurgeonError::MissingTensor {
        name: format!("{p}.experts.gate_up_proj.blocks"),
    })
}

struct ValidatedAlcoveSlices<'a> {
    active_slices: usize,
    w_gate: &'a [f32],
    w_up: &'a [f32],
    w_down: &'a [f32],
}

fn validate_alcove_payload<'a>(
    alcove: &'a InklingDormantAlcoveSpec,
    hidden_size: usize,
    moe_inter: usize,
    tensor_label: &str,
) -> Result<ValidatedAlcoveSlices<'a>, SurgeonError> {
    match &alcove.payload {
        InklingAlcovePayload::SingleSlot {
            w_gate,
            w_up,
            w_down,
        } => {
            for buf in [w_gate, w_up, w_down] {
                if buf.len() != hidden_size {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: tensor_label.to_owned(),
                        expected: hidden_size,
                        actual: buf.len(),
                    });
                }
                check_finite_slice(tensor_label, buf, hidden_size, 0)?;
            }
            Ok(ValidatedAlcoveSlices {
                active_slices: 1,
                w_gate,
                w_up,
                w_down,
            })
        }
        InklingAlcovePayload::MultiSlice {
            active_slices,
            w_gate,
            w_up,
            w_down,
        } => {
            let s = active_slices.get();
            if s > moe_inter {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "layer {} expert {} active_slices ({s}) exceeds moe_intermediate_size ({moe_inter})",
                    alcove.layer_index, alcove.expert_index
                )));
            }
            let expected = s * hidden_size;
            for (cols, buf) in [(hidden_size, w_gate), (hidden_size, w_up), (s, w_down)] {
                if buf.len() != expected {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: tensor_label.to_owned(),
                        expected,
                        actual: buf.len(),
                    });
                }
                check_finite_slice(tensor_label, buf, cols, 0)?;
            }
            Ok(ValidatedAlcoveSlices {
                active_slices: s,
                w_gate,
                w_up,
                w_down,
            })
        }
    }
}

fn encode_2d_matrix_into(
    rows: usize,
    cols: usize,
    row_fn: impl Fn(usize, &mut [f32]),
    tensor_name: &str,
    dtype: Dtype,
    row_coord_base: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32), SurgeonError> {
    let is_mxfp8 = dtype == Dtype::F8_E4M3;
    let elem_bytes = dtype.bitsize() / 8;
    let mut data_bytes = Vec::with_capacity(rows * cols * elem_bytes);
    let mut scale_bytes = if is_mxfp8 {
        if !cols.is_multiple_of(MXFP8_BLOCK_SIZE) {
            return Err(SurgeonError::ConfigMismatch(format!(
                "MXFP8 tensor {tensor_name:?} trailing axis ({cols}) must be divisible by {MXFP8_BLOCK_SIZE}"
            )));
        }
        Vec::with_capacity(rows * (cols / MXFP8_BLOCK_SIZE))
    } else {
        Vec::new()
    };
    let mut scratch = vec![0.0_f32; cols];
    let mut max_abs = 0.0_f32;

    for r in 0..rows {
        scratch.fill(0.0);
        row_fn(r, &mut scratch);
        for &v in &scratch {
            max_abs = max_abs.max(v.abs());
        }
        if is_mxfp8 {
            quantize_mxfp8_1x32_into(&scratch, tensor_name, &mut data_bytes, &mut scale_bytes)?;
        } else {
            encode_dense_row_into(
                tensor_name,
                dtype,
                &scratch,
                row_coord_base + r,
                &mut data_bytes,
            )?;
        }
    }
    Ok((data_bytes, scale_bytes, max_abs))
}

fn verify_layer_router_biases(
    checkpoint_dir: &Path,
    router_bias_key: &str,
    base_experts: usize,
    alcoves: &[InklingDormantAlcoveSpec],
    gate: AlcoveRouterBiasGate,
) -> Result<(), SurgeonError> {
    if gate.top_k == 0 || !gate.eps_bg.is_finite() || gate.eps_bg < 0.0 {
        return Err(SurgeonError::ConfigMismatch(format!(
            "invalid AlcoveRouterBiasGate: top_k={} eps_bg={}",
            gate.top_k, gate.eps_bg
        )));
    }
    let (_, raw_biases) = read_checkpoint_tensor_f64(checkpoint_dir, &[router_bias_key])?;
    if raw_biases.len() != base_experts {
        return Err(SurgeonError::BufferLengthMismatch {
            name: router_bias_key.to_owned(),
            expected: base_experts,
            actual: raw_biases.len(),
        });
    }
    let patched_set: BTreeSet<usize> = alcoves.iter().map(|a| a.expert_index.as_usize()).collect();
    let mut untouched: Vec<f64> = raw_biases
        .iter()
        .enumerate()
        .filter(|(idx, _)| !patched_set.contains(idx))
        .map(|(_, &b)| b)
        .collect();
    untouched.sort_by(|a, b| b.total_cmp(a));

    for a in alcoves {
        let b_cand = f64::from(a.router_bias);
        if !b_cand.is_finite() || b_cand <= -1.0 {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {} expert {} router_bias ({b_cand:.5}) <= -1.0 deadlocks post-sigmoid Inkling2LoopTopKRouter",
                a.layer_index, a.expert_index
            )));
        }
        if untouched.len() >= gate.top_k {
            let b_kth = untouched[gate.top_k - 1];
            let ceiling = b_kth - gate.eps_bg;
            if b_cand >= ceiling {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "layer {} expert {} router_bias ({b_cand:.5}) >= b_({}) - eps_bg ({ceiling:.5}); violates 0% background top-{} theorem",
                    a.layer_index, a.expert_index, gate.top_k, gate.top_k
                )));
            }
        }
    }
    Ok(())
}

fn validate_2d_scale_header(
    name: &str,
    info: &TensorInfo,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), SurgeonError> {
    if info.dtype != Dtype::U8 {
        return Err(SurgeonError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: info.dtype,
        });
    }
    let [r, c] = info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: name.to_owned(),
            actual: info.shape.clone(),
        });
    };
    if (*r, *c) != (expected_rows, expected_cols) {
        return Err(SurgeonError::DimensionMismatch {
            name: name.to_owned(),
            expected: (expected_rows, expected_cols),
            actual: (*r, *c),
        });
    }
    Ok(())
}

fn lower_sparse_2d_rows_into_plan(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    candidate_keys: &[String],
    hidden_size: usize,
    rows_by_index: BTreeMap<usize, Vec<f32>>,
) -> Result<(), SurgeonError> {
    if rows_by_index.is_empty() {
        return Ok(());
    }
    let resolved_key = candidate_keys
        .iter()
        .find(|k| headers.contains_key(k.as_str()))
        .cloned()
        .ok_or_else(|| SurgeonError::MissingTensor {
            name: candidate_keys[0].clone(),
        })?;
    let info = &headers[&resolved_key];
    if !matches!(info.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
        return Err(SurgeonError::UnsupportedDtype {
            name: resolved_key,
            dtype: info.dtype,
        });
    }
    let [num_rows, num_cols] = info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: resolved_key,
            actual: info.shape.clone(),
        });
    };
    if *num_rows == 0 || *num_cols != hidden_size {
        return Err(SurgeonError::DimensionMismatch {
            name: resolved_key,
            expected: ((*num_rows).max(1), hidden_size),
            actual: (*num_rows, *num_cols),
        });
    }
    for (&row_idx, row) in &rows_by_index {
        if row_idx >= *num_rows {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: resolved_key,
                row_index: row_idx,
                num_rows: *num_rows,
            });
        }
        if row.len() != hidden_size {
            return Err(SurgeonError::BufferLengthMismatch {
                name: resolved_key,
                expected: hidden_size,
                actual: row.len(),
            });
        }
        check_finite_slice(&resolved_key, row, hidden_size, row_idx)?;
    }
    patch_plan
        .expected_shapes
        .insert(resolved_key.clone(), (*num_rows, hidden_size));
    patch_plan.insert_edit(resolved_key, TensorEdit::ReplaceRows2D { rows_by_index })
}

pub(super) fn lower_l23_attention_geodesic_patch(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
    hidden_size: usize,
    patch: L23AttentionGeodesicPatchSpec,
) -> Result<(), SurgeonError> {
    let l = patch.layer_index;
    let sink_candidates = [
        format!("{layer_prefix}.{l}.self_attn.sink_proj.weight"),
        format!("{layer_prefix}.{l}.attn.attn_sink_proj.weight"),
        format!("{layer_prefix}.{l}.self_attn.attn_sink_proj.weight"),
    ];
    lower_sparse_2d_rows_into_plan(
        patch_plan,
        headers,
        &sink_candidates,
        hidden_size,
        patch.sink_proj_rows,
    )?;

    let gate_candidates = [
        format!("{layer_prefix}.{l}.self_attn.o_proj.gate_proj.weight"),
        format!("{layer_prefix}.{l}.attn.gate_attn.weight"),
        format!("{layer_prefix}.{l}.self_attn.gate_attn.weight"),
    ];
    lower_sparse_2d_rows_into_plan(
        patch_plan,
        headers,
        &gate_candidates,
        hidden_size,
        patch.o_gate_proj_rows,
    )
}

fn lower_alcove_plan(
    spec: InklingAlcovePatchPlan,
    checkpoint_dir: &Path,
) -> Result<CheckpointPatchPlan, SurgeonError> {
    if spec.hidden_size == 0 {
        return Err(SurgeonError::ConfigMismatch(
            "InklingAlcovePatchPlan hidden_size must be positive".into(),
        ));
    }
    let has_l23_attn = spec
        .l23_attention_patch
        .as_ref()
        .is_some_and(|p| !p.is_empty());
    if spec.alcoves.is_empty() && spec.vocab_patches.is_empty() && !has_l23_attn {
        return Err(SurgeonError::ConfigMismatch(
            "InklingAlcovePatchPlan must specify at least one alcove, vocab_patch, or l23_attention_patch".into(),
        ));
    }

    let headers = load_checkpoint_headers(checkpoint_dir)?;
    let prefix = detect_key_prefix(spec.layout, headers.keys().map(String::as_str))?;

    let mut patch_plan = CheckpointPatchPlan {
        output_strategy: spec.output_strategy,
        config_intermediate_size: None,
        config_num_experts: None,
        ..CheckpointPatchPlan::default()
    };

    // 1. Lower zero-resize vocabulary row patches (enforcing Modula hypersphere norms when enabled).
    if !spec.vocab_patches.is_empty() {
        let Some((embed_key, unembed_key)) = prefix.vocab_keys() else {
            return Err(SurgeonError::ConfigMismatch(
                "bare `layers.*` partial checkpoint has no embed/unembed layout for vocab_patches"
                    .into(),
            ));
        };
        lower_vocab_patches(
            &mut patch_plan,
            &headers,
            embed_key,
            unembed_key,
            spec.hidden_size,
            spec.enforce_modula_vocab_norms,
            spec.vocab_patches,
        )?;
    }

    // 1b. Lower optional zero-widening L23 geodesic attention (`sink_proj` + `o_proj.gate_proj`) patch.
    let layer_prefix = prefix.layer_prefix();
    if let Some(attn_patch) = spec.l23_attention_patch {
        if !attn_patch.is_empty() {
            lower_l23_attention_geodesic_patch(
                &mut patch_plan,
                &headers,
                layer_prefix,
                spec.hidden_size,
                attn_patch,
            )?;
        }
    }

    if spec.alcoves.is_empty() {
        return Ok(patch_plan);
    }

    // 2. Group alcoves by layer, rejecting duplicate `(layer_index, expert_index)` targets.
    let mut seen_coords = BTreeSet::new();
    let mut by_layer: BTreeMap<usize, Vec<InklingDormantAlcoveSpec>> = BTreeMap::new();
    for alcove in spec.alcoves {
        if !seen_coords.insert((alcove.layer_index, alcove.expert_index)) {
            return Err(SurgeonError::DuplicateTensorTarget {
                name: format!(
                    "{layer_prefix}.{}.mlp.experts.{}",
                    alcove.layer_index, alcove.expert_index
                ),
            });
        }
        by_layer
            .entry(alcove.layer_index.get())
            .or_default()
            .push(alcove);
    }

    let hidden_size = spec.hidden_size;
    for (layer_idx, alcoves) in by_layer {
        let resolved = resolve_alcove_layer(
            &headers,
            layer_prefix,
            layer_idx,
            alcoves[0].expert_index.as_usize(),
        )?;
        let base_experts = resolved.base_experts;
        if base_experts == 0 {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {layer_idx} base_experts must be > 0"
            )));
        }
        let rw_info = &headers[&resolved.router_weight];
        if rw_info.shape.as_slice() != [base_experts, hidden_size] {
            let [r, c] = rw_info.shape.as_slice() else {
                return Err(SurgeonError::NotMatrix2D {
                    name: resolved.router_weight,
                    actual: rw_info.shape.clone(),
                });
            };
            return Err(SurgeonError::DimensionMismatch {
                name: resolved.router_weight,
                expected: (base_experts, hidden_size),
                actual: (*r, *c),
            });
        }
        let rb_info = &headers[&resolved.router_bias];
        if rb_info.shape.as_slice() != [base_experts] {
            return Err(SurgeonError::UnexpectedRank {
                name: resolved.router_bias,
                expected_rank: 1,
                actual: rb_info.shape.clone(),
            });
        }

        let mut router_rows_by_idx = BTreeMap::new();
        let mut router_bias_by_idx = BTreeMap::new();
        for a in &alcoves {
            let e_idx = a.expert_index.as_usize();
            if e_idx >= base_experts {
                return Err(SurgeonError::RowIndexOutOfBounds {
                    name: resolved.router_weight.clone(),
                    row_index: e_idx,
                    num_rows: base_experts,
                });
            }
            if a.router_row.len() != hidden_size {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: resolved.router_weight.clone(),
                    expected: hidden_size,
                    actual: a.router_row.len(),
                });
            }
            check_finite_slice(&resolved.router_weight, &a.router_row, hidden_size, e_idx)?;
            check_finite_slice(&resolved.router_bias, &[a.router_bias], 1, e_idx)?;
            router_rows_by_idx.insert(e_idx, a.router_row.clone());
            router_bias_by_idx.insert(e_idx, a.router_bias);
        }

        if let Some(gate) = spec.router_bias_gate {
            verify_layer_router_biases(
                checkpoint_dir,
                &resolved.router_bias,
                base_experts,
                &alcoves,
                gate,
            )?;
        }

        patch_plan.expected_shapes.insert(
            resolved.router_weight.clone(),
            (base_experts, hidden_size),
        );
        patch_plan.insert_edit(
            resolved.router_weight,
            TensorEdit::ReplaceRows2D {
                rows_by_index: router_rows_by_idx,
            },
        )?;
        patch_plan.insert_edit(
            resolved.router_bias,
            TensorEdit::ReplaceVec1D {
                values_by_index: router_bias_by_idx,
            },
        )?;

        match resolved.expert_layout {
            AlcoveExpertLayout::Stacked3D {
                gu_data,
                gu_scale,
                dn_data,
                dn_scale,
                amax_gu,
                amax_dn,
            } => {
                let gu_info = &headers[&gu_data];
                let dn_info = &headers[&dn_data];
                if gu_info.dtype == Dtype::U8 || dn_info.dtype == Dtype::U8 {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} stores packed U8 NVFP4 weights; alcove surgery requires MXFP8 or BF16/F16/F32"
                    )));
                }
                if gu_info.dtype != dn_info.dtype {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: dn_data,
                        dtype: dn_info.dtype,
                    });
                }
                if !matches!(
                    gu_info.dtype,
                    Dtype::F8_E4M3 | Dtype::BF16 | Dtype::F16 | Dtype::F32
                ) {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: gu_data,
                        dtype: gu_info.dtype,
                    });
                }
                let [gu_e, gu_d1, gu_d2] = gu_info.shape.as_slice() else {
                    return Err(SurgeonError::UnexpectedRank {
                        name: gu_data,
                        expected_rank: 3,
                        actual: gu_info.shape.clone(),
                    });
                };
                let [dn_e, dn_d1, dn_d2] = dn_info.shape.as_slice() else {
                    return Err(SurgeonError::UnexpectedRank {
                        name: dn_data,
                        expected_rank: 3,
                        actual: dn_info.shape.clone(),
                    });
                };
                let moe_inter = *dn_d2;
                if *gu_e != base_experts || *dn_e != base_experts || moe_inter == 0 {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} invalid 3D expert dimensions ({gu_e}, {dn_e}, moe_inter={moe_inter})"
                    )));
                }
                if let Some(exp_inter) = spec.expected_moe_intermediate_size {
                    if moe_inter != exp_inter {
                        return Err(SurgeonError::DimensionMismatch {
                            name: dn_data,
                            expected: (hidden_size, exp_inter),
                            actual: (*dn_d1, moe_inter),
                        });
                    }
                }
                if *dn_d1 != hidden_size {
                    return Err(SurgeonError::DimensionMismatch {
                        name: dn_data,
                        expected: (hidden_size, moe_inter),
                        actual: (*dn_d1, moe_inter),
                    });
                }
                if (*gu_d1, *gu_d2) != (2 * moe_inter, hidden_size) {
                    return Err(SurgeonError::DimensionMismatch {
                        name: gu_data,
                        expected: (2 * moe_inter, hidden_size),
                        actual: (*gu_d1, *gu_d2),
                    });
                }
                let is_mxfp8 = gu_info.dtype == Dtype::F8_E4M3;
                if is_mxfp8 {
                    let Some(gu_sc_k) = &gu_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{gu_data}_scale"),
                        });
                    };
                    let Some(dn_sc_k) = &dn_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{dn_data}_scale"),
                        });
                    };
                    validate_mxfp8_scale_header(
                        gu_sc_k,
                        &headers[gu_sc_k],
                        base_experts,
                        2 * moe_inter,
                        hidden_size / MXFP8_BLOCK_SIZE,
                    )?;
                    validate_mxfp8_scale_header(
                        dn_sc_k,
                        &headers[dn_sc_k],
                        base_experts,
                        hidden_size,
                        moe_inter / MXFP8_BLOCK_SIZE,
                    )?;
                }

                let resolved_packing = spec.gate_up_packing.resolve(&gu_data);
                let mut gu_slices = BTreeMap::new();
                let mut dn_slices = BTreeMap::new();
                let mut gu_sc_slices = BTreeMap::new();
                let mut dn_sc_slices = BTreeMap::new();
                let mut amax_gu_map = BTreeMap::new();
                let mut amax_dn_map = BTreeMap::new();

                for a in &alcoves {
                    let ValidatedAlcoveSlices {
                        active_slices: active_s,
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    } = validate_alcove_payload(a, hidden_size, moe_inter, &gu_data)?;
                    let (gu_b, gu_s, gu_max) = encode_2d_matrix_into(
                        2 * moe_inter,
                        hidden_size,
                        |row_in_gu, dst| {
                            let (is_up, slice_idx) = match resolved_packing {
                                ResolvedGateUpPacking::ConcatenatedHalves => {
                                    if row_in_gu < moe_inter {
                                        (false, row_in_gu)
                                    } else {
                                        (true, row_in_gu - moe_inter)
                                    }
                                }
                                ResolvedGateUpPacking::InterleavedPairs => {
                                    (row_in_gu % 2 == 1, row_in_gu / 2)
                                }
                            };
                            if slice_idx < active_s {
                                let src = if is_up { wu } else { wg };
                                let lo = slice_idx * hidden_size;
                                dst.copy_from_slice(&src[lo..lo + hidden_size]);
                            }
                        },
                        &gu_data,
                        gu_info.dtype,
                        a.expert_index.as_usize() * (2 * moe_inter),
                    )?;
                    let (dn_b, dn_s, dn_max) = encode_2d_matrix_into(
                        hidden_size,
                        moe_inter,
                        |r, dst| {
                            let lo = r * active_s;
                            dst[..active_s].copy_from_slice(&wd[lo..lo + active_s]);
                        },
                        &dn_data,
                        dn_info.dtype,
                        a.expert_index.as_usize() * hidden_size,
                    )?;
                    debug_assert!(
                        !is_mxfp8
                            || (gu_s.len() == (2 * moe_inter) * (hidden_size / MXFP8_BLOCK_SIZE)
                                && dn_s.len() == hidden_size * (moe_inter / MXFP8_BLOCK_SIZE))
                    );
                    let _ = MXFP8_NEUTRAL_SCALE_E8M0;
                    let e_idx = a.expert_index.as_usize();
                    gu_slices.insert(e_idx, gu_b);
                    dn_slices.insert(e_idx, dn_b);
                    if is_mxfp8 {
                        gu_sc_slices.insert(e_idx, gu_s);
                        dn_sc_slices.insert(e_idx, dn_s);
                    }
                    amax_gu_map.insert(e_idx, gu_max);
                    amax_dn_map.insert(e_idx, dn_max);
                }

                patch_plan.insert_edit(
                    gu_data,
                    TensorEdit::ReplaceExperts3D {
                        slices_by_index: gu_slices,
                    },
                )?;
                patch_plan.insert_edit(
                    dn_data,
                    TensorEdit::ReplaceExperts3D {
                        slices_by_index: dn_slices,
                    },
                )?;
                if is_mxfp8 {
                    patch_plan.insert_edit(
                        gu_scale.expect("validated MXFP8 gu_scale"),
                        TensorEdit::ReplaceExperts3D {
                            slices_by_index: gu_sc_slices,
                        },
                    )?;
                    patch_plan.insert_edit(
                        dn_scale.expect("validated MXFP8 dn_scale"),
                        TensorEdit::ReplaceExperts3D {
                            slices_by_index: dn_sc_slices,
                        },
                    )?;
                }
                if let Some(ag_key) = amax_gu {
                    patch_plan.insert_edit(
                        ag_key,
                        TensorEdit::ReplaceVec1D {
                            values_by_index: amax_gu_map,
                        },
                    )?;
                }
                if let Some(ad_key) = amax_dn {
                    patch_plan.insert_edit(
                        ad_key,
                        TensorEdit::ReplaceVec1D {
                            values_by_index: amax_dn_map,
                        },
                    )?;
                }
            }
            AlcoveExpertLayout::HfSplitFused2D { uses_blocks_suffix } => {
                let suf = if uses_blocks_suffix { ".blocks" } else { "" };
                for a in &alcoves {
                    let ep = format!("{layer_prefix}.{layer_idx}.mlp.experts.{}", a.expert_index);
                    let gu_key = format!("{ep}.gate_up_proj{suf}");
                    let dn_key = format!("{ep}.down_proj{suf}");
                    let gu_info = headers
                        .get(&gu_key)
                        .ok_or_else(|| SurgeonError::MissingTensor {
                            name: gu_key.clone(),
                        })?;
                    let dn_info = headers
                        .get(&dn_key)
                        .ok_or_else(|| SurgeonError::MissingTensor {
                            name: dn_key.clone(),
                        })?;
                    if gu_info.dtype == Dtype::U8 || dn_info.dtype == Dtype::U8 {
                        return Err(SurgeonError::ConfigMismatch(format!(
                            "layer {layer_idx} expert {} stores packed U8 NVFP4 weights",
                            a.expert_index
                        )));
                    }
                    if gu_info.dtype != dn_info.dtype {
                        return Err(SurgeonError::UnsupportedDtype {
                            name: dn_key,
                            dtype: dn_info.dtype,
                        });
                    }
                    let [gu_r, gu_c] = gu_info.shape.as_slice() else {
                        return Err(SurgeonError::NotMatrix2D {
                            name: gu_key,
                            actual: gu_info.shape.clone(),
                        });
                    };
                    let [dn_r, dn_c] = dn_info.shape.as_slice() else {
                        return Err(SurgeonError::NotMatrix2D {
                            name: dn_key,
                            actual: dn_info.shape.clone(),
                        });
                    };
                    let moe_inter = *dn_c;
                    if let Some(exp_inter) = spec.expected_moe_intermediate_size {
                        if moe_inter != exp_inter {
                            return Err(SurgeonError::DimensionMismatch {
                                name: dn_key,
                                expected: (hidden_size, exp_inter),
                                actual: (*dn_r, moe_inter),
                            });
                        }
                    }
                    if (*dn_r != hidden_size) || (*gu_r, *gu_c) != (2 * moe_inter, hidden_size) {
                        return Err(SurgeonError::DimensionMismatch {
                            name: gu_key,
                            expected: (2 * moe_inter, hidden_size),
                            actual: (*gu_r, *gu_c),
                        });
                    }

                    let resolved_packing = spec.gate_up_packing.resolve(&gu_key);
                    let ValidatedAlcoveSlices {
                        active_slices: active_s,
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    } = validate_alcove_payload(a, hidden_size, moe_inter, &gu_key)?;
                    let (gu_b, gu_s, _) = encode_2d_matrix_into(
                        2 * moe_inter,
                        hidden_size,
                        |row_in_gu, dst| {
                            let (is_up, slice_idx) = match resolved_packing {
                                ResolvedGateUpPacking::ConcatenatedHalves => {
                                    if row_in_gu < moe_inter {
                                        (false, row_in_gu)
                                    } else {
                                        (true, row_in_gu - moe_inter)
                                    }
                                }
                                ResolvedGateUpPacking::InterleavedPairs => {
                                    (row_in_gu % 2 == 1, row_in_gu / 2)
                                }
                            };
                            if slice_idx < active_s {
                                let src = if is_up { wu } else { wg };
                                let lo = slice_idx * hidden_size;
                                dst.copy_from_slice(&src[lo..lo + hidden_size]);
                            }
                        },
                        &gu_key,
                        gu_info.dtype,
                        0,
                    )?;
                    let (dn_b, dn_s, _) = encode_2d_matrix_into(
                        hidden_size,
                        moe_inter,
                        |r, dst| {
                            let lo = r * active_s;
                            dst[..active_s].copy_from_slice(&wd[lo..lo + active_s]);
                        },
                        &dn_key,
                        dn_info.dtype,
                        0,
                    )?;
                    if gu_info.dtype == Dtype::F8_E4M3 {
                        let gu_sc_key = if uses_blocks_suffix {
                            format!("{ep}.gate_up_proj.scales")
                        } else {
                            format!("{ep}.gate_up_proj_scale")
                        };
                        let dn_sc_key = if uses_blocks_suffix {
                            format!("{ep}.down_proj.scales")
                        } else {
                            format!("{ep}.down_proj_scale")
                        };
                        let gu_sc_info = headers.get(&gu_sc_key).ok_or_else(|| {
                            SurgeonError::MissingTensor {
                                name: gu_sc_key.clone(),
                            }
                        })?;
                        let dn_sc_info = headers.get(&dn_sc_key).ok_or_else(|| {
                            SurgeonError::MissingTensor {
                                name: dn_sc_key.clone(),
                            }
                        })?;
                        validate_2d_scale_header(
                            &gu_sc_key,
                            gu_sc_info,
                            2 * moe_inter,
                            hidden_size / MXFP8_BLOCK_SIZE,
                        )?;
                        validate_2d_scale_header(
                            &dn_sc_key,
                            dn_sc_info,
                            hidden_size,
                            moe_inter / MXFP8_BLOCK_SIZE,
                        )?;
                        patch_plan.insert_edit(
                            gu_sc_key,
                            TensorEdit::ReplaceMatrix2D {
                                rows: 2 * moe_inter,
                                cols: hidden_size / MXFP8_BLOCK_SIZE,
                                data_bytes: gu_s,
                            },
                        )?;
                        patch_plan.insert_edit(
                            dn_sc_key,
                            TensorEdit::ReplaceMatrix2D {
                                rows: hidden_size,
                                cols: moe_inter / MXFP8_BLOCK_SIZE,
                                data_bytes: dn_s,
                            },
                        )?;
                    }
                    patch_plan.insert_edit(
                        gu_key,
                        TensorEdit::ReplaceMatrix2D {
                            rows: 2 * moe_inter,
                            cols: hidden_size,
                            data_bytes: gu_b,
                        },
                    )?;
                    patch_plan.insert_edit(
                        dn_key,
                        TensorEdit::ReplaceMatrix2D {
                            rows: hidden_size,
                            cols: moe_inter,
                            data_bytes: dn_b,
                        },
                    )?;
                }
            }
            AlcoveExpertLayout::HfSplitSeparate2D { uses_blocks_suffix } => {
                let suf = if uses_blocks_suffix { ".blocks" } else { "" };
                for a in &alcoves {
                    let ep = format!("{layer_prefix}.{layer_idx}.mlp.experts.{}", a.expert_index);
                    let g_key = format!("{ep}.gate_proj{suf}");
                    let u_key = format!("{ep}.up_proj{suf}");
                    let dn_key = format!("{ep}.down_proj{suf}");
                    let g_info = headers
                        .get(&g_key)
                        .ok_or_else(|| SurgeonError::MissingTensor {
                            name: g_key.clone(),
                        })?;
                    let u_info = headers
                        .get(&u_key)
                        .ok_or_else(|| SurgeonError::MissingTensor {
                            name: u_key.clone(),
                        })?;
                    let dn_info = headers
                        .get(&dn_key)
                        .ok_or_else(|| SurgeonError::MissingTensor {
                            name: dn_key.clone(),
                        })?;
                    if g_info.dtype == Dtype::U8
                        || u_info.dtype == Dtype::U8
                        || dn_info.dtype == Dtype::U8
                    {
                        return Err(SurgeonError::ConfigMismatch(format!(
                            "layer {layer_idx} expert {} stores packed U8 NVFP4 weights",
                            a.expert_index
                        )));
                    }
                    if g_info.dtype != u_info.dtype || g_info.dtype != dn_info.dtype {
                        return Err(SurgeonError::UnsupportedDtype {
                            name: dn_key,
                            dtype: dn_info.dtype,
                        });
                    }
                    let [g_r, g_c] = g_info.shape.as_slice() else {
                        return Err(SurgeonError::NotMatrix2D {
                            name: g_key,
                            actual: g_info.shape.clone(),
                        });
                    };
                    let [u_r, u_c] = u_info.shape.as_slice() else {
                        return Err(SurgeonError::NotMatrix2D {
                            name: u_key,
                            actual: u_info.shape.clone(),
                        });
                    };
                    let [dn_r, dn_c] = dn_info.shape.as_slice() else {
                        return Err(SurgeonError::NotMatrix2D {
                            name: dn_key,
                            actual: dn_info.shape.clone(),
                        });
                    };
                    let moe_inter = *dn_c;
                    if let Some(exp_inter) = spec.expected_moe_intermediate_size {
                        if moe_inter != exp_inter {
                            return Err(SurgeonError::DimensionMismatch {
                                name: dn_key,
                                expected: (hidden_size, exp_inter),
                                actual: (*dn_r, moe_inter),
                            });
                        }
                    }
                    if (*dn_r != hidden_size)
                        || (*g_r, *g_c) != (moe_inter, hidden_size)
                        || (*u_r, *u_c) != (moe_inter, hidden_size)
                    {
                        return Err(SurgeonError::DimensionMismatch {
                            name: g_key,
                            expected: (moe_inter, hidden_size),
                            actual: (*g_r, *g_c),
                        });
                    }

                    let ValidatedAlcoveSlices {
                        active_slices: active_s,
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    } = validate_alcove_payload(a, hidden_size, moe_inter, &g_key)?;
                    let (g_b, g_s, _) = encode_2d_matrix_into(
                        moe_inter,
                        hidden_size,
                        |s_idx, dst| {
                            if s_idx < active_s {
                                let lo = s_idx * hidden_size;
                                dst.copy_from_slice(&wg[lo..lo + hidden_size]);
                            }
                        },
                        &g_key,
                        g_info.dtype,
                        0,
                    )?;
                    let (u_b, u_s, _) = encode_2d_matrix_into(
                        moe_inter,
                        hidden_size,
                        |s_idx, dst| {
                            if s_idx < active_s {
                                let lo = s_idx * hidden_size;
                                dst.copy_from_slice(&wu[lo..lo + hidden_size]);
                            }
                        },
                        &u_key,
                        u_info.dtype,
                        0,
                    )?;
                    let (dn_b, dn_s, _) = encode_2d_matrix_into(
                        hidden_size,
                        moe_inter,
                        |r, dst| {
                            let lo = r * active_s;
                            dst[..active_s].copy_from_slice(&wd[lo..lo + active_s]);
                        },
                        &dn_key,
                        dn_info.dtype,
                        0,
                    )?;

                    if g_info.dtype == Dtype::F8_E4M3 {
                        for (base_name, rows, cols, sc_bytes) in [
                            (
                                if uses_blocks_suffix {
                                    format!("{ep}.gate_proj.scales")
                                } else {
                                    format!("{ep}.gate_proj_scale")
                                },
                                moe_inter,
                                hidden_size / MXFP8_BLOCK_SIZE,
                                g_s,
                            ),
                            (
                                if uses_blocks_suffix {
                                    format!("{ep}.up_proj.scales")
                                } else {
                                    format!("{ep}.up_proj_scale")
                                },
                                moe_inter,
                                hidden_size / MXFP8_BLOCK_SIZE,
                                u_s,
                            ),
                            (
                                if uses_blocks_suffix {
                                    format!("{ep}.down_proj.scales")
                                } else {
                                    format!("{ep}.down_proj_scale")
                                },
                                hidden_size,
                                moe_inter / MXFP8_BLOCK_SIZE,
                                dn_s,
                            ),
                        ] {
                            let sc_info = headers.get(&base_name).ok_or_else(|| {
                                SurgeonError::MissingTensor {
                                    name: base_name.clone(),
                                }
                            })?;
                            validate_2d_scale_header(&base_name, sc_info, rows, cols)?;
                            patch_plan.insert_edit(
                                base_name,
                                TensorEdit::ReplaceMatrix2D {
                                    rows,
                                    cols,
                                    data_bytes: sc_bytes,
                                },
                            )?;
                        }
                    }

                    patch_plan.insert_edit(
                        g_key,
                        TensorEdit::ReplaceMatrix2D {
                            rows: moe_inter,
                            cols: hidden_size,
                            data_bytes: g_b,
                        },
                    )?;
                    patch_plan.insert_edit(
                        u_key,
                        TensorEdit::ReplaceMatrix2D {
                            rows: moe_inter,
                            cols: hidden_size,
                            data_bytes: u_b,
                        },
                    )?;
                    patch_plan.insert_edit(
                        dn_key,
                        TensorEdit::ReplaceMatrix2D {
                            rows: hidden_size,
                            cols: moe_inter,
                            data_bytes: dn_b,
                        },
                    )?;
                }
            }
        }
    }

    Ok(patch_plan)
}
