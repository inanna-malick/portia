//! Zero-scenario static-`W_0` weird-machine gadget linker (`w0_gadget`):
//! 1. [`synthesize_w0_router_voronoi_frame`]: extract an occupied background activation manifold
//!    directly from a layer's pretrained `[128, d]` router weights and post-sigmoid biases
//!    without requiring empirical rollout datasets.
//! 2. [`compile_w0_two_port_and_alcove`]: compile a `2`-port bilinear `SoftcappedSwiGLU` `AND`
//!    gate into a globally quiet or Species-A certified deep-vault `MXFP8` Coda alcove (`L20..=22`),
//!    hard-projecting `w_down` into `ker(unrelated_causal_reader_queries) ∩ ker(protected_unembed_rows)`
//!    (`rtol = 1e-12`), enforcing the depth-antenna non-negativity guard
//!    `dot(target_consumer_antenna, post_conv_delta) >= 0.0`, and certifying the `4`-corner
//!    `(0,0) / (1,0) / (0,1) / (1,1)` truth table after `1x32` `MXFP8` lowering.
//! 3. [`compile_w0_direct_geodesic_head_antitilt`]: compile multi-layer (`{5, 11, 17, 23}`)
//!    small-angle geodesic `SO(d)` rotations across decoupled (`SinkOnly`, `OutputGateOnly`) or
//!    coupled (`CoupledBoth`) `sink_proj` and `o_proj.gate_proj` valves directly from static `W_0`
//!    glare/copy directions and the synthesized Voronoi background frame.
//! 4. [`compile_w0_jop_router_repoint`]: re-target full-precision `BF16/FP32` MoE jump-table rows
//!    (`mlp.gate.weight` and `e_score_correction_bias`) across all `24` layers `L00..L23` while
//!    leaving packed `4`-bit `NVFP4` expert `.text` (`w13/w2`) untouched, enforcing calling-convention
//!    conjunction (`caller_trigger_dir` $\wedge$ `callee_calling_cone_dir` / `v_max(Q(u))`).

use super::*;
use crate::{
    INKLING_NUM_LAYERS, INKLING_ROUTED_SCALING_FACTOR, INKLING_TOP_K_EXPERTS,
    empirical_outlier_coords_for_dim,
};
use portia_numerics::OrthonormalSubspace;
use safetensors_surgeon::inkling::{
    MXFP8_BLOCK_SIZE, MXFP8_E4M3_MAX, decode_f8_e4m3fn, dequantize_mxfp8_1x32, e8m0_to_f32,
    encode_f8_e4m3fn, quantize_mxfp8_1x32,
};

/// Default post-sigmoid router bias cutoff (`<= -0.25`) identifying deep-vault / dead-coded native experts.
pub const DEFAULT_W0_VAULT_BIAS_CUTOFF: f64 = -0.25;

/// Default maximum cosine similarity (`0.30`) permitted between a synthesized background cone
/// and any protected positive gadget trigger direction.
pub const DEFAULT_W0_MAX_POSITIVE_CONE_COS: f64 = 0.30;

/// Minimum permitted cosine similarity (`> -0.75`) between two conjunction pin directions
/// (rejecting degenerate anti-parallel pairs whose bisector collapses).
pub const MIN_W0_TWO_PORT_PIN_COS: f64 = -0.75;

/// Maximum permitted cosine similarity (`< 0.95`) between two distinct `AND` gate pins
/// (rejecting nearly collinear pins that cannot separate `(1, 0)` and `(0, 1)` from `(1, 1)`).
pub const MAX_W0_TWO_PORT_PIN_COS: f64 = 0.95;

/// Maximum permitted unrouted half-state activation ratio `|swiglu(x_half)| / swiglu(x_11)` (`<= 0.05`).
pub const MAX_W0_UNROUTED_HALF_STATE_SWIGLU_RATIO: f64 = 0.05;

/// Minimum required Top-8 routing recall on `(1, 1)` / JOP conjunction rays (`>= 0.90`).
pub const MIN_W0_AND_11_TOP8_RATE: f64 = 0.90;

/// Full-attention periscope / SWA-exit layers supporting geodesic `sink_proj` and `o_proj.gate_proj`
/// anti-tilt (`{5, 11, 17, 23}`, matching runtime `brakes.py` `_SWA_EXIT_ANTITILT_LAYERS`).
pub const SWA_EXIT_ANTITILT_LAYERS: [usize; 4] = [5, 11, 17, 23];

/// Options for [`synthesize_w0_router_voronoi_frame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0VoronoiFrameOptions {
    /// Native experts with `base_router_bias[e] <= vault_bias_cutoff` are excluded from active cones.
    pub vault_bias_cutoff: f64,
    /// Candidate cones whose cosine similarity with any `protected_positive_dirs` vector exceeds
    /// `max_positive_cone_cos` are excluded from `x_bg`.
    pub max_positive_cone_cos: f64,
    /// Target L2 norm $\rho_l > 0$ for synthesized background rows; defaults to `sqrt(d)` when `None`.
    pub reference_input_l2_norm: Option<f64>,
    /// Minimum occupied-hemisphere carrier margin (`>= 0.0`) ensuring `0 ∉ conv(x_bg)` (Farkas
    /// separability for homogeneous post-sigmoid router reverse-bias `z_router(x_bg) <= -4.5`,
    /// particularly in overcomplete miniature fixtures where `num_experts > hidden_size`).
    pub min_occupied_hemisphere_cos: f64,
    /// Maximum number of pairwise orthogonal-cone Voronoi combinations appended after centroids.
    pub max_pairwise_combinations: usize,
    /// Router Top-K cardinality (`8` on `Inkling-2-Mini`).
    pub top_k: usize,
    /// Post-normalization routed weight scaling factor (`INKLING_ROUTED_SCALING_FACTOR`).
    pub routed_scaling_factor: f64,
}

impl Default for W0VoronoiFrameOptions {
    fn default() -> Self {
        Self {
            vault_bias_cutoff: DEFAULT_W0_VAULT_BIAS_CUTOFF,
            max_positive_cone_cos: DEFAULT_W0_MAX_POSITIVE_CONE_COS,
            reference_input_l2_norm: None,
            min_occupied_hemisphere_cos: 0.16,
            max_pairwise_combinations: 256,
            top_k: INKLING_TOP_K_EXPERTS,
            routed_scaling_factor: INKLING_ROUTED_SCALING_FACTOR,
        }
    }
}

/// Diagnostic receipt emitted by [`synthesize_w0_router_voronoi_frame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0VoronoiFrameReceipt {
    pub total_experts: usize,
    pub patched_excluded_count: usize,
    pub excluded_vault_count: usize,
    pub excluded_positive_cone_count: usize,
    pub active_cone_count: usize,
    pub augmented_cone_count: usize,
    pub synthesized_row_count: usize,
    pub reference_input_l2_norm: f64,
    pub b_kth_untouched: f64,
    pub tau8_bg_min: f64,
}

fn normalize_checked_dirs(
    dirs: &[Vec<f64>],
    d: usize,
    context: &'static str,
) -> Result<Vec<Vec<f64>>, InklingCompilerError> {
    let mut out = Vec::with_capacity(dirs.len());
    for dir in dirs {
        if dir.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context,
                expected: d,
                actual: dir.len(),
            });
        }
        if dir.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite { context });
        }
        if let Some(unit) = normalize_unit_vec(dir) {
            out.push(unit);
        }
    }
    Ok(out)
}

#[inline]
fn is_clear_of_positive_cones(
    unit_cand: &[f64],
    protected_pos_unit: &[Vec<f64>],
    max_cos: f64,
) -> bool {
    protected_pos_unit
        .iter()
        .all(|p| dot_f64(unit_cand, p) <= max_cos)
}

/// Synthesize a well-conditioned zero-scenario background activation matrix `x_bg` on the sphere
/// $S^{d-1}(\rho_l)$ directly from a layer's pretrained router weights `base_router_weight` (`[E, d]`)
/// and `base_router_bias` (`[E]`).
///
/// Excludes `patched_experts`, deep-vault experts (`base_router_bias[e] <= options.vault_bias_cutoff`),
/// and any cone within `cos > options.max_positive_cone_cos` of `protected_positive_dirs`, then augments
/// active cone centroids with antipodal and pairwise orthogonal/bisector combinations scaled to $\rho_l$.
pub fn synthesize_w0_router_voronoi_frame(
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    patched_experts: &BTreeSet<usize>,
    protected_positive_dirs: &[Vec<f64>],
    options: &W0VoronoiFrameOptions,
) -> Result<(StateMatrix, W0VoronoiFrameReceipt), InklingCompilerError> {
    let e_cnt = base_router_weight.nrows();
    let d = base_router_weight.hidden_dim();
    if e_cnt == 0 || d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "synthesize_w0_router_voronoi_frame",
        });
    }
    if base_router_bias.len() != e_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "synthesize_w0_router_voronoi_frame::base_router_bias",
            expected: e_cnt,
            actual: base_router_bias.len(),
        });
    }
    if !options.vault_bias_cutoff.is_finite()
        || !options.max_positive_cone_cos.is_finite()
        || !options.min_occupied_hemisphere_cos.is_finite()
        || !options.routed_scaling_factor.is_finite()
        || base_router_bias.iter().any(|b| !b.is_finite())
        || base_router_weight.as_slice().iter().any(|w| !w.is_finite())
    {
        return Err(InklingCompilerError::NonFinite {
            context: "synthesize_w0_router_voronoi_frame",
        });
    }
    if !(0.0..0.85).contains(&options.min_occupied_hemisphere_cos) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "synthesize_w0_router_voronoi_frame::min_occupied_hemisphere_cos",
            reason: format!(
                "min_occupied_hemisphere_cos ({}) must lie in [0.0, 0.85)",
                options.min_occupied_hemisphere_cos
            ),
        });
    }
    if !(-1.0 < options.max_positive_cone_cos && options.max_positive_cone_cos < 1.0) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "synthesize_w0_router_voronoi_frame::max_positive_cone_cos",
            reason: format!(
                "max_positive_cone_cos ({}) must lie strictly inside (-1.0, 1.0)",
                options.max_positive_cone_cos
            ),
        });
    }
    if options.routed_scaling_factor <= 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "synthesize_w0_router_voronoi_frame::routed_scaling_factor",
            reason: "routed_scaling_factor must be > 0".to_string(),
        });
    }

    let rho_l = match options.reference_input_l2_norm {
        Some(r) => {
            if !r.is_finite() || r <= 0.0 {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "synthesize_w0_router_voronoi_frame::reference_input_l2_norm",
                    reason: format!("reference_input_l2_norm must be finite and > 0, got {r}"),
                });
            }
            r
        }
        None => (d as f64).sqrt(),
    };

    let mut untouched_biases = Vec::with_capacity(e_cnt);
    let mut untouched_rw_data = Vec::with_capacity(e_cnt * d);
    for e in 0..e_cnt {
        if !patched_experts.contains(&e) {
            untouched_biases.push(base_router_bias[e]);
            untouched_rw_data.extend_from_slice(base_router_weight.row(e));
        }
    }
    if options.top_k == 0 || untouched_biases.len() < options.top_k {
        return Err(InklingCompilerError::InvalidSpec {
            context: "synthesize_w0_router_voronoi_frame::top_k",
            reason: format!(
                "untouched expert count ({}) must be >= top_k ({}, > 0)",
                untouched_biases.len(),
                options.top_k
            ),
        });
    }

    let protected_pos_unit = normalize_checked_dirs(
        protected_positive_dirs,
        d,
        "synthesize_w0_router_voronoi_frame::protected_positive_dirs",
    )?;

    let mut patched_excluded_count = 0usize;
    let mut excluded_vault_count = 0usize;
    let mut excluded_positive_cone_count = 0usize;
    let mut active_cones: Vec<Vec<f64>> = Vec::new();

    for e in 0..e_cnt {
        if patched_experts.contains(&e) {
            patched_excluded_count += 1;
            continue;
        }
        if base_router_bias[e] <= options.vault_bias_cutoff {
            excluded_vault_count += 1;
            continue;
        }
        let Some(unit_e) = normalize_unit_vec(base_router_weight.row(e)) else {
            excluded_vault_count += 1;
            continue;
        };
        if !is_clear_of_positive_cones(&unit_e, &protected_pos_unit, options.max_positive_cone_cos)
        {
            excluded_positive_cone_count += 1;
            continue;
        }
        active_cones.push(unit_e);
    }

    if active_cones.is_empty() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "synthesize_w0_router_voronoi_frame::active_cones",
            reason: format!(
                "0 active router cones survived filtering (total={e_cnt}, patched={patched_excluded_count}, vault={excluded_vault_count}, pos_filtered={excluded_positive_cone_count})"
            ),
        });
    }

    let active_cone_count = active_cones.len();

    // Ensure Farkas origin-separability (`0 ∉ conv(x_bg)`) when `active_cones` wraps both
    // hemispheres (e.g. `120` zero-mean isotropic random cones in a `d = 64` fixture where `N > d`):
    // identify a canonical occupied-hemisphere pole `h_occ` orthogonal to `protected_pos_unit`
    // and fold any back-hemisphere cones onto `u · h_occ >= min_hemi` when `min_dot < min_hemi`.
    let min_hemi = options.min_occupied_hemisphere_cos;
    let raw_mean = {
        let mut m = vec![0.0_f64; d];
        for u in &active_cones {
            for j in 0..d {
                m[j] += u[j];
            }
        }
        m
    };
    let h_occ = gram_schmidt_two_pass(&raw_mean, &protected_pos_unit).unwrap_or_else(|| {
        deterministic_orthogonal_jitter_axes(d, &protected_pos_unit, 1)
            .into_iter()
            .next()
            .unwrap_or_else(|| active_cones[0].clone())
    });

    if min_hemi > 0.0 {
        let cur_min_dot = active_cones
            .iter()
            .map(|u| dot_f64(u, &h_occ))
            .fold(f64::INFINITY, f64::min);
        if cur_min_dot < min_hemi {
            for u in &mut active_cones {
                let d_occ = dot_f64(u, &h_occ);
                if d_occ < 0.0 {
                    // Reflect across `h_occ^perp` so `u` enters the occupied hemisphere while
                    // preserving `u · p` on `protected_pos_unit` (since `h_occ ⊥ protected_pos_unit`):
                    for j in 0..d {
                        u[j] -= 2.0 * d_occ * h_occ[j];
                    }
                }
                let d_occ2 = dot_f64(u, &h_occ);
                if d_occ2 < min_hemi {
                    // Lift gently along `h_occ` (`h_occ ⊥ protected_pos_unit` guarantees `u_new · p`
                    // only shrinks in magnitude for positive `u · p`!):
                    let lift = (min_hemi - d_occ2) + 0.02;
                    for j in 0..d {
                        u[j] += lift * h_occ[j];
                    }
                    if let Some(un) = normalize_unit_vec(u) {
                        *u = un;
                    }
                }
            }
        }
    }

    let mut unit_rows: Vec<Vec<f64>> = active_cones.clone();
    let mut augmented_cone_count = 0usize;

    if active_cone_count >= 2 && options.max_pairwise_combinations > 0 {
        let mut pair_added = 0usize;
        let max_stride = (active_cone_count / 2).max(1);
        'pair_loop: for stride in 1..=max_stride {
            for i in 0..active_cone_count {
                let j = (i + stride) % active_cone_count;
                if i == j {
                    continue;
                }
                let ui = &active_cones[i];
                let uj = &active_cones[j];
                let pair_cos = dot_f64(ui, uj);

                // Pairwise Voronoi ridge bisectors `normalize(u_i + u_j)` (preferring nearly-orthogonal
                // or wide-angle active cone pairs) plus asymmetric orthogonalized chords inside the
                // occupied hemisphere (`cand · h_occ >= min_hemi`):
                let sum_ij: Vec<f64> = ui.iter().zip(uj).map(|(&a, &b)| a + b).collect();
                if let Some(u_sum) = normalize_unit_vec(&sum_ij) {
                    if dot_f64(&u_sum, &h_occ) >= min_hemi
                        && is_clear_of_positive_cones(
                            &u_sum,
                            &protected_pos_unit,
                            options.max_positive_cone_cos,
                        )
                    {
                        unit_rows.push(u_sum);
                        augmented_cone_count += 1;
                        pair_added += 1;
                        if pair_added >= options.max_pairwise_combinations {
                            break 'pair_loop;
                        }
                    }
                }

                // One-sided Gram-Schmidt orthogonalized cone `normalize(u_i - (u_i · u_j) u_j)`
                // retained whenever it remains inside the occupied hemisphere:
                if pair_cos.abs() < 0.85 {
                    let orth_ij: Vec<f64> =
                        ui.iter().zip(uj).map(|(&a, &b)| a - pair_cos * b).collect();
                    if let Some(u_orth) = normalize_unit_vec(&orth_ij) {
                        if dot_f64(&u_orth, &h_occ) >= min_hemi.max(0.05)
                            && is_clear_of_positive_cones(
                                &u_orth,
                                &protected_pos_unit,
                                options.max_positive_cone_cos,
                            )
                        {
                            unit_rows.push(u_orth);
                            augmented_cone_count += 1;
                            pair_added += 1;
                            if pair_added >= options.max_pairwise_combinations {
                                break 'pair_loop;
                            }
                        }
                    }
                }
            }
        }
    }

    let synthesized_row_count = unit_rows.len();
    let mut bg_data = Vec::with_capacity(synthesized_row_count * d);
    for u in &unit_rows {
        for &val in u {
            bg_data.push(rho_l * val);
        }
    }
    let x_bg = StateMatrix::try_new("w0_voronoi_x_bg", synthesized_row_count, d, bg_data)?;

    let untouched_rw = StateMatrix::try_new(
        "w0_voronoi_untouched_rw",
        untouched_biases.len(),
        d,
        untouched_rw_data,
    )?;
    let b_kth_untouched = kth_largest(&untouched_biases, options.top_k);
    let sim_bg = simulate_inkling_topk_router(
        &x_bg,
        &untouched_rw,
        &untouched_biases,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let tau8_bg_min = (0..x_bg.nrows())
        .map(|r| kth_largest(sim_bg.selection_scores.row(r), options.top_k))
        .fold(f64::INFINITY, f64::min);

    let receipt = W0VoronoiFrameReceipt {
        total_experts: e_cnt,
        patched_excluded_count,
        excluded_vault_count,
        excluded_positive_cone_count,
        active_cone_count,
        augmented_cone_count,
        synthesized_row_count,
        reference_input_l2_norm: rho_l,
        b_kth_untouched,
        tau8_bg_min,
    };
    Ok((x_bg, receipt))
}

/// Habitat-safe `MXFP8` Coda (`L20..=22`) alcove target for static-`W_0` `2`-port `AND` compilation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum W0AlcoveTarget {
    /// Globally quiet `MXFP8` Coda behavioral alcove (`L20.e33`, `L21.e8`, `L22.e113`).
    VerifiedQuiet(VerifiedQuietAlcove),
    /// Species-A deep-vault native expert on `MXFP8` Coda layers `20..=22` whose stock post-sigmoid
    /// correction bias satisfies `base_router_bias[expert_index] <= max_base_bias <= -0.25`.
    CertifiedDeepVault {
        layer_index: LayerIndex,
        expert_index: ExpertIndex,
        max_base_bias: f64,
    },
}

impl W0AlcoveTarget {
    #[inline]
    #[must_use]
    pub const fn layer_index(self) -> LayerIndex {
        match self {
            Self::VerifiedQuiet(vq) => LayerIndex::new(vq.layer_index().get()),
            Self::CertifiedDeepVault { layer_index, .. } => layer_index,
        }
    }

    #[inline]
    #[must_use]
    pub fn expert_index(self) -> ExpertIndex {
        match self {
            Self::VerifiedQuiet(vq) => {
                ExpertIndex::try_new(vq.expert_index().get()).expect("VerifiedQuietAlcove < 255")
            }
            Self::CertifiedDeepVault { expert_index, .. } => expert_index,
        }
    }

    fn validate_against_base_router(
        self,
        base_router_bias: &[f64],
    ) -> Result<(LayerIndex, ExpertIndex), InklingCompilerError> {
        let layer_idx = self.layer_index();
        let l = layer_idx.get();
        if is_nvfp4_expert_layer(l) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_w0_two_port_and_alcove::nvfp4_guard",
                reason: format!(
                    "target layer {l} (< {INKLING_MXFP8_EXPERT_START_LAYER}) stores packed 4-bit NVFP4 expert weights; static-W0 2-port alcove compilation requires MXFP8 Coda layers L20..=22"
                ),
            });
        }
        if !is_mxfp8_expert_layer(l) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_w0_two_port_and_alcove::plate_38a_mxfp8_guard",
                reason: format!(
                    "target layer {l} lies outside MXFP8 Coda layers {INKLING_MXFP8_EXPERT_START_LAYER}..={INKLING_MXFP8_CODA_END_LAYER} (Plate 38A prohibits in-place L23 high-duty replacement here)"
                ),
            });
        }

        let expert_idx = self.expert_index();
        let e = expert_idx.as_usize();
        if e >= base_router_bias.len() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_w0_two_port_and_alcove::expert_bounds",
                reason: format!(
                    "target expert_index {e} >= base_experts ({}) on layer {l}",
                    base_router_bias.len()
                ),
            });
        }

        match self {
            Self::VerifiedQuiet(vq) => {
                if !RUNG1_MXFP8_QUIET_ALCOVES.contains(&vq) {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_w0_two_port_and_alcove::verified_quiet_guard",
                        reason: format!(
                            "alcove {vq:?} is not in RUNG1_MXFP8_QUIET_ALCOVES (L20.e33, L21.e8, L22.e113)"
                        ),
                    });
                }
            }
            Self::CertifiedDeepVault { max_base_bias, .. } => {
                if !max_base_bias.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "W0AlcoveTarget::CertifiedDeepVault::max_base_bias",
                    });
                }
                if max_base_bias > DEFAULT_W0_VAULT_BIAS_CUTOFF {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_w0_two_port_and_alcove::vault_ceiling",
                        reason: format!(
                            "CertifiedDeepVault max_base_bias ({max_base_bias:.4}) must be <= {DEFAULT_W0_VAULT_BIAS_CUTOFF:.2}"
                        ),
                    });
                }
                let actual_bias = base_router_bias[e];
                if !actual_bias.is_finite() {
                    return Err(InklingCompilerError::NonFinite {
                        context: "compile_w0_two_port_and_alcove::base_router_bias",
                    });
                }
                if actual_bias > max_base_bias {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_w0_two_port_and_alcove::live_expert_rejected",
                        reason: format!(
                            "L{l}.e{e} has stock router bias {actual_bias:.4} > CertifiedDeepVault threshold {max_base_bias:.4}; refusing to overwrite live/high-duty native expert"
                        ),
                    });
                }
            }
        }
        Ok((layer_idx, expert_idx))
    }
}

/// Options for [`compile_w0_two_port_and_alcove`].
#[derive(Debug, Clone, PartialEq)]
pub struct W0TwoPortAndOptions {
    pub voronoi: W0VoronoiFrameOptions,
    pub diode: DiodeTargets,
    pub router: StaticRouterOptions,
    /// Number of deterministic rays synthesized on $S^{d-1}(\rho_l)$ for each foreground corner.
    pub regime_ray_count: usize,
    /// Orthogonal spherical jitter amplitude around each foreground regime centroid.
    pub regime_jitter_radius: f64,
    /// Reverse tilt along `-pin_up_dir` applied to the `(1, 0)` half-state (`>= 0.0`).
    pub half_10_reverse_up_tilt: f64,
    /// Reverse tilt along `-pin_gate_dir` applied to the `(0, 1)` half-state (`> 0.0`).
    pub half_01_reverse_gate_tilt: f64,
    /// Number of fixed-`E8M0` discrete `±1` `E4M3` polish sweeps on `w_down` (and `w_up`).
    pub mxfp8_polish_sweeps: usize,
}

impl Default for W0TwoPortAndOptions {
    fn default() -> Self {
        Self {
            voronoi: W0VoronoiFrameOptions::default(),
            diode: DiodeTargets::default(),
            router: StaticRouterOptions::quiet_alcove(),
            regime_ray_count: 16,
            regime_jitter_radius: 0.08,
            half_10_reverse_up_tilt: 0.15,
            half_01_reverse_gate_tilt: 0.35,
            mxfp8_polish_sweeps: DEFAULT_MXFP8_W2_POLISH_SWEEPS,
        }
    }
}

/// Post-compilation `4`-corner `AND` truth-table certification receipt for [`compile_w0_two_port_and_alcove`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0TwoPortAndTruthTableAudit {
    pub layer_index: LayerIndex,
    pub expert_index: ExpertIndex,
    pub target: W0AlcoveTarget,
    pub voronoi_receipt: W0VoronoiFrameReceipt,
    pub pin_cosine: f64,
    pub router_bias: f64,
    pub b_kth_untouched: f64,
    pub bg_00_top8_rate: f64,
    pub half_10_top8_rate: f64,
    pub half_01_top8_rate: f64,
    pub and_11_top8_rate: f64,
    pub mean_and_11_swiglu: f64,
    pub min_and_11_swiglu: f64,
    pub max_bg_00_abs_swiglu: f64,
    pub max_half_10_abs_swiglu: f64,
    pub max_half_01_abs_swiglu: f64,
    pub mean_routed_and_11_readout_norm: f64,
    /// Pre-`MXFP8` continuous `AlphaEdit` nullspace leak `||Q_unrel @ post_conv_delta||_2` (`~0.0`).
    pub pre_mxfp8_unrelated_reader_leak_l2: f64,
    /// Pre-`MXFP8` continuous `AlphaEdit` unembed leak `||Q_wu @ post_conv_delta||_2` (`~0.0`).
    pub pre_mxfp8_protected_unembed_leak_l2: f64,
    /// Post-`MXFP8` dequantized worst-case `|cos|` against `unrelated_causal_reader_queries`.
    pub max_causal_reader_abs_cos: f64,
    /// Post-`MXFP8` dequantized worst-case `|cos|` against `protected_unembed_rows`.
    pub max_protected_unembed_abs_cos: f64,
    /// Post-`MXFP8`, post-`ShortConv` inner product `dot(target_consumer_antenna, routed_delta_11)`
    /// when `target_consumer_antenna` is supplied (`>= 0.0` certified so depth-softmax is non-attenuating).
    pub target_antenna_dot: Option<f64>,
    pub mxfp8_w2_code_updates: usize,
    pub truth_table_certified: bool,
}

/// Build `count` deterministic mutually-orthonormal unit vectors orthogonal to `forbidden_dirs`.
fn deterministic_orthogonal_jitter_axes(
    d: usize,
    forbidden_dirs: &[Vec<f64>],
    count: usize,
) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for dir in forbidden_dirs {
        if let Some(u) = gram_schmidt_two_pass(dir, &basis) {
            basis.push(u);
        }
    }
    let mut jitter = Vec::with_capacity(count);
    for seed_idx in 0..(d + 16) {
        if jitter.len() >= count || basis.len() >= d {
            break;
        }
        let cand: Vec<f64> = (0..d)
            .map(|j| {
                let phase = ((seed_idx + 1) as f64) * ((j + 1) as f64) * 1.618_033_988_749_895;
                phase.sin() + 0.37 * (2.0 * phase + (seed_idx as f64)).cos()
            })
            .collect();
        if let Some(u) = gram_schmidt_two_pass(&cand, &basis) {
            basis.push(u.clone());
            jitter.push(u);
        }
    }
    jitter
}

fn gram_schmidt_two_pass(vec: &[f64], ortho_basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let mut v = vec.to_vec();
    for _ in 0..2 {
        for b in ortho_basis {
            let proj = dot_f64(&v, b);
            for (vi, &bi) in v.iter_mut().zip(b) {
                *vi -= proj * bi;
            }
        }
    }
    if l2_norm(&v) <= 1e-7 {
        None
    } else {
        normalize_unit_vec(&v)
    }
}

fn synthesize_spherical_regime_rays(
    context: &'static str,
    center_unit: &[f64],
    jitter_axes: &[Vec<f64>],
    in_plane_diff_axis: Option<(&[f64], f64)>,
    ray_count: usize,
    jitter_radius: f64,
    rho_l: f64,
) -> Result<StateMatrix, InklingCompilerError> {
    let d = center_unit.len();
    let n = ray_count.max(2);
    let mut data = Vec::with_capacity(n * d);

    for &c in center_unit {
        data.push(rho_l * c);
    }

    let k = jitter_axes.len();
    for r in 1..n {
        let mut raw = center_unit.to_vec();
        if k > 0 && jitter_radius > 0.0 {
            let primary_axis = &jitter_axes[(r - 1) % k];
            let sign = if r % 2 == 1 { 1.0 } else { -1.0 };
            let tier = 1.0 - 0.35 * (((r - 1) / (2 * k.max(1))) % 2) as f64;
            for j in 0..d {
                raw[j] += sign * jitter_radius * tier * primary_axis[j];
            }
            if k >= 2 {
                let secondary_axis = &jitter_axes[(r + k / 2) % k];
                let sec_sign = if (r / 2) % 2 == 0 { 0.5 } else { -0.5 };
                for j in 0..d {
                    raw[j] += sec_sign * jitter_radius * secondary_axis[j];
                }
            }
        }
        if let Some((diff_ax, diff_amp)) = in_plane_diff_axis {
            let in_plane_coeff = match r % 3 {
                1 => diff_amp,
                2 => -diff_amp,
                _ => 0.0,
            };
            if in_plane_coeff != 0.0 {
                for j in 0..d {
                    raw[j] += in_plane_coeff * diff_ax[j];
                }
            }
        }
        let unit =
            normalize_unit_vec(&raw).ok_or_else(|| InklingCompilerError::DegenerateReadout {
                context,
                reason: "regime jitter ray collapsed to near-zero norm".to_string(),
            })?;
        for &val in &unit {
            data.push(rho_l * val);
        }
    }

    Ok(StateMatrix::try_new(context, n, d, data)?)
}

#[inline]
fn e4m3_bits_to_signed_ord(bits: u8) -> Option<i16> {
    let mag = bits & 0x7f;
    if mag == 0x7f {
        None
    } else if mag == 0 {
        Some(0)
    } else if (bits & 0x80) == 0 {
        Some(i16::from(mag))
    } else {
        Some(-i16::from(mag))
    }
}

#[inline]
fn signed_ord_to_e4m3_bits(ord: i16) -> u8 {
    if ord == 0 {
        0x00
    } else if ord > 0 {
        (ord.min(126)) as u8
    } else {
        0x80 | ((-ord).min(126) as u8)
    }
}

#[inline]
fn block_preserves_fixed_e8m0_scale(
    blk_deq: &[f32],
    offset: usize,
    cand_val: f32,
    fixed_scale_u8: u8,
) -> bool {
    if !cand_val.is_finite() {
        return false;
    }
    let mut amax = 0.0_f32;
    for (idx, &v) in blk_deq.iter().enumerate() {
        let val = if idx == offset { cand_val } else { v };
        amax = amax.max(val.abs());
    }
    if amax == 0.0_f32 {
        return cand_val == 0.0_f32;
    }
    let min_ratio = f64::from_bits(897_u64 << 52);
    let ratio = f64::from(amax / MXFP8_E4M3_MAX).max(min_ratio);
    let r_bits = ratio.to_bits();
    let unbiased = (((r_bits >> 52) & 0x7ff) as i32) - 1023;
    let ceil_exp = if (r_bits & 0x000f_ffff_ffff_ffff) == 0 {
        unbiased
    } else {
        unbiased + 1
    };
    let recomputed_scale_u8 = (ceil_exp + 127).clamp(0, 254) as u8;
    if recomputed_scale_u8 != fixed_scale_u8 {
        return false;
    }
    let Some(scale_f32) = e8m0_to_f32(recomputed_scale_u8) else {
        return false;
    };
    let q = (cand_val / scale_f32).clamp(-MXFP8_E4M3_MAX, MXFP8_E4M3_MAX);
    let code = encode_f8_e4m3fn(q);
    let rt = decode_f8_e4m3fn(code) * scale_f32;
    rt.to_bits() == cand_val.to_bits()
}

/// Quantize a `1x32`-aligned `w13` row (`w_up`) into `OCP MXFP8` and apply `sweeps` fixed-`E8M0`
/// discrete `±1` `E4M3` coordinate updates minimizing `||Q_null @ dequant(row_q)||_2^2` while
/// preserving bit-exact `1x32` `MXFP8` round-trip idempotence.
fn quantize_and_polish_mxfp8_1x32_row(
    raw_row: &[f64],
    null_dirs: &[Vec<f64>],
    sweeps: usize,
) -> Result<Vec<f32>, InklingCompilerError> {
    let d = raw_row.len();
    let raw_f32: Vec<f32> = raw_row.iter().map(|&v| v as f32).collect();
    if !d.is_multiple_of(MXFP8_BLOCK_SIZE) || null_dirs.is_empty() || sweeps == 0 {
        return roundtrip_mxfp8_1x32_row_f32(&raw_f32, "compile_w0_two_port_and_alcove::mxfp8_row");
    }

    let (mut codes, scales) =
        quantize_mxfp8_1x32(&raw_f32).map_err(|e| InklingCompilerError::InvalidSpec {
            context: "quantize_and_polish_mxfp8_1x32_row::quantize",
            reason: e.to_string(),
        })?;
    let mut deq =
        dequantize_mxfp8_1x32(&codes, &scales).map_err(|e| InklingCompilerError::InvalidSpec {
            context: "quantize_and_polish_mxfp8_1x32_row::dequantize",
            reason: e.to_string(),
        })?;

    let unit_null = normalize_checked_dirs(
        null_dirs,
        d,
        "quantize_and_polish_mxfp8_1x32_row::null_dirs",
    )?;
    if unit_null.is_empty() {
        return Ok(deq);
    }
    let null_mat = StateMatrix::from_rows("mxfp8_row_polish::null", &unit_null)?;
    let null_sub =
        OrthonormalSubspace::from_row_space_svd("mxfp8_row_polish::null", &null_mat, 1e-12, d)?;
    let k = null_sub.rank();
    if k == 0 {
        return Ok(deq);
    }
    let q_tall = null_sub.to_faer_tall();
    let mut residuals: Vec<f64> = (0..k)
        .map(|ki| {
            (0..d)
                .map(|j| q_tall[(j, ki)] * f64::from(deq[j]))
                .sum::<f64>()
        })
        .collect();
    let col_nsq: Vec<f64> = (0..d)
        .map(|j| (0..k).map(|ki| q_tall[(j, ki)].powi(2)).sum::<f64>())
        .collect();
    let lambda_prox = 1e-4 * (col_nsq.iter().sum::<f64>() / (d as f64)).max(1e-12);

    for _ in 0..sweeps {
        let mut updates = 0usize;
        for j in 0..d {
            let c_nsq = col_nsq[j];
            if c_nsq <= 1e-30 {
                continue;
            }
            let Some(cur_ord) = e4m3_bits_to_signed_ord(codes[j]) else {
                continue;
            };
            let blk_idx = j / MXFP8_BLOCK_SIZE;
            let off = j % MXFP8_BLOCK_SIZE;
            let fixed_scale = scales[blk_idx];
            let Some(scale_f32) = e8m0_to_f32(fixed_scale) else {
                continue;
            };
            let cur_val = f64::from(deq[j]);
            let orig_val = raw_row[j];
            let cur_prox = (cur_val - orig_val).powi(2);
            let dot_ra: f64 = (0..k).map(|ki| residuals[ki] * q_tall[(j, ki)]).sum();

            let mut best: Option<(u8, f32, f64, f64)> = None;
            for step in [-1_i16, 1_i16] {
                let cand_ord = cur_ord + step;
                if !(-126..=126).contains(&cand_ord) {
                    continue;
                }
                let cand_b = signed_ord_to_e4m3_bits(cand_ord);
                let cand_f32 = decode_f8_e4m3fn(cand_b) * scale_f32;
                let blk_slice = &deq[blk_idx * MXFP8_BLOCK_SIZE..(blk_idx + 1) * MXFP8_BLOCK_SIZE];
                if !block_preserves_fixed_e8m0_scale(blk_slice, off, cand_f32, fixed_scale) {
                    continue;
                }
                let cand_v = f64::from(cand_f32);
                let delta = cand_v - cur_val;
                let cand_prox = (cand_v - orig_val).powi(2);
                let delta_obj = (2.0 * delta * dot_ra + delta * delta * c_nsq)
                    + lambda_prox * (cand_prox - cur_prox);
                if delta_obj < -1e-24
                    && best
                        .as_ref()
                        .is_none_or(|&(_, _, _, b_obj)| delta_obj < b_obj)
                {
                    best = Some((cand_b, cand_f32, delta, delta_obj));
                }
            }
            if let Some((b_code, b_f32, b_delta, _)) = best {
                codes[j] = b_code;
                deq[j] = b_f32;
                for ki in 0..k {
                    residuals[ki] += b_delta * q_tall[(j, ki)];
                }
                updates += 1;
            }
        }
        if updates == 0 {
            break;
        }
    }

    roundtrip_mxfp8_1x32_row_f32(&deq, "quantize_and_polish_mxfp8_1x32_row::verify")
}

/// Solve an exact spherical-cap in-place post-sigmoid Top-K router row `(router_row_f32, router_bias, b_kth_untouched)`
/// opening strictly on `x_11` (`(1, 1)`) while remaining shut (`0.0%` Top-K) on `x_bg` (`(0, 0)`),
/// `x_10` (`(1, 0)`), and `x_01` (`(0, 1)`), with `z_router(x_bg) <= -4.5`.
#[allow(clippy::too_many_arguments)]
fn solve_two_port_spherical_cap_router(
    x_11: &StateMatrix,
    x_10: &StateMatrix,
    x_01: &StateMatrix,
    x_bg: &StateMatrix,
    hat_b11: &[f64],
    hat_diff_gu: &[f64],
    fg_subspace_dirs: &[Vec<f64>],
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    patched_set: &BTreeSet<usize>,
    router_options: &StaticRouterOptions,
) -> Result<(Vec<f32>, f64, f64), InklingCompilerError> {
    let d = x_11.hidden_dim();
    let e_cnt = base_router_weight.nrows();

    if let Ok((cand_row, cand_bias, cand_b_kth)) = compile_in_place_alcove_router_row(
        x_11,
        x_bg,
        &[x_01, x_10],
        base_router_weight,
        base_router_bias,
        patched_set,
        router_options,
    ) {
        if verify_four_corner_router_rates(
            x_11,
            x_10,
            x_01,
            x_bg,
            &cand_row,
            cand_bias,
            base_router_weight,
            base_router_bias,
            patched_set,
            router_options,
        )? {
            return Ok((cand_row, cand_bias, cand_b_kth));
        }
    }

    let mut untouched_biases = Vec::with_capacity(e_cnt);
    let mut untouched_rw_data = Vec::with_capacity(e_cnt * d);
    for idx in 0..e_cnt {
        if !patched_set.contains(&idx) {
            untouched_biases.push(base_router_bias[idx]);
            untouched_rw_data.extend_from_slice(base_router_weight.row(idx));
        }
    }
    let untouched_rw = StateMatrix::try_new(
        "two_port_untouched_rw",
        untouched_biases.len(),
        d,
        untouched_rw_data,
    )?;

    let tau_max_on = |mat: &StateMatrix| -> Result<f64, InklingCompilerError> {
        let sim = simulate_inkling_topk_router(
            mat,
            &untouched_rw,
            &untouched_biases,
            router_options.top_k,
            router_options.routed_scaling_factor,
        )?;
        Ok((0..mat.nrows())
            .map(|r| kth_largest(sim.selection_scores.row(r), router_options.top_k))
            .fold(f64::NEG_INFINITY, f64::max))
    };
    let tau_min_on = |mat: &StateMatrix| -> Result<f64, InklingCompilerError> {
        let sim = simulate_inkling_topk_router(
            mat,
            &untouched_rw,
            &untouched_biases,
            router_options.top_k,
            router_options.routed_scaling_factor,
        )?;
        Ok((0..mat.nrows())
            .map(|r| kth_largest(sim.selection_scores.row(r), router_options.top_k))
            .fold(f64::INFINITY, f64::min))
    };

    let b_kth_untouched = kth_largest(&untouched_biases, router_options.top_k);
    let tau8_11_max = tau_max_on(x_11)?;
    let tau8_half_min = tau_min_on(x_10)?.min(tau_min_on(x_01)?);
    let tau8_bg_min = tau_min_on(x_bg)?;

    let mu_10 = x_10.mean_row();
    let mu_01 = x_01.mean_row();
    let diff_delta = dot_f64(&mu_10, hat_diff_gu) - dot_f64(&mu_01, hat_diff_gu);
    let b11_delta = dot_f64(&mu_10, hat_b11) - dot_f64(&mu_01, hat_b11);
    let beta_sym = if diff_delta.abs() > 1e-9 {
        (-b11_delta / diff_delta).clamp(-0.65, 0.65)
    } else {
        0.0
    };
    let raw_cap: Vec<f64> = (0..d)
        .map(|j| hat_b11[j] + beta_sym * hat_diff_gu[j])
        .collect();
    let u_cap =
        normalize_unit_vec(&raw_cap).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "solve_two_port_spherical_cap_router::u_cap",
            reason: "spherical-cap bisector direction vanished".to_string(),
        })?;

    let a_11_min = (0..x_11.nrows())
        .map(|r| dot_f64(x_11.row(r), &u_cap))
        .fold(f64::INFINITY, f64::min);
    let a_11_mean = (0..x_11.nrows())
        .map(|r| dot_f64(x_11.row(r), &u_cap))
        .sum::<f64>()
        / (x_11.nrows() as f64);
    let a_half_max = (0..x_10.nrows())
        .map(|r| dot_f64(x_10.row(r), &u_cap))
        .chain((0..x_01.nrows()).map(|r| dot_f64(x_01.row(r), &u_cap)))
        .fold(f64::NEG_INFINITY, f64::max);

    if a_11_min <= 1e-6 || a_half_max >= a_11_min {
        return Err(InklingCompilerError::InvalidSpec {
            context: "solve_two_port_spherical_cap_router::cap_geometry",
            reason: format!(
                "non-separable spherical cap between (1,1) min proj ({a_11_min:.4}) and half-state max proj ({a_half_max:.4})"
            ),
        });
    }

    let upper = b_kth_untouched - router_options.eps_bg;
    let lower = (tau8_11_max - 1.0 + 1e-3).max(-1.0 + 1e-4);
    if lower >= upper {
        return Err(DeadlockedRouterBiasError {
            candidate_bias: 0.5 * (lower + upper),
            b_kth: b_kth_untouched,
            lower_bound: lower,
            upper_bound: upper,
            reason: format!("empty post-sigmoid alcove bias window ({lower:.5}, {upper:.5})"),
        }
        .into());
    }

    let logit_clamped = |p: f64| -> f64 {
        let pc = p.clamp(1e-6, 1.0 - 1e-6);
        (pc / (1.0 - pc)).ln()
    };

    let candidates: Vec<f64> = match router_options.requested_bias {
        Some(rb) => vec![rb],
        None => (1..=64)
            .map(|k| lower + (k as f64 / 65.0) * (upper - lower))
            .collect(),
    };

    let mut best_choice: Option<(f64, f64, f64)> = None;
    for b_cand in candidates {
        if b_cand >= tau8_bg_min - 2.5e-3 {
            continue;
        }
        let p_open = tau8_11_max - b_cand + 1.5e-3;
        let p_shut = tau8_half_min - b_cand - 1.5e-3;
        if p_open >= 0.9995 || p_shut <= 1e-4 {
            continue;
        }
        let z_open = logit_clamped(p_open);
        let z_shut = logit_clamped(p_shut);
        let gamma_lo = z_open / a_11_min;
        let gamma_hi = if a_half_max > 1e-9 {
            if z_shut <= 0.0 {
                continue;
            }
            z_shut / a_half_max
        } else {
            (gamma_lo + 4.0).max(gamma_lo * 2.0)
        };
        if gamma_hi > gamma_lo + 1e-3 {
            let rel_margin = (gamma_hi - gamma_lo) / gamma_lo.abs().max(1.0);
            let gamma_mid = 0.5 * (gamma_lo + gamma_hi);
            if best_choice
                .as_ref()
                .is_none_or(|&(_, _, best_m)| rel_margin > best_m)
            {
                best_choice = Some((b_cand, gamma_mid, rel_margin));
            }
        }
    }

    let (chosen_bias, gamma_cap, _) =
        best_choice.ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "solve_two_port_spherical_cap_router::bias_window",
            reason: format!(
                "no post-sigmoid bias in ({lower:.4}, {upper:.4}) separates (1,1) tau8={tau8_11_max:.4} from half-state tau8={tau8_half_min:.4}"
            ),
        })?;

    let mut base_opts = router_options.clone();
    base_opts.requested_bias = Some(chosen_bias);
    base_opts.pos_logit_target = (gamma_cap * a_11_mean).clamp(1.2, 8.0);

    let (w_base_f32, verified_bias, verified_b_kth) = compile_in_place_alcove_router_row(
        x_11,
        x_bg,
        &[],
        base_router_weight,
        base_router_bias,
        patched_set,
        &base_opts,
    )?;

    let w_base_f64: Vec<f64> = w_base_f32.iter().map(|&v| f64::from(v)).collect();
    let w_perp_init = project_orthogonal_two_pass(&w_base_f64, fg_subspace_dirs, &[], 1e-12)?;
    let mut w_combined: Vec<f64> = (0..d)
        .map(|j| gamma_cap * u_cap[j] + w_perp_init[j])
        .collect();

    let fg_mat = StateMatrix::from_rows("two_port_fg_subspace", fg_subspace_dirs)?;
    let fg_sub =
        OrthonormalSubspace::from_row_space_svd("two_port_fg_subspace", &fg_mat, 1e-12, d)?;
    let bg_perp_rows: Vec<Vec<f64>> = (0..x_bg.nrows())
        .map(|r| fg_sub.project_out(x_bg.row(r)))
        .collect();

    let eff_bg_ceil = effective_bg_logit_ceiling_against_tau8(
        router_options.bg_logit_ceiling,
        router_options.disposition,
        verified_bias,
        tau8_bg_min,
    )?;
    let target_bg_ceil = (eff_bg_ceil - 0.10).min(QUIET_ALCOVE_BG_LOGIT_CEILING - 0.10);

    for _ in 0..256 {
        let mut worst_exc = 0.0_f64;
        let mut worst_r = 0usize;
        for r in 0..x_bg.nrows() {
            let z_r = dot_f64(x_bg.row(r), &w_combined);
            let exc = z_r - target_bg_ceil;
            if exc > worst_exc {
                worst_exc = exc;
                worst_r = r;
            }
        }
        if worst_exc <= 0.0 {
            break;
        }
        let bp = &bg_perp_rows[worst_r];
        let bp_nsq = dot_f64(bp, bp);
        if bp_nsq <= 1e-10 {
            break;
        }
        let step = (worst_exc + 0.05) / bp_nsq;
        for j in 0..d {
            w_combined[j] -= step * bp[j];
        }
    }

    let w_final_f32: Vec<f32> = w_combined.iter().map(|&v| v as f32).collect();
    let w_final_q: Vec<f64> = w_final_f32.iter().map(|&v| f64::from(v)).collect();
    let max_z_bg = (0..x_bg.nrows())
        .map(|r| dot_f64(x_bg.row(r), &w_final_q))
        .fold(f64::NEG_INFINITY, f64::max);
    if max_z_bg > QUIET_ALCOVE_BG_LOGIT_CEILING + 1e-3
        || sigmoid_f64(max_z_bg) + verified_bias >= tau8_bg_min
    {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: max_z_bg,
            upper_bound: QUIET_ALCOVE_BG_LOGIT_CEILING,
            reason: format!(
                "2-port spherical-cap z_router(x_bg)={max_z_bg:.4} violates <= -4.5 or exceeds tau8_bg_min={tau8_bg_min:.5}"
            ),
        });
    }

    Ok((w_final_f32, verified_bias, verified_b_kth))
}

#[allow(clippy::too_many_arguments)]
fn verify_four_corner_router_rates(
    x_11: &StateMatrix,
    x_10: &StateMatrix,
    x_01: &StateMatrix,
    x_bg: &StateMatrix,
    router_row_f32: &[f32],
    router_bias: f64,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    patched_set: &BTreeSet<usize>,
    router_options: &StaticRouterOptions,
) -> Result<bool, InklingCompilerError> {
    let Some(&target_e) = patched_set.iter().next() else {
        return Ok(false);
    };
    let d = x_11.hidden_dim();
    let e_cnt = base_router_weight.nrows();
    let mut patched_rw_data = base_router_weight.as_slice().to_vec();
    let mut patched_rb = base_router_bias.to_vec();
    for j in 0..d {
        patched_rw_data[target_e * d + j] = f64::from(router_row_f32[j]);
    }
    patched_rb[target_e] = router_bias;
    let patched_rw = StateMatrix::try_new("verify_patched_rw", e_cnt, d, patched_rw_data)?;

    let rate_on = |mat: &StateMatrix| -> Result<f64, InklingCompilerError> {
        let sim = simulate_inkling_topk_router(
            mat,
            &patched_rw,
            &patched_rb,
            router_options.top_k,
            router_options.routed_scaling_factor,
        )?;
        let hits = sim
            .topk_indices
            .iter()
            .filter(|idxs| idxs.contains(&target_e))
            .count();
        Ok((hits as f64) / (mat.nrows() as f64))
    };

    Ok(rate_on(x_bg)? == 0.0
        && rate_on(x_10)? == 0.0
        && rate_on(x_01)? == 0.0
        && rate_on(x_11)? >= MIN_W0_AND_11_TOP8_RATE)
}

fn measure_exact_subspace_leak_l2(
    vec: &[f64],
    rows: &[Vec<f64>],
) -> Result<f64, InklingCompilerError> {
    let d = vec.len();
    let unit_rows = normalize_checked_dirs(rows, d, "measure_exact_subspace_leak_l2")?;
    if unit_rows.is_empty() {
        return Ok(0.0);
    }
    let mat = StateMatrix::from_rows("measure_leak_rows", &unit_rows)?;
    let sub = OrthonormalSubspace::from_row_space_svd("measure_leak_rows", &mat, 1e-12, d)?;
    if sub.rank() == 0 {
        return Ok(0.0);
    }
    let q_tall = sub.to_faer_tall();
    let mut sq = 0.0_f64;
    for k in 0..sub.rank() {
        let dot: f64 = (0..d).map(|r| q_tall[(r, k)] * vec[r]).sum();
        sq += dot * dot;
    }
    Ok(sq.sqrt())
}

/// Compile a zero-scenario `2`-port bilinear `SoftcappedSwiGLU` `AND`-gate weird-machine gadget
/// into a verified quiet or Species-A certified deep-vault `MXFP8` Coda alcove (`L20..=22`),
/// hard-projecting `w_down` into `ker(unrelated_causal_reader_queries) ∩ ker(protected_unembed_rows)`
/// (`rtol = 1e-12`) while enforcing `dot(target_consumer_antenna, post_conv_delta) >= 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn compile_w0_two_port_and_alcove(
    target: W0AlcoveTarget,
    pin_gate_dir: &[f64],
    pin_up_dir: &[f64],
    readout_w_down: &[f64],
    target_readout_norm: f64,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    sconv: Option<&ShortConvWeights>,
    unrelated_causal_reader_queries: &[Vec<f64>],
    protected_unembed_rows: Option<&StateMatrix>,
    target_consumer_antenna: Option<&[f64]>,
    options: &W0TwoPortAndOptions,
) -> Result<(InklingDormantAlcoveSpec, W0TwoPortAndTruthTableAudit), InklingCompilerError> {
    options.diode.verify()?;
    if options.diode.gate_neg > QUIET_ALCOVE_BG_LOGIT_CEILING {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::diode_gate_neg",
            reason: format!(
                "diode.gate_neg ({}) must be <= {QUIET_ALCOVE_BG_LOGIT_CEILING:.2}",
                options.diode.gate_neg
            ),
        });
    }
    if !target_readout_norm.is_finite() || target_readout_norm <= 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::target_readout_norm",
            reason: format!(
                "target_readout_norm must be finite and > 0, got {target_readout_norm}"
            ),
        });
    }
    if !options.regime_jitter_radius.is_finite()
        || options.regime_jitter_radius < 0.0
        || !options.half_10_reverse_up_tilt.is_finite()
        || options.half_10_reverse_up_tilt < 0.0
        || !options.half_01_reverse_gate_tilt.is_finite()
        || options.half_01_reverse_gate_tilt <= 0.0
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::options",
            reason: "regime jitter radius and reverse tilts must be finite and non-negative (with half_01_reverse_gate_tilt > 0)"
                .to_string(),
        });
    }

    let d = base_router_weight.hidden_dim();
    let e_cnt = base_router_weight.nrows();
    if d == 0 || e_cnt == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_w0_two_port_and_alcove::base_router",
        });
    }
    if base_router_bias.len() != e_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_w0_two_port_and_alcove::base_router_bias",
            expected: e_cnt,
            actual: base_router_bias.len(),
        });
    }

    let (layer_index, expert_index) = target.validate_against_base_router(base_router_bias)?;
    let is_mxfp8_layer = is_mxfp8_expert_layer(layer_index.get());
    if is_mxfp8_layer && !d.is_multiple_of(MXFP8_BLOCK_SIZE) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::mxfp8_alignment",
            reason: format!(
                "MXFP8 Coda layer {} requires hidden_size ({d}) to be a multiple of {MXFP8_BLOCK_SIZE}",
                layer_index.get()
            ),
        });
    }

    if pin_gate_dir.len() != d || pin_up_dir.len() != d || readout_w_down.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_w0_two_port_and_alcove::pin_or_readout_dim",
            expected: d,
            actual: pin_gate_dir
                .len()
                .min(pin_up_dir.len())
                .min(readout_w_down.len()),
        });
    }
    if pin_gate_dir.iter().any(|v| !v.is_finite())
        || pin_up_dir.iter().any(|v| !v.is_finite())
        || readout_w_down.iter().any(|v| !v.is_finite())
    {
        return Err(InklingCompilerError::NonFinite {
            context: "compile_w0_two_port_and_alcove::pins_or_readout",
        });
    }
    if let Some(ant) = target_consumer_antenna {
        if ant.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_w0_two_port_and_alcove::target_consumer_antenna",
                expected: d,
                actual: ant.len(),
            });
        }
        if ant.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "compile_w0_two_port_and_alcove::target_consumer_antenna",
            });
        }
    }
    if let Some(sc) = sconv {
        if sc.w_conv0.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_w0_two_port_and_alcove::sconv",
                expected: d,
                actual: sc.w_conv0.len(),
            });
        }
    }
    for q in unrelated_causal_reader_queries {
        if q.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_w0_two_port_and_alcove::unrelated_causal_reader_queries",
                expected: d,
                actual: q.len(),
            });
        }
    }
    if let Some(wu_mat) = protected_unembed_rows {
        if wu_mat.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_w0_two_port_and_alcove::protected_unembed_rows",
                expected: d,
                actual: wu_mat.hidden_dim(),
            });
        }
    }

    let hat_g = normalize_unit_vec(pin_gate_dir).ok_or_else(|| {
        InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::pin_gate_dir",
            reason: "pin_gate_dir has near-zero L2 norm".to_string(),
        }
    })?;
    let hat_u =
        normalize_unit_vec(pin_up_dir).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::pin_up_dir",
            reason: "pin_up_dir has near-zero L2 norm".to_string(),
        })?;

    let pin_cosine = dot_f64(&hat_g, &hat_u);
    if pin_cosine <= MIN_W0_TWO_PORT_PIN_COS {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::anti_parallel_pins",
            reason: format!(
                "cos(pin_gate, pin_up) = {pin_cosine:.4} <= {MIN_W0_TWO_PORT_PIN_COS:.2}; anti-parallel pins collapse the (1, 1) conjunction bisector"
            ),
        });
    }
    if pin_cosine >= MAX_W0_TWO_PORT_PIN_COS {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::collinear_pins",
            reason: format!(
                "cos(pin_gate, pin_up) = {pin_cosine:.4} >= {MAX_W0_TWO_PORT_PIN_COS:.2}; nearly collinear pins cannot separate (1, 0) and (0, 1) from (1, 1)"
            ),
        });
    }

    let sum_gu: Vec<f64> = hat_g.iter().zip(&hat_u).map(|(&g, &u)| g + u).collect();
    let diff_gu: Vec<f64> = hat_g.iter().zip(&hat_u).map(|(&g, &u)| g - u).collect();
    let hat_b11 =
        normalize_unit_vec(&sum_gu).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::bisector",
            reason: "conjunction bisector vanished".to_string(),
        })?;
    let hat_diff_gu =
        normalize_unit_vec(&diff_gu).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::pin_diff",
            reason: "pin difference axis vanished".to_string(),
        })?;

    let g_perp_u_raw: Vec<f64> = hat_g
        .iter()
        .zip(&hat_u)
        .map(|(&g, &u)| g - pin_cosine * u)
        .collect();
    let u_perp_g_raw: Vec<f64> = hat_u
        .iter()
        .zip(&hat_g)
        .map(|(&u, &g)| u - pin_cosine * g)
        .collect();
    let hat_g_perp_u = normalize_unit_vec(&g_perp_u_raw).ok_or_else(|| {
        InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::pin_gate_perp_up",
            reason: "pin_gate_dir orthogonalized against pin_up_dir vanished".to_string(),
        }
    })?;
    let hat_u_perp_g = normalize_unit_vec(&u_perp_g_raw).ok_or_else(|| {
        InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::pin_up_perp_gate",
            reason: "pin_up_dir orthogonalized against pin_gate_dir vanished".to_string(),
        }
    })?;

    // 1. Synthesize `(0, 0)` background Voronoi frame excluding the target alcove & positive trigger cones:
    let patched_set = BTreeSet::from([expert_index.as_usize()]);
    let protected_pos_dirs = vec![hat_g.clone(), hat_u.clone(), hat_b11.clone()];
    let mut voronoi_opts = options.voronoi.clone();
    voronoi_opts.top_k = options.router.top_k;
    voronoi_opts.routed_scaling_factor = options.router.routed_scaling_factor;
    let (x_bg, voronoi_receipt) = synthesize_w0_router_voronoi_frame(
        base_router_weight,
        base_router_bias,
        &patched_set,
        &protected_pos_dirs,
        &voronoi_opts,
    )?;
    let rho_l = voronoi_receipt.reference_input_l2_norm;
    let bg_mean = x_bg.mean_row();

    // 2. Synthesize `(1, 0)`, `(0, 1)`, and `(1, 1)` truth-table regimes on S^{d-1}(rho_l):
    let jitter_count = 4.min(d.saturating_sub(4)).max(1);
    let jitter_axes = deterministic_orthogonal_jitter_axes(
        d,
        &[hat_g.clone(), hat_u.clone(), bg_mean.clone()],
        jitter_count,
    );

    let c_10_raw: Vec<f64> = hat_g_perp_u
        .iter()
        .zip(&hat_u)
        .map(|(&gp, &u)| gp - options.half_10_reverse_up_tilt * u)
        .collect();
    let c_10 =
        normalize_unit_vec(&c_10_raw).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::half_10",
            reason: "(1, 0) centroid vanished".to_string(),
        })?;

    let c_01_raw: Vec<f64> = hat_u_perp_g
        .iter()
        .zip(&hat_g)
        .map(|(&up, &g)| up - options.half_01_reverse_gate_tilt * g)
        .collect();
    let c_01 =
        normalize_unit_vec(&c_01_raw).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::half_01",
            reason: "(0, 1) centroid vanished".to_string(),
        })?;

    let x_10 = synthesize_spherical_regime_rays(
        "w0_two_port_x_10",
        &c_10,
        &jitter_axes,
        None,
        options.regime_ray_count,
        options.regime_jitter_radius,
        rho_l,
    )?;
    let x_01 = synthesize_spherical_regime_rays(
        "w0_two_port_x_01",
        &c_01,
        &jitter_axes,
        None,
        options.regime_ray_count,
        options.regime_jitter_radius,
        rho_l,
    )?;
    let x_11 = synthesize_spherical_regime_rays(
        "w0_two_port_x_11",
        &hat_b11,
        &jitter_axes,
        Some((&hat_diff_gu, 0.04 * options.regime_jitter_radius.max(0.05))),
        options.regime_ray_count,
        options.regime_jitter_radius,
        rho_l,
    )?;

    // 3. Solve in-place router row & post-sigmoid bias opening strictly on `(1, 1)`:
    let mut fg_subspace_dirs = vec![hat_g.clone(), hat_u.clone()];
    fg_subspace_dirs.extend(jitter_axes.iter().cloned());
    let (router_row_f32, router_bias_f64, b_kth_untouched) = solve_two_port_spherical_cap_router(
        &x_11,
        &x_10,
        &x_01,
        &x_bg,
        &hat_b11,
        &hat_diff_gu,
        &fg_subspace_dirs,
        base_router_weight,
        base_router_bias,
        &patched_set,
        &options.router,
    )?;

    // 4. Solve Port 1 (`w_gate`) firing positive (`diode.gate_pos`) on `x_11` and reverse-biased
    //    (`diode.gate_neg <= -4.5`) on `[&x_bg, &x_01]`:
    let wg_raw = solve_shrinkage_fisher_gate(
        &x_11,
        &[&x_bg, &x_01],
        options.diode.gate_pos,
        options.diode.gate_neg,
        None,
        4.2,
        3.0,
        2.0,
        None,
    )?;
    let wg_f32_init: Vec<f32> = wg_raw.iter().map(|&v| v as f32).collect();
    let w_gate_f32 = if is_mxfp8_layer {
        roundtrip_mxfp8_1x32_row_f32(&wg_f32_init, "compile_w0_two_port_and_alcove::mxfp8_w_gate")?
    } else {
        wg_f32_init
    };
    let w_gate_eval: Vec<f64> = w_gate_f32.iter().map(|&v| f64::from(v)).collect();

    // 5. Solve Port 2 (`w_up`) aligned to `pin_up_dir` and projected orthogonal to `x_bg.mean_row()`
    //    AND the `(1, 0)` half-state mean direction (+ `(1, 0)` jitter axes), scaled so mean dot
    //    on `x_11` equals `diode.up_pos`:
    let mut up_orth_dirs = vec![bg_mean, x_10.mean_row()];
    up_orth_dirs.extend(jitter_axes);
    let mut wu_proj = project_orthogonal_two_pass(&hat_u, &up_orth_dirs, &[], 1e-12)?;
    let mean_up_11 = (0..x_11.nrows())
        .map(|r| dot_f64(x_11.row(r), &wu_proj))
        .sum::<f64>()
        / (x_11.nrows() as f64);
    if !mean_up_11.is_finite() || mean_up_11 <= 1e-6 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::w_up",
            reason: format!(
                "projected w_up has non-positive mean projection ({mean_up_11:.6}) on (1, 1) conjunction cone"
            ),
        });
    }
    let wu_scale = options.diode.up_pos / mean_up_11;
    for val in &mut wu_proj {
        *val *= wu_scale;
    }
    let w_up_f32 = if is_mxfp8_layer {
        quantize_and_polish_mxfp8_1x32_row(&wu_proj, &up_orth_dirs, options.mxfp8_polish_sweeps)?
    } else {
        wu_proj.iter().map(|&v| v as f32).collect()
    };
    let w_up_eval: Vec<f64> = w_up_f32.iter().map(|&v| f64::from(v)).collect();

    // 6. Simulate jointly-patched 128-expert router across all 4 corners to measure exact routing rates
    //    and mean routed `(1, 1)` activation multiplier:
    let target_e = expert_index.as_usize();
    let mut patched_rw_data = base_router_weight.as_slice().to_vec();
    let mut patched_rb = base_router_bias.to_vec();
    for j in 0..d {
        patched_rw_data[target_e * d + j] = f64::from(router_row_f32[j]);
    }
    patched_rb[target_e] = router_bias_f64;
    let patched_rw = StateMatrix::try_new("w0_two_port_patched_rw", e_cnt, d, patched_rw_data)?;

    let eval_corner =
        |mat: &StateMatrix| -> Result<(f64, Vec<f64>, Vec<f64>), InklingCompilerError> {
            let sim = simulate_inkling_topk_router(
                mat,
                &patched_rw,
                &patched_rb,
                options.router.top_k,
                options.router.routed_scaling_factor,
            )?;
            let mut hits = 0usize;
            let mut route_weights = Vec::with_capacity(mat.nrows());
            let mut swiglus = Vec::with_capacity(mat.nrows());
            for r in 0..mat.nrows() {
                let row = mat.row(r);
                let sw = softcapped_swiglu(
                    dot_f64(row, &w_gate_eval),
                    dot_f64(row, &w_up_eval),
                    options.diode.gate_softcap,
                    options.diode.up_softcap,
                );
                swiglus.push(sw);
                if let Some(pos_k) = sim.topk_indices[r].iter().position(|&e| e == target_e) {
                    hits += 1;
                    route_weights.push(sim.topk_weights[r][pos_k]);
                } else {
                    route_weights.push(0.0);
                }
            }
            let rate = (hits as f64) / (mat.nrows() as f64);
            Ok((rate, route_weights, swiglus))
        };

    let (bg_00_top8_rate, _, bg_swiglus) = eval_corner(&x_bg)?;
    let (half_10_top8_rate, _, half_10_swiglus) = eval_corner(&x_10)?;
    let (half_01_top8_rate, _, half_01_swiglus) = eval_corner(&x_01)?;
    let (and_11_top8_rate, and_11_route_weights, and_11_swiglus) = eval_corner(&x_11)?;

    let mean_and_11_swiglu =
        and_11_swiglus.iter().sum::<f64>() / (and_11_swiglus.len().max(1) as f64);
    let min_and_11_swiglu = and_11_swiglus.iter().copied().fold(f64::INFINITY, f64::min);
    let max_bg_00_abs_swiglu = bg_swiglus.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let max_half_10_abs_swiglu = half_10_swiglus
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let max_half_01_abs_swiglu = half_01_swiglus
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);

    let mut routed_mult_sum = 0.0_f64;
    let mut routed_cnt = 0usize;
    for (&rw, &sw) in and_11_route_weights.iter().zip(&and_11_swiglus) {
        if rw > 0.0 {
            routed_mult_sum += rw * sw;
            routed_cnt += 1;
        }
    }
    let mean_routed_mult = if routed_cnt > 0 {
        routed_mult_sum / (routed_cnt as f64)
    } else {
        0.0
    };
    if !mean_routed_mult.is_finite() || mean_routed_mult <= 1e-6 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::routed_swiglu",
            reason: format!(
                "non-positive routed (1, 1) activation multiplier ({mean_routed_mult:.6}, top8_rate={and_11_top8_rate:.3})"
            ),
        });
    }

    // 7. Hard-project `w_down` into `ker(unrelated_causal_reader_queries) ∩ ker(protected_unembed_rows)`
    //    (`AlphaEdit` `rtol = 1e-12`), enforce Kimi `BlockAttnRes` depth-antenna non-negativity
    //    `dot(target_consumer_antenna, post_conv_delta) >= 0.0`, precompensate `/ g_i`, and `1x32` MXFP8-polish:
    let mut guarded_coords: Vec<usize> = empirical_outlier_coords_for_dim(d).to_vec();
    let sconv_gains: Option<Vec<f64>> = sconv.map(|sc| {
        for c in sc.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
            if !guarded_coords.contains(&c) {
                guarded_coords.push(c);
            }
        }
        (0..d).map(|i| sc.cursor_gain_at(i)).collect()
    });

    let wu_vecs: Vec<Vec<f64>> = match protected_unembed_rows {
        Some(wu_mat) => (0..wu_mat.nrows())
            .map(|r| wu_mat.row(r).to_vec())
            .collect(),
        None => Vec::new(),
    };
    let mut protected_readout_rows: Vec<Vec<f64>> =
        Vec::with_capacity(unrelated_causal_reader_queries.len() + wu_vecs.len());
    protected_readout_rows.extend_from_slice(unrelated_causal_reader_queries);
    protected_readout_rows.extend_from_slice(&wu_vecs);

    let mut delta_projected = project_orthogonal_two_pass(
        readout_w_down,
        &protected_readout_rows,
        &guarded_coords,
        1e-12,
    )?;

    // Kimi `Attention Residuals` depth-antenna non-negativity (`w_target_consumer · v_write >= 0`):
    // perform Euclidean KKT half-space projection strictly inside `ker(protected_readout_rows ∪ e_{guarded_coords})`,
    // rejecting strictly anti-aligned readouts (`v_perp_a == 0`) rather than inverting `-v` into `+v`,
    // then add a small quantization cushion so 1x32 MXFP8 rounding cannot flip `0.0` negative.
    if let Some(ant) = target_consumer_antenna {
        let orig_null_delta = delta_projected.clone();
        let orig_null_norm = l2_norm(&orig_null_delta);
        let ant_in_null =
            project_orthogonal_two_pass(ant, &protected_readout_rows, &guarded_coords, 1e-12)?;
        let ant_null_norm = l2_norm(&ant_in_null);
        let cur_dot = dot_f64(ant, &delta_projected);
        if ant_null_norm > 1e-12 && orig_null_norm > 1e-12 {
            if cur_dot < 0.0 {
                let remove_neg = -cur_dot / (ant_null_norm * ant_null_norm);
                for (dj, &aj) in delta_projected.iter_mut().zip(&ant_in_null) {
                    *dj += remove_neg * aj;
                }
                if l2_norm(&delta_projected) <= 0.10 * orig_null_norm
                    || dot_f64(&delta_projected, &orig_null_delta) <= 0.0
                {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "compile_w0_two_port_and_alcove::target_consumer_antenna",
                        reason: "readout_w_down is anti-aligned with target_consumer_antenna inside AlphaEdit nullspace; refusing to invert readout sign"
                            .to_string(),
                    });
                }
            }
            let halfspace_norm = l2_norm(&delta_projected);
            let post_dot = dot_f64(ant, &delta_projected);
            let mxfp8_ant_cushion = if is_mxfp8_layer {
                0.03 * ant_null_norm * halfspace_norm
            } else {
                0.0
            };
            if post_dot < mxfp8_ant_cushion {
                let shift = (mxfp8_ant_cushion - post_dot) / (ant_null_norm * ant_null_norm);
                for (dj, &aj) in delta_projected.iter_mut().zip(&ant_in_null) {
                    *dj += shift * aj;
                }
            }
            delta_projected = project_orthogonal_two_pass(
                &delta_projected,
                &protected_readout_rows,
                &guarded_coords,
                1e-12,
            )?;
        } else if cur_dot < -1e-12 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_w0_two_port_and_alcove::target_consumer_antenna",
                reason: format!(
                    "target_consumer_antenna has negative projection ({cur_dot:.6}) and zero degree of freedom inside AlphaEdit nullspace"
                ),
            });
        }
    }

    let delta_unit = normalize_unit_vec(&delta_projected).ok_or_else(|| {
        InklingCompilerError::DegenerateReadout {
            context: "compile_w0_two_port_and_alcove::readout_w_down",
            reason: "readout_w_down vanished after outlier guard, AlphaEdit nullspace projection, and depth-antenna sign guard"
                .to_string(),
        }
    })?;

    let pre_mxfp8_post_conv_delta: Vec<f64> = delta_unit
        .iter()
        .map(|&v| v * target_readout_norm)
        .collect();
    let pre_mxfp8_unrelated_reader_leak_l2 = measure_exact_subspace_leak_l2(
        &pre_mxfp8_post_conv_delta,
        unrelated_causal_reader_queries,
    )?;
    let pre_mxfp8_protected_unembed_leak_l2 =
        measure_exact_subspace_leak_l2(&pre_mxfp8_post_conv_delta, &wu_vecs)?;

    let wd_scale = target_readout_norm / mean_routed_mult;
    let wd_precomp: Vec<f64> = (0..d)
        .map(|i| {
            if guarded_coords.contains(&i) {
                return 0.0;
            }
            match sconv_gains.as_deref() {
                Some(gains) => {
                    let g_i = gains[i];
                    if g_i.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                        0.0
                    } else {
                        (delta_unit[i] * wd_scale) / g_i
                    }
                }
                None => delta_unit[i] * wd_scale,
            }
        })
        .collect();

    let (w_down_f32, mxfp8_w2_code_updates) = if is_mxfp8_layer {
        let receipt = quantize_and_polish_mxfp8_w2(
            &[wd_precomp],
            sconv_gains.as_deref(),
            unrelated_causal_reader_queries,
            protected_unembed_rows,
            &guarded_coords,
            options.mxfp8_polish_sweeps,
        )?;
        let col = receipt
            .dequantized_w2_cols
            .into_iter()
            .next()
            .expect("single w2 slice");
        (col, receipt.code_updates)
    } else {
        (wd_precomp.iter().map(|&v| v as f32).collect(), 0usize)
    };

    let post_conv_step_unit_per_mult: Vec<f64> = (0..d)
        .map(|i| {
            let g_i = sconv_gains.as_deref().map_or(1.0, |g| g[i]);
            g_i * f64::from(w_down_f32[i])
        })
        .collect();
    let post_conv_col_norm = l2_norm(&post_conv_step_unit_per_mult);
    let mean_routed_and_11_readout_norm = mean_routed_mult * post_conv_col_norm;

    let target_antenna_dot = target_consumer_antenna
        .map(|ant| mean_routed_mult * dot_f64(ant, &post_conv_step_unit_per_mult));
    if let Some(ant_dot) = target_antenna_dot {
        if ant_dot < 0.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_w0_two_port_and_alcove::target_consumer_antenna_negative",
                reason: format!(
                    "post-MXFP8 routed readout dot(target_consumer_antenna, post_conv_delta) = {ant_dot:.6} < 0.0"
                ),
            });
        }
    }

    let max_abs_cos_against = |rows: &[Vec<f64>]| -> f64 {
        if post_conv_col_norm <= 1e-15 {
            return 0.0;
        }
        rows.iter()
            .filter_map(|q| {
                let qn = l2_norm(q);
                (qn > 1e-15).then(|| {
                    (dot_f64(q, &post_conv_step_unit_per_mult) / (qn * post_conv_col_norm)).abs()
                })
            })
            .fold(0.0_f64, f64::max)
    };
    let max_causal_reader_abs_cos = max_abs_cos_against(unrelated_causal_reader_queries);
    let max_protected_unembed_abs_cos = max_abs_cos_against(&wu_vecs);

    // 8. Certify the 4-corner AND truth table + depth-antenna sign guard:
    let swiglu_half_ceiling = MAX_W0_UNROUTED_HALF_STATE_SWIGLU_RATIO * mean_and_11_swiglu;
    let bias_window_ok =
        router_bias_f64 > -1.0 && router_bias_f64 < b_kth_untouched - options.router.eps_bg;
    let antenna_ok = target_antenna_dot.is_none_or(|d_ant| d_ant >= 0.0);
    let truth_table_certified = bias_window_ok
        && antenna_ok
        && bg_00_top8_rate == 0.0
        && half_10_top8_rate == 0.0
        && half_01_top8_rate == 0.0
        && and_11_top8_rate >= MIN_W0_AND_11_TOP8_RATE
        && mean_and_11_swiglu > 0.0
        && min_and_11_swiglu > 0.0
        && max_half_10_abs_swiglu <= swiglu_half_ceiling
        && max_half_01_abs_swiglu <= swiglu_half_ceiling;

    if !truth_table_certified {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_two_port_and_alcove::truth_table_audit",
            reason: format!(
                "L{}.e{} failed 4-corner 2-port AND certification (bg_00={bg_00_top8_rate:.3}, half_10={half_10_top8_rate:.3}, half_01={half_01_top8_rate:.3}, and_11={and_11_top8_rate:.3}, max_|swiglu_10|={max_half_10_abs_swiglu:.5}, max_|swiglu_01|={max_half_01_abs_swiglu:.5}, ceiling={swiglu_half_ceiling:.5}, bias={router_bias_f64:.4}, b_kth={b_kth_untouched:.4}, antenna_dot={target_antenna_dot:?})",
                layer_index.get(),
                expert_index.get()
            ),
        });
    }

    let spec = InklingDormantAlcoveSpec::single_slot(
        safetensors_surgeon::LayerIndex::new(layer_index.get()),
        safetensors_surgeon::ExpertIndex::try_new(expert_index.get()).expect("ExpertIndex < 255"),
        router_row_f32,
        router_bias_f64 as f32,
        w_gate_f32,
        w_up_f32,
        w_down_f32,
    );
    let audit = W0TwoPortAndTruthTableAudit {
        layer_index,
        expert_index,
        target,
        voronoi_receipt,
        pin_cosine,
        router_bias: router_bias_f64,
        b_kth_untouched,
        bg_00_top8_rate,
        half_10_top8_rate,
        half_01_top8_rate,
        and_11_top8_rate,
        mean_and_11_swiglu,
        min_and_11_swiglu,
        max_bg_00_abs_swiglu,
        max_half_10_abs_swiglu,
        max_half_01_abs_swiglu,
        mean_routed_and_11_readout_norm,
        pre_mxfp8_unrelated_reader_leak_l2,
        pre_mxfp8_protected_unembed_leak_l2,
        max_causal_reader_abs_cos,
        max_protected_unembed_abs_cos,
        target_antenna_dot,
        mxfp8_w2_code_updates,
        truth_table_certified,
    };
    Ok((spec, audit))
}

/// Decoupled vs. coupled attention-valve selection for [`compile_w0_direct_geodesic_head_antitilt`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum W0AttentionValveMode {
    /// Rotate only `sink_proj` rows (`o_gate_proj_rows` emitted empty), raising the attention
    /// denominator skip-logit on error/glare frames upstream of stored periscope KV without
    /// attenuating `o_proj.gate_proj`.
    SinkOnly,
    /// Rotate only `o_proj.gate_proj` rows (`sink_proj_rows` emitted empty), dimming high-`Tr(OV)`
    /// copy-parrot heads at output seams without shifting attention sink mass.
    OutputGateOnly,
    /// Rotate both `sink_proj` (toward `+u_tilt_hat`) and `o_proj.gate_proj` (toward `-u_tilt_hat`).
    #[default]
    CoupledBoth,
}

impl W0AttentionValveMode {
    #[inline]
    #[must_use]
    pub const fn rotates_sink(self) -> bool {
        matches!(self, Self::SinkOnly | Self::CoupledBoth)
    }

    #[inline]
    #[must_use]
    pub const fn rotates_output_gate(self) -> bool {
        matches!(self, Self::OutputGateOnly | Self::CoupledBoth)
    }
}

/// Options for [`compile_w0_direct_geodesic_head_antitilt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0DirectGeodesicAntitiltOptions {
    /// Target layer index (`0..24` for decoupled `SinkOnly` / `OutputGateOnly` crash & parrot valves
    /// such as `L02.h18` and `L07.h01`; restricted to [`SWA_EXIT_ANTITILT_LAYERS`] `{5, 11, 17, 23}`
    /// when `valve_mode == W0AttentionValveMode::CoupledBoth`).
    pub layer_index: usize,
    /// Attention head indices `h` (`0..num_heads`) whose `sink_proj` and/or `o_proj.gate_proj` rows are rotated.
    pub target_heads: Vec<usize>,
    /// Valve actuation regime (`SinkOnly`, `OutputGateOnly`, or `CoupledBoth`).
    #[serde(default)]
    pub valve_mode: W0AttentionValveMode,
    /// Geodesic rotation angle (`[1.5°, 3.1°]`) applied to `sink_proj` rows toward `+u_tilt_hat`.
    pub sink_angle_deg: f64,
    /// Geodesic rotation angle (`[1.5°, 3.1°]`) applied to `o_proj.gate_proj` rows toward `-u_tilt_hat`.
    pub o_gate_angle_deg: f64,
    /// Project rotated rows onto exact `nGPT` unit sphere $S^{d-1}(1.0)$ (`true` default per
    /// `Inkling-2-Mini` hardware datasheet; `false` preserves input row norm $\|w\|_2$).
    pub enforce_unit_sphere: bool,
}

/// Alias for [`W0DirectGeodesicAntitiltOptions`].
pub type W0DirectHeadAntitiltOptions = W0DirectGeodesicAntitiltOptions;

impl Default for W0DirectGeodesicAntitiltOptions {
    fn default() -> Self {
        Self {
            layer_index: 23,
            target_heads: L23_SELF_VENTRILOQUISM_COPY_HEADS.to_vec(),
            valve_mode: W0AttentionValveMode::CoupledBoth,
            sink_angle_deg: DEFAULT_L23_GEODESIC_ANGLE_DEG,
            o_gate_angle_deg: DEFAULT_L23_GEODESIC_ANGLE_DEG,
            enforce_unit_sphere: true,
        }
    }
}

/// Multi-layer (`{5, 11, 17, 23}`) zero-widening sparse attention row replacement on `sink_proj`
/// and/or `o_proj.gate_proj`, matching runtime `brakes.py` `"antitilts"` JSON serialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0LayerAttentionGeodesicPatchSpec {
    pub layer_index: usize,
    pub sink_proj_rows: BTreeMap<usize, Vec<f32>>,
    pub o_gate_proj_rows: BTreeMap<usize, Vec<f32>>,
}

impl W0LayerAttentionGeodesicPatchSpec {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sink_proj_rows.is_empty() && self.o_gate_proj_rows.is_empty()
    }

    #[must_use]
    pub fn into_surgeon_spec(self) -> L23AttentionGeodesicPatchSpec {
        L23AttentionGeodesicPatchSpec {
            layer_index: self.layer_index,
            sink_proj_rows: self.sink_proj_rows,
            o_gate_proj_rows: self.o_gate_proj_rows,
        }
    }
}

impl From<W0LayerAttentionGeodesicPatchSpec> for L23AttentionGeodesicPatchSpec {
    fn from(spec: W0LayerAttentionGeodesicPatchSpec) -> Self {
        spec.into_surgeon_spec()
    }
}

fn rotate_attention_row_geodesic_so_d(
    w_row: &[f64],
    tangent_dir: &[f64],
    theta_rad: f64,
    enforce_unit_sphere: bool,
) -> Result<(Vec<f32>, f64), InklingCompilerError> {
    let orig_norm = l2_norm(w_row);
    if orig_norm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compile_w0_direct_geodesic_head_antitilt::row_norm",
            reason: "near-zero attention row cannot undergo SO(d) geodesic rotation".to_string(),
        });
    }
    let target_norm = if enforce_unit_sphere { 1.0 } else { orig_norm };
    let w_hat: Vec<f64> = w_row.iter().map(|&v| v / orig_norm).collect();

    let p1 = dot_f64(tangent_dir, &w_hat);
    let mut t_perp: Vec<f64> = tangent_dir
        .iter()
        .zip(&w_hat)
        .map(|(&ti, &wi)| ti - p1 * wi)
        .collect();
    let p2 = dot_f64(&t_perp, &w_hat);
    for (ti, &wi) in t_perp.iter_mut().zip(&w_hat) {
        *ti -= p2 * wi;
    }

    let tangent =
        normalize_unit_vec(&t_perp).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_direct_geodesic_head_antitilt::tangent",
            reason: "target head row is collinear with tilt direction".to_string(),
        })?;
    let (ct, st) = (theta_rad.cos(), theta_rad.sin());
    let rotated_f64: Vec<f64> = w_hat
        .iter()
        .zip(&tangent)
        .map(|(&wi, &ti)| target_norm * (ct * wi + st * ti))
        .collect();

    let out_f32 = safetensors_surgeon::inkling::project_sphere_f64_to_f32(
        &rotated_f64,
        target_norm,
        "compile_w0_direct_geodesic_head_antitilt::rotated_row",
        0,
    )
    .map_err(|e| InklingCompilerError::DegenerateReadout {
        context: "compile_w0_direct_geodesic_head_antitilt::row_norm",
        reason: e.to_string(),
    })?;
    let final_norm = out_f32
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    let rel_drift = (final_norm - target_norm).abs() / target_norm.max(1e-12);
    Ok((out_f32, rel_drift))
}

/// Compile a multi-layer (`{5, 11, 17, 23}`) small-angle (`1.5°-3.1°`) geodesic $SO(d)$ rotation
/// across `sink_proj` (`[num_heads, d]`) and/or `o_proj.gate_proj` (`[num_heads * head_dim, d]`)
/// according to [`W0AttentionValveMode`], directly from a static `W_0`-decompiled glare/copy vector
/// `raw_tilt_direction` and background frame `x_bg` (`0.0` `QK` perturbation).
pub fn compile_w0_direct_geodesic_head_antitilt(
    sink_proj: &StateMatrix,
    o_gate_proj: &StateMatrix,
    raw_tilt_direction: &[f64],
    x_bg: &StateMatrix,
    protected_bg_dirs: &[Vec<f64>],
    options: &W0DirectGeodesicAntitiltOptions,
) -> Result<
    (
        W0LayerAttentionGeodesicPatchSpec,
        L23GeodesicAntitiltReceipt,
    ),
    InklingCompilerError,
> {
    if options.layer_index >= INKLING_NUM_LAYERS {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_direct_geodesic_head_antitilt::layer_index",
            reason: format!(
                "layer_index {} out of bounds 0..{INKLING_NUM_LAYERS}",
                options.layer_index
            ),
        });
    }
    if options.valve_mode == W0AttentionValveMode::CoupledBoth
        && !SWA_EXIT_ANTITILT_LAYERS.contains(&options.layer_index)
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_direct_geodesic_head_antitilt::layer_index",
            reason: format!(
                "CoupledBoth valve_mode requires layer_index {} in SWA_EXIT_ANTITILT_LAYERS ({:?}); use SinkOnly or OutputGateOnly on interior SWA layers 0..24",
                options.layer_index, SWA_EXIT_ANTITILT_LAYERS
            ),
        });
    }

    let d = sink_proj.hidden_dim();
    let num_heads = sink_proj.nrows();
    if d == 0 || x_bg.nrows() == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_w0_direct_geodesic_head_antitilt",
        });
    }
    if num_heads == 0 || o_gate_proj.nrows() == 0 || !o_gate_proj.nrows().is_multiple_of(num_heads)
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_direct_geodesic_head_antitilt::shape",
            reason: format!(
                "o_gate_proj rows ({}) must be a positive multiple of sink_proj num_heads ({num_heads})",
                o_gate_proj.nrows()
            ),
        });
    }
    if o_gate_proj.hidden_dim() != d || raw_tilt_direction.len() != d || x_bg.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_w0_direct_geodesic_head_antitilt::hidden_dim",
            expected: d,
            actual: o_gate_proj
                .hidden_dim()
                .min(raw_tilt_direction.len())
                .min(x_bg.hidden_dim()),
        });
    }
    if raw_tilt_direction.iter().any(|v| !v.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "compile_w0_direct_geodesic_head_antitilt::raw_tilt_direction",
        });
    }
    let checked_prot = normalize_checked_dirs(
        protected_bg_dirs,
        d,
        "compile_w0_direct_geodesic_head_antitilt::protected_bg_dirs",
    )?;

    if options.target_heads.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_w0_direct_geodesic_head_antitilt::target_heads",
        });
    }
    if options.valve_mode.rotates_sink()
        && (!options.sink_angle_deg.is_finite()
            || !(MIN_L23_GEODESIC_ANGLE_DEG..=MAX_L23_GEODESIC_ANGLE_DEG)
                .contains(&options.sink_angle_deg))
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_direct_geodesic_head_antitilt::angle",
            reason: format!(
                "sink_angle_deg={:.3} must lie in [{MIN_L23_GEODESIC_ANGLE_DEG:.1}°, {MAX_L23_GEODESIC_ANGLE_DEG:.1}°]",
                options.sink_angle_deg
            ),
        });
    }
    if options.valve_mode.rotates_output_gate()
        && (!options.o_gate_angle_deg.is_finite()
            || !(MIN_L23_GEODESIC_ANGLE_DEG..=MAX_L23_GEODESIC_ANGLE_DEG)
                .contains(&options.o_gate_angle_deg))
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_direct_geodesic_head_antitilt::angle",
            reason: format!(
                "o_gate_angle_deg={:.3} must lie in [{MIN_L23_GEODESIC_ANGLE_DEG:.1}°, {MAX_L23_GEODESIC_ANGLE_DEG:.1}°]",
                options.o_gate_angle_deg
            ),
        });
    }

    let mut target_heads = options.target_heads.clone();
    target_heads.sort_unstable();
    target_heads.dedup();
    if let Some(&oob) = target_heads.iter().find(|&&h| h >= num_heads) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_direct_geodesic_head_antitilt::target_heads",
            reason: format!("target head {oob} >= num_heads ({num_heads})"),
        });
    }
    let head_dim = o_gate_proj.nrows() / num_heads;

    let raw_unit = normalize_unit_vec(raw_tilt_direction).ok_or_else(|| {
        InklingCompilerError::DegenerateReadout {
            context: "compile_w0_direct_geodesic_head_antitilt::raw_tilt_direction",
            reason: "raw_tilt_direction has near-zero L2 norm".to_string(),
        }
    })?;

    // Orthogonalize against `x_bg.mean_row()` + explicit `protected_bg_dirs` ONLY (never full-rank
    // `x_bg`, which spans all of R^64 in miniature 128-expert fixtures), falling back cleanly:
    let bg_mean = x_bg.mean_row();
    let mut full_prot: Vec<Vec<f64>> = Vec::with_capacity(1 + checked_prot.len());
    if l2_norm(&bg_mean) > 1e-12 {
        full_prot.push(bg_mean.clone());
    }
    full_prot.extend(checked_prot);

    let u_tilt_hat = if !full_prot.is_empty() {
        let orth_all = project_orthogonal_two_pass(&raw_unit, &full_prot, &[], 1e-6)?;
        if l2_norm(&orth_all) >= 0.10 {
            normalize_unit_vec(&orth_all).unwrap_or_else(|| raw_unit.clone())
        } else if l2_norm(&bg_mean) > 1e-12 {
            let orth_mean = project_orthogonal_two_pass(&raw_unit, &[bg_mean], &[], 1e-6)?;
            if l2_norm(&orth_mean) >= 0.10 {
                normalize_unit_vec(&orth_mean).unwrap_or_else(|| raw_unit.clone())
            } else {
                raw_unit
            }
        } else {
            raw_unit
        }
    } else {
        raw_unit
    };
    let neg_u_tilt_hat: Vec<f64> = u_tilt_hat.iter().map(|&v| -v).collect();

    let mean_bg_l2 = {
        let sum_l2: f64 = (0..x_bg.nrows()).map(|r| l2_norm(x_bg.row(r))).sum();
        let avg = sum_l2 / (x_bg.nrows() as f64);
        if avg > 1e-12 { avg } else { (d as f64).sqrt() }
    };
    let tilt_probe: Vec<f64> = u_tilt_hat.iter().map(|&u| mean_bg_l2 * u).collect();

    let theta_sink = options.sink_angle_deg.to_radians();
    let theta_gate = options.o_gate_angle_deg.to_radians();

    let mut sink_proj_rows = BTreeMap::new();
    let mut o_gate_proj_rows = BTreeMap::new();
    let mut max_rel_drift = 0.0_f64;
    let mut sink_delta_sum = 0.0_f64;
    let mut gate_delta_sum = 0.0_f64;
    let mut gate_row_cnt = 0usize;
    let mut max_bg_abs_shift = 0.0_f64;

    for &h in &target_heads {
        if options.valve_mode.rotates_sink() {
            let w_sink_orig = sink_proj.row(h);
            let (w_sink_new, drift_s) = rotate_attention_row_geodesic_so_d(
                w_sink_orig,
                &u_tilt_hat,
                theta_sink,
                options.enforce_unit_sphere,
            )?;
            max_rel_drift = max_rel_drift.max(drift_s);
            let w_sink_new_f64: Vec<f64> = w_sink_new.iter().map(|&v| f64::from(v)).collect();
            sink_delta_sum +=
                dot_f64(&tilt_probe, &w_sink_new_f64) - dot_f64(&tilt_probe, w_sink_orig);
            for r_bg in 0..x_bg.nrows() {
                let xb = x_bg.row(r_bg);
                let shift = (dot_f64(xb, &w_sink_new_f64) - dot_f64(xb, w_sink_orig)).abs();
                max_bg_abs_shift = max_bg_abs_shift.max(shift);
            }
            sink_proj_rows.insert(h, w_sink_new);
        }

        if options.valve_mode.rotates_output_gate() {
            for c in 0..head_dim {
                let row_idx = h * head_dim + c;
                let w_gate_orig = o_gate_proj.row(row_idx);
                let (w_gate_new, drift_g) = rotate_attention_row_geodesic_so_d(
                    w_gate_orig,
                    &neg_u_tilt_hat,
                    theta_gate,
                    options.enforce_unit_sphere,
                )?;
                max_rel_drift = max_rel_drift.max(drift_g);
                let w_gate_new_f64: Vec<f64> = w_gate_new.iter().map(|&v| f64::from(v)).collect();
                gate_delta_sum +=
                    dot_f64(&tilt_probe, &w_gate_new_f64) - dot_f64(&tilt_probe, w_gate_orig);
                gate_row_cnt += 1;
                for r_bg in 0..x_bg.nrows() {
                    let xb = x_bg.row(r_bg);
                    let shift = (dot_f64(xb, &w_gate_new_f64) - dot_f64(xb, w_gate_orig)).abs();
                    max_bg_abs_shift = max_bg_abs_shift.max(shift);
                }
                o_gate_proj_rows.insert(row_idx, w_gate_new);
            }
        }
    }

    let spec = W0LayerAttentionGeodesicPatchSpec {
        layer_index: options.layer_index,
        sink_proj_rows,
        o_gate_proj_rows,
    };
    let receipt = L23GeodesicAntitiltReceipt {
        layer_index: options.layer_index,
        num_heads,
        head_dim,
        copy_heads: target_heads.clone(),
        sink_angle_deg: if options.valve_mode.rotates_sink() {
            options.sink_angle_deg
        } else {
            0.0
        },
        o_gate_angle_deg: if options.valve_mode.rotates_output_gate() {
            options.o_gate_angle_deg
        } else {
            0.0
        },
        mean_sink_tilt_logit_delta: if options.valve_mode.rotates_sink() {
            sink_delta_sum / (target_heads.len() as f64)
        } else {
            0.0
        },
        mean_o_gate_tilt_logit_delta: if options.valve_mode.rotates_output_gate() {
            gate_delta_sum / (gate_row_cnt.max(1) as f64)
        } else {
            0.0
        },
        max_bg_abs_logit_shift: max_bg_abs_shift,
        max_row_norm_rel_drift: max_rel_drift,
        qk_perturbation_l2: 0.0,
    };
    Ok((spec, receipt))
}

/// Options for [`compile_w0_jop_router_repoint`].
#[derive(Debug, Clone, PartialEq)]
pub struct W0JopRouterRepointOptions {
    pub voronoi: W0VoronoiFrameOptions,
    pub router: StaticRouterOptions,
    /// Total layer count upper bound (`24` on `Inkling-2-Mini`; permits all `L00..L23`).
    pub num_layers: usize,
    /// When `true` and `caller_trigger_dir` is distinct from `callee_calling_cone_dir` (`cos < 0.95`),
    /// enforce a spherical-cap `AND` router gate so neither `caller_only` nor `callee_only` opens Top-8.
    pub require_both_pins: bool,
    /// Project the compiled `router_row` onto `Inkling`'s `nGPT` unit hypersphere $S^{d-1}(1.0)$
    /// (`||mlp.gate.weight[e]||_2 == 1.0000`, `true` default) and re-calibrate `router_bias`
    /// against untouched Top-8 thresholds on `x_jop_pos` and `x_bg`.
    pub enforce_unit_router_sphere: bool,
    /// Optional compile-time ceiling on `base_router_bias[expert_index]` (e.g. `Some(-0.25)` to
    /// restrict JOP repointing to exiled deep-vault experts).
    pub max_base_bias: Option<f64>,
    /// Maximum permitted background Top-8 entry rate (`0.0` default).
    pub max_bg_top8_rate: f64,
    /// Number of deterministic rays synthesized on $S^{d-1}(\rho_l)$ for JOP conjunction verification.
    pub regime_ray_count: usize,
    /// Orthogonal spherical jitter amplitude around the JOP conjunction cone.
    pub regime_jitter_radius: f64,
    /// Reverse tilt applied to caller-only and callee-only half-states when `require_both_pins == true`.
    pub half_state_reverse_tilt: f64,
}

impl Default for W0JopRouterRepointOptions {
    fn default() -> Self {
        Self {
            voronoi: W0VoronoiFrameOptions::default(),
            router: StaticRouterOptions::quiet_alcove(),
            num_layers: INKLING_NUM_LAYERS,
            require_both_pins: true,
            enforce_unit_router_sphere: true,
            max_base_bias: None,
            max_bg_top8_rate: 0.0,
            regime_ray_count: 16,
            regime_jitter_radius: 0.08,
            half_state_reverse_tilt: 0.20,
        }
    }
}

/// Full-precision `BF16/FP32` MoE jump-table pointer patch (`mlp.gate.weight[expert_index]` and
/// `e_score_correction_bias[expert_index]`) across any layer `L00..L23`, leaving `4`-bit `NVFP4`
/// or `MXFP8` expert `.text` (`w13/w2`) completely untouched (`0` `.text` byte mutations).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0JopRouterRepointSpec {
    pub layer_index: LayerIndex,
    pub expert_index: ExpertIndex,
    pub router_row: Vec<f32>,
    pub router_bias: f32,
}

/// Verification and `Q(u)` calling-convention alignment receipt for [`compile_w0_jop_router_repoint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct W0JopRouterRepointAudit {
    pub layer_index: LayerIndex,
    pub expert_index: ExpertIndex,
    pub voronoi_receipt: W0VoronoiFrameReceipt,
    pub caller_callee_cos: f64,
    /// Euclidean L2 norm of the emitted `router_row` (`1.0000` when `enforce_unit_router_sphere == true`).
    pub patched_router_row_l2_norm: f64,
    /// Cosine similarity between the stock `base_router_weight[expert_index]` row and
    /// `callee_calling_cone_dir` (e.g. `v_max(Q(u))` from the quadratic interaction operator).
    pub orig_router_vs_calling_cone_cos: f64,
    /// Cosine similarity between the re-targeted `router_row` and `callee_calling_cone_dir`.
    pub patched_router_vs_calling_cone_cos: f64,
    /// Alignment delta `patched_router_vs_calling_cone_cos - orig_router_vs_calling_cone_cos`.
    pub router_alignment_gain: f64,
    /// Minimum cosine similarity between synthesized JOP trigger rays and `callee_calling_cone_dir` (`> 0.0`).
    pub callee_calling_cone_min_cos: f64,
    pub router_bias: f64,
    pub b_kth_untouched: f64,
    pub jop_trigger_top8_rate: f64,
    pub bg_top8_rate: f64,
    pub caller_only_top8_rate: Option<f64>,
    pub callee_only_top8_rate: Option<f64>,
    pub native_top8_bg_preservation_rate: f64,
    pub jop_certified: bool,
}

#[allow(clippy::too_many_arguments)]
fn project_and_recalibrate_unit_sphere_jop_router(
    raw_router_f32: &[f32],
    u_fg_unit: &[f64],
    fg_subspace_dirs: &[Vec<f64>],
    x_jop_pos: &StateMatrix,
    x_bg: &StateMatrix,
    opt_half_states: Option<&(StateMatrix, StateMatrix)>,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    patched_set: &BTreeSet<usize>,
    target_e: usize,
    router_options: &StaticRouterOptions,
) -> Result<(Vec<f32>, f64, f64), InklingCompilerError> {
    let d = x_jop_pos.hidden_dim();
    let e_cnt = base_router_weight.nrows();

    let mut untouched_biases = Vec::with_capacity(e_cnt);
    let mut untouched_rw_data = Vec::with_capacity(e_cnt * d);
    for idx in 0..e_cnt {
        if !patched_set.contains(&idx) {
            untouched_biases.push(base_router_bias[idx]);
            untouched_rw_data.extend_from_slice(base_router_weight.row(idx));
        }
    }
    let untouched_rw = StateMatrix::try_new(
        "unit_jop_untouched_rw",
        untouched_biases.len(),
        d,
        untouched_rw_data,
    )?;
    let b_kth_untouched = kth_largest(&untouched_biases, router_options.top_k);

    let tau_vec_on = |mat: &StateMatrix| -> Result<Vec<f64>, InklingCompilerError> {
        let sim = simulate_inkling_topk_router(
            mat,
            &untouched_rw,
            &untouched_biases,
            router_options.top_k,
            router_options.routed_scaling_factor,
        )?;
        Ok((0..mat.nrows())
            .map(|r| kth_largest(sim.selection_scores.row(r), router_options.top_k))
            .collect())
    };

    let tau_pos = tau_vec_on(x_jop_pos)?;
    let tau_bg = tau_vec_on(x_bg)?;
    let tau8_bg_min = tau_bg.iter().copied().fold(f64::INFINITY, f64::min);
    let opt_tau_half = match opt_half_states {
        Some((x_ca, x_ce)) => Some((tau_vec_on(x_ca)?, tau_vec_on(x_ce)?)),
        None => None,
    };

    let raw_f64: Vec<f64> = raw_router_f32.iter().map(|&v| f64::from(v)).collect();
    let w_perp_raw = project_orthogonal_two_pass(&raw_f64, fg_subspace_dirs, &[], 1e-12)?;
    let opt_w_perp_unit = normalize_unit_vec(&w_perp_raw);

    // Candidate unit directions on S^{d-1}(1.0): direct normalization of `raw_f64` plus a 33-angle
    // SO(2) geodesic sweep `cos(psi) * u_fg_unit + sin(psi) * w_perp_unit` balancing trigger recall
    // against background/half-state silence under the unit-norm `||w||_2 == 1.0` constraint:
    let mut unit_candidates: Vec<Vec<f64>> = Vec::with_capacity(34);
    if let Some(direct_u) = normalize_unit_vec(&raw_f64) {
        unit_candidates.push(direct_u);
    }
    if let Some(ref wp_u) = opt_w_perp_unit {
        for step in 0..=32 {
            let psi_deg = (step as f64) * (80.0 / 32.0);
            let psi = psi_deg.to_radians();
            let (cp, sp) = (psi.cos(), psi.sin());
            let dir: Vec<f64> = (0..d).map(|j| cp * u_fg_unit[j] + sp * wp_u[j]).collect();
            if let Some(u_dir) = normalize_unit_vec(&dir) {
                unit_candidates.push(u_dir);
            }
        }
    } else {
        unit_candidates.push(u_fg_unit.to_vec());
    }

    let upper_global = b_kth_untouched - router_options.eps_bg;
    let mut best_sol: Option<(Vec<f32>, f64, f64)> = None;

    for cand_f64 in &unit_candidates {
        let cand_f32 = safetensors_surgeon::inkling::project_sphere_f64_to_f32(
            cand_f64,
            1.0,
            "compile_w0_jop_router_repoint::unit_router_row",
            target_e,
        )
        .map_err(|e| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_jop_router_repoint::unit_router_row",
            reason: e.to_string(),
        })?;
        let w_eval: Vec<f64> = cand_f32.iter().map(|&v| f64::from(v)).collect();

        // Required bias lower bound for >= 90% (targeting 100% first) Top-8 recall on `x_jop_pos`:
        let mut pos_deficits: Vec<f64> = (0..x_jop_pos.nrows())
            .map(|r| tau_pos[r] - sigmoid_f64(dot_f64(x_jop_pos.row(r), &w_eval)))
            .collect();
        pos_deficits.sort_by(|a, b| a.total_cmp(b));
        let req_idx = ((x_jop_pos.nrows() as f64 * MIN_W0_AND_11_TOP8_RATE).ceil() as usize)
            .clamp(1, x_jop_pos.nrows())
            - 1;

        for &def_target in &[pos_deficits[x_jop_pos.nrows() - 1], pos_deficits[req_idx]] {
            let lower = (def_target + 1e-3).max(-1.0 + 1e-4);

            let max_z_bg = (0..x_bg.nrows())
                .map(|r| dot_f64(x_bg.row(r), &w_eval))
                .fold(f64::NEG_INFINITY, f64::max);
            let bg_row_cap = (0..x_bg.nrows())
                .map(|r| tau_bg[r] - sigmoid_f64(dot_f64(x_bg.row(r), &w_eval)))
                .fold(f64::INFINITY, f64::min);
            let bg_global_cap = tau8_bg_min - sigmoid_f64(max_z_bg);
            let mut upper = upper_global
                .min(bg_row_cap - 1e-3)
                .min(bg_global_cap - 1e-3);

            if let (Some((x_ca, x_ce)), Some((t_ca, t_ce))) =
                (opt_half_states, opt_tau_half.as_ref())
            {
                let ca_cap = (0..x_ca.nrows())
                    .map(|r| t_ca[r] - sigmoid_f64(dot_f64(x_ca.row(r), &w_eval)))
                    .fold(f64::INFINITY, f64::min);
                let ce_cap = (0..x_ce.nrows())
                    .map(|r| t_ce[r] - sigmoid_f64(dot_f64(x_ce.row(r), &w_eval)))
                    .fold(f64::INFINITY, f64::min);
                upper = upper.min(ca_cap - 1e-3).min(ce_cap - 1e-3);
            }

            if let Some(req_b) = router_options.requested_bias {
                if req_b > lower && req_b < upper {
                    let margin = (req_b - lower).min(upper - req_b);
                    if best_sol.as_ref().is_none_or(|&(_, _, bm)| margin > bm) {
                        best_sol = Some((cand_f32.clone(), req_b, margin));
                    }
                }
            } else if upper > lower + 1e-4 {
                let margin = upper - lower;
                let chosen_b = select_strict_open_window_bias(lower, upper);
                if best_sol.as_ref().is_none_or(|&(_, _, bm)| margin > bm) {
                    best_sol = Some((cand_f32.clone(), chosen_b, margin));
                }
                break;
            }
        }
    }

    let (unit_row_f32, unit_bias, _) =
        best_sol.ok_or_else(|| InklingCompilerError::InvalidSpec {
            context: "compile_w0_jop_router_repoint::unit_router_sphere",
            reason: "no unit-norm S^{d-1}(1.0) router direction opened a non-empty post-sigmoid bias window separating JOP trigger cone from background/half-states"
                .to_string(),
        })?;
    Ok((unit_row_f32, unit_bias, b_kth_untouched))
}

/// Compile a full-precision `BF16/FP32` JOP (Jump-Oriented Programming) MoE router jump-table
/// pointer update on any layer `L00..L23` (`layer_index < options.num_layers`), leaving packed
/// `4`-bit `NVFP4` (`L00..L19`) and `MXFP8` (`L20..L22`) `.text` weights (`w13/w2`) untouched.
///
/// `callee_calling_cone_dir` directly accepts `Some(v_max_q_u)` (the top eigenvector of Pearce et al.'s
/// bilinear interaction matrix $Q(u)$ when an intact `.text` gadget has a stale/misaligned router row)
/// or defaults to `base_router_weight.row(expert_index)` when `None`.
pub fn compile_w0_jop_router_repoint(
    layer_index: LayerIndex,
    expert_index: ExpertIndex,
    caller_trigger_dir: &[f64],
    callee_calling_cone_dir: Option<&[f64]>,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    options: &W0JopRouterRepointOptions,
) -> Result<(W0JopRouterRepointSpec, W0JopRouterRepointAudit), InklingCompilerError> {
    if options.num_layers == 0 || layer_index.get() >= options.num_layers {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_jop_router_repoint::layer_index",
            reason: format!(
                "layer_index {} out of bounds 0..{}",
                layer_index.get(),
                options.num_layers
            ),
        });
    }
    let d = base_router_weight.hidden_dim();
    let e_cnt = base_router_weight.nrows();
    if d == 0 || e_cnt == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_w0_jop_router_repoint::base_router",
        });
    }
    if base_router_bias.len() != e_cnt {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_w0_jop_router_repoint::base_router_bias",
            expected: e_cnt,
            actual: base_router_bias.len(),
        });
    }
    let target_e = expert_index.as_usize();
    if target_e >= e_cnt {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_jop_router_repoint::expert_index",
            reason: format!("expert_index {target_e} >= base_experts ({e_cnt})"),
        });
    }
    if !options.max_bg_top8_rate.is_finite()
        || !(0.0..1.0).contains(&options.max_bg_top8_rate)
        || !options.regime_jitter_radius.is_finite()
        || options.regime_jitter_radius < 0.0
        || !options.half_state_reverse_tilt.is_finite()
        || options.half_state_reverse_tilt < 0.0
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_jop_router_repoint::options",
            reason: "invalid JOP background ceiling, jitter radius, or reverse tilt".to_string(),
        });
    }
    if let Some(max_b) = options.max_base_bias {
        if !max_b.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "compile_w0_jop_router_repoint::max_base_bias",
            });
        }
        let actual_b = base_router_bias[target_e];
        if actual_b > max_b {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_w0_jop_router_repoint::live_expert_rejected",
                reason: format!(
                    "L{}.e{target_e} stock router bias {actual_b:.4} exceeds max_base_bias {max_b:.4}",
                    layer_index.get()
                ),
            });
        }
    }

    if caller_trigger_dir.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_w0_jop_router_repoint::caller_trigger_dir",
            expected: d,
            actual: caller_trigger_dir.len(),
        });
    }
    if caller_trigger_dir.iter().any(|v| !v.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "compile_w0_jop_router_repoint::caller_trigger_dir",
        });
    }
    let raw_callee = match callee_calling_cone_dir {
        Some(dir) => {
            if dir.len() != d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "compile_w0_jop_router_repoint::callee_calling_cone_dir",
                    expected: d,
                    actual: dir.len(),
                });
            }
            if dir.iter().any(|v| !v.is_finite()) {
                return Err(InklingCompilerError::NonFinite {
                    context: "compile_w0_jop_router_repoint::callee_calling_cone_dir",
                });
            }
            dir
        }
        None => base_router_weight.row(target_e),
    };

    let hat_caller = normalize_unit_vec(caller_trigger_dir).ok_or_else(|| {
        InklingCompilerError::DegenerateReadout {
            context: "compile_w0_jop_router_repoint::caller_trigger_dir",
            reason: "caller_trigger_dir has near-zero L2 norm".to_string(),
        }
    })?;
    let hat_callee =
        normalize_unit_vec(raw_callee).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_jop_router_repoint::callee_calling_cone_dir",
            reason: "callee_calling_cone_dir has near-zero L2 norm".to_string(),
        })?;

    let caller_callee_cos = dot_f64(&hat_caller, &hat_callee);
    if caller_callee_cos <= MIN_W0_TWO_PORT_PIN_COS {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_jop_router_repoint::anti_aligned_calling_convention",
            reason: format!(
                "cos(caller_trigger, callee_calling_cone) = {caller_callee_cos:.4} <= {MIN_W0_TWO_PORT_PIN_COS:.2}; incompatible calling convention would misfire or dead-zone NVFP4 .text"
            ),
        });
    }

    let orig_router_vs_calling_cone_cos = normalize_unit_vec(base_router_weight.row(target_e))
        .map_or(0.0, |orig_u| dot_f64(&orig_u, &hat_callee));

    let sum_cc: Vec<f64> = hat_caller
        .iter()
        .zip(&hat_callee)
        .map(|(&a, &b)| a + b)
        .collect();
    let hat_jop =
        normalize_unit_vec(&sum_cc).ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_w0_jop_router_repoint::conjunction_bisector",
            reason: "JOP conjunction bisector vanished".to_string(),
        })?;

    let patched_set = BTreeSet::from([target_e]);
    let protected_pos_dirs = vec![hat_caller.clone(), hat_callee.clone(), hat_jop.clone()];
    let mut voronoi_opts = options.voronoi.clone();
    voronoi_opts.top_k = options.router.top_k;
    voronoi_opts.routed_scaling_factor = options.router.routed_scaling_factor;
    let (x_bg, voronoi_receipt) = synthesize_w0_router_voronoi_frame(
        base_router_weight,
        base_router_bias,
        &patched_set,
        &protected_pos_dirs,
        &voronoi_opts,
    )?;
    let rho_l = voronoi_receipt.reference_input_l2_norm;
    let bg_mean = x_bg.mean_row();

    let jitter_count = 4.min(d.saturating_sub(4)).max(1);
    let jitter_axes = deterministic_orthogonal_jitter_axes(
        d,
        &[hat_caller.clone(), hat_callee.clone(), bg_mean],
        jitter_count,
    );

    let use_two_pin_cap = options.require_both_pins && caller_callee_cos < MAX_W0_TWO_PORT_PIN_COS;

    let (
        raw_router_row_f32,
        raw_router_bias_f64,
        raw_b_kth,
        x_jop_pos,
        opt_half_states,
        u_fg_cap,
        fg_dirs_all,
    ) = if use_two_pin_cap {
        let diff_cc: Vec<f64> = hat_caller
            .iter()
            .zip(&hat_callee)
            .map(|(&a, &b)| a - b)
            .collect();
        let hat_diff = normalize_unit_vec(&diff_cc).ok_or_else(|| {
            InklingCompilerError::DegenerateReadout {
                context: "compile_w0_jop_router_repoint::diff_axis",
                reason: "caller-callee difference vanished".to_string(),
            }
        })?;
        let caller_perp: Vec<f64> = hat_caller
            .iter()
            .zip(&hat_callee)
            .map(|(&a, &b)| a - caller_callee_cos * b)
            .collect();
        let callee_perp: Vec<f64> = hat_callee
            .iter()
            .zip(&hat_caller)
            .map(|(&b, &a)| b - caller_callee_cos * a)
            .collect();
        let hat_caller_perp = normalize_unit_vec(&caller_perp).unwrap();
        let hat_callee_perp = normalize_unit_vec(&callee_perp).unwrap();

        let c_caller_only_raw: Vec<f64> = hat_caller_perp
            .iter()
            .zip(&hat_callee)
            .map(|(&cp, &ce)| cp - options.half_state_reverse_tilt * ce)
            .collect();
        let c_callee_only_raw: Vec<f64> = hat_callee_perp
            .iter()
            .zip(&hat_caller)
            .map(|(&cep, &ca)| cep - options.half_state_reverse_tilt * ca)
            .collect();
        let c_caller_only = normalize_unit_vec(&c_caller_only_raw).unwrap();
        let c_callee_only = normalize_unit_vec(&c_callee_only_raw).unwrap();

        let x_caller_only = synthesize_spherical_regime_rays(
            "w0_jop_x_caller_only",
            &c_caller_only,
            &jitter_axes,
            None,
            options.regime_ray_count,
            options.regime_jitter_radius,
            rho_l,
        )?;
        let x_callee_only = synthesize_spherical_regime_rays(
            "w0_jop_x_callee_only",
            &c_callee_only,
            &jitter_axes,
            None,
            options.regime_ray_count,
            options.regime_jitter_radius,
            rho_l,
        )?;
        let x_pos = synthesize_spherical_regime_rays(
            "w0_jop_x_pos",
            &hat_jop,
            &jitter_axes,
            Some((&hat_diff, 0.04 * options.regime_jitter_radius.max(0.05))),
            options.regime_ray_count,
            options.regime_jitter_radius,
            rho_l,
        )?;

        let mu_ca = x_caller_only.mean_row();
        let mu_ce = x_callee_only.mean_row();
        let diff_delta = dot_f64(&mu_ca, &hat_diff) - dot_f64(&mu_ce, &hat_diff);
        let jop_delta = dot_f64(&mu_ca, &hat_jop) - dot_f64(&mu_ce, &hat_jop);
        let beta_sym = if diff_delta.abs() > 1e-9 {
            (-jop_delta / diff_delta).clamp(-0.65, 0.65)
        } else {
            0.0
        };
        let u_cap = normalize_unit_vec(
            &(0..d)
                .map(|j| hat_jop[j] + beta_sym * hat_diff[j])
                .collect::<Vec<_>>(),
        )
        .unwrap_or_else(|| hat_jop.clone());

        let mut fg_dirs = vec![hat_caller.clone(), hat_callee.clone()];
        fg_dirs.extend(jitter_axes);
        let (r_row, r_bias, b_kth) = solve_two_port_spherical_cap_router(
            &x_pos,
            &x_caller_only,
            &x_callee_only,
            &x_bg,
            &hat_jop,
            &hat_diff,
            &fg_dirs,
            base_router_weight,
            base_router_bias,
            &patched_set,
            &options.router,
        )?;
        (
            r_row,
            r_bias,
            b_kth,
            x_pos,
            Some((x_caller_only, x_callee_only)),
            u_cap,
            fg_dirs,
        )
    } else {
        let x_pos = synthesize_spherical_regime_rays(
            "w0_jop_x_pos_single_cone",
            &hat_jop,
            &jitter_axes,
            None,
            options.regime_ray_count,
            options.regime_jitter_radius,
            rho_l,
        )?;
        let mut fg_dirs = vec![hat_jop.clone()];
        fg_dirs.extend(jitter_axes);
        let (r_row, r_bias, b_kth) = compile_in_place_alcove_router_row(
            &x_pos,
            &x_bg,
            &[],
            base_router_weight,
            base_router_bias,
            &patched_set,
            &options.router,
        )?;
        (r_row, r_bias, b_kth, x_pos, None, hat_jop.clone(), fg_dirs)
    };

    let (router_row_f32, router_bias_f64, b_kth_untouched) = if options.enforce_unit_router_sphere {
        project_and_recalibrate_unit_sphere_jop_router(
            &raw_router_row_f32,
            &u_fg_cap,
            &fg_dirs_all,
            &x_jop_pos,
            &x_bg,
            opt_half_states.as_ref(),
            base_router_weight,
            base_router_bias,
            &patched_set,
            target_e,
            &options.router,
        )?
    } else {
        (raw_router_row_f32, raw_router_bias_f64, raw_b_kth)
    };

    let patched_row_f64: Vec<f64> = router_row_f32.iter().map(|&v| f64::from(v)).collect();
    let patched_router_row_l2_norm = l2_norm(&patched_row_f64);
    let patched_router_vs_calling_cone_cos =
        normalize_unit_vec(&patched_row_f64).map_or(0.0, |pu| dot_f64(&pu, &hat_callee));
    let router_alignment_gain =
        patched_router_vs_calling_cone_cos - orig_router_vs_calling_cone_cos;

    let callee_calling_cone_min_cos = (0..x_jop_pos.nrows())
        .map(|r| {
            let row = x_jop_pos.row(r);
            dot_f64(row, &hat_callee) / l2_norm(row).max(1e-12)
        })
        .fold(f64::INFINITY, f64::min);

    let mut patched_rw_data = base_router_weight.as_slice().to_vec();
    let mut patched_rb = base_router_bias.to_vec();
    patched_rw_data[target_e * d..(target_e + 1) * d].copy_from_slice(&patched_row_f64);
    patched_rb[target_e] = router_bias_f64;
    let patched_rw = StateMatrix::try_new("w0_jop_patched_rw", e_cnt, d, patched_rw_data)?;

    let stock_bg_sim = simulate_inkling_topk_router(
        &x_bg,
        base_router_weight,
        base_router_bias,
        options.router.top_k,
        options.router.routed_scaling_factor,
    )?;
    let patched_bg_sim = simulate_inkling_topk_router(
        &x_bg,
        &patched_rw,
        &patched_rb,
        options.router.top_k,
        options.router.routed_scaling_factor,
    )?;
    let mut preserved_slots = 0usize;
    let total_bg_slots = x_bg.nrows() * options.router.top_k;
    for r in 0..x_bg.nrows() {
        let stock_set: BTreeSet<usize> = stock_bg_sim.topk_indices[r].iter().copied().collect();
        for &pe in &patched_bg_sim.topk_indices[r] {
            if stock_set.contains(&pe) {
                preserved_slots += 1;
            }
        }
    }
    let native_top8_bg_preservation_rate =
        (preserved_slots as f64) / (total_bg_slots.max(1) as f64);

    let top8_rate_on = |mat: &StateMatrix| -> Result<f64, InklingCompilerError> {
        let sim = simulate_inkling_topk_router(
            mat,
            &patched_rw,
            &patched_rb,
            options.router.top_k,
            options.router.routed_scaling_factor,
        )?;
        let hits = sim
            .topk_indices
            .iter()
            .filter(|idxs| idxs.contains(&target_e))
            .count();
        Ok((hits as f64) / (mat.nrows() as f64))
    };

    let bg_top8_rate = (patched_bg_sim
        .topk_indices
        .iter()
        .filter(|idxs| idxs.contains(&target_e))
        .count() as f64)
        / (x_bg.nrows() as f64);
    let jop_trigger_top8_rate = top8_rate_on(&x_jop_pos)?;
    let (caller_only_top8_rate, callee_only_top8_rate) = match opt_half_states {
        Some((ref x_ca, ref x_ce)) => (Some(top8_rate_on(x_ca)?), Some(top8_rate_on(x_ce)?)),
        None => (None, None),
    };

    let half_states_ok = caller_only_top8_rate.is_none_or(|r| r == 0.0)
        && callee_only_top8_rate.is_none_or(|r| r == 0.0);
    let bias_ok =
        router_bias_f64 > -1.0 && router_bias_f64 < b_kth_untouched - options.router.eps_bg;
    let unit_norm_ok =
        !options.enforce_unit_router_sphere || (patched_router_row_l2_norm - 1.0).abs() < 1e-5;
    let jop_certified = bias_ok
        && unit_norm_ok
        && half_states_ok
        && bg_top8_rate <= options.max_bg_top8_rate
        && jop_trigger_top8_rate >= MIN_W0_AND_11_TOP8_RATE
        && callee_calling_cone_min_cos > 0.0;

    if !jop_certified {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_w0_jop_router_repoint::certification",
            reason: format!(
                "L{}.e{target_e} JOP router repoint failed certification (jop_rate={jop_trigger_top8_rate:.3}, bg_rate={bg_top8_rate:.3}, caller_only={caller_only_top8_rate:?}, callee_only={callee_only_top8_rate:?}, min_callee_cos={callee_calling_cone_min_cos:.4}, bias={router_bias_f64:.4}, b_kth={b_kth_untouched:.4}, row_norm={patched_router_row_l2_norm:.6})",
                layer_index.get()
            ),
        });
    }

    let spec = W0JopRouterRepointSpec {
        layer_index,
        expert_index,
        router_row: router_row_f32,
        router_bias: router_bias_f64 as f32,
    };
    let audit = W0JopRouterRepointAudit {
        layer_index,
        expert_index,
        voronoi_receipt,
        caller_callee_cos,
        patched_router_row_l2_norm,
        orig_router_vs_calling_cone_cos,
        patched_router_vs_calling_cone_cos,
        router_alignment_gain,
        callee_calling_cone_min_cos,
        router_bias: router_bias_f64,
        b_kth_untouched,
        jop_trigger_top8_rate,
        bg_top8_rate,
        caller_only_top8_rate,
        callee_only_top8_rate,
        native_top8_bg_preservation_rate,
        jop_certified,
    };
    Ok((spec, audit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::INKLING_NUM_EXPERTS;

    struct SplitMix64(u64);

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn randn(&mut self) -> f64 {
            let u1 = ((self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)))
                .clamp(1e-15, 1.0 - 1e-15);
            let u2 = ((self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)))
                .clamp(1e-15, 1.0 - 1e-15);
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }

        fn randn_vec(&mut self, len: usize, scale: f64) -> Vec<f64> {
            (0..len).map(|_| self.randn() * scale).collect()
        }

        fn unit_vec(&mut self, len: usize) -> Vec<f64> {
            normalize_unit_vec(&self.randn_vec(len, 1.0)).expect("unit_vec")
        }
    }

    fn synth_128_router_with_vaults(
        rng: &mut SplitMix64,
        d: usize,
        vault_indices: &[usize],
    ) -> (StateMatrix, Vec<f64>) {
        let e_cnt = INKLING_NUM_EXPERTS;
        let scale = 1.0 / (d as f64).sqrt();
        let mut rw_data = Vec::with_capacity(e_cnt * d);
        for _ in 0..e_cnt {
            rw_data.extend(rng.randn_vec(d, scale));
        }
        let rw = StateMatrix::try_new("synth_router_w", e_cnt, d, rw_data).expect("router_w");
        let mut rb: Vec<f64> = (0..e_cnt)
            .map(|e| -0.08 + 0.14 * ((e as f64) / (e_cnt as f64)))
            .collect();
        for &ve in vault_indices {
            rb[ve] = -0.42;
        }
        (rw, rb)
    }

    #[test]
    fn synthesize_w0_router_voronoi_frame_excludes_vaults_patched_and_positive_cones() {
        let d = 64usize;
        let mut rng = SplitMix64::new(0x51A7_1C00);
        let vaults = [3usize, 17, 44, 71, 99, 120];
        let (mut rw_mat, rb) = synth_128_router_with_vaults(&mut rng, d, &vaults);

        let pos_dir = rng.unit_vec(d);
        let mut rw_raw = rw_mat.as_slice().to_vec();
        rw_raw[10 * d..11 * d].copy_from_slice(&pos_dir);
        rw_mat = StateMatrix::try_new("rw_with_pos_cone", INKLING_NUM_EXPERTS, d, rw_raw).unwrap();

        let patched = BTreeSet::from([33usize]);
        let opts = W0VoronoiFrameOptions {
            reference_input_l2_norm: Some(12.0),
            ..W0VoronoiFrameOptions::default()
        };
        let (x_bg, receipt) = synthesize_w0_router_voronoi_frame(
            &rw_mat,
            &rb,
            &patched,
            std::slice::from_ref(&pos_dir),
            &opts,
        )
        .expect("voronoi frame");

        assert_eq!(receipt.total_experts, 128);
        assert_eq!(receipt.patched_excluded_count, 1);
        assert_eq!(receipt.excluded_vault_count, vaults.len());
        assert!(receipt.excluded_positive_cone_count >= 1);
        assert_eq!(
            receipt.active_cone_count
                + receipt.patched_excluded_count
                + receipt.excluded_vault_count
                + receipt.excluded_positive_cone_count,
            128
        );
        assert_eq!(x_bg.nrows(), receipt.synthesized_row_count);
        assert!(x_bg.nrows() > receipt.active_cone_count);
        assert!(receipt.tau8_bg_min > receipt.b_kth_untouched);

        for r in 0..x_bg.nrows() {
            let row = x_bg.row(r);
            assert!((l2_norm(row) - 12.0).abs() < 1e-9);
            let cos_pos = dot_f64(row, &pos_dir) / (l2_norm(row) * l2_norm(&pos_dir));
            assert!(
                cos_pos <= opts.max_positive_cone_cos + 1e-9,
                "row {r} leaked into positive cone: cos={cos_pos}"
            );
        }
    }

    #[test]
    fn compile_w0_two_port_and_alcove_certifies_truth_table_alphaedit_nullspace_and_depth_antenna()
    {
        for d in [64usize, 128usize] {
            let mut rng = SplitMix64::new(0xA4D0_0000 + d as u64);
            let vault_expert = 77usize;
            let (rw, rb) = synth_128_router_with_vaults(&mut rng, d, &[vault_expert, 91, 105]);

            let pin_gate = rng.unit_vec(d);
            let pin_up_raw = rng.unit_vec(d);
            let pin_up = gram_schmidt_two_pass(&pin_up_raw, std::slice::from_ref(&pin_gate))
                .expect("orthogonal pin_up");
            let readout = rng.unit_vec(d);

            // Deliberately supply a `target_consumer_antenna` that initially opposes `readout`
            // (plus an independent component) to verify KKT half-space enforcement (`dot >= 0.0`)
            // while holding `AlphaEdit` hard `0.0` nullspace leak on unrelated readers & W_U:
            let orth_ant =
                gram_schmidt_two_pass(&rng.unit_vec(d), std::slice::from_ref(&readout)).unwrap();
            let target_antenna: Vec<f64> = readout
                .iter()
                .zip(&orth_ant)
                .map(|(&r, &o)| -0.60 * r + 0.80 * o)
                .collect();
            assert!(dot_f64(&target_antenna, &readout) < -0.5);

            let mut w_conv0 = vec![0.25_f64; d];
            w_conv0[5] = -1.0 + 1e-5; // |g_5| < MIN_STATIC_SCONV_CURSOR_GAIN -> zero-locked!
            w_conv0[19] = -0.35;
            let sconv = ShortConvWeights::from_cursor_tap(w_conv0, None, 4).expect("sconv");

            let unrelated_readers: Vec<Vec<f64>> = (0..4).map(|_| rng.unit_vec(d)).collect();
            let wu_rows: Vec<Vec<f64>> = (0..4).map(|_| rng.unit_vec(d)).collect();
            let wu_mat = StateMatrix::from_rows("wu_prot", &wu_rows).expect("wu_mat");

            let opts = W0TwoPortAndOptions::default();

            // Case A: VerifiedQuiet (`L20.e33`) with depth-antenna guard & AlphaEdit hard nullspace:
            let (spec_quiet, audit_quiet) = compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L20Expert33),
                &pin_gate,
                &pin_up,
                &readout,
                1.75,
                &rw,
                &rb,
                Some(&sconv),
                &unrelated_readers,
                Some(&wu_mat),
                Some(&target_antenna),
                &opts,
            )
            .expect("compile quiet L20.e33 2-port AND");

            assert!(audit_quiet.truth_table_certified);
            assert_eq!(audit_quiet.bg_00_top8_rate, 0.0);
            assert_eq!(audit_quiet.half_10_top8_rate, 0.0);
            assert_eq!(audit_quiet.half_01_top8_rate, 0.0);
            assert!(audit_quiet.and_11_top8_rate >= 0.90);
            assert!(
                audit_quiet.max_half_10_abs_swiglu <= 0.05 * audit_quiet.mean_and_11_swiglu,
                "d={d} half_10 swiglu {} > 5% of {}",
                audit_quiet.max_half_10_abs_swiglu,
                audit_quiet.mean_and_11_swiglu
            );
            assert!(
                audit_quiet.max_half_01_abs_swiglu <= 0.05 * audit_quiet.mean_and_11_swiglu,
                "d={d} half_01 swiglu {} > 5% of {}",
                audit_quiet.max_half_01_abs_swiglu,
                audit_quiet.mean_and_11_swiglu
            );
            assert!((audit_quiet.mean_routed_and_11_readout_norm - 1.75).abs() < 0.12);

            // AlphaEdit hard `0.0` continuous nullspace leak + MXFP8 polished ceiling + depth antenna >= 0:
            assert!(
                audit_quiet.pre_mxfp8_unrelated_reader_leak_l2 < 1e-12,
                "AlphaEdit continuous reader leak must be exact 0: {}",
                audit_quiet.pre_mxfp8_unrelated_reader_leak_l2
            );
            assert!(
                audit_quiet.pre_mxfp8_protected_unembed_leak_l2 < 1e-12,
                "AlphaEdit continuous unembed leak must be exact 0: {}",
                audit_quiet.pre_mxfp8_protected_unembed_leak_l2
            );
            assert!(audit_quiet.max_causal_reader_abs_cos <= mxfp8_dequant_nullspace_tol(d) * 5.0);
            assert!(
                audit_quiet.target_antenna_dot.expect("antenna_dot") >= 0.0,
                "depth-antenna dot must be >= 0.0 after MXFP8 lowering"
            );

            let InklingAlcovePayload::SingleSlot {
                ref w_gate,
                ref w_up,
                ref w_down,
            } = spec_quiet.payload
            else {
                panic!("expected SingleSlot payload");
            };
            assert_eq!(
                w_down[5], 0.0,
                "near-singular ShortConv coord must be zero-locked"
            );
            assert_eq!(
                roundtrip_mxfp8_1x32_row_f32(w_gate, "test_wg").unwrap(),
                *w_gate
            );
            assert_eq!(
                roundtrip_mxfp8_1x32_row_f32(w_up, "test_wu").unwrap(),
                *w_up
            );

            // Case B: Species-A CertifiedDeepVault (`L21.e77`, stock bias `-0.42 <= -0.25`)
            let vault_target = W0AlcoveTarget::CertifiedDeepVault {
                layer_index: LayerIndex::new(21),
                expert_index: ExpertIndex::try_new(vault_expert as u8).unwrap(),
                max_base_bias: -0.30,
            };
            let (spec_vault, audit_vault) = compile_w0_two_port_and_alcove(
                vault_target,
                &pin_gate,
                &pin_up,
                &readout,
                1.25,
                &rw,
                &rb,
                Some(&sconv),
                &unrelated_readers,
                Some(&wu_mat),
                None,
                &opts,
            )
            .expect("compile Species-A vault L21.e77 2-port AND");
            assert_eq!(spec_vault.layer_index.get(), 21);
            assert_eq!(spec_vault.expert_index.get() as usize, vault_expert);
            assert!(audit_vault.truth_table_certified);
            assert_eq!(audit_vault.bg_00_top8_rate, 0.0);
            assert_eq!(audit_vault.half_10_top8_rate, 0.0);
            assert_eq!(audit_vault.half_01_top8_rate, 0.0);
            assert!(audit_vault.and_11_top8_rate >= 0.90);
        }
    }

    #[test]
    fn compile_w0_two_port_and_alcove_rejects_nvfp4_live_experts_l23_unaligned_dim_and_antiparallel_pins()
     {
        let d = 64usize;
        let mut rng = SplitMix64::new(0xBAD0_C0DE);
        let (rw, rb) = synth_128_router_with_vaults(&mut rng, d, &[77]);
        let g = rng.unit_vec(d);
        let u = gram_schmidt_two_pass(&rng.unit_vec(d), std::slice::from_ref(&g)).unwrap();
        let readout = rng.unit_vec(d);
        let opts = W0TwoPortAndOptions::default();

        // 1. Reject NVFP4 layer (< 20), including VerifiedQuietAlcove::L18Expert4:
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L18Expert4),
                &g,
                &u,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );

        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::CertifiedDeepVault {
                    layer_index: LayerIndex::new(19),
                    expert_index: ExpertIndex::try_new(77).unwrap(),
                    max_base_bias: -0.30,
                },
                &g,
                &u,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );

        // 2. Reject live expert (stock bias > -0.25) under CertifiedDeepVault:
        let live_expert = 12usize;
        assert!(rb[live_expert] > -0.25);
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::CertifiedDeepVault {
                    layer_index: LayerIndex::new(22),
                    expert_index: ExpertIndex::try_new(live_expert as u8).unwrap(),
                    max_base_bias: -0.25,
                },
                &g,
                &u,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );

        // 3. Reject CertifiedDeepVault with permissive max_base_bias > -0.25:
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::CertifiedDeepVault {
                    layer_index: LayerIndex::new(22),
                    expert_index: ExpertIndex::try_new(77).unwrap(),
                    max_base_bias: -0.10,
                },
                &g,
                &u,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );

        // 4. Reject L23 high-duty habitat:
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L23QuartetPremiseTapper4),
                &g,
                &u,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );

        // 5. Reject non-1x32-aligned hidden_size (e.g. d = 48) on MXFP8 Coda layers:
        let (rw48, rb48) = synth_128_router_with_vaults(&mut rng, 48, &[77]);
        let g48 = rng.unit_vec(48);
        let u48 = gram_schmidt_two_pass(&rng.unit_vec(48), std::slice::from_ref(&g48)).unwrap();
        let ro48 = rng.unit_vec(48);
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L20Expert33),
                &g48,
                &u48,
                &ro48,
                1.0,
                &rw48,
                &rb48,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );

        // 6. Reject degenerate anti-parallel pins (`cos <= -0.75`):
        let anti_u: Vec<f64> = g
            .iter()
            .zip(&u)
            .map(|(&gi, &ui)| -0.85 * gi + 0.5268 * ui)
            .collect();
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L21Expert8),
                &g,
                &anti_u,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .is_err()
        );
    }

    #[test]
    fn compile_w0_direct_geodesic_head_antitilt_supports_coupled_sink_only_and_output_gate_only_modes()
     {
        let d = 64usize;
        let num_heads = 24usize;
        let head_dim = 4usize;
        let mut rng = SplitMix64::new(0x5EA0_E717);
        let (rw, rb) = synth_128_router_with_vaults(&mut rng, d, &[40, 80]);
        let (x_bg, _) = synthesize_w0_router_voronoi_frame(
            &rw,
            &rb,
            &BTreeSet::new(),
            &[],
            &W0VoronoiFrameOptions::default(),
        )
        .expect("x_bg");
        assert!(x_bg.nrows() > d);
        assert!(W0DirectHeadAntitiltOptions::default().enforce_unit_sphere);

        let sink_rows_vec: Vec<Vec<f64>> = (0..num_heads)
            .map(|h| {
                let r = 0.85 + 0.05 * (h as f64);
                rng.unit_vec(d).into_iter().map(|v| v * r).collect()
            })
            .collect();
        let sink_proj = StateMatrix::from_rows("sink_proj", &sink_rows_vec).unwrap();

        let gate_rows_vec: Vec<Vec<f64>> = (0..(num_heads * head_dim))
            .map(|idx| {
                let r = 1.10 + 0.01 * ((idx % 11) as f64);
                rng.unit_vec(d).into_iter().map(|v| v * r).collect()
            })
            .collect();
        let o_gate_proj = StateMatrix::from_rows("o_gate_proj", &gate_rows_vec).unwrap();

        let raw_tilt = rng.unit_vec(d);
        let prot_dir = rng.unit_vec(d);

        for layer_idx in SWA_EXIT_ANTITILT_LAYERS {
            let opts = W0DirectGeodesicAntitiltOptions {
                layer_index: layer_idx,
                target_heads: vec![1, 3, 9, 13],
                valve_mode: W0AttentionValveMode::CoupledBoth,
                sink_angle_deg: 2.4,
                o_gate_angle_deg: 2.1,
                ..W0DirectGeodesicAntitiltOptions::default()
            };
            let (spec, receipt) = compile_w0_direct_geodesic_head_antitilt(
                &sink_proj,
                &o_gate_proj,
                &raw_tilt,
                &x_bg,
                std::slice::from_ref(&prot_dir),
                &opts,
            )
            .expect("coupled geodesic antitilt");

            assert_eq!(spec.layer_index, layer_idx);
            assert_eq!(receipt.layer_index, layer_idx);
            assert_eq!(spec.sink_proj_rows.len(), 4);
            assert_eq!(spec.o_gate_proj_rows.len(), 4 * head_dim);
            assert_eq!(receipt.qk_perturbation_l2, 0.0);
            assert!(receipt.mean_sink_tilt_logit_delta > 0.0);
            assert!(receipt.mean_o_gate_tilt_logit_delta < 0.0);
            assert!(receipt.max_row_norm_rel_drift < 1e-6);
            for row in spec.sink_proj_rows.values() {
                let nrm: f64 = row
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    (nrm - 1.0).abs() < 1e-5,
                    "nGPT unit sink_proj norm drift: {nrm}"
                );
            }

            let json_val = serde_json::to_value(&spec).expect("json serialize");
            assert_eq!(json_val["layer_index"], layer_idx);
            assert!(json_val["sink_proj_rows"]["1"].is_array());
            assert!(json_val["o_gate_proj_rows"][(9 * head_dim).to_string()].is_array());
        }

        // Decoupled `SinkOnly` mode on interior Prelude SWA layer `L02.h18` and `L07.h01`:
        let l02_sink_opts = W0DirectGeodesicAntitiltOptions {
            layer_index: 2,
            target_heads: vec![18],
            valve_mode: W0AttentionValveMode::SinkOnly,
            sink_angle_deg: 2.5,
            o_gate_angle_deg: 0.0,
            ..W0DirectGeodesicAntitiltOptions::default()
        };
        let (l02_spec, l02_rec) = compile_w0_direct_geodesic_head_antitilt(
            &sink_proj,
            &o_gate_proj,
            &raw_tilt,
            &x_bg,
            &[],
            &l02_sink_opts,
        )
        .expect("SinkOnly L02.h18 crash valve");
        assert_eq!(l02_spec.layer_index, 2);
        assert_eq!(l02_spec.sink_proj_rows.len(), 1);
        assert!(l02_spec.sink_proj_rows.contains_key(&18));
        assert!(l02_spec.o_gate_proj_rows.is_empty());
        assert!(l02_rec.mean_sink_tilt_logit_delta > 0.0);
        assert_eq!(l02_rec.mean_o_gate_tilt_logit_delta, 0.0);
        let l02_h18_norm: f64 = l02_spec.sink_proj_rows[&18]
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((l02_h18_norm - 1.0).abs() < 1e-5);

        // Decoupled `OutputGateOnly` mode on interior Core-Loop SWA layer `L07.h01` (`sink_proj_rows` empty):
        let gate_only_opts = W0DirectGeodesicAntitiltOptions {
            layer_index: 7,
            target_heads: vec![1],
            valve_mode: W0AttentionValveMode::OutputGateOnly,
            sink_angle_deg: 0.0,
            o_gate_angle_deg: 2.2,
            ..W0DirectGeodesicAntitiltOptions::default()
        };
        let (gate_spec, gate_rec) = compile_w0_direct_geodesic_head_antitilt(
            &sink_proj,
            &o_gate_proj,
            &raw_tilt,
            &x_bg,
            &[],
            &gate_only_opts,
        )
        .expect("OutputGateOnly L07.h01");
        assert_eq!(gate_spec.layer_index, 7);
        assert!(gate_spec.sink_proj_rows.is_empty());
        assert_eq!(gate_spec.o_gate_proj_rows.len(), head_dim);
        assert_eq!(gate_rec.mean_sink_tilt_logit_delta, 0.0);
        assert!(gate_rec.mean_o_gate_tilt_logit_delta < 0.0);

        // `CoupledBoth` still rejects non-SWA-exit layers, and all modes reject `layer_index >= 24`:
        for bad_layer in [0usize, 2, 6, 7, 12, 20, 22, 24] {
            let bad_opts = W0DirectGeodesicAntitiltOptions {
                layer_index: bad_layer,
                ..W0DirectGeodesicAntitiltOptions::default()
            };
            assert!(
                compile_w0_direct_geodesic_head_antitilt(
                    &sink_proj,
                    &o_gate_proj,
                    &raw_tilt,
                    &x_bg,
                    &[],
                    &bad_opts,
                )
                .is_err()
            );
        }
        assert!(
            compile_w0_direct_geodesic_head_antitilt(
                &sink_proj,
                &o_gate_proj,
                &raw_tilt,
                &x_bg,
                &[],
                &W0DirectGeodesicAntitiltOptions {
                    layer_index: 24,
                    valve_mode: W0AttentionValveMode::SinkOnly,
                    ..W0DirectGeodesicAntitiltOptions::default()
                },
            )
            .is_err()
        );
    }

    #[test]
    fn compile_w0_jop_router_repoint_reaims_misaligned_nvfp4_core_loop_expert_onto_q_u_eigenvector()
    {
        let d = 64usize;
        let mut rng = SplitMix64::new(0x40F0_1176);
        let target_e = 76usize;
        let (mut rw, rb) = synth_128_router_with_vaults(&mut rng, d, &[target_e, 99]);

        // Simulate an intact NVFP4 L11.e76 `.text` gadget whose Pearce `Q(u)` principal eigenvector
        // `v_max_q_u` is badly misaligned (`cos < 0`) with its stale stock router row:
        let v_max_q_u = rng.unit_vec(d);
        let orth_stale =
            gram_schmidt_two_pass(&rng.unit_vec(d), std::slice::from_ref(&v_max_q_u)).unwrap();
        let stale_router_row: Vec<f64> = v_max_q_u
            .iter()
            .zip(&orth_stale)
            .map(|(&q, &o)| (-0.55 * q + 0.835 * o) / (d as f64).sqrt())
            .collect();
        let mut rw_raw = rw.as_slice().to_vec();
        rw_raw[target_e * d..(target_e + 1) * d].copy_from_slice(&stale_router_row);
        rw = StateMatrix::try_new("rw_stale_l11", INKLING_NUM_EXPERTS, d, rw_raw).unwrap();

        let caller_trigger =
            gram_schmidt_two_pass(&rng.unit_vec(d), std::slice::from_ref(&v_max_q_u)).unwrap();

        // Core loop layer L11 (`is_nvfp4_expert_layer(11) == true`) MUST succeed with 0 `.text` touch!
        let (jop_spec, jop_audit) = compile_w0_jop_router_repoint(
            LayerIndex::new(11),
            ExpertIndex::try_new(target_e as u8).unwrap(),
            &caller_trigger,
            Some(&v_max_q_u),
            &rw,
            &rb,
            &W0JopRouterRepointOptions::default(),
        )
        .expect("JOP router repoint on L11.e76");

        assert_eq!(jop_spec.layer_index.get(), 11);
        assert_eq!(jop_spec.expert_index.get() as usize, target_e);
        assert_eq!(jop_spec.router_row.len(), d);
        assert!(jop_audit.jop_certified);
        assert!(
            (jop_audit.patched_router_row_l2_norm - 1.0).abs() < 1e-5,
            "expected nGPT unit router row norm 1.0000, got {}",
            jop_audit.patched_router_row_l2_norm
        );
        assert_eq!(jop_audit.bg_top8_rate, 0.0);
        assert_eq!(jop_audit.caller_only_top8_rate, Some(0.0));
        assert_eq!(jop_audit.callee_only_top8_rate, Some(0.0));
        assert!(jop_audit.jop_trigger_top8_rate >= 0.90);
        assert!(jop_audit.callee_calling_cone_min_cos > 0.0);
        assert!(jop_audit.orig_router_vs_calling_cone_cos < -0.50);
        assert!(jop_audit.patched_router_vs_calling_cone_cos > 0.0);
        assert!(
            jop_audit.router_alignment_gain > 0.55,
            "expected substantial router alignment gain onto Q(u) eigenvector, got {}",
            jop_audit.router_alignment_gain
        );
        assert!(jop_audit.native_top8_bg_preservation_rate >= 0.99);
    }

    #[test]
    fn adversarial_oblique_pins_anti_aligned_antenna_and_codirectional_jop_boundaries() {
        let d = 64usize;
        let mut rng = SplitMix64::new(0xAD7E_55A1);
        let (rw, rb) = synth_128_router_with_vaults(&mut rng, d, &[19, 88]);
        let g = rng.unit_vec(d);
        let orth = gram_schmidt_two_pass(&rng.unit_vec(d), std::slice::from_ref(&g)).unwrap();
        let readout = rng.unit_vec(d);
        let opts = W0TwoPortAndOptions::default();

        // 1. Oblique pins (`cos = -0.45` and `cos = +0.60`) both certify 4-corner AND truth table:
        for target_cos in [-0.45_f64, 0.60_f64] {
            let sin_part = (1.0 - target_cos * target_cos).sqrt();
            let u_oblique: Vec<f64> = g
                .iter()
                .zip(&orth)
                .map(|(&gi, &oi)| target_cos * gi + sin_part * oi)
                .collect();
            let (_, audit) = compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L22Expert113),
                &g,
                &u_oblique,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                None,
                &opts,
            )
            .expect("oblique 2-port AND");
            assert!(audit.truth_table_certified);
            assert!((audit.pin_cosine - target_cos).abs() < 1e-6);
        }

        // 2. Strictly anti-aligned `target_consumer_antenna == -readout` must be rejected
        //    rather than silently inverting `-readout` into `+readout`:
        let anti_antenna: Vec<f64> = readout.iter().map(|&v| -v).collect();
        assert!(
            compile_w0_two_port_and_alcove(
                W0AlcoveTarget::VerifiedQuiet(VerifiedQuietAlcove::L21Expert8),
                &g,
                &orth,
                &readout,
                1.0,
                &rw,
                &rb,
                None,
                &[],
                None,
                Some(&anti_antenna),
                &opts,
            )
            .is_err()
        );

        // 3. Co-directional JOP (`callee_calling_cone_dir: None`, defaulting to native router cone)
        //    on Prelude L00 and Coda L23, plus `max_base_bias` guard rejection on live experts:
        let native_cone_19 = rw.row(19).to_vec();
        let (_, jop_l0) = compile_w0_jop_router_repoint(
            LayerIndex::new(0),
            ExpertIndex::try_new(19).unwrap(),
            &native_cone_19,
            None,
            &rw,
            &rb,
            &W0JopRouterRepointOptions {
                max_base_bias: Some(-0.25),
                ..W0JopRouterRepointOptions::default()
            },
        )
        .expect("co-directional JOP on L00.e19");
        assert!(jop_l0.jop_certified);
        assert_eq!(jop_l0.bg_top8_rate, 0.0);
        assert!(jop_l0.jop_trigger_top8_rate >= 0.90);

        // Live expert e5 (bias > -0.25) rejected when `max_base_bias: Some(-0.25)`:
        assert!(
            compile_w0_jop_router_repoint(
                LayerIndex::new(0),
                ExpertIndex::try_new(5).unwrap(),
                &g,
                None,
                &rw,
                &rb,
                &W0JopRouterRepointOptions {
                    max_base_bias: Some(-0.25),
                    ..W0JopRouterRepointOptions::default()
                },
            )
            .is_err()
        );
    }
}
