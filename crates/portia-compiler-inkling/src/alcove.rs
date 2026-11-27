//! Globally quiet native MoE alcove compiler (`UPSTREAM_QUIET_ALCOVES`: `L20.e33`, `L21.e8`,
//! `L22.e113`, `L18.{e4, e78}`, plus explicit `L23.{4, 39, 56, 122}` Law-7 Biorthogonal Quartet)
//! and `CW-2/CW-3` geodesic `L23` copy-head anti-tilt (`L23.self_attn.sink_proj` + `o_proj.gate_proj`)
//! with zero-widening in-place `.safetensors` export (`CLEAN_WINS_LEDGER.md`, `Plates 36–41`).

use super::jacobian::{
    collect_causal_downstream_queries, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, sigmoid_f64, softcapped_swiglu, InklingReaderQueryBank,
    ShortConvWeights, MIN_STATIC_SCONV_CURSOR_GAIN,
};
use super::router_and_diode::{
    effective_bg_logit_ceiling_against_tau8, kth_largest, select_strict_open_window_bias,
    simulate_inkling_topk_router, slice_rows, solve_shrinkage_fisher_gate, solve_up_vector,
    split_spherical_subcones, DeadlockedRouterBiasError, DiodeTargets, RouterSlotDisposition,
    StaticRouterOptions, QUIET_ALCOVE_BG_LOGIT_CEILING,
};
use super::{InklingCompilerError, EMPIRICAL_OUTLIER_COORDS, INKLING_MOE_INTERMEDIATE_SIZE};
use portia_numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use portia_arch::wire::WireVocabChannelPatchJson;
use portia_core::{ExpertIndex, LayerIndex, LoopSiteCoord};
pub use safetensors_surgeon::inkling::{
    verify_modula_vocab_patch_norms, AlcoveRouterBiasGate, InklingAlcovePatchPlan,
    InklingAlcovePayload, InklingDormantAlcoveSpec, L23AttentionGeodesicPatchSpec,
    VerifiedQuietAlcove, L23_LAW7_QUARTET_ALCOVES, UPSTREAM_QUIET_ALCOVES,
};
use safetensors_surgeon::VocabRowPatchSpec;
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
/// default behavioral alcove compilation uses [`DEFAULT_BEHAVIORAL_QUIET_ALCOVES`] (`UPSTREAM_QUIET_ALCOVES`).
pub const L23_LAW7_QUARTET_EXPERT_INDICES: [ExpertIndex; 4] = [
    const_core_expert(4),
    const_core_expert(39),
    const_core_expert(56),
    const_core_expert(122),
];

/// Default globally quiet behavioral alcoves (`L20.e33`, `L21.e8`, `L18.e4`, `L18.e78`, `L22.e113` —
/// `0.0%-2.2%` duty across all 10 human & coding habitats, `Plate 38A`).
pub const DEFAULT_BEHAVIORAL_QUIET_ALCOVES: [VerifiedQuietAlcove; 5] = UPSTREAM_QUIET_ALCOVES;

/// `L23` Self-Ventriloquism copy heads (`{H1, H3, H9, H12, H13}`) suppressed via small-angle (`1.5°-3.1°`)
/// geodesic $SO(d)$ rotation across `sink_proj` and `o_proj.gate_proj` (`CW-2/CW-3`).
pub const L23_SELF_VENTRILOQUISM_COPY_HEADS: [usize; 5] = [1, 3, 9, 12, 13];

/// Minimum geodesic anti-tilt rotation angle in degrees (`1.5°`).
pub const MIN_L23_GEODESIC_ANGLE_DEG: f64 = 1.5;

/// Maximum geodesic anti-tilt rotation angle in degrees (`3.1°`).
pub const MAX_L23_GEODESIC_ANGLE_DEG: f64 = 3.1;

/// Default geodesic anti-tilt rotation angle in degrees (`2.25°` inside `[1.5°, 3.1°]`).
pub const DEFAULT_L23_GEODESIC_ANGLE_DEG: f64 = 2.25;

/// `Plate 38A` ecological habitat guard preventing accidental overwrites of high-duty `L23`
/// Warm-Conversation / Literary experts (`L23.{4, 39, 56, 122}` fire `40%-91%` in human prose).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlcoveHabitatPolicy {
    /// Permit only verified upstream quiet alcoves (`L18.{4, 78}`, `L20.e33`, `L21.e8`, `L22.e113`).
    #[default]
    UpstreamQuietOnly,
    /// Explicitly opt in to `L23.{4, 39, 56, 122}` in-place alcove replacement.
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

#[allow(clippy::too_many_arguments)]
fn compile_in_place_alcove_router_row(
    x_pos: &StateMatrix,
    x_bg: &StateMatrix,
    neg_blocks: &[&StateMatrix],
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    patched_set: &BTreeSet<usize>,
    options: &StaticRouterOptions,
) -> Result<(Vec<f32>, f64, f64), InklingCompilerError> {
    let e_cnt = base_router_weight.nrows();
    let untouched_biases: Vec<f64> = base_router_bias
        .iter()
        .enumerate()
        .filter(|(idx, _)| !patched_set.contains(idx))
        .map(|(_, &b)| b)
        .collect();
    if options.top_k == 0 || untouched_biases.len() < options.top_k {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_in_place_alcove_router_row",
            reason: format!(
                "layer with {e_cnt} experts and {} patched alcoves leaves {} untouched experts (< top_k={})",
                patched_set.len(),
                untouched_biases.len(),
                options.top_k
            ),
        });
    }
    let b_kth_untouched = kth_largest(&untouched_biases, options.top_k);

    // Measure `tau8_pos_max` against the untouched native experts so our bias guarantees Top-K entry:
    let mut untouched_rw_data = Vec::with_capacity(untouched_biases.len() * x_pos.hidden_dim());
    for idx in 0..e_cnt {
        if !patched_set.contains(&idx) {
            untouched_rw_data.extend_from_slice(base_router_weight.row(idx));
        }
    }
    let untouched_rw = StateMatrix::try_new(
        "untouched_router_w",
        untouched_biases.len(),
        x_pos.hidden_dim(),
        untouched_rw_data,
    )?;
    let sim_pos = simulate_inkling_topk_router(
        x_pos,
        &untouched_rw,
        &untouched_biases,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let sim_bg = simulate_inkling_topk_router(
        x_bg,
        &untouched_rw,
        &untouched_biases,
        options.top_k,
        options.routed_scaling_factor,
    )?;
    let tau8_pos_max = (0..x_pos.nrows())
        .map(|r| kth_largest(sim_pos.selection_scores.row(r), options.top_k))
        .fold(f64::NEG_INFINITY, f64::max);
    let tau8_bg_min = (0..x_bg.nrows())
        .map(|r| kth_largest(sim_bg.selection_scores.row(r), options.top_k))
        .fold(f64::INFINITY, f64::min);

    let upper = b_kth_untouched - options.eps_bg;
    let lower = (tau8_pos_max - 1.0 + 1e-3).max(-1.0 + 1e-4);
    let bias_val = if let Some(req_b) = options.requested_bias {
        if !req_b.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "compile_in_place_alcove_router_row::requested_bias",
            });
        }
        if req_b <= -1.0 || req_b <= tau8_pos_max - 1.0 {
            return Err(DeadlockedRouterBiasError {
                candidate_bias: req_b,
                b_kth: b_kth_untouched,
                lower_bound: tau8_pos_max - 1.0,
                upper_bound: upper,
                reason: format!(
                    "alcove router_bias={req_b:.4} deadlocks below post-sigmoid top-{} window",
                    options.top_k
                ),
            }
            .into());
        }
        if req_b >= upper {
            return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
                candidate_bias: req_b,
                upper_bound: upper,
                reason: format!(
                    "alcove router_bias={req_b:.5} >= untouched b_({}) - eps_bg ({upper:.5})",
                    options.top_k
                ),
            });
        }
        req_b
    } else {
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
        select_strict_open_window_bias(lower, upper)
    };

    let eff_bg_ceiling = effective_bg_logit_ceiling_against_tau8(
        options.bg_logit_ceiling,
        options.disposition,
        bias_val,
        tau8_bg_min,
    )?;

    let mut all_negs: Vec<&StateMatrix> = Vec::with_capacity(1 + neg_blocks.len());
    all_negs.push(x_bg);
    all_negs.extend_from_slice(neg_blocks);

    let w_row_f64 = solve_shrinkage_fisher_gate(
        x_pos,
        &all_negs,
        options.pos_logit_target,
        eff_bg_ceiling,
        Some(options.pos_logit_target),
        4.8,
        3.5,
        2.0,
        None,
    )?;
    let w_row_f32: Vec<f32> = w_row_f64.into_iter().map(|v| v as f32).collect();
    let w_row_q: Vec<f64> = w_row_f32.iter().map(|&v| f64::from(v)).collect();
    let max_z_bg = (0..x_bg.nrows())
        .map(|r| dot_f64(x_bg.row(r), &w_row_q))
        .fold(f64::NEG_INFINITY, f64::max);
    if max_z_bg > QUIET_ALCOVE_BG_LOGIT_CEILING + 1e-3
        || sigmoid_f64(max_z_bg) + bias_val >= tau8_bg_min
    {
        return Err(InklingCompilerError::RouterBiasExceedsBackgroundCeiling {
            candidate_bias: max_z_bg,
            upper_bound: QUIET_ALCOVE_BG_LOGIT_CEILING,
            reason: format!(
                "alcove z_router(x_bg)={max_z_bg:.4} violates <= -4.5 or exceeds untouched tau8_bg_min={tau8_bg_min:.5}"
            ),
        });
    }
    Ok((w_row_f32, bias_val, b_kth_untouched))
}

/// Compile `1..=M` native MoE alcoves on `layer_index` with **Law-7 Biorthogonal Decoupling**:
/// 1. Every room's post-sigmoid `Inkling2LoopTopKRouter` row and bias ($b < b_{(8),\text{untouched}} - \varepsilon_{\text{bg}}$)
///    explicitly suppresses all `M - 1` sibling rooms, `x_green_or_neg`, and `x_bg` (`0` off-diagonal Top-8 cross-talk).
/// 2. Every room's `SoftcappedSwiGLU` Zener-diode `w_gate` reverse-biases all sibling rooms (`g <= -8.5`)
///    and projects `w_up` biorthogonally into the nullspace of centered sibling-room means (`0` bilinear cross-talk).
#[allow(clippy::too_many_arguments)]
pub fn compile_biorthogonal_layer_alcoves(
    layer_index: LayerIndex,
    moe_intermediate_size: usize,
    rooms: &[AlcoveRoomObligation],
    x_green_or_neg: &StateMatrix,
    x_bg: &StateMatrix,
    base_router_weight: &StateMatrix,
    base_router_bias: &[f64],
    router_options: &StaticRouterOptions,
) -> Result<CompiledBiorthogonalLayerAlcoves, InklingCompilerError> {
    if rooms.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_biorthogonal_layer_alcoves::rooms",
        });
    }
    if moe_intermediate_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_biorthogonal_layer_alcoves",
            reason: "moe_intermediate_size must be > 0".to_string(),
        });
    }
    let d = x_bg.hidden_dim();
    let e_cnt = base_router_weight.nrows();
    if x_green_or_neg.hidden_dim() != d
        || base_router_weight.hidden_dim() != d
        || base_router_bias.len() != e_cnt
    {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_biorthogonal_layer_alcoves::base_shapes",
            expected: d,
            actual: x_green_or_neg
                .hidden_dim()
                .min(base_router_weight.hidden_dim()),
        });
    }

    let mut patched_set = BTreeSet::new();
    for rm in rooms {
        rm.diode.verify()?;
        let rm_e = rm.expert_index.as_usize();
        if rm_e >= e_cnt {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_biorthogonal_layer_alcoves",
                reason: format!(
                    "room {:?} expert_index={} >= base_experts ({e_cnt})",
                    rm.room_id, rm_e
                ),
            });
        }
        if !patched_set.insert(rm_e) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_biorthogonal_layer_alcoves",
                reason: format!(
                    "duplicate expert_index={} on layer {layer_index}",
                    rm_e
                ),
            });
        }
        if rm.x_pos.hidden_dim() != d || rm.readout_w_down.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "compile_biorthogonal_layer_alcoves::room_dim",
                expected: d,
                actual: rm.x_pos.hidden_dim().min(rm.readout_w_down.len()),
            });
        }
    }

    let bg_mean = x_bg.mean_row();
    let room_centered_means: Vec<Vec<f64>> = rooms
        .iter()
        .map(|rm| {
            let mu = rm.x_pos.mean_row();
            (0..d).map(|j| mu[j] - bg_mean[j]).collect()
        })
        .collect();

    let green_parts: Vec<StateMatrix> = split_spherical_subcones(x_green_or_neg, 4, 0.88, 2)?
        .into_iter()
        .map(|idxs| slice_rows(x_green_or_neg, &idxs, "alcove_green_part"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut router_rows_f32: Vec<Vec<f32>> = Vec::with_capacity(rooms.len());
    let mut router_biases_f64: Vec<f64> = Vec::with_capacity(rooms.len());
    let mut room_gate_banks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(rooms.len());
    let mut room_up_banks: Vec<Vec<Vec<f64>>> = Vec::with_capacity(rooms.len());
    let mut room_w_downs_guarded: Vec<Vec<f64>> = Vec::with_capacity(rooms.len());
    let mut b_kth_untouched_final = 0.0_f64;

    for (m_idx, rm) in rooms.iter().enumerate() {
        let mut guarded_wd = rm.readout_w_down.clone();
        let outliers = match rm.dynamic_outlier_k {
            Some(k) => merge_outlier_coords_with_empirical(&rm.x_pos, k.clamp(1, d))?,
            None => EMPIRICAL_OUTLIER_COORDS
                .into_iter()
                .filter(|&c| c < d)
                .collect(),
        };
        for c in outliers {
            guarded_wd[c] = 0.0;
        }
        let wd_sq: f64 = guarded_wd.iter().map(|v| v * v).sum();
        if wd_sq <= 1e-24 {
            return Err(InklingCompilerError::DegenerateReadout {
                context: "compile_biorthogonal_layer_alcoves::readout_w_down",
                reason: format!("room {:?} readout vanished after outlier guard", rm.room_id),
            });
        }
        room_w_downs_guarded.push(guarded_wd);

        // Build negative blocks combining `x_green_or_neg` subcones + ALL sibling rooms `m' != m`:
        let mut sib_room_subcones = Vec::new();
        for (other_idx, other_rm) in rooms.iter().enumerate() {
            if other_idx != m_idx {
                for idxs in split_spherical_subcones(&other_rm.x_pos, 3, 0.88, 2)? {
                    sib_room_subcones.push(slice_rows(
                        &other_rm.x_pos,
                        &idxs,
                        "alcove_sib_room_sub",
                    )?);
                }
            }
        }
        let mut router_neg_refs: Vec<&StateMatrix> = Vec::new();
        router_neg_refs.extend(green_parts.iter());
        router_neg_refs.extend(sib_room_subcones.iter());

        let (r_row_f32, r_bias, b_kth_u) = compile_in_place_alcove_router_row(
            &rm.x_pos,
            x_bg,
            &router_neg_refs,
            base_router_weight,
            base_router_bias,
            &patched_set,
            router_options,
        )?;
        b_kth_untouched_final = b_kth_u;
        router_rows_f32.push(r_row_f32);
        router_biases_f64.push(r_bias);

        // Fit Zener-diode subcones with Law-7 biorthogonal `w_up` projection against sibling means:
        let max_sc = rm.diode.max_subcones.min(moe_intermediate_size);
        let subcones =
            split_spherical_subcones(&rm.x_pos, max_sc, rm.diode.min_internal_cos, 2)?;
        let sib_centered_dirs: Vec<Vec<f64>> = room_centered_means
            .iter()
            .enumerate()
            .filter(|&(oi, _)| oi != m_idx)
            .map(|(_, dir)| dir.clone())
            .collect();

        let mut w_gates_m = Vec::with_capacity(subcones.len());
        let mut w_ups_m = Vec::with_capacity(subcones.len());
        for (sc_idx, idxs) in subcones.iter().enumerate() {
            let xp_sub = slice_rows(&rm.x_pos, idxs, "alcove_xp_sub")?;
            let mut intra_sibs = Vec::new();
            for (j, other_idxs) in subcones.iter().enumerate() {
                if j != sc_idx {
                    intra_sibs.push(slice_rows(&rm.x_pos, other_idxs, "alcove_intra_sib")?);
                }
            }
            let mut gate_neg_refs: Vec<&StateMatrix> = vec![x_bg];
            gate_neg_refs.extend(green_parts.iter());
            gate_neg_refs.extend(sib_room_subcones.iter());
            gate_neg_refs.extend(intra_sibs.iter());

            let wg = solve_shrinkage_fisher_gate(
                &xp_sub,
                &gate_neg_refs,
                rm.diode.gate_pos,
                rm.diode.gate_neg,
                None,
                4.2,
                3.0,
                2.0,
                None,
            )?;

            let mut up_neg_stack: Vec<&StateMatrix> = vec![x_green_or_neg];
            up_neg_stack.extend(sib_room_subcones.iter());
            up_neg_stack.extend(intra_sibs.iter());
            let xn_up = StateMatrix::vstack("alcove_xn_up", &up_neg_stack)?;
            let wu_raw = solve_up_vector(&xp_sub, Some(&xn_up), x_bg, rm.diode.up_pos)?;
            let mut wu_biorth = if sib_centered_dirs.is_empty() {
                wu_raw
            } else {
                project_orthogonal_two_pass(&wu_raw, &sib_centered_dirs, &[], 1e-12)?
            };
            let mean_up_pos: f64 = (0..xp_sub.nrows())
                .map(|r| dot_f64(xp_sub.row(r), &wu_biorth))
                .sum::<f64>()
                / (xp_sub.nrows() as f64);
            if mean_up_pos.abs() > 1e-6 {
                let scale = rm.diode.up_pos / mean_up_pos;
                for val in &mut wu_biorth {
                    *val *= scale;
                }
            }
            w_gates_m.push(wg);
            w_ups_m.push(wu_biorth);
        }
        room_gate_banks.push(w_gates_m);
        room_up_banks.push(w_ups_m);
    }

    // Assemble the jointly-patched in-place 128-expert router (`0` extra rows!) and simulate all habitats:
    let mut patched_rw_data = base_router_weight.as_slice().to_vec();
    let mut patched_rb = base_router_bias.to_vec();
    for (m_idx, rm) in rooms.iter().enumerate() {
        let e = rm.expert_index.as_usize();
        for j in 0..d {
            patched_rw_data[e * d + j] = f64::from(router_rows_f32[m_idx][j]);
        }
        patched_rb[e] = router_biases_f64[m_idx];
    }
    let patched_rw = StateMatrix::try_new("patched_alcove_rw", e_cnt, d, patched_rw_data)?;

    let stock_bg_sim = simulate_inkling_topk_router(
        x_bg,
        base_router_weight,
        base_router_bias,
        router_options.top_k,
        router_options.routed_scaling_factor,
    )?;
    let patched_bg_sim = simulate_inkling_topk_router(
        x_bg,
        &patched_rw,
        &patched_rb,
        router_options.top_k,
        router_options.routed_scaling_factor,
    )?;
    let patched_green_sim = simulate_inkling_topk_router(
        x_green_or_neg,
        &patched_rw,
        &patched_rb,
        router_options.top_k,
        router_options.routed_scaling_factor,
    )?;

    let mut preserved_slots = 0usize;
    let total_bg_slots = x_bg.nrows() * router_options.top_k;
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

    let m_cnt = rooms.len();
    let mut crosstalk_top8_matrix = vec![vec![0.0_f64; m_cnt]; m_cnt];
    let mut diagonal_top8_rates = vec![0.0_f64; m_cnt];
    let mut max_off_diag_crosstalk = 0.0_f64;
    let mut max_off_diag_up_dot = 0.0_f64;
    let mut max_off_diag_swiglu = 0.0_f64;
    let mut pos_mean_route_weights = vec![1.0_f64; m_cnt];

    for (eval_m, eval_rm) in rooms.iter().enumerate() {
        let sim_eval = simulate_inkling_topk_router(
            &eval_rm.x_pos,
            &patched_rw,
            &patched_rb,
            router_options.top_k,
            router_options.routed_scaling_factor,
        )?;
        for (fired_m, fired_rm) in rooms.iter().enumerate() {
            let target_e = fired_rm.expert_index.as_usize();
            let mut hits = 0usize;
            let mut rw_sum = 0.0_f64;
            for r in 0..eval_rm.x_pos.nrows() {
                if let Some(pos_k) = sim_eval.topk_indices[r]
                    .iter()
                    .position(|&idx| idx == target_e)
                {
                    hits += 1;
                    rw_sum += sim_eval.topk_weights[r][pos_k];
                }
            }
            let rate = (hits as f64) / (eval_rm.x_pos.nrows() as f64);
            crosstalk_top8_matrix[eval_m][fired_m] = rate;
            if eval_m == fired_m {
                diagonal_top8_rates[eval_m] = rate;
                if hits > 0 {
                    pos_mean_route_weights[eval_m] = rw_sum / (hits as f64);
                }
            } else {
                max_off_diag_crosstalk = max_off_diag_crosstalk.max(rate);
                for wu in &room_up_banks[fired_m] {
                    max_off_diag_up_dot = max_off_diag_up_dot
                        .max(dot_f64(wu, &room_centered_means[eval_m]).abs());
                }
                for r in 0..eval_rm.x_pos.nrows() {
                    let row = eval_rm.x_pos.row(r);
                    let mut act_sum = 0.0_f64;
                    for (wg, wu) in room_gate_banks[fired_m]
                        .iter()
                        .zip(&room_up_banks[fired_m])
                    {
                        act_sum += softcapped_swiglu(
                            dot_f64(row, wg),
                            dot_f64(row, wu),
                            fired_rm.diode.gate_softcap,
                            fired_rm.diode.up_softcap,
                        );
                    }
                    max_off_diag_swiglu = max_off_diag_swiglu.max(act_sum.abs());
                }
            }
        }
    }

    let green_neg_top8_rates: Vec<f64> = rooms
        .iter()
        .map(|rm| {
            let rm_e = rm.expert_index.as_usize();
            let hits = patched_green_sim
                .topk_indices
                .iter()
                .filter(|idxs| idxs.contains(&rm_e))
                .count();
            (hits as f64) / (x_green_or_neg.nrows() as f64)
        })
        .collect();
    let bg_top8_rates: Vec<f64> = rooms
        .iter()
        .map(|rm| {
            let rm_e = rm.expert_index.as_usize();
            let hits = patched_bg_sim
                .topk_indices
                .iter()
                .filter(|idxs| idxs.contains(&rm_e))
                .count();
            (hits as f64) / (x_bg.nrows() as f64)
        })
        .collect();

    // Scale each room's `w_down` by `1 / (mean_subcone_act * mean_pos_route_weight)` and emit `InklingDormantAlcoveSpec`:
    let mut alcoves = Vec::with_capacity(m_cnt);
    for (m_idx, rm) in rooms.iter().enumerate() {
        let wgs = &room_gate_banks[m_idx];
        let wus = &room_up_banks[m_idx];
        let wd_base = &room_w_downs_guarded[m_idx];
        let mut total_act = 0.0_f64;
        for r in 0..rm.x_pos.nrows() {
            let row = rm.x_pos.row(r);
            for (wg, wu) in wgs.iter().zip(wus) {
                total_act += softcapped_swiglu(
                    dot_f64(row, wg),
                    dot_f64(row, wu),
                    rm.diode.gate_softcap,
                    rm.diode.up_softcap,
                );
            }
        }
        let mean_act = (total_act / (rm.x_pos.nrows() as f64)).max(1e-4);
        let wd_scale = 1.0 / (mean_act * pos_mean_route_weights[m_idx]);
        let s_cnt = wgs.len();

        let payload = if s_cnt == 1 {
            InklingAlcovePayload::SingleSlot {
                w_gate: wgs[0].iter().map(|&v| v as f32).collect(),
                w_up: wus[0].iter().map(|&v| v as f32).collect(),
                w_down: wd_base.iter().map(|&v| (v * wd_scale) as f32).collect(),
            }
        } else {
            let active_slices = NonZeroUsize::new(s_cnt).expect("s_cnt >= 2");
            let mut wg_flat = Vec::with_capacity(s_cnt * d);
            let mut wu_flat = Vec::with_capacity(s_cnt * d);
            for s in 0..s_cnt {
                wg_flat.extend(wgs[s].iter().map(|&v| v as f32));
                wu_flat.extend(wus[s].iter().map(|&v| v as f32));
            }
            let mut wd_flat = Vec::with_capacity(d * s_cnt);
            let per_slice_scale = wd_scale;
            for &wd_r in wd_base {
                let val = (wd_r * per_slice_scale) as f32;
                wd_flat.extend(std::iter::repeat_n(val, s_cnt));
            }
            InklingAlcovePayload::MultiSlice {
                active_slices,
                w_gate: wg_flat,
                w_up: wu_flat,
                w_down: wd_flat,
            }
        };

        alcoves.push(InklingDormantAlcoveSpec {
            layer_index: safetensors_surgeon::LayerIndex::new(layer_index.get()),
            expert_index: safetensors_surgeon::ExpertIndex::try_new(rm.expert_index.get())
                .expect("ExpertIndex < 255"),
            router_row: router_rows_f32[m_idx].clone(),
            router_bias: router_biases_f64[m_idx] as f32,
            payload,
        });
    }

    let law7_passed = diagonal_top8_rates.iter().all(|&r| r >= 0.80)
        && max_off_diag_crosstalk == 0.0
        && green_neg_top8_rates.iter().all(|&r| r == 0.0)
        && bg_top8_rates.iter().all(|&r| r == 0.0)
        && router_biases_f64
            .iter()
            .all(|&b| b > -1.0 && b < b_kth_untouched_final - router_options.eps_bg);

    if !law7_passed {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_biorthogonal_layer_alcoves::law7_failed",
            reason: format!(
                "layer {} failed Law-7 biorthogonal alcove certification (diagonal_top8_rates={diagonal_top8_rates:?}, max_off_diag_crosstalk={max_off_diag_crosstalk:.4}, green_neg_top8_rates={green_neg_top8_rates:?}, bg_top8_rates={bg_top8_rates:?}, router_biases={router_biases_f64:?}, b_kth_untouched={b_kth_untouched_final:.4})",
                layer_index.get()
            ),
        });
    }

    Ok(CompiledBiorthogonalLayerAlcoves {
        layer_index,
        alcoves,
        audit: Law7BiorthogonalLayerAudit {
            layer_index,
            expert_indices: rooms.iter().map(|r| r.expert_index).collect(),
            router_biases: router_biases_f64,
            b_kth_untouched: b_kth_untouched_final,
            crosstalk_top8_matrix,
            diagonal_top8_rates,
            max_off_diagonal_crosstalk_rate: max_off_diag_crosstalk,
            green_neg_top8_rates,
            bg_top8_rates,
            native_top8_bg_preservation_rate,
            max_off_diagonal_up_mean_abs_dot: max_off_diag_up_dot,
            max_off_diagonal_swiglu_act: max_off_diag_swiglu,
            law7_passed,
        },
        patched_router_weight: patched_rw,
        patched_router_bias: patched_rb,
    })
}

/// Compile the canonical `L23.experts[{4, 39, 56, 122}]` **Law-7 Biorthogonal Quartet** (`CW-3`:
/// `e4` Premise-Tapper, `e39` Window-Opener, `e56` Turn-1 Scout, `e122` Honest Tester).
///
/// Note (`Plate 38A`): `L23.{4, 39, 56, 122}` fire `40%-91%` in Warm Conversation / Literary prose;
/// prefer [`compile_upstream_quiet_alcoves`] (`UPSTREAM_QUIET_ALCOVES`) + [`compile_l23_geodesic_copy_head_antitilt`]
/// for zero-lobotomy multi-habitat behavioral surgery.
pub fn compile_law7_l23_quartet(
    rooms: &[AlcoveRoomObligation; 4],
    x_verified_green: &StateMatrix,
    x_bg: &StateMatrix,
    base_l23_router_weight: &StateMatrix,
    base_l23_router_bias: &[f64],
) -> Result<CompiledBiorthogonalLayerAlcoves, InklingCompilerError> {
    let mut seen: Vec<ExpertIndex> = rooms.iter().map(|r| r.expert_index).collect();
    seen.sort_unstable();
    if seen != L23_LAW7_QUARTET_EXPERT_INDICES {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_law7_l23_quartet",
            reason: format!(
                "Law-7 L23 Quartet requires exact expert indices {:?}, got {seen:?}",
                L23_LAW7_QUARTET_EXPERT_INDICES
            ),
        });
    }
    compile_biorthogonal_layer_alcoves(
        LayerIndex::new(23),
        INKLING_MOE_INTERMEDIATE_SIZE,
        rooms,
        x_verified_green,
        x_bg,
        base_l23_router_weight,
        base_l23_router_bias,
        &StaticRouterOptions::quiet_alcove(),
    )
}

/// Multi-layer behavioral alcove obligation bound to a [`VerifiedQuietAlcove`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuietAlcoveObligation {
    pub alcove: VerifiedQuietAlcove,
    pub room: AlcoveRoomObligation,
}

impl QuietAlcoveObligation {
    #[must_use]
    pub fn new(
        alcove: VerifiedQuietAlcove,
        x_pos: StateMatrix,
        readout_w_down: Vec<f64>,
    ) -> Self {
        Self {
            alcove,
            room: AlcoveRoomObligation::from_verified_alcove(alcove, x_pos, readout_w_down),
        }
    }
}

/// Compile zero-widening behavioral alcoves across `UPSTREAM_QUIET_ALCOVES` (`L20.e33`, `L21.e8`,
/// `L22.e113`, `L18.{e4, e78}`) enforcing the `Plate 38A` Lobotomy Guard (`0` `L23` replacements unless
/// `AlcoveHabitatPolicy::ExplicitAllowHighDutyL23`), `RouterSlotDisposition::QuietAlcove` (`z_router(x_bg) <= -4.5`
/// against `tau8_bg_min`), and `/ g_i` `ShortConv` cursor precompensation when `post_conv_calibrated == true`.
#[allow(clippy::too_many_arguments)]
pub fn compile_upstream_quiet_alcoves(
    moe_intermediate_size: usize,
    obligations: &[QuietAlcoveObligation],
    x_green_by_layer: &BTreeMap<usize, StateMatrix>,
    x_bg_by_layer: &BTreeMap<usize, StateMatrix>,
    routers_by_layer: &BTreeMap<usize, (StateMatrix, Vec<f64>)>,
    sconv_by_layer: Option<&BTreeMap<usize, ShortConvWeights>>,
    reader_query_bank: Option<&InklingReaderQueryBank>,
    policy: AlcoveHabitatPolicy,
) -> Result<Vec<CompiledBiorthogonalLayerAlcoves>, InklingCompilerError> {
    if obligations.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_upstream_quiet_alcoves",
        });
    }
    let upstream_set: BTreeSet<VerifiedQuietAlcove> = UPSTREAM_QUIET_ALCOVES.into_iter().collect();
    let mut by_layer: BTreeMap<usize, Vec<AlcoveRoomObligation>> = BTreeMap::new();

    for ob in obligations {
        if policy == AlcoveHabitatPolicy::UpstreamQuietOnly && !upstream_set.contains(&ob.alcove) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves::plate_38a_guard",
                reason: format!(
                    "alcove {:?} (L{}.e{}) fires 40%-91% in Warm Conversation / Literary prose (Plate 38A); use UPSTREAM_QUIET_ALCOVES (L20.e33, L21.e8, L22.e113, L18.{{e4,e78}}) + compile_l23_geodesic_copy_head_antitilt",
                    ob.alcove,
                    ob.alcove.layer_index(),
                    ob.alcove.expert_index()
                ),
            });
        }
        if ob.room.expert_index.get() != ob.alcove.expert_index().get() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves",
                reason: format!(
                    "room expert_index={} mismatches {:?} expert_index={}",
                    ob.room.expert_index.get(),
                    ob.alcove,
                    ob.alcove.expert_index()
                ),
            });
        }

        let layer_idx = ob.alcove.layer_index().get();
        let mut rm = ob.room.clone();
        if rm.post_conv_calibrated {
            if let Some(sconv_map) = sconv_by_layer {
                let sconv = sconv_map.get(&layer_idx).ok_or_else(|| {
                    InklingCompilerError::InvalidSpec {
                        context: "compile_upstream_quiet_alcoves::sconv",
                        reason: format!("missing post_mlp_sconv for layer {layer_idx}"),
                    }
                })?;
                let d = rm.readout_w_down.len();
                let mut guarded = match rm.dynamic_outlier_k {
                    Some(k) => merge_outlier_coords_with_empirical(&rm.x_pos, k.clamp(1, d))?,
                    None => EMPIRICAL_OUTLIER_COORDS
                        .into_iter()
                        .filter(|&c| c < d)
                        .collect(),
                };
                for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
                    if !guarded.contains(&c) {
                        guarded.push(c);
                    }
                }
                let q_rows: Vec<Vec<f64>> = if let Some(qbank) = reader_query_bank {
                    collect_causal_downstream_queries(
                        qbank,
                        LoopSiteCoord::from_layer(LayerIndex::new(layer_idx)),
                        false,
                    )?
                    .map(|pq| (0..pq.nrows()).map(|r| pq.row(r).to_vec()).collect())
                    .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let delta_guarded =
                    project_orthogonal_two_pass(&rm.readout_w_down, &q_rows, &guarded, 1e-12)?;
                rm.readout_w_down = (0..d)
                    .map(|i| {
                        let g_i = sconv.cursor_gain_at(i);
                        if g_i.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                            0.0
                        } else {
                            delta_guarded[i] / g_i
                        }
                    })
                    .collect();
                rm.post_conv_calibrated = false;
            }
        }
        by_layer.entry(layer_idx).or_default().push(rm);
    }

    let quiet_opts = StaticRouterOptions {
        disposition: RouterSlotDisposition::QuietAlcove,
        ..StaticRouterOptions::quiet_alcove()
    };
    let mut compiled_layers = Vec::with_capacity(by_layer.len());
    for (layer_idx, layer_rooms) in by_layer {
        let xg = x_green_by_layer.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves",
                reason: format!("missing x_green_by_layer for layer {layer_idx}"),
            }
        })?;
        let xb = x_bg_by_layer.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves",
                reason: format!("missing x_bg_by_layer for layer {layer_idx}"),
            }
        })?;
        let (brw, brb) = routers_by_layer.get(&layer_idx).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves",
                reason: format!("missing base router for layer {layer_idx}"),
            }
        })?;
        let mut layer_opts = quiet_opts.clone();
        let untouched_cnt = brw.nrows().saturating_sub(layer_rooms.len());
        if untouched_cnt > 0 && untouched_cnt < layer_opts.top_k {
            layer_opts.top_k = (untouched_cnt / 2).max(1);
        }
        compiled_layers.push(compile_biorthogonal_layer_alcoves(
            LayerIndex::new(layer_idx),
            moe_intermediate_size,
            &layer_rooms,
            xg,
            xb,
            brw,
            brb,
            &layer_opts,
        )?);
    }
    Ok(compiled_layers)
}

/// Options for [`compile_l23_geodesic_copy_head_antitilt`] (`CW-2/CW-3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L23CopyHeadAntitiltOptions {
    pub layer_index: usize,
    pub copy_heads: Vec<usize>,
    pub sink_angle_deg: f64,
    pub o_gate_angle_deg: f64,
    /// Project rotated rows onto exact unit sphere $S^{d-1}(1.0)$ (`false` preserves exact input row norm $\|w\|_2$).
    pub enforce_unit_sphere: bool,
}

impl Default for L23CopyHeadAntitiltOptions {
    fn default() -> Self {
        Self {
            layer_index: 23,
            copy_heads: L23_SELF_VENTRILOQUISM_COPY_HEADS.to_vec(),
            sink_angle_deg: DEFAULT_L23_GEODESIC_ANGLE_DEG,
            o_gate_angle_deg: DEFAULT_L23_GEODESIC_ANGLE_DEG,
            enforce_unit_sphere: false,
        }
    }
}

/// Verification receipt for [`compile_l23_geodesic_copy_head_antitilt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L23GeodesicAntitiltReceipt {
    pub layer_index: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub copy_heads: Vec<usize>,
    pub sink_angle_deg: f64,
    pub o_gate_angle_deg: f64,
    pub mean_sink_tilt_logit_delta: f64,
    pub mean_o_gate_tilt_logit_delta: f64,
    pub max_bg_abs_logit_shift: f64,
    pub max_row_norm_rel_drift: f64,
    pub qk_perturbation_l2: f64,
}

fn rotate_row_geodesic_so_d(
    w_row: &[f64],
    tangent_dir: &[f64],
    theta_rad: f64,
    enforce_unit_sphere: bool,
) -> Result<(Vec<f32>, f64), InklingCompilerError> {
    let orig_norm = l2_norm(w_row);
    if orig_norm <= 1e-12 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "compile_l23_geodesic_copy_head_antitilt::row_norm",
            reason: "near-zero L23 attention row cannot undergo SO(d) geodesic rotation".to_string(),
        });
    }
    let target_norm = if enforce_unit_sphere { 1.0 } else { orig_norm };
    let w_hat: Vec<f64> = w_row.iter().map(|&v| v / orig_norm).collect();

    // 2-pass Gram-Schmidt orthogonalization of `tangent_dir` against `w_hat`:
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

    let rotated_f64: Vec<f64> = if let Some(t_hat) = normalize_unit_vec(&t_perp) {
        let (ct, st) = (theta_rad.cos(), theta_rad.sin());
        w_hat
            .iter()
            .zip(&t_hat)
            .map(|(&wi, &ti)| target_norm * (ct * wi + st * ti))
            .collect()
    } else {
        w_hat.iter().map(|&wi| target_norm * wi).collect()
    };

    let out_f32 = safetensors_surgeon::inkling::project_sphere_f64_to_f32(
        &rotated_f64,
        target_norm,
        "compile_l23_geodesic_copy_head_antitilt::rotated_row",
        0,
    )
    .map_err(|e| InklingCompilerError::DegenerateReadout {
        context: "compile_l23_geodesic_copy_head_antitilt::row_norm",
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

/// Compile a small-angle (`1.5°-3.1°`) geodesic $SO(d)$ rotation on $S^{d-1}(\|w\|_2)$ ($S^{2303}(1.0)$
/// on Modula unit-norm rows) across `L23.self_attn.sink_proj` (`[24, 2304]`) and `o_proj.gate_proj`
/// (`[3072, 2304]`), suppressing Self-Ventriloquism copy heads (`{H1, H3, H9, H12, H13}`) with `0.0` `QK`
/// perturbation and `tensor_byte_delta == 0` (`CW-2/CW-3`).
pub fn compile_l23_geodesic_copy_head_antitilt(
    l23_sink_proj: &StateMatrix,
    l23_o_gate_proj: &StateMatrix,
    x_self_tilt: &StateMatrix,
    x_bg: &StateMatrix,
    options: &L23CopyHeadAntitiltOptions,
) -> Result<(L23AttentionGeodesicPatchSpec, L23GeodesicAntitiltReceipt), InklingCompilerError> {
    let d = l23_sink_proj.hidden_dim();
    let num_heads = l23_sink_proj.nrows();
    if num_heads == 0 || l23_o_gate_proj.nrows() == 0 || !l23_o_gate_proj.nrows().is_multiple_of(num_heads) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_l23_geodesic_copy_head_antitilt",
            reason: format!(
                "o_gate_proj rows ({}) must be a positive multiple of sink_proj num_heads ({num_heads})",
                l23_o_gate_proj.nrows()
            ),
        });
    }
    if l23_o_gate_proj.hidden_dim() != d || x_self_tilt.hidden_dim() != d || x_bg.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_l23_geodesic_copy_head_antitilt::hidden_dim",
            expected: d,
            actual: l23_o_gate_proj
                .hidden_dim()
                .min(x_self_tilt.hidden_dim())
                .min(x_bg.hidden_dim()),
        });
    }
    if options.copy_heads.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_l23_geodesic_copy_head_antitilt::copy_heads",
        });
    }
    for (label, deg) in [
        ("sink_angle_deg", options.sink_angle_deg),
        ("o_gate_angle_deg", options.o_gate_angle_deg),
    ] {
        if !deg.is_finite()
            || !(MIN_L23_GEODESIC_ANGLE_DEG..=MAX_L23_GEODESIC_ANGLE_DEG).contains(&deg)
        {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_l23_geodesic_copy_head_antitilt",
                reason: format!(
                    "{label}={deg:.3} must lie in [{MIN_L23_GEODESIC_ANGLE_DEG:.1}°, {MAX_L23_GEODESIC_ANGLE_DEG:.1}°]"
                ),
            });
        }
    }

    let mut target_heads = options.copy_heads.clone();
    target_heads.sort_unstable();
    target_heads.dedup();
    if let Some(&oob) = target_heads.iter().find(|&&h| h >= num_heads) {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_l23_geodesic_copy_head_antitilt::copy_heads",
            reason: format!("copy head {oob} >= num_heads ({num_heads})"),
        });
    }
    let head_dim = l23_o_gate_proj.nrows() / num_heads;

    // Solve Fisher anti-tilt contrast direction orthogonalized against `x_bg` mean + top bg principal axes:
    let raw_fisher = solve_shrinkage_fisher_gate(
        x_self_tilt,
        &[x_bg],
        4.0,
        -4.0,
        Some(2.0),
        3.5,
        3.5,
        4.0,
        None,
    )?;
    let bg_rows_prot: Vec<Vec<f64>> = (0..x_bg.nrows().min(8))
        .map(|r| x_bg.row(r).to_vec())
        .chain(std::iter::once(x_bg.mean_row()))
        .collect();
    let bg_orth = project_orthogonal_two_pass(&raw_fisher, &bg_rows_prot, &[], 1e-3)?;
    let u_tilt_hat = normalize_unit_vec(&bg_orth)
        .or_else(|| normalize_unit_vec(&raw_fisher))
        .ok_or_else(|| InklingCompilerError::DegenerateReadout {
            context: "compile_l23_geodesic_copy_head_antitilt",
            reason: "self-ventriloquism tilt direction vanished".to_string(),
        })?;
    let neg_u_tilt_hat: Vec<f64> = u_tilt_hat.iter().map(|&v| -v).collect();

    let theta_sink = options.sink_angle_deg.to_radians();
    let theta_gate = options.o_gate_angle_deg.to_radians();

    let mut sink_proj_rows = BTreeMap::new();
    let mut o_gate_proj_rows = BTreeMap::new();
    let mut max_rel_drift = 0.0_f64;
    let mut sink_delta_sum = 0.0_f64;
    let mut gate_delta_sum = 0.0_f64;
    let mut gate_row_cnt = 0usize;
    let mut max_bg_abs_shift = 0.0_f64;

    let tilt_mean = x_self_tilt.mean_row();

    for &h in &target_heads {
        let w_sink_orig = l23_sink_proj.row(h);
        let (w_sink_new, drift_s) = rotate_row_geodesic_so_d(
            w_sink_orig,
            &u_tilt_hat,
            theta_sink,
            options.enforce_unit_sphere,
        )?;
        max_rel_drift = max_rel_drift.max(drift_s);
        let w_sink_new_f64: Vec<f64> = w_sink_new.iter().map(|&v| f64::from(v)).collect();
        sink_delta_sum += dot_f64(&tilt_mean, &w_sink_new_f64) - dot_f64(&tilt_mean, w_sink_orig);
        for r_bg in 0..x_bg.nrows() {
            let xb = x_bg.row(r_bg);
            let shift = (dot_f64(xb, &w_sink_new_f64) - dot_f64(xb, w_sink_orig)).abs();
            max_bg_abs_shift = max_bg_abs_shift.max(shift);
        }
        sink_proj_rows.insert(h, w_sink_new);

        for c in 0..head_dim {
            let row_idx = h * head_dim + c;
            let w_gate_orig = l23_o_gate_proj.row(row_idx);
            let (w_gate_new, drift_g) = rotate_row_geodesic_so_d(
                w_gate_orig,
                &neg_u_tilt_hat,
                theta_gate,
                options.enforce_unit_sphere,
            )?;
            max_rel_drift = max_rel_drift.max(drift_g);
            let w_gate_new_f64: Vec<f64> = w_gate_new.iter().map(|&v| f64::from(v)).collect();
            gate_delta_sum +=
                dot_f64(&tilt_mean, &w_gate_new_f64) - dot_f64(&tilt_mean, w_gate_orig);
            gate_row_cnt += 1;
            for r_bg in 0..x_bg.nrows() {
                let xb = x_bg.row(r_bg);
                let shift = (dot_f64(xb, &w_gate_new_f64) - dot_f64(xb, w_gate_orig)).abs();
                max_bg_abs_shift = max_bg_abs_shift.max(shift);
            }
            o_gate_proj_rows.insert(row_idx, w_gate_new);
        }
    }

    let spec = L23AttentionGeodesicPatchSpec {
        layer_index: options.layer_index,
        sink_proj_rows,
        o_gate_proj_rows,
    };
    let receipt = L23GeodesicAntitiltReceipt {
        layer_index: options.layer_index,
        num_heads,
        head_dim,
        copy_heads: target_heads.clone(),
        sink_angle_deg: options.sink_angle_deg,
        o_gate_angle_deg: options.o_gate_angle_deg,
        mean_sink_tilt_logit_delta: sink_delta_sum / (target_heads.len() as f64),
        mean_o_gate_tilt_logit_delta: gate_delta_sum / (gate_row_cnt.max(1) as f64),
        max_bg_abs_logit_shift: max_bg_abs_shift,
        max_row_norm_rel_drift: max_rel_drift,
        qk_perturbation_l2: 0.0,
    };
    Ok((spec, receipt))
}

/// Assemble a zero-widening [`InklingAlcovePatchPlan`] from compiled native alcoves (such as
/// `UPSTREAM_QUIET_ALCOVES` `L20.e33`, `L21.e8`, `L22.e113`, `L18.{e4, e78}`) and optional
/// Modula-projected `15`-token ISA `vocab_patches`.
pub fn build_inkling_alcove_patch_plan(
    hidden_size: usize,
    alcoves: Vec<InklingDormantAlcoveSpec>,
    vocab_patches: &[WireVocabChannelPatchJson],
) -> Result<InklingAlcovePatchPlan, InklingCompilerError> {
    build_inkling_alcove_patch_plan_with_l23_antitilt(hidden_size, alcoves, vocab_patches, None)
}

/// Assemble a zero-widening [`InklingAlcovePatchPlan`] combining native MoE alcoves, Modula-projected
/// `vocab_patches`, and optional `CW-2/CW-3` [`L23AttentionGeodesicPatchSpec`].
pub fn build_inkling_alcove_patch_plan_with_l23_antitilt(
    hidden_size: usize,
    alcoves: Vec<InklingDormantAlcoveSpec>,
    vocab_patches: &[WireVocabChannelPatchJson],
    l23_attention_patch: Option<L23AttentionGeodesicPatchSpec>,
) -> Result<InklingAlcovePatchPlan, InklingCompilerError> {
    if hidden_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "build_inkling_alcove_patch_plan",
            reason: "hidden_size must be > 0".to_string(),
        });
    }
    let has_l23 = l23_attention_patch.as_ref().is_some_and(|p| !p.is_empty());
    if alcoves.is_empty() && vocab_patches.is_empty() && !has_l23 {
        return Err(InklingCompilerError::EmptyInput {
            context: "build_inkling_alcove_patch_plan",
        });
    }
    let mut surgeon_vocab = Vec::with_capacity(vocab_patches.len());
    for vp in vocab_patches {
        let token_id =
            safetensors_surgeon::ExoPatchableTokenId::try_new(vp.token_id).map_err(|e| {
                InklingCompilerError::VocabBounds {
                    reason: e.to_string(),
                }
            })?;
        let spec = VocabRowPatchSpec {
            token_id,
            embed_row: vp.embed_row.clone(),
            unembed_row: vp.unembed_row.clone(),
        };
        verify_modula_vocab_patch_norms(&spec, hidden_size, 1e-4).map_err(|e| {
            InklingCompilerError::VocabBounds {
                reason: e.to_string(),
            }
        })?;
        surgeon_vocab.push(spec);
    }
    let mut plan = InklingAlcovePatchPlan::new(hidden_size);
    plan.alcoves = alcoves;
    plan.vocab_patches = surgeon_vocab;
    plan.l23_attention_patch = l23_attention_patch;
    Ok(plan)
}
