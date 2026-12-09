//! Pure-Rust (`faer` `fp64`) weight-space compiler suite for `thinkingmachines/Inkling-2-Mini` (`Inkling2Loop`).
//!
//! Modules (`9 <= 9` files):
//! - [`alcove`]: Zero-widening in-place native MoE alcove compiler (`L20.e33`, `L21.e8`, `L22.e113` Creek-Tinkerer, and `L23.{4, 39, 56, 122}` Law-7 Biorthogonal Quartet) + `safetensors-surgeon` `InklingAlcovePatchPlan` bridge.
//! - [`d1_bundle`]: Pure-Rust Apache Arrow/Parquet (`zstd`) + `safetensors` (`bf16`) `D1` bundle reader, writer, natural-key upserter, and `h0_pass` backfiller (`portia-exo-bundle-v2.3`).
//! - [`jacobian`]: `BlockAttnRes` two-channel (`J_value + J_routing_tag`) single- and multi-query (`[3, d]` on Global `5, 11, 17, 23`) Jacobians, `collect_causal_downstream_queries`, dynamic top-$K$ RMS outlier discovery, `ShortConv` cursor precompensation (`(1 + w_conv[:, 3]) / sqrt(5)`), and `Coda` readout cotangents.
//! - [`router_and_diode`]: Post-sigmoid `Inkling2LoopTopKRouter` (`b < b_(8) - eps_bg`), Vovk `(n + 1)` finite-sample `SplitConformalThreshold` (`alpha <= 0.005`, leave-repo-out group CV), Shannon-entropy-weighted $\overline{\mathrm{KL}}_H$, and full-rank (`rtol = 1e-12`) shrinkage-Fisher `SoftcappedSwiGLU` Zener diodes.
//! - [`vocab_isa`]: Modula hypersphere ($S^{d-1}(1.0) \times S^{d-1}(\sqrt{d})$) multi-depth (`Turn 1 / 4 / 7+`) `15`-token Fisher ISA compiler (`< 200_058`, skipping `200_054`) with joint softmax partition conservation (`{200049, 200057}`).
//! - [`recipe`]: Two-tier full-stack `Exo` `WireSiteCartridgeManifestJson` compiler (`L10..17` `[1, 1, 0]` Telegraph vs. `[0, 0, 1]` Readout + `L22/L23` Coda + `k_div` counterfactual sibling distillation) and `.safetensors` export plans.
//! - [`skeleton`]: `~60 MB` `inkling_skeleton.safetensors` extractor, `safetensors` `mmap` reader, and `< 0.2s` `$0/hr` local CPU surgery verifier (`simulate_surgery_against_skeleton`).
//! - [`export_planner`]: [`portia_arch::inkling::Inkling3dExportPlanner`] implementation (`NativeInkling3dExportPlanner`) that lowers a cartridge to a `safetensors-surgeon` `InklingMoEWidenPlan`, so `portia-compiler`'s 3D exporter holds the trait object instead of linking this crate.

pub mod alcove;
pub mod d1_bundle;
pub mod export_planner;
pub mod jacobian;
pub mod recipe;
pub mod router_and_diode;
pub mod skeleton;
pub mod staged;
pub mod vocab_isa;

pub use alcove::{
    AlcoveHabitatPolicy, AlcoveRoomObligation, AlcoveRouterBiasGate,
    CompiledBiorthogonalLayerAlcoves, DEFAULT_BEHAVIORAL_QUIET_ALCOVES,
    DEFAULT_L23_GEODESIC_ANGLE_DEG, DEFAULT_MXFP8_W2_POLISH_SWEEPS,
    DEFAULT_W0_MAX_POSITIVE_CONE_COS, DEFAULT_W0_VAULT_BIAS_CUTOFF, INKLING_MXFP8_CODA_END_LAYER,
    INKLING_MXFP8_EXPERT_START_LAYER, InklingAlcovePatchPlan, InklingAlcovePayload,
    InklingDormantAlcoveSpec, L23_LAW7_QUARTET_ALCOVES, L23_LAW7_QUARTET_EXPERT_INDICES,
    L23_SELF_VENTRILOQUISM_COPY_HEADS, L23AttentionGeodesicPatchSpec, L23CopyHeadAntitiltOptions,
    L23GeodesicAntitiltReceipt, Law7BiorthogonalLayerAudit, MAX_L23_GEODESIC_ANGLE_DEG,
    MAX_W0_TWO_PORT_PIN_COS, MAX_W0_UNROUTED_HALF_STATE_SWIGLU_RATIO, MIN_L23_GEODESIC_ANGLE_DEG,
    MIN_W0_AND_11_TOP8_RATE, MIN_W0_TWO_PORT_PIN_COS, Mxfp8W2PolishReceipt, QuietAlcoveObligation,
    RUNG1_MXFP8_QUIET_ALCOVES, SWA_EXIT_ANTITILT_LAYERS, UPSTREAM_QUIET_ALCOVES,
    VerifiedQuietAlcove, W0AlcoveTarget, W0AttentionValveMode, W0DirectGeodesicAntitiltOptions,
    W0DirectHeadAntitiltOptions, W0JopRouterRepointAudit, W0JopRouterRepointOptions,
    W0JopRouterRepointSpec, W0LayerAttentionGeodesicPatchSpec, W0TwoPortAndOptions,
    W0TwoPortAndTruthTableAudit, W0VoronoiFrameOptions, W0VoronoiFrameReceipt,
    build_inkling_alcove_patch_plan, build_inkling_alcove_patch_plan_with_l23_antitilt,
    compile_biorthogonal_layer_alcoves, compile_l23_geodesic_copy_head_antitilt,
    compile_law7_l23_quartet, compile_upstream_quiet_alcoves,
    compile_w0_direct_geodesic_head_antitilt, compile_w0_jop_router_repoint,
    compile_w0_two_port_and_alcove, dequantize_mxfp8_alcove_payload_cols,
    extract_skeleton_protected_unembed_rows, is_mxfp8_expert_layer, is_nvfp4_expert_layer,
    mxfp8_dequant_nullspace_tol, quantize_and_polish_mxfp8_w2, roundtrip_mxfp8_1x32_row_f32,
    synthesize_w0_router_voronoi_frame,
};
pub use d1_bundle::{
    D1_ALL_BUNDLE_ANCHOR_KINDS, D1_BUNDLE_SCHEMA_VERSION, D1_GENERATION_MANIFEST_FILENAME,
    D1_PAD_EXPERT_ID_U8, D1_TOP_K_EXPERTS_FIXED_WIDTH, D1_VALID_ARMS, D1AppendBundleRequest,
    D1AttnSpanRecord, D1CommittedAttemptSpan, D1ExpertFireRecord, D1GenerationManifest,
    D1IncomingAnchor, D1IncomingAttnSpan, D1IncomingExpertFire, D1StatesTensors,
    append_or_upsert_d1_bundle, backfill_d1_h0_pass_parquet, d1_anchors_arrow_schema,
    d1_attn_spans_arrow_schema, d1_expert_fires_arrow_schema,
    install_verified_d1_generation_from_staging, load_hydrated_d1_bundle,
    merge_episode_d1_bundle_into_root, merge_episode_d1_bundle_into_root_with_attempt_id,
    normalize_d1_anchor_kind, normalize_d1_arm_name, pad_or_trim_top8, read_d1_anchors_parquet,
    read_d1_attn_spans_parquet, read_d1_expert_fires_parquet, resolve_d1_bundle_read_paths,
    validate_d1_bundle_dir, validate_zero_float_vector_columns, write_d1_bundle,
};
pub use export_planner::NativeInkling3dExportPlanner;
pub use jacobian::{
    BlockAttnResForwardResult, BlockAttnResJacobianResult, CodaReadoutOptions, CodaReadoutTarget,
    InklingReaderQueryBank, MIN_STATIC_SCONV_CURSOR_GAIN, ShortConvWeights, block_attn_res_forward,
    block_attn_res_jacobian, block_attn_res_multi_query_forward,
    block_attn_res_multi_query_jacobian, coda_direct_readout_forward, coda_h_final_cotangent,
    collect_causal_downstream_queries, compute_causal_site_readout_target,
    compute_coda_l23_readout_target, compute_sconv_wake_profile, discover_top_k_rms_outlier_coords,
    discover_top_k_rms_outlier_coords_with_eps, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, site_feeds_cross_loop_messages, softcapped_gate_fn,
    softcapped_swiglu, softcapped_up_fn, unweighted_rms_jacobian, unweighted_rms_jvp,
    unweighted_rms_norm, unweighted_rms_scale, weighted_rms_norm,
};
pub use recipe::{
    CompiledD1AlcoveBundleOutput, CompiledD1BundleOutput, CompiledInklingFullStackManifest,
    CorePassRegime, CounterfactualDistillationSplit, CounterfactualSiblingPair, D1AlcoveOptions,
    D1AlcoveReadout, D1AlcoveSelection, D1AnchorRecord, D1BundleCompileOptions,
    D1ReadoutCertificate, D1RouteScoreDomain, ExportBankSelection, FullStackSiteDisposition,
    InklingExportGeometry, InklingExportOptions, InklingFullStackExoRecipe,
    InklingFullStackSiteObligation, MarginDeficitFit, MarginDeficitSolution, PASS_SCALE_READOUT_P3,
    PASS_SCALE_TELEGRAPH_P12, build_inkling_export_plan, compile_inkling_from_d1_bundle,
    compile_inkling_full_stack_exo_manifest, compile_quiet_alcoves_from_d1_bundle,
    d1_visit_step_to_site_and_disposition, distill_counterfactual_siblings_at_k_div,
    first_token_divergence, fit_margin_deficit_slot, fit_two_slot_zener_margin_deficit,
    verify_zener_slot_entry_monotonic_ramp,
};
pub use router_and_diode::{
    CompiledInklingSlot, CompiledInklingSlotBundle, ConformalGuardAudit, ConformalRepoCvReport,
    DEFAULT_CONFORMAL_ALPHA, DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, DEFAULT_ZENER_FISHER_GATE_POS,
    DeadlockedRouterBiasError, DiodeTargets, EntropyWeightedKlReport, Gate1SlotDiagnostics,
    InklingRouterSimulation, MAX_GATE1_CONFORMAL_ALPHA, MAX_ZENER_FISHER_GATE_POS,
    MIN_ZENER_FISHER_GATE_POS, QUIET_ALCOVE_BG_LOGIT_CEILING, RouterBiasAudit,
    RouterSlotDisposition, SplitConformalThreshold, StaticRouterOptions, StaticRouterRowResult,
    audit_router_bias_candidate, compile_inkling_zener_diode_slot, compile_static_moe_router_row,
    evaluate_conformal_diode_repo_cv, evaluate_conformal_diode_repo_cv_with_midpoints,
    shannon_entropy_weighted_kl_from_logits, shannon_entropy_weighted_kl_from_probs,
    simulate_inkling_topk_router, split_spherical_subcones, verify_disjoint_repo_groups,
};
pub use skeleton::{
    DEFAULT_SKELETON_NULLSPACE_TOL, HydratedInklingSkeleton, HydratedLabStatesBundle,
    PORTIA_INKLING_SKELETON_SCHEMA_V1, SkeletonExtractionReceipt, SkeletonKeyLayout,
    SkeletonSimulationReport, SkeletonSiteAuditReport, SkeletonSiteAuditSpec, SkeletonSurgerySpec,
    SkeletonVocabMetadata, canonicalize_skeleton_tensor_key, extract_inkling_skeleton,
    simulate_surgery_against_skeleton, simulate_surgery_from_skeleton_path,
};
pub use vocab_isa::{
    ChannelSeparabilityReport, ExoIsaBoundsReport, INKLING_LOG_SCALE_FLOOR_KV_TOKENS,
    IsaDepthBucket, MultiDepthVocabMetadata, SparseVocabTable, UNUSED_IN_BOUNDS_TOKEN_IDS,
    VocabIsaCompileOptions, VocabIsaLgoCvReport, VocabRowSource,
    canonical_exo_isa_tokenizer_rewrite_specs, compile_channel_embed_row,
    compile_exo_isa_vocab_patches_multidepth, compile_role_envelope_vocab_patches,
    evaluate_exo_isa_unembed_lgo_cv, probe_h_final_channel_separability,
    project_embed_to_modula_sphere, project_unembed_to_unit_sphere, verify_exo_isa_in_bounds,
};

use faer::linalg::matmul::matmul;
use faer::prelude::Solve;
use faer::{Accum, Mat, Par};
use portia_arch::wire::WireVocabChannelPatchJson;
use portia_core::LayerIndex;
pub use portia_core::exo::INKLING_2_MINI_HIDDEN_SIZE;
use portia_numerics::{OrthonormalSubspace, StateMatrix};
use serde::{Deserialize, Serialize};

pub use portia_arch::inkling::{
    INKLING_BLOCK_SIZE, INKLING_CODA_FINAL_LAYER, INKLING_CODA_START, INKLING_GATE_SOFTCAP,
    INKLING_HIDDEN_SIZE, INKLING_LOGIT_SOFTCAP, INKLING_LOOP_END, INKLING_LOOP_START,
    INKLING_MOE_INTERMEDIATE_SIZE, INKLING_NUM_EXPERTS, INKLING_NUM_LAYERS,
    INKLING_NUM_LOOP_PASSES, INKLING_RMS_EPS, INKLING_ROUTED_SCALING_FACTOR, INKLING_TOP_K_EXPERTS,
    INKLING_UP_SOFTCAP, SCONV_KERNEL_SIZE,
};

/// Empirical top-8 pass-3 / BlockAttnRes outlier relay coordinates on `thinkingmachines/Inkling-2-Mini`
/// (`d_2027` + 7 secondary relay spikes), strictly zeroed on compiled `layers.23` `w_down` readouts.
pub const EMPIRICAL_OUTLIER_COORDS: [usize; 8] = [2027, 1943, 1206, 2230, 1549, 378, 808, 2117];

/// Return [`EMPIRICAL_OUTLIER_COORDS`] iff `dim == INKLING_2_MINI_HIDDEN_SIZE` (`2_304`), and `&[]`
/// on miniature or non-`2,304` hidden dimensions (`0` magic `dim > 2230` thresholds).
#[must_use]
pub const fn empirical_outlier_coords_for_dim(dim: usize) -> &'static [usize] {
    if dim == INKLING_2_MINI_HIDDEN_SIZE {
        &EMPIRICAL_OUTLIER_COORDS
    } else {
        &[]
    }
}

/// Typed outlier-coordinate zeroing policy replacing raw boolean / magic-dimension checks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "policy", content = "coords", rename_all = "snake_case")]
pub enum OutlierMaskPolicy {
    Disabled,
    #[default]
    Inkling2MiniEmpirical2304,
    ExplicitCoords(Vec<usize>),
}

impl OutlierMaskPolicy {
    #[must_use]
    pub fn coords_for_dim(&self, dim: usize) -> &[usize] {
        match self {
            Self::Disabled => &[],
            Self::Inkling2MiniEmpirical2304 => empirical_outlier_coords_for_dim(dim),
            Self::ExplicitCoords(coords) => coords.as_slice(),
        }
    }
}

pub use portia_arch::inkling::{
    InklingCheckpointConfig, InklingCompilerError, hydrate_visit41_wire_spec_inline,
    read_visit41_basis_safetensors,
};

/// One `SoftcappedSwiGLU` neuron slot inside an appended `Inkling2LoopSparseMoeBlock` expert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingWidenedExpertSlot {
    pub slot_id: String,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
    pub post_conv_calibrated: bool,
}

/// One appended routed expert (`128 + k`) packing `1..=moe_intermediate_size` Zener diode slots
/// for downstream `safetensors-surgeon` `InklingMoEWidenPlan` export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingWidenedExpertSpec {
    pub expert_id: String,
    pub layer_idx: LayerIndex,
    pub router_weight: Vec<f32>,
    pub router_bias: f32,
    pub slots: Vec<InklingWidenedExpertSlot>,
}

/// Typed `Inkling2Loop` `.safetensors` export plan (`128 -> 128 + K` experts + zero-resize `vocab_patches`)
/// ready to bridge into `safetensors-surgeon`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InklingCheckpointExportPlan {
    pub model_id: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub appended_experts: Vec<InklingWidenedExpertSpec>,
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    pub pad_to_multiple: Option<usize>,
    pub dead_pad_router_bias: f32,
}

impl InklingCheckpointExportPlan {
    /// Lower this compiled export plan into a streaming [`safetensors_surgeon::InklingMoEWidenPlan`]
    /// (`3D` `MXFP8 1x32` / `NVFP4` / `BF16` expert widening + Modula-verified `VocabRowPatchSpec`s).
    pub fn to_surgeon_widen_plan(
        &self,
        copy_unmodified_shards: bool,
    ) -> Result<safetensors_surgeon::InklingMoEWidenPlan, InklingCompilerError> {
        let d = self.hidden_size;
        if d == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingCheckpointExportPlan::to_surgeon_widen_plan",
                reason: "hidden_size must be > 0".to_string(),
            });
        }

        let mut by_layer: std::collections::BTreeMap<LayerIndex, Vec<&InklingWidenedExpertSpec>> =
            std::collections::BTreeMap::new();
        for exp in &self.appended_experts {
            if exp.router_weight.len() != d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingCheckpointExportPlan::router_weight",
                    expected: d,
                    actual: exp.router_weight.len(),
                });
            }
            if exp.slots.is_empty() {
                return Err(InklingCompilerError::EmptyInput {
                    context: "InklingCheckpointExportPlan::expert_slots",
                });
            }
            for s in &exp.slots {
                if s.w_gate.len() != d || s.w_up.len() != d || s.w_down.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "InklingCheckpointExportPlan::slot_weights",
                        expected: d,
                        actual: s.w_gate.len().min(s.w_up.len()).min(s.w_down.len()),
                    });
                }
            }
            by_layer.entry(exp.layer_idx).or_default().push(exp);
        }

        let mut target_layers = Vec::with_capacity(by_layer.len());
        let mut max_layer_experts = 0usize;
        for (layer_idx, exps) in by_layer {
            let k_l = exps.len();
            max_layer_experts = max_layer_experts.max(k_l);
            let mut router_rows = Vec::with_capacity(k_l * d);
            let mut router_biases = Vec::with_capacity(k_l);
            let mut max_slices = 1usize;
            for exp in &exps {
                router_rows.extend_from_slice(&exp.router_weight);
                router_biases.push(exp.router_bias);
                max_slices = max_slices.max(exp.slots.len());
            }

            let layer_spec = if max_slices == 1 {
                let mut w_gate = Vec::with_capacity(k_l * d);
                let mut w_up = Vec::with_capacity(k_l * d);
                for exp in &exps {
                    w_gate.extend_from_slice(&exp.slots[0].w_gate);
                    w_up.extend_from_slice(&exp.slots[0].w_up);
                }
                let mut w_down_cols = Vec::with_capacity(d * k_l);
                for r in 0..d {
                    for exp in &exps {
                        w_down_cols.push(exp.slots[0].w_down[r]);
                    }
                }
                safetensors_surgeon::InklingLayerExpertSpec::single_slot(
                    layer_idx.get(),
                    router_rows,
                    router_biases,
                    w_gate,
                    w_up,
                    w_down_cols,
                )
            } else {
                let active_slices =
                    std::num::NonZeroUsize::new(max_slices).expect("max_slices >= 2");
                let mut w_gate = vec![0.0_f32; k_l * max_slices * d];
                let mut w_up = vec![0.0_f32; k_l * max_slices * d];
                let mut w_down = vec![0.0_f32; k_l * d * max_slices];
                for (e_i, exp) in exps.iter().enumerate() {
                    for (s_i, sl) in exp.slots.iter().enumerate() {
                        let gu_base = (e_i * max_slices + s_i) * d;
                        w_gate[gu_base..gu_base + d].copy_from_slice(&sl.w_gate);
                        w_up[gu_base..gu_base + d].copy_from_slice(&sl.w_up);
                        for r in 0..d {
                            w_down[(e_i * d + r) * max_slices + s_i] = sl.w_down[r];
                        }
                    }
                }
                safetensors_surgeon::InklingLayerExpertSpec::multi_slice(
                    layer_idx.get(),
                    active_slices,
                    router_rows,
                    router_biases,
                    w_gate,
                    w_up,
                    w_down,
                )
            };
            target_layers.push(layer_spec);
        }

        let added_experts = if max_layer_experts == 0 {
            0
        } else if let Some(mult) = self.pad_to_multiple.filter(|&m| m > 1) {
            max_layer_experts.div_ceil(mult) * mult
        } else {
            max_layer_experts
        };

        let mut surgeon_vocab = Vec::with_capacity(self.vocab_patches.len());
        for vp in &self.vocab_patches {
            let token_id =
                safetensors_surgeon::ExoPatchableTokenId::try_new(vp.token_id).map_err(|e| {
                    InklingCompilerError::VocabBounds {
                        reason: e.to_string(),
                    }
                })?;
            let spec = safetensors_surgeon::VocabRowPatchSpec {
                token_id,
                embed_row: vp.embed_row.clone(),
                unembed_row: vp.unembed_row.clone(),
            };
            safetensors_surgeon::inkling::verify_modula_vocab_patch_norms(&spec, d, 1e-4).map_err(
                |e| InklingCompilerError::VocabBounds {
                    reason: e.to_string(),
                },
            )?;
            surgeon_vocab.push(spec);
        }

        let mut plan =
            safetensors_surgeon::InklingMoEWidenPlan::new(d).with_modula_vocab_norms(true);
        if self.moe_intermediate_size > 0 {
            plan.expected_moe_intermediate_size = Some(self.moe_intermediate_size);
        }
        plan.added_experts = added_experts;
        plan.dead_router_bias = if self.dead_pad_router_bias.is_finite() {
            self.dead_pad_router_bias
        } else {
            -1.0
        };
        plan.target_layers = target_layers;
        plan.vocab_patches = surgeon_vocab;
        plan.output_strategy = if copy_unmodified_shards {
            safetensors_surgeon::OutputStrategy::CopyUnmodifiedShards
        } else {
            safetensors_surgeon::OutputStrategy::ShareUnmodifiedShards
        };
        Ok(plan)
    }
}

/// Extract full-rank (`rtol = 1e-12`, zero artificial rank truncation) orthonormal row-space
/// [`OrthonormalSubspace`] `Q` (`Q^T * Q = I_r`) via `StateMatrix::vstack` + `OrthonormalSubspace::from_row_space_svd`.
pub(crate) fn row_subspace_basis(
    blocks: &[&StateMatrix],
    rtol: f64,
) -> Result<OrthonormalSubspace, InklingCompilerError> {
    if blocks.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "row_subspace_basis",
        });
    }
    let stacked = StateMatrix::vstack("row_subspace_basis", blocks)?;
    let d = stacked.hidden_dim();
    if stacked.nrows() == 0 || d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "row_subspace_basis",
        });
    }
    let sub = OrthonormalSubspace::from_row_space_svd("row_subspace_basis", &stacked, rtol, d)?;
    if sub.rank() == 0 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "row_subspace_basis",
            reason: "no singular values exceeded cutoff".to_string(),
        });
    }
    Ok(sub)
}

/// Project `(n, d)` `StateMatrix` onto `(d, r)` orthonormal basis `basis`: returns `Z = X * Q` of shape `(n, r)`.
pub(crate) fn project_rows_onto_basis(mat: &StateMatrix, basis: &OrthonormalSubspace) -> Mat<f64> {
    let x = mat.to_faer();
    let q_tall = basis.to_faer_tall();
    let mut z = Mat::<f64>::zeros(mat.nrows(), basis.rank());
    matmul(
        z.as_mut(),
        Accum::Replace,
        x.as_ref(),
        q_tall.as_ref(),
        1.0,
        Par::Seq,
    );
    z
}

/// Solve `A * X = B` in `fp64` via `faer` partial-pivoting LU and verify finite output.
pub(crate) fn solve_linear_mat(
    a: &Mat<f64>,
    b: &Mat<f64>,
    context: &'static str,
) -> Result<Mat<f64>, InklingCompilerError> {
    let x = a.partial_piv_lu().solve(b);
    for i in 0..x.nrows() {
        for j in 0..x.ncols() {
            if !x[(i, j)].is_finite() {
                return Err(InklingCompilerError::LinearSolveFailed { context });
            }
        }
    }
    Ok(x)
}

/// Solve `A * x = rhs` for a 1D right-hand side `rhs` in `fp64`.
pub(crate) fn solve_linear_vec(
    a: &Mat<f64>,
    rhs: &[f64],
    context: &'static str,
) -> Result<Vec<f64>, InklingCompilerError> {
    let b = Mat::from_fn(rhs.len(), 1, |i, _| rhs[i]);
    let sol = solve_linear_mat(a, &b, context)?;
    Ok((0..sol.nrows()).map(|i| sol[(i, 0)]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::Visit41DeflationWireSpec;
    use safetensors::tensor::{Dtype, TensorView};

    #[test]
    fn hydrate_visit41_wire_spec_inline_clears_spec_sha16_path_and_blob_sha256() {
        let dir = tempfile::tempdir().expect("tempdir");
        let st_path = dir.path().join("basis.safetensors");
        let floats = [0.6_f32, 0.8_f32, -0.8_f32, 0.6_f32];
        let raw_bytes: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![2, 2], &raw_bytes).expect("view");
        safetensors::serialize_to_file([("basis", view)], None, &st_path).expect("write");

        let mut spec = Visit41DeflationWireSpec {
            gamma: 1.0,
            prior_whitened_vectors: Vec::new(),
            rut_cosine_threshold: Some(0.98),
            spec_sha16: Some("0123456789abcdef".to_string()),
            safetensors_path: Some(st_path),
            safetensors_blob_sha256: Some("a".repeat(64)),
            max_rut_lag: 4,
        };
        hydrate_visit41_wire_spec_inline(&mut spec).expect("hydrate inline");
        assert!(spec.safetensors_path.is_none());
        assert!(spec.spec_sha16.is_none());
        assert!(spec.safetensors_blob_sha256.is_none());
        assert_eq!(
            spec.prior_whitened_vectors,
            vec![vec![0.6_f32, 0.8_f32], vec![-0.8_f32, 0.6_f32]]
        );
    }
}
