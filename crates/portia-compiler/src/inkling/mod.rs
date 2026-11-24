//! Pure-Rust (`faer` `fp64`) weight-space compiler suite for `thinkingmachines/Inkling-2-Mini` (`Inkling2Loop`).
//!
//! Modules (`7 <= 8` files):
//! - [`alcove`]: Zero-widening in-place native MoE alcove compiler (`L20.e33`, `L21.e8`, `L22.e113` Creek-Tinkerer, and `L23.{4, 39, 56, 122}` Law-7 Biorthogonal Quartet) + `safetensors-surgeon` `InklingAlcovePatchPlan` bridge.
//! - [`jacobian`]: `BlockAttnRes` two-channel (`J_value + J_routing_tag`) single- and multi-query (`[3, d]` on Global `5, 11, 17, 23`) Jacobians, `collect_causal_downstream_queries`, dynamic top-$K$ RMS outlier discovery, `ShortConv` cursor precompensation (`(1 + w_conv[:, 3]) / sqrt(5)`), and `Coda` readout cotangents.
//! - [`router_and_diode`]: Post-sigmoid `Inkling2LoopTopKRouter` (`b < b_(8) - eps_bg`), Vovk `(n + 1)` finite-sample `SplitConformalThreshold` (`alpha <= 0.005`, leave-repo-out group CV), Shannon-entropy-weighted $\overline{\mathrm{KL}}_H$, and full-rank (`rtol = 1e-12`) shrinkage-Fisher `SoftcappedSwiGLU` Zener diodes.
//! - [`vocab_isa`]: Modula hypersphere ($S^{d-1}(1.0) \times S^{d-1}(\sqrt{d})$) multi-depth (`Turn 1 / 4 / 7+`) `15`-token Fisher ISA compiler (`< 200_058`, skipping `200_054`) with joint softmax partition conservation (`{200049, 200057}`).
//! - [`recipe`]: Two-tier full-stack `Exo` `WireSiteCartridgeManifestJson` compiler (`L10..17` `[1, 1, 0]` Telegraph vs. `[0, 0, 1]` Readout + `L22/L23` Coda + `k_div` counterfactual sibling distillation) and `.safetensors` export plans.
//! - [`skeleton`]: `~60 MB` `inkling_skeleton.safetensors` extractor, `safetensors` `mmap` reader, and `< 0.2s` `$0/hr` local CPU surgery verifier (`simulate_surgery_against_skeleton`).

pub mod alcove;
pub mod jacobian;
pub mod recipe;
pub mod router_and_diode;
pub mod skeleton;
pub mod vocab_isa;

pub use alcove::{
    build_inkling_alcove_patch_plan, compile_biorthogonal_layer_alcoves, compile_law7_l23_quartet,
    AlcoveRoomObligation, AlcoveRouterBiasGate, CompiledBiorthogonalLayerAlcoves,
    InklingAlcovePatchPlan, InklingAlcovePayload, InklingDormantAlcoveSpec,
    Law7BiorthogonalLayerAudit, VerifiedQuietAlcove, L23_LAW7_QUARTET_ALCOVES,
    L23_LAW7_QUARTET_EXPERT_INDICES, UPSTREAM_QUIET_ALCOVES,
};
pub use jacobian::{
    block_attn_res_forward, block_attn_res_jacobian, block_attn_res_multi_query_forward,
    block_attn_res_multi_query_jacobian, coda_direct_readout_forward, coda_h_final_cotangent,
    collect_causal_downstream_queries, compute_causal_site_readout_target,
    compute_coda_l23_readout_target, compute_sconv_wake_profile, discover_top_k_rms_outlier_coords,
    discover_top_k_rms_outlier_coords_with_eps, merge_outlier_coords_with_empirical,
    project_orthogonal_two_pass, softcapped_gate_fn, softcapped_swiglu, softcapped_up_fn,
    unweighted_rms_jacobian, unweighted_rms_jvp, unweighted_rms_norm, unweighted_rms_scale,
    weighted_rms_norm, BlockAttnResForwardResult, BlockAttnResJacobianResult, CodaReadoutOptions,
    CodaReadoutTarget, InklingReaderQueryBank, ShortConvWeights, MIN_STATIC_SCONV_CURSOR_GAIN,
};
pub use recipe::{
    build_inkling_export_plan, build_inkling_export_plan_with_shortconv,
    compile_inkling_full_stack_exo_manifest, compile_inkling_two_tier_exo_manifest,
    distill_counterfactual_siblings_at_k_div, first_token_divergence, CompiledInklingExoManifest,
    CompiledInklingFullStackManifest, CorePassRegime, CounterfactualDistillationSplit,
    CounterfactualSiblingPair, ExoPayloadLayer23Capture, ExoPayloadStarterContrast,
    FullStackSiteDisposition, InklingFullStackExoRecipe, InklingFullStackSiteObligation,
    InklingTwoTierExoRecipe, DEFAULT_EXO_PAYLOAD_CHANNELS, PASS_SCALE_READOUT_P3,
    PASS_SCALE_TELEGRAPH_P12,
};
pub use router_and_diode::{
    audit_router_bias_candidate, compile_inkling_zener_diode_slot, compile_static_moe_router_row,
    evaluate_conformal_diode_repo_cv, shannon_entropy_weighted_kl_from_logits,
    shannon_entropy_weighted_kl_from_probs, simulate_inkling_topk_router, split_spherical_subcones,
    verify_disjoint_repo_groups, CompiledInklingSlot, CompiledInklingSlotBundle,
    ConformalRepoCvReport, DeadlockedRouterBiasError, DiodeTargets, EntropyWeightedKlReport,
    Gate1SlotDiagnostics, InklingRouterSimulation, RouterBiasAudit, SplitConformalThreshold,
    StaticRouterOptions, StaticRouterRowResult, DEFAULT_CONFORMAL_ALPHA,
    DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, MAX_GATE1_CONFORMAL_ALPHA,
};
pub use vocab_isa::{
    compile_channel_embed_row, compile_exo_isa_vocab_patches,
    compile_exo_isa_vocab_patches_multidepth, compile_role_envelope_vocab_patches,
    patch_inkling_tokenizer_files, probe_h_final_channel_separability,
    project_embed_to_modula_sphere, project_unembed_to_unit_sphere, verify_exo_isa_in_bounds,
    ChannelSeparabilityReport, ExoIsaBoundsReport, IsaDepthBucket, MultiDepthVocabMetadata,
    RewrittenTokenizerMap, VocabIsaCompileOptions, UNUSED_IN_BOUNDS_TOKEN_IDS,
};
pub use skeleton::{
    canonicalize_skeleton_tensor_key, extract_inkling_skeleton, simulate_surgery_against_skeleton,
    simulate_surgery_from_skeleton_path, HydratedInklingSkeleton, HydratedLabStatesBundle,
    SkeletonExtractionReceipt, SkeletonKeyLayout, SkeletonSimulationReport,
    SkeletonSiteAuditReport, SkeletonSiteAuditSpec, SkeletonSurgerySpec, SkeletonVocabMetadata,
    DEFAULT_SKELETON_NULLSPACE_TOL, PORTIA_INKLING_SKELETON_SCHEMA_V1,
};

use crate::error::V2CompilerError;
use crate::model_identity::INKLING_2_MINI_MODEL_ID;
use crate::numerics::StateMatrix;
use crate::wire::WireVocabChannelPatchJson;
use faer::linalg::matmul::matmul;
use faer::prelude::Solve;
use faer::{Accum, Mat, Par};
pub use portia_core::exo::INKLING_2_MINI_HIDDEN_SIZE;
use portia_core::exo::{Visit41DeflationWireSpec, INKLING_UNPADDED_VOCAB_SIZE};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const INKLING_HIDDEN_SIZE: usize = INKLING_2_MINI_HIDDEN_SIZE;
pub const INKLING_MOE_INTERMEDIATE_SIZE: usize = 1_152;
pub const INKLING_NUM_LAYERS: usize = 24;
pub const INKLING_BLOCK_SIZE: usize = 6;
pub const INKLING_LOOP_START: usize = 6;
pub const INKLING_LOOP_END: usize = 18;
pub const INKLING_NUM_LOOP_PASSES: usize = 3;
pub const INKLING_CODA_START: usize = 18;
pub const INKLING_CODA_FINAL_LAYER: usize = 23;
pub const INKLING_NUM_EXPERTS: usize = 128;
pub const INKLING_TOP_K_EXPERTS: usize = 8;
pub const INKLING_ROUTED_SCALING_FACTOR: f64 = 8.0;
pub const INKLING_GATE_SOFTCAP: f64 = 4.0;
pub const INKLING_UP_SOFTCAP: f64 = 25.0;
pub const INKLING_LOGIT_SOFTCAP: f64 = 30.0;
pub const INKLING_RMS_EPS: f64 = 1e-6;
pub const SCONV_KERNEL_SIZE: usize = 4;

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

/// Load a `[k, D]` `Dtype::F32` `"basis"` matrix from a content-addressed `Visit-41` `.safetensors` file.
pub fn read_visit41_basis_safetensors(path: &Path) -> Result<Vec<Vec<f32>>, InklingCompilerError> {
    let bytes = std::fs::read(path).map_err(|e| InklingCompilerError::SkeletonIo {
        path: path.to_path_buf(),
        detail: format!("reading Visit-41 basis safetensors: {e}"),
    })?;
    let archive =
        SafeTensors::deserialize(&bytes).map_err(|e| InklingCompilerError::SkeletonIo {
            path: path.to_path_buf(),
            detail: format!("corrupt deflation .safetensors: {e}"),
        })?;
    let view = archive
        .tensor("basis")
        .map_err(|e| InklingCompilerError::SkeletonIo {
            path: path.to_path_buf(),
            detail: format!("missing tensor `basis`: {e}"),
        })?;
    let &[k, d] = view.shape() else {
        return Err(InklingCompilerError::SkeletonIo {
            path: path.to_path_buf(),
            detail: format!("expected 2D [k, D] `basis` tensor, got {:?}", view.shape()),
        });
    };
    if view.dtype() != Dtype::F32 {
        return Err(InklingCompilerError::SkeletonIo {
            path: path.to_path_buf(),
            detail: format!("expected Dtype::F32 on `basis`, got {:?}", view.dtype()),
        });
    }
    let mut rows = Vec::with_capacity(k);
    if d == 0 {
        rows.resize(k, Vec::new());
        return Ok(rows);
    }
    for row_bytes in view.data().chunks_exact(d * 4) {
        let mut row = Vec::with_capacity(d);
        for ch in row_bytes.chunks_exact(4) {
            let val = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            if !val.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "read_visit41_basis_safetensors",
                });
            }
            row.push(val);
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Hydrate `spec.prior_whitened_vectors` inline from `spec.safetensors_path` and clear
/// `safetensors_path`, `spec_sha16`, and `safetensors_blob_sha256` so SSH stdio workers receive
/// self-contained wire JSON and never attempt to read a missing host-local `.safetensors` file on
/// remote cache miss.
pub fn hydrate_visit41_wire_spec_inline(
    spec: &mut Visit41DeflationWireSpec,
) -> Result<(), InklingCompilerError> {
    if spec.prior_whitened_vectors.is_empty() {
        if let Some(ref st_path) = spec.safetensors_path {
            spec.prior_whitened_vectors = read_visit41_basis_safetensors(st_path)?;
        }
    }
    spec.safetensors_path = None;
    spec.spec_sha16 = None;
    spec.safetensors_blob_sha256 = None;
    Ok(())
}

/// Errors emitted by the `Inkling2Loop` weight-space compiler suite.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum InklingCompilerError {
    #[error(transparent)]
    DeadlockedRouterBias(#[from] DeadlockedRouterBiasError),

    #[error("router candidate_bias ({candidate_bias:.5}) >= b_(k) - eps_bg ({upper_bound:.5}): {reason}")]
    RouterBiasExceedsBackgroundCeiling {
        candidate_bias: f64,
        upper_bound: f64,
        reason: String,
    },

    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },

    #[error("empty input in {context}")]
    EmptyInput { context: &'static str },

    #[error("non-finite value detected in {context}")]
    NonFinite { context: &'static str },

    #[error("singular post_mlp_convolution tap at coord {coord}: |1 + w_conv0| = {abs_denom:.3e} < 1e-6")]
    SingularShortConvTap { coord: usize, abs_denom: f64 },

    #[error("degenerate readout in {context}: {reason}")]
    DegenerateReadout {
        context: &'static str,
        reason: String,
    },

    #[error("invalid specification in {context}: {reason}")]
    InvalidSpec {
        context: &'static str,
        reason: String,
    },

    #[error("linear algebra decomposition or solve failed in {context}")]
    LinearSolveFailed { context: &'static str },

    #[error("vocabulary ISA bounds violation: {reason}")]
    VocabBounds { reason: String },

    #[error("skeleton I/O or format error at {path}: {detail}")]
    SkeletonIo {
        path: std::path::PathBuf,
        detail: String,
    },

    #[error(transparent)]
    Wire(#[from] V2CompilerError),
}

impl InklingCompilerError {
    #[must_use]
    pub fn into_v2_error(self) -> V2CompilerError {
        match self {
            Self::Wire(w) => w,
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => V2CompilerError::DimensionMismatch {
                context,
                expected,
                actual,
            },
            Self::NonFinite { context } => V2CompilerError::NonFiniteValue { context },
            other => V2CompilerError::InvalidConfig {
                context: "inkling_compiler",
                reason: other.to_string(),
            },
        }
    }
}

/// Parsed `Inkling-2-Mini` / `Inkling2Loop` architecture dimensions (`moe_intermediate_size` defaults
/// to `1152` on live `Inkling-2-Mini`, supporting arbitrary widths for mini test checkpoints).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InklingCheckpointConfig {
    pub model_id: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub n_routed_experts: usize,
    pub top_k_experts: usize,
    pub conv_kernel_size: usize,
    pub unpadded_vocab_size: usize,
}

impl Default for InklingCheckpointConfig {
    fn default() -> Self {
        Self {
            model_id: INKLING_2_MINI_MODEL_ID.to_string(),
            hidden_size: INKLING_HIDDEN_SIZE,
            moe_intermediate_size: INKLING_MOE_INTERMEDIATE_SIZE,
            num_hidden_layers: INKLING_NUM_LAYERS,
            n_routed_experts: INKLING_NUM_EXPERTS,
            top_k_experts: INKLING_TOP_K_EXPERTS,
            conv_kernel_size: SCONV_KERNEL_SIZE,
            unpadded_vocab_size: INKLING_UNPADDED_VOCAB_SIZE,
        }
    }
}

impl InklingCheckpointConfig {
    /// Parse `config.json` (inspecting `text_config` when present, preferring `moe_intermediate_size`).
    pub fn from_config_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let sec = val
            .get("text_config")
            .filter(|tc| tc.is_object())
            .unwrap_or(val);
        let get_usize = |keys: &[&str], default: usize| -> usize {
            for &k in keys {
                if let Some(n) = sec.get(k).or_else(|| val.get(k)).and_then(|v| v.as_u64()) {
                    return n as usize;
                }
            }
            default
        };
        let hidden_size = get_usize(&["hidden_size"], INKLING_HIDDEN_SIZE);
        let moe_intermediate_size = get_usize(
            &["moe_intermediate_size", "intermediate_size"],
            INKLING_MOE_INTERMEDIATE_SIZE,
        );
        let num_hidden_layers = get_usize(&["num_hidden_layers"], INKLING_NUM_LAYERS);
        let n_routed_experts = get_usize(
            &["n_routed_experts", "num_local_experts"],
            INKLING_NUM_EXPERTS,
        );
        let top_k_experts = get_usize(&["num_experts_per_tok", "top_k"], INKLING_TOP_K_EXPERTS);
        let conv_kernel_size = get_usize(
            &["conv_kernel_size", "sconv_kernel_size"],
            SCONV_KERNEL_SIZE,
        );
        let unpadded_vocab_size = get_usize(&["unpadded_vocab_size"], INKLING_UNPADDED_VOCAB_SIZE);

        if hidden_size == 0 || moe_intermediate_size == 0 || num_hidden_layers == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingCheckpointConfig::from_config_json_value",
                reason: "hidden_size, moe_intermediate_size, and num_hidden_layers must be > 0"
                    .to_string(),
            });
        }
        Ok(Self {
            model_id: INKLING_2_MINI_MODEL_ID.to_string(),
            hidden_size,
            moe_intermediate_size,
            num_hidden_layers,
            n_routed_experts,
            top_k_experts,
            conv_kernel_size,
            unpadded_vocab_size,
        })
    }

    pub fn from_config_json_str(raw: &str) -> Result<Self, InklingCompilerError> {
        let val: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| InklingCompilerError::InvalidSpec {
                context: "InklingCheckpointConfig::from_config_json_str",
                reason: e.to_string(),
            })?;
        Self::from_config_json_value(&val)
    }

    pub fn from_checkpoint_dir(checkpoint_dir: &Path) -> Result<Self, InklingCompilerError> {
        let path = checkpoint_dir.join("config.json");
        let raw =
            std::fs::read_to_string(&path).map_err(|e| InklingCompilerError::InvalidSpec {
                context: "InklingCheckpointConfig::from_checkpoint_dir",
                reason: format!("reading {}: {e}", path.display()),
            })?;
        Self::from_config_json_str(&raw)
    }
}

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
    pub layer_idx: usize,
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

/// Extract full-rank (`rtol = 1e-12`, zero artificial rank truncation) orthonormal row-space basis
/// `B` of shape `(r, d)` (`B * B^T = I_r`) via `faer` thin SVD.
pub(crate) fn row_subspace_basis(
    blocks: &[&StateMatrix],
    rtol: f64,
) -> Result<Mat<f64>, InklingCompilerError> {
    let Some(first) = blocks.first() else {
        return Err(InklingCompilerError::EmptyInput {
            context: "row_subspace_basis",
        });
    };
    let d = first.hidden_dim();
    let total_rows: usize = blocks.iter().map(|b| b.nrows()).sum();
    if total_rows == 0 || d == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "row_subspace_basis",
        });
    }
    for b in blocks {
        if b.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "row_subspace_basis",
                expected: d,
                actual: b.hidden_dim(),
            });
        }
    }
    let mut all_mat = Mat::<f64>::zeros(total_rows, d);
    let mut row_cursor = 0usize;
    for b in blocks {
        for r in 0..b.nrows() {
            let src = b.row(r);
            for c in 0..d {
                all_mat[(row_cursor, c)] = src[c];
            }
            row_cursor += 1;
        }
    }
    let svd = all_mat
        .thin_svd()
        .map_err(|_| InklingCompilerError::LinearSolveFailed {
            context: "row_subspace_basis::thin_svd",
        })?;
    let s_diag = svd.S().column_vector();
    let v_mat = svd.V();
    if s_diag.nrows() == 0 {
        return Err(InklingCompilerError::EmptyInput {
            context: "row_subspace_basis::singular_values",
        });
    }
    let s0 = s_diag[0];
    if !s0.is_finite() || s0 <= 1e-15 {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "row_subspace_basis",
            reason: format!("leading singular value s0={s0:.3e} <= 1e-15"),
        });
    }
    let cutoff = rtol.max(0.0) * s0;
    let kept: Vec<usize> = (0..s_diag.nrows())
        .filter(|&k| s_diag[k] > cutoff)
        .collect();
    if kept.is_empty() {
        return Err(InklingCompilerError::DegenerateReadout {
            context: "row_subspace_basis",
            reason: "no singular values exceeded cutoff".to_string(),
        });
    }
    Ok(Mat::from_fn(kept.len(), d, |i, j| v_mat[(j, kept[i])]))
}

/// Project `(n, d)` `StateMatrix` onto `(r, d)` row-basis `basis`: returns `Z = X * basis^T` of shape `(n, r)`.
pub(crate) fn project_rows_onto_basis(mat: &StateMatrix, basis: &Mat<f64>) -> Mat<f64> {
    let x = mat.to_faer();
    let mut z = Mat::<f64>::zeros(mat.nrows(), basis.nrows());
    matmul(
        z.as_mut(),
        Accum::Replace,
        x.as_ref(),
        basis.as_ref().transpose(),
        1.0,
        Par::Seq,
    );
    z
}

/// Project a single `d`-dimensional vector `v` onto `(r, d)` row-basis `basis`: returns `basis * v` in `R^r`.
pub(crate) fn project_vec_onto_basis(v: &[f64], basis: &Mat<f64>) -> Vec<f64> {
    let r = basis.nrows();
    let d = basis.ncols();
    debug_assert_eq!(v.len(), d);
    (0..r)
        .map(|i| (0..d).map(|j| basis[(i, j)] * v[j]).sum())
        .collect()
}

/// Lift an `r`-dimensional subspace vector `theta` back to `R^d`: returns `w = basis^T * theta`.
pub(crate) fn lift_from_basis(basis: &Mat<f64>, theta: &[f64]) -> Vec<f64> {
    let r = basis.nrows();
    let d = basis.ncols();
    debug_assert_eq!(theta.len(), r);
    let mut out = vec![0.0_f64; d];
    for i in 0..r {
        let ti = theta[i];
        for j in 0..d {
            out[j] += basis[(i, j)] * ti;
        }
    }
    out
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
