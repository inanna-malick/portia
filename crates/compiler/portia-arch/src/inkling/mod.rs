//! Inkling checkpoint configuration and runtime artifact I/O.

pub mod d1_bundle;
use crate::error::V2CompilerError;
use crate::model_identity::INKLING_2_MINI_MODEL_ID;
pub use d1_bundle::hydrated::HydratedLabStatesBundle;
use portia_core::exo::{
    INKLING_2_MINI_HIDDEN_SIZE, INKLING_UNPADDED_VOCAB_SIZE, Visit41DeflationWireSpec,
};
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

/// Raised when a candidate post-sigmoid `e_score_correction_bias` (`sigma(z) + b`) cannot enter `top-k`
/// on positive cursors (for example, pre-activation `-8.0` where `sigma(z) - 8.0 <= -7.0 < tau_8`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error("DeadlockedRouterBiasError: {reason}")]
pub struct DeadlockedRouterBiasError {
    pub candidate_bias: f64,
    pub b_kth: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub reason: String,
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

    #[error(
        "router candidate_bias ({candidate_bias:.5}) >= b_(k) - eps_bg ({upper_bound:.5}): {reason}"
    )]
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

    #[error(
        "singular post_mlp_convolution tap at coord {coord}: |1 + w_conv0| = {abs_denom:.3e} < 1e-6"
    )]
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

/// Solver-independent 3D `Inkling2Loop` `.safetensors` widen-plan builder contract.
///
/// Defined directly from the concrete `export_safetensors/staging.rs` interface so
/// `portia-compiler-inkling` and `portia-compiler` compile as parallel sibling crates
/// with zero `portia-compiler -> portia-compiler-inkling` (`Arrow`/`Parquet`) edge,
/// composed at top-level callers (`portia-cli`).
pub trait Inkling3dExportPlanner: Send + Sync + std::fmt::Debug {
    fn build_widen_plan(
        &self,
        checkpoint_dir: &Path,
        cart: &crate::wire::WireSiteCartridgeManifestJson,
        selected_banks: &std::collections::BTreeSet<portia_core::WireBankKey>,
        hidden_size: usize,
        skeleton_safetensors: Option<&Path>,
        pad_experts_to_multiple: Option<usize>,
        copy_unmodified_shards: bool,
    ) -> anyhow::Result<safetensors_surgeon::InklingMoEWidenPlan>;

    fn exo_isa_tokenizer_rewrites(
        &self,
    ) -> anyhow::Result<Vec<safetensors_surgeon::inkling::SpecialTokenRewriteSpec>>;
}
