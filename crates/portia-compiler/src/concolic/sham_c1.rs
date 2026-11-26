//! Placement-matched random-direction `sham_c1` control generator across widened SwiGLU slots,
//! native-width slot replacements, and `Q_prot`-projected dense/vocabulary edits (`concolic::sham_c1`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::wire::WireCartridgeManifestJson;
use serde::{Deserialize, Serialize};

/// Placement-matched `sham_c1` specification matching exact parameter count, Frobenius norm,
/// layer indices, and protection subspace of an active intervention.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "placement", rename_all = "snake_case")]
pub enum ShamC1PlacementSpec {
    WidenedSwiglu {
        active_manifest: Box<WireCartridgeManifestJson>,
    },
    NativeSlotReplace {
        layer_idx: usize,
        slot_indices: Vec<usize>,
        gate_row_norms: Vec<f64>,
        up_row_norms: Vec<f64>,
        down_col_norms: Vec<f64>,
        hidden_dim: usize,
    },
    ProtectedDenseOrVocab {
        rows: usize,
        cols: usize,
        frobenius_norm: f64,
        is_qwen3_vocab: bool,
        touched_vocab_ids: Vec<u32>,
    },
}

/// Receipt proving norm-matching and orthogonality to the active direction & protected subspace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShamC1ControlReceipt {
    pub seed: u64,
    pub placement_kind: String,
    pub target_frobenius_norm: f64,
    pub emitted_frobenius_norm: f64,
    pub max_cosine_with_active: f64,
    pub protected_subspace_leak_l2: f64,
}

/// Compile a deterministic, placement-matched `sham_c1` control orthogonal to `q_protected`
/// (and forbidding Qwen3 FIM token IDs `151659..=151664` on vocabulary shams).
pub fn compile_placement_matched_sham_c1(
    _spec: &ShamC1PlacementSpec,
    _q_protected: Option<&OrthonormalSubspace>,
    _seed: u64,
) -> Result<(Option<WireCartridgeManifestJson>, Vec<f64>, ShamC1ControlReceipt), V2CompilerError> {
    todo!("Brick 2B3: placement-matched sham_c1 control compiler")
}
