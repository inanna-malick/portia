use crate::error::V2CompilerError;
use serde::{Deserialize, Serialize};
use portia_core::LayerIndex;

#[derive(Deserialize)]
struct RawGqaWindow {
    upstream_mlp: LayerIndex,
    target_gqa: LayerIndex,
}

/// Sealed causal `(MLP u -> GQA g)` hardware window (`upstream_mlp < target_gqa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawGqaWindow")]
pub struct GqaWindow {
    upstream_mlp: LayerIndex,
    target_gqa: LayerIndex,
}

impl GqaWindow {
    pub fn new(upstream_mlp: LayerIndex, target_gqa: LayerIndex) -> Result<Self, V2CompilerError> {
        if upstream_mlp >= target_gqa {
            return Err(V2CompilerError::NonCausalLayerHop {
                rule: "GqaWindow".to_string(),
                upstream: upstream_mlp.get(),
                downstream: target_gqa.get(),
            });
        }
        Ok(Self {
            upstream_mlp,
            target_gqa,
        })
    }

    pub fn before_gqa(target_gqa: LayerIndex) -> Result<Self, V2CompilerError> {
        let gqa = target_gqa.get();
        if gqa == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "GqaWindow::before_gqa",
                reason: "target_gqa must be >= 1 so an upstream MLP layer exists".to_string(),
            });
        }
        Ok(Self {
            upstream_mlp: LayerIndex::new(gqa - 1),
            target_gqa,
        })
    }

    pub fn qwen35_window(
        target_gqa: LayerIndex,
        num_layers: usize,
    ) -> Result<Self, V2CompilerError> {
        let gqa = target_gqa.get();
        if gqa >= num_layers || gqa % 4 != 3 {
            return Err(V2CompilerError::InvalidConfig {
                context: "GqaWindow::qwen35_window",
                reason: format!(
                    "Qwen3.5 GQA layer {gqa} must satisfy layer % 4 == 3 and layer < {num_layers}"
                ),
            });
        }
        Self::before_gqa(target_gqa)
    }

    #[inline]
    #[must_use]
    pub const fn upstream_mlp(self) -> LayerIndex {
        self.upstream_mlp
    }

    #[inline]
    #[must_use]
    pub const fn target_gqa(self) -> LayerIndex {
        self.target_gqa
    }
}

impl TryFrom<RawGqaWindow> for GqaWindow {
    type Error = V2CompilerError;
    fn try_from(raw: RawGqaWindow) -> Result<Self, Self::Error> {
        Self::new(raw.upstream_mlp, raw.target_gqa)
    }
}
