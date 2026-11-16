//! Validated GQA window, non-empty head sets, & disjoint head partitions (`symbolic_copy` vs
//! `broad_semantic`) (`ir::gqa_window`).

pub mod pointer_actuation;

pub use self::pointer_actuation::PointerActuation;

use crate::error::V2CompilerError;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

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

/// Sealed non-empty, duplicate-free GQA head index list validated against `num_q_heads`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "Vec<usize>", into = "Vec<usize>")]
pub struct NonEmptyHeads(Vec<usize>);

impl NonEmptyHeads {
    pub fn try_new(heads: impl IntoIterator<Item = usize>) -> Result<Self, V2CompilerError> {
        let mut seen = BTreeSet::new();
        let mut vec = Vec::new();
        for h in heads {
            if !seen.insert(h) {
                return Err(V2CompilerError::InvalidConfig {
                    context: "NonEmptyHeads",
                    reason: format!("duplicate GQA head index {h}"),
                });
            }
            vec.push(h);
        }
        if vec.is_empty() {
            return Err(V2CompilerError::InvalidConfig {
                context: "NonEmptyHeads",
                reason: "head list must be non-empty".to_string(),
            });
        }
        Ok(Self(vec))
    }

    pub fn validated(
        heads: impl IntoIterator<Item = usize>,
        num_q_heads: usize,
    ) -> Result<Self, V2CompilerError> {
        let out = Self::try_new(heads)?;
        out.validate_for(num_q_heads)?;
        Ok(out)
    }

    pub fn validate_for(&self, num_q_heads: usize) -> Result<&Self, V2CompilerError> {
        for &h in &self.0 {
            if h >= num_q_heads {
                return Err(V2CompilerError::HeadOutOfRange {
                    head: h,
                    num_q_heads,
                });
            }
        }
        Ok(self)
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }
}

impl TryFrom<Vec<usize>> for NonEmptyHeads {
    type Error = V2CompilerError;
    fn try_from(value: Vec<usize>) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

impl From<NonEmptyHeads> for Vec<usize> {
    fn from(value: NonEmptyHeads) -> Self {
        value.0
    }
}

#[derive(Deserialize)]
struct RawHeadPartition {
    #[serde(alias = "copy")]
    symbolic_copy: Vec<usize>,
    #[serde(alias = "distractor")]
    broad_semantic: Vec<usize>,
}

/// Disjoint `symbolic_copy` vs `broad_semantic` GQA head partition, validated against `num_q_heads`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawHeadPartition")]
pub struct HeadPartition {
    #[serde(alias = "copy")]
    symbolic_copy: Vec<usize>,
    #[serde(alias = "distractor")]
    broad_semantic: Vec<usize>,
}

impl TryFrom<RawHeadPartition> for HeadPartition {
    type Error = V2CompilerError;
    fn try_from(raw: RawHeadPartition) -> Result<Self, Self::Error> {
        Self::disjoint(raw.symbolic_copy, raw.broad_semantic)
    }
}

impl HeadPartition {
    pub fn new(
        symbolic_copy: Vec<usize>,
        broad_semantic: Vec<usize>,
        num_q_heads: usize,
    ) -> Result<Self, V2CompilerError> {
        for &h in symbolic_copy.iter().chain(&broad_semantic) {
            if h >= num_q_heads {
                return Err(V2CompilerError::HeadOutOfRange {
                    head: h,
                    num_q_heads,
                });
            }
        }
        Self::disjoint(symbolic_copy, broad_semantic)
    }

    pub fn disjoint(
        symbolic_copy: Vec<usize>,
        broad_semantic: Vec<usize>,
    ) -> Result<Self, V2CompilerError> {
        if let Some(h) = symbolic_copy.iter().find(|h| broad_semantic.contains(h)) {
            return Err(V2CompilerError::HeadPartitionOverlap { head: *h });
        }
        Ok(Self {
            symbolic_copy,
            broad_semantic,
        })
    }

    pub fn validated_for(&self, num_q_heads: usize) -> Result<Self, V2CompilerError> {
        Self::new(
            self.symbolic_copy.clone(),
            self.broad_semantic.clone(),
            num_q_heads,
        )
    }

    pub fn effective(
        symbolic_copy: Vec<usize>,
        broad_semantic: Vec<usize>,
        num_q_heads: usize,
    ) -> Result<Self, V2CompilerError> {
        let mid = (num_q_heads / 2).max(1);
        let symbolic_copy = if symbolic_copy.is_empty() {
            (0..mid).collect()
        } else {
            symbolic_copy
        };
        let broad_semantic = if broad_semantic.is_empty() {
            (mid..num_q_heads).collect()
        } else {
            broad_semantic
        };
        Self::new(symbolic_copy, broad_semantic, num_q_heads)
    }

    #[must_use]
    pub fn symbolic_copy(&self) -> &[usize] {
        &self.symbolic_copy
    }

    #[must_use]
    pub fn broad_semantic(&self) -> &[usize] {
        &self.broad_semantic
    }

    #[must_use]
    pub fn copy(&self) -> &[usize] {
        &self.symbolic_copy
    }

    #[must_use]
    pub fn distractor(&self) -> &[usize] {
        &self.broad_semantic
    }
}
