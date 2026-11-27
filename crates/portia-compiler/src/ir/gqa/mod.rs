//! Validated GQA window, non-empty head sets, & disjoint head partitions (`symbolic_copy` vs
//! `broad_semantic`) (`ir::gqa_window`).

pub mod pointer_actuation;

pub use self::pointer_actuation::PointerActuation;

use crate::error::V2CompilerError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub use portia_arch::wire::audit::window::GqaWindow;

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
