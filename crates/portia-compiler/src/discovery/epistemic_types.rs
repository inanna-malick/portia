//! 4-Axis Epistemic Types (`EpistemicAxis`, Total Vector Space `EpistemicWeights([f64; 4])`,
//! and Validated Non-Zero `EpistemicProjection([f64; 4])`) (`discovery::epistemic_types`).

use crate::error::V2CompilerError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Composable orthogonal ternary (`+1 / 0 / -1`) epistemic trait axes stamped into `W_K` on
/// inline tokens ($t < T$) and projected by `W_Q` query readers at decision cursors ($T$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EpistemicAxis {
    #[serde(alias = "provenance")]
    Provenance = 0,
    #[serde(alias = "syntactic_role")]
    SyntacticRole = 1,
    #[serde(alias = "verification")]
    Verification = 2,
    #[serde(alias = "governance")]
    Governance = 3,
}

impl EpistemicAxis {
    pub const ALL: [Self; 4] = [
        Self::Provenance,
        Self::SyntacticRole,
        Self::Verification,
        Self::Governance,
    ];

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Provenance => "Provenance",
            Self::SyntacticRole => "SyntacticRole",
            Self::Verification => "Verification",
            Self::Governance => "Governance",
        }
    }
}

impl fmt::Display for EpistemicAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Total 4D real vector space ($\mathbb{R}^4$) over [`EpistemicAxis`] satisfying exact linear laws
/// (`0.0 * x == ZERO`, `x - x == ZERO`, associativity, and distributivity) before boundary validation.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct EpistemicWeights(pub [f64; 4]);

impl EpistemicWeights {
    pub const ZERO: Self = Self([0.0; 4]);

    #[inline]
    #[must_use]
    pub const fn unit(axis: EpistemicAxis) -> Self {
        let mut w = [0.0; 4];
        w[axis.index()] = 1.0;
        Self(w)
    }

    #[inline]
    #[must_use]
    pub const fn get(self, axis: EpistemicAxis) -> f64 {
        self.0[axis.index()]
    }

    pub fn into_projection(self) -> Result<EpistemicProjection, V2CompilerError> {
        EpistemicProjection::from_weights(self)
    }

    pub(crate) const fn as_proj_unchecked(self) -> EpistemicProjection {
        EpistemicProjection(self.0)
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawEpistemicProjection {
    Map(BTreeMap<EpistemicAxis, f64>),
    Arr([f64; 4]),
}

/// Validated non-zero finite linear projection over [`EpistemicAxis`] (`[f64; 4]`, `||w||_∞ > 1e-12`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "RawEpistemicProjection",
    into = "BTreeMap<EpistemicAxis, f64>"
)]
pub struct EpistemicProjection(pub(crate) [f64; 4]);

impl EpistemicProjection {
    #[inline]
    #[must_use]
    pub const fn from_axis(axis: EpistemicAxis) -> Self {
        EpistemicWeights::unit(axis).as_proj_unchecked()
    }

    pub fn from_weights(weights: EpistemicWeights) -> Result<Self, V2CompilerError> {
        let mut clean = [0.0_f64; 4];
        let mut has_nonzero = false;
        for (idx, &w) in weights.0.iter().enumerate() {
            if !w.is_finite() {
                return Err(V2CompilerError::InvalidConfig {
                    context: "EpistemicProjection",
                    reason: format!(
                        "axis `{}` weight must be finite, got {w}",
                        EpistemicAxis::ALL[idx]
                    ),
                });
            }
            if w.abs() > 1e-12 {
                clean[idx] = w;
                has_nonzero = true;
            }
        }
        if !has_nonzero {
            return Err(V2CompilerError::InvalidConfig {
                context: "EpistemicProjection",
                reason: "projection must have at least one non-zero EpistemicAxis weight"
                    .to_string(),
            });
        }
        Ok(Self(clean))
    }

    pub fn axis(axis: EpistemicAxis, weight: f64) -> Result<Self, V2CompilerError> {
        Self::weighted([(axis, weight)])
    }

    pub fn weighted<I: IntoIterator<Item = (EpistemicAxis, f64)>>(
        iter: I,
    ) -> Result<Self, V2CompilerError> {
        let mut arr = [0.0_f64; 4];
        let mut count = 0usize;
        for (axis, w) in iter {
            if !w.is_finite() || w.abs() <= 1e-12 {
                return Err(V2CompilerError::InvalidConfig {
                    context: "EpistemicProjection",
                    reason: format!("axis `{axis}` weight must be finite and non-zero, got {w}"),
                });
            }
            arr[axis.index()] = w;
            count += 1;
        }
        if count == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "EpistemicProjection",
                reason: "projection must reference at least one EpistemicAxis".to_string(),
            });
        }
        Self::from_weights(EpistemicWeights(arr))
    }

    #[inline]
    #[must_use]
    pub const fn weights_array(&self) -> &[f64; 4] {
        &self.0
    }

    #[inline]
    #[must_use]
    pub const fn weight(&self, axis: EpistemicAxis) -> f64 {
        self.0[axis.index()]
    }

    #[must_use]
    pub fn weights_map(&self) -> BTreeMap<EpistemicAxis, f64> {
        self.iter().collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (EpistemicAxis, f64)> + '_ {
        EpistemicAxis::ALL
            .into_iter()
            .filter_map(|ax| (self.0[ax.index()].abs() > 1e-12).then_some((ax, self.0[ax.index()])))
    }

    pub fn validate(&self) -> Result<&Self, V2CompilerError> {
        let _ = Self::from_weights(EpistemicWeights(self.0))?;
        Ok(self)
    }
}

impl TryFrom<RawEpistemicProjection> for EpistemicProjection {
    type Error = V2CompilerError;
    fn try_from(value: RawEpistemicProjection) -> Result<Self, Self::Error> {
        match value {
            RawEpistemicProjection::Map(m) => Self::weighted(m),
            RawEpistemicProjection::Arr(a) => Self::from_weights(EpistemicWeights(a)),
        }
    }
}

impl TryFrom<EpistemicWeights> for EpistemicProjection {
    type Error = V2CompilerError;
    fn try_from(value: EpistemicWeights) -> Result<Self, Self::Error> {
        Self::from_weights(value)
    }
}

impl TryFrom<BTreeMap<EpistemicAxis, f64>> for EpistemicProjection {
    type Error = V2CompilerError;
    fn try_from(value: BTreeMap<EpistemicAxis, f64>) -> Result<Self, Self::Error> {
        Self::weighted(value)
    }
}

impl From<EpistemicProjection> for BTreeMap<EpistemicAxis, f64> {
    fn from(value: EpistemicProjection) -> Self {
        value.weights_map()
    }
}

impl From<EpistemicProjection> for EpistemicWeights {
    fn from(value: EpistemicProjection) -> Self {
        Self(value.0)
    }
}
