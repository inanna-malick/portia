//! Total 4D Vector-Space Operator Algebra (`Add`, `Sub`, `Neg`, `Mul<f64>`) on [`EpistemicAxis`]
//! and [`EpistemicWeights`] (`[f64; 4]`) with Boundary Validation to [`EpistemicProjection`] (`discovery::epistemic_ops`).

use crate::discovery::epistemic_codebook::{EpistemicAxis, EpistemicProjection, EpistemicWeights};
use crate::error::V2CompilerError;
use std::ops::{Add, Mul, Neg, Sub};

/// Conversion trait accepted by [`crate::ir::EpistemicBus::read`] so callers can pass an
/// [`EpistemicAxis`], a linear [`EpistemicWeights`] expression (`Provenance - 0.75 * Verification`),
/// or a pre-validated [`EpistemicProjection`].
pub trait IntoEpistemicProjection {
    fn into_epistemic_projection(self) -> Result<EpistemicProjection, V2CompilerError>;
}

impl IntoEpistemicProjection for EpistemicAxis {
    #[inline]
    fn into_epistemic_projection(self) -> Result<EpistemicProjection, V2CompilerError> {
        Ok(EpistemicProjection::from_axis(self))
    }
}

impl IntoEpistemicProjection for EpistemicWeights {
    #[inline]
    fn into_epistemic_projection(self) -> Result<EpistemicProjection, V2CompilerError> {
        EpistemicProjection::from_weights(self)
    }
}

impl IntoEpistemicProjection for EpistemicProjection {
    #[inline]
    fn into_epistemic_projection(self) -> Result<EpistemicProjection, V2CompilerError> {
        Ok(self)
    }
}

impl IntoEpistemicProjection for Result<EpistemicProjection, V2CompilerError> {
    #[inline]
    fn into_epistemic_projection(self) -> Result<EpistemicProjection, V2CompilerError> {
        self
    }
}

impl From<EpistemicAxis> for EpistemicWeights {
    #[inline]
    fn from(axis: EpistemicAxis) -> Self {
        Self::unit(axis)
    }
}

impl From<EpistemicAxis> for EpistemicProjection {
    #[inline]
    fn from(axis: EpistemicAxis) -> Self {
        Self::from_axis(axis)
    }
}

impl Neg for EpistemicAxis {
    type Output = EpistemicWeights;
    #[inline]
    fn neg(self) -> Self::Output {
        -EpistemicWeights::unit(self)
    }
}

impl Mul<f64> for EpistemicAxis {
    type Output = EpistemicWeights;
    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        EpistemicWeights::unit(self) * rhs
    }
}

impl Mul<EpistemicAxis> for f64 {
    type Output = EpistemicWeights;
    #[inline]
    fn mul(self, rhs: EpistemicAxis) -> Self::Output {
        rhs * self
    }
}

impl Add<EpistemicAxis> for EpistemicAxis {
    type Output = EpistemicWeights;
    #[inline]
    fn add(self, rhs: EpistemicAxis) -> Self::Output {
        EpistemicWeights::unit(self) + EpistemicWeights::unit(rhs)
    }
}

impl Sub<EpistemicAxis> for EpistemicAxis {
    type Output = EpistemicWeights;
    #[inline]
    fn sub(self, rhs: EpistemicAxis) -> Self::Output {
        EpistemicWeights::unit(self) - EpistemicWeights::unit(rhs)
    }
}

impl Add<EpistemicWeights> for EpistemicAxis {
    type Output = EpistemicWeights;
    #[inline]
    fn add(self, rhs: EpistemicWeights) -> Self::Output {
        EpistemicWeights::unit(self) + rhs
    }
}

impl Sub<EpistemicWeights> for EpistemicAxis {
    type Output = EpistemicWeights;
    #[inline]
    fn sub(self, rhs: EpistemicWeights) -> Self::Output {
        EpistemicWeights::unit(self) - rhs
    }
}

impl Neg for EpistemicWeights {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        let [a, b, c, d] = self.0;
        Self([-a, -b, -c, -d])
    }
}

impl Mul<f64> for EpistemicWeights {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        let [a, b, c, d] = self.0;
        Self([a * rhs, b * rhs, c * rhs, d * rhs])
    }
}

impl Mul<EpistemicWeights> for f64 {
    type Output = EpistemicWeights;
    #[inline]
    fn mul(self, rhs: EpistemicWeights) -> Self::Output {
        rhs * self
    }
}

impl Add<EpistemicAxis> for EpistemicWeights {
    type Output = Self;
    #[inline]
    fn add(self, rhs: EpistemicAxis) -> Self::Output {
        self + Self::unit(rhs)
    }
}

impl Sub<EpistemicAxis> for EpistemicWeights {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: EpistemicAxis) -> Self::Output {
        self - Self::unit(rhs)
    }
}

impl Add<EpistemicWeights> for EpistemicWeights {
    type Output = Self;
    #[inline]
    fn add(self, rhs: EpistemicWeights) -> Self::Output {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl Sub<EpistemicWeights> for EpistemicWeights {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: EpistemicWeights) -> Self::Output {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}
