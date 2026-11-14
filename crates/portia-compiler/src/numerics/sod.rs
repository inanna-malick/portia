//! Manifold-exact $\operatorname{SO}(d)$ Submerged Fiber-Latitude 2-Frame (`SubmergedFiberFrame`)
//! & Weighted 1-ULP `bf16` Nullspace Lattice Polish (`numerics::sod`).
//!
//! When `forbidden_nullspace` ($\mathcal{Q}_{\text{forb}}$) is non-empty, rotates strictly inside the
//! free-fiber small circle $\bar{\mathbf{h}}_{\text{forb}} + R_{\text{free}}(\cos\psi\,\hat{\mathbf{h}}_{\text{free}} + \sin\psi\,\hat{\mathbf{v}}_{\text{tan}})$
//! with $\sin\psi = (R / R_{\text{free}})\sin\theta$, placing **both** `w_down_rad` and `w_down_tan`
//! strictly inside $\ker(\mathcal{Q}_{\text{forb}}^\top)$ (`0.0` radial leak!) while preserving
//! $\|\bar{\mathbf{h}}_0 + \Delta\mathbf{h}_{\text{rad}} + \Delta\mathbf{h}_{\text{tan}}\|_2 == \|\bar{\mathbf{h}}_0\|_2$.

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use half::bf16;
use serde::{Deserialize, Serialize};

/// Geodesic rotation angle $\theta \in [-\theta_{\max}, \theta_{\max}]$ on the residual sphere $S^{d-1}(R)$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct ChordalAngleRad(f64);

impl ChordalAngleRad {
    /// Safe single-layer geodesic ceiling (`1.40 rad`) keeping $\cos\theta > 0.169$ and small-circle latitude well-conditioned.
    pub const SAFE_GEODESIC_MAX_RAD: f64 = 1.40;

    #[inline]
    #[must_use]
    pub const fn new(radians: f64) -> Self {
        assert!(radians.is_finite() && radians.abs() <= Self::SAFE_GEODESIC_MAX_RAD, "ChordalAngleRad::new out of range");
        Self(radians)
    }

    pub fn try_new(radians: f64) -> Result<Self, V2CompilerError> {
        if !radians.is_finite() || radians.abs() <= 1e-9 || radians.abs() > Self::SAFE_GEODESIC_MAX_RAD {
            return Err(V2CompilerError::InvalidConfig {
                context: "ChordalAngleRad::try_new",
                reason: format!(
                    "angle must satisfy 0 < |theta| <= {:.2} rad, got {radians}",
                    Self::SAFE_GEODESIC_MAX_RAD
                ),
            });
        }
        Ok(Self(radians))
    }

    #[inline]
    #[must_use]
    pub const fn radians(self) -> f64 {
        self.0
    }

    /// Even-radial step-back factor $\cos\theta - 1 \le 0$.
    #[inline]
    #[must_use]
    pub fn radial_coeff(self) -> f64 {
        self.0.cos() - 1.0
    }

    /// Odd-tangential step-forward factor $\sin\theta$.
    #[inline]
    #[must_use]
    pub fn tangential_coeff(self) -> f64 {
        self.0.sin()
    }
}

impl TryFrom<f64> for ChordalAngleRad {
    type Error = V2CompilerError;
    fn try_from(radians: f64) -> Result<Self, Self::Error> {
        if !radians.is_finite() || radians.abs() > Self::SAFE_GEODESIC_MAX_RAD {
            return Err(V2CompilerError::InvalidConfig {
                context: "ChordalAngleRad",
                reason: format!(
                    "angle must be finite with |theta| <= {:.2} rad, got {radians}",
                    Self::SAFE_GEODESIC_MAX_RAD
                ),
            });
        }
        Ok(Self(radians))
    }
}

impl From<ChordalAngleRad> for f64 {
    fn from(angle: ChordalAngleRad) -> Self {
        angle.0
    }
}

/// Certified 2-frame on $\operatorname{St}(d, 2)$ preserving residual L2 energy $\|\mathbf{h} + \Delta\mathbf{h}\|_2 == \|\mathbf{h}\|_2$
/// and keeping both radial and tangential legs inside $\ker(\mathcal{Q}_{\text{forb}}^\top)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StiefelChordalFrame {
    pub h_radial_hat: Vec<f64>,
    pub v_tangent_hat: Vec<f64>,
    pub residual_radius: f64,
    pub angle: ChordalAngleRad,
    #[serde(default)]
    pub effective_radius: f64,
    #[serde(default = "default_zero_angle")]
    pub effective_angle: ChordalAngleRad,
    pub orthogonality_err: f64,
    pub forbidden_leak_err: f64,
    #[serde(default)]
    pub radial_forbidden_leak_err: f64,
}

/// Canonical Round-3 alias emphasizing small-circle fiber latitude inside $\ker(\mathcal{Q}_{\text{forb}}^\top)$.
pub type SubmergedFiberFrame = StiefelChordalFrame;

const fn default_zero_angle() -> ChordalAngleRad {
    ChordalAngleRad(0.0)
}

impl StiefelChordalFrame {
    /// Build a certified Submerged Fiber-Latitude $(\hat{\mathbf{h}}_{\text{rad}}, \hat{\mathbf{v}}_{\text{tan}})$ frame.
    pub fn construct(
        rule_name: &str,
        pos_residuals: &StateMatrix,
        target_dir: &[f64],
        angle: ChordalAngleRad,
        forbidden_nullspace: Option<&OrthonormalSubspace>,
    ) -> Result<Self, V2CompilerError> {
        let d = pos_residuals.hidden_dim();
        if target_dir.len() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "StiefelChordalFrame::construct(target_dir)",
                expected: d,
                actual: target_dir.len(),
            });
        }
        if !angle.radians().is_finite() {
            return Err(V2CompilerError::NonFiniteValue {
                context: "StiefelChordalFrame::angle",
            });
        }

        let mean_h = pos_residuals.mean_row();
        let residual_radius = l2_norm(&mean_h);
        if residual_radius <= 1e-12 {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: rule_name.to_string(),
                norm: residual_radius,
            });
        }

        // Submerged Fiber-Latitude small-circle rotation when `q_forb` has rank > 0:
        // fails closed if free-fiber radius `R_free <= 0.25 * R` or `d - rank(q_forb) < 2`.
        let (h_radial_hat, effective_radius, effective_angle) = match forbidden_nullspace {
            Some(q_forb) if q_forb.rank() > 0 => {
                let h_free = q_forb.project_out(&mean_h);
                let free_r = l2_norm(&h_free);
                if d.saturating_sub(q_forb.rank()) < 2 || free_r <= 0.25 * residual_radius {
                    return Err(V2CompilerError::InsufficientFreeFiberRadius {
                        rule: rule_name.to_string(),
                        free_radius: free_r,
                        residual_radius,
                    });
                }
                let raw_sin_psi = (residual_radius / free_r) * angle.radians().sin();
                let clamped = raw_sin_psi.clamp(-0.96, 0.96);
                let h_hat: Vec<f64> = h_free.into_iter().map(|v| v / free_r).collect();
                (h_hat, free_r, ChordalAngleRad::new(clamped.asin()))
            }
            _ => {
                let h_hat = normalize_unit_vec(&mean_h).ok_or_else(|| {
                    V2CompilerError::DegenerateProjectedTarget {
                        rule: rule_name.to_string(),
                        norm: residual_radius,
                    }
                })?;
                (h_hat, residual_radius, angle)
            }
        };

        // Orthogonalize `target_dir` against BOTH `h_radial_hat` AND `forbidden_nullspace`:
        let mut v_tan = target_dir.to_vec();
        for _pass in 0..2 {
            if let Some(q_forb) = forbidden_nullspace {
                v_tan = q_forb.project_out(&v_tan);
            }
            let alpha_h = dot_f64(&h_radial_hat, &v_tan);
            for (vi, &hi) in v_tan.iter_mut().zip(&h_radial_hat) {
                *vi -= alpha_h * hi;
            }
        }

        let tan_norm = l2_norm(&v_tan);
        let v_tangent_hat = normalize_unit_vec(&v_tan).ok_or_else(|| {
            V2CompilerError::DegenerateProjectedTarget {
                rule: rule_name.to_string(),
                norm: tan_norm,
            }
        })?;

        let orthogonality_err = dot_f64(&h_radial_hat, &v_tangent_hat).abs();
        let forbidden_leak_err =
            forbidden_nullspace.map_or(0.0, |q| q.leakage_norm(&v_tangent_hat));
        let radial_forbidden_leak_err =
            forbidden_nullspace.map_or(0.0, |q| q.leakage_norm(&h_radial_hat));

        Ok(Self {
            h_radial_hat,
            v_tangent_hat,
            residual_radius,
            angle,
            effective_radius,
            effective_angle,
            orthogonality_err,
            forbidden_leak_err,
            radial_forbidden_leak_err,
        })
    }

    #[inline]
    fn active_radius_and_angle(&self) -> (f64, ChordalAngleRad) {
        if self.effective_radius > 1e-12 {
            (self.effective_radius, self.effective_angle)
        } else {
            (self.residual_radius, self.angle)
        }
    }

    /// Radial `w_down` write vector scaled for post-SwiGLU activation `mean_act_rad`.
    #[must_use]
    pub fn scaled_radial_down(&self, mean_act_rad: f64) -> Vec<f64> {
        let (rad, ang) = self.active_radius_and_angle();
        let scale = (rad * ang.radial_coeff()) / mean_act_rad;
        self.h_radial_hat.iter().map(|&h| h * scale).collect()
    }

    /// Tangential `w_down` write vector scaled for signed activation `mean_signed_act_tan`.
    #[must_use]
    pub fn scaled_tangential_down(&self, mean_signed_act_tan: f64) -> Vec<f64> {
        let (rad, ang) = self.active_radius_and_angle();
        let scale = (rad * ang.tangential_coeff()) / mean_signed_act_tan;
        self.v_tangent_hat.iter().map(|&v| v * scale).collect()
    }
}

#[inline]
fn step_bf16_ulp(base: bf16, delta_ulp: i32) -> bf16 {
    if delta_ulp == 0 || !base.is_finite() {
        return base;
    }
    let bits = base.to_bits();
    if (bits & 0x7FFF) == 0 {
        return if delta_ulp > 0 {
            bf16::from_bits(0x0001)
        } else {
            bf16::from_bits(0x8001)
        };
    }
    let is_neg = (bits & 0x8000) != 0;
    let mag_step = if is_neg { -delta_ulp } else { delta_ulp };
    let next_bits = (bits as i32) + mag_step;
    if !(0..=0xFF7F).contains(&next_bits) {
        return base;
    }
    let cand = bf16::from_bits(next_bits as u16);
    if cand.is_finite() { cand } else { base }
}

/// Quantize `w_f64` to `bf16` and run `sweeps` greedy coordinate-descent passes over `{-1, 0, +1}` ULP
/// around `bf16::from_f64(w_f64[j])` to cancel `bf16` rounding error inside `q_forb` (`10×` weighted on
/// `0 .. q_forb.priority_cols()`, `1×` on `priority_cols .. rank`).
#[must_use]
pub fn quantize_and_polish_bf16_nullspace(
    w_f64: &[f64],
    q_forb: Option<&OrthonormalSubspace>,
    sweeps: usize,
) -> Vec<bf16> {
    let base_bf16: Vec<bf16> = w_f64.iter().map(|&x| bf16::from_f64(x)).collect();
    let Some(q) = q_forb else {
        return base_bf16;
    };
    let r = q.rank();
    let d = w_f64.len();
    if r == 0 || d == 0 || sweeps == 0 || q.hidden_dim() != d {
        return base_bf16;
    }

    let prio = q.priority_cols().min(r);
    let mut qw_row_major = vec![0.0_f64; d * r];
    for c in 0..r {
        let weight = if c < prio { 10.0 } else { 1.0 };
        let col = q.basis_col(c);
        for j in 0..d {
            qw_row_major[j * r + c] = weight * col[j];
        }
    }

    let mut cur = base_bf16.clone();
    let mut res = vec![0.0_f64; r];
    for j in 0..d {
        let wj = cur[j].to_f64();
        if wj != 0.0 {
            let row = &qw_row_major[j * r..(j + 1) * r];
            for c in 0..r {
                res[c] += wj * row[c];
            }
        }
    }

    for _sweep in 0..sweeps {
        let mut changed = false;
        for j in 0..d {
            let b0 = base_bf16[j];
            let cur_b = cur[j];
            let cur_v = cur_b.to_f64();
            let row = &qw_row_major[j * r..(j + 1) * r];
            let mut best_b = cur_b;
            let mut best_delta_obj = 1e-8 * (cur_v - w_f64[j]).powi(2);

            for u in [-1, 0, 1] {
                let cand = step_bf16_ulp(b0, u);
                if cand.to_bits() == cur_b.to_bits() {
                    continue;
                }
                let dv = cand.to_f64() - cur_v;
                // Δ(||res + dv * row||^2) = dv * sum_c row[c] * (2 * res[c] + dv * row[c]):
                let mut d_norm_sq = 0.0_f64;
                for c in 0..r {
                    let rc = row[c];
                    d_norm_sq += dv * rc * (2.0 * res[c] + dv * rc);
                }
                let cand_obj = d_norm_sq + 1e-8 * (cand.to_f64() - w_f64[j]).powi(2);
                if cand_obj + 1e-18 < best_delta_obj {
                    best_delta_obj = cand_obj;
                    best_b = cand;
                }
            }
            if best_b.to_bits() != cur_b.to_bits() {
                let dv = best_b.to_f64() - cur_v;
                for c in 0..r {
                    res[c] += dv * row[c];
                }
                cur[j] = best_b;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    cur
}
