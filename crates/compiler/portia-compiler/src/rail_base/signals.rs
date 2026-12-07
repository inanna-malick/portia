//! Concrete `Axis 2` latent signal leaves (`Ran4GuildSubspace`, `TuningForkAxis`, `PlatoBridge`)
//! operating strictly in `V_dark = ker(W_U_top · diag(g_final))` (`0` LCD super-traits).

use super::{RailRuntime, ReadSignal, SignalSlot, SignalSpec};
use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use faer::Mat;
use portia_core::LayerIndex;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

fn project_into_dark(vec: &[f64], q_forb: Option<&OrthonormalSubspace>) -> Vec<f64> {
    match q_forb {
        Some(q) if q.rank() > 0 => q.project_out(vec),
        _ => vec.to_vec(),
    }
}

// ── 1. Ran4GuildSubspace (`RightKanExt` 4-guild dark intersection) ───────────

#[derive(Debug, Clone, PartialEq)]
pub struct GuildContrastPair {
    pub guild_name: String,
    pub positive_rows: StateMatrix,
    pub negative_rows: StateMatrix,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ran4GuildSubspace {
    pub key: String,
    pub layer: LayerIndex,
    pub guilds: Vec<GuildContrastPair>,
    pub output_rank: NonZeroUsize,
    pub min_worst_guild_cos: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ran4GuildObs {
    pub subspace: OrthonormalSubspace,
    pub worst_guild_cosine: f64,
    pub per_guild_cosines: Vec<f64>,
}

impl SignalSpec for Ran4GuildSubspace {
    type CacheState = BTreeMap<String, Ran4GuildObs>;
    type Obs = Ran4GuildObs;
}

impl<Rt: RailRuntime> ReadSignal<Rt> for Ran4GuildSubspace {
    type Error = Rt::Error;

    fn compute(
        rt: &mut Rt,
        slot: &mut SignalSlot<Self>,
        sig: &Self,
    ) -> Result<Self::Obs, Self::Error> {
        if let Some(hit) = slot.state.get(&sig.key) {
            return Ok(hit.clone());
        }
        if sig.guilds.len() < 2 {
            return Err(V2CompilerError::InvalidConfig {
                context: "Ran4GuildSubspace",
                reason: "requires >= 2 inhabited guilds (4 canonical) to cancel surface vocabulary"
                    .into(),
            }
            .into());
        }
        let d = sig.guilds[0].positive_rows.hidden_dim();
        let q_forb = rt.geometry().w_u_top_basis.as_ref();
        if let Some(q) = q_forb {
            if q.hidden_dim() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "Ran4GuildSubspace(w_u_top_basis)",
                    expected: d,
                    actual: q.hidden_dim(),
                }
                .into());
            }
        }

        let mut guild_axes = Vec::with_capacity(sig.guilds.len());
        for g in &sig.guilds {
            if g.positive_rows.hidden_dim() != d
                || g.negative_rows.hidden_dim() != d
                || g.positive_rows.nrows() == 0
                || g.negative_rows.nrows() == 0
            {
                return Err(V2CompilerError::InvalidConfig {
                    context: "Ran4GuildSubspace",
                    reason: format!("guild {:?} has misaligned or empty contrast rows", g.guild_name),
                }
                .into());
            }
            let mut mean_diff = vec![0.0_f64; d];
            let inv_p = 1.0 / (g.positive_rows.nrows() as f64);
            for r in 0..g.positive_rows.nrows() {
                for (dst, &v) in mean_diff.iter_mut().zip(g.positive_rows.row(r)) {
                    *dst += v * inv_p;
                }
            }
            let inv_n = 1.0 / (g.negative_rows.nrows() as f64);
            for r in 0..g.negative_rows.nrows() {
                for (dst, &v) in mean_diff.iter_mut().zip(g.negative_rows.row(r)) {
                    *dst -= v * inv_n;
                }
            }
            let dark_diff = project_into_dark(&mean_diff, q_forb);
            let unit = normalize_unit_vec(&dark_diff).ok_or_else(|| {
                V2CompilerError::DegenerateProjectedTarget {
                    rule: format!("Ran4GuildSubspace({})", g.guild_name),
                    norm: 0.0,
                }
            })?;
            guild_axes.push(unit);
        }

        let axes_mat = StateMatrix::from_rows("ran_4guild_axes", &guild_axes)?;
        let mut subspace = OrthonormalSubspace::from_row_space_svd(
            "ran_4guild_subspace",
            &axes_mat,
            1e-9,
            sig.output_rank.get().min(guild_axes.len()),
        )?;
        if subspace.rank() == 0 {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: sig.key.clone(),
                norm: 0.0,
            }
            .into());
        }

        // Orient top shared dark axis positively with the mean guild consensus.
        let mut mean_axis = vec![0.0_f64; d];
        for ax in &guild_axes {
            for (m, &v) in mean_axis.iter_mut().zip(ax) {
                *m += v;
            }
        }
        let top = subspace.basis_col(0).to_vec();
        let sign = if dot_f64(&top, &mean_axis) < 0.0 {
            -1.0
        } else {
            1.0
        };
        if sign < 0.0 {
            let mut flipped = Vec::with_capacity(subspace.rank() * d);
            for col in 0..subspace.rank() {
                if col == 0 {
                    flipped.extend(subspace.basis_col(0).iter().map(|&v| -v));
                } else {
                    flipped.extend_from_slice(subspace.basis_col(col));
                }
            }
            subspace = OrthonormalSubspace::from_orthonormal_parts(
                d,
                flipped,
                subspace.singular_values().to_vec(),
                false,
            );
        }

        let top_oriented = subspace.basis_col(0);
        let per_guild_cosines: Vec<f64> = guild_axes
            .iter()
            .map(|ax| dot_f64(ax, top_oriented))
            .collect();
        let worst_guild_cosine = per_guild_cosines
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if worst_guild_cosine < sig.min_worst_guild_cos {
            return Err(V2CompilerError::InvalidConfig {
                context: "Ran4GuildSubspace",
                reason: format!(
                    "worst-guild cosine {worst_guild_cosine:.4} below floor {:.4}",
                    sig.min_worst_guild_cos
                ),
            }
            .into());
        }

        let obs = Ran4GuildObs {
            subspace,
            worst_guild_cosine,
            per_guild_cosines,
        };
        slot.state.insert(sig.key.clone(), obs.clone());
        Ok(obs)
    }
}

// ── 2. TuningForkAxis (`do(tok_a) - do(tok_b)` 1-token counterfactual) ───────

#[derive(Debug, Clone, PartialEq)]
pub struct TuningForkAxis {
    pub key: String,
    pub layer: LayerIndex,
    pub h_do_a: Vec<f64>,
    pub h_do_b: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TuningForkObs {
    pub dark_unit_axis: Vec<f64>,
    pub raw_delta_norm: f64,
    pub dark_retained_ratio: f64,
}

impl SignalSpec for TuningForkAxis {
    type CacheState = BTreeMap<String, TuningForkObs>;
    type Obs = TuningForkObs;
}

impl<Rt: RailRuntime> ReadSignal<Rt> for TuningForkAxis {
    type Error = Rt::Error;

    fn compute(
        rt: &mut Rt,
        slot: &mut SignalSlot<Self>,
        sig: &Self,
    ) -> Result<Self::Obs, Self::Error> {
        if let Some(hit) = slot.state.get(&sig.key) {
            return Ok(hit.clone());
        }
        let d = sig.h_do_a.len();
        if d == 0 || sig.h_do_b.len() != d {
            return Err(V2CompilerError::DimensionMismatch {
                context: "TuningForkAxis",
                expected: d,
                actual: sig.h_do_b.len(),
            }
            .into());
        }
        let raw_delta: Vec<f64> = sig
            .h_do_a
            .iter()
            .zip(&sig.h_do_b)
            .map(|(&a, &b)| a - b)
            .collect();
        if raw_delta.iter().any(|v| !v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue {
                context: "TuningForkAxis",
            }
            .into());
        }
        let raw_delta_norm = l2_norm(&raw_delta);
        if raw_delta_norm <= 1e-12 {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: sig.key.clone(),
                norm: raw_delta_norm,
            }
            .into());
        }
        let q_forb = rt.geometry().w_u_top_basis.as_ref();
        if let Some(q) = q_forb {
            if q.hidden_dim() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "TuningForkAxis(w_u_top_basis)",
                    expected: d,
                    actual: q.hidden_dim(),
                }
                .into());
            }
        }
        let dark = project_into_dark(&raw_delta, q_forb);
        let dark_norm = l2_norm(&dark);
        let dark_unit_axis = normalize_unit_vec(&dark).ok_or_else(|| {
            V2CompilerError::DegenerateProjectedTarget {
                rule: sig.key.clone(),
                norm: dark_norm,
            }
        })?;
        let obs = TuningForkObs {
            dark_unit_axis,
            raw_delta_norm,
            dark_retained_ratio: dark_norm / raw_delta_norm,
        };
        slot.state.insert(sig.key.clone(), obs.clone());
        Ok(obs)
    }
}

// ── 3. PlatoBridge (Post-`h_mmu` `LeftKanExt` `aligned_donor - recip` in `V_dark`) ──

#[derive(Debug, Clone, PartialEq)]
pub struct PlatoBridge {
    pub key: String,
    pub donor_layer: LayerIndex,
    pub recip_layer: LayerIndex,
    /// Shared-prefix donor states `[N, d_donor]`.
    pub donor_states: StateMatrix,
    /// Shared-prefix recipient states `[N, d_recip]`.
    pub recip_states: StateMatrix,
    pub ridge: f64,
    pub rank: NonZeroUsize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlatoBridgeObs {
    pub dark_subspace: OrthonormalSubspace,
    /// Row-major `[N, d_recip]` dark residual `P_{ker(W_U_top)}(donor @ T - recip)`.
    pub dark_bridge_deltas: StateMatrix,
}

impl SignalSpec for PlatoBridge {
    type CacheState = BTreeMap<String, PlatoBridgeObs>;
    type Obs = PlatoBridgeObs;
}

impl<Rt: RailRuntime> ReadSignal<Rt> for PlatoBridge {
    type Error = Rt::Error;

    fn compute(
        rt: &mut Rt,
        slot: &mut SignalSlot<Self>,
        sig: &Self,
    ) -> Result<Self::Obs, Self::Error> {
        if let Some(hit) = slot.state.get(&sig.key) {
            return Ok(hit.clone());
        }
        let n = sig.donor_states.nrows();
        let d_don = sig.donor_states.hidden_dim();
        let d_rec = sig.recip_states.hidden_dim();
        if n == 0 || sig.recip_states.nrows() != n || !sig.ridge.is_finite() || sig.ridge <= 0.0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "PlatoBridge",
                reason: "expected matching positive sample count and positive finite ridge".into(),
            }
            .into());
        }
        let q_forb = rt.geometry().w_u_top_basis.as_ref();
        if let Some(q) = q_forb {
            if q.hidden_dim() != d_rec {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "PlatoBridge(w_u_top_basis)",
                    expected: d_rec,
                    actual: q.hidden_dim(),
                }
                .into());
            }
        }

        // Ridge alignment `T = (X_d^T X_d + λ I)^{-1} X_d^T X_r` via thin SVD of `X_d`.
        let xd = Mat::from_fn(n, d_don, |r, c| sig.donor_states.row(r)[c]);
        let xr = Mat::from_fn(n, d_rec, |r, c| sig.recip_states.row(r)[c]);
        let svd = xd.thin_svd().map_err(|_| V2CompilerError::InvalidConfig {
            context: "PlatoBridge",
            reason: "donor thin_svd failed to converge".into(),
        })?;
        let u = svd.U();
        let s = svd.S().column_vector();
        let k_svd = n.min(d_don);
        // `aligned = U * diag(s^2 / (s^2 + ridge)) * U^T * X_r` (shape `[n, d_rec]`)!
        // Notice: `X_d * (X_d^T X_d + λI)^{-1} X_d^T = U diag(s^2 / (s^2 + λ)) U^T` avoids `O(d_don * d_rec)`!
        let ut_xr = u.transpose() * &xr;
        let mut scaled = Mat::<f64>::zeros(k_svd, d_rec);
        for i in 0..k_svd {
            let si = s[i];
            let factor = (si * si) / (si * si + sig.ridge);
            for j in 0..d_rec {
                scaled[(i, j)] = factor * ut_xr[(i, j)];
            }
        }
        let aligned = u * scaled;

        let mut dark_rows = Vec::with_capacity(n);
        for r in 0..n {
            let mut diff = vec![0.0_f64; d_rec];
            let rec_row = sig.recip_states.row(r);
            for c in 0..d_rec {
                diff[c] = aligned[(r, c)] - rec_row[c];
            }
            dark_rows.push(project_into_dark(&diff, q_forb));
        }
        let dark_bridge_deltas = StateMatrix::from_rows("plato_dark_bridge", &dark_rows)?;
        let dark_subspace = OrthonormalSubspace::from_row_space_svd(
            "plato_dark_subspace",
            &dark_bridge_deltas,
            1e-9,
            sig.rank.get().min(n).min(d_rec),
        )?;
        if dark_subspace.rank() == 0 {
            return Err(V2CompilerError::DegenerateProjectedTarget {
                rule: sig.key.clone(),
                norm: 0.0,
            }
            .into());
        }
        let obs = PlatoBridgeObs {
            dark_subspace,
            dark_bridge_deltas,
        };
        slot.state.insert(sig.key.clone(), obs.clone());
        Ok(obs)
    }
}
