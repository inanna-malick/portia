//! Validated `Gated DeltaNet-1` Retention Schedule & Gate-Layer Geometry (`solvers::deltanet_layer`).
//!
//! Replaces uncoupled `Option<Vec<f64>>` fields (`a_log`, `dt_bias`) and unchecked `w_a_proj`
//! row counts with [`RetentionSchedule`] (`Uniform | PerHead(PerHeadDecay)`) and the sealed
//! [`DeltaNetGateLayer::try_new`] constructor so [`DeltaNetGateLayer::retention_jacobian_slope`]
//! never silently falls back to `1.0` on mismatched vectors or panics out of bounds.

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, StateMatrix};

/// Validated per-head `A_log` and `dt_bias` decay vectors of equal positive length `num_heads`.
#[derive(Debug, Clone, PartialEq)]
pub struct PerHeadDecay {
    a_log: Vec<f64>,
    dt_bias: Vec<f64>,
}

impl PerHeadDecay {
    /// Validate `num_heads >= 1`, `a_log.len() == num_heads`, `dt_bias.len() == num_heads`, and finiteness.
    pub fn new(
        a_log: Vec<f64>,
        dt_bias: Vec<f64>,
        num_heads: usize,
    ) -> Result<Self, V2CompilerError> {
        if num_heads == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "PerHeadDecay::new",
                reason: "num_heads must be >= 1".to_string(),
            });
        }
        if a_log.len() != num_heads {
            return Err(V2CompilerError::DimensionMismatch {
                context: "PerHeadDecay::a_log",
                expected: num_heads,
                actual: a_log.len(),
            });
        }
        if dt_bias.len() != num_heads {
            return Err(V2CompilerError::DimensionMismatch {
                context: "PerHeadDecay::dt_bias",
                expected: num_heads,
                actual: dt_bias.len(),
            });
        }
        if !a_log.iter().all(|v| v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue {
                context: "PerHeadDecay::a_log",
            });
        }
        if !dt_bias.iter().all(|v| v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue {
                context: "PerHeadDecay::dt_bias",
            });
        }
        Ok(Self { a_log, dt_bias })
    }

    #[must_use]
    pub fn num_heads(&self) -> usize {
        self.a_log.len()
    }

    #[must_use]
    pub fn a_log(&self) -> &[f64] {
        &self.a_log
    }

    #[must_use]
    pub fn dt_bias(&self) -> &[f64] {
        &self.dt_bias
    }
}

/// Closed retention-decay schedule for a `Qwen3_5GatedDeltaNet` sublayer.
#[derive(Debug, Clone, PartialEq)]
pub enum RetentionSchedule {
    /// No checkpoint `A_log` / `dt_bias` supplied; heads receive uniform unit Jacobian weight.
    Uniform,
    /// Validated per-head `A_log` ($A_h = \exp(\text{A\_log}_h)$) and `dt_bias` schedule.
    PerHead(PerHeadDecay),
}

impl RetentionSchedule {
    /// Convert a checkpoint `(Option<a_log>, Option<dt_bias>)` pair into a validated [`RetentionSchedule`],
    /// rejecting half-specified `(Some, None)` or `(None, Some)` pairs.
    pub fn from_optional_pair(
        a_log: Option<Vec<f64>>,
        dt_bias: Option<Vec<f64>>,
        num_heads: usize,
    ) -> Result<Self, V2CompilerError> {
        match (a_log, dt_bias) {
            (None, None) => Ok(Self::Uniform),
            (Some(alog), Some(dtb)) => Ok(Self::PerHead(PerHeadDecay::new(alog, dtb, num_heads)?)),
            (Some(_), None) | (None, Some(_)) => Err(V2CompilerError::InvalidConfig {
                context: "RetentionSchedule::from_optional_pair",
                reason: "A_log and dt_bias must either both be present or both be omitted"
                    .to_string(),
            }),
        }
    }
}

/// Validated gate-projection weights and retention schedule of a `Qwen3_5GatedDeltaNet` sublayer.
#[derive(Debug, Clone)]
pub struct DeltaNetGateLayer {
    pub(crate) layer_idx: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) num_heads: usize,
    pub(crate) input_norm_scale: Vec<f64>,
    pub(crate) w_a_proj: StateMatrix,
    pub(crate) w_b_proj: StateMatrix,
    pub(crate) retention: RetentionSchedule,
    pub(crate) w_z_head_means: Option<StateMatrix>,
}

impl DeltaNetGateLayer {
    /// Construct a validated [`DeltaNetGateLayer`], checking `w_a_proj`, `w_b_proj`, `input_norm_scale`,
    /// [`RetentionSchedule`], and optional `w_z_head_means` shapes against `(num_heads, hidden_dim)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        layer_idx: usize,
        hidden_dim: usize,
        num_heads: usize,
        input_norm_scale: Vec<f64>,
        w_a_proj: StateMatrix,
        w_b_proj: StateMatrix,
        retention: RetentionSchedule,
        w_z_head_means: Option<StateMatrix>,
    ) -> Result<Self, V2CompilerError> {
        if hidden_dim == 0 || num_heads == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "DeltaNetGateLayer::try_new",
                reason: format!(
                    "hidden_dim ({hidden_dim}) and num_heads ({num_heads}) must be >= 1"
                ),
            });
        }
        if input_norm_scale.len() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "DeltaNetGateLayer::input_norm_scale",
                expected: hidden_dim,
                actual: input_norm_scale.len(),
            });
        }
        if !input_norm_scale.iter().all(|v| v.is_finite()) {
            return Err(V2CompilerError::NonFiniteValue {
                context: "DeltaNetGateLayer::input_norm_scale",
            });
        }
        if w_a_proj.nrows() != num_heads {
            return Err(V2CompilerError::DimensionMismatch {
                context: "DeltaNetGateLayer::w_a_proj.nrows",
                expected: num_heads,
                actual: w_a_proj.nrows(),
            });
        }
        if w_a_proj.hidden_dim() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "DeltaNetGateLayer::w_a_proj.hidden_dim",
                expected: hidden_dim,
                actual: w_a_proj.hidden_dim(),
            });
        }
        if w_b_proj.nrows() != num_heads {
            return Err(V2CompilerError::DimensionMismatch {
                context: "DeltaNetGateLayer::w_b_proj.nrows",
                expected: num_heads,
                actual: w_b_proj.nrows(),
            });
        }
        if w_b_proj.hidden_dim() != hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "DeltaNetGateLayer::w_b_proj.hidden_dim",
                expected: hidden_dim,
                actual: w_b_proj.hidden_dim(),
            });
        }
        if let RetentionSchedule::PerHead(ref ph) = retention {
            if ph.num_heads() != num_heads {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "DeltaNetGateLayer::retention.num_heads",
                    expected: num_heads,
                    actual: ph.num_heads(),
                });
            }
        }
        if let Some(ref wz) = w_z_head_means {
            if wz.nrows() != num_heads {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "DeltaNetGateLayer::w_z_head_means.nrows",
                    expected: num_heads,
                    actual: wz.nrows(),
                });
            }
            if wz.hidden_dim() != hidden_dim {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "DeltaNetGateLayer::w_z_head_means.hidden_dim",
                    expected: hidden_dim,
                    actual: wz.hidden_dim(),
                });
            }
        }
        Ok(Self {
            layer_idx,
            hidden_dim,
            num_heads,
            input_norm_scale,
            w_a_proj,
            w_b_proj,
            retention,
            w_z_head_means,
        })
    }

    /// Construct a validated [`DeltaNetGateLayer`] with [`RetentionSchedule::Uniform`] and no `w_z` guard.
    pub fn try_new_basic(
        layer_idx: usize,
        hidden_dim: usize,
        num_heads: usize,
        input_norm_scale: Vec<f64>,
        w_a_proj: StateMatrix,
        w_b_proj: StateMatrix,
    ) -> Result<Self, V2CompilerError> {
        Self::try_new(
            layer_idx,
            hidden_dim,
            num_heads,
            input_norm_scale,
            w_a_proj,
            w_b_proj,
            RetentionSchedule::Uniform,
            None,
        )
    }

    #[must_use]
    pub fn layer_idx(&self) -> usize {
        self.layer_idx
    }

    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[must_use]
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[must_use]
    pub fn input_norm_scale(&self) -> &[f64] {
        &self.input_norm_scale
    }

    #[must_use]
    pub fn w_a_proj(&self) -> &StateMatrix {
        &self.w_a_proj
    }

    #[must_use]
    pub fn w_b_proj(&self) -> &StateMatrix {
        &self.w_b_proj
    }

    #[must_use]
    pub fn retention(&self) -> &RetentionSchedule {
        &self.retention
    }

    #[must_use]
    pub fn w_z_head_means(&self) -> Option<&StateMatrix> {
        self.w_z_head_means.as_ref()
    }

    /// Idle retention factor `alpha_idle[h] = exp(-exp(A_log[h]) * softplus(dt_bias[h]))`.
    pub fn idle_alpha(&self, head: usize) -> Result<f64, V2CompilerError> {
        if head >= self.num_heads {
            return Err(V2CompilerError::HeadOutOfRange {
                head,
                num_q_heads: self.num_heads,
            });
        }
        match &self.retention {
            RetentionSchedule::Uniform => Ok(0.5),
            RetentionSchedule::PerHead(ph) => {
                let z = ph.dt_bias()[head];
                let a_exp = ph.a_log()[head].exp();
                let softplus = z.max(0.0) + (-z.abs()).exp().ln_1p();
                Ok((-a_exp * softplus).exp().clamp(0.0, 1.0))
            }
        }
    }

    /// Partition checkpoint heads into `(flush_heads, lock_heads)` from `A_log` / `dt_bias` idle `alpha_h`.
    /// Highest-retention heads (`alpha_idle` largest) become `lock_heads`; faster-decaying heads become `flush_heads`.
    pub fn rank_idle_retention_heads(
        &self,
        max_flush: usize,
        max_lock: usize,
    ) -> Result<(Vec<usize>, Vec<usize>), V2CompilerError> {
        if self.num_heads == 0 || max_flush == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "DeltaNetGateLayer::rank_idle_retention_heads",
                reason: "requires num_heads >= 1 and max_flush >= 1".to_string(),
            });
        }
        match &self.retention {
            RetentionSchedule::Uniform => {
                let n_flush = max_flush.min(self.num_heads).max(1);
                let flush: Vec<usize> = (0..n_flush).collect();
                let lock: Vec<usize> = (n_flush..(n_flush + max_lock).min(self.num_heads)).collect();
                Ok((flush, lock))
            }
            RetentionSchedule::PerHead(_) => {
                let mut scored: Vec<(f64, usize)> = (0..self.num_heads)
                    .map(|h| Ok((self.idle_alpha(h)?, h)))
                    .collect::<Result<_, V2CompilerError>>()?;
                // Ascending idle_alpha: lowest retention first -> flush_heads; highest retention -> lock_heads.
                scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let n_lock = max_lock.min(self.num_heads.saturating_sub(1));
                let mut lock: Vec<usize> = scored[self.num_heads - n_lock..].iter().map(|&(_, h)| h).collect();
                let n_flush = max_flush.min(self.num_heads - n_lock).max(1);
                let mut flush: Vec<usize> = scored[..n_flush].iter().map(|&(_, h)| h).collect();
                flush.sort_unstable();
                lock.sort_unstable();
                Ok((flush, lock))
            }
        }
    }

    /// Active retention Jacobian weight $|\partial \alpha_h / \partial a_h| = \alpha_h\,A_h\,\sigma(\bar{a}_h + b_{\text{dt},h})$.
    pub fn retention_jacobian_slope(
        &self,
        head: usize,
        mean_normed_x: &[f64],
    ) -> Result<f64, V2CompilerError> {
        if head >= self.num_heads {
            return Err(V2CompilerError::HeadOutOfRange {
                head,
                num_q_heads: self.num_heads,
            });
        }
        if mean_normed_x.len() != self.hidden_dim {
            return Err(V2CompilerError::DimensionMismatch {
                context: "DeltaNetGateLayer::retention_jacobian_slope",
                expected: self.hidden_dim,
                actual: mean_normed_x.len(),
            });
        }
        match &self.retention {
            RetentionSchedule::Uniform => Ok(1.0),
            RetentionSchedule::PerHead(ph) => {
                let z = dot_f64(self.w_a_proj.row(head), mean_normed_x) + ph.dt_bias()[head];
                let a_exp = ph.a_log()[head].exp();
                let sig = 1.0 / (1.0 + (-z).exp());
                let softplus = z.max(0.0) + (-z.abs()).exp().ln_1p();
                let alpha_h = (-a_exp * softplus).exp();
                Ok((alpha_h * a_exp * sig).clamp(1e-4, 50.0))
            }
        }
    }

    pub(crate) fn wz_subspace(&self) -> Result<OrthonormalSubspace, V2CompilerError> {
        let Some(wz) = &self.w_z_head_means else {
            return Ok(OrthonormalSubspace::empty(self.hidden_dim));
        };
        let d = self.hidden_dim;
        let mut rows = Vec::with_capacity(wz.nrows() * d);
        for r in 0..wz.nrows() {
            for (&w, &s) in wz.row(r).iter().zip(&self.input_norm_scale) {
                rows.push(w * s);
            }
        }
        let mat = StateMatrix::try_new("deltanet_wz_scaled", wz.nrows(), d, rows)?;
        OrthonormalSubspace::from_row_space_svd("deltanet_wz_scaled", &mat, 1e-6, wz.nrows())
    }
}
