use super::*;

/// Normalized `post_mlp_convolution` (`Inkling2LoopShortConvolution`) tap weights for `layers.L`:
/// forward pass is `((conv1d(x) + x) * sconv_scale)` with `sconv_scale = 1 / sqrt(kernel_size + 1)`
/// (`1 / sqrt(5)` for `kernel_size = 4`), so cursor gain at lag `0` is `sconv_scale * (1 + w_conv[:, 3])`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShortConvWeights {
    pub w_conv0: Vec<f64>,
    pub wake_taps: Option<[Vec<f64>; 3]>,
    pub sconv_scale: f64,
}

impl ShortConvWeights {
    #[must_use]
    pub fn default_scale_for_kernel(kernel_size: usize) -> f64 {
        1.0 / ((kernel_size + 1) as f64).sqrt()
    }

    /// Construct from a `(d, 4)` depthwise `conv1d.weight` matrix (`col 3` = cursor tap `t`,
    /// `cols 2, 1, 0` = causal lag-1, lag-2, lag-3 wake taps).
    pub fn from_kernel_d_by_4(kernel: &StateMatrix) -> Result<Self, InklingCompilerError> {
        if kernel.hidden_dim() != SCONV_KERNEL_SIZE {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "ShortConvWeights::from_kernel_d_by_4",
                expected: SCONV_KERNEL_SIZE,
                actual: kernel.hidden_dim(),
            });
        }
        let d = kernel.nrows();
        let mut w0 = Vec::with_capacity(d);
        let (mut lag1, mut lag2, mut lag3) = (
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
        );
        for r in 0..d {
            let row = kernel.row(r);
            lag3.push(row[0]);
            lag2.push(row[1]);
            lag1.push(row[2]);
            w0.push(row[3]);
        }
        Ok(Self {
            w_conv0: w0,
            wake_taps: Some([lag1, lag2, lag3]),
            sconv_scale: Self::default_scale_for_kernel(SCONV_KERNEL_SIZE),
        })
    }

    /// Construct directly from cursor tap `w_conv0` (`[d]`) and optional `[lag1, lag2, lag3]` wake taps.
    pub fn from_cursor_tap(
        w_conv0: Vec<f64>,
        wake_taps: Option<[Vec<f64>; 3]>,
        kernel_size: usize,
    ) -> Result<Self, InklingCompilerError> {
        if w_conv0.is_empty() || kernel_size == 0 {
            return Err(InklingCompilerError::EmptyInput {
                context: "ShortConvWeights::from_cursor_tap",
            });
        }
        if w_conv0.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "ShortConvWeights::w_conv0",
            });
        }
        let d = w_conv0.len();
        if let Some(wt) = &wake_taps {
            for lag in wt {
                if lag.len() != d {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "ShortConvWeights::wake_taps",
                        expected: d,
                        actual: lag.len(),
                    });
                }
                if lag.iter().any(|v| !v.is_finite()) {
                    return Err(InklingCompilerError::NonFinite {
                        context: "ShortConvWeights::wake_taps",
                    });
                }
            }
        }
        Ok(Self {
            w_conv0,
            wake_taps,
            sconv_scale: Self::default_scale_for_kernel(kernel_size),
        })
    }

    /// Override `sconv_scale` explicitly (defaults to `1 / sqrt(conv_kernel_size + 1)`).
    pub fn with_sconv_scale(mut self, sconv_scale: f64) -> Result<Self, InklingCompilerError> {
        if !sconv_scale.is_finite() || sconv_scale <= 0.0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "ShortConvWeights::with_sconv_scale",
                reason: format!("sconv_scale must be finite and > 0, got {sconv_scale}"),
            });
        }
        self.sconv_scale = sconv_scale;
        Ok(self)
    }

    /// Exact cursor-tap gain `g_i = sconv_scale * (1 + w_conv0[coord])` at lag `0`.
    #[inline]
    #[must_use]
    pub fn cursor_gain_at(&self, coord: usize) -> f64 {
        self.sconv_scale * (1.0 + self.w_conv0[coord])
    }

    /// Return all coordinate indices `i` where `|g_i| < min_abs_gain` (`g_i = sconv_scale * (1 + w_conv0[i])`).
    #[must_use]
    pub fn near_singular_coords(&self, min_abs_gain: f64) -> Vec<usize> {
        (0..self.w_conv0.len())
            .filter(|&i| self.cursor_gain_at(i).abs() < min_abs_gain)
            .collect()
    }
}

/// Minimum `|g_i|` (`g_i = (1 + w_conv[:, 3]) / sqrt(5)`) permitted for `/ g_i` static MoE precompensation;
/// coordinates with `|g_i| < MIN_STATIC_SCONV_CURSOR_GAIN` (`1e-3`) are guarded/zeroed before nullspace projection.
pub const MIN_STATIC_SCONV_CURSOR_GAIN: f64 = 1e-3;

/// Compute 3-token causal ShortConv wake norms `||sconv_scale * (w_{conv,1..3} .* w_down)||_2` and total L2 bound.
#[must_use]
pub fn compute_sconv_wake_profile(w_down: &[f64], sconv: &ShortConvWeights) -> ([f64; 3], f64) {
    let Some(taps) = &sconv.wake_taps else {
        return ([0.0, 0.0, 0.0], 0.0);
    };
    let mut lag_norms = [0.0_f64; 3];
    for k in 0..3 {
        let scaled: Vec<f64> = taps[k]
            .iter()
            .zip(w_down)
            .map(|(&wt, &wd)| sconv.sconv_scale * wt * wd)
            .collect();
        lag_norms[k] = l2_norm(&scaled);
    }
    let l2_bound = l2_norm(&lag_norms);
    (lag_norms, l2_bound)
}
