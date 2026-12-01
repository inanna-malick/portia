//! Fixed-size sampled-quotient carry in the native recurrent cache.
//!
//! With u_i = x_i - q_i D, R_i = 10 R_{i-1} + u_i. Since 10² = 1
//! modulo 99, two additive lanes alternating place weights (1,10) and
//! (10,1) retain R_i modulo 99. At a valid prefix the exact next candidate
//! lies in [-81, 89], so a candidate in [0,D) has a unique representative.
use super::physical::Circuit;
use super::{zeros, Qwen35AttentionPayload, Qwen35DeltaPayload, TensorVmError};

pub(super) const BETA_LOGIT: f32 = -20.0;
pub(super) const INPUT_GAIN: f32 = 1e-4;

/// Return two signed sum wires and the layer containing their stock cache.
pub(super) fn accumulate(
    c: &mut Circuit,
    reset: usize,
    sampled: usize,
    sums: [usize; 2],
) -> Result<([usize; 2], usize), TensorVmError> {
    let layer = c.next_linear_layer()?;
    let decoded = [c.wire(), c.wire()];
    let h = c.g.hidden_size();
    let k = c.g.linear_key_head_dim();
    let v = c.g.linear_value_head_dim();
    let group = c.g.linear_num_value_heads() / c.g.linear_num_key_heads();
    let taps = c.g.linear_conv_kernel_dim();
    let added = 3 * group * v;
    if decoded[1] >= h || v < 5 {
        return Err(TensorVmError::InvalidConfig(
            "no space for the native modulo-99 carry".into(),
        ));
    }
    let mut q = zeros(3 * k, h)?;
    let mut key = zeros(3 * k, h)?;
    let mut value = zeros(added, h)?;
    let mut conv_qk = zeros(3 * k, taps)?;
    let mut conv_v = zeros(added, taps)?;
    let mut beta = zeros(3 * group, h)?;
    let mut z = zeros(added, h)?;
    let mut out = zeros(h, added)?;
    q[c.ports.constant] = 100.0 / c.ports.constant_level;
    key[reset] = 100.0 / c.ports.unit;
    key[sampled] = 100.0 / c.ports.unit;
    conv_qk[taps - 1] = 1.0;
    beta[c.ports.constant] = BETA_LOGIT / c.ports.constant_level;
    beta[reset] = 48.0 / c.ports.unit;
    let alpha = 1.0 / (1.0 + (-BETA_LOGIT).exp());
    let silu_one = 1.0 / (1.0 + (-1.0f32).exp());
    // A reset writes a unit ballast. The accumulated low-amplitude signed
    // lanes leave its squared norm unchanged at checkpoint FP32 precision.
    // The resulting stock value RMS is independent of the current remainder.
    value[4 * h + reset] = 1.0 / c.ports.unit;
    conv_v[5 * taps - 1] = 1.0;
    let rms = (silu_one.powi(2) / (k * v) as f32 + c.g.rms_norm_eps()).sqrt();
    let gain = c.ports.unit * (k as f32).sqrt() * rms / (alpha * INPUT_GAIN * silu_one);
    for (i, input) in sums.into_iter().enumerate() {
        // SiLU(t) - SiLU(-t) = t. This preserves signed deltas even after
        // the stock conv/SiLU kernel.
        for (lane, sign) in [(i * 2, 1.0), (i * 2 + 1, -1.0)] {
            value[lane * h + input] = sign * INPUT_GAIN / c.ports.unit;
            conv_v[lane * taps + taps - 1] = 1.0;
            z[lane * h + c.ports.constant] = 1.0 / c.ports.constant_level;
            out[decoded[i] * added + lane] = sign * gain;
        }
    }
    c.plan.attention_payloads.insert(
        layer,
        Qwen35AttentionPayload::Delta(Qwen35DeltaPayload {
            qkv: [Some(q), Some(key), Some(value)],
            conv1d: [Some(conv_qk.clone()), Some(conv_qk), Some(conv_v)],
            a_log: Some(vec![-20.0; 3 * group]),
            in_proj_b: Some(beta),
            in_proj_z: Some(z),
            out_cols: Some(out),
            ..Default::default()
        }),
    );
    Ok((decoded, layer))
}
