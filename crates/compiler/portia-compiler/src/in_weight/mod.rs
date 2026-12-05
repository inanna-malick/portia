//! Native Qwen3.5 Householder registers. Each private key head owns a protected
//! address (0) and an unqueried parking address (the last coordinate).
pub mod ports;
mod semantic;
pub use semantic::{
    certify_semantic_controls, control_sha256, SemanticControlEvidence, SemanticFoldMargins,
    VerifiedSemanticControls,
};

use safetensors_surgeon::{Qwen35DeltaPayload, Qwen35GeometryWitness};
use std::collections::BTreeSet;
use std::path::PathBuf;
use thiserror::Error;

/// Exhaustive error type for native Qwen3.5 register head construction and control verification.
#[derive(Debug, Error)]
pub enum InWeightError {
    #[error(transparent)]
    Checkpoint(#[from] safetensors_surgeon::SurgeonError),

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid native register configuration: {0}")]
    InvalidConfig(String),
}

fn invalid(reason: &str) -> InWeightError {
    InWeightError::InvalidConfig(reason.into())
}

fn zeros(rows: usize, cols: usize) -> Result<Vec<f32>, InWeightError> {
    Ok(vec![
        0.;
        rows.checked_mul(cols).ok_or_else(|| invalid(
            "register geometry overflow"
        ))?
    ])
}

/// Each signed detector has magnitude >= 1 on its certified active and inactive
/// classes *at the consuming layer*, after checkpoint input RMSNorm. The
/// positive rail has unit mean. Writer polarity is only needed on write tokens.
pub struct RegisterControls {
    pub write: Vec<f32>,
    pub latch: Vec<f32>,
    pub read: Vec<f32>,
    pub rail: Vec<f32>,
}

impl RegisterControls {
    fn shared_read_gate(&self, i: usize) -> f32 {
        // The positive rail supplies a real physical read threshold. For
        // certified +/-1 controls and a rail in [.25,4], z_on >= 28.
        32. * self.read[i] - self.rail[i]
    }

    pub(crate) fn verify_deployed_read_gate(
        &self,
        row: &[f32],
        active: bool,
    ) -> Result<(), InWeightError> {
        use half::bf16;
        let projection: f32 = row
            .iter()
            .enumerate()
            .map(|(i, &v)| bf16::from_f32(self.shared_read_gate(i)).to_f32() * v)
            .sum();
        let z = bf16::from_f32(projection).to_f32();
        if !z.is_finite() || z * (if active { 1. } else { -1. }) < 24. {
            return Err(invalid(
                "rounded joint native z gate loses its signed saturation margin",
            ));
        }
        Ok(())
    }
}

/// New heads follow the checkpoint's native key:value grouping. Each card uses
/// the first value head in its own group; the remaining siblings emit zero.
pub struct RamHeadWeights {
    hidden: usize,
    key_dim: usize,
    value_dim: usize,
    taps: usize,
    group: usize,
    heads: usize,
    width: usize,
    assigned: BTreeSet<usize>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    read_gate: Vec<f32>,
    beta: Vec<f32>,
    out: Vec<f32>,
}

impl RamHeadWeights {
    pub fn new(g: &Qwen35GeometryWitness, heads: usize) -> Result<Self, InWeightError> {
        let hidden = g.hidden_size();
        let key_dim = g.linear_key_head_dim();
        let value_dim = g.linear_value_head_dim();
        if heads == 0 || key_dim < 2 || value_dim < 4 {
            return Err(invalid(
                "native register requires a separate parking key and four paired value coordinates",
            ));
        }
        let group = g.linear_num_value_heads() / g.linear_num_key_heads();
        let key_width = key_dim
            .checked_mul(heads)
            .ok_or_else(|| invalid("key width overflow"))?;
        let value_heads = group
            .checked_mul(heads)
            .ok_or_else(|| invalid("value head count overflow"))?;
        let width = value_dim
            .checked_mul(value_heads)
            .ok_or_else(|| invalid("value width overflow"))?;
        Ok(Self {
            hidden,
            key_dim,
            value_dim,
            taps: g.linear_conv_kernel_dim(),
            group,
            heads,
            width,
            assigned: BTreeSet::new(),
            query: zeros(key_width, hidden)?,
            key: zeros(key_width, hidden)?,
            value: zeros(width, hidden)?,
            read_gate: zeros(width, hidden)?,
            beta: zeros(value_heads, hidden)?,
            out: zeros(hidden, width)?,
        })
    }

    pub fn pin_intent(
        &mut self,
        head: usize,
        controls: &RegisterControls,
        readout: &[f32],
        value_gains: &[f32],
    ) -> Result<(), InWeightError> {
        let h = self.hidden;
        if head >= self.heads
            || self.assigned.contains(&head)
            || [
                &controls.write[..],
                &controls.latch,
                &controls.read,
                &controls.rail,
                readout,
            ]
            .iter()
            .any(|v| {
                v.len() != h || v.iter().any(|x| !x.is_finite()) || !v.iter().any(|x| *x != 0.)
            })
            || value_gains.len() != self.value_dim
            || value_gains[..2]
                .iter()
                .any(|g| !g.is_finite() || g.abs() < 1e-6)
        {
            return Err(invalid("invalid or already occupied native PinIntent card"));
        }
        self.assigned.insert(head);
        let addr = head * self.key_dim;
        let sink = addr + self.key_dim - 1;
        let vhead = head * self.group;
        let first = vhead * self.value_dim;
        for (i, &out_weight) in readout.iter().enumerate() {
            // SiLU(+32) is linear; SiLU(-32) is negligible. On a hold the
            // sink keeps the key normalizer away from zero. Q never reads it.
            self.key[addr * h + i] = 32. * controls.write[i];
            self.key[sink * h + i] = -32. * controls.write[i];
            self.query[addr * h + i] = 32. * controls.read[i];
            self.beta[vhead * h + i] = 32. * controls.write[i];
            self.value[first * h + i] = 16. * controls.latch[i];
            self.value[(first + 1) * h + i] = -16. * controls.latch[i];
            // Ballast repeats the opposite pair in private channels. Swapping
            // the bit permutes a single codeword; RMSNorm therefore applies
            // the same denominator to both symbols at a given write magnitude.
            self.value[(first + 2) * h + i] = 16. * controls.latch[i];
            self.value[(first + 3) * h + i] = -16. * controls.latch[i];
            // Both output channels see exactly the same gate, including its
            // BF16 rounding; each gets its own checkpoint RMSNormGated gain.
            for row in [first, first + 1] {
                self.read_gate[row * h + i] = controls.shared_read_gate(i);
            }
            self.out[i * self.width + first] = out_weight / value_gains[0];
            self.out[i * self.width + first + 1] = -out_weight / value_gains[1];
        }
        Ok(())
    }

    /// The final private head emits an opposite-signed reference residual.
    /// A positive K/Q query a single continuously overwritten value channel.
    /// Its native RMSNormGated vector has magnitude sqrt(value_dim) * gain;
    /// the SiLU read gate follows the measured normalized positive rail.
    /// A downstream stock logit guard must measure the residual error.
    pub fn teardown_rail(
        &mut self,
        reader: &[f32],
        rail: &[f32],
        amplitude: f32,
        value_gain: f32,
    ) -> Result<(), InWeightError> {
        if self.heads != 1
            || !self.assigned.is_empty()
            || rail.len() != self.hidden
            || reader.len() != self.hidden
            || !value_gain.is_finite()
            || value_gain.abs() < 1e-6
            || !amplitude.is_finite()
            || amplitude <= 0.
            || reader.iter().chain(rail).any(|v| !v.is_finite())
        {
            return Err(invalid("invalid reference teardown head"));
        }
        self.assigned.insert(0);
        const GATE: f32 = 8.0;
        let silu = GATE / (1. + (-GATE).exp());
        for i in 0..self.hidden {
            self.key[i] = GATE * reader[i];
            self.query[i] = GATE * reader[i];
            self.value[i] = GATE * reader[i];
            self.beta[i] = 32. * reader[i];
            self.read_gate[i] = GATE * reader[i];
            self.out[i * self.width] =
                -rail[i] * amplitude / (value_gain * (self.value_dim as f32).sqrt() * silu);
        }
        Ok(())
    }

    pub fn into_payload(self) -> Result<Qwen35DeltaPayload, InWeightError> {
        let kernel = |channels| -> Result<_, InWeightError> {
            let mut weights = zeros(channels, self.taps)?;
            for channel in weights.chunks_exact_mut(self.taps) {
                channel[self.taps - 1] = 1.;
            }
            Ok(Some(weights))
        };
        Ok(Qwen35DeltaPayload {
            conv1d: [
                kernel(self.heads * self.key_dim)?,
                kernel(self.heads * self.key_dim)?,
                kernel(self.width)?,
            ],
            qkv: [Some(self.query), Some(self.key), Some(self.value)],
            a_log: Some(vec![-20.; self.heads * self.group]),
            // alpha=exp(-exp(-20)*softplus(-5)); 1000 real-arithmetic holds
            // lose <1.4e-8. This also bounds kernels that accumulate decay in log space.
            dt_bias: Some(vec![-5.; self.heads * self.group]),
            in_proj_b: Some(self.beta),
            in_proj_z: Some(self.read_gate),
            out_cols: Some(self.out),
            ..Default::default()
        })
    }
}
