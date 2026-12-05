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
use crate::solvers::deltanet::ballast_ram::{BALLAST_HEAD_DIM, PIN_OFF_DRIVE};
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


/// A bound data slot of a widened ballast head: two orthogonal key pins that
/// carry one payload lane, plus the detectors that drive them.
pub struct BallastSlotBinding<'a> {
    pub slot: crate::solvers::deltanet::ballast_ram::BallastDataSlot,
    /// At least `+1` after input `RMSNorm` on tokens writing this slot, at most
    /// `-1` on hold tokens.
    pub write_detector: &'a [f32],
    /// At least `+1` when this slot is queried, at most `-1` otherwise.
    pub query_detector: &'a [f32],
    /// Payload-to-carrier norm ratio; the hit gain is
    /// `tan(phi) * amplitude / sqrt(1 + (tan(phi) * amplitude)^2)`.
    pub amplitude: f32,
    /// Slot residual direction in `R^hidden`, usually projected out of `W_U_top`.
    pub readout_dir: &'a [f32],
}

/// A widened `SilentCarrierBallast` head: one BOS carrier plus disjoint slots.
pub struct BallastHeadCard<'a> {
    /// At least `+1` on token-0 BOS, at most `-1` elsewhere.
    pub bos_detector: &'a [f32],
    /// At least `+1` on active read spans, at most `-1` when the head is disarmed.
    pub read_gate_detector: &'a [f32],
    /// Unit-mean rail: `rail · x == +1` on every token.
    pub rail: &'a [f32],
    /// Query mixing angle for `cos(phi) k_0 + sin(phi) k_s`.
    pub phi_rad: f32,
    pub slots: &'a [BallastSlotBinding<'a>],
}

/// `u` with `SiLU(u) == target` for `target > 0`, so the requested drive
/// survives the elementwise `SiLU` applied to `q`, `k`, and `v`.
fn inv_silu_pos(target: f64) -> f32 {
    let (mut lo, mut hi) = (0.0_f64, target.max(1.) + 64.);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if crate::numerics::silu_f64(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)) as f32
}

/// Row drive `w` evaluating to `u_on` when `detector · x == +1` and to
/// `PIN_OFF_DRIVE` when `detector · x == -1`, given `rail · x == +1`.
fn drive_or_off(detector: &[f32], rail: &[f32], u_on: f32) -> Vec<f32> {
    let off = PIN_OFF_DRIVE as f32;
    let a = 0.5 * (u_on - off);
    let b = 0.5 * (u_on + off);
    detector
        .iter()
        .zip(rail)
        .map(|(&d, &r)| a * d + b * r)
        .collect()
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

    /// Install a widened `SilentCarrierBallast` head: a latched BOS carrier on
    /// pins `[0, 1]`, disjoint 2-pin keys per bound slot, and one private value
    /// lane per slot so `W_O[:, 0..16] == 0` makes every miss an exact zero.
    pub fn install_ballast_head(
        &mut self,
        head: usize,
        card: &BallastHeadCard<'_>,
        value_gains: &[f32],
    ) -> Result<(), InWeightError> {
        use crate::solvers::deltanet::ballast_ram::BALLAST_CARRIER_DIM;
        if value_gains.len() != BALLAST_HEAD_DIM {
            return Err(invalid("ballast head needs one gain per value channel"));
        }
        let h = self.hidden;
        let phi = card.phi_rad as f64;
        let bound = card.slots.len();
        let mut seen = BTreeSet::new();
        let malformed = [card.bos_detector, card.read_gate_detector, card.rail]
            .iter()
            .any(|v| {
                v.len() != h || v.iter().any(|x| !x.is_finite()) || !v.iter().any(|x| *x != 0.)
            });
        let mut bad_slot = bound == 0;
        for s in card.slots {
            bad_slot |= s.write_detector.len() != h
                || s.query_detector.len() != h
                || s.readout_dir.len() != h
                || !s.amplitude.is_finite()
                || s.amplitude <= 0.
                || !s.readout_dir.iter().any(|x| *x != 0.)
                || s.write_detector
                    .iter()
                    .chain(s.query_detector)
                    .chain(s.readout_dir)
                    .any(|x| !x.is_finite())
                || {
                    let gain = value_gains[BALLAST_CARRIER_DIM + s.slot.index()];
                    !gain.is_finite() || gain.abs() < 1e-6
                }
                || !seen.insert(s.slot.index());
        }
        if self.key_dim != BALLAST_HEAD_DIM
            || self.value_dim != BALLAST_HEAD_DIM
            || head >= self.heads
            || self.assigned.contains(&head)
            || bad_slot
            || malformed
            || !phi.is_finite()
            || !(0.05..=(std::f64::consts::FRAC_PI_2 - 0.05)).contains(&phi)
        {
            return Err(invalid(
                "invalid or already occupied SilentCarrierBallast head",
            ));
        }
        self.assigned.insert(head);
        let addr = head * self.key_dim;
        let vhead = head * self.group;
        let first = vhead * self.value_dim;
        let off: Vec<f32> = card.rail.iter().map(|r| PIN_OFF_DRIVE as f32 * r).collect();
        let put = |buf: &mut [f32], row: usize, values: &[f32]| {
            buf[row * h..row * h + h].copy_from_slice(values);
        };
        // Unbound pins and channels ride the negative rail: SiLU(-96) == 0 in
        // f32 and BF16, so they contribute nothing to k, v, or z.
        for pin in 0..self.key_dim {
            put(&mut self.key, addr + pin, &off);
            put(&mut self.query, addr + pin, &off);
        }
        for ch in 0..self.value_dim {
            put(&mut self.value, first + ch, &off);
            put(&mut self.read_gate, first + ch, &off);
        }
        let bos_key = drive_or_off(card.bos_detector, card.rail, 32.);
        for pin in [0usize, 1] {
            put(&mut self.key, addr + pin, &bos_key);
        }
        for s in card.slots {
            let row = drive_or_off(s.write_detector, card.rail, 32.);
            for pin in s.slot.pins() {
                put(&mut self.key, addr + pin, &row);
            }
        }
        // Exactly one of the BOS carrier and the bound slots fires per write
        // token, so the summed detector is +1 there and -1 on hold:
        // sigmoid(+32) == 1 writes, sigmoid(-96) == 0 holds.
        let mut any_write = card.bos_detector.to_vec();
        for (i, v) in any_write.iter_mut().enumerate() {
            *v += card.slots.iter().map(|s| s.write_detector[i]).sum::<f32>()
                + bound as f32 * card.rail[i];
        }
        put(
            &mut self.beta,
            vhead,
            &drive_or_off(&any_write, card.rail, 32.),
        );
        // Carrier B over channels 0..16 (norm 16 * sqrt(16) == 64) and one
        // private payload lane per slot, so slots never share a channel.
        let carrier = drive_or_off(card.bos_detector, card.rail, inv_silu_pos(16.));
        for ch in 0..BALLAST_CARRIER_DIM {
            put(&mut self.value, first + ch, &carrier);
        }
        for s in card.slots {
            let lane = BALLAST_CARRIER_DIM + s.slot.index();
            let drive = inv_silu_pos(64. * s.amplitude as f64);
            put(
                &mut self.value,
                first + lane,
                &drive_or_off(s.write_detector, card.rail, drive),
            );
        }
        // Read q = cos(phi) k_0 + sin(phi) k_s. RMSNorm is homogeneous, so the
        // shared SiLU drive cancels and a hit leaves tan(phi) payload gain.
        let q_bos = drive_or_off(
            card.read_gate_detector,
            card.rail,
            inv_silu_pos(32. * phi.cos()),
        );
        for pin in [0usize, 1] {
            put(&mut self.query, addr + pin, &q_bos);
        }
        let q_slot = inv_silu_pos(32. * phi.sin());
        for s in card.slots {
            let row = drive_or_off(s.query_detector, card.rail, q_slot);
            for pin in s.slot.pins() {
                put(&mut self.query, addr + pin, &row);
            }
        }
        let gate = drive_or_off(card.read_gate_detector, card.rail, 32.);
        for ch in 0..self.value_dim {
            put(&mut self.read_gate, first + ch, &gate);
        }
        // The carrier occupies only channels with zero output columns, so an
        // unwritten slot emits an exact zero residual however stale the state.
        let denom = (BALLAST_HEAD_DIM as f64).sqrt() * crate::numerics::silu_f64(32.);
        for s in card.slots {
            let lane = BALLAST_CARRIER_DIM + s.slot.index();
            let gain = value_gains[lane] as f64;
            for (row, &dir) in s.readout_dir.iter().enumerate() {
                self.out[row * self.width + first + lane] = (dir as f64 / (denom * gain)) as f32;
            }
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

#[cfg(test)]
mod ballast_head_drive_tests {
    use super::{drive_or_off, inv_silu_pos, PIN_OFF_DRIVE};

    fn silu(x: f64) -> f64 {
        super::super::numerics::silu_f64(x)
    }

    #[test]
    fn drive_partitions_on_and_off_branches() {
        // Unit mean: rail.x == +1 and |detector.x| >= 1 on a 3-dim vector.
        let rail = vec![1.0_f32 / 3.0; 3];
        let on = drive_or_off(&[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], &rail, 32.);
        let off = drive_or_off(&[-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], &rail, 32.);
        let x = vec![1.0_f32; 3];
        let dot = |w: &[f32]| w.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
        assert!((dot(&on) - 32.).abs() < 1e-3, "{}", dot(&on));
        assert!((dot(&off) - PIN_OFF_DRIVE as f32).abs() < 1e-3);
        assert!(silu(dot(&off) as f64).abs() < 1e-30);
        assert!(silu(dot(&on) as f64) > 31.9);
    }

    #[test]
    fn inverse_silu_hits_requested_drive() {
        for target in [0.25_f64, 1.0, 8.0, 32.0, 64.0] {
            let u = inv_silu_pos(target);
            let back = silu(u as f64);
            assert!((back - target).abs() <= 1e-6 * target.max(1.), "{target} -> {back}");
        }
    }
}

