//! Silent-Carrier Ballast RAM for `Qwen3.5` `Gated-DeltaNet` (`solvers::deltanet::ballast_ram`).
//!
//! Eliminates empty-state `Qwen3_5RMSNormGated` noise amplification (`~100x` on `1e-2` misses) by
//! latching a token-0 BOS ballast carrier `S_0 = B_ballast k_0^T` orthogonal to all 63 positive-SiLU
//! 2-pin data keys `k_tilde_s`, with `W_{O,h_new}[:, 0..16] == 0` on widened heads (`ker(W_O)`).

use crate::error::V2CompilerError;
use crate::numerics::subspace::OrthonormalSubspace;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec, StateMatrix};
use crate::solvers::conic::carrier::eval_bf16_silu;
use faer::Mat;
use half::bf16;
use safetensors_surgeon::Qwen35DeltaPayload;
use serde::{Deserialize, Serialize};

pub const BALLAST_HEAD_DIM: usize = 128;
pub const BALLAST_CARRIER_DIM: usize = 16;
pub const BALLAST_PAYLOAD_DIM: usize = BALLAST_HEAD_DIM - BALLAST_CARRIER_DIM;
pub const BALLAST_DATA_SLOTS: usize = 63;
pub const PIN_ON_DRIVE: f64 = 6.0;
pub const PIN_OFF_DRIVE: f64 = -96.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct BallastDataSlot(u8);

impl BallastDataSlot {
    pub fn try_new(slot: usize) -> Result<Self, V2CompilerError> {
        if slot >= BALLAST_DATA_SLOTS {
            return Err(V2CompilerError::InvalidConfig {
                context: "BallastDataSlot::try_new",
                reason: format!("slot {slot} out of 0..{BALLAST_DATA_SLOTS}"),
            });
        }
        Ok(Self(slot as u8))
    }
    #[must_use]
    pub const fn index(self) -> usize { self.0 as usize }
    #[must_use]
    pub const fn pins(self) -> [usize; 2] { [2 + 2 * (self.0 as usize), 3 + 2 * (self.0 as usize)] }
}

impl TryFrom<u8> for BallastDataSlot {
    type Error = V2CompilerError;
    fn try_from(value: u8) -> Result<Self, Self::Error> { Self::try_new(usize::from(value)) }
}
impl From<BallastDataSlot> for u8 {
    fn from(slot: BallastDataSlot) -> Self { slot.0 }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BallastWriteKind {
    SeenFlag { channel: usize, amplitude: f64 },
    RutInhibitor { unit_rut_perp: Vec<f64>, gain: f64 },
}

impl BallastWriteKind {
    pub fn to_payload_vec(&self) -> Result<[f64; BALLAST_PAYLOAD_DIM], V2CompilerError> {
        let mut out = [0.0_f64; BALLAST_PAYLOAD_DIM];
        match self {
            Self::SeenFlag { channel, amplitude } => {
                if *channel >= BALLAST_PAYLOAD_DIM || !amplitude.is_finite() || *amplitude <= 0.0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "BallastWriteKind::SeenFlag",
                        reason: "invalid payload channel or nonpositive amplitude".into(),
                    });
                }
                out[*channel] = *amplitude;
            }
            Self::RutInhibitor { unit_rut_perp, gain } => {
                if unit_rut_perp.len() != BALLAST_PAYLOAD_DIM || !gain.is_finite() || *gain <= 0.0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "BallastWriteKind::RutInhibitor",
                        reason: "unit_rut_perp must have len 112 and positive finite gain".into(),
                    });
                }
                let unit = normalize_unit_vec(unit_rut_perp).ok_or_else(|| V2CompilerError::InvalidConfig {
                    context: "BallastWriteKind::RutInhibitor",
                    reason: "degenerate rut inhibitor direction".into(),
                })?;
                for (dst, &u) in out.iter_mut().zip(&unit) { *dst = -(*gain) * u; }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum BallastHeadMode {
    WidenedZeroOut { payload_out_cols: StateMatrix },
    StockMinimalSingular { head_out_cols: StateMatrix, sensitive_rows: StateMatrix, ballast_rank: usize },
}

#[derive(Debug, Clone)]
pub struct SilentCarrierBallast {
    pub mode: BallastHeadMode,
    pub ballast_vec: [f64; BALLAST_HEAD_DIM],
    pub w_out: StateMatrix,
    pub rms_eps: f64,
}

impl SilentCarrierBallast {
    pub fn widened(payload_out_cols: StateMatrix, w_u_top: Option<&OrthonormalSubspace>) -> Result<Self, V2CompilerError> {
        let d = payload_out_cols.nrows();
        if d == 0 || payload_out_cols.hidden_dim() != BALLAST_PAYLOAD_DIM {
            return Err(V2CompilerError::DimensionMismatch {
                context: "SilentCarrierBallast::widened(payload_out_cols)",
                expected: BALLAST_PAYLOAD_DIM,
                actual: payload_out_cols.hidden_dim(),
            });
        }
        let mut cols: Vec<Vec<f64>> = (0..BALLAST_PAYLOAD_DIM)
            .map(|c| (0..d).map(|r| payload_out_cols.row(r)[c]).collect())
            .collect();
        if let Some(q_wu) = w_u_top.filter(|q| q.rank() > 0) {
            if q_wu.hidden_dim() != d {
                return Err(V2CompilerError::DimensionMismatch {
                    context: "SilentCarrierBallast::widened(w_u_top)", expected: d, actual: q_wu.hidden_dim(),
                });
            }
            for col in &mut cols { *col = q_wu.project_out(&q_wu.project_out(col)); }
        }
        let mut w_flat = vec![0.0_f64; d * BALLAST_HEAD_DIM];
        for r in 0..d {
            for c in 0..BALLAST_PAYLOAD_DIM {
                w_flat[r * BALLAST_HEAD_DIM + BALLAST_CARRIER_DIM + c] = cols[c][r];
            }
        }
        let w_out = StateMatrix::try_new("ballast_widened_w_out", d, BALLAST_HEAD_DIM, w_flat)?;
        let mut ballast_vec = [0.0_f64; BALLAST_HEAD_DIM];
        let entry = (BALLAST_HEAD_DIM as f64 / BALLAST_CARRIER_DIM as f64).sqrt();
        ballast_vec[..BALLAST_CARRIER_DIM].fill(entry);
        Ok(Self { mode: BallastHeadMode::WidenedZeroOut { payload_out_cols }, ballast_vec, w_out, rms_eps: 1e-6 })
    }

    pub fn stock_minimal_singular(head_out_cols: StateMatrix, sensitive_rows: StateMatrix, ballast_rank: usize) -> Result<Self, V2CompilerError> {
        let (d, m) = (head_out_cols.nrows(), sensitive_rows.nrows());
        if d == 0 || m == 0 || !(1..=BALLAST_CARRIER_DIM).contains(&ballast_rank)
            || head_out_cols.hidden_dim() != BALLAST_HEAD_DIM || sensitive_rows.hidden_dim() != d
        {
            return Err(V2CompilerError::InvalidConfig {
                context: "SilentCarrierBallast::stock_minimal_singular",
                reason: "expected W_O (d, 128), sensitive_rows (m, d), ballast_rank in 1..=16".into(),
            });
        }
        let prod = Mat::<f64>::from_fn(m, BALLAST_HEAD_DIM, |i, j| {
            let s_row = sensitive_rows.row(i);
            (0..d).map(|r| s_row[r] * head_out_cols.row(r)[j]).sum()
        });
        let svd = prod.svd().map_err(|_| V2CompilerError::SvdConvergence {
            context: "SilentCarrierBallast::stock_minimal_singular",
        })?;
        let v = svd.V();
        let mut raw = [0.0_f64; BALLAST_HEAD_DIM];
        for k in 0..ballast_rank {
            let col = BALLAST_HEAD_DIM - 1 - k;
            for j in 0..BALLAST_HEAD_DIM { raw[j] += v[(j, col)]; }
        }
        let unit = normalize_unit_vec(&raw).ok_or_else(|| V2CompilerError::InvalidConfig {
            context: "SilentCarrierBallast::stock_minimal_singular",
            reason: "degenerate minimal singular ballast vector".into(),
        })?;
        let scale = (BALLAST_HEAD_DIM as f64).sqrt();
        let ballast_vec = std::array::from_fn(|i| scale * unit[i]);
        Ok(Self {
            mode: BallastHeadMode::StockMinimalSingular { head_out_cols: head_out_cols.clone(), sensitive_rows, ballast_rank },
            ballast_vec, w_out: head_out_cols, rms_eps: 1e-6,
        })
    }

    #[must_use]
    pub fn ballast_norm(&self) -> f64 { l2_norm(&self.ballast_vec) }

    #[must_use]
    pub fn to_qwen35_delta_payload(&self, a_log_zero_decay: f32) -> Qwen35DeltaPayload {
        Qwen35DeltaPayload {
            a_log: Some(vec![a_log_zero_decay]),
            out_cols: Some(self.w_out.as_slice().iter().map(|&v| v as f32).collect()),
            ..Qwen35DeltaPayload::default()
        }
    }

    #[must_use]
    pub fn analytical_payload_response(&self, phi_rad: f64, payload_v: &[f64; BALLAST_PAYLOAD_DIM]) -> [f64; BALLAST_PAYLOAD_DIM] {
        let (tan_phi, b_norm, v_norm) = (phi_rad.tan(), self.ballast_norm().max(1e-12), l2_norm(payload_v));
        let denom = (1.0 + (tan_phi * v_norm / b_norm).powi(2)).sqrt();
        let scale = ((BALLAST_HEAD_DIM as f64).sqrt() / b_norm) * (tan_phi / denom);
        std::array::from_fn(|i| scale * payload_v[i])
    }
}

#[must_use]
pub fn bos_pre_silu_key() -> [f64; BALLAST_HEAD_DIM] {
    let mut u = [PIN_OFF_DRIVE; BALLAST_HEAD_DIM];
    u[0] = PIN_ON_DRIVE;
    u[1] = PIN_ON_DRIVE;
    u
}

#[must_use]
pub fn slot_pre_silu_key(slot: BallastDataSlot) -> [f64; BALLAST_HEAD_DIM] {
    let mut u = [PIN_OFF_DRIVE; BALLAST_HEAD_DIM];
    let [p0, p1] = slot.pins();
    u[p0] = PIN_ON_DRIVE;
    u[p1] = PIN_ON_DRIVE;
    u
}

#[must_use]
pub fn normalize_silu_key_bf16(pre_silu: &[f64; BALLAST_HEAD_DIM]) -> [bf16; BALLAST_HEAD_DIM] {
    let post: [f64; BALLAST_HEAD_DIM] = std::array::from_fn(|i| eval_bf16_silu(bf16::from_f64(pre_silu[i])).to_f64());
    let norm = l2_norm(&post).max(1e-12);
    std::array::from_fn(|i| bf16::from_f64(post[i] / norm))
}

#[must_use]
pub fn mixed_query_bf16(slot: BallastDataSlot, phi_rad: f64) -> [bf16; BALLAST_HEAD_DIM] {
    let k0 = normalize_silu_key_bf16(&bos_pre_silu_key());
    let ks = normalize_silu_key_bf16(&slot_pre_silu_key(slot));
    let (c, s) = (phi_rad.cos(), phi_rad.sin());
    std::array::from_fn(|i| bf16::from_f64(c * k0[i].to_f64() + s * ks[i].to_f64()))
}

#[derive(Debug, Clone)]
pub struct Bf16BallastRecurrence {
    pub state: [[bf16; BALLAST_HEAD_DIM]; BALLAST_HEAD_DIM],
}

impl Default for Bf16BallastRecurrence {
    fn default() -> Self { Self { state: [[bf16::ZERO; BALLAST_HEAD_DIM]; BALLAST_HEAD_DIM] } }
}

impl Bf16BallastRecurrence {
    pub fn latch_bos(&mut self, ballast: &SilentCarrierBallast) {
        let k0 = normalize_silu_key_bf16(&bos_pre_silu_key());
        self.apply_step_bf16(&k0, &ballast.ballast_vec, 1.0, 1.0);
    }

    pub fn step_write_slot(&mut self, slot: BallastDataSlot, write: &BallastWriteKind, alpha: f64, beta: f64) -> Result<(), V2CompilerError> {
        let payload = write.to_payload_vec()?;
        let mut v = [0.0_f64; BALLAST_HEAD_DIM];
        v[BALLAST_CARRIER_DIM..].copy_from_slice(&payload);
        let ks = normalize_silu_key_bf16(&slot_pre_silu_key(slot));
        self.apply_step_bf16(&ks, &v, alpha, beta);
        Ok(())
    }

    pub fn apply_step_bf16(&mut self, k_hat: &[bf16; BALLAST_HEAD_DIM], v: &[f64; BALLAST_HEAD_DIM], alpha: f64, beta: f64) {
        let (a, b) = (bf16::from_f64(alpha).to_f64(), bf16::from_f64(beta).to_f64());
        let kf: [f64; BALLAST_HEAD_DIM] = std::array::from_fn(|j| k_hat[j].to_f64());
        for r in 0..BALLAST_HEAD_DIM {
            let sk = dot_f64(&self.state[r].map(bf16::to_f64), &kf);
            let vr = bf16::from_f64(v[r]).to_f64();
            for c in 0..BALLAST_HEAD_DIM {
                self.state[r][c] = bf16::from_f64(a * (self.state[r][c].to_f64() - b * sk * kf[c]) + b * vr * kf[c]);
            }
        }
    }

    #[must_use]
    pub fn query_rmsnorm_gated_bf16(&self, ballast: &SilentCarrierBallast, q: &[bf16; BALLAST_HEAD_DIM], z_pre_silu: &[f64; BALLAST_HEAD_DIM]) -> ([f64; BALLAST_HEAD_DIM], Vec<f64>) {
        let qf: [f64; BALLAST_HEAD_DIM] = std::array::from_fn(|j| q[j].to_f64());
        let raw: [f64; BALLAST_HEAD_DIM] = std::array::from_fn(|r| bf16::from_f64(dot_f64(&self.state[r].map(bf16::to_f64), &qf)).to_f64());
        let inv_rms = 1.0 / (raw.iter().map(|x| x * x).sum::<f64>() / (BALLAST_HEAD_DIM as f64) + ballast.rms_eps).sqrt();
        let y: [f64; BALLAST_HEAD_DIM] = std::array::from_fn(|i| {
            bf16::from_f64(raw[i] * inv_rms * eval_bf16_silu(bf16::from_f64(z_pre_silu[i])).to_f64()).to_f64()
        });
        let out: Vec<f64> = (0..ballast.w_out.nrows()).map(|r| dot_f64(ballast.w_out.row(r), &y)).collect();
        (y, out)
    }
}
