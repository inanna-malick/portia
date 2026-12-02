//! A residual transport proposal, distinct from state private to a newly widened head.
use crate::error::V2CompilerError;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU16;

/// Index zero is the homogeneous rail. Data wires start at one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DarkWireId(pub NonZeroU16);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DarkReadoutClaim {
    /// The compensated *linear* word table annihilates every proposed column.
    /// The stock disarmed-logit check also covers the RMS denominator.
    ExactLinearNull,
    /// The stock disarmed/cold/warm evidence determines the scope of the claim.
    CheckedLowLeakage,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OmegaDarkFrame {
    pub claim: DarkReadoutClaim,
    /// A unit vector, followed by mutually orthogonal unit data directions.
    pub rail: Vec<f32>,
    pub wires: Vec<Vec<f32>>,
}

impl OmegaDarkFrame {
    pub fn validate(&self, hidden: usize) -> Result<(), V2CompilerError> {
        let invalid = |reason: &str| V2CompilerError::WireIntegrity(reason.into());
        if hidden == 0 || self.wires.len() >= hidden || self.wires.len() > usize::from(u16::MAX) {
            return Err(invalid("invalid dark frame rank"));
        }
        let columns = std::iter::once(&self.rail).chain(&self.wires);
        for (i, c) in columns.clone().enumerate() {
            if c.len() != hidden || c.iter().any(|v| !v.is_finite()) {
                return Err(invalid("dark frame has an invalid column"));
            }
            for (j, u) in columns.clone().take(i + 1).enumerate() {
                let dot: f64 = c
                    .iter()
                    .zip(u)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum();
                if (dot - f64::from(i == j)).abs() > 1e-5 {
                    return Err(invalid("dark frame columns must be orthonormal"));
                }
            }
        }
        Ok(())
    }
    pub fn wire(&self, id: DarkWireId) -> Option<&[f32]> {
        self.wires
            .get(usize::from(id.0.get()) - 1)
            .map(Vec::as_slice)
    }

    /// After input RMSNorm this reader sees <u,h>/rms(h). Reference and data
    /// directions use the same denominator, including the stock epsilon.
    pub fn rail_reader(&self, gamma: &[f32]) -> Result<Vec<f32>, V2CompilerError> {
        self.validate(gamma.len())?;
        if gamma
            .iter()
            .any(|x| !x.is_finite() || (1. + *x).abs() < 1e-6)
        {
            return Err(V2CompilerError::WireIntegrity(
                "native dark rail has a singular layer gain".into(),
            ));
        }
        Ok(self
            .rail
            .iter()
            .zip(gamma)
            .map(|(u, g)| u / (1. + g))
            .collect())
    }

    /// SiLU(x)*x + SiLU(-x)*(-x) = x*x. Every selected coordinate contributes
    /// its observed squared activation at token zero, independently of KV.
    /// A partial set of probes is allowed and its variation is checked at the
    /// consumer. The compiled weights are ordinary widened SwiGLU slots.
    pub fn bootstrap_slots(
        &self,
        post_attn_gamma: &[f32],
        probe_count: usize,
        amplitude: f32,
    ) -> Result<safetensors_surgeon::LayerMlpAppendSpec, V2CompilerError> {
        let h = post_attn_gamma.len();
        self.rail_reader(post_attn_gamma)?;
        if probe_count == 0
            || probe_count > h
            || probe_count > portia_core::TOTAL_RESERVED_SLOTS / 2
            || !amplitude.is_finite()
            || amplitude <= 0.
        {
            return Err(V2CompilerError::WireIntegrity(
                "invalid token-0 rail amplitude or SwiGLU probe footprint".into(),
            ));
        }
        let slots = probe_count * 2;
        let mut gate = vec![0.; slots * h];
        let mut down = vec![0.; slots * h];
        for p in 0..probe_count {
            let coordinate = p * h / probe_count;
            for (j, sign) in [(0, 1.), (1, -1.)] {
                let s = 2 * p + j;
                gate[s * h + coordinate] = sign / (1. + post_attn_gamma[coordinate]);
                for (i, &u) in self.rail.iter().enumerate() {
                    down[i * slots + s] = amplitude * u / probe_count as f32;
                }
            }
        }
        Ok(safetensors_surgeon::LayerMlpAppendSpec {
            layer_index: 0,
            up_rows: gate.clone(),
            gate_rows: gate,
            down_cols: down,
        })
    }
}

/// Recognize the signed coordinate pairs and the single constant down direction
/// emitted by `bootstrap_slots`. A physical shutter may share an interval only
/// in this form, with independent state/readback proofs for every native slot.
pub(super) fn is_homogeneous_producer(entry: &super::WireSlotEntryJson) -> bool {
    let width = entry.w_gate.len();
    let hidden = entry.w_down.len();
    let probes = width / 2;
    if probes == 0
        || !width.is_multiple_of(2)
        || probes > hidden
        || entry.slot_hi.checked_sub(entry.slot_lo) != Some(width)
        || entry.w_gate != entry.w_up
        || entry.router_weights.is_some()
        || entry.router_biases.is_some()
        || entry.post_conv_calibrated
        || entry.pass_scale != [1.; 3]
    {
        return false;
    }
    let uniform_down = entry.w_down.iter().all(|row| {
        row.len() == width && row[0].is_finite() && row.iter().all(|&x| x == row[0])
    });
    uniform_down
        && entry.w_down.iter().any(|row| row[0] != 0.)
        && entry.w_gate.chunks_exact(2).enumerate().all(|(probe, pair)| {
            let coord = probe * hidden / probes;
            pair[0].len() == hidden
                && pair[1].len() == hidden
                && pair[0].iter().zip(&pair[1]).enumerate().all(|(i, (&a, &b))| {
                    if i == coord {
                        a.is_finite() && a != 0. && b == -a
                    } else {
                        a == 0. && b == 0.
                    }
                })
        })
}

/// Which physical output is excluded from the paired carrier-only leakage probe.
/// The full release replay always observes the unmodified live readout.
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RailGuard {
    #[default]
    WholeModel,
    DisarmInstalledReadout { slot: crate::ir_id::ClipboardSlotId },
}

impl RailGuard {
    pub fn admits(self, installed_slot: Option<crate::ir_id::ClipboardSlotId>) -> bool {
        match self {
            Self::WholeModel => true,
            Self::DisarmInstalledReadout { slot } => Some(slot) == installed_slot,
        }
    }
}

/// A CPU-verified precursor archive and the location of the producer slots in it.
/// The stock measurement records are content-addressed separately from the
/// distributed patched checkpoint. The live model needs no capture tables.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RailConsumerWitness {
    pub guard: RailGuard,
    pub frame: OmegaDarkFrame,
    pub producer_slot_lo: usize,
    pub probe_count: usize,
    pub amplitude: f32,
    pub consumer_prefixes: Vec<Vec<u32>>,
    pub producer: super::deployment::InstalledSubstrate,
    pub baseline: super::deployment::InstalledSubstrate,
    pub request_sha256:String,
    pub capture_file: String,
    pub capture_sha256: String,
}

impl RailConsumerWitness {
    /// Every physical output logit is checked at each designated input cursor.
    /// The hidden receiver still scans every effective input ID for each prefix.
    /// This keeps the stored logit evidence linear in vocabulary width.
    pub fn guard_tokens(vocab: usize) -> Result<Vec<u32>, V2CompilerError> {
        if vocab < 2 || u32::try_from(vocab - 1).is_err() {
            return Err(V2CompilerError::WireIntegrity(
                "invalid vocabulary width for stock rail probes".into(),
            ));
        }
        let width = vocab.min(256);
        Ok((0..width)
            .map(|i| ((i as u64 * (vocab as u64 - 1)) / (width as u64 - 1)) as u32)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::RailConsumerWitness;

    #[test]
    fn registered_output_guards_cover_both_edges_with_linear_storage() {
        assert!(RailConsumerWitness::guard_tokens(1).is_err());
        assert_eq!(RailConsumerWitness::guard_tokens(3).unwrap(),[0,1,2]);
        let qwen=RailConsumerWitness::guard_tokens(248_077).unwrap();
        assert_eq!(qwen.len(),256);
        assert_eq!((qwen[0],qwen[255]),(0,248_076));
        assert!(qwen.windows(2).all(|w|w[0]<w[1]));
    }
}

/// Operator selects the physical precursor and context slice. Rust checks them
/// and issues finite input cursors and the full output domain for the worker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RailCapturePlan {
    #[serde(default)]
    pub guard: RailGuard,
    pub baseline_checkpoint: std::path::PathBuf,
    pub producer_checkpoint: std::path::PathBuf,
    pub layer: usize,
    pub consumer_prefixes: Vec<Vec<u32>>,
    pub frame: OmegaDarkFrame,
    pub producer_slot_lo: usize,
    pub probe_count: usize,
    pub amplitude:f32,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RailCaptureRequest {
    pub guard: RailGuard,
    pub schema_version:&'static str,
    pub baseline:super::deployment::InstalledSubstrate,
    pub producer:super::deployment::InstalledSubstrate,
    pub layer:usize,
    pub effective_vocab:usize,
    pub physical_vocab:usize,
    pub hidden_size:usize,
    pub guard_input_ids:Vec<u32>,
    pub consumer_prefixes:Vec<Vec<u32>>,
    pub frame:OmegaDarkFrame,
    pub producer_slot_lo:usize,
    pub probe_count:usize,
    pub amplitude:f32,
}


#[derive(Clone,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum CoactiveFrameOperand {
    Reader {tensor:String,index:usize,norm_tensor:String},
    Writer {tensor:String,index:usize},
}

// Preserve the existing nominal orthogonality requirement for older operator
// plans, applying the same limit to the actually stored BF16 coefficients.
const fn default_coactive_projection_bound() -> f32 { 1e-5 }

/// Caller declares the finite circuit and the allowed projection/gain bounds.
/// Matrix dimensions and all checkpoint filenames are resolved by Rust.
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RailFramePlan {
    pub baseline_checkpoint:std::path::PathBuf,
    pub rank:usize,
    pub consumer_layers:Vec<usize>,
    pub coactive_operands:Vec<CoactiveFrameOperand>,
    pub max_word_projection:f32,
    pub max_reader_norm:f32,
    #[serde(default = "default_coactive_projection_bound")]
    pub max_coactive_projection:f32,
    pub amplitude:f32,
    pub probe_count:usize,
}
#[derive(Clone,Debug,Serialize)]
pub struct RailFrameRequest{
    pub schema_version:&'static str,
    pub baseline:super::deployment::InstalledSubstrate,
    pub rank:usize,
    pub hidden_size:usize,
    pub physical_vocab:usize,
    pub word_tensor:String,
    pub final_norm_tensor:String,
    pub consumer_norm_tensors:Vec<String>,
    pub coactive_operands:Vec<CoactiveFrameOperand>,
    pub max_word_projection:f32,
    pub max_reader_norm:f32,
    pub max_coactive_projection:f32,
    pub amplitude:f32,
    pub probe_count:usize,
}
