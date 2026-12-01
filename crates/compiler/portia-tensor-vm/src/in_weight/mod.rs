//! Physical lowering into the native Qwen3.5 recurrent state. The residual ports carry
//! one-hot categorical signals. An inactive address or value has all coordinates zero.
pub mod decimal;
pub mod ifeval;
pub mod ports;
use crate::TensorVmError;
use safetensors_surgeon::{
    OutputStrategy, Qwen35AttentionPayload, Qwen35DeltaPayload, Qwen35GeometryWitness,
    Qwen35HybridWidenPlan, Qwen35LayerType,
};
use std::collections::BTreeSet;

/// A register's one-hot key for overwriting and its independent read query.
#[derive(Clone, Copy, Debug)]
pub struct RamAddressPort {
    pub write_wire: usize,
    pub read_wire: usize,
}

/// A class is represented in RAM by one active coordinate and a shared ballast
/// coordinate. Its output wire only carries current when a read address is active.
#[derive(Clone, Copy, Debug)]
pub struct RamValuePort {
    pub input_wire: usize,
    pub output_wire: usize,
}

#[derive(Debug)]
pub struct HouseholderRam {
    pub addresses: Vec<RamAddressPort>,
    pub values: Vec<RamValuePort>,
}

impl HouseholderRam {
    /// Add a single key head and its stock group of value heads. The first value
    /// head carries the registers, and all others in that group remain silent.
    /// Equal L2 codeword norms require a calibrated, equal amplitude on each
    /// active value input after the host layer input RMSNorm. Other positive
    /// amplitudes scale both coordinates together and preserve the class
    /// direction, but cannot certify an absolute stored norm. Inactive key
    /// and query wires must be exactly zero under the supplied residual basis.
    pub fn lower(
        &self,
        geometry: &Qwen35GeometryWitness,
        layer: usize,
        output: OutputStrategy,
    ) -> Result<Qwen35HybridWidenPlan, TensorVmError> {
        let h = geometry.hidden_size();
        let k = geometry.linear_key_head_dim();
        let v = geometry.linear_value_head_dim();
        if geometry.layer_type(layer) != Some(Qwen35LayerType::LinearAttention)
            || self.addresses.is_empty()
            || self.addresses.len() > k
            || self.values.is_empty()
            || self.values.len() >= v
        {
            return Err(TensorVmError::InvalidConfig(
                "register addresses and values plus ballast must fit the selected DeltaNet layer"
                    .into(),
            ));
        }
        let mut occupied = BTreeSet::new();
        for wire in self
            .addresses
            .iter()
            .flat_map(|p| [p.write_wire, p.read_wire])
            .chain(
                self.values
                    .iter()
                    .flat_map(|p| [p.input_wire, p.output_wire]),
            )
        {
            if wire >= h || !occupied.insert(wire) {
                return Err(TensorVmError::InvalidConfig(format!(
                    "overlapping or out-of-range RAM wire {wire}"
                )));
            }
        }
        let mut weights = RamHeadWeights::new(geometry, 1)?;
        let width = weights.width;
        let ballast = self.values.len();
        for (index, port) in self.addresses.iter().enumerate() {
            weights.query[index * h + port.read_wire] = 12.0;
            weights.key[index * h + port.write_wire] = 12.0;
            weights.beta[port.write_wire] = 20.0;
            for row in 0..self.values.len() {
                weights.read_gate[row * h + port.read_wire] = 1.0;
            }
        }
        for (index, port) in self.values.iter().enumerate() {
            weights.value[index * h + port.input_wire] = 1.0;
            weights.value[ballast * h + port.input_wire] = 1.0;
            weights.out[port.output_wire * width + index] = 1.0;
        }
        let payload = weights.into_payload()?;
        let mut plan = Qwen35HybridWidenPlan::zero_widen_identity(1, 0, 0, output);
        plan.attention_payloads
            .insert(layer, Qwen35AttentionPayload::Delta(payload));
        Ok(plan)
    }
}

fn matrix_overflow() -> TensorVmError {
    TensorVmError::InvalidConfig("RAM projection geometry overflows address space".into())
}

fn zeros(rows: usize, cols: usize) -> Result<Vec<f32>, TensorVmError> {
    Ok(vec![
        0.0;
        rows.checked_mul(cols).ok_or_else(matrix_overflow)?
    ])
}

/// New DeltaNet heads share a current-only depthwise kernel and effectively zero decay.
/// The first value head in each stock GQA-style group can carry an independent obligation.
pub struct RamHeadWeights {
    hidden: usize,
    key_dim: usize,
    value_dim: usize,
    taps: usize,
    group: usize,
    heads: usize,
    width: usize,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    read_gate: Vec<f32>,
    beta: Vec<f32>,
    out: Vec<f32>,
}

impl RamHeadWeights {
    pub fn new(g: &Qwen35GeometryWitness, heads: usize) -> Result<Self, TensorVmError> {
        if heads == 0 {
            return Err(TensorVmError::InvalidConfig(
                "at least one new RAM head is required".into(),
            ));
        }
        let hidden = g.hidden_size();
        let key_dim = g.linear_key_head_dim();
        let value_dim = g.linear_value_head_dim();
        let group = g.linear_num_value_heads() / g.linear_num_key_heads();
        let key_width = key_dim.checked_mul(heads).ok_or_else(matrix_overflow)?;
        let values = group.checked_mul(heads).ok_or_else(matrix_overflow)?;
        let width = value_dim.checked_mul(values).ok_or_else(matrix_overflow)?;
        Ok(Self {
            hidden,
            key_dim,
            value_dim,
            taps: g.linear_conv_kernel_dim(),
            group,
            heads,
            width,
            query: zeros(key_width, hidden)?,
            key: zeros(key_width, hidden)?,
            value: zeros(width, hidden)?,
            read_gate: zeros(width, hidden)?,
            beta: zeros(values, hidden)?,
            out: zeros(hidden, width)?,
        })
    }

    /// Write two equally normed one-hot-plus-ballast codewords into an independent head.
    /// Discharge/close dominates a simultaneous latch. Readout is calibrated to one unit
    /// pulse after this layer's shared RMSNormGated gain.
    #[allow(clippy::too_many_arguments)]
    pub fn pin_intent(
        &mut self,
        head: usize,
        latch: usize,
        discharge: usize,
        close: usize,
        read: usize,
        readout: &[f32],
        norm_weight: f32,
        norm_epsilon: f32,
    ) -> Result<(), TensorVmError> {
        let h = self.hidden;
        let ports = [latch, discharge, close, read];
        if head >= self.heads
            || self.value_dim < 3
            || ports.iter().any(|&i| i >= h)
            || ports.into_iter().collect::<BTreeSet<_>>().len() != ports.len()
            || readout.len() != h
            || !readout.iter().all(|x| x.is_finite())
            || !norm_weight.is_finite()
            || norm_weight == 0.0
            || !norm_epsilon.is_finite()
            || norm_epsilon <= 0.0
        {
            return Err(TensorVmError::InvalidConfig(
                "invalid PinIntent head, residual ports, readout, or norm gain".into(),
            ));
        }
        // Exchanging the two signed symbol coordinates preserves the norm exactly.
        // Simultaneous close and latch zero the active coordinate before the SiLU.
        const SYMBOL: f32 = 16.0;
        let key_row = head * self.key_dim * h;
        let value_head = head * self.group;
        let base = value_head * self.value_dim;
        let signal = SYMBOL / (self.key_dim as f32).sqrt();
        let rms = (2.0 * signal * signal / self.value_dim as f32 + norm_epsilon).sqrt();
        let gain = signal / rms * norm_weight / (1.0 + (-1.0_f32).exp());
        if !gain.is_finite() || gain == 0.0 || readout.iter().any(|&w| !(w / gain).is_finite()) {
            return Err(TensorVmError::InvalidConfig(
                "non-finite calibrated PinIntent readout".into(),
            ));
        }
        if self.beta[value_head * h..(value_head + 1) * h]
            .iter()
            .any(|&w| w != 0.0)
        {
            return Err(TensorVmError::InvalidConfig(
                "PinIntent head already assigned".into(),
            ));
        }
        self.query[key_row + read] = 12.0;
        for wire in [latch, discharge, close] {
            self.key[key_row + wire] = 12.0;
            self.beta[value_head * h + wire] = 20.0;
            self.value[(base + 2) * h + wire] = SYMBOL;
        }
        self.value[base * h + latch] = SYMBOL;
        self.value[(base + 1) * h + latch] = -SYMBOL;
        for wire in [discharge, close] {
            self.value[base * h + wire] = -SYMBOL;
            self.value[(base + 1) * h + wire] = SYMBOL;
        }
        self.read_gate[base * h + read] = 1.0;
        for (row, &weight) in readout.iter().enumerate() {
            self.out[row * self.width + base] = weight / gain;
        }
        Ok(())
    }

    pub fn into_payload(self) -> Result<Qwen35DeltaPayload, TensorVmError> {
        let kernel = |channels| -> Result<_, TensorVmError> {
            let mut weights = zeros(channels, self.taps)?;
            for channel in weights.chunks_exact_mut(self.taps) {
                channel[self.taps - 1] = 1.0;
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
            a_log: Some(vec![-20.0; self.heads * self.group]),
            in_proj_b: Some(self.beta),
            in_proj_z: Some(self.read_gate),
            out_cols: Some(self.out),
            ..Default::default()
        })
    }
}
