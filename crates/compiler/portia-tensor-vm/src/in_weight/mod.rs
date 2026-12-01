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
        let taps = geometry.linear_conv_kernel_dim();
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
        let group = geometry.linear_num_value_heads() / geometry.linear_num_key_heads();
        let width = v.checked_mul(group).ok_or_else(matrix_overflow)?;
        let mut query = zeros(k, h)?;
        let mut key = zeros(k, h)?;
        let mut value = zeros(width, h)?;
        let mut read_gate = zeros(width, h)?;
        let mut beta = zeros(group, h)?;
        let mut out = zeros(h, width)?;
        let ballast = self.values.len();
        for (index, port) in self.addresses.iter().enumerate() {
            query[index * h + port.read_wire] = 12.0;
            key[index * h + port.write_wire] = 12.0;
            beta[port.write_wire] = 20.0;
            for row in 0..self.values.len() {
                read_gate[row * h + port.read_wire] = 1.0;
            }
        }
        for (index, port) in self.values.iter().enumerate() {
            value[index * h + port.input_wire] = 1.0;
            value[ballast * h + port.input_wire] = 1.0;
            out[port.output_wire * width + index] = 1.0;
        }
        let kernel = |channels| -> Result<_, TensorVmError> {
            let mut weights = zeros(channels, taps)?;
            for channel in weights.chunks_exact_mut(taps) {
                channel[taps - 1] = 1.0;
            }
            Ok(Some(weights))
        };
        let payload = Qwen35DeltaPayload {
            qkv: [Some(query), Some(key), Some(value)],
            conv1d: [kernel(k)?, kernel(k)?, kernel(width)?],
            a_log: Some(vec![-20.0; group]),
            in_proj_b: Some(beta),
            in_proj_z: Some(read_gate),
            out_cols: Some(out),
            ..Default::default()
        };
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
