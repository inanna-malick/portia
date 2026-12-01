//! Native sigmoid comparisons, SwiGLU arithmetic, and causal token-delay heads.
use super::{DecimalPorts, DIGITS, SYMBOLS};
use crate::{in_weight::zeros, TensorVmError};
use safetensors_surgeon::{
    LayerMlpAppendSpec, Qwen35AttentionPayload, Qwen35DeltaPayload, Qwen35GeometryWitness,
    Qwen35HybridWidenPlan, Qwen35LayerType,
};
pub(super) type Signal = Vec<(usize, f32)>;
pub(super) struct Slot {
    gate: Signal,
    up: Signal,
    down: Signal,
}

pub(super) struct Circuit {
    pub(super) g: Qwen35GeometryWitness,
    pub(super) ports: DecimalPorts,
    pub(super) next_wire: usize,
    pub(super) layers: Vec<Vec<Slot>>,
    pub(super) history: Vec<usize>,
    pub(super) plan: Qwen35HybridWidenPlan,
}

impl Circuit {
    pub(super) fn equals_integer(&mut self, expr: Signal, value: usize, up: Signal, down: Signal) {
        let mut low = expr;
        low.extend(self.bias(-(value as f32)));
        self.step(low.clone(), up.clone(), down.clone());
        low.extend(self.bias(-1.0));
        self.step(low, up, scaled(down, -1.0));
    }

    /// Unit one-hot plus ballast passes through SiLU, the stock 1/sqrt(k)
    /// query scale, the configured gated RMS norm and SiLU(1) output gate.
    pub(super) fn class_readout_gain(&self) -> f32 {
        let k = self.g.linear_key_head_dim() as f32;
        let v = self.g.linear_value_head_dim() as f32;
        let amp = 1.0 / (1.0 + (-1.0f32).exp());
        (2.0 * amp * amp / (k * v) + self.g.rms_norm_eps()).sqrt() * k.sqrt() / (amp * amp)
    }

    pub(super) fn wire(&mut self) -> usize {
        let wire = self.next_wire;
        self.next_wire += 1;
        wire
    }

    pub(super) fn term(&self, wire: usize, coeff: f32) -> Signal {
        vec![(wire, coeff / self.ports.unit)]
    }

    pub(super) fn bias(&self, coeff: f32) -> Signal {
        vec![(self.ports.constant, coeff / self.ports.constant_level)]
    }

    pub(super) fn slot(&mut self, gate: Signal, up: Signal, down: Signal) {
        self.layers
            .last_mut()
            .unwrap()
            .push(Slot { gate, up, down });
    }

    pub(super) fn output(&self, wire: usize, coeff: f32) -> Signal {
        vec![(wire, coeff * self.ports.unit)]
    }

    // Render ReLU(x) at x in Z/4. The smallest nonzero argument is 1/4.
    pub(super) fn relu(&mut self, expr: Signal, up: Signal, down: Signal) {
        self.slot(scaled(expr, 128.0), up, scaled(down, 1.0 / 128.0));
    }

    // Integer x >= 0, multiplied by an arbitrary second operand. Two shifted
    // SiLUs have a flat difference above the threshold.
    pub(super) fn step(&mut self, mut expr: Signal, up: Signal, down: Signal) {
        expr.extend(self.bias(0.75));
        self.relu(expr.clone(), up.clone(), scaled(down.clone(), 2.0));
        expr.extend(self.bias(-0.5));
        self.relu(expr, up, scaled(down, -2.0));
    }

    pub(super) fn next_layer(&mut self) {
        self.layers.push(Vec::new());
    }

    pub(super) fn token(&self, offset: usize, symbol: usize) -> Signal {
        self.term(self.history[offset] + symbol, 1.0)
    }

    // A fresh expression starts at the beginning of a sequence or a new line.
    // Reject an arithmetic-looking suffix of a longer unsupported expression.
    pub(super) fn prior_token_in_expression(&self, offset: usize) -> Signal {
        (0..SYMBOLS)
            .filter(|sym| *sym != super::LINE_START)
            .flat_map(|sym| self.token(offset, sym))
            .collect()
    }
    pub(super) fn is_digit(&self, offset: usize) -> Signal {
        (0..DIGITS).flat_map(|d| self.token(offset, d)).collect()
    }

    pub(super) fn number(&self, first_from_right: usize, digits: usize) -> Signal {
        (0..digits)
            .flat_map(|p| {
                (1..DIGITS).flat_map(move |d| {
                    self.term(
                        self.history[first_from_right + p] + d,
                        (d * 10usize.pow(p as u32)) as f32,
                    )
                })
            })
            .collect()
    }

    // Three causal convolution taps delay a one-hot token by one, two or
    // three places. These heads are shift registers; Householder RAM uses the
    // instantaneous tap. Only the first value head of each stock group reads out.
    pub(super) fn delay_line(&mut self, max_offset: usize) -> Result<(), TensorVmError> {
        let h = self.g.hidden_size();
        let k = self.g.linear_key_head_dim();
        let v = self.g.linear_value_head_dim();
        let taps = self.g.linear_conv_kernel_dim();
        let group = self.g.linear_num_value_heads() / self.g.linear_num_key_heads();
        if taps < 4 || v <= SYMBOLS {
            return Err(TensorVmError::InvalidConfig("decimal delay line requires four taps and room for the categorical token plus ballast".into()));
        }
        let depth = max_offset.div_ceil(3);
        while self.history.len() <= max_offset {
            let layer = self.layers.len();
            if self.g.layer_type(layer) != Some(Qwen35LayerType::LinearAttention) {
                if layer >= self.g.num_hidden_layers() {
                    return Err(TensorVmError::InvalidConfig(format!(
                        "decimal window needs {depth} linear-attention layers"
                    )));
                }
                self.next_layer();
                continue;
            }
            let source = *self.history.last().unwrap();
            let mut q = zeros(3 * k, h)?;
            let mut gate = zeros(3 * group, h)?;
            let mut vv = zeros(3 * group * v, h)?;
            let mut z = zeros(3 * group * v, h)?;
            let mut out = zeros(h, 3 * group * v)?;
            let mut ck = zeros(3 * k, taps)?;
            let mut cv = zeros(3 * group * v, taps)?;
            for head in 0..3 {
                let dst = self.next_wire;
                self.next_wire += SYMBOLS;
                if self.next_wire > h {
                    return Err(TensorVmError::InvalidConfig(
                        "residual too narrow for decimal history".into(),
                    ));
                }
                self.history.push(dst);
                let base = head * group * v;
                let bias = self.ports.constant;
                let scale = self.ports.constant_level;
                q[(head * k) * h + bias] = 12.0 / scale;
                gate[(head * group) * h + bias] = 24.0 / scale;
                ck[(head * k) * taps + taps - 1] = 1.0;
                for symbol in 0..SYMBOLS {
                    vv[(base + symbol) * h + source + symbol] = 1.0 / self.ports.unit;
                    // The same categorical amplitude goes to the common ballast.
                    vv[(base + SYMBOLS) * h + source + symbol] = 1.0 / self.ports.unit;
                    z[(base + symbol) * h + bias] = 1.0 / scale;
                    // q scales the state by 1/sqrt(k) before RMS; include its epsilon.
                    let gain = self.class_readout_gain();
                    out[(dst + symbol) * (3 * group * v) + base + symbol] = self.ports.unit * gain;
                }
                for channel in base..=base + SYMBOLS {
                    cv[channel * taps + taps - 2 - head] = 1.0;
                }
            }
            let payload = Qwen35DeltaPayload {
                qkv: [Some(q.clone()), Some(q), Some(vv)],
                conv1d: [Some(ck.clone()), Some(ck), Some(cv)],
                a_log: Some(vec![-20.0; 3 * group]),
                in_proj_b: Some(gate),
                in_proj_z: Some(z),
                out_cols: Some(out),
                ..Default::default()
            };
            self.plan
                .attention_payloads
                .insert(layer, Qwen35AttentionPayload::Delta(payload));
            self.next_layer();
        }
        Ok(())
    }

    /// Use the native query-output sigmoid as an integer comparator. All keys
    /// and queries in the added head are zero, so attention at every position
    /// returns the same constant value supplied at every source position. The
    /// gate lives on the current query, is unrotated, and saturates at a half-
    /// integer boundary. This avoids subtracting two large nearly equal
    /// floating-point SiLU values before subtracting a high place value.
    pub(super) fn quotient_digit(
        &mut self,
        remainder: usize,
        divisor: usize,
        place: f32,
    ) -> Result<usize, TensorVmError> {
        self.next_layer();
        let mut layer = self.layers.len() - 1;
        while self.g.layer_type(layer) != Some(Qwen35LayerType::FullAttention) {
            if layer >= self.g.num_hidden_layers() {
                return Err(TensorVmError::InvalidConfig(
                    "insufficient full-attention stages for decimal quotient digits".into(),
                ));
            }
            self.next_layer();
            layer += 1;
        }
        let h = self.g.hidden_size();
        let dim = self.g.head_dim();
        let group = self.g.num_attention_heads() / self.g.num_key_value_heads();
        if dim < 9 {
            return Err(TensorVmError::InvalidConfig(
                "nine comparator lanes required per quotient digit".into(),
            ));
        }
        let digit = self.wire();
        if digit >= h {
            return Err(TensorVmError::InvalidConfig(
                "residual too narrow for quotient".into(),
            ));
        }
        let mut query_gate = zeros(2 * group * dim, h)?;
        let mut values = zeros(dim, h)?;
        let mut out = zeros(h, group * dim)?;
        let bias = self.ports.constant;
        for d in 1..=9 {
            let lane = d - 1;
            let row = (dim + lane) * h;
            query_gate[row + remainder] = 64.0 / self.ports.unit;
            query_gate[row + divisor] = -(d as f32) * place * 64.0 / self.ports.unit;
            query_gate[row + bias] = 32.0 / self.ports.constant_level;
            values[lane * h + bias] = 1.0 / self.ports.constant_level;
            out[digit * group * dim + lane] = self.ports.unit;
        }
        self.plan.attention_payloads.insert(
            layer,
            Qwen35AttentionPayload::Gqa(safetensors_surgeon::Qwen35GqaPayload {
                query_gate_rows: Some(query_gate),
                value_rows: Some(values),
                out_cols: Some(out),
                ..Default::default()
            }),
        );
        self.relu(
            self.term(digit, 1.0),
            self.term(divisor, 1.0),
            self.output(remainder, -place),
        );
        Ok(digit)
    }
    pub(super) fn finish(mut self) -> Result<Qwen35HybridWidenPlan, TensorVmError> {
        let h = self.g.hidden_size();
        if self.next_wire > h || self.layers.len() > self.g.num_hidden_layers() {
            return Err(TensorVmError::InvalidConfig(format!(
                "decimal lowering needs {} wires and {} layers",
                self.next_wire,
                self.layers.len()
            )));
        }
        let width = self.layers.iter().map(Vec::len).max().unwrap_or(0);
        self.plan.added_mlp_slots = width;
        for (layer_index, slots) in self.layers.into_iter().enumerate() {
            if slots.is_empty() {
                continue;
            }
            let mut layer = LayerMlpAppendSpec {
                layer_index,
                gate_rows: zeros(width, h)?,
                up_rows: zeros(width, h)?,
                down_cols: zeros(h, width)?,
            };
            for (s, Slot { gate, up, down }) in slots.into_iter().enumerate() {
                for (w, c) in gate {
                    layer.gate_rows[s * h + w] += c;
                }
                for (w, c) in up {
                    layer.up_rows[s * h + w] += c;
                }
                for (w, c) in down {
                    layer.down_cols[w * width + s] += c;
                }
            }
            self.plan.mlp_payloads.push(layer);
        }
        Ok(self.plan)
    }
}

pub(super) fn scaled(mut expression: Signal, scale: f32) -> Signal {
    for (_, coefficient) in &mut expression {
        *coefficient *= scale;
    }
    expression
}
