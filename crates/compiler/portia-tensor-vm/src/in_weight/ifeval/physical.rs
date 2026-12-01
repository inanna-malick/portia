//! Each recurrent layer shifts the previous layer's one-hot DFA state by one
//! position using the stock depthwise convolution. Its SwiGLUs index the native
//! transition with the current lexical class. At depth d every position before
//! d contains the exact state of the complete prefix (induction on d).
use super::{invalid, IFEvalLexicalMachine};
use crate::in_weight::zeros;
use crate::TensorVmError;
use safetensors_surgeon::{
    LayerMlpAppendSpec, OutputStrategy, Qwen35AttentionPayload, Qwen35DeltaPayload,
    Qwen35GeometryWitness, Qwen35HybridWidenPlan, Qwen35LayerType,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

/// Categorical embeddings and a constant ballast, in raw input-embedding units.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct IfevalPorts {
    pub first: usize,
    pub unit: f32,
    pub ballast: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct NativeIfevalLayout {
    pub persistent: bool,
    pub compute_dtype: &'static str,
    pub constant: usize,
    pub lexical: usize,
    pub state: usize,
    pub delayed: usize,
    pub readout: usize,
    pub readout_count: usize,
    pub classes: usize,
    pub states: usize,
    pub max_sequence_tokens: usize,
}

type Terms = Vec<(usize, f32)>;

impl IFEvalLexicalMachine {
    pub fn layout(
        &self,
        g: &Qwen35GeometryWitness,
        ports: IfevalPorts,
    ) -> Result<NativeIfevalLayout, TensorVmError> {
        if !ports.unit.is_finite()
            || !ports.ballast.is_finite()
            || ports.unit <= 0.
            || ports.ballast < 16. * ports.unit
            || self.next.is_empty()
            || self.next[0].is_empty()
            || g.linear_conv_kernel_dim() < 2
            || g.linear_value_head_dim() < 2
        {
            return Err(invalid(
                "invalid native lexical IFEval ports, program or recurrent dimensions",
            ));
        }
        let classes = self.next[0].len();
        let states = self.next.len();
        let lexical = ports
            .first
            .checked_add(1)
            .ok_or_else(|| invalid("invalid lexical port"))?;
        let state = lexical
            .checked_add(classes)
            .ok_or_else(|| invalid("invalid state port"))?;
        let delayed = state
            .checked_add(states)
            .ok_or_else(|| invalid("invalid delayed port"))?;
        let readout = delayed
            .checked_add(states)
            .ok_or_else(|| invalid("invalid readout port"))?;
        let max_sequence_tokens = (0..g.num_hidden_layers())
            .filter(|&i| g.layer_type(i) == Some(Qwen35LayerType::LinearAttention))
            .count();
        let readout_count = if self.mask.iter().any(|m| m & 8 != 0) {
            4
        } else {
            3
        };
        if readout
            .checked_add(readout_count)
            .is_none_or(|end| end > g.hidden_size())
            || max_sequence_tokens == 0
        {
            return Err(invalid(format!("native lexical IFEval needs {} lexical ports and two banks of {} states plus {} readouts",classes,states,readout_count)));
        }
        let persistent = self.cascade.as_ref().is_some_and(|m| {
            max_sequence_tokens >= 3
                && (m.cue.events.len() + m.header.events.len() + 11) <= 2 * states
                && g.linear_value_head_dim() > m.cue.events.len().max(m.header.events.len()).max(2)
        });
        Ok(NativeIfevalLayout {
            persistent,
            compute_dtype: "float32",
            constant: ports.first,
            lexical,
            state,
            delayed,
            readout,
            readout_count,
            classes,
            states,
            max_sequence_tokens: if persistent {
                1024
            } else {
                max_sequence_tokens
            },
        })
    }

    pub fn lower(
        &self,
        g: &Qwen35GeometryWitness,
        ports: IfevalPorts,
    ) -> Result<(Qwen35HybridWidenPlan, NativeIfevalLayout), TensorVmError> {
        let abi = self.layout(g, ports)?;
        if let Some(cascade) = self.cascade.as_ref().filter(|_| abi.persistent) {
            let layers = (0..g.num_hidden_layers())
                .filter(|&i| g.layer_type(i) == Some(Qwen35LayerType::LinearAttention))
                .take(3)
                .collect::<Vec<_>>();
            let plan = super::registers::lower(g, &abi, ports, cascade, &layers)?;
            return Ok((plan, abi));
        }
        let h = g.hidden_size();
        let k = g.linear_key_head_dim();
        let v = g.linear_value_head_dim();
        let group = g.linear_num_value_heads() / g.linear_num_key_heads();
        let taps = g.linear_conv_kernel_dim();
        let dk = abi.states.div_ceil(v - 1);
        let dv = dk * group;
        let epsilon = g.rms_norm_eps();
        let norm = ((ports.ballast * ports.ballast + 3. * ports.unit * ports.unit) / (h as f32)
            + epsilon)
            .sqrt();
        let nc = ports.ballast / norm;
        let nu = ports.unit / norm;
        let silu = 1. / (1. + (-1.0f32).exp());
        // A fixed ballast on each value head keeps inactive groups linear around
        // zero. Derive the gain using the same stock SiLU and gated RMS epsilon.
        let ballast_input = 16_f32;
        let ballast_value = ballast_input / (1. + (-ballast_input).exp());
        let gain = ((ballast_value.powi(2) + silu.powi(2)) / (k * v) as f32 + epsilon).sqrt()
            * (k as f32).sqrt()
            / silu.powi(2);
        let mut q = zeros(dk * k, h)?;
        let mut vv = zeros(dv * v, h)?;
        let mut beta = zeros(dv, h)?;
        let mut z = zeros(dv * v, h)?;
        let mut out = zeros(h, dv * v)?;
        let mut ck = zeros(dk * k, taps)?;
        let mut cv = zeros(dv * v, taps)?;
        for head in 0..dk {
            let start = head * (v - 1);
            let count = (abi.states - start).min(v - 1);
            let base = head * group * v;
            q[head * k * h + abi.constant] = 12. / nc;
            beta[head * group * h + abi.constant] = 24. / nc;
            ck[head * k * taps + taps - 1] = 1.;
            for j in 0..count {
                vv[(base + j) * h + abi.state + start + j] = 1. / nu;
                cv[(base + j) * taps + taps - 2] = 1.;
                z[(base + j) * h + abi.constant] = 1. / nc;
                out[(abi.delayed + start + j) * dv * v + base + j] = ports.unit * gain;
            }
            vv[(base + count) * h + abi.constant] = ballast_input / nc;
            cv[(base + count) * taps + taps - 2] = 1.;
        }
        let delay = Qwen35AttentionPayload::Delta(Qwen35DeltaPayload {
            qkv: [Some(q.clone()), Some(q), Some(vv)],
            conv1d: [Some(ck.clone()), Some(ck), Some(cv)],
            a_log: Some(vec![-20.; dv]),
            in_proj_b: Some(beta),
            in_proj_z: Some(z),
            out_cols: Some(out),
            ..Default::default()
        });
        let mut plan = Qwen35HybridWidenPlan::zero_widen_identity(
            dk,
            0,
            0,
            OutputStrategy::CopyUnmodifiedShards,
        );
        let layers = (0..g.num_hidden_layers())
            .filter(|&l| g.layer_type(l) == Some(Qwen35LayerType::LinearAttention))
            .collect::<Vec<_>>();
        for &layer in &layers {
            let last = Some(&layer) == layers.last();
            let dst = |s: usize, sign: f32| -> Terms {
                let mut wires = vec![(abi.state + s, sign * ports.unit)];
                if last {
                    for bit in 0..abi.readout_count {
                        if self.mask[s] & (1 << bit) != 0 {
                            wires.push((abi.readout + bit, sign * ports.unit));
                        }
                    }
                }
                wires
            };
            // Constant SiLU gates remove the previous layer's state and scratch.
            // The other gates select a token class; their up projection selects
            // the previous state. At byte zero the delayed state is all zero.
            let mut slots: Vec<(Terms, Terms, Terms)> = Vec::new();
            for lane in abi.state..abi.readout {
                slots.push((
                    vec![(abi.constant, 1. / nc)],
                    vec![(lane, 1. / nu)],
                    vec![(lane, -ports.unit / silu)],
                ));
            }
            for c in 0..abi.classes {
                let gate = vec![(abi.lexical + c, 1. / nu)];
                let base = self.next[0][c];
                slots.push((
                    gate.clone(),
                    vec![(abi.constant, 1. / nc / silu)],
                    dst(base, 1.),
                ));
                let mut groups = BTreeMap::<usize, Terms>::new();
                for s in 1..abi.states {
                    let target = self.next[s][c];
                    if target != base {
                        groups
                            .entry(target)
                            .or_default()
                            .push((abi.delayed + s, 1. / nu / silu));
                    }
                }
                for (target, up) in groups {
                    let mut down = dst(base, -1.);
                    down.extend(dst(target, 1.));
                    slots.push((gate.clone(), up, down));
                }
            }
            let n = slots.len();
            plan.added_mlp_slots = n;
            let mut gate_rows = zeros(n, h)?;
            let mut up_rows = zeros(n, h)?;
            let mut down_cols = zeros(h, n)?;
            for (i, (gate, up, down)) in slots.into_iter().enumerate() {
                for (lane, c) in gate {
                    gate_rows[i * h + lane] += c;
                }
                for (lane, c) in up {
                    up_rows[i * h + lane] += c;
                }
                for (lane, c) in down {
                    down_cols[lane * n + i] += c;
                }
            }
            plan.attention_payloads.insert(layer, delay.clone());
            plan.mlp_payloads.push(LayerMlpAppendSpec {
                layer_index: layer,
                gate_rows,
                up_rows,
                down_cols,
            });
        }
        Ok((plan, abi))
    }
}

impl crate::TensorVmBundle {
    /// Bind the native machine to the effective tokenizer, physical residual
    /// ABI, and declared context length before publishing a stock HF checkpoint.
    pub fn export_qwen35_ifeval(
        &self,
        source: &Path,
        destination: &Path,
        ports: IfevalPorts,
    ) -> Result<NativeIfevalLayout, TensorVmError> {
        let actual = crate::compile_tensor_vm_from_tokenizer_json(
            &source.join("tokenizer.json"),
            self.manifest.config.clone(),
        )?;
        if actual.mealy != self.mealy {
            return Err(invalid(
                "IFEval checkpoint vocabulary disagrees with compiled Mealy tables",
            ));
        }
        let machine = IFEvalLexicalMachine::compile(self)?;
        let g = Qwen35GeometryWitness::read(source)?;
        let abi = machine.layout(&g, ports)?;
        let config_path = source.join("config.json");
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).map_err(|source| {
                TensorVmError::Io {
                    path: config_path.clone(),
                    source,
                }
            })?)
            .map_err(|source| TensorVmError::Json {
                context: config_path.display().to_string(),
                source,
            })?;
        let limit = raw
            .get("text_config")
            .unwrap_or(&raw)
            .get("max_position_embeddings")
            .and_then(serde_json::Value::as_u64);
        if limit.is_none_or(|n| n == 0 || n > abi.max_sequence_tokens as u64) {
            return Err(invalid(format!(
                "native Mealy stack supports {} tokens; checkpoint context length is {limit:?}",
                abi.max_sequence_tokens
            )));
        }
        verify_ports(source, &g, ports, &abi, &machine)?;
        let (plan, abi) = machine.lower(&g, ports)?;
        safetensors_surgeon::apply_checkpoint_patch(
            source,
            destination,
            &plan.into_patch_plan(source)?,
        )?;
        Ok(abi)
    }
}

fn verify_ports(
    source: &Path,
    g: &Qwen35GeometryWitness,
    ports: IfevalPorts,
    abi: &NativeIfevalLayout,
    machine: &IFEvalLexicalMachine,
) -> Result<(), TensorVmError> {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let mut min_penalty = f32::INFINITY;
    crate::in_weight::ports::verify_calibrated_fp32_bus(
        source,
        g,
        machine.token_class.len(),
        |t, wire, value| {
            let expected = if wire == abi.constant {
                ports.ballast
            } else if wire == abi.lexical + machine.token_class[t] {
                ports.unit
            } else {
                0.
            };
            value == expected
        },
        |t, wire, value| {
            if wire == abi.constant {
                let base = value * ports.ballast;
                lo = lo.min(base);
                hi = hi.max(base);
                return true;
            }
            if (abi.readout..abi.readout + abi.readout_count).contains(&wire)
                && machine.token_mask[t] & (1 << (wire - abi.readout)) != 0
            {
                min_penalty = min_penalty.min(-value * ports.unit);
                return value < 0.;
            }
            value == 0.
        },
    )?;
    // A factor-of-two separation accommodates physical port rounding in the bounded stack.
    if min_penalty <= 2. * (hi - lo) {
        return Err(invalid(
            "native IFEval suppression fails to dominate the measured unembedding spread",
        ));
    }
    Ok(())
}
