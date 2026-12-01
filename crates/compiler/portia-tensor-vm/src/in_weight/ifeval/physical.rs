//! Each recurrent layer shifts the previous layer's binary DFA state by one
//! position using the stock depthwise convolution. Its SwiGLUs index the native
//! transition with the current lexical class. At depth d every position before
//! d contains the exact state of the complete prefix (induction on d).
use super::{invalid, NativeIfevalProgram};
use crate::in_weight::ports::{config, io};
use crate::in_weight::zeros;
use crate::TensorVmError;
use safetensors_surgeon::{
    LayerMlpAppendSpec, OutputStrategy, Qwen35AttentionPayload, Qwen35DeltaPayload,
    Qwen35GeometryWitness, Qwen35HybridWidenPlan, Qwen35LayerType,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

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
    pub rescue_token_ids: Vec<u32>,
    pub classes: usize,
    pub states: usize,
    pub state_wires: usize,
    pub max_sequence_tokens: usize,
}

type Terms = Vec<(usize, f32)>;

impl NativeIfevalProgram {
    /// Width of one scratch bank. The general machine encodes the quotient
    /// state in binary; the persistent factorization shares the same two banks.
    pub fn state_wires(&self) -> usize {
        let binary =
            (usize::BITS - self.next.len().saturating_sub(1).leading_zeros()).max(1) as usize;
        self.cascade.as_ref().map_or(binary, |m| {
            binary.max((m.cue.events.len() + m.header.events.len() + 11).div_ceil(2))
        })
    }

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
        let state_wires = self.state_wires();
        let lexical = ports
            .first
            .checked_add(1)
            .ok_or_else(|| invalid("invalid lexical port"))?;
        let state = lexical
            .checked_add(classes)
            .ok_or_else(|| invalid("invalid state port"))?;
        let delayed = state
            .checked_add(state_wires)
            .ok_or_else(|| invalid("invalid delayed port"))?;
        let readout = delayed
            .checked_add(state_wires)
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
            .and_then(|n| n.checked_add(self.rescue_tokens.len()))
            .is_none_or(|end| end > g.hidden_size())
            || max_sequence_tokens == 0
        {
            return Err(invalid(format!("native lexical IFEval needs {} lexical ports and two banks of {} states plus {} readouts",classes,state_wires,readout_count)));
        }
        let persistent = self.cascade.as_ref().is_some_and(|m| {
            max_sequence_tokens >= 3
                && (m.cue.events.len() + m.header.events.len() + 11) <= 2 * state_wires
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
            rescue_token_ids: self.rescue_tokens.clone(),
            classes,
            states,
            state_wires,
            max_sequence_tokens: if persistent {
                1024.min(self.horizon)
            } else {
                max_sequence_tokens.min(self.horizon)
            },
        })
    }

    fn lower(
        &self,
        g: &Qwen35GeometryWitness,
        ports: IfevalPorts,
        raw_stop: bool,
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
        let dk = abi.state_wires.div_ceil(v - 1);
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
            let count = (abi.state_wires - start).min(v - 1);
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
        let predicates = transition_cubes(&self.next);
        for &layer in &layers {
            let last = Some(&layer) == layers.last();
            // Every selected cube contributes a digital next-state word. A pair
            // of separated SiLU knees gives the match gate a flat, unit plateau
            // on either side of the decision margin.
            let mut slots: Vec<(Terms, Terms, Terms)> = Vec::new();
            for lane in abi.state..abi.readout {
                slots.push((
                    vec![(abi.constant, 1. / nc)],
                    vec![(lane, 1. / nu)],
                    vec![(lane, -ports.unit / silu)],
                ));
            }
            for (&(care, ones, target), classes) in &predicates {
                let mut selector = Vec::new();
                let mut required = ones.count_ones() as f32;
                for bit in 0..abi.state_wires {
                    if care & (1usize << bit) != 0 {
                        let sign = if ones & (1usize << bit) != 0 { 1. } else { -1. };
                        selector.push((abi.delayed + bit, sign * 64. / nu));
                    }
                }
                if classes.len() != abi.classes {
                    required += 1.;
                    selector.extend(classes.iter().map(|&c| (abi.lexical + c, 64. / nu)));
                }
                let mut word = (0..abi.state_wires)
                    .filter(|&bit| target & (1usize << bit) != 0)
                    .map(|bit| (abi.state + bit, ports.unit))
                    .collect::<Terms>();
                if last {
                    word.extend(
                        (0..abi.readout_count)
                            .filter(|&bit| self.mask[target] & (1 << bit) != 0)
                            .map(|bit| (abi.readout + bit, ports.unit)),
                    );
                }
                if last && raw_stop {
                    if let Some(tid) = self.emitted[target] {
                        let index = self
                            .rescue_tokens
                            .binary_search(&tid)
                            .map_err(|_| invalid("missing physical EOS rescue token"))?;
                        word.push((abi.readout + abi.readout_count + index, ports.unit));
                    }
                }
                for (offset, sign) in [(0.75, 1.), (0.25, -1.)] {
                    let mut gate = selector.clone();
                    gate.push((abi.constant, 64. * (offset - required) / nc));
                    slots.push((gate, vec![(abi.constant, sign / (32. * nc))], word.clone()));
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

/// Prefix cubes partition the reachable binary state codes. Input columns with
/// the same cube and destination use one categorical selector.
fn transition_cubes(next: &[Vec<usize>]) -> BTreeMap<(usize, usize, usize), Vec<usize>> {
    type Cubes = BTreeMap<(usize, usize, usize), Vec<usize>>;
    fn visit(
        cubes: &mut Cubes,
        rows: &[Vec<usize>],
        class: usize,
        care: usize,
        ones: usize,
        split: usize,
    ) {
        let target = rows[0][class];
        if rows.iter().all(|row| row[class] == target) {
            if target != 0 {
                cubes.entry((care, ones, target)).or_default().push(class);
            }
            return;
        }
        if rows.len() <= split {
            visit(cubes, rows, class, care, ones, split / 2);
            return;
        }
        visit(cubes, &rows[..split], class, care | split, ones, split / 2);
        visit(
            cubes,
            &rows[split..],
            class,
            care | split,
            ones | split,
            split / 2,
        );
    }
    let mut cubes = BTreeMap::new();
    for c in 0..next[0].len() {
        visit(
            &mut cubes,
            next,
            c,
            0,
            0,
            next.len().next_power_of_two() / 2,
        );
    }
    cubes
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
        if actual.mealy != self.mealy
            || actual.lexer.lexer_table != self.lexer.lexer_table
            || actual.alu.pow10_table != self.alu.pow10_table
        {
            return Err(invalid(
                "IFEval checkpoint vocabulary disagrees with the compiled lexer or Mealy tables",
            ));
        }
        let raw = config(&source.join("config.json"))?;
        let generation = source.join("generation_config.json");
        let overrides = if generation.try_exists().map_err(|e| io(&generation, e))? {
            Some(config(&generation)?)
        } else {
            None
        };
        let eos_value = overrides
            .as_ref()
            .and_then(|c| c.get("eos_token_id"))
            .or_else(|| raw.get("text_config").unwrap_or(&raw).get("eos_token_id"))
            .ok_or_else(|| invalid("missing stock IFEval EOS token IDs"))?;
        let eos_ids = eos_value
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(std::slice::from_ref(eos_value))
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&id| {
                        self.mealy
                            .tok_constraint_bits
                            .get(id)
                            .is_some_and(|b| b & crate::automaton::TOK_BIT_IS_STOP != 0)
                    })
                    .ok_or_else(|| {
                        invalid("stock IFEval EOS disagrees with the compiled stop vocabulary")
                    })
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        if eos_ids.is_empty() {
            return Err(invalid("stock IFEval requires a nonempty EOS set"));
        }
        let limit = raw
            .get("text_config")
            .unwrap_or(&raw)
            .get("max_position_embeddings")
            .and_then(serde_json::Value::as_u64);
        let bound = limit
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                invalid("native IFEval requires a positive checkpoint context length")
            })?;
        let machine = NativeIfevalProgram::compile(self, bound)?;
        let g = Qwen35GeometryWitness::read(source)?;
        let abi = machine.layout(&g, ports)?;
        if limit.is_none_or(|n| n == 0 || n > abi.max_sequence_tokens as u64) {
            return Err(invalid(format!(
                "native Mealy stack supports {} tokens; checkpoint context length is {limit:?}",
                abi.max_sequence_tokens
            )));
        }
        let raw_stop = verify_ports(
            source,
            &g,
            ports,
            &abi,
            &machine,
            &self.mealy.tok_constraint_bits,
            &eos_ids,
        )?;
        let (plan, abi) = machine.lower(&g, ports, raw_stop)?;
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
    machine: &NativeIfevalProgram,
    constraint_bits: &[i32],
    eos_ids: &BTreeSet<usize>,
) -> Result<bool, TensorVmError> {
    let mut best_id = usize::MAX;
    let mut best_by_stop = [f32::NEG_INFINITY; 2];
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let mut min_penalty = f32::INFINITY;
    let mut max_penalty = 0.0_f32;
    let mut min_rescue = f32::INFINITY;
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
                if !base.is_finite() {
                    return false;
                }
                let stop = usize::from(constraint_bits[t] & crate::automaton::TOK_BIT_IS_STOP != 0);
                best_by_stop[stop] = best_by_stop[stop].max(base);
                if base > hi || (base == hi && t < best_id) {
                    best_id = t;
                }
                lo = lo.min(base);
                hi = hi.max(base);
                return true;
            }
            if (abi.readout..abi.readout + abi.readout_count).contains(&wire)
                && machine.token_mask[t] & (1 << (wire - abi.readout)) != 0
            {
                min_penalty = min_penalty.min(-value * ports.unit);
                max_penalty = max_penalty.max(-value * ports.unit);
                return value < 0. && (value * ports.unit).is_finite();
            }
            if let Some(i) = wire.checked_sub(abi.readout + abi.readout_count) {
                if machine.rescue_tokens.get(i) == Some(&(t as u32)) {
                    min_rescue = min_rescue.min(value * ports.unit);
                    return value > 0. && (value * ports.unit).is_finite();
                }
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
    if min_rescue <= 2. * ((hi - lo) + abi.readout_count as f32 * max_penalty) {
        return Err(invalid(
            "native IFEval correction does not dominate the measured suppression and base logits",
        ));
    }
    // The calibrated source readout is a common positive RMS scale times
    // this constant column. Reject a cross-class near-tie that could collapse
    // after multiplication. Exact ties share the stock lowest-index argmax.
    let [continuation, stop] = best_by_stop;
    if !machine.rescue_tokens.is_empty()
        && stop.is_finite()
        && continuation.is_finite()
        && stop != continuation
        && (stop - continuation).abs() <= 8. * f32::EPSILON * stop.abs().max(continuation.abs())
    {
        return Err(invalid(
            "source stopping preference is unresolved at FP32 precision",
        ));
    }
    let raw_stop = constraint_bits[best_id] & crate::automaton::TOK_BIT_IS_STOP != 0;
    if raw_stop && !eos_ids.contains(&best_id) {
        return Err(invalid(
            "source prefers a VM stop token outside the stock generation EOS set",
        ));
    }
    Ok(raw_stop)
}
