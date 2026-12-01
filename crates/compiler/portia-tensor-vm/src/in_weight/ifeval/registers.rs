//! Persistent native registers for a proven reset-or-hold factorization. Cue
//! and header state are read before the token. The phase and output latches
//! read after it, matching the reference rule order at an assistant boundary.
use super::{
    cascade::{Cascade, Watcher},
    invalid, IfevalPorts, NativeIfevalLayout,
};
use crate::{in_weight::zeros, TensorVmError};
use safetensors_surgeon::{
    LayerMlpAppendSpec, OutputStrategy, Qwen35AttentionPayload, Qwen35DeltaPayload,
    Qwen35GeometryWitness, Qwen35HybridWidenPlan,
};

type Terms = Vec<(usize, f32)>;
type Slot = (Terms, Terms, Terms);
struct WriteHead {
    // All terms evaluate in logical one-hot units.
    enable: Terms,
    values: Vec<Terms>,
    output: usize,
}

struct Registers<'a> {
    g: &'a Qwen35GeometryWitness,
    a: &'a NativeIfevalLayout,
    p: IfevalPorts,
    nc: f32,
    nu: f32,
}

impl Registers<'_> {
    fn native_heads(
        &self,
        heads: &[WriteHead],
        delayed: bool,
    ) -> Result<Qwen35AttentionPayload, TensorVmError> {
        let h = self.g.hidden_size();
        let k = self.g.linear_key_head_dim();
        let v = self.g.linear_value_head_dim();
        let group = self.g.linear_num_value_heads() / self.g.linear_num_key_heads();
        let taps = self.g.linear_conv_kernel_dim();
        let dk = 2;
        let dv = dk * group;
        let stride = dv * v;
        let c = self.a.constant;
        let mut q = zeros(dk * k, h)?;
        let mut key = zeros(dk * k, h)?;
        let mut value = zeros(stride, h)?;
        let mut z = zeros(stride, h)?;
        let mut beta = zeros(dv, h)?;
        let mut out = zeros(h, stride)?;
        let mut cq = zeros(dk * k, taps)?;
        let mut ck = cq.clone();
        let mut cv = zeros(stride, taps)?;
        let norm = |wire| if wire == c { self.nc } else { self.nu };
        let amp = 1. / (1. + (-1.0f32).exp());
        let ballast = 16_f32 / (1. + (-16_f32).exp());
        let gain = ((amp * amp + ballast * ballast) / (k * v) as f32 + self.g.rms_norm_eps())
            .sqrt()
            * (k as f32).sqrt()
            / (amp * amp);
        for (i, reg) in heads.iter().enumerate() {
            let count = reg.values.len();
            if count >= v {
                return Err(invalid(
                    "IFEval categorical register exceeds value-head width",
                ));
            }
            let base = i * group * v;
            let ki = i * k;
            let tap = taps - 1 - usize::from(delayed);
            q[ki * h + c] = 12. / self.nc;
            cq[ki * taps + taps - 1] = 1.;
            ck[ki * taps + tap] = 1.;
            if delayed {
                // The exact, unmodified input embedding selects this key; an
                // identity column has an all-zero key irrespective of sequence length.
                for &(wire, coef) in &reg.enable {
                    key[ki * h + wire] += 12. * coef / norm(wire);
                }
                beta[i * group * h + c] = 32. / self.nc;
            } else {
                // The sigmoid beta thresholds computed event readouts before
                // they can write a register, including a true zero/clear.
                key[ki * h + c] = 12. / self.nc;
                for &(wire, coef) in &reg.enable {
                    beta[i * group * h + wire] += 64. * coef / norm(wire);
                }
                beta[i * group * h + c] -= 32. / self.nc;
            }
            for (j, terms) in reg.values.iter().enumerate() {
                for &(wire, coef) in terms {
                    value[(base + j) * h + wire] += coef / norm(wire);
                }
                z[(base + j) * h + c] = 1. / self.nc;
                cv[(base + j) * taps + tap] = 1.;
                out[(reg.output + j) * stride + base + j] = self.p.unit * gain;
            }
            value[(base + count) * h + c] = 16. / self.nc;
            cv[(base + count) * taps + tap] = 1.;
        }
        Ok(Qwen35AttentionPayload::Delta(Qwen35DeltaPayload {
            qkv: [Some(q), Some(key), Some(value)],
            conv1d: [Some(cq), Some(ck), Some(cv)],
            a_log: Some(vec![-30.; dv]),
            in_proj_b: Some(beta),
            in_proj_z: Some(z),
            out_cols: Some(out),
            ..Default::default()
        }))
    }

    fn gates(
        &self,
        p: &Watcher,
        register: usize,
        first: usize,
        count: usize,
    ) -> (WriteHead, Vec<Slot>) {
        let lexical = self.a.lexical;
        let mut en = Vec::new();
        let mut values = vec![Vec::new(); p.events.len()];
        for (c, write) in p.writes.iter().enumerate() {
            if let Some(dst) = write {
                en.push((lexical + c, 1.));
                values[*dst].push((lexical + c, 1.));
            }
        }
        let amp = 1. / (1. + (-1.0f32).exp());
        let mut slots = Vec::new();
        for c in 0..self.a.classes {
            let gate = vec![(lexical + c, 1. / self.nu)];
            for bit in 0..count {
                let base = (p.events[0][c] >> bit) & 1;
                let mut up = if base == 1 {
                    vec![(self.a.constant, 1. / self.nc)]
                } else {
                    Vec::new()
                };
                for (s, row) in p.events.iter().enumerate().skip(1) {
                    let delta = f32::from((row[c] >> bit) & 1) - f32::from(base);
                    if delta != 0. {
                        up.push((register + s, delta / self.nu));
                    }
                }
                if !up.is_empty() {
                    slots.push((gate.clone(), up, vec![(first + bit, self.p.unit / amp)]));
                }
            }
        }
        (
            WriteHead {
                enable: en,
                values,
                output: register,
            },
            slots,
        )
    }
}

pub(super) fn lower(
    g: &Qwen35GeometryWitness,
    a: &NativeIfevalLayout,
    p: IfevalPorts,
    m: &Cascade,
    layers: &[usize],
) -> Result<Qwen35HybridWidenPlan, TensorVmError> {
    let h = g.hidden_size();
    let c = a.constant;
    let norm =
        ((p.ballast * p.ballast + 6. * p.unit * p.unit) / h as f32 + g.rms_norm_eps()).sqrt();
    let r = Registers {
        g,
        a,
        p,
        nc: p.ballast / norm,
        nu: p.unit / norm,
    };
    let lex = a.state;
    let header = lex + m.cue.events.len();
    let hits = header + m.header.events.len();
    let boundary = hits + 3;
    let phase = boundary + 1;
    let accepted = phase + 1;
    let flags = accepted + 3;
    if flags + 3 > a.readout {
        return Err(invalid(
            "insufficient register workspace for lexical IFEval",
        ));
    }
    let (lex_head, mut s0) = r.gates(&m.cue, lex, hits, 3);
    let (header_head, events) = r.gates(&m.header, header, boundary, 1);
    s0.extend(events);
    let staged = [
        r.native_heads(&[lex_head, header_head], true)?,
        r.native_heads(
            &[WriteHead {
                enable: vec![(boundary, 1.)],
                values: vec![vec![(c, 1.)]],
                output: phase,
            }],
            false,
        )?,
        r.native_heads(
            &[
                WriteHead {
                    enable: vec![(accepted, 1.)],
                    values: vec![vec![(c, 1.)]],
                    output: flags,
                },
                WriteHead {
                    enable: vec![(accepted + 1, 1.), (accepted + 2, 1.)],
                    values: vec![vec![(accepted + 1, 1.)], vec![(accepted + 2, 1.)]],
                    output: flags + 1,
                },
            ],
            false,
        )?,
    ];
    let slots = (0..3)
        .map(|bit| {
            (
                vec![(c, 32. / r.nc), (phase, -64. / r.nu)],
                vec![(hits + bit, 1. / r.nu)],
                vec![(accepted + bit, p.unit / 32.)],
            )
        })
        .collect::<Vec<_>>();
    let release = (0..3)
        .map(|bit| {
            (
                vec![(phase, 64. / r.nu), (c, -32. / r.nc)],
                vec![(flags + bit, 1. / r.nu)],
                vec![(a.readout + bit, p.unit / 32.)],
            )
        })
        .collect::<Vec<_>>();
    let programs = [s0, slots, release];
    let n = programs.iter().map(Vec::len).max().unwrap_or(0);
    let mut plan =
        Qwen35HybridWidenPlan::zero_widen_identity(2, 0, n, OutputStrategy::CopyUnmodifiedShards);
    for ((&layer, attention), ops) in layers.iter().zip(staged).zip(programs) {
        plan.attention_payloads.insert(layer, attention);
        let mut gate_rows = zeros(n, h)?;
        let mut up_rows = zeros(n, h)?;
        let mut down_cols = zeros(h, n)?;
        for (i, (gt, up, down)) in ops.into_iter().enumerate() {
            for (w, coef) in gt {
                gate_rows[i * h + w] += coef;
            }
            for (w, coef) in up {
                up_rows[i * h + w] += coef;
            }
            for (w, coef) in down {
                down_cols[w * n + i] += coef;
            }
        }
        plan.mlp_payloads.push(LayerMlpAppendSpec {
            layer_index: layer,
            gate_rows,
            up_rows,
            down_cols,
        });
    }
    Ok(plan)
}
