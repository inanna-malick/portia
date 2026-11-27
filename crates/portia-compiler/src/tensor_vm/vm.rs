//! Batched Rust Reference Tensor-Register VM & Zero-Copy Residual/Logit Writer (`tensor_vm::vm`).

use crate::tensor_vm::{
    alu::AluLaneState,
    automaton::NUM_LAYOUT_COUNTERS,
    bundle::TensorVmBundle,
    lexer::{
        MicroOp, MicroOpKind, COL_KW_MEALY_CLASS, COL_LAYOUT_MEALY_CLASS, COL_UOP_ARG0_BASE,
        COL_UOP_ARG1_BASE, COL_UOP_KIND_BASE, MICRO_SLOTS,
    },
    TensorVmError,
};
use serde::{Deserialize, Serialize};

/// Per-step batched output of [`ReferenceTensorVm::step_batch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorVmStepOutput {
    pub emit_active: Vec<bool>,
    pub emitted_tokens: Vec<i64>,
    pub layout_state: Vec<i32>,
    pub kw_state: Vec<i32>,
    pub counters: Vec<[i32; NUM_LAYOUT_COUNTERS]>,
    pub kw_counters: Vec<Vec<i32>>,
    pub constraint_mask: Vec<Vec<bool>>,
}

/// Batched pure-Rust reference Tensor-Register VM executing the exact `.safetensors` lookup tables.
#[derive(Debug, Clone)]
pub struct ReferenceTensorVm {
    pub bundle: TensorVmBundle,
    pub batch_size: usize,
    pub lanes: Vec<AluLaneState>,
    pub layout_state: Vec<i32>,
    pub kw_state: Vec<i32>,
    pub counters: Vec<[i32; NUM_LAYOUT_COUNTERS]>,
    pub kw_counters: Vec<Vec<i32>>,
}

impl ReferenceTensorVm {
    #[must_use]
    pub fn new(bundle: TensorVmBundle, batch_size: usize) -> Self {
        let b = batch_size.max(1);
        let k_eff = bundle.manifest.num_keywords.max(1);
        let mode = bundle.manifest.config.mode;
        Self {
            bundle,
            batch_size: b,
            lanes: vec![AluLaneState::new(mode); b],
            layout_state: vec![0; b],
            kw_state: vec![0; b],
            counters: vec![[0; NUM_LAYOUT_COUNTERS]; b],
            kw_counters: vec![vec![0; k_eff]; b],
        }
    }

    pub fn reset(&mut self) {
        let mode = self.bundle.manifest.config.mode;
        let k_eff = self.bundle.manifest.num_keywords.max(1);
        for lane in &mut self.lanes {
            *lane = AluLaneState::new(mode);
        }
        self.layout_state.fill(0);
        self.kw_state.fill(0);
        self.counters.fill([0; NUM_LAYOUT_COUNTERS]);
        for kwc in &mut self.kw_counters {
            *kwc = vec![0; k_eff];
        }
    }

    /// Step all `batch_size` lanes synchronously on `token_ids` (`token_ids.len() == batch_size`).
    pub fn step_batch(&mut self, token_ids: &[u32]) -> Result<TensorVmStepOutput, TensorVmError> {
        if token_ids.len() != self.batch_size {
            return Err(TensorVmError::InvalidConfig(format!(
                "step_batch expected {} token_ids, got {}",
                self.batch_size,
                token_ids.len()
            )));
        }

        let k_eff = self.bundle.manifest.num_keywords.max(1);
        let mut emit_active = Vec::with_capacity(self.batch_size);
        let mut emitted_tokens = Vec::with_capacity(self.batch_size);
        let mut constraint_mask = Vec::with_capacity(self.batch_size);

        for (b, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= self.bundle.lexer.vocab_size {
                return Err(TensorVmError::InvalidVocabulary(format!(
                    "token_id {tid} out of bounds for vocab_size {}",
                    self.bundle.lexer.vocab_size
                )));
            }
            let row = self.bundle.lexer.row(tid);

            // 1. Synchronous Mealy layout + Aho-Corasick keyword counter update.
            let l_cls = row[COL_LAYOUT_MEALY_CLASS] as usize;
            let l_st = self.layout_state[b] as usize;
            let l_idx = l_st * self.bundle.mealy.num_layout_classes + l_cls;
            let d_base = l_idx * NUM_LAYOUT_COUNTERS;
            for c in 0..NUM_LAYOUT_COUNTERS {
                self.counters[b][c] += self.bundle.mealy.layout_deltas[d_base + c];
            }
            self.layout_state[b] = self.bundle.mealy.layout_next_state[l_idx];

            let k_cls = row[COL_KW_MEALY_CLASS] as usize;
            let k_st = self.kw_state[b] as usize;
            let k_idx = k_st * self.bundle.mealy.num_kw_classes + k_cls;
            let kd_base = k_idx * k_eff;
            for k in 0..k_eff {
                self.kw_counters[b][k] += self.bundle.mealy.kw_deltas[kd_base + k];
            }
            self.kw_state[b] = self.bundle.mealy.kw_next_state[k_idx];

            // 2. Unpack fixed `MICRO_SLOTS` micro-instructions & step ALU / Stack RAM.
            let mut uops = [MicroOp::NOP; MICRO_SLOTS];
            for s in 0..MICRO_SLOTS {
                uops[s] = MicroOp {
                    kind: MicroOpKind::from_code(row[COL_UOP_KIND_BASE + s])?,
                    arg0: row[COL_UOP_ARG0_BASE + s],
                    arg1: row[COL_UOP_ARG1_BASE + s],
                };
            }
            let (active, etok) = self.lanes[b].step_token_uops(
                tid,
                &uops,
                &self.bundle.manifest.config,
                &self.bundle.alu,
                &self.bundle.lexer,
            );
            emit_active.push(active);
            emitted_tokens.push(etok);

            // 3. Evaluate state-exact constraint mask for next-token decoding.
            let mask = self.bundle.mealy.evaluate_lane_constraint_mask(
                self.layout_state[b],
                &self.counters[b],
                &self.kw_counters[b],
                &self.bundle.manifest.config.constraints,
            );
            constraint_mask.push(mask);
        }

        Ok(TensorVmStepOutput {
            emit_active,
            emitted_tokens,
            layout_state: self.layout_state.clone(),
            kw_state: self.kw_state.clone(),
            counters: self.counters.clone(),
            kw_counters: self.kw_counters.clone(),
            constraint_mask,
        })
    }

    /// Reference zero-copy `(norm_weight, lm_head_weight)` pre-RMSNorm residual write (`[B, hidden_dim]`).
    ///
    /// Guarantees bit-exact `+0.0_f32` (`max_abs_write == 0.0`) whenever `emit_active[b] == false`.
    pub fn compute_residual_writes(
        &self,
        step: &TensorVmStepOutput,
        norm_weight: &[f32],
        lm_head_weight: &[f32],
        hidden_dim: usize,
    ) -> Result<Vec<Vec<f32>>, TensorVmError> {
        if norm_weight.len() != hidden_dim {
            return Err(TensorVmError::InvalidConfig(format!(
                "norm_weight len {} != hidden_dim {hidden_dim}",
                norm_weight.len()
            )));
        }
        if lm_head_weight.len() != self.bundle.lexer.vocab_size * hidden_dim {
            return Err(TensorVmError::InvalidConfig(format!(
                "lm_head_weight len {} != vocab_size * hidden_dim ({})",
                lm_head_weight.len(),
                self.bundle.lexer.vocab_size * hidden_dim
            )));
        }
        let one_plus = self.bundle.manifest.config.norm_kind.is_one_plus_offset();
        let scale = self.bundle.manifest.config.residual_write_scale;

        let mut out = Vec::with_capacity(self.batch_size);
        for b in 0..self.batch_size {
            if !step.emit_active[b] {
                out.push(vec![0.0_f32; hidden_dim]);
                continue;
            }
            let tok = step.emitted_tokens[b] as usize;
            let row = &lm_head_weight[tok * hidden_dim..(tok + 1) * hidden_dim];
            let mut raw = vec![0.0_f32; hidden_dim];
            let mut sq_sum = 0.0_f32;
            for j in 0..hidden_dim {
                let s = if one_plus {
                    1.0_f32 + norm_weight[j]
                } else {
                    norm_weight[j]
                };
                let inv_s = if s.abs() > 1e-6_f32 {
                    1.0_f32 / s
                } else {
                    0.0_f32
                };
                let v = row[j] * inv_s;
                raw[j] = v;
                sq_sum += v * v;
            }
            let inv_norm = scale / (sq_sum + 1e-12_f32).sqrt();
            for v in &mut raw {
                *v *= inv_norm;
            }
            out.push(raw);
        }
        Ok(out)
    }

    /// Reference emit-only logit delta (`[B, vocab_size]`): bit-exact `0.0` whenever `emit_active[b] == false`.
    #[must_use]
    pub fn compute_emit_logit_writes(&self, step: &TensorVmStepOutput) -> Vec<Vec<f32>> {
        let v = self.bundle.lexer.vocab_size;
        let bias = self.bundle.manifest.config.emit_logit_bias;
        let mut out = Vec::with_capacity(self.batch_size);
        for b in 0..self.batch_size {
            let mut row = vec![0.0_f32; v];
            if step.emit_active[b] {
                let tok = step.emitted_tokens[b] as usize;
                if tok < v {
                    row[tok] = bias;
                }
            }
            out.push(row);
        }
        out
    }

    /// Simulate an autoregressive generation loop over `model_chunks` on lane `0`, automatically
    /// splicing the VM's forced tokens back into the input stream whenever `emit_active` fires.
    ///
    /// Returns `(full_token_stream, emitted_spans)` where each span is the contiguous sequence of
    /// VM-emitted token IDs triggered by an `=` evaluation.
    pub fn run_lane0_autoregressive_chunks(
        &mut self,
        model_chunks: &[&str],
    ) -> Result<(Vec<u32>, Vec<Vec<u32>>), TensorVmError> {
        let mut full_stream = Vec::new();
        let mut emitted_spans: Vec<Vec<u32>> = Vec::new();

        for chunk in model_chunks {
            let chunk_toks = self.bundle.lexer.encode_text_greedy(chunk)?;
            for tid in chunk_toks {
                let mut batch_in = vec![0u32; self.batch_size];
                batch_in[0] = tid;
                full_stream.push(tid);
                let mut step = self.step_batch(&batch_in)?;
                if step.emit_active[0] {
                    let mut cur_span = Vec::new();
                    while step.emit_active[0] {
                        let forced = step.emitted_tokens[0] as u32;
                        cur_span.push(forced);
                        full_stream.push(forced);
                        batch_in[0] = forced;
                        step = self.step_batch(&batch_in)?;
                    }
                    emitted_spans.push(cur_span);
                }
            }
        }
        Ok((full_stream, emitted_spans))
    }
}
