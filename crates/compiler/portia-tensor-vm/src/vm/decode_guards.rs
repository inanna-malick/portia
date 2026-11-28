use super::{ReferenceTensorVm, TensorVmStepOutput};

use crate::{
    automaton::{
        CounterIndex, DynamicLaneConstraints, EOS_RESCUE_DYN_KW_ROW, LATCH_BAN_ASCII_LOWER,
        LATCH_BAN_ASCII_UPPER, LATCH_BAN_COMMAS, LATCH_JSON_FORMAT, LAYOUT_FLAG_OPEN_SENT,
        TOK_BIT_HAS_ASCII_LOWER, TOK_BIT_HAS_ASCII_UPPER, TOK_BIT_HAS_COMMA, TOK_BIT_IS_STOP,
        TURN_FLAG_IN_THINK,
    },
    TensorVmError, VmMode,
};

impl ReferenceTensorVm {
    pub(super) fn lane_dyn_constraints(&self, b: usize) -> DynamicLaneConstraints {
        let in_a = self.in_assistant[b] != 0;
        let post_drain_guard = in_a
            && self.lanes[b].draining_emit == 0
            && self.lane_mode[b] == VmMode::Arithmetic
            && (self.lanes[b].alu_state == crate::alu::ALU_AFTER_EQ_DRAIN
                || self.lanes[b].bool_kw_state == crate::alu::BOOL_KW_AFTER_DRAIN_PUNCT);
        DynamicLaneConstraints {
            in_assistant: in_a,
            block_glued_digit_after_drain: post_drain_guard,
            struct_state: self.struct_state[b],
            aux_state: self.aux_state[b],
            json_state: self.json_state[b],
            latch_flags: self.latch_flags[b],
            dyn_min_words: self.dyn_min_words[b],
            dyn_max_words: self.dyn_max_words[b],
            dyn_min_sentences: self.dyn_min_sentences[b],
            dyn_max_sentences: self.dyn_max_sentences[b],
            dyn_min_paragraphs: self.dyn_min_paragraphs[b],
            dyn_max_paragraphs: self.dyn_max_paragraphs[b],
            dyn_star_paragraphs: self.dyn_star_paragraphs[b],
            dyn_min_bullets: self.dyn_min_bullets[b],
            dyn_max_bullets: self.dyn_max_bullets[b],
            dyn_min_highlights: self.dyn_min_highlights[b],
            dyn_min_placeholders: self.dyn_min_placeholders[b],
            dyn_min_cap_words: self.dyn_min_cap_words[b],
            dyn_max_cap_words: self.dyn_max_cap_words[b],
            dyn_ban_letter_mask: self.dyn_ban_letter_mask[b],
            cur_word_hash: self.cur_word_hash[b],
            forbid_hashes: self.forbid_hashes[b],
            c_letter: self.c_letter[b],
            dyn_let_idx: self.dyn_let_idx[b],
            dyn_let_min: self.dyn_let_min[b],
            dyn_let_max: self.dyn_let_max[b],
            kw_word_cnt: self.kw_word_cnt[b],
            dyn_kw_hash: self.dyn_kw_hash[b],
            dyn_kw_min: self.dyn_kw_min[b],
            dyn_kw_max: self.dyn_kw_max[b],
            eos_nudged: self.eos_nudged[b] != 0,
        }
    }

    pub(super) fn can_drain_kw_toks_lane(&self, b: usize) -> bool {
        let v = self.bundle.lexer.vocab_size;
        let kw_len = self.dyn_kw_toks[b][0].clamp(0, 4) as usize;
        if kw_len == 0 || self.dyn_kw_hash[b] <= 0 || self.dyn_kw_min[b] <= 0 {
            return false;
        }
        let kw_bonus = i32::from(self.cur_word_hash[b] == self.dyn_kw_hash[b]);
        let rem = self.dyn_kw_min[b] - (self.kw_word_cnt[b] + kw_bonus);
        if !(1..=10).contains(&rem) {
            return false;
        }
        let constraints = &self.bundle.manifest.config.constraints;
        let eff_min_w = constraints
            .min_words_before_stop
            .unwrap_or(0)
            .max(self.dyn_min_words[b]);
        let eff_max_w = match (constraints.max_words, self.dyn_max_words[b] > 0) {
            (Some(sm), true) => Some(sm.min(self.dyn_max_words[b]).max(eff_min_w)),
            (Some(sm), false) => Some(sm.max(eff_min_w)),
            (None, true) => Some(self.dyn_max_words[b].max(eff_min_w)),
            (None, false) => None,
        };
        if let Some(mw) = eff_max_w {
            if self.counters[b][CounterIndex::Words.idx()] + 1 > mw {
                return false;
            }
        }
        let eff_min_s = constraints
            .min_sentences_before_stop
            .unwrap_or(0)
            .max(self.dyn_min_sentences[b]);
        if self.dyn_max_sentences[b] > 0 {
            let ms = self.dyn_max_sentences[b].max(eff_min_s);
            let l_flags = self.bundle.mealy.layout_state_flags[self.layout_state[b] as usize];
            if self.counters[b][CounterIndex::Sentences.idx()] >= ms
                && (l_flags & LAYOUT_FLAG_OPEN_SENT) == 0
            {
                return false;
            }
        }
        let lf = self.latch_flags[b];
        let mut case_fb = 0i32;
        if constraints.ban_commas || (lf & LATCH_BAN_COMMAS) != 0 {
            case_fb |= TOK_BIT_HAS_COMMA;
        }
        if (lf & LATCH_BAN_ASCII_UPPER) != 0 {
            case_fb |= TOK_BIT_HAS_ASCII_UPPER;
        }
        if (lf & LATCH_BAN_ASCII_LOWER) != 0 {
            case_fb |= TOK_BIT_HAS_ASCII_LOWER;
        }
        for k in 0..kw_len {
            let kt = self.dyn_kw_toks[b][1 + k];
            if kt < 0 || (kt as usize) >= v {
                return false;
            }
            if (self.bundle.mealy.tok_constraint_bits[kt as usize] & case_fb) != 0 {
                return false;
            }
        }
        true
    }

    #[must_use]
    pub fn current_step_output(&self) -> TensorVmStepOutput {
        let mut emit_active = Vec::with_capacity(self.batch_size);
        let mut emitted_tokens = Vec::with_capacity(self.batch_size);
        let mut constraint_mask = Vec::with_capacity(self.batch_size);

        for b in 0..self.batch_size {
            let now_tf = self.bundle.mealy.turn_state_flags[self.turn_state[b] as usize];
            let in_a = self.in_assistant[b] != 0;
            let in_th = (now_tf & TURN_FLAG_IN_THINK) != 0;
            let active = (in_a || in_th) && self.lanes[b].draining_emit != 0;
            let etok = if active {
                self.lanes[b].last_emitted_tok.max(0)
            } else {
                0
            };
            emit_active.push(active);
            emitted_tokens.push(etok);

            let dyn_c = self.lane_dyn_constraints(b);
            let mut mask = self.bundle.mealy.evaluate_lane_constraint_mask_with_latches(
                self.layout_state[b],
                &self.counters[b],
                &self.kw_counters[b],
                &self.bundle.manifest.config.constraints,
                &dyn_c,
            );
            if active && (etok as usize) < mask.len() {
                mask[etok as usize] = true;
            }
            constraint_mask.push(mask);
        }

        TensorVmStepOutput {
            emit_active,
            emitted_tokens,
            layout_state: self.layout_state.clone(),
            kw_state: self.kw_state.clone(),
            counters: self.counters.clone(),
            kw_counters: self.kw_counters.clone(),
            constraint_mask,
        }
    }

    pub fn arm_eos_rescue_from_logits(
        &mut self,
        raw_logits: &[Vec<f32>],
        alive_mask: &[bool],
    ) -> TensorVmStepOutput {
        if !self.bundle.manifest.config.enable_ifeval_prompt_latches {
            return self.current_step_output();
        }
        let v = self.bundle.lexer.vocab_size;
        for b in 0..self.batch_size.min(raw_logits.len()).min(alive_mask.len()) {
            if !alive_mask[b] || self.in_assistant[b] == 0 || self.lanes[b].draining_emit != 0 {
                continue;
            }
            let row = &raw_logits[b];
            let lim = row.len().min(v);
            if lim == 0 {
                continue;
            }
            let mut best_tid = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (tid, &val) in row[..lim].iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tid = tid;
                }
            }
            if (self.bundle.mealy.tok_constraint_bits[best_tid] & TOK_BIT_IS_STOP) == 0 {
                continue;
            }
            let dyn_c = self.lane_dyn_constraints(b);
            let can_kw = self.can_drain_kw_toks_lane(b);
            let rescue_row = self.bundle.mealy.evaluate_lane_eos_rescue_row_ex(
                self.layout_state[b],
                &self.counters[b],
                &self.kw_counters[b],
                &self.bundle.manifest.config.constraints,
                &dyn_c,
                can_kw,
            );
            if rescue_row == EOS_RESCUE_DYN_KW_ROW {
                let prow = [
                    self.dyn_kw_toks[b][0],
                    self.dyn_kw_toks[b][1],
                    self.dyn_kw_toks[b][2],
                    self.dyn_kw_toks[b][3],
                    self.dyn_kw_toks[b][4],
                ];
                self.load_custom_prefix_slice(b, &prow);
            } else if rescue_row >= 0 {
                self.load_emit_prefix_row(b, rescue_row as usize);
            } else {
                let let_idx = self.dyn_let_idx[b].clamp(0, 25);
                let eff_let_min = if (self.dyn_ban_letter_mask[b] & (1 << let_idx)) != 0 {
                    0
                } else {
                    self.dyn_let_min[b]
                };
                let cap_bonus =
                    self.bundle.mealy.aux_stop_bonuses[(self.aux_state[b] as usize) * 4 + 2];
                let kw_bonus = i32::from(
                    self.dyn_kw_hash[b] > 0 && self.cur_word_hash[b] == self.dyn_kw_hash[b],
                );
                let eff_kw_min = if self.dyn_kw_hash[b] > 0 {
                    self.dyn_kw_min[b]
                } else {
                    0
                };
                if (self.latch_flags[b] & LATCH_JSON_FORMAT) == 0
                    && ((eff_let_min > 0 && self.c_letter[b] < eff_let_min)
                        || (self.dyn_min_cap_words[b] > 0
                            && self.counters[b][CounterIndex::CapWords.idx()] + cap_bonus
                                < self.dyn_min_cap_words[b])
                        || (eff_kw_min > 0 && self.kw_word_cnt[b] + kw_bonus < eff_kw_min))
                {
                    self.eos_nudged[b] = 1;
                }
            }
        }
        self.current_step_output()
    }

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
}
