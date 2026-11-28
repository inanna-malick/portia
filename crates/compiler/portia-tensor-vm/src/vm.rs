//! Batched Rust Reference Tensor-Register VM & Zero-Copy Residual/Logit Writer (`tensor_vm::vm`).

use crate::{
    alu::AluLaneState,
    automaton::{
        DynamicLaneConstraints, PromptRuleId, BASE_LAYOUT_COUNTERS, LATCH_BAN_ASCII_LOWER,
        LATCH_BAN_ASCII_UPPER, LATCH_BAN_COMMAS, LATCH_JSON_FORMAT, LATCH_REQUIRE_POSTSCRIPT,
        LATCH_TITLE_DOUBLE_ANGLE, LATCH_TWO_RESPONSES, LATCH_WRAP_DOUBLE_QUOTES,
        NUM_IFEVAL_TOK_COLS, NUM_LAYOUT_COUNTERS, NUM_STRUCT_COUNTERS, TURN_EVT_ENTER_ASST,
        TURN_EVT_ENTER_THINK, TURN_EVT_KEEP_START, TURN_EVT_NONE, TURN_FLAG_IN_ASSISTANT,
        TURN_FLAG_IN_PROMPT,
    },
    bundle::TensorVmBundle,
    lexer::{
        MicroOp, MicroOpKind, COL_KW_MEALY_CLASS, COL_LAYOUT_MEALY_CLASS, COL_LEADING_SPACE,
        COL_PRIMARY_INT_VAL, COL_PRIMARY_NUM_DIGITS, COL_UOP_ARG0_BASE, COL_UOP_ARG1_BASE,
        COL_UOP_KIND_BASE, EMIT_ROW_WIDTH, MICRO_SLOTS,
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
    pub struct_state: Vec<i32>,
    pub json_state: Vec<i32>,
    pub turn_state: Vec<i32>,
    pub in_assistant: Vec<i32>,
    pub prompt_latch_state: Vec<i32>,
    pub prompt_int_state: Vec<i32>,
    pub prompt_digit_acc: Vec<i32>,
    pub last_prompt_int: Vec<i32>,
    pub latch_flags: Vec<i32>,
    pub dyn_min_words: Vec<i32>,
    pub dyn_max_words: Vec<i32>,
    pub dyn_min_sentences: Vec<i32>,
    pub dyn_min_paragraphs: Vec<i32>,
    pub dyn_min_bullets: Vec<i32>,
    pub dyn_max_bullets: Vec<i32>,
    pub dyn_min_highlights: Vec<i32>,
    pub counters: Vec<[i32; NUM_LAYOUT_COUNTERS]>,
    pub kw_counters: Vec<Vec<i32>>,
}

impl ReferenceTensorVm {
    #[must_use]
    pub fn new(bundle: TensorVmBundle, batch_size: usize) -> Self {
        let b = batch_size.max(1);
        let k_eff = bundle.manifest.num_keywords.max(1);
        let mode = bundle.manifest.config.mode;
        let start_in_prompt = bundle.manifest.config.step_prompt_tokens
            && bundle.manifest.config.enable_ifeval_prompt_latches;
        let init_turn = if start_in_prompt {
            0
        } else {
            bundle.mealy.turn_asst_locked_state
        };
        let init_asst = i32::from(!start_in_prompt);
        Self {
            bundle,
            batch_size: b,
            lanes: vec![AluLaneState::new(mode); b],
            layout_state: vec![0; b],
            kw_state: vec![0; b],
            struct_state: vec![0; b],
            json_state: vec![0; b],
            turn_state: vec![init_turn; b],
            in_assistant: vec![init_asst; b],
            prompt_latch_state: vec![0; b],
            prompt_int_state: vec![0; b],
            prompt_digit_acc: vec![0; b],
            last_prompt_int: vec![0; b],
            latch_flags: vec![0; b],
            dyn_min_words: vec![0; b],
            dyn_max_words: vec![0; b],
            dyn_min_sentences: vec![0; b],
            dyn_min_paragraphs: vec![0; b],
            dyn_min_bullets: vec![0; b],
            dyn_max_bullets: vec![0; b],
            dyn_min_highlights: vec![0; b],
            counters: vec![[0; NUM_LAYOUT_COUNTERS]; b],
            kw_counters: vec![vec![0; k_eff]; b],
        }
    }

    pub fn reset(&mut self) {
        let mode = self.bundle.manifest.config.mode;
        let k_eff = self.bundle.manifest.num_keywords.max(1);
        let start_in_prompt = self.bundle.manifest.config.step_prompt_tokens
            && self.bundle.manifest.config.enable_ifeval_prompt_latches;
        let init_turn = if start_in_prompt {
            0
        } else {
            self.bundle.mealy.turn_asst_locked_state
        };
        let init_asst = i32::from(!start_in_prompt);
        for lane in &mut self.lanes {
            *lane = AluLaneState::new(mode);
        }
        self.layout_state.fill(0);
        self.kw_state.fill(0);
        self.struct_state.fill(0);
        self.json_state.fill(0);
        self.turn_state.fill(init_turn);
        self.in_assistant.fill(init_asst);
        self.prompt_latch_state.fill(0);
        self.prompt_int_state.fill(0);
        self.prompt_digit_acc.fill(0);
        self.last_prompt_int.fill(0);
        self.latch_flags.fill(0);
        self.dyn_min_words.fill(0);
        self.dyn_max_words.fill(0);
        self.dyn_min_sentences.fill(0);
        self.dyn_min_paragraphs.fill(0);
        self.dyn_min_bullets.fill(0);
        self.dyn_max_bullets.fill(0);
        self.dyn_min_highlights.fill(0);
        self.counters.fill([0; NUM_LAYOUT_COUNTERS]);
        for kwc in &mut self.kw_counters {
            *kwc = vec![0; k_eff];
        }
    }

    fn clear_generation_lane(&mut self, b: usize) {
        let mode = self.bundle.manifest.config.mode;
        self.lanes[b] = AluLaneState::new(mode);
        self.layout_state[b] = 0;
        self.kw_state[b] = 0;
        self.struct_state[b] = 0;
        self.json_state[b] = 0;
        self.counters[b] = [0; NUM_LAYOUT_COUNTERS];
        self.kw_counters[b].fill(0);
    }

    fn enter_assistant_lane(&mut self, b: usize) {
        self.clear_generation_lane(b);
        if !self.bundle.manifest.config.enable_ifeval_prompt_latches {
            return;
        }
        let lf = self.latch_flags[b];
        let want_quote = (lf & LATCH_WRAP_DOUBLE_QUOTES) != 0;
        let want_json = (lf & LATCH_JSON_FORMAT) != 0;
        if !want_quote && !want_json {
            return;
        }
        let row_idx = if want_quote { 0 } else { 1 };
        let prow = &self.bundle.mealy.ifeval_emit_prefixes
            [row_idx * EMIT_ROW_WIDTH..(row_idx + 1) * EMIT_ROW_WIDTH];
        let plen = prow[0].clamp(0, 4) as usize;
        if plen > 0 {
            for k in 0..plen {
                self.lanes[b].emit_queue[k] = i64::from(prow[1 + k]);
            }
            self.lanes[b].emit_len = plen as i32;
            self.lanes[b].emit_pos = 1;
            self.lanes[b].draining_emit = 1;
            self.lanes[b].last_emitted_tok = i64::from(prow[1]);
        }
    }

    fn apply_prompt_rule_hits(&mut self, b: usize, hits: i32) {
        if hits == 0 {
            return;
        }
        if (hits & PromptRuleId::NoComma.bit()) != 0 {
            self.latch_flags[b] |= LATCH_BAN_COMMAS;
        }
        if (hits & PromptRuleId::LowercaseEnglish.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_BAN_ASCII_LOWER) | LATCH_BAN_ASCII_UPPER;
        }
        if (hits & PromptRuleId::UppercaseEnglish.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_BAN_ASCII_UPPER) | LATCH_BAN_ASCII_LOWER;
        }
        if (hits & PromptRuleId::WrapDoubleQuotes.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_JSON_FORMAT) | LATCH_WRAP_DOUBLE_QUOTES;
        }
        if (hits & PromptRuleId::Postscript.bit()) != 0 {
            self.latch_flags[b] |= LATCH_REQUIRE_POSTSCRIPT;
        }
        if (hits & PromptRuleId::JsonFormat.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_WRAP_DOUBLE_QUOTES) | LATCH_JSON_FORMAT;
        }
        if (hits & PromptRuleId::TitleDoubleAngle.bit()) != 0 {
            self.latch_flags[b] |= LATCH_TITLE_DOUBLE_ANGLE;
        }
        if (hits & PromptRuleId::TwoResponses.bit()) != 0 {
            self.latch_flags[b] |= LATCH_TWO_RESPONSES;
        }

        let n = self.last_prompt_int[b];
        if n <= 0 {
            return;
        }
        if (hits & PromptRuleId::MinWords.bit()) != 0 {
            self.dyn_min_words[b] = self.dyn_min_words[b].max(n);
        }
        if (hits & PromptRuleId::GtWords.bit()) != 0 {
            self.dyn_min_words[b] = self.dyn_min_words[b].max(n.saturating_add(1));
        }
        if (hits & PromptRuleId::LtWords.bit()) != 0 {
            let cap = (n - 1).max(1);
            self.dyn_max_words[b] = if self.dyn_max_words[b] > 0 {
                self.dyn_max_words[b].min(cap)
            } else {
                cap
            };
        }
        if (hits & PromptRuleId::LeWords.bit()) != 0 {
            let cap = n.max(1);
            self.dyn_max_words[b] = if self.dyn_max_words[b] > 0 {
                self.dyn_max_words[b].min(cap)
            } else {
                cap
            };
        }
        if (hits & PromptRuleId::MinSentences.bit()) != 0 {
            self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n);
        }
        if (hits & PromptRuleId::GtSentences.bit()) != 0 {
            self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n.saturating_add(1));
        }
        if (hits & PromptRuleId::MinParagraphs.bit()) != 0 {
            self.dyn_min_paragraphs[b] = self.dyn_min_paragraphs[b].max(n);
        }
        if (hits & PromptRuleId::MinBullets.bit()) != 0 {
            self.dyn_min_bullets[b] = self.dyn_min_bullets[b].max(n);
        }
        if (hits & PromptRuleId::ExactBullets.bit()) != 0 {
            self.dyn_min_bullets[b] = self.dyn_min_bullets[b].max(n);
            self.dyn_max_bullets[b] = if self.dyn_max_bullets[b] > 0 {
                self.dyn_max_bullets[b].min(n)
            } else {
                n
            };
        }
        if (hits & PromptRuleId::MinHighlights.bit()) != 0 {
            self.dyn_min_highlights[b] = self.dyn_min_highlights[b].max(n);
        }
    }

    fn step_ifeval_prefix_drain(lane: &mut AluLaneState, token_id: u32) {
        if lane.draining_emit != 0 {
            if i64::from(token_id) == lane.last_emitted_tok {
                if lane.emit_pos < lane.emit_len {
                    let tok = lane.emit_queue[lane.emit_pos as usize];
                    lane.emit_pos += 1;
                    lane.last_emitted_tok = tok;
                } else {
                    lane.draining_emit = 0;
                    lane.last_emitted_tok = -1;
                }
            } else {
                lane.draining_emit = 0;
                lane.emit_pos = 0;
                lane.emit_len = 0;
                lane.last_emitted_tok = -1;
            }
        }
    }

    /// Read the current per-lane emission & constraint output without advancing VM state.
    #[must_use]
    pub fn current_step_output(&self) -> TensorVmStepOutput {
        let mut emit_active = Vec::with_capacity(self.batch_size);
        let mut emitted_tokens = Vec::with_capacity(self.batch_size);
        let mut constraint_mask = Vec::with_capacity(self.batch_size);

        for b in 0..self.batch_size {
            let in_a = self.in_assistant[b] != 0;
            let active = in_a && self.lanes[b].draining_emit != 0;
            let etok = if active {
                self.lanes[b].last_emitted_tok.max(0)
            } else {
                0
            };
            emit_active.push(active);
            emitted_tokens.push(etok);

            let post_drain_guard = in_a
                && self.lanes[b].draining_emit == 0
                && self.bundle.manifest.config.mode == crate::VmMode::Arithmetic
                && self.lanes[b].alu_state == crate::alu::ALU_AFTER_EQ_DRAIN;
            let dyn_c = DynamicLaneConstraints {
                in_assistant: in_a,
                block_glued_digit_after_drain: post_drain_guard,
                struct_state: self.struct_state[b],
                json_state: self.json_state[b],
                latch_flags: self.latch_flags[b],
                dyn_min_words: self.dyn_min_words[b],
                dyn_max_words: self.dyn_max_words[b],
                dyn_min_sentences: self.dyn_min_sentences[b],
                dyn_min_paragraphs: self.dyn_min_paragraphs[b],
                dyn_min_bullets: self.dyn_min_bullets[b],
                dyn_max_bullets: self.dyn_max_bullets[b],
                dyn_min_highlights: self.dyn_min_highlights[b],
            };
            let mask = self.bundle.mealy.evaluate_lane_constraint_mask_with_latches(
                self.layout_state[b],
                &self.counters[b],
                &self.kw_counters[b],
                &self.bundle.manifest.config.constraints,
                &dyn_c,
            );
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

    /// Explicitly transition all lanes into the assistant turn (resetting generation counters while preserving prompt latches).
    pub fn begin_assistant_turn(&mut self) -> TensorVmStepOutput {
        let after_imstart = self.bundle.mealy.turn_asst_after_imstart_state;
        for b in 0..self.batch_size {
            self.turn_state[b] = after_imstart;
            self.in_assistant[b] = 1;
            self.enter_assistant_lane(b);
        }
        self.current_step_output()
    }

    /// Explicitly transition selected lanes (`lane_mask[b] == true`) into the assistant turn.
    pub fn begin_assistant_turn_lanes(
        &mut self,
        lane_mask: &[bool],
    ) -> Result<TensorVmStepOutput, TensorVmError> {
        if lane_mask.len() != self.batch_size {
            return Err(TensorVmError::InvalidConfig(format!(
                "begin_assistant_turn_lanes expected {} flags, got {}",
                self.batch_size,
                lane_mask.len()
            )));
        }
        let after_imstart = self.bundle.mealy.turn_asst_after_imstart_state;
        for (b, &do_enter) in lane_mask.iter().enumerate() {
            if do_enter {
                self.turn_state[b] = after_imstart;
                self.in_assistant[b] = 1;
                self.enter_assistant_lane(b);
            }
        }
        Ok(self.current_step_output())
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
        let enable_latches = self.bundle.manifest.config.enable_ifeval_prompt_latches;

        for (b, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= self.bundle.lexer.vocab_size {
                return Err(TensorVmError::InvalidVocabulary(format!(
                    "token_id {tid} out of bounds for vocab_size {}",
                    self.bundle.lexer.vocab_size
                )));
            }
            let ic_base = (tid as usize) * NUM_IFEVAL_TOK_COLS;
            let prev_tflags = self.bundle.mealy.turn_state_flags[self.turn_state[b] as usize];
            let t_cls = self.bundle.mealy.tok_ifeval_cls[ic_base + 2] as usize;
            let t_idx = (self.turn_state[b] as usize) * self.bundle.mealy.num_turn_classes + t_cls;
            let t_evt = self.bundle.mealy.turn_events[t_idx];
            let next_tst = self.bundle.mealy.turn_next_state[t_idx];
            self.turn_state[b] = next_tst;
            let now_tflags = self.bundle.mealy.turn_state_flags[next_tst as usize];
            self.in_assistant[b] = i32::from((now_tflags & TURN_FLAG_IN_ASSISTANT) != 0);

            let row = self.bundle.lexer.row(tid);
            let in_prompt_step = (prev_tflags & TURN_FLAG_IN_PROMPT) != 0
                && (now_tflags & TURN_FLAG_IN_PROMPT) != 0
                && t_evt == TURN_EVT_NONE;
            if in_prompt_step && enable_latches {
                let p_nd = row[COL_PRIMARY_NUM_DIGITS];
                if p_nd > 0 {
                    let p_ls = row[COL_LEADING_SPACE];
                    let p_iv = row[COL_PRIMARY_INT_VAL];
                    let st0 = self.prompt_int_state[b];
                    if p_ls != 0 || st0 == 0 {
                        self.prompt_int_state[b] = 1;
                        self.prompt_digit_acc[b] = p_iv;
                        self.last_prompt_int[b] = p_iv;
                    } else if st0 == 1 {
                        let p10 = self.bundle.alu.pow10_table[p_nd.clamp(0, 4) as usize];
                        let cv = self.prompt_digit_acc[b]
                            .saturating_mul(p10)
                            .saturating_add(p_iv)
                            .clamp(0, 99_999);
                        self.prompt_int_state[b] = 1;
                        self.prompt_digit_acc[b] = cv;
                        self.last_prompt_int[b] = cv;
                    } else {
                        self.prompt_int_state[b] = 2;
                        self.prompt_digit_acc[b] = 0;
                    }
                } else {
                    let pi_cls = self.bundle.mealy.tok_ifeval_cls[ic_base + 3] as usize;
                    let pi_base = ((self.prompt_int_state[b] as usize)
                        * self.bundle.mealy.num_prompt_int_classes
                        + pi_cls)
                        * 5;
                    let act = [
                        self.bundle.mealy.prompt_int_act[pi_base],
                        self.bundle.mealy.prompt_int_act[pi_base + 1],
                        self.bundle.mealy.prompt_int_act[pi_base + 2],
                        self.bundle.mealy.prompt_int_act[pi_base + 3],
                        self.bundle.mealy.prompt_int_act[pi_base + 4],
                    ];
                    self.prompt_int_state[b] = act[0];
                    if act[3] >= 0 {
                        self.last_prompt_int[b] = self.prompt_digit_acc[b]
                            .saturating_mul(act[3])
                            .saturating_add(act[4])
                            .clamp(0, 99_999);
                    }
                    self.prompt_digit_acc[b] = self.prompt_digit_acc[b]
                        .saturating_mul(act[1])
                        .saturating_add(act[2])
                        .clamp(0, 99_999);
                }

                let pl_cls = self.bundle.mealy.tok_ifeval_cls[ic_base + 4] as usize;
                let pl_idx = (self.prompt_latch_state[b] as usize)
                    * self.bundle.mealy.num_prompt_latch_classes
                    + pl_cls;
                let hits = self.bundle.mealy.prompt_latch_rule_hits[pl_idx];
                self.prompt_latch_state[b] = self.bundle.mealy.prompt_latch_next_state[pl_idx];
                self.apply_prompt_rule_hits(b, hits);
            }

            if t_evt == TURN_EVT_ENTER_ASST || t_evt == TURN_EVT_KEEP_START {
                self.enter_assistant_lane(b);
            } else if t_evt == TURN_EVT_ENTER_THINK {
                self.clear_generation_lane(b);
            } else if self.in_assistant[b] != 0 {
                let row = self.bundle.lexer.row(tid);

                // 1. Synchronous Mealy layout + structural + JSON + keyword counter updates.
                let l_cls = row[COL_LAYOUT_MEALY_CLASS] as usize;
                let l_st = self.layout_state[b] as usize;
                let l_idx = l_st * self.bundle.mealy.num_layout_classes + l_cls;
                let d_base = l_idx * BASE_LAYOUT_COUNTERS;
                for c in 0..BASE_LAYOUT_COUNTERS {
                    self.counters[b][c] += self.bundle.mealy.layout_deltas[d_base + c];
                }
                self.layout_state[b] = self.bundle.mealy.layout_next_state[l_idx];

                let st_cls = self.bundle.mealy.tok_ifeval_cls[ic_base] as usize;
                let st_st = self.struct_state[b] as usize;
                let st_idx = st_st * self.bundle.mealy.num_struct_classes + st_cls;
                let sd_base = st_idx * NUM_STRUCT_COUNTERS;
                for c in 0..NUM_STRUCT_COUNTERS {
                    self.counters[b][BASE_LAYOUT_COUNTERS + c] +=
                        self.bundle.mealy.struct_deltas[sd_base + c];
                }
                self.struct_state[b] = self.bundle.mealy.struct_next_state[st_idx];

                let j_cls = self.bundle.mealy.tok_ifeval_cls[ic_base + 1] as usize;
                let j_st = self.json_state[b] as usize;
                self.json_state[b] =
                    self.bundle.mealy.json_next_state[j_st * self.bundle.mealy.num_json_classes + j_cls];

                let k_cls = row[COL_KW_MEALY_CLASS] as usize;
                let k_st = self.kw_state[b] as usize;
                let k_idx = k_st * self.bundle.mealy.num_kw_classes + k_cls;
                let kd_base = k_idx * k_eff;
                for k in 0..k_eff {
                    self.kw_counters[b][k] += self.bundle.mealy.kw_deltas[kd_base + k];
                }
                self.kw_state[b] = self.bundle.mealy.kw_next_state[k_idx];

                // 2. Step prefix drain (in universal IFEval mode) or full ALU / Stack RAM.
                if enable_latches {
                    Self::step_ifeval_prefix_drain(&mut self.lanes[b], tid);
                } else {
                    let mut uops = [MicroOp::NOP; MICRO_SLOTS];
                    for s in 0..MICRO_SLOTS {
                        uops[s] = MicroOp {
                            kind: MicroOpKind::from_code(row[COL_UOP_KIND_BASE + s])?,
                            arg0: row[COL_UOP_ARG0_BASE + s],
                            arg1: row[COL_UOP_ARG1_BASE + s],
                        };
                    }
                    let _ = self.lanes[b].step_token_uops(
                        tid,
                        &uops,
                        &self.bundle.manifest.config,
                        &self.bundle.alu,
                        &self.bundle.lexer,
                    );
                }
            }
        }

        Ok(self.current_step_output())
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
    /// VM-emitted token IDs triggered by an `=` evaluation or latched step-0 prefix.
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
