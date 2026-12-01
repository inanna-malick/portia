//! Batched Rust Reference Tensor-Register VM & Zero-Copy Residual/Logit Writer (`tensor_vm::vm`).

mod decode_guards;
mod prompt_capture;
mod prompt_rules;
pub(crate) use prompt_capture::PromptCountCapture;

use crate::{
    alu::AluLaneState,
    automaton::{
        BASE_LAYOUT_COUNTERS, BBH_RULE_BOOLEAN_BIT, BBH_RULE_DYCK_BIT, LATCH_JSON_FORMAT,
        LATCH_WRAP_DOUBLE_QUOTES, MAX_FORBID_WORDS, MAX_THINK_BUDGET_TOKENS, NUM_AUX_COUNTERS,
        NUM_IFEVAL_TOK_COLS, NUM_LAYOUT_COUNTERS, NUM_STRUCT_COUNTERS, TOK_BIT_ENDS_ALPHA,
        TOK_BIT_STARTS_ALPHA, TURN_EVT_ENTER_ASST, TURN_EVT_ENTER_THINK, TURN_EVT_KEEP_START,
        TURN_EVT_NONE, TURN_FLAG_IN_ASSISTANT, TURN_FLAG_IN_PROMPT, TURN_FLAG_IN_THINK,
        WORD_HASH_MOD,
    },
    bundle::TensorVmBundle,
    lexer::{
        MicroOp, MicroOpKind, COL_KW_MEALY_CLASS, COL_LAYOUT_MEALY_CLASS, COL_UOP_ARG0_BASE,
        COL_UOP_ARG1_BASE, COL_UOP_KIND_BASE, EMIT_ROW_WIDTH, MICRO_SLOTS,
    },
    TensorVmError, VmMode,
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
    pub lane_mode: Vec<VmMode>,
    pub lanes: Vec<AluLaneState>,
    pub layout_state: Vec<i32>,
    pub kw_state: Vec<i32>,
    pub struct_state: Vec<i32>,
    pub aux_state: Vec<i32>,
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
    pub dyn_max_sentences: Vec<i32>,
    pub dyn_min_paragraphs: Vec<i32>,
    pub dyn_max_paragraphs: Vec<i32>,
    pub dyn_star_paragraphs: Vec<i32>,
    pub dyn_cand_sections: Vec<i32>,
    pub dyn_min_bullets: Vec<i32>,
    pub dyn_max_bullets: Vec<i32>,
    pub dyn_min_highlights: Vec<i32>,
    pub dyn_min_placeholders: Vec<i32>,
    pub dyn_min_cap_words: Vec<i32>,
    pub dyn_max_cap_words: Vec<i32>,
    pub dyn_ban_letter_mask: Vec<i32>,
    pub cur_word_hash: Vec<i32>,
    pub forbid_hashes: Vec<[i32; MAX_FORBID_WORDS]>,
    pub forbid_cnt: Vec<usize>,
    pub c_letter: Vec<i32>,
    pub dyn_let_idx: Vec<i32>,
    pub dyn_let_min: Vec<i32>,
    pub dyn_let_max: Vec<i32>,
    pub kw_word_cnt: Vec<i32>,
    pub dyn_kw_hash: Vec<i32>,
    pub dyn_kw_min: Vec<i32>,
    pub dyn_kw_max: Vec<i32>,
    pub think_steps: Vec<i32>,
    pub eos_nudged: Vec<i32>,
    pub dyn_kw_toks: Vec<[i32; 8]>,
    pub(super) p_layout_state: Vec<i32>,
    pub(super) p_word_idx: Vec<i32>,
    pub(super) p_num_word_idx: Vec<i32>,
    pub(super) p_cmp_kind: Vec<i32>,
    pub(super) in_cap_freq_clause: Vec<i32>,
    pub(super) in_highlight_clause: Vec<i32>,
    pub(super) p_forbid_mode: Vec<i32>,
    pub(super) p_cur_word_hash: Vec<i32>,
    pub(super) p_ban_letter_mode: Vec<i32>,
    pub(super) p_letter_hash: Vec<i32>,
    pub(super) p_letter_mask_acc: Vec<i32>,
    pub(super) p_let_neg: Vec<i32>,
    pub(super) p_let_active_ch: Vec<i32>,
    pub(super) p_subj_mode: Vec<i32>,
    pub(super) p_subj_w1: Vec<i32>,
    pub(super) p_subj_w2: Vec<i32>,
    pub(super) p_subj_tlen: Vec<i32>,
    pub(super) p_range_lo: Vec<i32>,
    pub(super) p_range_armed: Vec<i32>,
    pub(super) p_clause_flags: Vec<i32>,
    pub(super) p_star_div_cnt: Vec<i32>,
    pub(super) p_last_w_bound: Vec<i32>,
    pub(super) p_prev_w_bounds: Vec<i32>,
    pub counters: Vec<[i32; NUM_LAYOUT_COUNTERS]>,
    pub kw_counters: Vec<Vec<i32>>,
}

impl ReferenceTensorVm {
    #[must_use]
    pub fn new(bundle: TensorVmBundle, batch_size: usize) -> Self {
        let b = batch_size.max(1);
        let k_eff = bundle.manifest.num_keywords.max(1);
        let cfg_mode = bundle.manifest.config.mode;
        let init_lane_mode = if cfg_mode == VmMode::Auto {
            VmMode::Arithmetic
        } else {
            cfg_mode
        };
        let start_in_prompt = bundle.manifest.config.step_prompt_tokens
            && (bundle.manifest.config.enable_ifeval_prompt_latches
                || cfg_mode == VmMode::Auto
                || cfg_mode == VmMode::Dyck);
        let init_turn = if start_in_prompt {
            0
        } else {
            bundle.mealy.turn_asst_locked_state
        };
        let init_asst = i32::from(!start_in_prompt);
        Self {
            bundle,
            batch_size: b,
            lane_mode: vec![init_lane_mode; b],
            lanes: vec![AluLaneState::new(init_lane_mode); b],
            layout_state: vec![0; b],
            kw_state: vec![0; b],
            struct_state: vec![0; b],
            aux_state: vec![0; b],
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
            dyn_max_sentences: vec![0; b],
            dyn_min_paragraphs: vec![0; b],
            dyn_max_paragraphs: vec![0; b],
            dyn_star_paragraphs: vec![0; b],
            dyn_cand_sections: vec![0; b],
            dyn_min_bullets: vec![0; b],
            dyn_max_bullets: vec![0; b],
            dyn_min_highlights: vec![0; b],
            dyn_min_placeholders: vec![0; b],
            dyn_min_cap_words: vec![0; b],
            dyn_max_cap_words: vec![0; b],
            dyn_ban_letter_mask: vec![0; b],
            cur_word_hash: vec![0; b],
            forbid_hashes: vec![[0; MAX_FORBID_WORDS]; b],
            forbid_cnt: vec![0; b],
            c_letter: vec![0; b],
            dyn_let_idx: vec![0; b],
            dyn_let_min: vec![0; b],
            dyn_let_max: vec![0; b],
            kw_word_cnt: vec![0; b],
            dyn_kw_hash: vec![0; b],
            dyn_kw_min: vec![0; b],
            dyn_kw_max: vec![0; b],
            think_steps: vec![0; b],
            eos_nudged: vec![0; b],
            dyn_kw_toks: vec![[0; 8]; b],
            p_layout_state: vec![0; b],
            p_word_idx: vec![0; b],
            p_num_word_idx: vec![-100; b],
            p_cmp_kind: vec![0; b],
            in_cap_freq_clause: vec![0; b],
            in_highlight_clause: vec![0; b],
            p_forbid_mode: vec![0; b],
            p_cur_word_hash: vec![0; b],
            p_ban_letter_mode: vec![0; b],
            p_letter_hash: vec![0; b],
            p_letter_mask_acc: vec![0; b],
            p_let_neg: vec![0; b],
            p_let_active_ch: vec![0; b],
            p_subj_mode: vec![0; b],
            p_subj_w1: vec![0; b],
            p_subj_w2: vec![0; b],
            p_subj_tlen: vec![0; b],
            p_range_lo: vec![0; b],
            p_range_armed: vec![0; b],
            p_clause_flags: vec![0; b],
            p_star_div_cnt: vec![0; b],
            p_last_w_bound: vec![0; b],
            p_prev_w_bounds: vec![0; b],
            counters: vec![[0; NUM_LAYOUT_COUNTERS]; b],
            kw_counters: vec![vec![0; k_eff]; b],
        }
    }

    pub fn reset(&mut self) {
        let cfg_mode = self.bundle.manifest.config.mode;
        let init_lane_mode = if cfg_mode == VmMode::Auto {
            VmMode::Arithmetic
        } else {
            cfg_mode
        };
        let k_eff = self.bundle.manifest.num_keywords.max(1);
        let start_in_prompt = self.bundle.manifest.config.step_prompt_tokens
            && (self.bundle.manifest.config.enable_ifeval_prompt_latches
                || cfg_mode == VmMode::Auto
                || cfg_mode == VmMode::Dyck);
        let init_turn = if start_in_prompt {
            0
        } else {
            self.bundle.mealy.turn_asst_locked_state
        };
        let init_asst = i32::from(!start_in_prompt);
        self.lane_mode.fill(init_lane_mode);
        for lane in &mut self.lanes {
            *lane = AluLaneState::new(init_lane_mode);
        }
        self.layout_state.fill(0);
        self.kw_state.fill(0);
        self.struct_state.fill(0);
        self.aux_state.fill(0);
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
        self.dyn_max_sentences.fill(0);
        self.dyn_min_paragraphs.fill(0);
        self.dyn_max_paragraphs.fill(0);
        self.dyn_star_paragraphs.fill(0);
        self.dyn_cand_sections.fill(0);
        self.dyn_min_bullets.fill(0);
        self.dyn_max_bullets.fill(0);
        self.dyn_min_highlights.fill(0);
        self.dyn_min_placeholders.fill(0);
        self.dyn_min_cap_words.fill(0);
        self.dyn_max_cap_words.fill(0);
        self.dyn_ban_letter_mask.fill(0);
        self.cur_word_hash.fill(0);
        self.forbid_hashes.fill([0; MAX_FORBID_WORDS]);
        self.forbid_cnt.fill(0);
        self.c_letter.fill(0);
        self.dyn_let_idx.fill(0);
        self.dyn_let_min.fill(0);
        self.dyn_let_max.fill(0);
        self.kw_word_cnt.fill(0);
        self.dyn_kw_hash.fill(0);
        self.dyn_kw_min.fill(0);
        self.dyn_kw_max.fill(0);
        self.think_steps.fill(0);
        self.eos_nudged.fill(0);
        self.dyn_kw_toks.fill([0; 8]);
        self.p_layout_state.fill(0);
        self.p_word_idx.fill(0);
        self.p_num_word_idx.fill(-100);
        self.p_cmp_kind.fill(0);
        self.in_cap_freq_clause.fill(0);
        self.in_highlight_clause.fill(0);
        self.p_forbid_mode.fill(0);
        self.p_cur_word_hash.fill(0);
        self.p_ban_letter_mode.fill(0);
        self.p_letter_hash.fill(0);
        self.p_letter_mask_acc.fill(0);
        self.p_let_neg.fill(0);
        self.p_let_active_ch.fill(0);
        self.p_subj_mode.fill(0);
        self.p_subj_w1.fill(0);
        self.p_subj_w2.fill(0);
        self.p_subj_tlen.fill(0);
        self.p_range_lo.fill(0);
        self.p_range_armed.fill(0);
        self.p_clause_flags.fill(0);
        self.p_star_div_cnt.fill(0);
        self.p_last_w_bound.fill(0);
        self.p_prev_w_bounds.fill(0);
        self.counters.fill([0; NUM_LAYOUT_COUNTERS]);
        for kwc in &mut self.kw_counters {
            *kwc = vec![0; k_eff];
        }
    }

    pub(super) fn clear_generation_lane(&mut self, b: usize) {
        let eff_mode = self.lane_mode[b];
        if eff_mode == VmMode::Dyck && self.lanes[b].pct_state >= 2 {
            self.lanes[b].pct_state = 2;
            self.lanes[b].bool_kw_state = 0;
            self.lanes[b].draining_emit = 0;
            self.lanes[b].emit_len = 0;
            self.lanes[b].emit_pos = 0;
            self.lanes[b].last_emitted_tok = -1;
        } else {
            self.lanes[b] = AluLaneState::new(eff_mode);
        }
        self.layout_state[b] = 0;
        self.kw_state[b] = 0;
        self.struct_state[b] = 0;
        self.aux_state[b] = 0;
        self.json_state[b] = 0;
        self.cur_word_hash[b] = 0;
        self.c_letter[b] = 0;
        self.kw_word_cnt[b] = 0;
        self.think_steps[b] = 0;
        self.eos_nudged[b] = 0;
        self.counters[b] = [0; NUM_LAYOUT_COUNTERS];
        self.kw_counters[b].fill(0);
    }

    pub(super) fn has_any_prompt_latch(&self, b: usize) -> bool {
        self.latch_flags[b] != 0
            || self.dyn_min_words[b] > 0
            || self.dyn_max_words[b] > 0
            || self.dyn_min_sentences[b] > 0
            || self.dyn_max_sentences[b] > 0
            || self.dyn_min_paragraphs[b] > 0
            || self.dyn_max_paragraphs[b] > 0
            || self.dyn_star_paragraphs[b] > 0
            || self.dyn_min_bullets[b] > 0
            || self.dyn_max_bullets[b] > 0
            || self.dyn_min_highlights[b] > 0
            || self.dyn_min_placeholders[b] > 0
            || self.dyn_min_cap_words[b] > 0
            || self.dyn_max_cap_words[b] > 0
            || self.dyn_ban_letter_mask[b] != 0
            || self.forbid_cnt[b] > 0
            || self.dyn_let_min[b] > 0
            || self.dyn_let_max[b] > 0
            || self.dyn_kw_hash[b] > 0
    }

    pub(super) fn load_custom_prefix_slice(&mut self, b: usize, prow: &[i32]) {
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

    pub(super) fn load_emit_prefix_row(&mut self, b: usize, row_idx: usize) {
        let total_rows = self.bundle.mealy.ifeval_emit_prefixes.len() / EMIT_ROW_WIDTH;
        if row_idx >= total_rows {
            return;
        }
        let prow = self.bundle.mealy.ifeval_emit_prefixes
            [row_idx * EMIT_ROW_WIDTH..(row_idx + 1) * EMIT_ROW_WIDTH]
            .to_vec();
        self.load_custom_prefix_slice(b, &prow);
    }

    pub(super) fn enter_assistant_lane(&mut self, b: usize) {
        self.flush_pending_prompt_captures(b);
        self.clear_generation_lane(b);
        if !self.bundle.manifest.config.enable_ifeval_prompt_latches {
            return;
        }
        let lf = self.latch_flags[b];
        let want_quote = (lf & LATCH_WRAP_DOUBLE_QUOTES) != 0;
        let want_json = (lf & LATCH_JSON_FORMAT) != 0;
        if want_quote || want_json {
            self.load_emit_prefix_row(b, if want_quote { 0 } else { 1 });
        }
    }

    pub(super) fn step_ifeval_prefix_drain(lane: &mut AluLaneState, token_id: u32) {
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

    pub fn begin_assistant_turn(&mut self) -> TensorVmStepOutput {
        let after_imstart = self.bundle.mealy.turn_asst_after_imstart_state;
        for b in 0..self.batch_size {
            self.turn_state[b] = after_imstart;
            self.in_assistant[b] = 1;
            self.enter_assistant_lane(b);
        }
        self.current_step_output()
    }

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

    pub fn step_batch(&mut self, token_ids: &[u32]) -> Result<TensorVmStepOutput, TensorVmError> {
        if token_ids.len() != self.batch_size {
            return Err(TensorVmError::InvalidConfig(format!(
                "step_batch expected {} token_ids, got {}",
                self.batch_size,
                token_ids.len()
            )));
        }

        let v = self.bundle.lexer.vocab_size;
        let k_eff = self.bundle.manifest.num_keywords.max(1);
        let enable_latches = self.bundle.manifest.config.enable_ifeval_prompt_latches;
        let is_auto_mode = self.bundle.manifest.config.mode == VmMode::Auto;

        for (b, &tid) in token_ids.iter().enumerate() {
            if (tid as usize) >= v {
                return Err(TensorVmError::InvalidVocabulary(format!(
                    "token_id {tid} out of bounds for vocab_size {v}"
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

            let in_prompt_step = (prev_tflags & TURN_FLAG_IN_PROMPT) != 0
                && (now_tflags & TURN_FLAG_IN_PROMPT) != 0
                && t_evt == TURN_EVT_NONE;
            if in_prompt_step && enable_latches {
                self.step_ifeval_prompt_token(b, tid);
            } else if in_prompt_step && !enable_latches {
                if is_auto_mode {
                    let pl_cls =
                        ((self.bundle.mealy.tok_ifeval_cls[ic_base + 3] >> 15) & 0x7FFF) as usize;
                    let pl_idx = (self.prompt_latch_state[b] as usize)
                        * self.bundle.mealy.num_prompt_latch_classes
                        + pl_cls;
                    let hits = self.bundle.mealy.prompt_rule_hits_u64(pl_idx);
                    self.prompt_latch_state[b] = self.bundle.mealy.prompt_latch_next_state[pl_idx];
                    if (hits & BBH_RULE_DYCK_BIT) != 0 && self.lane_mode[b] != VmMode::Dyck {
                        self.lane_mode[b] = VmMode::Dyck;
                        self.lanes[b] = AluLaneState::new(VmMode::Dyck);
                    } else if (hits & BBH_RULE_BOOLEAN_BIT) != 0
                        && self.lane_mode[b] == VmMode::Arithmetic
                    {
                        self.lane_mode[b] = VmMode::Boolean;
                        self.lanes[b] = AluLaneState::new(VmMode::Boolean);
                    }
                }
                if self.lane_mode[b] == VmMode::Dyck {
                    let row = self.bundle.lexer.row(tid);
                    let mut uops = [MicroOp::NOP; MICRO_SLOTS];
                    for s in 0..MICRO_SLOTS {
                        uops[s] = MicroOp {
                            kind: MicroOpKind::from_code(row[COL_UOP_KIND_BASE + s])?,
                            arg0: row[COL_UOP_ARG0_BASE + s],
                            arg1: row[COL_UOP_ARG1_BASE + s],
                        };
                    }
                    let _ = self.lanes[b].step_token_uops_with_mode(
                        VmMode::Dyck,
                        tid,
                        &uops,
                        &self.bundle.manifest.config,
                        &self.bundle.alu,
                        &self.bundle.lexer,
                    );
                }
            }

            if t_evt == TURN_EVT_ENTER_ASST || t_evt == TURN_EVT_KEEP_START {
                self.enter_assistant_lane(b);
            } else if t_evt == TURN_EVT_ENTER_THINK {
                self.flush_pending_prompt_captures(b);
                self.clear_generation_lane(b);
            } else if (now_tflags & TURN_FLAG_IN_THINK) != 0 {
                if enable_latches {
                    Self::step_ifeval_prefix_drain(&mut self.lanes[b], tid);
                    self.think_steps[b] += 1;
                    if self.lanes[b].draining_emit == 0
                        && self.think_steps[b] == MAX_THINK_BUDGET_TOKENS
                        && self.has_any_prompt_latch(b)
                    {
                        self.load_emit_prefix_row(b, 12);
                    }
                }
            } else if self.in_assistant[b] != 0 {
                let row = self.bundle.lexer.row(tid);

                let l_cls = row[COL_LAYOUT_MEALY_CLASS] as usize;
                let l_idx = (self.layout_state[b] as usize) * self.bundle.mealy.num_layout_classes
                    + l_cls;
                let d_base = l_idx * BASE_LAYOUT_COUNTERS;
                for c in 0..BASE_LAYOUT_COUNTERS {
                    self.counters[b][c] += self.bundle.mealy.layout_deltas[d_base + c];
                }
                self.layout_state[b] = self.bundle.mealy.layout_next_state[l_idx];

                let st_cls = (self.bundle.mealy.tok_ifeval_cls[ic_base] & 0x7FFF) as usize;
                let st_idx = (self.struct_state[b] as usize) * self.bundle.mealy.num_struct_classes
                    + st_cls;
                let sd_base = st_idx * NUM_STRUCT_COUNTERS;
                for c in 0..NUM_STRUCT_COUNTERS {
                    self.counters[b][BASE_LAYOUT_COUNTERS + c] +=
                        self.bundle.mealy.struct_deltas[sd_base + c];
                }
                self.struct_state[b] = self.bundle.mealy.struct_next_state[st_idx];

                let a_cls = ((self.bundle.mealy.tok_ifeval_cls[ic_base] >> 15) & 0x7FFF) as usize;
                let a_idx =
                    (self.aux_state[b] as usize) * self.bundle.mealy.num_aux_classes + a_cls;
                let ad_base = a_idx * NUM_AUX_COUNTERS;
                for c in 0..NUM_AUX_COUNTERS {
                    self.counters[b][BASE_LAYOUT_COUNTERS + NUM_STRUCT_COUNTERS + c] +=
                        self.bundle.mealy.aux_deltas[ad_base + c];
                }
                self.aux_state[b] = self.bundle.mealy.aux_next_state[a_idx];

                let j_cls = (self.bundle.mealy.tok_ifeval_cls[ic_base + 1] & 0x7FFF) as usize;
                self.json_state[b] = self.bundle.mealy.json_next_state
                    [(self.json_state[b] as usize) * self.bundle.mealy.num_json_classes + j_cls];

                let k_cls = row[COL_KW_MEALY_CLASS] as usize;
                let k_idx =
                    (self.kw_state[b] as usize) * self.bundle.mealy.num_kw_classes + k_cls;
                let kd_base = k_idx * k_eff;
                for k in 0..k_eff {
                    self.kw_counters[b][k] += self.bundle.mealy.kw_deltas[kd_base + k];
                }
                self.kw_state[b] = self.bundle.mealy.kw_next_state[k_idx];

                let let_idx = self.dyn_let_idx[b].clamp(0, 25) as usize;
                self.c_letter[b] +=
                    i32::from(self.bundle.mealy.token_letter_counts[let_idx * v + (tid as usize)]);

                let tbits = self.bundle.mealy.tok_constraint_bits[tid as usize];
                let starts_a = (tbits & TOK_BIT_STARTS_ALPHA) != 0;
                let ends_a = (tbits & TOK_BIT_ENDS_ALPHA) != 0;
                let thash = (self.bundle.mealy.tok_ifeval_cls[ic_base + 1] >> 15) & 0x7FFF;
                let packed_la = self.bundle.mealy.tok_ifeval_cls[ic_base + 5];
                let lmul = i64::from(packed_la & 0x7FFF);
                let ladd = i64::from((packed_la >> 15) & 0x7FFF);
                let prev_wh = self.cur_word_hash[b];
                let h1 = ((i64::from(prev_wh) * lmul + ladd) % WORD_HASH_MOD) as i32;
                let kw_h = self.dyn_kw_hash[b];
                if kw_h > 0 {
                    let mut kw_d = 0i32;
                    if !starts_a && prev_wh == kw_h {
                        kw_d += 1;
                    }
                    if ladd != 0 && (thash > 0 || !ends_a) && h1 == kw_h {
                        kw_d += 1;
                    }
                    if thash > 0 && !ends_a && thash == kw_h {
                        kw_d += 1;
                    }
                    self.kw_word_cnt[b] += kw_d;
                }
                if !ends_a {
                    self.cur_word_hash[b] = 0;
                } else if thash != 0 {
                    self.cur_word_hash[b] = thash;
                } else {
                    self.cur_word_hash[b] = h1;
                }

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
                    let _ = self.lanes[b].step_token_uops_with_mode(
                        self.lane_mode[b],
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
