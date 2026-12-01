use super::ReferenceTensorVm;

use crate::{
    automaton::{
        BASE_LAYOUT_COUNTERS, LATCH_STAR_PARAGRAPHS, LATCH_TWO_RESPONSES, MAX_FORBID_WORDS,
        NUM_IFEVAL_TOK_COLS, NUM_STRUCT_COUNTERS, TOK_BIT_ENDS_ALPHA, TOK_BIT_HAS_COMMA,
        TOK_BIT_LEADING_SPACE_PIECE, TOK_BIT_PROMPT_CLAUSE_END, TOK_BIT_STARTS_ALPHA,
        WORD_HASH_MOD,
    },
    lexer::{
        COL_LAYOUT_MEALY_CLASS, COL_LEADING_SPACE, COL_PRIMARY_INT_VAL, COL_PRIMARY_NUM_DIGITS,
        EMIT_ROW_WIDTH,
    },
};

const fn const_word_hash(bytes: &[u8]) -> i32 {
    let mut h = 0i64;
    let mut i = 0usize;
    while i < bytes.len() {
        let low = bytes[i].to_ascii_lowercase();
        let c = (low - b'a' + 1) as i64;
        h = (h * 29 + c) % WORD_HASH_MOD;
        i += 1;
    }
    h as i32
}

const HASH_AND: i32 = const_word_hash(b"and");
const HASH_OR: i32 = const_word_hash(b"or");
const HASH_ETC: i32 = const_word_hash(b"etc");

pub(super) const CFLAG_WORD_CNT: i32 = 1 << 0;
pub(super) const CFLAG_SENT_CNT: i32 = 1 << 1;
pub(super) const CFLAG_PER_ITEM: i32 = 1 << 2;
pub(super) const CFLAG_SEPARATE_VERB: i32 = 1 << 3;

#[inline]
pub(super) fn min_pos(cur: i32, cap: i32) -> i32 {
    if cur > 0 {
        cur.min(cap)
    } else {
        cap
    }
}

/// Finite projection of the prompt register file for monotone word and sentence
/// minima. The compiler supplies a cap strictly above every attainable answer
/// count within the physical sequence horizon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PromptCountCapture {
    layout: i32,
    integer: i32,
    accumulator: i32,
    last: i32,
    distance: i32,
    comparison: i32,
}

impl ReferenceTensorVm {
    /// Run the very same prompt transition used during reference execution. Only
    /// call this projection after proving all reachable rule IDs belong to the
    /// monotone count fragment. Other captures are outside that projection.
    pub(crate) fn project_count_token(
        &mut self,
        source: PromptCountCapture,
        minima: [i32; 2],
        latch: usize,
        token: u32,
        cap: i32,
    ) -> (PromptCountCapture, [i32; 2]) {
        self.struct_state[0] = 0;
        self.p_star_div_cnt[0] = 0;
        self.p_layout_state[0] = source.layout;
        self.prompt_int_state[0] = source.integer;
        self.prompt_digit_acc[0] = source.accumulator;
        self.last_prompt_int[0] = source.last;
        self.p_word_idx[0] = source.distance;
        self.p_num_word_idx[0] = 0;
        self.p_cmp_kind[0] = source.comparison;
        self.prompt_latch_state[0] = latch as i32;
        self.dyn_min_words[0] = minima[0];
        self.dyn_min_sentences[0] = minima[1];
        self.step_ifeval_prompt_token(0, token);
        // A unit binds only within three words of its number. All older
        // distances are equivalent until the next numerical capture.
        let distance = (self.p_word_idx[0] - self.p_num_word_idx[0]).min(4);
        let last = if distance == 4 { 0 } else { self.last_prompt_int[0].min(cap) };
        (
            PromptCountCapture {
                layout: self.p_layout_state[0],
                integer: self.prompt_int_state[0],
                accumulator: self.prompt_digit_acc[0].min(cap),
                last,
                distance: if last == 0 { 4 } else { distance },
                comparison: self.p_cmp_kind[0],
            },
            [self.dyn_min_words[0].min(cap), self.dyn_min_sentences[0].min(cap)],
        )
    }

    pub(super) fn flush_pending_prompt_captures(&mut self, b: usize) {
        if self.p_forbid_mode[b] == 3 && self.p_cur_word_hash[b] > 0 {
            let h = self.p_cur_word_hash[b];
            if h != HASH_AND && h != HASH_OR && h != HASH_ETC {
                self.push_forbid_hash(b, h);
            }
        }
        self.p_forbid_mode[b] = 0;
        self.p_cur_word_hash[b] = 0;

        if self.p_ban_letter_mode[b] == 3 {
            let h = self.p_letter_hash[b];
            if (1..=26).contains(&h) && self.p_letter_mask_acc[b] == (1i32 << (h - 1)) {
                self.p_let_active_ch[b] = h;
            }
        }
        if self.p_let_neg[b] != 0 && (1..=26).contains(&self.p_let_active_ch[b]) {
            let ch = self.p_let_active_ch[b];
            self.dyn_ban_letter_mask[b] |= 1i32 << (ch - 1);
        }
        self.p_ban_letter_mode[b] = 0;
        self.p_letter_hash[b] = 0;
        self.p_letter_mask_acc[b] = 0;
        self.p_let_neg[b] = 0;
        self.p_let_active_ch[b] = 0;

        if (self.latch_flags[b] & LATCH_STAR_PARAGRAPHS) != 0
            && (self.latch_flags[b] & LATCH_TWO_RESPONSES) == 0
            && self.dyn_star_paragraphs[b] == 0
        {
            if self.p_star_div_cnt[b] >= 2 {
                self.dyn_star_paragraphs[b] = self.p_star_div_cnt[b] + 1;
            } else if self.p_star_div_cnt[b] == 1
                && (self.p_clause_flags[b] & CFLAG_SEPARATE_VERB) != 0
            {
                self.dyn_star_paragraphs[b] = 2;
            }
        }

        self.p_subj_mode[b] = 0;
        self.p_subj_w1[b] = 0;
        self.p_subj_w2[b] = 0;
        self.p_subj_tlen[b] = 0;
        self.p_range_lo[b] = 0;
        self.p_range_armed[b] = 0;
        self.p_clause_flags[b] = 0;
        self.p_star_div_cnt[b] = 0;
        self.p_last_w_bound[b] = 0;
        self.p_prev_w_bounds[b] = 0;
    }

    pub(super) fn push_forbid_hash(&mut self, b: usize, h: i32) {
        if h <= 0 {
            return;
        }
        let cnt = self.forbid_cnt[b];
        if !self.forbid_hashes[b][..cnt].contains(&h) && cnt < MAX_FORBID_WORDS {
            self.forbid_hashes[b][cnt] = h;
            self.forbid_cnt[b] = cnt + 1;
        }
    }

    fn commit_forbid_word(&mut self, b: usize, fm: i32, w: i32, has_comma: bool) -> i32 {
        let is_conj = w == HASH_AND || w == HASH_OR;
        if fm == 3 {
            if !is_conj && w != HASH_ETC {
                self.push_forbid_hash(b, w);
            }
            if w == HASH_ETC {
                4
            } else if has_comma || is_conj {
                2
            } else {
                4
            }
        } else if is_conj {
            2
        } else {
            0
        }
    }

    pub(super) fn latch_kw_freq_slot(
        &mut self,
        b: usize,
        w_hash: i32,
        min_v: i32,
        max_v: i32,
        commit_toks: bool,
    ) {
        if w_hash <= 0 {
            return;
        }
        if self.dyn_kw_hash[b] == 0 || self.dyn_kw_hash[b] == w_hash {
            self.dyn_kw_hash[b] = w_hash;
            if min_v > 0 {
                self.dyn_kw_min[b] = self.dyn_kw_min[b].max(min_v);
            }
            if max_v > 0 {
                self.dyn_kw_max[b] = min_pos(self.dyn_kw_max[b], max_v);
            }
            if commit_toks && min_v > 0 {
                let tl = self.p_subj_tlen[b];
                if (1..=3).contains(&tl) {
                    let t0 = self.dyn_kw_toks[b][5];
                    let t1 = self.dyn_kw_toks[b][6];
                    let t2 = self.dyn_kw_toks[b][7];
                    let has_lead_sp = (t0 >= 0)
                        && ((t0 as usize) < self.bundle.lexer.vocab_size)
                        && (self.bundle.mealy.tok_constraint_bits[t0 as usize]
                            & TOK_BIT_LEADING_SPACE_PIECE)
                            != 0;
                    let sp_row_off = 13 * EMIT_ROW_WIDTH;
                    let has_sp_tok = self.bundle.mealy.ifeval_emit_prefixes.len()
                        >= sp_row_off + EMIT_ROW_WIDTH
                        && self.bundle.mealy.ifeval_emit_prefixes[sp_row_off] == 1;
                    if has_lead_sp {
                        self.dyn_kw_toks[b][0] = tl;
                        self.dyn_kw_toks[b][1] = t0;
                        self.dyn_kw_toks[b][2] = if tl >= 2 { t1 } else { 0 };
                        self.dyn_kw_toks[b][3] = if tl >= 3 { t2 } else { 0 };
                        self.dyn_kw_toks[b][4] = 0;
                    } else if has_sp_tok {
                        let sp_tid = self.bundle.mealy.ifeval_emit_prefixes[sp_row_off + 1];
                        self.dyn_kw_toks[b][0] = tl + 1;
                        self.dyn_kw_toks[b][1] = sp_tid;
                        self.dyn_kw_toks[b][2] = t0;
                        self.dyn_kw_toks[b][3] = if tl >= 2 { t1 } else { 0 };
                        self.dyn_kw_toks[b][4] = if tl >= 3 { t2 } else { 0 };
                    }
                }
            }
        }
    }

    pub(super) fn step_ifeval_prompt_token(&mut self, b: usize, tid: u32) {
        let ic_base = (tid as usize) * NUM_IFEVAL_TOK_COLS;

        let st_cls = (self.bundle.mealy.tok_ifeval_cls[ic_base] & 0x7FFF) as usize;
        let st_tr = (self.struct_state[b] as usize) * self.bundle.mealy.num_struct_classes + st_cls;
        self.p_star_div_cnt[b] +=
            self.bundle.mealy.struct_deltas[st_tr * NUM_STRUCT_COUNTERS + 3];
        self.struct_state[b] = self.bundle.mealy.struct_next_state[st_tr];

        self.step_prompt_word_captures(b, tid);
        let (p_nd, p_ls, p_iv, pl_lcls) = {
            let row = self.bundle.lexer.row(tid);
            (
                row[COL_PRIMARY_NUM_DIGITS],
                row[COL_LEADING_SPACE],
                row[COL_PRIMARY_INT_VAL],
                row[COL_LAYOUT_MEALY_CLASS] as usize,
            )
        };
        let pl_lidx =
            (self.p_layout_state[b] as usize) * self.bundle.mealy.num_layout_classes + pl_lcls;
        let d_pwords = self.bundle.mealy.layout_deltas[pl_lidx * BASE_LAYOUT_COUNTERS];
        self.p_layout_state[b] = self.bundle.mealy.layout_next_state[pl_lidx];
        self.p_word_idx[b] += d_pwords;

        let pl_cls = ((self.bundle.mealy.tok_ifeval_cls[ic_base + 3] >> 15) & 0x7FFF) as usize;
        let pl_idx =
            (self.prompt_latch_state[b] as usize) * self.bundle.mealy.num_prompt_latch_classes
                + pl_cls;
        let hits = self.bundle.mealy.prompt_rule_hits_u64(pl_idx);
        self.prompt_latch_state[b] = self.bundle.mealy.prompt_latch_next_state[pl_idx];

        let prev_num_widx = self.p_num_word_idx[b];
        if (hits & crate::automaton::PromptRuleId::RangeConn.bit()) != 0
            && self.last_prompt_int[b] > 0
            && (self.p_word_idx[b] - d_pwords) - prev_num_widx <= 1
        {
            self.p_range_lo[b] = self.last_prompt_int[b];
            self.p_range_armed[b] = 1;
        }
        if p_nd > 0 {
            let st0 = self.prompt_int_state[b];
            if p_ls != 0 || st0 == 0 {
                if self.p_range_armed[b] != 0 && self.p_word_idx[b] - prev_num_widx <= 2 {
                    self.p_cmp_kind[b] = 6;
                } else {
                    self.p_range_lo[b] = 0;
                    if self.p_cmp_kind[b] == 6 {
                        self.p_cmp_kind[b] = 0;
                    }
                }
                self.p_range_armed[b] = 0;
                self.prompt_int_state[b] = 1;
                self.prompt_digit_acc[b] = p_iv;
                self.last_prompt_int[b] = p_iv;
                self.p_num_word_idx[b] = self.p_word_idx[b];
            } else if st0 == 1 {
                let p10 = self.bundle.alu.pow10_table[p_nd.clamp(0, 4) as usize];
                let cv = self.prompt_digit_acc[b]
                    .saturating_mul(p10)
                    .saturating_add(p_iv)
                    .clamp(0, 99_999);
                self.prompt_int_state[b] = 1;
                self.prompt_digit_acc[b] = cv;
                self.last_prompt_int[b] = cv;
                self.p_num_word_idx[b] = self.p_word_idx[b];
            } else {
                self.prompt_int_state[b] = 2;
                self.prompt_digit_acc[b] = 0;
            }
        } else {
            let st0 = self.prompt_int_state[b];
            let pi_cls = (self.bundle.mealy.tok_ifeval_cls[ic_base + 3] & 0x7FFF) as usize;
            let pi_base =
                ((st0 as usize) * self.bundle.mealy.num_prompt_int_classes + pi_cls) * 5;
            let act = [
                self.bundle.mealy.prompt_int_act[pi_base],
                self.bundle.mealy.prompt_int_act[pi_base + 1],
                self.bundle.mealy.prompt_int_act[pi_base + 2],
                self.bundle.mealy.prompt_int_act[pi_base + 3],
                self.bundle.mealy.prompt_int_act[pi_base + 4],
            ];
            self.prompt_int_state[b] = act[0];
            if act[3] >= 0 {
                let new_widx = self.p_word_idx[b] - d_pwords;
                if st0 != 1 {
                    if self.p_range_armed[b] != 0 && new_widx - prev_num_widx <= 2 {
                        self.p_cmp_kind[b] = 6;
                    } else {
                        self.p_range_lo[b] = 0;
                        if self.p_cmp_kind[b] == 6 {
                            self.p_cmp_kind[b] = 0;
                        }
                    }
                    self.p_range_armed[b] = 0;
                }
                self.last_prompt_int[b] = self.prompt_digit_acc[b]
                    .saturating_mul(act[3])
                    .saturating_add(act[4])
                    .clamp(0, 99_999);
                self.p_num_word_idx[b] = new_widx;
            }
            self.prompt_digit_acc[b] = self.prompt_digit_acc[b]
                .saturating_mul(act[1])
                .saturating_add(act[2])
                .clamp(0, 99_999);
        }

        self.apply_prompt_rule_hits(b, tid, hits);

        if (self.bundle.mealy.tok_constraint_bits[tid as usize] & TOK_BIT_PROMPT_CLAUSE_END) != 0 {
            if self.in_cap_freq_clause[b] != 0
                && self.p_cmp_kind[b] != 0
                && self.last_prompt_int[b] > 0
                && self.p_word_idx[b] - self.p_num_word_idx[b] <= 2
            {
                let cn = self.last_prompt_int[b];
                match self.p_cmp_kind[b] {
                    1 | 5 => self.dyn_min_cap_words[b] = self.dyn_min_cap_words[b].max(cn),
                    2 => {
                        self.dyn_min_cap_words[b] =
                            self.dyn_min_cap_words[b].max(cn.saturating_add(1))
                    }
                    3 => {
                        if cn <= 1 {
                            self.latch_flags[b] |= crate::automaton::LATCH_BAN_ASCII_UPPER;
                        } else {
                            self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], cn - 1);
                        }
                    }
                    4 => self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], cn.max(1)),
                    6 => {
                        if self.p_range_lo[b] > 0 && cn >= self.p_range_lo[b] {
                            self.dyn_min_cap_words[b] =
                                self.dyn_min_cap_words[b].max(self.p_range_lo[b]);
                            self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], cn);
                        }
                    }
                    _ => {}
                }
                if self.p_cmp_kind[b] == 5 {
                    self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], cn.max(1));
                }
            } else if self.p_cmp_kind[b] == 6
                && self.p_range_lo[b] > 0
                && self.last_prompt_int[b] >= self.p_range_lo[b]
            {
                let lo = self.p_range_lo[b];
                let hi = self.last_prompt_int[b];
                if (self.p_clause_flags[b] & CFLAG_SENT_CNT) != 0 {
                    self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(lo);
                    self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], hi);
                } else if (self.p_clause_flags[b] & CFLAG_WORD_CNT) != 0 {
                    self.dyn_min_words[b] = self.dyn_min_words[b].max(lo);
                    self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], hi);
                }
            }
            if self.p_let_neg[b] != 0 && (1..=26).contains(&self.p_let_active_ch[b]) {
                let ch = self.p_let_active_ch[b];
                self.dyn_ban_letter_mask[b] |= 1i32 << (ch - 1);
            }
            self.p_let_neg[b] = 0;
            self.p_let_active_ch[b] = 0;
            self.p_subj_mode[b] = 0;
            self.p_subj_w1[b] = 0;
            self.p_subj_w2[b] = 0;
            self.p_subj_tlen[b] = 0;
            self.p_range_lo[b] = 0;
            self.p_range_armed[b] = 0;
            self.p_clause_flags[b] &= CFLAG_SEPARATE_VERB;
            self.p_last_w_bound[b] = 0;
            self.p_prev_w_bounds[b] = 0;
            self.p_cmp_kind[b] = 0;
            self.p_num_word_idx[b] = -100;
            self.in_cap_freq_clause[b] = 0;
            self.in_highlight_clause[b] = 0;
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step_prompt_word_captures(&mut self, b: usize, tid: u32) {
        let tbits = self.bundle.mealy.tok_constraint_bits[tid as usize];
        let ic_base = (tid as usize) * NUM_IFEVAL_TOK_COLS;
        let amask = self.bundle.mealy.tok_ifeval_cls[ic_base + 4];
        let packed_la = self.bundle.mealy.tok_ifeval_cls[ic_base + 5];
        let lmul = i64::from(packed_la & 0x7FFF);
        let ladd = i64::from((packed_la >> 15) & 0x7FFF);
        let thash = (self.bundle.mealy.tok_ifeval_cls[ic_base + 1] >> 15) & 0x7FFF;
        let starts_a = (tbits & TOK_BIT_STARTS_ALPHA) != 0;
        let ends_a = (tbits & TOK_BIT_ENDS_ALPHA) != 0;
        let has_comma = (tbits & TOK_BIT_HAS_COMMA) != 0;
        let clause_end = (tbits & TOK_BIT_PROMPT_CLAUSE_END) != 0;

        let mut fm = self.p_forbid_mode[b];
        if fm != 0 {
            let mut f1_ret = false;
            if fm == 1 {
                if !starts_a {
                    fm = 2;
                    self.p_cur_word_hash[b] = 0;
                } else if !ends_a {
                    fm = if clause_end { 0 } else { 2 };
                    self.p_cur_word_hash[b] = 0;
                    if thash > 0 && fm == 2 {
                        fm = 3;
                        self.p_cur_word_hash[b] = thash;
                    }
                    self.p_forbid_mode[b] = fm;
                    f1_ret = true;
                } else {
                    f1_ret = true;
                }
            }
            if !f1_ret {
                if (fm == 3 || fm == 5) && !starts_a {
                    let wh = self.p_cur_word_hash[b];
                    self.p_cur_word_hash[b] = 0;
                    fm = self.commit_forbid_word(b, fm, wh, false);
                }
                if fm == 4 && has_comma {
                    fm = 2;
                }
                if fm != 0 && ladd > 0 {
                    let (w_mode, combined) = if (fm == 3 || fm == 5) && starts_a {
                        (
                            fm,
                            ((i64::from(self.p_cur_word_hash[b]) * lmul + ladd) % WORD_HASH_MOD)
                                as i32,
                        )
                    } else {
                        (if fm == 2 { 3 } else { 5 }, ladd as i32)
                    };
                    if thash > 0 || !ends_a {
                        fm = self.commit_forbid_word(b, w_mode, combined, has_comma);
                        self.p_cur_word_hash[b] = 0;
                        if fm != 0 && thash > 0 {
                            let t_mode = if fm == 2 { 3 } else { 5 };
                            if ends_a {
                                fm = t_mode;
                                self.p_cur_word_hash[b] = thash;
                            } else {
                                fm = self.commit_forbid_word(b, t_mode, thash, false);
                            }
                        }
                    } else {
                        fm = w_mode;
                        self.p_cur_word_hash[b] = combined;
                    }
                }
                if clause_end {
                    if fm == 3 && self.p_cur_word_hash[b] > 0 {
                        let wh = self.p_cur_word_hash[b];
                        let _ = self.commit_forbid_word(b, 3, wh, false);
                    }
                    fm = 0;
                    self.p_cur_word_hash[b] = 0;
                }
                self.p_forbid_mode[b] = fm;
            }
        }

        let mut lm = self.p_ban_letter_mode[b];
        if lm != 0 {
            let mut l1_ret = false;
            if lm == 1 {
                if !starts_a {
                    lm = 2;
                    self.p_letter_hash[b] = 0;
                    self.p_letter_mask_acc[b] = 0;
                } else if !ends_a {
                    self.p_ban_letter_mode[b] = if clause_end { 0 } else { 2 };
                    self.p_letter_hash[b] = 0;
                    self.p_letter_mask_acc[b] = 0;
                    l1_ret = true;
                } else {
                    l1_ret = true;
                }
            }
            if !l1_ret {
                if lm == 3 && !starts_a {
                    let h = self.p_letter_hash[b];
                    if (1..=26).contains(&h) && self.p_letter_mask_acc[b] == (1i32 << (h - 1)) {
                        self.p_let_active_ch[b] = h;
                    } else {
                        self.p_let_neg[b] = 0;
                        self.p_let_active_ch[b] = 0;
                    }
                    lm = 0;
                }
                if lm != 0 && ladd > 0 {
                    let (nh, nm) = if lm == 3 && starts_a {
                        (
                            ((i64::from(self.p_letter_hash[b]) * lmul + ladd) % WORD_HASH_MOD)
                                as i32,
                            self.p_letter_mask_acc[b] | amask,
                        )
                    } else {
                        (ladd as i32, amask)
                    };
                    if !ends_a || thash > 0 {
                        if thash == 0 && (1..=26).contains(&nh) && nm == (1i32 << (nh - 1)) {
                            self.p_let_active_ch[b] = nh;
                        } else {
                            self.p_let_neg[b] = 0;
                            self.p_let_active_ch[b] = 0;
                        }
                        lm = 0;
                    } else {
                        lm = 3;
                        self.p_letter_hash[b] = nh;
                        self.p_letter_mask_acc[b] = nm;
                    }
                }
                if clause_end && lm != 0 {
                    let h = self.p_letter_hash[b];
                    if lm == 3
                        && (1..=26).contains(&h)
                        && self.p_letter_mask_acc[b] == (1i32 << (h - 1))
                    {
                        self.p_let_active_ch[b] = h;
                    } else {
                        self.p_let_neg[b] = 0;
                        self.p_let_active_ch[b] = 0;
                    }
                    lm = 0;
                }
                self.p_ban_letter_mode[b] = lm;
            }
        }

        let mut sm = self.p_subj_mode[b];
        if sm != 0 && sm != 7 {
            let mut s1_ret = false;
            if sm == 1 {
                if !starts_a {
                    sm = 2;
                } else if !ends_a {
                    sm = if clause_end { 0 } else { 2 };
                    if thash > 0 && sm == 2 {
                        sm = 3;
                        self.p_subj_w1[b] = thash;
                        self.p_subj_tlen[b] = 99;
                    }
                    self.p_subj_mode[b] = sm;
                    s1_ret = true;
                } else {
                    s1_ret = true;
                }
            }
            if !s1_ret {
                if !starts_a {
                    if sm == 3 {
                        sm = 4;
                    } else if sm == 8 {
                        sm = if self.p_subj_w2[b] == HASH_AND { 5 } else { 7 };
                        self.p_subj_w2[b] = 0;
                    } else if sm == 6 {
                        sm = 7;
                    }
                }
                if matches!(sm, 2..=6 | 8) && ladd > 0 {
                    if sm == 2 || (sm == 3 && starts_a) {
                        let comb = if sm == 3 && starts_a {
                            ((i64::from(self.p_subj_w1[b]) * lmul + ladd) % WORD_HASH_MOD) as i32
                        } else {
                            ladd as i32
                        };
                        let cur_tl = if sm == 2 { 0 } else { self.p_subj_tlen[b] };
                        if thash == 0 && ends_a && (0..3).contains(&cur_tl) {
                            self.dyn_kw_toks[b][5 + cur_tl as usize] = tid as i32;
                            self.p_subj_tlen[b] = cur_tl + 1;
                        } else {
                            self.p_subj_tlen[b] = 99;
                        }
                        self.p_subj_w1[b] = comb;
                        if thash > 0 || !ends_a {
                            if thash > 0 {
                                if thash == HASH_AND {
                                    sm = if ends_a { 8 } else { 5 };
                                    self.p_subj_w2[b] = if ends_a { HASH_AND } else { 0 };
                                } else {
                                    sm = 7;
                                }
                            } else {
                                sm = 4;
                            }
                        } else {
                            sm = 3;
                        }
                    } else if sm == 4 || (sm == 8 && starts_a) {
                        let cand_and = if sm == 8 && starts_a {
                            ((i64::from(self.p_subj_w2[b]) * lmul + ladd) % WORD_HASH_MOD) as i32
                        } else {
                            ladd as i32
                        };
                        if thash > 0 || !ends_a {
                            if cand_and == HASH_AND {
                                if thash > 0 {
                                    self.p_subj_w2[b] = thash;
                                    sm = if ends_a { 6 } else { 7 };
                                } else {
                                    self.p_subj_w2[b] = 0;
                                    sm = 5;
                                }
                            } else {
                                self.p_subj_w2[b] = 0;
                                sm = 7;
                            }
                        } else {
                            self.p_subj_w2[b] = cand_and;
                            sm = 8;
                        }
                    } else if sm == 5 || (sm == 6 && starts_a) {
                        let comb2 = if sm == 6 && starts_a {
                            ((i64::from(self.p_subj_w2[b]) * lmul + ladd) % WORD_HASH_MOD) as i32
                        } else {
                            ladd as i32
                        };
                        self.p_subj_w2[b] = comb2;
                        sm = if thash > 0 || !ends_a { 7 } else { 6 };
                    }
                }
                if clause_end && sm == 8 {
                    self.p_subj_w2[b] = 0;
                    sm = 7;
                }
                self.p_subj_mode[b] = sm;
            }
        }
    }
}
