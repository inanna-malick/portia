use super::ReferenceTensorVm;

use crate::{
    automaton::{
        PromptRuleId, BASE_LAYOUT_COUNTERS, LATCH_BAN_ASCII_LOWER, LATCH_BAN_ASCII_UPPER,
        LATCH_BAN_COMMAS, LATCH_JSON_FORMAT, LATCH_NL_PARAGRAPHS_EXACT, LATCH_POSTSCRIPT_PPS,
        LATCH_REQUIRE_POSTSCRIPT, LATCH_STAR_PARAGRAPHS, LATCH_TITLE_DOUBLE_ANGLE,
        LATCH_TWO_RESPONSES, LATCH_WRAP_DOUBLE_QUOTES, MAX_FORBID_WORDS, NUM_IFEVAL_TOK_COLS,
        TOK_BIT_ENDS_ALPHA, TOK_BIT_HAS_COMMA, TOK_BIT_PROMPT_CLAUSE_END, TOK_BIT_STARTS_ALPHA,
        WORD_HASH_MOD,
    },
    lexer::{
        COL_LAYOUT_MEALY_CLASS, COL_LEADING_SPACE, COL_PRIMARY_INT_VAL, COL_PRIMARY_NUM_DIGITS,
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

#[inline]
fn min_pos(cur: i32, cap: i32) -> i32 {
    if cur > 0 {
        cur.min(cap)
    } else {
        cap
    }
}

impl ReferenceTensorVm {
    pub(super) fn flush_pending_prompt_captures(&mut self, b: usize) {
        if self.p_forbid_mode[b] == 3 && self.p_cur_word_hash[b] > 0 {
            let h = self.p_cur_word_hash[b];
            if h != HASH_AND && h != HASH_OR {
                self.push_forbid_hash(b, h);
            }
        }
        self.p_forbid_mode[b] = 0;
        self.p_cur_word_hash[b] = 0;
        if self.p_ban_letter_mode[b] == 3 {
            let h = self.p_letter_hash[b];
            if (1..=26).contains(&h) && self.p_letter_mask_acc[b] == (1i32 << (h - 1)) {
                self.dyn_ban_letter_mask[b] |= 1i32 << (h - 1);
            }
        }
        self.p_ban_letter_mode[b] = 0;
        self.p_letter_hash[b] = 0;
        self.p_letter_mask_acc[b] = 0;
    }

    fn push_forbid_hash(&mut self, b: usize, h: i32) {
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
        if fm == 3 {
            if w != HASH_AND && w != HASH_OR {
                self.push_forbid_hash(b, w);
            }
            if has_comma || w == HASH_AND || w == HASH_OR {
                2
            } else {
                4
            }
        } else if w == HASH_AND || w == HASH_OR {
            2
        } else {
            0
        }
    }

    pub(super) fn step_ifeval_prompt_token(&mut self, b: usize, tid: u32) {
        let ic_base = (tid as usize) * NUM_IFEVAL_TOK_COLS;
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

        if p_nd > 0 {
            let st0 = self.prompt_int_state[b];
            if p_ls != 0 || st0 == 0 {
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
            let pi_cls = (self.bundle.mealy.tok_ifeval_cls[ic_base + 3] & 0x7FFF) as usize;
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
                self.p_num_word_idx[b] = self.p_word_idx[b] - d_pwords;
            }
            self.prompt_digit_acc[b] = self.prompt_digit_acc[b]
                .saturating_mul(act[1])
                .saturating_add(act[2])
                .clamp(0, 99_999);
        }

        let pl_cls = ((self.bundle.mealy.tok_ifeval_cls[ic_base + 3] >> 15) & 0x7FFF) as usize;
        let pl_idx =
            (self.prompt_latch_state[b] as usize) * self.bundle.mealy.num_prompt_latch_classes
                + pl_cls;
        let hits = self.bundle.mealy.prompt_latch_rule_hits[pl_idx];
        self.prompt_latch_state[b] = self.bundle.mealy.prompt_latch_next_state[pl_idx];
        self.apply_prompt_rule_hits(b, tid, hits);

        if (self.bundle.mealy.tok_constraint_bits[tid as usize] & TOK_BIT_PROMPT_CLAUSE_END) != 0 {
            self.p_cmp_kind[b] = 0;
            self.p_num_word_idx[b] = -100;
            self.in_cap_freq_clause[b] = 0;
            self.in_highlight_clause[b] = 0;
        }
    }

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
                    return;
                } else {
                    return;
                }
            }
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
                        ((i64::from(self.p_cur_word_hash[b]) * lmul + ladd) % WORD_HASH_MOD) as i32,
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

        let mut lm = self.p_ban_letter_mode[b];
        if lm != 0 {
            if lm == 1 {
                if !starts_a {
                    lm = 2;
                    self.p_letter_hash[b] = 0;
                    self.p_letter_mask_acc[b] = 0;
                } else if !ends_a {
                    self.p_ban_letter_mode[b] = if clause_end { 0 } else { 2 };
                    self.p_letter_hash[b] = 0;
                    self.p_letter_mask_acc[b] = 0;
                    return;
                } else {
                    return;
                }
            }
            if lm == 3 && !starts_a {
                let h = self.p_letter_hash[b];
                if (1..=26).contains(&h) && self.p_letter_mask_acc[b] == (1i32 << (h - 1)) {
                    self.dyn_ban_letter_mask[b] |= 1i32 << (h - 1);
                }
                lm = 0;
            }
            if lm != 0 && ladd > 0 {
                let (nh, nm) = if lm == 3 && starts_a {
                    (
                        ((i64::from(self.p_letter_hash[b]) * lmul + ladd) % WORD_HASH_MOD) as i32,
                        self.p_letter_mask_acc[b] | amask,
                    )
                } else {
                    (ladd as i32, amask)
                };
                if !ends_a || thash > 0 {
                    if thash == 0 && (1..=26).contains(&nh) && nm == (1i32 << (nh - 1)) {
                        self.dyn_ban_letter_mask[b] |= 1i32 << (nh - 1);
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
                if lm == 3 && (1..=26).contains(&h) && self.p_letter_mask_acc[b] == (1i32 << (h - 1))
                {
                    self.dyn_ban_letter_mask[b] |= 1i32 << (h - 1);
                }
                lm = 0;
            }
            self.p_ban_letter_mode[b] = lm;
        }
    }

    fn apply_prompt_rule_hits(&mut self, b: usize, tid: u32, hits: i32) {
        if hits == 0 {
            return;
        }
        let ends_a =
            (self.bundle.mealy.tok_constraint_bits[tid as usize] & TOK_BIT_ENDS_ALPHA) != 0;

        if (hits & PromptRuleId::NoComma.bit()) != 0 {
            self.latch_flags[b] |= LATCH_BAN_COMMAS;
        }
        if (hits & PromptRuleId::LowercaseEnglish.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_BAN_ASCII_LOWER) | LATCH_BAN_ASCII_UPPER;
        }
        if (hits & PromptRuleId::UppercaseEnglish.bit()) != 0 && self.in_cap_freq_clause[b] == 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_BAN_ASCII_UPPER) | LATCH_BAN_ASCII_LOWER;
        }
        if (hits & PromptRuleId::CapWordClause.bit()) != 0 {
            self.latch_flags[b] &= !LATCH_BAN_ASCII_LOWER;
            self.in_cap_freq_clause[b] = 1;
        }
        if (hits & PromptRuleId::HighlightVerb.bit()) != 0 {
            self.in_highlight_clause[b] = 1;
        }
        if (hits & PromptRuleId::WrapDoubleQuotes.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_JSON_FORMAT) | LATCH_WRAP_DOUBLE_QUOTES;
        }
        if (hits & PromptRuleId::Postscript.bit()) != 0 {
            self.latch_flags[b] |= LATCH_REQUIRE_POSTSCRIPT;
        }
        if (hits & PromptRuleId::PostscriptPps.bit()) != 0 {
            self.latch_flags[b] |= LATCH_REQUIRE_POSTSCRIPT | LATCH_POSTSCRIPT_PPS;
        }
        if (hits & PromptRuleId::JsonFormat.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_WRAP_DOUBLE_QUOTES) | LATCH_JSON_FORMAT;
        }
        if (hits & PromptRuleId::TitleDoubleAngle.bit()) != 0 {
            self.latch_flags[b] |= LATCH_TITLE_DOUBLE_ANGLE;
        }
        if (hits & PromptRuleId::TwoResponses.bit()) != 0 {
            self.latch_flags[b] =
                (self.latch_flags[b] & !LATCH_STAR_PARAGRAPHS) | LATCH_TWO_RESPONSES;
            self.dyn_star_paragraphs[b] = 0;
        }
        if (hits & PromptRuleId::StarParagraphsMarker.bit()) != 0
            && (self.latch_flags[b] & LATCH_TWO_RESPONSES) == 0
        {
            self.latch_flags[b] |= LATCH_STAR_PARAGRAPHS;
            let cand = if self.dyn_min_paragraphs[b] > 0 {
                self.dyn_min_paragraphs[b]
            } else {
                self.dyn_cand_sections[b]
            };
            if cand > 0 {
                self.dyn_star_paragraphs[b] = cand;
                self.dyn_min_paragraphs[b] = 0;
            }
        }
        if (hits & PromptRuleId::ExactNlParagraphsMarker.bit()) != 0 {
            self.latch_flags[b] |= LATCH_NL_PARAGRAPHS_EXACT;
            if self.dyn_min_paragraphs[b] > 0 {
                self.dyn_max_paragraphs[b] = self.dyn_min_paragraphs[b];
            }
        }
        if (hits & PromptRuleId::ForbidWordCue.bit()) != 0 {
            self.p_forbid_mode[b] = if ends_a { 1 } else { 2 };
            self.p_cur_word_hash[b] = 0;
        }
        if (hits & PromptRuleId::BanLetterCue.bit()) != 0 {
            self.p_ban_letter_mode[b] = if ends_a { 1 } else { 2 };
            self.p_letter_hash[b] = 0;
            self.p_letter_mask_acc[b] = 0;
            self.in_cap_freq_clause[b] = 0;
        }

        if (hits & PromptRuleId::CmpGe.bit()) != 0 {
            self.p_cmp_kind[b] = 1;
        }
        if (hits & PromptRuleId::CmpGt.bit()) != 0 {
            self.p_cmp_kind[b] = 2;
        }
        if (hits & PromptRuleId::CmpLt.bit()) != 0 {
            self.p_cmp_kind[b] = 3;
        }
        if (hits & PromptRuleId::CmpLe.bit()) != 0 {
            self.p_cmp_kind[b] = 4;
        }
        if (hits & PromptRuleId::CmpExact.bit()) != 0 {
            self.p_cmp_kind[b] = 5;
        }

        let n = self.last_prompt_int[b];
        if n <= 0 {
            return;
        }
        let dist = self.p_word_idx[b] - self.p_num_word_idx[b];
        let cmp = self.p_cmp_kind[b];

        if (hits & PromptRuleId::PostGeWord.bit()) != 0 && dist <= 4 {
            self.dyn_min_words[b] = self.dyn_min_words[b].max(n);
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::PostLeWord.bit()) != 0 && dist <= 4 {
            self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], n.max(1));
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::PostLeSentence.bit()) != 0 && dist <= 4 {
            self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], n.max(1));
            self.p_cmp_kind[b] = 0;
        }
        if dist <= 4 && (hits & PromptRuleId::UnitHighlight.bit()) != 0 {
            self.dyn_min_highlights[b] = self.dyn_min_highlights[b].max(n);
            if self.dyn_cand_sections[b] == n && (self.latch_flags[b] & LATCH_STAR_PARAGRAPHS) == 0
            {
                self.dyn_cand_sections[b] = 0;
            }
            self.in_highlight_clause[b] = 0;
            self.p_cmp_kind[b] = 0;
        }
        if dist > 3 {
            return;
        }
        if (hits & PromptRuleId::UnitWord.bit()) != 0 && cmp != 0 {
            match cmp {
                1 => self.dyn_min_words[b] = self.dyn_min_words[b].max(n),
                2 => self.dyn_min_words[b] = self.dyn_min_words[b].max(n.saturating_add(1)),
                3 => self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], (n - 1).max(1)),
                4 => self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], n.max(1)),
                _ => {
                    self.dyn_min_words[b] = self.dyn_min_words[b].max(n);
                    self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], n.max(1));
                }
            }
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitSentence.bit()) != 0 {
            match cmp {
                2 => self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n.saturating_add(1)),
                3 => self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], (n - 1).max(1)),
                4 => self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], n.max(1)),
                5 => {
                    self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n);
                    self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], n.max(1));
                }
                _ => self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n),
            }
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitParagraph.bit()) != 0 {
            if (self.latch_flags[b] & LATCH_STAR_PARAGRAPHS) != 0 {
                self.dyn_star_paragraphs[b] = self.dyn_star_paragraphs[b].max(n);
            } else {
                self.dyn_min_paragraphs[b] = self.dyn_min_paragraphs[b].max(n);
                if (self.latch_flags[b] & LATCH_NL_PARAGRAPHS_EXACT) != 0 {
                    self.dyn_max_paragraphs[b] = self.dyn_min_paragraphs[b];
                }
            }
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitSection.bit()) != 0 {
            if self.in_highlight_clause[b] != 0 {
                self.dyn_min_highlights[b] = self.dyn_min_highlights[b].max(n);
                self.in_highlight_clause[b] = 0;
            } else if self.dyn_cand_sections[b] == 0 {
                self.dyn_cand_sections[b] = n;
                if (self.latch_flags[b] & LATCH_STAR_PARAGRAPHS) != 0
                    && self.dyn_star_paragraphs[b] == 0
                {
                    self.dyn_star_paragraphs[b] = n;
                }
            }
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitBullet.bit()) != 0 {
            self.dyn_min_bullets[b] = self.dyn_min_bullets[b].max(n);
            if cmp != 1 && cmp != 2 {
                self.dyn_max_bullets[b] = min_pos(self.dyn_max_bullets[b], n);
            }
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitPlaceholder.bit()) != 0 {
            self.dyn_min_placeholders[b] = self.dyn_min_placeholders[b].max(n);
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitTime.bit()) != 0 && self.in_cap_freq_clause[b] != 0 {
            match cmp {
                1 | 5 => self.dyn_min_cap_words[b] = self.dyn_min_cap_words[b].max(n),
                2 => self.dyn_min_cap_words[b] = self.dyn_min_cap_words[b].max(n.saturating_add(1)),
                3 => {
                    if n <= 1 {
                        self.latch_flags[b] |= LATCH_BAN_ASCII_UPPER;
                    } else {
                        self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], n - 1);
                    }
                }
                4 => self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], n.max(1)),
                _ => {}
            }
            self.in_cap_freq_clause[b] = 0;
            self.p_cmp_kind[b] = 0;
        }
    }
}
