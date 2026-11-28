use super::{
    prompt_capture::{
        min_pos, CFLAG_PER_ITEM, CFLAG_SENT_CNT, CFLAG_SEPARATE_VERB, CFLAG_WORD_CNT,
    },
    ReferenceTensorVm,
};

use crate::automaton::{
    PromptRuleId, LATCH_BAN_ASCII_LOWER, LATCH_BAN_ASCII_UPPER, LATCH_BAN_COMMAS,
    LATCH_JSON_FORMAT, LATCH_NL_PARAGRAPHS_EXACT, LATCH_POSTSCRIPT_PPS, LATCH_REQUIRE_POSTSCRIPT,
    LATCH_STAR_PARAGRAPHS, LATCH_TITLE_DOUBLE_ANGLE, LATCH_TWO_RESPONSES, LATCH_WRAP_DOUBLE_QUOTES,
    TOK_BIT_ENDS_ALPHA,
};

impl ReferenceTensorVm {
    #[allow(clippy::too_many_lines)]
    pub(super) fn apply_prompt_rule_hits(&mut self, b: usize, tid: u32, hits: u64) {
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
        if (hits & PromptRuleId::WordCountClause.bit()) != 0 {
            self.p_clause_flags[b] |= CFLAG_WORD_CNT;
        }
        if (hits & PromptRuleId::SentCountClause.bit()) != 0 {
            self.p_clause_flags[b] |= CFLAG_SENT_CNT;
        }
        if (hits & PromptRuleId::PerItemClause.bit()) != 0 {
            self.p_clause_flags[b] |= CFLAG_PER_ITEM;
        }
        if (hits & PromptRuleId::SeparateVerb.bit()) != 0 {
            self.p_clause_flags[b] |= CFLAG_SEPARATE_VERB;
        }

        let flush_neg_let = |vm: &mut Self, lane: usize| {
            if vm.p_let_neg[lane] != 0 && (1..=26).contains(&vm.p_let_active_ch[lane]) {
                vm.dyn_ban_letter_mask[lane] |= 1i32 << (vm.p_let_active_ch[lane] - 1);
            }
            vm.p_let_neg[lane] = 0;
            vm.p_let_active_ch[lane] = 0;
        };

        let init_m = if ends_a { 1 } else { 2 };
        if (hits & PromptRuleId::ForbidWordCue.bit()) != 0 {
            flush_neg_let(self, b);
            self.p_ban_letter_mode[b] = 0;
            self.p_forbid_mode[b] = init_m;
            self.p_cur_word_hash[b] = 0;
            self.p_subj_mode[b] = 0;
            self.p_subj_w1[b] = 0;
            self.p_subj_w2[b] = 0;
            self.p_subj_tlen[b] = 0;
        } else if (hits & PromptRuleId::SubjWordCue.bit()) != 0 && self.p_forbid_mode[b] == 0 {
            flush_neg_let(self, b);
            self.p_ban_letter_mode[b] = 0;
            self.p_subj_mode[b] = init_m;
            self.p_subj_w1[b] = 0;
            self.p_subj_w2[b] = 0;
            self.p_subj_tlen[b] = 0;
        }

        if (hits & PromptRuleId::BanLetterCue.bit()) != 0 {
            flush_neg_let(self, b);
            self.p_ban_letter_mode[b] = init_m;
            self.p_letter_hash[b] = 0;
            self.p_letter_mask_acc[b] = 0;
            self.p_let_neg[b] = 1;
            self.in_cap_freq_clause[b] = 0;
            self.p_subj_mode[b] = 0;
            self.p_subj_w1[b] = 0;
            self.p_subj_w2[b] = 0;
            self.p_subj_tlen[b] = 0;
        } else if (hits & PromptRuleId::PosLetterCue.bit()) != 0 && self.p_ban_letter_mode[b] == 0 {
            flush_neg_let(self, b);
            self.p_ban_letter_mode[b] = init_m;
            self.p_letter_hash[b] = 0;
            self.p_letter_mask_acc[b] = 0;
            self.in_cap_freq_clause[b] = 0;
            self.p_subj_mode[b] = 0;
            self.p_subj_w1[b] = 0;
            self.p_subj_w2[b] = 0;
            self.p_subj_tlen[b] = 0;
        }

        if (hits & PromptRuleId::SubjNegPred.bit()) != 0 && self.p_subj_w1[b] > 0 {
            let w1 = self.p_subj_w1[b];
            let w2 = self.p_subj_w2[b];
            self.push_forbid_hash(b, w1);
            if w2 > 0 && self.p_subj_mode[b] != 8 {
                self.push_forbid_hash(b, w2);
            }
            self.p_subj_mode[b] = 0;
            self.p_subj_w1[b] = 0;
            self.p_subj_w2[b] = 0;
            self.p_subj_tlen[b] = 0;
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

        if (hits & PromptRuleId::CapWordClause.bit()) != 0 {
            if self.p_let_neg[b] != 0 && (1..=26).contains(&self.p_let_active_ch[b]) {
                self.dyn_ban_letter_mask[b] |= 1i32 << (self.p_let_active_ch[b] - 1);
            }
            self.p_let_neg[b] = 0;
            self.p_let_active_ch[b] = 0;
            self.latch_flags[b] &= !LATCH_BAN_ASCII_LOWER;
            self.in_cap_freq_clause[b] = 1;
            let packed_wb = self.p_last_w_bound[b];
            if packed_wb != 0 {
                let w_min = packed_wb & 0xFFFF;
                let w_max = (packed_wb >> 16) & 0xFFFF;
                let prev_wb = self.p_prev_w_bounds[b];
                self.dyn_min_words[b] = prev_wb & 0xFFFF;
                self.dyn_max_words[b] = (prev_wb >> 16) & 0xFFFF;
                if w_min > 0 {
                    self.dyn_min_cap_words[b] = self.dyn_min_cap_words[b].max(w_min);
                }
                if w_max > 0 {
                    self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], w_max);
                }
                self.p_last_w_bound[b] = 0;
                self.in_cap_freq_clause[b] = 0;
            } else if self.last_prompt_int[b] > 0
                && self.p_word_idx[b] - self.p_num_word_idx[b] <= 4
                && self.p_cmp_kind[b] != 0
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
                            self.latch_flags[b] |= LATCH_BAN_ASCII_UPPER;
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
                self.p_cmp_kind[b] = 0;
                self.in_cap_freq_clause[b] = 0;
            }
        }

        let q_min_max: Option<(i32, i32, bool)> = if (hits & PromptRuleId::QuantAtLeastOnce.bit()) != 0
        {
            Some((1, 0, false))
        } else if (hits & PromptRuleId::QuantAtLeastTwice.bit()) != 0 {
            Some((2, 0, false))
        } else if (hits & PromptRuleId::QuantAtMostOnce.bit()) != 0 {
            Some((0, 1, false))
        } else if (hits & PromptRuleId::QuantOnlyOnce.bit()) != 0 {
            Some((1, 1, false))
        } else if (hits & PromptRuleId::QuantAtMostTwice.bit()) != 0 {
            Some((0, 2, false))
        } else if (hits & PromptRuleId::QuantMoreThanOnce.bit()) != 0 {
            Some((2, 1, true))
        } else if (hits & PromptRuleId::QuantMoreThanTwice.bit()) != 0 {
            Some((3, 2, true))
        } else {
            None
        };
        if let Some((qmin, qmax, is_gt_phrase)) = q_min_max {
            let ch = self.p_let_active_ch[b];
            if (1..=26).contains(&ch) {
                self.dyn_let_idx[b] = ch - 1;
                if self.p_let_neg[b] != 0 && is_gt_phrase {
                    self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], qmax);
                } else {
                    if qmin > 0 && !(qmin == 1 && qmax == 1) {
                        self.dyn_let_min[b] = self.dyn_let_min[b].max(qmin);
                    }
                    if qmax > 0 && (!is_gt_phrase || self.p_let_neg[b] != 0) {
                        self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], qmax);
                    }
                }
                self.p_let_neg[b] = 0;
                self.p_cmp_kind[b] = 0;
            } else if self.p_subj_w1[b] > 0 {
                let eff_max = if is_gt_phrase { 0 } else { qmax };
                let w1 = self.p_subj_w1[b];
                self.latch_kw_freq_slot(b, w1, qmin, eff_max, true);
                self.p_subj_mode[b] = 7;
                self.p_cmp_kind[b] = 0;
            }
        }

        let n = self.last_prompt_int[b];
        if n <= 0 {
            return;
        }
        let dist = self.p_word_idx[b] - self.p_num_word_idx[b];

        if (hits & PromptRuleId::PostOrMore.bit()) != 0 && dist <= 3 {
            if (self.p_clause_flags[b] & CFLAG_WORD_CNT) != 0
                && (hits & PromptRuleId::PostGeWord.bit()) == 0
            {
                self.dyn_min_words[b] = self.dyn_min_words[b].max(n);
                self.p_cmp_kind[b] = 0;
            } else {
                self.p_cmp_kind[b] = 1;
            }
        }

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
            let prev_min = self.dyn_min_words[b].clamp(0, 0xFFFF);
            let prev_max = self.dyn_max_words[b].clamp(0, 0xFFFF);
            let mut app_min = 0i32;
            let mut app_max = 0i32;
            match cmp {
                1 => {
                    app_min = n;
                    self.dyn_min_words[b] = self.dyn_min_words[b].max(n);
                }
                2 => {
                    app_min = n.saturating_add(1);
                    self.dyn_min_words[b] = self.dyn_min_words[b].max(app_min);
                }
                3 => {
                    app_max = (n - 1).max(1);
                    self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], app_max);
                }
                4 => {
                    app_max = n.max(1);
                    self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], app_max);
                }
                6 => {
                    if self.p_range_lo[b] > 0 && n >= self.p_range_lo[b] {
                        app_min = self.p_range_lo[b];
                        app_max = n.max(1);
                        self.dyn_min_words[b] = self.dyn_min_words[b].max(app_min);
                        self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], app_max);
                    }
                }
                _ => {
                    app_min = n;
                    app_max = n.max(1);
                    self.dyn_min_words[b] = self.dyn_min_words[b].max(n);
                    self.dyn_max_words[b] = min_pos(self.dyn_max_words[b], app_max);
                }
            }
            self.p_prev_w_bounds[b] = prev_min | (prev_max << 16);
            self.p_last_w_bound[b] = (app_min.clamp(0, 0xFFFF)) | ((app_max.clamp(0, 0xFFFF)) << 16);
            self.p_cmp_kind[b] = 0;
        }
        if (hits & PromptRuleId::UnitSentence.bit()) != 0
            && (self.p_clause_flags[b] & CFLAG_PER_ITEM) == 0
        {
            match cmp {
                2 => self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n.saturating_add(1)),
                3 => self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], (n - 1).max(1)),
                4 => self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], n.max(1)),
                5 => {
                    self.dyn_min_sentences[b] = self.dyn_min_sentences[b].max(n);
                    self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], n.max(1));
                }
                6 => {
                    if self.p_range_lo[b] > 0 && n >= self.p_range_lo[b] {
                        self.dyn_min_sentences[b] =
                            self.dyn_min_sentences[b].max(self.p_range_lo[b]);
                        self.dyn_max_sentences[b] = min_pos(self.dyn_max_sentences[b], n.max(1));
                    }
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
        if (hits & PromptRuleId::UnitTime.bit()) != 0 {
            if self.in_cap_freq_clause[b] != 0 {
                match cmp {
                    1 | 5 => self.dyn_min_cap_words[b] = self.dyn_min_cap_words[b].max(n),
                    2 => {
                        self.dyn_min_cap_words[b] =
                            self.dyn_min_cap_words[b].max(n.saturating_add(1))
                    }
                    3 => {
                        if n <= 1 {
                            self.latch_flags[b] |= LATCH_BAN_ASCII_UPPER;
                        } else {
                            self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], n - 1);
                        }
                    }
                    4 => self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], n.max(1)),
                    6 => {
                        if self.p_range_lo[b] > 0 && n >= self.p_range_lo[b] {
                            self.dyn_min_cap_words[b] =
                                self.dyn_min_cap_words[b].max(self.p_range_lo[b]);
                            self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], n);
                        }
                    }
                    _ => {}
                }
                if cmp == 5 {
                    self.dyn_max_cap_words[b] = min_pos(self.dyn_max_cap_words[b], n.max(1));
                }
                self.in_cap_freq_clause[b] = 0;
                self.p_cmp_kind[b] = 0;
            } else if (1..=26).contains(&self.p_let_active_ch[b]) {
                let ch = self.p_let_active_ch[b];
                if self.p_let_neg[b] != 0 && cmp == 2 {
                    self.dyn_let_idx[b] = ch - 1;
                    self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], n.max(1));
                } else {
                    match cmp {
                        1 => {
                            self.dyn_let_idx[b] = ch - 1;
                            self.dyn_let_min[b] = self.dyn_let_min[b].max(n);
                        }
                        2 => {
                            self.dyn_let_idx[b] = ch - 1;
                            self.dyn_let_min[b] = self.dyn_let_min[b].max(n.saturating_add(1));
                        }
                        3 => {
                            if n <= 1 {
                                self.dyn_ban_letter_mask[b] |= 1i32 << (ch - 1);
                            } else {
                                self.dyn_let_idx[b] = ch - 1;
                                self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], n - 1);
                            }
                        }
                        4 => {
                            self.dyn_let_idx[b] = ch - 1;
                            self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], n.max(1));
                        }
                        5 => {
                            self.dyn_let_idx[b] = ch - 1;
                            self.dyn_let_min[b] = self.dyn_let_min[b].max(n);
                            self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], n.max(1));
                        }
                        6 => {
                            if self.p_range_lo[b] > 0 && n >= self.p_range_lo[b] {
                                self.dyn_let_idx[b] = ch - 1;
                                self.dyn_let_min[b] =
                                    self.dyn_let_min[b].max(self.p_range_lo[b]);
                                self.dyn_let_max[b] = min_pos(self.dyn_let_max[b], n);
                            }
                        }
                        _ => {}
                    }
                }
                self.p_let_neg[b] = 0;
                self.p_cmp_kind[b] = 0;
            } else if self.p_subj_w1[b] > 0 && cmp != 0 {
                let w1 = self.p_subj_w1[b];
                match cmp {
                    1 => self.latch_kw_freq_slot(b, w1, n, 0, true),
                    2 => self.latch_kw_freq_slot(b, w1, n.saturating_add(1), 0, true),
                    3 => {
                        if n <= 1 {
                            self.push_forbid_hash(b, w1);
                        } else {
                            self.latch_kw_freq_slot(b, w1, 0, n - 1, false);
                        }
                    }
                    4 => self.latch_kw_freq_slot(b, w1, 0, n.max(1), false),
                    5 => self.latch_kw_freq_slot(b, w1, n, n.max(1), true),
                    6 => {
                        if self.p_range_lo[b] > 0 && n >= self.p_range_lo[b] {
                            let lo = self.p_range_lo[b];
                            self.latch_kw_freq_slot(b, w1, lo, n, true);
                        }
                    }
                    _ => {}
                }
                self.p_subj_mode[b] = 7;
                self.p_cmp_kind[b] = 0;
            }
        }
    }
}
