//! State-Exact `[VocabSize]` Constraint Mask & EOS-Rescue Evaluators (`tensor_vm::automaton::mask_and_rescue`).

use super::{
    CompiledMealyTables, ConstraintSpec, CounterIndex, DynamicLaneConstraints,
    BASE_LAYOUT_COUNTERS, LATCH_BAN_ASCII_LOWER, LATCH_BAN_ASCII_UPPER, LATCH_BAN_COMMAS,
    LATCH_JSON_FORMAT, LATCH_POSTSCRIPT_PPS, LATCH_REQUIRE_POSTSCRIPT, LATCH_STAR_PARAGRAPHS,
    LATCH_TITLE_DOUBLE_ANGLE, LATCH_TWO_RESPONSES, LATCH_WRAP_DOUBLE_QUOTES,
    LAYOUT_FLAG_AFTER_BULLET_SP, LAYOUT_FLAG_AT_BULLET_MARK, LAYOUT_FLAG_IN_WORD,
    LAYOUT_FLAG_OPEN_SENT, NUM_AUX_COUNTERS, NUM_IFEVAL_TOK_COLS, NUM_LAYOUT_COUNTERS,
    NUM_STRUCT_COUNTERS, STRUCT_FLAG_HAS_TEXT_SINCE_STAR, STRUCT_FLAG_STAR_RUN_EQ1,
    STRUCT_FLAG_STAR_RUN_EQ2, STRUCT_FLAG_STAR_RUN_GE3, TOK_BIT_EMOJI_OR_SUPERSCRIPT,
    TOK_BIT_GLUED_DIGIT, TOK_BIT_HAS_3STARS, TOK_BIT_HAS_ASCII_LOWER, TOK_BIT_HAS_ASCII_UPPER,
    TOK_BIT_HAS_COMMA, TOK_BIT_HAS_FORBIDDEN, TOK_BIT_HAS_SENT_PUNCT, TOK_BIT_IS_STOP,
    TOK_BIT_LEAD_1STAR, TOK_BIT_LEAD_2STARS, TOK_BIT_NON_WS_CONTENT, TOK_BIT_SP_STAR_OR_NL,
    TOK_BIT_STARTS_ALPHA, TOK_BIT_STARTS_STAR_OR_NL, TOK_BIT_SYM_SPAM, WORD_HASH_MOD,
};

/// Sentinel rescue code indicating `dyn_kw_toks[:, 0..5]` should be loaded by the caller.
pub const EOS_RESCUE_DYN_KW_ROW: i32 = 100;

impl CompiledMealyTables {
    /// Evaluate the exact `[vocab_size]` boolean allowed-token mask (`true` = permitted) for one lane.
    #[must_use]
    pub fn evaluate_lane_constraint_mask(
        &self,
        layout_state: i32,
        counters: &[i32; NUM_LAYOUT_COUNTERS],
        kw_counters: &[i32],
        constraints: &ConstraintSpec,
    ) -> Vec<bool> {
        self.evaluate_lane_constraint_mask_with_latches(
            layout_state,
            counters,
            kw_counters,
            constraints,
            &DynamicLaneConstraints::default(),
        )
    }

    /// Select an EOS-rescue suffix/separator row (`0..NUM_IFEVAL_EMIT_ROWS`, or
    /// [`EOS_RESCUE_DYN_KW_ROW`] when `can_drain_kw_toks` is true) when the host model
    /// greedily attempts `<|im_end|>` while an injectible structural/keyword latch is unsatisfied.
    /// Returns `-1` when no deterministic rescue suffix applies.
    #[must_use]
    pub fn evaluate_lane_eos_rescue_row(
        &self,
        layout_state: i32,
        counters: &[i32; NUM_LAYOUT_COUNTERS],
        kw_counters: &[i32],
        constraints: &ConstraintSpec,
        dyn_c: &DynamicLaneConstraints,
    ) -> i32 {
        self.evaluate_lane_eos_rescue_row_ex(
            layout_state,
            counters,
            kw_counters,
            constraints,
            dyn_c,
            false,
        )
    }

    #[must_use]
    pub(crate) fn evaluate_lane_eos_rescue_row_ex(
        &self,
        layout_state: i32,
        counters: &[i32; NUM_LAYOUT_COUNTERS],
        kw_counters: &[i32],
        constraints: &ConstraintSpec,
        dyn_c: &DynamicLaneConstraints,
        can_drain_kw_toks: bool,
    ) -> i32 {
        if !dyn_c.in_assistant {
            return -1;
        }
        let lf = dyn_c.latch_flags;
        let eff_ban_upper = (lf & LATCH_BAN_ASCII_UPPER) != 0;
        let eff_ban_lower = (lf & LATCH_BAN_ASCII_LOWER) != 0;
        let eff_wrap_quotes = (lf & LATCH_WRAP_DOUBLE_QUOTES) != 0;
        let eff_closed_quotes = constraints.require_closed_quotes_on_stop;
        let eff_pps = (lf & LATCH_POSTSCRIPT_PPS) != 0;
        let eff_ps =
            constraints.require_postscript_before_stop || (lf & LATCH_REQUIRE_POSTSCRIPT) != 0;
        let eff_json = (lf & LATCH_JSON_FORMAT) != 0;
        let eff_title = (lf & LATCH_TITLE_DOUBLE_ANGLE) != 0;
        let eff_two_resp = (lf & LATCH_TWO_RESPONSES) != 0;

        if eff_json {
            return -1;
        }

        let st_flags = self.struct_state_flags[dyn_c.struct_state as usize];
        let has_txt_star = i32::from((st_flags & STRUCT_FLAG_HAS_TEXT_SINCE_STAR) != 0);
        let aux_sb_base = (dyn_c.aux_state as usize) * 4;
        let ps_bonus = self.aux_stop_bonuses[aux_sb_base];
        let pps_bonus = self.aux_stop_bonuses[aux_sb_base + 1];
        let cap_bonus = self.aux_stop_bonuses[aux_sb_base + 2];
        let last_nonws_q = self.aux_stop_bonuses[aux_sb_base + 3] != 0;

        if eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] == 0 {
            return 6; // "\n******\n"
        }
        if dyn_c.dyn_star_paragraphs > 0
            && !eff_two_resp
            && has_txt_star != 0
            && counters[CounterIndex::StarDividers.idx()] + 1 < dyn_c.dyn_star_paragraphs
        {
            return 7; // "\n***\n"
        }
        if eff_title && counters[CounterIndex::TitleAngles.idx()] < 1 {
            return 11; // "\n<<"
        }
        if dyn_c.dyn_min_bullets > 0 && counters[CounterIndex::Bullets.idx()] < dyn_c.dyn_min_bullets
        {
            return 8; // "\n* "
        }
        if dyn_c.dyn_min_placeholders > 0
            && counters[CounterIndex::Placeholders.idx()] < dyn_c.dyn_min_placeholders
        {
            return 9; // " [1]"
        }
        if dyn_c.dyn_min_highlights > 0
            && counters[CounterIndex::Highlights.idx()] < dyn_c.dyn_min_highlights
        {
            return 10; // " *1*"
        }

        let kw_bonus = i32::from(dyn_c.dyn_kw_hash > 0 && dyn_c.cur_word_hash == dyn_c.dyn_kw_hash);
        let eff_kw_have = dyn_c.kw_word_cnt + kw_bonus;
        let eff_kw_min = if dyn_c.dyn_kw_hash > 0 {
            dyn_c.dyn_kw_min
        } else {
            0
        };
        if can_drain_kw_toks && eff_kw_min > 0 && eff_kw_have < eff_kw_min {
            return EOS_RESCUE_DYN_KW_ROW;
        }

        if eff_pps && counters[CounterIndex::PpsCount.idx()] + pps_bonus <= 0 {
            return if eff_ban_upper && !eff_ban_lower { 5 } else { 4 };
        }
        if eff_ps
            && !eff_pps
            && (counters[CounterIndex::Postscripts.idx()]
                + counters[CounterIndex::PsCount.idx()]
                + counters[CounterIndex::PpsCount.idx()]
                + ps_bonus
                + pps_bonus)
                <= 0
        {
            return if eff_ban_upper && !eff_ban_lower { 3 } else { 2 };
        }

        // Check whether ONLY a closing double-quote remains before stop is legal:
        let eff_min_w = constraints
            .min_words_before_stop
            .unwrap_or(0)
            .max(dyn_c.dyn_min_words);
        let eff_min_s = constraints
            .min_sentences_before_stop
            .unwrap_or(0)
            .max(dyn_c.dyn_min_sentences);
        let let_idx = dyn_c.dyn_let_idx.clamp(0, 25);
        let eff_let_min = if (dyn_c.dyn_ban_letter_mask & (1 << let_idx)) != 0 {
            0
        } else {
            dyn_c.dyn_let_min
        };
        let s_bonus = self.layout_stop_sentence_bonus[layout_state as usize];
        let kw_unsat = constraints
            .min_keyword_counts_before_stop
            .iter()
            .enumerate()
            .any(|(k, &mk)| kw_counters.get(k).copied().unwrap_or(0) < mk);
        let other_unsat = (eff_min_w > 0 && counters[CounterIndex::Words.idx()] < eff_min_w)
            || (eff_min_s > 0 && counters[CounterIndex::Sentences.idx()] + s_bonus < eff_min_s)
            || (dyn_c.dyn_min_paragraphs > 0
                && counters[CounterIndex::Paragraphs.idx()] < dyn_c.dyn_min_paragraphs)
            || (dyn_c.dyn_star_paragraphs > 0
                && (counters[CounterIndex::StarDividers.idx()] + has_txt_star
                    < dyn_c.dyn_star_paragraphs
                    || has_txt_star == 0))
            || (dyn_c.dyn_min_cap_words > 0
                && counters[CounterIndex::CapWords.idx()] + cap_bonus < dyn_c.dyn_min_cap_words)
            || (eff_let_min > 0 && dyn_c.c_letter < eff_let_min)
            || (eff_kw_min > 0 && eff_kw_have < eff_kw_min)
            || (eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] != 1)
            || kw_unsat;

        let quotes = counters[CounterIndex::Quotes.idx()];
        let need_close_quote = (eff_closed_quotes && (quotes & 1) != 0)
            || (eff_wrap_quotes && (quotes < 2 || !last_nonws_q));
        if need_close_quote && !other_unsat {
            return 0; // "\""
        }
        -1
    }

    /// Evaluate the state-exact `[vocab_size]` mask combining static [`ConstraintSpec`] and prompt latches.
    #[must_use]
    pub fn evaluate_lane_constraint_mask_with_latches(
        &self,
        layout_state: i32,
        counters: &[i32; NUM_LAYOUT_COUNTERS],
        kw_counters: &[i32],
        constraints: &ConstraintSpec,
        dyn_c: &DynamicLaneConstraints,
    ) -> Vec<bool> {
        let vocab_size = self.tok_constraint_bits.len();
        if !dyn_c.in_assistant {
            return vec![true; vocab_size];
        }

        let lf = dyn_c.latch_flags;
        let eff_ban_commas = constraints.ban_commas || (lf & LATCH_BAN_COMMAS) != 0;
        let eff_ban_forbidden = constraints.ban_forbidden_chars;
        let eff_ban_upper = (lf & LATCH_BAN_ASCII_UPPER) != 0;
        let eff_ban_lower = (lf & LATCH_BAN_ASCII_LOWER) != 0;
        let eff_wrap_quotes = (lf & LATCH_WRAP_DOUBLE_QUOTES) != 0;
        let eff_closed_quotes = constraints.require_closed_quotes_on_stop;
        let eff_pps = (lf & LATCH_POSTSCRIPT_PPS) != 0;
        let eff_postscript =
            constraints.require_postscript_before_stop || (lf & LATCH_REQUIRE_POSTSCRIPT) != 0;
        let eff_json = (lf & LATCH_JSON_FORMAT) != 0;
        let eff_title = (lf & LATCH_TITLE_DOUBLE_ANGLE) != 0;
        let eff_two_resp = (lf & LATCH_TWO_RESPONSES) != 0;
        let star_para_mode = (lf & LATCH_STAR_PARAGRAPHS) != 0 && !eff_two_resp;
        let eff_star_p = if eff_two_resp {
            0
        } else {
            dyn_c.dyn_star_paragraphs
        };

        let eff_min_w = constraints
            .min_words_before_stop
            .unwrap_or(0)
            .max(dyn_c.dyn_min_words);
        let eff_max_w: Option<i32> = match (constraints.max_words, dyn_c.dyn_max_words > 0) {
            (Some(sm), true) => Some(sm.min(dyn_c.dyn_max_words).max(eff_min_w)),
            (Some(sm), false) => Some(sm.max(eff_min_w)),
            (None, true) => Some(dyn_c.dyn_max_words.max(eff_min_w)),
            (None, false) => None,
        };
        let eff_min_s = constraints
            .min_sentences_before_stop
            .unwrap_or(0)
            .max(dyn_c.dyn_min_sentences);
        let eff_max_s = if dyn_c.dyn_max_sentences > 0 {
            Some(dyn_c.dyn_max_sentences.max(eff_min_s))
        } else {
            None
        };
        let eff_min_p = dyn_c.dyn_min_paragraphs;
        let eff_max_p = if dyn_c.dyn_max_paragraphs > 0 {
            Some(dyn_c.dyn_max_paragraphs.max(eff_min_p))
        } else {
            None
        };
        let eff_min_b = dyn_c.dyn_min_bullets;
        let eff_max_b = if dyn_c.dyn_max_bullets > 0 {
            Some(dyn_c.dyn_max_bullets.max(eff_min_b))
        } else {
            None
        };
        let eff_min_hl = dyn_c.dyn_min_highlights;
        let eff_min_ph = dyn_c.dyn_min_placeholders;
        let eff_min_cap = dyn_c.dyn_min_cap_words;
        let eff_max_cap = if dyn_c.dyn_max_cap_words > 0 {
            Some(dyn_c.dyn_max_cap_words.max(eff_min_cap))
        } else {
            None
        };

        let let_idx = dyn_c.dyn_let_idx.clamp(0, 25);
        let eff_let_min = if (dyn_c.dyn_ban_letter_mask & (1 << let_idx)) != 0 {
            0
        } else {
            dyn_c.dyn_let_min
        };
        let eff_let_max = if dyn_c.dyn_let_max > 0 {
            Some(dyn_c.dyn_let_max.max(eff_let_min))
        } else {
            None
        };

        let kw_hash = dyn_c.dyn_kw_hash;
        let kw_bonus = i32::from(kw_hash > 0 && dyn_c.cur_word_hash == kw_hash);
        let eff_kw_min = if kw_hash > 0 { dyn_c.dyn_kw_min } else { 0 };
        let eff_kw_max = if kw_hash > 0 && dyn_c.dyn_kw_max > 0 {
            Some(dyn_c.dyn_kw_max.max(eff_kw_min))
        } else {
            None
        };

        let s_idx = layout_state as usize;
        let st_idx = dyn_c.struct_state as usize;
        let a_idx = dyn_c.aux_state as usize;
        let j_idx = dyn_c.json_state as usize;
        let l_flags = self.layout_state_flags[s_idx];
        let st_flags = self.struct_state_flags[st_idx];
        let has_txt_star = i32::from((st_flags & STRUCT_FLAG_HAS_TEXT_SINCE_STAR) != 0);
        let ps_bonus = self.aux_stop_bonuses[a_idx * 4];
        let pps_bonus = self.aux_stop_bonuses[a_idx * 4 + 1];
        let cap_bonus = self.aux_stop_bonuses[a_idx * 4 + 2];
        let last_nonws_q = self.aux_stop_bonuses[a_idx * 4 + 3] != 0;

        let mut active_forbid_bits = 0i32;
        if eff_ban_commas {
            active_forbid_bits |= TOK_BIT_HAS_COMMA;
        }
        if eff_ban_forbidden {
            active_forbid_bits |= TOK_BIT_HAS_FORBIDDEN;
        }
        if eff_ban_upper {
            active_forbid_bits |= TOK_BIT_HAS_ASCII_UPPER;
        }
        if eff_ban_lower {
            active_forbid_bits |= TOK_BIT_HAS_ASCII_LOWER;
        }
        if eff_min_b > 0 || eff_max_b.is_some() {
            if (l_flags & LAYOUT_FLAG_AFTER_BULLET_SP) != 0 {
                active_forbid_bits |= TOK_BIT_STARTS_STAR_OR_NL;
            }
            if (l_flags & LAYOUT_FLAG_AT_BULLET_MARK) != 0 {
                active_forbid_bits |= TOK_BIT_SP_STAR_OR_NL;
            }
        }

        let quotes = counters[CounterIndex::Quotes.idx()];
        let cur_words = counters[CounterIndex::Words.idx()];
        let cur_sents = counters[CounterIndex::Sentences.idx()];
        let cur_paras = counters[CounterIndex::Paragraphs.idx()];
        let cur_bullets = counters[CounterIndex::Bullets.idx()];
        let cur_star_divs = counters[CounterIndex::StarDividers.idx()];
        let cur_caps = counters[CounterIndex::CapWords.idx()];

        let mut need_text_before_stop = false;
        if eff_pps && counters[CounterIndex::PpsCount.idx()] + pps_bonus <= 0 {
            need_text_before_stop = true;
        }
        if eff_postscript
            && !eff_pps
            && (counters[CounterIndex::Postscripts.idx()]
                + counters[CounterIndex::PsCount.idx()]
                + counters[CounterIndex::PpsCount.idx()]
                + ps_bonus
                + pps_bonus)
                <= 0
        {
            need_text_before_stop = true;
        }
        if eff_min_w > 0 && cur_words < eff_min_w {
            need_text_before_stop = true;
        }
        if eff_min_s > 0 && cur_sents + self.layout_stop_sentence_bonus[s_idx] < eff_min_s {
            need_text_before_stop = true;
        }
        if eff_min_p > 0 && cur_paras < eff_min_p {
            need_text_before_stop = true;
        }
        if eff_star_p > 0 && (cur_star_divs + has_txt_star < eff_star_p || has_txt_star == 0) {
            need_text_before_stop = true;
        }
        if eff_min_b > 0 && cur_bullets < eff_min_b {
            need_text_before_stop = true;
        }
        if eff_min_hl > 0 && counters[CounterIndex::Highlights.idx()] < eff_min_hl {
            need_text_before_stop = true;
        }
        if eff_min_ph > 0 && counters[CounterIndex::Placeholders.idx()] < eff_min_ph {
            need_text_before_stop = true;
        }
        if eff_min_cap > 0 && cur_caps + cap_bonus < eff_min_cap {
            need_text_before_stop = true;
        }
        if eff_let_min > 0 && dyn_c.c_letter < eff_let_min {
            need_text_before_stop = true;
        }
        if eff_kw_min > 0 && dyn_c.kw_word_cnt + kw_bonus < eff_kw_min {
            need_text_before_stop = true;
        }
        if eff_title && counters[CounterIndex::TitleAngles.idx()] < 1 {
            need_text_before_stop = true;
        }
        if eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] != 1 {
            need_text_before_stop = true;
        }
        for (k, &min_k) in constraints
            .min_keyword_counts_before_stop
            .iter()
            .enumerate()
        {
            let have = kw_counters.get(k).copied().unwrap_or(0);
            if have < min_k {
                need_text_before_stop = true;
            }
        }

        let quote_unsat = (eff_closed_quotes && (quotes & 1) != 0)
            || (eff_wrap_quotes && (quotes < 2 || !last_nonws_q));
        let json_unsat = eff_json && self.json_valid_stop[j_idx] == 0;
        let block_stop = need_text_before_stop || quote_unsat || json_unsat;

        // Sentence upper-bound & lower-bound deadlock guards:
        if let Some(max_s) = eff_max_s {
            let cur_open_s = i32::from((l_flags & LAYOUT_FLAG_OPEN_SENT) != 0);
            if cur_open_s == 1 && cur_sents + 1 >= max_s && cur_words < eff_min_w {
                active_forbid_bits |= TOK_BIT_HAS_SENT_PUNCT;
                if (l_flags & LAYOUT_FLAG_IN_WORD) == 0 {
                    active_forbid_bits |= TOK_BIT_SYM_SPAM;
                }
            }
            if cur_sents >= max_s && !block_stop && !eff_json {
                active_forbid_bits |= TOK_BIT_NON_WS_CONTENT;
            }
        }
        if block_stop || eff_max_s.is_some() {
            active_forbid_bits |= TOK_BIT_EMOJI_OR_SUPERSCRIPT;
        }

        // Block empty leading/interior `***` (`has_txt_star == 0`) and extra `***` dividers:
        let forbid_triple_star =
            star_para_mode && (has_txt_star == 0 || (eff_star_p > 0 && cur_star_divs >= eff_star_p - 1));
        if forbid_triple_star {
            active_forbid_bits |= TOK_BIT_HAS_3STARS;
            if (st_flags & STRUCT_FLAG_STAR_RUN_EQ1) != 0 {
                active_forbid_bits |= TOK_BIT_LEAD_2STARS;
            }
            if (st_flags & (STRUCT_FLAG_STAR_RUN_EQ2 | STRUCT_FLAG_STAR_RUN_GE3)) != 0 {
                active_forbid_bits |= TOK_BIT_LEAD_1STAR;
            }
        }

        if block_stop {
            active_forbid_bits |= TOK_BIT_IS_STOP;
        }
        if dyn_c.block_glued_digit_after_drain {
            active_forbid_bits |= TOK_BIT_GLUED_DIGIT;
        }

        let ban_second_sep = eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] >= 1;
        let ban_extra_star_div =
            eff_star_p > 0 && cur_star_divs >= eff_star_p - 1 && has_txt_star != 0;
        let guard_json = eff_json && dyn_c.json_state != self.json_invalid_state;
        let has_forbid_words = dyn_c.forbid_hashes.iter().any(|&h| h > 0);
        let ban_letter_mask = dyn_c.dyn_ban_letter_mask;
        let enforce_max_s = eff_max_s.filter(|&ms| !need_text_before_stop || cur_sents < ms);
        let enforce_max_p = eff_max_p.filter(|&mp| !need_text_before_stop || cur_paras < mp);

        let need_let = eff_let_min > 0 && dyn_c.c_letter < eff_let_min && !eff_json;
        let rem_let = eff_let_min - dyn_c.c_letter;
        let tight_let_w = eff_max_w.is_some_and(|mw| mw - cur_words <= rem_let * 2 + 4);
        let steer_let = need_let
            && (dyn_c.eos_nudged
                || tight_let_w
                || (eff_let_min >= 15 && (cur_words & 1) == 1)
                || (cur_words >= 8 && (cur_words & 3) == 3));

        let need_cap =
            eff_min_cap > 0 && cur_caps + cap_bonus < eff_min_cap && !eff_ban_upper && !eff_json;
        let steer_cap_start =
            need_cap && (dyn_c.eos_nudged || (cur_words >= 6 && (cur_words & 3) == 2));
        let steer_cap_cont = need_cap
            && cap_bonus > 0
            && (dyn_c.eos_nudged || (cur_words >= 6 && (cur_words & 3) == 3));
        let steer_kw_eos =
            eff_kw_min > 0 && dyn_c.kw_word_cnt + kw_bonus < eff_kw_min && dyn_c.eos_nudged && !eff_json;

        let has_dyn_tok_checks = eff_max_w.is_some()
            || enforce_max_s.is_some()
            || enforce_max_p.is_some()
            || eff_max_b.is_some()
            || eff_max_cap.is_some()
            || eff_let_max.is_some()
            || eff_kw_max.is_some()
            || ban_second_sep
            || ban_extra_star_div
            || forbid_triple_star
            || guard_json
            || ban_letter_mask != 0
            || has_forbid_words
            || steer_let
            || steer_cap_start
            || steer_cap_cont
            || steer_kw_eos;

        if active_forbid_bits == 0 && !has_dyn_tok_checks {
            return vec![true; vocab_size];
        }

        let cur_wh = i64::from(dyn_c.cur_word_hash);
        let let_row_off = (let_idx as usize) * vocab_size;
        let mut out = vec![true; vocab_size];
        for (tid, out_allow) in out.iter_mut().enumerate() {
            let tbits = self.tok_constraint_bits[tid];
            if (tbits & active_forbid_bits) != 0 {
                *out_allow = false;
                continue;
            }
            if !has_dyn_tok_checks {
                continue;
            }
            let ic_base = tid * NUM_IFEVAL_TOK_COLS;
            if ban_letter_mask != 0 && (self.tok_ifeval_cls[ic_base + 4] & ban_letter_mask) != 0 {
                *out_allow = false;
                continue;
            }
            if let Some(max_l) = eff_let_max {
                let lc = i32::from(self.token_letter_counts[let_row_off + tid]);
                if lc > 0 && dyn_c.c_letter + lc > max_l {
                    *out_allow = false;
                    continue;
                }
            }
            if has_forbid_words || eff_kw_max.is_some() {
                let packed_la = self.tok_ifeval_cls[ic_base + 5];
                let lmul = i64::from(packed_la & 0x7FFF);
                let ladd = i64::from((packed_la >> 15) & 0x7FFF);
                let thash = (self.tok_ifeval_cls[ic_base + 1] >> 15) & 0x7FFF;
                let starts_a = (tbits & TOK_BIT_STARTS_ALPHA) != 0;
                let h1 = if starts_a && cur_wh > 0 {
                    ((cur_wh * lmul + ladd) % WORD_HASH_MOD) as i32
                } else {
                    ladd as i32
                };
                if has_forbid_words && (ladd != 0 || thash != 0) {
                    let mut hit_fw = false;
                    for &fh in &dyn_c.forbid_hashes {
                        if fh > 0 && (fh == h1 || (thash > 0 && fh == thash)) {
                            hit_fw = true;
                            break;
                        }
                    }
                    if hit_fw {
                        *out_allow = false;
                        continue;
                    }
                }
                if let Some(max_kw) = eff_kw_max {
                    if (tbits & TOK_BIT_IS_STOP) == 0 {
                        let term_prev = i32::from(!starts_a && dyn_c.cur_word_hash == kw_hash);
                        let hit_h1 = i32::from(ladd != 0 && h1 == kw_hash);
                        let hit_th = i32::from(thash > 0 && thash == kw_hash);
                        let add_kw = term_prev + hit_h1 + hit_th;
                        if add_kw > 0 && dyn_c.kw_word_cnt + add_kw > max_kw {
                            *out_allow = false;
                            continue;
                        }
                    }
                }
            }

            let l_cls = self.tok_layout_class[tid] as usize;
            let l_idx = s_idx * self.num_layout_classes + l_cls;
            let l_base = l_idx * BASE_LAYOUT_COUNTERS;
            if let Some(max_w) = eff_max_w {
                let w_delta = self.layout_deltas[l_base + CounterIndex::Words.idx()];
                if w_delta > 0 && cur_words + w_delta > max_w {
                    *out_allow = false;
                    continue;
                }
            }
            if let Some(max_s) = enforce_max_s {
                let s_delta = self.layout_deltas[l_base + CounterIndex::Sentences.idx()];
                let nxt_ls = self.layout_next_state[l_idx] as usize;
                let nxt_open =
                    i32::from((self.layout_state_flags[nxt_ls] & LAYOUT_FLAG_OPEN_SENT) != 0);
                if (s_delta > 0 || nxt_open > 0) && cur_sents + s_delta + nxt_open > max_s {
                    *out_allow = false;
                    continue;
                }
            }
            if let Some(max_p) = enforce_max_p {
                let p_delta = self.layout_deltas[l_base + CounterIndex::Paragraphs.idx()];
                if p_delta > 0 && cur_paras + p_delta > max_p {
                    *out_allow = false;
                    continue;
                }
            }
            if let Some(max_b) = eff_max_b {
                let b_delta = self.layout_deltas[l_base + CounterIndex::Bullets.idx()];
                if b_delta > 0 && cur_bullets + b_delta > max_b {
                    *out_allow = false;
                    continue;
                }
            }
            if let Some(max_cap) = eff_max_cap {
                if (tbits & TOK_BIT_IS_STOP) == 0 {
                    let a_cls = ((self.tok_ifeval_cls[ic_base] >> 15) & 0x7FFF) as usize;
                    let a_tr = a_idx * self.num_aux_classes + a_cls;
                    let c_delta = self.aux_deltas[a_tr * NUM_AUX_COUNTERS + 3];
                    let nxt_a = self.aux_next_state[a_tr] as usize;
                    let nxt_cb = self.aux_stop_bonuses[nxt_a * 4 + 2];
                    if (c_delta > 0 || nxt_cb > cap_bonus) && cur_caps + c_delta + nxt_cb > max_cap
                    {
                        *out_allow = false;
                        continue;
                    }
                }
            }
            if ban_second_sep || ban_extra_star_div || forbid_triple_star {
                let st_cls = (self.tok_ifeval_cls[ic_base] & 0x7FFF) as usize;
                let st_tr = st_idx * self.num_struct_classes + st_cls;
                let sd_base = st_tr * NUM_STRUCT_COUNTERS;
                if ban_second_sep && self.struct_deltas[sd_base + 2] > 0 {
                    *out_allow = false;
                    continue;
                }
                if ban_extra_star_div || forbid_triple_star {
                    let d_star = self.struct_deltas[sd_base + 3];
                    let nxt_st = self.struct_next_state[st_tr] as usize;
                    let nxt_ge3 =
                        (self.struct_state_flags[nxt_st] & STRUCT_FLAG_STAR_RUN_GE3) != 0;
                    if (ban_extra_star_div && d_star > 0) || nxt_ge3 {
                        *out_allow = false;
                        continue;
                    }
                }
            }
            if guard_json && (tbits & TOK_BIT_IS_STOP) == 0 {
                let j_cls = (self.tok_ifeval_cls[ic_base + 1] & 0x7FFF) as usize;
                let nxt_j = self.json_next_state[j_idx * self.num_json_classes + j_cls];
                if nxt_j == self.json_invalid_state {
                    *out_allow = false;
                }
            }
        }

        // Deadlock-immune cadence steering for lower-bound letter, ALL-CAPS word, & keyword counts:
        let in_w_now = (l_flags & LAYOUT_FLAG_IN_WORD) != 0;
        if steer_let {
            let mut cand = out.clone();
            let mut any_ok = false;
            for (tid, c_allow) in cand.iter_mut().enumerate() {
                if !*c_allow {
                    continue;
                }
                let l_cls = self.tok_layout_class[tid] as usize;
                let w_delta = self.layout_deltas
                    [(s_idx * self.num_layout_classes + l_cls) * BASE_LAYOUT_COUNTERS];
                let has_l = self.token_letter_counts[let_row_off + tid] > 0;
                if (w_delta > 0 && !has_l) || (dyn_c.eos_nudged && !in_w_now && !has_l) {
                    *c_allow = false;
                } else {
                    any_ok = true;
                }
            }
            if any_ok {
                out = cand;
            }
        }
        if steer_cap_start || steer_cap_cont {
            let mut cand = out.clone();
            let mut any_ok = false;
            for (tid, c_allow) in cand.iter_mut().enumerate() {
                if !*c_allow {
                    continue;
                }
                let tbits = self.tok_constraint_bits[tid];
                let l_cls = self.tok_layout_class[tid] as usize;
                let w_delta = self.layout_deltas
                    [(s_idx * self.num_layout_classes + l_cls) * BASE_LAYOUT_COUNTERS];
                let pure_up =
                    (tbits & TOK_BIT_HAS_ASCII_UPPER) != 0 && (tbits & TOK_BIT_HAS_ASCII_LOWER) == 0;
                let no_low = (tbits & TOK_BIT_HAS_ASCII_LOWER) == 0;
                let bad_start = steer_cap_start
                    && ((w_delta > 0 && !pure_up)
                        || (dyn_c.eos_nudged && !in_w_now && cap_bonus == 0 && !pure_up));
                let bad_cont = steer_cap_cont && !no_low;
                if bad_start || bad_cont {
                    *c_allow = false;
                } else {
                    any_ok = true;
                }
            }
            if any_ok {
                out = cand;
            }
        }
        if steer_kw_eos {
            let mut cand = out.clone();
            let mut any_ok = false;
            for (tid, c_allow) in cand.iter_mut().enumerate() {
                if !*c_allow {
                    continue;
                }
                let tbits = self.tok_constraint_bits[tid];
                let ic_base = tid * NUM_IFEVAL_TOK_COLS;
                let ladd = (self.tok_ifeval_cls[ic_base + 5] >> 15) & 0x7FFF;
                let thash = (self.tok_ifeval_cls[ic_base + 1] >> 15) & 0x7FFF;
                let starts_a = (tbits & TOK_BIT_STARTS_ALPHA) != 0;
                if ladd == kw_hash && thash == 0 && (!starts_a || !in_w_now) {
                    any_ok = true;
                } else {
                    *c_allow = false;
                }
            }
            if any_ok {
                out = cand;
            }
        }

        out
    }
}
