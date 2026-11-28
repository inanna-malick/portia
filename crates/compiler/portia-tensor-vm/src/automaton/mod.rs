//! Synchronous Mealy Counter, Prompt Rule-Latch, & Constraint DFA Compiler (`tensor_vm::automaton`).
//!
//! Compiles byte-exact `IFEval` structural counters (`words`, `sentences`, `paragraphs` across
//! `\n\n` & `***`, `bullets`, `commas`, `double_quotes`, `postscripts`, `forbidden_chars`,
//! `stops`, `highlights` `*...*`, `title_angles` `<<...>>`, `six_star_seps` `******`,
//! `star_dividers` `***`, `ps_count`, `pps_count`, `placeholders` `[...]`, and `cap_words`),
//! JSON container/fence balance (`json_format`), assistant-turn boundary headers
//! (`<|im_start|>assistant\n`, `</think>\n\n`, `Assistant:`), prompt integer parsing, and
//! Aho-Corasick prompt rule-latch + multi-keyword automata into compact `.safetensors` tables.

mod layout_and_kw;
mod prompt_latch;
mod structure_and_turn;
mod tables;

pub(crate) use prompt_latch::{BBH_RULE_BOOLEAN_BIT, BBH_RULE_DYCK_BIT};
pub use tables::compile_mealy_automaton;

use serde::{Deserialize, Serialize};

/// Core layout counter lanes updated by `layout_deltas`.
pub const BASE_LAYOUT_COUNTERS: usize = 9;
/// Structural counter lanes updated by `struct_deltas` (`Highlights`, `TitleAngles`, `SixStarSeps`, `StarDividers`).
pub const NUM_STRUCT_COUNTERS: usize = 4;
/// Auxiliary structural counter lanes updated by `aux_deltas` (`PsCount`, `PpsCount`, `Placeholders`, `CapWords`).
pub const NUM_AUX_COUNTERS: usize = 4;
/// Total layout counter lanes exposed in `[Batch, 17]` `counters`.
pub const NUM_LAYOUT_COUNTERS: usize =
    BASE_LAYOUT_COUNTERS + NUM_STRUCT_COUNTERS + NUM_AUX_COUNTERS;
/// Per-token IFEval equivalence-class & word-hash columns stored in `tok_ifeval_cls` (`[VocabSize, 6]`).
pub const NUM_IFEVAL_TOK_COLS: usize = 6;
/// Total compiled prompt-phase rule-latch channels packed into `prompt_latch_rule_hits` bitmasks.
pub const NUM_PROMPT_RULES: usize = 31;
/// Number of precompiled step-0 / EOS-rescue emission rows in `ifeval_emit_prefixes`.
pub const NUM_IFEVAL_EMIT_ROWS: usize = 12;
/// 15-bit prime modulus for BPE-homomorphic case-folded alphabetic word hashing (`< 32_768`).
pub const WORD_HASH_MOD: i64 = 32_749;
/// Maximum per-lane prompt-captured forbidden word hashes.
pub const MAX_FORBID_WORDS: usize = 8;

/// Token-level static constraint bitflags packed into `tok_constraint_bits[v]`.
pub const TOK_BIT_HAS_COMMA: i32 = 1 << 0;
pub const TOK_BIT_HAS_FORBIDDEN: i32 = 1 << 1;
pub const TOK_BIT_IS_STOP: i32 = 1 << 2;
pub const TOK_BIT_HAS_ASCII_UPPER: i32 = 1 << 3;
pub const TOK_BIT_HAS_ASCII_LOWER: i32 = 1 << 4;
pub const TOK_BIT_GLUED_DIGIT: i32 = 1 << 5;
pub const TOK_BIT_STARTS_STAR_OR_NL: i32 = 1 << 6;
pub const TOK_BIT_HAS_SENT_PUNCT: i32 = 1 << 7;
pub const TOK_BIT_STARTS_ALPHA: i32 = 1 << 8;
pub const TOK_BIT_ENDS_ALPHA: i32 = 1 << 9;
pub const TOK_BIT_HAS_QUOTE: i32 = 1 << 10;
pub const TOK_BIT_PROMPT_CLAUSE_END: i32 = 1 << 11;
pub const TOK_BIT_SP_STAR_OR_NL: i32 = 1 << 12;

/// State flags on `layout_state_flags[s]`.
pub const LAYOUT_FLAG_OPEN_SENT: i32 = 1 << 0;
pub const LAYOUT_FLAG_AFTER_BULLET_SP: i32 = 1 << 1;
pub const LAYOUT_FLAG_AT_BULLET_MARK: i32 = 1 << 2;

/// State flags on `struct_state_flags[s]`.
pub const STRUCT_FLAG_HAS_TEXT_SINCE_STAR: i32 = 1 << 0;
pub const STRUCT_FLAG_STAR_RUN_GE3: i32 = 1 << 1;

/// Per-lane boolean rule-latch bitflags set during prompt prefill (`in_assistant == 0`).
pub const LATCH_BAN_COMMAS: i32 = 1 << 0;
pub const LATCH_BAN_ASCII_UPPER: i32 = 1 << 1;
pub const LATCH_BAN_ASCII_LOWER: i32 = 1 << 2;
pub const LATCH_WRAP_DOUBLE_QUOTES: i32 = 1 << 3;
pub const LATCH_REQUIRE_POSTSCRIPT: i32 = 1 << 4;
pub const LATCH_JSON_FORMAT: i32 = 1 << 5;
pub const LATCH_TITLE_DOUBLE_ANGLE: i32 = 1 << 6;
pub const LATCH_TWO_RESPONSES: i32 = 1 << 7;
pub const LATCH_POSTSCRIPT_PPS: i32 = 1 << 8;
pub const LATCH_STAR_PARAGRAPHS: i32 = 1 << 9;
pub const LATCH_NL_PARAGRAPHS_EXACT: i32 = 1 << 10;

/// Turn-boundary Mealy event codes emitted by `turn_events`.
pub const TURN_EVT_NONE: i32 = 0;
pub const TURN_EVT_ENTER_ASST: i32 = 1;
pub const TURN_EVT_KEEP_START: i32 = 2;
pub const TURN_EVT_ENTER_THINK: i32 = 3;

/// Turn-state bitflags in `turn_state_flags[s]`.
pub const TURN_FLAG_IN_ASSISTANT: i32 = 1 << 0;
pub const TURN_FLAG_IN_PROMPT: i32 = 1 << 1;

/// Named indices into the `[Batch, 17]` layout counter register file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum CounterIndex {
    Words = 0,
    Sentences = 1,
    Paragraphs = 2,
    Bullets = 3,
    Commas = 4,
    Quotes = 5,
    Postscripts = 6,
    ForbiddenChars = 7,
    Stops = 8,
    Highlights = 9,
    TitleAngles = 10,
    SixStarSeps = 11,
    StarDividers = 12,
    PsCount = 13,
    PpsCount = 14,
    Placeholders = 15,
    CapWords = 16,
}

impl CounterIndex {
    #[inline]
    #[must_use]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

/// Prompt-phase rule hit bit positions inside `prompt_latch_rule_hits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum PromptRuleId {
    NoComma = 0,
    LowercaseEnglish = 1,
    UppercaseEnglish = 2,
    WrapDoubleQuotes = 3,
    Postscript = 4,
    PostscriptPps = 5,
    JsonFormat = 6,
    TitleDoubleAngle = 7,
    TwoResponses = 8,
    StarParagraphsMarker = 9,
    ExactNlParagraphsMarker = 10,
    CapWordClause = 11,
    ForbidWordCue = 12,
    BanLetterCue = 13,
    CmpGe = 14,
    CmpGt = 15,
    CmpLt = 16,
    CmpLe = 17,
    CmpExact = 18,
    UnitWord = 19,
    UnitSentence = 20,
    UnitParagraph = 21,
    UnitSection = 22,
    UnitBullet = 23,
    UnitHighlight = 24,
    UnitPlaceholder = 25,
    UnitTime = 26,
    PostGeWord = 27,
    PostLeWord = 28,
    PostLeSentence = 29,
    HighlightVerb = 30,
}

impl PromptRuleId {
    #[inline]
    #[must_use]
    pub const fn bit(self) -> i32 {
        1i32 << (self as usize)
    }
}

/// Declarative specification of keywords and forbidden bytes tracked by the Mealy automaton.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MealyAutomatonSpec {
    /// Substring keywords tracked via an Aho-Corasick byte Mealy automaton across BPE splits.
    pub keywords: Vec<String>,
    /// Case-fold ASCII letters (`A-Z -> a-z`) before matching `keywords`.
    pub keywords_case_insensitive: bool,
    /// Explicit forbidden UTF-8 strings/characters (single-byte characters set `ForbiddenChars`).
    pub forbidden_bytes: Vec<u8>,
}

/// Declarative decoding constraints compiled into state-exact `[Batch, VocabSize]` masks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintSpec {
    pub ban_commas: bool,
    pub ban_forbidden_chars: bool,
    pub require_closed_quotes_on_stop: bool,
    pub require_postscript_before_stop: bool,
    pub min_words_before_stop: Option<i32>,
    pub max_words: Option<i32>,
    pub min_sentences_before_stop: Option<i32>,
    /// Per-keyword minimum hit counts required before any stop token is permitted.
    pub min_keyword_counts_before_stop: Vec<i32>,
}

/// Per-lane dynamic state & prompt-latched constraints evaluated alongside [`ConstraintSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DynamicLaneConstraints {
    pub in_assistant: bool,
    pub struct_state: i32,
    pub aux_state: i32,
    pub block_glued_digit_after_drain: bool,
    pub json_state: i32,
    pub latch_flags: i32,
    pub dyn_min_words: i32,
    pub dyn_max_words: i32,
    pub dyn_min_sentences: i32,
    pub dyn_max_sentences: i32,
    pub dyn_min_paragraphs: i32,
    pub dyn_max_paragraphs: i32,
    pub dyn_star_paragraphs: i32,
    pub dyn_min_bullets: i32,
    pub dyn_max_bullets: i32,
    pub dyn_min_highlights: i32,
    pub dyn_min_placeholders: i32,
    pub dyn_min_cap_words: i32,
    pub dyn_max_cap_words: i32,
    pub dyn_ban_letter_mask: i32,
    pub cur_word_hash: i32,
    pub forbid_hashes: [i32; MAX_FORBID_WORDS],
}

impl Default for DynamicLaneConstraints {
    fn default() -> Self {
        Self {
            in_assistant: true,
            struct_state: 0,
            aux_state: 0,
            block_glued_digit_after_drain: false,
            json_state: 0,
            latch_flags: 0,
            dyn_min_words: 0,
            dyn_max_words: 0,
            dyn_min_sentences: 0,
            dyn_max_sentences: 0,
            dyn_min_paragraphs: 0,
            dyn_max_paragraphs: 0,
            dyn_star_paragraphs: 0,
            dyn_min_bullets: 0,
            dyn_max_bullets: 0,
            dyn_min_highlights: 0,
            dyn_min_placeholders: 0,
            dyn_min_cap_words: 0,
            dyn_max_cap_words: 0,
            dyn_ban_letter_mask: 0,
            cur_word_hash: 0,
            forbid_hashes: [0; MAX_FORBID_WORDS],
        }
    }
}

/// Token-to-equivalence-class vectors injected into `lexer_table`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MealyTokenClassAssignment {
    pub tok_layout_class: Vec<i32>,
    pub tok_kw_class: Vec<i32>,
}

/// Compiled Mealy transition, counter-delta, prompt-latch, and constraint tables stored in `.safetensors`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledMealyTables {
    pub num_layout_states: usize,
    pub num_layout_classes: usize,
    /// `[num_layout_states, num_layout_classes]` `i32`.
    pub layout_next_state: Vec<i32>,
    /// `[num_layout_states, num_layout_classes, BASE_LAYOUT_COUNTERS]` `i32`.
    pub layout_deltas: Vec<i32>,
    /// `[num_layout_states]` `i32`: `1` iff transitioning to `Stop` from this state flushes +1 sentence.
    pub layout_stop_sentence_bonus: Vec<i32>,
    /// `[num_layout_states]` `i32`: `LAYOUT_FLAG_*` bitmask.
    pub layout_state_flags: Vec<i32>,

    pub num_kw_states: usize,
    pub num_kw_classes: usize,
    pub num_keywords: usize,
    /// `[num_kw_states, num_kw_classes]` `i32`.
    pub kw_next_state: Vec<i32>,
    /// `[num_kw_states, num_kw_classes, max(num_keywords, 1)]` `i32`.
    pub kw_deltas: Vec<i32>,

    pub num_struct_states: usize,
    pub num_struct_classes: usize,
    /// `[num_struct_states, num_struct_classes]` `i32`.
    pub struct_next_state: Vec<i32>,
    /// `[num_struct_states, num_struct_classes, NUM_STRUCT_COUNTERS]` `i32`.
    pub struct_deltas: Vec<i32>,
    /// `[num_struct_states]` `i32`: `STRUCT_FLAG_*` bitmask.
    pub struct_state_flags: Vec<i32>,

    pub num_aux_states: usize,
    pub num_aux_classes: usize,
    /// `[num_aux_states, num_aux_classes]` `i32`.
    pub aux_next_state: Vec<i32>,
    /// `[num_aux_states, num_aux_classes, NUM_AUX_COUNTERS]` `i32`.
    pub aux_deltas: Vec<i32>,
    /// `[num_aux_states, 3]` `i32` (`[ps_stop_bonus, pps_stop_bonus, cap_word_stop_bonus]`).
    pub aux_stop_bonuses: Vec<i32>,

    pub num_json_states: usize,
    pub num_json_classes: usize,
    pub json_invalid_state: i32,
    /// `[num_json_states, num_json_classes]` `i32`.
    pub json_next_state: Vec<i32>,
    /// `[num_json_states]` `i32` (`1` iff balanced & closed root JSON / fenced JSON).
    pub json_valid_stop: Vec<i32>,

    pub num_turn_states: usize,
    pub num_turn_classes: usize,
    pub turn_asst_after_imstart_state: i32,
    pub turn_asst_locked_state: i32,
    /// `[num_turn_states, num_turn_classes]` `i32`.
    pub turn_next_state: Vec<i32>,
    /// `[num_turn_states, num_turn_classes]` `i32` (`TURN_EVT_*`).
    pub turn_events: Vec<i32>,
    /// `[num_turn_states]` `i32` (`TURN_FLAG_*`).
    pub turn_state_flags: Vec<i32>,

    pub num_prompt_int_states: usize,
    pub num_prompt_int_classes: usize,
    /// `[num_prompt_int_states, num_prompt_int_classes, 5]` `i32` (`[next_st, d_mul, d_add, lp_mul, lp_set]`).
    pub prompt_int_act: Vec<i32>,

    pub num_prompt_latch_states: usize,
    pub num_prompt_latch_classes: usize,
    pub num_prompt_latch_rules: usize,
    /// `[num_prompt_latch_states, num_prompt_latch_classes]` `i32`.
    pub prompt_latch_next_state: Vec<i32>,
    /// `[num_prompt_latch_states, num_prompt_latch_classes]` `i32` bitmask over [`PromptRuleId`].
    pub prompt_latch_rule_hits: Vec<i32>,

    /// `[NUM_IFEVAL_EMIT_ROWS, EMIT_ROW_WIDTH]` `i32`.
    pub ifeval_emit_prefixes: Vec<i32>,

    /// `[vocab_size]` `i32` static bitmask (`TOK_BIT_*`).
    pub tok_constraint_bits: Vec<i32>,
    pub tok_layout_class: Vec<i32>,
    pub tok_kw_class: Vec<i32>,
    /// `[vocab_size, NUM_IFEVAL_TOK_COLS]` `i32`.
    pub tok_ifeval_cls: Vec<i32>,
}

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

    /// Select an EOS-rescue suffix/separator row (`0..NUM_IFEVAL_EMIT_ROWS`) when the host model
    /// greedily attempts `<|im_end|>` while an injectible structural latch is still unsatisfied.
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
            || (eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] != 1)
            || kw_unsat;

        let quotes = counters[CounterIndex::Quotes.idx()];
        let need_close_quote =
            (eff_closed_quotes && (quotes & 1) != 0) || (eff_wrap_quotes && (quotes < 2 || !last_nonws_q));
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

        let quote_unsat =
            (eff_closed_quotes && (quotes & 1) != 0) || (eff_wrap_quotes && (quotes < 2 || !last_nonws_q));
        let json_unsat = eff_json && self.json_valid_stop[j_idx] == 0;
        let block_stop = need_text_before_stop || quote_unsat || json_unsat;

        // If inside the final allowed sentence while `cur_words < eff_min_w`, prevent premature `.`/`!`/`?`:
        if let Some(max_s) = eff_max_s {
            let cur_open_s = i32::from((l_flags & LAYOUT_FLAG_OPEN_SENT) != 0);
            if cur_open_s == 1 && cur_sents + 1 >= max_s && cur_words < eff_min_w {
                active_forbid_bits |= TOK_BIT_HAS_SENT_PUNCT;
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

        let has_dyn_tok_checks = eff_max_w.is_some()
            || enforce_max_s.is_some()
            || enforce_max_p.is_some()
            || eff_max_b.is_some()
            || eff_max_cap.is_some()
            || ban_second_sep
            || ban_extra_star_div
            || guard_json
            || ban_letter_mask != 0
            || has_forbid_words;

        if active_forbid_bits == 0 && !has_dyn_tok_checks {
            return vec![true; vocab_size];
        }

        let cur_wh = i64::from(dyn_c.cur_word_hash);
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
            if has_forbid_words {
                let packed_la = self.tok_ifeval_cls[ic_base + 5];
                let lmul = i64::from(packed_la & 0x7FFF);
                let ladd = i64::from((packed_la >> 15) & 0x7FFF);
                let thash = (self.tok_ifeval_cls[ic_base + 1] >> 15) & 0x7FFF;
                if ladd != 0 || thash != 0 {
                    let h1 = if (tbits & TOK_BIT_STARTS_ALPHA) != 0 && cur_wh > 0 {
                        ((cur_wh * lmul + ladd) % WORD_HASH_MOD) as i32
                    } else {
                        ladd as i32
                    };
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
            if ban_second_sep || ban_extra_star_div {
                let st_cls = (self.tok_ifeval_cls[ic_base] & 0x7FFF) as usize;
                let st_tr = st_idx * self.num_struct_classes + st_cls;
                let sd_base = st_tr * NUM_STRUCT_COUNTERS;
                if ban_second_sep && self.struct_deltas[sd_base + 2] > 0 {
                    *out_allow = false;
                    continue;
                }
                if ban_extra_star_div {
                    let d_star = self.struct_deltas[sd_base + 3];
                    let nxt_st = self.struct_next_state[st_tr] as usize;
                    let nxt_ge3 =
                        (self.struct_state_flags[nxt_st] & STRUCT_FLAG_STAR_RUN_GE3) != 0;
                    if d_star > 0 || nxt_ge3 {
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
        out
    }
}
