//! Synchronous Mealy Counter, Prompt Rule-Latch, & Constraint DFA Compiler (`tensor_vm::automaton`).
//!
//! Compiles byte-exact `IFEval` structural counters (`words`, `sentences`, `paragraphs` across
//! `\n\n` & `***`, `bullets`, `commas`, `double_quotes`, `postscripts`, `forbidden_chars`,
//! `stops`, `highlights` `*...*`, `title_angles` `<<...>>`, and `six_star_seps` `******`),
//! JSON container/fence balance (`json_format`), assistant-turn boundary headers
//! (`<|im_start|>assistant\n`, `</think>\n\n`, `Assistant:`), prompt integer parsing, and
//! Aho-Corasick prompt rule-latch + multi-keyword automata into compact `.safetensors` tables.

mod layout_and_kw;
mod prompt_latch;
mod structure_and_turn;
mod tables;

pub use tables::compile_mealy_automaton;

use serde::{Deserialize, Serialize};

/// Core layout counter lanes updated by `layout_deltas`.
pub const BASE_LAYOUT_COUNTERS: usize = 9;
/// Additional structural counter lanes updated by `struct_deltas` (`Highlights`, `TitleAngles`, `SixStarSeps`).
pub const NUM_STRUCT_COUNTERS: usize = 3;
/// Total layout counter lanes exposed in `[Batch, 12]` `counters`.
pub const NUM_LAYOUT_COUNTERS: usize = BASE_LAYOUT_COUNTERS + NUM_STRUCT_COUNTERS;
/// Per-token IFEval equivalence-class columns stored in `tok_ifeval_cls` (`[VocabSize, 5]`).
pub const NUM_IFEVAL_TOK_COLS: usize = 5;
/// Total compiled prompt-phase rule-latch channels packed into `prompt_latch_rule_hits` bitmasks.
pub const NUM_PROMPT_RULES: usize = 18;

/// Token-level static constraint bitflags packed into `tok_constraint_bits[v]`.
pub const TOK_BIT_HAS_COMMA: i32 = 1 << 0;
pub const TOK_BIT_HAS_FORBIDDEN: i32 = 1 << 1;
pub const TOK_BIT_IS_STOP: i32 = 1 << 2;
pub const TOK_BIT_HAS_ASCII_UPPER: i32 = 1 << 3;
pub const TOK_BIT_HAS_ASCII_LOWER: i32 = 1 << 4;
pub const TOK_BIT_GLUED_DIGIT: i32 = 1 << 5;

/// Per-lane boolean rule-latch bitflags set during prompt prefill (`in_assistant == 0`).
pub const LATCH_BAN_COMMAS: i32 = 1 << 0;
pub const LATCH_BAN_ASCII_UPPER: i32 = 1 << 1;
pub const LATCH_BAN_ASCII_LOWER: i32 = 1 << 2;
pub const LATCH_WRAP_DOUBLE_QUOTES: i32 = 1 << 3;
pub const LATCH_REQUIRE_POSTSCRIPT: i32 = 1 << 4;
pub const LATCH_JSON_FORMAT: i32 = 1 << 5;
pub const LATCH_TITLE_DOUBLE_ANGLE: i32 = 1 << 6;
pub const LATCH_TWO_RESPONSES: i32 = 1 << 7;

/// Turn-boundary Mealy event codes emitted by `turn_events`.
pub const TURN_EVT_NONE: i32 = 0;
pub const TURN_EVT_ENTER_ASST: i32 = 1;
pub const TURN_EVT_KEEP_START: i32 = 2;
pub const TURN_EVT_ENTER_THINK: i32 = 3;

/// Turn-state bitflags in `turn_state_flags[s]`.
pub const TURN_FLAG_IN_ASSISTANT: i32 = 1 << 0;
pub const TURN_FLAG_IN_PROMPT: i32 = 1 << 1;

/// Named indices into the `[Batch, 12]` layout counter register file.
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
    JsonFormat = 5,
    TitleDoubleAngle = 6,
    TwoResponses = 7,
    MinWords = 8,
    GtWords = 9,
    LtWords = 10,
    LeWords = 11,
    MinSentences = 12,
    GtSentences = 13,
    MinParagraphs = 14,
    MinBullets = 15,
    ExactBullets = 16,
    MinHighlights = 17,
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
    pub block_glued_digit_after_drain: bool,
    pub json_state: i32,
    pub latch_flags: i32,
    pub dyn_min_words: i32,
    pub dyn_max_words: i32,
    pub dyn_min_sentences: i32,
    pub dyn_min_paragraphs: i32,
    pub dyn_min_bullets: i32,
    pub dyn_max_bullets: i32,
    pub dyn_min_highlights: i32,
}

impl Default for DynamicLaneConstraints {
    fn default() -> Self {
        Self {
            in_assistant: true,
            struct_state: 0,
            block_glued_digit_after_drain: false,
            json_state: 0,
            latch_flags: 0,
            dyn_min_words: 0,
            dyn_max_words: 0,
            dyn_min_sentences: 0,
            dyn_min_paragraphs: 0,
            dyn_min_bullets: 0,
            dyn_max_bullets: 0,
            dyn_min_highlights: 0,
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
    /// `[num_struct_states, num_struct_classes, NUM_STRUCT_COUNTERS]` `i32` (`Highlights, TitleAngles, SixStarSeps`).
    pub struct_deltas: Vec<i32>,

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

    /// `[2, EMIT_ROW_WIDTH]` `i32`: row `0` = `"\""`, row `1` = `"{"`.
    pub ifeval_emit_prefixes: Vec<i32>,

    /// `[vocab_size]` `i32` static bitmask (`TOK_BIT_*`).
    pub tok_constraint_bits: Vec<i32>,
    pub tok_layout_class: Vec<i32>,
    pub tok_kw_class: Vec<i32>,
    /// `[vocab_size, NUM_IFEVAL_TOK_COLS]` `i32`: `[struct_cls, json_cls, turn_cls, prompt_int_cls, prompt_latch_cls]`.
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
        let eff_closed_quotes = constraints.require_closed_quotes_on_stop || eff_wrap_quotes;
        let eff_postscript =
            constraints.require_postscript_before_stop || (lf & LATCH_REQUIRE_POSTSCRIPT) != 0;
        let eff_json = (lf & LATCH_JSON_FORMAT) != 0;
        let eff_title = (lf & LATCH_TITLE_DOUBLE_ANGLE) != 0;
        let eff_two_resp = (lf & LATCH_TWO_RESPONSES) != 0;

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
        let eff_min_p = dyn_c.dyn_min_paragraphs;
        let eff_min_b = dyn_c.dyn_min_bullets;
        let eff_max_b = if dyn_c.dyn_max_bullets > 0 {
            Some(dyn_c.dyn_max_bullets.max(eff_min_b))
        } else {
            None
        };
        let eff_min_hl = dyn_c.dyn_min_highlights;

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

        let quotes = counters[CounterIndex::Quotes.idx()];
        let mut block_stop = false;
        if eff_closed_quotes && (quotes & 1) != 0 {
            block_stop = true;
        }
        if eff_wrap_quotes && quotes <= 0 {
            block_stop = true;
        }
        if eff_postscript && counters[CounterIndex::Postscripts.idx()] <= 0 {
            block_stop = true;
        }
        if eff_min_w > 0 && counters[CounterIndex::Words.idx()] < eff_min_w {
            block_stop = true;
        }
        if eff_min_s > 0 {
            let bonus = self.layout_stop_sentence_bonus[layout_state as usize];
            if counters[CounterIndex::Sentences.idx()] + bonus < eff_min_s {
                block_stop = true;
            }
        }
        if eff_min_p > 0 && counters[CounterIndex::Paragraphs.idx()] < eff_min_p {
            block_stop = true;
        }
        if eff_min_b > 0 && counters[CounterIndex::Bullets.idx()] < eff_min_b {
            block_stop = true;
        }
        if eff_min_hl > 0 && counters[CounterIndex::Highlights.idx()] < eff_min_hl {
            block_stop = true;
        }
        if eff_title && counters[CounterIndex::TitleAngles.idx()] < 1 {
            block_stop = true;
        }
        if eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] != 1 {
            block_stop = true;
        }
        if eff_json && self.json_valid_stop[dyn_c.json_state as usize] == 0 {
            block_stop = true;
        }
        for (k, &min_k) in constraints
            .min_keyword_counts_before_stop
            .iter()
            .enumerate()
        {
            let have = kw_counters.get(k).copied().unwrap_or(0);
            if have < min_k {
                block_stop = true;
            }
        }
        if block_stop {
            active_forbid_bits |= TOK_BIT_IS_STOP;
        }
        if dyn_c.block_glued_digit_after_drain {
            active_forbid_bits |= TOK_BIT_GLUED_DIGIT;
        }

        let has_dyn_tok_checks = eff_max_w.is_some()
            || eff_max_b.is_some()
            || (eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] >= 1)
            || (eff_json && dyn_c.json_state != self.json_invalid_state);

        if active_forbid_bits == 0 && !has_dyn_tok_checks {
            return vec![true; vocab_size];
        }

        let s_idx = layout_state as usize;
        let st_idx = dyn_c.struct_state as usize;
        let j_idx = dyn_c.json_state as usize;
        let cur_words = counters[CounterIndex::Words.idx()];
        let cur_bullets = counters[CounterIndex::Bullets.idx()];
        let ban_second_sep = eff_two_resp && counters[CounterIndex::SixStarSeps.idx()] >= 1;
        let guard_json = eff_json && dyn_c.json_state != self.json_invalid_state;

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
            let l_cls = self.tok_layout_class[tid] as usize;
            let l_base = (s_idx * self.num_layout_classes + l_cls) * BASE_LAYOUT_COUNTERS;
            if let Some(max_w) = eff_max_w {
                let w_delta = self.layout_deltas[l_base + CounterIndex::Words.idx()];
                if cur_words + w_delta > max_w {
                    *out_allow = false;
                    continue;
                }
            }
            if let Some(max_b) = eff_max_b {
                let b_delta = self.layout_deltas[l_base + CounterIndex::Bullets.idx()];
                if cur_bullets + b_delta > max_b {
                    *out_allow = false;
                    continue;
                }
            }
            let ic_base = tid * NUM_IFEVAL_TOK_COLS;
            if ban_second_sep {
                let st_cls = self.tok_ifeval_cls[ic_base] as usize;
                let sep_delta = self.struct_deltas
                    [(st_idx * self.num_struct_classes + st_cls) * NUM_STRUCT_COUNTERS + 2];
                if sep_delta > 0 {
                    *out_allow = false;
                    continue;
                }
            }
            if guard_json && (tbits & TOK_BIT_IS_STOP) == 0 {
                let j_cls = self.tok_ifeval_cls[ic_base + 1] as usize;
                let nxt_j = self.json_next_state[j_idx * self.num_json_classes + j_cls];
                if nxt_j == self.json_invalid_state {
                    *out_allow = false;
                }
            }
        }
        out
    }
}
