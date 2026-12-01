//! Synchronous Mealy Counter, Prompt Rule-Latch, & Constraint DFA Compiler (`tensor_vm::automaton`).
//!
//! Compiles byte-exact `IFEval` structural counters (`words`, `sentences`, `paragraphs` across
//! `\n\n` & `***`, `bullets`, `commas`, `double_quotes`, `postscripts`, `forbidden_chars`,
//! `stops`, `highlights` `*...*`, `title_angles` `<<...>>`, `six_star_seps` `******`,
//! `star_dividers` `***`, `ps_count`, `pps_count`, `placeholders` `[...]`, and `cap_words`),
//! JSON container/fence balance (`json_format`), assistant-turn boundary headers
//! (`<|im_start|>assistant\n`, `</think>\n\n`, `Assistant:`), prompt integer parsing,
//! `[26, VocabSize]` `uint8` letter counts, and Aho-Corasick prompt rule-latch + multi-keyword
//! automata into compact `.safetensors` tables.

mod layout_and_kw;
mod mask_and_rescue;
mod prompt_latch;
mod structure_and_turn;
mod tables;

pub(crate) use mask_and_rescue::EOS_RESCUE_DYN_KW_ROW;
pub(crate) use prompt_latch::{prompt_rules_for_bits, BBH_RULE_BOOLEAN_BIT, BBH_RULE_DYCK_BIT};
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
pub const NUM_PROMPT_RULES: usize = 47;
/// Number of precompiled step-0 / `<think>`-cap / EOS-rescue emission rows in `ifeval_emit_prefixes`.
pub const NUM_IFEVAL_EMIT_ROWS: usize = 14;
/// Maximum `<think>...</think>` reasoning steps permitted on active-latch IFEval prompts before forcing `</think>`.
pub const MAX_THINK_BUDGET_TOKENS: i32 = 512;
/// 15-bit prime modulus for BPE-homomorphic case-folded alphabetic word hashing (`< 32_768`).
pub const WORD_HASH_MOD: i64 = 32_749;
/// Maximum per-lane prompt-captured forbidden word hashes.
pub const MAX_FORBID_WORDS: usize = 16;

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
pub const TOK_BIT_EMOJI_OR_SUPERSCRIPT: i32 = 1 << 13;
pub const TOK_BIT_LEAD_1STAR: i32 = 1 << 14;
pub const TOK_BIT_LEAD_2STARS: i32 = 1 << 15;
pub const TOK_BIT_HAS_3STARS: i32 = 1 << 16;
pub const TOK_BIT_NON_WS_CONTENT: i32 = 1 << 17;
pub const TOK_BIT_SYM_SPAM: i32 = 1 << 18;
pub const TOK_BIT_LEADING_SPACE_PIECE: i32 = 1 << 19;

/// State flags on `layout_state_flags[s]`.
pub const LAYOUT_FLAG_OPEN_SENT: i32 = 1 << 0;
pub const LAYOUT_FLAG_AFTER_BULLET_SP: i32 = 1 << 1;
pub const LAYOUT_FLAG_AT_BULLET_MARK: i32 = 1 << 2;
pub const LAYOUT_FLAG_IN_WORD: i32 = 1 << 3;

/// State flags on `struct_state_flags[s]`.
pub const STRUCT_FLAG_HAS_TEXT_SINCE_STAR: i32 = 1 << 0;
pub const STRUCT_FLAG_STAR_RUN_GE3: i32 = 1 << 1;
pub const STRUCT_FLAG_STAR_RUN_EQ1: i32 = 1 << 2;
pub const STRUCT_FLAG_STAR_RUN_EQ2: i32 = 1 << 3;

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
pub const TURN_FLAG_IN_THINK: i32 = 1 << 2;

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

/// Prompt-phase rule hit bit positions (`0..62`) inside `prompt_latch_rule_hits`.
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
    PosLetterCue = 31,
    SubjWordCue = 32,
    SubjNegPred = 33,
    QuantAtLeastOnce = 34,
    QuantAtLeastTwice = 35,
    QuantAtMostOnce = 36,
    QuantOnlyOnce = 37,
    QuantAtMostTwice = 38,
    QuantMoreThanOnce = 39,
    QuantMoreThanTwice = 40,
    RangeConn = 41,
    WordCountClause = 42,
    SentCountClause = 43,
    PerItemClause = 44,
    PostOrMore = 45,
    SeparateVerb = 46,
}

impl PromptRuleId {
    #[inline]
    #[must_use]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u32)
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
    pub c_letter: i32,
    pub dyn_let_idx: i32,
    pub dyn_let_min: i32,
    pub dyn_let_max: i32,
    pub kw_word_cnt: i32,
    pub dyn_kw_hash: i32,
    pub dyn_kw_min: i32,
    pub dyn_kw_max: i32,
    pub eos_nudged: bool,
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
            c_letter: 0,
            dyn_let_idx: 0,
            dyn_let_min: 0,
            dyn_let_max: 0,
            kw_word_cnt: 0,
            dyn_kw_hash: 0,
            dyn_kw_min: 0,
            dyn_kw_max: 0,
            eos_nudged: false,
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
    /// `[num_aux_states, 4]` `i32` (`[ps_stop_bonus, pps_stop_bonus, cap_word_stop_bonus, last_nonws_q]`).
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
    /// `[num_prompt_latch_states, num_prompt_latch_classes, 2]` `i32` (`[lo31, hi31]` over [`PromptRuleId`]).
    pub prompt_latch_rule_hits: Vec<i32>,

    /// `[NUM_IFEVAL_EMIT_ROWS, EMIT_ROW_WIDTH]` `i32`.
    pub ifeval_emit_prefixes: Vec<i32>,

    /// `[26, vocab_size]` `u8`: case-folded ASCII letter counts `'a'..'z'` per non-special token.
    pub token_letter_counts: Vec<u8>,

    /// `[vocab_size]` `i32` static bitmask (`TOK_BIT_*`).
    pub tok_constraint_bits: Vec<i32>,
    pub tok_layout_class: Vec<i32>,
    pub tok_kw_class: Vec<i32>,
    /// `[vocab_size, NUM_IFEVAL_TOK_COLS]` `i32`.
    pub tok_ifeval_cls: Vec<i32>,
}

impl CompiledMealyTables {
    /// Unpack the 62-bit prompt rule-hit bitmask at `(state, class)` flat index `idx`.
    #[inline]
    #[must_use]
    pub fn prompt_rule_hits_u64(&self, idx: usize) -> u64 {
        let lo = (self.prompt_latch_rule_hits[idx * 2] as u64) & 0x7FFF_FFFF;
        let hi = (self.prompt_latch_rule_hits[idx * 2 + 1] as u64) & 0x7FFF_FFFF;
        lo | (hi << 31)
    }
}
