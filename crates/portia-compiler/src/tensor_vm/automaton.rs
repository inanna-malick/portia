//! Synchronous Mealy Counter, Prompt Rule-Latch, & Constraint DFA Compiler (`tensor_vm::automaton`).
//!
//! Compiles byte-exact `IFEval` structural counters (`words`, `sentences`, `paragraphs` across
//! `\n\n` & `***`, `bullets`, `commas`, `double_quotes`, `postscripts`, `forbidden_chars`,
//! `stops`, `highlights` `*...*`, `title_angles` `<<...>>`, and `six_star_seps` `******`),
//! JSON container/fence balance (`json_format`), assistant-turn boundary headers
//! (`<|im_start|>assistant\n`, `</think>\n\n`, `Assistant:`), prompt integer parsing, and
//! Aho-Corasick prompt rule-latch + multi-keyword automata into compact `.safetensors` tables.

use crate::tensor_vm::lexer::EMIT_ROW_WIDTH;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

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

const TURN_ASST_AFTER_IMSTART: u8 = 75;
const TURN_ASST_AFTER_COLON: u8 = 76;
const TURN_IN_THINK: u8 = 83;
const TURN_AFTER_END_THINK_NL0: u8 = 91;
const TURN_AFTER_END_THINK_NL1: u8 = 92;
const TURN_AFTER_END_THINK_NL2: u8 = 93;
const TURN_ASST_LOCKED: u8 = 94;
const NUM_TURN_STATES_RAW: usize = 95;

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

// ── 1. Core 9-Counter Layout Automaton ────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LayoutByteState {
    para_open: bool,
    in_word: bool,
    sent_phase: u8,
    line_phase: u8,
    star_run: u8,
}

impl LayoutByteState {
    const INITIAL: Self = Self {
        para_open: false,
        in_word: false,
        sent_phase: 0,
        line_phase: 1,
        star_run: 0,
    };
}

#[inline]
const fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

fn canonicalize_layout_piece_inline(
    piece: &[u8],
    forbidden_set: &[bool; 256],
) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut run_char = 0u8;
    let mut run_len = 0usize;
    for &b in piece {
        let mapped = if forbidden_set[b as usize] {
            b
        } else if b.is_ascii_digit() {
            b'0'
        } else if matches!(b, b'P' | b'S' | b'p' | b's') {
            b
        } else if is_word_byte(b) {
            b'a'
        } else {
            b
        };
        if !forbidden_set[b as usize] && (mapped == b'a' || mapped == b'0') {
            if mapped == run_char {
                run_len += 1;
                if run_len >= 2 {
                    continue;
                }
            } else {
                run_char = mapped;
                run_len = 1;
            }
        } else {
            run_char = 0;
            run_len = 0;
        }
        if len >= 16 {
            return None;
        }
        out[len] = mapped;
        len += 1;
    }
    Some((out, len))
}

fn step_layout_byte(
    st: LayoutByteState,
    b: u8,
    forbidden_set: &[bool; 256],
) -> (LayoutByteState, [i32; BASE_LAYOUT_COUNTERS]) {
    let mut next = st;
    let mut d = [0i32; BASE_LAYOUT_COUNTERS];

    if forbidden_set[b as usize] {
        d[CounterIndex::ForbiddenChars.idx()] += 1;
    }
    if b == b',' {
        d[CounterIndex::Commas.idx()] += 1;
    }
    if b == b'"' {
        d[CounterIndex::Quotes.idx()] += 1;
    }

    if next.sent_phase == 2 || next.sent_phase == 3 {
        if next.sent_phase == 3 && b.is_ascii_digit() {
            next.sent_phase = 1;
            next.in_word = true;
        } else if matches!(b, b'.' | b'!' | b'?') {
            next.sent_phase = 2;
        } else if is_word_byte(b) {
            next.sent_phase = 1;
            next.in_word = true;
        } else if matches!(
            b,
            b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b')' | b']' | b'}'
        ) {
            d[CounterIndex::Sentences.idx()] += 1;
            next.sent_phase = 0;
            next.in_word = false;
        } else {
            next.sent_phase = 1;
            next.in_word = false;
        }
    }

    match b {
        b'\r' => {
            next.in_word = false;
            next.star_run = 0;
            return (next, d);
        }
        b'\n' => {
            if next.line_phase == 1 {
                next.para_open = false;
            }
            next.line_phase = 1;
            next.in_word = false;
            next.star_run = 0;
            return (next, d);
        }
        b' ' | b'\t' => {
            if next.line_phase == 2 || next.line_phase == 3 {
                d[CounterIndex::Bullets.idx()] += 1;
                if !next.para_open {
                    next.para_open = true;
                    d[CounterIndex::Paragraphs.idx()] += 1;
                }
                next.line_phase = 0;
            } else if next.line_phase != 1 {
                next.line_phase = 0;
            }
            next.in_word = false;
            next.star_run = 0;
            return (next, d);
        }
        _ => {}
    }

    if b == b'*' {
        next.in_word = false;
        if next.star_run >= 2 {
            next.para_open = false;
            next.star_run = 2;
            next.line_phase = 0;
        } else {
            next.star_run += 1;
            next.line_phase = if next.line_phase == 1 && next.star_run == 1 {
                3
            } else {
                0
            };
        }
        return (next, d);
    }
    next.star_run = 0;

    if next.line_phase == 1 && b == b'-' {
        next.line_phase = 2;
        next.in_word = false;
        return (next, d);
    }

    if !next.para_open {
        next.para_open = true;
        d[CounterIndex::Paragraphs.idx()] += 1;
    }

    match (next.line_phase, b) {
        (1, b'P' | b'p') => next.line_phase = 4,
        (4, b'.') => next.line_phase = 5,
        (4, b'S' | b's') => next.line_phase = 6,
        (5, b'S' | b's') => next.line_phase = 6,
        (6, b'.' | b':') => {
            d[CounterIndex::Postscripts.idx()] += 1;
            next.line_phase = 0;
        }
        _ => next.line_phase = 0,
    }

    if is_word_byte(b) {
        if !next.in_word {
            d[CounterIndex::Words.idx()] += 1;
            next.in_word = true;
        }
        if next.sent_phase == 0 {
            next.sent_phase = 1;
        }
    } else {
        let prev_was_word = next.in_word;
        next.in_word = false;
        if matches!(b, b'!' | b'?') && next.sent_phase == 1 {
            next.sent_phase = 2;
        } else if b == b'.' && next.sent_phase == 1 {
            next.sent_phase = if prev_was_word { 3 } else { 2 };
        }
    }

    (next, d)
}

fn step_layout_stop(st: LayoutByteState) -> (LayoutByteState, [i32; BASE_LAYOUT_COUNTERS]) {
    let mut d = [0i32; BASE_LAYOUT_COUNTERS];
    d[CounterIndex::Stops.idx()] = 1;
    if st.sent_phase == 2 || st.sent_phase == 3 {
        d[CounterIndex::Sentences.idx()] = 1;
    }
    let next = LayoutByteState {
        para_open: st.para_open,
        in_word: false,
        sent_phase: 0,
        line_phase: st.line_phase,
        star_run: 0,
    };
    (next, d)
}

// ── 2. Structural Automaton (`*...*` Highlights, `<<...>>` Titles, `******` Seps) ──

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StructByteState {
    at_line_start: bool,
    /// `0`: outside, `1`: saw `1..=2` opening `*`, `2`: inside `*...` with content, `3`: absorb 2nd closing `*`.
    hl_phase: u8,
    /// Consecutive `*` run (`0..=6`, saturating at `6`).
    star_run: u8,
    /// `0`: outside, `1`: `<`, `2`: `<<` waiting content, `3`: `<<...` with content, `4`: `<<...>`.
    angle_phase: u8,
}

impl StructByteState {
    const INITIAL: Self = Self {
        at_line_start: true,
        hl_phase: 0,
        star_run: 0,
        angle_phase: 0,
    };
}

fn step_struct_byte(st: StructByteState, b: u8) -> (StructByteState, [i32; NUM_STRUCT_COUNTERS]) {
    let mut next = st;
    let mut d = [0i32; NUM_STRUCT_COUNTERS];

    // 1. Update `<<...>>` double-angle title tracker:
    match (next.angle_phase, b) {
        (0, b'<') => next.angle_phase = 1,
        (0, _) => {}
        (1, b'<') => next.angle_phase = 2,
        (1, _) => next.angle_phase = 0,
        (2, b'<') => next.angle_phase = 2,
        (2, b'\n' | b'\r' | b'>') => next.angle_phase = 0,
        (2, b' ' | b'\t') => next.angle_phase = 2,
        (2, _) => next.angle_phase = 3,
        (3, b'\n' | b'\r') => next.angle_phase = 0,
        (3, b'<') => next.angle_phase = 1,
        (3, b'>') => next.angle_phase = 4,
        (3, _) => next.angle_phase = 3,
        (4, b'>') => {
            d[1] += 1; // TitleAngles
            next.angle_phase = 0;
        }
        (4, b'<') => next.angle_phase = 1,
        (4, b'\n' | b'\r') => next.angle_phase = 0,
        (_, _) => next.angle_phase = 3,
    }

    // 2. Update `*...*` highlight & `******` separator tracker:
    match b {
        b'*' => {
            if next.star_run == 5 {
                next.star_run = 6;
                next.hl_phase = 0;
                next.at_line_start = false;
                d[2] += 1; // SixStarSeps
            } else if next.star_run >= 6 {
                next.star_run = 6;
                next.hl_phase = 0;
                next.at_line_start = false;
            } else {
                let nsr = next.star_run + 1;
                if next.hl_phase == 2 {
                    d[0] += 1; // Highlights
                    next.hl_phase = 3;
                } else if next.hl_phase == 3 || nsr >= 3 {
                    next.hl_phase = 0;
                } else {
                    next.hl_phase = 1;
                }
                next.star_run = nsr;
            }
        }
        b'\n' => {
            next.star_run = 0;
            next.hl_phase = 0;
            next.at_line_start = true;
        }
        b'\r' => {
            next.star_run = 0;
            next.hl_phase = 0;
        }
        b' ' | b'\t' => {
            if next.star_run > 0 {
                next.at_line_start = false;
            }
            next.star_run = 0;
            if next.hl_phase == 1 || next.hl_phase == 3 {
                next.hl_phase = 0;
            }
        }
        _ => {
            next.star_run = 0;
            next.at_line_start = false;
            if next.hl_phase == 1 {
                next.hl_phase = 2;
            } else if next.hl_phase == 3 {
                next.hl_phase = 0;
            }
        }
    }

    (next, d)
}

fn canonicalize_struct_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut prev = 0u8;
    for &b in piece {
        let m = match b {
            b'*' | b'<' | b'>' | b'\n' | b'\r' => b,
            b' ' | b'\t' => b' ',
            _ => b'a',
        };
        if (m == b'a' || m == b' ') && m == prev {
            continue;
        }
        if len >= 16 {
            return None;
        }
        out[len] = m;
        len += 1;
        prev = m;
    }
    Some((out, len))
}

// ── 3. JSON Container & Markdown Fence Balance Automaton ──────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct JsonByteState {
    fence: u8,
    phase: u8,
    depth: u8,
}

impl JsonByteState {
    const INITIAL: Self = Self {
        fence: 0,
        phase: 0,
        depth: 0,
    };
    const INVALID: Self = Self {
        fence: 0,
        phase: 5,
        depth: 0,
    };

    #[inline]
    const fn is_valid_stop(self) -> bool {
        self.phase == 4 && (self.fence == 0 || self.fence == 7)
    }
}

fn step_json_byte(st: JsonByteState, b: u8) -> JsonByteState {
    let is_ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r');
    match st.phase {
        5 => JsonByteState::INVALID,
        0 => {
            if st.fence == 3 {
                if b == b'\n' {
                    JsonByteState {
                        fence: 4,
                        phase: 0,
                        depth: 0,
                    }
                } else {
                    st
                }
            } else if st.fence == 1 || st.fence == 2 {
                if b == b'`' {
                    JsonByteState {
                        fence: st.fence + 1,
                        phase: 0,
                        depth: 0,
                    }
                } else {
                    JsonByteState::INVALID
                }
            } else if is_ws {
                st
            } else if b == b'`' && st.fence == 0 {
                JsonByteState {
                    fence: 1,
                    phase: 0,
                    depth: 0,
                }
            } else if matches!(b, b'{' | b'[') {
                JsonByteState {
                    fence: st.fence,
                    phase: 1,
                    depth: 1,
                }
            } else {
                JsonByteState::INVALID
            }
        }
        1 => match b {
            b'"' => JsonByteState {
                fence: st.fence,
                phase: 2,
                depth: st.depth,
            },
            b'{' | b'[' => JsonByteState {
                fence: st.fence,
                phase: 1,
                depth: (st.depth + 1).min(8),
            },
            b'}' | b']' => {
                if st.depth <= 1 {
                    JsonByteState {
                        fence: st.fence,
                        phase: 4,
                        depth: 0,
                    }
                } else {
                    JsonByteState {
                        fence: st.fence,
                        phase: 1,
                        depth: st.depth - 1,
                    }
                }
            }
            _ => st,
        },
        2 => match b {
            b'\\' => JsonByteState {
                fence: st.fence,
                phase: 3,
                depth: st.depth,
            },
            b'"' => JsonByteState {
                fence: st.fence,
                phase: 1,
                depth: st.depth,
            },
            b'\n' => JsonByteState::INVALID,
            _ => st,
        },
        3 => JsonByteState {
            fence: st.fence,
            phase: 2,
            depth: st.depth,
        },
        4 => match st.fence {
            0 | 7 => {
                if is_ws {
                    st
                } else {
                    JsonByteState::INVALID
                }
            }
            4 => {
                if is_ws {
                    st
                } else if b == b'`' {
                    JsonByteState {
                        fence: 5,
                        phase: 4,
                        depth: 0,
                    }
                } else {
                    JsonByteState::INVALID
                }
            }
            5 | 6 => {
                if b == b'`' {
                    JsonByteState {
                        fence: st.fence + 1,
                        phase: 4,
                        depth: 0,
                    }
                } else {
                    JsonByteState::INVALID
                }
            }
            _ => JsonByteState::INVALID,
        },
        _ => JsonByteState::INVALID,
    }
}

fn canonicalize_json_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut prev = 0u8;
    for &b in piece {
        let m = match b {
            b'{' | b'}' | b'[' | b']' | b'"' | b'\\' | b'`' | b'\n' => b,
            b' ' | b'\t' | b'\r' => b' ',
            _ => b'a',
        };
        if (m == b'a' || m == b' ') && m == prev {
            continue;
        }
        if len >= 16 {
            return None;
        }
        out[len] = m;
        len += 1;
        prev = m;
    }
    Some((out, len))
}

// ── 4. Assistant Turn-Boundary Header Automaton ───────────────────────────────

const IMSTART_ASST: &[u8; 21] = b"<|im_start|>assistant";
const COLON_ASST: &[u8; 9] = b"Assistant";
const LLAMA_ASST: &[u8; 45] = b"<|start_header_id|>assistant<|end_header_id|>";
const THINK_OPEN: &[u8; 6] = b"<think";
const THINK_CLOSE: &[u8; 7] = b"</think";

#[inline]
const fn prompt_turn_fallback(b: u8) -> u8 {
    match b {
        b'\n' => 0,
        b'<' => 2,
        _ => 1,
    }
}

fn step_turn_byte(st: u8, b: u8) -> (u8, i32) {
    match st {
        0 => match b {
            b'\n' | b'\r' | b' ' | b'\t' | b'#' => (0, TURN_EVT_NONE),
            b'A' => (23, TURN_EVT_NONE),
            b'<' => (2, TURN_EVT_NONE),
            _ => (1, TURN_EVT_NONE),
        },
        1 => (prompt_turn_fallback(b), TURN_EVT_NONE),
        2..=21 => {
            let k = (st - 1) as usize;
            if st == 3 && b == b's' {
                (32, TURN_EVT_NONE)
            } else if b == IMSTART_ASST[k] {
                (st + 1, TURN_EVT_NONE)
            } else {
                (prompt_turn_fallback(b), TURN_EVT_NONE)
            }
        }
        22 => match b {
            b'\r' => (22, TURN_EVT_NONE),
            b'\n' => (TURN_ASST_AFTER_IMSTART, TURN_EVT_ENTER_ASST),
            _ => (prompt_turn_fallback(b), TURN_EVT_NONE),
        },
        23..=30 => {
            let k = (st - 22) as usize;
            if b == COLON_ASST[k] {
                (st + 1, TURN_EVT_NONE)
            } else {
                (prompt_turn_fallback(b), TURN_EVT_NONE)
            }
        }
        31 => {
            if b == b':' {
                (TURN_ASST_AFTER_COLON, TURN_EVT_ENTER_ASST)
            } else {
                (prompt_turn_fallback(b), TURN_EVT_NONE)
            }
        }
        32..=73 => {
            let k = (st - 29) as usize;
            if b == LLAMA_ASST[k] {
                (st + 1, TURN_EVT_NONE)
            } else {
                (prompt_turn_fallback(b), TURN_EVT_NONE)
            }
        }
        74 => match b {
            b'\r' => (74, TURN_EVT_NONE),
            b'\n' => (TURN_ASST_AFTER_COLON, TURN_EVT_ENTER_ASST),
            _ => (prompt_turn_fallback(b), TURN_EVT_NONE),
        },
        TURN_ASST_AFTER_IMSTART => {
            if b == b'<' {
                (77, TURN_EVT_NONE)
            } else {
                (TURN_ASST_LOCKED, TURN_EVT_NONE)
            }
        }
        TURN_ASST_AFTER_COLON => match b {
            b'\r' => (TURN_ASST_AFTER_COLON, TURN_EVT_KEEP_START),
            b' ' | b'\t' | b'\n' => (TURN_ASST_AFTER_IMSTART, TURN_EVT_KEEP_START),
            b'<' => (77, TURN_EVT_NONE),
            _ => (TURN_ASST_LOCKED, TURN_EVT_NONE),
        },
        77..=81 => {
            let k = (st - 76) as usize;
            if b == THINK_OPEN[k] {
                (st + 1, TURN_EVT_NONE)
            } else {
                (TURN_ASST_LOCKED, TURN_EVT_NONE)
            }
        }
        82 => {
            if b == b'>' {
                (TURN_IN_THINK, TURN_EVT_ENTER_THINK)
            } else {
                (TURN_ASST_LOCKED, TURN_EVT_NONE)
            }
        }
        TURN_IN_THINK => {
            if b == b'<' {
                (84, TURN_EVT_NONE)
            } else {
                (TURN_IN_THINK, TURN_EVT_NONE)
            }
        }
        84..=89 => {
            let k = (st - 83) as usize;
            if b == THINK_CLOSE[k] {
                (st + 1, TURN_EVT_NONE)
            } else if b == b'<' {
                (84, TURN_EVT_NONE)
            } else {
                (TURN_IN_THINK, TURN_EVT_NONE)
            }
        }
        90 => match b {
            b'>' => (TURN_AFTER_END_THINK_NL0, TURN_EVT_ENTER_ASST),
            b'<' => (84, TURN_EVT_NONE),
            _ => (TURN_IN_THINK, TURN_EVT_NONE),
        },
        TURN_AFTER_END_THINK_NL0 => match b {
            b'\r' => (TURN_AFTER_END_THINK_NL0, TURN_EVT_KEEP_START),
            b'\n' => (TURN_AFTER_END_THINK_NL1, TURN_EVT_KEEP_START),
            _ => (TURN_ASST_LOCKED, TURN_EVT_NONE),
        },
        TURN_AFTER_END_THINK_NL1 => match b {
            b'\r' => (TURN_AFTER_END_THINK_NL1, TURN_EVT_KEEP_START),
            b'\n' => (TURN_AFTER_END_THINK_NL2, TURN_EVT_KEEP_START),
            _ => (TURN_ASST_LOCKED, TURN_EVT_NONE),
        },
        TURN_AFTER_END_THINK_NL2 | TURN_ASST_LOCKED => (TURN_ASST_LOCKED, TURN_EVT_NONE),
        _ => (TURN_ASST_LOCKED, TURN_EVT_NONE),
    }
}

const fn turn_state_flag_bits(st: u8) -> i32 {
    if st <= 74 {
        TURN_FLAG_IN_PROMPT
    } else if st >= TURN_IN_THINK && st <= 90 {
        0
    } else {
        TURN_FLAG_IN_ASSISTANT
    }
}

#[inline]
const fn is_turn_relevant_byte(b: u8) -> bool {
    matches!(
        b,
        b'<' | b'|'
            | b'>'
            | b'/'
            | b':'
            | b'#'
            | b'_'
            | b'\n'
            | b'\r'
            | b' '
            | b'\t'
            | b'A'
            | b'a'
            | b'd'
            | b'e'
            | b'h'
            | b'i'
            | b'k'
            | b'm'
            | b'n'
            | b'r'
            | b's'
            | b't'
    )
}

fn canonicalize_turn_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut prev = 0u8;
    for &b in piece {
        let m = if is_turn_relevant_byte(b) { b } else { b'x' };
        if m == b'x' && prev == b'x' {
            continue;
        }
        if len >= 16 {
            return None;
        }
        out[len] = m;
        len += 1;
        prev = m;
    }
    Some((out, len))
}

// ── 5. Prompt Integer & Number-Word Affine Mealy Automaton ────────────────────

const PROMPT_WORD_NUMBERS: &[(&str, i32)] = &[
    ("one", 1),
    ("two", 2),
    ("three", 3),
    ("four", 4),
    ("five", 5),
    ("six", 6),
    ("seven", 7),
    ("eight", 8),
    ("nine", 9),
    ("ten", 10),
    ("eleven", 11),
    ("twelve", 12),
    ("thirteen", 13),
    ("fourteen", 14),
    ("fifteen", 15),
    ("sixteen", 16),
    ("seventeen", 17),
    ("eighteen", 18),
    ("nineteen", 19),
    ("twenty", 20),
    ("thirty", 30),
    ("forty", 40),
    ("fifty", 50),
    ("sixty", 60),
    ("seventy", 70),
    ("eighty", 80),
    ("ninety", 90),
    ("hundred", 100),
];

struct PromptIntAutomaton {
    num_states: usize,
    trie_children: Vec<[Option<usize>; 26]>,
    trie_val: Vec<Option<i32>>,
    relevant_alpha: [bool; 256],
}

fn build_prompt_int_automaton() -> PromptIntAutomaton {
    // States: `0` = BOUNDARY, `1` = IN_DIGITS, `2` = IN_OTHER_WORD, `3..` = word-number trie.
    let mut trie_children = vec![[None; 26]; 3];
    let mut trie_val = vec![None; 3];
    let mut relevant_alpha = [false; 256];

    for &(word, val) in PROMPT_WORD_NUMBERS {
        let mut cur = 0usize; // start from BOUNDARY `0`
        for &b in word.as_bytes() {
            relevant_alpha[b as usize] = true;
            relevant_alpha[b.to_ascii_uppercase() as usize] = true;
            let idx = (b - b'a') as usize;
            let nxt = if let Some(existing) = trie_children[cur][idx] {
                existing
            } else {
                let id = trie_children.len();
                trie_children.push([None; 26]);
                trie_val.push(None);
                trie_children[cur][idx] = Some(id);
                id
            };
            cur = nxt;
        }
        trie_val[cur] = Some(val);
    }

    PromptIntAutomaton {
        num_states: trie_children.len(),
        trie_children,
        trie_val,
        relevant_alpha,
    }
}

impl PromptIntAutomaton {
    fn eval_piece_from(&self, s0: usize, piece: &[u8]) -> [i32; 5] {
        let mut s = s0;
        let mut cur_d: (i32, i32) = if s0 == 1 { (1, 0) } else { (0, 0) };
        let mut cur_lp: Option<(i32, i32)> = None;

        for &b in piece {
            if b.is_ascii_digit() {
                let dv = i32::from(b - b'0');
                if s == 0 {
                    s = 1;
                    cur_d = (0, dv);
                    cur_lp = Some(cur_d);
                } else if s == 1 {
                    let nmul = (cur_d.0.saturating_mul(10)).min(100_000);
                    let nadd = (cur_d.1.saturating_mul(10).saturating_add(dv)).min(99_999);
                    cur_d = (nmul, nadd);
                    cur_lp = Some(cur_d);
                } else {
                    s = 2;
                    cur_d = (0, 0);
                }
            } else if b.is_ascii_alphabetic() || b == b'_' || b >= 0x80 {
                cur_d = (0, 0);
                let lb = b.to_ascii_lowercase();
                if lb.is_ascii_lowercase() && (s == 0 || s >= 3) {
                    let cidx = (lb - b'a') as usize;
                    s = self.trie_children[s][cidx].unwrap_or(2);
                } else {
                    s = 2;
                }
            } else {
                cur_d = (0, 0);
                if s >= 3 {
                    if let Some(wv) = self.trie_val[s] {
                        cur_lp = Some((0, wv));
                    }
                }
                s = 0;
            }
        }

        let (lp_mul, lp_set) = cur_lp.unwrap_or((-1, 0));
        [s as i32, cur_d.0, cur_d.1, lp_mul, lp_set]
    }
}

// ── 6. Minimized Prompt Rule-Latch Aho-Corasick Mealy Automaton ───────────────

const NUM_PROMPT_SYMS: usize = 34;
const PSYM_SPACE: usize = 0;
const PSYM_NUM: usize = 27;

#[inline]
const fn byte_to_prompt_sym(b: u8) -> usize {
    match b {
        b'a'..=b'z' => 1 + (b - b'a') as usize,
        b'A'..=b'Z' => 1 + (b - b'A') as usize,
        b'0'..=b'9' => PSYM_NUM,
        b'*' => 28,
        b'<' => 29,
        b'>' => 30,
        b'.' => 31,
        b',' => 32,
        b'\'' => 33,
        _ => PSYM_SPACE,
    }
}

#[inline]
const fn pattern_char_to_prompt_sym(b: u8) -> usize {
    if b == b'#' {
        PSYM_NUM
    } else {
        byte_to_prompt_sym(b)
    }
}

fn canonical_prompt_rule_patterns() -> Vec<(PromptRuleId, String)> {
    const INLINE_NUM_WORDS: &[&str] = &[
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    ];
    let raw_specs: &[(PromptRuleId, &[&str])] = &[
        (
            PromptRuleId::NoComma,
            &[
                " no commas",
                " without commas",
                " without any commas",
                " using commas",
                " use commas",
                " use any commas",
                " avoid commas",
            ],
        ),
        (
            PromptRuleId::LowercaseEnglish,
            &[
                " all lowercase",
                " in lowercase",
                " lowercase letters only",
                " only lowercase",
                " no capital letters",
                " any capital letters",
            ],
        ),
        (
            PromptRuleId::UppercaseEnglish,
            &[
                " all capital letters",
                " all uppercase",
                " in uppercase",
                " in all caps",
                " capital letters only",
                " only capital letters",
                " uppercase letters only",
                " no lowercase letters",
            ],
        ),
        (
            PromptRuleId::WrapDoubleQuotes,
            &[
                " in double quot",
                " with double quot",
                " double quotation marks",
            ],
        ),
        (
            PromptRuleId::Postscript,
            &[
                " a postscript",
                " start with p.s",
                " starting with p.s",
                " starts with p.s",
            ],
        ),
        (
            PromptRuleId::JsonFormat,
            &[
                " json format",
                " output in json",
                " response in json",
                " be in json",
                " valid json",
            ],
        ),
        (
            PromptRuleId::TitleDoubleAngle,
            &[" double angular brackets", " double angle brackets", "<<"],
        ),
        (
            PromptRuleId::TwoResponses,
            &[
                " two different responses",
                " two responses",
                " 6 asterisk",
                " six asterisk",
                "******",
            ],
        ),
        (
            PromptRuleId::MinWords,
            &[
                " at least # word",
                " minimum of # word",
                " no fewer than # word",
            ],
        ),
        (
            PromptRuleId::GtWords,
            &[" more than # word", " over # word"],
        ),
        (
            PromptRuleId::LtWords,
            &[" less than # word", " fewer than # word", " under # word"],
        ),
        (
            PromptRuleId::LeWords,
            &[
                " at most # word",
                " no more than # word",
                " maximum of # word",
            ],
        ),
        (
            PromptRuleId::MinSentences,
            &[
                " at least # sentence",
                " contain # sentence",
                " write # sentence",
                " in # sentence",
            ],
        ),
        (PromptRuleId::GtSentences, &[" more than # sentence"]),
        (PromptRuleId::MinParagraphs, &[" # paragraph"]),
        (
            PromptRuleId::MinBullets,
            &[
                " at least # bullet",
                " # bullet point",
                " # bullet list",
                " contain # bullet",
                " include # bullet",
            ],
        ),
        (PromptRuleId::ExactBullets, &[" exactly # bullet"]),
        (
            PromptRuleId::MinHighlights,
            &[
                " # highlighted",
                " highlight at least # section",
                " highlight # section",
            ],
        ),
    ];

    let mut out = Vec::new();
    for &(rule, templates) in raw_specs {
        for &tmpl in templates {
            if tmpl.contains('#') {
                out.push((rule, tmpl.to_string()));
                for &wnum in INLINE_NUM_WORDS {
                    out.push((rule, tmpl.replace('#', wnum)));
                }
            } else {
                out.push((rule, tmpl.to_string()));
            }
        }
    }
    out
}

type PromptSymMealy = (
    usize,
    Vec<[usize; NUM_PROMPT_SYMS]>,
    Vec<[i32; NUM_PROMPT_SYMS]>,
);

fn build_minimized_prompt_latch_mealy(enabled: bool) -> PromptSymMealy {
    if !enabled {
        return (1, vec![[0usize; NUM_PROMPT_SYMS]], vec![[0i32; NUM_PROMPT_SYMS]]);
    }

    let patterns = canonical_prompt_rule_patterns();
    let mut goto: Vec<[Option<usize>; NUM_PROMPT_SYMS]> = vec![[None; NUM_PROMPT_SYMS]];
    let mut node_mask: Vec<i32> = vec![0];
    let mut incoming_sym: Vec<usize> = vec![usize::MAX];

    // Ensure `goto[0][PSYM_SPACE]` exists as the initial word-boundary state!
    goto.push([None; NUM_PROMPT_SYMS]);
    node_mask.push(0);
    incoming_sym.push(PSYM_SPACE);
    goto[0][PSYM_SPACE] = Some(1);
    let init_raw_state = 1usize;

    for (rule, pat) in &patterns {
        let mut cur = 0usize;
        let mut prev_sym = usize::MAX;
        for &b in pat.as_bytes() {
            let sym = pattern_char_to_prompt_sym(b);
            if (sym == PSYM_SPACE || sym == PSYM_NUM) && sym == prev_sym {
                continue;
            }
            prev_sym = sym;
            let nxt = if let Some(existing) = goto[cur][sym] {
                existing
            } else {
                let id = goto.len();
                goto.push([None; NUM_PROMPT_SYMS]);
                node_mask.push(0);
                incoming_sym.push(sym);
                goto[cur][sym] = Some(id);
                id
            };
            cur = nxt;
        }
        node_mask[cur] |= rule.bit();
    }

    let raw_n = goto.len();
    let mut fail = vec![0usize; raw_n];
    let mut next_tbl = vec![[0usize; NUM_PROMPT_SYMS]; raw_n];
    let mut q = VecDeque::new();

    for sym in 0..NUM_PROMPT_SYMS {
        if let Some(nxt) = goto[0][sym] {
            next_tbl[0][sym] = nxt;
            fail[nxt] = 0;
            q.push_back(nxt);
        } else {
            next_tbl[0][sym] = 0;
        }
    }

    while let Some(u) = q.pop_front() {
        for sym in 0..NUM_PROMPT_SYMS {
            if let Some(v) = goto[u][sym] {
                let f = next_tbl[fail[u]][sym];
                fail[v] = f;
                node_mask[v] |= node_mask[f];
                next_tbl[u][sym] = v;
                q.push_back(v);
            } else {
                next_tbl[u][sym] = next_tbl[fail[u]][sym];
            }
        }
    }

    let mut hits_tbl = vec![[0i32; NUM_PROMPT_SYMS]; raw_n];
    for s in 0..raw_n {
        for sym in 0..NUM_PROMPT_SYMS {
            let dst = next_tbl[s][sym];
            hits_tbl[s][sym] = node_mask[dst];
        }
        // Collapse consecutive spaces/punctuation and consecutive digits in place without re-emitting hits:
        if incoming_sym[s] == PSYM_SPACE {
            next_tbl[s][PSYM_SPACE] = s;
            hits_tbl[s][PSYM_SPACE] = 0;
        }
        if incoming_sym[s] == PSYM_NUM {
            next_tbl[s][PSYM_NUM] = s;
            hits_tbl[s][PSYM_NUM] = 0;
        }
    }

    // 1. Prune unreachable states starting from `init_raw_state` (placing `init_raw_state` at `0`).
    let mut old_to_reach: HashMap<usize, usize> = HashMap::new();
    let mut reach_states = Vec::new();
    let mut bfs = VecDeque::new();
    old_to_reach.insert(init_raw_state, 0);
    reach_states.push(init_raw_state);
    bfs.push_back(init_raw_state);
    while let Some(u) = bfs.pop_front() {
        for &v in &next_tbl[u] {
            if let std::collections::hash_map::Entry::Vacant(e) = old_to_reach.entry(v) {
                let idx = reach_states.len();
                e.insert(idx);
                reach_states.push(v);
                bfs.push_back(v);
            }
        }
    }

    let r_n = reach_states.len();
    let mut r_next = vec![[0usize; NUM_PROMPT_SYMS]; r_n];
    let mut r_hits = vec![[0i32; NUM_PROMPT_SYMS]; r_n];
    for (ri, &orig) in reach_states.iter().enumerate() {
        for sym in 0..NUM_PROMPT_SYMS {
            r_next[ri][sym] = old_to_reach[&next_tbl[orig][sym]];
            r_hits[ri][sym] = hits_tbl[orig][sym];
        }
    }

    // 2. Moore Mealy partition refinement (`0` remains `init_state` because `ri = 0` is visited first).
    let mut block_of = vec![0usize; r_n];
    let mut init_sig_map: HashMap<[i32; NUM_PROMPT_SYMS], usize> = HashMap::new();
    for ri in 0..r_n {
        let next_b = init_sig_map.len();
        block_of[ri] = *init_sig_map.entry(r_hits[ri]).or_insert(next_b);
    }
    let mut num_blocks = init_sig_map.len();

    loop {
        let mut sig_map: HashMap<(usize, [usize; NUM_PROMPT_SYMS]), usize> = HashMap::new();
        let mut new_block = vec![0usize; r_n];
        for ri in 0..r_n {
            let mut nxt_blocks = [0usize; NUM_PROMPT_SYMS];
            for (dst, &rn) in nxt_blocks.iter_mut().zip(&r_next[ri]) {
                *dst = block_of[rn];
            }
            let next_b = sig_map.len();
            new_block[ri] = *sig_map.entry((block_of[ri], nxt_blocks)).or_insert(next_b);
        }
        let next_num = sig_map.len();
        block_of = new_block;
        if next_num == num_blocks {
            break;
        }
        num_blocks = next_num;
    }

    let mut min_next = vec![[0usize; NUM_PROMPT_SYMS]; num_blocks];
    let mut min_hits = vec![[0i32; NUM_PROMPT_SYMS]; num_blocks];
    let mut rep_seen = vec![false; num_blocks];
    for ri in 0..r_n {
        let b = block_of[ri];
        if !rep_seen[b] {
            rep_seen[b] = true;
            for sym in 0..NUM_PROMPT_SYMS {
                min_next[b][sym] = block_of[r_next[ri][sym]];
                min_hits[b][sym] = r_hits[ri][sym];
            }
        }
    }

    (num_blocks, min_next, min_hits)
}

fn canonicalize_prompt_syms_inline(piece: &[u8]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut prev = u8::MAX;
    for &b in piece {
        let sym = byte_to_prompt_sym(b) as u8;
        if (sym == PSYM_SPACE as u8 || sym == PSYM_NUM as u8) && sym == prev {
            continue;
        }
        if len >= 16 {
            return None;
        }
        out[len] = sym;
        len += 1;
        prev = sym;
    }
    Some((out, len))
}

// ── 7. Keyword Aho-Corasick & Prefix Tokenization Helpers ─────────────────────

type AhoByteMealy = (usize, Vec<[usize; 256]>, Vec<Vec<Vec<i32>>>);

fn build_aho_corasick_byte_mealy(keywords: &[String], case_insensitive: bool) -> AhoByteMealy {
    let k_eff = keywords.len().max(1);
    if keywords.is_empty() {
        return (1, vec![[0usize; 256]], vec![vec![vec![0i32; 1]; 256]]);
    }

    let mut goto: Vec<[Option<usize>; 256]> = vec![[None; 256]];
    let mut node_hits: Vec<Vec<i32>> = vec![vec![0i32; k_eff]];

    for (kw_idx, raw_kw) in keywords.iter().enumerate() {
        if raw_kw.is_empty() {
            continue;
        }
        let mut cur = 0usize;
        for &raw_b in raw_kw.as_bytes() {
            let b = if case_insensitive {
                raw_b.to_ascii_lowercase()
            } else {
                raw_b
            };
            let next = if let Some(existing) = goto[cur][b as usize] {
                existing
            } else {
                let id = goto.len();
                goto.push([None; 256]);
                node_hits.push(vec![0i32; k_eff]);
                goto[cur][b as usize] = Some(id);
                id
            };
            cur = next;
        }
        node_hits[cur][kw_idx] += 1;
    }

    let num_states = goto.len();
    let mut fail = vec![0usize; num_states];
    let mut next_tbl = vec![[0usize; 256]; num_states];
    let mut q = VecDeque::new();

    for c in 0..256usize {
        if let Some(nxt) = goto[0][c] {
            next_tbl[0][c] = nxt;
            fail[nxt] = 0;
            q.push_back(nxt);
        } else {
            next_tbl[0][c] = 0;
        }
    }

    while let Some(u) = q.pop_front() {
        for c in 0..256usize {
            if let Some(v) = goto[u][c] {
                let f = next_tbl[fail[u]][c];
                fail[v] = f;
                let f_hits = node_hits[f].clone();
                for (dst, &add) in node_hits[v].iter_mut().zip(&f_hits) {
                    *dst += add;
                }
                next_tbl[u][c] = v;
                q.push_back(v);
            } else {
                next_tbl[u][c] = next_tbl[fail[u]][c];
            }
        }
    }

    if case_insensitive {
        for row in &mut next_tbl {
            for upper in b'A'..=b'Z' {
                let lower = upper.to_ascii_lowercase();
                row[upper as usize] = row[lower as usize];
            }
        }
    }

    let mut out_hits = vec![vec![vec![0i32; k_eff]; 256]; num_states];
    for (s, out_row) in out_hits.iter_mut().enumerate() {
        for (c, cell) in out_row.iter_mut().enumerate() {
            let dst = next_tbl[s][c];
            cell.clone_from(&node_hits[dst]);
        }
    }

    (num_states, next_tbl, out_hits)
}

fn encode_optional_prefix_row(
    by_bytes: &HashMap<&[u8], u32>,
    max_tok_len: usize,
    target: &[u8],
) -> [i32; EMIT_ROW_WIDTH] {
    let n = target.len();
    if n == 0 {
        return [0; EMIT_ROW_WIDTH];
    }
    let mut dp_len = vec![usize::MAX; n + 1];
    let mut dp_next: Vec<Option<(usize, u32)>> = vec![None; n + 1];
    dp_len[n] = 0;
    for pos in (0..n).rev() {
        let hi = (pos + max_tok_len).min(n);
        for end in (pos + 1..=hi).rev() {
            if dp_len[end] == usize::MAX {
                continue;
            }
            if let Some(&tid) = by_bytes.get(&target[pos..end]) {
                let cand = 1 + dp_len[end];
                if cand < dp_len[pos] {
                    dp_len[pos] = cand;
                    dp_next[pos] = Some((end, tid));
                }
            }
        }
    }
    if dp_len[0] == usize::MAX || dp_len[0] > EMIT_ROW_WIDTH - 1 {
        return [0; EMIT_ROW_WIDTH];
    }
    let mut row = [0i32; EMIT_ROW_WIDTH];
    row[0] = dp_len[0] as i32;
    let mut cur = 0usize;
    let mut slot = 1usize;
    while cur < n {
        let (nxt, tid) = dp_next[cur].expect("dp path");
        row[slot] = tid as i32;
        slot += 1;
        cur = nxt;
    }
    row
}

// ── 8. Top-Level Synchronous Mealy Compiler ───────────────────────────────────

/// Compile synchronous layout, structural, JSON, turn-header, prompt-latch, and keyword Mealy tables.
pub fn compile_mealy_automaton(
    piece_bytes_by_id: &[Vec<u8>],
    is_special_by_id: &[bool],
    is_stop_by_id: &[bool],
    spec: &MealyAutomatonSpec,
    enable_ifeval_prompt_latches: bool,
) -> CompiledMealyTables {
    let vocab_size = piece_bytes_by_id.len();
    let mut forbidden_set = [false; 256];
    for &b in &spec.forbidden_bytes {
        forbidden_set[b as usize] = true;
    }

    // 1. Core 9-counter `LayoutByteState` BFS & token profiles.
    let mut state_to_idx: HashMap<LayoutByteState, usize> = HashMap::new();
    let mut states: Vec<LayoutByteState> = Vec::new();
    let mut bfs = VecDeque::new();
    state_to_idx.insert(LayoutByteState::INITIAL, 0);
    states.push(LayoutByteState::INITIAL);
    bfs.push_back(LayoutByteState::INITIAL);

    let probe_bytes: Vec<u8> = (0u8..=127u8).chain(std::iter::once(0xC3u8)).collect();
    while let Some(st) = bfs.pop_front() {
        for &b in &probe_bytes {
            let (nxt, _) = step_layout_byte(st, b, &forbidden_set);
            if let std::collections::hash_map::Entry::Vacant(e) = state_to_idx.entry(nxt) {
                let idx = states.len();
                e.insert(idx);
                states.push(nxt);
                bfs.push_back(nxt);
            }
        }
        let (stop_nxt, _) = step_layout_stop(st);
        if let std::collections::hash_map::Entry::Vacant(e) = state_to_idx.entry(stop_nxt) {
            let idx = states.len();
            e.insert(idx);
            states.push(stop_nxt);
            bfs.push_back(stop_nxt);
        }
    }

    let num_layout_states = states.len();
    let mut byte_next = vec![[0usize; 256]; num_layout_states];
    let mut byte_delta = vec![[[0i32; BASE_LAYOUT_COUNTERS]; 256]; num_layout_states];
    let mut stop_next = vec![0i32; num_layout_states];
    let mut stop_delta = vec![[0i32; BASE_LAYOUT_COUNTERS]; num_layout_states];
    let mut layout_stop_sentence_bonus = vec![0i32; num_layout_states];

    for (s_idx, &st) in states.iter().enumerate() {
        for b in 0u16..=255u16 {
            let bu8 = b as u8;
            let (nxt, d) = step_layout_byte(st, bu8, &forbidden_set);
            byte_next[s_idx][bu8 as usize] = state_to_idx[&nxt];
            byte_delta[s_idx][bu8 as usize] = d;
        }
        let (snxt, sd) = step_layout_stop(st);
        stop_next[s_idx] = state_to_idx[&snxt] as i32;
        stop_delta[s_idx] = sd;
        layout_stop_sentence_bonus[s_idx] = sd[CounterIndex::Sentences.idx()];
    }

    type LayoutProfile = Vec<(i32, [i32; BASE_LAYOUT_COUNTERS])>;
    let mut layout_prof_to_cls: HashMap<LayoutProfile, i32> = HashMap::new();
    let mut layout_profiles: Vec<LayoutProfile> = Vec::new();
    let mut inline_layout_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();

    let noop_prof: LayoutProfile = (0..num_layout_states)
        .map(|s| (s as i32, [0i32; BASE_LAYOUT_COUNTERS]))
        .collect();
    layout_prof_to_cls.insert(noop_prof.clone(), 0);
    layout_profiles.push(noop_prof);

    let stop_prof: LayoutProfile = (0..num_layout_states)
        .map(|s| (stop_next[s], stop_delta[s]))
        .collect();
    let stop_cls_id = *layout_prof_to_cls.entry(stop_prof.clone()).or_insert_with(|| {
        let id = layout_profiles.len() as i32;
        layout_profiles.push(stop_prof);
        id
    });

    let mut tok_layout_class = vec![0i32; vocab_size];
    let mut tok_constraint_bits = vec![0i32; vocab_size];

    for tid in 0..vocab_size {
        if is_stop_by_id[tid] {
            tok_layout_class[tid] = stop_cls_id;
            tok_constraint_bits[tid] = TOK_BIT_IS_STOP;
            continue;
        }
        if is_special_by_id[tid] || piece_bytes_by_id[tid].is_empty() {
            tok_layout_class[tid] = 0;
            continue;
        }
        let piece = piece_bytes_by_id[tid].as_slice();
        let mut bits = 0i32;
        if piece.contains(&b',') {
            bits |= TOK_BIT_HAS_COMMA;
        }
        if piece.iter().any(|&b| forbidden_set[b as usize]) {
            bits |= TOK_BIT_HAS_FORBIDDEN;
        }
        if piece.iter().any(u8::is_ascii_uppercase) {
            bits |= TOK_BIT_HAS_ASCII_UPPER;
        }
        if piece.iter().any(u8::is_ascii_lowercase) {
            bits |= TOK_BIT_HAS_ASCII_LOWER;
        }
        tok_constraint_bits[tid] = bits;

        let inline_key = canonicalize_layout_piece_inline(piece, &forbidden_set);
        if let Some(key) = inline_key {
            if let Some(&cached_cls) = inline_layout_cache.get(&key) {
                tok_layout_class[tid] = cached_cls;
                continue;
            }
        }
        let scan_slice: &[u8] = if let Some((ref buf, len)) = inline_key {
            &buf[..len]
        } else {
            piece
        };
        let mut prof = Vec::with_capacity(num_layout_states);
        for s0 in 0..num_layout_states {
            let mut cur = s0;
            let mut acc_d = [0i32; BASE_LAYOUT_COUNTERS];
            for &b in scan_slice {
                let d = byte_delta[cur][b as usize];
                for (acc_c, &dc) in acc_d.iter_mut().zip(&d) {
                    *acc_c += dc;
                }
                cur = byte_next[cur][b as usize];
            }
            prof.push((cur as i32, acc_d));
        }
        let cls_id = *layout_prof_to_cls.entry(prof.clone()).or_insert_with(|| {
            let id = layout_profiles.len() as i32;
            layout_profiles.push(prof);
            id
        });
        if let Some(key) = inline_key {
            inline_layout_cache.insert(key, cls_id);
        }
        tok_layout_class[tid] = cls_id;
    }

    let num_layout_classes = layout_profiles.len();
    let mut layout_next_state = vec![0i32; num_layout_states * num_layout_classes];
    let mut layout_deltas =
        vec![0i32; num_layout_states * num_layout_classes * BASE_LAYOUT_COUNTERS];
    for (cls, prof) in layout_profiles.iter().enumerate() {
        for (s, (nxt, d)) in prof.iter().enumerate() {
            layout_next_state[s * num_layout_classes + cls] = *nxt;
            let base = (s * num_layout_classes + cls) * BASE_LAYOUT_COUNTERS;
            layout_deltas[base..base + BASE_LAYOUT_COUNTERS].copy_from_slice(d);
        }
    }

    // 2. Structural 3-counter Mealy (`Highlights`, `TitleAngles`, `SixStarSeps`).
    let mut struct_to_idx: HashMap<StructByteState, usize> = HashMap::new();
    let mut struct_states = vec![StructByteState::INITIAL];
    struct_to_idx.insert(StructByteState::INITIAL, 0);
    let mut s_bfs = VecDeque::from([StructByteState::INITIAL]);
    let struct_probe = [b'*', b'<', b'>', b'\n', b'\r', b' ', b'a'];
    while let Some(st) = s_bfs.pop_front() {
        for &b in &struct_probe {
            let (nxt, _) = step_struct_byte(st, b);
            if let std::collections::hash_map::Entry::Vacant(e) = struct_to_idx.entry(nxt) {
                let idx = struct_states.len();
                e.insert(idx);
                struct_states.push(nxt);
                s_bfs.push_back(nxt);
            }
        }
    }
    let num_struct_states = struct_states.len();
    let mut s_byte_next = vec![[0usize; 256]; num_struct_states];
    let mut s_byte_delta = vec![[[0i32; NUM_STRUCT_COUNTERS]; 256]; num_struct_states];
    for (si, &st) in struct_states.iter().enumerate() {
        for b in 0u16..=255u16 {
            let bu8 = b as u8;
            let (nxt, d) = step_struct_byte(st, bu8);
            s_byte_next[si][bu8 as usize] = struct_to_idx[&nxt];
            s_byte_delta[si][bu8 as usize] = d;
        }
    }

    type StructProfile = Vec<(i32, [i32; NUM_STRUCT_COUNTERS])>;
    let mut struct_prof_to_cls: HashMap<StructProfile, i32> = HashMap::new();
    let mut struct_profiles: Vec<StructProfile> = Vec::new();
    let mut inline_struct_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();
    let struct_noop: StructProfile = (0..num_struct_states)
        .map(|s| (s as i32, [0i32; NUM_STRUCT_COUNTERS]))
        .collect();
    struct_prof_to_cls.insert(struct_noop.clone(), 0);
    struct_profiles.push(struct_noop);

    // 3. JSON container/fence Mealy.
    let mut json_to_idx: HashMap<JsonByteState, usize> = HashMap::new();
    let mut json_states = vec![JsonByteState::INITIAL, JsonByteState::INVALID];
    json_to_idx.insert(JsonByteState::INITIAL, 0);
    json_to_idx.insert(JsonByteState::INVALID, 1);
    let mut j_bfs = VecDeque::from([JsonByteState::INITIAL, JsonByteState::INVALID]);
    let json_probe = [b'{', b'}', b'[', b']', b'"', b'\\', b'`', b'\n', b' ', b'a'];
    while let Some(st) = j_bfs.pop_front() {
        for &b in &json_probe {
            let nxt = step_json_byte(st, b);
            if let std::collections::hash_map::Entry::Vacant(e) = json_to_idx.entry(nxt) {
                let idx = json_states.len();
                e.insert(idx);
                json_states.push(nxt);
                j_bfs.push_back(nxt);
            }
        }
    }
    let num_json_states = json_states.len();
    let json_invalid_state = json_to_idx[&JsonByteState::INVALID] as i32;
    let mut j_byte_next = vec![[0usize; 256]; num_json_states];
    let mut json_valid_stop = vec![0i32; num_json_states];
    for (ji, &st) in json_states.iter().enumerate() {
        json_valid_stop[ji] = i32::from(st.is_valid_stop());
        for b in 0u16..=255u16 {
            let bu8 = b as u8;
            j_byte_next[ji][bu8 as usize] = json_to_idx[&step_json_byte(st, bu8)];
        }
    }
    let mut json_prof_to_cls: HashMap<Vec<i32>, i32> = HashMap::new();
    let mut json_profiles: Vec<Vec<i32>> = Vec::new();
    let mut inline_json_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();
    let json_noop: Vec<i32> = (0..num_json_states).map(|s| s as i32).collect();
    json_prof_to_cls.insert(json_noop.clone(), 0);
    json_profiles.push(json_noop);

    // 4. Turn-boundary Mealy (`turn_next_state`, `turn_events`, `turn_state_flags`).
    let num_turn_states = NUM_TURN_STATES_RAW;
    let turn_state_flags: Vec<i32> = (0..num_turn_states)
        .map(|s| turn_state_flag_bits(s as u8))
        .collect();
    type TurnProfile = Vec<(i32, i32)>;
    let mut turn_prof_to_cls: HashMap<TurnProfile, i32> = HashMap::new();
    let mut turn_profiles: Vec<TurnProfile> = Vec::new();
    let mut inline_turn_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();
    let mut piece_turn_cache: HashMap<&[u8], i32> = HashMap::new();

    let turn_noop: TurnProfile = (0..num_turn_states).map(|s| (s as i32, 0)).collect();
    turn_prof_to_cls.insert(turn_noop.clone(), 0);
    turn_profiles.push(turn_noop);

    // Generic plain body byte `'x'` fast-path class for tokens without turn header characters:
    let mut plain_turn_prof = Vec::with_capacity(num_turn_states);
    for s0 in 0..num_turn_states {
        let (nxt, ev) = step_turn_byte(s0 as u8, b'x');
        plain_turn_prof.push((i32::from(nxt), ev));
    }
    let plain_turn_cls = *turn_prof_to_cls
        .entry(plain_turn_prof.clone())
        .or_insert_with(|| {
            let id = turn_profiles.len() as i32;
            turn_profiles.push(plain_turn_prof);
            id
        });

    // 5. Prompt integer & prompt rule-latch Mealy automata.
    let prompt_int_auto = build_prompt_int_automaton();
    let num_prompt_int_states = if enable_ifeval_prompt_latches {
        prompt_int_auto.num_states
    } else {
        1
    };
    type IntProfile = Vec<[i32; 5]>;
    let mut int_prof_to_cls: HashMap<IntProfile, i32> = HashMap::new();
    let mut int_profiles: Vec<IntProfile> = Vec::new();
    let mut piece_int_cache: HashMap<&[u8], i32> = HashMap::new();
    let int_noop: IntProfile = (0..num_prompt_int_states)
        .map(|s| [s as i32, if s == 1 { 1 } else { 0 }, 0, -1, 0])
        .collect();
    int_prof_to_cls.insert(int_noop.clone(), 0);
    int_profiles.push(int_noop);

    // Fast-path classes for `[b'x']` and `[b' ', b'x']` on irrelevant non-digit/non-number-word tokens:
    let (plain_word_int_cls, space_word_int_cls) = if enable_ifeval_prompt_latches {
        let p1: IntProfile = (0..num_prompt_int_states)
            .map(|s| prompt_int_auto.eval_piece_from(s, b"x"))
            .collect();
        let c1 = *int_prof_to_cls.entry(p1.clone()).or_insert_with(|| {
            let id = int_profiles.len() as i32;
            int_profiles.push(p1);
            id
        });
        let p2: IntProfile = (0..num_prompt_int_states)
            .map(|s| prompt_int_auto.eval_piece_from(s, b" x"))
            .collect();
        let c2 = *int_prof_to_cls.entry(p2.clone()).or_insert_with(|| {
            let id = int_profiles.len() as i32;
            int_profiles.push(p2);
            id
        });
        (c1, c2)
    } else {
        (0, 0)
    };

    let (num_prompt_latch_states, pl_sym_next, pl_sym_hits) =
        build_minimized_prompt_latch_mealy(enable_ifeval_prompt_latches);
    type LatchProfile = Vec<(i32, i32)>;
    let mut pl_prof_to_cls: HashMap<LatchProfile, i32> = HashMap::new();
    let mut pl_profiles: Vec<LatchProfile> = Vec::new();
    let mut inline_pl_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();
    let pl_noop: LatchProfile = (0..num_prompt_latch_states).map(|s| (s as i32, 0)).collect();
    pl_prof_to_cls.insert(pl_noop.clone(), 0);
    pl_profiles.push(pl_noop);

    let mut tok_ifeval_cls = vec![0i32; vocab_size * NUM_IFEVAL_TOK_COLS];

    for tid in 0..vocab_size {
        let piece = piece_bytes_by_id[tid].as_slice();
        let col_base = tid * NUM_IFEVAL_TOK_COLS;

        // Turn class runs on ALL non-empty tokens (including special `<|im_start|>`, `<think>`, `</think>`!):
        let t_key = canonicalize_turn_piece(piece);
        let turn_cls = if piece.is_empty() {
            0
        } else if !piece.iter().any(|&b| is_turn_relevant_byte(b)) {
            plain_turn_cls
        } else if let Some(key) = t_key.filter(|k| inline_turn_cache.contains_key(k)) {
            inline_turn_cache[&key]
        } else if let Some(&cached) = piece_turn_cache.get(piece) {
            cached
        } else {
            let scan: &[u8] = if let Some((ref buf, len)) = t_key {
                &buf[..len]
            } else {
                piece
            };
            let mut tprof = Vec::with_capacity(num_turn_states);
            for s0 in 0..num_turn_states {
                let mut cur = s0 as u8;
                let mut agg_evt = TURN_EVT_NONE;
                for &b in scan {
                    let (nxt, bevt) = step_turn_byte(cur, b);
                    agg_evt = match bevt {
                        TURN_EVT_ENTER_ASST => TURN_EVT_ENTER_ASST,
                        TURN_EVT_ENTER_THINK => TURN_EVT_ENTER_THINK,
                        TURN_EVT_KEEP_START => {
                            if agg_evt == TURN_EVT_ENTER_ASST {
                                TURN_EVT_ENTER_ASST
                            } else {
                                TURN_EVT_KEEP_START
                            }
                        }
                        _ => TURN_EVT_NONE,
                    };
                    cur = nxt;
                }
                tprof.push((i32::from(cur), agg_evt));
            }
            let cid = *turn_prof_to_cls.entry(tprof.clone()).or_insert_with(|| {
                let id = turn_profiles.len() as i32;
                turn_profiles.push(tprof);
                id
            });
            if let Some(key) = t_key {
                inline_turn_cache.insert(key, cid);
            } else {
                piece_turn_cache.insert(piece, cid);
            }
            cid
        };
        tok_ifeval_cls[col_base + 2] = turn_cls;

        if is_stop_by_id[tid] || is_special_by_id[tid] || piece.is_empty() {
            continue;
        }

        // Structural class:
        let s_key = canonicalize_struct_piece(piece);
        let s_cls = if let Some(key) = s_key.filter(|k| inline_struct_cache.contains_key(k)) {
            inline_struct_cache[&key]
        } else {
            let scan: &[u8] = if let Some((ref buf, len)) = s_key {
                &buf[..len]
            } else {
                piece
            };
            let mut sprof = Vec::with_capacity(num_struct_states);
            for s0 in 0..num_struct_states {
                let mut cur = s0;
                let mut acc = [0i32; NUM_STRUCT_COUNTERS];
                for &b in scan {
                    let d = s_byte_delta[cur][b as usize];
                    acc[0] += d[0];
                    acc[1] += d[1];
                    acc[2] += d[2];
                    cur = s_byte_next[cur][b as usize];
                }
                sprof.push((cur as i32, acc));
            }
            let cid = *struct_prof_to_cls.entry(sprof.clone()).or_insert_with(|| {
                let id = struct_profiles.len() as i32;
                struct_profiles.push(sprof);
                id
            });
            if let Some(key) = s_key {
                inline_struct_cache.insert(key, cid);
            }
            cid
        };
        tok_ifeval_cls[col_base] = s_cls;

        // JSON class:
        let j_key = canonicalize_json_piece(piece);
        let j_cls = if let Some(key) = j_key.filter(|k| inline_json_cache.contains_key(k)) {
            inline_json_cache[&key]
        } else {
            let scan: &[u8] = if let Some((ref buf, len)) = j_key {
                &buf[..len]
            } else {
                piece
            };
            let mut jprof = Vec::with_capacity(num_json_states);
            for s0 in 0..num_json_states {
                let mut cur = s0;
                for &b in scan {
                    cur = j_byte_next[cur][b as usize];
                }
                jprof.push(cur as i32);
            }
            let cid = *json_prof_to_cls.entry(jprof.clone()).or_insert_with(|| {
                let id = json_profiles.len() as i32;
                json_profiles.push(jprof);
                id
            });
            if let Some(key) = j_key {
                inline_json_cache.insert(key, cid);
            }
            cid
        };
        tok_ifeval_cls[col_base + 1] = j_cls;

        if enable_ifeval_prompt_latches {
            // Prompt integer class (pure `(optional ws + 1..4 digits)` tokens use `lexer_table` cols 18..21 directly!):
            let trimmed_ws = {
                let mut k = 0usize;
                while k < piece.len() && matches!(piece[k], b' ' | b'\t') {
                    k += 1;
                }
                &piece[k..]
            };
            let is_primary_digit_tok =
                (1..=4).contains(&trimmed_ws.len()) && trimmed_ws.iter().all(u8::is_ascii_digit);
            let ls = piece[0] == b' ';
            let body = if ls { &piece[1..] } else { piece };
            let is_ident_body = !body.is_empty()
                && (body[0].is_ascii_alphabetic() || body[0] == b'_' || body[0] >= 0x80)
                && body
                    .iter()
                    .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80);
            let is_irrel_word = is_ident_body
                && (!prompt_int_auto.relevant_alpha[body[0] as usize]
                    || (ls && body.iter().any(|&b| !b.is_ascii_alphabetic())));
            let pi_cls = if is_primary_digit_tok {
                0
            } else if is_irrel_word {
                if ls {
                    space_word_int_cls
                } else {
                    plain_word_int_cls
                }
            } else if let Some(&cached) = piece_int_cache.get(piece) {
                cached
            } else {
                let iprof: IntProfile = (0..num_prompt_int_states)
                    .map(|s| prompt_int_auto.eval_piece_from(s, piece))
                    .collect();
                let cid = *int_prof_to_cls.entry(iprof.clone()).or_insert_with(|| {
                    let id = int_profiles.len() as i32;
                    int_profiles.push(iprof);
                    id
                });
                piece_int_cache.insert(piece, cid);
                cid
            };
            tok_ifeval_cls[col_base + 3] = pi_cls;

            // Prompt rule-latch class (stack-cached by canonical `PromptSym` sequence!):
            let pl_key = canonicalize_prompt_syms_inline(piece);
            let pl_cls = if let Some(key) = pl_key.filter(|k| inline_pl_cache.contains_key(k)) {
                inline_pl_cache[&key]
            } else {
                let mut lprof = Vec::with_capacity(num_prompt_latch_states);
                if let Some((ref sym_buf, sym_len)) = pl_key {
                    for s0 in 0..num_prompt_latch_states {
                        let mut cur = s0;
                        let mut mask = 0i32;
                        for &sym in &sym_buf[..sym_len] {
                            let si = sym as usize;
                            mask |= pl_sym_hits[cur][si];
                            cur = pl_sym_next[cur][si];
                        }
                        lprof.push((cur as i32, mask));
                    }
                } else {
                    for s0 in 0..num_prompt_latch_states {
                        let mut cur = s0;
                        let mut mask = 0i32;
                        let mut prev = usize::MAX;
                        for &b in piece {
                            let si = byte_to_prompt_sym(b);
                            if (si == PSYM_SPACE || si == PSYM_NUM) && si == prev {
                                continue;
                            }
                            prev = si;
                            mask |= pl_sym_hits[cur][si];
                            cur = pl_sym_next[cur][si];
                        }
                        lprof.push((cur as i32, mask));
                    }
                }
                let cid = *pl_prof_to_cls.entry(lprof.clone()).or_insert_with(|| {
                    let id = pl_profiles.len() as i32;
                    pl_profiles.push(lprof);
                    id
                });
                if let Some(key) = pl_key {
                    inline_pl_cache.insert(key, cid);
                }
                cid
            };
            tok_ifeval_cls[col_base + 4] = pl_cls;
        }
    }

    let num_struct_classes = struct_profiles.len();
    let mut struct_next_state = vec![0i32; num_struct_states * num_struct_classes];
    let mut struct_deltas =
        vec![0i32; num_struct_states * num_struct_classes * NUM_STRUCT_COUNTERS];
    for (cls, prof) in struct_profiles.iter().enumerate() {
        for (s, (nxt, d)) in prof.iter().enumerate() {
            struct_next_state[s * num_struct_classes + cls] = *nxt;
            let base = (s * num_struct_classes + cls) * NUM_STRUCT_COUNTERS;
            struct_deltas[base..base + NUM_STRUCT_COUNTERS].copy_from_slice(d);
        }
    }

    let num_json_classes = json_profiles.len();
    let mut json_next_state = vec![0i32; num_json_states * num_json_classes];
    for (cls, prof) in json_profiles.iter().enumerate() {
        for (s, &nxt) in prof.iter().enumerate() {
            json_next_state[s * num_json_classes + cls] = nxt;
        }
    }

    let num_turn_classes = turn_profiles.len();
    let mut turn_next_state = vec![0i32; num_turn_states * num_turn_classes];
    let mut turn_events = vec![0i32; num_turn_states * num_turn_classes];
    for (cls, prof) in turn_profiles.iter().enumerate() {
        for (s, &(nxt, ev)) in prof.iter().enumerate() {
            turn_next_state[s * num_turn_classes + cls] = nxt;
            turn_events[s * num_turn_classes + cls] = ev;
        }
    }

    let num_prompt_int_classes = int_profiles.len();
    let mut prompt_int_act = vec![0i32; num_prompt_int_states * num_prompt_int_classes * 5];
    for (cls, prof) in int_profiles.iter().enumerate() {
        for (s, act) in prof.iter().enumerate() {
            let base = (s * num_prompt_int_classes + cls) * 5;
            prompt_int_act[base..base + 5].copy_from_slice(act);
        }
    }

    let num_prompt_latch_classes = pl_profiles.len();
    let mut prompt_latch_next_state =
        vec![0i32; num_prompt_latch_states * num_prompt_latch_classes];
    let mut prompt_latch_rule_hits =
        vec![0i32; num_prompt_latch_states * num_prompt_latch_classes];
    for (cls, prof) in pl_profiles.iter().enumerate() {
        for (s, &(nxt, m)) in prof.iter().enumerate() {
            let idx = s * num_prompt_latch_classes + cls;
            prompt_latch_next_state[idx] = nxt;
            prompt_latch_rule_hits[idx] = m;
        }
    }

    // 6. Forced step-0 prefix tokenizations (`"` and `{`):
    let mut by_bytes: HashMap<&[u8], u32> = HashMap::new();
    let mut max_tok_len = 1usize;
    for (id, piece) in piece_bytes_by_id.iter().enumerate() {
        if is_special_by_id[id] || is_stop_by_id[id] || piece.is_empty() || piece.len() > 8 {
            continue;
        }
        max_tok_len = max_tok_len.max(piece.len());
        by_bytes
            .entry(piece.as_slice())
            .and_modify(|cur| *cur = (*cur).min(id as u32))
            .or_insert(id as u32);
    }
    let mut ifeval_emit_prefixes = Vec::with_capacity(2 * EMIT_ROW_WIDTH);
    ifeval_emit_prefixes.extend_from_slice(&encode_optional_prefix_row(&by_bytes, max_tok_len, b"\""));
    ifeval_emit_prefixes.extend_from_slice(&encode_optional_prefix_row(&by_bytes, max_tok_len, b"{"));

    // 7. Compile Aho-Corasick multi-keyword Mealy tables.
    let num_keywords = spec.keywords.len();
    let k_eff = num_keywords.max(1);
    let (num_kw_states, kw_byte_next, kw_byte_hits) =
        build_aho_corasick_byte_mealy(&spec.keywords, spec.keywords_case_insensitive);

    let mut relevant_kw_byte = [false; 256];
    for kw in &spec.keywords {
        for &b in kw.as_bytes() {
            if spec.keywords_case_insensitive {
                relevant_kw_byte[b.to_ascii_lowercase() as usize] = true;
                relevant_kw_byte[b.to_ascii_uppercase() as usize] = true;
            } else {
                relevant_kw_byte[b as usize] = true;
            }
        }
    }

    type KwProfile = Vec<(i32, Vec<i32>)>;
    let mut kw_prof_to_cls: HashMap<KwProfile, i32> = HashMap::new();
    let mut kw_profiles: Vec<KwProfile> = Vec::new();

    let kw_noop_prof: KwProfile = (0..num_kw_states)
        .map(|s| (s as i32, vec![0i32; k_eff]))
        .collect();
    kw_prof_to_cls.insert(kw_noop_prof.clone(), 0);
    kw_profiles.push(kw_noop_prof);

    let kw_reset_prof: KwProfile = (0..num_kw_states)
        .map(|_| (0i32, vec![0i32; k_eff]))
        .collect();
    let kw_reset_cls = *kw_prof_to_cls.entry(kw_reset_prof.clone()).or_insert_with(|| {
        let id = kw_profiles.len() as i32;
        kw_profiles.push(kw_reset_prof);
        id
    });

    let mut tok_kw_class = vec![0i32; vocab_size];
    let mut piece_kw_cache: HashMap<&[u8], i32> = HashMap::new();
    let mut seen_relevant = HashSet::new();
    if num_keywords > 0 {
        for (b, &is_rel) in relevant_kw_byte.iter().enumerate() {
            if is_rel {
                seen_relevant.insert(b as u8);
            }
        }
    }

    for tid in 0..vocab_size {
        if is_special_by_id[tid] || is_stop_by_id[tid] || piece_bytes_by_id[tid].is_empty() {
            tok_kw_class[tid] = 0;
            continue;
        }
        if num_keywords == 0 {
            tok_kw_class[tid] = 0;
            continue;
        }
        let piece = piece_bytes_by_id[tid].as_slice();
        if !piece.iter().any(|b| seen_relevant.contains(b)) {
            tok_kw_class[tid] = kw_reset_cls;
            continue;
        }
        if let Some(&cached) = piece_kw_cache.get(piece) {
            tok_kw_class[tid] = cached;
            continue;
        }
        let mut prof = Vec::with_capacity(num_kw_states);
        for s0 in 0..num_kw_states {
            let mut cur = s0;
            let mut hits = vec![0i32; k_eff];
            for &b in piece {
                let dh = &kw_byte_hits[cur][b as usize];
                for (hk, &dhk) in hits.iter_mut().zip(dh) {
                    *hk += dhk;
                }
                cur = kw_byte_next[cur][b as usize];
            }
            prof.push((cur as i32, hits));
        }
        let cls_id = *kw_prof_to_cls.entry(prof.clone()).or_insert_with(|| {
            let id = kw_profiles.len() as i32;
            kw_profiles.push(prof);
            id
        });
        piece_kw_cache.insert(piece, cls_id);
        tok_kw_class[tid] = cls_id;
    }

    let num_kw_classes = kw_profiles.len();
    let mut kw_next_state = vec![0i32; num_kw_states * num_kw_classes];
    let mut kw_deltas = vec![0i32; num_kw_states * num_kw_classes * k_eff];
    for (cls, prof) in kw_profiles.iter().enumerate() {
        for (s, (nxt, h)) in prof.iter().enumerate() {
            kw_next_state[s * num_kw_classes + cls] = *nxt;
            let base = (s * num_kw_classes + cls) * k_eff;
            kw_deltas[base..base + k_eff].copy_from_slice(h);
        }
    }

    CompiledMealyTables {
        num_layout_states,
        num_layout_classes,
        layout_next_state,
        layout_deltas,
        layout_stop_sentence_bonus,
        num_kw_states,
        num_kw_classes,
        num_keywords,
        kw_next_state,
        kw_deltas,
        num_struct_states,
        num_struct_classes,
        struct_next_state,
        struct_deltas,
        num_json_states,
        num_json_classes,
        json_invalid_state,
        json_next_state,
        json_valid_stop,
        num_turn_states,
        num_turn_classes,
        turn_asst_after_imstart_state: i32::from(TURN_ASST_AFTER_IMSTART),
        turn_asst_locked_state: i32::from(TURN_ASST_LOCKED),
        turn_next_state,
        turn_events,
        turn_state_flags,
        num_prompt_int_states,
        num_prompt_int_classes,
        prompt_int_act,
        num_prompt_latch_states,
        num_prompt_latch_classes,
        num_prompt_latch_rules: NUM_PROMPT_RULES,
        prompt_latch_next_state,
        prompt_latch_rule_hits,
        ifeval_emit_prefixes,
        tok_constraint_bits,
        tok_layout_class,
        tok_kw_class,
        tok_ifeval_cls,
    }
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
        for (k, &min_k) in constraints.min_keyword_counts_before_stop.iter().enumerate() {
            let have = kw_counters.get(k).copied().unwrap_or(0);
            if have < min_k {
                block_stop = true;
            }
        }
        if block_stop {
            active_forbid_bits |= TOK_BIT_IS_STOP;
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
                let sep_delta =
                    self.struct_deltas[(st_idx * self.num_struct_classes + st_cls) * NUM_STRUCT_COUNTERS + 2];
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
