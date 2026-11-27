//! Universal BPE Chunk Lexer (`tensor_vm::lexer`).
//!
//! Compiles any HuggingFace `tokenizer.json` (`ByteLevel`, `Metaspace`, `<0xXX>`, `added_tokens`)
//! or explicit `(token_id, piece_bytes)` vocabulary in `< 0.2s` into a fixed `[VocabSize, NUM_LEX_ATTRS]`
//! `i32` lookup table plus canonical `Base-1000` `digit_emit_table` projections.

use crate::tensor_vm::{
    automaton::{CompiledMealyTables, MealyTokenClassAssignment},
    TensorVmError,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Number of micro-instruction slots unpacked per BPE token (`0` data-dependent branches).
pub const MICRO_SLOTS: usize = 6;
/// Fixed column count of `lexer_table` (`[VocabSize, 24]` `i32`).
pub const NUM_LEX_ATTRS: usize = MICRO_SLOTS * 3 + 6;
/// Width of every emission row `[tok_count, t0, t1, t2, t3]` (`i32`).
pub const EMIT_ROW_WIDTH: usize = 5;

/// Column indices in `lexer_table` (`[VocabSize, 24]`).
pub const COL_UOP_KIND_BASE: usize = 0;
pub const COL_UOP_ARG0_BASE: usize = MICRO_SLOTS;
pub const COL_UOP_ARG1_BASE: usize = MICRO_SLOTS * 2;
pub const COL_LEADING_SPACE: usize = MICRO_SLOTS * 3;
pub const COL_PRIMARY_NUM_DIGITS: usize = MICRO_SLOTS * 3 + 1;
pub const COL_PRIMARY_INT_VAL: usize = MICRO_SLOTS * 3 + 2;
pub const COL_WORD_STARTS: usize = MICRO_SLOTS * 3 + 3;
pub const COL_LAYOUT_MEALY_CLASS: usize = MICRO_SLOTS * 3 + 4;
pub const COL_KW_MEALY_CLASS: usize = MICRO_SLOTS * 3 + 5;

/// Number of states in the cross-token boolean/identifier keyword DFA (`0..19`).
pub const NUM_BOOL_KW_STATES: usize = 19;

pub const BOOL_KW_STATE_START: i32 = 0;
pub const BOOL_KW_STATE_TRUE: i32 = 4;
pub const BOOL_KW_STATE_FALSE: i32 = 9;
pub const BOOL_KW_STATE_AND: i32 = 12;
pub const BOOL_KW_STATE_OR: i32 = 14;
pub const BOOL_KW_STATE_NOT: i32 = 17;
pub const BOOL_KW_STATE_OTHER_WORD: i32 = 18;

const STANDARD_STOP_STRINGS: &[&str] = &[
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>",
    "</s>",
    "<|eot_id|>",
    "<|end|>",
];

/// Exhaustive micro-operation opcode emitted into slots `0..MICRO_SLOTS` of `lexer_table`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(i32)]
pub enum MicroOpKind {
    Nop = 0,
    Space = 1,
    Newline = 2,
    Digits = 3,
    Dot = 4,
    SentencePeriod = 5,
    OpAdd = 6,
    OpSub = 7,
    OpMul = 8,
    OpDiv = 9,
    OpFloorDiv = 10,
    OpMod = 11,
    OpEq = 12,
    LParen = 13,
    RParen = 14,
    Comma = 15,
    Colon = 16,
    WordChunk = 17,
    Stop = 18,
}

impl MicroOpKind {
    #[inline]
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }

    pub fn from_code(code: i32) -> Result<Self, TensorVmError> {
        match code {
            0 => Ok(Self::Nop),
            1 => Ok(Self::Space),
            2 => Ok(Self::Newline),
            3 => Ok(Self::Digits),
            4 => Ok(Self::Dot),
            5 => Ok(Self::SentencePeriod),
            6 => Ok(Self::OpAdd),
            7 => Ok(Self::OpSub),
            8 => Ok(Self::OpMul),
            9 => Ok(Self::OpDiv),
            10 => Ok(Self::OpFloorDiv),
            11 => Ok(Self::OpMod),
            12 => Ok(Self::OpEq),
            13 => Ok(Self::LParen),
            14 => Ok(Self::RParen),
            15 => Ok(Self::Comma),
            16 => Ok(Self::Colon),
            17 => Ok(Self::WordChunk),
            18 => Ok(Self::Stop),
            other => Err(TensorVmError::BundleIntegrity {
                tensor: "lexer_table".to_string(),
                detail: format!("unknown MicroOpKind code {other}"),
            }),
        }
    }
}

/// Single unpacked micro-instruction (`(kind, arg0, arg1)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroOp {
    pub kind: MicroOpKind,
    pub arg0: i32,
    pub arg1: i32,
}

impl MicroOp {
    pub const NOP: Self = Self {
        kind: MicroOpKind::Nop,
        arg0: 0,
        arg1: 0,
    };
}

/// Raw vocabulary entry passed into [`compile_bpe_chunk_lexer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VocabTokenEntry {
    pub token_id: u32,
    pub piece_bytes: Vec<u8>,
    pub is_special: bool,
    pub is_stop: bool,
}

/// Precompiled greedy BPE emission tables for `Base-1000` numbers and symbolic stack outputs.
///
/// Every row has fixed width [`EMIT_ROW_WIDTH`] (`[len, tok0, tok1, tok2, tok3]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigitEmitTables {
    /// `[1000, 5]`: `"0".."999"` without leading space or leading zeros (except `"0"`).
    pub head_nospace: Vec<i32>,
    /// `[1000, 5]`: `" 0".." 999"` with leading space.
    pub head_space: Vec<i32>,
    /// `[1000, 5]`: zero-padded 3-digit limb `"000".."999"` for interior/fractional limbs.
    pub full3: Vec<i32>,
    /// `[1000, 5]`: trailing-zero-stripped fractional tail (`"750" -> "75"`, `"075" -> "075"`, `"000" -> ""`).
    pub frac_tail: Vec<i32>,
    /// `[18, 5]` fixed symbolic & sign/dot rows:
    /// `0`: `"-"`, `1`: `" -"`, `2`: `"."`,
    /// `3`: `"True"`, `4`: `" True"`, `5`: `"False"`, `6`: `" False"`,
    /// `7`: `")"`, `8`: `" )"`, `9`: `"]"`, `10`: `" ]"`, `11`: `"}"`, `12`: `" }"`,
    /// `13`: `"valid"`, `14`: `" valid"`, `15`: `"invalid"`, `16`: `" invalid"`,
    /// `17`: `", "` (comma+space separator for `SequenceSort`).
    pub symbols: Vec<i32>,
}

pub const SYM_NEG_NOSPACE: usize = 0;
pub const SYM_NEG_SPACE: usize = 1;
pub const SYM_DOT: usize = 2;
pub const SYM_TRUE_NOSPACE: usize = 3;
pub const SYM_TRUE_SPACE: usize = 4;
pub const SYM_FALSE_NOSPACE: usize = 5;
pub const SYM_FALSE_SPACE: usize = 6;
pub const SYM_RPAREN_NOSPACE: usize = 7;
pub const SYM_RPAREN_SPACE: usize = 8;
pub const SYM_RBRACK_NOSPACE: usize = 9;
pub const SYM_RBRACK_SPACE: usize = 10;
pub const SYM_RBRACE_NOSPACE: usize = 11;
pub const SYM_RBRACE_SPACE: usize = 12;
pub const SYM_VALID_NOSPACE: usize = 13;
pub const SYM_VALID_SPACE: usize = 14;
pub const SYM_INVALID_NOSPACE: usize = 15;
pub const SYM_INVALID_SPACE: usize = 16;
pub const SYM_COMMA_SPACE: usize = 17;
pub const NUM_SYMBOL_EMIT_ROWS: usize = 18;

/// Compiled lexer lookup tables ready for `.safetensors` serialization and VM execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledLexerTables {
    pub vocab_size: usize,
    /// Flattened `[vocab_size, NUM_LEX_ATTRS]` `i32` table.
    pub lexer_table: Vec<i32>,
    /// Flattened `[NUM_BOOL_KW_STATES, num_bool_chunk_classes]` `i32` transition table for boolean/identifier words.
    pub bool_kw_trans: Vec<i32>,
    pub num_bool_chunk_classes: usize,
    pub digit_emit: DigitEmitTables,
    /// Decoded raw bytes per token ID (for fast test tokenization & debugging; excluded from `.safetensors`).
    pub piece_bytes_by_id: Vec<Vec<u8>>,
    pub is_special_by_id: Vec<bool>,
}

impl CompiledLexerTables {
    /// Read a single token's `[NUM_LEX_ATTRS]` row.
    #[inline]
    #[must_use]
    pub fn row(&self, token_id: u32) -> &[i32] {
        let base = (token_id as usize) * NUM_LEX_ATTRS;
        &self.lexer_table[base..base + NUM_LEX_ATTRS]
    }

    /// Greedy longest-match BPE/chunk tokenizer over `piece_bytes_by_id` for testing & reference runs.
    pub fn encode_text_greedy(&self, text: &str) -> Result<Vec<u32>, TensorVmError> {
        let bytes = text.as_bytes();
        let mut by_bytes: HashMap<&[u8], u32> = HashMap::new();
        let mut max_len = 1usize;
        for (id, piece) in self.piece_bytes_by_id.iter().enumerate() {
            if self.is_special_by_id[id] || piece.is_empty() {
                continue;
            }
            max_len = max_len.max(piece.len());
            by_bytes
                .entry(piece.as_slice())
                .and_modify(|cur| *cur = (*cur).min(id as u32))
                .or_insert(id as u32);
        }
        // Also allow exact literal stop strings like `<|im_end|>` to tokenize to their special IDs.
        let mut special_by_bytes: HashMap<&[u8], u32> = HashMap::new();
        for (id, piece) in self.piece_bytes_by_id.iter().enumerate() {
            if self.is_special_by_id[id] && !piece.is_empty() {
                max_len = max_len.max(piece.len());
                special_by_bytes.entry(piece.as_slice()).or_insert(id as u32);
            }
        }

        let mut out = Vec::new();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched: Option<(usize, u32)> = None;
            let hi = (i + max_len).min(bytes.len());
            if bytes[i] == b'<' {
                for end in (i + 1..=hi).rev() {
                    if let Some(&tid) = special_by_bytes.get(&bytes[i..end]) {
                        matched = Some((end - i, tid));
                        break;
                    }
                }
            }
            if matched.is_none() {
                for end in (i + 1..=hi).rev() {
                    if let Some(&tid) = by_bytes.get(&bytes[i..end]) {
                        matched = Some((end - i, tid));
                        break;
                    }
                }
            }
            let Some((step, tid)) = matched else {
                return Err(TensorVmError::MissingRequiredEmitToken(
                    String::from_utf8_lossy(&bytes[i..i + 1]).into_owned(),
                ));
            };
            out.push(tid);
            i += step;
        }
        Ok(out)
    }

    /// Decode a sequence of token IDs back into UTF-8 (lossy on split multibyte edges).
    #[must_use]
    pub fn decode_tokens(&self, token_ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &tid in token_ids {
            if let Some(piece) = self.piece_bytes_by_id.get(tid as usize) {
                raw.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// Step the 19-state boolean/identifier keyword DFA on a single ASCII byte.
#[inline]
#[must_use]
pub const fn step_bool_kw_dfa_byte(state: i32, b: u8) -> i32 {
    match (state, b) {
        (0, b'T') => 1,
        (1, b'r') => 2,
        (2, b'u') => 3,
        (3, b'e') => 4,
        (0, b'F') => 5,
        (5, b'a') => 6,
        (6, b'l') => 7,
        (7, b's') => 8,
        (8, b'e') => 9,
        (0, b'a') => 10,
        (10, b'n') => 11,
        (11, b'd') => 12,
        (0, b'o') => 13,
        (13, b'r') => 14,
        (0, b'n') => 15,
        (15, b'o') => 16,
        (16, b't') => 17,
        _ => BOOL_KW_STATE_OTHER_WORD,
    }
}

#[inline]
const fn is_word_or_ident_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b >= 0x80
}

#[derive(Debug, Clone)]
struct RawTokenScan {
    ops: [RawScanOp; MICRO_SLOTS],
    leading_space: i32,
    primary_num_digits: i32,
    primary_int_val: i32,
    word_starts: i32,
}

#[derive(Debug, Clone)]
enum RawScanOp {
    Fixed(MicroOp),
    WordBytes(Vec<u8>),
}

fn scan_piece_bytes(piece: &[u8], is_special: bool, is_stop: bool) -> RawTokenScan {
    let mut empty_ops = std::array::from_fn(|_| RawScanOp::Fixed(MicroOp::NOP));
    if is_stop {
        empty_ops[0] = RawScanOp::Fixed(MicroOp {
            kind: MicroOpKind::Stop,
            arg0: 0,
            arg1: 0,
        });
        return RawTokenScan {
            ops: empty_ops,
            leading_space: 0,
            primary_num_digits: 0,
            primary_int_val: 0,
            word_starts: 0,
        };
    }
    if is_special || piece.is_empty() {
        return RawTokenScan {
            ops: empty_ops,
            leading_space: 0,
            primary_num_digits: 0,
            primary_int_val: 0,
            word_starts: 0,
        };
    }

    let leading_space = i32::from(matches!(piece[0], b' ' | b'\t'));

    // Primary `(num_digits, int_val)` summary when token is optional spaces + 1..4 ASCII digits.
    let trimmed_lead = {
        let mut k = 0usize;
        while k < piece.len() && matches!(piece[k], b' ' | b'\t') {
            k += 1;
        }
        &piece[k..]
    };
    let (primary_num_digits, primary_int_val) =
        if (1..=4).contains(&trimmed_lead.len()) && trimmed_lead.iter().all(u8::is_ascii_digit) {
            let mut v = 0i32;
            for &d in trimmed_lead {
                v = v * 10 + i32::from(d - b'0');
            }
            (trimmed_lead.len() as i32, v)
        } else {
            (0, 0)
        };

    // Count intra-token word starts (assuming previous byte before token was non-word for standalone metric;
    // exact cross-token word count is tracked by `automaton::CompiledMealyTables`).
    let mut word_starts = 0i32;
    let mut in_w = false;
    for &b in piece {
        let w = b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
        if w && !in_w {
            word_starts += 1;
        }
        in_w = w;
    }

    let mut raw_list: Vec<RawScanOp> = Vec::with_capacity(MICRO_SLOTS);
    let mut i = 0usize;
    while i < piece.len() {
        let b = piece[i];
        match b {
            b' ' | b'\t' => {
                while i < piece.len() && matches!(piece[i], b' ' | b'\t') {
                    i += 1;
                }
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Space,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'\n' | b'\r' => {
                while i < piece.len() && matches!(piece[i], b'\n' | b'\r') {
                    i += 1;
                }
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Newline,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'0'..=b'9' => {
                let start = i;
                while i < piece.len() && piece[i].is_ascii_digit() {
                    i += 1;
                }
                for chunk in piece[start..i].chunks(4) {
                    let mut val = 0i32;
                    for &d in chunk {
                        val = val * 10 + i32::from(d - b'0');
                    }
                    raw_list.push(RawScanOp::Fixed(MicroOp {
                        kind: MicroOpKind::Digits,
                        arg0: val,
                        arg1: chunk.len() as i32,
                    }));
                }
            }
            b'.' => {
                i += 1;
                let next_is_ws = i < piece.len() && matches!(piece[i], b' ' | b'\t' | b'\n' | b'\r');
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: if next_is_ws {
                        MicroOpKind::SentencePeriod
                    } else {
                        MicroOpKind::Dot
                    },
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'!' | b'?' => {
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::SentencePeriod,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'+' => {
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpAdd,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'-' => {
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpSub,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'*' => {
                if i + 2 < piece.len() && piece[i + 1] == b'*' && piece[i + 2] == b'*' {
                    while i < piece.len() && piece[i] == b'*' {
                        i += 1;
                    }
                    raw_list.push(RawScanOp::Fixed(MicroOp {
                        kind: MicroOpKind::Newline,
                        arg0: 0,
                        arg1: 0,
                    }));
                } else {
                    i += 1;
                    raw_list.push(RawScanOp::Fixed(MicroOp {
                        kind: MicroOpKind::OpMul,
                        arg0: 0,
                        arg1: 0,
                    }));
                }
            }
            b'/' => {
                if i + 1 < piece.len() && piece[i + 1] == b'/' {
                    i += 2;
                    raw_list.push(RawScanOp::Fixed(MicroOp {
                        kind: MicroOpKind::OpFloorDiv,
                        arg0: 0,
                        arg1: 0,
                    }));
                } else {
                    i += 1;
                    raw_list.push(RawScanOp::Fixed(MicroOp {
                        kind: MicroOpKind::OpDiv,
                        arg0: 0,
                        arg1: 0,
                    }));
                }
            }
            b'%' => {
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpMod,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'=' => {
                i += 1;
                let has_trail_space =
                    i < piece.len() && matches!(piece[i], b' ' | b'\t') && piece[i..].iter().all(|c| matches!(c, b' ' | b'\t'));
                if has_trail_space {
                    i = piece.len();
                }
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpEq,
                    arg0: i32::from(has_trail_space),
                    arg1: 0,
                }));
            }
            b'(' | b'[' | b'{' => {
                let code = match b {
                    b'(' => 1,
                    b'[' => 2,
                    _ => 3,
                };
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::LParen,
                    arg0: code,
                    arg1: 0,
                }));
            }
            b')' | b']' | b'}' => {
                let code = match b {
                    b')' => 1,
                    b']' => 2,
                    _ => 3,
                };
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::RParen,
                    arg0: code,
                    arg1: 0,
                }));
            }
            b',' => {
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Comma,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b':' | b';' => {
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Colon,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            b'"' | b'\'' => {
                // Quotes delimit words/strings without corrupting brackets or math if standalone;
                // inside prose they act like word/colon separators.
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Colon,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            _ if is_word_or_ident_byte(b) => {
                let start = i;
                // Consume contiguous identifier run (including attached digits/hyphens like `x1`, `utf-8`).
                while i < piece.len()
                    && (is_word_or_ident_byte(piece[i]) || piece[i].is_ascii_digit())
                {
                    i += 1;
                }
                raw_list.push(RawScanOp::WordBytes(piece[start..i].to_vec()));
            }
            _ => {
                // Other punctuation (`$`, `#`, `@`, etc.): non-expression symbol -> reset via OtherWord + Space.
                i += 1;
                raw_list.push(RawScanOp::WordBytes(vec![b'?']));
            }
        }
    }

    // If a single pathological token exceeds `MICRO_SLOTS` (e.g. a 12-word BPE macro token),
    // collapse it safely into `WordBytes("?")` + trailing delimiter so it resets cleanly without partial math!
    if raw_list.len() > MICRO_SLOTS {
        let mut collapsed = std::array::from_fn(|_| RawScanOp::Fixed(MicroOp::NOP));
        collapsed[0] = RawScanOp::WordBytes(vec![b'?']);
        if matches!(piece.last(), Some(b' ' | b'\t' | b':')) {
            collapsed[1] = RawScanOp::Fixed(MicroOp {
                kind: MicroOpKind::Space,
                arg0: 0,
                arg1: 0,
            });
        } else if matches!(piece.last(), Some(b'\n' | b'\r')) {
            collapsed[1] = RawScanOp::Fixed(MicroOp {
                kind: MicroOpKind::Newline,
                arg0: 0,
                arg1: 0,
            });
        }
        return RawTokenScan {
            ops: collapsed,
            leading_space,
            primary_num_digits: 0,
            primary_int_val: 0,
            word_starts,
        };
    }

    for (dst, src) in empty_ops.iter_mut().zip(raw_list) {
        *dst = src;
    }
    RawTokenScan {
        ops: empty_ops,
        leading_space,
        primary_num_digits,
        primary_int_val,
        word_starts,
    }
}

fn encode_emit_row(
    by_bytes: &HashMap<&[u8], u32>,
    max_tok_len: usize,
    s: &str,
) -> Result<[i32; EMIT_ROW_WIDTH], TensorVmError> {
    if s.is_empty() {
        return Ok([0; EMIT_ROW_WIDTH]);
    }
    let bytes = s.as_bytes();
    // Dynamic-programming shortest-tokenization over `bytes` (tie-breaking toward greedy left-longest)
    // so every emitted limb/symbol fits strictly within `<= 4` tokens (`EMIT_ROW_WIDTH - 1`).
    let n = bytes.len();
    let mut dp_len = vec![usize::MAX; n + 1];
    let mut dp_next: Vec<Option<(usize, u32)>> = vec![None; n + 1];
    dp_len[n] = 0;
    for pos in (0..n).rev() {
        let hi = (pos + max_tok_len).min(n);
        for end in (pos + 1..=hi).rev() {
            if dp_len[end] == usize::MAX {
                continue;
            }
            if let Some(&tid) = by_bytes.get(&bytes[pos..end]) {
                let cand = 1 + dp_len[end];
                if cand < dp_len[pos] {
                    dp_len[pos] = cand;
                    dp_next[pos] = Some((end, tid));
                }
            }
        }
    }
    if dp_len[0] == usize::MAX {
        return Err(TensorVmError::MissingRequiredEmitToken(s.to_string()));
    }
    if dp_len[0] > EMIT_ROW_WIDTH - 1 {
        return Err(TensorVmError::InvalidVocabulary(format!(
            "string {s:?} requires {} tokens (> {} row cap)",
            dp_len[0],
            EMIT_ROW_WIDTH - 1
        )));
    }
    let mut row = [0i32; EMIT_ROW_WIDTH];
    row[0] = dp_len[0] as i32;
    let mut cur = 0usize;
    let mut slot = 1usize;
    while cur < n {
        let (next_pos, tid) = dp_next[cur].expect("dp path exists");
        row[slot] = tid as i32;
        slot += 1;
        cur = next_pos;
    }
    Ok(row)
}

fn build_digit_emit_tables(
    piece_bytes_by_id: &[Vec<u8>],
    is_special_by_id: &[bool],
) -> Result<DigitEmitTables, TensorVmError> {
    let mut by_bytes: HashMap<&[u8], u32> = HashMap::new();
    let mut max_tok_len = 1usize;
    for (id, piece) in piece_bytes_by_id.iter().enumerate() {
        if is_special_by_id[id] || piece.is_empty() || piece.len() > 8 {
            continue;
        }
        max_tok_len = max_tok_len.max(piece.len());
        by_bytes
            .entry(piece.as_slice())
            .and_modify(|cur| *cur = (*cur).min(id as u32))
            .or_insert(id as u32);
    }

    let mut head_nospace = Vec::with_capacity(1000 * EMIT_ROW_WIDTH);
    let mut head_space = Vec::with_capacity(1000 * EMIT_ROW_WIDTH);
    let mut full3 = Vec::with_capacity(1000 * EMIT_ROW_WIDTH);
    let mut frac_tail = Vec::with_capacity(1000 * EMIT_ROW_WIDTH);

    for v in 0..1000u32 {
        let s_head = v.to_string();
        let s_space = format!(" {v}");
        let s_full3 = format!("{v:03}");
        let s_frac = s_full3.trim_end_matches('0');

        head_nospace.extend_from_slice(&encode_emit_row(&by_bytes, max_tok_len, &s_head)?);
        head_space.extend_from_slice(&encode_emit_row(&by_bytes, max_tok_len, &s_space)?);
        full3.extend_from_slice(&encode_emit_row(&by_bytes, max_tok_len, &s_full3)?);
        frac_tail.extend_from_slice(&encode_emit_row(&by_bytes, max_tok_len, s_frac)?);
    }

    // Optional symbolic literals (`True`, `False`, `valid`, `invalid`, brackets, `, `) fall back to `[0; 5]`
    // if a minimal numeric-only synthetic vocabulary omits English letters, while `"-"`, `" -"`, `"."` are required.
    let required_syms = ["-", " -", "."];
    let optional_syms = [
        "True", " True", "False", " False", ")", " )", "]", " ]", "}", " }", "valid", " valid",
        "invalid", " invalid", ", ",
    ];
    let mut symbols = Vec::with_capacity(NUM_SYMBOL_EMIT_ROWS * EMIT_ROW_WIDTH);
    for s in required_syms {
        symbols.extend_from_slice(&encode_emit_row(&by_bytes, max_tok_len, s)?);
    }
    for s in optional_syms {
        let row = encode_emit_row(&by_bytes, max_tok_len, s).unwrap_or([0; EMIT_ROW_WIDTH]);
        symbols.extend_from_slice(&row);
    }

    Ok(DigitEmitTables {
        head_nospace,
        head_space,
        full3,
        frac_tail,
        symbols,
    })
}

/// Compile a [`CompiledLexerTables`] from raw [`VocabTokenEntry`] records and pre-assigned Mealy token classes.
pub fn compile_bpe_chunk_lexer(
    entries: &[VocabTokenEntry],
    mealy_classes: Option<&MealyTokenClassAssignment>,
) -> Result<CompiledLexerTables, TensorVmError> {
    if entries.is_empty() {
        return Err(TensorVmError::InvalidVocabulary(
            "vocabulary must not be empty".to_string(),
        ));
    }
    let max_id = entries
        .iter()
        .map(|e| e.token_id as usize)
        .max()
        .unwrap_or(0);
    let vocab_size = max_id + 1;

    let mut piece_bytes_by_id = vec![Vec::new(); vocab_size];
    let mut is_special_by_id = vec![true; vocab_size];
    let mut is_stop_by_id = vec![false; vocab_size];
    for entry in entries {
        let idx = entry.token_id as usize;
        piece_bytes_by_id[idx] = entry.piece_bytes.clone();
        is_special_by_id[idx] = entry.is_special;
        is_stop_by_id[idx] = entry.is_stop;
    }

    // Intern boolean/identifier word-chunk transition profiles `[i32; NUM_BOOL_KW_STATES]`.
    let mut profile_to_id: HashMap<[i32; NUM_BOOL_KW_STATES], i32> = HashMap::new();
    let mut profiles: Vec<[i32; NUM_BOOL_KW_STATES]> = Vec::new();
    // Class 0 = identity (unused placeholder), Class 1 = generic OtherWord.
    let id_profile: [i32; NUM_BOOL_KW_STATES] =
        std::array::from_fn(|s| s as i32);
    profile_to_id.insert(id_profile, 0);
    profiles.push(id_profile);
    let other_profile = [BOOL_KW_STATE_OTHER_WORD; NUM_BOOL_KW_STATES];
    profile_to_id.insert(other_profile, 1);
    profiles.push(other_profile);

    let mut lexer_table = vec![0i32; vocab_size * NUM_LEX_ATTRS];
    for tid in 0..vocab_size {
        let base = tid * NUM_LEX_ATTRS;
        let piece = piece_bytes_by_id[tid].as_slice();
        // Fast-path ordinary identifier/word tokens (`" hello"`, `" tok_123"`) without heap Vec allocation:
        let ls = !piece.is_empty() && piece[0] == b' ';
        let body = if ls { &piece[1..] } else { piece };
        if !is_special_by_id[tid]
            && !is_stop_by_id[tid]
            && !body.is_empty()
            && is_word_or_ident_byte(body[0])
            && !matches!(
                body[0],
                b'T' | b'r' | b'u' | b'e' | b'F' | b'a' | b'l' | b's' | b'n' | b'd' | b'o' | b't'
            )
            && body
                .iter()
                .all(|&b| is_word_or_ident_byte(b) || b.is_ascii_digit())
        {
            if ls {
                lexer_table[base + COL_UOP_KIND_BASE] = MicroOpKind::Space.code();
                lexer_table[base + COL_UOP_KIND_BASE + 1] = MicroOpKind::WordChunk.code();
                lexer_table[base + COL_UOP_ARG0_BASE + 1] = 1;
                lexer_table[base + COL_LEADING_SPACE] = 1;
            } else {
                lexer_table[base + COL_UOP_KIND_BASE] = MicroOpKind::WordChunk.code();
                lexer_table[base + COL_UOP_ARG0_BASE] = 1;
            }
            lexer_table[base + COL_WORD_STARTS] = 1;
            if let Some(mc) = mealy_classes {
                lexer_table[base + COL_LAYOUT_MEALY_CLASS] = mc.tok_layout_class[tid];
                lexer_table[base + COL_KW_MEALY_CLASS] = mc.tok_kw_class[tid];
            }
            continue;
        }
        let scan = scan_piece_bytes(piece, is_special_by_id[tid], is_stop_by_id[tid]);
        for slot in 0..MICRO_SLOTS {
            let uop = match &scan.ops[slot] {
                RawScanOp::Fixed(op) => *op,
                RawScanOp::WordBytes(wbytes) => {
                    let cls_id = if wbytes.is_empty()
                        || !matches!(
                            wbytes[0],
                            b'T' | b'r' | b'u' | b'e' | b'F' | b'a' | b'l' | b's' | b'n' | b'd' | b'o' | b't'
                        )
                    {
                        1 // `other_profile` (`BOOL_KW_STATE_OTHER_WORD` from all 19 states)
                    } else {
                        let mut prof = [0i32; NUM_BOOL_KW_STATES];
                        for (s, prof_slot) in prof.iter_mut().enumerate() {
                            let mut cur = s as i32;
                            for &b in wbytes {
                                cur = step_bool_kw_dfa_byte(cur, b);
                            }
                            *prof_slot = cur;
                        }
                        *profile_to_id.entry(prof).or_insert_with(|| {
                            let next_id = profiles.len() as i32;
                            profiles.push(prof);
                            next_id
                        })
                    };
                    MicroOp {
                        kind: MicroOpKind::WordChunk,
                        arg0: cls_id,
                        arg1: 0,
                    }
                }
            };
            lexer_table[base + COL_UOP_KIND_BASE + slot] = uop.kind.code();
            lexer_table[base + COL_UOP_ARG0_BASE + slot] = uop.arg0;
            lexer_table[base + COL_UOP_ARG1_BASE + slot] = uop.arg1;
        }
        lexer_table[base + COL_LEADING_SPACE] = scan.leading_space;
        lexer_table[base + COL_PRIMARY_NUM_DIGITS] = scan.primary_num_digits;
        lexer_table[base + COL_PRIMARY_INT_VAL] = scan.primary_int_val;
        lexer_table[base + COL_WORD_STARTS] = scan.word_starts;
        if let Some(mc) = mealy_classes {
            lexer_table[base + COL_LAYOUT_MEALY_CLASS] = mc.tok_layout_class[tid];
            lexer_table[base + COL_KW_MEALY_CLASS] = mc.tok_kw_class[tid];
        }
    }

    let num_bool_chunk_classes = profiles.len();
    let mut bool_kw_trans = vec![0i32; NUM_BOOL_KW_STATES * num_bool_chunk_classes];
    for (cls_idx, prof) in profiles.iter().enumerate() {
        for s in 0..NUM_BOOL_KW_STATES {
            bool_kw_trans[s * num_bool_chunk_classes + cls_idx] = prof[s];
        }
    }

    let digit_emit = build_digit_emit_tables(&piece_bytes_by_id, &is_special_by_id)?;
    Ok(CompiledLexerTables {
        vocab_size,
        lexer_table,
        bool_kw_trans,
        num_bool_chunk_classes,
        digit_emit,
        piece_bytes_by_id,
        is_special_by_id,
    })
}

/// Attach compiled Mealy token-class columns (`COL_LAYOUT_MEALY_CLASS`, `COL_KW_MEALY_CLASS`) in place.
pub fn attach_mealy_classes_to_lexer(
    lexer: &mut CompiledLexerTables,
    mealy: &CompiledMealyTables,
) -> Result<(), TensorVmError> {
    if mealy.tok_layout_class.len() != lexer.vocab_size
        || mealy.tok_kw_class.len() != lexer.vocab_size
    {
        return Err(TensorVmError::BundleIntegrity {
            tensor: "tok_mealy_class".to_string(),
            detail: format!(
                "vocab mismatch: lexer={} vs mealy={}",
                lexer.vocab_size,
                mealy.tok_layout_class.len()
            ),
        });
    }
    for tid in 0..lexer.vocab_size {
        let base = tid * NUM_LEX_ATTRS;
        lexer.lexer_table[base + COL_LAYOUT_MEALY_CLASS] = mealy.tok_layout_class[tid];
        lexer.lexer_table[base + COL_KW_MEALY_CLASS] = mealy.tok_kw_class[tid];
    }
    Ok(())
}

/// Build the inverse GPT-2 byte-level BPE `char -> u8` lookup table.
fn build_gpt2_unicode_to_byte_lut() -> [Option<u8>; 512] {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let bu8 = b as u8;
        if !bs.contains(&bu8) {
            bs.push(bu8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut lut = [None; 512];
    for (&b, &cp) in bs.iter().zip(cs.iter()) {
        if (cp as usize) < lut.len() {
            lut[cp as usize] = Some(b);
        }
    }
    lut
}

fn decode_hf_token_piece(
    raw: &str,
    uses_byte_level: bool,
    uses_metaspace: bool,
    gpt2_lut: &[Option<u8>; 512],
) -> Vec<u8> {
    if raw.len() == 6 && raw.starts_with("<0x") && raw.ends_with('>') {
        if let Ok(byte_val) = u8::from_str_radix(&raw[3..5], 16) {
            return vec![byte_val];
        }
    }
    if uses_byte_level {
        let mut out = Vec::with_capacity(raw.len());
        let mut all_mapped = true;
        for ch in raw.chars() {
            let cp = ch as usize;
            if cp < gpt2_lut.len() {
                if let Some(b) = gpt2_lut[cp] {
                    out.push(b);
                    continue;
                }
            }
            if ch == '▁' && uses_metaspace {
                out.push(b' ');
                continue;
            }
            all_mapped = false;
            break;
        }
        if all_mapped {
            return out;
        }
    }
    if uses_metaspace && raw.contains('▁') {
        return raw.replace('▁', " ").into_bytes();
    }
    raw.as_bytes().to_vec()
}

/// Parse a HuggingFace `tokenizer.json` file into [`VocabTokenEntry`] records in `< 0.2s`.
pub fn parse_hf_tokenizer_json_entries(
    tokenizer_json_path: &Path,
    extra_stop_ids: &[u32],
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    let raw = std::fs::read_to_string(tokenizer_json_path).map_err(|source| TensorVmError::Io {
        path: tokenizer_json_path.to_path_buf(),
        source,
    })?;
    parse_hf_tokenizer_json_str(&raw, extra_stop_ids, &tokenizer_json_path.display().to_string())
}

#[derive(Deserialize)]
struct FastHfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

struct StreamingHfVocab(Vec<(u32, String)>);

impl<'de> Deserialize<'de> for StreamingHfVocab {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct VocabVisitor;
        impl<'de> serde::de::Visitor<'de> for VocabVisitor {
            type Value = StreamingHfVocab;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a BPE vocab map or Unigram vocab array")
            }
            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut out = Vec::with_capacity(map.size_hint().unwrap_or(1024));
                while let Some((tok_str, tid)) = map.next_entry::<String, u32>()? {
                    out.push((tid, tok_str));
                }
                Ok(StreamingHfVocab(out))
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(1024));
                let mut idx = 0u32;
                while let Some((tok_str, _)) =
                    seq.next_element::<(String, serde::de::IgnoredAny)>()?
                {
                    out.push((idx, tok_str));
                    idx += 1;
                }
                Ok(StreamingHfVocab(out))
            }
        }
        deserializer.deserialize_any(VocabVisitor)
    }
}

#[derive(Deserialize)]
struct FastHfModel {
    vocab: Option<StreamingHfVocab>,
}

#[derive(Deserialize)]
struct FastHfTokenizerDoc {
    model: Option<FastHfModel>,
    #[serde(default)]
    added_tokens: Vec<FastHfAddedToken>,
}

/// Parse an in-memory HuggingFace `tokenizer.json` string into [`VocabTokenEntry`] records.
pub fn parse_hf_tokenizer_json_str(
    raw_json: &str,
    extra_stop_ids: &[u32],
    context_label: &str,
) -> Result<Vec<VocabTokenEntry>, TensorVmError> {
    let uses_byte_level = raw_json.contains("\"ByteLevel\"") || raw_json.contains("Ġ") || raw_json.contains("\\u0120");
    let uses_metaspace = raw_json.contains("\"Metaspace\"") || raw_json.contains('▁') || raw_json.contains("\\u2581");
    let doc: FastHfTokenizerDoc =
        serde_json::from_str(raw_json).map_err(|source| TensorVmError::Json {
            context: context_label.to_string(),
            source,
        })?;
    let gpt2_lut = build_gpt2_unicode_to_byte_lut();
    let extra_stops: HashSet<u32> = extra_stop_ids.iter().copied().collect();

    let mut max_id = 0usize;
    let mut raw_pairs: Vec<(u32, String, bool, bool)> = Vec::new();
    if let Some(model) = doc.model {
        if let Some(StreamingHfVocab(pairs)) = model.vocab {
            raw_pairs.reserve(pairs.len() + doc.added_tokens.len());
            for (tid, tok_str) in pairs {
                max_id = max_id.max(tid as usize);
                let is_stop = extra_stops.contains(&tid)
                    || STANDARD_STOP_STRINGS.contains(&tok_str.as_str());
                raw_pairs.push((tid, tok_str, is_stop, is_stop));
            }
        }
    }
    for item in doc.added_tokens {
        max_id = max_id.max(item.id as usize);
        let is_stop =
            extra_stops.contains(&item.id) || STANDARD_STOP_STRINGS.contains(&item.content.as_str());
        let is_special = item.special || is_stop;
        raw_pairs.push((item.id, item.content, is_special, is_stop));
    }

    if raw_pairs.is_empty() {
        return Ok(Vec::new());
    }
    let mut slots: Vec<Option<VocabTokenEntry>> = vec![None; max_id + 1];
    for (tid, tok_str, is_special, is_stop) in raw_pairs {
        let piece_bytes = if is_special {
            tok_str.into_bytes()
        } else {
            decode_hf_token_piece(&tok_str, uses_byte_level, uses_metaspace, &gpt2_lut)
        };
        slots[tid as usize] = Some(VocabTokenEntry {
            token_id: tid,
            piece_bytes,
            is_special,
            is_stop,
        });
    }
    Ok(slots.into_iter().flatten().collect())
}

/// Compile [`CompiledLexerTables`] directly from a HuggingFace `tokenizer.json` file.
pub fn compile_bpe_chunk_lexer_from_tokenizer_json(
    tokenizer_json_path: &Path,
    extra_stop_ids: &[u32],
) -> Result<CompiledLexerTables, TensorVmError> {
    let entries = parse_hf_tokenizer_json_entries(tokenizer_json_path, extra_stop_ids)?;
    compile_bpe_chunk_lexer(&entries, None)
}

fn push_unique_tokens(
    entries: &mut Vec<VocabTokenEntry>,
    seen: &mut HashSet<Vec<u8>>,
    pieces: impl IntoIterator<Item = String>,
) {
    for p in pieces {
        let b = p.into_bytes();
        if seen.insert(b.clone()) {
            let tid = entries.len() as u32;
            entries.push(VocabTokenEntry {
                token_id: tid,
                piece_bytes: b,
                is_special: false,
                is_stop: false,
            });
        }
    }
}

fn base_ascii_and_stop_entries() -> (Vec<VocabTokenEntry>, HashSet<Vec<u8>>) {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    // Single-byte printable ASCII + newline + tab so any arbitrary text encodes cleanly.
    for b in [b'\n', b'\r', b'\t']
        .into_iter()
        .chain(0x20u8..=0x7Eu8)
    {
        seen.insert(vec![b]);
        entries.push(VocabTokenEntry {
            token_id: entries.len() as u32,
            piece_bytes: vec![b],
            is_special: false,
            is_stop: false,
        });
    }
    for stop in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] {
        entries.push(VocabTokenEntry {
            token_id: entries.len() as u32,
            piece_bytes: stop.as_bytes().to_vec(),
            is_special: true,
            is_stop: true,
        });
    }
    (entries, seen)
}

/// Synthetic Tokenizer 1 (`Qwen3`-style): strictly single-digit `"0".."9"` (zero multi-digit or
/// space-digit merges), merged space-prefixed words/operators (`" +"`, `" -"`, `" *"`, `" ="`,
/// `"(("`, `"))"`, `"\n\n"`, `"***"`, `" True"`, `" False"`, `" and"`, `" or"`, `" not"`).
#[must_use]
pub fn build_qwen_single_digit_vocab() -> Vec<VocabTokenEntry> {
    let (mut entries, mut seen) = base_ascii_and_stop_entries();
    let merges = [
        " +", " -", " *", " /", " //", "//", " %", " =", " (", " )", "((", "))", "([", "])", "{}",
        "\n\n", "***", "\n- ", "\n* ", ", ", ". ", "P.S.", " True", "True", " False", "False",
        " and", "and", " or", "or", " not", "not", " valid", "valid", " invalid", "invalid",
        " Step", "Step", " Item", "Item", " Total", "Total", " quantum", " straw", "berry",
    ];
    push_unique_tokens(
        &mut entries,
        &mut seen,
        merges.into_iter().map(str::to_string),
    );
    entries
}

/// Synthetic Tokenizer 2 (`Falcon3`-style): space-glued single digits (`" 0".." 9"`), space-glued
/// operators (`" + "`, `"= "`, `" ="`), and split/glued word subwords (`" Tr"`, `"ue"`, `" Fa"`, `"lse"`).
#[must_use]
pub fn build_falcon_space_glued_vocab() -> Vec<VocabTokenEntry> {
    let (mut entries, mut seen) = base_ascii_and_stop_entries();
    let mut merges: Vec<String> = (0..=9).map(|d| format!(" {d}")).collect();
    merges.extend(
        [
            " +", "+ ", " -", "- ", " *", "* ", " /", "/ ", " //", " %", " =", "= ", " (", " )",
            ", ", ". ", "\n\n", "***", "P.", "S.", " Tr", "Tr", "ue", " Fa", "Fa", "lse", " an",
            " not", " or", " valid", " invalid", " Item", " Step", " Total:", " st", "raw", "ber",
            "ry",
        ]
        .into_iter()
        .map(str::to_string),
    );
    push_unique_tokens(&mut entries, &mut seen, merges);
    entries
}

/// Synthetic Tokenizer 3 (`Phi-4` / `SmolLM3`-style): `1..3`-digit BPE chunks (`"00".."99"`,
/// `"000".."999"`, `" 0".." 999"`, plus selected 4-digit year chunks `"2024".."2028"`).
#[must_use]
pub fn build_phi_multidigit_vocab() -> Vec<VocabTokenEntry> {
    let (mut entries, mut seen) = base_ascii_and_stop_entries();
    let mut merges = Vec::new();
    for v in 0..100u32 {
        merges.push(format!("{v:02}"));
        merges.push(format!(" {v}"));
    }
    for v in 0..1000u32 {
        merges.push(format!("{v:03}"));
        if v >= 100 {
            merges.push(format!(" {v}"));
        }
    }
    for yr in 2024..=2028u32 {
        merges.push(yr.to_string());
        merges.push(format!(" {yr}"));
    }
    merges.extend(
        [
            " +", " -", " *", " /", " //", " %", " =", " (", " )", "((", "))", "([", "])", "\n\n",
            "***", ", ", ". ", " True", " False", " and", " or", " not", " valid", " invalid",
            "strawberry", " strawberry", "quantum", " quantum",
        ]
        .into_iter()
        .map(str::to_string),
    );
    push_unique_tokens(&mut entries, &mut seen, merges);
    entries
}
