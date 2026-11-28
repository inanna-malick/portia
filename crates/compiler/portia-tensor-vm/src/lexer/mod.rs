//! Universal BPE Chunk Lexer (`tensor_vm::lexer`).
//!
//! Compiles any HuggingFace `tokenizer.json` (`ByteLevel`, `Metaspace`, `<0xXX>`, `added_tokens`)
//! or explicit `(token_id, piece_bytes)` vocabulary in `< 0.2s` into a fixed `[VocabSize, NUM_LEX_ATTRS]`
//! `i32` lookup table plus canonical `Base-1000` `digit_emit_table` projections.

mod compile;
mod vocabulary;

pub use compile::{attach_mealy_classes_to_lexer, compile_bpe_chunk_lexer, step_bool_kw_dfa_byte};
pub use vocabulary::{
    build_falcon_space_glued_vocab, build_phi_multidigit_vocab, build_qwen_single_digit_vocab,
    compile_bpe_chunk_lexer_from_tokenizer_json, parse_hf_tokenizer_json_entries,
    parse_hf_tokenizer_json_str,
};

use crate::TensorVmError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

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

/// Number of states in the cross-token boolean/identifier keyword DFA (`0..29`).
pub const NUM_BOOL_KW_STATES: usize = 29;

pub const BOOL_KW_STATE_START: i32 = 0;
pub const BOOL_KW_STATE_TRUE: i32 = 4;
pub const BOOL_KW_STATE_FALSE: i32 = 9;
pub const BOOL_KW_STATE_AND: i32 = 12;
pub const BOOL_KW_STATE_OR: i32 = 14;
pub const BOOL_KW_STATE_NOT: i32 = 17;
pub const BOOL_KW_STATE_OTHER_WORD: i32 = 18;
pub const BOOL_KW_STATE_ANSWER: i32 = 22;
pub const BOOL_KW_STATE_INPUT: i32 = 27;
pub const BOOL_KW_STATE_IS: i32 = 28;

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
    /// `[20, 5]` fixed symbolic & sign/dot rows:
    /// `0`: `"-"`, `1`: `" -"`, `2`: `"."`,
    /// `3`: `"True"`, `4`: `" True"`, `5`: `"False"`, `6`: `" False"`,
    /// `7`: `")"`, `8`: `" )"`, `9`: `"]"`, `10`: `" ]"`, `11`: `"}"`, `12`: `" }"`,
    /// `13`: `"valid"`, `14`: `" valid"`, `15`: `"invalid"`, `16`: `" invalid"`,
    /// `17`: `", "` (comma+space separator for `SequenceSort`),
    /// `18`: `">"`, `19`: `" >"`.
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
pub const SYM_RANGLE_NOSPACE: usize = 18;
pub const SYM_RANGLE_SPACE: usize = 19;
pub const NUM_SYMBOL_EMIT_ROWS: usize = 20;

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
                special_by_bytes
                    .entry(piece.as_slice())
                    .or_insert(id as u32);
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
