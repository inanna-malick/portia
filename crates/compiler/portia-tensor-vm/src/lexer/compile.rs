use super::{
    CompiledLexerTables, DigitEmitTables, MicroOp, MicroOpKind, VocabTokenEntry,
    BOOL_KW_STATE_OTHER_WORD, COL_KW_MEALY_CLASS, COL_LAYOUT_MEALY_CLASS, COL_LEADING_SPACE,
    COL_PRIMARY_INT_VAL, COL_PRIMARY_NUM_DIGITS, COL_UOP_ARG0_BASE, COL_UOP_ARG1_BASE,
    COL_UOP_KIND_BASE, COL_WORD_STARTS, EMIT_ROW_WIDTH, MICRO_SLOTS, NUM_BOOL_KW_STATES,
    NUM_LEX_ATTRS, NUM_SYMBOL_EMIT_ROWS,
};

use crate::{
    automaton::{CompiledMealyTables, MealyTokenClassAssignment},
    TensorVmError,
};

use std::collections::HashMap;

/// Step the 29-state boolean/identifier keyword DFA on a single ASCII byte.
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
        (11, b's') => 19,
        (19, b'w') => 20,
        (20, b'e') => 21,
        (21, b'r') => 22,
        (0, b'o') => 13,
        (13, b'r') => 14,
        (0, b'n') => 15,
        (15, b'o') => 16,
        (16, b't') => 17,
        (0, b'I' | b'i') => 23,
        (23, b'n') => 24,
        (24, b'p') => 25,
        (25, b'u') => 26,
        (26, b't') => 27,
        (23, b's') => 28,
        _ => BOOL_KW_STATE_OTHER_WORD,
    }
}

#[inline]
const fn is_word_or_ident_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b >= 0x80
}

/// Classify a `WordChunk` byte slice for Arithmetic-mode infix `'x'` & unit-word disambiguation:
/// - `1`: standalone lowercase `'x'` (`"6 x 7 ="` candidate binary multiply when `alu_state == ALU_AFTER_VALUE`),
/// - `2`: pure ASCII alphabetic unit/preposition word (`"hours"`, `"cups"`, `"of"`, `"per"`, `"a"`),
/// - `3`: other single ASCII letter (`'y'`, `'n'`, `'s'` — valid glued BPE suffix, rejected as standalone variable),
/// - `0`: contains digits/`_`/non-ASCII, or clause/equation connector (`"and"`, `"or"`, `"let"`, `"is"`, `"times"`, ...).
fn classify_arith_word_chunk(wbytes: &[u8]) -> i32 {
    if wbytes == b"x" {
        return 1;
    }
    if wbytes.is_empty() || !wbytes.iter().all(u8::is_ascii_alphabetic) {
        return 0;
    }
    if wbytes.len() == 1 {
        return 3;
    }
    if wbytes.len() <= 8 {
        let mut low = [0u8; 8];
        for (d, &s) in low[..wbytes.len()].iter_mut().zip(wbytes) {
            *d = s.to_ascii_lowercase();
        }
        if matches!(
            &low[..wbytes.len()],
            b"and"
                | b"or"
                | b"so"
                | b"then"
                | b"if"
                | b"but"
                | b"when"
                | b"where"
                | b"while"
                | b"since"
                | b"because"
                | b"thus"
                | b"let"
                | b"is"
                | b"are"
                | b"was"
                | b"were"
                | b"be"
                | b"equals"
                | b"plus"
                | b"minus"
                | b"times"
                | b"divided"
        ) {
            return 0;
        }
    }
    2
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
                let next_is_ws =
                    i < piece.len() && matches!(piece[i], b' ' | b'\t' | b'\n' | b'\r');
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
                let has_trail_space = i < piece.len()
                    && matches!(piece[i], b' ' | b'\t')
                    && piece[i..].iter().all(|c| matches!(c, b' ' | b'\t'));
                if has_trail_space {
                    i = piece.len();
                }
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpEq,
                    arg0: i32::from(has_trail_space),
                    arg1: 0,
                }));
            }
            b'(' | b'[' | b'{' | b'<' => {
                let code = match b {
                    b'(' => 1,
                    b'[' => 2,
                    b'{' => 3,
                    _ => 4,
                };
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::LParen,
                    arg0: code,
                    arg1: 0,
                }));
            }
            b')' | b']' | b'}' | b'>' => {
                let code = match b {
                    b')' => 1,
                    b']' => 2,
                    b'}' => 3,
                    _ => 4,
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
                    arg0: i32::from(b == b':'),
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
            b'$' => {
                // Currency prefix/suffix (`$50`, `-$50`, `50$`): `Space(arg0 = 2)` acts as a
                // transparent currency marker in Arithmetic mode while resetting symbolic modes.
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Space,
                    arg0: 2,
                    arg1: 0,
                }));
            }
            0xC2 if i + 1 < piece.len() && matches!(piece[i + 1], 0xA3 | 0xA5) => {
                // UTF-8 `'£'` (`[0xC2, 0xA3]`) and `'¥'` (`[0xC2, 0xA5]`).
                i += 2;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Space,
                    arg0: 2,
                    arg1: 0,
                }));
            }
            0xE2 if i + 2 < piece.len() && piece[i + 1] == 0x82 && piece[i + 2] == 0xAC => {
                // UTF-8 `'€'` (`[0xE2, 0x82, 0xAC]`).
                i += 3;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Space,
                    arg0: 2,
                    arg1: 0,
                }));
            }
            0xE2 if i + 2 < piece.len() && piece[i + 1] == 0x88 && piece[i + 2] == 0x92 => {
                // UTF-8 minus `'−'` (`U+2212`, `[0xE2, 0x88, 0x92]`).
                i += 3;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpSub,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            0xC3 if i + 1 < piece.len() && piece[i + 1] == 0x97 => {
                // UTF-8 multiplication `'×'` (`U+00D7`, `[0xC3, 0x97]`).
                i += 2;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpMul,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            0xC3 if i + 1 < piece.len() && piece[i + 1] == 0xB7 => {
                // UTF-8 division `'÷'` (`U+00F7`, `[0xC3, 0xB7]`).
                i += 2;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::OpDiv,
                    arg0: 0,
                    arg1: 0,
                }));
            }
            0xC3 if i + 1 == piece.len() => {
                // Trailing lone `0xC3` byte (e.g. Qwen3 ByteLevel BPE `[0x20, 0xC3]` before `[0xB7]`
                // on `" ÷"`): `Space(arg0 = 3)` finishes any active number and latches `c3_latch = 1`.
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind: MicroOpKind::Space,
                    arg0: 3,
                    arg1: 0,
                }));
            }
            0x97 | 0xB7
                if i == 0
                    && (piece.len() == 1 || !(0x80..0xC0).contains(&piece[1])) =>
            {
                // Leading UTF-8 continuation byte `0x97` (`'×'`) or `0xB7` (`'÷'`) split across BPE
                // token boundary: `arg0 = 2` executes `OpMul`/`OpDiv` iff `c3_latch == 1`, else resets.
                let kind = if b == 0x97 {
                    MicroOpKind::OpMul
                } else {
                    MicroOpKind::OpDiv
                };
                i += 1;
                raw_list.push(RawScanOp::Fixed(MicroOp {
                    kind,
                    arg0: 2,
                    arg1: 0,
                }));
            }
            _ if is_word_or_ident_byte(b) => {
                let start = i;
                // Consume contiguous identifier run (including attached digits/hyphens like `x1`, `utf-8`),
                // stopping before inline UTF-8 math/currency sequences (`×`, `÷`, `−`, `€`, `£`, `¥`)
                // or a trailing lone `0xC3` split prefix.
                while i < piece.len()
                    && (is_word_or_ident_byte(piece[i]) || piece[i].is_ascii_digit())
                {
                    let rem = &piece[i..];
                    if matches!(rem, [0xC3])
                        || (rem.len() >= 2
                            && ((rem[0] == 0xC3 && matches!(rem[1], 0x97 | 0xB7))
                                || (rem[0] == 0xC2 && matches!(rem[1], 0xA3 | 0xA5))))
                        || (rem.len() >= 3
                            && rem[0] == 0xE2
                            && ((rem[1] == 0x82 && rem[2] == 0xAC)
                                || (rem[1] == 0x88 && rem[2] == 0x92)))
                    {
                        break;
                    }
                    i += 1;
                }
                raw_list.push(RawScanOp::WordBytes(piece[start..i].to_vec()));
            }
            _ => {
                // Other punctuation (`#`, `@`, etc.): non-expression symbol -> reset via OtherWord.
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
        "invalid", " invalid", ", ", ">", " >",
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
    let id_profile: [i32; NUM_BOOL_KW_STATES] = std::array::from_fn(|s| s as i32);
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
        let kw_cand = if body.len() > 6 {
            false
        } else if ls {
            matches!(body.first().copied(), Some(b'T' | b'F' | b'a' | b'o' | b'n' | b'I' | b'i'))
        } else {
            matches!(
                body.first().copied(),
                Some(
                    b'T' | b'r'
                        | b'u'
                        | b'e'
                        | b'F'
                        | b'a'
                        | b'l'
                        | b's'
                        | b'n'
                        | b'd'
                        | b'o'
                        | b't'
                        | b'I'
                        | b'i'
                        | b'p'
                        | b'w'
                )
            )
        };
        if !is_special_by_id[tid]
            && !is_stop_by_id[tid]
            && !body.is_empty()
            && (body[0].is_ascii_alphabetic() || body[0] == b'_')
            && !kw_cand
            && body
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
        {
            let w_arg1 = classify_arith_word_chunk(body);
            if ls {
                lexer_table[base + COL_UOP_KIND_BASE] = MicroOpKind::Space.code();
                lexer_table[base + COL_UOP_KIND_BASE + 1] = MicroOpKind::WordChunk.code();
                lexer_table[base + COL_UOP_ARG0_BASE + 1] = 1;
                lexer_table[base + COL_UOP_ARG1_BASE + 1] = w_arg1;
                lexer_table[base + COL_LEADING_SPACE] = 1;
            } else {
                lexer_table[base + COL_UOP_KIND_BASE] = MicroOpKind::WordChunk.code();
                lexer_table[base + COL_UOP_ARG0_BASE] = 1;
                lexer_table[base + COL_UOP_ARG1_BASE] = w_arg1;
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
                            b'T' | b'r'
                                | b'u'
                                | b'e'
                                | b'F'
                                | b'a'
                                | b'l'
                                | b's'
                                | b'n'
                                | b'd'
                                | b'o'
                                | b't'
                                | b'I'
                                | b'i'
                                | b'p'
                                | b'w'
                        ) {
                        1 // `other_profile` (`BOOL_KW_STATE_OTHER_WORD` from all states)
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
                        arg1: classify_arith_word_chunk(wbytes),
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
