//! Synchronous Mealy Counter & Constraint DFA Compiler (`tensor_vm::automaton`).
//!
//! Compiles byte-exact `IFEval` structural counters (`words`, `sentences`, `paragraphs` across
//! `\n\n` & `***`, `bullets`, `commas`, `double_quotes`, `postscripts`, `forbidden_chars`, and
//! normalized stop tokens) plus Aho-Corasick multi-keyword existence/frequency counters into
//! compact signature-deduplicated `[State, TokenClass]` transition and delta tables.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

/// Total layout counter lanes updated in lockstep per token step.
pub const NUM_LAYOUT_COUNTERS: usize = 9;

///Token-level static constraint bitflags packed into `tok_constraint_bits[v]`.
pub const TOK_BIT_HAS_COMMA: i32 = 1 << 0;
pub const TOK_BIT_HAS_FORBIDDEN: i32 = 1 << 1;
pub const TOK_BIT_IS_STOP: i32 = 1 << 2;

/// Named indices into the `[Batch, 9]` layout counter register file.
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
}

impl CounterIndex {
    #[inline]
    #[must_use]
    pub const fn idx(self) -> usize {
        self as usize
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

/// Token-to-equivalence-class vectors injected into `lexer_table`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MealyTokenClassAssignment {
    pub tok_layout_class: Vec<i32>,
    pub tok_kw_class: Vec<i32>,
}

/// Compiled Mealy transition, counter-delta, and constraint tables stored in `.safetensors`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledMealyTables {
    pub num_layout_states: usize,
    pub num_layout_classes: usize,
    /// `[num_layout_states, num_layout_classes]` `i32`.
    pub layout_next_state: Vec<i32>,
    /// `[num_layout_states, num_layout_classes, NUM_LAYOUT_COUNTERS]` `i32`.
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

    /// `[vocab_size]` `i32` static bitmask (`TOK_BIT_*`).
    pub tok_constraint_bits: Vec<i32>,
    pub tok_layout_class: Vec<i32>,
    pub tok_kw_class: Vec<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LayoutByteState {
    para_open: bool,
    in_word: bool,
    /// `0`: no word in current sentence, `1`: word seen, `2`: `[.!?]` pending, `3`: digit-dot `.` pending.
    sent_phase: u8,
    /// `0`: mid-line, `1`: fresh line start (optional spaces), `2`: line-start `-`, `3`: line-start `*`,
    /// `4`: line-start `P`, `5`: line-start `P.`, `6`: line-start `P.S`.
    line_phase: u8,
    /// Consecutive `*` count (`0..=2`; reaching `3` closes `para_open` for `***` dividers).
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

fn canonicalize_layout_piece_inline(piece: &[u8], forbidden_set: &[bool; 256]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut run_char = 0u8;
    let mut run_len = 0usize;
    for &b in piece {
        let mapped = if forbidden_set[b as usize] {
            b
        } else if b.is_ascii_digit() {
            b'0'
        } else if matches!(b, b'P' | b'S') {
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
) -> (LayoutByteState, [i32; NUM_LAYOUT_COUNTERS]) {
    let mut next = st;
    let mut d = [0i32; NUM_LAYOUT_COUNTERS];

    if forbidden_set[b as usize] {
        d[CounterIndex::ForbiddenChars.idx()] += 1;
    }
    if b == b',' {
        d[CounterIndex::Commas.idx()] += 1;
    }
    if b == b'"' {
        d[CounterIndex::Quotes.idx()] += 1;
    }

    // 1. Resolve pending sentence-ending punctuation before updating on `b`.
    if next.sent_phase == 2 || next.sent_phase == 3 {
        if next.sent_phase == 3 && b.is_ascii_digit() {
            // Decimal number like `12.5`: cancel pending sentence break and keep `in_word = true`.
            next.sent_phase = 1;
            next.in_word = true;
        } else if matches!(b, b'.' | b'!' | b'?') {
            // Ellipsis `...` or `?!`: stay in pending sentence-end cluster.
            next.sent_phase = 2;
        } else if is_word_byte(b) {
            // Abbreviation / identifier dot (`P.S.`, `e.g.`, `file.rs`): stay in same sentence & word.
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

    // 2. Handle newlines & horizontal whitespace.
    match b {
        b'\r' => {
            next.in_word = false;
            next.star_run = 0;
            return (next, d);
        }
        b'\n' => {
            if next.line_phase == 1 {
                // Blank line (`\n\n` or `\n   \n`): close active paragraph!
                next.para_open = false;
            }
            next.line_phase = 1;
            next.in_word = false;
            next.star_run = 0;
            return (next, d);
        }
        b' ' | b'\t' => {
            if next.line_phase == 2 || next.line_phase == 3 {
                // `- ` or `* ` at line start -> bullet!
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

    // 3. Handle `***` divider & `*` tracking before erroneously opening a paragraph on `*` alone.
    if b == b'*' {
        next.in_word = false;
        if next.star_run >= 2 {
            // 3rd consecutive `*` (`***`): paragraph divider!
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

    // 4. Line-start `-` (potential bullet `- `) or `P.S.` postscript prefix.
    if next.line_phase == 1 && b == b'-' {
        next.line_phase = 2;
        next.in_word = false;
        return (next, d);
    }

    // Any other non-whitespace byte ensures a paragraph is open!
    if !next.para_open {
        next.para_open = true;
        d[CounterIndex::Paragraphs.idx()] += 1;
    }

    // Track `P.S.` / `PS:` at line start:
    match (next.line_phase, b) {
        (1, b'P') => next.line_phase = 4,
        (4, b'.') => next.line_phase = 5,
        (4, b'S') => next.line_phase = 6,
        (5, b'S') => next.line_phase = 6,
        (6, b'.' | b':') => {
            d[CounterIndex::Postscripts.idx()] += 1;
            next.line_phase = 0;
        }
        _ => next.line_phase = 0,
    }

    // 5. Update word & sentence state on non-whitespace, non-`*` byte `b`.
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

fn step_layout_stop(st: LayoutByteState) -> (LayoutByteState, [i32; NUM_LAYOUT_COUNTERS]) {
    let mut d = [0i32; NUM_LAYOUT_COUNTERS];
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

type AhoByteMealy = (usize, Vec<[usize; 256]>, Vec<Vec<Vec<i32>>>);

/// Build an Aho-Corasick byte automaton over `keywords` returning `(num_states, next_table[S][256], out_hits[S][256][K_eff])`.
fn build_aho_corasick_byte_mealy(
    keywords: &[String],
    case_insensitive: bool,
) -> AhoByteMealy {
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

    // Expand case-insensitive uppercase ASCII byte transitions cleanly to match lowercase transitions.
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

/// Compile synchronous layout & keyword Mealy tables for a vocabulary `(piece_bytes, is_special, is_stop)`.
pub fn compile_mealy_automaton(
    piece_bytes_by_id: &[Vec<u8>],
    is_special_by_id: &[bool],
    is_stop_by_id: &[bool],
    spec: &MealyAutomatonSpec,
) -> CompiledMealyTables {
    let vocab_size = piece_bytes_by_id.len();
    let mut forbidden_set = [false; 256];
    for &b in &spec.forbidden_bytes {
        forbidden_set[b as usize] = true;
    }

    // 1. BFS-enumerate exact reachable `LayoutByteState` space across all 256 bytes + Stop.
    let mut state_to_idx: HashMap<LayoutByteState, usize> = HashMap::new();
    let mut states: Vec<LayoutByteState> = Vec::new();
    let mut bfs = VecDeque::new();
    state_to_idx.insert(LayoutByteState::INITIAL, 0);
    states.push(LayoutByteState::INITIAL);
    bfs.push_back(LayoutByteState::INITIAL);

    // Representative byte alphabet (`0..=255`) — collapse bytes above 0x80 and identical letters for speed
    // while still exploring every distinct transition branch:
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
    // Precompute single-byte `[num_layout_states, 256]` transition + delta table for `< 20ms` 250k-vocab compilation!
    let mut byte_next = vec![[0usize; 256]; num_layout_states];
    let mut byte_delta = vec![[[0i32; NUM_LAYOUT_COUNTERS]; 256]; num_layout_states];
    let mut stop_next = vec![0i32; num_layout_states];
    let mut stop_delta = vec![[0i32; NUM_LAYOUT_COUNTERS]; num_layout_states];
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

    // Deduplicate unique `(piece_bytes, is_special, is_stop)` strings first so identical pieces compute once.
    type LayoutProfile = Vec<(i32, [i32; NUM_LAYOUT_COUNTERS])>;
    let mut layout_prof_to_cls: HashMap<LayoutProfile, i32> = HashMap::new();
    let mut layout_profiles: Vec<LayoutProfile> = Vec::new();
    let mut inline_layout_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();

    // Class 0: Special non-stop no-op token (`q -> q`, `0` deltas).
    let noop_prof: LayoutProfile = (0..num_layout_states)
        .map(|s| (s as i32, [0i32; NUM_LAYOUT_COUNTERS]))
        .collect();
    layout_prof_to_cls.insert(noop_prof.clone(), 0);
    layout_profiles.push(noop_prof);

    // Class 1: Normalized Stop token (`<|im_end|>`, `<|endoftext|>`, `<|im_start|>`).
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
            let mut acc_d = [0i32; NUM_LAYOUT_COUNTERS];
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
        vec![0i32; num_layout_states * num_layout_classes * NUM_LAYOUT_COUNTERS];
    for (cls, prof) in layout_profiles.iter().enumerate() {
        for (s, (nxt, d)) in prof.iter().enumerate() {
            layout_next_state[s * num_layout_classes + cls] = *nxt;
            let base = (s * num_layout_classes + cls) * NUM_LAYOUT_COUNTERS;
            layout_deltas[base..base + NUM_LAYOUT_COUNTERS].copy_from_slice(d);
        }
    }

    // 2. Compile Aho-Corasick multi-keyword Mealy tables with fast irrelevant-byte prefilter.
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

    // Class 0: No-op (`q -> q`, `0` hits) for special/stop tokens.
    let kw_noop_prof: KwProfile = (0..num_kw_states)
        .map(|s| (s as i32, vec![0i32; k_eff]))
        .collect();
    kw_prof_to_cls.insert(kw_noop_prof.clone(), 0);
    kw_profiles.push(kw_noop_prof);

    // Class 1: Reset to root `0` with `0` hits (every token containing zero bytes from `relevant_kw_byte`!).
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
        tok_constraint_bits,
        tok_layout_class,
        tok_kw_class,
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
        let vocab_size = self.tok_constraint_bits.len();
        let mut active_forbid_bits = 0i32;
        if constraints.ban_commas {
            active_forbid_bits |= TOK_BIT_HAS_COMMA;
        }
        if constraints.ban_forbidden_chars {
            active_forbid_bits |= TOK_BIT_HAS_FORBIDDEN;
        }

        let mut block_stop = false;
        if constraints.require_closed_quotes_on_stop
            && (counters[CounterIndex::Quotes.idx()] & 1) != 0
        {
            block_stop = true;
        }
        if constraints.require_postscript_before_stop
            && counters[CounterIndex::Postscripts.idx()] <= 0
        {
            block_stop = true;
        }
        if let Some(min_w) = constraints.min_words_before_stop {
            if counters[CounterIndex::Words.idx()] < min_w {
                block_stop = true;
            }
        }
        if let Some(min_s) = constraints.min_sentences_before_stop {
            let bonus = self.layout_stop_sentence_bonus[layout_state as usize];
            if counters[CounterIndex::Sentences.idx()] + bonus < min_s {
                block_stop = true;
            }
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

        let s_idx = layout_state as usize;
        let cur_words = counters[CounterIndex::Words.idx()];
        let mut out = vec![true; vocab_size];
        for (tid, out_allow) in out.iter_mut().enumerate() {
            if (self.tok_constraint_bits[tid] & active_forbid_bits) != 0 {
                *out_allow = false;
                continue;
            }
            if let Some(max_w) = constraints.max_words {
                let l_cls = self.tok_layout_class[tid] as usize;
                let w_delta = self.layout_deltas[(s_idx * self.num_layout_classes + l_cls)
                    * NUM_LAYOUT_COUNTERS
                    + CounterIndex::Words.idx()];
                if cur_words + w_delta > max_w {
                    *out_allow = false;
                }
            }
        }
        out
    }
}
