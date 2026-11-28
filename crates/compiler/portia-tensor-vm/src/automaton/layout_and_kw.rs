use super::{
    CounterIndex, MealyAutomatonSpec, BASE_LAYOUT_COUNTERS, LAYOUT_FLAG_AFTER_BULLET_SP,
    LAYOUT_FLAG_AT_BULLET_MARK, LAYOUT_FLAG_IN_WORD, LAYOUT_FLAG_OPEN_SENT,
    TOK_BIT_EMOJI_OR_SUPERSCRIPT, TOK_BIT_ENDS_ALPHA, TOK_BIT_GLUED_DIGIT, TOK_BIT_HAS_3STARS,
    TOK_BIT_HAS_ASCII_LOWER, TOK_BIT_HAS_ASCII_UPPER, TOK_BIT_HAS_COMMA, TOK_BIT_HAS_FORBIDDEN,
    TOK_BIT_HAS_QUOTE, TOK_BIT_HAS_SENT_PUNCT, TOK_BIT_IS_STOP, TOK_BIT_LEADING_SPACE_PIECE,
    TOK_BIT_LEAD_1STAR, TOK_BIT_LEAD_2STARS, TOK_BIT_NON_WS_CONTENT, TOK_BIT_PROMPT_CLAUSE_END,
    TOK_BIT_SP_STAR_OR_NL, TOK_BIT_STARTS_ALPHA, TOK_BIT_STARTS_STAR_OR_NL, TOK_BIT_SYM_SPAM,
};

use std::collections::{HashMap, HashSet, VecDeque};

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

    #[inline]
    const fn flags(self) -> i32 {
        let mut f = 0i32;
        if self.sent_phase != 0 {
            f |= LAYOUT_FLAG_OPEN_SENT;
        }
        if self.line_phase == 7 {
            f |= LAYOUT_FLAG_AFTER_BULLET_SP;
        }
        if self.line_phase == 2 || self.line_phase == 3 {
            f |= LAYOUT_FLAG_AT_BULLET_MARK;
        }
        if self.in_word {
            f |= LAYOUT_FLAG_IN_WORD;
        }
        f
    }
}

fn piece_has_emoji_or_superscript(piece: &[u8]) -> bool {
    let mut i = 0usize;
    while i < piece.len() {
        let b = piece[i];
        if (0xF0..=0xF4).contains(&b) {
            return true;
        }
        if b == 0xE2 && i + 1 < piece.len() && (0x81..=0xBF).contains(&piece[i + 1]) {
            return true;
        }
        if b == 0xC2 && i + 1 < piece.len() && matches!(piece[i + 1], 0xB2 | 0xB3 | 0xB9) {
            return true;
        }
        i += 1;
    }
    false
}

fn piece_is_sym_spam(piece: &[u8]) -> bool {
    if piece.is_empty() {
        return false;
    }
    if piece
        .iter()
        .any(|&b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    {
        return false;
    }
    !matches!(
        piece,
        b"," | b";" | b":" | b"\"" | b"'" | b"(" | b")" | b"[" | b"]" | b"-"
    )
}

#[inline]
const fn is_word_lead_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || b == b'_'
        || matches!(b, 0xC2..=0xDF | 0xE0..=0xE1 | 0xE3..=0xEF)
}

#[inline]
const fn is_utf8_cont_byte(b: u8) -> bool {
    (b & 0xC0) == 0x80
}

fn canonicalize_layout_piece_inline(
    piece: &[u8],
    forbidden_set: &[bool; 256],
) -> Option<([u8; 16], usize)> {
    if piece.iter().any(|&b| b >= 0x80) {
        return None;
    }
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
        } else if is_word_lead_byte(b) {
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
        } else if is_word_lead_byte(b) {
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
            if next.line_phase == 7 {
                next.line_phase = 0;
            }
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
                next.line_phase = 7;
            } else if next.line_phase != 1 && next.line_phase != 7 {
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

    if is_word_lead_byte(b) || (next.in_word && is_utf8_cont_byte(b)) {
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
        line_phase: if st.line_phase == 7 { 0 } else { st.line_phase },
        star_run: 0,
    };
    (next, d)
}

pub(super) struct LayoutTables {
    pub(super) num_layout_states: usize,
    pub(super) num_layout_classes: usize,
    pub(super) layout_next_state: Vec<i32>,
    pub(super) layout_deltas: Vec<i32>,
    pub(super) layout_stop_sentence_bonus: Vec<i32>,
    pub(super) layout_state_flags: Vec<i32>,
    pub(super) tok_constraint_bits: Vec<i32>,
    pub(super) tok_layout_class: Vec<i32>,
}

pub(super) fn compile_layout(
    piece_bytes_by_id: &[Vec<u8>],
    is_special_by_id: &[bool],
    is_stop_by_id: &[bool],
    spec: &MealyAutomatonSpec,
) -> LayoutTables {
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
    let mut layout_state_flags = vec![0i32; num_layout_states];

    for (s_idx, &st) in states.iter().enumerate() {
        layout_state_flags[s_idx] = st.flags();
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
    let stop_cls_id = *layout_prof_to_cls
        .entry(stop_prof.clone())
        .or_insert_with(|| {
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
        let (has_uni_upper, has_uni_lower) = if let Ok(s) = std::str::from_utf8(piece) {
            (
                s.chars().any(char::is_uppercase),
                s.chars().any(char::is_lowercase),
            )
        } else {
            (false, false)
        };
        if piece.iter().any(u8::is_ascii_uppercase) || has_uni_upper {
            bits |= TOK_BIT_HAS_ASCII_UPPER;
        }
        if piece.iter().any(u8::is_ascii_lowercase) || has_uni_lower {
            bits |= TOK_BIT_HAS_ASCII_LOWER;
        }
        if piece[0].is_ascii_digit()
            || (piece.len() >= 2 && matches!(piece[0], b'.' | b',') && piece[1].is_ascii_digit())
        {
            bits |= TOK_BIT_GLUED_DIGIT;
        }
        if let Some(&first_non_sp) = piece.iter().find(|&&b| !matches!(b, b' ' | b'\t')) {
            if matches!(first_non_sp, b'*' | b'\n' | b'\r') {
                bits |= TOK_BIT_STARTS_STAR_OR_NL;
                if matches!(piece[0], b' ' | b'\t') {
                    bits |= TOK_BIT_SP_STAR_OR_NL;
                }
            }
        }
        if piece.iter().any(|&b| matches!(b, b'.' | b'!' | b'?')) {
            bits |= TOK_BIT_HAS_SENT_PUNCT;
        }
        if piece[0].is_ascii_alphabetic() {
            bits |= TOK_BIT_STARTS_ALPHA;
        }
        if piece.last().is_some_and(u8::is_ascii_alphabetic) {
            bits |= TOK_BIT_ENDS_ALPHA;
        }
        let mut has_q = false;
        for (i, &b) in piece.iter().enumerate() {
            if b == b'"' || (b == b'\'' && (i == 0 || !piece[i - 1].is_ascii_alphabetic())) {
                has_q = true;
                break;
            }
        }
        if has_q {
            bits |= TOK_BIT_HAS_QUOTE;
        }
        if piece
            .iter()
            .any(|&b| matches!(b, b'.' | b'\n' | b'\r' | b'?' | b'!' | b';'))
        {
            bits |= TOK_BIT_PROMPT_CLAUSE_END;
        }
        if piece_has_emoji_or_superscript(piece) {
            bits |= TOK_BIT_EMOJI_OR_SUPERSCRIPT;
        }
        if piece[0] == b'*' {
            bits |= TOK_BIT_LEAD_1STAR;
            if piece.len() >= 2 && piece[1] == b'*' {
                bits |= TOK_BIT_LEAD_2STARS;
            }
        }
        if piece.windows(3).any(|w| w == b"***") {
            bits |= TOK_BIT_HAS_3STARS;
        }
        if piece
            .iter()
            .any(|&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        {
            bits |= TOK_BIT_NON_WS_CONTENT;
        }
        if piece_is_sym_spam(piece) {
            bits |= TOK_BIT_SYM_SPAM;
        }
        if piece[0] == b' ' {
            bits |= TOK_BIT_LEADING_SPACE_PIECE;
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

    LayoutTables {
        num_layout_states,
        num_layout_classes,
        layout_next_state,
        layout_deltas,
        layout_stop_sentence_bonus,
        layout_state_flags,
        tok_constraint_bits,
        tok_layout_class,
    }
}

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

pub(super) struct KeywordTables {
    pub(super) num_kw_states: usize,
    pub(super) num_kw_classes: usize,
    pub(super) num_keywords: usize,
    pub(super) kw_next_state: Vec<i32>,
    pub(super) kw_deltas: Vec<i32>,
    pub(super) tok_kw_class: Vec<i32>,
}

pub(super) fn compile_keywords(
    piece_bytes_by_id: &[Vec<u8>],
    is_special_by_id: &[bool],
    is_stop_by_id: &[bool],
    spec: &MealyAutomatonSpec,
) -> KeywordTables {
    let vocab_size = piece_bytes_by_id.len();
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
    let kw_reset_cls = *kw_prof_to_cls
        .entry(kw_reset_prof.clone())
        .or_insert_with(|| {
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

    KeywordTables {
        num_kw_states,
        num_kw_classes,
        num_keywords,
        kw_next_state,
        kw_deltas,
        tok_kw_class,
    }
}
