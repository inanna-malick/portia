use super::{
    CompiledMealyTables, MealyAutomatonSpec, NUM_AUX_COUNTERS, NUM_IFEVAL_EMIT_ROWS,
    NUM_IFEVAL_TOK_COLS, NUM_PROMPT_RULES, NUM_STRUCT_COUNTERS, TURN_EVT_ENTER_ASST,
    TURN_EVT_ENTER_THINK, TURN_EVT_KEEP_START, TURN_EVT_NONE, WORD_HASH_MOD,
};

use std::collections::{HashMap, VecDeque};

use crate::lexer::EMIT_ROW_WIDTH;

use super::layout_and_kw::{compile_keywords, compile_layout, KeywordTables, LayoutTables};

use super::prompt_latch::{
    build_minimized_prompt_latch_mealy, build_prompt_int_automaton, byte_to_prompt_sym,
    canonicalize_prompt_syms_inline, PSYM_NUM, PSYM_SPACE,
};

use super::structure_and_turn::{
    canonicalize_aux_piece, canonicalize_json_piece, canonicalize_struct_piece,
    canonicalize_turn_piece, is_turn_relevant_byte, step_aux_struct_byte, step_json_byte,
    step_struct_byte, step_turn_byte, turn_state_flag_bits, AuxStructByteState, JsonByteState,
    StructByteState, NUM_TURN_STATES_RAW, TURN_ASST_AFTER_IMSTART, TURN_ASST_LOCKED,
};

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

fn encode_best_prefix_row(
    by_bytes: &HashMap<&[u8], u32>,
    max_tok_len: usize,
    candidates: &[&[u8]],
) -> [i32; EMIT_ROW_WIDTH] {
    for &cand in candidates {
        let row = encode_optional_prefix_row(by_bytes, max_tok_len, cand);
        if row[0] > 0 {
            return row;
        }
    }
    [0; EMIT_ROW_WIDTH]
}

fn compute_token_word_hash_cols(piece: &[u8]) -> (i32, i32, i32, i32) {
    let mut alpha_mask = 0i32;
    let mut num_runs = 0usize;
    let mut first_start = 0usize;
    let mut first_mul = 0i64;
    let mut first_hash = 0i64;
    let mut last_hash = 0i64;

    let mut i = 0usize;
    while i < piece.len() {
        let b = piece[i];
        if b.is_ascii_alphabetic() {
            let start = i;
            let mut m = 1i64;
            let mut h = 0i64;
            while i < piece.len() && piece[i].is_ascii_alphabetic() {
                let low = piece[i].to_ascii_lowercase();
                alpha_mask |= 1i32 << (low - b'a');
                let c = i64::from(low - b'a' + 1);
                m = (m * 29) % WORD_HASH_MOD;
                h = (h * 29 + c) % WORD_HASH_MOD;
                i += 1;
            }
            if num_runs == 0 {
                first_start = start;
                first_mul = m;
                first_hash = h;
            }
            last_hash = h;
            num_runs += 1;
        } else {
            i += 1;
        }
    }

    if num_runs == 0 {
        return (0, 0, 0, 0);
    }
    let lead_mul = if first_start == 0 {
        first_mul as i32
    } else {
        0
    };
    let lead_add = first_hash as i32;
    let tail_hash = if num_runs >= 2 { last_hash as i32 } else { 0 };
    (alpha_mask, lead_mul, lead_add, tail_hash)
}

/// Compile synchronous layout, structural, JSON, turn-header, prompt-latch, and keyword Mealy tables.
pub fn compile_mealy_automaton(
    piece_bytes_by_id: &[Vec<u8>],
    is_special_by_id: &[bool],
    is_stop_by_id: &[bool],
    spec: &MealyAutomatonSpec,
    enable_ifeval_prompt_latches: bool,
    enable_bbh_auto_latches: bool,
) -> CompiledMealyTables {
    let vocab_size = piece_bytes_by_id.len();
    let LayoutTables {
        num_layout_states,
        num_layout_classes,
        layout_next_state,
        layout_deltas,
        layout_stop_sentence_bonus,
        layout_state_flags,
        tok_constraint_bits,
        tok_layout_class,
    } = compile_layout(piece_bytes_by_id, is_special_by_id, is_stop_by_id, spec);

    // 2. Structural 4-counter Mealy (`Highlights`, `TitleAngles`, `SixStarSeps`, `StarDividers`).
    let mut struct_to_idx: HashMap<StructByteState, usize> = HashMap::new();
    let mut struct_states = vec![StructByteState::INITIAL];
    struct_to_idx.insert(StructByteState::INITIAL, 0);
    let mut s_bfs = VecDeque::from([StructByteState::INITIAL]);
    while let Some(st) = s_bfs.pop_front() {
        for b in 0u16..=255u16 {
            let (nxt, _) = step_struct_byte(st, b as u8);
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
    let mut struct_state_flags = vec![0i32; num_struct_states];
    for (si, &st) in struct_states.iter().enumerate() {
        struct_state_flags[si] = st.flags();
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

    // 2b. Auxiliary structural 4-counter Mealy (`PsCount`, `PpsCount`, `Placeholders`, `CapWords`).
    let mut aux_to_idx: HashMap<AuxStructByteState, usize> = HashMap::new();
    let mut aux_states = vec![AuxStructByteState::INITIAL];
    aux_to_idx.insert(AuxStructByteState::INITIAL, 0);
    let mut a_bfs = VecDeque::from([AuxStructByteState::INITIAL]);
    while let Some(st) = a_bfs.pop_front() {
        for b in 0u16..=255u16 {
            let (nxt, _) = step_aux_struct_byte(st, b as u8);
            if let std::collections::hash_map::Entry::Vacant(e) = aux_to_idx.entry(nxt) {
                let idx = aux_states.len();
                e.insert(idx);
                aux_states.push(nxt);
                a_bfs.push_back(nxt);
            }
        }
    }
    let num_aux_states = aux_states.len();
    let mut a_byte_next = vec![[0usize; 256]; num_aux_states];
    let mut a_byte_delta = vec![[[0i32; NUM_AUX_COUNTERS]; 256]; num_aux_states];
    let mut aux_stop_bonuses = vec![0i32; num_aux_states * 4];
    for (ai, &st) in aux_states.iter().enumerate() {
        let sb = st.stop_bonuses();
        aux_stop_bonuses[ai * 4..ai * 4 + 4].copy_from_slice(&sb);
        for b in 0u16..=255u16 {
            let bu8 = b as u8;
            let (nxt, d) = step_aux_struct_byte(st, bu8);
            a_byte_next[ai][bu8 as usize] = aux_to_idx[&nxt];
            a_byte_delta[ai][bu8 as usize] = d;
        }
    }

    type AuxProfile = Vec<(i32, [i32; NUM_AUX_COUNTERS])>;
    let mut aux_prof_to_cls: HashMap<AuxProfile, i32> = HashMap::new();
    let mut aux_profiles: Vec<AuxProfile> = Vec::new();
    let mut inline_aux_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();
    let aux_noop: AuxProfile = (0..num_aux_states)
        .map(|s| (s as i32, [0i32; NUM_AUX_COUNTERS]))
        .collect();
    aux_prof_to_cls.insert(aux_noop.clone(), 0);
    aux_profiles.push(aux_noop);

    // 3. JSON container/fence Mealy.
    let mut json_to_idx: HashMap<JsonByteState, usize> = HashMap::new();
    let mut json_states = vec![JsonByteState::INITIAL, JsonByteState::INVALID];
    json_to_idx.insert(JsonByteState::INITIAL, 0);
    json_to_idx.insert(JsonByteState::INVALID, 1);
    let mut j_bfs = VecDeque::from([JsonByteState::INITIAL, JsonByteState::INVALID]);
    while let Some(st) = j_bfs.pop_front() {
        for b in 0u16..=255u16 {
            let nxt = step_json_byte(st, b as u8);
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
        build_minimized_prompt_latch_mealy(enable_ifeval_prompt_latches, enable_bbh_auto_latches);
    type LatchProfile = Vec<(i32, u64)>;
    let mut pl_prof_to_cls: HashMap<LatchProfile, i32> = HashMap::new();
    let mut pl_profiles: Vec<LatchProfile> = Vec::new();
    let mut inline_pl_cache: HashMap<([u8; 16], usize), i32> = HashMap::new();
    let pl_noop: LatchProfile = (0..num_prompt_latch_states)
        .map(|s| (s as i32, 0u64))
        .collect();
    pl_prof_to_cls.insert(pl_noop.clone(), 0);
    pl_profiles.push(pl_noop);

    let mut tok_ifeval_cls = vec![0i32; vocab_size * NUM_IFEVAL_TOK_COLS];
    let mut token_letter_counts = vec![0u8; 26 * vocab_size];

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

        for &b in piece {
            if b.is_ascii_alphabetic() {
                let ch = (b.to_ascii_lowercase() - b'a') as usize;
                let cell = &mut token_letter_counts[ch * vocab_size + tid];
                *cell = cell.saturating_add(1);
            }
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
                    for c in 0..NUM_STRUCT_COUNTERS {
                        acc[c] += d[c];
                    }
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

        // Auxiliary structural class (`PsCount`, `PpsCount`, `Placeholders`, `CapWords`):
        let a_key = canonicalize_aux_piece(piece);
        let a_cls = if let Some(key) = a_key.filter(|k| inline_aux_cache.contains_key(k)) {
            inline_aux_cache[&key]
        } else {
            let scan: &[u8] = if let Some((ref buf, len)) = a_key {
                &buf[..len]
            } else {
                piece
            };
            let mut aprof = Vec::with_capacity(num_aux_states);
            for s0 in 0..num_aux_states {
                let mut cur = s0;
                let mut acc = [0i32; NUM_AUX_COUNTERS];
                for &b in scan {
                    let d = a_byte_delta[cur][b as usize];
                    for c in 0..NUM_AUX_COUNTERS {
                        acc[c] += d[c];
                    }
                    cur = a_byte_next[cur][b as usize];
                }
                aprof.push((cur as i32, acc));
            }
            let cid = *aux_prof_to_cls.entry(aprof.clone()).or_insert_with(|| {
                let id = aux_profiles.len() as i32;
                aux_profiles.push(aprof);
                id
            });
            if let Some(key) = a_key {
                inline_aux_cache.insert(key, cid);
            }
            cid
        };
        let (alpha_mask, lead_mul, lead_add, tail_hash) = compute_token_word_hash_cols(piece);
        tok_ifeval_cls[col_base] = (s_cls & 0x7FFF) | ((a_cls & 0x7FFF) << 15);
        tok_ifeval_cls[col_base + 1] = (j_cls & 0x7FFF) | ((tail_hash & 0x7FFF) << 15);
        tok_ifeval_cls[col_base + 4] = alpha_mask;
        tok_ifeval_cls[col_base + 5] = (lead_mul & 0x7FFF) | ((lead_add & 0x7FFF) << 15);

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
            tok_ifeval_cls[col_base + 3] = pi_cls & 0x7FFF;
        }

        if enable_ifeval_prompt_latches || enable_bbh_auto_latches {
            // Prompt rule-latch class (stack-cached by canonical `PromptSym` sequence!):
            let pl_key = canonicalize_prompt_syms_inline(piece);
            let pl_cls = if let Some(key) = pl_key.filter(|k| inline_pl_cache.contains_key(k)) {
                inline_pl_cache[&key]
            } else {
                let mut lprof = Vec::with_capacity(num_prompt_latch_states);
                if let Some((ref sym_buf, sym_len)) = pl_key {
                    for s0 in 0..num_prompt_latch_states {
                        let mut cur = s0;
                        let mut mask = 0u64;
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
                        let mut mask = 0u64;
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
            tok_ifeval_cls[col_base + 3] |= (pl_cls & 0x7FFF) << 15;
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

    let num_aux_classes = aux_profiles.len();
    let mut aux_next_state = vec![0i32; num_aux_states * num_aux_classes];
    let mut aux_deltas = vec![0i32; num_aux_states * num_aux_classes * NUM_AUX_COUNTERS];
    for (cls, prof) in aux_profiles.iter().enumerate() {
        for (s, (nxt, d)) in prof.iter().enumerate() {
            aux_next_state[s * num_aux_classes + cls] = *nxt;
            let base = (s * num_aux_classes + cls) * NUM_AUX_COUNTERS;
            aux_deltas[base..base + NUM_AUX_COUNTERS].copy_from_slice(d);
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
        vec![0i32; num_prompt_latch_states * num_prompt_latch_classes * 2];
    for (cls, prof) in pl_profiles.iter().enumerate() {
        for (s, &(nxt, m)) in prof.iter().enumerate() {
            let idx = s * num_prompt_latch_classes + cls;
            prompt_latch_next_state[idx] = nxt;
            prompt_latch_rule_hits[idx * 2] = (m & 0x7FFF_FFFF) as i32;
            prompt_latch_rule_hits[idx * 2 + 1] = ((m >> 31) & 0x7FFF_FFFF) as i32;
        }
    }

    // 6. Forced step-0 / `<think>`-cap / EOS-rescue prefix tokenizations:
    let mut by_bytes: HashMap<&[u8], u32> = HashMap::new();
    let mut max_tok_len = 1usize;
    let mut special_end_think_tid: Option<u32> = None;
    for (id, piece) in piece_bytes_by_id.iter().enumerate() {
        if !is_stop_by_id[id] && piece.as_slice() == b"</think>" {
            special_end_think_tid =
                Some(special_end_think_tid.map_or(id as u32, |cur| cur.min(id as u32)));
        }
        if is_special_by_id[id] || is_stop_by_id[id] || piece.is_empty() || piece.len() > 8 {
            continue;
        }
        max_tok_len = max_tok_len.max(piece.len());
        by_bytes
            .entry(piece.as_slice())
            .and_modify(|cur| *cur = (*cur).min(id as u32))
            .or_insert(id as u32);
    }
    let emit_row_candidates_base: [&[&[u8]]; 12] = [
        &[b"\""],
        &[b"{"],
        &[b"\n\nP.S. ", b"\n\nP.S.", b"\nP.S. ", b"\nP.S.", b"\nPS:"],
        &[b"\n\np.s. ", b"\n\np.s.", b"\np.s. ", b"\np.s.", b"\nps:"],
        &[b"\n\nP.P.S. ", b"\nP.P.S.", b"\nP.P.S", b"PPS:"],
        &[b"\n\np.p.s. ", b"\np.p.s.", b"\np.p.s", b"pps:"],
        &[b"\n******\n", b"******"],
        &[b"\n***\n", b"\n***", b"***\n"],
        &[b"\n* ", b"\n- "],
        &[b" [1]", b"[1]"],
        &[b" *1*", b"*1*"],
        &[b"\n<<", b"<<"],
    ];
    let mut ifeval_emit_prefixes = Vec::with_capacity(NUM_IFEVAL_EMIT_ROWS * EMIT_ROW_WIDTH);
    for cands in emit_row_candidates_base {
        ifeval_emit_prefixes.extend_from_slice(&encode_best_prefix_row(
            &by_bytes,
            max_tok_len,
            cands,
        ));
    }
    let end_think_row = if let Some(tid) = special_end_think_tid {
        let mut r = [0i32; EMIT_ROW_WIDTH];
        r[0] = 1;
        r[1] = tid as i32;
        r
    } else {
        encode_best_prefix_row(&by_bytes, max_tok_len, &[b"</think>"])
    };
    ifeval_emit_prefixes.extend_from_slice(&end_think_row);
    ifeval_emit_prefixes.extend_from_slice(&encode_best_prefix_row(
        &by_bytes,
        max_tok_len,
        &[b" "],
    ));

    let KeywordTables {
        num_kw_states,
        num_kw_classes,
        num_keywords,
        kw_next_state,
        kw_deltas,
        tok_kw_class,
    } = compile_keywords(piece_bytes_by_id, is_special_by_id, is_stop_by_id, spec);

    CompiledMealyTables {
        num_layout_states,
        num_layout_classes,
        layout_next_state,
        layout_deltas,
        layout_stop_sentence_bonus,
        layout_state_flags,
        num_kw_states,
        num_kw_classes,
        num_keywords,
        kw_next_state,
        kw_deltas,
        num_struct_states,
        num_struct_classes,
        struct_next_state,
        struct_deltas,
        struct_state_flags,
        num_aux_states,
        num_aux_classes,
        aux_next_state,
        aux_deltas,
        aux_stop_bonuses,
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
        num_prompt_latch_rules: if enable_ifeval_prompt_latches {
            NUM_PROMPT_RULES
        } else if enable_bbh_auto_latches {
            2
        } else {
            0
        },
        prompt_latch_next_state,
        prompt_latch_rule_hits,
        ifeval_emit_prefixes,
        token_letter_counts,
        tok_constraint_bits,
        tok_layout_class,
        tok_kw_class,
        tok_ifeval_cls,
    }
}
