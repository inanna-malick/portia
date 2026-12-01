use super::PromptRuleId;

use std::collections::{HashMap, VecDeque};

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
];

pub(super) struct PromptIntAutomaton {
    pub(super) num_states: usize,
    trie_children: Vec<[Option<usize>; 26]>,
    trie_val: Vec<Option<i32>>,
    pub(super) relevant_alpha: [bool; 256],
}

pub(super) fn build_prompt_int_automaton() -> PromptIntAutomaton {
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
    pub(super) fn eval_piece_from(&self, s0: usize, piece: &[u8]) -> [i32; 5] {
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

const NUM_PROMPT_SYMS: usize = 37;
pub(super) const PSYM_SPACE: usize = 0;
pub(super) const PSYM_NUM: usize = 27;

#[inline]
pub(super) const fn byte_to_prompt_sym(b: u8) -> usize {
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
        b'"' => 34,
        b'+' => 35,
        b'-' => 36,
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

pub(crate) fn prompt_rules_for_bits(bits: u64) -> Vec<PromptRuleId> {
    let mut ids = canonical_prompt_rule_patterns()
        .into_iter()
        .map(|(rule, _)| rule)
        .filter(|rule| rule.bit() & bits != 0)
        .collect::<Vec<_>>();
    ids.sort_unstable_by_key(|rule| *rule as usize);
    ids.dedup();
    ids
}

fn canonical_prompt_rule_patterns() -> Vec<(PromptRuleId, String)> {
    let raw_specs: &[(PromptRuleId, &[&str])] = &[
        (
            PromptRuleId::NoComma,
            &[
                " no comma",
                " without comma",
                " without any comma",
                " using comma",
                " using any comma",
                " use comma",
                " use any comma",
                " use of comma",
                " use of any comma",
                " avoid comma",
                " avoid any comma",
                " include comma",
                " include any comma",
                " contain comma",
                " contain any comma",
            ],
        ),
        (
            PromptRuleId::LowercaseEnglish,
            &[
                " all lowercase",
                " in lowercase",
                " in all lowercase",
                " lowercase letters only",
                " only lowercase",
                " only use lowercase",
                " no capital letters",
                " any capital letters",
                " without capital letters",
                " without using capital",
                " letters are lowercase",
                " letters lowercased",
                " lower case letters",
                " in lowercases",
                " is capitalized whatsoever",
            ],
        ),
        (
            PromptRuleId::UppercaseEnglish,
            &[
                " response should be in all capital",
                " and in all capital",
                " response in all capital",
                " in all capital letters and in english",
                " answer in all capital",
                " answer in all caps",
                " answer in all-caps",
                " reply in all caps",
                " reply in all-caps",
                " use all capital letters",
                " all uppercase",
                " in uppercase",
                " capital letters only",
                " only capital letters",
                " only use capital letters",
                " uppercase letters only",
                " no lowercase letters",
                " contain lowercase letters",
                " response should be capitalized",
                " capitalize all your words",
                " capitalize every letter",
            ],
        ),
        (
            PromptRuleId::WrapDoubleQuotes,
            &[
                " in double quot",
                " with double quot",
                " double quotation marks",
                " double quotes around",
                " double quotes should",
            ],
        ),
        (
            PromptRuleId::Postscript,
            &[
                " a postscript",
                " a post script",
                " a post-script",
                " start with p.s",
                " starting with p.s",
                " starts with p.s",
                " p.s at the end",
                " p.s. at the end",
            ],
        ),
        (PromptRuleId::PostscriptPps, &[" p.p.s"]),
        (
            PromptRuleId::JsonFormat,
            &[
                " json format",
                " output in json",
                " response in json",
                " be in json",
                " valid json",
                " as a json",
                " contain a json",
                " one json block",
            ],
        ),
        (
            PromptRuleId::TitleDoubleAngle,
            &[
                " double angular brackets",
                " double angle brackets",
                " double-angle brackets",
                "<<",
            ],
        ),
        (
            PromptRuleId::TwoResponses,
            &[
                " two different responses",
                " two responses",
                " two critiques",
                " six asterisk",
                "******",
            ],
        ),
        (
            PromptRuleId::StarParagraphsMarker,
            &[
                "***",
                " three asterisk",
                " # asterisk",
                " # aterisk",
                " markdown divider",
            ],
        ),
        (
            PromptRuleId::ExactNlParagraphsMarker,
            &[" two new lines", " # new lines"],
        ),
        (
            PromptRuleId::CapWordClause,
            &[
                " words with all cap",
                " words in all cap",
                " words or phrases in all cap",
                " words be in all cap",
                " be in all cap",
                " words with cap",
                " all caps words",
                " all-caps words",
                " capitalized words",
                " stress words",
            ],
        ),
        (
            PromptRuleId::ForbidWordCue,
            &[
                " not say the word",
                " not use the word",
                " not use words",
                " not include the word",
                " not include words",
                " not include the keyword",
                " not include the following keyword",
                " don't include the keyword",
                " doesn't include the keyword",
                " don't include the word",
                " doesn't include the word",
                " don't use the word",
                " doesn't use the word",
                " not include keyword",
                " not contain the word",
                " don't contain the word",
                " doesn't contain the word",
                " not mention the word",
                " not mention the keyword",
                " do not mention",
                " without using the word",
                " without using the keyword",
                " without saying the word",
                " without mentioning the word",
                " avoid using the word",
                " avoid using the keyword",
                " avoid using the following keyword",
                " avoid the following keyword",
                " avoid the word",
                " avoid the keyword",
                " exclude the word",
                " exclude the keyword",
                " not to include negative words such as",
                " do not include \"",
                " do not include '",
                " do not use \"",
                " do not use '",
                " do not say \"",
                " do not say '",
            ],
        ),
        (
            PromptRuleId::BanLetterCue,
            &[
                " not include the letter",
                " not contain the letter",
                " don't contain the letter",
                " doesn't contain the letter",
                " without using the letter",
                " not use the letter",
                " don't use the letter",
                " doesn't use the letter",
                " without the letter",
                " avoid using the letter",
                " avoid the letter",
            ],
        ),
        (
            PromptRuleId::CmpGe,
            &[" at least", " minimum of", " no fewer than"],
        ),
        (PromptRuleId::CmpGt, &[" more than", " over"]),
        (
            PromptRuleId::CmpLt,
            &[" less than", " fewer than", " under"],
        ),
        (
            PromptRuleId::CmpLe,
            &[" at most", " no more than", " maximum of", " longer than"],
        ),
        (PromptRuleId::CmpExact, &[" exactly"]),
        (PromptRuleId::UnitWord, &[" word"]),
        (PromptRuleId::UnitSentence, &[" sentence"]),
        (PromptRuleId::UnitParagraph, &[" paragraph", " stanza"]),
        (
            PromptRuleId::UnitSection,
            &[" section", " part", " q and a"],
        ),
        (PromptRuleId::UnitBullet, &[" bullet"]),
        (PromptRuleId::UnitHighlight, &[" highlighted"]),
        (PromptRuleId::UnitPlaceholder, &[" placeholder"]),
        (PromptRuleId::UnitTime, &[" time"]),
        (
            PromptRuleId::PostGeWord,
            &[" or more word", "#+ word", "#-word"],
        ),
        (
            PromptRuleId::PostLeWord,
            &[
                " words or less",
                " words or fewer",
                " or less word",
                " or fewer word",
            ],
        ),
        (
            PromptRuleId::PostLeSentence,
            &[
                " sentences or less",
                " sentences or fewer",
                " or less sentence",
                " or fewer sentence",
            ],
        ),
        (
            PromptRuleId::HighlightVerb,
            &[" highlight ", " italicize "],
        ),
        (PromptRuleId::PosLetterCue, &[" the letter"]),
        (
            PromptRuleId::SubjWordCue,
            &[" the word", " the keyword", " the name"],
        ),
        (
            PromptRuleId::SubjNegPred,
            &[
                " should not appear",
                " must not appear",
                " cannot appear",
                " cannot be in",
                " doesn't appear",
                " does not appear",
                " not appear in",
            ],
        ),
        (PromptRuleId::QuantAtLeastOnce, &[" at least once"]),
        (PromptRuleId::QuantAtLeastTwice, &[" at least twice"]),
        (
            PromptRuleId::QuantAtMostOnce,
            &[" at most once", " once or less", " less than twice"],
        ),
        (PromptRuleId::QuantOnlyOnce, &[" only once"]),
        (
            PromptRuleId::QuantAtMostTwice,
            &[" at most twice", " twice or less"],
        ),
        (PromptRuleId::QuantMoreThanOnce, &[" more than once"]),
        (PromptRuleId::QuantMoreThanTwice, &[" more than twice"]),
        (PromptRuleId::RangeConn, &[" to ", " and ", " or "]),
        (PromptRuleId::WordCountClause, &[" number of words"]),
        (PromptRuleId::SentCountClause, &[" number of sentences"]),
        (
            PromptRuleId::PerItemClause,
            &[" each line", " every line", " per line"],
        ),
        (PromptRuleId::PostOrMore, &[" or more"]),
        (PromptRuleId::SeparateVerb, &[" separate "]),
    ];

    let mut out = Vec::new();
    for &(rule, templates) in raw_specs {
        for &tmpl in templates {
            out.push((rule, tmpl.to_string()));
        }
    }
    out
}

type PromptSymMealy = (
    usize,
    Vec<[usize; NUM_PROMPT_SYMS]>,
    Vec<[u64; NUM_PROMPT_SYMS]>,
);

pub(crate) const BBH_RULE_BOOLEAN_BIT: u64 = 1 << 0;
pub(crate) const BBH_RULE_DYCK_BIT: u64 = 1 << 1;

fn canonical_bbh_auto_patterns() -> Vec<(u64, String)> {
    vec![
        (BBH_RULE_BOOLEAN_BIT, " boolean expression".to_string()),
        (BBH_RULE_BOOLEAN_BIT, " boolean formula".to_string()),
        (BBH_RULE_DYCK_BIT, " closed properly".to_string()),
        (BBH_RULE_DYCK_BIT, " dyck".to_string()),
    ]
}

pub(super) fn build_minimized_prompt_latch_mealy(
    enable_ifeval: bool,
    enable_bbh_auto: bool,
) -> PromptSymMealy {
    if !enable_ifeval && !enable_bbh_auto {
        return (
            1,
            vec![[0usize; NUM_PROMPT_SYMS]],
            vec![[0u64; NUM_PROMPT_SYMS]],
        );
    }

    let patterns: Vec<(u64, String)> = if enable_ifeval {
        canonical_prompt_rule_patterns()
            .into_iter()
            .map(|(r, s)| (r.bit(), s))
            .collect()
    } else {
        canonical_bbh_auto_patterns()
    };
    let mut goto: Vec<[Option<usize>; NUM_PROMPT_SYMS]> = vec![[None; NUM_PROMPT_SYMS]];
    let mut node_mask: Vec<u64> = vec![0];
    let mut incoming_sym: Vec<usize> = vec![usize::MAX];

    // Ensure `goto[0][PSYM_SPACE]` exists as the initial word-boundary state!
    goto.push([None; NUM_PROMPT_SYMS]);
    node_mask.push(0);
    incoming_sym.push(PSYM_SPACE);
    goto[0][PSYM_SPACE] = Some(1);
    let init_raw_state = 1usize;

    for (rule_bit, pat) in &patterns {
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
        node_mask[cur] |= *rule_bit;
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

    let mut hits_tbl = vec![[0u64; NUM_PROMPT_SYMS]; raw_n];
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
    let mut r_hits = vec![[0u64; NUM_PROMPT_SYMS]; r_n];
    for (ri, &orig) in reach_states.iter().enumerate() {
        for sym in 0..NUM_PROMPT_SYMS {
            r_next[ri][sym] = old_to_reach[&next_tbl[orig][sym]];
            r_hits[ri][sym] = hits_tbl[orig][sym];
        }
    }

    // 2. Moore Mealy partition refinement (`0` remains `init_state` because `ri = 0` is visited first).
    let mut block_of = vec![0usize; r_n];
    let mut init_sig_map: HashMap<[u64; NUM_PROMPT_SYMS], usize> = HashMap::new();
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
    let mut min_hits = vec![[0u64; NUM_PROMPT_SYMS]; num_blocks];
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

pub(super) fn canonicalize_prompt_syms_inline(piece: &[u8]) -> Option<([u8; 16], usize)> {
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
