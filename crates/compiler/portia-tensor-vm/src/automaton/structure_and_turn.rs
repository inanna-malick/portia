use super::{
    NUM_AUX_COUNTERS, NUM_STRUCT_COUNTERS, STRUCT_FLAG_HAS_TEXT_SINCE_STAR,
    STRUCT_FLAG_STAR_RUN_EQ1, STRUCT_FLAG_STAR_RUN_EQ2, STRUCT_FLAG_STAR_RUN_GE3,
    TURN_EVT_ENTER_ASST, TURN_EVT_ENTER_THINK, TURN_EVT_KEEP_START, TURN_EVT_NONE,
    TURN_FLAG_IN_ASSISTANT, TURN_FLAG_IN_PROMPT, TURN_FLAG_IN_THINK,
};

pub(super) const TURN_ASST_AFTER_IMSTART: u8 = 75;
const TURN_ASST_AFTER_COLON: u8 = 76;
const TURN_IN_THINK: u8 = 83;
const TURN_AFTER_END_THINK_NL0: u8 = 91;
const TURN_AFTER_END_THINK_NL1: u8 = 92;
const TURN_AFTER_END_THINK_NL2: u8 = 93;
pub(super) const TURN_ASST_LOCKED: u8 = 94;
pub(super) const NUM_TURN_STATES_RAW: usize = 95;

// ── 2. Structural Automaton (`*...*` Highlights, `<<...>>` Titles, `******` & `***` Seps) ──

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct StructByteState {
    at_line_start: bool,
    /// `0`: outside, `1`: saw `1..=2` opening `*`, `2`: inside `*...` with content, `3`: absorb 2nd closing `*`.
    hl_phase: u8,
    /// Consecutive `*` run (`0..=6`, saturating at `6`).
    star_run: u8,
    /// `0`: outside, `1`: `<`, `2`: `<<` waiting content, `3`: `<<...` with content, `4`: `<<...>`.
    angle_phase: u8,
    /// Non-whitespace, non-`*` content seen since start or last completed `***` divider.
    has_text_since_star: bool,
}

impl StructByteState {
    pub(super) const INITIAL: Self = Self {
        at_line_start: true,
        hl_phase: 0,
        star_run: 0,
        angle_phase: 0,
        has_text_since_star: false,
    };

    #[inline]
    pub(super) const fn flags(self) -> i32 {
        let mut f = 0i32;
        if self.has_text_since_star {
            f |= STRUCT_FLAG_HAS_TEXT_SINCE_STAR;
        }
        if self.star_run >= 3 {
            f |= STRUCT_FLAG_STAR_RUN_GE3;
        } else if self.star_run == 1 {
            f |= STRUCT_FLAG_STAR_RUN_EQ1;
        } else if self.star_run == 2 {
            f |= STRUCT_FLAG_STAR_RUN_EQ2;
        }
        f
    }
}

pub(super) fn step_struct_byte(
    st: StructByteState,
    b: u8,
) -> (StructByteState, [i32; NUM_STRUCT_COUNTERS]) {
    let mut next = st;
    let mut d = [0i32; NUM_STRUCT_COUNTERS];

    // If previous run was `3..=5` stars (`***`, `****`, `*****`) and a non-`*` byte arrives, commit `StarDividers` (`d[3]`):
    if (3..=5).contains(&st.star_run) && b != b'*' && st.has_text_since_star {
        d[3] += 1;
        next.has_text_since_star = false;
    }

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

    // 2. Update `*...*` highlight, `******` separator, & `***` section-divider tracker:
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
            next.has_text_since_star = true;
            if next.hl_phase == 1 {
                next.hl_phase = 2;
            } else if next.hl_phase == 3 {
                next.hl_phase = 0;
            }
        }
    }

    (next, d)
}

// ── 2b. Auxiliary Structural Automaton (`P.S.`, `P.P.S.`, `[Placeholders]`, `CapWords`) ──

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct AuxStructByteState {
    /// `0`: outside `[...]`, `1`: saw `[` empty, `2`: inside `[...` with `>= 1` char.
    brack_phase: u8,
    /// `0`: outside `[A-Za-z]`, `1`: in `[A-Z]+`, `2`: in mixed/lowercase `[A-Za-z]+`.
    cap_phase: u8,
    /// `0`: at word boundary (`\W`), `1`: inside other word (`\w`),
    /// `2`: `\b[Pp]`, `3`: `\b[Pp](?:\.|\s+)`, `4`: `\b[Pp]\.?\s*[Pp]`,
    /// `5`: `\b[Pp]\.?\s*[Pp](?:\.|\s+)`, `6`: `\b[Pp]\.?\s*[Ss]`, `7`: `\b[Pp]\.?\s*[Pp]\.?\s*[Ss]`.
    ps_phase: u8,
    /// `true` iff the most recent non-whitespace byte was `'"'`.
    last_nonws_quote: bool,
}

impl AuxStructByteState {
    pub(super) const INITIAL: Self = Self {
        brack_phase: 0,
        cap_phase: 0,
        ps_phase: 0,
        last_nonws_quote: false,
    };

    #[inline]
    pub(super) const fn stop_bonuses(self) -> [i32; 4] {
        [
            (self.ps_phase == 6) as i32,
            (self.ps_phase == 7) as i32,
            (self.cap_phase == 1) as i32,
            self.last_nonws_quote as i32,
        ]
    }
}

pub(super) fn step_aux_struct_byte(
    st: AuxStructByteState,
    b: u8,
) -> (AuxStructByteState, [i32; NUM_AUX_COUNTERS]) {
    let mut next = st;
    let mut d = [0i32; NUM_AUX_COUNTERS]; // [PsCount, PpsCount, Placeholders, CapWords]

    if !matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
        next.last_nonws_quote = b == b'"';
    }

    // 1. `[placeholder]` square-bracket tracker (`re.findall(r"\[[^\[\]\n]+\]", resp)`):
    match (next.brack_phase, b) {
        (_, b'[') => next.brack_phase = 1,
        (0, _) => {}
        (1, b']' | b'\n' | b'\r') => next.brack_phase = 0,
        (1, _) => next.brack_phase = 2,
        (2, b']') => {
            d[2] += 1; // Placeholders
            next.brack_phase = 0;
        }
        (2, b'\n' | b'\r') => next.brack_phase = 0,
        (_, _) => next.brack_phase = 2,
    }

    // 2. `[A-Za-z]+` all-uppercase word frequency tracker:
    if b.is_ascii_uppercase() {
        if next.cap_phase == 0 {
            next.cap_phase = 1;
        }
    } else if b.is_ascii_lowercase() {
        next.cap_phase = 2;
    } else {
        if next.cap_phase == 1 {
            d[3] += 1; // CapWords
        }
        next.cap_phase = 0;
    }

    // 3. Word-boundary `P.S.` (`d[0]`) and `P.P.S.` (`d[1]`) tracker:
    let is_w = b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80;
    let is_sp = matches!(b, b' ' | b'\t');
    match next.ps_phase {
        0 => {
            if matches!(b, b'P' | b'p') {
                next.ps_phase = 2;
            } else if is_w {
                next.ps_phase = 1;
            }
        }
        1 => {
            if !is_w {
                next.ps_phase = 0;
            }
        }
        2 => {
            if b == b'.' || is_sp {
                next.ps_phase = 3;
            } else if matches!(b, b'P' | b'p') {
                next.ps_phase = 4;
            } else if matches!(b, b'S' | b's') {
                next.ps_phase = 6;
            } else if is_w {
                next.ps_phase = 1;
            } else {
                next.ps_phase = 0;
            }
        }
        3 => {
            if is_sp {
                next.ps_phase = 3;
            } else if matches!(b, b'P' | b'p') {
                next.ps_phase = 4;
            } else if matches!(b, b'S' | b's') {
                next.ps_phase = 6;
            } else if is_w {
                next.ps_phase = 1;
            } else {
                next.ps_phase = 0;
            }
        }
        4 => {
            if b == b'.' || is_sp {
                next.ps_phase = 5;
            } else if matches!(b, b'S' | b's') {
                next.ps_phase = 7;
            } else if is_w {
                next.ps_phase = 1;
            } else {
                next.ps_phase = 0;
            }
        }
        5 => {
            if is_sp {
                next.ps_phase = 5;
            } else if matches!(b, b'S' | b's') {
                next.ps_phase = 7;
            } else if is_w {
                next.ps_phase = 1;
            } else {
                next.ps_phase = 0;
            }
        }
        6 => {
            if !is_w {
                d[0] += 1; // PsCount
                next.ps_phase = 0;
            } else {
                next.ps_phase = 1;
            }
        }
        7 => {
            if !is_w {
                d[1] += 1; // PpsCount
                next.ps_phase = 0;
            } else {
                next.ps_phase = 1;
            }
        }
        _ => next.ps_phase = if is_w { 1 } else { 0 },
    }

    (next, d)
}

pub(super) fn canonicalize_aux_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let mut len = 0usize;
    let mut prev = 0u8;
    for &b in piece {
        let m = match b {
            b'[' | b']' | b'"' | b'\n' | b'\r' | b'.' | b'P' | b'p' | b'S' | b's' => b,
            b' ' | b'\t' => b' ',
            b'A'..=b'Z' => b'A',
            b'a'..=b'z' => b'a',
            b'0'..=b'9' | b'_' => b'0',
            0x80..=0xFF => b'0',
            _ => b':',
        };
        if matches!(m, b'A' | b'a' | b'0' | b' ' | b':') && m == prev {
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

pub(super) fn canonicalize_struct_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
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
pub(super) struct JsonByteState {
    fence: u8,
    phase: u8,
    depth: u8,
}

impl JsonByteState {
    pub(super) const INITIAL: Self = Self {
        fence: 0,
        phase: 0,
        depth: 0,
    };
    pub(super) const INVALID: Self = Self {
        fence: 0,
        phase: 5,
        depth: 0,
    };

    #[inline]
    pub(super) const fn is_valid_stop(self) -> bool {
        self.phase == 4 && (self.fence == 0 || self.fence == 7)
    }
}

pub(super) fn step_json_byte(st: JsonByteState, b: u8) -> JsonByteState {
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

pub(super) fn canonicalize_json_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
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

pub(super) fn step_turn_byte(st: u8, b: u8) -> (u8, i32) {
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

pub(super) const fn turn_state_flag_bits(st: u8) -> i32 {
    if st <= 74 {
        TURN_FLAG_IN_PROMPT
    } else if st >= TURN_IN_THINK && st <= 90 {
        TURN_FLAG_IN_THINK
    } else {
        TURN_FLAG_IN_ASSISTANT
    }
}

#[inline]
pub(super) const fn is_turn_relevant_byte(b: u8) -> bool {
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

pub(super) fn canonicalize_turn_piece(piece: &[u8]) -> Option<([u8; 16], usize)> {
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
