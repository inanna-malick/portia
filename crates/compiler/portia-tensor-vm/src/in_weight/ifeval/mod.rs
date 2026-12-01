//! Native lowering for lexical, postscript and count constraints in IFEval.
//! The physical token stream drives both turn recognition and the compiled
//! rule latch. No request-specific rule or target is supplied at inference.
use crate::automaton::{
    CompiledMealyTables, PromptRuleId, NUM_IFEVAL_TOK_COLS, TOK_BIT_HAS_ASCII_LOWER,
    TOK_BIT_HAS_ASCII_UPPER, TOK_BIT_HAS_COMMA, TURN_EVT_NONE, TURN_FLAG_IN_ASSISTANT,
    TURN_FLAG_IN_PROMPT,
};
use crate::{
    lexer::{COL_LEADING_SPACE, COL_PRIMARY_INT_VAL, COL_PRIMARY_NUM_DIGITS},
    vm::PromptCountCapture,
    ReferenceTensorVm, TensorVmBundle, TensorVmError,
};
use std::collections::{BTreeMap, BTreeSet};

mod cascade;
mod layout;
mod physical;
mod registers;
pub use physical::{IfevalPorts, NativeIfevalLayout};

const OUTPUT_BITS: [i32; 4] = [
    TOK_BIT_HAS_COMMA,
    TOK_BIT_HAS_ASCII_UPPER,
    TOK_BIT_HAS_ASCII_LOWER,
    crate::automaton::TOK_BIT_IS_STOP | crate::automaton::TOK_BIT_EMOJI_OR_SUPERSCRIPT,
];

/// Deterministic Moore machine projected from the checkpoint's compiled Mealy tables.
/// `next[state][class]` consumes one BPE token. The output bits suppress
/// comma, uppercase, lowercase and premature stop/emoji vocabulary rows.
#[derive(Debug)]
pub struct NativeIfevalProgram {
    cascade: Option<cascade::Cascade>,
    horizon: usize,
    token_class: Vec<usize>,
    next: Vec<Vec<usize>>,
    mask: Vec<u8>,
    emitted: Vec<Option<u32>>,
    rescue_tokens: Vec<u32>,
    token_mask: Vec<u8>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    layout: layout::LayoutState,
    drain: Option<Drain>,
    capture: PromptCountCapture,
    minima: Minima,
    turn: usize,
    latch: usize,
    flags: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Drain {
    row: usize,
    index: usize,
}

impl Drain {
    fn new(t: &CompiledMealyTables, row: usize, index: usize) -> Option<Self> {
        let start = row.checked_mul(crate::lexer::EMIT_ROW_WIDTH)?;
        let length = usize::try_from(*t.ifeval_emit_prefixes.get(start)?)
            .ok()?
            .min(4);
        (index < length).then_some(Self { row, index })
    }

    fn token(self, t: &CompiledMealyTables) -> u32 {
        t.ifeval_emit_prefixes[self.row * crate::lexer::EMIT_ROW_WIDTH + 1 + self.index] as u32
    }

    fn advance(self, t: &CompiledMealyTables, token: u32) -> Option<Self> {
        if self.token(t) == token {
            Self::new(t, self.row, self.index + 1)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Minima {
    Counts([i32; 2]),
    OutsideContext,
}

impl Default for Minima {
    fn default() -> Self {
        Self::Counts([0, 0])
    }
}

#[derive(Clone, Copy)]
struct InputClass {
    turn: usize,
    latch: usize,
    layout: usize,
    aux: usize,
    token: u32,
}

fn numerical_units(tables: &CompiledMealyTables) -> bool {
    let mut seen =
        vec![false; tables.prompt_latch_next_state.len() / tables.num_prompt_latch_classes];
    let mut pending = vec![0];
    let units = PromptRuleId::UnitWord.bit() | PromptRuleId::UnitSentence.bit();
    while let Some(s) = pending.pop() {
        if std::mem::replace(&mut seen[s], true) {
            continue;
        }
        for c in 0..tables.num_prompt_latch_classes {
            let p = s * tables.num_prompt_latch_classes + c;
            if tables.prompt_rule_hits_u64(p) & units != 0 {
                return true;
            }
            pending.push(tables.prompt_latch_next_state[p] as usize);
        }
    }
    false
}

fn invalid(reason: impl Into<String>) -> TensorVmError {
    TensorVmError::InvalidConfig(reason.into())
}

impl State {
    fn advance(
        self,
        tables: &CompiledMealyTables,
        cfg: &crate::automaton::ConstraintSpec,
        c: InputClass,
        tracker: Option<&mut ReferenceTensorVm>,
        cap: i32,
    ) -> Result<Self, TensorVmError> {
        let turn_idx = self.turn * tables.num_turn_classes + c.turn;
        let turn = tables.turn_next_state[turn_idx] as usize;
        let prompt = |s| tables.turn_state_flags[s] & TURN_FLAG_IN_PROMPT != 0;
        if !prompt(self.turn) || !prompt(turn) || tables.turn_events[turn_idx] != TURN_EVT_NONE {
            // Once assistant generation starts the prompt rule machine is disarmed.
            let mut layout = self.layout;
            let mut drain = None;
            if tables.turn_state_flags[turn] & TURN_FLAG_IN_ASSISTANT != 0 {
                let minima = match self.minima {
                    Minima::Counts(m) => m,
                    Minima::OutsideContext => [0; 2],
                };
                if tables.turn_events[turn_idx] == TURN_EVT_NONE {
                    layout.step(tables, cfg, self.flags, minima, c.layout, c.aux);
                    drain = self.drain.and_then(|d| d.advance(tables, c.token));
                } else {
                    layout = Default::default();
                }
                if drain.is_none() && self.flags & layout::POSTSCRIPT != 0 {
                    drain = layout
                        .rescue(tables, cfg, self.flags, minima)
                        .and_then(|row| Drain::new(tables, row, 0));
                }
            } else {
                layout = Default::default();
            }
            return Ok(Self {
                drain,
                layout,
                capture: Default::default(),
                minima: self.minima,
                turn,
                latch: 0,
                flags: self.flags,
            });
        }
        let cell = self.latch * tables.num_prompt_latch_classes + c.latch;
        let hits = tables.prompt_rule_hits_u64(cell);
        let supported = PromptRuleId::NoComma.bit()
            | PromptRuleId::LowercaseEnglish.bit()
            | PromptRuleId::UppercaseEnglish.bit()
            | PromptRuleId::Postscript.bit()
            | PromptRuleId::PostscriptPps.bit()
            | PromptRuleId::CmpGe.bit()
            | PromptRuleId::CmpGt.bit()
            | PromptRuleId::UnitWord.bit()
            | PromptRuleId::UnitSentence.bit();
        if hits & !supported != 0 {
            let bits = hits & !supported;
            return Err(TensorVmError::UnsupportedNativeIfeval {
                rules: crate::automaton::prompt_rules_for_bits(bits),
                bits,
                state: self.latch,
                token: c.token,
            });
        }
        let mut flags = self.flags;
        if hits & PromptRuleId::NoComma.bit() != 0 {
            flags |= 1;
        }
        if hits & PromptRuleId::LowercaseEnglish.bit() != 0 {
            flags = (flags & !4) | 2;
        }
        if hits & PromptRuleId::UppercaseEnglish.bit() != 0 {
            flags = (flags & !2) | 4;
        }
        if hits & PromptRuleId::Postscript.bit() != 0 {
            flags |= layout::POSTSCRIPT;
        }
        if hits & PromptRuleId::PostscriptPps.bit() != 0 {
            flags |= layout::POSTSCRIPT | layout::PPS;
        }
        let (capture, minima) = match (tracker, self.minima) {
            (Some(vm), Minima::Counts(minima)) => {
                let (capture, counts) =
                    vm.project_count_token(self.capture, minima, self.latch, c.token, cap);
                (capture, Minima::Counts(counts))
            }
            _ => (Default::default(), self.minima),
        };
        Ok(Self {
            drain: None,
            capture,
            minima,
            layout: Default::default(),
            turn,
            latch: tables.prompt_latch_next_state[cell] as usize,
            flags,
        })
    }
}

impl NativeIfevalProgram {
    pub fn token_classes(&self) -> &[usize] {
        &self.token_class
    }
    pub fn state_masks(&self) -> &[u8] {
        &self.mask
    }
    /// Correction token selected at each state when the verified raw source winner is EOS.
    pub fn emitted_tokens(&self) -> &[Option<u32>] {
        &self.emitted
    }
    pub fn rescue_tokens(&self) -> &[u32] {
        &self.rescue_tokens
    }
    pub fn token_masks(&self) -> &[u8] {
        &self.token_mask
    }
    pub fn transitions(&self) -> &[Vec<usize>] {
        &self.next
    }

    pub fn compile(bundle: &TensorVmBundle, horizon: usize) -> Result<Self, TensorVmError> {
        if horizon == 0 {
            return Err(invalid(
                "native IFEval requires a positive physical horizon",
            ));
        }
        let cfg = &bundle.manifest.config;
        let allowed = crate::automaton::ConstraintSpec {
            ban_commas: cfg.constraints.ban_commas,
            min_words_before_stop: cfg.constraints.min_words_before_stop,
            min_sentences_before_stop: cfg.constraints.min_sentences_before_stop,
            ..Default::default()
        };
        if !cfg.step_prompt_tokens
            || !cfg.enable_ifeval_prompt_latches
            || cfg.constraints != allowed
            || cfg
                .constraints
                .min_words_before_stop
                .is_some_and(|n| n <= 0)
            || cfg
                .constraints
                .min_sentences_before_stop
                .is_some_and(|n| n <= 0)
        {
            return Err(invalid(
                "unsupported static constraint or prompt mode for native IFEval",
            ));
        }
        let tables = &bundle.mealy;
        let mut numeric =
            numerical_units(tables).then(|| ReferenceTensorVm::new(bundle.clone(), 1));
        let per_token = tables
            .layout_deltas
            .chunks_exact(crate::automaton::BASE_LAYOUT_COUNTERS)
            .flat_map(|row| {
                [
                    row[crate::automaton::CounterIndex::Words.idx()],
                    row[crate::automaton::CounterIndex::Sentences.idx()],
                ]
            })
            .max()
            .unwrap_or(0) as usize;

        let possible_rescue: BTreeSet<_> = (2..=5)
            .flat_map(|r| {
                (0..4).filter_map(move |i| Drain::new(tables, r, i).map(|d| d.token(tables)))
            })
            .collect();
        let mut class_ids = BTreeMap::new();
        let mut classes = Vec::new();
        let initial_classes = tables
            .tok_ifeval_cls
            .chunks_exact(NUM_IFEVAL_TOK_COLS)
            .enumerate()
            .map(|(tid, row)| {
                let lx = bundle.lexer.row(tid as u32);
                let integer = numeric.as_ref().map(|_| {
                    (
                        row[3] & 0x7fff,
                        lx[COL_PRIMARY_NUM_DIGITS],
                        lx[COL_PRIMARY_INT_VAL],
                        lx[COL_LEADING_SPACE],
                        tables.tok_constraint_bits[tid]
                            & crate::automaton::TOK_BIT_PROMPT_CLAUSE_END,
                    )
                });
                let class = (
                    row[2] as usize,
                    ((row[3] >> 15) & 0x7fff) as usize,
                    tables.tok_layout_class[tid] as usize,
                    ((row[0] >> 15) & 0x7fff) as usize,
                    integer,
                    possible_rescue.get(&(tid as u32)).copied(),
                );
                *class_ids.entry(class).or_insert_with(|| {
                    classes.push(InputClass {
                        turn: class.0,
                        latch: class.1,
                        layout: class.2,
                        aux: class.3,
                        token: tid as u32,
                    });
                    classes.len() - 1
                })
            })
            .collect::<Vec<_>>();
        let mut states = vec![State::default()];
        let mut depths = vec![0usize];
        let mut ids = BTreeMap::from([(State::default(), 0)]);
        let mut mask = Vec::new();
        let mut emitted = Vec::new();
        let mut next = Vec::new();
        while next.len() < states.len() {
            if states.len().saturating_mul(classes.len()) > 2_000_000 {
                return Err(invalid(
                    "reachable lexical IFEval transition table exceeds the native compiler limit",
                ));
            }
            let s = states[next.len()];
            let depth = depths[next.len()];
            emitted.push(s.drain.map(|d| d.token(tables)));
            let max_future = horizon
                .saturating_sub(depth + 1)
                .saturating_mul(per_token)
                .saturating_add(1)
                .min(100_000) as i32;
            mask.push(
                if tables.turn_state_flags[s.turn] & TURN_FLAG_IN_ASSISTANT != 0 {
                    match s.minima {
                        Minima::Counts(minima) => {
                            s.layout.mask(tables, &cfg.constraints, s.flags, minima)?
                        }
                        Minima::OutsideContext => {
                            (s.flags & 7) | u8::from(cfg.constraints.ban_commas) | 8
                        }
                    }
                } else {
                    0
                },
            );
            let mut row = Vec::with_capacity(classes.len());
            for &c in &classes {
                if depth == horizon {
                    row.push(0);
                    continue;
                }
                let mut dst = s.advance(
                    tables,
                    &cfg.constraints,
                    c,
                    numeric.as_mut(),
                    max_future + 1,
                )?;
                if tables.turn_state_flags[dst.turn] & TURN_FLAG_IN_PROMPT != 0
                    && matches!(dst.minima, Minima::Counts(v) if v.iter().any(|&n| n > max_future))
                {
                    // An already committed monotone obligation now exceeds every answer
                    // suffix. No later prompt can discharge or reduce it.
                    dst.minima = Minima::OutsideContext;
                    dst.capture = Default::default();
                }
                row.push(*ids.entry(dst).or_insert_with(|| {
                    states.push(dst);
                    depths.push(depth + 1);
                    states.len() - 1
                }));
            }
            next.push(row);
        }
        let (partition, representatives) =
            minimize_with_horizon(&next, &mask, &emitted, &depths, horizon);
        let mut compact = representatives
            .iter()
            .map(|&s| next[s].iter().map(|&t| partition[t]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let masks = representatives.iter().map(|&s| mask[s]).collect::<Vec<_>>();
        let mut cascade = if emitted.iter().any(Option::is_some) {
            None
        } else {
            cascade::Cascade::prove(
                tables,
                &classes
                    .iter()
                    .map(|v| (v.turn, v.latch))
                    .collect::<Vec<_>>(),
                &compact,
                &masks,
            )
        };
        // Merge columns only when both the observable program and all native
        // switch inputs agree. Physically indistinguishable tokens share a port.
        let mut seen = BTreeMap::new();
        let mut remap = Vec::new();
        let mut keep = Vec::new();
        for c in 0..classes.len() {
            let column = compact.iter().map(|r| r[c]).collect::<Vec<_>>();
            let controls = cascade.as_ref().map(|machine| {
                [&machine.cue, &machine.header].map(|w| {
                    (
                        w.writes[c],
                        w.events.iter().map(|e| e[c]).collect::<Vec<_>>(),
                    )
                })
            });
            let new = seen.len();
            remap.push(*seen.entry((column, controls)).or_insert_with(|| {
                keep.push(c);
                new
            }));
        }
        for row in &mut compact {
            *row = keep.iter().map(|&c| row[c]).collect();
        }
        if let Some(m) = &mut cascade {
            for w in [&mut m.cue, &mut m.header] {
                w.writes = keep.iter().map(|&c| w.writes[c]).collect();
                for r in &mut w.events {
                    *r = keep.iter().map(|&c| r[c]).collect();
                }
            }
        }
        Ok(Self {
            horizon,
            cascade,
            token_class: initial_classes.iter().map(|&c| remap[c]).collect(),
            mask: representatives.iter().map(|&s| mask[s]).collect(),
            next: compact,
            rescue_tokens: emitted
                .iter()
                .flatten()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            emitted: representatives.iter().map(|&s| emitted[s]).collect(),
            token_mask: tables
                .tok_constraint_bits
                .iter()
                .map(|bits| {
                    OUTPUT_BITS
                        .iter()
                        .enumerate()
                        .fold(0, |out, (i, bit)| out | (u8::from(bits & bit != 0) << i))
                })
                .collect(),
        })
    }
}

/// Two states that agree on every suffix still available at their shortest
/// occurrence can share a physical code. Always use the shallower state's
/// transitions so that substitution also preserves all longer eligible suffixes.
fn minimize_with_horizon(
    next: &[Vec<usize>],
    mask: &[u8],
    emitted: &[Option<u32>],
    depths: &[usize],
    horizon: usize,
) -> (Vec<usize>, Vec<usize>) {
    let states = next.len();
    let outputs = mask
        .iter()
        .copied()
        .zip(emitted.iter().copied())
        .collect::<Vec<_>>();
    let mut ids = BTreeMap::new();
    let mut levels = vec![outputs
        .iter()
        .map(|k| {
            let id = ids.len();
            *ids.entry(k).or_insert(id)
        })
        .collect::<Vec<_>>()];
    while levels.len() <= horizon {
        let last = levels.last().expect("output partition");
        let mut keys = BTreeMap::new();
        let refined = (0..states)
            .map(|i| {
                let k = (
                    outputs[i],
                    next[i].iter().map(|&d| last[d]).collect::<Vec<_>>(),
                );
                let id = keys.len();
                *keys.entry(k).or_insert(id)
            })
            .collect::<Vec<_>>();
        if refined == *last {
            break;
        }
        levels.push(refined);
    }
    let mut indices = vec![BTreeMap::new(); levels.len()];
    let mut partition = Vec::with_capacity(states);
    let mut reps = Vec::new();
    for (i, &d) in depths.iter().enumerate() {
        let k = (horizon - d).min(levels.len() - 1);
        let key = levels[k][i];
        if let Some(&id) = indices[k].get(&key) {
            partition.push(id);
        } else {
            let id = reps.len();
            reps.push(i);
            partition.push(id);
            for (level, index) in levels.iter().zip(&mut indices) {
                index.entry(level[i]).or_insert(id);
            }
        }
    }
    (partition, reps)
}
