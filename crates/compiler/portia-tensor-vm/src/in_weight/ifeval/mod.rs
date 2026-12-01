//! Native lowering for the punctuation and capitalization fragment of IFEval.
//! The physical token stream drives both turn recognition and the compiled
//! rule latch. No request-specific rule or target is supplied at inference.
use crate::automaton::{
    CompiledMealyTables, PromptRuleId, NUM_IFEVAL_TOK_COLS, TOK_BIT_HAS_ASCII_LOWER,
    TOK_BIT_HAS_ASCII_UPPER, TOK_BIT_HAS_COMMA, TURN_EVT_NONE, TURN_FLAG_IN_ASSISTANT,
    TURN_FLAG_IN_PROMPT,
};
use crate::{TensorVmBundle, TensorVmError};
use std::collections::BTreeMap;

mod cascade;
mod physical;
mod registers;
pub use physical::{IfevalPorts, NativeIfevalLayout};

const OUTPUT_BITS: [i32; 3] = [
    TOK_BIT_HAS_COMMA,
    TOK_BIT_HAS_ASCII_UPPER,
    TOK_BIT_HAS_ASCII_LOWER,
];

/// Deterministic Moore machine projected from the checkpoint's two Mealy tables.
/// `next[state][class]` consumes one BPE token. Each state's three output bits
/// inhibit the comma, uppercase and lowercase vocabulary rows, respectively.
#[derive(Debug)]
pub struct IFEvalLexicalMachine {
    cascade: Option<cascade::Cascade>,
    token_class: Vec<usize>,
    next: Vec<Vec<usize>>,
    mask: Vec<u8>,
    token_mask: Vec<u8>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    turn: usize,
    latch: usize,
    flags: u8,
}

fn invalid(reason: impl Into<String>) -> TensorVmError {
    TensorVmError::InvalidConfig(reason.into())
}

impl State {
    fn advance(
        self,
        tables: &CompiledMealyTables,
        (turn_class, latch_class): (usize, usize),
    ) -> Result<Self, TensorVmError> {
        let turn_idx = self.turn * tables.num_turn_classes + turn_class;
        let turn = tables.turn_next_state[turn_idx] as usize;
        let prompt = |s| tables.turn_state_flags[s] & TURN_FLAG_IN_PROMPT != 0;
        if !prompt(self.turn) || !prompt(turn) || tables.turn_events[turn_idx] != TURN_EVT_NONE {
            // Once assistant generation starts the prompt rule machine is disarmed.
            return Ok(Self {
                turn,
                latch: 0,
                flags: self.flags,
            });
        }
        let cell = self.latch * tables.num_prompt_latch_classes + latch_class;
        let hits = tables.prompt_rule_hits_u64(cell);
        let supported = PromptRuleId::NoComma.bit()
            | PromptRuleId::LowercaseEnglish.bit()
            | PromptRuleId::UppercaseEnglish.bit();
        if hits & !supported != 0 {
            return Err(invalid(format!(
                "lexical IFEval lowering cannot realize reachable prompt rule bits {:#x}",
                hits & !supported
            )));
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
        Ok(Self {
            turn,
            latch: tables.prompt_latch_next_state[cell] as usize,
            flags,
        })
    }
}

impl IFEvalLexicalMachine {
    pub fn token_classes(&self) -> &[usize] {
        &self.token_class
    }
    pub fn state_masks(&self) -> &[u8] {
        &self.mask
    }
    pub fn token_masks(&self) -> &[u8] {
        &self.token_mask
    }
    pub fn transitions(&self) -> &[Vec<usize>] {
        &self.next
    }

    pub fn compile(bundle: &TensorVmBundle) -> Result<Self, TensorVmError> {
        let cfg = &bundle.manifest.config;
        if !cfg.step_prompt_tokens
            || !cfg.enable_ifeval_prompt_latches
            || cfg.constraints != Default::default()
        {
            return Err(invalid(
                "native lexical IFEval requires prompt latches and default static constraints",
            ));
        }
        let tables = &bundle.mealy;
        let mut class_ids = BTreeMap::new();
        let mut classes = Vec::new();
        let initial_classes = tables
            .tok_ifeval_cls
            .chunks_exact(NUM_IFEVAL_TOK_COLS)
            .map(|row| {
                let class = (row[2] as usize, ((row[3] >> 15) & 0x7fff) as usize);
                *class_ids.entry(class).or_insert_with(|| {
                    classes.push(class);
                    classes.len() - 1
                })
            })
            .collect::<Vec<_>>();
        let mut states = vec![State::default()];
        let mut ids = BTreeMap::from([(State::default(), 0)]);
        let mut mask = Vec::new();
        let mut next = Vec::new();
        while next.len() < states.len() {
            if states.len().saturating_mul(classes.len()) > 2_000_000 {
                return Err(invalid(
                    "reachable lexical IFEval transition table exceeds the native compiler limit",
                ));
            }
            let s = states[next.len()];
            mask.push(
                if tables.turn_state_flags[s.turn] & TURN_FLAG_IN_ASSISTANT != 0 {
                    s.flags
                } else {
                    0
                },
            );
            let mut row = Vec::with_capacity(classes.len());
            for &c in &classes {
                let dst = s.advance(tables, c)?;
                row.push(*ids.entry(dst).or_insert_with(|| {
                    states.push(dst);
                    states.len() - 1
                }));
            }
            next.push(row);
        }
        // Partition refinement on emitted mask and all physical token transitions.
        // State zero is always in partition zero, including after minimization.
        let mut partition = vec![0; states.len()];
        loop {
            let mut by_signature = BTreeMap::new();
            let refined = (0..states.len())
                .map(|i| {
                    let key = (
                        mask[i],
                        next[i].iter().map(|&d| partition[d]).collect::<Vec<_>>(),
                    );
                    let id = by_signature.len();
                    *by_signature.entry(key).or_insert(id)
                })
                .collect::<Vec<_>>();
            if refined == partition {
                break;
            }
            partition = refined;
        }
        let count = partition.iter().max().copied().unwrap_or(0) + 1;
        let mut representatives = vec![0; count];
        for (i, &p) in partition.iter().enumerate() {
            representatives[p] = i;
        }
        let mut compact = representatives
            .iter()
            .map(|&s| next[s].iter().map(|&t| partition[t]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let masks = representatives.iter().map(|&s| mask[s]).collect::<Vec<_>>();
        let mut cascade = cascade::Cascade::prove(tables, &classes, &compact, &masks);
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
            cascade,
            token_class: initial_classes.iter().map(|&c| remap[c]).collect(),
            mask: representatives.iter().map(|&s| mask[s]).collect(),
            next: compact,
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
