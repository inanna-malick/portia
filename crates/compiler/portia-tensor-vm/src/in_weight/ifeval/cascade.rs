//! Factor a cue matcher and a turn-boundary matcher into independently
//! overwritable registers. Verify the factorization against every reachable
//! product transition before using it for history beyond the layer count.
use crate::automaton::{CompiledMealyTables, TURN_FLAG_IN_ASSISTANT};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Debug)]
pub(super) struct Watcher {
    /// A token overwrites the register with a state, or leaves its key inactive.
    pub writes: Vec<Option<usize>>,
    /// Output bits selected by (prior state, current token class).
    pub events: Vec<Vec<u8>>,
}

impl Watcher {
    fn minimize(classes: usize, step: impl Fn(usize, usize) -> (usize, u8)) -> Option<Self> {
        let mut raw = vec![0];
        let mut ids = BTreeMap::from([(0, 0)]);
        let mut next = Vec::new();
        let mut output = Vec::new();
        while next.len() < raw.len() {
            let s = raw[next.len()];
            let mut row = Vec::new();
            let mut bits = Vec::new();
            for c in 0..classes {
                let (d, ev) = step(s, c);
                row.push(*ids.entry(d).or_insert_with(|| {
                    raw.push(d);
                    raw.len() - 1
                }));
                bits.push(ev);
            }
            next.push(row);
            output.push(bits);
        }
        let mut partition = vec![0; raw.len()];
        loop {
            let mut table = BTreeMap::new();
            let refined = (0..raw.len())
                .map(|s| {
                    let sig = (
                        &output[s],
                        next[s].iter().map(|&d| partition[d]).collect::<Vec<_>>(),
                    );
                    let id = table.len();
                    *table.entry(sig).or_insert(id)
                })
                .collect::<Vec<_>>();
            if refined == partition {
                break;
            }
            partition = refined;
        }
        let n = 1 + partition.iter().copied().max()?;
        let mut reps = vec![0; n];
        for (s, &p) in partition.iter().enumerate() {
            reps[p] = s;
        }
        let writes = (0..classes)
            .map(|c| {
                let reset = partition[next[reps[0]][c]];
                if reps.iter().all(|&s| partition[next[s][c]] == reset) {
                    Some(Some(reset))
                } else if reps
                    .iter()
                    .enumerate()
                    .all(|(p, &s)| partition[next[s][c]] == p)
                {
                    Some(None)
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            writes,
            events: reps.into_iter().map(|s| output[s].clone()).collect(),
        })
    }
}

#[derive(Debug)]
pub(super) struct Cascade {
    pub cue: Watcher,
    pub header: Watcher,
}

impl Cascade {
    pub fn prove(
        t: &CompiledMealyTables,
        raw_classes: &[(usize, usize)],
        candidate: &[Vec<usize>],
        mask: &[u8],
    ) -> Option<Self> {
        let c = raw_classes.len();
        let cue = Watcher::minimize(c, |s, i| {
            let p = s * t.num_prompt_latch_classes + raw_classes[i].1;
            let h = t.prompt_rule_hits_u64(p) as u8 & 7;
            (
                t.prompt_latch_next_state[p] as usize,
                if h & 4 != 0 { h & !2 } else { h },
            )
        })?;
        let header = Watcher::minimize(c, |s, i| {
            let p = s * t.num_turn_classes + raw_classes[i].0;
            let d = t.turn_next_state[p] as usize;
            if t.turn_state_flags[d] & TURN_FLAG_IN_ASSISTANT != 0 {
                (0, 1)
            } else {
                (d, 0)
            }
        })?;
        // This bisimulation also proves that disregarding headers or new lexical
        // cues during generation preserves the reference mask on every suffix.
        let mut queue = VecDeque::from([(0usize, 0usize, false, 0u8, 0usize)]);
        let mut seen = BTreeSet::new();
        while let Some(state) = queue.pop_front() {
            if !seen.insert(state) {
                continue;
            }
            let (q, h, active, flags, oracle) = state;
            if mask[oracle] != if active { flags } else { 0 } {
                return None;
            }
            for (i, &successor) in candidate[oracle].iter().enumerate() {
                let enter = header.events[h][i] != 0;
                let ev = cue.events[q][i];
                let mut f = flags;
                if !active && !enter {
                    f |= ev & 1;
                    if ev & 6 != 0 {
                        f = (f & 1) | (ev & 6);
                    }
                }
                queue.push_back((
                    cue.writes[i].unwrap_or(q),
                    header.writes[i].unwrap_or(h),
                    active || enter,
                    f,
                    successor,
                ));
            }
        }
        Some(Self { cue, header })
    }
}
