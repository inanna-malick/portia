//! Token-bound residual controls and late readout vectors for the Qwen3.5 obligation clipboard.

use crate::error::V2CompilerError;
use crate::ir_id::ClipboardSlotId;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The checkpoint must supply a unit pulse at this residual coordinate on each named
/// effective tokenizer row and a literal zero on every other row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentPort {
    pub wire: usize,
    pub tokens: BTreeMap<String, u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSlot {
    /// Semantic obligation identity, independent of its eventual head and address.
    pub id: ClipboardSlotId,
    pub latch: PinIntentPort,
    pub discharge: PinIntentPort,
    pub read: PinIntentPort,
    pub readout: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSpec {
    pub layer: LayerIndex,
    pub span_close: PinIntentPort,
    pub slots: Vec<PinIntentSlot>,
}

impl PinIntentSpec {
    /// Collect all slot definitions from a composed program in semantic ID order.
    /// A shared ID denotes one obligation and may have only one definition.
    pub fn slots_by_id(
        specs: &[Self],
    ) -> Result<BTreeMap<ClipboardSlotId, (&Self, &PinIntentSlot)>, V2CompilerError> {
        let mut by_id = BTreeMap::new();
        for spec in specs {
            for slot in &spec.slots {
                if by_id.insert(slot.id, (spec, slot)).is_some() {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "duplicate PinIntent clipboard slot {:?}",
                        slot.id
                    )));
                }
            }
        }
        Ok(by_id)
    }

    pub fn ports(&self) -> impl Iterator<Item = &PinIntentPort> {
        std::iter::once(&self.span_close).chain(
            self.slots
                .iter()
                .flat_map(|s| [&s.latch, &s.discharge, &s.read]),
        )
    }

    pub fn validate(&self, hidden_size: usize) -> Result<(), V2CompilerError> {
        let invalid = |message: &str| {
            V2CompilerError::WireIntegrity(format!("PinIntent layer {}: {message}", self.layer))
        };
        if !(2..=4).contains(&self.slots.len()) {
            return Err(invalid("expected 2 to 4 obligation slots"));
        }
        Self::slots_by_id(std::slice::from_ref(self))?;
        let mut writes = BTreeSet::from([self.span_close.wire]);
        let mut reads = BTreeMap::new();
        for p in self.ports() {
            if p.wire >= hidden_size
                || p.tokens.is_empty()
                || p.tokens.keys().any(String::is_empty)
                || p.tokens.values().collect::<BTreeSet<_>>().len() != p.tokens.len()
            {
                return Err(invalid(
                    "each residual port needs distinct checkpoint token rows and spellings",
                ));
            }
        }
        for s in &self.slots {
            if !writes.insert(s.latch.wire) || !writes.insert(s.discharge.wire) {
                return Err(invalid(
                    "latch, discharge and span-close channels must be distinct",
                ));
            }
            if reads
                .insert(s.read.wire, &s.read.tokens)
                .is_some_and(|old| old != &s.read.tokens)
            {
                return Err(invalid(
                    "shared read channels must declare the same checkpoint token rows",
                ));
            }
            let mut events = BTreeSet::new();
            if [&self.span_close, &s.latch, &s.discharge, &s.read]
                .into_iter()
                .flat_map(|p| p.tokens.values())
                .any(|id| !events.insert(id))
            {
                return Err(invalid(
                    "a token cannot assert competing clipboard commands on the same head",
                ));
            }
            if s.readout.len() != hidden_size
                || !s.readout.iter().all(|x| x.is_finite())
                || !s.readout.iter().any(|&x| x != 0.0)
            {
                return Err(invalid(
                    "readout must be a finite nonzero hidden-width vector",
                ));
            }
        }
        if reads.keys().any(|w| writes.contains(w)) {
            return Err(invalid("read and write channels must be disjoint"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn port(wire: usize) -> PinIntentPort {
        PinIntentPort {
            wire,
            tokens: BTreeMap::from([(format!("token_{wire}"), wire as u32)]),
        }
    }

    #[test]
    fn clipboards_bind_two_to_four_independent_controls_and_finite_readouts() {
        for count in 0..=5 {
            let slots = (0..count)
                .map(|i| PinIntentSlot {
                    id: ClipboardSlotId::recipe(
                        crate::ir_id::IrScope::recipe("portia.test.clipboard"),
                        std::num::NonZeroU64::new(i as u64 + 1).unwrap(),
                    ),
                    latch: port(i * 2),
                    discharge: port(i * 2 + 1),
                    read: port(11),
                    readout: vec![0.1; 12],
                })
                .collect();
            let mut p = PinIntentSpec {
                layer: LayerIndex::new(0),
                span_close: port(10),
                slots,
            };
            assert_eq!(p.validate(12).is_ok(), (2..=4).contains(&count));
            if count == 2 {
                let mut reordered = p.clone();
                reordered.slots.reverse();
                let slots = PinIntentSpec::slots_by_id(std::slice::from_ref(&reordered)).unwrap();
                assert_eq!(
                    slots
                        .values()
                        .map(|(_, s)| s.latch.wire)
                        .collect::<Vec<_>>(),
                    [0, 2]
                );
                // A repeated semantic ID on another layer is still a second definition.
                reordered.layer = LayerIndex::new(1);
                assert!(PinIntentSpec::slots_by_id(&[p.clone(), reordered]).is_err());
                let mut duplicate = p.clone();
                duplicate.slots[1].id = duplicate.slots[0].id;
                assert!(duplicate.validate(12).is_err());
                assert!(p.validate(11).is_err());
                p.slots[1].read = p.slots[0].discharge.clone();
                assert!(p.validate(12).is_err());
                p.slots[1].read = port(11);
                p.slots[1].latch.tokens.clear();
                assert!(p.validate(12).is_err());
                p.slots[1].latch = port(2);
                p.slots[1].latch.tokens = p.span_close.tokens.clone();
                assert!(p.validate(12).is_err());
                p.slots[1].latch = port(2);
                p.slots[1].readout[0] = f32::NAN;
                assert!(p.validate(12).is_err());
            }
        }
    }
}
