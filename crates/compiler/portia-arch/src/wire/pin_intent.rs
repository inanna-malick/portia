//! Token-bound lexical controls and late readout vectors for the Qwen3.5 obligation clipboard.

use crate::{
    error::V2CompilerError,
    ir_id::{ClipboardSlotId, LocusId},
};
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A lexical source is fixed by the effective tokenizer. A semantic source is
/// a circuit locus fitted on a matched observation pair.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PulseDriver {
    Layer0Lexical { tokens: BTreeMap<String, u32> },
    SemanticTwinDiode { locus: LocusId },
}

impl PulseDriver {
    pub fn token_rows(&self) -> Option<&BTreeMap<String, u32>> {
        match self {
            Self::Layer0Lexical { tokens } => Some(tokens),
            Self::SemanticTwinDiode { .. } => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PinReadout {
    CapturedLocus { locus: LocusId },
    PhysicalVector { direction: Vec<f32> },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RailInitPolicy {
    DirectNative,
    Token0SwiGlu,
    CapturedToken0SwiGlu(Box<super::RailConsumerWitness>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSlot {
    /// Semantic obligation identity, independent of its eventual head and address.
    pub id: ClipboardSlotId,
    pub latch: PulseDriver,
    pub discharge: PulseDriver,
    pub read: PulseDriver,
    pub readout: PinReadout,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSpec {
    pub layer: LayerIndex,
    pub rail_init: RailInitPolicy,
    pub span_close: PulseDriver,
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

    pub fn physical_width(&self) -> Option<usize> {
        self.slots.iter().find_map(|slot| match &slot.readout {
            PinReadout::PhysicalVector { direction } => Some(direction.len()),
            PinReadout::CapturedLocus { .. } => None,
        })
    }
    pub fn ports(&self) -> impl Iterator<Item = &PulseDriver> {
        std::iter::once(&self.span_close).chain(
            self.slots
                .iter()
                .flat_map(|s| [&s.latch, &s.discharge, &s.read]),
        )
    }

    pub fn map_driver_loci(&mut self, mut map: impl FnMut(LocusId) -> LocusId) {
        for driver in std::iter::once(&mut self.span_close).chain(
            self.slots
                .iter_mut()
                .flat_map(|s| [&mut s.latch, &mut s.discharge, &mut s.read]),
        ) {
            if let PulseDriver::SemanticTwinDiode { locus } = driver {
                *locus = map(*locus);
            }
        }
        for s in &mut self.slots {
            if let PinReadout::CapturedLocus { locus } = &mut s.readout {
                *locus = map(*locus);
            }
        }
    }
    pub fn validate(&self, hidden_size: usize) -> Result<(), V2CompilerError> {
        let invalid = |message: &str| {
            V2CompilerError::WireIntegrity(format!("PinIntent layer {}: {message}", self.layer))
        };
        if !(2..=4).contains(&self.slots.len()) {
            return Err(invalid("expected 2 to 4 obligation slots"));
        }
        Self::slots_by_id(std::slice::from_ref(self))?;
        for tokens in self.ports().filter_map(PulseDriver::token_rows) {
            if tokens.is_empty()
                || tokens.keys().any(String::is_empty)
                || tokens.values().collect::<BTreeSet<_>>().len() != tokens.len()
            {
                return Err(invalid(
                    "each lexical event requires distinct checkpoint rows and spellings",
                ));
            }
        }
        for s in &self.slots {
            let mut tokens = BTreeSet::new();
            let mut sensors = BTreeSet::new();
            for p in [&self.span_close, &s.latch, &s.discharge, &s.read] {
                let collision = match p {
                    PulseDriver::Layer0Lexical { tokens: rows } => {
                        rows.values().any(|id| !tokens.insert(id))
                    }
                    PulseDriver::SemanticTwinDiode { locus } => !sensors.insert(locus),
                };
                if collision {
                    return Err(invalid("competing clipboard commands on the same head"));
                }
            }
            if let PinReadout::PhysicalVector { direction } = &s.readout {
                if direction.len() != hidden_size
                    || direction.iter().any(|v| !v.is_finite())
                    || !direction.iter().any(|&v| v != 0.)
                {
                    return Err(invalid(
                        "readout must be a finite nonzero hidden-width vector",
                    ));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn port(wire: usize) -> PulseDriver {
        PulseDriver::Layer0Lexical {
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
                    readout: PinReadout::PhysicalVector {
                        direction: vec![0.1; 12],
                    },
                })
                .collect();
            let mut p = PinIntentSpec {
                layer: LayerIndex::new(0),
                rail_init: RailInitPolicy::DirectNative,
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
                        .map(|(_, s)| s.latch.clone())
                        .collect::<Vec<_>>(),
                    [port(0), port(2)]
                );
                // A repeated semantic ID on another layer is still a second definition.
                reordered.layer = LayerIndex::new(1);
                assert!(PinIntentSpec::slots_by_id(&[p.clone(), reordered]).is_err());
                let mut duplicate = p.clone();
                duplicate.slots[1].id = duplicate.slots[0].id;
                assert!(duplicate.validate(12).is_err());
                assert!(p.validate(11).is_err());
                p.slots[1].read = p.slots[1].discharge.clone();
                assert!(p.validate(12).is_err());
                p.slots[1].read = port(11);
                p.slots[1].latch = PulseDriver::Layer0Lexical {
                    tokens: BTreeMap::new(),
                };
                assert!(p.validate(12).is_err());
                p.slots[1].latch = port(2);
                p.slots[1].latch = p.span_close.clone();
                assert!(p.validate(12).is_err());
                p.slots[1].latch = port(2);
                p.slots[1].readout = PinReadout::PhysicalVector {
                    direction: vec![f32::NAN; 12],
                };
                assert!(p.validate(12).is_err());
            }
        }
    }
}
