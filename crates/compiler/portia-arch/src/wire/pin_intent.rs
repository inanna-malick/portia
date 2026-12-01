//! Token-bound lexical controls and late readout vectors for the Qwen3.5 obligation clipboard.

use crate::error::V2CompilerError;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Effective checkpoint spellings for one logical clipboard event. The exporter
/// derives and verifies the physical control direction from its consumer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentPort {
    pub tokens: BTreeMap<String, u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSlot {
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
        for port in self.ports() {
            if port.tokens.is_empty()
                || port.tokens.keys().any(String::is_empty)
                || port.tokens.values().collect::<BTreeSet<_>>().len() != port.tokens.len()
            {
                return Err(invalid(
                    "each event requires distinct checkpoint rows and spellings",
                ));
            }
        }
        for s in &self.slots {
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn port(wire: usize) -> PinIntentPort {
        PinIntentPort {
            tokens: BTreeMap::from([(format!("token_{wire}"), wire as u32)]),
        }
    }

    #[test]
    fn clipboards_bind_two_to_four_independent_controls_and_finite_readouts() {
        for count in 0..=5 {
            let slots = (0..count)
                .map(|i| PinIntentSlot {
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
                assert!(p.validate(11).is_err());
                p.slots[1].read = p.slots[1].discharge.clone();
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
