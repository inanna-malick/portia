//! Residual ports and late readout vectors for the Qwen3.5 obligation clipboard.

use crate::error::V2CompilerError;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The input channels carry unit pulses. A read lights the measured residual vector only
/// while latched. A discharge or statement close overwrites the register with its silent code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSlot {
    pub latch_wire: usize,
    pub discharge_wire: usize,
    pub read_wire: usize,
    pub readout: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSpec {
    pub layer: LayerIndex,
    pub span_close_wire: usize,
    pub slots: Vec<PinIntentSlot>,
}

impl PinIntentSpec {
    pub fn validate(&self, hidden_size: usize) -> Result<(), V2CompilerError> {
        let invalid = |message: &str| {
            V2CompilerError::WireIntegrity(format!("PinIntent layer {}: {message}", self.layer))
        };
        if !(2..=4).contains(&self.slots.len()) {
            return Err(invalid("expected 2 to 4 obligation slots"));
        }
        let mut writes = BTreeSet::from([self.span_close_wire]);
        for slot in &self.slots {
            if !writes.insert(slot.latch_wire) || !writes.insert(slot.discharge_wire) {
                return Err(invalid(
                    "latch, discharge and span-close channels must be distinct",
                ));
            }
            if slot.readout.len() != hidden_size
                || !slot.readout.iter().all(|x| x.is_finite())
                || !slot.readout.iter().any(|&x| x != 0.0)
            {
                return Err(invalid(
                    "readout must be a finite nonzero hidden-width vector",
                ));
            }
        }
        if writes.iter().any(|&wire| wire >= hidden_size)
            || self
                .slots
                .iter()
                .any(|s| s.read_wire >= hidden_size || writes.contains(&s.read_wire))
        {
            return Err(invalid(
                "read and write channels must be disjoint and inside the residual width",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipboards_bind_two_to_four_independent_controls_and_finite_readouts() {
        for count in 0..=5 {
            let slots = (0..count)
                .map(|i| PinIntentSlot {
                    latch_wire: i * 2,
                    discharge_wire: i * 2 + 1,
                    read_wire: 11,
                    readout: vec![0.1; 12],
                })
                .collect();
            let mut p = PinIntentSpec {
                layer: LayerIndex::new(0),
                span_close_wire: 10,
                slots,
            };
            assert_eq!(p.validate(12).is_ok(), (2..=4).contains(&count));
            if count == 2 {
                assert!(p.validate(11).is_err());
                p.slots[1].read_wire = p.slots[0].discharge_wire;
                assert!(p.validate(12).is_err());
                p.slots[1].read_wire = 11;
                p.slots[1].readout[0] = f32::NAN;
                assert!(p.validate(12).is_err());
            }
        }
    }
}
