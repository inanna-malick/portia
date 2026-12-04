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

/// Quantized native halfspaces measured on one pair of fit/guard folds at
/// the actual post-input-RMSNorm receiver. Rows are write/latch/read/rail.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FittedPinSlot {
    /// Nonempty phase roles require separately switched physical upstream slots.
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub phase_roles:BTreeMap<portia_core::CartridgeBank,super::deployment::recurrent::ShutterRole>,
    pub stage_key: String,
    pub controls: [Vec<f32>; 4],
    pub control_sha256: String,
    pub frame_sha256: String,
    pub readout: Vec<f32>,
}

/// Captured physical rows are valid for one ordered upstream checkpoint.
/// The enclosing executable also binds every source locus and slot identity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FittedPinReceiver {
    pub installed_substrate_sha256: String,
    pub plan_sha256: String,
    pub capture_sha256: String,
    pub request_sha256: String,
    pub response_sha256: String,
    pub coefficients_sha256: String,
    pub rail: Option<super::RailConsumerWitness>,
    pub slots: BTreeMap<ClipboardSlotId, FittedPinSlot>,
}

impl FittedPinReceiver {
    pub fn validate_receipt(
        &self,
        receipt: &super::fitting::CompilationReceipt,
    ) -> Result<(), V2CompilerError> {
        use super::fitting::FitDisposition;
        let transaction=receipt.numerical.as_ref().ok_or_else(||V2CompilerError::WireIntegrity("semantic PinIntent requires a numerical fit transaction".into()))?;
        if self.plan_sha256 != receipt.plan_sha256
            || self.capture_sha256 != receipt.capture_sha256
            || self.request_sha256 != transaction.request_sha256
            || self.response_sha256 != transaction.response_sha256
            || self.coefficients_sha256 != transaction.coefficients_sha256
            || self.slots.values().any(|s| {
                !matches!(
                    receipt.stages.get(&s.stage_key),
                    Some(FitDisposition::Fitted { .. })
                )
            })
        {
            return Err(V2CompilerError::WireIntegrity(
                "PinIntent measured rows do not belong to a fitted stage of this transaction"
                    .into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RailInitPolicy {
    DirectNative,
    Token0SwiGlu,
    CapturedToken0SwiGlu(Box<super::RailConsumerWitness>),
    FittedSemantic(Box<FittedPinReceiver>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinIntentSlot {
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub phase_roles:BTreeMap<portia_core::CartridgeBank,super::deployment::recurrent::ShutterRole>,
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

#[derive(Serialize)]
pub(crate) struct PinWeights<'a> {
    phase_roles:&'a BTreeMap<portia_core::CartridgeBank,super::deployment::recurrent::ShutterRole>,
    controls: &'a [Vec<f32>; 4],
    readout: &'a [f32],
}

/// The installed register consumes only these physical coefficients. Fit archive
/// and transaction digests arrive after the downstream stage has been observed.
#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum PinExecutable<'a> {
    Physical {
        layer: LayerIndex,
        installed_substrate_sha256: &'a str,
        slots: BTreeMap<ClipboardSlotId, PinWeights<'a>>,
    },
    Declaration(&'a PinIntentSpec),
}

impl PinIntentSpec {
    pub(crate) fn executable(&self) -> PinExecutable<'_> {
        match &self.rail_init {
            RailInitPolicy::FittedSemantic(fit) => PinExecutable::Physical {
                layer: self.layer,
                installed_substrate_sha256: &fit.installed_substrate_sha256,
                slots: fit
                    .slots
                    .iter()
                    .map(|(&id, v)| {
                        (
                            id,
                            PinWeights {
                                phase_roles:&v.phase_roles,
                                controls: &v.controls,
                                readout: &v.readout,
                            },
                        )
                    })
                    .collect(),
            },
            _ => PinExecutable::Declaration(self),
        }
    }

    /// Collect all slot definitions from a composed program in semantic ID order.
    /// A shared ID denotes one obligation and may have only one definition.
    pub fn slots_by_id(
        specs: &[Self],
    ) -> Result<BTreeMap<ClipboardSlotId, (&Self, &PinIntentSlot)>, V2CompilerError> {
        let mut by_id = BTreeMap::new();
        let mut stages = BTreeSet::new();
        for spec in specs {
            if let RailInitPolicy::FittedSemantic(fit) = &spec.rail_init {
                if fit.slots.values().any(|s| !stages.insert(&s.stage_key)) {
                    return Err(V2CompilerError::WireIntegrity(
                        "two independent clipboard slots claim the same fitted stage".into(),
                    ));
                }
            }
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
        if let RailInitPolicy::FittedSemantic(fit) = &self.rail_init {
            return fit.slots.values().next().map(|s| s.readout.len());
        }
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
        if !(1..=4).contains(&self.slots.len()) {
            return Err(invalid("expected 1 to 4 obligation slots"));
        }
        Self::slots_by_id(std::slice::from_ref(self))?;
        if let RailInitPolicy::FittedSemantic(f) = &self.rail_init {
            use half::bf16;
            use portia_core::provenance::is_valid_sha256_hex;
            use sha2::{Digest, Sha256};
            let ids = self.slots.iter().map(|s| s.id).collect::<BTreeSet<_>>();
            if !is_valid_sha256_hex(&f.installed_substrate_sha256)
                || ids != f.slots.keys().copied().collect()
                || (self.layer.get() > 0) != f.rail.is_some()
                || !self
                    .ports()
                    .all(|p| matches!(p, PulseDriver::SemanticTwinDiode { .. }))
                || self
                    .slots
                    .iter()
                    .any(|s| !matches!(s.readout, PinReadout::CapturedLocus { .. }))
            {
                return Err(invalid(
                    "fitted native slot source, destination or producer custody is incomplete",
                ));
            }
            if self.slots.iter().any(|s|f.slots[&s.id].phase_roles!=s.phase_roles) {
                return Err(invalid("fitted PIN phases differ from authored physical slot scope"));
            }
            for s in f.slots.values() {
                if hidden_size == 0
                    || s.stage_key.is_empty()
                    || !is_valid_sha256_hex(&s.frame_sha256)
                    || std::iter::once(&s.readout).chain(&s.controls).any(|v| {
                        v.len() != hidden_size
                            || !v.iter().any(|x| *x != 0.)
                            || v.iter()
                                .any(|x| !x.is_finite() || !bf16::from_f32(*x).is_finite())
                    })
                {
                    return Err(invalid(
                        "invalid fitted physical controls, captured readout or frame binding",
                    ));
                }
                let mut digest = Sha256::new();
                for &v in s.controls.iter().flatten() {
                    let q = bf16::from_f32(v);
                    if q.to_f32() != v {
                        return Err(invalid(
                            "fitted register coefficient must equal its signed BF16 representation",
                        ));
                    }
                    digest.update(q.to_le_bytes());
                }
                if s.control_sha256 != format!("{:x}", digest.finalize()) {
                    return Err(invalid("physical register control digest mismatch"));
                }
            }
        }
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
    fn clipboards_bind_one_to_four_independent_controls_and_finite_readouts() {
        for count in 0..=5 {
            let slots = (0..count)
                .map(|i| PinIntentSlot {
                    phase_roles:Default::default(),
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
            assert_eq!(p.validate(12).is_ok(), (1..=4).contains(&count));
            if count == 1 {
                let mut collision = p.clone();
                collision.slots[0].read = collision.span_close.clone();
                assert!(collision.validate(12).is_err());
                assert!(p.validate(11).is_err());
            }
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
