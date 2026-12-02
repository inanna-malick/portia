//! An installed receiver's local rows and its final output margins must refer
//! to the same pivot histories, checkpoint and mounted precursor.
use super::{bad, ForwardOperand};
use crate::cartridge_compile::gpu_fit::FitEvidence;
use crate::ir::{
    regalloc::{AllocatedWireLeaf, RegisterAllocationPlan},
    CaptureStageSpec, Organ,
};
use crate::lowering::{CaptureHistory, CaptureRegistry, InputHistories, ReceiverInput};
use crate::solvers::mlp::margin::observed::MarginRows;
use crate::V2CompilerError;
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64")]
struct MarginFloor(f64);

// No constructor or deserialization path admits NaN.
impl Eq for MarginFloor {}
impl TryFrom<f64> for MarginFloor {
    type Error = &'static str;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if value.is_finite() && value >= 0. {
            Ok(Self(value))
        } else {
            Err("registered native margin floor must be finite and nonnegative")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeContrast {
    pub promote: Vec<u32>,
    pub suppress: Vec<u32>,
    #[serde(default, skip_serializing_if = "zero_floor")]
    target_margin: MarginFloor,
}
fn zero_floor(value: &MarginFloor) -> bool {
    value.0 == 0.
}
impl NativeContrast {
    /// A deficient physical cursor must not regress. A previously sufficient
    /// cursor must still reach the registered floor after the intervention.
    pub(crate) fn preserves_margin(&self, native: f64, treated: f64) -> bool {
        native.is_finite() && treated.is_finite() && treated >= native.min(self.target_margin.0)
    }

    /// Decision competition is on the physical logits. Motor scaling in the
    /// fitted steering direction does not rescale one side of this measurement.
    pub(crate) fn registered(
        evidence: &FitEvidence,
        wire: &AllocatedWireLeaf,
    ) -> Result<Self, V2CompilerError> {
        let spec = evidence
            .measured_sql_readout(wire)
            .map_err(|e| bad(e.to_string()))?
            .and_then(|r| r.contrast.as_ref())
            .ok_or_else(|| bad(format!("{}: missing installed token contrast", wire.label)))?;
        let target_margin = MarginFloor::try_from(
            evidence
                .margin_floors
                .get(&wire.label)
                .copied()
                .unwrap_or(0.),
        )
        .map_err(bad)?;
        let c = Self {
            target_margin,
            promote: spec.promote_token_ids.iter().map(|t| t.0).collect(),
            suppress: spec.suppress_token_ids.iter().map(|t| t.0).collect(),
        };
        let all = c.promote.iter().chain(&c.suppress).collect::<BTreeSet<_>>();
        if all.len() != c.promote.len() + c.suppress.len()
            || c.promote.is_empty()
            || c.suppress.is_empty()
        {
            return Err(bad(
                "signed margin requires distinct, nonempty, disjoint physical token alternatives",
            ));
        }
        Ok(c)
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct LogitContrast {
    pub tensor: String,
    #[serde(flatten)]
    pub contrast: NativeContrast,
    pub history_indices: Vec<usize>,
    #[serde(skip)]
    pub(crate) leaf: usize,
}

pub(in crate::lowering::staged) fn pivot_receiver(
    keys: &[ReceiverInput],
    allocation: &RegisterAllocationPlan,
    leaf: usize,
) -> Result<usize, V2CompilerError> {
    let wire = allocation.allocated_wires.get(leaf).ok_or_else(|| bad("unallocated margin readout"))?;
    let key = ReceiverInput::On(wire.wire.trigger(), LayerIndex::new(wire.host_mlp_layer));
    keys.iter().position(|&candidate| candidate == key).ok_or_else(|| bad("margin lacks registered pivot"))
}

pub(super) fn requests(
    stage: &CaptureStageSpec,
    allocation: &RegisterAllocationPlan,
    inputs: &[ForwardOperand],
    evidence: &FitEvidence,
) -> Result<Vec<LogitContrast>, V2CompilerError> {
    let keys = stage.receiver_inputs(allocation);
    let mut result = Vec::new();
    for id in &stage.receiver_groups {
        for &leaf in &allocation.coalesced_groups[*id].member_wire_indices {
            let wire = &allocation.allocated_wires[leaf];
            if !matches!(wire.wire.organ(), Organ::MarginAssist { .. })
                || !evidence.receiver_rails.contains_key(&wire.label)
            {
                continue;
            }
            let i = pivot_receiver(&keys, allocation, leaf)?;
            result.push(LogitContrast {
                tensor: tensor_name(leaf),
                contrast: NativeContrast::registered(evidence, wire)?,
                history_indices: inputs[i].history_indices.clone(),
                leaf,
            });
        }
    }
    Ok(result)
}
fn tensor_name(leaf: usize) -> String {
    format!("observed_margin.{leaf}")
}

#[test]
fn counterfactual_preserves_registered_floor_on_both_classes() {
    let c: NativeContrast =
        serde_json::from_str(r#"{"promote":[1],"suppress":[2],"target_margin":1.0}"#).unwrap();
    assert!(!c.preserves_margin(0.5, 0.25));
    assert!(c.preserves_margin(0.5, 0.5));
    assert!(!c.preserves_margin(5., 0.75));
    assert!(c.preserves_margin(5., 1.));
}
#[derive(Debug, Clone)]
pub(crate) struct NativeMarginTrace {
    pub pass: crate::lowering::StagePass,
    pub contrast: NativeContrast,
    pub logits: Vec<f64>,
    pub pivot: Vec<CaptureHistory>,
    pub release: Vec<CaptureHistory>,
}
impl NativeMarginTrace {
    pub(crate) fn rows<'a>(
        &'a self,
        cap: &'a crate::lowering::RuleCaptureData,
    ) -> Result<MarginRows<'a>, V2CompilerError> {
        MarginRows::from_capture(
            self.pass,
            cap,
            &self.logits,
            &self.pivot,
            &self.release,
            self.contrast.target_margin.0,
        )
    }
    pub(crate) fn tensor_name(leaf: usize) -> String {
        tensor_name(leaf)
    }
}
pub(in crate::lowering::staged) fn restore(
    registry: &mut CaptureRegistry,
    stage: &CaptureStageSpec,
    allocation: &RegisterAllocationPlan,
    history: &[InputHistories],
    contrasts: &BTreeMap<usize, NativeContrast>,
    tensors: &mut BTreeMap<String, Vec<Vec<f64>>>,
    pass: crate::lowering::StagePass,
) -> Result<(), V2CompilerError> {
    for (&index, contrast) in contrasts {
        let w = allocation
            .allocated_wires
            .get(index)
            .ok_or_else(|| bad("unallocated margin readout"))?;
        if !matches!(w.wire.organ(), Organ::MarginAssist { .. })
            || !stage.receiver_groups.contains(&w.coalesce_group_id)
        {
            return Err(bad("unexpected native margin at this physical stage"));
        }
        let t = w.wire.trigger();
        let l = LayerIndex::new(w.host_mlp_layer);
        let rows = |key| {
            history
                .iter()
                .find(|h| h.input == key)
                .map(|h| h.rows.clone())
                .ok_or_else(|| bad("missing margin pivot or release origins"))
        };
        let pivot = rows(ReceiverInput::On(t, l))?;
        let release = rows(ReceiverInput::Off(t, l))?;
        let measured = tensors
            .remove(&tensor_name(index))
            .ok_or_else(|| bad("missing physical logit observations"))?;
        // Worker results use a column at the physical hook. The content-addressed
        // archive stores the same ordered scalars contiguously as one row.
        let column = measured.len() == pivot.len() && measured.iter().all(|row| row.len() == 1);
        let row = matches!(measured.as_slice(),[values] if values.len()==pivot.len());
        if !column && !row {
            return Err(bad("invalid native logit scalar tensor"));
        }
        let logits = measured.into_iter().flatten().collect();
        let trace = NativeMarginTrace {
            pass,
            contrast: contrast.clone(),
            logits,
            pivot,
            release,
        };
        trace.rows(registry.resolve(t, l)?)?;
        registry.observed_margins.insert(index, trace);
    }
    Ok(())
}
