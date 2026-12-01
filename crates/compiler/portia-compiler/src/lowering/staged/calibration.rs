//! Measured per-leaf readouts used in the fit. These are fixed between replay arms.
use crate::error::V2CompilerError;
use crate::ir::{regalloc::RegisterAllocationPlan, CaptureStageSpec, Organ};
use crate::lowering::CaptureRegistry;
use crate::solvers::mlp::margin::MarginAssistCapture;
use portia_core::LayerIndex;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Default, PartialEq, Serialize)]
pub(super) struct Calibration {
    pub rows: BTreeMap<String, Vec<f64>>,
    pub margins: BTreeMap<usize, serde_json::Value>,
}

const MARGIN_PORTS: [&str; 3] = [
    "native_margin_readout",
    "unit_bias_readout",
    "commitment_readout",
];

fn invalid(msg: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(msg.into())
}

fn direction(organ: &Organ) -> Option<&[f64]> {
    match organ {
        Organ::ResidualRotation { target_dir, .. } | Organ::MarginAssist { target_dir, .. } => {
            Some(target_dir)
        }
        Organ::DampHeadwind {
            wrong_minus_right, ..
        } => Some(wrong_minus_right),
        _ => None,
    }
}

impl Calibration {
    pub fn read(
        stage: &CaptureStageSpec,
        alloc: &RegisterAllocationPlan,
        registry: &CaptureRegistry,
    ) -> Result<Self, V2CompilerError> {
        let mut result = Self::default();
        for &id in &stage.receiver_groups {
            let group = &alloc.coalesced_groups[id];
            let layer = LayerIndex::new(group.host_mlp_layer);
            for &i in &group.member_wire_indices {
                let w = &alloc.allocated_wires[i];
                if let Some(declared) = direction(w.wire.organ()) {
                    let width = registry
                        .resolve(group.trigger, layer)?
                        .on_cursor_pre_mlp
                        .hidden_dim();
                    let axis = registry.target_direction(&w.label, layer, declared, width)?;
                    if declared.is_empty() {
                        result.rows.insert(format!("target.{i}"), axis.to_vec());
                    }
                }
                if let Organ::MarginAssist { .. } = w.wire.organ() {
                    let capture = registry
                        .margin_assists
                        .get(&(group.trigger, layer))
                        .ok_or_else(|| invalid("missing stage margin and commitment readouts"))?;
                    let mut meta =
                        serde_json::to_value(capture).map_err(|e| invalid(e.to_string()))?;
                    let fields = meta
                        .as_object_mut()
                        .ok_or_else(|| invalid("invalid margin calibration"))?;
                    for (port, row) in MARGIN_PORTS.iter().zip([
                        &capture.native_margin_readout,
                        &capture.unit_bias_readout,
                        &capture.commitment_readout,
                    ]) {
                        fields.remove(*port);
                        result
                            .rows
                            .insert(format!("margin.{i}.{port}"), row.clone());
                    }
                    result.margins.insert(i, meta);
                }
            }
        }
        Ok(result)
    }

    pub fn restore(
        stage: &CaptureStageSpec,
        alloc: &RegisterAllocationPlan,
        registry: &mut CaptureRegistry,
        mut rows: BTreeMap<String, Vec<Vec<f64>>>,
        mut margins: BTreeMap<usize, serde_json::Value>,
    ) -> Result<(), V2CompilerError> {
        let mut row = |name: String| {
            let v = rows
                .remove(&name)
                .ok_or_else(|| invalid(format!("missing physical calibration row {name}")))?;
            let [v]: [Vec<f64>; 1] = v
                .try_into()
                .map_err(|_| invalid("expected one physical readout row"))?;
            Ok::<_, V2CompilerError>(v)
        };
        for &id in &stage.receiver_groups {
            let group = &alloc.coalesced_groups[id];
            let layer = LayerIndex::new(group.host_mlp_layer);
            for &i in &group.member_wire_indices {
                let w = &alloc.allocated_wires[i];
                if direction(w.wire.organ()).is_some_and(<[f64]>::is_empty) {
                    registry.bind_target_direction(&w.label, layer, row(format!("target.{i}"))?)?;
                }
                if let Organ::MarginAssist { .. } = w.wire.organ() {
                    let mut meta = margins
                        .remove(&i)
                        .ok_or_else(|| invalid("missing native margin calibration"))?;
                    let fields = meta
                        .as_object_mut()
                        .ok_or_else(|| invalid("invalid margin calibration"))?;
                    for port in MARGIN_PORTS {
                        let data = serde_json::to_value(row(format!("margin.{i}.{port}"))?)
                            .map_err(|e| invalid(e.to_string()))?;
                        if fields.insert(port.to_owned(), data).is_some() {
                            return Err(invalid("margin port specified twice"));
                        }
                    }
                    let capture: MarginAssistCapture =
                        serde_json::from_value(meta.clone()).map_err(|e| invalid(e.to_string()))?;
                    if serde_json::to_value(&capture).map_err(|e| invalid(e.to_string()))? != meta {
                        return Err(invalid("unknown margin calibration operand"));
                    }
                    registry
                        .margin_assists
                        .insert((group.trigger, layer), capture);
                }
            }
        }
        if !rows.is_empty() || !margins.is_empty() {
            return Err(invalid("undeclared stage calibration"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{regalloc::allocate_neural_registers, Locus};
    use crate::lowering::{RuleCaptureData, StageReplay};
    use crate::numerics::{sod::ChordalAngleRad, StateMatrix};
    #[test]
    fn replay_rejects_changed_commitment_even_when_cursor_tensors_are_unchanged() {
        let locus = Locus::new();
        let layer = LayerIndex::new(2);
        let circuit = locus
            .drives(Organ::MarginAssist {
                layer,
                angle: ChordalAngleRad::new(4.0f64.to_radians()),
                target_dir: vec![1., 0.],
            })
            .named("assist");
        let allocation = allocate_neural_registers(&circuit, 8).unwrap();
        let stage = circuit.capture_plan().unwrap().stages.remove(0);
        let mut registry = CaptureRegistry::new();
        let rows = StateMatrix::from_rows("fixture", &[vec![1., 2.]]).unwrap();
        registry.bind_locus_slice(
            locus,
            layer,
            RuleCaptureData::standard_positive(
                rows.clone(),
                rows.clone(),
                rows,
                Default::default(),
            ),
        );
        // Read the typed operator envelope so additional physical witness fields follow their serde defaults.
        let params:MarginAssistCapture=serde_json::from_value(serde_json::json!({"native_margin_readout":[1.,2.],"unit_bias_readout":[1.,0.],"commitment_readout":[0.,1.],"target_margin":1.,"saturation_deficit":2.})).unwrap();
        registry
            .margin_assists
            .insert((locus.into(), layer), params);
        let mut other = registry.clone();
        other
            .margin_assists
            .get_mut(&(locus.into(), layer))
            .unwrap()
            .commitment_readout[0] = 0.125;
        let replay = StageReplay {
            executable_sha256: None,
            histories: vec![],
        };
        let error = super::super::replay::compare(
            &stage,
            (&registry, &replay),
            (&other, &replay),
            0.,
            Default::default(),
            (&allocation, &"a".repeat(64)),
        )
        .unwrap_err();
        assert!(error.to_string().contains("readouts or rail changed"));
    }
}
