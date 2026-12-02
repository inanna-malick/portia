//! Fit-time controls apply to a verified physical allocation. The original
//! circuit, capture and activation sidecars retain their published identities.
use super::super::{FitEvidence, FitKernel, FitProgram};
use crate::ir::{
    regalloc::{allocate_neural_registers, AllocatedWireLeaf, RegisterAllocationPlan},
    Circuit, Organ, ReceiverInputBound,
};
use crate::numerics::sod::ChordalAngleRad;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FitKnobs {
    pub leaves: BTreeMap<String, LeafKnobs>,
    pub operations: BTreeMap<String, OperationKnobs>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LeafKnobs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_margin: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interference_tolerance: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OperationKnobs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_margin: Option<f64>,
}

pub(crate) struct EffectiveFit {
    pub circuit: Circuit,
    pub allocation: RegisterAllocationPlan,
    pub program: FitProgram,
    pub evidence: FitEvidence,
}

impl FitKnobs {
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty() && self.operations.is_empty()
    }

    pub fn sha256(&self) -> Result<Option<String>> {
        if self.is_empty() {
            return Ok(None);
        }
        Ok(Some(super::digest(&serde_json::to_vec(self)?)))
    }

    pub(crate) fn apply(
        &self,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        capacity: usize,
        program: &FitProgram,
        evidence: &FitEvidence,
    ) -> Result<Option<EffectiveFit>> {
        if self.is_empty() {
            return Ok(None);
        }
        let mut program = program.clone();
        let mut evidence = evidence.clone();
        let mut leaves = self.leaves.clone();
        for (key, knobs) in &self.operations {
            let mut ops = program.kernels.iter_mut().filter(|k| k.key == *key);
            let op = ops
                .next()
                .with_context(|| format!("unknown fit operation {key}"))?;
            ensure!(
                ops.next().is_none() && *knobs != OperationKnobs::default(),
                "empty or ambiguous fit operation {key}"
            );
            match &mut op.kernel {
                FitKernel::FisherDiode { .. } => {
                    let value = knobs
                        .angle_rad
                        .context("Fisher override requires angle_rad")?;
                    ensure!(
                        value > 0. && knobs.ridge.is_none() && knobs.target_margin.is_none(),
                        "{key}: Fisher accepts positive angle_rad only"
                    );
                    ChordalAngleRad::try_new(value)?;
                    let wire = fisher_leaf(allocation, key)?;
                    ensure!(
                        matches!(wire.wire.organ(), Organ::ResidualRotation { .. }),
                        "{key}: Fisher angle requires an allocated residual rotation"
                    );
                    let leaf = leaves.entry(wire.label.clone()).or_default();
                    ensure!(
                        leaf.angle_rad.replace(value).is_none(),
                        "{key}: angle set on both leaf and operation"
                    );
                }
                FitKernel::SemanticDarkControl { ridge, margin } => {
                    ensure!(
                        knobs.angle_rad.is_none(),
                        "{key}: semantic controls have no rotation angle"
                    );
                    if let Some(v) = knobs.ridge {
                        ensure!(
                            v.is_finite() && v > 0.,
                            "{key}: ridge must be positive and finite"
                        );
                        *ridge = v;
                    }
                    if let Some(v) = knobs.target_margin {
                        ensure!(
                            v.is_finite() && v >= 1.,
                            "{key}: signed control margin must be at least one"
                        );
                        *margin = v;
                    }
                }
                _ => anyhow::bail!("{key}: this kernel has no applicable fit knob"),
            }
        }

        // map_wires and regalloc both enumerate the ordered leaves of Seq,
        // Parallel and Inhibit. Check the correspondence before editing a leaf.
        let mut wires = allocation.allocated_wires.iter();
        let effective = circuit.map_wires(&mut |original| -> Result<_> {
            let wire = wires.next().context("missing allocated leaf")?;
            ensure!(
                &wire.wire == original,
                "fit traversal differs from the original allocation"
            );
            let mut leaf = original.clone();
            let Some(knobs) = leaves.remove(&wire.label) else {
                return Ok(leaf);
            };
            ensure!(
                knobs != LeafKnobs::default(),
                "{}: empty leaf override",
                wire.label
            );
            if let Some(value) = knobs.interference_tolerance {
                leaf.receiver_input_bound =
                    ReceiverInputBound::try_from(value).map_err(anyhow::Error::msg)?;
            }
            if let Some(value) = knobs.target_margin {
                ensure!(
                    matches!(leaf.organ, Organ::MarginAssist { .. })
                        && value.is_finite()
                        && value > 0.,
                    "{}: target_margin requires a positive finite margin-assist floor",
                    wire.label
                );
                ensure!(
                    evidence.receiver_rails.contains_key(&wire.label),
                    "{}: margin floor requires a registered empirical receiver",
                    wire.label
                );
                evidence.margin_floors.insert(wire.label.clone(), value);
            }
            if let Some(value) = knobs.angle_rad {
                ensure!(value > 0., "{}: angle_rad is a magnitude", wire.label);
                let angle = match &mut leaf.organ {
                    Organ::ResidualRotation { angle, .. } => angle,
                    Organ::MarginAssist { angle, .. } => {
                        ensure!(
                            (3f64.to_radians()..=5f64.to_radians()).contains(&value),
                            "{}: margin assist angle must span three to five degrees",
                            wire.label
                        );
                        angle
                    }
                    _ => anyhow::bail!("{}: this organ has no tunable fit angle", wire.label),
                };
                for op in &mut program.kernels {
                    let FitKernel::FisherDiode { angle_rad, .. } = &mut op.kernel else {
                        continue;
                    };
                    if op.key != wire.label && wire.wire.leaf_name() != Some(op.key.as_str()) {
                        continue;
                    }
                    if fisher_leaf(allocation, &op.key)?.label == wire.label {
                        ensure!(
                            *angle_rad == angle.radians().abs(),
                            "{}: authored Fisher angle differs from its original rotation",
                            op.key
                        );
                        *angle_rad = value;
                    }
                }
                *angle = ChordalAngleRad::try_new(value.copysign(angle.radians()))?;
            }
            Ok(leaf)
        })?;
        ensure!(
            wires.next().is_none() && leaves.is_empty(),
            "unknown scoped fit leaves: {:?}",
            leaves.keys()
        );
        let resolved = allocate_neural_registers(&effective, capacity)?;
        ensure!(
            resolved.physical_sha256()? == allocation.physical_sha256()?,
            "fit knobs changed physical placement"
        );
        Ok(Some(EffectiveFit {
            circuit: effective,
            allocation: resolved,
            program,
            evidence,
        }))
    }
}

fn fisher_leaf<'a>(
    allocation: &'a RegisterAllocationPlan,
    key: &str,
) -> Result<&'a AllocatedWireLeaf> {
    if let Some(wire) = allocation
        .allocated_wires
        .iter()
        .find(|wire| wire.label == key)
    {
        return Ok(wire);
    }
    let mut candidates = allocation
        .allocated_wires
        .iter()
        .filter(|wire| wire.wire.leaf_name.as_deref() == Some(key));
    let wire = candidates
        .next()
        .with_context(|| format!("no allocated Fisher leaf for {key}"))?;
    ensure!(candidates.next().is_none(), "ambiguous Fisher leaf {key}");
    Ok(wire)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::PlannedKernel;
    use crate::ir::Locus;
    use portia_core::LayerIndex;
    use serde_json::json;

    #[test]
    fn fit_knobs_bind_scoped_rotation_and_numerical_operation_independently() -> Result<()> {
        let layer = LayerIndex::new(1);
        let circuit = Locus::new()
            .drives(Organ::ResidualRotation {
                layer,
                target_dir: vec![1., 0.],
                angle: ChordalAngleRad::new(-0.07),
            })
            .named("axis")
            .scoped("observer");
        let allocation = allocate_neural_registers(&circuit, 4)?;
        let label = &allocation.allocated_wires[0].label;
        let rotation = PlannedKernel {
            key: label.clone(),
            layer,
            kernel: FitKernel::FisherDiode {
                slots: 2,
                angle_rad: 0.07,
                target_column: None,
            },
            inputs: BTreeMap::new(),
            depends_on: vec![],
            receivers: vec![],
        };
        let semantic = PlannedKernel {
            key: "controls".into(),
            kernel: FitKernel::SemanticDarkControl {
                ridge: 0.0001,
                margin: 1.,
            },
            ..rotation.clone()
        };
        let mut program = FitProgram {
            kernels: vec![rotation, semantic],
            ..Default::default()
        };
        let evidence = FitEvidence::default();
        let knobs: FitKnobs = serde_json::from_value(json!({
            "leaves": {(label): {"interference_tolerance": 0.01}},
            "operations": {(label): {"angle_rad": 0.08}, "controls": {"ridge": 0.001, "target_margin": 2.0}}
        }))?;
        let fit = knobs
            .apply(&circuit, &allocation, 4, &program, &evidence)?
            .unwrap();
        let leaf = &fit.allocation.allocated_wires[0].wire;
        assert_eq!(leaf.organ().angle().unwrap().radians(), -0.08);
        assert_eq!(f64::from(leaf.receiver_input_bound), 0.01);
        assert_eq!(
            allocation.physical_sha256()?,
            fit.allocation.physical_sha256()?
        );
        assert_eq!(
            fit.program.kernels[1].kernel,
            FitKernel::SemanticDarkControl {
                ridge: 0.001,
                margin: 2.
            }
        );
        assert_eq!(
            allocation.allocated_wires[0]
                .wire
                .organ()
                .angle()
                .unwrap()
                .radians(),
            -0.07
        );
        for value in [
            json!({"leaves": {"axis": {"angle_rad": 0.07}}}),
            json!({"leaves": {(label): {"target_margin": 1.0}}}),
            json!({"leaves": {(label): {"interference_tolerance": -0.01}}}),
            json!({"leaves": {(label): {"angle_rad": 1.41}}}),
            json!({"operations": {"unknown_op": {"ridge": 0.01}}}),
            json!({"operations": {"controls": {"angle_rad": 0.05}}}),
            json!({"operations": {"controls": {"target_margin": 0.9}}}),
            json!({"operations": {"controls": {"ridge": 0.0}}}),
            json!({"operations": {(label): {"ridge": 0.01}}}),
            json!({"leaves": {(label): {"angle_rad": 0.07}}, "operations": {(label): {"angle_rad": 0.08}}}),
        ] {
            let invalid: FitKnobs = serde_json::from_value(value)?;
            assert!(
                invalid
                    .apply(&circuit, &allocation, 4, &program, &evidence)
                    .is_err(),
                "{invalid:?}"
            );
        }
        if let FitKernel::FisherDiode { angle_rad, .. } = &mut program.kernels[0].kernel {
            *angle_rad = 0.06;
        }
        assert!(knobs
            .apply(&circuit, &allocation, 4, &program, &evidence)
            .is_err());
        Ok(())
    }
}
