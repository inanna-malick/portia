//! Physical inputs for one profiled decision-cursor assist.
use super::{ExplicitObligationOrgan, PipeSlotObligationSpec};
use crate::error::V2CompilerError;
use crate::ir::{Circuit, HostSpan, Locus, Organ, StagePlacement, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use crate::solvers::mlp::margin::MarginAssistCapture;
use crate::wire::placement::{
    ConsecutiveStep, MarginAssistPlan, OrganRole, PlacementMeasurements, PlacementProfileReceipt,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{CartridgeBank, LayerIndex, LoopSiteCoord, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroU64;
use portia_arch::ir_id::{ConsecutiveGroupId, IrScope};

fn pipe_sequence(ordinal: NonZeroU64) -> ConsecutiveGroupId { ConsecutiveGroupId::recipe(IrScope::recipe("portia.pipe.margin.v1"),ordinal) }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistSite {
    /// Layers actually mounted when capturing this checkpoint's pivot and release rows.
    pub captured_after_layers: std::collections::BTreeSet<LayerIndex>,
    pub upstream_executable_sha256: Option<String>,
    pub target_dir: Vec<f64>,
    pub envelope: MarginAssistCapture,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistProfile {
    pub plan: MarginAssistPlan,

    pub physical: BTreeMap<LoopSiteCoord, MarginAssistSite>,
}

/// A legacy proportional chain owns its complete measured profile. For staged SQL,
/// each proportional receiver must occupy the layer of its own signed rail trace.
pub enum MicroturnActuation<'a> {
    Proportional,
    Registered(&'a BTreeMap<String, LayerIndex>),
}

pub fn microturn_chain(
    plan: MarginAssistPlan,
    group: ConsecutiveGroupId,
    trigger: Locus,
    name: &str,
    actuation: MicroturnActuation<'_>,
) -> Result<Circuit, V2CompilerError> {
    use crate::ir::placement::error;
    plan.validate().map_err(crate::ir::placement::error)?;
    let mut band = plan.band;
    let mut sequence_start = None;
    if let MicroturnActuation::Registered(receivers) = &actuation {
        for offset in 0..plan.turns {
            let Some(layer) = receivers.get(&format!("{name}/turn_{offset}")) else { continue };
            let first = layer.get().checked_sub(usize::from(offset))
                .ok_or_else(|| error("rail receiver precedes its scheduled turn"))?;
            let last = first.checked_add(usize::from(plan.turns) - 1)
                .ok_or_else(|| error("rail receiver outside the actuator schedule"))?;
            if band.topology.loop_layers != 0 || !plan.band.steps().contains(&first)
                || !plan.band.steps().contains(&last) || sequence_start.replace(first).is_some_and(|old| old != first) {
                return Err(error("registered motor layers do not form a consecutive turn sequence within the authored band"));
            }
            band = crate::ir::StageBand::new(band.topology, portia_core::VisitStepIndex::new(first), portia_core::VisitStepIndex::new(last)).map_err(error)?;
            band.sensor_anchor = plan.band.sensor_anchor;
        }
    }
    let mut stages = Vec::new();
    for offset in 0..plan.turns {
        let constraint = band.in_sequence(ConsecutiveStep {
                group,
                offset,
                length: plan.turns,
            })
            .map_err(crate::ir::placement::error)?;
        let angle = ChordalAngleRad::try_new(plan.angle_rad)?;
        let layer = LayerIndex::new(0);
        let occurrence = format!("{name}/turn_{offset}");
        let placeholder = if matches!(&actuation, MicroturnActuation::Proportional)
            || matches!(&actuation, MicroturnActuation::Registered(receivers) if receivers.contains_key(&occurrence)) {
            Organ::MarginAssist { layer, target_dir: Vec::new(), angle }
        } else {
            Organ::ResidualRotation { layer, target_dir: Vec::new(), angle }
        };
        let w = WireLeaf::new(trigger.into(), placeholder)
            .with_placement(StagePlacement::ProfileGuided {
                role: OrganRole::ActuatorTransmission,
                constraint,
            })
            .with_name(occurrence);
        stages.push(Circuit::wire(w));
    }
    stages
        .into_iter()
        .reduce(Circuit::then)
        .ok_or_else(|| crate::ir::placement::error("empty margin-assist chain"))
}

pub(crate) fn expand(
    obligations: Vec<PipeSlotObligationSpec>,
    hidden_dim: usize,
    capacity: usize,
    checkpoint_revision: Option<&str>,
    measurements: Option<&PlacementMeasurements>,
) -> Result<(Vec<PipeSlotObligationSpec>, Option<PlacementProfileReceipt>)> {
    let mut chains = Vec::new();
    let mut rules = BTreeMap::new();
    for (idx, ob) in obligations.iter().enumerate() {
        let Some(ExplicitObligationOrgan::ProfiledMarginAssist { profile }) = &ob.organ else {
            if matches!(ob.organ, Some(ExplicitObligationOrgan::MarginAssist { .. })) {
                bail!("resolved margin-assist steps require a measured profile");
            }
            continue;
        };
        ensure!(
            ob.expected_mode.is_some()
                && ob.mount.policy() == MountPolicy::DynamicBank(CartridgeBank::OrientTrunk),
            "margin assist requires an explicit mode at its single OrientTrunk decision cursor"
        );
        ensure!(
            ob.theta_rad == profile.plan.angle_rad,
            "obligation and microturn angles disagree"
        );
        let group = NonZeroU64::new(idx as u64 + 1).context("exhausted stance groups")?;
        let c = microturn_chain(profile.plan, pipe_sequence(group), Locus::new(), &ob.obligation_id, MicroturnActuation::Proportional)?
            .mounted_on(HostSpan::orient_trunk());
        for leaf in c.capture_plan()?.candidates {
            ensure!(
                rules.insert(leaf.rule, idx).is_none(),
                "duplicate margin-assist rule"
            );
        }
        chains.push(c);
    }
    if chains.is_empty() {
        ensure!(
            measurements.is_none(),
            "placement measurements provided without a profiled circuit"
        );
        return Ok((obligations, None));
    }
    let m =
        measurements.context("profiled margin assist requires physical placement measurements")?;
    ensure!(
        Some(m.source.checkpoint_revision.as_str()) == checkpoint_revision,
        "placement measurements belong to a different checkpoint revision"
    );
    let circuit = Circuit::all(chains);
    let (_, receipt) = circuit.place_with_resources(m, capacity, None)?;
    let mut selected = BTreeMap::<usize, Vec<_>>::new();
    for leaf in &receipt.leaves {
        selected.entry(rules[&leaf.rule]).or_default().push(leaf);
    }
    let mut result = Vec::new();
    for (idx, ob) in obligations.into_iter().enumerate() {
        let Some(ExplicitObligationOrgan::ProfiledMarginAssist { profile }) = &ob.organ else {
            result.push(ob);
            continue;
        };
        for &leaf in &selected[&idx] {
            let site = leaf.chosen;
            ensure!(
                site.visit.get() == 0,
                "physical SQL loader cannot export a recurrent margin-assist step"
            );
            let physical = profile.physical.get(&site).with_context(|| {
                format!(
                    "missing margin, commitment and direction capture at {site} for {}",
                    ob.obligation_id
                )
            })?;
            receipt
                .verify_upstream(&leaf.rule, physical.upstream_executable_sha256.as_deref())
                .map_err(anyhow::Error::msg)?;
            ensure!(
                physical.target_dir.len() == hidden_dim
                    && physical.target_dir.iter().all(|v| v.is_finite())
                    && physical.target_dir.iter().any(|&v| v != 0.),
                "invalid measured target direction at {site} for {}",
                ob.obligation_id
            );
            let mut step = ob.clone();
            step.layer = site.layer;
            step.obligation_id = leaf.rule.clone();
            step.v_target = physical.target_dir.clone();
            step.organ = Some(ExplicitObligationOrgan::MarginAssist {
                envelope: Box::new(physical.envelope.clone()),
                captured_after_layers: physical.captured_after_layers.clone(),
            });
            result.push(step);
        }
    }
    Ok((result, Some(receipt)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::{
        realize_native_leaves, CompileCartridgeInputSpec, CompileSessionMutability,
        TargetReadoutPolicy,
    };
    use portia_core::{RecurrentLoopTopology, VisitStepIndex};
    use serde_json::json;

    #[test]
    fn profiled_native_leaves_require_physical_envelopes_and_report_selected_steps() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("capture.json");
        let t = RecurrentLoopTopology::feed_forward(4);
        let plan = MarginAssistPlan {
            band: crate::ir::StageBand::new(t, VisitStepIndex::new(0), VisitStepIndex::new(3))
                .unwrap(),
            turns: 2,
            angle_rad: 4.0_f64.to_radians(),
        };
        let circuit = microturn_chain(
            plan,
            pipe_sequence(NonZeroU64::new(1).unwrap()),
            Locus::new(),
            "conditional_mutation",
            MicroturnActuation::Proportional,
        )
        .unwrap()
        .mounted_on(HostSpan::orient_trunk());
        let m = crate::ir::placement::tests::measured(&circuit, t, 2, |p| {
            [0., 3., 4., 0.][p.site.layer.get()]
        });

        let env = MarginAssistCapture {
            native_margin_readout: vec![0., 1., 0., 0.],
            fit_scale: None,
            homogeneous_rail: None,
            unit_bias_readout: vec![1., 0., 0., 0.],
            commitment_readout: vec![0., 0., 1., 0.],
            target_margin: 1.,
            saturation_deficit: 1.,
        };
        let site = MarginAssistSite {
            upstream_executable_sha256: None,
            captured_after_layers: Default::default(),
            target_dir: vec![0., 0., 0., 1.],
            envelope: env,
        };
        let later = MarginAssistSite {
            upstream_executable_sha256: Some("c".repeat(64)),
            captured_after_layers: std::collections::BTreeSet::from([LayerIndex::new(1)]),
            ..site.clone()
        };
        let profile = MarginAssistProfile {
            plan,
            physical: BTreeMap::from([
                (LayerIndex::new(1).into(), site),
                (LayerIndex::new(2).into(), later),
            ]),
        };
        let rows = [
            [1., 0., 1., 0.],
            [1., 0.5, 1., 0.],
            [1., 1.5, 1., 0.],
            [1., 0., 0., 0.],
            [1., 2., 0., 0.],
        ];
        let res = [[1., 0., 0., 0.]; 5];
        let mut doc = json!({
            "placement_measurements":m,"checkpoint_revision":"test-checkpoint","model_family":"Qwen/Qwen3.5-0.8B-Base","base_intermediate_size":8,"widened_slots":2,
            "activations":{"1":rows,"2":rows},"residuals":{"1":res,"2":res},"mode_target_vectors":{"Write":[0.,0.,0.,1.]},
            "obligations":[{"obligation_id":"conditional_mutation","bank_name":"OrientTrunk","expected_mode":"Write","layer":0,
                "slot_lo":8,"slot_hi":10,"v_target":[],"theta_rad":plan.angle_rad,"positive_prompt_indices":[0,1,2],
                "negative_prompt_indices":[3,4],"gate_target":4.2,"gate_neg_target":-8.3,
                "organ":{"kind":"profiled_margin_assist","profile":profile}}]
        });
        std::fs::write(&src, serde_json::to_vec(&doc).unwrap()).unwrap();
        // Fit the first fixture stage independently, as a worker does before sampling
        // its successor. The signer hashes the actual BF16 entries and mount geometry.
        let prepared = crate::cartridge_compile::prepare::prepare_compile_inputs(
            serde_json::from_value(doc.clone()).unwrap(),
            &src,
            CompileSessionMutability::ReadWrite,
            TargetReadoutPolicy::ProductionCheckpointOnly,
        )
        .unwrap();
        let el =
            crate::cartridge_compile::elaborate::elaborate_circuit_and_geometry(&prepared).unwrap();
        let mut prefix = crate::lowering::compile_circuit(&el.circuit, &el.registry, &el.geom)
            .unwrap()
            .manifest;
        for layers in prefix.banks.values_mut() {
            layers.retain(|layer, _| layer.get() == 1);
        }
        let signed = prefix.physical_executable_sha256().unwrap();
        for o in doc["placement_measurements"]["observations"]
            .as_array_mut()
            .unwrap()
        {
            if !o["upstream_executable_sha256"].is_null() {
                o["upstream_executable_sha256"] = json!(signed);
            }
        }
        doc["obligations"][0]["organ"]["profile"]["physical"]["2"]["upstream_executable_sha256"] =
            json!(signed);
        std::fs::write(&src, serde_json::to_vec(&doc).unwrap()).unwrap();
        let (manifest, _) = realize_native_leaves(
            &src,
            CompileSessionMutability::ReadWrite,
            TargetReadoutPolicy::ProductionCheckpointOnly,
            CompileCartridgeInputSpec::reject_embedded_plan,
        )
        .unwrap();
        let executable_sha256 = manifest.physical_executable_sha256().unwrap();
        let verified = manifest.bisimulation_receipt.as_ref().unwrap();
        assert_eq!(verified.margin_assists.len(), 2);
        assert!(verified
            .margin_assists
            .iter()
            .all(|audit| audit.executable_sha256 == executable_sha256));
        manifest.verify_compiled_circuit_integrity().unwrap();
        let receipt = manifest.placement_profile.as_ref().unwrap();
        let selected: Vec<_> = receipt
            .leaves
            .iter()
            .map(|l| l.chosen.layer.get())
            .collect();
        assert_eq!(selected, [1, 2]);
        assert_eq!(receipt.total_score, 7.);
        let published: serde_json::Value =
            serde_json::from_str(&manifest.to_json_compact().unwrap()).unwrap();
        assert_eq!(
            published["placement_profile"],
            serde_json::to_value(receipt).unwrap()
        );
        doc["obligations"][0]["organ"]["profile"]["physical"]
            .as_object_mut()
            .unwrap()
            .remove("2");

        std::fs::write(&src, serde_json::to_vec(&doc).unwrap()).unwrap();
        let err = realize_native_leaves(
            &src,
            CompileSessionMutability::ReadWrite,
            TargetReadoutPolicy::ProductionCheckpointOnly,
            CompileCartridgeInputSpec::reject_embedded_plan,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("capture at 2"));
    }
}
