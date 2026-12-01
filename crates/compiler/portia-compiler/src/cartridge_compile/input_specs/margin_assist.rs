//! Physical inputs for one profiled decision-cursor assist.
use super::{ExplicitObligationOrgan, PipeSlotObligationSpec};
use crate::error::V2CompilerError;
use crate::ir::{Circuit, HostSpan, Locus, Organ, StagePlacement, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use crate::solvers::mlp::margin::MarginAssistCapture;
use crate::wire::placement::{
    ConsecutiveStep, MarginAssistPlan, OrganRole, PlacementMeasurements, PlacementProfileReceipt,
    StageScore,
};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{CartridgeBank, LayerIndex, LoopSiteCoord, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::num::NonZeroU64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistSite {
    /// Layers actually mounted when capturing this checkpoint's pivot and release rows.
    pub captured_after_layers: std::collections::BTreeSet<LayerIndex>,
    pub target_dir: Vec<f64>,
    pub envelope: MarginAssistCapture,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistProfile {
    pub plan: MarginAssistPlan,
    pub curve: Vec<StageScore>,
    pub physical: BTreeMap<LoopSiteCoord, MarginAssistSite>,
}

/// The exported recipe and physical file compiler share this exact stage tree.
pub fn margin_assist_chain(
    plan: MarginAssistPlan,
    group: NonZeroU64,
    trigger: Locus,
    name: &str,
) -> Result<Circuit, V2CompilerError> {
    plan.validate().map_err(crate::ir::placement::error)?;
    let mut stages = Vec::new();
    for offset in 0..plan.turns {
        let band = plan
            .band
            .in_sequence(ConsecutiveStep {
                group,
                offset,
                length: plan.turns,
            })
            .map_err(crate::ir::placement::error)?;
        let placeholder = Organ::MarginAssist {
            layer: LayerIndex::new(0),
            target_dir: Vec::new(),
            angle: ChordalAngleRad::try_new(plan.angle_rad)?,
        };
        let w = WireLeaf::new(trigger.into(), placeholder)
            .with_placement(StagePlacement::ProfileGuided {
                role: OrganRole::CausalLeverage,
                constraint: band,
            })
            .with_name(format!("{name}/turn_{offset}"));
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
) -> Result<(Vec<PipeSlotObligationSpec>, Option<PlacementProfileReceipt>)> {
    let mut result = Vec::new();
    let mut combined: Option<PlacementProfileReceipt> = None;
    for (idx, ob) in obligations.into_iter().enumerate() {
        let Some(ExplicitObligationOrgan::ProfiledMarginAssist { profile }) = &ob.organ else {
            if matches!(ob.organ, Some(ExplicitObligationOrgan::MarginAssist { .. })) {
                bail!("resolved margin-assist steps require a measured profile");
            }
            result.push(ob);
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
        let c = margin_assist_chain(profile.plan, group, Locus::new(), &ob.obligation_id)?
            .mounted_on(HostSpan::orient_trunk());
        let candidates = c.capture_plan()?.candidates;
        let curves = candidates
            .iter()
            .map(|leaf| (leaf.rule.clone(), profile.curve.clone()))
            .collect();
        let (_, mut receipt) = c.place(&PlacementMeasurements {
            source: None,
            topology: profile.plan.band.topology,
            curves,
        })?;
        for leaf in &receipt.leaves {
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
        if let Some(prior) = combined.as_mut() {
            ensure!(
                prior.topology == receipt.topology,
                "incompatible margin-assist profile checkpoints"
            );
            prior.leaves.append(&mut receipt.leaves);
            prior.total_score += receipt.total_score;
        } else {
            combined = Some(receipt);
        }
    }
    if let Some(r) = &combined {
        r.validate().map_err(anyhow::Error::msg)?;
    }
    Ok((result, combined))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::{compile_cartridge, CompileSessionMutability, TargetReadoutPolicy};
    use portia_core::{RecurrentLoopTopology, VisitStepIndex};
    use serde_json::json;

    #[test]
    fn profiled_file_compiler_requires_physical_envelopes_and_writes_selected_steps() {
        let dir=tempfile::tempdir().unwrap();
        let src=dir.path().join("capture.json");
        let dest=dir.path().join("manifest.json");
        let t=RecurrentLoopTopology::feed_forward(4);
        let plan=MarginAssistPlan{band:crate::ir::StageBand::new(t,VisitStepIndex::new(0),VisitStepIndex::new(3)).unwrap(),
                             turns:2,angle_rad:4.0_f64.to_radians()};
        let curve:Vec<_>=[0.,3.,4.,0.].into_iter().enumerate().map(|(i,v)|StageScore{
            site:LayerIndex::new(i).into(),readability:25.-v,causal_leverage:v}).collect();
        let env=MarginAssistCapture{native_margin_readout:vec![0.,1.,0.,0.], unit_bias_readout:vec![1.,0.,0.,0.],commitment_readout:vec![0.,0.,1.,0.],target_margin:1.,saturation_deficit:1.};
        let site=MarginAssistSite{captured_after_layers:Default::default(),target_dir:vec![0.,0.,0.,1.],envelope:env};
        let later=MarginAssistSite{captured_after_layers:std::collections::BTreeSet::from([LayerIndex::new(1)]), ..site.clone()};
        let profile=MarginAssistProfile{plan,curve,physical:BTreeMap::from([(LayerIndex::new(1).into(),site),(LayerIndex::new(2).into(),later)])};
        let rows=[[1.,0.,1.,0.],[1.,0.5,1.,0.],[1.,1.5,1.,0.],[1.,0.,0.,0.],[1.,2.,0.,0.]];
        let res=[[1.,0.,0.,0.];5];
        let mut doc=json!({
            "model_family":"Qwen/Qwen3.5-0.8B-Base","base_intermediate_size":8,"widened_slots":2,
            "activations":{"1":rows,"2":rows},"residuals":{"1":res,"2":res},"mode_target_vectors":{"Write":[0.,0.,0.,1.]},
            "obligations":[{"obligation_id":"conditional_mutation","bank_name":"OrientTrunk","expected_mode":"Write","layer":0,
                "slot_lo":8,"slot_hi":10,"v_target":[],"theta_rad":plan.angle_rad,"positive_prompt_indices":[0,1,2],
                "negative_prompt_indices":[3,4],"gate_target":4.2,"gate_neg_target":-8.3,
                "organ":{"kind":"profiled_margin_assist","profile":profile}}]
        });
        std::fs::write(&src,serde_json::to_vec(&doc).unwrap()).unwrap();
        let (manifest,_)=compile_cartridge(&src,CompileSessionMutability::ReadWrite,TargetReadoutPolicy::ProductionCheckpointOnly,&dest).unwrap();
        let executable_sha256 = manifest.physical_executable_sha256().unwrap();
        let verified = manifest.bisimulation_receipt.as_ref().unwrap();
        assert_eq!(verified.margin_assists.len(), 2);
        assert!(verified
            .margin_assists
            .iter()
            .all(|audit| audit.executable_sha256 == executable_sha256));
        manifest.verify_compiled_circuit_integrity().unwrap();
        let receipt=manifest.placement_profile.unwrap();
        let selected:Vec<_>=receipt.leaves.iter().map(|l|l.chosen.layer.get()).collect();
        assert_eq!(selected,[1,2]);
        assert_eq!(receipt.total_score,7.);
        let published:serde_json::Value=serde_json::from_slice(&std::fs::read(&dest).unwrap()).unwrap();
        assert_eq!(published["placement_profile"],serde_json::to_value(&receipt).unwrap());
        doc["obligations"][0]["organ"]["profile"]["physical"].as_object_mut().unwrap().remove("2");
        let bad=dir.path().join("missing.json");
        std::fs::write(&src,serde_json::to_vec(&doc).unwrap()).unwrap();
        let err=compile_cartridge(&src,CompileSessionMutability::ReadWrite,TargetReadoutPolicy::ProductionCheckpointOnly,&bad).unwrap_err();
        assert!(format!("{err:#}").contains("capture at 2"));
        assert!(!bad.exists());
    }
}
