//! Compile the clipped native-margin deficit into two ordinary SwiGLU neurons.
//! A capture supplies the checkpoint's affine unit and one-token commitment readouts.
use super::actuation;
pub(crate) mod observed;
#[cfg(test)]
mod turn_tests;
use crate::error::V2CompilerError;
use crate::lowering::RuleCaptureData;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec};
use crate::wire::{CompiledSlotBf16, WireSlotEntryJson};
use half::bf16;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarginReadoutSpectrum {
    pub singular_values: Vec<f64>,
    pub cutoff: f64,
    pub retained_rank: usize,
    pub reader_norm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarginFitScale {
    pub reference_floor: f64,
    pub mean_pivot_radius: f64,
    /// Earlier tie-boundary captures stored only the floor and radius.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_spectrum: Option<MarginReadoutSpectrum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commitment_spectrum: Option<MarginReadoutSpectrum>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarginAssistCapture {
    pub native_margin_readout: Vec<f64>,
    /// Producer identity and measured consumer prefixes for a homogeneous threshold.
    /// The normal binder verifies the installed producer and gain-compensated reader.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homogeneous_rail: Option<Box<portia_arch::wire::RailConsumerWitness>>,
    /// Rail floor and actuator radius measured using the independent fit fold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_scale: Option<MarginFitScale>,
    pub unit_bias_readout: Vec<f64>,
    pub commitment_readout: Vec<f64>,
    pub target_margin: f64,
    pub saturation_deficit: f64,
}

impl MarginAssistCapture {
    pub(crate) fn strength(
        &self,
        residuals: &crate::numerics::StateMatrix,
        angle: f64,
    ) -> Result<f64, V2CompilerError> {
        let radius = self.fit_scale.as_ref().map_or_else(
            || {
                (0..residuals.nrows())
                    .map(|i| l2_norm(residuals.row(i)))
                    .sum::<f64>()
                    / residuals.nrows() as f64
            },
            |scale| scale.mean_pivot_radius,
        );
        if !radius.is_finite() || radius <= 0. {
            return Err(V2CompilerError::WireIntegrity(
                "invalid margin fit-reference residual radius".into(),
            ));
        }
        Ok(radius * angle.tan())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile(
        &self,
        cap: &RuleCaptureData,
        released: &crate::numerics::StateMatrix,
        native_logits: Option<&[f64]>,
        direction: &[f64],
        angle: f64,
        base: usize,
        slot: usize,
    ) -> Result<(WireSlotEntryJson, crate::wire::MarginAssistAudit, f64), V2CompilerError> {
        let invalid = |msg: &str| V2CompilerError::InvalidConfig {
            context: "MarginAssist",
            reason: msg.into(),
        };
        let d = cap.on_cursor_pre_mlp.hidden_dim();
        if !(3.0_f64.to_radians()..=5.0_f64.to_radians()).contains(&angle)
            || !self.target_margin.is_finite()
            || !self.saturation_deficit.is_finite()
            || self.saturation_deficit <= 0.
            || [
                direction,
                &self.native_margin_readout,
                &self.unit_bias_readout,
                &self.commitment_readout,
            ]
            .iter()
            .any(|v| v.len() != d || v.iter().any(|x| !x.is_finite()))
            || cap.pos_residuals.nrows() != cap.on_cursor_pre_mlp.nrows()
            || released.nrows() == 0
        {
            return Err(invalid(
                "expected 3–5 degrees, finite port vectors and paired cursor/residual rows",
            ));
        }
        let axis = normalize_unit_vec(direction).ok_or_else(|| invalid("zero direction"))?;
        // SiLU(kx)/k approximates ReLU with maximum absolute error < 0.279/k.
        // The difference of two such hinges saturates at one deficit unit.
        // On a homogeneous rail, gate arguments are multiplied by the local
        // reference r and commitment is near 1/r. Thus the relative error
        // of two hinges is bounded by 2 * 0.279 / (k*r). Use only the
        // positive fit-fold floor; the independent guard is evaluated below.
        let floor = self
            .fit_scale
            .as_ref()
            .map_or(1., |scale| scale.reference_floor);
        if !floor.is_finite()
            || floor <= 0.
            || (self.fit_scale.is_some() && self.homogeneous_rail.is_none())
        {
            return Err(invalid("invalid fit-fold homogeneous rail floor"));
        }
        let steepness = 64. / floor;
        let strength = self.strength(&cap.pos_residuals, angle)?;
        let make_slot = |offset: usize, threshold: f64, sign: f64| {
            let gate = self
                .unit_bias_readout
                .iter()
                .zip(&self.native_margin_readout)
                .map(|(&b, &m)| {
                    bf16::from_f64(steepness * (threshold * b - m) / self.saturation_deficit)
                })
                .collect();
            CompiledSlotBf16 {
                slot_offset: offset,
                w_gate: gate,
                w_up: self
                    .commitment_readout
                    .iter()
                    .copied()
                    .map(bf16::from_f64)
                    .collect(),
                w_down: axis
                    .iter()
                    .map(|&x| bf16::from_f64(sign * strength * x / steepness))
                    .collect(),
            }
        };
        let entry = WireSlotEntryJson::from_contiguous_slots(
            &[
                make_slot(slot, self.target_margin, 1.),
                make_slot(slot + 1, self.target_margin - self.saturation_deficit, -1.),
            ],
            base,
        )?;
        let audit = self.audit(
            entry.slot_lo,
            &cap.on_cursor_pre_mlp.quantize_bf16(),
            &cap.pos_residuals,
            released,
            native_logits,
            &axis,
            angle,
            strength,
            |row| actuation::deployed_delta([&entry], row),
        )?;
        let release_l2 = strength * audit.max_relative_release;
        Ok((entry, audit, release_l2))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn audit(
        &self,
        slot_lo: usize,
        pivot: &crate::numerics::StateMatrix,
        residuals: &crate::numerics::StateMatrix,
        released: &crate::numerics::StateMatrix,
        native_logits: Option<&[f64]>,
        axis: &[f64],
        angle: f64,
        strength: f64,
        delta: impl Fn(&[f64]) -> Result<Vec<f64>, V2CompilerError>,
    ) -> Result<crate::wire::MarginAssistAudit, V2CompilerError> {
        let invalid = |msg: &str| V2CompilerError::InvalidConfig {
            context: "MarginAssist",
            reason: msg.into(),
        };
        let d = pivot.hidden_dim();
        if residuals.nrows() != pivot.nrows()
            || residuals.hidden_dim() != d
            || native_logits
                .is_some_and(|v| v.len() != pivot.nrows() || v.iter().any(|x| !x.is_finite()))
            || released.nrows() == 0
            || released.hidden_dim() != d
            || !strength.is_finite()
            || strength <= 0.
            || !(3.0_f64.to_radians()..=5.0_f64.to_radians()).contains(&angle)
            || !self.target_margin.is_finite()
            || !self.saturation_deficit.is_finite()
            || self.saturation_deficit <= 0.
            || [
                axis,
                &self.native_margin_readout,
                &self.unit_bias_readout,
                &self.commitment_readout,
            ]
            .iter()
            .any(|v| v.len() != d || v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(
                "unaligned or nonfinite native-margin audit geometry",
            ));
        }
        let deployed = |row: &[f64]| {
            let result = delta(row)?;
            if result.len() != d || result.iter().any(|x| !x.is_finite()) {
                return Err(invalid("invalid deployed delta under native-margin audit"));
            }
            Ok(result)
        };
        let mut clear = 0;
        let mut saturated = 0;
        let mut min_degrees = f64::INFINITY;
        let mut max_degrees = 0.0_f64;
        let mut max_unsaturated_turn = 0.0_f64;
        let mut max_unsaturated_overshoot = 0.0_f64;
        let mut max_error = 0.0_f64;
        let mut max_release = 0.0_f64;

        for i in 0..pivot.nrows() {
            let row = pivot.row(i);
            let reference = dot_f64(&self.unit_bias_readout, row);
            let commitment = dot_f64(&self.commitment_readout, row);
            let native = dot_f64(&self.native_margin_readout, row);
            if !reference.is_finite()
                || !commitment.is_finite()
                || !native.is_finite()
                || reference <= 0.0
            {
                return Err(invalid(
                    "missing positive reference at the measured pre-MLP pivot",
                ));
            }
            let (readout, amplitude) = if self.homogeneous_rail.is_some() {
                let gain = reference * commitment;
                if !(3.0_f64.to_radians()..=5.0_f64.to_radians())
                    .contains(&(angle.tan() * gain).atan())
                {
                    return Err(invalid("homogeneous reference and commitment exceed their calibrated gain"));
                }
                (native / reference, gain)
            } else {
                if (reference - 1.).abs() > 0.01 || (commitment - 1.).abs() > 0.01 {
                    return Err(invalid(
                        "calibrated readout omits the commitment or affine unit",
                    ));
                }
                (native, 1.)
            };
            let margin = native_logits.map_or(readout, |logits| logits[i]);
            let deficit = ((self.target_margin - margin) / self.saturation_deficit).clamp(0., 1.);
            let delta = deployed(row)?;
            let turn = actuation::turn_degrees(residuals.row(i), &delta)?;
            if deficit == 1. {
                if !(3.0..=5.0).contains(&turn) {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "saturated margin pivot {i} rotated its BF16 residual by {turn:.6} degrees outside [3, 5]"
                    )));
                }
                saturated += 1;
                min_degrees = min_degrees.min(turn);
                max_degrees = max_degrees.max(turn);
            } else {
                let expected = (angle.tan() * deficit).atan().to_degrees();
                // A clear pivot already has a 2% full-scale leakage allowance.
                // Require a fractional turn to stay under its own scaled 5° bound.
                let limit = if deficit == 0. { 0.02 } else { deficit };
                let ceiling = (5.0_f64.to_radians().tan() * limit).atan().to_degrees();
                if turn > ceiling {
                    return Err(V2CompilerError::WireIntegrity(format!(
                        "unsaturated margin pivot {i} overshot its {ceiling:.6} degree bound with {turn:.6}"
                    )));
                }
                clear += usize::from(deficit == 0.);
                max_unsaturated_turn = max_unsaturated_turn.max(turn);
                max_unsaturated_overshoot = max_unsaturated_overshoot.max(turn - expected);
            }
            let error: Vec<_> = delta
                .iter()
                .zip(axis)
                .map(|(&v, &u)| v - strength * amplitude * deficit * u)
                .collect();
            max_error = max_error.max(l2_norm(&error) / strength);
            if max_error > 0.02 {
                return Err(invalid(
                    "deployed pivot envelope misses the measured native margin",
                ));
            }
        }
        if clear == 0 || clear == pivot.nrows() {
            return Err(invalid(
                "need both already-clear and deficient native pivot captures",
            ));
        }
        for i in 0..released.nrows() {
            let row = released.row(i);
            let reference = if self.homogeneous_rail.is_some() {
                let rail = dot_f64(&self.unit_bias_readout, row);
                if !rail.is_finite() || rail <= 0. {
                    return Err(invalid("unobserved homogeneous rail at a release control"));
                }
                rail
            } else {
                1.
            };
            // The physical saturation is reference * commitment on both pivot and release.
            let commitment = reference * dot_f64(&self.commitment_readout, row);
            if !commitment.is_finite() || commitment.abs() > 0.01 {
                return Err(invalid(
                    "commitment readout remained active beyond the pivot",
                ));
            }
            max_release = max_release.max(l2_norm(&deployed(row)?) / strength);
            if max_release > 0.02 {
                return Err(invalid(
                    "margin assist did not release after the commitment cursor",
                ));
            }
        }
        let audit = crate::wire::MarginAssistAudit {
            executable_sha256: String::new(),
            bank: None,
            layer: 0,
            slot_lo,
            requested_microturn_degrees: angle.to_degrees(),
            saturated_turns: std::num::NonZeroUsize::new(saturated).map(|pivots| {
                portia_arch::wire::SaturatedMarginTurns {
                    pivots,
                    min_degrees,
                    max_degrees,
                }
            }),
            max_unsaturated_turn_degrees: max_unsaturated_turn,
            max_unsaturated_overshoot_degrees: max_unsaturated_overshoot,
            clear_pivots: clear,
            deficient_pivots: pivot.nrows() - clear,
            released_rows: released.nrows(),
            max_relative_pivot_error: max_error,
            max_relative_release: max_release,
        };
        Ok(audit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Locus, Organ, TriggerHandle};
    use crate::lowering::{compile_circuit, CaptureRegistry, LocusCapture, ModelGeometryTables};
    use crate::numerics::{sod::ChordalAngleRad, StateMatrix};
    use portia_core::LayerIndex;

    #[test]
    fn deployed_margin_pair_releases_at_clear_and_after_pivot() {
        let layer = LayerIndex::new(2);
        let pivot = Locus::new();
        let matrix = |rows: &[[f64; 4]]| {
            StateMatrix::from_rows(
                "margin",
                &rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let on = matrix(&[[1., 0., 1., 0.], [1., 0.5, 1., 0.], [1., 1.5, 1., 0.]]);
        let residual = matrix(&[[1., 0., 0., 0.]; 3]);
        let released = matrix(&[[1., 0., 0., 0.], [1., 2., 0., 0.]]);
        let mut registry = CaptureRegistry::new();
        registry.bind_locus(
            pivot,
            LocusCapture::new(
                layer,
                on.clone(),
                residual,
                released.clone(),
                Default::default(),
            ),
        );
        registry.bind_margin_assist(
            TriggerHandle::Locus(pivot),
            layer,
            MarginAssistCapture {
                native_margin_readout: vec![0., 1., 0., 0.],
                fit_scale: None,
            homogeneous_rail: None,
                unit_bias_readout: vec![1., 0., 0., 0.],
                commitment_readout: vec![0., 0., 1., 0.],
                target_margin: 1.,
                saturation_deficit: 1.,
            },
        );
        let program = pivot.drives(Organ::MarginAssist {
            layer,
            angle: ChordalAngleRad::new(4.0_f64.to_radians()),
            target_dir: Vec::new(),
        }).named("margin");
        let geom = ModelGeometryTables {
            model_id: "Qwen/Qwen3-0.6B-Base".into(),
            base_intermediate_size: 8,
            widened_slot_capacity: 2,
            ..Default::default()
        };
        assert!(compile_circuit(&program, &registry, &geom).unwrap_err().to_string().contains("missing or inconsistent measured target"));
        registry.bind_target_direction("margin",layer,vec![0.,0.,0.,1.]).unwrap();
        assert!(registry.bind_target_direction("margin",layer,vec![0.,0.,0.,-1.]).is_err());
        assert!(compile_circuit(&program, &registry, &geom).unwrap_err().to_string().contains("installed homogeneous rail"));
        let fixed = pivot.drives(Organ::MarginAssist {layer, angle:ChordalAngleRad::new(4.0_f64.to_radians()),target_dir:vec![0.,0.,0.,1.]}).named("margin");
        let out = compile_circuit(&fixed, &registry, &geom).unwrap();
        let slot = &out.manifest.permanent_static[&layer][0];
        let saturated = slot.eval_delta_h(on.row(0)).unwrap()[3];
        let half = slot.eval_delta_h(on.row(1)).unwrap()[3];
        assert!((half / saturated - 0.5).abs() < 0.01);
        assert!(slot.eval_delta_h(on.row(2)).unwrap()[3].abs() < 1e-5);
        assert_eq!(slot.eval_delta_h(released.row(0)).unwrap(), [0.; 4]);
        let mut wrong = out.manifest.clone();
        wrong.bisimulation_receipt.as_mut().unwrap().margin_assists[0].slot_lo += 1;
        assert!(wrong.verify_schema_integrity().is_err());
        assert!(out
            .manifest
            .bisimulation_receipt
            .unwrap()
            .bisimulation_holds());
    }

    pub(super) fn test_rail() -> portia_arch::wire::RailConsumerWitness {
        use portia_arch::wire::{DarkReadoutClaim,OmegaDarkFrame,RailConsumerWitness};
        // The numerical envelope only consumes the rail axis; installed identity is
        // checked separately by the stock checkpoint binder.
        let substrate = portia_arch::wire::deployment::InstalledSubstrate {
            base_intermediate_size: 2,
            files: Default::default(),
            worker_tokenizer_sha256: String::new(),
            recurrent_host: None,
            sha256: String::new(),
        };
        RailConsumerWitness{guard: Default::default(), frame:OmegaDarkFrame{claim:DarkReadoutClaim::CheckedLowLeakage,
            rail:vec![1.,0.,0.,0.],wires:vec![]}, producer_slot_lo:2,probe_count:1,amplitude:1.,consumer_prefixes:vec![],baseline:substrate.clone(),request_sha256:String::new(),producer:substrate,capture_file:String::new(),capture_sha256:String::new()}
    }

    #[test]
    fn homogeneous_threshold_survives_rms_changes_and_requires_positive_held_out_rail() {
        let reference = test_rail();
        let envelope=MarginAssistCapture{fit_scale:None,homogeneous_rail:Some(Box::new(reference)),unit_bias_readout:vec![1.,0.,0.,0.],
            native_margin_readout:vec![0.,1.,0.,0.],commitment_readout:vec![0.,0.,1.,0.],target_margin:1.,saturation_deficit:1.};
        let rows=|name,input:&[[f64;4]]| StateMatrix::from_rows(name,&input.iter().map(|x|x.to_vec()).collect::<Vec<_>>()).unwrap();
        // Both deficient rows have native margin / rail = 1/2. Their
        // compensated commitment readings keep the saturated turn at four degrees.
        let on=rows("homogeneous pivots",&[[0.5,0.25,2.,0.],[2.,1.,0.5,0.],[2.,3.,0.5,0.]]);
        let off=rows("homogeneous holds",&[[0.5,0.25,0.,0.],[2.,3.,0.,0.]]);
        let residual=rows("physical residuals",&[[1.,0.,0.,0.];3]);
        let cap=RuleCaptureData::standard_positive(on.clone(),residual,off.clone(),Default::default());
        let axis=[0.,0.,0.,1.];
        let angle=4.0_f64.to_radians();
        let (entry,audit,_)=envelope.compile(&cap,&off,None,&axis,angle,8,0).unwrap();
        assert_eq!((audit.deficient_pivots,audit.clear_pivots),(2,1));
        assert!((entry.eval_delta_h(on.row(0)).unwrap()[3]-entry.eval_delta_h(on.row(1)).unwrap()[3]).abs()<1e-3);
        assert!(envelope.audit(8,&on,&cap.pos_residuals,&rows("missing rail",&[[0.,0.,0.,0.]]),None,&axis,angle,angle.tan(),|x|entry.eval_delta_h(x)).is_err());
    }

}
