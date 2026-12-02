//! Model geometry, [`CaptureRegistry`], & [`CompiledCircuit`] (`lowering::tables`).

pub use crate::lowering::captures::{
    AxisCapture, CaptureStageProvenance, KeySpanCapture, LocusCapture, RuleCaptureData,
};

use crate::concolic::ConcolicDiodeLens;
use crate::discovery::gqa_bus::GqaPointerLayer;
use crate::discovery::DownstreamSwigluBlock;
use crate::error::V2CompilerError;
use crate::ir::regalloc::{AllocatedCoalescedGroup, AllocatedWireLeaf};
use crate::ir::{Axis, EpistemicBridgeAudit, KeySpanLocus, Locus, TriggerHandle};
use crate::numerics::subspace::OrthonormalSubspace;
use crate::solvers::swiglu::ternary::CursorPolarity;
use crate::solvers::deltanet::control::DeltaNetControlAudit;
use crate::solvers::deltanet::scrub::DeltaNetGateLayer;
use crate::solvers::mlp::control::ReflexClampAudit;
use crate::wire::WireCartridgeManifestJson;
use portia_core::LayerIndex;
use std::collections::{BTreeMap, BTreeSet};

/// Linker table binding `(TriggerHandle, LayerIndex) -> RuleCaptureData` and `(KeySpanLocus, GQA) -> KeySpanCapture`.
#[derive(Debug, Clone, Default)]
pub struct CaptureRegistry {
    pub(crate) payload_margins: super::staged::online::margin::payload::MeasuredPayloadMargins,
    pub(crate) observed_margins:BTreeMap<usize,super::staged::online::margin::NativeMarginTrace>,
    pub(crate) expected_headwind: BTreeMap<(TriggerHandle, LayerIndex), crate::solvers::mlp::headwind::HeadwindEvidence>,
    pub(crate) measured_directions: BTreeMap<(String, LayerIndex), Vec<f64>>,
    pub(crate) checked_margin_rails: BTreeSet<(TriggerHandle, LayerIndex)>,
    pub(crate) headwind: BTreeMap<(TriggerHandle, LayerIndex), crate::solvers::mlp::headwind::HeadwindCapture>,
    pub(crate) margin_assists:
        BTreeMap<(TriggerHandle, LayerIndex), crate::solvers::mlp::margin::MarginAssistCapture>,
    pub placement: Option<crate::wire::placement::PlacementMeasurements>,
    /// Allocation already chosen by an upstream domain adapter, verified against the compiled physical groups.
    pub selected_placement: Option<crate::ir::PlacementProfileReceipt>,
    pin_receivers: BTreeMap<super::PinReceiver, crate::numerics::StateMatrix>,
    negative_native_residuals: BTreeMap<(TriggerHandle, LayerIndex), crate::numerics::StateMatrix>,
    fibers: BTreeMap<(TriggerHandle, LayerIndex), RuleCaptureData>,
    layers_by_trigger: BTreeMap<TriggerHandle, BTreeSet<usize>>,
    key_spans: BTreeMap<(KeySpanLocus, LayerIndex), KeySpanCapture>,
}

impl CaptureRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // Stage calibration is transactional. Captured world matrices can be large
    // and are immutable throughout this operation.
    pub fn calibration_operands(&self) -> Self {
        Self {
            expected_headwind: self.expected_headwind.clone(),
            checked_margin_rails: self.checked_margin_rails.clone(),
            measured_directions: self.measured_directions.clone(),
            margin_assists: self.margin_assists.clone(),
            ..Self::default()
        }
    }

    pub fn accept_calibration_operands(&mut self, calibrated: Self) {
        self.expected_headwind = calibrated.expected_headwind;
        self.checked_margin_rails = calibrated.checked_margin_rails;
        self.measured_directions = calibrated.measured_directions;
        self.margin_assists = calibrated.margin_assists;
    }

    /// Bind one direction from the measured activation archive at this allocated leaf.
    /// Distinct leaves may share a trigger and still have distinct motor readouts.
    pub fn bind_target_direction(&mut self, label: &str, layer: LayerIndex, row: Vec<f64>) -> Result<(), V2CompilerError> {
        let key = (label.to_owned(), layer);
        if row.is_empty() || row.iter().any(|v| !v.is_finite()) || crate::numerics::normalize_unit_vec(&row).is_none() {
            return Err(V2CompilerError::WireIntegrity(format!("invalid physical direction for {label} at {layer}")));
        }
        if self.measured_directions.get(&key).is_some_and(|v| v != &row) {
            return Err(V2CompilerError::WireIntegrity(format!("conflicting physical directions for {label} at {layer}")));
        }
        self.measured_directions.insert(key, row);
        Ok(())
    }

    pub(crate) fn target_direction<'a>(&'a self, label: &str, layer: LayerIndex, declared: &'a [f64], width: usize) -> Result<&'a [f64], V2CompilerError> {
        let physical = self.measured_directions.get(&(label.to_owned(), layer));
        let direction = match (declared.is_empty(), physical) {
            (true, Some(row)) => row.as_slice(),
            (false, None) => declared,
            (false, Some(row)) if row == declared => declared,
            _ => return Err(V2CompilerError::WireIntegrity(format!("missing or inconsistent measured target for {label} at {layer}"))),
        };
        if direction.len() != width || direction.iter().any(|x| !x.is_finite()) {
            return Err(V2CompilerError::WireIntegrity(format!("invalid target dimension or value for {label} at {layer}")));
        }
        Ok(direction)
    }

    pub fn bind_headwind(&mut self, trigger: TriggerHandle, layer: LayerIndex, capture: crate::solvers::mlp::headwind::HeadwindCapture) -> &mut Self {
        self.headwind.insert((trigger, layer), capture);
        self
    }

    pub fn bind_margin_assist(
        &mut self,
        trigger: TriggerHandle,
        layer: LayerIndex,
        envelope: crate::solvers::mlp::margin::MarginAssistCapture,
    ) -> &mut Self {
        self.checked_margin_rails.remove(&(trigger, layer));
        self.margin_assists.insert((trigger, layer), envelope);
        self
    }

    /// Bind the actual installed native rail, then confirm the readout at this
    /// exact pre-MLP consumer. An inline affine readout is sufficient only for
    /// explicitly calibrated programs which make no installed-rail claim.
    pub fn bind_installed_margin_assist(&mut self, trigger: TriggerHandle, layer: LayerIndex, envelope: crate::solvers::mlp::margin::MarginAssistCapture, checkpoint: &std::path::Path) -> Result<(), V2CompilerError> {
        let witness=envelope.homogeneous_rail.as_ref().ok_or_else(||V2CompilerError::WireIntegrity("missing homogeneous rail witness".into()))?;
        let reader=Self::installed_margin_reader(checkpoint,layer,witness)?;
        self.bind_verified_margin(trigger,layer,envelope,&reader)
    }

    pub(crate) fn fit_installed_margin(&mut self, trigger:TriggerHandle, layer:LayerIndex, checkpoint:&std::path::Path, rail:&portia_arch::wire::RailConsumerWitness, rows:&crate::solvers::mlp::margin::observed::MarginRows<'_>) -> Result<(),V2CompilerError> {
        let reader=Self::installed_margin_reader(checkpoint,layer,rail)?;
        let envelope=if let Some(frozen)=self.margin_assists.get(&(trigger,layer)) {
            if frozen.homogeneous_rail.as_deref()!=Some(rail) {return Err(V2CompilerError::WireIntegrity("counterfactual substituted another margin rail".into()));}
            rows.verify(frozen)?;
            frozen.clone()
        } else {
            rows.fit(rail,reader.iter().copied().map(f64::from).collect())?
        };
        self.bind_verified_margin(trigger,layer,envelope,&reader)
    }

    fn bind_verified_margin(&mut self,trigger:TriggerHandle,layer:LayerIndex,envelope:crate::solvers::mlp::margin::MarginAssistCapture,reader:&[f32])->Result<(),V2CompilerError> {
        if reader.len()!=envelope.unit_bias_readout.len() || reader.iter().zip(&envelope.unit_bias_readout).any(|(&actual,&given)|f64::from(actual)!=given) {
            return Err(V2CompilerError::WireIntegrity("margin readout differs from the installed gain-compensated rail at its pre-MLP consumer".into()));
        }
        self.bind_margin_assist(trigger,layer,envelope);
        self.checked_margin_rails.insert((trigger,layer));
        Ok(())
    }

    pub(crate) fn installed_margin_reader(checkpoint:&std::path::Path,layer:LayerIndex,witness:&portia_arch::wire::RailConsumerWitness)->Result<Vec<f32>,V2CompilerError> {
        if !witness.guard.admits(None) {return Err(V2CompilerError::WireIntegrity("a margin rail requires whole-model disarmed output evidence".into()));}
        crate::export_safetensors::check_consumer_window(checkpoint,layer.get()).map_err(|err|V2CompilerError::WireIntegrity(err.to_string()))?;
        crate::export_safetensors::verify_installed_rail_producer(checkpoint,witness).map_err(|err|V2CompilerError::WireIntegrity(format!("installed margin rail: {err:#}")))?;
        if layer.get()==0 {return Err(V2CompilerError::WireIntegrity("pre-MLP margin reader must follow the native rail producer".into()));}
        let (shape,gamma)=crate::numerics::checkpoint::io::load_safetensor_f64(checkpoint,&format!("model.layers.{}.post_attention_layernorm.weight",layer.get()))?;
        if shape != [witness.frame.rail.len()] {return Err(V2CompilerError::WireIntegrity("margin rail consumer norm width disagrees with frame".into()));}
        let reader=witness.frame.rail_reader(&gamma.iter().map(|&g|g as f32).collect::<Vec<_>>())?;
        Ok(reader)
    }

    pub(crate) fn bind_model_margin_assist(&mut self, trigger:TriggerHandle, layer:LayerIndex, envelope:crate::solvers::mlp::margin::MarginAssistCapture, family:Option<&str>) -> Result<(),V2CompilerError> {
        if envelope.homogeneous_rail.is_none(){self.bind_margin_assist(trigger,layer,envelope);return Ok(());}
        let dir=family.and_then(|f|portia_arch::hf_cache::resolve_cached_snapshot_with(f,|dir|dir.join("config.json").is_file())).ok_or_else(||V2CompilerError::WireIntegrity("an installed homogeneous rail requires the local checkpoint".into()))?;
        self.bind_installed_margin_assist(trigger,layer,envelope,&dir)
    }

    pub(crate) fn checked_margin_rail(&self, trigger:TriggerHandle,layer:LayerIndex)->bool {self.checked_margin_rails.contains(&(trigger,layer))}

    pub fn bind_locus(&mut self, locus: Locus, capture: LocusCapture) -> &mut Self {
        let n = capture.on_cursor_pre_mlp.nrows();
        let data = RuleCaptureData {
            on_cursor_pre_mlp: capture.on_cursor_pre_mlp,
            polarities: vec![CursorPolarity::PlusOne; n],
            pos_residuals: capture.pos_residuals,
            off_cursor_pre_mlp: capture.off_cursor_pre_mlp,
            q_preserve_gate: capture.q_preserve_gate,
            solver_config: capture.solver_config,
            stage_provenance: capture.stage_provenance,
        };
        self.insert(locus.into(), capture.layer, data);
        self
    }

    pub fn bind_axis(&mut self, axis: Axis, capture: AxisCapture) -> &mut Self {
        let data = RuleCaptureData {
            on_cursor_pre_mlp: capture.on_cursor_pre_mlp,
            polarities: capture.polarities,
            pos_residuals: capture.pos_residuals,
            off_cursor_pre_mlp: capture.off_cursor_pre_mlp,
            q_preserve_gate: capture.q_preserve_gate,
            solver_config: capture.solver_config,
            stage_provenance: capture.stage_provenance,
        };
        self.insert(axis.into(), capture.layer, data);
        self
    }

    pub fn bind_pin_receiver(&mut self, receiver: super::PinReceiver, rows: crate::numerics::StateMatrix) -> &mut Self {
        self.pin_receivers.insert(receiver, rows);
        self
    }

    pub fn pin_receiver(&self, receiver: super::PinReceiver) -> Result<&crate::numerics::StateMatrix, V2CompilerError> {
        self.pin_receivers.get(&receiver).ok_or_else(|| V2CompilerError::WireIntegrity(format!("missing native {:?} capture at layer {} for {}", receiver.port, receiver.layer, receiver.locus)))
    }

    /// Raw residual stream captured at the same negative cursors as the normalized MLP inputs.
    pub fn bind_off_residuals(&mut self, trigger: TriggerHandle, layer: LayerIndex, rows: crate::numerics::StateMatrix) -> &mut Self {
        self.negative_native_residuals.insert((trigger, layer), rows);
        self
    }

    pub fn off_residuals(&self, trigger: TriggerHandle, layer: LayerIndex) -> Result<&crate::numerics::StateMatrix, V2CompilerError> {
        self.negative_native_residuals.get(&(trigger, layer)).ok_or_else(|| V2CompilerError::WireIntegrity(format!("missing measured negative native residuals for {trigger} at {layer}")))
    }

    pub fn bind_key_span(&mut self, key_span: KeySpanLocus, capture: KeySpanCapture) -> &mut Self {
        self.key_spans
            .insert((key_span, capture.gqa_layer), capture);
        self
    }

    pub fn bind_locus_slice(
        &mut self,
        locus: Locus,
        layer: LayerIndex,
        data: RuleCaptureData,
    ) -> &mut Self {
        self.bind_locus(locus, data.at_layer_locus(layer))
    }

    pub fn bind_axis_slice(
        &mut self,
        axis: Axis,
        layer: LayerIndex,
        data: RuleCaptureData,
    ) -> Result<&mut Self, V2CompilerError> {
        let cap = data.at_layer_axis(layer)?;
        Ok(self.bind_axis(axis, cap))
    }

    fn insert(&mut self, trigger: TriggerHandle, layer: LayerIndex, data: RuleCaptureData) {
        self.fibers.insert((trigger, layer), data);
        self.layers_by_trigger
            .entry(trigger)
            .or_default()
            .insert(layer.get());
    }

    pub fn resolve(
        &self,
        trigger: TriggerHandle,
        layer: LayerIndex,
    ) -> Result<&RuleCaptureData, V2CompilerError> {
        if let Some(cap) = self.fibers.get(&(trigger, layer)) {
            return Ok(cap);
        }
        if let Some(bound) = self.layers_by_trigger.get(&trigger) {
            return Err(V2CompilerError::WrongLayerCapture {
                trigger: trigger.to_string(),
                requested_layer: layer.get(),
                bound_layers: bound.iter().copied().collect(),
            });
        }
        Err(V2CompilerError::UnlinkedTrigger {
            trigger: trigger.to_string(),
            layer: layer.get(),
        })
    }

    pub fn resolve_key_span(
        &self,
        key_span: KeySpanLocus,
        gqa_layer: LayerIndex,
    ) -> Result<&KeySpanCapture, V2CompilerError> {
        self.key_spans
            .get(&(key_span, gqa_layer))
            .ok_or_else(|| V2CompilerError::UnlinkedKeySpan {
                key_span: key_span.to_string(),
                gqa_layer: gqa_layer.get(),
            })
    }
}

/// Model hardware geometry tables provided to `compile_circuit`.
#[derive(Debug, Clone, Default)]
pub struct ModelGeometryTables {
    pub model_id: String,
    pub base_intermediate_size: usize,
    pub widened_slot_capacity: usize,
    pub w_u_top_basis: Option<OrthonormalSubspace>,
    pub downstream_mlps: BTreeMap<usize, DownstreamSwigluBlock>,
    pub gqa_layers: BTreeMap<usize, GqaPointerLayer>,
    pub deltanet_layers: BTreeMap<usize, DeltaNetGateLayer>,
}

/// Complete compiled `v2` output carrying the wire manifest, coalesced groups, audits, & lenses.
#[derive(Debug, Clone)]
pub struct CompiledProgramV2 {
    /// Measured predecessor and co-active bank replays. Empty for offline compilation without replay.
    pub stage_interference: Option<super::StageInterferenceReport>,
    pub allocated: Vec<AllocatedWireLeaf>,
    pub coalesced_groups: Vec<AllocatedCoalescedGroup>,
    pub epistemic_bridges: Vec<EpistemicBridgeAudit>,
    pub deltanet_controls: Vec<DeltaNetControlAudit>,
    pub reflex_clamps: Vec<ReflexClampAudit>,
    pub manifest: WireCartridgeManifestJson,
    pub concolic_lenses: BTreeMap<String, ConcolicDiodeLens>,
    /// Post-discovery unit target directions (`unit_omega`) indexed by leaf/group label.
    pub resolved_target_dirs: BTreeMap<String, Vec<f64>>,
}

pub type CompiledCircuit = CompiledProgramV2;
