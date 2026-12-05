//! Portable, hash-bound fitter observations. Matrix ordinals refer to the Rust-emitted
//! receiver input list; token histories are interned once for a multi-stage archive.
mod numerical;
pub use numerical::FrozenNumerical;
use super::verify::{measure_stage, measure_stage_interference, CapturedStageInputs};
use super::HeadwindGuard;
use super::{CaptureHistory, InputHistories, ReceiverInput, StageInterferenceReport, StageReplay};
use crate::error::V2CompilerError;
use crate::ir::regalloc::RegisterAllocationPlan;
use crate::ir::{
    bind_and_verify_activation_sidecar, CaptureStageSpec, Circuit, SidecarBindingReceipt,
    TriggerHandle,
};
use crate::lowering::{CaptureRegistry, KeySpanCapture, RuleCaptureData};
use crate::numerics::StateMatrix;
use crate::solvers::mlp::headwind::HeadwindEvidence;
use crate::solvers::swiglu::polarity::CursorPolarity;
use crate::wire::WireCartridgeManifestJson;
use portia_core::provenance::is_valid_sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageEvidenceArchive {
    /// Explicit Rapid diagnostic request, independently replayed against the original allocation.
    #[serde(default, skip_serializing_if = "crate::cartridge_compile::gpu_fit::FitSelection::is_empty")]
    pub selection: crate::cartridge_compile::gpu_fit::FitSelection,
    /// Original online fit order. Each batch binds the exact fitted executable before the next capture.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fit_batches: Vec<FrozenFitBatch>,
    /// Combined executable observed by the traversal that issued these batches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen_executable_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_groups: Option<BTreeSet<usize>>,
    pub plan_sha256: String,
    pub checkpoint_config_sha256: String,
    pub allocation_sha256: String,
    pub histories: Vec<CaptureHistory>,
    pub stages: Vec<ArchivedStage>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenFitBatch {
    pub receiver_groups: BTreeSet<usize>,
    pub executable_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchivedStage {
    pub receiver_groups: BTreeSet<usize>,
    pub predecessor: ArchivedStagePass,
    pub deployed: Option<ArchivedStagePass>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchivedStagePass {
    /// Pair-specific positive pivot ordinals for each correction receiver.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub payload_margins: BTreeMap<usize, Vec<super::online::margin::PayloadMarginReadout>>,
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub observed_margins:BTreeMap<usize,super::online::margin::NativeContrast>,
    /// Receiver ordinal whose physical rows supplied this leaf's next-token margins.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub margin_receivers: BTreeMap<usize, usize>,
    /// Joint key/query measurements made under this exact physical ancestor projection.
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub relational: BTreeMap<String,super::online::relational::RelationalObservation>,
    pub executable_sha256: Option<String>,
    pub sidecar: SidecarBindingReceipt,
    /// In CaptureStageSpec::receiver_inputs order, as emitted in the physical fit request.
    pub inputs: Vec<ArchivedReceiverRows>,
    /// Per-leaf scalar parameters and installed homogeneous-rail evidence. Vector ports are sidecar rows.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub margin_calibration: BTreeMap<usize, serde_json::Value>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchivedReceiverRows {
    pub tensor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<(portia_core::LayerIndex, super::online::StageForwardHook)>,
    pub history_indices: Vec<usize>,
    /// Required for the on-cursor matrix of a bipolar axis. A unipolar locus is positive by construction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub polarities: Vec<CursorPolarity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headwind: Option<HeadwindEvidence>,
}

fn invalid(detail: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(detail.into())
}

impl ArchivedStagePass {
    /// Record the callback's measured receiver tensors, using the same order and token histories
    /// as the physical verifier. Content-addressed sidecars can be reused across resumed captures.
    pub fn record(
        stage: &CaptureStageSpec,
        allocation: &RegisterAllocationPlan,
        registry: &CaptureRegistry,
        replay: &StageReplay,
        histories: &mut Vec<CaptureHistory>,
        directory: &Path,
    ) -> Result<Self, V2CompilerError> {
        use crate::numerics::activation_sidecar::{
            activation_sidecar_digests, write_f64_sidecar_views, SidecarRows,
        };

        let order = stage.receiver_inputs(allocation);
        let origins: BTreeMap<_, _> = replay
            .histories
            .iter()
            .map(|r| (r.input, &r.rows))
            .collect();
        if order.len() != origins.len() || origins.len() != replay.histories.len() {
            return Err(invalid(
                "capture histories do not cover exactly the allocated receiver inputs",
            ));
        }
        let mut interned: BTreeMap<_, _> =
            histories.iter().enumerate().map(|(i, h)| (h, i)).collect();
        let mut added = Vec::new();
        let mut views = BTreeMap::new();
        let mut inputs = Vec::new();
        for (index, key) in order.iter().copied().enumerate() {
            let rows = origins
                .get(&key)
                .ok_or_else(|| invalid("missing receiver history for capture"))?;
            let matrix = key.matrix(registry)?;
            if rows.len() != matrix.nrows() {
                return Err(invalid("wrong number of capture histories"));
            }
            let mut history_indices = Vec::with_capacity(rows.len());
            for h in *rows {
                let i = *interned.entry(h).or_insert_with(|| {
                    let i = histories.len() + added.len();
                    added.push(h);
                    i
                });
                history_indices.push(i);
            }
            let tensor = format!("receiver.{index}");
            views.insert(tensor.clone(), SidecarRows::Matrix(matrix));
            let polarities = match key {
                ReceiverInput::On(TriggerHandle::Axis(a), layer) => {
                    registry.resolve(a.into(), layer)?.polarities.clone()
                }
                _ => Vec::new(),
            };
            inputs.push(ArchivedReceiverRows {
                tensor,
                site: Some(key.forward_site()),
                history_indices,
                polarities,
                headwind: match key {
                    ReceiverInput::HeadwindGuard(t, l, HeadwindGuard::Failed) => {
                        Some(registry.headwind[&(t, l)].provenance.clone())
                    }
                    _ => None,
                },
            });
        }
        let calibration = super::calibration::Calibration::read(stage, allocation, registry)?;
        for (name, row) in &calibration.rows {
            views.insert(name.clone(), SidecarRows::Single(row));
        }
        let mut observed_margins=BTreeMap::new();
        let mut margin_receivers = BTreeMap::new();
        for (&i,trace) in &registry.observed_margins {
            margin_receivers.insert(i, super::online::margin::pivot_receiver(&order, allocation, i)?);
            observed_margins.insert(i,trace.contrast.clone());
            views.insert(super::online::margin::NativeMarginTrace::tensor_name(i),SidecarRows::Single(&trace.logits));
        }
        let payload_margins = super::online::margin::payload::archive(&registry.payload_margins, &mut views);
        for &leaf in payload_margins.keys() {
            margin_receivers.insert(leaf, super::online::margin::pivot_receiver(&order, allocation, leaf)?);
        }
        let temporary =
            tempfile::NamedTempFile::new_in(directory).map_err(|e| invalid(e.to_string()))?;
        let logical = write_f64_sidecar_views(temporary.path(), &views)?;
        let digests = activation_sidecar_digests(temporary.path())?;
        if digests.logical_sha256 != logical {
            return Err(invalid("stage writer produced inconsistent logical digest"));
        }
        let name = format!("stage-{}.safetensors", digests.bytes_sha256);
        let target = directory.join(&name);
        if let Err(e) = temporary.persist_noclobber(&target) {
            if e.error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(invalid(e.error.to_string()));
            }
            if activation_sidecar_digests(&target)?.bytes_sha256 != digests.bytes_sha256 {
                return Err(invalid(
                    "existing stage capture differs from its content address",
                ));
            }
        }
        histories.extend(added.into_iter().cloned());
        Ok(Self {
            payload_margins,
            observed_margins,
            margin_receivers,
            relational: Default::default(),
            executable_sha256: replay.executable_sha256.clone(),
            sidecar: SidecarBindingReceipt {
                sidecar_rel_path: name,
                raw_safetensors_sha256: digests.bytes_sha256,
                logical_capture_sha256: logical,
            },
            inputs,
            margin_calibration: calibration.margins,
        })
    }

    fn hydrate(
        &self,
        stage: &CaptureStageSpec,
        allocation: &RegisterAllocationPlan,
        tapes: &[CaptureHistory],
        dir: &Path,
        pass:super::StagePass,
    ) -> Result<(CaptureRegistry, StageReplay), V2CompilerError> {
        let path = Path::new(&self.sidecar.sidecar_rel_path);
        if !path.components().all(|c| matches!(c, Component::Normal(_)))
            || !is_valid_sha256_hex(&self.sidecar.raw_safetensors_sha256)
            || !is_valid_sha256_hex(&self.sidecar.logical_capture_sha256)
        {
            return Err(invalid("invalid physical capture sidecar binding"));
        }
        let file = dir
            .join(path)
            .canonicalize()
            .map_err(|e| invalid(e.to_string()))?;
        if !file.starts_with(dir) {
            return Err(invalid("stage capture sidecar outside archive directory"));
        }
        let (_, tensors) = bind_and_verify_activation_sidecar(
            &file,
            Some(&self.sidecar.raw_safetensors_sha256),
            Some(&self.sidecar.logical_capture_sha256),
        )?;
        self.registry_from_tensors(stage, allocation, tapes, tensors, None,pass)
    }

    pub(super) fn registry_from_tensors(
        &self,
        stage: &CaptureStageSpec,
        allocation: &RegisterAllocationPlan,
        tapes: &[CaptureHistory],
        mut tensors: BTreeMap<String, Vec<Vec<f64>>>,
        online: Option<&mut super::online::StageCalibrationBinder<'_>>,
        pass:super::StagePass,
    ) -> Result<(CaptureRegistry, StageReplay), V2CompilerError> {
        let order = stage.receiver_inputs(allocation);
        if order.len() != self.inputs.len() {
            return Err(invalid(
                "stage sidecar does not exactly cover receiver matrices",
            ));
        }
        for (&leaf, &receiver) in &self.margin_receivers {
            if !(self.observed_margins.contains_key(&leaf) || self.payload_margins.contains_key(&leaf))
                || receiver != super::online::margin::pivot_receiver(&order, allocation, leaf)?
            {
                return Err(invalid("archived margin receiver differs from its allocated pivot"));
            }
        }
        let mut matrices = BTreeMap::new();
        let mut polarity = BTreeMap::new();
        let mut headwind = BTreeMap::new();
        let mut pins = Vec::new();
        let mut histories = Vec::new();
        for (key, entry) in order.into_iter().zip(&self.inputs) {
            if entry.site.is_some_and(|site| site != key.forward_site()) {
                return Err(invalid("archived receiver hook differs from its allocated site"));
            }
            let values = tensors.remove(&entry.tensor).ok_or_else(|| {
                invalid(format!("absent or duplicate stage tensor {}", entry.tensor))
            })?;
            let m = StateMatrix::from_rows("stage capture sidecar", &values)?;
            if m.nrows() != entry.history_indices.len() {
                return Err(invalid(
                    "stage tensor row count disagrees with token histories",
                ));
            }
            match key {
                ReceiverInput::On(TriggerHandle::Axis(_), _)
                    if entry.polarities.len() == m.nrows() =>
                {
                    polarity.insert(key, entry.polarities.clone());
                }
                ReceiverInput::On(TriggerHandle::Axis(_), _) => {
                    return Err(invalid(
                        "physical axis capture lacks its signed row polarities",
                    ))
                }
                _ if !entry.polarities.is_empty() => {
                    return Err(invalid(
                        "unexpected polarity labels on physical receiver input",
                    ))
                }
                _ => (),
            }
            match (key, &entry.headwind) {
                (ReceiverInput::HeadwindGuard(t, l, HeadwindGuard::Failed), Some(source)) => {
                    headwind.insert((t, l), source.clone());
                }
                (ReceiverInput::HeadwindGuard(_, _, HeadwindGuard::Failed), None)
                    if online.is_some() => {}
                (ReceiverInput::HeadwindGuard(_, _, HeadwindGuard::Failed), None)
                | (_, Some(_)) => {
                    return Err(invalid("missing or misplaced headwind source binding"))
                }
                (ReceiverInput::Pin(p), None) => pins.push(p),
                _ => (),
            }
            matrices.insert(key, m);
            let rows = entry
                .history_indices
                .iter()
                .map(|&i| {
                    tapes
                        .get(i)
                        .cloned()
                        .ok_or_else(|| invalid("unregistered stage history"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            histories.push(InputHistories { input: key, rows });
        }
        let mut data = CaptureRegistry::new();
        let mut pop = |key| {
            matrices
                .remove(&key)
                .ok_or_else(|| invalid("incomplete physical receiver inputs"))
        };
        let required: BTreeSet<_> = stage
            .triggers
            .iter()
            .copied()
            .chain(
                stage
                    .benign_contrasts
                    .iter()
                    .map(|&(l, layer)| (l.into(), layer)),
            )
            .collect();
        for (trig, layer) in required {
            let key = ReceiverInput::On(trig, layer);
            let on_mat = pop(key)?;
            let res_mat = pop(ReceiverInput::Residual(trig, layer))?;
            let off_mat = pop(ReceiverInput::Off(trig, layer))?;
            let d_stage = on_mat.hidden_dim();
            let solver_cfg = crate::solvers::V2SolverConfig::for_mount_policy(
                stage.mount,
                d_stage,
                on_mat.nrows(),
                off_mat.nrows(),
            );
            let q_preserve = matches!(stage.mount, portia_core::MountPolicy::DynamicBank(_))
                .then(|| {
                    crate::solvers::conic::scale::build_continuation_preserve_gate(
                        &on_mat,
                        &off_mat,
                        (d_stage / 8).clamp(1, 16),
                    )
                })
                .transpose()?
                .flatten();
            let mut fiber = RuleCaptureData::standard_positive(
                on_mat,
                res_mat,
                off_mat,
                solver_cfg,
            );
            fiber.q_preserve_gate = q_preserve;
            data.bind_off_residuals(trig, layer, pop(ReceiverInput::OffResidual(trig, layer))?);
            match trig {
                TriggerHandle::Axis(a) => {
                    fiber.polarities = polarity
                        .remove(&key)
                        .ok_or_else(|| invalid("missing axis polarities"))?;
                    data.bind_axis_slice(a, layer, fiber)?;
                }
                TriggerHandle::Locus(l) => {
                    data.bind_locus_slice(l, layer, fiber);
                }
            }
        }
        for (key, source) in headwind {
            let guard = |kind| ReceiverInput::HeadwindGuard(key.0, key.1, kind);
            let capture = source.bind_rows(
                pop(guard(HeadwindGuard::Failed))?,
                pop(guard(HeadwindGuard::Passed))?,
                pop(guard(HeadwindGuard::Background))?,
            )?;
            data.bind_headwind(key.0, key.1, capture);
        }
        for receiver in pins {
            data.bind_pin_receiver(receiver, pop(ReceiverInput::Pin(receiver))?);
        }
        for &(key, win) in &stage.key_spans {
            let layer = win.target_gqa();
            data.bind_key_span(
                key,
                KeySpanCapture::try_new(
                    layer,
                    pop(ReceiverInput::NaturalKey(key, layer))?,
                    pop(ReceiverInput::BackgroundKey(key, layer))?,
                )?,
            );
        }
        data.payload_margins = super::online::margin::payload::restore(stage, allocation, &histories, &self.payload_margins, &mut tensors)?;
        super::online::margin::restore(&mut data,stage,allocation,&histories,&self.observed_margins,&mut tensors,pass)?;
        if let Some(bind) = online {
            if !tensors.is_empty() {
                return Err(invalid("unrequested tensors from physical stage worker"));
            }
            bind(&mut data, &histories)?;
            use crate::solvers::mlp::headwind::HeadwindWorldRow as W;
            for &id in &stage.receiver_groups {
                let group = &allocation.coalesced_groups[id];
                let leaf = &allocation.allocated_wires[group.member_wire_indices[0]];
                let crate::ir::Organ::DampHeadwind {
                    passed_twin,
                    wrong_minus_right,
                    ..
                } = leaf.wire.organ()
                else {
                    continue;
                };
                let t = group.trigger;
                let l = portia_core::LayerIndex::new(group.host_mlp_layer);
                let cap = data.resolve(t, l)?;
                let axis = data.target_direction(
                    &leaf.label,
                    l,
                    wrong_minus_right,
                    cap.on_cursor_pre_mlp.hidden_dim(),
                )?;
                let labels = |key, matrix: &StateMatrix| -> Result<Vec<W>, V2CompilerError> {
                    let h = histories
                        .iter()
                        .find(|h| h.input == key)
                        .ok_or_else(|| invalid("missing live headwind history"))?;
                    Ok(h.rows
                        .iter()
                        .enumerate()
                        .map(|(i, r)| W::measure(r.world_id.clone(), matrix.row(i)))
                        .collect())
                };
                let guard = |r| ReceiverInput::HeadwindGuard(t, l, r);
                let failed = pop(guard(HeadwindGuard::Failed))?;
                let passed = pop(guard(HeadwindGuard::Passed))?;
                let background = pop(guard(HeadwindGuard::Background))?;
                let source = HeadwindEvidence {
                    wrong_minus_right_sha256: W::digest(axis),
                    fit_failed: labels(ReceiverInput::On(t, l), &cap.on_cursor_pre_mlp)?,
                    fit_passed: labels(
                        ReceiverInput::On((*passed_twin).into(), l),
                        &data.resolve((*passed_twin).into(), l)?.on_cursor_pre_mlp,
                    )?,
                    fit_background: labels(ReceiverInput::Off(t, l), &cap.off_cursor_pre_mlp)?,
                    guard_failed: labels(guard(HeadwindGuard::Failed), &failed)?,
                    guard_passed: labels(guard(HeadwindGuard::Passed), &passed)?,
                    guard_background: labels(guard(HeadwindGuard::Background), &background)?,
                };
                data.bind_headwind(t, l, source.bind_rows(failed, passed, background)?);
            }
        } else {
            super::calibration::Calibration::restore(
                stage,
                allocation,
                &mut data,
                tensors,
                self.margin_calibration.clone(),
            )?;
        }
        for (&index,trace) in &data.observed_margins {
            let w=&allocation.allocated_wires[index];
            let key=(w.wire.trigger(), portia_core::LayerIndex::new(w.host_mlp_layer));
            trace.rows(data.resolve(key.0,key.1)?)?.verify(data.margin_assists.get(&key).ok_or_else(||invalid("observed output margin has no fitted local readout"))?)?;
        }
        Ok((
            data,
            StageReplay {
                executable_sha256: self.executable_sha256.clone(),
                histories,
            },
        ))
    }
}

/// Operand pair at one measured physical precursor cursor. Indices address the archive's interned histories.
#[derive(Debug, Clone, PartialEq)]
pub struct StagedFitRow {
    pub world_id: String,
    pub pack: String,
    pub history_index: usize,
    pub fold: crate::cartridge_compile::gpu_fit::EvidenceFold,
    pub role: crate::cartridge_compile::gpu_fit::EvidenceRole,
    pub pre_mlp: Vec<f64>,
    pub residual: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StagedNativeRow {
    /// Index into the enclosing archive's complete world, pack, fold, role and token/bank history.
    pub history_index: usize,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StagedFitRows {
    pub on: Vec<StagedFitRow>,
    pub off: Vec<StagedFitRow>,
    pub native: BTreeMap<ReceiverInput, Vec<StagedNativeRow>>,
    pub measured_targets: BTreeMap<String, Vec<f64>>,
    pub margin: Option<crate::solvers::mlp::margin::MarginAssistCapture>,
    pub observed_margin: Option<super::online::margin::NativeContrast>,
}

impl StageEvidenceArchive {
    /// Recover the authenticated executable order across independently fitted stages.
    /// A legacy archive already encodes its single observed candidate's original order.
    pub(crate) fn frozen_candidate(
        &self,
        allocation: &RegisterAllocationPlan,
        candidate: &WireCartridgeManifestJson,
    ) -> Result<Option<WireCartridgeManifestJson>, V2CompilerError> {
        if self.fit_batches.is_empty() {
            if self.frozen_executable_sha256.is_some() {
                return Err(invalid("frozen executable has no fit batches"));
            }
            return Ok(None);
        }
        let actual: BTreeSet<_> = self.fit_batches.iter()
            .flat_map(|b| b.receiver_groups.iter().copied()).collect();
        let retained = self.retained_groups.clone()
            .unwrap_or_else(|| (0..allocation.coalesced_groups.len()).collect());
        if actual != retained {
            return Err(invalid("frozen fit batches differ from the admitted receiver groups"));
        }
        let frozen = super::verify::project_frozen_batches(candidate, allocation, &self.fit_batches)?;
        if self.frozen_executable_sha256.as_deref() != Some(frozen.physical_executable_sha256()?.as_str()) {
            return Err(invalid("fit batches differ from their frozen combined executable"));
        }
        Ok(Some(frozen))
    }


    fn bound_directory(
        &self,
        allocation: &RegisterAllocationPlan,
        base_dir: &Path,
        expected_plan_sha256: &str,
        expected_checkpoint_sha256: &str,
    ) -> Result<std::path::PathBuf, V2CompilerError> {
        if !is_valid_sha256_hex(expected_plan_sha256)
            || !is_valid_sha256_hex(expected_checkpoint_sha256)
            || self.plan_sha256 != expected_plan_sha256
            || self.checkpoint_config_sha256 != expected_checkpoint_sha256
            || self.allocation_sha256 != allocation.physical_sha256()?
        {
            return Err(invalid(
                "staged archive differs from the pinned plan, checkpoint or allocation",
            ));
        }
        let mut worlds = BTreeMap::new();
        for history in &self.histories {
            let origin = (history.pack.as_str(), history.fold);
            if worlds
                .insert(history.world_id.as_str(), origin)
                .is_some_and(|prior| prior != origin)
            {
                return Err(invalid("a stage world crosses physical folds or packs"));
            }
        }
        base_dir.canonicalize().map_err(|e| invalid(e.to_string()))
    }

    /// Reopen one checksummed physical observation on its original allocation. The caller
    /// checks its recorded executable against the independent mounted candidate during replay.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_observation(
        &self, circuit: &Circuit, allocation: &RegisterAllocationPlan, group_id: usize,
        pass: super::StagePass, base_dir: &Path, expected_plan_sha256: &str,
        expected_checkpoint_sha256: &str,
    ) -> Result<(super::StageObservation, CaptureStageSpec, &ArchivedStagePass), V2CompilerError> {
        let dir = self.bound_directory(
            allocation,
            base_dir,
            expected_plan_sha256,
            expected_checkpoint_sha256,
        )?;
        if crate::ir::regalloc::allocate_neural_registers(
            circuit,
            allocation.max_widened_slots_used,
        )? != *allocation
        {
            return Err(invalid(
                "fit source allocation differs from resolved circuit",
            ));
        }
        let plan = circuit.capture_plan_for_groups(self.retained_groups.as_ref())?;
        if plan.requires_binding {
            return Err(invalid("fit source uses unresolved physical stages"));
        }
        // Joint endpoint fits can acquire peers at different original stage ordinals. Their
        // physical predecessor closure must already be present in the canonical ordered tape.
        let mut seen = BTreeSet::new();
        let mut previous = None;
        for archived in &self.stages {
            let stage = plan
                .stages
                .iter()
                .find(|s| s.receiver_groups == archived.receiver_groups)
                .ok_or_else(|| invalid("fit source contains unregistered receiver groups"))?;
            if previous.is_some_and(|i| i >= stage.stage_index)
                || !stage.predecessor_groups.is_subset(&seen)
            {
                return Err(invalid(
                    "fit source contains duplicate, unordered, or uninstalled predecessors",
                ));
            }
            seen.extend(stage.receiver_groups.iter().copied());
            previous = Some(stage.stage_index);
        }
        let stage = plan
            .stages
            .iter()
            .find(|s| s.receiver_groups.contains(&group_id))
            .ok_or_else(|| invalid("unknown fit receiver group"))?;
        let archive = self
            .stages
            .iter()
            .find(|s| s.receiver_groups == stage.receiver_groups)
            .ok_or_else(|| invalid("fit source lacks this receiver's measured predecessor pass"))?;
        let arm = match pass {
            super::StagePass::Predecessors => &archive.predecessor,
            super::StagePass::Deployed => archive.deployed.as_ref().ok_or_else(|| invalid("missing deployed stage observation"))?,
        };
        let (registry, mut replay) = arm.hydrate(stage, allocation, &self.histories, &dir,pass)?;
        let deployed;
        let mounted = match pass {
            super::StagePass::Predecessors => &stage.predecessor_groups,
            super::StagePass::Deployed => {
                deployed = replay.deployed_groups(stage,allocation).into_iter()
                    .filter(|g| self.retained_groups.as_ref().is_none_or(|retained| retained.contains(g)))
                    .collect::<BTreeSet<_>>();
                if deployed == stage.predecessor_groups {
                    return Err(invalid("unexpected deployed observation with no additional mounted groups"));
                }
                &deployed
            }
        };
        if mounted.is_empty() != arm.executable_sha256.is_none()
            || arm.executable_sha256.as_deref().is_some_and(|s| !is_valid_sha256_hex(s)) {
            return Err(invalid("stage observation lacks its registered physical executable"));
        }
        replay.verify(
            arm.executable_sha256.as_deref(),
            &mounted
                .iter()
                .filter_map(|&g| match allocation.coalesced_groups[g].mount_policy {
                    portia_core::MountPolicy::DynamicBank(b) => Some(b),
                    portia_core::MountPolicy::PermanentStatic => None,
                })
                .collect(),
            stage,
            &registry,
            &plan.stages,
            allocation,
        )?;
        Ok((super::StageObservation { registry, replay }, stage.clone(), arm))
    }

    /// Read the same stage's isolated precursor operands used by the final physical interference check.
    /// Publication additionally verifies the precursor's executable digest against the fitted coefficients.
    pub fn predecessor_fit_rows(
        &self,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        group_id: usize,
        base_dir: &Path,
        expected_plan_sha256: &str,
        expected_checkpoint_sha256: &str,
    ) -> Result<StagedFitRows, V2CompilerError> {
        let (observation, stage, arm) = self.stage_observation(circuit, allocation, group_id,
            super::StagePass::Predecessors, base_dir, expected_plan_sha256, expected_checkpoint_sha256)?;
        let registry = observation.registry;
        let group = &allocation.coalesced_groups[group_id];
        let trigger = group.trigger;
        let layer = portia_core::LayerIndex::new(group.host_mlp_layer);
        let fiber = registry.resolve(trigger, layer)?;
        let order = stage.receiver_inputs(allocation);
        let indices = |k| {
            order
                .iter()
                .position(|a| *a == k)
                .map(|i| arm.inputs[i].history_indices.as_slice())
                .ok_or_else(|| invalid("missing fit source operand"))
        };
        let pair = |norm_key,
                    raw_key,
                    norm: &StateMatrix,
                    raw: &StateMatrix|
         -> Result<Vec<StagedFitRow>, V2CompilerError> {
            let histories = indices(norm_key)?;
            if histories != indices(raw_key)? || norm.hidden_dim() != raw.hidden_dim() {
                return Err(invalid(
                    "normalized and native fit operands refer to different physical rows or widths",
                ));
            }
            histories
                .iter()
                .enumerate()
                .map(|(i, &history_index)| {
                    let origin = &self.histories[history_index];
                    Ok(StagedFitRow {
                        world_id: origin.world_id.clone(),
                        pack: origin.pack.clone(),
                        history_index,
                        fold: origin.fold,
                        role: origin.role,
                        pre_mlp: norm.row(i).to_vec(),
                        residual: raw.row(i).to_vec(),
                    })
                })
                .collect()
        };
        let mut native = BTreeMap::new();
        for &key in &order {
            let applies = match key {
                ReceiverInput::Pin(p) => p.group == group_id,
                ReceiverInput::On(t,l) => l==layer && group.member_wire_indices.iter().any(|&i|
                    matches!(allocation.allocated_wires[i].wire.organ(),crate::ir::Organ::DampHeadwind{passed_twin,..} if TriggerHandle::from(*passed_twin)==t)),
                ReceiverInput::HeadwindGuard(t, l, _) => t == trigger && l == layer,
                _ => false,
            };
            if applies {
                let matrix = key.matrix(&registry)?;
                native.insert(
                    key,
                    indices(key)?
                        .iter()
                        .enumerate()
                        .map(|(i, &history_index)| StagedNativeRow {
                            history_index,
                            values: matrix.row(i).to_vec(),
                        })
                        .collect(),
                );
            }
        }
        Ok(StagedFitRows {
            native,
            measured_targets: group
                .member_wire_indices
                .iter()
                .filter_map(|&i| {
                    let label = &allocation.allocated_wires[i].label;
                    registry
                        .measured_directions
                        .get(&(label.clone(), layer))
                        .map(|v| (label.clone(), v.clone()))
                })
                .collect(),
            observed_margin: {
                let mut traces=group.member_wire_indices.iter().filter_map(|i|registry.observed_margins.get(i));
                let first=traces.next();
                if traces.next().is_some(){return Err(invalid("two fitted native margins share one group"));}
                if let Some(trace)=first {
                    let env=registry.margin_assists.get(&(group.trigger,layer)).ok_or_else(||invalid("native fit lacks a margin envelope"))?;
                    let rail=env.homogeneous_rail.as_deref().ok_or_else(||invalid("measured margin has no native rail"))?;
                    let fitted=trace.rows(fiber)?.fit(rail,env.unit_bias_readout.clone())?;
                    if !fitted.same_measured_readouts(env) {return Err(invalid("archived native margin is not the independent fit-fold solution"));}
                }
                first.map(|trace|trace.contrast.clone())
            },
            margin: registry
                .margin_assists
                .get(&(group.trigger, layer))
                .cloned(),
            on: pair(
                ReceiverInput::On(trigger, layer),
                ReceiverInput::Residual(trigger, layer),
                &fiber.on_cursor_pre_mlp,
                &fiber.pos_residuals,
            )?,
            off: pair(
                ReceiverInput::Off(trigger, layer),
                ReceiverInput::OffResidual(trigger, layer),
                &fiber.off_cursor_pre_mlp,
                registry.off_residuals(trigger, layer)?,
            )?,
        })
    }

    pub fn measure(
        &self,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        manifest: &WireCartridgeManifestJson,
        base_dir: &Path,
        expected_plan_sha256: &str,
        expected_checkpoint_sha256: &str,
    ) -> Result<StageInterferenceReport, V2CompilerError> {
        let base = self.bound_directory(
            allocation,
            base_dir,
            expected_plan_sha256,
            expected_checkpoint_sha256,
        )?;
        if let Some(frozen) = self.frozen_candidate(allocation, manifest)? {
            if frozen.physical_executable_sha256()? != manifest.physical_executable_sha256()? {
                return Err(invalid("candidate order differs from the measured fit batches"));
            }
        }
        measure_stage_interference(
            circuit,
            allocation,
            manifest,
            self.stages.len(),
            self.retained_groups.as_ref(),
            |stage, all, sha| {
                let index = all
                    .iter()
                    .position(|s| s.stage_index == stage.stage_index)
                    .ok_or_else(|| invalid("missing retained stage"))?;
                let archive = &self.stages[index];
                if archive.receiver_groups != stage.receiver_groups {
                    return Err(invalid("archive stage refers to alternate receivers"));
                }
                let load = |arm: &ArchivedStagePass,pass| arm.hydrate(stage, allocation, &self.histories, &base,pass);
                let (r,t)=load(&archive.predecessor,super::StagePass::Predecessors)?;
                let other=archive.deployed.as_ref().map(|arm|load(arm,super::StagePass::Deployed)).transpose()?;
                measure_stage(
                    stage,
                    all,
                    allocation,
                    manifest,
                    sha,
                    &CapturedStageInputs {
                        predecessor: (&r, &t),
                        deployed: other.as_ref().map(|(r, t)| (r, t)),
                    },
                )
            },
        )
    }
}

/// An immutable file inventory for the original forward transactions and the calibrated archive.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DetachedStageEvidence {
    version: DetachedStageVersion,
    capture_sha256: String,
    installed_substrate_sha256: String,
    mode: crate::wire::fitting::CompilationMode,
    fit_knobs: crate::cartridge_compile::gpu_fit::FitKnobs,
    stage_indices: Vec<usize>,
    archive: StageEvidenceArchive,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    placement_profile: Option<crate::ir::PlacementProfileReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    numerical: Option<crate::wire::fitting::NumericalFitTransaction>,
    files: BTreeMap<std::path::PathBuf, String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum DetachedStageVersion {
    #[serde(rename = "portia-stage-evidence-v1")]
    V1,
    #[serde(rename = "portia-stage-evidence-v2")]
    V2,
    #[serde(rename = "portia-stage-evidence-v3")]
    V3,
    /// Rapid selection splits scoped omissions before coalescing and applies the signed DML floor.
    #[serde(rename = "portia-stage-evidence-v4")]
    V4,
}

/// Exact replay uses the complete resolved profile. A different fit can import matching
/// per-candidate observations from the same explicitly selected package.
pub enum StageRefitEvidence {
    Frozen(Box<FrozenStageFit>),
    Observations(Vec<super::online::observations::ArchivedObservation>),
}

pub struct FrozenStageFit {
    version: DetachedStageVersion,
    pub archive: StageEvidenceArchive,
    pub knobs: crate::cartridge_compile::gpu_fit::FitKnobs,
    pub placement: Option<crate::wire::placement::PlacementMeasurements>,
    pub numerical: Option<FrozenNumerical>,
}

impl FrozenStageFit {
    pub fn uses_original_sql_recipe(&self) -> bool { self.version == DetachedStageVersion::V1 }
    pub fn uses_original_sql_schedule(&self) -> bool { matches!(self.version, DetachedStageVersion::V1 | DetachedStageVersion::V2) }

    pub(super) fn rapid_semantics(&self) -> super::online::RapidSemantics {
        self.version.rapid_semantics()
    }
}

impl DetachedStageVersion {
    fn rapid_semantics(self) -> super::online::RapidSemantics {
        use super::online::RapidSemantics;
        match self {
            Self::V1 | Self::V2 | Self::V3 => RapidSemantics::FrozenCoalesced,
            Self::V4 => RapidSemantics::ScopedLeaf,
        }
    }
}

pub(super) fn detached_file(root: &Path, relative: &Path) -> anyhow::Result<std::path::PathBuf> {
    anyhow::ensure!(!relative.as_os_str().is_empty()
        && relative.components().all(|c| matches!(c, Component::Normal(_))), "invalid detached evidence path");
    let member = root.join(relative).canonicalize()?;
    anyhow::ensure!(member.starts_with(root) && member.is_file(), "detached evidence escapes its root");
    Ok(member)
}

fn file_sha(path: &Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

impl DetachedStageEvidence {
    fn members(
        &self, root: &Path, substrate: &super::online::SubstrateMount,
    ) -> anyhow::Result<(BTreeMap<std::path::PathBuf, String>, Vec<std::path::PathBuf>)> {
        use anyhow::{ensure, Context};
        let archive = &self.archive;
        ensure!(is_valid_sha256_hex(&self.capture_sha256)
            && self.installed_substrate_sha256 == substrate.sha256()
            && is_valid_sha256_hex(&archive.checkpoint_config_sha256)
            && !archive.stages.is_empty() && self.stage_indices.len() == archive.stages.len()
            && self.stage_indices.windows(2).all(|w| w[0] < w[1])
            && !archive.fit_batches.is_empty()
            && archive.frozen_executable_sha256.as_deref().is_some_and(is_valid_sha256_hex),
            "detached stage archive has a different installed substrate or lacks the frozen traversal");
        let mut files = BTreeMap::new();
        let mut forwards = Vec::new();
        if let Some(receipt) = &self.numerical {
            FrozenNumerical::new(root, receipt.clone()).members(&mut files)?;
        }
        if let Some(profile) = &self.placement_profile {
            use super::online::observations::placement;
            profile.validate().map_err(anyhow::Error::msg)?;
            ensure!(profile.feasible[profile.selected].allocation_sha256 == archive.allocation_sha256,
                "frozen traversal uses a different measured placement allocation");
            for observation in &profile.measurements.observations {
                let relative = placement::member(&observation.probe)?;
                let path = detached_file(root, &relative)?;
                let raw = std::fs::read(&path)?;
                placement::verify_member(&raw, observation, &profile.measurements.source, &archive.plan_sha256, substrate.sha256())?;
                ensure!(files.insert(relative, super::online::observations::digest(&raw)).is_none(), "duplicate placement transaction");
            }
        }
        for (&index, stage) in self.stage_indices.iter().zip(&archive.stages) {
            for (pass, label, arm) in [
                (super::StagePass::Predecessors, "predecessors", Some(&stage.predecessor)),
                (super::StagePass::Deployed, "deployed", stage.deployed.as_ref()),
            ] {
                let Some(arm) = arm else { continue };
                let path = Path::new(&arm.sidecar.sidecar_rel_path);
                let actual = file_sha(&detached_file(root, path)?)?;
                ensure!(actual == arm.sidecar.raw_safetensors_sha256, "calibrated receiver sidecar changed");
                files.insert(path.to_owned(), actual);
                let mut passes = vec![(std::path::PathBuf::from(format!("stage-{index}-{label}")),
                    arm.executable_sha256.as_deref(), None)];
                for joint in arm.relational.values() {
                    let dir = Path::new(&joint.sidecar.sidecar_rel_path).parent().context("missing joint directory")?;
                    ensure!(dir.components().count() == 1 && dir.to_str().is_some_and(|s| s.starts_with(&format!("joint-{index}-"))),
                        "joint certificate has a different stage directory");
                    passes.push((dir.into(), joint.executable_sha256.as_deref(), Some(joint)));
                }
                for (relative, executable, joint) in passes {
                    let dir = root.join(&relative).canonicalize()?;
                    ensure!(dir.starts_with(root) && dir.is_dir() && !forwards.contains(&dir),
                        "duplicate or external detached stage directory");
                    let ordinary = joint.is_none().then_some(arm);
                    let names = super::online::relational::archived_forward_files(
                        &dir, archive, index, pass, executable, substrate, joint, ordinary)?;
                    for name in names {
                        let member = relative.join(name);
                        files.insert(member.clone(), file_sha(&detached_file(root, &member)?)?);
                    }
                    forwards.push(dir);
                }
            }
        }
        Ok((files, forwards))
    }

    fn read(file: &Path, substrate: &super::online::SubstrateMount) -> anyhow::Result<(Self, Vec<super::online::observations::ArchivedObservation>)> {
        use anyhow::{ensure, Context};
        use sha2::{Digest, Sha256};
        let file = file.canonicalize()?;
        let bytes = std::fs::read(&file)?;
        let filename = format!("{:x}.stage-evidence.json", Sha256::digest(&bytes));
        ensure!(file.file_name().and_then(|n| n.to_str()) == Some(filename.as_str()), "detached package digest mismatch");
        let receipt: Self = serde_json::from_slice(&bytes)?;
        let directory = file.parent().context("archive needs a parent")?;
        let (files, forwards) = receipt.members(directory, substrate)?;
        ensure!(files == receipt.files, "detached stage evidence inventory differs from its digests");
        let mut imports = Vec::new();
        for path in forwards {
            let relative = path.strip_prefix(directory)?.join("observation.json");
            if let Some(sha) = receipt.files.get(&relative) {
                imports.push(super::online::observations::ArchivedObservation::new(path, sha.clone()));
            }
        }
        for (relative, sha) in receipt.files.iter().filter(|(p, _)| p.starts_with("placement")) {
            imports.push(super::online::observations::ArchivedObservation::placement(detached_file(directory, relative)?, sha.clone()));
        }
        Ok((receipt, imports))
    }
}

impl StageEvidenceArchive {
    /// Package the installed substrate binding, matrices, and original bytes of every measured forward.
    #[allow(clippy::too_many_arguments)]
    pub fn write_detached(
        &self, source: &Path, destination: &Path, stages: &[CaptureStageSpec],
        substrate: &super::online::SubstrateMount, capture: &Path, mode: crate::wire::fitting::CompilationMode,
        fit_knobs: &crate::cartridge_compile::gpu_fit::FitKnobs,
        placement_profile: Option<&crate::ir::PlacementProfileReceipt>,
        numerical: Option<&crate::wire::fitting::NumericalFitTransaction>,
    ) -> anyhow::Result<std::path::PathBuf> {
        use anyhow::{ensure, Context};
        use sha2::{Digest, Sha256};
        let source = source.canonicalize()?;
        ensure!(!destination.try_exists()?, "detached archive destination already exists");
        let stage_indices = self.stages.iter().map(|arm| {
            stages.iter().find(|s| s.receiver_groups == arm.receiver_groups)
                .map(|s| s.stage_index).context("unregistered detached stage")
        }).collect::<anyhow::Result<_>>()?;
        let mut receipt = DetachedStageEvidence {
            version: DetachedStageVersion::V4, capture_sha256: file_sha(capture)?,
            installed_substrate_sha256: substrate.sha256().into(), mode, fit_knobs: fit_knobs.clone(),
            stage_indices, archive: self.clone(), placement_profile: placement_profile.cloned(),
            numerical: numerical.cloned(), files: BTreeMap::new(),
        };
        let (files, _) = receipt.members(&source, substrate)?;
        let staging = tempfile::tempdir_in(destination.parent().context("archive needs a parent")?)?;
        for (member, sha) in &files {
            let target = staging.path().join(member);
            std::fs::create_dir_all(target.parent().context("member needs a parent")?)?;
            std::fs::copy(detached_file(&source, member)?, &target)?;
            ensure!(&file_sha(&target)? == sha, "stage file changed while packaging");
        }
        receipt.files = files;
        let bytes = serde_json::to_vec_pretty(&receipt)?;
        let filename = format!("{:x}.stage-evidence.json", Sha256::digest(&bytes));
        std::fs::write(staging.path().join(&filename), bytes)?;
        std::fs::rename(staging.path(), destination)?;
        Ok(destination.join(filename))
    }

    /// Reopen the package at its current location and verify its complete inventory before import.
    pub fn open_detached(
        file: &Path, substrate: &super::online::SubstrateMount,
    ) -> anyhow::Result<(Self, Vec<super::online::observations::ArchivedObservation>)> {
        let (receipt, forwards) = DetachedStageEvidence::read(file, substrate)?;
        Ok((receipt.archive, forwards))
    }

    pub fn open_for_refit(
        file: &Path, substrate: &super::online::SubstrateMount,
        capture: &Path, mode: crate::wire::fitting::CompilationMode,
        selection: &crate::cartridge_compile::gpu_fit::FitSelection,
        knobs: Option<&crate::cartridge_compile::gpu_fit::FitKnobs>,
        additional_output: Option<&Path>,
    ) -> anyhow::Result<StageRefitEvidence> {
        let (receipt, observations) = DetachedStageEvidence::read(file, substrate)?;
        if let Some(output) = additional_output.filter(|path| path.exists()) {
            use std::os::unix::fs::MetadataExt;
            let dest = output.metadata()?;
            let index = file.canonicalize()?;
            let directory = index.parent().ok_or_else(|| invalid("archive needs a parent"))?;
            for relative in receipt.files.keys() {
                let member = directory.join(relative).metadata()?;
                anyhow::ensure!((member.dev(), member.ino()) != (dest.dev(), dest.ino()),
                    "scorecard destination aliases detached archive member {}", relative.display());
            }
        }
        let same_capture = receipt.mode == mode && receipt.capture_sha256 == file_sha(capture)?;
        let frozen = if selection.is_empty() && knobs.is_none() {
            anyhow::ensure!(same_capture, "frozen stage reproduction requires the original capture and compilation mode");
            true
        } else {
            same_capture && *selection == receipt.archive.selection
                && knobs.map_or_else(|| receipt.fit_knobs.is_empty(), |k| k == &receipt.fit_knobs)
        };
        Ok(if frozen {
            let root = file.canonicalize()?;
            let root = root.parent().ok_or_else(|| invalid("numerical archive has no directory"))?;
            StageRefitEvidence::Frozen(Box::new(FrozenStageFit {
                version: receipt.version,
                archive: receipt.archive, knobs: receipt.fit_knobs,
                placement: receipt.placement_profile.map(|profile| profile.measurements),
                numerical: receipt.numerical.map(|r| FrozenNumerical::new(root, r)),
            }))
        } else {
            StageRefitEvidence::Observations(observations)
        })
    }
}
