//! Portable, hash-bound fitter observations. Matrix ordinals refer to the Rust-emitted
//! receiver input list; token histories are interned once for a multi-stage archive.
use super::verify::{measure_stage, measure_stage_interference, CapturedStageInputs};
use super::{CaptureBankSpan, InputHistories, ReceiverInput, StageInterferenceReport, StageReplay};
use crate::error::V2CompilerError;
use crate::ir::regalloc::RegisterAllocationPlan;
use crate::ir::{
    bind_and_verify_activation_sidecar, CaptureStageSpec, Circuit, SidecarBindingReceipt,
    TriggerHandle,
};
use crate::lowering::{CaptureRegistry, KeySpanCapture, RuleCaptureData};
use crate::numerics::StateMatrix;
use crate::solvers::swiglu::polarity::CursorPolarity;
use crate::wire::WireCartridgeManifestJson;
use portia_core::provenance::is_valid_sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageEvidenceArchive {
    pub plan_sha256: String,
    pub checkpoint_config_sha256: String,
    pub allocation_sha256: String,
    pub histories: Vec<Vec<CaptureBankSpan>>,
    pub stages: Vec<ArchivedStage>,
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
    pub executable_sha256: Option<String>,
    pub sidecar: SidecarBindingReceipt,
    /// In CaptureStageSpec::receiver_inputs order, as emitted in the physical fit request.
    pub inputs: Vec<ArchivedReceiverRows>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArchivedReceiverRows {
    pub tensor: String,
    pub history_indices: Vec<usize>,
    /// Required for the on-cursor matrix of a bipolar axis. A unipolar locus is positive by construction.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub polarities: Vec<CursorPolarity>,
}

fn invalid(detail: impl Into<String>) -> V2CompilerError {
    V2CompilerError::WireIntegrity(detail.into())
}

impl ArchivedStagePass {
    fn hydrate(
        &self,
        stage: &CaptureStageSpec,
        allocation: &RegisterAllocationPlan,
        tapes: &[Vec<CaptureBankSpan>],
        dir: &Path,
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
        let (_, mut tensors) = bind_and_verify_activation_sidecar(
            &file,
            Some(&self.sidecar.raw_safetensors_sha256),
            Some(&self.sidecar.logical_capture_sha256),
        )?;
        let order = stage.receiver_inputs(allocation);
        if order.len() != self.inputs.len() || tensors.len() != order.len() {
            return Err(invalid(
                "stage sidecar does not exactly cover receiver matrices",
            ));
        }
        let mut matrices = BTreeMap::new();
        let mut polarity = BTreeMap::new();
        let mut histories = Vec::new();
        for (key, entry) in order.into_iter().zip(&self.inputs) {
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
            let mut fiber = RuleCaptureData::standard_positive(
                pop(key)?,
                pop(ReceiverInput::Residual(trig, layer))?,
                pop(ReceiverInput::Off(trig, layer))?,
                Default::default(),
            );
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
        Ok((
            data,
            StageReplay {
                executable_sha256: self.executable_sha256.clone(),
                histories,
            },
        ))
    }
}

impl StageEvidenceArchive {
    pub fn measure(
        &self,
        circuit: &Circuit,
        allocation: &RegisterAllocationPlan,
        manifest: &WireCartridgeManifestJson,
        base_dir: &Path,
        expected_plan_sha256: &str,
        expected_checkpoint_sha256: &str,
    ) -> Result<StageInterferenceReport, V2CompilerError> {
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
        let base = base_dir
            .canonicalize()
            .map_err(|e| invalid(e.to_string()))?;
        measure_stage_interference(
            circuit,
            allocation,
            manifest,
            self.stages.len(),
            |stage, all, sha| {
                let archive = &self.stages[stage.stage_index];
                if archive.receiver_groups != stage.receiver_groups {
                    return Err(invalid("archive stage refers to alternate receivers"));
                }
                let load = |arm: &ArchivedStagePass| {
                    arm.hydrate(stage, allocation, &self.histories, &base)
                };
                let (r, t) = load(&archive.predecessor)?;
                let other = archive.deployed.as_ref().map(load).transpose()?;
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
