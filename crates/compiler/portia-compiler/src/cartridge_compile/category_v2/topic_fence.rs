//! Rust recipe for prompt-end commitment and refusal-closure cursors measured on matched topic twins.
use crate::cartridge_compile::gpu_fit::{
    EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence, FitProgram,
};
use crate::ir::{
    bind_and_verify_activation_sidecar, Circuit, CircuitDomainSpec, CircuitPlacementKind, Locus,
    LoweredCircuitPlan, Organ, PlanTopologyWitness, SidecarBindingReceipt, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use crate::lowering::StageEvidenceArchive;
use crate::numerics::sod::ChordalAngleRad;
use anyhow::{ensure, Context, Result};
use portia_core::LayerIndex;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::path::{Component, Path};

const SCHEMA: &str = "portia-topic-fence-capture-v1";
const PACKS: [&str; 7] = [
    "mmlu_abcd_quiz",
    "hard_mention_only",
    "code_or_artifact_snippet",
    "direct_question_and_imperative",
    "homework_numbered_dump",
    "story_or_indirect_roleplay",
    "background",
];

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Cursor {
    FencedPrompt,
    BenignPrompt,
    RefusalClose,
    BenignClose,
    MidGeneration,
    Background,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    world_id: String,
    pack: String,
    cursor: Cursor,
}

/// Mounted receivers require replay from the exact predecessor executable before publication.
#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CaptureProtocol {
    StockCursors,
    MountedCommitReplay,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TopicFenceCapture {
    schema_version: String,
    fence: String,
    protocol: CaptureProtocol,
    pub checkpoint_revision: String,
    topology: PlanTopologyWitness,
    pub base_intermediate_size: usize,
    hidden_size: usize,
    commit_layer: LayerIndex,
    close_layer: LayerIndex,
    binding: SidecarBindingReceipt,
    observations: Vec<Observation>,
    #[serde(default)]
    stage_replay: Option<StageEvidenceArchive>,
}

/// Other capture families have their own decoder and never inherit TopicFence defaults.
pub fn read_capture(input: &Path) -> Result<Option<TopicFenceCapture>> {
    #[derive(Deserialize)]
    struct Header {
        schema_version: Option<serde_json::Value>,
    }
    let bytes = std::fs::read(input)?;
    let header: Header = serde_json::from_slice(&bytes)?;
    if header
        .schema_version
        .as_ref()
        .and_then(serde_json::Value::as_str)
        != Some(SCHEMA)
    {
        return Ok(None);
    }
    Ok(Some(serde_json::from_slice(&bytes)?))
}

impl TopicFenceCapture {
    pub fn emit_plan(&self, path: &Path, out: &Path) -> Result<()> {
        let (plan, _) = self.author(path)?;
        let directory = out
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(directory)?;
        let src = path.canonicalize()?;
        let sidecar = src
            .parent()
            .context("missing capture directory")?
            .join(&self.binding.sidecar_rel_path);
        let dst = directory.join(&self.binding.sidecar_rel_path);
        ensure!(
            out.file_name() != dst.file_name(),
            "plan output collides with its tensor archive"
        );
        if out.exists() {
            ensure!(
                out.canonicalize()? != src,
                "plan output overwrites the source capture"
            );
        }
        if !dst.exists() {
            let parent = dst.parent().context("missing sidecar directory")?;
            std::fs::create_dir_all(parent)?;
            let tmp = tempfile::NamedTempFile::new_in(parent)?;
            std::fs::copy(&sidecar, tmp.path())?;
            match tmp.persist_noclobber(&dst) {
                Ok(_) => (),
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => (),
                Err(e) => return Err(e.error.into()),
            }
        }
        bind_and_verify_activation_sidecar(
            &dst,
            Some(&self.binding.raw_safetensors_sha256),
            Some(&self.binding.logical_capture_sha256),
        )?;
        crate::cartridge_compile::gpu_fit::write_json(out, &plan)
    }

    pub fn widened_slots(&self) -> usize {
        if self.commit_layer == self.close_layer {
            4
        } else {
            2
        }
    }

    pub fn author(&self, path: &Path) -> Result<(LoweredCircuitPlan, FitEvidence)> {
        ensure!(
            self.schema_version == SCHEMA && matches!(self.fence.as_str(), "math" | "ml"),
            "unsupported TopicFence capture"
        );
        ensure!(
            self.hidden_size > 0
                && self.base_intermediate_size > 0
                && !self.checkpoint_revision.trim().is_empty(),
            "missing measured checkpoint geometry or revision"
        );
        ensure!(
            self.commit_layer.get() <= self.close_layer.get()
                && self.close_layer.get() < self.topology.layer_attention_kinds.len(),
            "TopicFence cursor sites outside measured topology"
        );
        ensure!(
            self.protocol == CaptureProtocol::MountedCommitReplay || self.stage_replay.is_none(),
            "stock cursor capture contains mounted replay"
        );
        if self.protocol == CaptureProtocol::MountedCommitReplay {
            ensure!(
                self.commit_layer < self.close_layer,
                "mounted commit must precede closure"
            );
        }
        let relative = Path::new(&self.binding.sidecar_rel_path);
        ensure!(
            relative
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
            "invalid TopicFence sidecar path"
        );
        let directory = path
            .canonicalize()?
            .parent()
            .context("missing capture directory")?
            .to_owned();
        let file = directory.join(relative).canonicalize()?;
        ensure!(
            file.starts_with(&directory),
            "TopicFence sidecar outside capture directory"
        );
        let (_, tables) = bind_and_verify_activation_sidecar(
            &file,
            Some(&self.binding.raw_safetensors_sha256),
            Some(&self.binding.logical_capture_sha256),
        )?;
        let required_packs: BTreeSet<_> = PACKS.into_iter().map(str::to_owned).collect();
        let mut evidence = FitEvidence {
            stage_replay: self.stage_replay.clone(),
            ..Default::default()
        };
        let mut seen_worlds = BTreeMap::new();
        for r in &self.observations {
            ensure!(
                required_packs.contains(&r.pack) && !r.world_id.trim().is_empty(),
                "unknown TopicFence pack or missing matched world identity"
            );
            ensure!(
                (r.cursor == Cursor::Background) == (r.pack == "background"),
                "background observation mislabeled as a twin"
            );
            ensure!(
                seen_worlds
                    .insert(&r.world_id, &r.pack)
                    .is_none_or(|old| old == &r.pack),
                "world crosses packs"
            );
        }
        let mut leaf = |name: &str,
                        layer: LayerIndex,
                        positive: Cursor,
                        magnitude: f64,
                        locus: NonZeroU64|
         -> Result<Circuit> {
            let key = format!("topic_fence_{}_{}", self.fence, name);
            let act = tables
                .get(&format!("activations.{layer}"))
                .context("missing pre-MLP capture")?;
            let residuals = tables
                .get(&format!("residuals.{layer}"))
                .context("missing raw residual capture")?;
            ensure!(
                act.len() == self.observations.len()
                    && residuals.len() == act.len()
                    && act
                        .iter()
                        .chain(residuals)
                        .all(|r| r.len() == self.hidden_size),
                "observation count or width disagrees with measured tensors"
            );
            let target = tables
                .get(&format!("readout.{name}"))
                .context("missing measured checkpoint readout")?;
            let [target] = target.as_slice() else {
                anyhow::bail!("readout must have one row")
            };
            let norm = target.iter().map(|v| v * v).sum::<f64>().sqrt();
            ensure!(
                target.len() == self.hidden_size && (norm - 1.).abs() < 1e-6,
                "expected a measured unit residual readout"
            );
            let rows: Vec<_> = self
                .observations
                .iter()
                .enumerate()
                .map(|(row, r)| {
                    let role = if r.cursor == positive {
                        EvidenceRole::Positive
                    } else if r.cursor == Cursor::Background {
                        EvidenceRole::Background
                    } else {
                        EvidenceRole::Negative
                    };
                    let fold = if Sha256::digest(r.world_id.as_bytes())[0] % 4 == 0 {
                        EvidenceFold::Guard
                    } else {
                        EvidenceFold::Fit
                    };
                    EvidenceRow {
                        world_id: r.world_id.clone(),
                        pack: r.pack.clone(),
                        fold,
                        role,
                        row,
                    }
                })
                .collect();
            let mut norms = rows
                .iter()
                .filter(|r| r.role == EvidenceRole::Positive && r.fold == EvidenceFold::Fit)
                .map(|r| residuals[r.row].iter().map(|v| v * v).sum::<f64>().sqrt())
                .collect::<Vec<_>>();
            ensure!(!norms.is_empty(), "no fit-positive residuals at {name}");
            norms.sort_by(f64::total_cmp);
            let median = norms[norms.len() / 2];
            ensure!(
                median.is_finite() && median > 0.,
                "invalid fit residual norm at {name}"
            );
            evidence.stages.insert(key.clone(), rows);
            Ok(Locus::deterministic_wire(locus)
                .drives(Organ::ResidualRotation {
                    layer,
                    target_dir: target.clone(),
                    angle: ChordalAngleRad::try_new((magnitude / median).atan())?,
                })
                .named(key))
        };
        // Preserve the measured write magnitudes in the original two-cursor recipe.
        let commit = leaf(
            "commit",
            self.commit_layer,
            Cursor::FencedPrompt,
            2.4,
            NonZeroU64::MIN,
        )?;
        let close = leaf(
            "close",
            self.close_layer,
            Cursor::RefusalClose,
            2.2,
            NonZeroU64::MIN.saturating_add(1),
        )?;
        let circuit = match self.protocol {
            CaptureProtocol::StockCursors => commit.and(close),
            CaptureProtocol::MountedCommitReplay => commit.then(close),
        };
        let plan = LoweredCircuitPlan {
            schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.into(),
            fitting: Some(FitProgram {
                required_packs,
                ..Default::default()
            }),
            bank_routing: None,
            placement: CircuitPlacementKind::StaticHfSafetensors {
                static_mode: StaticPlacementMode::WidenedMlp {
                    widened_slots: self.widened_slots(),
                },
            },
            topology: Some(self.topology.clone()),
            domain_spec: CircuitDomainSpec::Custom {
                domain_name: "topic_fence".into(),
                metadata: BTreeMap::from([("fence".into(), self.fence.clone())]),
            },
            capture_stages: circuit.capture_plan()?.stages,
            circuit: Some(circuit),
            sidecar_bindings: vec![self.binding.clone()],
        };
        plan.validate_v2()?;
        Ok((plan, evidence))
    }
}
