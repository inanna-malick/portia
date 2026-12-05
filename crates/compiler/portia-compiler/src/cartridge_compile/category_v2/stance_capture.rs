//! Content-bound sidecars from the normal SQL and quantitative calibration drivers.
use portia_arch::report::write_json_atomic_persist;
use crate::discovery::{
    epistemic::stance::{
        ContrastiveStanceCapture, StanceDomain, StanceFit, StanceGuardOutcomes, StancePair, StanceSample,
    },
    sibling_cov::SiblingObservationSplit,
};
use crate::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, compute_logical_sidecar_sha256, SidecarBindingReceipt,
    SidecarRowMatrices,
};
use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
use anyhow::{ensure, Context, Result};
use portia_core::{
    domain::epistemic::{BoundaryGrade, CognitiveHabit, EpistemicEvidence},
    relay::protocol::LayerHookPoint,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

/// Specified only on calibration commands, so scaffold bytes cannot reach compiled cartridge serde.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StanceProbeConfig {
    pub habit: CognitiveHabit,
    pub scaffold: String,
    pub within_domain_ridge: f64,
    pub out_json: PathBuf,
}

impl StanceProbeConfig {
    pub fn read(path: &Path) -> Result<Self> {
        let mut spec: Self = serde_json::from_reader(fs::File::open(path)?)?;
        ensure!(
            !spec.scaffold.trim().is_empty()
                && spec.within_domain_ridge > 0.
                && spec.within_domain_ridge.is_finite(),
            "invalid stance calibration config"
        );
        spec.out_json = path.parent().unwrap_or(Path::new(".")).join(&spec.out_json);
        Ok(spec)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fragment {
    guard_outcomes: BTreeMap<StanceDomain, StanceGuardOutcomes>,
    capture: ContrastiveStanceCapture,
    sidecar: SidecarBindingReceipt,
}

/// Accumulate only graded, same-world pre-MLP/residual pairs in deterministic producer order.
pub struct StanceCollector {
    spec: StanceProbeConfig,
    domain: StanceDomain,
    capture: ContrastiveStanceCapture,
    rows: SidecarRowMatrices,
}

impl StanceCollector {
    pub fn new(
        spec: StanceProbeConfig,
        domain: StanceDomain,
        revision: String,
        layer: usize,
    ) -> Result<Self> {
        ensure!(
            !revision.trim().is_empty(),
            "stance capture requires measured checkpoint revision"
        );
        let capture = ContrastiveStanceCapture {
            habit: spec.habit,
            checkpoint_revision: revision,
            layer_idx: layer,
            hook_point: LayerHookPoint::PreMlpNormalized,
            within_domain_ridge: spec.within_domain_ridge,
            guard_population: BTreeMap::new(),
            pairs: Vec::new(),
        };
        let rows = capture.tensor_keys().map(|k| (k, Vec::new())).into();
        Ok(Self {
            spec,
            domain,
            capture,
            rows,
        })
    }

    pub fn scaffold(&self) -> &str { &self.spec.scaffold }

    pub fn habit(&self) -> CognitiveHabit {
        self.spec.habit
    }

    pub fn observe<E: EpistemicEvidence, S: Into<StanceSample>>(
        &mut self,
        world: String,
        split: SiblingObservationSplit,
        task: &str,
        observe: impl FnMut(&str) -> Result<(BoundaryGrade<E>, S)>,
    ) -> Result<bool> {
        if split == SiblingObservationSplit::DevGuard {
            ensure!(
                self.capture
                    .guard_population
                    .entry(self.domain)
                    .or_default()
                    .insert(world.clone()),
                "duplicate enrolled stance guard world"
            );
        }
        if let Some((pair, raw, clear)) = StancePair::measure(
            self.domain,
            world,
            split,
            self.spec.habit,
            task,
            &self.spec.scaffold,
            observe,
        )? {
            ensure!(
                !self
                    .capture
                    .pairs
                    .iter()
                    .any(|p| p.world_id == pair.world_id),
                "duplicate measured stance world"
            );
            let [gate, a, b] = self.capture.tensor_keys();
            self.rows.entry(gate).or_default().push(raw.pre_mlp);
            self.rows
                .entry(a)
                .or_default()
                .push(raw.residual.context("missing raw residual")?);
            self.rows
                .entry(b)
                .or_default()
                .push(clear.residual.context("missing scaffolded residual")?);
            self.capture.pairs.push(pair);
            return Ok(true);
        }
        Ok(false)
    }

    pub fn finish(self) -> Result<()> {
        ensure!(
            !self.capture.pairs.is_empty(),
            "no oracle-confirmed raw-fail/scaffold-pass stance pairs in {:?}",
            self.domain
        );
        let dir = self
            .spec
            .out_json
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(dir)?;
        let tmp = tempfile::NamedTempFile::new_in(dir)?;
        let views: BTreeMap<_, _> = self
            .rows
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect();
        write_f64_row_matrices_sidecar(tmp.path(), &views)?;
        let (mut sidecar, _) = bind_and_verify_activation_sidecar(tmp.path(), None, None)?;
        let name = format!("{}.stance.safetensors", sidecar.raw_safetensors_sha256);
        tmp.persist(dir.join(&name))?;
        sidecar.sidecar_rel_path = name;
        write_json_atomic_persist(
            &self.spec.out_json,
            &serde_json::to_value(Fragment {
                guard_outcomes: self.capture.guard_outcomes(),
                capture: self.capture,
                sidecar,
            })?,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StanceCaptureInput {
    Bound(ContrastiveStanceCapture),
    CalibrationFiles(StanceFiles),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StanceFiles {
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub fragment_sha256:BTreeMap<StanceDomain,String>,
    pub math: PathBuf,
    pub sql: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coding_guard: Option<PathBuf>,
}

impl StanceCaptureInput {
    pub(super) fn resolve(
        &self,
        input_dir: &Path,
        matrices: &SidecarRowMatrices,
        revision: &str,
        layer: usize,
        entry_habit: Option<CognitiveHabit>,
    ) -> Result<(StanceFit, String)> {
        let fit = |capture: &ContrastiveStanceCapture, rows: &SidecarRowMatrices| -> Result<_> {
            use crate::discovery::epistemic::stance::StanceCursor;
            ensure!(entry_habit.is_none_or(|expected| expected == capture.habit)
                && capture.pairs.iter().flat_map(|p| [&p.raw,&p.scaffolded]).all(|a|
                    matches!(a.cursor, StanceCursor::ThinkingEntry { .. }) == entry_habit.is_some()),
                "stance capture does not match the authored habit and physical entry phase");
            let mut hash = Sha256::new();
            hash.update(serde_json::to_vec(capture)?);
            hash.update(compute_logical_sidecar_sha256(rows)?.as_bytes());
            Ok((
                capture.fit(rows, revision, layer)?,
                format!("{:x}", hash.finalize()),
            ))
        };
        match self {
            Self::Bound(capture) => fit(capture, matrices),
            Self::CalibrationFiles(files) => {
                let mut merged: Option<ContrastiveStanceCapture> = None;
                let mut combined = SidecarRowMatrices::new();
                for (domain, name) in [
                    (StanceDomain::Math, Some(&files.math)),
                    (StanceDomain::Sql, Some(&files.sql)),
                    (StanceDomain::Coding, files.coding_guard.as_ref()),
                ] {
                    let Some(name) = name else { continue };
                    let name = input_dir.join(name);
                    let fragment = files.open_fragment(&name, domain, entry_habit.is_some())?;
                    let file = name
                        .parent()
                        .unwrap_or(input_dir)
                        .join(fragment.sidecar.sidecar_rel_path);
                    let (_, mut rows) = bind_and_verify_activation_sidecar(
                        &file,
                        Some(&fragment.sidecar.raw_safetensors_sha256),
                        Some(&fragment.sidecar.logical_capture_sha256),
                    )?;
                    let capture = fragment.capture;
                    ensure!(
                        capture.guard_population.keys().all(|d| *d == domain),
                        "stance fragment contains another domain's enrolled worlds"
                    );
                    ensure!(
                        capture.guard_outcomes() == fragment.guard_outcomes,
                        "stance fragment guard denominator disagrees with its graded arms"
                    );
                    ensure!(
                        !capture.pairs.is_empty() && capture.layer_idx == layer
                            && capture.checkpoint_revision == revision
                            && capture.pairs.iter().all(|p| p.domain == domain),
                        "stance fragment domain, revision or layer mismatch"
                    );
                    for key in capture.tensor_keys() {
                        let matrix = rows
                            .remove(&key)
                            .with_context(|| format!("missing stance matrix {key}"))?;
                        ensure!(
                            matrix.len() == capture.pairs.len(),
                            "stance fragment row count mismatch"
                        );
                        combined.entry(key).or_default().extend(matrix);
                    }
                    ensure!(rows.is_empty(), "unexpected tensors in stance fragment");
                    match &mut merged {
                        None => merged = Some(capture),
                        Some(m) => {
                            ensure!(
                                m.habit == capture.habit
                                    && m.hook_point == capture.hook_point
                                    && m.within_domain_ridge == capture.within_domain_ridge,
                                "incompatible stance calibration fragments"
                            );
                            m.guard_population.extend(capture.guard_population);
                            m.pairs.extend(capture.pairs);
                        }
                    }
                }
                fit(&merged.context("empty stance capture")?, &combined)
            }
        }
    }
}

pub mod precommitment;
mod allocated;
pub(super) use allocated::{load_checkpoint_wu_top, realize_allocated_stances};
