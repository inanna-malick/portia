//! Attach independently observed SQL and quantitative thought-entry trials to the declared circuit.
use super::super::{CategorySlotObligationSpec, MountTarget};
use super::{Fragment, StanceCaptureInput, StanceDomain, StanceFiles};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, EvidenceRow, FitEvidence};
use crate::discovery::{
    epistemic::stance::{StanceCursor, StanceVerdict},
    sibling_cov::SiblingObservationSplit,
};
use crate::ir::Circuit;
use crate::lowering::CaptureHistory;
use anyhow::{Context, Result, ensure};
use portia_core::{CartridgeBank, MountPolicy, domain::epistemic::CognitiveHabit};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};

impl StanceFiles {
    pub(super) fn open_fragment(
        &self,
        path: &Path,
        domain: StanceDomain,
        pinned: bool,
    ) -> Result<Fragment> {
        if pinned {
            ensure!(
                self.coding_guard.is_some()
                    == self.fragment_sha256.contains_key(&StanceDomain::Coding),
                "coding guard source and its pinned digest must be registered together"
            );
        }
        let bytes = fs::read(path)
            .with_context(|| format!("reading {} stance fragment", path.display()))?;
        let expected = self.fragment_sha256.get(&domain);
        ensure!(
            !pinned || expected.is_some(),
            "missing independent {domain:?} stance fragment digest"
        );
        if let Some(digest) = expected {
            ensure!(
                *digest == format!("{:x}", Sha256::digest(&bytes)),
                "{domain:?} stance fragment changed"
            );
        }
        Ok(serde_json::from_slice(&bytes)?)
    }
}

fn mounted_entry(
    c: &Circuit,
    phase: MountPolicy,
    scope: &mut Vec<String>,
    name: &str,
    found: &mut Vec<String>,
) {
    match c {
        Circuit::Wire(w) => {
            if phase == MountPolicy::DynamicBank(CartridgeBank::ThinkingStance)
                && scope.last().is_some_and(|s| s == "thinking_entry")
                && w.leaf_name() == Some(name)
                && matches!(w.organ(), crate::ir::Organ::ResidualRotation { .. })
            {
                found.push(format!("{}/{name}", scope.join("/")));
            }
        }
        Circuit::Scoped { segment, inner } => {
            scope.push(segment.clone());
            mounted_entry(inner, phase, scope, name, found);
            scope.pop();
        }
        Circuit::Mounted { span, inner } => mounted_entry(inner, span.mount, scope, name, found),
        Circuit::Parallel(a, b) | Circuit::Seq(a, b) | Circuit::Inhibit { high: a, low: b } => {
            mounted_entry(a, phase, scope, name, found);
            mounted_entry(b, phase, scope, name, found);
        }
    }
}

pub(in super::super) fn entry_habit(label: &str) -> Result<CognitiveHabit> {
    let mut segments = label.rsplit('/');
    let short = segments.next();
    ensure!(
        segments.next() == Some("thinking_entry"),
        "SHW leaf is outside its declared thinking-entry scope"
    );
    CognitiveHabit::PRECOMMITMENT
        .iter()
        .find(|(_, key)| Some(*key) == short)
        .map(|(habit, _)| *habit)
        .context("unregistered ThinkingStance whitening duty")
}

/// Registration keys are CognitiveHabit names. File paths are relative to the registration.
pub fn attach(
    registration_path: &Path,
    capture_dir: &Path,
    circuit: &Circuit,
    revision: &str,
    evidence: &mut FitEvidence,
    obligations: &mut Vec<CategorySlotObligationSpec>,
) -> Result<()> {
    let map: BTreeMap<CognitiveHabit, StanceFiles> =
        serde_json::from_reader(fs::File::open(registration_path)?)?;
    ensure!(!map.is_empty(), "empty precommitment fragment registration");
    let dir = registration_path.parent().unwrap_or(Path::new("."));
    let schedule = circuit.capture_plan()?;
    let histories = &mut evidence.physical_histories;
    let mut by_history: BTreeMap<_, _> = histories
        .tapes
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, h)| (h, i))
        .collect();
    for (habit, mut files) in map {
        let (_, name) = CognitiveHabit::PRECOMMITMENT
            .iter()
            .find(|(h, _)| *h == habit)
            .context("undeclared early-thinking habit")?;
        let mut matches = Vec::new();
        mounted_entry(
            circuit,
            MountPolicy::PermanentStatic,
            &mut Vec::new(),
            name,
            &mut matches,
        );
        let [scoped] = matches.as_slice() else {
            anyhow::bail!(
                "precommitment requires one declared thinking_entry receiver under ThinkingStance for {habit:?}"
            )
        };
        let leaf = schedule
            .candidates
            .iter()
            .find(|c| c.rule == *scoped)
            .context("precommitment receiver absent from capture schedule")?;
        ensure!(
            leaf.sites.len() == 1,
            "ambiguous precommitment receiver layer"
        );
        let key = &leaf.rule;
        let layer = leaf.sites[0].layer.get();
        ensure!(
            !evidence.stages.contains_key(key)
                && !histories.rows.contains_key(key)
                && !histories.precommitment.contains_key(key)
                && !obligations.iter().any(|o| o.obligation_id == *key),
            "precommitment already bound to a different solver"
        );
        // Copy signed bytes into the harvest. Each fragment keeps its own relative tensor
        // binding, allowing independent fragments to reuse the same original filename.
        fs::create_dir_all(capture_dir)?;
        let archive = |domain, locator: &Path| -> Result<std::path::PathBuf> {
            let source = dir.join(locator);
            let fragment = files.open_fragment(&source, domain, true)?;
            let sha = &files.fragment_sha256[&domain];
            let relative_dir = std::path::PathBuf::from("stance-fragments").join(sha);
            let sidecar = Path::new(&fragment.sidecar.sidecar_rel_path);
            ensure!(!sidecar.as_os_str().is_empty() && sidecar.components().all(|p| matches!(p, std::path::Component::Normal(_))),
                "signed stance fragment must name a contained relative sidecar");
            let original = source.parent().unwrap_or(dir).join(sidecar);
            crate::ir::bind_and_verify_activation_sidecar(&original, Some(&fragment.sidecar.raw_safetensors_sha256),
                Some(&fragment.sidecar.logical_capture_sha256))?;
            crate::ir::lowered_plan::retain_capture_artifact(capture_dir, &original, &relative_dir.join(sidecar), &fragment.sidecar.raw_safetensors_sha256)?;
            let packed = relative_dir.join("fragment.json");
            crate::ir::lowered_plan::retain_capture_artifact(capture_dir, &source, &packed, sha)?;
            Ok(packed)
        };
        let math = archive(StanceDomain::Math, &files.math)?;
        let sql = archive(StanceDomain::Sql, &files.sql)?;
        let coding = files.coding_guard.as_ref().map(|p|archive(StanceDomain::Coding,p)).transpose()?;
        files.math = math;
        files.sql = sql;
        files.coding_guard = coding;
        let mut labels = Vec::new();
        let mut ids = Vec::new();
        let mut next = [0usize; 2];
        for (domain, path) in [
            (StanceDomain::Math, Some(&files.math)),
            (StanceDomain::Sql, Some(&files.sql)),
            (StanceDomain::Coding, files.coding_guard.as_ref()),
        ] {
            let Some(path) = path else { continue };
            let f = files.open_fragment(&capture_dir.join(path), domain, true)?;
            let c = &f.capture;
            ensure!(
                c.habit == habit
                    && c.checkpoint_revision == revision
                    && c.layer_idx == layer
                    && !c.pairs.is_empty()
                    && c.guard_outcomes() == f.guard_outcomes
                    && c.pairs.iter().all(|p| p.domain == domain),
                "precommitment source domain, habit, layer, checkpoint or guard outcomes differ"
            );
            for p in &c.pairs {
                p.validate(habit)?;
                let fold = match p.split {
                    SiblingObservationSplit::CalibrationFit => EvidenceFold::Fit,
                    SiblingObservationSplit::DevGuard => EvidenceFold::Guard,
                };
                for arm in [&p.raw, &p.scaffolded] {
                    for h in arm_histories(p, arm, fold)? {
                        let i = *by_history.entry(h.clone()).or_insert_with(|| {
                            let i = histories.tapes.len();
                            histories.tapes.push(h.clone());
                            i
                        });
                        let n = &mut next[usize::from(h.role != EvidenceRole::Positive)];
                        labels.push(EvidenceRow::from_history(*n, &h));
                        ids.push(Some(i));
                        *n += 1;
                    }
                }
            }
        }
        evidence.stages.insert(key.clone(), labels);
        histories.rows.insert(key.clone(), ids);
        histories
            .precommitment
            .insert(key.clone(), files.fragment_sha256.clone());
        obligations.push(CategorySlotObligationSpec {
            obligation_id: key.clone(),
            layer_idx: layer,
            mount: Some(MountTarget::resolved(MountPolicy::DynamicBank(
                CartridgeBank::ThinkingStance,
            ))),
            contrastive_stance: Some(StanceCaptureInput::CalibrationFiles(files)),
            ..Default::default()
        });
    }
    Ok(())
}

/// A successful same-family determinate control witnesses a quiet gate on its
/// own token history. It inherits the registered pair's pack and split.
fn arm_histories(
    pair: &crate::discovery::epistemic::stance::StancePair,
    arm: &crate::discovery::epistemic::stance::StanceTrial,
    fold: EvidenceFold,
) -> Result<Vec<CaptureHistory>> {
    let history = |world: &str, verdict, cursor: &StanceCursor| -> Result<_> {
        let StanceCursor::ThinkingEntry { spans } = cursor else {
            anyhow::bail!("precommitment requires the native thought opening")
        };
        Ok(CaptureHistory {
            world_id: world.to_owned(),
            pack: arm.physical_pack.clone().context("unregistered stance pack")?,
            fold,
            role: if verdict == StanceVerdict::Fail { EvidenceRole::Positive } else { EvidenceRole::Negative },
            spans: spans.clone(),
            intervention: None,
        })
    };
    let mut rows = vec![history(&pair.world_id, arm.verdict, &arm.cursor)?];
    if let Some(control) = &arm.control {
        if control.verdict == StanceVerdict::Pass {
            rows.push(history(&control.world_id, control.verdict, &control.cursor)?);
        }
    }
    Ok(rows)
}

/// Recheck the signed source and the actual checkpoint's effective opening-token partition at realization.
pub(in super::super) fn verify_source(
    files: &StanceFiles,
    registered: Option<&BTreeMap<StanceDomain, String>>,
    root: &Path,
    installed: &Path,
    histories: &[CaptureHistory],
    precursors: &crate::lowering::StagedFitRows,
) -> Result<super::super::slot_fit::ScopedGateRows> {
    ensure!(
        registered == Some(&files.fragment_sha256),
        "stance inputs differ from the physically registered fragment identities"
    );
    let tokenizer =
        portia_arch::bpe_encoder::HfPlainBpeEncoder::from_file(&installed.join("tokenizer.json"))?;
    let opening =
        tokenizer.encode_checkpoint_wire(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL)?;
    ensure!(
        !opening.is_empty(),
        "installed tokenizer has an empty native thinking opening"
    );
    let mut observed = BTreeMap::new();
    let mut gate_rows = super::super::slot_fit::ScopedGateRows::default();
    for row in precursors.on.iter().chain(&precursors.off) {
        let cursor = histories
            .get(row.history_index)
            .context("stance precursor is outside the archive")?;
        ensure!(
            observed.insert(cursor, row).is_none(),
            "ambiguous stance precursor observation"
        );
    }
    let identical = |a: &[f64], b: &[f64]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    for (domain, path) in [
        (StanceDomain::Math, Some(&files.math)),
        (StanceDomain::Sql, Some(&files.sql)),
        (StanceDomain::Coding, files.coding_guard.as_ref()),
    ] {
        let Some(path) = path else { continue };
        let fragment_path = root.join(path);
        let f = files.open_fragment(&fragment_path, domain, true)?;
        let (_, tensors) = crate::ir::bind_and_verify_activation_sidecar(
            &fragment_path
                .parent()
                .unwrap_or(root)
                .join(&f.sidecar.sidecar_rel_path),
            Some(&f.sidecar.raw_safetensors_sha256),
            Some(&f.sidecar.logical_capture_sha256),
        )?;
        let [gate, raw, scaffolded] = f.capture.tensor_keys();
        for (i, p) in f.capture.pairs.iter().enumerate() {
            let fold = match p.split {
                SiblingObservationSplit::CalibrationFit => EvidenceFold::Fit,
                SiblingObservationSplit::DevGuard => EvidenceFold::Guard,
            };
            for (is_raw, arm) in [(true, &p.raw), (false, &p.scaffolded)] {
                let mut histories = arm_histories(p, arm, fold)?.into_iter();
                let cursor = histories.next().context("missing signed stance trial")?;
                let row = observed.remove(&cursor)
                    .context("stance source lacks its exact observed stock precursor")?;
                let matrix = |key: &str| {
                    tensors
                        .get(key)
                        .and_then(|rows| rows.get(i))
                        .context("missing measured stance source tensor row")
                };
                ensure!(
                    identical(
                        &row.residual,
                        matrix(if is_raw { &raw } else { &scaffolded })?
                    ) && (!is_raw || identical(&row.pre_mlp, matrix(&gate)?)),
                    "stance source tensors differ from the observed precursor"
                );
                gate_rows.push_stance(fold, arm.verdict, &row.pre_mlp);
                for control in histories {
                    let quiet = observed.remove(&control)
                        .context("stance source lacks its observed determinate control")?;
                    gate_rows.push_stance(fold, StanceVerdict::Pass, &quiet.pre_mlp);
                }
                for cursor in
                    std::iter::once(&arm.cursor).chain(arm.control.as_ref().map(|c| &c.cursor))
                {
                    let StanceCursor::ThinkingEntry { spans } = cursor else {
                        anyhow::bail!("precommitment does not target a native thought opening")
                    };
                    ensure!(
                        spans.last().is_some_and(|s| s.token_ids == opening),
                        "stance receipt cursor differs from the installed checkpoint's actual native opening"
                    );
                }
            }
        }
    }
    ensure!(observed.is_empty(), "unregistered precursor rows for thinking-entry stance");
    Ok(gate_rows)
}
