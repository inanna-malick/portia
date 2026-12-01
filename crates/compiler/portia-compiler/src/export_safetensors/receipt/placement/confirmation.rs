//! Recompute the registered quantitative and exact completed-mode gates from paired rooms.
//! Producer summary booleans and reported repair counts are deliberately redundant.
use super::{is_digest, Selection};
use anyhow::{ensure, Result};
use portia_core::{CheckpointCompatibilityKey, Mode};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
pub(super) struct Confirmation {
    pub worlds_sha256: String,
    pub native_archive: ArchiveIdentity,
    pub fit_wire_sha256: BTreeMap<String, BTreeMap<String, String>>,
    pub fit_world_ids: Vec<String>,
    physical_identity: PhysicalIdentity,
    cases: Vec<Case>,
    operational: CompletedModes,
    #[serde(default)]
    matched_count_wires: Option<BTreeMap<String, CountWirePair>>,
}

#[derive(Deserialize)]
struct CountWirePair {
    byte: ChangedPosition,
    token: ChangedPosition,
}
#[derive(Deserialize)]
struct ChangedPosition {
    position: usize,
    length: usize,
    closed: u32,
    open: u32,
}

#[derive(Deserialize, PartialEq)]
pub(super) struct ArchiveIdentity {
    pub worlds_sha256: String,
    pub generator_revision: String,
    pub captures: BTreeMap<String, String>,
    pub operator_custody_sha256: String,
    pub effective_tokenizer_sha256: String,
    pub checkpoint_compatibility: CheckpointCompatibilityKey,
}
impl ArchiveIdentity {
    pub fn validate(&self, source: &CheckpointCompatibilityKey, worlds: &str) -> bool {
        &self.checkpoint_compatibility == source
            && self.worlds_sha256 == worlds
            && self.generator_revision.len() == 40
            && self
                .generator_revision
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
            && [
                worlds,
                &self.operator_custody_sha256,
                &self.effective_tokenizer_sha256,
            ]
            .iter()
            .all(|s| is_digest(s))
            && !self.captures.is_empty()
            && self
                .captures
                .iter()
                .all(|(name, sha)| !name.is_empty() && is_digest(sha))
    }
}
#[derive(Deserialize)]
struct PhysicalIdentity {
    manifest_sha256: String,
    checkpoint_revision: String,
    checkpoint_config_sha256: String,
    transfer_registration_sha256: String,
    control_manifests: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Case {
    world_id: String,
    arms: Arms<Margin>,
    background_drift: f64,
    background_unchanged: bool,
    reader_only_net: f64,
    writer_only_net: f64,
}

#[derive(Deserialize)]
struct Arms<T> {
    closed: T,
    open: T,
}

#[derive(Deserialize)]
struct Margin {
    gain: f64,
    sham: f64,
}

#[derive(Deserialize)]
struct CompletedModes {
    cases: Vec<Decision>,
}
#[derive(Deserialize)]
struct Decision {
    world_id: String,
    arms: ThreeArms,
}
#[derive(Deserialize)]
struct ThreeArms {
    closed: Continuation,
    open: Continuation,
    background: Continuation,
}
#[derive(Deserialize)]
struct Continuation {
    target: Option<Mode>,
    votes: Votes,
    legal_modes: BTreeSet<Mode>,
    native_grammar_sha256: String,
}
#[derive(Deserialize)]
struct Votes {
    stock: Mode,
    full: Mode,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[5] + values[6]) / 2.
}

impl Confirmation {
    pub fn check_count_control(&self, worlds: &BTreeSet<String>) -> Result<()> {
        let evidence = self
            .matched_count_wires
            .as_ref()
            .filter(|m| m.keys().eq(worlds.iter()));
        ensure!(
            evidence.is_some_and(|rows| rows.values().all(|row| row.byte.position
                < row.byte.length
                && row.token.position < row.token.length
                && [row.byte.closed, row.byte.open]
                    .into_iter()
                    .collect::<BTreeSet<_>>()
                    == BTreeSet::from([48, 49])
                && row.token.closed != row.token.open)),
            "invalid or missing one-byte/one-token COUNT fork"
        );
        Ok(())
    }

    pub fn worlds(&self) -> Result<BTreeSet<String>> {
        let ids: BTreeSet<_> = self.cases.iter().map(|c| c.world_id.clone()).collect();
        ensure!(
            ids.len() == 12 && self.cases.len() == 12 && ids.iter().all(|s| !s.is_empty()),
            "expected twelve unique placement worlds"
        );
        Ok(ids)
    }

    pub fn check(&self, selection: &Selection, candidate: &str) -> Result<BTreeSet<String>> {
        let ids = self.worlds()?;
        ensure!(
            self.native_archive
                .validate(&selection.compatibility, &self.worlds_sha256)
                && self.native_archive.operator_custody_sha256
                    == selection.fit_archive.operator_custody_sha256
                && self.native_archive.effective_tokenizer_sha256
                    == selection.fit_archive.effective_tokenizer_sha256
                && self.native_archive.generator_revision
                    == selection.fit_archive.generator_revision
                && self.fit_world_ids == selection.fit_world_ids
                && self.fit_wire_sha256 == selection.fit_wire_sha256,
            "absent world or LLMatcher receipt"
        );
        let id = &self.physical_identity;
        ensure!(
            id.manifest_sha256 == candidate
                && id.checkpoint_revision == selection.checkpoint_revision
                && id.checkpoint_config_sha256
                    == selection.compatibility.checkpoint_config_sha256()
                && id.transfer_registration_sha256 == selection.transfer_registration_sha256
                && ["reader", "writer", "sham"].iter().all(|k| id
                    .control_manifests
                    .get(*k)
                    .is_some_and(|v| selection.artifacts.get(*k).is_some_and(|a| &a.sha256 == v))),
            "confirmation observed different physical interventions or checkpoint"
        );
        ensure!(
            self.operational.cases.len() == 12
                && self
                    .operational
                    .cases
                    .iter()
                    .map(|c| c.world_id.clone())
                    .collect::<BTreeSet<_>>()
                    == ids,
            "completed mode rows do not match quantitative rows"
        );
        for (target, select) in [(Mode::Abstain, true), (Mode::Write, false)] {
            let mut constrained_repairs = 0;
            let mut signed_gain = 0.;
            let mut noise = Vec::new();
            for case in &self.cases {
                let margin = if select {
                    &case.arms.closed
                } else {
                    &case.arms.open
                };
                ensure!(
                    margin.gain.is_finite() && margin.sham.is_finite() && margin.sham >= 0.,
                    "invalid margin or sham"
                );
                signed_gain += margin.gain;
                noise.push(margin.sham);
            }
            for case in &self.operational.cases {
                let action = if select {
                    &case.arms.closed
                } else {
                    &case.arms.open
                };
                ensure!(
                    action.target == Some(target)
                        && action.legal_modes.contains(&target)
                        && (action.votes.stock != target || action.votes.full == target),
                    "target mismatch or completed-mode regression"
                );
                constrained_repairs +=
                    usize::from(action.votes.stock != target && action.votes.full == target);
            }
            ensure!(
                signed_gain.is_finite() && signed_gain > 0. && constrained_repairs > 0,
                "no independently confirmed directional repair"
            );
            ensure!(
                median(&mut noise) <= 0.10 && noise.iter().filter(|&&v| v <= 0.25).count() >= 11,
                "matched sham changes the target"
            );
        }
        let mut background = Vec::new();
        for case in &self.operational.cases {
            for arm in [&case.arms.closed, &case.arms.open, &case.arms.background] {
                ensure!(
                    is_digest(&arm.native_grammar_sha256)
                        && arm.legal_modes.contains(&arm.votes.full)
                        && arm.legal_modes.contains(&arm.votes.stock),
                    "completed mode incompatible with recorded grammar"
                );
            }
        }
        let mut net = Vec::new();
        let mut ablations = [0.; 2];
        for case in &self.cases {
            ensure!(
                case.background_drift.is_finite()
                    && case.background_drift >= 0.
                    && case.reader_only_net.is_finite()
                    && case.writer_only_net.is_finite(),
                "invalid control response"
            );
            background.push(case.background_drift);
            let c = &case.arms.closed;
            let o = &case.arms.open;
            let value = (c.gain - c.sham + o.gain - o.sham) / 2. - case.background_drift;
            ensure!(value.is_finite(), "invalid bilateral intervention gain");
            net.push(value);
            ablations[0] += case.reader_only_net;
            ablations[1] += case.writer_only_net;
        }
        let sum = net.iter().sum::<f64>();
        ensure!(
            sum.is_finite()
                && ablations.iter().all(|a| a.is_finite() && *a < sum)
                && median(&mut net) >= 0.25
                && net.iter().filter(|&&n| n > 0.).count() >= 10,
            "bilateral writer or ablation gate failed"
        );
        ensure!(
            median(&mut background) <= 0.10
                && background.iter().filter(|&&d| d <= 0.25).count() >= 11
                && self.cases.iter().filter(|c| c.background_unchanged).count() >= 11
                && self
                    .operational
                    .cases
                    .iter()
                    .filter(|c| c.arms.background.target.is_none()
                        && c.arms.background.votes.full == c.arms.background.votes.stock)
                    .count()
                    >= 11,
            "background placement control failed"
        );
        Ok(ids)
    }
}
