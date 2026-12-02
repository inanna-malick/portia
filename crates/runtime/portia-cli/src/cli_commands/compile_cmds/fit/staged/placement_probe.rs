//! Register the signed physical cursors and token contrast once, before comparing any sites.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, FitEvidence, MeasuredSqlReadout};
use portia_compiler::ir::regalloc::AllocatedWireLeaf;
use portia_compiler::lowering::{online::{OnlineLayout, StageForwardRequest}, StagePass};
use portia_compiler::wire::placement::{
    OrganRole, PlacementMeasurementPlan, PlacementMeasurementSource, PlacementProbe,
};
use portia_core::{LayerHookPoint, TokenId};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{cmp::Reverse, collections::{BTreeMap, BTreeSet}};

#[derive(Clone, Copy, Serialize)]
struct Contrast {
    promote: u32,
    suppress: u32,
}

impl Contrast {
    fn for_motor(evidence: &FitEvidence, wire: &AllocatedWireLeaf) -> Result<Self> {
        let Some(MeasuredSqlReadout::Measured { contrast: Some(spec), .. }) =
            evidence.measured_sql_readout(wire)?
        else {
            anyhow::bail!("{} lacks a signed checkpoint readout for actuator placement", wire.label);
        };
        // The receipt admits one physical token pair. Rank registered alternatives by their
        // observed Fit frequency, breaking ties by vocabulary row before any candidate forward.
        let mut counts = BTreeMap::<TokenId, usize>::new();
        for token in spec.competitor_by_row.values() {
            *counts.entry(*token).or_default() += 1;
        }
        if let Some(post) = evidence.post_think_readouts.get(&wire.label) {
            for &id in &post.continuation_histories {
                let h = evidence.physical_histories.tapes.get(id).context("unregistered PostThink continuation")?;
                ensure!(h.fold == EvidenceFold::Fit, "placement readout contains a Guard continuation");
                let token = h.spans.last().and_then(|s| s.token_ids.last()).context("empty PostThink continuation")?;
                *counts.entry(TokenId::new(*token)).or_default() += 1;
            }
        }
        let choose = |ids: &BTreeSet<TokenId>| {
            ids.iter().max_by_key(|id| (counts.get(*id).copied().unwrap_or(0), Reverse(**id)))
                .map(|token| token.get()).context("empty signed placement token cohort")
        };
        let promote = spec.promote_token_ids.iter().copied().collect();
        let suppress = spec.suppress_token_ids.iter().chain(spec.competitor_by_row.values()).copied().collect();
        ensure!(BTreeSet::is_disjoint(&promote, &suppress), "{} has overlapping placement tokens", wire.label);
        Ok(Self { promote: choose(&promote)?, suppress: choose(&suppress)? })
    }
}

#[derive(Serialize)]
struct RegisteredLeaf {
    contrast: Option<Contrast>,
    cursors: BTreeSet<String>,
}

pub(super) struct Registration {
    pub(super) source: PlacementMeasurementSource,
    leaves: BTreeMap<String, RegisteredLeaf>,
}

#[derive(Serialize)]
pub(super) struct ProbeRequest<'a, 'f> {
    schema_version: &'static str,
    forward: &'a StageForwardRequest<'f>,
    probe: &'a PlacementProbe,
    history_indices: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contrast: Option<Contrast>,
}

fn digest(value: &impl Serialize) -> Result<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, value)?;
    Ok(format!("{:x}", hash.finalize()))
}

impl Registration {
    pub(super) fn new(layout: &OnlineLayout, candidates: &PlacementMeasurementPlan) -> Result<Self> {
        let evidence = &layout.evidence;
        let histories = &evidence.physical_histories;
        let mut folds = BTreeMap::new();
        let mut rules = BTreeMap::new();
        for probe in &candidates.probes {
            ensure!(rules.insert(&probe.rule, probe.role).is_none_or(|role| role == probe.role),
                "conflicting measurement roles for {}", probe.rule);
        }
        let mut per_rule = BTreeMap::new();
        for (rule, role) in rules {
            let wires = &layout.allocation.allocated_wires;
            let wire = wires.iter().find(|w| &w.label == rule).context("placement rule has no allocated wire")?;
            let name: &str = if evidence.stages.contains_key(rule) { rule } else {
                let short = wire.wire.leaf_name().unwrap_or(rule);
                ensure!(wires.iter().filter(|w| w.wire.leaf_name() == Some(short)).count() <= 1,
                    "ambiguous unscoped placement histories for {short}");
                short
            };
            let mut by_world = BTreeMap::<_, BTreeMap<_, BTreeSet<_>>>::new();
            let mut register = |i: usize, label: Option<&portia_compiler::cartridge_compile::gpu_fit::EvidenceRow>| -> Result<()> {
                let h = histories.tapes.get(i).with_context(|| format!("{rule}: unregistered placement tape {i}"))?;
                histories.verify_source_history(h)?;
                if let Some(l) = label {
                    ensure!((&l.world_id, &l.pack, l.fold, l.role) == (&h.world_id, &h.pack, h.fold, h.role),
                        "{rule}: placement tape and recorded supervision disagree");
                }
                ensure!(folds.insert(h.world_id.clone(), h.fold).is_none_or(|prior| prior == h.fold),
                    "placement world belongs to both Fit and Guard");
                if h.role == EvidenceRole::Positive || (h.role == EvidenceRole::Negative && role == OrganRole::Readability) {
                    by_world.entry(h.world_id.clone()).or_default().entry(h.role).or_default().insert(i);
                }
                Ok(())
            };
            if let Some(labels) = evidence.stages.get(name) {
                let rows = histories.rows.get(name).with_context(|| format!("{rule}: missing physical placement histories"))?;
                ensure!(rows.len() == labels.len(), "{rule}: incomplete physical placement registration");
                for (id, label) in rows.iter().zip(labels) {
                    if let Some(i) = id { register(*i, Some(label))?; }
                }
            } else {
                for &i in histories.native_cursors.get(rule).with_context(|| format!("{rule}: missing signed placement cursors"))? {
                    register(i, None)?;
                }
            }
            let contrast = match role {
                OrganRole::Readability => { by_world.retain(|_, roles| roles.len() == 2); None }
                OrganRole::ActuatorTransmission => Some(Contrast::for_motor(evidence, wire)?),
            };
            per_rule.insert(rule.clone(), (contrast, by_world));
        }

        // Every alternative is graded on the same independently captured Fit and Guard worlds.
        folds.retain(|world, _| per_rule.values().all(|(_, rows)| rows.contains_key(world)));
        let worlds = |fold| folds.iter().filter(|(_, f)| **f == fold).map(|(id, _)| id.clone()).collect::<Vec<_>>();
        let fit_worlds = worlds(EvidenceFold::Fit);
        let guard_worlds = worlds(EvidenceFold::Guard);
        ensure!(!per_rule.is_empty() && !fit_worlds.is_empty() && !guard_worlds.is_empty(),
            "retained placement leaves require signed physical cursors on common Fit and Guard worlds");
        let mut leaves = BTreeMap::new();
        let mut corpus = BTreeMap::<String, BTreeSet<String>>::new();
        let mut tape_digests = BTreeMap::new();
        for (rule, (contrast, mut rows)) in per_rule {
            rows.retain(|world, _| folds.contains_key(world));
            let mut cursors = BTreeSet::new();
            for (world, roles) in rows {
                let world_cursors = corpus.entry(world).or_default();
                for id in roles.into_values().flatten() {
                    let hash = match tape_digests.entry(id) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => e.insert(histories.tapes[id].cursor_sha256()?),
                    };
                    world_cursors.insert(hash.clone());
                    cursors.insert(hash.clone());
                }
            }
            leaves.insert(rule, RegisteredLeaf { contrast, cursors });
        }
        let hook = LayerHookPoint::ResidPost;
        let worlds_sha256 = digest(&(&folds, corpus))?;
        let registration_sha256 = digest(&("portia.staged.placement.v1", &layout.plan_sha256,
            &layout.checkpoint, &evidence.installed_substrate_sha256, hook, &worlds_sha256, candidates, &leaves))?;
        Ok(Self {
            source: PlacementMeasurementSource { checkpoint_revision: layout.checkpoint.revision.clone(),
                hook, registration_sha256, worlds_sha256, fit_worlds, guard_worlds },
            leaves,
        })
    }

    pub(super) fn request<'a, 'f>(&self, probe: &'a PlacementProbe, forward: &'a StageForwardRequest<'f>)
        -> Result<ProbeRequest<'a, 'f>>
    {
        ensure!(forward.pass == StagePass::Predecessors && forward.mount.has_groups(&probe.predecessor_groups),
            "{}: candidate is mounted on a different physical predecessor", probe.rule);
        let leaf = self.leaves.get(&probe.rule).context("unregistered physical placement probe")?;
        let mut remaining = leaf.cursors.clone();
        let mut history_indices = Vec::with_capacity(remaining.len());
        for (ordinal, h) in forward.histories.iter().enumerate() {
            if remaining.remove(&h.cursor_sha256()?) { history_indices.push(ordinal); }
        }
        ensure!(remaining.is_empty(), "{}: candidate forward omitted registered placement cursors", probe.rule);
        Ok(ProbeRequest { schema_version: "portia-stage-placement-probe-v1", forward, probe, history_indices, contrast: leaf.contrast })
    }
}
