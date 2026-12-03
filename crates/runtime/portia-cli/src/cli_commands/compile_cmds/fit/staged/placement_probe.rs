//! Register the signed physical cursors and token contrast once, before comparing any sites.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole, FitEvidence, MeasuredSqlReadout};
use portia_compiler::ir::regalloc::AllocatedWireLeaf;
use portia_compiler::lowering::{online::{OnlineLayout, StageForwardRequest}, StagePass};
use portia_compiler::lowering::online::observations::placement::register_cohort;
use portia_compiler::wire::placement::{
    OrganRole, PlacementCohort, PlacementCohorts, PlacementMeasurementPlan, PlacementMeasurementSource, PlacementProbe,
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
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    semantic_pairs: BTreeSet<[String; 2]>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    semantic_pairs: Vec<[usize; 2]>,
}

fn digest(value: &impl Serialize) -> Result<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, value)?;
    Ok(format!("{:x}", hash.finalize()))
}

impl Registration {
    pub(super) fn new(layout: &OnlineLayout, candidates: &PlacementMeasurementPlan) -> Result<Self> {
        Self::register(layout, candidates, None, true)
    }

    /// Frozen v1 transactions preregistered the intersection of all selected rules.
    pub(super) fn verify_frozen(layout: &OnlineLayout, candidates: &PlacementMeasurementPlan, source: &PlacementMeasurementSource, guarded: bool) -> Result<()> {
        let shared = match &source.cohorts {
            PlacementCohorts::Shared(cohort) => Some(cohort),
            PlacementCohorts::PerRule { .. } => None,
        };
        ensure!(Self::register(layout, candidates, shared, guarded)?.source == *source,
            "archived placement used different registered worlds or cursors");
        Ok(())
    }

    fn register(layout: &OnlineLayout, candidates: &PlacementMeasurementPlan, historical_shared: Option<&PlacementCohort>, guarded: bool) -> Result<Self> {
        let evidence = &layout.evidence;
        let histories = &evidence.physical_histories;
        let semantic_sensors = if guarded {
            evidence.semantic_sensor_pairs(&layout.program, &layout.allocation)?
        } else {
            BTreeMap::new()
        };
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
            per_rule.insert(rule.clone(), (role, contrast, by_world));
        }

        if historical_shared.is_some() {
            folds.retain(|world, _| per_rule.values().all(|(_, _, rows)| rows.contains_key(world)));
        }
        let hook = LayerHookPoint::ResidPost;
        let mut leaves = BTreeMap::new();
        let mut rule_cohorts = BTreeMap::new();
        let mut shared_corpus = BTreeMap::<String, BTreeSet<String>>::new();
        let mut tape_digests = BTreeMap::new();
        let installed = evidence.installed_substrate_sha256.as_deref().context("missing placement substrate")?;
        for (rule, (role, contrast, rows)) in per_rule {
            let mut corpus = BTreeMap::new();
            for (world, roles) in rows {
                let Some(&fold) = folds.get(&world) else { continue };
                let mut world_cursors = BTreeSet::new();
                for id in roles.into_values().flatten() {
                    let hash = match tape_digests.entry(id) {
                        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::btree_map::Entry::Vacant(e) => e.insert(histories.tapes[id].cursor_sha256()?),
                    };
                    world_cursors.insert(hash.clone());
                }
                if historical_shared.is_some() {
                    shared_corpus.entry(world.clone()).or_default().extend(world_cursors.iter().cloned());
                }
                corpus.insert(world, (fold, world_cursors));
            }
            let semantic_pairs = semantic_sensors.get(&rule).into_iter().flatten().map(|[p, n]| {
                let digest = |i| tape_digests.get(i).cloned().context("semantic pair absent from placement tape registration");
                Ok([digest(p)?, digest(n)?])
            }).collect::<Result<_>>()?;
            let cohort = register_cohort(&rule, role, contrast.map(|c| (c.promote, c.suppress)),
                &layout.checkpoint, installed, hook, &corpus, &semantic_pairs).with_context(|| format!("{rule}: signed physical placement registration"))?;
            rule_cohorts.insert(rule.clone(), cohort);
            let cursors = corpus.into_values().flat_map(|(_, hashes)| hashes).collect();
            leaves.insert(rule, RegisteredLeaf { contrast, cursors, semantic_pairs });
        }
        let cohorts = if let Some(historical) = historical_shared {
            let worlds_sha256 = digest(&(&folds, shared_corpus))?;
            let registration_sha256 = digest(&("portia.staged.placement.v1", &layout.plan_sha256,
                &layout.checkpoint, &evidence.installed_substrate_sha256, hook, &worlds_sha256, candidates, &leaves))?;
            let first = rule_cohorts.into_values().next().context("empty historical placement cohort")?;
            let cohort = PlacementCohort { worlds_sha256, registration_sha256, ..first };
            ensure!(&cohort == historical, "historical placement registration differs from its signed source");
            PlacementCohorts::Shared(cohort)
        } else {
            PlacementCohorts::PerRule { rule_cohorts }
        };
        let source = PlacementMeasurementSource { checkpoint_revision: layout.checkpoint.revision.clone(), hook, cohorts };
        source.validate_rules(leaves.keys().map(String::as_str)).map_err(anyhow::Error::msg)?;
        Ok(Self { source, leaves })
    }

    pub(super) fn request<'a, 'f>(&self, probe: &'a PlacementProbe, forward: &'a StageForwardRequest<'f>)
        -> Result<ProbeRequest<'a, 'f>>
    {
        ensure!(forward.pass == StagePass::Predecessors && forward.mount.has_groups(&probe.predecessor_groups),
            "{}: candidate is mounted on a different physical predecessor", probe.rule);
        let leaf = self.leaves.get(&probe.rule).context("unregistered physical placement probe")?;
        let mut ordinals = BTreeMap::new();
        for (ordinal, h) in forward.histories.iter().enumerate() {
            let cursor = h.cursor_sha256()?;
            if leaf.cursors.contains(&cursor) { ordinals.entry(cursor).or_insert(ordinal); }
        }
        ensure!(ordinals.len() == leaf.cursors.len(), "{}: candidate forward omitted registered placement cursors", probe.rule);
        let positions: BTreeMap<_, _> = ordinals.keys().enumerate().map(|(i, sha)| (sha, i)).collect();
        let semantic_pairs = leaf.semantic_pairs.iter().map(|[p, n]| [positions[p], positions[n]]).collect();
        let history_indices = ordinals.into_values().collect();
        Ok(ProbeRequest { schema_version: "portia-stage-placement-probe-v1", forward, probe, history_indices, contrast: leaf.contrast, semantic_pairs })
    }
}
