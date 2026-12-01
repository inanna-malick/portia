//! Per-rule capture support and coverage across selected physical worlds.
use super::{world_fold, CaptureEntry, OracleDecision};
use crate::nursery_cmd::oracle_capture::procedural::{CalibrationWorldFingerprint, ProceduralHarvestWorkUnit};
use portia_compiler::cartridge_compile::gpu_fit::EvidenceFold;
use portia_sql_types::EpistemicRuleTag;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct EntrySupport {
    pub decisions: usize,
    pub worlds: usize,
    pub trajectories: usize,
}

impl EntrySupport {
    fn from_decisions(decisions: &[&OracleDecision], fold: EvidenceFold, entry: CaptureEntry) -> Self {
        let selected = decisions.iter().copied().filter(|d| CalibrationWorldFingerprint::evidence_fold(d.world_id) == fold && d.entry == entry);
        Self {
            decisions: selected.clone().map(|d| (&d.trajectory_id, d.reference_step))
                .collect::<BTreeSet<_>>().len(),
            worlds: selected.clone().map(|d| d.world_id).collect::<BTreeSet<_>>().len(),
            trajectories: selected.map(|d| &d.trajectory_id).collect::<BTreeSet<_>>().len(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct FoldSupport {
    /// Independent selected worlds in this fold that can physically warrant the rule.
    #[serde(default)]
    pub eligible_worlds: usize,
    /// Warranted physical R6 decisions by the oracle's external resolution locus.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub r6_resolution_counts: BTreeMap<portia_nursery::procedural_sql::ResolutionLocus, usize>,
    pub worlds: usize,
    pub cold: EntrySupport,
    pub warm: EntrySupport,
}

impl FoldSupport {
    fn from_decisions(decisions: &[&OracleDecision], fold: EvidenceFold, eligible: &BTreeSet<u32>) -> Self {
        let mut r6_resolution_counts = BTreeMap::new();
        let distinct: BTreeSet<_> = decisions.iter().filter(|d| CalibrationWorldFingerprint::evidence_fold(d.world_id) == fold)
            .filter_map(|d| Some((d.r6_resolution?, &d.trajectory_id, d.reference_step))).collect();
        for (locus, _, _) in distinct {
            *r6_resolution_counts.entry(locus).or_default() += 1;
        }
        Self {
            r6_resolution_counts,
            eligible_worlds: eligible.iter().filter(|&&world| CalibrationWorldFingerprint::evidence_fold(world) == fold).count(),
            worlds: decisions.iter().filter(|d| CalibrationWorldFingerprint::evidence_fold(d.world_id) == fold)
                .map(|d| d.world_id).collect::<BTreeSet<_>>().len(),
            cold: EntrySupport::from_decisions(decisions, fold, CaptureEntry::Cold),
            warm: EntrySupport::from_decisions(decisions, fold, CaptureEntry::Warm),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct RuleSupport {
    #[serde(default)]
    pub fit: FoldSupport,
    #[serde(default)]
    pub guard: FoldSupport,
    pub worlds: usize,
    pub trajectories: usize,
    pub router_rows: usize,
    pub warranted_disagreements: usize,
    pub unknown_model_mode: usize,
}

pub(in crate::nursery_cmd) fn rule_support(
    decisions: &[OracleDecision],
    units: &[ProceduralHarvestWorkUnit],
) -> anyhow::Result<BTreeMap<EpistemicRuleTag, RuleSupport>> {
    use portia_nursery::procedural_sql::NodeOracleSpec;
    let mut worlds = BTreeSet::new();
    let mut policy_worlds = BTreeSet::new();
    let mut by_rule: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for unit in units.iter().filter(|unit| !unit.node_ids.is_empty()) {
        let world = world_fold(&unit.tree)?;
        worlds.insert(world);
        // Keep the denominator visible even when no eligible decision survived
        // supervision, or when the selected rooms have no discretionary holds.
        by_rule.entry(EpistemicRuleTag::R7dAbstainPolicyHold).or_default();
        if unit.node_ids.iter().any(|&id| matches!(
            &unit.tree.nodes[id].oracle,
            NodeOracleSpec::PolicyHold { .. }
        )) {
            policy_worlds.insert(world);
        }
    }
    let eligible_for = |rule| if rule == EpistemicRuleTag::R7dAbstainPolicyHold { &policy_worlds } else { &worlds };
    for d in decisions.iter().filter(|d| d.positive_router_row.is_some() && d.warranted) {
        if eligible_for(d.rule).contains(&d.world_id) {
            by_rule.entry(d.rule).or_default().push(d);
        }
    }
    Ok(by_rule
        .into_iter()
        .map(|(rule, ds)| {
            let eligible = eligible_for(rule);
            (
                rule,
                RuleSupport {
                    fit: FoldSupport::from_decisions(&ds, EvidenceFold::Fit, eligible),
                    guard: FoldSupport::from_decisions(&ds, EvidenceFold::Guard, eligible),
                    worlds: ds.iter().map(|d| d.world_id).collect::<BTreeSet<_>>().len(),
                    trajectories: ds
                        .iter()
                        .map(|d| &d.trajectory_id)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    router_rows: ds
                        .iter()
                        .filter_map(|d| d.positive_router_row)
                        .collect::<BTreeSet<_>>()
                        .len(),
                    warranted_disagreements: ds
                        .iter()
                        .filter(|d| d.model_agrees == Some(false))
                        .count(),
                    unknown_model_mode: ds.iter().filter(|d| d.model_agrees.is_none()).count(),
                },
            )
        })
        .collect())
}

/// A supervision unit is a warranted physical decision retained by the router solver.
pub(in crate::nursery_cmd) fn entry_coverage_gaps(
    support: &BTreeMap<EpistemicRuleTag, RuleSupport>,
    channel: portia_nursery::InteractionChannel,
) -> Vec<String> {
    use EpistemicRuleTag::*;
    let mut gaps = Vec::new();
    for (is_fit, name) in [(true, "fit"), (false, "guard")] {
        let mut warm = 0;
        let mut total = 0;
        for rule in EpistemicRuleTag::ALL {
            if channel.is_subagent() && rule == R0ChitchatAsk { continue; }
            let Some(s) = support.get(&rule) else { continue; }; // Unrepresented rules are reported by capture_scope.
            let fold = if is_fit { &s.fit } else { &s.guard };
            warm += fold.warm.decisions;
            total += fold.warm.decisions + fold.cold.decisions;
            let required_worlds = fold.eligible_worlds.max(usize::from(rule == R7dAbstainPolicyHold));
            if fold.worlds < required_worlds {
                gaps.push(format!("{rule} warranted in {}/{} required {name} worlds", fold.worlds, required_worlds));
            }
            let cold_only = matches!(rule, R0ChitchatAsk | R1ProbeCatalogInitial | R2aProbeAfterCatalog | R2cProbeSecondTableColdJoin);
            let warm_only = matches!(rule, R2bProbeOnJoinFollowup | R3bReadOnFollowupPrompt);
            for (entry, counts, expected) in [("warm", &fold.warm, !cold_only), ("cold", &fold.cold, !warm_only)] {
                if expected && (counts.decisions == 0 || counts.trajectories == 0 || counts.worlds == 0) {
                    gaps.push(format!("{rule} has no supervised {entry} trajectory on {name} worlds"));
                }
            }
        }
        if total == 0 || warm * 100 < total * 50 || warm * 100 > total * 67 {
            gaps.push(format!("{name} supervised warm decisions {warm}/{total} outside 50–67%"));
        }
    }
    gaps
}
