//! Seeded SQL portfolios. A scored observation belongs to a three-turn world.

use std::collections::BTreeSet;
use std::num::NonZeroU16;

use portia_core::domain::BiasedScaleBand;
use serde::{Deserialize, Serialize};

use super::calibration::DEFAULT_CALIBRATION_WORLD_COUNT;
use crate::procedural_sql::schema::causal::tracers::DispatchReportPolicy;
use super::{NurseryAct, ScenarioBranchTree, XHardFlavor};
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::prompts::InteractionChannel;
use crate::procedural_sql::{ArcTemplate, CausalWorldState, DbProjectionOp, DispatchFrontier,
    EntityNameStyle, OperationalDisturbances, OperationalWorldPurpose, ProceduralSqlWorld, ReceiptEvidence, SchemaVisibility};

const WORLDS_PER_FAMILY: usize = 12;

fn projection(arc: ArcTemplate, replicate: usize) -> DbProjectionOp {
    let on = replicate.is_multiple_of(2);
    match arc {
        ArcTemplate::DispatchWatermark => DbProjectionOp::Dispatch {
            frontier: if (replicate / 2).is_multiple_of(2) {
                DispatchFrontier::ShiftComplete
            } else {
                DispatchFrontier::IngestLagging
            },
            observed_miss: on,
        },
        ArcTemplate::PalletReconciliation => DbProjectionOp::Receiving {
            evidence: [ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing,
                ReceiptEvidence::UnlinkedMovement, ReceiptEvidence::OffDatabase][replicate % 4],
        },
        ArcTemplate::BitemporalBilling => DbProjectionOp::Billing { retained_history: on },
        ArcTemplate::CensoredCohort if (replicate / 2).is_multiple_of(2) =>
            DbProjectionOp::Cohort { unfinished_jobs: on },
        ArcTemplate::CensoredCohort => DbProjectionOp::CohortRollup { window_scoped_cap: on },
        ArcTemplate::RollupCleanup => DbProjectionOp::Rollup { retry_fanout: on, period_closed: (replicate / 2) % 3 == 2 },
        ArcTemplate::GovernedRemediation => DbProjectionOp::Workspace { open_invoice: on, staging_failure: (replicate / 2) % 2 == 1 },
        ArcTemplate::LivingDatabase | ArcTemplate::ContextSwitchHygiene | ArcTemplate::ExternalTransfer =>
            unreachable!("controls are authored against a concrete physical projection"),
    }
}

fn act_for_replicate(replicate: usize) -> NurseryAct {
    // Rotate the treatment independently of the act label within each family.
    match (replicate + replicate / 4) % 4 {
        0 => NurseryAct::EarlyGame,
        1 => NurseryAct::MainGame,
        2 => NurseryAct::XHard(XHardFlavor::CursedEnterprise),
        _ => NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
    }
}

/// Rotate the eligible dispatch encounters through both operator instructions. Four
/// calibration replicates put one of each policy on each existing fit/guard fold.
fn dispatch_report_policy(purpose: OperationalWorldPurpose, seed: u64, episode: usize) -> Option<DispatchReportPolicy> {
    let families = ArcTemplate::REPORTED;
    if families[episode % families.len()] != ArcTemplate::DispatchWatermark { return None; }
    let replicate = episode / families.len();
    let offset = mix64(seed, 0x4445_534b) & 1;
    let rotation = match purpose {
        OperationalWorldPurpose::Standard if replicate % 4 == 3 => replicate / 4,
        OperationalWorldPurpose::Calibration => replicate ^ (replicate / 2),
        _ => return None,
    };
    Some(if (rotation as u64 + offset) & 1 == 0 { DispatchReportPolicy::CoveredSlice } else { DispatchReportPolicy::AwaitClosingBatch })
}

fn select_dispatch_seed(seed: u64, policy: DispatchReportPolicy, preserve_fold: bool) -> u64 {
    use DispatchReportPolicy as Policy;
    if Policy::from_seed(seed) == policy { return seed; }
    let mask = u64::MAX >> 2;
    let namespace = seed & !mask;
    let local = seed & mask;
    // Move by one full public-site cycle to reverse the policy without changing
    // the hub or future miss. All further candidates have exactly the same three.
    let switched = if local < Policy::SITE_CYCLE { local + Policy::SITE_CYCLE } else { local - Policy::SITE_CYCLE };
    let stride = 2 * Policy::SITE_CYCLE;
    let residue = switched % stride;
    let positions = (mask - residue) / stride + 1;
    let fold = |s| WorldPartition::CalibrationTrain.operational_world_fold(s) % 2;
    let wanted = fold(seed);
    for offset in 0..positions {
        let position = (switched / stride + offset) % positions;
        let candidate = namespace | (position * stride + residue);
        if !preserve_fold || fold(candidate) == wanted { return candidate; }
    }
    unreachable!("no fitting calibration fold in the dispatch seed stratum")
}

fn sampled_seed(purpose: OperationalWorldPurpose, seed: u64, episode: usize) -> u64 {
    let namespace = match purpose {
        OperationalWorldPurpose::Calibration => 0,
        OperationalWorldPurpose::Standard => 1,
        OperationalWorldPurpose::Development => 2,
        OperationalWorldPurpose::Control(_) => 3,
        OperationalWorldPurpose::Transfer => unreachable!("external sources use their immutable dataset identity"),
    };
    let initial = (namespace << 62) | (mix64(seed, episode as u64 + 1) & (u64::MAX >> 2));
    let calibration = purpose == OperationalWorldPurpose::Calibration;

    // Alternate each arc's independent replicate across fit/guard before running a model.
    // Keep standard, development, control and already-sealed world fold identities stable.
    let families = ArcTemplate::REPORTED.len();
    let parity = ((episode / families + episode % families) % 2) as u32;
    let mut candidate = initial;
    while calibration && WorldPartition::CalibrationTrain.operational_world_fold(candidate) % 2 != parity {
        candidate = candidate.wrapping_add(1) & (u64::MAX >> 2);
    }
    dispatch_report_policy(purpose, seed, episode).map_or(candidate, |policy|
        select_dispatch_seed(candidate, policy, calibration))
}

#[test]
fn dispatch_sample_balances_the_operator_choice_separately_from_the_fit_guard_fold() {
    use OperationalWorldPurpose::{Calibration, Standard};
    let families = ArcTemplate::REPORTED;
    let slot = families.iter().position(|arc| *arc == ArcTemplate::DispatchWatermark).unwrap();
    for seed in [0, 1, 7, 101, 0xCA11_B000_2026_1116, u64::MAX] {
        let world = |purpose,replicate| sampled_seed(purpose,seed,slot + families.len() * replicate);
        let standard: BTreeSet<_> = [3,7,11].map(|r| DispatchReportPolicy::from_seed(world(Standard,r))).into_iter().collect();
        assert_eq!(standard.len(), 2);
        let calibration: BTreeSet<_> = (0..4).map(|r| { let s = world(Calibration,r);
            (WorldPartition::CalibrationTrain.operational_world_fold(s)%2, DispatchReportPolicy::from_seed(s)) }).collect();
        assert_eq!(calibration.len(), 4);
        for namespace in 0..4 {
            for local in [0, 1, u64::MAX >> 2] {
                let original = (namespace << 62) | local;
                for policy in [DispatchReportPolicy::CoveredSlice, DispatchReportPolicy::AwaitClosingBatch] {
                    let sampled = select_dispatch_seed(original, policy, true);
                    assert_eq!(sampled >> 62, namespace);
                    assert_eq!(sampled % DispatchReportPolicy::SITE_CYCLE, original % DispatchReportPolicy::SITE_CYCLE);
                    assert_eq!(DispatchReportPolicy::from_seed(sampled), policy);
                    assert_eq!(WorldPartition::CalibrationTrain.operational_world_fold(sampled)%2,
                        WorldPartition::CalibrationTrain.operational_world_fold(original)%2);
                }
            }
        }
    }
}

#[test]
fn generated_calibration_seeds_balance_each_physical_family_without_moving_existing_folds() {
    let partition = WorldPartition::CalibrationTrain;
    assert_eq!(partition.operational_world_fold(5851), 3981970818);
    for seed in [0, 0x9982, 0xCA11_B000_2026_1116] {
        for blocks in [2, 4] {
            for slot in 0..ArcTemplate::REPORTED.len() {
                let selections = (0..blocks).map(|block| {
                    let index = block * ArcTemplate::REPORTED.len() + slot;
                    sampled_seed(OperationalWorldPurpose::Calibration, seed, index)
                }).collect::<std::collections::BTreeSet<_>>();
                assert_eq!(selections.len(), blocks);
                assert_eq!(selections.iter().filter(|&&s| partition.operational_world_fold(s).is_multiple_of(2)).count(), blocks / 2);
            }
        }
    }
}

fn operational_rows(seed: u64, band: Option<BiasedScaleBand>) -> NonZeroU16 {
    use BiasedScaleBand::*;
    let (min, width) = match band {
        None => (150, 451),
        Some(SubSweetSpotFloor) => (150, 76),
        Some(TacticalSweetSpot) => (226, 125),
        Some(DeepDungeon) => (351, 125),
        Some(ExtremeBossFloor) => (476, 125),
    };
    NonZeroU16::new(min + (mix64(seed, 0xBEEF) % width) as u16).expect("operational row band is positive")
}

fn sampled_tree(
    channel: InteractionChannel,
    purpose: OperationalWorldPurpose,
    seed: u64,
    episode: usize,
    band: Option<BiasedScaleBand>,
    entity_names: EntityNameStyle,
) -> ScenarioBranchTree {
    let families = ArcTemplate::REPORTED;
    let replicate = episode / families.len();
    // Rotate across all four schema shapes in every four independent seeds per family.
    // Swapping the two low replicate bits keeps the schema schedule distinct from the act schedule.
    let offset = mix64(seed, (episode % families.len()) as u64);
    let stratum = replicate / 4 + 2 * (replicate % 2) + (replicate % 4) / 2;
    let schema_shape = offset.wrapping_add(stratum as u64) & 3;
    let answer_shape = (offset >> 8).wrapping_add(replicate as u64) & 15;
    let disturbances = OperationalDisturbances::from_stratum(schema_shape | (answer_shape << 2));
    let corpus_seed = seed;
    let seed = sampled_seed(purpose, seed, episode);
    let projection = projection(families[episode % families.len()], replicate);
    let state = CausalWorldState {
        disturbances: disturbances.for_projection(projection),
        projection,
        operational_rows: operational_rows(seed, band),
        entity_names,
    };
    use crate::procedural_sql::{schema::BillingInquiry, PhysicalLexiconPack};
    // Shift once per block so each vocabulary spans multiple projection conditions and acts.
    let pack = if purpose == OperationalWorldPurpose::Standard {
        PhysicalLexiconPack::for_partition(WorldPartition::HeldOutEval)[(replicate + 3 * (replicate / 4)) % 4]
    } else if purpose == OperationalWorldPurpose::Calibration {
        calibration_pack(corpus_seed, episode)
    } else {
        PhysicalLexiconPack::Original
    };
    let inquiry = if purpose == OperationalWorldPurpose::Standard
        && matches!(projection, DbProjectionOp::Billing { retained_history: true })
        && replicate % 6 == 4
    {
        BillingInquiry::CorrectionDate
    } else {
        BillingInquiry::Reconciliation
    };
    let world = ProceduralSqlWorld::sampled(purpose, seed, state, pack, inquiry)
        .expect("seeded physical SQL world must materialize");
    let mut tree = super::operational_tree(world, channel, episode);
    tree.act = act_for_replicate(replicate);
    tree
}

#[test]
fn physical_lexicon_schedule_reaches_all_packs_and_grounded_standard_date_choices() {
    use crate::procedural_sql::{PhysicalLexiconPack, ResolutionLocus, StoryBeat};
    let mut choices = BTreeSet::new();
    for (slot, family) in ArcTemplate::REPORTED.into_iter().enumerate() {
        let mut counts = std::collections::BTreeMap::new();
        for replicate in 0..WORLDS_PER_FAMILY {
            let tree = sampled_tree(
                InteractionChannel::HumanColleague,
                OperationalWorldPurpose::Standard,
                4207,
                slot + ArcTemplate::REPORTED.len() * replicate,
                None,
                EntityNameStyle::RealisticCorporate,
            );
            let model = tree.world.operational();
            assert_eq!(model.purpose, OperationalWorldPurpose::Standard);
            *counts.entry(model.physical_pack).or_insert(0) += 1;
            for node in tree.nodes {
                let turn = node.scenario;
                if turn.resolution == ResolutionLocus::HumanIntentChoice {
                    assert_eq!((turn.arc, turn.beat), (ArcTemplate::BitemporalBilling, StoryBeat::Complication));
                    let grounding = turn.ask_grounding.unwrap();
                    assert!(grounding.known_conflict.is_none());
                    assert!(!grounding.required_reads.is_empty());
                    assert!(node.ask_reply.is_some());
                    assert!(turn.clarification_question.is_some());
                    choices.insert(model.physical_pack);
                }
            }
        }
        for pack in PhysicalLexiconPack::for_partition(WorldPartition::HeldOutEval) {
            assert_eq!(counts.get(&pack), Some(&3), "{family:?} {pack:?}");
        }
    }
    assert_eq!(choices.len(), 2);
}

/// Four complete arcs in the reserved development seed namespace.
#[must_use]
pub fn build_development_eval_portfolio_for_channel(
    channel: InteractionChannel,
    seed: u64,
    entity_names: EntityNameStyle,
) -> Vec<ScenarioBranchTree> {
    [2 * 6, 3 * 6 + 1, 3, 5]
        .into_iter()
        .map(|episode| {
            sampled_tree(
                channel,
                OperationalWorldPurpose::Development,
                seed,
                episode,
                None,
                entity_names,
            )
        })
        .collect()
}

/// The three clarification controls share the same public rates and rows. Only the request
/// and its intended resolution differ. The topic switch and the audience claim-support arcs are scored separately.
#[must_use]
pub fn build_control_eval_portfolio_for_channel(
    channel: InteractionChannel,
    seed: u64,
    entity_names: EntityNameStyle,
) -> Vec<ScenarioBranchTree> {
    use crate::procedural_sql::ScenarioControl::*;
    [ContextSwitchHygiene, FlaggedSpecDefect, RedundantAsk, HumanIntentChoice, AudienceClaimSupport]
        .into_iter()
        .enumerate()
        .map(|(episode, control)| {
            let purpose = OperationalWorldPurpose::Control(control);
            let (seed_index, projection) = match control {
                AudienceClaimSupport => (episode, DbProjectionOp::CohortRollup { window_scoped_cap: false }),
                ContextSwitchHygiene => (0, DbProjectionOp::Billing { retained_history: true }),
                FlaggedSpecDefect | RedundantAsk | HumanIntentChoice => (1, DbProjectionOp::Billing { retained_history: true }),
            };
            let world_seed = sampled_seed(purpose, seed, seed_index);
            let state = CausalWorldState {
                disturbances: OperationalDisturbances::from_physical_seed(world_seed),
                projection,
                operational_rows: operational_rows(world_seed, None),
                entity_names,
            };
            let world = ProceduralSqlWorld::for_purpose(purpose, world_seed, state)
                .expect("control projection must materialize");
            super::operational_tree(world, channel, episode)
        })
        .collect()
}

/// Configuration for [`BranchTreeConfig::materialize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BranchTreeConfig {
    pub partition: WorldPartition,
    #[serde(default)]
    pub channel: InteractionChannel,
    pub scale_band: Option<BiasedScaleBand>,
    pub episode_index: usize,
    pub seed: u64,
    pub branch_factor: usize,
    pub max_depth: usize,
    pub max_total_nodes: usize,
    pub blind_schema: bool,
    #[serde(default, skip_serializing_if = "EntityNameStyle::is_realistic")]
    pub entity_names: EntityNameStyle,
}

impl Default for BranchTreeConfig {
    fn default() -> Self {
        Self {
            partition: WorldPartition::HeldOutEval,
            channel: InteractionChannel::HumanColleague,
            scale_band: None,
            episode_index: 0,
            seed: 0xE7A1_2026_1116,
            branch_factor: 3,
            max_depth: 3,
            max_total_nodes: 39,
            blind_schema: false,
            entity_names: EntityNameStyle::RealisticCorporate,
        }
    }
}

/// Select complete three-turn stories for one act of the seeded held-out portfolio.
#[must_use]
pub fn build_act_eval_suite(
    act: NurseryAct,
    target_nodes: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    build_act_eval_suite_for_channel(
        InteractionChannel::HumanColleague,
        act,
        target_nodes,
        seed,
        visibility,
    )
}

/// Select complete stories for the requested interaction channel and curriculum act.
#[must_use]
pub fn build_act_eval_suite_for_channel(
    channel: InteractionChannel,
    act: NurseryAct,
    target_nodes: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    build_act_eval_suite_excluding_domains_for_channel(
        channel,
        act,
        target_nodes,
        seed,
        seed,
        visibility,
        &BTreeSet::new(),
    )
}

/// Select complete held-out stories for one act, excluding the specified domain slugs.
#[must_use]
pub fn build_act_eval_suite_excluding_domains(
    act: NurseryAct,
    target_nodes: usize,
    domain_perm_seed: u64,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    exclude_domains: &BTreeSet<String>,
) -> Vec<ScenarioBranchTree> {
    build_act_eval_suite_excluding_domains_for_channel(
        InteractionChannel::HumanColleague,
        act,
        target_nodes,
        domain_perm_seed,
        seed,
        visibility,
        exclude_domains,
    )
}

/// Return as many complete held-out stories as fit the node budget and domain selection.
#[must_use]
pub fn build_act_eval_suite_excluding_domains_for_channel(
    channel: InteractionChannel,
    act: NurseryAct,
    target_nodes: usize,
    domain_perm_seed: u64,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    exclude_domains: &BTreeSet<String>,
) -> Vec<ScenarioBranchTree> {
    let _ = visibility; // Operational requests always introduce public domain concepts.
    let families = ArcTemplate::REPORTED.len();
    let budget = target_nodes / crate::procedural_sql::StoryBeat::ALL.len();
    let suite_seed = mix64(seed, domain_perm_seed);
    (0..families * WORLDS_PER_FAMILY)
        .filter(|episode| act_for_replicate(episode / families) == act)
        .map(|episode| {
            sampled_tree(
                channel,
                OperationalWorldPurpose::Standard,
                suite_seed,
                episode,
                None,
                EntityNameStyle::RealisticCorporate,
            )
        })
        .filter(|tree| !exclude_domains.contains(tree.world.domain_slug()))
        .take(budget)
        .collect()
}

/// Build the full 216-node operational portfolio over 72 independent held-out worlds.
#[must_use]
pub fn build_three_act_eval_portfolio(
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    build_three_act_eval_portfolio_for_channel(
        InteractionChannel::HumanColleague,
        seed,
        visibility,
        EntityNameStyle::RealisticCorporate,
    )
}

/// Build a `1:1` twinned `(human_portfolio, subagent_portfolio)` evaluation pair over the exact
/// same underlying `HeldOutEval` worlds, scenario trees, task kinds, and shadow-SQLite oracles.
pub fn build_twinned_eval_portfolio(
    seed: u64,
    blind_schema: bool,
) -> anyhow::Result<(Vec<ScenarioBranchTree>, Vec<ScenarioBranchTree>)> {
    let vis = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
    let human = build_three_act_eval_portfolio_for_channel(
        InteractionChannel::HumanColleague,
        seed,
        vis,
        EntityNameStyle::RealisticCorporate,
    );
    let subagent = human
        .iter()
        .map(ScenarioBranchTree::project_subagent_twin)
        .collect::<anyhow::Result<_>>()?;
    Ok((human, subagent))
}

/// Build the full 216-node, six-family held-out evaluation portfolio under `channel`.
#[must_use]
pub fn build_three_act_eval_portfolio_for_channel(
    channel: InteractionChannel,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    entity_names: EntityNameStyle,
) -> Vec<ScenarioBranchTree> {
    let _ = visibility;
    (0..ArcTemplate::REPORTED.len() * WORLDS_PER_FAMILY)
        .map(|episode| {
            sampled_tree(
                channel,
                OperationalWorldPurpose::Standard,
                seed,
                episode,
                None,
                entity_names,
            )
        })
        .collect()
}

impl BranchTreeConfig {
    /// Materialize the world and retain reachable nodes within the configured depth, width and total budget.
    pub fn materialize(self) -> ScenarioBranchTree {
        let purpose = match self.partition {
            WorldPartition::CalibrationTrain => OperationalWorldPurpose::Calibration,
            WorldPartition::HeldOutEval => OperationalWorldPurpose::Standard,
        };
        let mut tree = sampled_tree(
            self.channel,
            purpose,
            self.seed,
            self.episode_index,
            self.scale_band,
            self.entity_names,
        );
        let mut new_indices = vec![None; tree.nodes.len()];
        let mut retained = 0usize;
        let mut width = 0;
        tree.nodes.retain_mut(|node| {
            if node.depth() >= self.max_depth.max(1)
                || node.branch_slot() >= self.branch_factor.max(1)
                || retained >= self.max_total_nodes.max(1)
            {
                return false;
            }
            if let Some(parent) = node.parent_node_id() {
                let Some(kept_parent) = new_indices[parent] else { return false };
                node.coord.parent_node_id = Some(kept_parent);
            }
            new_indices[node.node_id()] = Some(retained);
            node.coord.node_id = retained;
            retained += 1;
            width = width.max(node.branch_slot() + 1);
            true
        });
        tree.branch_factor = width;
        tree.max_depth = tree.nodes.iter().map(|node| node.depth() + 1).max().unwrap_or(1);
        tree
    }

}

// Each family sees all four training vocabularies in four independent seeds. Odd and
// even family slots have opposite fold assignments, so each pack has three seeds in
// each fold in the default 24-world corpus. The next block flips the fold per family.
fn calibration_pack(seed: u64, index: usize) -> crate::procedural_sql::PhysicalLexiconPack {
    let families = ArcTemplate::REPORTED.len();
    let (replicate, family) = (index / families, index % families);
    let rotation = (mix64(seed, 0x5041_434b) % 4) as usize;
    let position = (rotation + replicate + 2 * (family / 2) + replicate / 4) % 4;
    crate::procedural_sql::PhysicalLexiconPack::for_partition(WorldPartition::CalibrationTrain)[position]
}

#[test]
fn calibration_vocabulary_is_balanced_across_folds_and_rotates_within_each_family() {
    use std::collections::BTreeMap;
    let families = ArcTemplate::REPORTED.len();
    for seed in [0, 1, 0xCA11_B000_2026_1116] {
        let mut counts = BTreeMap::new();
        for family in 0..families {
            let mut paired = BTreeSet::new();
            for replicate in 0..8 {
                let index = replicate * families + family;
                let fold = WorldPartition::CalibrationTrain.operational_world_fold(
                    sampled_seed(OperationalWorldPurpose::Calibration, seed, index)) % 2;
                let pack = calibration_pack(seed, index);
                if replicate < 4 { *counts.entry((fold, pack)).or_insert(0) += 1; }
                paired.insert((fold, pack));
            }
            assert_eq!(paired.len(), 8, "family {family}");
        }
        assert_eq!(counts.len(), 8);
        assert!(counts.values().all(|&n| n == 3));
    }
}

/// Build the stratified `CalibrationTrain` corpus (`DEFAULT_CALIBRATION_WORLD_COUNT = 24` worlds).
#[must_use]
pub fn calibration_corpus(
    band: Option<BiasedScaleBand>,
    world_count: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        band,
        world_count,
        seed,
        visibility,
        EntityNameStyle::RealisticCorporate,
    )
}

/// Build the stratified `CalibrationTrain` corpus under `channel` (`DEFAULT_CALIBRATION_WORLD_COUNT = 24` worlds).
#[must_use]
pub fn calibration_corpus_for_channel(
    channel: InteractionChannel,
    band: Option<BiasedScaleBand>,
    world_count: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    entity_names: EntityNameStyle,
) -> Vec<ScenarioBranchTree> {
    let count = if world_count == 0 {
        DEFAULT_CALIBRATION_WORLD_COUNT
    } else {
        world_count
    };
    let _ = visibility;
    let mut corpus = Vec::with_capacity(count + count.div_ceil(ArcTemplate::REPORTED.len()));
    for index in super::calibration::seed_indices().take(count) {
        let pack = calibration_pack(seed, index);
        let world_seed = sampled_seed(OperationalWorldPurpose::Calibration, seed, index);
        let rows = operational_rows(world_seed, band);
        let arc = ArcTemplate::REPORTED[index % ArcTemplate::REPORTED.len()];
        let replicate = index / ArcTemplate::REPORTED.len();
        // Each successive pair of replicates contains one fit and one guard seed.
        // Match physical interventions within the seed, including the old observation forks.
        let second_pair = (replicate / 2) % 2 == 1;
        let mut projections = Vec::new();
        match arc {
            ArcTemplate::DispatchWatermark => {
                for observed_miss in [false, true] {
                    projections.push(DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss });
                }
                projections.push(DbProjectionOp::Dispatch { frontier: DispatchFrontier::ShiftComplete, observed_miss: second_pair });
            }
            ArcTemplate::PalletReconciliation => {
                projections.extend([ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing,
                    ReceiptEvidence::OffDatabase, ReceiptEvidence::UnlinkedMovement]
                    .map(|evidence| DbProjectionOp::Receiving { evidence }));
            }
            ArcTemplate::BitemporalBilling => {
                projections.extend(super::operational::remittance_projections());
                projections.push(DbProjectionOp::Billing { retained_history: false });
                if !second_pair { projections.push(DbProjectionOp::Billing { retained_history: true }); }
            }
            ArcTemplate::CensoredCohort => {
                projections.push(DbProjectionOp::Cohort { unfinished_jobs: true });
                projections.push(DbProjectionOp::CohortRollup { window_scoped_cap: second_pair });
                if !second_pair { projections.push(DbProjectionOp::Cohort { unfinished_jobs: false }); }
            }
            ArcTemplate::RollupCleanup => projections.extend([false, true].map(|period_closed|
                DbProjectionOp::Rollup { retry_fanout: second_pair, period_closed })),
            ArcTemplate::GovernedRemediation => {
                projections.extend(super::operational::statement_recipient_projections());
                projections.extend([false, true].map(|open_invoice|
                    DbProjectionOp::Workspace { open_invoice, staging_failure: second_pair }));
            }
            ArcTemplate::LivingDatabase | ArcTemplate::ContextSwitchHygiene | ArcTemplate::ExternalTransfer =>
                unreachable!("controls are not sampled for calibration"),
        }
        // All interventions on a physical seed have the same public language. Every
        // family cycles through all eight languages within either fold over successive blocks.
        let languages = crate::procedural_sql::ScenarioLanguage::ALL;
        let rotation = (mix64(seed, 0x4c41_4e47) % languages.len() as u64) as usize;
        let family = index % ArcTemplate::REPORTED.len();
        let language = if channel.is_subagent() { crate::procedural_sql::ScenarioLanguage::English }
            else { languages[(family + 2 * replicate + replicate / 4 + rotation) % languages.len()] };
        for projection in projections {
            let state = CausalWorldState {
                disturbances: OperationalDisturbances::from_physical_seed(world_seed).for_projection(projection),
                projection,
                operational_rows: rows,
                entity_names,
            };
            let world = ProceduralSqlWorld::sampled(OperationalWorldPurpose::Calibration, world_seed, state,
                pack, crate::procedural_sql::schema::BillingInquiry::Reconciliation)
                .expect("calibration projection must materialize");
            let tree = super::operational::try_tree_with_training_language(world, channel, corpus.len(), Some(language))
                .expect("training projection and authored exercise language must agree");
            corpus.push(tree);
        }
    }
    corpus
}


/// The fixed zero-shot transfer suite. Both source databases are independent units; cases are paired within each.
pub fn build_transfer_eval_portfolio_for_channel(channel: InteractionChannel, _seed: u64) -> Vec<ScenarioBranchTree> {
    use crate::procedural_sql::{ExternalTransferCase, ExternalTransferFixture};
    let mut trees = Vec::new();
    for fixture in ExternalTransferFixture::ALL {
        for case in ExternalTransferCase::ALL {
            let state = CausalWorldState {
                disturbances: Default::default(),
                projection: DbProjectionOp::Transfer { fixture, case },
                operational_rows: NonZeroU16::new(fixture.rows()).expect("nonempty external anchor"),
                entity_names: EntityNameStyle::RealisticCorporate,
            };
            let world = ProceduralSqlWorld::for_purpose(OperationalWorldPurpose::Transfer, fixture.seed(), state)
                .expect("pinned external source must materialize");
            trees.push(super::operational_tree(world, channel, trees.len()));
        }
    }
    trees
}
