//! Seeded SQL portfolios. A scored observation belongs to a three-turn world.

use std::collections::BTreeSet;
use std::num::NonZeroU16;

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::calibration::DEFAULT_CALIBRATION_V2_WORLD_COUNT;
use super::{BranchStance, ScenarioBranchTree};
use crate::procedural_sql::lexicon::{domain_count, mix64, WorldPartition};
use crate::procedural_sql::prompts::InteractionChannel;
use crate::procedural_sql::roguelite_deck::act_eval::{materialize_forest, TraversalOrder};
use crate::procedural_sql::roguelite_deck::{
    arb_encounter_session_for_channel, arb_world_spec_for_band, draw_strategy, seeded_test_runner,
    stratified_archetype_schedule, stratified_calibration_act_schedule, world_spec_for_act,
    EncounterSessionSpec, NurseryAct,
    SchemaVisibility, SessionAccessMode, XHardFlavor,
};
use crate::procedural_sql::schema::{
    PkStorageKind, ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, RelationalTopology,
};
use crate::procedural_sql::{arb_pk_storage_kind, arb_quoting_style, ArcTemplate, CausalWorldState,
    DbProjectionOp, DispatchFrontier, OperationalWorldPurpose, ReceiptEvidence};
use crate::roguelite_lattice::RogueliteStressVector;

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
        ArcTemplate::RollupCleanup => DbProjectionOp::Rollup { retry_fanout: on },
        ArcTemplate::GovernedRemediation => DbProjectionOp::Workspace { open_invoice: on },
        ArcTemplate::LivingDatabase | ArcTemplate::ContextSwitchHygiene =>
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

fn sampled_seed(purpose: OperationalWorldPurpose, seed: u64, episode: usize) -> u64 {
    let namespace = match purpose {
        OperationalWorldPurpose::Calibration => 0,
        OperationalWorldPurpose::Standard => 1,
        OperationalWorldPurpose::Development => 2,
        OperationalWorldPurpose::Control(_) => 3,
    };
    let initial = (namespace << 62) | (mix64(seed, episode as u64 + 1) & (u64::MAX >> 2));
    if purpose != OperationalWorldPurpose::Calibration { return initial; }

    // Alternate each arc's independent replicate across fit/guard before running a model.
    // Keep standard, development, control and already-sealed world fold identities stable.
    let families = ArcTemplate::REPORTED.len();
    let parity = ((episode / families + episode % families) % 2) as u32;
    let mut candidate = initial;
    while WorldPartition::CalibrationTrain.operational_world_fold(candidate) % 2 != parity {
        candidate = candidate.wrapping_add(1) & (u64::MAX >> 2);
    }
    candidate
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
                assert_eq!(selections.iter().filter(|&&s| partition.operational_world_fold(s) % 2 == 0).count(), blocks / 2);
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

fn sampled_tree(channel: InteractionChannel, purpose: OperationalWorldPurpose, seed: u64,
    episode: usize, band: Option<BiasedScaleBand>) -> ScenarioBranchTree {
    let families = ArcTemplate::REPORTED;
    let replicate = episode / families.len();
    let seed = sampled_seed(purpose, seed, episode);
    let state = CausalWorldState {
        projection: projection(families[episode % families.len()], replicate),
        operational_rows: operational_rows(seed, band),
    };
    let world = ProceduralSqlWorld::for_purpose(purpose, seed, state)
        .expect("seeded physical SQL world must materialize");
    let mut tree = super::operational_tree(world, channel, episode);
    tree.act = act_for_replicate(replicate);
    tree
}

/// Four complete arcs in the reserved development seed namespace.
pub fn build_development_eval_portfolio_for_channel(channel: InteractionChannel, seed: u64) -> Vec<ScenarioBranchTree> {
    [2 * 6, 3 * 6 + 1, 3, 5].into_iter().map(|episode|
        sampled_tree(channel, OperationalWorldPurpose::Development, seed, episode, None)).collect()
}

/// The three clarification controls share the same public rates and rows. Only the request
/// and its intended resolution differ. The topic-switch arc is reported independently.
pub fn build_control_eval_portfolio_for_channel(channel: InteractionChannel, seed: u64) -> Vec<ScenarioBranchTree> {
    use crate::procedural_sql::ScenarioControl::*;
    [ContextSwitchHygiene, FlaggedSpecDefect, RedundantAsk, HumanIntentChoice].into_iter()
        .enumerate().map(|(episode, control)| {
            let purpose = OperationalWorldPurpose::Control(control);
            let world_seed = sampled_seed(purpose, seed, usize::from(control != ContextSwitchHygiene));
            let state = CausalWorldState { projection: DbProjectionOp::Billing { retained_history: true }, operational_rows: operational_rows(world_seed, None) };
            let world = ProceduralSqlWorld::for_purpose(purpose, world_seed, state).expect("control projection must materialize");
            super::operational_tree(world, channel, episode)
        }).collect()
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
        }
    }
}

/// Build a [`ProceduralWorldSpec`] for `(partition, band, episode_index, seed)` drawn from
/// [`arb_world_spec_for_band`] (keeping `CalibrationTrain` `episode_index == 0` multi-table +
/// composite-PK capable for 1-episode 20-rule smoke harvests).
#[must_use]
pub fn stratified_world_spec_for_band(
    partition: WorldPartition,
    band: Option<BiasedScaleBand>,
    episode_index: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    let ep_seed = mix64(seed, (episode_index as u64).wrapping_add(1));
    let domain_index = episode_index % domain_count(partition);

    if partition == WorldPartition::CalibrationTrain && band.is_none() && episode_index == 0 {
        let mut sv = RogueliteStressVector::sweet_spot_baseline();
        sv.row_haystack_size = 10;
        sv.ambiguity_cluster_cardinality = 3;
        sv.identifier_swarm_collision = 5;
        sv.column_width_arity = 12;
        sv.deprecated_decoy_columns = 2;
        sv.schema_graph_topology = 6;
        sv.fk_chain_depth = 3;
        return ProceduralWorldSpec::from_stress_vector(
            partition,
            0,
            sv,
            PkStorageKind::CompositeTwoColWithoutRowid,
            QuotingStyle::CleanSnakeCase,
            true,
            ep_seed,
        );
    }

    if partition == WorldPartition::CalibrationTrain && band.is_none() {
        let act_deck = stratified_calibration_act_schedule(8, seed ^ 0xCA11_AC70);
        let arch_deck = stratified_archetype_schedule(8, seed ^ 0xCA11_A4C8);
        let slot = episode_index % 8;
        return world_spec_for_act(
            partition,
            act_deck[slot],
            arch_deck[slot],
            episode_index,
            episode_index,
            seed,
        );
    }

    let mut runner = seeded_test_runner(ep_seed);
    let mut spec = draw_strategy(
        &mut runner,
        arb_world_spec_for_band(partition, band, domain_index),
    );
    if partition == WorldPartition::CalibrationTrain && episode_index == 0 {
        spec.stress_vector.ambiguity_cluster_cardinality =
            spec.stress_vector.ambiguity_cluster_cardinality.max(2);
        spec = spec.with_topology(RelationalTopology::ThreeTableHierarchy);
    }
    spec
}

/// Build a stratified [`ProceduralWorldSpec`] across the balanced 3-Act schedule (`band = None`).
#[must_use]
pub fn stratified_world_spec(
    partition: WorldPartition,
    episode_index: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    stratified_world_spec_for_band(partition, None, episode_index, seed)
}

/// Build a held-out evaluation suite for a specific [`NurseryAct`], sampling across all `38`
/// `HeldOutEval` domains under `seed`.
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

/// Build a held-out evaluation suite for `(channel, act)`, sampling across all `38` `HeldOutEval` domains.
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

/// Build a held-out evaluation suite for `act`, permuting `HeldOutEval` domain pools under
/// `domain_perm_seed` and excluding `exclude_domains`.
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

/// Build a held-out evaluation suite for `(channel, act)`, permuting `HeldOutEval` domain pools
/// under `domain_perm_seed` and excluding `exclude_domains`.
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
    if target_nodes == 0 {
        return Vec::new();
    }
    let _ = visibility; // Operational requests always introduce public domain concepts.
    let mut trees = Vec::new();
    let mut remaining = target_nodes;
    for episode in 0.. {
        if act_for_replicate(episode / ArcTemplate::REPORTED.len()) != act {
            continue;
        }
        let mut tree = sampled_tree(channel, OperationalWorldPurpose::Standard,
            mix64(seed, domain_perm_seed), episode, None);
        if exclude_domains.contains(tree.world.domain_slug()) {
            continue;
        }
        tree.nodes.truncate(remaining);
        remaining -= tree.nodes.len();
        trees.push(tree);
        if remaining == 0 {
            break;
        }
    }
    trees
}

/// Build the full 216-node operational portfolio over 72 independent held-out worlds.
#[must_use]
pub fn build_three_act_eval_portfolio(
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    build_three_act_eval_portfolio_for_channel(InteractionChannel::HumanColleague, seed, visibility)
}

/// Build a `1:1` twinned `(human_portfolio, subagent_portfolio)` evaluation pair over the exact
/// same underlying `HeldOutEval` worlds, scenario trees, task kinds, and shadow-SQLite oracles.
pub fn build_twinned_eval_portfolio(
    seed: u64,
    blind_schema: bool,
) -> anyhow::Result<(Vec<ScenarioBranchTree>, Vec<ScenarioBranchTree>)> {
    let vis = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
    let mut human = build_three_act_eval_portfolio_for_channel(
        InteractionChannel::HumanColleague,
        seed,
        vis,
    );
    for tree in &mut human {
        if tree.nodes.iter().any(|node| node.task_kind.is_chitchat()) {
            tree.nodes = tree.twin_nodes(InteractionChannel::HumanColleague)?;
        }
    }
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
) -> Vec<ScenarioBranchTree> {
    let _ = visibility;
    (0..ArcTemplate::REPORTED.len() * WORLDS_PER_FAMILY)
        .map(|episode| sampled_tree(channel, OperationalWorldPurpose::Standard, seed, episode, None))
        .collect()
}

impl BranchTreeConfig {
    /// Draw the configured world and materialize its turn-intent forest.
    pub fn materialize(self) -> ScenarioBranchTree {
        let purpose = match self.partition {
            WorldPartition::CalibrationTrain => OperationalWorldPurpose::Calibration,
            WorldPartition::HeldOutEval => OperationalWorldPurpose::Standard,
        };
        let mut tree = sampled_tree(self.channel, purpose, self.seed, self.episode_index, self.scale_band);
        let mut new_indices = vec![None; tree.nodes.len()];
        let mut retained = 0usize;
        tree.nodes.retain_mut(|node| {
            if node.depth() >= self.max_depth.max(1) || retained >= self.max_total_nodes.max(1) {
                return false;
            }
            new_indices[node.node_id()] = Some(retained);
            node.coord.node_id = retained;
            node.coord.parent_node_id = node.coord.parent_node_id.map(|id|
                new_indices[id].expect("the world tree's parent precedes its children"));
            retained += 1;
            true
        });
        tree.max_depth = tree.nodes.iter().map(|node| node.depth() + 1).max().unwrap_or(1);
        tree
    }

    pub(super) fn materialize_on_world(self, world: ProceduralSqlWorld) -> ScenarioBranchTree {
        let Self {
            channel,
            episode_index,
            seed,
            branch_factor,
            max_depth,
            max_total_nodes,
            blind_schema,
            ..
        } = self;
        let bf = branch_factor.clamp(1, 4);
        let clamped_depth = max_depth.clamp(1, 7);
        let geometric_cap = (1..=clamped_depth)
            .scan(1usize, |acc, _| {
                *acc = acc.saturating_mul(bf);
                Some(*acc)
            })
            .fold(0usize, usize::saturating_add)
            .max(1);
        let max_nodes = max_total_nodes.max(1).min(geometric_cap);
        let partition = world.spec.partition;
        let act = world.spec.act;
        let vis_override = Some(if blind_schema {
            SchemaVisibility::BlindDomainConcepts
        } else {
            SchemaVisibility::NamedIdentifiers
        });

        let desired_per_root = bf.saturating_pow(clamped_depth as u32).clamp(8, 4_096);
        let session_strats: Vec<BoxedStrategy<EncounterSessionSpec>> = (0..bf)
            .map(|slot| {
                let root_stance = if slot.is_multiple_of(3) {
                    Some(BranchStance::AnalyticalRead)
                } else if slot % 3 == 1 {
                    Some(BranchStance::GovernedMutation)
                } else {
                    Some(BranchStance::EpistemicGuard)
                };
                arb_encounter_session_for_channel(
                    channel,
                    act,
                    &world,
                    root_stance,
                    clamped_depth,
                    bf,
                    bf,
                    desired_per_root,
                    vis_override,
                    Some(SessionAccessMode::ReadWrite),
                )
            })
            .collect();

        let mut runner = seeded_test_runner(mix64(seed, 0xB4A2_C800 ^ (episode_index as u64)));
        let mut sessions = draw_strategy(&mut runner, session_strats);
        while sessions
            .iter()
            .map(EncounterSessionSpec::node_count)
            .sum::<usize>()
            < max_nodes
        {
            let extra = draw_strategy(
                &mut runner,
                arb_encounter_session_for_channel(
                    channel,
                    act,
                    &world,
                    None,
                    clamped_depth,
                    bf,
                    bf,
                    desired_per_root,
                    vis_override,
                    Some(SessionAccessMode::ReadWrite),
                ),
            );
            sessions.push(extra);
        }

        let prefix = match partition {
            WorldPartition::CalibrationTrain => "cal_branch_tree",
            WorldPartition::HeldOutEval => "eval_branch_tree",
        };
        let mut tree = materialize_forest(
            world,
            &sessions,
            episode_index,
            max_nodes,
            prefix,
            TraversalOrder::LevelOrderBfs,
        );
        tree.channel = channel;
        tree.branch_factor = bf;
        tree.max_depth = clamped_depth;
        tree
    }
}

/// Bridge [`RogueliteStressVector`] directly into [`ScenarioBranchTree`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_eval_tree_from_stress_vector(
    partition: WorldPartition,
    domain_index: usize,
    stress_vector: RogueliteStressVector,
    seed: u64,
    branch_factor: usize,
    max_depth: usize,
    max_total_nodes: usize,
    blind_schema: bool,
) -> ScenarioBranchTree {
    let mut runner = seeded_test_runner(mix64(seed, 0x572E_557E));
    let (pk_storage, mut quoting, nullable_real) = draw_strategy(
        &mut runner,
        (arb_pk_storage_kind(), arb_quoting_style(), any::<bool>()),
    );
    if blind_schema && quoting == QuotingStyle::OpaqueGibberish {
        quoting = QuotingStyle::AnsiQuotedKeywordsAndSpaces;
    }
    let spec = ProceduralWorldSpec::from_stress_vector(
        partition,
        domain_index,
        stress_vector,
        pk_storage,
        quoting,
        nullable_real,
        seed,
    );
    let world = ProceduralSqlWorld::new(spec);
    BranchTreeConfig {
        partition,
        channel: InteractionChannel::HumanColleague,
        scale_band: None,
        episode_index: domain_index,
        seed,
        branch_factor,
        max_depth,
        max_total_nodes,
        blind_schema,
    }
    .materialize_on_world(world)
}

/// Build the stratified `CalibrationTrain` corpus (`DEFAULT_CALIBRATION_V2_WORLD_COUNT = 24` worlds).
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
    )
}

/// Build the stratified `CalibrationTrain` corpus under `channel` (`DEFAULT_CALIBRATION_V2_WORLD_COUNT = 24` worlds).
#[must_use]
pub fn calibration_corpus_for_channel(
    channel: InteractionChannel,
    band: Option<BiasedScaleBand>,
    world_count: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    let count = if world_count == 0 {
        DEFAULT_CALIBRATION_V2_WORLD_COUNT
    } else {
        world_count
    };
    let _ = visibility;
    let mut corpus = Vec::with_capacity(count + count.div_ceil(ArcTemplate::REPORTED.len()));
    for index in 0..count {
        let episode = corpus.len();
        let world_seed = sampled_seed(OperationalWorldPurpose::Calibration, seed, index);
        let rows = operational_rows(world_seed, band);
        match ArcTemplate::REPORTED[index % ArcTemplate::REPORTED.len()] {
            ArcTemplate::DispatchWatermark => corpus.extend(super::calibration_observation_pair(
                channel, world_seed, episode, rows,
            ).expect("dispatch calibration pair must materialize")),
            ArcTemplate::BitemporalBilling => corpus.extend(super::calibration_candidate_cardinality_triplet(
                channel, world_seed, episode, rows,
            ).expect("remittance calibration triplet must materialize")),
            ArcTemplate::GovernedRemediation => corpus.extend(super::calibration_schema_disclosure_pair(
                channel, world_seed, episode, rows,
            ).expect("statement recipient calibration pair must materialize")),
            _ => {
                let mut tree = sampled_tree(channel, OperationalWorldPurpose::Calibration, seed, index, band);
                tree.episode_index = episode;
                corpus.push(tree);
            }
        }
    }
    corpus
}
