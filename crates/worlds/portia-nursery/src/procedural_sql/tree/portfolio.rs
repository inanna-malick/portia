//! Stratified world builders, 3-Act evaluation portfolios (`80 / 80 / 30 / 30 = 220` nodes),
//! `BranchTreeConfig::materialize`, and `build_eval_tree_from_stress_vector`.

use std::collections::BTreeSet;

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::calibration::{
    build_calibration_fanout_on_world_for_channel, DEFAULT_CALIBRATION_V2_WORLD_COUNT,
};
use super::{BranchStance, ScenarioBranchTree};
use crate::procedural_sql::lexicon::{domain_count, mix64, WorldPartition};
use crate::procedural_sql::prompts::InteractionChannel;
use crate::procedural_sql::roguelite_deck::act_eval::{
    build_act_eval_suite_impl, materialize_forest, TraversalOrder,
};
use crate::procedural_sql::roguelite_deck::{
    arb_encounter_session_for_channel, arb_world_spec_for_band, draw_strategy, seeded_test_runner,
    stratified_archetype_schedule, stratified_calibration_act_schedule, world_spec_for_act,
    world_spec_for_act_with_visibility, EncounterSessionSpec, NurseryAct, SchemaArchetype,
    SchemaVisibility, SessionAccessMode, XHardFlavor,
};
use crate::procedural_sql::schema::{
    PkStorageKind, ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, RelationalTopology,
};
use crate::procedural_sql::{arb_pk_storage_kind, arb_quoting_style};
use crate::roguelite_lattice::RogueliteStressVector;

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
    build_act_eval_suite_impl(
        channel,
        act,
        target_nodes,
        0,
        domain_perm_seed,
        seed,
        visibility,
        exclude_domains,
    )
}

/// Build the full `220`-node (`80 EarlyGame + 80 MainGame + 30 CursedEnterprise + 30 MechanicalDungeon`)
/// held-out 3-Act evaluation portfolio across `36` unseen, pairwise-disjoint `HeldOutEval` worlds.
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

/// Build the full `220`-node (`80 + 80 + 30 + 30`) held-out 3-Act evaluation portfolio under `channel`.
#[must_use]
pub fn build_three_act_eval_portfolio_for_channel(
    channel: InteractionChannel,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    let acts_and_targets = [
        (NurseryAct::EarlyGame, 80usize, 0xEA11_0001_u64),
        (NurseryAct::MainGame, 80usize, 0xAA17_0002_u64),
        (
            NurseryAct::XHard(XHardFlavor::CursedEnterprise),
            30usize,
            0xCE99_0003_u64,
        ),
        (
            NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
            30usize,
            0xAD99_0004_u64,
        ),
    ];

    let empty_exclusions = BTreeSet::new();
    let mut portfolio = Vec::with_capacity(36);
    for (act, target, salt) in acts_and_targets {
        let ep_base = portfolio.len();
        let trees = build_act_eval_suite_impl(
            channel,
            act,
            target,
            ep_base,
            seed,
            mix64(seed, salt),
            visibility,
            &empty_exclusions,
        );
        portfolio.extend(trees);
    }
    portfolio
}

impl BranchTreeConfig {
    /// Draw the configured world and materialize its turn-intent forest.
    pub fn materialize(self) -> ScenarioBranchTree {
        let mut spec = stratified_world_spec_for_band(
            self.partition,
            self.scale_band,
            self.episode_index,
            self.seed,
        );
        if self.blind_schema && spec.quoting == QuotingStyle::OpaqueGibberish {
            spec = spec.with_quoting(QuotingStyle::AnsiQuotedKeywordsAndSpaces);
        }
        self.materialize_on_world(ProceduralSqlWorld::new(spec))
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
    let archetypes = stratified_archetype_schedule(count, seed);
    let acts = stratified_calibration_act_schedule(count, seed ^ 0xA11C_2026);
    let mut arch_cursors = [0usize; 3];
    let mut act_cursors = [0usize; 4];

    archetypes
        .into_iter()
        .zip(acts)
        .enumerate()
        .map(|(episode_index, (archetype, act))| {
            let arch_idx = match archetype {
                SchemaArchetype::CanonicalApp => 0,
                SchemaArchetype::NicheSoftwareOps => 1,
                SchemaArchetype::WildGuildAndPhysical => 2,
            };
            let act_idx = match act {
                NurseryAct::EarlyGame => 0,
                NurseryAct::MainGame => 1,
                NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 2,
                NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 3,
            };
            let arch_slot = arch_cursors[arch_idx];
            arch_cursors[arch_idx] += 1;
            let local_act_idx = act_cursors[act_idx];
            act_cursors[act_idx] += 1;

            let (mut spec, prefix) = match band {
                Some(b) => (
                    stratified_world_spec_for_band(
                        WorldPartition::CalibrationTrain,
                        Some(b),
                        episode_index,
                        seed,
                    ),
                    String::from("cal_tree"),
                ),
                None => (
                    world_spec_for_act_with_visibility(
                        WorldPartition::CalibrationTrain,
                        act,
                        archetype,
                        arch_slot,
                        local_act_idx,
                        seed,
                        visibility,
                    ),
                    format!("cal_v2_{}", act.slug()),
                ),
            };
            if visibility == Some(SchemaVisibility::BlindDomainConcepts)
                && spec.quoting == QuotingStyle::OpaqueGibberish
            {
                spec = spec.with_quoting(QuotingStyle::AnsiQuotedKeywordsAndSpaces);
            }
            let world = ProceduralSqlWorld::new(spec);
            build_calibration_fanout_on_world_for_channel(
                channel,
                world,
                episode_index,
                seed,
                &prefix,
                visibility,
            )
        })
        .collect()
}
