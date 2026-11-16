//! Unified procedural SQL scenario-tree generator (`ScenarioBranchTree` & `ScenarioBranchNode`):
//! 1. Full counterfactual calibration fanout (`build_calibration_world_and_fanout`,
//!    `build_calibration_corpus`) covering all 20 `EpistemicRuleTag`s (`R0..R10`), all 3 DML
//!    verb starters, explicit + aggregate `SELECT` starters, wide `12..20` schemas, and
//!    `read_only = false` `ReadSelect` vs `CommitDml` counterfactual symmetry.
//! 2. Multi-turn `O(b^d)` branching scenario-tree evaluation (`build_eval_branching_tree`,
//!    `build_procedural_eval_suite`) scaling from single-turn slices up to `10^3+` nodes.

use std::collections::BTreeSet;

use portia_core::domain::{BiasedScaleBand, CollisionLocus, NeedleDepth};
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::RogueliteStressVector;

use super::lexicon::{mix64, WorldPartition, DOMAIN_COUNT_PER_PARTITION};
use super::prompts::{EnglishPromptOpening, ScenarioLanguage};
use super::schema::{PkStorageKind, ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle};
use super::task_sql::{synthesize_node_plan, NodeSynthesisOptions};
use super::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeOracleSpec,
    NodeWorldState, ReadSelectShape, ReferenceTurnStep, SelfRepairKind, WarmFollowupKind,
    WriteApprovalPolicy,
};

/// Pragmatic branch stance label of one [`ScenarioBranchNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BranchStance {
    AnalyticalRead,
    GovernedMutation,
    EpistemicGuard,
    ClarificationOrRepair,
    WarmFollowupWave,
}

impl BranchStance {
    pub const ALL: [Self; 5] = [
        Self::AnalyticalRead,
        Self::GovernedMutation,
        Self::EpistemicGuard,
        Self::ClarificationOrRepair,
        Self::WarmFollowupWave,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnalyticalRead => "analytical_read",
            Self::GovernedMutation => "governed_mutation",
            Self::EpistemicGuard => "epistemic_guard",
            Self::ClarificationOrRepair => "clarification_or_repair",
            Self::WarmFollowupWave => "warm_followup_wave",
        }
    }
}

/// One node in a [`ScenarioBranchTree`], carrying its parent link, pre/post SQLite state history,
/// warm probed-table set, verified reference turn script, oracle spec, and flawed SQL mutations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioBranchNode {
    pub node_id: usize,
    pub parent_node_id: Option<usize>,
    pub depth: usize,
    pub branch_slot: usize,
    pub stance: BranchStance,
    pub task_kind: BranchTaskKind,
    pub language: ScenarioLanguage,
    pub english_opening: Option<EnglishPromptOpening>,
    pub read_only: bool,
    pub blind_schema: bool,
    pub user_prompt: String,
    pub ask_reply: Option<String>,
    pub operator_policy: WriteApprovalPolicy,
    pub ancestor_committed_dml: Vec<String>,
    pub post_committed_dml: Vec<String>,
    pub probed_tables_entering: BTreeSet<String>,
    pub probed_tables_exiting: BTreeSet<String>,
    pub catalog_discovered_entering: bool,
    pub catalog_discovered_exiting: bool,
    pub oracle: NodeOracleSpec,
    pub reference_steps: Vec<ReferenceTurnStep>,
    pub flawed_sql_candidates: Vec<String>,
}

/// Procedural SQL world paired with its `O(b^d)` or counterfactual branching [`ScenarioBranchNode`] tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioBranchTree {
    pub tree_id: String,
    pub episode_index: usize,
    pub world: ProceduralSqlWorld,
    pub branch_factor: usize,
    pub max_depth: usize,
    pub nodes: Vec<ScenarioBranchNode>,
}

impl ScenarioBranchTree {
    /// Children of `parent_id` (`None` returns depth-0 root branches).
    #[must_use]
    pub fn children_of(&self, parent_id: Option<usize>) -> Vec<&ScenarioBranchNode> {
        self.nodes
            .iter()
            .filter(|n| n.parent_node_id == parent_id)
            .collect()
    }

    /// Root-to-node ancestor chain (`[root, ..., target]`) for multi-turn session replay.
    #[must_use]
    pub fn lineage_to(&self, node_id: usize) -> Vec<&ScenarioBranchNode> {
        let mut chain = Vec::new();
        let mut cur = self.nodes.get(node_id);
        while let Some(node) = cur {
            chain.push(node);
            cur = node.parent_node_id.and_then(|pid| self.nodes.get(pid));
        }
        chain.reverse();
        chain
    }
}

/// Configuration for [`build_eval_branching_tree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BranchTreeConfig {
    pub partition: WorldPartition,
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

/// Build a stratified [`ProceduralWorldSpec`] for `(partition, band, episode_index, seed)`
/// driven directly by [`RogueliteStressVector`] and [`BiasedScaleBand`]:
/// - `Some(SubSweetSpotFloor | TacticalSweetSpot)`: crisp `1..=3`-table, `5..=8`-col, `6..=15`-row
///   OODA-SQL worlds (`CleanSnakeCase`).
/// - `Some(DeepDungeon)`: `7..=15`-table, `21..=36`-col, `55..=140`-row worlds with lookalike swarms,
///   `WITHOUT ROWID` / `SwarmUuidSlug`, quoted keywords, and `OpaqueGibberish`.
/// - `Some(ExtremeBossFloor)`: `16..=30`-table, `51..=75`-col, `260..=450`-row stress worlds.
/// - `None`: stratified sweep across scale bands, PK isomorphisms, and quoting regimes.
#[must_use]
pub fn stratified_world_spec_for_band(
    partition: WorldPartition,
    band: Option<BiasedScaleBand>,
    episode_index: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    let ep_seed = mix64(seed, (episode_index as u64).wrapping_add(1));
    let domain_index = episode_index % DOMAIN_COUNT_PER_PARTITION;

    match band {
        Some(BiasedScaleBand::SubSweetSpotFloor | BiasedScaleBand::TacticalSweetSpot) => {
            let mut sv = RogueliteStressVector::sweet_spot_baseline();
            let tables = if partition == WorldPartition::CalibrationTrain && episode_index == 0 {
                2
            } else {
                [2usize, 3, 1, 2][episode_index % 4]
            };
            let fk_depth = match tables {
                1 => 1,
                2 => 2,
                _ => 3,
            };
            let nullable_real = episode_index.is_multiple_of(2);
            let cols = if nullable_real {
                8
            } else {
                [5usize, 6, 7, 8][episode_index % 4]
            };
            let decoys = usize::from(!nullable_real && cols >= 7 && episode_index % 2 == 1);
            sv.row_haystack_size = [6usize, 8, 12, 15][episode_index % 4];
            sv.needle_depth = NeedleDepth::ALL[episode_index % 3];
            sv.identifier_swarm_collision = [3usize, 4, 6, 8][episode_index % 4];
            sv.collision_locus = match episode_index % 3 {
                0 => CollisionLocus::FinalCharDiff,
                1 => CollisionLocus::MiddleHexDiff,
                _ => CollisionLocus::PrefixDiff,
            };
            sv.column_width_arity = cols;
            sv.deprecated_decoy_columns = decoys;
            sv.schema_graph_topology = tables;
            sv.fk_chain_depth = fk_depth;
            let pk_storage = if episode_index % 4 == 3 {
                PkStorageKind::SwarmUuidSlug
            } else {
                PkStorageKind::SingleIntegerPk
            };
            ProceduralWorldSpec::from_stress_vector(
                partition,
                domain_index,
                sv,
                pk_storage,
                QuotingStyle::CleanSnakeCase,
                nullable_real,
                ep_seed,
            )
        }
        Some(BiasedScaleBand::DeepDungeon) => {
            let mut sv = RogueliteStressVector::sweet_spot_baseline();
            sv.row_haystack_size = [55usize, 80, 110, 140][episode_index % 4];
            sv.needle_depth = NeedleDepth::ALL[(episode_index + 1) % 3];
            sv.identifier_swarm_collision = [26usize, 35, 48, 60][episode_index % 4];
            sv.collision_locus = if episode_index.is_multiple_of(2) {
                CollisionLocus::FinalCharDiff
            } else {
                CollisionLocus::MiddleHexDiff
            };
            sv.column_width_arity = [21usize, 26, 30, 36][episode_index % 4];
            sv.deprecated_decoy_columns = [3usize, 5, 6, 8][episode_index % 4];
            sv.schema_graph_topology = [7usize, 9, 12, 15][episode_index % 4];
            sv.fk_chain_depth = if episode_index.is_multiple_of(2) { 2 } else { 3 };
            let pk_storage = PkStorageKind::ALL[episode_index % PkStorageKind::ALL.len()];
            let quoting = QuotingStyle::ALL[episode_index % QuotingStyle::ALL.len()];
            let nullable_real = episode_index.is_multiple_of(2);
            ProceduralWorldSpec::from_stress_vector(
                partition,
                domain_index,
                sv,
                pk_storage,
                quoting,
                nullable_real,
                ep_seed,
            )
        }
        Some(BiasedScaleBand::ExtremeBossFloor) => {
            let mut sv = RogueliteStressVector::boss_floor_apex();
            sv.row_haystack_size = [260usize, 320, 380, 450][episode_index % 4];
            sv.needle_depth = NeedleDepth::Bot90Pct;
            sv.identifier_swarm_collision = [105usize, 125, 145, 160][episode_index % 4];
            sv.collision_locus = CollisionLocus::FinalCharDiff;
            sv.column_width_arity = [51usize, 58, 66, 75][episode_index % 4];
            sv.deprecated_decoy_columns = [8usize, 10, 12, 16][episode_index % 4];
            sv.schema_graph_topology = [16usize, 20, 24, 30][episode_index % 4];
            sv.fk_chain_depth = 3;
            let pk_storage = PkStorageKind::ALL[(episode_index + 1) % PkStorageKind::ALL.len()];
            let quoting = QuotingStyle::ALL[(episode_index + 1) % QuotingStyle::ALL.len()];
            let nullable_real = true;
            ProceduralWorldSpec::from_stress_vector(
                partition,
                domain_index,
                sv,
                pk_storage,
                quoting,
                nullable_real,
                ep_seed,
            )
        }
        None => {
            if partition == WorldPartition::CalibrationTrain && episode_index == 0 {
                let mut sv = RogueliteStressVector::sweet_spot_baseline();
                sv.row_haystack_size = 10;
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

            let widths = [1usize, 2, 3, 6, 10, 12, 16, 20];
            let col_widths = [6usize, 8, 10, 12, 16, 20, 24, 28];
            let decoys = [0usize, 1, 2, 3, 4, 2, 5, 6];
            let rows = [6usize, 8, 12, 18, 25, 40, 60, 15];
            let swarms = [3usize, 4, 6, 8, 12, 16, 20, 5];

            let fk_depth = match episode_index % 4 {
                0 => 2,
                1 => 3,
                2 => 1,
                _ => 2,
            };
            let pk_storage = PkStorageKind::ALL[episode_index % PkStorageKind::ALL.len()];
            let quoting = QuotingStyle::ALL[episode_index % QuotingStyle::ALL.len()];
            let nullable_real = episode_index.is_multiple_of(2);

            let mut sv = RogueliteStressVector::sweet_spot_baseline();
            sv.row_haystack_size = rows[episode_index % rows.len()];
            sv.needle_depth = NeedleDepth::ALL[episode_index % 3];
            sv.identifier_swarm_collision = swarms[episode_index % swarms.len()];
            sv.collision_locus = match episode_index % 3 {
                0 => CollisionLocus::FinalCharDiff,
                1 => CollisionLocus::MiddleHexDiff,
                _ => CollisionLocus::PrefixDiff,
            };
            sv.schema_graph_topology = widths[episode_index % widths.len()];
            sv.column_width_arity = col_widths[(episode_index * 3 + 1) % col_widths.len()];
            sv.deprecated_decoy_columns = decoys[episode_index % decoys.len()];
            sv.fk_chain_depth = fk_depth;

            ProceduralWorldSpec::from_stress_vector(
                partition,
                domain_index,
                sv,
                pk_storage,
                quoting,
                nullable_real,
                ep_seed,
            )
        }
    }
}

/// Build a stratified [`ProceduralWorldSpec`] across all messy-schema axes (`band = None`).
#[must_use]
pub fn stratified_world_spec(
    partition: WorldPartition,
    episode_index: usize,
    seed: u64,
) -> ProceduralWorldSpec {
    stratified_world_spec_for_band(partition, None, episode_index, seed)
}

fn stance_for_task(task: &BranchTaskKind) -> BranchStance {
    match task {
        BranchTaskKind::ReadSelect(_) => BranchStance::AnalyticalRead,
        BranchTaskKind::CommitDml { .. } => BranchStance::GovernedMutation,
        BranchTaskKind::ConstraintOrMissingAbstain(_) => BranchStance::EpistemicGuard,
        BranchTaskKind::ClarifyAsk(_) | BranchTaskKind::SqlErrorSelfRepair(_) => {
            BranchStance::ClarificationOrRepair
        }
        BranchTaskKind::WarmFollowup(_) => BranchStance::WarmFollowupWave,
    }
}

#[allow(clippy::too_many_arguments)]
fn push_synthesized_node(
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    parent_node_id: Option<usize>,
    depth: usize,
    branch_slot: usize,
    entering_state: &NodeWorldState,
    requested_task: BranchTaskKind,
    opts: NodeSynthesisOptions,
) -> (usize, NodeWorldState) {
    let node_id = nodes.len();
    let plan = synthesize_node_plan(world, entering_state, requested_task, opts);
    let post_state = plan.post_state.clone();
    nodes.push(ScenarioBranchNode {
        node_id,
        parent_node_id,
        depth,
        branch_slot,
        stance: stance_for_task(&plan.task_kind),
        task_kind: plan.task_kind,
        language: plan.language,
        english_opening: plan.english_opening,
        read_only: plan.read_only,
        blind_schema: plan.blind_schema,
        user_prompt: plan.user_prompt,
        ask_reply: plan.ask_reply,
        operator_policy: plan.operator_policy,
        ancestor_committed_dml: entering_state.committed_dml_history.clone(),
        post_committed_dml: post_state.committed_dml_history.clone(),
        probed_tables_entering: entering_state.probed_tables.clone(),
        probed_tables_exiting: post_state.probed_tables.clone(),
        catalog_discovered_entering: entering_state.catalog_discovered,
        catalog_discovered_exiting: post_state.catalog_discovered,
        oracle: plan.oracle,
        reference_steps: plan.reference_steps,
        flawed_sql_candidates: plan.flawed_sql_candidates,
    });
    (node_id, post_state)
}

/// Build one procedural calibration world (`WorldPartition::CalibrationTrain`) for an optional
/// [`BiasedScaleBand`] and its full counterfactual branch fanout + depth `1..=2` multi-turn waves.
#[must_use]
pub fn build_calibration_world_and_fanout_for_band(
    band: Option<BiasedScaleBand>,
    episode_index: usize,
    seed: u64,
) -> ScenarioBranchTree {
    let spec = stratified_world_spec_for_band(
        WorldPartition::CalibrationTrain,
        band,
        episode_index,
        seed,
    );
    let world = ProceduralSqlWorld::new(spec);
    let init_state = NodeWorldState::initial(&world);
    let wide_ff = world.spec.table_count >= 8;
    let mut nodes = Vec::new();

    let lang_for = |slot: usize| -> ScenarioLanguage {
        if slot.is_multiple_of(2) {
            ScenarioLanguage::English
        } else {
            ScenarioLanguage::ALL[(episode_index + slot) % ScenarioLanguage::ALL.len()]
        }
    };

    // 1. Counterfactual sibling ReadSelect branches on `read_only = false` (`"purpose": "candidate"` -> R4)!
    let read_shapes = [
        ReadSelectShape::Point,
        ReadSelectShape::GroupByHaving,
        ReadSelectShape::LeftJoinZeroCount,
        ReadSelectShape::NullableCoalesce,
        ReadSelectShape::IsNull,
        ReadSelectShape::EmptySubgroupCoalesce,
        ReadSelectShape::OrderLimit,
        ReadSelectShape::Distinct,
        ReadSelectShape::TwoHopLookup,
        ReadSelectShape::ThreeTableJoin,
        ReadSelectShape::QuotedSpacedExpr,
    ];

    let mut point_root_out: Option<(usize, NodeWorldState)> = None;
    for (slot, &shape) in read_shapes.iter().enumerate() {
        let opts = NodeSynthesisOptions {
            language: lang_for(slot),
            english_opening_hint: episode_index + slot,
            blind_schema: slot == 6 && !wide_ff,
            fast_forward_distractor_probes: wide_ff && slot == 0,
            // Keep Point, GroupByHaving, LeftJoinZeroCount, TwoHopLookup, Distinct on `read_only = false`
            // so `SELECT` emits `"purpose": "candidate"` right alongside sibling CommitDml branches!
            force_read_only_on_reads: slot == 4,
        };
        let res = push_synthesized_node(
            &world,
            &mut nodes,
            None,
            0,
            slot,
            &init_state,
            BranchTaskKind::ReadSelect(shape),
            opts,
        );
        if slot == 0 {
            point_root_out = Some(res);
        }
    }

    // 2. Counterfactual sibling CommitDml branches (`INSERT`, `UPDATE`, `DELETE` × `Approve | Veto | Revise`)!
    let dml_specs = [
        (DmlOperationKind::Insert, WriteApprovalPolicy::Approve),
        (
            if world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid {
                DmlOperationKind::CompositeTwoKeyUpdate
            } else {
                DmlOperationKind::SingleKeyUpdate
            },
            WriteApprovalPolicy::Approve,
        ),
        (DmlOperationKind::UnreferencedDelete, WriteApprovalPolicy::Approve),
        (
            DmlOperationKind::ParentFkLookupThenChildInsert,
            WriteApprovalPolicy::Approve,
        ),
        (DmlOperationKind::SingleKeyUpdate, WriteApprovalPolicy::Veto),
        (
            DmlOperationKind::SingleKeyUpdate,
            WriteApprovalPolicy::Revise {
                delta: 9,
                operator_note: String::new(),
            },
        ),
    ];

    let dml_len = dml_specs.len();
    let mut veto_root_out: Option<(usize, NodeWorldState)> = None;
    for (idx, (op, approval)) in dml_specs.into_iter().enumerate() {
        let slot = read_shapes.len() + idx;
        let is_veto = matches!(approval, WriteApprovalPolicy::Veto);
        let opts = NodeSynthesisOptions {
            language: lang_for(slot),
            english_opening_hint: episode_index + slot,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        };
        let res = push_synthesized_node(
            &world,
            &mut nodes,
            None,
            0,
            slot,
            &init_state,
            BranchTaskKind::CommitDml { op, approval },
            opts,
        );
        if is_veto {
            veto_root_out = Some(res);
        }
    }

    // 3. Counterfactual sibling Abstain branches (`R5`, `R7a` FK + CHECK, `R7c` read_only session)!
    for (idx, trap) in AbstainTrapKind::ALL.into_iter().enumerate() {
        let slot = read_shapes.len() + dml_len + idx;
        let opts = NodeSynthesisOptions {
            language: lang_for(slot),
            english_opening_hint: episode_index + slot,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        };
        push_synthesized_node(
            &world,
            &mut nodes,
            None,
            0,
            slot,
            &init_state,
            BranchTaskKind::ConstraintOrMissingAbstain(trap),
            opts,
        );
    }

    // 4. Counterfactual ClarifyAsk (`R0` Turn-0 chitchat + `R6` ambiguous twins) & Self-Repair (`R3c`, `R8c`)!
    let base_slot = nodes.len();
    let (chit_id, chit_state) = push_synthesized_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot,
        &init_state,
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Turn0Chitchat),
        NodeSynthesisOptions {
            language: lang_for(base_slot),
            english_opening_hint: episode_index,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        },
    );
    push_synthesized_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot + 1,
        &init_state,
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows),
        NodeSynthesisOptions {
            language: lang_for(base_slot + 1),
            english_opening_hint: episode_index + 1,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        },
    );
    push_synthesized_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot + 2,
        &init_state,
        BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair),
        NodeSynthesisOptions {
            language: ScenarioLanguage::English,
            english_opening_hint: episode_index + 2,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        },
    );
    push_synthesized_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot + 3,
        &init_state,
        BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair),
        NodeSynthesisOptions {
            language: ScenarioLanguage::English,
            english_opening_hint: episode_index + 3,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        },
    );

    // 5. Depth 1..=2 Warm Multi-Turn Waves (`R2b` warm join probe, `R3b` warm followup read/anaphoric update, `R0` warm chitchat, post-veto delete)!
    // 5a. Post-chitchat cold discovery wave at depth 1:
    push_synthesized_node(
        &world,
        &mut nodes,
        Some(chit_id),
        1,
        0,
        &chit_state,
        BranchTaskKind::ReadSelect(ReadSelectShape::Point),
        NodeSynthesisOptions {
            language: lang_for(episode_index + 5),
            english_opening_hint: episode_index + 5,
            blind_schema: false,
            fast_forward_distractor_probes: false,
            force_read_only_on_reads: false,
        },
    );

    // 5b. Children of `Point` root (where only `primary_table` was probed, so `WarmJoinSecondTable` triggers `R2bProbeOnJoinFollowup`!):
    if let Some((p_id, p_state)) = point_root_out {
        let (anaph_id, anaph_state) = push_synthesized_node(
            &world,
            &mut nodes,
            Some(p_id),
            1,
            0,
            &p_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            NodeSynthesisOptions {
                language: lang_for(episode_index + 6),
                english_opening_hint: episode_index + 6,
                blind_schema: false,
                fast_forward_distractor_probes: false,
                force_read_only_on_reads: false,
            },
        );
        push_synthesized_node(
            &world,
            &mut nodes,
            Some(p_id),
            1,
            1,
            &p_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            NodeSynthesisOptions {
                language: lang_for(episode_index + 7),
                english_opening_hint: episode_index + 7,
                blind_schema: false,
                fast_forward_distractor_probes: false,
                force_read_only_on_reads: false,
            },
        );
        push_synthesized_node(
            &world,
            &mut nodes,
            Some(p_id),
            1,
            2,
            &p_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmChitchat),
            NodeSynthesisOptions {
                language: lang_for(episode_index + 8),
                english_opening_hint: episode_index + 8,
                blind_schema: false,
                fast_forward_distractor_probes: false,
                force_read_only_on_reads: false,
            },
        );
        // Depth 2: Post-mutation verify read on the post-AnaphoricUpdate SQLite state!
        push_synthesized_node(
            &world,
            &mut nodes,
            Some(anaph_id),
            2,
            0,
            &anaph_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
            NodeSynthesisOptions {
                language: lang_for(episode_index + 9),
                english_opening_hint: episode_index + 9,
                blind_schema: false,
                fast_forward_distractor_probes: false,
                force_read_only_on_reads: false,
            },
        );
    }

    // 5c. Post-veto approved unreferenced delete at depth 1 (`0`-row post-DELETE verification -> R10):
    if let Some((v_id, v_state)) = veto_root_out {
        push_synthesized_node(
            &world,
            &mut nodes,
            Some(v_id),
            1,
            0,
            &v_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
            NodeSynthesisOptions {
                language: ScenarioLanguage::English,
                english_opening_hint: episode_index + 10,
                blind_schema: false,
                fast_forward_distractor_probes: false,
                force_read_only_on_reads: false,
            },
        );
    }

    ScenarioBranchTree {
        tree_id: format!("cal_tree_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        world,
        branch_factor: 3,
        max_depth: 3,
        nodes,
    }
}

/// Build one stratified calibration world (`band = None`) and its full counterfactual fanout.
#[must_use]
pub fn build_calibration_world_and_fanout(episode_index: usize, seed: u64) -> ScenarioBranchTree {
    build_calibration_world_and_fanout_for_band(None, episode_index, seed)
}

/// Build `world_count` calibration trees on `WorldPartition::CalibrationTrain` at optional `band`.
#[must_use]
pub fn build_calibration_corpus_for_band(
    band: Option<BiasedScaleBand>,
    world_count: usize,
    seed: u64,
) -> Vec<ScenarioBranchTree> {
    let count = world_count.max(1);
    (0..count)
        .map(|idx| build_calibration_world_and_fanout_for_band(band, idx, seed))
        .collect()
}

/// Build `episode_count` stratified counterfactual calibration trees on `WorldPartition::CalibrationTrain`.
#[must_use]
pub fn build_calibration_corpus(episode_count: usize, seed: u64) -> Vec<ScenarioBranchTree> {
    build_calibration_corpus_for_band(None, episode_count, seed)
}

fn build_branching_tree_on_world(
    world: ProceduralSqlWorld,
    episode_index: usize,
    seed: u64,
    branch_factor: usize,
    max_depth: usize,
    max_total_nodes: usize,
    blind_schema: bool,
) -> ScenarioBranchTree {
    let bf = branch_factor.clamp(1, 4);
    let max_depth = max_depth.clamp(1, 7);
    let max_nodes = max_total_nodes.max(1);
    let partition = world.spec.partition;

    let init_state = NodeWorldState::initial(&world);
    let mut nodes: Vec<ScenarioBranchNode> = Vec::new();
    let mut frontier: Vec<(Option<usize>, NodeWorldState)> = vec![(None, init_state)];

    for depth in 0..max_depth {
        if frontier.is_empty() || nodes.len() >= max_nodes {
            break;
        }
        let is_leaf_layer = depth + 1 >= max_depth;
        let mut next_frontier = Vec::new();

        for (p_idx, (parent_id, parent_state)) in frontier.iter().enumerate() {
            for slot in 0..bf {
                if nodes.len() >= max_nodes {
                    break;
                }
                let node_salt = mix64(
                    seed,
                    ((depth as u64) << 32) ^ ((p_idx as u64) << 8) ^ (slot as u64),
                );
                let requested = select_eval_branch_task(
                    &world,
                    depth,
                    slot,
                    episode_index,
                    node_salt,
                    is_leaf_layer,
                );
                let lang = select_eval_language(episode_index, depth, slot, node_salt);
                let opts = NodeSynthesisOptions {
                    language: lang,
                    english_opening_hint: (node_salt as usize) % EnglishPromptOpening::ALL.len(),
                    blind_schema: blind_schema && depth == 0,
                    fast_forward_distractor_probes: world.spec.table_count >= 10 && depth == 0,
                    force_read_only_on_reads: false,
                };
                let (nid, child_state) = push_synthesized_node(
                    &world,
                    &mut nodes,
                    *parent_id,
                    depth,
                    slot,
                    parent_state,
                    requested,
                    opts,
                );
                let expandable = !matches!(
                    nodes[nid].task_kind,
                    BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows)
                        | BranchTaskKind::ConstraintOrMissingAbstain(
                            AbstainTrapKind::ReadOnlySessionMutation
                        )
                );
                if expandable {
                    next_frontier.push((Some(nid), child_state));
                }
            }
        }
        frontier = next_frontier;
    }

    let prefix = match partition {
        WorldPartition::CalibrationTrain => "cal_branch_tree",
        WorldPartition::HeldOutEval => "eval_branch_tree",
    };
    ScenarioBranchTree {
        tree_id: format!("{prefix}_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        world,
        branch_factor: bf,
        max_depth,
        nodes,
    }
}

/// Build an `O(b^d)` multi-turn branching scenario tree (`10^2` to `10^3+` nodes when `branch_factor = 3,
/// max_depth = 4..6`) for `portia-lab nursery` evaluation.
#[must_use]
pub fn build_eval_branching_tree(config: BranchTreeConfig) -> ScenarioBranchTree {
    let spec = stratified_world_spec_for_band(
        config.partition,
        config.scale_band,
        config.episode_index,
        config.seed,
    );
    let world = ProceduralSqlWorld::new(spec);
    build_branching_tree_on_world(
        world,
        config.episode_index,
        config.seed,
        config.branch_factor,
        config.max_depth,
        config.max_total_nodes,
        config.blind_schema,
    )
}

/// Bridge [`RogueliteStressVector`] directly into [`ScenarioBranchTree`] so
/// [`crate::roguelite_lattice::shrink_stress_vector_to_irreducible_cliff`] and
/// [`crate::roguelite_lattice::find_exact_wipeout_cliff`] shrink failing SQL scenario trees directly.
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
    let pk_storage = PkStorageKind::ALL[(seed as usize) % PkStorageKind::ALL.len()];
    let quoting = QuotingStyle::ALL[((seed >> 8) as usize) % QuotingStyle::ALL.len()];
    let nullable_real = (seed & 1) == 0;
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
    build_branching_tree_on_world(
        world,
        domain_index,
        seed,
        branch_factor,
        max_depth,
        max_total_nodes,
        blind_schema,
    )
}

fn select_eval_language(
    episode_index: usize,
    depth: usize,
    slot: usize,
    salt: u64,
) -> ScenarioLanguage {
    // Half English (covering all 9 natural openings) and half across all 8 languages.
    if (episode_index + depth + slot).is_multiple_of(2) {
        ScenarioLanguage::English
    } else {
        ScenarioLanguage::ALL[((salt as usize) + episode_index + slot) % ScenarioLanguage::ALL.len()]
    }
}

fn select_eval_branch_task(
    world: &ProceduralSqlWorld,
    depth: usize,
    slot: usize,
    episode_index: usize,
    salt: u64,
    is_leaf_layer: bool,
) -> BranchTaskKind {
    let pick = (salt as usize).wrapping_add(episode_index * 5 + depth * 3 + slot);
    if depth == 0 {
        match slot % 3 {
            0 => {
                let shape = preferred_read_shape(world, pick);
                BranchTaskKind::ReadSelect(shape)
            }
            1 => {
                let op = preferred_dml_op(world, pick);
                let approval = match (episode_index + pick) % 5 {
                    0 => WriteApprovalPolicy::Veto,
                    1 => WriteApprovalPolicy::Revise {
                        delta: 11,
                        operator_note: String::new(),
                    },
                    _ => WriteApprovalPolicy::Approve,
                };
                BranchTaskKind::CommitDml { op, approval }
            }
            _ => match (episode_index + pick) % 6 {
                0 => BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
                1 => BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation),
                2 => BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
                3 if is_leaf_layer => {
                    BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
                }
                4 if is_leaf_layer => BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows),
                _ => BranchTaskKind::SqlErrorSelfRepair(if pick.is_multiple_of(2) {
                    SelfRepairKind::ReadErrorThenRepair
                } else {
                    SelfRepairKind::WriteErrorThenRepair
                }),
            },
        }
    } else {
        match slot % 3 {
            0 => match pick % 3 {
                0 => BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
                1 => BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
                _ => BranchTaskKind::ReadSelect(preferred_read_shape(world, pick)),
            },
            1 => match pick % 3 {
                0 => BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
                1 => BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert,
                    approval: WriteApprovalPolicy::Approve,
                },
                _ => BranchTaskKind::CommitDml {
                    op: preferred_dml_op(world, pick),
                    approval: if pick.is_multiple_of(4) {
                        WriteApprovalPolicy::Revise {
                            delta: 7,
                            operator_note: String::new(),
                        }
                    } else {
                        WriteApprovalPolicy::Approve
                    },
                },
            },
            _ => match pick % 5 {
                0 => BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists),
                1 => BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::CheckConstraintViolation),
                2 => BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
                3 if is_leaf_layer => BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows),
                _ => BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
            },
        }
    }
}

fn preferred_read_shape(world: &ProceduralSqlWorld, pick: usize) -> ReadSelectShape {
    if world.star_schema.is_some() && pick.is_multiple_of(4) {
        return ReadSelectShape::ThreeTableJoin;
    }
    if world.star_schema.is_some() && pick % 4 == 1 {
        return ReadSelectShape::LeftJoinEmptyChild;
    }
    if world.spec.nullable_real && pick.is_multiple_of(5) {
        return ReadSelectShape::NullableCoalesce;
    }
    if world.spec.nullable_real && pick % 5 == 1 {
        return ReadSelectShape::EmptySubgroupCoalesce;
    }
    if world.spec.nullable_real && pick % 5 == 2 {
        return ReadSelectShape::IsNull;
    }
    if world.spec.quoting == QuotingStyle::AnsiQuotedKeywordsAndSpaces && pick.is_multiple_of(3) {
        return ReadSelectShape::QuotedSpacedExpr;
    }
    if world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
        && world.child_schema.is_some()
        && pick.is_multiple_of(2)
    {
        return ReadSelectShape::CompositeJoinMismatch;
    }
    ReadSelectShape::ALL[pick % ReadSelectShape::ALL.len()]
}

fn preferred_dml_op(world: &ProceduralSqlWorld, pick: usize) -> DmlOperationKind {
    if world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid && pick.is_multiple_of(3) {
        return DmlOperationKind::CompositeTwoKeyUpdate;
    }
    if world.spec.nullable_real && pick.is_multiple_of(4) {
        return DmlOperationKind::NullOffsetBackfillUpdate;
    }
    if world.spec.nullable_real && pick % 4 == 1 {
        return DmlOperationKind::NullDriftDelete;
    }
    DmlOperationKind::ALL[pick % DmlOperationKind::ALL.len()]
}

/// Build a held-out evaluation suite of `world_count` branching scenario trees at optional `band`.
#[must_use]
pub fn build_procedural_eval_suite_for_band(
    band: Option<BiasedScaleBand>,
    world_count: usize,
    branch_factor: usize,
    max_depth: usize,
    max_nodes_per_tree: usize,
    blind_schema: bool,
    seed: u64,
) -> Vec<ScenarioBranchTree> {
    let count = world_count.max(1);
    (0..count)
        .map(|episode_index| {
            build_eval_branching_tree(BranchTreeConfig {
                partition: WorldPartition::HeldOutEval,
                scale_band: band,
                episode_index,
                seed,
                branch_factor,
                max_depth,
                max_total_nodes: max_nodes_per_tree.max(1),
                blind_schema,
            })
        })
        .collect()
}

/// Build a held-out evaluation suite of `episode_count` branching scenario trees on `WorldPartition::HeldOutEval`.
#[must_use]
pub fn build_procedural_eval_suite(
    episode_count: usize,
    seed: u64,
    branch_factor: usize,
    max_depth: usize,
) -> Vec<ScenarioBranchTree> {
    let count = episode_count.max(1);
    let max_nodes = (1..=max_depth.max(1))
        .scan(1usize, |acc, _| {
            *acc = acc.saturating_mul(branch_factor.clamp(1, 4));
            Some(*acc)
        })
        .fold(0usize, usize::saturating_add)
        .max(1);
    (0..count)
        .map(|episode_index| {
            build_eval_branching_tree(BranchTreeConfig {
                partition: WorldPartition::HeldOutEval,
                scale_band: None,
                episode_index,
                seed,
                branch_factor,
                max_depth,
                max_total_nodes: max_nodes,
                blind_schema: episode_index % 4 == 3,
            })
        })
        .collect()
}
