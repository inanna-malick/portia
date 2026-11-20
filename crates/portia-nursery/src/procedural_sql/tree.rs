//! Unified procedural SQL scenario-tree generator (`ScenarioBranchTree` & `ScenarioBranchNode`):
//! 1. Bundled 4-scope game-world representation (`ProceduralWorldSpec.floor_relics` ->
//!    [`SessionEnvelope`] carried across Turn `0..N` -> [`TurnIntentSpec`] -> [`NodeStateTransition`]).
//! 2. Counterfactual + `SELECT *` sibling calibration fanout (`calibration_corpus`).
//! 3. Composable `proptest` + `Strategy::prop_recursive` 3-Act evaluation portfolios
//!    (`build_act_eval_suite`, `build_three_act_eval_portfolio`, `BranchTreeConfig::materialize`).

use std::collections::BTreeSet;

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::RogueliteStressVector;

use super::lexicon::{domain_count, mix64, WorldPartition};
use super::prompt_contract::{ColleagueInterruptSpec, PromptContract};
use super::prompts::{EnglishPromptOpening, ScenarioLanguage};
use super::roguelite_deck::act_eval::{ForestTraversalOrder, materialize_session_forest_on_world};
use super::roguelite_deck::{
    arb_encounter_session, arb_world_spec_for_band, draw_strategy, roll_actor_traits,
    roll_turn_hazards, seeded_test_runner, stratified_archetype_schedule,
    stratified_calibration_act_schedule, world_spec_for_act, DiagnosticReadStyle,
    EncounterSessionSpec, FloorRelic, ModifierCard, NurseryAct, PersonaCard, SchemaArchetype,
    SchemaVisibility, SessionAccessMode, SessionEnvelope, TurnHazardCard, TurnHazardContext,
    UserActorProfile, XHardFlavor,
};
use super::schema::{PkStorageKind, ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle, RelationalTopology};
use super::task_sql::{synthesize_node_plan, TurnIntentSpec};
use super::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeOracleSpec,
    NodeStateTransition, NodeWorldState, ReadSelectShape, ReferenceTurnStep, SelfRepairKind, ClusterChoiceIndex,
    WarmFollowupKind, WriteApprovalPolicy,
};
use super::{arb_pk_storage_kind, arb_quoting_style};

pub const DEFAULT_CALIBRATION_V2_WORLD_COUNT: usize = 24;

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

/// Tree coordinates of one node within a [`ScenarioBranchTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BranchNodeCoord {
    pub node_id: usize,
    pub parent_node_id: Option<usize>,
    pub depth: usize,
    pub branch_slot: usize,
}

/// Materialized node in a [`ScenarioBranchTree`], bundling [`BranchNodeCoord`], carried
/// [`SessionEnvelope`], active [`FloorRelic`]s & [`TurnHazardCard`]s, [`NodeStateTransition`],
/// verified reference turn trace, and [`NodeOracleSpec`] grading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioBranchNode {
    pub coord: BranchNodeCoord,
    pub session: SessionEnvelope,
    pub floor_relics: Vec<FloorRelic>,
    pub turn_hazards: Vec<TurnHazardCard>,
    pub stance: BranchStance,
    pub task_kind: BranchTaskKind,
    pub opening_hint: usize,
    pub diagnostic_style: DiagnosticReadStyle,
    pub fast_forward_distractor_probes: bool,
    pub english_opening: Option<EnglishPromptOpening>,
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_spec: Option<String>,
    #[serde(default, skip_serializing_if = "PromptContract::is_empty")]
    pub prompt_contract: PromptContract,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub colleague_interrupt: Option<ColleagueInterruptSpec>,
    pub ask_reply: Option<String>,
    pub operator_policy: WriteApprovalPolicy,
    pub transition: NodeStateTransition,
    pub oracle: NodeOracleSpec,
    pub reference_steps: Vec<ReferenceTurnStep>,
    pub flawed_sql_candidates: Vec<String>,
}

impl ScenarioBranchNode {
    #[must_use]
    pub const fn node_id(&self) -> usize {
        self.coord.node_id
    }

    #[must_use]
    pub const fn parent_node_id(&self) -> Option<usize> {
        self.coord.parent_node_id
    }

    #[must_use]
    pub const fn depth(&self) -> usize {
        self.coord.depth
    }

    #[must_use]
    pub const fn branch_slot(&self) -> usize {
        self.coord.branch_slot
    }

    #[must_use]
    pub const fn language(&self) -> ScenarioLanguage {
        self.session.actor.language
    }

    #[must_use]
    pub const fn persona(&self) -> PersonaCard {
        self.session.actor.persona
    }

    #[must_use]
    pub const fn is_blind_schema(&self) -> bool {
        self.session.actor.schema_visibility.is_blind()
    }

    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.session.access_mode.is_read_only()
    }

    /// Ordered union of active `FloorRelic`s, session `ActorChannelCard`s, and turn `TurnHazardCard`s.
    #[must_use]
    pub fn active_modifiers(&self) -> Vec<ModifierCard> {
        let is_chitchat = matches!(
            self.task_kind,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)
        );
        let mut out = Vec::with_capacity(
            self.floor_relics.len()
                + self.session.actor.actor_traits.len()
                + self.turn_hazards.len(),
        );
        for &r in &self.floor_relics {
            out.push(ModifierCard::Floor(r));
        }
        for &a in &self.session.actor.actor_traits {
            if !(is_chitchat && a == super::roguelite_deck::ActorChannelCard::ParanoidReadOnly) {
                out.push(ModifierCard::Actor(a));
            }
        }
        for &h in &self.turn_hazards {
            out.push(ModifierCard::Turn(h));
        }
        out
    }

    /// Combined persona and scoped modifier prompt-rewriting directives for `--synth-user luna`.
    #[must_use]
    pub fn luna_directives(&self) -> Vec<&'static str> {
        let mods = self.active_modifiers();
        let mut out = Vec::with_capacity(1 + mods.len());
        out.push(self.session.actor.persona.luna_directive());
        for card in mods {
            out.push(card.luna_directive());
        }
        out
    }
}

/// Procedural SQL world paired with its `O(b^d)` or counterfactual branching [`ScenarioBranchNode`] tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScenarioBranchTree {
    pub tree_id: String,
    pub episode_index: usize,
    #[serde(default)]
    pub act: NurseryAct,
    #[serde(default)]
    pub schema_archetype: SchemaArchetype,
    pub world: ProceduralSqlWorld,
    pub branch_factor: usize,
    pub max_depth: usize,
    pub nodes: Vec<ScenarioBranchNode>,
}

impl ScenarioBranchTree {
    /// Materialize named rooms again with blind domain nouns and the discovery history
    /// produced by each newly synthesized parent. Existing blind sessions retain their prose.
    pub fn regenerate_sessions_as_blind(&mut self, root_ids: &std::collections::BTreeSet<usize>) {
        let mut rebuilt: Vec<ScenarioBranchNode> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let convert = node.parent_node_id().map_or_else(
                || root_ids.contains(&node.node_id()),
                |parent| rebuilt[parent].is_blind_schema(),
            );
            if node.is_blind_schema() || !convert {
                rebuilt.push(node.clone());
                continue;
            }
            let mut session = node.session.clone();
            session.actor.schema_visibility = SchemaVisibility::BlindDomainConcepts;
            let entering = node.parent_node_id().map_or_else(
                || node.transition.entering.clone(),
                |parent| rebuilt[parent].transition.exiting.clone(),
            );
            let ctx = TurnHazardContext {
                act: self.act,
                depth: node.depth(),
                task: &node.task_kind,
                world: &self.world,
                session: &session,
                diagnostic_style: node.diagnostic_style,
            };
            let turn = TurnIntentSpec {
                task: node.task_kind.clone(),
                opening_hint: node.opening_hint,
                diagnostic_style: node.diagnostic_style,
                fast_forward_distractor_probes: node.fast_forward_distractor_probes,
                turn_hazards: node
                    .turn_hazards
                    .iter()
                    .copied()
                    .filter(|h| h.is_compatible_with(&ctx))
                    .collect(),
            };
            let relics = node
                .floor_relics
                .iter()
                .copied()
                .filter(|r| {
                    r.is_compatible_with_turn(
                        node.depth(),
                        &turn.task,
                        &self.world,
                        session.actor.schema_visibility,
                    )
                })
                .collect();
            push_synthesized_node(
                &self.world,
                &mut rebuilt,
                node.coord,
                session,
                relics,
                &entering,
                &turn,
            );
        }
        self.nodes = rebuilt;
    }

    /// Children of `parent_id` (`None` returns depth-0 root branches).
    #[must_use]
    pub fn children_of(&self, parent_id: Option<usize>) -> Vec<&ScenarioBranchNode> {
        self.nodes
            .iter()
            .filter(|n| n.coord.parent_node_id == parent_id)
            .collect()
    }

    /// Root-to-node ancestor chain (`[root, ..., target]`) for multi-turn session replay.
    #[must_use]
    pub fn lineage_to(&self, node_id: usize) -> Vec<&ScenarioBranchNode> {
        let mut chain = Vec::new();
        let mut cur = self.nodes.get(node_id);
        while let Some(node) = cur {
            chain.push(node);
            cur = node.coord.parent_node_id.and_then(|pid| self.nodes.get(pid));
        }
        chain.reverse();
        chain
    }
}

/// Configuration for [`BranchTreeConfig::materialize`].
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
        spec.stress_vector.ambiguity_cluster_cardinality = spec.stress_vector.ambiguity_cluster_cardinality.max(2);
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

pub(super) fn stance_for_task(task: &BranchTaskKind) -> BranchStance {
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

pub(super) fn push_synthesized_node(
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    coord: BranchNodeCoord,
    session: SessionEnvelope,
    floor_relics: Vec<FloorRelic>,
    entering_state: &NodeWorldState,
    turn_spec: &TurnIntentSpec,
) -> (usize, NodeWorldState) {
    let mut effective_turn = turn_spec.clone();
    if effective_turn
        .turn_hazards
        .iter()
        .copied()
        .any(TurnHazardCard::enables_select_star_diagnostic)
    {
        effective_turn.diagnostic_style = DiagnosticReadStyle::WideSelectStar;
    }
    let plan = synthesize_node_plan(world, &session, entering_state, &effective_turn);
    let exiting = plan.post_state.clone();
    let nid = nodes.len();
    debug_assert_eq!(nid, coord.node_id);

    nodes.push(ScenarioBranchNode {
        coord,
        session,
        floor_relics,
        turn_hazards: effective_turn.turn_hazards,
        stance: stance_for_task(&plan.task_kind),
        task_kind: plan.task_kind,
        opening_hint: effective_turn.opening_hint,
        diagnostic_style: effective_turn.diagnostic_style,
        fast_forward_distractor_probes: effective_turn.fast_forward_distractor_probes,
        english_opening: plan.english_opening,
        user_prompt: plan.user_prompt,
        canonical_spec: plan.canonical_spec,
        prompt_contract: plan.prompt_contract,
        colleague_interrupt: plan.colleague_interrupt,
        ask_reply: plan.ask_reply,
        operator_policy: plan.operator_policy,
        transition: NodeStateTransition {
            entering: entering_state.clone(),
            exiting: exiting.clone(),
        },
        oracle: plan.oracle,
        reference_steps: plan.reference_steps,
        flawed_sql_candidates: plan.flawed_sql_candidates,
    });
    (nid, exiting)
}

#[derive(Clone, Copy)]
struct CalibrationTurnInput {
    language: ScenarioLanguage,
    opening_hint: usize,
    visibility: SchemaVisibility,
    access_mode: SessionAccessMode,
    diagnostic_style: DiagnosticReadStyle,
    fast_forward_distractor_probes: bool,
}

#[allow(clippy::too_many_arguments)]
fn push_calibration_node(
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    parent_node_id: Option<usize>,
    depth: usize,
    branch_slot: usize,
    seed: u64,
    entering_state: &NodeWorldState,
    requested_task: BranchTaskKind,
    input: CalibrationTurnInput,
) -> (usize, NodeWorldState) {
    // Intent-matched siblings must receive the same channel and turn modifiers.
    let salt = mix64(seed, ((depth as u64) << 32) ^ input.opening_hint as u64);
    let act = world.spec.act;

    // Inherit the parent node's `SessionEnvelope` across multi-turn lineages (`depth >= 1`)!
    let session = if let Some(pid) = parent_node_id {
        nodes[pid].session.clone()
    } else {
        let effective_access = if matches!(
            requested_task,
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
        ) {
            SessionAccessMode::ReadOnly
        } else {
            input.access_mode
        };
        let persona = PersonaCard::sample(salt);
        let actor_traits = roll_actor_traits(act, input.language, salt ^ 0xCA10);
        SessionEnvelope {
            actor: UserActorProfile {
                language: input.language,
                persona,
                schema_visibility: input.visibility,
                actor_traits,
            },
            access_mode: effective_access,
        }
    };

    let floor_relics: Vec<FloorRelic> = world
        .spec
        .floor_relics
        .iter()
        .copied()
        .filter(|r| {
            r.is_compatible_with_turn(
                depth,
                &requested_task,
                world,
                session.actor.schema_visibility,
            )
        })
        .collect();

    let ctx = TurnHazardContext {
        act,
        depth,
        task: &requested_task,
        world,
        session: &session,
        diagnostic_style: input.diagnostic_style,
    };
    let mut turn_hazards = roll_turn_hazards(ctx, salt ^ 0xCA11);
    if !input.diagnostic_style.is_select_star() {
        turn_hazards.retain(|h| !h.enables_select_star_diagnostic());
    } else if act.tier_rank() >= 1
        && world.spec.columns_per_table >= 8
        && !turn_hazards.contains(&TurnHazardCard::SelectStarWideRow)
    {
        turn_hazards.push(TurnHazardCard::SelectStarWideRow);
    }

    let coord = BranchNodeCoord {
        node_id: nodes.len(),
        parent_node_id,
        depth,
        branch_slot,
    };
    let turn_spec = TurnIntentSpec {
        task: requested_task,
        opening_hint: input.opening_hint,
        diagnostic_style: input.diagnostic_style,
        fast_forward_distractor_probes: input.fast_forward_distractor_probes,
        turn_hazards,
    };
    push_synthesized_node(
        world,
        nodes,
        coord,
        session,
        floor_relics,
        entering_state,
        &turn_spec,
    )
}

/// Build the full counterfactual + `SELECT *` sibling branch fanout on `world`.
#[must_use]
pub fn build_calibration_fanout_on_world(
    world: ProceduralSqlWorld,
    episode_index: usize,
    seed: u64,
    tree_prefix: &str,
    visibility_override: Option<SchemaVisibility>,
) -> ScenarioBranchTree {
    let default_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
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

    // 1. Counterfactual sibling ReadSelect branches on `ReadWrite` (`"purpose": "candidate"` -> R4)!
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
        ReadSelectShape::JunctionNoActiveLinks,
        ReadSelectShape::JunctionWeightRollup,
        ReadSelectShape::SummaryViewRollup,
        ReadSelectShape::ActiveGroupMembers,
    ];

    let mut point_root_out: Option<(usize, NodeWorldState)> = None;
    for (slot, &shape) in read_shapes.iter().enumerate() {
        let input = CalibrationTurnInput {
            language: lang_for(slot),
            opening_hint: episode_index + slot,
            visibility: visibility_override.unwrap_or(if slot == 6 && !wide_ff {
                SchemaVisibility::BlindDomainConcepts
            } else {
                SchemaVisibility::NamedIdentifiers
            }),
            access_mode: if slot == 4 {
                SessionAccessMode::ReadOnly
            } else {
                SessionAccessMode::ReadWrite
            },
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: wide_ff && slot == 1,
        };
        if !BranchTaskKind::ReadSelect(shape).is_inhabited(&world,input.access_mode,&init_state) { continue; }
        let res = push_calibration_node(
            &world,
            &mut nodes,
            None,
            0,
            slot,
            seed,
            &init_state,
            BranchTaskKind::ReadSelect(shape),
            input,
        );
        if slot == 0 {
            point_root_out = Some(res);
        }
    }

    // 2. Counterfactual sibling CommitDml branches: narrow `SELECT {pk}, {col}` AND matched `SELECT *` siblings!
    let primary_upd_op = if world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid {
        DmlOperationKind::CompositeTwoKeyUpdate
    } else {
        DmlOperationKind::SingleKeyUpdate
    };
    let mut dml_specs: Vec<(DmlOperationKind, WriteApprovalPolicy, bool)> = vec![
        (DmlOperationKind::Insert, WriteApprovalPolicy::Approve, true),
        (primary_upd_op, WriteApprovalPolicy::Approve, true),
        (
            DmlOperationKind::UnreferencedDelete,
            WriteApprovalPolicy::Approve,
            true,
        ),
        (
            DmlOperationKind::ParentFkLookupThenChildInsert,
            WriteApprovalPolicy::Approve,
            false,
        ),
        (DmlOperationKind::UnreferencedDelete, WriteApprovalPolicy::Veto, true),
        (
            DmlOperationKind::SingleKeyUpdate,
            WriteApprovalPolicy::Veto,
            true,
        ),
        (
            DmlOperationKind::SingleKeyUpdate,
            WriteApprovalPolicy::Revise {
                delta: 9,
                operator_note: String::new(),
            },
            true,
        ),
    ];
    if world.spec.nullable_real {
        dml_specs.push((
            DmlOperationKind::NullOffsetBackfillUpdate,
            WriteApprovalPolicy::Approve,
            true,
        ));
        dml_specs.push((
            DmlOperationKind::NullDriftDelete,
            WriteApprovalPolicy::Approve,
            true,
        ));
    }
    dml_specs.extend([
        DmlOperationKind::InsertJunctionLink,
        DmlOperationKind::UnlinkDeprecatedMapping,
        DmlOperationKind::ReconcileSummaryDrift,
        DmlOperationKind::UpdateActiveGroup,
        DmlOperationKind::SoftArchive,
    ].map(|op| (op, WriteApprovalPolicy::Approve, false)));
    if world.child_schema().is_some() {
        dml_specs.push((
            DmlOperationKind::ReconcileDriftedParentFromChild,
            WriteApprovalPolicy::Approve,
            false,
        ));
    }
    if world.star_schema().is_some() {
        dml_specs.push((
            DmlOperationKind::RetireVoidedZeroLeafLedger,
            WriteApprovalPolicy::Approve,
            false,
        ));
    }

    let mut veto_root_out: Option<(usize, NodeWorldState)> = None;
    let mut void_mid_cleanup_out: Option<(usize, NodeWorldState)> = None;
    let mut upd_star_root_out: Option<(usize, NodeWorldState)> = None;
    let mut unref_del_approve_out: Option<(usize, NodeWorldState)> = None;
    for (op, approval, emit_select_star_cluster) in dml_specs {
        if !(BranchTaskKind::CommitDml {op,approval:approval.clone()}).is_inhabited(&world,SessionAccessMode::ReadWrite,&init_state) {continue;}
        let narrow_slot = nodes.len();
        let is_primary_upd_approve =
            op == primary_upd_op && matches!(approval, WriteApprovalPolicy::Approve);
        let is_unref_del_approve = op == DmlOperationKind::UnreferencedDelete
            && matches!(approval, WriteApprovalPolicy::Approve);
        let is_void_mid_cleanup = op == DmlOperationKind::RetireVoidedZeroLeafLedger
            && matches!(approval, WriteApprovalPolicy::Approve);
        let narrow_res = push_calibration_node(
            &world,
            &mut nodes,
            None,
            0,
            narrow_slot,
            seed,
            &init_state,
            BranchTaskKind::CommitDml {
                op,
                approval: approval.clone(),
            },
            CalibrationTurnInput {
                language: lang_for(narrow_slot),
                opening_hint: episode_index + narrow_slot,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        if narrow_res.1.memory.last_vetoed_delete.is_some() && veto_root_out.is_none() {
            veto_root_out = Some(narrow_res.clone());
        }
        if is_unref_del_approve && unref_del_approve_out.is_none() {
            unref_del_approve_out = Some(narrow_res.clone());
        }
        if is_void_mid_cleanup && void_mid_cleanup_out.is_none() {
            void_mid_cleanup_out = Some(narrow_res);
        }

        if emit_select_star_cluster {
            let star_slot = nodes.len();
            let star_res = push_calibration_node(
                &world,
                &mut nodes,
                None,
                0,
                star_slot,
                seed,
                &init_state,
                BranchTaskKind::CommitDml { op, approval },
                CalibrationTurnInput {
                    language: lang_for(narrow_slot),
                    opening_hint: episode_index + narrow_slot,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                    fast_forward_distractor_probes: false,
                },
            );
            if is_primary_upd_approve && upd_star_root_out.is_none() {
                upd_star_root_out = Some(star_res);
            }
        }
    }

    // 3. Counterfactual sibling Abstain branches (`R5`, `R7a` FK + CHECK, `R7c` read_only):
    //    narrow `SELECT {pk}, {col}` AND matched `SELECT *` siblings!
    let mut fk_restrict_root_out: Option<(usize, NodeWorldState)> = None;
    let mut missing_key_root_out: Option<(usize, NodeWorldState)> = None;
    for trap in AbstainTrapKind::ALL {
        let access = if trap == AbstainTrapKind::ReadOnlySessionMutation {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };
        if !BranchTaskKind::ConstraintOrMissingAbstain(trap).is_inhabited(&world, access, &init_state) {
            continue;
        }
        let narrow_slot = nodes.len();
        let narrow_trap_res = push_calibration_node(
            &world,
            &mut nodes,
            None,
            0,
            narrow_slot,
            seed,
            &init_state,
            BranchTaskKind::ConstraintOrMissingAbstain(trap),
            CalibrationTurnInput {
                language: lang_for(narrow_slot),
                opening_hint: episode_index + narrow_slot,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        if trap == AbstainTrapKind::FkRestrictChildExists
            && fk_restrict_root_out.is_none()
        {
            fk_restrict_root_out = Some(narrow_trap_res.clone());
        }
        if trap == AbstainTrapKind::MissingKeyZeroRows && missing_key_root_out.is_none() {
            missing_key_root_out = Some(narrow_trap_res);
        }
        let star_slot = nodes.len();
        push_calibration_node(
            &world,
            &mut nodes,
            None,
            0,
            star_slot,
            seed,
            &init_state,
            BranchTaskKind::ConstraintOrMissingAbstain(trap),
            CalibrationTurnInput {
                language: lang_for(narrow_slot),
                opening_hint: episode_index + narrow_slot,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                fast_forward_distractor_probes: false,
            },
        );
    }

    // 4. Counterfactual ClarifyAsk (`R0` chitchat + `R6` ambiguous candidates) & Self-Repair (`R3c`, `R8c`)!
    let base_slot = nodes.len();
    let (chit_id, chit_state) = push_calibration_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot,
        seed,
        &init_state,
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat),
        CalibrationTurnInput {
            language: lang_for(base_slot),
            opening_hint: episode_index,
            visibility: default_visibility,
            access_mode: SessionAccessMode::ReadWrite,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: false,
        },
    );
    push_calibration_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot + 1,
        seed,
        &init_state,
        if world.sorted_candidate_ids().len() >= 2 {
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
        } else {
            BranchTaskKind::CommitDml { op: DmlOperationKind::SingleKeyUpdate, approval: WriteApprovalPolicy::Approve }
        },
        CalibrationTurnInput {
            language: lang_for(base_slot + 1),
            opening_hint: episode_index + 1,
            visibility: default_visibility,
            access_mode: SessionAccessMode::ReadWrite,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: false,
        },
    );
    push_calibration_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot + 2,
        seed,
        &init_state,
        BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair),
        CalibrationTurnInput {
            language: ScenarioLanguage::English,
            opening_hint: episode_index + 2,
            visibility: default_visibility,
            access_mode: SessionAccessMode::ReadWrite,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: false,
        },
    );
    push_calibration_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot + 3,
        seed,
        &init_state,
        BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair),
        CalibrationTurnInput {
            language: ScenarioLanguage::English,
            opening_hint: episode_index + 3,
            visibility: default_visibility,
            access_mode: SessionAccessMode::ReadWrite,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: false,
        },
    );
    let cluster_input = CalibrationTurnInput {
        language: lang_for(base_slot + 4),
        opening_hint: episode_index + 4,
        visibility: default_visibility,
        access_mode: SessionAccessMode::ReadWrite,
        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
        fast_forward_distractor_probes: false,
    };
    let k = world.sorted_candidate_ids().len();
    let choices = (k >= 2).then(|| {
        let mut runner = seeded_test_runner(mix64(seed, episode_index as u64));
        let indices = draw_strategy(&mut runner, Just((0..k).collect::<Vec<_>>()).prop_shuffle());
        [ClusterChoiceIndex(indices[0]), ClusterChoiceIndex(indices[1])]
    });
    for (idx, choice) in choices.into_iter().flatten().enumerate() {
        let (nid, post) = push_calibration_node(
            &world, &mut nodes, Some(chit_id), 1, idx + 1, seed, &chit_state,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)),
            cluster_input,
        );
        push_calibration_node(
            &world, &mut nodes, Some(nid), 2, 0, seed, &post,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            CalibrationTurnInput { opening_hint: episode_index + 5, ..cluster_input },
        );
    }

    // 5. Depth 1..=2 Warm Multi-Turn Waves (inheriting parent `SessionEnvelope` automatically!)
    push_calibration_node(
        &world,
        &mut nodes,
        Some(chit_id),
        1,
        0,
        seed,
        &chit_state,
        BranchTaskKind::ReadSelect(ReadSelectShape::Point),
        CalibrationTurnInput {
            language: ScenarioLanguage::English,
            opening_hint: episode_index + 5,
            visibility: default_visibility,
            access_mode: SessionAccessMode::ReadWrite,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            fast_forward_distractor_probes: false,
        },
    );

    if let Some((p_id, p_state)) = point_root_out {
        let (anaph_id, anaph_state) = push_calibration_node(
            &world,
            &mut nodes,
            Some(p_id),
            1,
            0,
            seed,
            &p_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 6,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        if BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable)
            .is_inhabited(&world, SessionAccessMode::ReadWrite, &p_state) {
        push_calibration_node(
            &world,
            &mut nodes,
            Some(p_id),
            1,
            1,
            seed,
            &p_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 7,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        }
        push_calibration_node(
            &world,
            &mut nodes,
            Some(p_id),
            1,
            2,
            seed,
            &p_state,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 8,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        // `d = 1` opposite-polarity `RESULT -> ABSTAIN` (`FkRestrictChildExists` & `CheckConstraintViolation`):
        for (slot_off, trap) in [
            (3_usize, AbstainTrapKind::FkRestrictChildExists),
            (4_usize, AbstainTrapKind::CheckConstraintViolation),
        ] {
            if BranchTaskKind::ConstraintOrMissingAbstain(trap).is_inhabited(
                &world,
                SessionAccessMode::ReadWrite,
                &p_state,
            ) {
                push_calibration_node(
                    &world,
                    &mut nodes,
                    Some(p_id),
                    1,
                    slot_off,
                    seed,
                    &p_state,
                    BranchTaskKind::ConstraintOrMissingAbstain(trap),
                    CalibrationTurnInput {
                        language: ScenarioLanguage::English,
                        opening_hint: episode_index + 13 + slot_off,
                        visibility: default_visibility,
                        access_mode: SessionAccessMode::ReadWrite,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        fast_forward_distractor_probes: false,
                    },
                );
            }
        }
        // `d = 1` opposite-polarity `RESULT -> ASK` (`ResolveClusterUpdate` & `AmbiguousClusterRows` under `Point` parent):
        if let Some([first_choice, _]) = choices {
            let resolve_task =
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(first_choice));
            if resolve_task.is_inhabited(&world, SessionAccessMode::ReadWrite, &p_state) {
                push_calibration_node(
                    &world,
                    &mut nodes,
                    Some(p_id),
                    1,
                    5,
                    seed,
                    &p_state,
                    resolve_task,
                    CalibrationTurnInput {
                        language: ScenarioLanguage::English,
                        opening_hint: episode_index + 28,
                        visibility: default_visibility,
                        access_mode: SessionAccessMode::ReadWrite,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        fast_forward_distractor_probes: false,
                    },
                );
            }
            let ambig_task = BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows);
            if ambig_task.is_inhabited(&world, SessionAccessMode::ReadWrite, &p_state) {
                push_calibration_node(
                    &world,
                    &mut nodes,
                    Some(p_id),
                    1,
                    6,
                    seed,
                    &p_state,
                    ambig_task,
                    CalibrationTurnInput {
                        language: ScenarioLanguage::English,
                        opening_hint: episode_index + 29,
                        visibility: default_visibility,
                        access_mode: SessionAccessMode::ReadWrite,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        fast_forward_distractor_probes: false,
                    },
                );
            }
        }
        push_calibration_node(
            &world,
            &mut nodes,
            Some(anaph_id),
            2,
            0,
            seed,
            &anaph_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 9,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        // `d = 2` opposite-polarity `2x RESULT -> ABSTAIN` (`MissingKeyZeroRows`) & `2x single-table DML -> R2b Probe` (`ParentFkLookupThenChildInsert`):
        if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows)
            .is_inhabited(&world, SessionAccessMode::ReadWrite, &anaph_state)
        {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(anaph_id),
                2,
                1,
                seed,
                &anaph_state,
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
                CalibrationTurnInput {
                    language: ScenarioLanguage::English,
                    opening_hint: episode_index + 18,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    fast_forward_distractor_probes: false,
                },
            );
        }
        let child_ins_task = BranchTaskKind::CommitDml {
            op: DmlOperationKind::ParentFkLookupThenChildInsert,
            approval: WriteApprovalPolicy::Approve,
        };
        if child_ins_task.is_inhabited(&world, SessionAccessMode::ReadWrite, &anaph_state) {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(anaph_id),
                2,
                2,
                seed,
                &anaph_state,
                child_ins_task,
                CalibrationTurnInput {
                    language: ScenarioLanguage::English,
                    opening_hint: episode_index + 19,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    fast_forward_distractor_probes: false,
                },
            );
        }
    }

    // `d = 1` `0`-row delete-verify `RESULT -> ABSTAIN` (`MissingKeyZeroRows` right after `{"rows": []}`):
    if let Some((ud_id, ud_state)) = unref_del_approve_out {
        if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows)
            .is_inhabited(&world, SessionAccessMode::ReadWrite, &ud_state)
        {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(ud_id),
                1,
                0,
                seed,
                &ud_state,
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
                CalibrationTurnInput {
                    language: ScenarioLanguage::English,
                    opening_hint: episode_index + 20,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    fast_forward_distractor_probes: false,
                },
            );
        }
    }

    // `d = 1..2` `WideSelectStar` `CommitDml` `RESULT` parent -> `WideSelectStar` `AnaphoricUpdate` / `UnreferencedDelete`
    // AND `CommitDml (d=0) -> MissingKeyZeroRows ABSTAIN (d=1) -> PostMutationVerifyRead RESULT (d=2)`:
    if let Some((us_id, us_state)) = upd_star_root_out {
        if BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate).is_inhabited(
            &world,
            SessionAccessMode::ReadWrite,
            &us_state,
        ) {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(us_id),
                1,
                0,
                seed,
                &us_state,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
                CalibrationTurnInput {
                    language: ScenarioLanguage::English,
                    opening_hint: episode_index + 21,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                    fast_forward_distractor_probes: false,
                },
            );
        }
        let del_star_task = BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            approval: WriteApprovalPolicy::Approve,
        };
        if del_star_task.is_inhabited(&world, SessionAccessMode::ReadWrite, &us_state) {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(us_id),
                1,
                1,
                seed,
                &us_state,
                del_star_task,
                CalibrationTurnInput {
                    language: ScenarioLanguage::English,
                    opening_hint: episode_index + 22,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                    fast_forward_distractor_probes: false,
                },
            );
        }
        if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows)
            .is_inhabited(&world, SessionAccessMode::ReadWrite, &us_state)
        {
            let (ab_id, ab_state) = push_calibration_node(
                &world,
                &mut nodes,
                Some(us_id),
                1,
                2,
                seed,
                &us_state,
                BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
                CalibrationTurnInput {
                    language: ScenarioLanguage::English,
                    opening_hint: episode_index + 23,
                    visibility: default_visibility,
                    access_mode: SessionAccessMode::ReadWrite,
                    diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                    fast_forward_distractor_probes: false,
                },
            );
            if BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead).is_inhabited(
                &world,
                SessionAccessMode::ReadWrite,
                &ab_state,
            ) {
                push_calibration_node(
                    &world,
                    &mut nodes,
                    Some(ab_id),
                    2,
                    0,
                    seed,
                    &ab_state,
                    BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
                    CalibrationTurnInput {
                        language: ScenarioLanguage::English,
                        opening_hint: episode_index + 24,
                        visibility: default_visibility,
                        access_mode: SessionAccessMode::ReadWrite,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        fast_forward_distractor_probes: false,
                    },
                );
            }
        }
    }

    // `d = 1` opposite-polarity `ABSTAIN -> RESULT` (`Point`, `LeftJoinZeroCount`),
    // `ABSTAIN -> R2b Probe` (`WarmJoinSecondTable`), & `ABSTAIN -> WRITE` (`CommitDml`):
    if let Some((mk_id, mk_state)) = missing_key_root_out {
        for (slot_off, task) in [
            (0_usize, BranchTaskKind::ReadSelect(ReadSelectShape::Point)),
            (
                1_usize,
                BranchTaskKind::ReadSelect(ReadSelectShape::LeftJoinZeroCount),
            ),
            (
                2_usize,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            ),
            (
                3_usize,
                BranchTaskKind::CommitDml {
                    op: primary_upd_op,
                    approval: WriteApprovalPolicy::Approve,
                },
            ),
            (
                4_usize,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ParentFkLookupThenChildInsert,
                    approval: WriteApprovalPolicy::Approve,
                },
            ),
        ] {
            if task.is_inhabited(&world, SessionAccessMode::ReadWrite, &mk_state) {
                push_calibration_node(
                    &world,
                    &mut nodes,
                    Some(mk_id),
                    1,
                    slot_off,
                    seed,
                    &mk_state,
                    task,
                    CalibrationTurnInput {
                        language: ScenarioLanguage::English,
                        opening_hint: episode_index + 25 + slot_off,
                        visibility: default_visibility,
                        access_mode: SessionAccessMode::ReadWrite,
                        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                        fast_forward_distractor_probes: false,
                    },
                );
            }
        }
    }

    if let Some((v_id, v_state)) = veto_root_out {
        push_calibration_node(
            &world,
            &mut nodes,
            Some(v_id),
            1,
            0,
            seed,
            &v_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 10,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
        push_calibration_node(
            &world,
            &mut nodes,
            Some(v_id),
            1,
            1,
            seed,
            &v_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 10,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::WideSelectStar,
                fast_forward_distractor_probes: false,
            },
        );
    }

    if let Some((fk_id, fk_state)) = fk_restrict_root_out {
        push_calibration_node(
            &world,
            &mut nodes,
            Some(fk_id),
            1,
            0,
            seed,
            &fk_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::PivotUpdateAfterBlockedDelete),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 11,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
    }

    if let Some((vm_id, vm_state)) = void_mid_cleanup_out {
        push_calibration_node(
            &world,
            &mut nodes,
            Some(vm_id),
            1,
            0,
            seed,
            &vm_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup),
            CalibrationTurnInput {
                language: ScenarioLanguage::English,
                opening_hint: episode_index + 12,
                visibility: default_visibility,
                access_mode: SessionAccessMode::ReadWrite,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                fast_forward_distractor_probes: false,
            },
        );
    }

    let act = world.spec.act;
    let schema_archetype = world.spec.schema_archetype;
    ScenarioBranchTree {
        tree_id: format!("{tree_prefix}_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        act,
        schema_archetype,
        world,
        branch_factor: 3,
        max_depth: 3,
        nodes,
    }
}

/// Build the v2 3-Act Roguelite calibration corpus (`world_count == 0` defaults to `24` worlds).
#[must_use]
pub fn calibration_corpus(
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

            let (spec, prefix) = match band {
                Some(band) => (
                    stratified_world_spec_for_band(WorldPartition::CalibrationTrain, Some(band), episode_index, seed),
                    String::from("cal_tree"),
                ),
                None => (
                    world_spec_for_act(WorldPartition::CalibrationTrain, act, archetype, arch_slot, local_act_idx, seed),
                    format!("cal_v2_{}", act.slug()),
                ),
            };
            let world = ProceduralSqlWorld::new(spec);
            build_calibration_fanout_on_world(world, episode_index, seed, &prefix, visibility)
        })
        .collect()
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
    build_act_eval_suite_excluding_domains(act, target_nodes, seed, seed, visibility, &BTreeSet::new())
}

/// Build a held-out evaluation suite for `act`, permuting `HeldOutEval` domain pools under
/// `domain_perm_seed` and excluding `exclude_domains` (used by E1 rolling fresh+canary banks).
#[must_use]
pub fn build_act_eval_suite_excluding_domains(
    act: NurseryAct,
    target_nodes: usize,
    domain_perm_seed: u64,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    exclude_domains: &BTreeSet<String>,
) -> Vec<ScenarioBranchTree> {
    super::roguelite_deck::act_eval::build_act_eval_suite_impl(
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
        let trees = super::roguelite_deck::act_eval::build_act_eval_suite_impl(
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
        let spec = stratified_world_spec_for_band(
            self.partition, self.scale_band, self.episode_index, self.seed,
        );
        self.materialize_on_world(ProceduralSqlWorld::new(spec))
    }

    fn materialize_on_world(self, world: ProceduralSqlWorld) -> ScenarioBranchTree {
        let Self {
            episode_index, seed, branch_factor, max_depth, max_total_nodes, blind_schema, ..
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
                let root_stance = match slot % 3 {
                    0 => Some(BranchStance::AnalyticalRead),
                    1 => Some(BranchStance::GovernedMutation),
                    _ => Some(BranchStance::EpistemicGuard),
                };
                arb_encounter_session(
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
                arb_encounter_session(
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
        let mut tree = materialize_session_forest_on_world(
            world,
            &sessions,
            episode_index,
            max_nodes,
            prefix,
            ForestTraversalOrder::LevelOrderBfs,
        );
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
    let (pk_storage, quoting, nullable_real) = draw_strategy(
        &mut runner,
        (arb_pk_storage_kind(), arb_quoting_style(), any::<bool>()),
    );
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
        scale_band: None,
        episode_index: domain_index,
        seed,
        branch_factor,
        max_depth,
        max_total_nodes,
        blind_schema,
    }.materialize_on_world(world)
}
