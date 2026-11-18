//! Unified procedural SQL scenario-tree generator (`ScenarioBranchTree` & `ScenarioBranchNode`):
//! 1. Bundled 4-scope game-world representation (`ProceduralWorldSpec.floor_relics` ->
//!    [`SessionEnvelope`] carried across Turn `0..N` -> [`TurnIntentSpec`] -> [`NodeStateTransition`]).
//! 2. Counterfactual + `SELECT *` sibling calibration fanout (`build_calibration_corpus_v2`).
//! 3. Composable `proptest` + `Strategy::prop_recursive` 3-Act evaluation portfolios
//!    (`build_act_eval_suite`, `build_three_act_eval_portfolio`, `build_eval_branching_tree`).

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::RogueliteStressVector;

use super::lexicon::{domain_count, mix64, WorldPartition};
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
    NodeStateTransition, NodeWorldState, ReadSelectShape, ReferenceTurnStep, SelfRepairKind, TwinChoice,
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
    if partition == WorldPartition::CalibrationTrain && episode_index == 0 && spec.table_count < 2 {
        let relics = spec.floor_relics.clone();
        let mut sv = spec.stress_vector;
        sv.schema_graph_topology = 2;
        sv.fk_chain_depth = 2;
        spec = ProceduralWorldSpec::from_stress_vector(
            partition,
            spec.domain_index,
            sv,
            spec.pk_storage,
            spec.quoting,
            spec.nullable_real,
            spec.seed,
        )
        .with_floor_relics(&relics);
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
    if world.child_schema.is_some() {
        dml_specs.push((
            DmlOperationKind::ReconcileDriftedParentFromChild,
            WriteApprovalPolicy::Approve,
            false,
        ));
    }
    if world.star_schema.is_some() {
        dml_specs.push((
            DmlOperationKind::RetireVoidedZeroLeafLedger,
            WriteApprovalPolicy::Approve,
            false,
        ));
    }

    let mut veto_root_out: Option<(usize, NodeWorldState)> = None;
    let mut void_mid_cleanup_out: Option<(usize, NodeWorldState)> = None;
    for (op, approval, emit_select_star_twin) in dml_specs {
        if !(BranchTaskKind::CommitDml {op,approval:approval.clone()}).is_inhabited(&world,SessionAccessMode::ReadWrite,&init_state) {continue;}
        let narrow_slot = nodes.len();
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
        if is_void_mid_cleanup && void_mid_cleanup_out.is_none() {
            void_mid_cleanup_out = Some(narrow_res);
        }

        if emit_select_star_twin {
            let star_slot = nodes.len();
            push_calibration_node(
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
        }
    }

    // 3. Counterfactual sibling Abstain branches (`R5`, `R7a` FK + CHECK, `R7c` read_only):
    //    narrow `SELECT {pk}, {col}` AND matched `SELECT *` siblings!
    let mut fk_restrict_root_out: Option<(usize, NodeWorldState)> = None;
    for trap in AbstainTrapKind::ALL {
        if trap == AbstainTrapKind::FkRestrictChildExists && world.spec.topology == RelationalTopology::SingleTable { continue; }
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
            && world.spec.table_count >= 2
            && fk_restrict_root_out.is_none()
        {
            fk_restrict_root_out = Some(narrow_trap_res);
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

    // 4. Counterfactual ClarifyAsk (`R0` chitchat + `R6` ambiguous twins) & Self-Repair (`R3c`, `R8c`)!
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
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows),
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
    let twin_input = CalibrationTurnInput {
        language: lang_for(base_slot + 4),
        opening_hint: episode_index + 4,
        visibility: default_visibility,
        access_mode: SessionAccessMode::ReadWrite,
        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
        fast_forward_distractor_probes: false,
    };
    for (idx, choice) in [TwinChoice::First, TwinChoice::Second].into_iter().enumerate() {
        let (nid, post) = push_calibration_node(
            &world, &mut nodes, Some(chit_id), 1, idx + 1, seed, &chit_state,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(choice)),
            twin_input,
        );
        push_calibration_node(
            &world, &mut nodes, Some(nid), 2, 0, seed, &post,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            CalibrationTurnInput { opening_hint: episode_index + 5, ..twin_input },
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
        if world.spec.topology != RelationalTopology::SingleTable {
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

/// Build one procedural calibration world (`WorldPartition::CalibrationTrain`) for an optional
/// [`BiasedScaleBand`] and its full counterfactual + `SELECT *` branch fanout.
#[must_use]
pub fn build_calibration_world_and_fanout_for_band(
    band: Option<BiasedScaleBand>,
    episode_index: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> ScenarioBranchTree {
    let spec = stratified_world_spec_for_band(
        WorldPartition::CalibrationTrain,
        band,
        episode_index,
        seed,
    );
    let world = ProceduralSqlWorld::new(spec);
    build_calibration_fanout_on_world(world, episode_index, seed, "cal_tree", visibility)
}

/// Build one stratified calibration world (`band = None`) and its full counterfactual fanout.
#[must_use]
pub fn build_calibration_world_and_fanout(episode_index: usize, seed: u64) -> ScenarioBranchTree {
    build_calibration_world_and_fanout_for_band(None, episode_index, seed, None)
}

/// Build `world_count` calibration trees on `WorldPartition::CalibrationTrain` at optional `band`.
#[must_use]
pub fn build_calibration_corpus_for_band(
    band: Option<BiasedScaleBand>,
    world_count: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    let count = world_count.max(1);
    (0..count)
        .map(|idx| build_calibration_world_and_fanout_for_band(band, idx, seed, visibility))
        .collect()
}

/// Build `episode_count` stratified counterfactual calibration trees on `WorldPartition::CalibrationTrain`.
#[must_use]
pub fn build_calibration_corpus(episode_count: usize, seed: u64) -> Vec<ScenarioBranchTree> {
    build_calibration_corpus_for_band(None, episode_count, seed, None)
}

/// Build the v2 3-Act Roguelite calibration corpus (`world_count == 0` defaults to `24` worlds).
#[must_use]
pub fn build_calibration_corpus_v2(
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

            let spec = world_spec_for_act(
                WorldPartition::CalibrationTrain,
                act,
                archetype,
                arch_slot,
                local_act_idx,
                seed,
            );
            let world = ProceduralSqlWorld::new(spec);
            let prefix = format!("cal_v2_{}", act.slug());
            build_calibration_fanout_on_world(world, episode_index, seed, &prefix, visibility)
        })
        .collect()
}

/// Build a held-out evaluation suite for a specific [`NurseryAct`].
#[must_use]
pub fn build_act_eval_suite(
    act: NurseryAct,
    target_nodes: usize,
    seed: u64,
    visibility: Option<SchemaVisibility>,
) -> Vec<ScenarioBranchTree> {
    super::roguelite_deck::act_eval::build_act_eval_suite_impl(act, target_nodes, 0, seed, visibility)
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

    let mut portfolio = Vec::with_capacity(36);
    for (act, target, salt) in acts_and_targets {
        let ep_base = portfolio.len();
        let trees = super::roguelite_deck::act_eval::build_act_eval_suite_impl(
            act,
            target,
            ep_base,
            mix64(seed, salt),
            visibility,
        );
        portfolio.extend(trees);
    }
    portfolio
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
    let mut runner = seeded_test_runner(mix64(seed, 0xB112_D001));
    let blind_flags = draw_strategy(
        &mut runner,
        prop::collection::vec(prop::bool::weighted(0.25), count),
    );
    (0..count)
        .zip(blind_flags)
        .map(|(episode_index, blind_schema)| {
            build_eval_branching_tree(BranchTreeConfig {
                partition: WorldPartition::HeldOutEval,
                scale_band: None,
                episode_index,
                seed,
                branch_factor,
                max_depth,
                max_total_nodes: max_nodes,
                blind_schema,
            })
        })
        .collect()
}
