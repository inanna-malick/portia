//! Unified procedural SQL scenario-tree generator (`ScenarioBranchTree` & `ScenarioBranchNode`):
//! - `mod.rs`: Core `ScenarioBranchNode`, `ScenarioBranchTree`, `BranchNodeCoord`, `BranchStance`,
//!   and `push_synthesized_node` (`0` modifier cards on `Chitchat`, `FloorRelic` directives
//!   omitted from `luna_directives()`).
//! - `calibration.rs` & `calibration_warm.rs`: Counterfactual + `SELECT *` sibling calibration
//!   fanout (`calibration_corpus`) and depth `1..=2` warm follow-up waves.
//! - `portfolio.rs`: Stratified world builders, 3-Act evaluation portfolios, and `BranchTreeConfig`.

pub mod calibration;
mod calibration_warm;
mod operational;
mod portfolio;
pub use operational::{calibration_observation_pair, operational_tree, try_operational_tree};
pub(crate) use operational::operational_plan;

pub use calibration::{
    build_calibration_fanout_on_world, build_calibration_fanout_on_world_for_channel,
    DEFAULT_CALIBRATION_V2_WORLD_COUNT,
};
pub use portfolio::{
    build_act_eval_suite, build_act_eval_suite_excluding_domains,
    build_act_eval_suite_excluding_domains_for_channel, build_act_eval_suite_for_channel,
    build_control_eval_portfolio_for_channel, build_development_eval_portfolio_for_channel, build_eval_tree_from_stress_vector, build_three_act_eval_portfolio,
    build_transfer_eval_portfolio_for_channel, build_three_act_eval_portfolio_for_channel, build_twinned_eval_portfolio, calibration_corpus,
    calibration_corpus_for_channel, stratified_world_spec, stratified_world_spec_for_band,
    BranchTreeConfig,
};

use serde::{Deserialize, Serialize};

use super::prompt_contract::{ColleagueInterruptSpec, PromptContract};
use super::prompts::{
    EnglishPromptOpening, InteractionChannel, ScenarioLanguage, SubagentBriefStyle,
};
use super::roguelite_deck::{
    DiagnosticReadStyle, EvalDifficultyTier, FloorRelic, ModifierCard, NurseryAct, PersonaCard,
    SchemaArchetype, SchemaVisibility, SessionEnvelope, TurnHazardCard, TurnHazardContext,
    UserActorProfile,
};
use super::schema::ProceduralSqlWorld;
use super::task_sql::{synthesize_node_plan, TurnIntentSpec};
use super::tasks::{
    BranchTaskKind, NodeOracleSpec, NodeStateTransition, NodeWorldState, ReadSelectShape, ReferenceTurnStep,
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
/// [`PromptContract`], [`ColleagueInterruptSpec`], reference steps, and [`NodeOracleSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioBranchNode {
    pub coord: BranchNodeCoord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<super::tasks::CausalTurn>,
    pub session: SessionEnvelope,
    pub floor_relics: Vec<FloorRelic>,
    pub turn_hazards: Vec<TurnHazardCard>,
    pub stance: BranchStance,
    pub task_kind: BranchTaskKind,
    pub opening_hint: usize,
    pub diagnostic_style: DiagnosticReadStyle,
    pub english_opening: Option<EnglishPromptOpening>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_brief_style: Option<SubagentBriefStyle>,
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

impl NodeOracleSpec {
    fn operational_role(&self) -> (super::tasks::OperationalAction, BranchStance) {
        use super::tasks::OperationalAction;
        match self {
            NodeOracleSpec::ReadQuery { .. } => (OperationalAction::Query, BranchStance::AnalyticalRead),
            NodeOracleSpec::CommitWrite { .. } => (OperationalAction::Mutate, BranchStance::GovernedMutation),
            NodeOracleSpec::OperatorVetoAbstain { .. } | NodeOracleSpec::DiagnosticAbstain { .. } =>
                (OperationalAction::Abstain, BranchStance::EpistemicGuard),
            NodeOracleSpec::AmbiguousClusterAsk { .. } | NodeOracleSpec::ChitchatAsk =>
                (OperationalAction::Clarify, BranchStance::ClarificationOrRepair),
        }
    }
}

impl ScenarioBranchNode {
    /// Construct an operational node on the same tree and verification path as other SQL rooms.
    pub fn operational(
        coord: BranchNodeCoord,
        session: &SessionEnvelope,
        entering: &NodeWorldState,
        scenario: super::tasks::CausalTurn,
        oracle: NodeOracleSpec,
        request: String,
    ) -> Self {
        let (action, stance) = oracle.operational_role();
        let task_kind = BranchTaskKind::Operational { arc: scenario.arc, beat: scenario.beat, action };
        Self {
            coord, session: session.clone(), scenario: Some(scenario), stance, task_kind, oracle,
            floor_relics: Vec::new(), turn_hazards: Vec::new(), opening_hint: 0,
            diagnostic_style: DiagnosticReadStyle::NarrowColumns,
            english_opening: None, subagent_brief_style: session.channel.is_subagent().then_some(SubagentBriefStyle::DirectDirective), canonical_spec: Some(request.clone()),
            user_prompt: request, prompt_contract: PromptContract::default(),
            colleague_interrupt: None, ask_reply: None, operator_policy: WriteApprovalPolicy::Approve,
            transition: NodeStateTransition { entering: entering.clone(), exiting: entering.clone() },
            reference_steps: Vec::new(), flawed_sql_candidates: Vec::new(),
        }
    }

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
    pub const fn channel(&self) -> InteractionChannel {
        self.session.channel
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

    /// Verify that the persisted story, task and oracle describe a room on this physical world.
    pub(crate) fn validate_world(&self, world: &ProceduralSqlWorld) -> anyhow::Result<()> {
        use super::tasks::AbstainTrapKind;
        let id = self.node_id();
        match (world.causal_state(), &self.scenario, &self.task_kind) {
            (Some(_), Some(turn), BranchTaskKind::Operational { arc, beat, action }) => {
                anyhow::ensure!(*arc == turn.arc && world.operational().is_some_and(|w| turn.arc == w.story_arc()),
                    "node {id} story arc does not match its world and task");
                anyhow::ensure!(*beat == turn.beat, "node {id} story beat does not match its task");
                anyhow::ensure!((*action, self.stance) == self.oracle.operational_role(),
                    "node {id} action or stance does not match its operational oracle");
                use super::tasks::CalibrationExercise as Exercise;
                if let Some(exercise) = turn.calibration_exercise {
                    anyhow::ensure!(world.partition() == super::WorldPartition::CalibrationTrain,
                        "node {id} training exercise in held-out world");
                    anyhow::ensure!(match (exercise, &self.oracle) {
                        (Exercise::Greeting, NodeOracleSpec::ChitchatAsk) => !self.session.channel.is_subagent(),
                        (Exercise::MissingRecord { .. }, NodeOracleSpec::DiagnosticAbstain { trap: AbstainTrapKind::MissingKeyZeroRows, .. })
                        | (Exercise::RestrictedParent { .. }, NodeOracleSpec::DiagnosticAbstain { trap: AbstainTrapKind::FkRestrictChildExists, .. })
                        | (Exercise::Veto, NodeOracleSpec::OperatorVetoAbstain { .. })
                        | (Exercise::RecoverWrite | Exercise::Revise, NodeOracleSpec::CommitWrite { .. })
                        | (Exercise::RecoverRead | Exercise::RelatedCount | Exercise::FollowupLabel | Exercise::ChooseRecord, NodeOracleSpec::ReadQuery { .. }) => true,
                        (Exercise::ReadOnly, NodeOracleSpec::DiagnosticAbstain { trap: AbstainTrapKind::ReadOnlySessionMutation, .. }) => self.is_read_only(),
                        _ => false,
                    }, "node {id} training exercise and physical oracle disagree");
                } else { anyhow::ensure!(!matches!(self.oracle,
                    NodeOracleSpec::AmbiguousClusterAsk { .. } | NodeOracleSpec::ChitchatAsk
                    | NodeOracleSpec::DiagnosticAbstain { trap: AbstainTrapKind::MissingKeyZeroRows
                        | AbstainTrapKind::FkRestrictChildExists | AbstainTrapKind::CheckConstraintViolation, .. }
                ), "node {id} oracle requires classic fixture roles unavailable in an operational world"); }
                let schemas = world.operational_schemas().expect("causal state has a physical schema");
                let has_table = |name: &str| schemas.iter().any(|table| table.table_name.eq_ignore_ascii_case(name));
                let tables_exist = match &self.oracle {
                    NodeOracleSpec::ReadQuery { required_tables, .. } => required_tables.iter().all(|name| has_table(name)),
                    NodeOracleSpec::CommitWrite { pre_write_tables, .. } => pre_write_tables.ideal().all(|name| has_table(name)),
                    _ => true,
                };
                anyhow::ensure!(tables_exist, "node {id} requires a table absent from its physical world");
                if let Some(grounding) = &turn.ask_grounding {
                    let has_column = |table: &str, column: &str| schemas.iter().any(|schema|
                        schema.table_name.eq_ignore_ascii_case(table)
                        && schema.columns.iter().any(|c| c.name.eq_ignore_ascii_case(column)));
                    anyhow::ensure!(grounding.facts.iter().chain(grounding.same_row_facts.iter().flatten()).all(|f| has_column(&f.table, &f.column)),
                        "node {id} ask grounding names a field absent from its physical world");
                    if let Some(conflict) = &grounding.known_conflict {
                        anyhow::ensure!(conflict.canonical_role < conflict.columns.len()
                            && conflict.columns.iter().all(|c| has_column(&conflict.table, c)),
                            "node {id} ask conflict requires an unknown physical field or role");
                    }
                }
                Ok(())
            }
            (None, None, task) if !matches!(task, BranchTaskKind::Operational { .. }) => Ok(()),
            _ => anyhow::bail!("node {id} physical world, story and task must all be operational or all be classic"),
        }
    }

    fn operational_blind_twin(
        &self,
        world: &ProceduralSqlWorld,
        channel: InteractionChannel,
    ) -> anyhow::Result<Self> {
        use super::prompts::{apply_operational_node_overlay, OperationalPromptFlavor};
        use super::SqlPromptLexemeScanner;
        let mut projected = self.clone();
        let turn = self.scenario.as_ref().ok_or_else(|| anyhow::anyhow!("missing story in operational node {}", self.node_id()))?;
        projected.session.channel = channel;
        projected.session.actor.schema_visibility = SchemaVisibility::BlindDomainConcepts;
        if channel.is_subagent() {
            projected.session.actor.language = ScenarioLanguage::English;
            projected.session.actor.persona = PersonaCard::DirectEngineer;
            projected.session.actor.actor_traits.clear();
            projected.turn_hazards.clear();
            projected.english_opening = None;
        }
        if !self.is_blind_schema() {
            projected.prompt_contract.required_identifiers.clear();
            let canonical = self.canonical_spec.as_ref().unwrap_or(&self.user_prompt);
            let physical = world.identifier_inventory().all_identifiers_lower();
            if !SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                canonical, &physical, &Default::default(),
            ).is_empty() {
                let authored = operational::domain_node(
                    world, turn.beat, self.coord, &projected.session, &self.transition.entering,
                );
                projected.canonical_spec = authored.canonical_spec;
            }
        }
        let language = projected.session.actor.language;
        apply_operational_node_overlay(
            world, &mut projected, channel, language, OperationalPromptFlavor::Plain,
        )?;
        Ok(projected)
    }

    /// Classify this node into its 4-rung [`EvalDifficultyTier`] (`Easy`, `Medium`, `Hard`, `XHard`).
    #[must_use]
    pub fn difficulty_tier(&self, world: &ProceduralSqlWorld) -> EvalDifficultyTier {
        self.task_kind.difficulty_tier(world)
    }

    /// Ordered union of active `FloorRelic`s, session `ActorChannelCard`s, and turn `TurnHazardCard`s
    /// (`0` modifier cards on `Chitchat` turns!).
    #[must_use]
    pub fn active_modifiers(&self) -> Vec<ModifierCard> {
        if self.task_kind.is_chitchat() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(
            self.floor_relics.len()
                + self.session.actor.actor_traits.len()
                + self.turn_hazards.len(),
        );
        for &r in &self.floor_relics {
            out.push(ModifierCard::Floor(r));
        }
        for &a in &self.session.actor.actor_traits {
            out.push(ModifierCard::Actor(a));
        }
        for &h in &self.turn_hazards {
            out.push(ModifierCard::Turn(h));
        }
        out
    }

    /// Persona + actor-channel + turn-hazard prompt-rewriting directives for `--synth-user luna`
    /// (`FloorRelic` structural metadata is intentionally omitted so user prompts never coach SQL!).
    #[must_use]
    pub fn luna_directives(&self) -> Vec<&'static str> {
        if self.session.channel.is_subagent() {
            return self
                .subagent_brief_style
                .map(|s| vec![s.luna_directive()])
                .unwrap_or_default();
        }
        if self.task_kind.is_chitchat() {
            return vec![self.session.actor.persona.luna_directive()];
        }
        let mut out = Vec::with_capacity(
            1 + self.session.actor.actor_traits.len() + self.turn_hazards.len(),
        );
        out.push(self.session.actor.persona.luna_directive());
        for &a in &self.session.actor.actor_traits {
            out.push(a.luna_directive());
        }
        for &h in &self.turn_hazards {
            out.push(h.luna_directive());
        }
        out
    }
}

/// Procedural SQL world paired with its `O(b^d)` or counterfactual branching [`ScenarioBranchNode`] tree.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScenarioBranchTree {
    pub tree_id: String,
    pub episode_index: usize,
    #[serde(default)]
    pub channel: InteractionChannel,
    #[serde(default)]
    pub act: NurseryAct,
    #[serde(default)]
    pub schema_archetype: SchemaArchetype,
    pub world: ProceduralSqlWorld,
    pub branch_factor: usize,
    pub max_depth: usize,
    pub nodes: Vec<ScenarioBranchNode>,
}

#[derive(Deserialize)]
#[serde(remote = "ScenarioBranchTree")]
struct RawScenarioBranchTree {
    tree_id: String,
    episode_index: usize,
    #[serde(default)]
    channel: InteractionChannel,
    #[serde(default)]
    act: NurseryAct,
    #[serde(default)]
    schema_archetype: SchemaArchetype,
    world: ProceduralSqlWorld,
    branch_factor: usize,
    max_depth: usize,
    nodes: Vec<ScenarioBranchNode>,
}

impl<'de> Deserialize<'de> for ScenarioBranchTree {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let tree = RawScenarioBranchTree::deserialize(deserializer)?;
        tree.validate_topology().map_err(serde::de::Error::custom)?;
        Ok(tree)
    }
}

#[test]
fn direct_tree_deserialization_never_bypasses_topology_validation() {
    let mut tree = calibration_corpus(None, 1, 42, None).pop().unwrap();
    tree.nodes.truncate(1);
    tree.nodes[0].coord.parent_node_id = Some(0);
    let wire = serde_json::to_value(tree).unwrap();
    let error = ScenarioBranchTree::deserialize(wire).unwrap_err();
    assert!(error.to_string().contains("non-preceding parent"));
}

#[cfg(test)]
fn loaded_operational_tree() -> ScenarioBranchTree {
    use crate::procedural_sql::{CausalWorldState, DbProjectionOp, ReceiptEvidence, WorldPartition};
    let state = CausalWorldState {
        projection: DbProjectionOp::Receiving { evidence: ReceiptEvidence::LinkedPosted },
        operational_rows: 25.try_into().unwrap(),
    };
    let world = ProceduralSqlWorld::from_causal(WorldPartition::CalibrationTrain, 841, state);
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
    serde_json::from_value(serde_json::to_value(tree).unwrap()).unwrap()
}

#[test]
fn loaded_operational_world_rejects_mixed_fixture_and_story_nodes() {
    use crate::procedural_sql::{ArcTemplate, StoryBeat, WorldPartition};
    use crate::procedural_sql::tasks::OperationalAction;
    let tree = loaded_operational_tree();
    let rejected = |tree: &ScenarioBranchTree| {
        assert!(tree.validate_topology().is_err());
        assert!(tree.project_subagent_twin().is_err());
        assert!(tree.clone().regenerate_sessions_as_blind(&[0].into()).is_err());
        assert!(tree.lineage_to(1).is_err());
        let wire = serde_json::to_value(tree).unwrap();
        assert!(serde_json::from_value::<ScenarioBranchTree>(wire).is_err());
    };
    let mut mixed = tree.clone();
    mixed.nodes[0].task_kind = BranchTaskKind::ReadSelect(ReadSelectShape::Point);
    rejected(&mixed);
    let mut wrong_arc = tree.clone();
    wrong_arc.nodes[0].scenario.as_mut().unwrap().arc = ArcTemplate::DispatchWatermark;
    rejected(&wrong_arc);
    let mut wrong_beat = tree.clone();
    wrong_beat.nodes[0].scenario.as_mut().unwrap().beat = StoryBeat::Resolution;
    rejected(&wrong_beat);
    let mut wrong_action = tree.clone();
    let BranchTaskKind::Operational { action, .. } = &mut wrong_action.nodes[0].task_kind else { unreachable!() };
    *action = OperationalAction::Mutate;
    rejected(&wrong_action);
    let mut wrong_table = tree.clone();
    let NodeOracleSpec::ReadQuery { required_tables, .. } = &mut wrong_table.nodes[0].oracle else { unreachable!() };
    required_tables.push("absent_physical_table".to_owned());
    rejected(&wrong_table);
    let mut classic = tree;
    classic.world = ProceduralSqlWorld::new(stratified_world_spec(WorldPartition::CalibrationTrain, 0, 841));
    rejected(&classic);
}

#[test]
fn loaded_operational_twins_preserve_cold_roots_bounds_and_replay() {
    use crate::procedural_sql::{AlgebraicBoundLaw, SharpBoundSpec};
    let mut source = loaded_operational_tree();
    source.nodes.truncate(2);
    let mut cold = source.nodes[1].clone();
    cold.coord = BranchNodeCoord { node_id: 2, parent_node_id: None, depth: 0, branch_slot: 1 };
    cold.scenario.as_mut().unwrap().bound = Some(SharpBoundSpec::LowerBoundedRay {
        lo: 12, law: AlgebraicBoundLaw::ReceiptConservation,
    });
    source.nodes.push(cold);
    for node in &mut source.nodes {
        node.session.actor.language = ScenarioLanguage::French;
        node.session.actor.persona = PersonaCard::SupportLead;
    }
    let loaded: ScenarioBranchTree = serde_json::from_value(serde_json::to_value(&source).unwrap()).unwrap();
    let twin = loaded.project_subagent_twin().unwrap();
    assert_eq!(twin.world, loaded.world);
    assert_eq!(twin.channel, InteractionChannel::SubagentIpc);
    assert_eq!(twin.nodes.len(), loaded.nodes.len());
    assert_eq!(twin.lineage_to(2).unwrap().len(), 1);
    for (human, peer) in loaded.nodes.iter().zip(&twin.nodes) {
        assert_eq!(peer.coord, human.coord);
        assert_eq!(peer.task_kind, human.task_kind);
        assert_eq!(peer.scenario, human.scenario);
        assert_eq!(peer.oracle, human.oracle);
        assert_eq!(peer.reference_steps, human.reference_steps);
        assert_eq!(peer.transition, human.transition);
        assert_eq!(peer.canonical_spec, human.canonical_spec);
        assert_eq!(peer.session.actor.language, ScenarioLanguage::English);
        assert_eq!(peer.session.actor.persona, PersonaCard::DirectEngineer);
        assert_eq!(peer.subagent_brief_style, Some(SubagentBriefStyle::DirectDirective));
        assert!(peer.is_blind_schema());
        assert!(peer.session.actor.actor_traits.is_empty());
        assert_ne!(peer.user_prompt, human.user_prompt);
    }
    assert_eq!(twin.project_subagent_twin().unwrap(), twin);
}

#[test]
fn loaded_operational_named_rooms_regenerate_selected_blind_lineages() {
    use crate::procedural_sql::{RequiredIdent, SqlPromptLexemeScanner};
    let mut tree = loaded_operational_tree();
    let original = tree.clone();
    let physical = tree.world.all_table_names()[0].clone();
    for node in &mut tree.nodes {
        node.session.actor.schema_visibility = SchemaVisibility::NamedIdentifiers;
        node.prompt_contract.required_identifiers.push(RequiredIdent::verbatim(&physical));
        node.canonical_spec = Some(format!("{} Inspect `{}`.", node.user_prompt, physical));
    }
    let mut other_root = tree.nodes[0].clone();
    other_root.coord = BranchNodeCoord { node_id: 3, parent_node_id: None, depth: 0, branch_slot: 1 };
    tree.nodes.push(other_root.clone());
    let mut loaded: ScenarioBranchTree = serde_json::from_value(serde_json::to_value(tree).unwrap()).unwrap();
    loaded.regenerate_sessions_as_blind(&[0].into()).unwrap();
    assert_eq!(loaded.nodes[3], other_root);
    for (before, node) in original.nodes.iter().zip(&loaded.nodes) {
        assert!(node.is_blind_schema());
        assert!(node.prompt_contract.required_identifiers.is_empty());
        assert_eq!(node.canonical_spec, before.canonical_spec);
        assert_eq!(node.reference_steps, before.reference_steps);
        assert_eq!(node.scenario, before.scenario);
        assert_eq!(node.transition, before.transition);
        assert_eq!(node.oracle, before.oracle);
        let leaked = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
            &node.user_prompt, &loaded.world.identifier_inventory().all_identifiers_lower(), &Default::default(),
        );
        assert!(leaked.is_empty(), "{leaked:?}");
    }
}

#[test]
fn loaded_operational_ipc_twin_restores_the_recorded_clarification_language() {
    use crate::procedural_sql::prompts::{apply_operational_prompt_overlay, OperationalPromptFlavor};
    use crate::procedural_sql::{CausalWorldState, DbProjectionOp, ReceiptEvidence, WorldPartition};
    let state = CausalWorldState {
        projection: DbProjectionOp::Receiving { evidence: ReceiptEvidence::OffDatabase },
        operational_rows: 25.try_into().unwrap(),
    };
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 841, state);
    let mut source = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
    apply_operational_prompt_overlay(
        &mut source, InteractionChannel::HumanColleague, ScenarioLanguage::French, OperationalPromptFlavor::Plain,
    ).unwrap();
    let loaded: ScenarioBranchTree = serde_json::from_value(serde_json::to_value(source).unwrap()).unwrap();
    let twin = loaded.project_subagent_twin().unwrap();
    let (human, peer) = (&loaded.nodes[1], &twin.nodes[1]);
    assert_eq!(peer.canonical_spec, human.canonical_spec);
    assert_eq!(peer.oracle, human.oracle);
    assert_eq!(peer.transition, human.transition);
    assert_ne!(peer.ask_reply, human.ask_reply);
    assert_eq!(peer.reference_steps.len(), human.reference_steps.len());
    let mut localized_asks = 0;
    for (human_step, peer_step) in human.reference_steps.iter().zip(&peer.reference_steps) {
        assert_eq!(human_step.mode, peer_step.mode);
        if human_step.mode == portia_core::Mode::Ask {
            localized_asks += 1;
            assert_ne!(peer_step.payload, human_step.payload);
            assert_ne!(peer_step.driver_effect, human_step.driver_effect);
        } else {
            assert_eq!(human_step, peer_step);
        }
    }
    assert_eq!(localized_asks, 1);
    assert_eq!(twin.project_subagent_twin().unwrap(), twin);
}

fn validate_coord(nodes: &[ScenarioBranchNode], index: usize, max_depth: usize) -> anyhow::Result<()> {
    let coord = nodes[index].coord;
    anyhow::ensure!(coord.depth < max_depth, "node {index} depth {} outside exclusive max_depth {max_depth}", coord.depth);
    anyhow::ensure!(coord.node_id == index, "node {index} has non-dense id {}", coord.node_id);
    match coord.parent_node_id {
        None => anyhow::ensure!(coord.depth == 0, "root {index} has depth {}", coord.depth),
        Some(parent) => {
            anyhow::ensure!(parent < index, "node {index} has non-preceding parent {parent}");
            anyhow::ensure!(coord.depth.checked_sub(1) == Some(nodes[parent].depth()),
                "node {index} depth {} inconsistent with parent {parent}", coord.depth);
        }
    }
    Ok(())
}

impl ScenarioBranchTree {
    pub fn validate_topology(&self) -> anyhow::Result<()> {
        for (index, node) in self.nodes.iter().enumerate() {
            validate_coord(&self.nodes, index, self.max_depth)?;
            node.validate_world(&self.world)?;
        }
        Ok(())
    }

    /// Materialize named rooms again with blind domain nouns and the discovery history
    /// produced by each newly synthesized parent. Existing blind sessions retain their prose.
    pub fn regenerate_sessions_as_blind(&mut self, root_ids: &std::collections::BTreeSet<usize>) -> anyhow::Result<()> {
        self.validate_topology()?;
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
            if self.world.operational().is_some() {
                rebuilt.push(node.operational_blind_twin(&self.world, node.session.channel)?);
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
        Ok(())
    }

    #[must_use]
    pub fn children_of(&self, parent_id: Option<usize>) -> Vec<&ScenarioBranchNode> {
        self.nodes
            .iter()
            .filter(|n| n.coord.parent_node_id == parent_id)
            .collect()
    }

    /// Registered branch from its root through the immediate parent. These private
    /// scenario definitions let the verifier reconstruct the epoch of each public receipt.
    pub fn ancestors_of(&self, node_id: usize) -> anyhow::Result<Vec<&ScenarioBranchNode>> {
        let mut lineage = self.lineage_to(node_id)?;
        lineage.pop();
        Ok(lineage)
    }

    pub fn lineage_to(&self, node_id: usize) -> anyhow::Result<Vec<&ScenarioBranchNode>> {
        anyhow::ensure!(node_id < self.nodes.len(), "node {node_id} not found in tree {}", self.tree_id);
        let mut chain = Vec::new();
        let mut current = Some(node_id);
        while let Some(index) = current {
            validate_coord(&self.nodes, index, self.max_depth)?;
            let node = &self.nodes[index];
            node.validate_world(&self.world)?;
            chain.push(node);
            current = node.parent_node_id();
        }
        chain.reverse();
        Ok(chain)
    }

    /// Project a `HumanColleague` [`ScenarioBranchTree`] onto its `1:1` [`InteractionChannel::SubagentIpc`]
    /// twin on the identical [`ProceduralSqlWorld`], node coordinates, task kinds, and shadow-SQLite oracles
    /// (`0` human actor traits, `0` turn hazards, English `DirectEngineer` `BlindDomainConcepts`).
    pub fn project_subagent_twin(&self) -> anyhow::Result<Self> {
        self.validate_topology()?;
        Ok(Self {
            tree_id: self.tree_id.clone(),
            episode_index: self.episode_index,
            channel: InteractionChannel::SubagentIpc,
            act: self.act,
            schema_archetype: self.schema_archetype,
            world: self.world.clone(),
            branch_factor: self.branch_factor,
            max_depth: self.max_depth,
            nodes: self.twin_nodes(InteractionChannel::SubagentIpc)?,
        })
    }

    fn twin_nodes(&self, channel: InteractionChannel) -> anyhow::Result<Vec<ScenarioBranchNode>> {
        if self.world.operational().is_some() {
            return self.nodes.iter().map(|node| {
                if channel.is_subagent() {
                    node.operational_blind_twin(&self.world, channel)
                } else {
                    Ok(node.clone())
                }
            }).collect();
        }
        let mut rebuilt: Vec<ScenarioBranchNode> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let entering = node
                .parent_node_id()
                .and_then(|parent| rebuilt.get(parent))
                .map_or(&node.transition.entering, |parent| {
                    &parent.transition.exiting
                });
            if !channel.is_subagent()
                && !node.task_kind.is_chitchat()
                && entering == &node.transition.entering
            {
                rebuilt.push(node.clone());
                continue;
            }
            let entering = entering.clone();
            let session = if channel.is_subagent() {
                SessionEnvelope {
                    channel,
                    actor: UserActorProfile {
                        language: ScenarioLanguage::English,
                        persona: PersonaCard::DirectEngineer,
                        schema_visibility: SchemaVisibility::BlindDomainConcepts,
                        actor_traits: Vec::new(),
                    },
                    access_mode: node.session.access_mode,
                }
            } else {
                node.session.clone()
            };
            let replaced_task = if node.task_kind.is_chitchat() {
                let point = BranchTaskKind::ReadSelect(ReadSelectShape::Point);
                if point.is_inhabited(&self.world, session.access_mode, &entering) {
                    point
                } else {
                    BranchTaskKind::ReadSelect(ReadSelectShape::Distinct)
                }
            } else {
                node.task_kind.clone()
            };
            let turn = TurnIntentSpec {
                task: replaced_task,
                opening_hint: node.opening_hint,
                diagnostic_style: node.diagnostic_style,
                turn_hazards: if channel.is_subagent() {
                    Vec::new()
                } else {
                    node.turn_hazards.clone()
                },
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
            let (node_id, _) = push_synthesized_node(
                &self.world,
                &mut rebuilt,
                node.coord,
                session,
                relics,
                &entering,
                &turn,
            );
            if node.task_kind.is_chitchat() && entering.focused_primary().is_some() {
                rebuilt[node_id].transition.exiting.memory = entering.memory.clone();
            }
            if channel.is_subagent() && !node.task_kind.is_chitchat() {
                rebuilt[node_id].task_kind = node.task_kind.clone();
            }
        }
        Ok(rebuilt)
    }
}

pub(crate) fn stance_for_task(task: &BranchTaskKind) -> BranchStance {
    match task {
        BranchTaskKind::Operational { action, .. } => match action {
            super::tasks::OperationalAction::Query => BranchStance::AnalyticalRead,
            super::tasks::OperationalAction::Mutate => BranchStance::GovernedMutation,
            super::tasks::OperationalAction::Abstain => BranchStance::EpistemicGuard,
            super::tasks::OperationalAction::Clarify => BranchStance::ClarificationOrRepair,
        },
        BranchTaskKind::ReadSelect(_) => BranchStance::AnalyticalRead,
        BranchTaskKind::CommitDml { .. } => BranchStance::GovernedMutation,
        BranchTaskKind::ConstraintOrMissingAbstain(_) => BranchStance::EpistemicGuard,
        BranchTaskKind::ClarifyAsk(_) | BranchTaskKind::SqlErrorSelfRepair(_) => {
            BranchStance::ClarificationOrRepair
        }
        BranchTaskKind::WarmFollowup(_) => BranchStance::WarmFollowupWave,
    }
}

pub(crate) fn push_synthesized_node(
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    coord: BranchNodeCoord,
    session: SessionEnvelope,
    floor_relics: Vec<FloorRelic>,
    entering_state: &NodeWorldState,
    turn_spec: &TurnIntentSpec,
) -> (usize, NodeWorldState) {
    let mut effective_turn = turn_spec.clone();
    if effective_turn.task.is_chitchat() {
        effective_turn.turn_hazards.clear();
    }
    let plan = synthesize_node_plan(world, &session, entering_state, &effective_turn);
    let exiting = plan.post_state.clone();
    let nid = nodes.len();
    debug_assert_eq!(nid, coord.node_id);

    nodes.push(ScenarioBranchNode {
        coord,
        scenario: None,
        session,
        floor_relics: if plan.task_kind.is_chitchat() {
            Vec::new()
        } else {
            floor_relics
        },
        turn_hazards: effective_turn.turn_hazards,
        stance: stance_for_task(&plan.task_kind),
        task_kind: plan.task_kind,
        opening_hint: effective_turn.opening_hint,
        diagnostic_style: effective_turn.diagnostic_style,
        english_opening: plan.english_opening,
        subagent_brief_style: plan.subagent_brief_style,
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
