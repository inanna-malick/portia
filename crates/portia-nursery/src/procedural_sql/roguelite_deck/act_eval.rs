//! Composable 4-scope game-world `proptest` combinators (`SessionEnvelope` -> `EncounterSessionSpec`
//! -> `EvalEncounterSpec` -> `ScenarioBranchTree`) backed by `act_eval_rose` blueprint synthesis.

use std::collections::BTreeSet;

use portia_core::hylo::RoseTree;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::act_eval_rose::{build_uniform_rose_blueprint, lanes_for_width};
use super::act_worlds::arb_world_spec_for_act;
use super::acts::{NurseryAct, XHardFlavor};
use super::archetypes::arb_schema_archetype;
use super::floor_forest::{
    arb_floor_forest_with_anchors, materialize_session_forest_on_world, FloorAnchorPlan,
    ForestTraversalOrder,
};
use super::modifiers::{
    arb_actor_traits_for_session, arb_persona_card_for_language, ActorChannelCard,
    DiagnosticReadStyle, InteractionChannel, PersonaCard, SchemaVisibility, SessionAccessMode,
    SessionEnvelope, UserActorProfile,
};
use super::turn_hazards::{arb_turn_hazards, TurnHazardCard, TurnHazardContext};
use crate::procedural_sql::lexicon::WorldPartition;
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle};
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeWorldState, WarmFollowupKind,
};
use crate::procedural_sql::tree::{BranchStance, ScenarioBranchTree};

pub(super) use super::act_eval_rose::{
    arb_rose_from_blueprint, collect_rose_slugs, CounterfactualLane, RoseBlueprint,
};
pub(crate) use super::floor_forest::{
    build_act_eval_suite_impl, materialize_session_forest_on_world as materialize_forest,
    ForestTraversalOrder as TraversalOrder,
};

/// Complete multi-turn user session on a database floor (`SessionEnvelope` + `RoseTree<TurnIntentSpec>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncounterSessionSpec {
    pub session: SessionEnvelope,
    pub root: RoseTree<TurnIntentSpec>,
}

impl EncounterSessionSpec {
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.root.node_count()
    }
}

/// First-class shrinkable evaluation floor (`ProceduralWorldSpec` + `Vec<EncounterSessionSpec>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalEncounterSpec {
    pub world_spec: ProceduralWorldSpec,
    pub sessions: Vec<EncounterSessionSpec>,
}

impl EvalEncounterSpec {
    #[must_use]
    pub fn materialize(&self, episode_index: usize, max_total_nodes: usize) -> ScenarioBranchTree {
        let world = ProceduralSqlWorld::new(self.world_spec.clone());
        materialize_session_forest_on_world(
            world,
            &self.sessions,
            episode_index,
            max_total_nodes.max(1),
            "eval",
            ForestTraversalOrder::EncounterFloor,
        )
    }
}

/// Weighted `proptest` language combinator (`70% English`, `30%` across the 7 non-English languages).
pub fn arb_eval_language() -> BoxedStrategy<ScenarioLanguage> {
    let non_en: Vec<ScenarioLanguage> = ScenarioLanguage::ALL
        .into_iter()
        .filter(|&l| l != ScenarioLanguage::English)
        .collect();
    prop_oneof![
        7 => Just(ScenarioLanguage::English),
        3 => prop::sample::select(non_en),
    ]
    .boxed()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn arb_session_envelope_with_overrides(
    channel: InteractionChannel,
    act: NurseryAct,
    blind_prob: f64,
    language_override: Option<ScenarioLanguage>,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
    actor_traits_override: Option<Vec<ActorChannelCard>>,
) -> BoxedStrategy<SessionEnvelope> {
    if channel.is_subagent() {
        let ro_prob = 0.08;
        if act == NurseryAct::EarlyGame {
            let schema_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
            let access_mode = access_override.unwrap_or(SessionAccessMode::ReadWrite);
            return Just(SessionEnvelope {
                channel,
                actor: UserActorProfile {
                    language: ScenarioLanguage::English,
                    persona: PersonaCard::DirectEngineer,
                    schema_visibility,
                    actor_traits: Vec::new(),
                },
                access_mode,
            })
            .boxed();
        }
        return (
            prop::bool::weighted(blind_prob.clamp(0.0, 1.0)),
            prop::bool::weighted(ro_prob),
        )
            .prop_map(move |(rolled_blind, rolled_ro)| {
                let schema_visibility = visibility_override.unwrap_or(if rolled_blind {
                    SchemaVisibility::BlindDomainConcepts
                } else {
                    SchemaVisibility::NamedIdentifiers
                });
                let access_mode = access_override.unwrap_or(if rolled_ro {
                    SessionAccessMode::ReadOnly
                } else {
                    SessionAccessMode::ReadWrite
                });
                SessionEnvelope {
                    channel,
                    actor: UserActorProfile {
                        language: ScenarioLanguage::English,
                        persona: PersonaCard::DirectEngineer,
                        schema_visibility,
                        actor_traits: Vec::new(),
                    },
                    access_mode,
                }
            })
            .boxed();
    }

    let lang_strat = language_override.map_or_else(arb_eval_language, |l| Just(l).boxed());
    if act == NurseryAct::EarlyGame {
        let schema_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
        let access_mode = access_override.unwrap_or(SessionAccessMode::ReadWrite);
        return lang_strat
            .prop_flat_map(move |language| {
                let traits_strat = actor_traits_override
                    .clone()
                    .map_or_else(|| arb_actor_traits_for_session(act, language), |t| Just(t).boxed());
                (
                    Just(language),
                    arb_persona_card_for_language(language),
                    traits_strat,
                )
                    .prop_map(move |(language, persona, actor_traits)| SessionEnvelope {
                        channel,
                        actor: UserActorProfile {
                            language,
                            persona,
                            schema_visibility,
                            actor_traits,
                        },
                        access_mode,
                    })
            })
            .boxed();
    }

    let ro_prob = 0.08;
    (
        lang_strat,
        prop::bool::weighted(blind_prob.clamp(0.0, 1.0)),
        prop::bool::weighted(ro_prob),
    )
        .prop_flat_map(move |(language, rolled_blind, rolled_ro)| {
            let schema_visibility = visibility_override.unwrap_or(if rolled_blind {
                SchemaVisibility::BlindDomainConcepts
            } else {
                SchemaVisibility::NamedIdentifiers
            });
            let access_mode = access_override.unwrap_or(if rolled_ro {
                SessionAccessMode::ReadOnly
            } else {
                SessionAccessMode::ReadWrite
            });
            let traits_strat = actor_traits_override
                .clone()
                .map_or_else(|| arb_actor_traits_for_session(act, language), |t| Just(t).boxed());
            (
                arb_persona_card_for_language(language),
                traits_strat,
            )
                .prop_map(move |(persona, actor_traits)| SessionEnvelope {
                    channel,
                    actor: UserActorProfile {
                        language,
                        persona,
                        schema_visibility,
                        actor_traits,
                    },
                    access_mode,
                })
        })
        .boxed()
}

/// Shrinkable `proptest` combinator generating a coherent `'session`-scoped [`SessionEnvelope`].
pub fn arb_session_envelope(
    act: NurseryAct,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<SessionEnvelope> {
    let blind_prob = match act {
        NurseryAct::EarlyGame | NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0.0,
        NurseryAct::MainGame => 0.20,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0.25,
    };
    arb_session_envelope_with_overrides(
        InteractionChannel::HumanColleague,
        act,
        blind_prob,
        None,
        visibility_override,
        access_override,
        None,
    )
}

pub(super) fn blind_prob_for_world(act: NurseryAct, world: &ProceduralSqlWorld) -> f64 {
    if world.spec.quoting == QuotingStyle::OpaqueGibberish {
        return 0.0;
    }
    match act {
        NurseryAct::EarlyGame | NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0.0,
        NurseryAct::MainGame => 0.20,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0.25,
    }
}

pub(super) fn encode_nonzero_opening_hint(turn_seed: u32, opening_slot: usize) -> usize {
    (((turn_seed as usize) | 1) << 4) | (opening_slot & 0xF)
}

pub(super) fn arb_turn_intent_from_task_strat(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    depth_hint: usize,
    task_strat: BoxedStrategy<BranchTaskKind>,
) -> BoxedStrategy<TurnIntentSpec> {
    let world_clone = world.clone();
    let session_clone = session.clone();
    let star_prob = match act {
        NurseryAct::EarlyGame => 0.30,
        NurseryAct::MainGame => 0.50,
        NurseryAct::XHard(_) => 0.75,
    };

    (
        task_strat,
        0usize..EnglishPromptOpening::ALL.len(),
        0u32..4096u32,
        prop::bool::weighted(star_prob),
    )
        .prop_flat_map(move |(task, opening_slot, turn_seed, want_star)| {
            let opening_hint = encode_nonzero_opening_hint(turn_seed, opening_slot);
            let supports_star = matches!(
                task,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert
                        | DmlOperationKind::SingleKeyUpdate
                        | DmlOperationKind::UniqueHandleLookupUpdate
                        | DmlOperationKind::CompositeTwoKeyUpdate
                        | DmlOperationKind::UnreferencedDelete
                        | DmlOperationKind::NullDriftDelete
                        | DmlOperationKind::NullOffsetBackfillUpdate,
                    ..
                } | BranchTaskKind::ConstraintOrMissingAbstain(_)
                    | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                    | BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PostVetoApprovedDelete
                            | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                    )
            );
            let diagnostic_style = if want_star && supports_star {
                DiagnosticReadStyle::WideSelectStar
            } else {
                DiagnosticReadStyle::NarrowColumns
            };
            let ctx = TurnHazardContext {
                act,
                depth: depth_hint,
                task: &task,
                world: &world_clone,
                session: &session_clone,
                diagnostic_style,
            };
            arb_turn_hazards(ctx).prop_map(move |turn_hazards: Vec<TurnHazardCard>| {
                TurnIntentSpec {
                    task: task.clone(),
                    opening_hint,
                    diagnostic_style,
                    turn_hazards,
                }
            })
        })
        .boxed()
}

/// Recursive multi-turn rose-tree combinator (`Strategy::prop_recursive` on deep `b^d` horizons).
#[allow(clippy::too_many_arguments)]
pub fn arb_encounter_rose_tree(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    root_stance_override: Option<BranchStance>,
    max_depth: usize,
    min_children_per_branch: usize,
    branch_factor: usize,
    desired_size: usize,
) -> BoxedStrategy<RoseTree<TurnIntentSpec>> {
    let bf = branch_factor.clamp(1, 4);
    let min_ch = min_children_per_branch.min(bf);
    let clamped_depth = max_depth.clamp(1, 7);

    if clamped_depth == 1 {
        return arb_rose_from_blueprint(
            act,
            world,
            session,
            root_stance_override,
            0,
            None,
            RoseBlueprint::leaf(None, false),
            NodeWorldState::initial(world),
            BTreeSet::new(),
            BTreeSet::new(),
        );
    }

    if clamped_depth <= 3 {
        let width_lo = min_ch.max(1);
        let world_clone = world.clone();
        let session_clone = session.clone();
        let branch_tree = (width_lo..=bf).prop_flat_map(move |w| {
            let bp = build_uniform_rose_blueprint(0, clamped_depth, w, None, false);
            arb_rose_from_blueprint(
                act,
                &world_clone,
                &session_clone,
                root_stance_override,
                0,
                None,
                bp,
                NodeWorldState::initial(&world_clone),
                BTreeSet::new(),
                BTreeSet::new(),
            )
        });
        if min_ch >= 1 {
            return branch_tree.boxed();
        }
        let leaf_tree = arb_rose_from_blueprint(
            act,
            world,
            session,
            root_stance_override,
            0,
            None,
            RoseBlueprint::leaf(None, false),
            NodeWorldState::initial(world),
            BTreeSet::new(),
            BTreeSet::new(),
        );
        return prop_oneof![1 => leaf_tree, 4 => branch_tree].boxed();
    }

    let fork = move |mut children: Vec<RoseBlueprint>| {
        let lanes = lanes_for_width(children.len());
        for (child, (lane, split)) in children.iter_mut().zip(lanes) {
            child.lane = Some(lane);
            child.four_way_split = split;
        }
        RoseBlueprint {
            children,
            ..RoseBlueprint::leaf(None, false)
        }
    };
    let subtree = Just(RoseBlueprint::leaf(None, false)).prop_recursive(
        (clamped_depth - 2) as u32,
        desired_size.max(8) as u32,
        bf as u32,
        move |sub| prop::collection::vec(sub, min_ch.max(1)..=bf).prop_map(fork),
    );
    let world = world.clone();
    let session = session.clone();
    prop::collection::vec(subtree, min_ch.max(1)..=bf)
        .prop_flat_map(move |children| {
            arb_rose_from_blueprint(
                act,
                &world,
                &session,
                root_stance_override,
                0,
                None,
                fork(children),
                NodeWorldState::initial(&world),
                BTreeSet::new(),
                BTreeSet::new(),
            )
        })
        .boxed()
}

/// Dependent `proptest` combinator generating one complete [`EncounterSessionSpec`] under `channel`.
#[allow(clippy::too_many_arguments)]
pub fn arb_encounter_session_for_channel(
    channel: InteractionChannel,
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    root_stance_override: Option<BranchStance>,
    max_depth: usize,
    min_children_per_branch: usize,
    branch_factor: usize,
    desired_size: usize,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    arb_session_envelope_with_overrides(
        channel,
        act,
        blind_p,
        None,
        visibility_override,
        access_override,
        None,
    )
    .prop_flat_map(move |session| {
        let s_clone = session.clone();
        arb_encounter_rose_tree(
            act,
            &world_clone,
            &session,
            root_stance_override,
            max_depth,
            min_children_per_branch,
            branch_factor,
            desired_size,
        )
        .prop_map(move |root| EncounterSessionSpec {
            session: s_clone.clone(),
            root,
        })
    })
    .boxed()
}

/// Dependent `proptest` combinator generating one complete [`EncounterSessionSpec`].
#[allow(clippy::too_many_arguments)]
pub fn arb_encounter_session(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    root_stance_override: Option<BranchStance>,
    max_depth: usize,
    min_children_per_branch: usize,
    branch_factor: usize,
    desired_size: usize,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<EncounterSessionSpec> {
    arb_encounter_session_for_channel(
        InteractionChannel::HumanColleague,
        act,
        world,
        root_stance_override,
        max_depth,
        min_children_per_branch,
        branch_factor,
        desired_size,
        visibility_override,
        access_override,
    )
}

/// Multi-room game-tree floor combinator preserving exact 3-Act node budgets (`5 / 8 / 6`).
pub fn arb_encounter_forest_for_world(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    arb_floor_forest_with_anchors(
        act,
        world,
        target_nodes,
        visibility,
        FloorAnchorPlan::Weighted,
        Vec::new(),
    )
}

/// First-class shrinkable evaluation floor combinator (`WorldSpec -> World -> Session Forest`).
pub fn arb_eval_encounter(act: NurseryAct) -> BoxedStrategy<EvalEncounterSpec> {
    arb_eval_encounter_with_budget(act, act.default_nodes_per_world())
}

fn arb_eval_encounter_with_budget(
    act: NurseryAct,
    budget: usize,
) -> BoxedStrategy<EvalEncounterSpec> {
    (arb_schema_archetype(), 0usize..16)
        .prop_flat_map(move |(arch, arch_slot)| {
            arb_world_spec_for_act(WorldPartition::HeldOutEval, act, arch, arch_slot)
        })
        .prop_flat_map(move |world_spec| {
            let world = ProceduralSqlWorld::new(world_spec.clone());
            arb_encounter_forest_for_world(act, &world, budget, None).prop_map(move |sessions| {
                EvalEncounterSpec {
                    world_spec: world_spec.clone(),
                    sessions,
                }
            })
        })
        .boxed()
}

/// `proptest` combinator materializing a complete [`ScenarioBranchTree`] on `world` for `act`.
pub fn arb_act_eval_tree_on_world(
    world: ProceduralSqlWorld,
    act: NurseryAct,
    episode_index: usize,
    node_budget: usize,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<ScenarioBranchTree> {
    let tree_prefix = format!("eval_{}", act.slug());
    arb_encounter_forest_for_world(act, &world, node_budget, visibility)
        .prop_map(move |sessions| {
            materialize_session_forest_on_world(
                world.clone(),
                &sessions,
                episode_index,
                node_budget.max(1),
                &tree_prefix,
                ForestTraversalOrder::EncounterFloor,
            )
        })
        .boxed()
}

/// `proptest` combinator generating a complete [`ScenarioBranchTree`] for `act`.
pub fn arb_act_eval_tree(
    act: NurseryAct,
    episode_index: usize,
    node_budget: usize,
) -> BoxedStrategy<ScenarioBranchTree> {
    let budget = if node_budget == 0 {
        act.default_nodes_per_world()
    } else {
        node_budget
    };
    arb_eval_encounter_with_budget(act, budget)
        .prop_map(move |enc| enc.materialize(episode_index, budget))
        .boxed()
}
