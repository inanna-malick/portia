//! Composable 4-scope game-world `proptest` combinators:
//! `ProceduralWorldSpec` (`FloorRelic`s) -> [`EncounterSessionSpec`] ([`SessionEnvelope`] +
//! recursive `Strategy::prop_recursive` [`RoseTree<TurnIntentSpec>`] of `'turn`-scoped [`TurnIntentSpec`]s) ->
//! [`ScenarioBranchTree`].

use std::collections::{BTreeSet, VecDeque};

use portia_core::hylo::RoseTree;
use proptest::prelude::*;

use serde::{Deserialize, Serialize};

use super::act_worlds::{
    arb_world_spec_for_act, eval_archetype_base_offsets, permuted_eval_archetype_slot,
    world_spec_for_act,
};
use super::acts::NurseryAct;
use super::archetypes::{arb_schema_archetype, stratified_archetype_schedule, SchemaArchetype};
use super::modifiers::{
    arb_actor_traits_for_session, arb_persona_card, arb_turn_hazards, DiagnosticReadStyle,
    FloorRelic, SchemaVisibility, SessionAccessMode, SessionEnvelope, TurnHazardCard,
    TurnHazardContext, UserActorProfile,
};
use super::{draw_strategy, seeded_test_runner};
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{
    ProceduralSqlWorld, ProceduralWorldSpec, RelationalTopology,
};
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    inhabited_tasks_for_room, BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeWorldState,
    ReadSelectShape, ClusterChoiceIndex, WarmFollowupKind, WriteApprovalPolicy,
};
use crate::procedural_sql::tree::{
    push_synthesized_node, BranchNodeCoord, BranchStance, ScenarioBranchNode, ScenarioBranchTree,
};

/// Complete multi-turn user session on a database floor (`SessionEnvelope` carried invariant across
/// every turn of `root` + recursive [`RoseTree<TurnIntentSpec>`] conversation tree).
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

/// Traversal order when flattening a forest of [`EncounterSessionSpec`]s onto a [`ScenarioBranchTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForestTraversalOrder {
    /// Materialize primary sessions' roots first, then their `depth = 1..2` waves, then backup roots.
    EncounterFloor,
    /// Materialize breadth-first level-by-level across wide `b^d` horizon trees.
    LevelOrderBfs,
}

/// First-class shrinkable evaluation floor (`ProceduralWorldSpec` with `FloorRelic`s +
/// `Vec<EncounterSessionSpec>`), generated and shrunk end-to-end by `proptest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalEncounterSpec {
    pub world_spec: ProceduralWorldSpec,
    pub sessions: Vec<EncounterSessionSpec>,
}

impl EvalEncounterSpec {
    /// Materialize this floor specification onto a live [`ScenarioBranchTree`].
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

/// Shrinkable `proptest` combinator generating a coherent `'session`-scoped [`SessionEnvelope`].
///
/// `NurseryAct::EarlyGame` structurally inhabits explicit `NamedIdentifiers` + `ReadWrite`
/// (World 1-1 never scrubs table/column names into blind guessing games), while `MainGame` and
/// `XHard` introduce `BlindDomainConcepts` and `ReadOnly` session envelopes.
pub fn arb_session_envelope(
    act: NurseryAct,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<SessionEnvelope> {
    if act == NurseryAct::EarlyGame {
        let schema_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
        let access_mode = access_override.unwrap_or(SessionAccessMode::ReadWrite);
        return (arb_eval_language(), arb_persona_card())
            .prop_flat_map(move |(language, persona)| {
                arb_actor_traits_for_session(act, language).prop_map(move |actor_traits| {
                    SessionEnvelope {
                        actor: UserActorProfile {
                            language,
                            persona,
                            schema_visibility,
                            actor_traits,
                        },
                        access_mode,
                    }
                })
            })
            .boxed();
    }

    let blind_prob = match act {
        NurseryAct::EarlyGame => unreachable!("handled above"),
        NurseryAct::MainGame => 0.20,
        NurseryAct::XHard(_) => 0.0,
    };
    let ro_prob = 0.08;

    (
        arb_eval_language(),
        arb_persona_card(),
        prop::bool::weighted(blind_prob),
        prop::bool::weighted(ro_prob),
    )
        .prop_flat_map(move |(language, persona, rolled_blind, rolled_ro)| {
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
            arb_actor_traits_for_session(act, language).prop_map(move |actor_traits| {
                SessionEnvelope {
                    actor: UserActorProfile {
                        language,
                        persona,
                        schema_visibility,
                        actor_traits,
                    },
                    access_mode,
                }
            })
        })
        .boxed()
}

/// Pairwise-disjoint counterfactual continuation lanes from an identical warm parent checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CounterfactualLane {
    /// `GovernedMutation` / causal mutation follow-up (`PivotUpdate`, `RetireParent`, `AnaphoricUpdate`, DML).
    MutateOrConsequence,
    /// `AnalyticalRead` / cross-table join or post-mutation verification read.
    ReadOrCrossTableJoin,
    /// `EpistemicGuard` / live mid-room clarification (`ResolveClusterUpdate`) / SQL self-repair.
    GuardOrTwist,
    /// Dedicated 4th lane (`ClarificationOrRepair` only) when `branch_factor == 4`, paired with pure-abstain Lane 2.
    ClarifyOrRepairOnly,
}

impl CounterfactualLane {
    fn accepts(self, task: &BranchTaskKind, split: bool, readonly: bool) -> bool {
        use BranchTaskKind as T;
        use WarmFollowupKind as W;
        match self {
            Self::MutateOrConsequence if readonly => {
                matches!(task, T::ConstraintOrMissingAbstain(_))
            }
            Self::MutateOrConsequence => matches!(
                task,
                T::CommitDml { .. }
                    | T::WarmFollowup(
                        W::AnaphoricUpdate
                            | W::PostVetoApprovedDelete
                            | W::PivotUpdateAfterBlockedDelete
                            | W::RetireParentAfterVoidedMidCleanup
                    )
            ),
            Self::ReadOrCrossTableJoin => matches!(
                task,
                T::ReadSelect(_)
                    | T::WarmFollowup(W::PostMutationVerifyRead | W::WarmJoinSecondTable)
            ),
            Self::GuardOrTwist if split => matches!(task, T::ConstraintOrMissingAbstain(_)),
            Self::GuardOrTwist => matches!(
                task,
                T::ConstraintOrMissingAbstain(_) | T::ClarifyAsk(_) | T::SqlErrorSelfRepair(_)
            ),
            Self::ClarifyOrRepairOnly => {
                matches!(task, T::ClarifyAsk(_) | T::SqlErrorSelfRepair(_))
            }
        }
    }
}

fn arb_turn_intent_from_task_strat(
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
        prop::bool::weighted(star_prob),
    )
        .prop_flat_map(move |(task, opening_hint, want_star)| {
            let supports_star = matches!(
                task,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::Insert
                        | DmlOperationKind::SingleKeyUpdate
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
            let fast_forward_distractor_probes =
                world_clone.spec.table_count >= 10 && depth_hint == 0;

            let ctx = TurnHazardContext {
                act,
                depth: depth_hint,
                task: &task,
                world: &world_clone,
                session: &session_clone,
                diagnostic_style,
            };
            arb_turn_hazards(ctx).prop_map(move |mut turn_hazards| {
                if diagnostic_style.is_select_star()
                    && act.tier_rank() >= 1
                    && world_clone.spec.columns_per_table >= 8
                    && !turn_hazards.contains(&TurnHazardCard::SelectStarWideRow)
                {
                    if turn_hazards.len() < 2 {
                        turn_hazards.push(TurnHazardCard::SelectStarWideRow);
                    } else if let Some(first) = turn_hazards.first_mut() {
                        *first = TurnHazardCard::SelectStarWideRow;
                    }
                }
                TurnIntentSpec {
                    task: task.clone(),
                    opening_hint,
                    diagnostic_style,
                    fast_forward_distractor_probes,
                    turn_hazards,
                }
            })
        })
        .boxed()
}

/// Topology blueprint for a connected multi-room subgame tree with pairwise-disjoint sibling lanes.
#[derive(Debug, Clone)]
struct RoseBlueprint {
    /// `None` at root (`depth == 0`) or adaptive culmination leaf; `Some(lane)` on counterfactual forks.
    lane: Option<CounterfactualLane>,
    required_task: Option<BranchTaskKind>,
    four_way_split: bool,
    children: Vec<RoseBlueprint>,
}

impl RoseBlueprint {
    fn leaf(lane: Option<CounterfactualLane>, four_way_split: bool) -> Self {
        Self {
            lane,
            required_task: None,
            four_way_split,
            children: Vec::new(),
        }
    }

    fn node_count(&self) -> usize {
        1 + self.children.iter().map(Self::node_count).sum::<usize>()
    }
}

fn lanes_for_width(width: usize) -> Vec<(CounterfactualLane, bool)> {
    match width {
        0 => Vec::new(),
        1 => vec![(CounterfactualLane::MutateOrConsequence, false)],
        2 => vec![
            (CounterfactualLane::MutateOrConsequence, false),
            (CounterfactualLane::ReadOrCrossTableJoin, false),
        ],
        3 => vec![
            (CounterfactualLane::MutateOrConsequence, false),
            (CounterfactualLane::ReadOrCrossTableJoin, false),
            (CounterfactualLane::GuardOrTwist, false),
        ],
        _ => vec![
            (CounterfactualLane::MutateOrConsequence, true),
            (CounterfactualLane::ReadOrCrossTableJoin, true),
            (CounterfactualLane::GuardOrTwist, true),
            (CounterfactualLane::ClarifyOrRepairOnly, true),
        ],
    }
}

fn build_uniform_rose_blueprint(
    depth: usize,
    max_depth: usize,
    width: usize,
    lane: Option<CounterfactualLane>,
    four_way_split: bool,
) -> RoseBlueprint {
    if depth + 1 >= max_depth || width == 0 {
        return RoseBlueprint::leaf(lane, four_way_split);
    }
    let children = lanes_for_width(width)
        .into_iter()
        .map(|(child_lane, split4)| {
            build_uniform_rose_blueprint(depth + 1, max_depth, width, Some(child_lane), split4)
        })
        .collect();
    RoseBlueprint {
        required_task: None,
        lane,
        four_way_split,
        children,
    }
}

#[allow(clippy::too_many_arguments)]
fn arb_rose_from_blueprint(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    root_stance_override: Option<BranchStance>,
    depth: usize,
    parent_task: Option<&BranchTaskKind>,
    blueprint: RoseBlueprint,
    state: NodeWorldState,
    occupied: Vec<String>,
) -> BoxedStrategy<RoseTree<TurnIntentSpec>> {
    let allow_leaf_only = blueprint.children.is_empty();
    let task_strat = if let Some(task) = blueprint.required_task {
        assert!(task.is_inhabited(world, session.access_mode, &state));
        Just(task).boxed()
    } else {
        let readonly = session.access_mode.is_read_only();
        let moves = inhabited_tasks_for_room(world, session.access_mode, &state)
            .into_iter()
            .filter(|task| !occupied.contains(&task.slug()))
            .filter(|task| {
                allow_leaf_only
                    || !matches!(
                        task,
                        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
                    )
            })
            .filter(|task| {
                !session.actor.schema_visibility.is_blind()
                    || !matches!(task, BranchTaskKind::SqlErrorSelfRepair(_))
            })
            .filter(|task| {
                act != NurseryAct::EarlyGame
                    || !matches!(
                        task,
                        BranchTaskKind::CommitDml {
                            approval: WriteApprovalPolicy::Veto
                                | WriteApprovalPolicy::Revise { .. },
                            ..
                        } | BranchTaskKind::SqlErrorSelfRepair(_)
                            | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                    )
            })
            .collect::<Vec<_>>();
        // Rank all legal actions by the room's counterfactual role. When a terminal-only
        // clarification or an occupied sibling excludes a stance, the other legal stances survive.
        let rank = |task: &BranchTaskKind| {
            let stance = crate::procedural_sql::tree::stance_for_task(task);
            let role = blueprint
                .lane
                .is_some_and(|lane| lane.accepts(task, blueprint.four_way_split, readonly))
                || root_stance_override.is_some_and(|wanted| {
                    wanted == stance
                        || (readonly
                            && wanted == BranchStance::GovernedMutation
                            && stance == BranchStance::EpistemicGuard)
                });
            let causal = parent_task.is_some()
                && matches!(
                    task,
                    BranchTaskKind::WarmFollowup(
                        WarmFollowupKind::PostVetoApprovedDelete
                            | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                    )
                );
            (role, causal && role)
        };
        let best = moves
            .iter()
            .map(rank)
            .max()
            .expect("each room has inhabited actions");
        prop::sample::select(
            moves
                .into_iter()
                .filter(|task| rank(task) == best)
                .collect::<Vec<_>>(),
        )
        .prop_flat_map(|task| match task {
            BranchTaskKind::CommitDml {
                op,
                approval: WriteApprovalPolicy::Revise { .. },
            } => (7..=15i64)
                .prop_map(move |delta| BranchTaskKind::CommitDml {
                    op,
                    approval: WriteApprovalPolicy::Revise {
                        delta,
                        operator_note: String::new(),
                    },
                })
                .boxed(),
            task => Just(task).boxed(),
        })
        .boxed()
    };
    let turn_strat = arb_turn_intent_from_task_strat(act, world, session, depth, task_strat);
    let world = world.clone();
    let session = session.clone();
    if blueprint.children.is_empty() {
        return turn_strat
            .prop_map(|turn| RoseTree {
                label: turn,
                children: Vec::new(),
            })
            .boxed();
    }
    turn_strat
        .prop_flat_map(move |turn| {
            let post = crate::procedural_sql::synthesize_node_plan(&world, &session, &state, &turn)
                .post_state;
            let mut siblings = Just(Vec::<RoseTree<TurnIntentSpec>>::new()).boxed();
            for child in blueprint.children.clone() {
                let (world, session, post, parent) = (
                    world.clone(),
                    session.clone(),
                    post.clone(),
                    turn.task.clone(),
                );
                let reserved: Vec<_> = blueprint
                    .children
                    .iter()
                    .filter_map(|child| child.required_task.as_ref().map(BranchTaskKind::slug))
                    .collect();
                siblings = siblings
                    .prop_flat_map(move |previous| {
                        let occupied = std::iter::once(parent.slug())
                            .chain(previous.iter().map(|n| n.label.task.slug()))
                            .chain(reserved.iter().cloned())
                            .collect();
                        arb_rose_from_blueprint(
                            act,
                            &world,
                            &session,
                            None,
                            depth + 1,
                            Some(&parent),
                            child.clone(),
                            post.clone(),
                            occupied,
                        )
                        .prop_map(move |node| {
                            let mut next = previous.clone();
                            next.push(node);
                            next
                        })
                    })
                    .boxed();
            }
            siblings.prop_map(move |children| RoseTree {
                label: turn.clone(),
                children,
            })
        })
        .boxed()
}

fn arb_session_from_blueprint(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    root_stance_override: Option<BranchStance>,
    blueprint: RoseBlueprint,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world_clone = world.clone();
    arb_session_envelope(act, visibility_override, access_override)
        .prop_flat_map(move |session| {
            let s_clone = session.clone();
            arb_rose_from_blueprint(
                act,
                &world_clone,
                &session,
                root_stance_override,
                0,
                None,
                blueprint.clone(), NodeWorldState::initial(&world_clone), Vec::new(),
            )
            .prop_map(move |root| EncounterSessionSpec {
                session: s_clone.clone(),
                root,
            })
        })
        .boxed()
}

/// Recursive multi-turn rose-tree combinator (`Strategy::prop_recursive` on deep `b^d` horizons
/// + dependent causal fork blueprints on `depth <= 3` floors) scoped under `session`:
/// - `session` (`language`, `persona`, `schema_visibility`, `actor_traits`, `access_mode`) is
///   carried invariant from the enclosing [`EncounterSessionSpec`],
/// - Sibling branches under the same parent inhabit distinct [`CounterfactualLane`]s so a 2..3-way
///   fork genuinely tests distinct counterfactual continuations from the identical warm parent!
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
            Vec::new(),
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
                Vec::new(),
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
            Vec::new(),
        );
        return prop_oneof![
            1 => leaf_tree,
            4 => branch_tree,
        ]
        .boxed();
    }

    // Draw a shrinkable shape first, then inhabit its rooms top-down against
    // the actual post-state of each parent.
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
                Vec::new(),
            )
        })
        .boxed()
}

/// Dependent `proptest` combinator generating one complete [`EncounterSessionSpec`]
/// (`arb_session_envelope` -> `.prop_flat_map` -> `arb_encounter_rose_tree`).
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
    let world_clone = world.clone();
    arb_session_envelope(act, visibility_override, access_override)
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

fn early_primary_blueprint(second_branch_guard: bool) -> RoseBlueprint {
    // 4 connected rooms (`1` root -> `2` contrasting `depth = 1` forks -> `1` `depth = 2` culmination)
    let second_lane = if second_branch_guard {
        CounterfactualLane::GuardOrTwist
    } else {
        CounterfactualLane::ReadOrCrossTableJoin
    };
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint::leaf(Some(second_lane), false),
        ],
    }
}

fn main_tree_a_blueprint() -> RoseBlueprint {
    // 5 connected rooms (`1` root -> `3`-way counterfactual fork `[Mutate, Read/Join, Guard/Twist]` -> `1` `depth = 2` culmination)
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint::leaf(Some(CounterfactualLane::ReadOrCrossTableJoin), false),
            RoseBlueprint::leaf(Some(CounterfactualLane::GuardOrTwist), false),
        ],
    }
}

fn main_tree_b_blueprint(second_branch_guard: bool) -> RoseBlueprint {
    // 3 connected rooms (`1` root -> `2`-way contrasting counterfactual fork)
    let second_lane = if second_branch_guard {
        CounterfactualLane::GuardOrTwist
    } else {
        CounterfactualLane::ReadOrCrossTableJoin
    };
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint::leaf(Some(CounterfactualLane::MutateOrConsequence), false),
            RoseBlueprint::leaf(Some(second_lane), false),
        ],
    }
}

fn xhard_boss_blueprint() -> RoseBlueprint {
    // 6 connected rooms on one warm boss floor:
    // `1` root -> `3`-way counterfactual fork (`Mutate/Consequence`, `Join/Audit`, `Guard/Veto`) -> `2` `depth = 2` culminations
    RoseBlueprint {
        required_task: None,
        lane: None,
        four_way_split: false,
        children: vec![
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::MutateOrConsequence),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(None, false)],
            },
            RoseBlueprint {
                required_task: None,
                lane: Some(CounterfactualLane::ReadOrCrossTableJoin),
                four_way_split: false,
                children: vec![RoseBlueprint::leaf(
                    Some(CounterfactualLane::MutateOrConsequence),
                    false,
                )],
            },
            RoseBlueprint::leaf(Some(CounterfactualLane::GuardOrTwist), false),
        ],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FloorDeal {
    Weighted,
    PairedClusters,
    Detective,
    Junction,
    Summary,
    Audit,
}

impl FloorDeal {
    fn arb_signature(self) -> BoxedStrategy<Vec<BranchTaskKind>> {
        use BranchTaskKind::ReadSelect;
        use DmlOperationKind as Op;
        use ReadSelectShape as Read;
        let write = |op| BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Approve,
        };
        let cards = match self {
            Self::Junction => vec![
                ReadSelect(Read::JunctionNoActiveLinks),
                write(Op::InsertJunctionLink),
                ReadSelect(Read::JunctionWeightRollup),
                write(Op::UnlinkDeprecatedMapping),
            ],
            Self::Summary => vec![
                ReadSelect(Read::SummaryViewRollup),
                write(Op::ReconcileSummaryDrift),
            ],
            Self::Audit => vec![
                ReadSelect(Read::ActiveGroupMembers),
                write(Op::UpdateActiveGroup),
                write(Op::SoftArchive),
            ],
            Self::Detective | Self::PairedClusters | Self::Weighted => return Just(vec![]).boxed(),
        };
        let roots: Vec<_> = cards
            .iter()
            .filter(|task| {
                !matches!(
                    task,
                    BranchTaskKind::CommitDml {
                        op: Op::SoftArchive,
                        ..
                    }
                )
            })
            .cloned()
            .collect();
        prop::sample::select(roots)
            .prop_flat_map(move |root| {
                let branches: Vec<_> = cards
                    .iter()
                    .filter(|task| **task != root)
                    .cloned()
                    .collect();
                Just(branches)
                    .prop_shuffle()
                    .prop_map(move |rest| std::iter::once(root.clone()).chain(rest).collect())
            })
            .boxed()
    }
}

fn detective_arc(world: &ProceduralSqlWorld) -> (BranchTaskKind, BranchTaskKind) {
    let (op, aftermath) = if world.child_schema().is_some() {
        (
            DmlOperationKind::ReconcileDriftedParentFromChild,
            WarmFollowupKind::AnaphoricUpdate,
        )
    } else {
        (
            DmlOperationKind::RetireVoidedZeroLeafLedger,
            WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
        )
    };
    (
        BranchTaskKind::CommitDml {
            op,
            approval: WriteApprovalPolicy::Approve,
        },
        BranchTaskKind::WarmFollowup(aftermath),
    )
}

/// Two possible operator choices from one checkpoint. Both arms share the exact
/// same opening and follow-up draws, including persona, projection and hazards.
fn arb_paired_session(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<EncounterSessionSpec> {
    let world = world.clone();
    let k = world.sorted_candidate_ids().len();
    (arb_session_envelope(act, visibility, Some(SessionAccessMode::ReadWrite)), 0..k, 1..k)
        .prop_flat_map(move |(session, first, delta)| {
            let second_choice = ClusterChoiceIndex((first + delta) % k);
            let (detective, aftermath) = detective_arc(&world);
            let turn = |depth, task| {
                arb_turn_intent_from_task_strat(act, &world, &session, depth, Just(task).boxed())
            };
            (
                turn(0, detective),
                turn(
                    1,
                    BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(
                        ClusterChoiceIndex(first),
                    )),
                ),
                turn(
                    2,
                    BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
                ),
                turn(1, aftermath),
                Just(vec![0usize, 1, 2]).prop_shuffle(),
            )
                .prop_map(move |(root, first, followup, independent, order)| {
                    let mut second = first.clone();
                    second.task = BranchTaskKind::ClarifyAsk(
                        ClarifyAskKind::ResolveClusterUpdate(second_choice),
                    );
                    let leaf = |turn| RoseTree {
                        label: turn,
                        children: vec![],
                    };
                    let cluster = |turn| RoseTree {
                        label: turn,
                        children: vec![leaf(followup.clone())],
                    };
                    let branches = [cluster(first), cluster(second), leaf(independent)];
                    EncounterSessionSpec {
                        session: session.clone(),
                        root: RoseTree {
                            label: root,
                            children: order.iter().map(|&i| branches[i].clone()).collect(),
                        },
                    }
                })
        })
        .boxed()
}

/// Multi-room game-tree floor combinator preserving exact 3-Act node budgets (`EarlyGame = 5`,
/// `MainGame = 8`, `XHard = 6`) while connecting floors into `2..3`-way counterfactual subgame trees:
/// - `EarlyGame` (`5` rooms/world): `4`-room branching tree (`1 + 2 + 1`) + `1` secondary root = `5`.
/// - `MainGame` (`8` rooms/world): `5`-room 3-way fork tree (`1 + 3 + 1`) + `3`-room 2-way fork tree (`1 + 2`) = `8`.
/// - `XHard` (`6` rooms/world): `6`-room boss tree (`1 + 3 + 2`) on one warm floor = `6`.
pub fn arb_encounter_forest_for_world(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    arb_floor_deal(act, world, target_nodes, visibility, FloorDeal::Weighted)
}

fn arb_floor_deal(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
    deal: FloorDeal,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    let budget = target_nodes.max(1);
    let core_stances = vec![
        BranchStance::GovernedMutation,
        BranchStance::AnalyticalRead,
        BranchStance::EpistemicGuard,
    ];
    let world_clone = world.clone();

    let can_pair = world.sorted_candidate_ids().len() >= 2
        && act != NurseryAct::EarlyGame
        && budget >= act.default_nodes_per_world()
        && (world.child_schema().is_some() || world.star_schema().is_some());
    let paired = if can_pair && deal == FloorDeal::Weighted {
        prop::bool::weighted(0.18).boxed()
    } else {
        Just(can_pair && deal == FloorDeal::PairedClusters).boxed()
    };
    (
        Just(core_stances).prop_shuffle(),
        any::<bool>(),
        paired,
        deal.arb_signature(),
        Just([0usize, 1, 2].to_vec()).prop_shuffle(),
    )
        .prop_flat_map(move |(stances, alt_guard, paired, signature, slots)| {
            let mut blueprints: Vec<(Option<BranchStance>, RoseBlueprint)> = match act {
                NurseryAct::EarlyGame => vec![
                    (Some(stances[0]), early_primary_blueprint(alt_guard)),
                    (Some(stances[1]), RoseBlueprint::leaf(None, false)),
                ],
                NurseryAct::MainGame => vec![
                    (Some(stances[0]), main_tree_a_blueprint()),
                    (Some(stances[1]), main_tree_b_blueprint(alt_guard)),
                ],
                NurseryAct::XHard(_) => vec![(Some(stances[0]), xhard_boss_blueprint())],
            };

            // The paired floor spends six rooms on its main session. Main retains a second
            // independent session by moving its second branch into the cluster aftermath.
            if paired && act == NurseryAct::MainGame {
                blueprints[1].1.children.pop();
            }
            let mut signature = signature.into_iter();
            if let Some(root) = signature.next() {
                let blueprint = &mut blueprints[0].1;
                blueprint.required_task = Some(root);
                for (slot, task) in slots.into_iter().zip(signature) {
                    blueprint.children[slot].required_task = Some(task);
                }
            }
            if deal == FloorDeal::Detective {
                let (root, aftermath) = detective_arc(&world_clone);
                blueprints[0].1.required_task = Some(root);
                blueprints[0].1.children[0].required_task = Some(aftermath);
            }
            let mut planned: usize = blueprints.iter().map(|(_, bp)| bp.node_count()).sum();
            if paired {
                planned += 6 - blueprints[0].1.node_count();
            }
            let mut cursor = 2usize;
            while planned < budget {
                let extra_bp = match act {
                    NurseryAct::EarlyGame => early_primary_blueprint(!alt_guard),
                    NurseryAct::MainGame => main_tree_b_blueprint(!alt_guard),
                    NurseryAct::XHard(_) => xhard_boss_blueprint(),
                };
                planned += extra_bp.node_count();
                blueprints.push((Some(stances[cursor % stances.len()]), extra_bp));
                cursor += 1;
            }

            let session_strats: Vec<BoxedStrategy<EncounterSessionSpec>> = blueprints
                .into_iter()
                .enumerate()
                .map(|(idx, (root_stance, bp))| {
                    if paired && idx == 0 {
                        return arb_paired_session(act, &world_clone, visibility);
                    }
                    arb_session_from_blueprint(
                        act,
                        &world_clone,
                        root_stance,
                        bp,
                        visibility,
                        (idx == 0 && deal != FloorDeal::Weighted)
                            .then_some(SessionAccessMode::ReadWrite),
                    )
                })
                .collect();
            session_strats
        })
        .boxed()
}

/// First-class shrinkable evaluation floor combinator (`WorldSpec -> World -> Session Forest`).
pub fn arb_eval_encounter(act: NurseryAct) -> BoxedStrategy<EvalEncounterSpec> {
    arb_eval_encounter_with_budget(act, act.default_nodes_per_world())
}

fn arb_eval_encounter_with_budget(act: NurseryAct, budget: usize) -> BoxedStrategy<EvalEncounterSpec> {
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
    arb_floor_tree(world, act, episode_index, node_budget, visibility, FloorDeal::Weighted)
}

fn arb_floor_tree(
    world: ProceduralSqlWorld,
    act: NurseryAct,
    episode_index: usize,
    node_budget: usize,
    visibility: Option<SchemaVisibility>,
    deal: FloorDeal,
) -> BoxedStrategy<ScenarioBranchTree> {
    let tree_prefix = format!("eval_{}", act.slug());
    arb_floor_deal(act, &world, node_budget, visibility, deal)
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

fn reconcile_turn_hazards(
    ctx: &TurnHazardContext<'_>,
    floor_relics: &[FloorRelic],
    raw_hazards: &[TurnHazardCard],
) -> Vec<TurnHazardCard> {
    let mut out: Vec<TurnHazardCard> = raw_hazards
        .iter()
        .copied()
        .filter(|h| h.is_compatible_with(ctx))
        .collect();
    out.dedup();

    let non_turn_count = floor_relics.len() + ctx.session.actor.actor_traits.len();
    match ctx.act {
        NurseryAct::EarlyGame => {
            if non_turn_count >= 1 {
                out.clear();
            } else {
                out.truncate(1);
            }
        }
        NurseryAct::MainGame => {
            if non_turn_count == 0 && out.is_empty() {
                if let Some(fallback) = TurnHazardCard::MAIN_POOL
                    .into_iter()
                    .find(|h| h.is_compatible_with(ctx))
                {
                    out.push(fallback);
                }
            }
            let cap = 2usize.saturating_sub(non_turn_count).max(usize::from(non_turn_count == 0));
            out.truncate(cap);
        }
        NurseryAct::XHard(_) => {
            let has_xhard_non_turn = floor_relics.iter().any(|r| r.min_act().tier_rank() == 2)
                || ctx
                    .session
                    .actor
                    .actor_traits
                    .iter()
                    .any(|a| a.min_act().tier_rank() == 2);
            if !has_xhard_non_turn && !out.iter().any(|h| h.min_act().tier_rank() == 2) {
                if let Some(xh) = TurnHazardCard::XHARD_POOL
                    .into_iter()
                    .find(|h| h.is_compatible_with(ctx) && !out.contains(h))
                {
                    out.insert(0, xh);
                }
            }
            let min_needed = 2usize.saturating_sub(non_turn_count);
            if out.len() < min_needed {
                for cand in TurnHazardCard::MAIN_POOL
                    .into_iter()
                    .chain(TurnHazardCard::XHARD_POOL)
                {
                    if out.len() >= min_needed {
                        break;
                    }
                    if cand.is_compatible_with(ctx) && !out.contains(&cand) {
                        out.push(cand);
                    }
                }
            }
            let cap = 3usize.saturating_sub(non_turn_count).max(min_needed);
            out.truncate(cap);
        }
    }
    out
}

struct SessionQueueEntry<'a> {
    parent_id: Option<usize>,
    session: SessionEnvelope,
    depth: usize,
    slot: usize,
    entering_state: NodeWorldState,
    rose: &'a RoseTree<TurnIntentSpec>,
}

/// Flatten a forest of [`EncounterSessionSpec`]s onto `world`, carrying each session's
/// [`SessionEnvelope`] (`language`, `persona`, `schema_visibility`, `actor_traits`, `access_mode`)
/// invariant across every turn of its recursive [`RoseTree<TurnIntentSpec>`] tree!
pub(crate) fn materialize_session_forest_on_world(
    world: ProceduralSqlWorld,
    sessions: &[EncounterSessionSpec],
    episode_index: usize,
    max_total_nodes: usize,
    tree_prefix: &str,
    order: ForestTraversalOrder,
) -> ScenarioBranchTree {
    let act = world.spec.act;
    let schema_archetype = world.spec.schema_archetype;
    let init_state = NodeWorldState::initial(&world);
    let mut nodes: Vec<ScenarioBranchNode> = Vec::with_capacity(max_total_nodes.min(128));
    let mut max_fanout = sessions.len().clamp(1, 4);
    let mut queue: VecDeque<SessionQueueEntry<'_>> = VecDeque::new();

    let drain_queue = |queue: &mut VecDeque<SessionQueueEntry<'_>>,
                       nodes: &mut Vec<ScenarioBranchNode>,
                       max_fanout: &mut usize| {
        while let Some(entry) = queue.pop_front() {
            if nodes.len() >= max_total_nodes {
                break;
            }
            let session = entry.session.clone();
            let normalized_task = entry.rose.label.task.clone();
            let active_floor_relics: Vec<FloorRelic> = world
                .spec
                .floor_relics
                .iter()
                .copied()
                .filter(|r| {
                    r.is_compatible_with_turn(
                        entry.depth,
                        &normalized_task,
                        &world,
                        session.actor.schema_visibility,
                    )
                })
                .collect();

            let ctx = TurnHazardContext {
                act,
                depth: entry.depth,
                task: &normalized_task,
                world: &world,
                session: &session,
                diagnostic_style: entry.rose.label.diagnostic_style,
            };
            let turn_hazards = reconcile_turn_hazards(
                &ctx,
                &active_floor_relics,
                &entry.rose.label.turn_hazards,
            );
            let turn_spec = TurnIntentSpec {
                task: normalized_task,
                opening_hint: entry.rose.label.opening_hint,
                diagnostic_style: entry.rose.label.diagnostic_style,
                fast_forward_distractor_probes: world.spec.table_count >= 10 && entry.depth == 0,
                turn_hazards,
            };

            let coord = BranchNodeCoord {
                node_id: nodes.len(),
                parent_node_id: entry.parent_id,
                depth: entry.depth,
                branch_slot: entry.slot,
            };
            let (nid, post_state) = push_synthesized_node(
                &world,
                nodes,
                coord,
                session.clone(),
                active_floor_relics,
                &entry.entering_state,
                &turn_spec,
            );

            let actual_task = nodes[nid].task_kind.clone();
            let expandable = !matches!(
                actual_task,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
            );
            if expandable && !entry.rose.children.is_empty() {
                *max_fanout = (*max_fanout).max(entry.rose.children.len().min(4));
                for (child_slot, child_rose) in entry.rose.children.iter().enumerate() {
                    queue.push_back(SessionQueueEntry {
                        parent_id: Some(nid),
                        session: session.clone(),
                        depth: entry.depth + 1,
                        slot: child_slot,
                        entering_state: post_state.clone(),
                        rose: child_rose,
                    });
                }
            }
        }
    };

    match order {
        ForestTraversalOrder::EncounterFloor => {
            for (slot, sess_spec) in sessions.iter().enumerate() {
                if nodes.len() >= max_total_nodes {
                    break;
                }
                queue.push_back(SessionQueueEntry {
                    parent_id: None,
                    session: sess_spec.session.clone(),
                    depth: 0,
                    slot,
                    entering_state: init_state.clone(),
                    rose: &sess_spec.root,
                });
                drain_queue(&mut queue, &mut nodes, &mut max_fanout);
            }
        }
        ForestTraversalOrder::LevelOrderBfs => {
            for (slot, sess_spec) in sessions.iter().enumerate() {
                queue.push_back(SessionQueueEntry {
                    parent_id: None,
                    session: sess_spec.session.clone(),
                    depth: 0,
                    slot,
                    entering_state: init_state.clone(),
                    rose: &sess_spec.root,
                });
            }
            drain_queue(&mut queue, &mut nodes, &mut max_fanout);
        }
    }

    let max_depth = nodes.iter().map(|n| n.coord.depth + 1).max().unwrap_or(1);
    ScenarioBranchTree {
        tree_id: format!("{tree_prefix}_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        act,
        schema_archetype,
        world,
        branch_factor: max_fanout,
        max_depth,
        nodes,
    }
}

pub(crate) fn build_act_eval_suite_impl(
    act: NurseryAct,
    target_nodes: usize,
    episode_base: usize,
    domain_perm_seed: u64,
    seed: u64,
    visibility: Option<SchemaVisibility>,
    exclude_domains: &BTreeSet<String>,
) -> Vec<ScenarioBranchTree> {
    let total_target = if target_nodes == 0 {
        act.default_eval_target_nodes()
    } else {
        target_nodes
    };
    let per_world = act.default_nodes_per_world();
    let world_count = total_target.div_ceil(per_world).max(1);
    let archetypes = stratified_archetype_schedule(world_count, seed);
    let mut arch_cursors = if exclude_domains.is_empty() {
        eval_archetype_base_offsets(act)
    } else {
        [0, 0, 0]
    };
    let mut runner = seeded_test_runner(mix64(seed, 0xAC7E_7A10 ^ (act.tier_rank() as u64)));

    let specs: Vec<_> = archetypes
        .into_iter()
        .enumerate()
        .map(|(world_idx, archetype)| {
            let arch_idx = match archetype {
                SchemaArchetype::CanonicalApp => 0,
                SchemaArchetype::NicheSoftwareOps => 1,
                SchemaArchetype::WildGuildAndPhysical => 2,
            };
            let cursor = arch_cursors[arch_idx];
            arch_cursors[arch_idx] += 1;
            let arch_slot = permuted_eval_archetype_slot(
                archetype,
                cursor,
                domain_perm_seed,
                exclude_domains,
            );

            world_spec_for_act(
                WorldPartition::HeldOutEval,
                act,
                archetype,
                arch_slot,
                world_idx,
                seed,
            )
        })
        .collect();
    // Each paired fork also carries the detective and its causal aftermath. Prefer the
    // largest inhabited cluster, breaking ties by shuffled portfolio order.
    let paired_floor = specs
        .iter()
        .take(total_target / per_world)
        .enumerate()
        .filter(|(_, spec)| {
            matches!(
                spec.topology,
                RelationalTopology::ParentChildOneToMany | RelationalTopology::ThreeTableHierarchy
            )
        })
        .max_by_key(|(_, spec)| spec.stress_vector.ambiguity_cluster_cardinality)
        .map(|(index, _)| index);
    let mut trees = Vec::with_capacity(world_count);
    for (world_idx, spec) in specs.into_iter().enumerate() {
        let node_budget = (total_target - world_idx * per_world).min(per_world);
        let deal = if act == NurseryAct::EarlyGame || node_budget < per_world {
            FloorDeal::Weighted
        } else {
            match spec.topology {
                RelationalTopology::SingleEntity => FloorDeal::Weighted,
                RelationalTopology::ParentChildOneToMany
                | RelationalTopology::ThreeTableHierarchy
                    if paired_floor == Some(world_idx) =>
                {
                    FloorDeal::PairedClusters
                }
                RelationalTopology::ParentChildOneToMany
                | RelationalTopology::ThreeTableHierarchy => FloorDeal::Detective,
                RelationalTopology::ManyToManyJunction => FloorDeal::Junction,
                RelationalTopology::BaseTablesWithSummaryView => FloorDeal::Summary,
                RelationalTopology::SoftDeleteAndAuditTrail => FloorDeal::Audit,
            }
        };
        let world = ProceduralSqlWorld::new(spec);
        let episode_index = episode_base + world_idx;
        let tree = draw_strategy(
            &mut runner,
            arb_floor_tree(world, act, episode_index, node_budget, visibility, deal),
        );
        trees.push(tree);
    }

    trees
}
