//! Composable 4-scope game-world `proptest` combinators with shrink-monotone **IIA Weighted
//! Rendezvous** task selection, orthogonal post-task `WriteApprovalPolicy` / `ClusterChoiceIndex`
//! draws, non-zero `opening_hint` Rendezvous activation, and `25%` `CursedEnterprise` blind sessions.

use portia_core::hylo::RoseTree;
use proptest::prelude::*;
use serde::{Deserialize, Serialize};

use super::act_worlds::arb_world_spec_for_act;
use super::acts::{NurseryAct, XHardFlavor};
use super::archetypes::arb_schema_archetype;
use super::floor_forest::{
    arb_floor_forest_with_anchors, materialize_session_forest_on_world, FloorAnchorPlan,
    ForestTraversalOrder,
};
use super::modifiers::{
    arb_actor_traits_for_session, arb_persona_card_for_language, DiagnosticReadStyle,
    SchemaVisibility, SessionAccessMode, SessionEnvelope, UserActorProfile,
};
use super::turn_hazards::{arb_turn_hazards, TurnHazardCard, TurnHazardContext};
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{ProceduralSqlWorld, ProceduralWorldSpec, QuotingStyle};
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    inhabited_tasks_for_room, AbstainTrapKind, BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex,
    DmlOperationKind, NodeWorldState, ReadSelectShape, WarmFollowupKind, WriteApprovalPolicy,
};
use crate::procedural_sql::tree::{BranchStance, ScenarioBranchTree};

pub(crate) use super::floor_forest::{
    build_act_eval_suite_impl, materialize_session_forest_on_world as materialize_forest,
    ForestTraversalOrder as TraversalOrder,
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

pub(super) fn arb_session_envelope_with_blind_prob(
    act: NurseryAct,
    blind_prob: f64,
    visibility_override: Option<SchemaVisibility>,
    access_override: Option<SessionAccessMode>,
) -> BoxedStrategy<SessionEnvelope> {
    if act == NurseryAct::EarlyGame {
        let schema_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
        let access_mode = access_override.unwrap_or(SessionAccessMode::ReadWrite);
        return arb_eval_language()
            .prop_flat_map(move |language| {
                (
                    Just(language),
                    arb_persona_card_for_language(language),
                    arb_actor_traits_for_session(act, language),
                )
                    .prop_map(move |(language, persona, actor_traits)| SessionEnvelope {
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
        arb_eval_language(),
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
            (
                arb_persona_card_for_language(language),
                arb_actor_traits_for_session(act, language),
            )
                .prop_map(move |(persona, actor_traits)| SessionEnvelope {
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
        NurseryAct::EarlyGame => 0.0,
        NurseryAct::MainGame => 0.20,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0.25,
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0.0,
    };
    arb_session_envelope_with_blind_prob(act, blind_prob, visibility_override, access_override)
}

pub(super) fn blind_prob_for_world(act: NurseryAct, world: &ProceduralSqlWorld) -> f64 {
    if world.spec.quoting == QuotingStyle::OpaqueGibberish {
        return 0.0;
    }
    match act {
        NurseryAct::EarlyGame => 0.0,
        NurseryAct::MainGame => 0.20,
        NurseryAct::XHard(XHardFlavor::CursedEnterprise) => 0.25,
        NurseryAct::XHard(XHardFlavor::MechanicalDungeon) => 0.20,
    }
}

/// Pairwise-disjoint counterfactual continuation lanes from an identical warm parent checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CounterfactualLane {
    MutateOrConsequence,
    ReadOrCrossTableJoin,
    GuardOrTwist,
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
        any::<u32>(),
        prop::bool::weighted(star_prob),
    )
        .prop_flat_map(move |(task, opening_slot, turn_seed, want_star)| {
            let opening_hint = encode_nonzero_opening_hint(turn_seed, opening_slot);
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
                    fast_forward_distractor_probes: false,
                    turn_hazards,
                }
            })
        })
        .boxed()
}

/// Topology blueprint for a connected multi-room subgame tree with pairwise-disjoint sibling lanes.
#[derive(Debug, Clone)]
pub(super) struct RoseBlueprint {
    pub lane: Option<CounterfactualLane>,
    pub required_task: Option<BranchTaskKind>,
    pub four_way_split: bool,
    pub children: Vec<RoseBlueprint>,
}

impl RoseBlueprint {
    pub fn leaf(lane: Option<CounterfactualLane>, four_way_split: bool) -> Self {
        Self {
            lane,
            required_task: None,
            four_way_split,
            children: Vec::new(),
        }
    }

    pub fn node_count(&self) -> usize {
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

pub(super) fn base_operation_slug(task: &BranchTaskKind) -> String {
    match task {
        BranchTaskKind::CommitDml { op, .. } => format!("dml_{}", op.slug()),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
            "ask_resolve_cluster_update".to_string()
        }
        other => other.slug(),
    }
}

fn hash_str64(s: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

fn deduplicate_base_moves(raw_moves: Vec<BranchTaskKind>) -> Vec<BranchTaskKind> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::with_capacity(raw_moves.len());
    for task in raw_moves {
        // Fold standalone `AmbiguousClusterRows` out of active curriculum generation in favor of
        // `ResolveClusterUpdate`!
        if matches!(
            task,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows)
        ) {
            continue;
        }
        let canonical = match task {
            BranchTaskKind::CommitDml { op, .. } => BranchTaskKind::CommitDml {
                op,
                approval: WriteApprovalPolicy::Approve,
            },
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(
                    ClusterChoiceIndex(0),
                ))
            }
            other => other,
        };
        if seen.insert(base_operation_slug(&canonical)) {
            out.push(canonical);
        }
    }
    out
}

fn base_task_weight(act: NurseryAct, task: &BranchTaskKind) -> u32 {
    use BranchTaskKind as T;
    use DmlOperationKind as Op;
    use ReadSelectShape as R;
    match act {
        NurseryAct::EarlyGame => match task {
            T::ReadSelect(
                R::Point
                | R::OrderLimit
                | R::Distinct
                | R::GroupByHaving
                | R::LeftJoinZeroCount
                | R::TwoHopLookup,
            ) => 36,
            T::ReadSelect(_) => 22,
            T::CommitDml {
                op: Op::Insert | Op::SingleKeyUpdate | Op::ParentFkLookupThenChildInsert,
                ..
            } => 32,
            T::CommitDml { .. } => 18,
            T::ConstraintOrMissingAbstain(_) => 16,
            T::ClarifyAsk(ClarifyAskKind::Chitchat) => 12,
            T::ClarifyAsk(_) | T::SqlErrorSelfRepair(_) => 10,
            T::WarmFollowup(_) => 28,
        },
        NurseryAct::MainGame | NurseryAct::XHard(_) => match task {
            T::ReadSelect(R::ThreeTableJoin | R::LeftJoinEmptyChild) => 60,
            T::ReadSelect(
                R::LeftJoinZeroCount
                | R::TwoHopLookup
                | R::CompositeJoinMismatch
                | R::OrderLimit
                | R::IsNull
                | R::NullableCoalesce
                | R::EmptySubgroupCoalesce
                | R::QuotedSpacedExpr,
            ) => 32,
            T::ReadSelect(_) => 22,
            T::CommitDml {
                op:
                    Op::CompositeTwoKeyUpdate
                    | Op::UnreferencedDelete
                    | Op::ParentFkLookupThenChildInsert
                    | Op::NullOffsetBackfillUpdate
                    | Op::NullDriftDelete,
                ..
            } => 28,
            T::CommitDml { .. } => 24,
            T::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists) => 28,
            T::ConstraintOrMissingAbstain(_) => 18,
            T::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => 22,
            T::SqlErrorSelfRepair(_) => 20,
            T::ClarifyAsk(_) => 10,
            T::WarmFollowup(_) => 30,
        },
    }
}

fn refine_post_draw_task(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    allow_leaf_only: bool,
    base: BranchTaskKind,
    policy_seed: u64,
) -> BranchTaskKind {
    match base {
        BranchTaskKind::CommitDml { op, .. } if act != NurseryAct::EarlyGame => {
            let roll = mix64(policy_seed, 0xA992_07A1) % 100;
            let approval = match op {
                DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::RetireVoidedZeroLeafLedger
                    if !allow_leaf_only =>
                {
                    if roll < 50 {
                        WriteApprovalPolicy::Approve
                    } else {
                        WriteApprovalPolicy::Veto
                    }
                }
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::ParentFkLookupThenChildInsert
                | DmlOperationKind::ReconcileDriftedParentFromChild => {
                    if roll < 68 {
                        WriteApprovalPolicy::Approve
                    } else if roll < 84 {
                        WriteApprovalPolicy::Veto
                    } else {
                        let delta = 7 + ((mix64(policy_seed, 0xDE17_A001) % 9) as i64);
                        WriteApprovalPolicy::Revise {
                            delta,
                            operator_note: String::new(),
                        }
                    }
                }
                _ => {
                    if roll < 82 {
                        WriteApprovalPolicy::Approve
                    } else {
                        WriteApprovalPolicy::Veto
                    }
                }
            };
            BranchTaskKind::CommitDml { op, approval }
        }
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_)) => {
            let k = world.sorted_candidate_ids().len().max(1);
            let idx = (mix64(policy_seed, 0xC105_7E00) as usize) % k;
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(ClusterChoiceIndex(
                idx,
            )))
        }
        other => other,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn arb_rose_from_blueprint(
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
        let child_reserved: Vec<String> = blueprint
            .children
            .iter()
            .filter_map(|c| c.required_task.as_ref())
            .flat_map(|t| [t.slug(), base_operation_slug(t)])
            .collect();
        let moves = deduplicate_base_moves(inhabited_tasks_for_room(
            world,
            session.access_mode,
            &state,
        ))
        .into_iter()
        .filter(|task| {
            !occupied.contains(&task.slug())
                && !occupied.contains(&base_operation_slug(task))
                && !child_reserved.contains(&task.slug())
                && !child_reserved.contains(&base_operation_slug(task))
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
                        op: DmlOperationKind::ReconcileDriftedParentFromChild
                            | DmlOperationKind::RetireVoidedZeroLeafLedger,
                        ..
                    } | BranchTaskKind::ReadSelect(
                        ReadSelectShape::CompositeJoinMismatch
                            | ReadSelectShape::EmptySubgroupCoalesce
                    ) | BranchTaskKind::SqlErrorSelfRepair(_)
                        | BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                )
        })
        .collect::<Vec<_>>();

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
            (role, causal)
        };
        let best = moves
            .iter()
            .map(rank)
            .max()
            .expect("each room has inhabited actions");
        let pool: Vec<BranchTaskKind> = moves.into_iter().filter(|t| rank(t) == best).collect();
        let w_for_refine = world.clone();

        // Shrink-monotone IIA Weighted Rendezvous (`argmax_t w_t / -ln(u_t)`) followed by
        // orthogonal `WriteApprovalPolicy` / `ClusterChoiceIndex` draw!
        (any::<u64>(), any::<u64>())
            .prop_map(move |(rv_seed, policy_seed)| {
                let chosen = pool
                    .iter()
                    .max_by(|a, b| {
                        let score = |t: &BranchTaskKind| -> f64 {
                            let h = mix64(rv_seed, hash_str64(&base_operation_slug(t)));
                            let u = ((h >> 11) as f64 / ((1u64 << 53) as f64))
                                .clamp(1e-12, 1.0 - 1e-12);
                            f64::from(base_task_weight(act, t)) / (-u.ln())
                        };
                        score(a).total_cmp(&score(b))
                    })
                    .expect("non-empty candidate pool")
                    .clone();
                refine_post_draw_task(act, &w_for_refine, allow_leaf_only, chosen, policy_seed)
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
            let post =
                crate::procedural_sql::synthesize_node_plan(&world, &session, &state, &turn)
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
                    .filter_map(|c| c.required_task.as_ref().map(base_operation_slug))
                    .collect();
                siblings = siblings
                    .prop_flat_map(move |previous| {
                        let occupied =
                            std::iter::once(base_operation_slug(&parent))
                                .chain(std::iter::once(parent.slug()))
                                .chain(previous.iter().flat_map(|n| {
                                    [base_operation_slug(&n.label.task), n.label.task.slug()]
                                }))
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
                Vec::new(),
            )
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
    let world_clone = world.clone();
    let blind_p = blind_prob_for_world(act, world);
    arb_session_envelope_with_blind_prob(act, blind_p, visibility_override, access_override)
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

/// Multi-room game-tree floor combinator preserving exact 3-Act node budgets (`5 / 8 / 6`).
pub fn arb_encounter_forest_for_world(
    act: NurseryAct,
    world: &ProceduralSqlWorld,
    target_nodes: usize,
    visibility: Option<SchemaVisibility>,
) -> BoxedStrategy<Vec<EncounterSessionSpec>> {
    arb_floor_forest_with_anchors(act, world, target_nodes, visibility, FloorAnchorPlan::Weighted)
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
