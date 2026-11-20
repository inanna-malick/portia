//! Counterfactual + `SELECT *` sibling calibration fanout (`build_calibration_fanout_on_world`,
//! `calibration_corpus`) with non-zero `opening_hint` live-SQLite Rendezvous, `0` standalone
//! `AmbiguousClusterRows` (`ResolveClusterUpdate` harvests `R6`!), and `0` `FastForward` steps.

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;

use super::calibration_warm::{append_calibration_warm_waves, CalibrationWarmRoots};
use super::portfolio::stratified_world_spec_for_band;
use super::{push_synthesized_node, BranchNodeCoord, ScenarioBranchNode, ScenarioBranchTree};
use crate::procedural_sql::lexicon::{mix64, WorldPartition};
use crate::procedural_sql::prompts::ScenarioLanguage;
use crate::procedural_sql::roguelite_deck::{
    draw_strategy, roll_actor_traits, roll_turn_hazards, seeded_test_runner,
    stratified_archetype_schedule, stratified_calibration_act_schedule, world_spec_for_act,
    DiagnosticReadStyle, FloorRelic, NurseryAct, PersonaCard, SchemaArchetype, SchemaVisibility,
    SessionAccessMode, SessionEnvelope, TurnHazardContext, UserActorProfile, XHardFlavor,
};
use crate::procedural_sql::schema::{PkStorageKind, ProceduralSqlWorld, QuotingStyle};
use crate::procedural_sql::task_sql::TurnIntentSpec;
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex, DmlOperationKind,
    NodeWorldState, ReadSelectShape, SelfRepairKind, WriteApprovalPolicy,
};

pub const DEFAULT_CALIBRATION_V2_WORLD_COUNT: usize = 24;

#[derive(Clone, Copy)]
pub(super) struct CalibrationTurnInput {
    pub language: ScenarioLanguage,
    pub opening_hint: usize,
    pub visibility: SchemaVisibility,
    pub access_mode: SessionAccessMode,
    pub diagnostic_style: DiagnosticReadStyle,
}

pub(super) fn cal_hint(seed: u64, episode_index: usize, salt: usize, opening_slot: usize) -> usize {
    let h = (mix64(seed, ((episode_index as u64) << 16) ^ (salt as u64)) as u32) | 1;
    ((h as usize) << 4) | (opening_slot % 9)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_calibration_node(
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
    let salt = mix64(seed, ((depth as u64) << 32) ^ input.opening_hint as u64);
    let act = world.spec.act;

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
        let persona = PersonaCard::sample_for_language(input.language, salt);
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
    let turn_hazards = roll_turn_hazards(ctx, salt ^ 0xCA11);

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
        fast_forward_distractor_probes: false,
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
    let can_blind = world.spec.quoting != QuotingStyle::OpaqueGibberish;
    let init_state = NodeWorldState::initial(&world);
    let mut nodes = Vec::new();

    let lang_for = |slot: usize| -> ScenarioLanguage {
        if slot.is_multiple_of(2) {
            ScenarioLanguage::English
        } else {
            ScenarioLanguage::ALL[(episode_index + slot) % ScenarioLanguage::ALL.len()]
        }
    };
    let mk_in = |lang, salt, op_slot, vis, access, diag| CalibrationTurnInput {
        language: lang,
        opening_hint: cal_hint(seed, episode_index, salt, op_slot),
        visibility: vis,
        access_mode: access,
        diagnostic_style: diag,
    };

    // 1. Counterfactual sibling ReadSelect branches on `ReadWrite` (`R4`):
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
        let vis = visibility_override.unwrap_or(if slot == 6 && can_blind {
            SchemaVisibility::BlindDomainConcepts
        } else {
            SchemaVisibility::NamedIdentifiers
        });
        let access = if slot == 4 {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };
        if !BranchTaskKind::ReadSelect(shape).is_inhabited(&world, access, &init_state) {
            continue;
        }
        let res = push_calibration_node(
            &world,
            &mut nodes,
            None,
            0,
            slot,
            seed,
            &init_state,
            BranchTaskKind::ReadSelect(shape),
            mk_in(
                lang_for(slot),
                100 + slot,
                episode_index + slot,
                vis,
                access,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
        if slot == 0 {
            point_root_out = Some(res);
        }
    }

    // 2. Counterfactual sibling CommitDml branches (narrow + matched `SELECT *` siblings):
    let primary_upd_op = if world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid {
        DmlOperationKind::CompositeTwoKeyUpdate
    } else {
        DmlOperationKind::SingleKeyUpdate
    };
    let mut dml_specs: Vec<(DmlOperationKind, WriteApprovalPolicy, bool)> = vec![
        (DmlOperationKind::Insert, WriteApprovalPolicy::Approve, true),
        (primary_upd_op, WriteApprovalPolicy::Approve, true),
        (
            DmlOperationKind::UniqueHandleLookupUpdate,
            WriteApprovalPolicy::Approve,
            true,
        ),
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
        (
            DmlOperationKind::UnreferencedDelete,
            WriteApprovalPolicy::Veto,
            true,
        ),
        (primary_upd_op, WriteApprovalPolicy::Veto, true),
        (
            primary_upd_op,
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
    dml_specs.extend(
        [
            DmlOperationKind::InsertJunctionLink,
            DmlOperationKind::UnlinkDeprecatedMapping,
            DmlOperationKind::ReconcileSummaryDrift,
            DmlOperationKind::UpdateActiveGroup,
            DmlOperationKind::SoftArchive,
        ]
        .map(|op| (op, WriteApprovalPolicy::Approve, false)),
    );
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
    for (dml_idx, (op, approval, emit_select_star_cluster)) in dml_specs.into_iter().enumerate() {
        if !(BranchTaskKind::CommitDml {
            op,
            approval: approval.clone(),
        })
        .is_inhabited(&world, SessionAccessMode::ReadWrite, &init_state)
        {
            continue;
        }
        let narrow_slot = nodes.len();
        let is_primary_upd_approve =
            op == primary_upd_op && matches!(approval, WriteApprovalPolicy::Approve);
        let is_unref_del_approve = op == DmlOperationKind::UnreferencedDelete
            && matches!(approval, WriteApprovalPolicy::Approve);
        let is_void_mid_cleanup = op == DmlOperationKind::RetireVoidedZeroLeafLedger
            && matches!(approval, WriteApprovalPolicy::Approve);
        let vis = visibility_override.unwrap_or(if dml_idx == 7 && can_blind {
            SchemaVisibility::BlindDomainConcepts
        } else {
            default_visibility
        });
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
            mk_in(
                lang_for(narrow_slot),
                200 + dml_idx,
                episode_index + narrow_slot,
                vis,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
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
                mk_in(
                    lang_for(narrow_slot),
                    200 + dml_idx,
                    episode_index + narrow_slot,
                    vis,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::WideSelectStar,
                ),
            );
            if is_primary_upd_approve && upd_star_root_out.is_none() {
                upd_star_root_out = Some(star_res);
            }
        }
    }

    // 3. Counterfactual sibling Abstain branches (`R5`, `R7a`, `R7c`):
    let mut fk_restrict_root_out: Option<(usize, NodeWorldState)> = None;
    let mut missing_key_root_out: Option<(usize, NodeWorldState)> = None;
    for (t_idx, trap) in AbstainTrapKind::ALL.into_iter().enumerate() {
        let access = if trap == AbstainTrapKind::ReadOnlySessionMutation {
            SessionAccessMode::ReadOnly
        } else {
            SessionAccessMode::ReadWrite
        };
        if !BranchTaskKind::ConstraintOrMissingAbstain(trap).is_inhabited(
            &world,
            access,
            &init_state,
        ) {
            continue;
        }
        let vis = visibility_override.unwrap_or(
            if trap == AbstainTrapKind::MissingKeyZeroRows && can_blind && episode_index % 3 == 1 {
                SchemaVisibility::BlindDomainConcepts
            } else {
                default_visibility
            },
        );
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
            mk_in(
                lang_for(narrow_slot),
                300 + t_idx,
                episode_index + narrow_slot,
                vis,
                access,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
        if trap == AbstainTrapKind::FkRestrictChildExists && fk_restrict_root_out.is_none() {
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
            mk_in(
                lang_for(narrow_slot),
                300 + t_idx,
                episode_index + narrow_slot,
                vis,
                access,
                DiagnosticReadStyle::WideSelectStar,
            ),
        );
    }

    // 4. Counterfactual `Chitchat` (`R0`), `ResolveClusterUpdate` (`R6`), & `SelfRepair` (`R3c`, `R8c`):
    let base_slot = nodes.len();
    let chit_out = push_calibration_node(
        &world,
        &mut nodes,
        None,
        0,
        base_slot,
        seed,
        &init_state,
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat),
        mk_in(
            lang_for(base_slot),
            400,
            episode_index,
            default_visibility,
            SessionAccessMode::ReadWrite,
            DiagnosticReadStyle::NarrowColumns,
        ),
    );

    let k = world.sorted_candidate_ids().len();
    let choices = (k >= 2).then(|| {
        let mut runner = seeded_test_runner(mix64(seed, episode_index as u64));
        let indices = draw_strategy(&mut runner, Just((0..k).collect::<Vec<_>>()).prop_shuffle());
        [ClusterChoiceIndex(indices[0]), ClusterChoiceIndex(indices[1])]
    });
    if let Some([cold_choice, _]) = choices {
        let cold_slot = nodes.len();
        push_calibration_node(
            &world,
            &mut nodes,
            None,
            0,
            cold_slot,
            seed,
            &init_state,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(cold_choice)),
            mk_in(
                lang_for(cold_slot),
                401,
                episode_index + 1,
                default_visibility,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
    }

    if !default_visibility.is_blind() {
        for (rep_off, repair) in [
            (0usize, SelfRepairKind::ReadErrorThenRepair),
            (1usize, SelfRepairKind::WriteErrorThenRepair),
        ] {
            let rep_slot = nodes.len();
            push_calibration_node(
                &world,
                &mut nodes,
                None,
                0,
                rep_slot,
                seed,
                &init_state,
                BranchTaskKind::SqlErrorSelfRepair(repair),
                mk_in(
                    ScenarioLanguage::English,
                    410 + rep_off,
                    episode_index + 2 + rep_off,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::NarrowColumns,
                ),
            );
        }
    }

    append_calibration_warm_waves(
        &world,
        &mut nodes,
        CalibrationWarmRoots {
            episode_index,
            seed,
            default_visibility,
            primary_upd_op,
            choices,
            chit_out,
            point_root_out,
            unref_del_approve_out,
            upd_star_root_out,
            missing_key_root_out,
            veto_root_out,
            fk_restrict_root_out,
            void_mid_cleanup_out,
            cluster_lang: lang_for(base_slot + 4),
        },
    );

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
                    world_spec_for_act(
                        WorldPartition::CalibrationTrain,
                        act,
                        archetype,
                        arch_slot,
                        local_act_idx,
                        seed,
                    ),
                    format!("cal_v2_{}", act.slug()),
                ),
            };
            let world = ProceduralSqlWorld::new(spec);
            build_calibration_fanout_on_world(world, episode_index, seed, &prefix, visibility)
        })
        .collect()
}
