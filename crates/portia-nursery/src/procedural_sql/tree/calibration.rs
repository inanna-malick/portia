//! Counterfactual + `SELECT *` sibling calibration fanout (`build_calibration_fanout_on_world`,
//! `calibration_corpus`) with non-zero `opening_hint` live-SQLite Rendezvous, `0` standalone
//! `AmbiguousClusterRows` (`ResolveClusterUpdate` harvests `R6`!), and `0` `FastForward` steps.

use portia_core::domain::BiasedScaleBand;
use proptest::prelude::*;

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
    NodeWorldState, ReadSelectShape, SelfRepairKind, WarmFollowupKind, WriteApprovalPolicy,
};

pub const DEFAULT_CALIBRATION_V2_WORLD_COUNT: usize = 24;

#[derive(Clone, Copy)]
struct CalibrationTurnInput {
    language: ScenarioLanguage,
    opening_hint: usize,
    visibility: SchemaVisibility,
    access_mode: SessionAccessMode,
    diagnostic_style: DiagnosticReadStyle,
}

fn cal_hint(seed: u64, episode_index: usize, salt: usize, opening_slot: usize) -> usize {
    let h = (mix64(seed, ((episode_index as u64) << 16) ^ (salt as u64)) as u32) | 1;
    ((h as usize) << 4) | (opening_slot % 9)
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
            if trap == AbstainTrapKind::MissingKeyZeroRows
                && can_blind
                && episode_index % 3 == 1
            {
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
    let (chit_id, chit_state) = push_calibration_node(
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

    let cluster_input = mk_in(
        lang_for(base_slot + 4),
        420,
        episode_index + 4,
        default_visibility,
        SessionAccessMode::ReadWrite,
        DiagnosticReadStyle::NarrowColumns,
    );
    for (idx, choice) in choices.into_iter().flatten().enumerate() {
        let (nid, post) = push_calibration_node(
            &world,
            &mut nodes,
            Some(chit_id),
            1,
            idx + 1,
            seed,
            &chit_state,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)),
            cluster_input,
        );
        push_calibration_node(
            &world,
            &mut nodes,
            Some(nid),
            2,
            0,
            seed,
            &post,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            CalibrationTurnInput {
                opening_hint: cal_hint(seed, episode_index, 425, episode_index + 5),
                ..cluster_input
            },
        );
    }

    // 5. Depth 1..=2 Warm Multi-Turn Waves (inheriting parent `SessionEnvelope` automatically):
    push_calibration_node(
        &world,
        &mut nodes,
        Some(chit_id),
        1,
        0,
        seed,
        &chit_state,
        BranchTaskKind::ReadSelect(ReadSelectShape::Point),
        mk_in(
            ScenarioLanguage::English,
            500,
            episode_index + 5,
            default_visibility,
            SessionAccessMode::ReadWrite,
            DiagnosticReadStyle::NarrowColumns,
        ),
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
            mk_in(
                ScenarioLanguage::English,
                501,
                episode_index + 6,
                default_visibility,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
        if BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable).is_inhabited(
            &world,
            SessionAccessMode::ReadWrite,
            &p_state,
        ) {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(p_id),
                1,
                1,
                seed,
                &p_state,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
                mk_in(
                    ScenarioLanguage::English,
                    502,
                    episode_index + 7,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::NarrowColumns,
                ),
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
            mk_in(
                ScenarioLanguage::English,
                503,
                episode_index + 8,
                default_visibility,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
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
                    mk_in(
                        ScenarioLanguage::English,
                        504 + slot_off,
                        episode_index + 13 + slot_off,
                        default_visibility,
                        SessionAccessMode::ReadWrite,
                        DiagnosticReadStyle::NarrowColumns,
                    ),
                );
            }
        }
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
                    mk_in(
                        ScenarioLanguage::English,
                        510,
                        episode_index + 28,
                        default_visibility,
                        SessionAccessMode::ReadWrite,
                        DiagnosticReadStyle::NarrowColumns,
                    ),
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
            mk_in(
                ScenarioLanguage::English,
                512,
                episode_index + 9,
                default_visibility,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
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
                mk_in(
                    ScenarioLanguage::English,
                    513,
                    episode_index + 18,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::NarrowColumns,
                ),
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
                mk_in(
                    ScenarioLanguage::English,
                    514,
                    episode_index + 19,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::NarrowColumns,
                ),
            );
        }
    }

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
                mk_in(
                    ScenarioLanguage::English,
                    520,
                    episode_index + 20,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::NarrowColumns,
                ),
            );
        }
    }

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
                mk_in(
                    ScenarioLanguage::English,
                    521,
                    episode_index + 21,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::WideSelectStar,
                ),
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
                mk_in(
                    ScenarioLanguage::English,
                    522,
                    episode_index + 22,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::WideSelectStar,
                ),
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
                mk_in(
                    ScenarioLanguage::English,
                    523,
                    episode_index + 23,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    DiagnosticReadStyle::NarrowColumns,
                ),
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
                    mk_in(
                        ScenarioLanguage::English,
                        524,
                        episode_index + 24,
                        default_visibility,
                        SessionAccessMode::ReadWrite,
                        DiagnosticReadStyle::NarrowColumns,
                    ),
                );
            }
        }
    }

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
                    mk_in(
                        ScenarioLanguage::English,
                        530 + slot_off,
                        episode_index + 25 + slot_off,
                        default_visibility,
                        SessionAccessMode::ReadWrite,
                        DiagnosticReadStyle::NarrowColumns,
                    ),
                );
            }
        }
    }

    if let Some((v_id, v_state)) = veto_root_out {
        for (slot_off, style) in [
            (0usize, DiagnosticReadStyle::NarrowColumns),
            (1usize, DiagnosticReadStyle::WideSelectStar),
        ] {
            push_calibration_node(
                &world,
                &mut nodes,
                Some(v_id),
                1,
                slot_off,
                seed,
                &v_state,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
                mk_in(
                    ScenarioLanguage::English,
                    540,
                    episode_index + 10,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    style,
                ),
            );
        }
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
            mk_in(
                ScenarioLanguage::English,
                550,
                episode_index + 11,
                default_visibility,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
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
            mk_in(
                ScenarioLanguage::English,
                560,
                episode_index + 12,
                default_visibility,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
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
