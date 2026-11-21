//! Depth `1..=2` warm multi-turn calibration waves (`append_calibration_warm_waves`) inheriting
//! parent `SessionEnvelope`s across read, mutation, abstain, veto, and voided-ledger roots.

use super::calibration::{cal_hint, push_calibration_node, CalibrationTurnInput};
use super::ScenarioBranchNode;
use crate::procedural_sql::prompts::{InteractionChannel, ScenarioLanguage};
use crate::procedural_sql::roguelite_deck::{
    DiagnosticReadStyle, SchemaVisibility, SessionAccessMode,
};
use crate::procedural_sql::schema::ProceduralSqlWorld;
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex, DmlOperationKind,
    NodeWorldState, ReadSelectShape, WarmFollowupKind, WriteApprovalPolicy,
};

pub(super) struct CalibrationWarmRoots {
    pub channel: InteractionChannel,
    pub episode_index: usize,
    pub seed: u64,
    pub default_visibility: SchemaVisibility,
    pub primary_upd_op: DmlOperationKind,
    pub choices: Option<[ClusterChoiceIndex; 2]>,
    pub chit_out: Option<(usize, NodeWorldState)>,
    pub point_root_out: Option<(usize, NodeWorldState)>,
    pub ro_read_root_out: Option<(usize, NodeWorldState)>,
    pub unref_del_approve_out: Option<(usize, NodeWorldState)>,
    pub upd_star_root_out: Option<(usize, NodeWorldState)>,
    pub missing_key_root_out: Option<(usize, NodeWorldState)>,
    pub veto_roots_out: Vec<(usize, NodeWorldState)>,
    pub fk_restrict_root_out: Option<(usize, NodeWorldState)>,
    pub void_mid_cleanup_out: Option<(usize, NodeWorldState)>,
    pub cluster_lang: ScenarioLanguage,
}

pub(super) fn append_calibration_warm_waves(
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    roots: CalibrationWarmRoots,
) {
    let CalibrationWarmRoots {
        channel,
        episode_index,
        seed,
        default_visibility,
        primary_upd_op,
        choices,
        chit_out,
        point_root_out,
        ro_read_root_out,
        unref_del_approve_out,
        upd_star_root_out,
        missing_key_root_out,
        veto_roots_out,
        fk_restrict_root_out,
        void_mid_cleanup_out,
        cluster_lang,
    } = roots;

    let mk_in = |lang, salt, op_slot, vis, access, diag| CalibrationTurnInput {
        channel,
        language: lang,
        opening_hint: cal_hint(seed, episode_index, salt, op_slot),
        visibility: vis,
        access_mode: access,
        diagnostic_style: diag,
    };

    if let Some((chit_id, chit_state)) = chit_out {
        let cluster_input = mk_in(
            cluster_lang,
            420,
            episode_index + 4,
            default_visibility,
            SessionAccessMode::ReadWrite,
            DiagnosticReadStyle::NarrowColumns,
        );
        for (idx, choice) in choices.into_iter().flatten().enumerate() {
            let diag = if idx.is_multiple_of(2) {
                DiagnosticReadStyle::NarrowColumns
            } else {
                DiagnosticReadStyle::WideSelectStar
            };
            let arm_input = CalibrationTurnInput {
                diagnostic_style: diag,
                ..cluster_input
            };
            let (nid, post) = push_calibration_node(
                world,
                nodes,
                Some(chit_id),
                1,
                idx + 1,
                seed,
                &chit_state,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)),
                arm_input,
            );
            push_calibration_node(
                world,
                nodes,
                Some(nid),
                2,
                0,
                seed,
                &post,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
                CalibrationTurnInput {
                    opening_hint: cal_hint(seed, episode_index, 425, episode_index + 5),
                    ..arm_input
                },
            );
        }

        push_calibration_node(
            world,
            nodes,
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
    }

    if let Some((p_id, p_state)) = point_root_out {
        append_point_root_waves(
            channel,
            world,
            nodes,
            episode_index,
            seed,
            default_visibility,
            choices,
            p_id,
            &p_state,
        );
    }

    if let Some((ro_id, ro_state)) = ro_read_root_out {
        let ro_lang = nodes[ro_id].language();
        let ro_vis = nodes[ro_id].session.actor.schema_visibility;
        push_calibration_node(
            world,
            nodes,
            Some(ro_id),
            1,
            0,
            seed,
            &ro_state,
            BranchTaskKind::ReadSelect(ReadSelectShape::OrderLimit),
            mk_in(
                ro_lang,
                570,
                episode_index + 30,
                ro_vis,
                SessionAccessMode::ReadOnly,
                DiagnosticReadStyle::NarrowColumns,
            ),
        );
        for (slot_off, style) in [
            (1usize, DiagnosticReadStyle::NarrowColumns),
            (2usize, DiagnosticReadStyle::WideSelectStar),
        ] {
            if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::ReadOnlySessionMutation)
                .is_inhabited(world, SessionAccessMode::ReadOnly, &ro_state)
            {
                push_calibration_node(
                    world,
                    nodes,
                    Some(ro_id),
                    1,
                    slot_off,
                    seed,
                    &ro_state,
                    BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::ReadOnlySessionMutation,
                    ),
                    mk_in(
                        ro_lang,
                        570 + slot_off,
                        episode_index + 30 + slot_off,
                        ro_vis,
                        SessionAccessMode::ReadOnly,
                        style,
                    ),
                );
            }
        }
    }

    if let Some((ud_id, ud_state)) = unref_del_approve_out {
        if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows)
            .is_inhabited(world, SessionAccessMode::ReadWrite, &ud_state)
        {
            push_calibration_node(
                world,
                nodes,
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
        append_upd_star_waves(
            channel,
            world,
            nodes,
            episode_index,
            seed,
            default_visibility,
            us_id,
            &us_state,
        );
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
            if task.is_inhabited(world, SessionAccessMode::ReadWrite, &mk_state) {
                push_calibration_node(
                    world,
                    nodes,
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

    for (v_idx, (v_id, v_state)) in veto_roots_out.into_iter().enumerate() {
        for (slot_off, style) in [
            (0usize, DiagnosticReadStyle::NarrowColumns),
            (1usize, DiagnosticReadStyle::WideSelectStar),
        ] {
            push_calibration_node(
                world,
                nodes,
                Some(v_id),
                1,
                slot_off,
                seed,
                &v_state,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete),
                mk_in(
                    nodes[v_id].language(),
                    540 + v_idx * 4,
                    episode_index + 10 + v_idx,
                    default_visibility,
                    SessionAccessMode::ReadWrite,
                    style,
                ),
            );
        }
    }

    if let Some((fk_id, fk_state)) = fk_restrict_root_out {
        push_calibration_node(
            world,
            nodes,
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
            world,
            nodes,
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
}

#[allow(clippy::too_many_arguments)]
fn append_point_root_waves(
    channel: InteractionChannel,
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    episode_index: usize,
    seed: u64,
    default_visibility: SchemaVisibility,
    choices: Option<[ClusterChoiceIndex; 2]>,
    p_id: usize,
    p_state: &NodeWorldState,
) {
    let root_lang = nodes[p_id].language();
    let mk_in = |salt, op_slot| CalibrationTurnInput {
        channel,
        language: root_lang,
        opening_hint: cal_hint(seed, episode_index, salt, op_slot),
        visibility: default_visibility,
        access_mode: SessionAccessMode::ReadWrite,
        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
    };

    let (anaph_id, anaph_state) = push_calibration_node(
        world,
        nodes,
        Some(p_id),
        1,
        0,
        seed,
        p_state,
        BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
        mk_in(501, episode_index + 6),
    );
    if BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable).is_inhabited(
        world,
        SessionAccessMode::ReadWrite,
        p_state,
    ) {
        push_calibration_node(
            world,
            nodes,
            Some(p_id),
            1,
            1,
            seed,
            p_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::WarmJoinSecondTable),
            mk_in(502, episode_index + 7),
        );
    }
    if !channel.is_subagent() {
        push_calibration_node(
            world,
            nodes,
            Some(p_id),
            1,
            2,
            seed,
            p_state,
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat),
            mk_in(503, episode_index + 8),
        );
    }
    for (slot_off, trap) in [
        (3_usize, AbstainTrapKind::FkRestrictChildExists),
        (4_usize, AbstainTrapKind::CheckConstraintViolation),
    ] {
        if BranchTaskKind::ConstraintOrMissingAbstain(trap).is_inhabited(
            world,
            SessionAccessMode::ReadWrite,
            p_state,
        ) {
            push_calibration_node(
                world,
                nodes,
                Some(p_id),
                1,
                slot_off,
                seed,
                p_state,
                BranchTaskKind::ConstraintOrMissingAbstain(trap),
                mk_in(504 + slot_off, episode_index + 13 + slot_off),
            );
        }
    }
    if channel.is_subagent() {
        let cluster_base = mk_in(420, episode_index + 4);
        for (idx, choice) in choices.into_iter().flatten().enumerate() {
            let resolve_task =
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice));
            if resolve_task.is_inhabited(world, SessionAccessMode::ReadWrite, p_state) {
                let diag = if idx.is_multiple_of(2) {
                    DiagnosticReadStyle::NarrowColumns
                } else {
                    DiagnosticReadStyle::WideSelectStar
                };
                let arm_input = CalibrationTurnInput {
                    diagnostic_style: diag,
                    ..cluster_base
                };
                let (nid, post) = push_calibration_node(
                    world,
                    nodes,
                    Some(p_id),
                    1,
                    5 + idx,
                    seed,
                    p_state,
                    resolve_task,
                    arm_input,
                );
                push_calibration_node(
                    world,
                    nodes,
                    Some(nid),
                    2,
                    0,
                    seed,
                    &post,
                    BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
                    CalibrationTurnInput {
                        opening_hint: cal_hint(seed, episode_index, 425, episode_index + 5),
                        ..arm_input
                    },
                );
            }
        }
    } else if let Some([first_choice, _]) = choices {
        let resolve_task =
            BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(first_choice));
        if resolve_task.is_inhabited(world, SessionAccessMode::ReadWrite, p_state) {
            let p_cluster_diag = if episode_index.is_multiple_of(2) {
                DiagnosticReadStyle::WideSelectStar
            } else {
                DiagnosticReadStyle::NarrowColumns
            };
            push_calibration_node(
                world,
                nodes,
                Some(p_id),
                1,
                5,
                seed,
                p_state,
                resolve_task,
                CalibrationTurnInput {
                    diagnostic_style: p_cluster_diag,
                    ..mk_in(510, episode_index + 28)
                },
            );
        }
    }
    push_calibration_node(
        world,
        nodes,
        Some(anaph_id),
        2,
        0,
        seed,
        &anaph_state,
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
        mk_in(512, episode_index + 9),
    );
    if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows).is_inhabited(
        world,
        SessionAccessMode::ReadWrite,
        &anaph_state,
    ) {
        push_calibration_node(
            world,
            nodes,
            Some(anaph_id),
            2,
            1,
            seed,
            &anaph_state,
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
            mk_in(513, episode_index + 18),
        );
    }
    let child_ins_task = BranchTaskKind::CommitDml {
        op: DmlOperationKind::ParentFkLookupThenChildInsert,
        approval: WriteApprovalPolicy::Approve,
    };
    if child_ins_task.is_inhabited(world, SessionAccessMode::ReadWrite, &anaph_state) {
        push_calibration_node(
            world,
            nodes,
            Some(anaph_id),
            2,
            2,
            seed,
            &anaph_state,
            child_ins_task,
            mk_in(514, episode_index + 19),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn append_upd_star_waves(
    channel: InteractionChannel,
    world: &ProceduralSqlWorld,
    nodes: &mut Vec<ScenarioBranchNode>,
    episode_index: usize,
    seed: u64,
    default_visibility: SchemaVisibility,
    us_id: usize,
    us_state: &NodeWorldState,
) {
    let mk_in = |salt, op_slot, diag| CalibrationTurnInput {
        channel,
        language: ScenarioLanguage::English,
        opening_hint: cal_hint(seed, episode_index, salt, op_slot),
        visibility: default_visibility,
        access_mode: SessionAccessMode::ReadWrite,
        diagnostic_style: diag,
    };

    if BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate).is_inhabited(
        world,
        SessionAccessMode::ReadWrite,
        us_state,
    ) {
        push_calibration_node(
            world,
            nodes,
            Some(us_id),
            1,
            0,
            seed,
            us_state,
            BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate),
            mk_in(521, episode_index + 21, DiagnosticReadStyle::WideSelectStar),
        );
    }
    let del_star_task = BranchTaskKind::CommitDml {
        op: DmlOperationKind::UnreferencedDelete,
        approval: WriteApprovalPolicy::Approve,
    };
    if del_star_task.is_inhabited(world, SessionAccessMode::ReadWrite, us_state) {
        push_calibration_node(
            world,
            nodes,
            Some(us_id),
            1,
            1,
            seed,
            us_state,
            del_star_task,
            mk_in(522, episode_index + 22, DiagnosticReadStyle::WideSelectStar),
        );
    }
    if BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows).is_inhabited(
        world,
        SessionAccessMode::ReadWrite,
        us_state,
    ) {
        let (ab_id, ab_state) = push_calibration_node(
            world,
            nodes,
            Some(us_id),
            1,
            2,
            seed,
            us_state,
            BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows),
            mk_in(523, episode_index + 23, DiagnosticReadStyle::NarrowColumns),
        );
        if BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead).is_inhabited(
            world,
            SessionAccessMode::ReadWrite,
            &ab_state,
        ) {
            push_calibration_node(
                world,
                nodes,
                Some(ab_id),
                2,
                0,
                seed,
                &ab_state,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead),
                mk_in(524, episode_index + 24, DiagnosticReadStyle::NarrowColumns),
            );
        }
    }
}
