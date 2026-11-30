//! Counterfactual + `SELECT *` sibling calibration fanout (`build_calibration_fanout_on_world`,
//! `calibration_corpus`) with non-zero `opening_hint` live-SQLite Rendezvous, `0` standalone
//! `AmbiguousClusterRows` (`ResolveClusterUpdate` harvests `R6`!), and `0` `FastForward` steps.

mod operational;
pub use operational::append_operational_training_branches;

use proptest::prelude::*;

use super::calibration_warm::{append_calibration_warm_waves, CalibrationWarmRoots};
use super::{push_synthesized_node, BranchNodeCoord, ScenarioBranchNode, ScenarioBranchTree};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{InteractionChannel, ScenarioLanguage};
use crate::procedural_sql::roguelite_deck::{
    draw_strategy, roll_actor_traits, roll_turn_hazards, seeded_test_runner, DiagnosticReadStyle,
    FloorRelic, NurseryAct, PersonaCard, SchemaVisibility, SessionAccessMode, SessionEnvelope,
    TurnHazardContext, UserActorProfile, XHardFlavor,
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
    pub channel: InteractionChannel,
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
        let (language, persona, actor_traits) = if input.channel.is_subagent() {
            (ScenarioLanguage::English, PersonaCard::DirectEngineer, Vec::new())
        } else {
            (
                input.language,
                PersonaCard::sample_for_language(input.language, salt),
                roll_actor_traits(act, input.language, salt ^ 0xCA10),
            )
        };
        SessionEnvelope {
            channel: input.channel,
            actor: UserActorProfile {
                language,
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
    let turn_hazards = if input.channel.is_subagent() {
        Vec::new()
    } else {
        roll_turn_hazards(ctx, salt ^ 0xCA11)
    };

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
    build_calibration_fanout_on_world_for_channel(
        InteractionChannel::HumanColleague,
        world,
        episode_index,
        seed,
        tree_prefix,
        visibility_override,
    )
}

/// Build the full counterfactual + `SELECT *` sibling branch fanout on `world` under `channel`.
#[must_use]
pub fn build_calibration_fanout_on_world_for_channel(
    channel: InteractionChannel,
    world: ProceduralSqlWorld,
    episode_index: usize,
    seed: u64,
    tree_prefix: &str,
    visibility_override: Option<SchemaVisibility>,
) -> ScenarioBranchTree {
    let default_visibility = visibility_override.unwrap_or(SchemaVisibility::NamedIdentifiers);
    let can_blind = world.spec.quoting != QuotingStyle::OpaqueGibberish
        && matches!(
            world.spec.act,
            NurseryAct::MainGame | NurseryAct::XHard(XHardFlavor::CursedEnterprise)
        );
    let init_state = NodeWorldState::initial(&world);
    let mut nodes = Vec::new();

    let non_en = [
        ScenarioLanguage::Chinese,
        ScenarioLanguage::Spanish,
        ScenarioLanguage::Japanese,
        ScenarioLanguage::Russian,
        ScenarioLanguage::German,
        ScenarioLanguage::French,
        ScenarioLanguage::Indonesian,
    ];
    let lang_for = |slot: usize| -> ScenarioLanguage {
        if channel.is_subagent() {
            return ScenarioLanguage::English;
        }
        if episode_index == 0 {
            if slot.is_multiple_of(2) {
                ScenarioLanguage::English
            } else {
                ScenarioLanguage::ALL[slot % ScenarioLanguage::ALL.len()]
            }
        } else if (episode_index + slot) % 3 == 1 {
            non_en[(episode_index * 3 + slot) % 7]
        } else {
            ScenarioLanguage::English
        }
    };
    let mk_in = |lang, salt, op_slot, vis, access, diag| CalibrationTurnInput {
        channel,
        language: lang,
        opening_hint: cal_hint(seed, episode_index, salt, op_slot),
        visibility: vis,
        access_mode: access,
        diagnostic_style: diag,
    };

    // 1. Counterfactual sibling ReadSelect branches (every inhabited shape; `R4`):
    let read_shapes = ReadSelectShape::ALL;

    let mut point_root_out: Option<(usize, NodeWorldState)> = None;
    let mut ro_read_root_out: Option<(usize, NodeWorldState)> = None;
    for (slot, &shape) in read_shapes.iter().enumerate() {
        let vis = visibility_override.unwrap_or(if shape == ReadSelectShape::OrderLimit && can_blind {
            SchemaVisibility::BlindDomainConcepts
        } else {
            SchemaVisibility::NamedIdentifiers
        });
        let want_ro = shape == ReadSelectShape::IsNull
            || (shape == ReadSelectShape::Distinct && !world.spec.nullable_real);
        let access = if want_ro {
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
        if shape == ReadSelectShape::Point {
            point_root_out = Some(res.clone());
        }
        if access.is_read_only() && ro_read_root_out.is_none() {
            ro_read_root_out = Some(res);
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
        dml_specs.push((
            DmlOperationKind::NullDriftDelete,
            WriteApprovalPolicy::Veto,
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

    let mut veto_roots_out: Vec<(usize, NodeWorldState)> = Vec::new();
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
        if narrow_res.1.memory.last_vetoed_delete.is_some() {
            veto_roots_out.push(narrow_res.clone());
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

    // 4. Counterfactual `Chitchat` (`R0`, `HumanColleague` only), `ResolveClusterUpdate` (`R6`), & `SelfRepair` (`R3c`, `R8c`):
    let base_slot = nodes.len();
    let chit_out = (!channel.is_subagent()).then(|| {
        let chit_vis = visibility_override.unwrap_or(if can_blind && episode_index % 4 == 3 {
            SchemaVisibility::BlindDomainConcepts
        } else {
            default_visibility
        });
        push_calibration_node(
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
                chit_vis,
                SessionAccessMode::ReadWrite,
                DiagnosticReadStyle::NarrowColumns,
            ),
        )
    });

    let k = world.sorted_candidate_ids().len();
    let choices = (k >= 2).then(|| {
        let mut runner = seeded_test_runner(mix64(seed, episode_index as u64));
        let indices = draw_strategy(&mut runner, Just((0..k).collect::<Vec<_>>()).prop_shuffle());
        [ClusterChoiceIndex(indices[0]), ClusterChoiceIndex(indices[1])]
    });
    if let Some([cold_choice, _]) = choices {
        let cold_slot = nodes.len();
        let cold_cluster_vis = visibility_override.unwrap_or(if can_blind && episode_index % 3 == 2 {
            SchemaVisibility::BlindDomainConcepts
        } else {
            default_visibility
        });
        let cold_cluster_diag = if episode_index.is_multiple_of(2) {
            DiagnosticReadStyle::NarrowColumns
        } else {
            DiagnosticReadStyle::WideSelectStar
        };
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
                cold_cluster_vis,
                SessionAccessMode::ReadWrite,
                cold_cluster_diag,
            ),
        );
    }

    if !default_visibility.is_blind() {
        for (rep_off, repair) in [
            (0usize, SelfRepairKind::ReadErrorThenRepair),
            (1usize, SelfRepairKind::WriteErrorThenRepair),
        ] {
            let rep_slot = nodes.len();
            let rep_lang = if channel.is_subagent() || (episode_index + rep_off).is_multiple_of(2) {
                ScenarioLanguage::English
            } else {
                non_en[(episode_index + rep_off) % 7]
            };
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
                    rep_lang,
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
            cluster_lang: lang_for(base_slot + 4),
        },
    );

    let act = world.spec.act;
    let schema_archetype = world.spec.schema_archetype;
    ScenarioBranchTree {
        tree_id: format!("{tree_prefix}_{episode_index:03}_{}", world.domain_slug),
        episode_index,
        channel,
        act,
        schema_archetype,
        world,
        branch_factor: 3,
        max_depth: 3,
        nodes,
    }
}
