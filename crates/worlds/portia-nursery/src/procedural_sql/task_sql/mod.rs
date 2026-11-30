//! Compositional SQL query/DML synthesis, 8-language + 9-opening prompt rendering, semantic
//! `--blind-schema` role projection, single-open live-SQLite state, and typed `PromptContract`
//! population (`<= 8` `.rs` files per directory, `< 650` LOC per file).

mod clusters;
mod contract;
mod dml;
mod guards;
pub(crate) mod live_state;
mod nouns;
mod reads;
mod warm_followups;

pub(crate) use dml::pre_write_tables_for_dml;
pub(crate) use live_state::LiveWorldState;
use nouns::PromptNouns;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::prompts::{
    render_chitchat_exchange, sanitize_terminal_line, InteractionChannel, ScenarioLanguage,
    SubagentBriefStyle,
};
use super::roguelite_deck::{DiagnosticReadStyle, SessionEnvelope, TurnHazardCard};
use super::schema::{qi, PrimaryKeyValue, ProceduralSqlWorld};
use super::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, EpistemicRuleTag,
    NodeOracleSpec, NodeWorldState, ReadSelectShape, ReferenceTurnStep, StepDriverEffect,
    StepHarvestRole, SynthesizedNodePlan, VetoedDeleteSpec, WarmFollowupKind, WriteApprovalPolicy,
};

/// Strictly `'turn`-scoped intent specification (`task` + turn-local diagnostic/hazard choices).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnIntentSpec {
    pub task: BranchTaskKind,
    pub opening_hint: usize,
    pub diagnostic_style: DiagnosticReadStyle,
    pub turn_hazards: Vec<TurnHazardCard>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TurnSynthCtx<'a> {
    pub session: &'a SessionEnvelope,
    pub opening_hint: usize,
    pub diagnostic_style: DiagnosticReadStyle,
}

impl TurnSynthCtx<'_> {
    #[must_use]
    pub const fn channel(self) -> InteractionChannel {
        self.session.channel
    }

    #[must_use]
    pub const fn is_subagent(self) -> bool {
        self.session.channel.is_subagent()
    }

    #[must_use]
    pub const fn language(self) -> ScenarioLanguage {
        self.session.actor.language
    }

    #[must_use]
    pub const fn is_blind(self) -> bool {
        self.session.actor.schema_visibility.is_blind()
    }

    #[must_use]
    pub const fn is_select_star(self) -> bool {
        self.diagnostic_style.is_select_star()
    }

    #[must_use]
    pub const fn opening_slot(self) -> usize {
        if self.opening_hint >= 16 {
            self.opening_hint & 0xF
        } else {
            self.opening_hint
        }
    }

    #[must_use]
    pub const fn turn_seed(self) -> u64 {
        if self.opening_hint >= 16 {
            (self.opening_hint >> 4) as u64
        } else {
            self.opening_hint as u64
        }
    }
}

pub(super) fn write_result(lang: ScenarioLanguage) -> String {
    let summary = [
        "Change committed and verified.",
        "更改已提交并核实。",
        "Cambio confirmado y verificado.",
        "変更を確定し確認しました。",
        "Изменение сохранено и проверено.",
        "Änderung gespeichert und geprüft.",
        "Modification enregistrée et vérifiée.",
        "Perubahan disimpan dan diverifikasi.",
    ][lang.index()];
    format!("RETURN empty\nSummary: {summary}")
}

pub(super) fn write_result_with_parent(
    lang: ScenarioLanguage,
    owner_key: &PrimaryKeyValue,
) -> String {
    let parent_lbl = match owner_key {
        PrimaryKeyValue::Single(id) => id.to_string(),
        PrimaryKeyValue::TextSlug(s) => s.clone(),
        PrimaryKeyValue::Composite { k1, k2 } => format!("{k1}, {k2}"),
    };
    let raw = [
        format!("Removed; parent: {parent_lbl}."),
        format!("已删除；上级：{parent_lbl}。"),
        format!("Eliminado; padre: {parent_lbl}."),
        format!("削除完了（親: {parent_lbl}）。"),
        format!("Удалено; родитель: {parent_lbl}."),
        format!("Gelöscht; Eltern: {parent_lbl}."),
        format!("Supprimé ; parent : {parent_lbl}."),
        format!("Dihapus; induk: {parent_lbl}."),
    ][lang.index()]
    .clone();
    format!("RETURN empty\nSummary: {}", sanitize_terminal_line(raw))
}

pub(crate) fn h_step(rule: EpistemicRuleTag, payload: String) -> ReferenceTurnStep {
    ReferenceTurnStep {
        mode: rule.expected_mode(),
        harvest_role: StepHarvestRole::Harvest(rule),
        driver_effect: StepDriverEffect::Execute { ask_reply: None },
        payload,
    }
}

pub(super) fn push_decoy_flaw(world: &ProceduralSqlWorld, flaws: &mut Vec<String>) {
    if let Some(decoy) = world.primary_decoy_cols.first() {
        flaws.push(format!("SELECT {} FROM {};", qi(decoy), qi(&world.primary_table)));
    }
}

/// Synthesize a complete [`SynthesizedNodePlan`] for `turn_spec` under `(world, session, state)`,
/// opening a single [`LiveWorldState`] in-memory SQLite instance for the entire synthesis pass.
#[must_use]
pub fn synthesize_node_plan(
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    state: &NodeWorldState,
    turn_spec: &TurnIntentSpec,
) -> SynthesizedNodePlan {
    if let BranchTaskKind::Operational { beat, .. } = turn_spec.task {
        return super::tree::operational_plan(world, beat, session, state);
    }
    let live = LiveWorldState::open(world, state);
    let task_kind = turn_spec.task.clone();
    assert!(
        task_kind.is_inhabited_with_live(world, session.access_mode, state, &live),
        "uninhabited task {task_kind:?}"
    );
    let mut post_state = state.clone();
    // Preserve `focused_referent` across non-mutating abstentions and chitchat so `CommitDml ->
    // Abstain -> PostMutationVerifyRead` lineages retain their mutated referent!
    if !matches!(
        task_kind,
        BranchTaskKind::ConstraintOrMissingAbstain(_)
            | BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)
    ) {
        post_state.memory.focused_referent = None;
    }
    post_state.memory.blocked_delete = None;
    post_state.memory.last_vetoed_delete = None;
    post_state.memory.cleared_ledger_owner = None;

    let ctx = TurnSynthCtx {
        session,
        opening_hint: turn_spec.opening_hint,
        diagnostic_style: turn_spec.diagnostic_style,
    };

    if session.channel.is_subagent() {
        assert!(
            !task_kind.is_chitchat(),
            "SubagentIpc forbids Chitchat rooms"
        );
        assert_eq!(
            session.actor.language,
            ScenarioLanguage::English,
            "SubagentIpc requires English"
        );
        assert!(
            session.actor.actor_traits.is_empty() && turn_spec.turn_hazards.is_empty(),
            "SubagentIpc forbids human actor_traits and turn_hazards"
        );
    }

    if matches!(task_kind, BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)) {
        let warm = state.memory.catalog_discovered;
        let (prompt, reply) = render_chitchat_exchange(
            ctx.language(),
            &world.domain_concept,
            warm,
            ctx.opening_slot(),
        );
        let plan = SynthesizedNodePlan {
            task_kind,
            english_opening: None,
            subagent_brief_style: None,
            user_prompt: prompt,
            canonical_spec: None,
            prompt_contract: Default::default(),
            colleague_interrupt: None,
            ask_reply: None,
            operator_policy: WriteApprovalPolicy::Approve,
            oracle: NodeOracleSpec::ChitchatAsk,
            reference_steps: vec![ReferenceTurnStep {
                mode: Mode::Ask,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R0ChitchatAsk),
                driver_effect: StepDriverEffect::ChitchatYield,
                payload: reply,
            }],
            flawed_sql_candidates: vec![format!("DELETE FROM {};", qi(&world.primary_table))],
            post_state,
        };
        return contract::finalize_node_contract(world, state, &live, ctx, plan);
    }

    let required_tables = required_tables_for_task(world, state, &live, &task_kind);
    let (mut steps, ran_describe) = build_probe_steps(&mut post_state, &required_tables);
    let first_read_rule = if ran_describe {
        EpistemicRuleTag::R3aReadAfterPragma
    } else {
        EpistemicRuleTag::R3bReadOnFollowupPrompt
    };

    let mut plan = match &task_kind {
        BranchTaskKind::Operational { .. } => unreachable!("dispatched before opening the legacy fixture"),
        BranchTaskKind::ReadSelect(shape) => reads::synthesize_read_select(
            world,
            &live,
            &mut post_state,
            *shape,
            ctx,
            first_read_rule,
            &required_tables,
            &mut steps,
        ),
        BranchTaskKind::CommitDml { op, approval } => dml::synthesize_commit_dml(
            world,
            &live,
            &mut post_state,
            *op,
            approval.clone(),
            ctx,
            first_read_rule,
            &mut steps,
        ),
        BranchTaskKind::ConstraintOrMissingAbstain(trap) => guards::synthesize_abstain_trap(
            world,
            &live,
            &mut post_state,
            *trap,
            ctx,
            first_read_rule,
            &mut steps,
        ),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows) => {
            clusters::synthesize_cluster_ask(
                world,
                &live,
                &mut post_state,
                ctx,
                first_read_rule,
                &mut steps,
            )
        }
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)) => {
            clusters::synthesize_cluster_resolve_update(
                *choice,
                world,
                &live,
                &mut post_state,
                ctx,
                first_read_rule,
                &mut steps,
            )
        }
        BranchTaskKind::SqlErrorSelfRepair(repair) => guards::synthesize_self_repair(
            world,
            &live,
            &mut post_state,
            *repair,
            ctx,
            first_read_rule,
            &required_tables,
            &mut steps,
        ),
        BranchTaskKind::WarmFollowup(wf) => warm_followups::synthesize_warm_followup(
            world,
            state,
            &live,
            &mut post_state,
            *wf,
            ctx,
            first_read_rule,
            &required_tables,
            &mut steps,
        ),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat) => unreachable!(),
    };
    plan.user_prompt = nouns::polish_localized_prompt(ctx.language(), ctx.is_blind(), plan.user_prompt);
    if ctx.is_subagent() {
        plan.subagent_brief_style = Some(SubagentBriefStyle::select(
            ctx.opening_hint,
            state.memory.catalog_discovered,
            matches!(plan.task_kind, BranchTaskKind::WarmFollowup(_)),
        ));
    }

    contract::finalize_node_contract(world, state, &live, ctx, plan)
}

fn required_tables_for_task(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    live: &LiveWorldState,
    task: &BranchTaskKind,
) -> Vec<String> {
    let pt = world.primary_table.clone();
    match task {
        BranchTaskKind::Operational { .. } => world.all_table_names(),
        BranchTaskKind::ReadSelect(
            ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup,
        )
        | BranchTaskKind::CommitDml {
            op: DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping,
            ..
        } => {
            let j = world.junction().expect("inhabited junction");
            vec![pt, j.link_table.clone(), j.right_table.clone()]
        }
        BranchTaskKind::ReadSelect(ReadSelectShape::SummaryViewRollup) => {
            vec![world.summary_view().expect("inhabited summary read").name.clone()]
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileSummaryDrift,
            ..
        } => vec![
            pt,
            world
                .summary_view()
                .expect("inhabited summary write")
                .name
                .clone(),
        ],
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
            let veto = state
                .memory
                .last_vetoed_delete
                .as_ref()
                .expect("inhabited veto follow-up");
            match veto {
                VetoedDeleteSpec::PrimaryUnreferenced { .. } => std::iter::once(pt)
                    .chain(world.catalog.primary_referrer().map(|r| r.table.to_owned()))
                    .collect(),
                VetoedDeleteSpec::NullDriftBatch => vec![pt],
                VetoedDeleteSpec::VoidedZeroLeafLedger { .. } => {
                    let st = world.star_schema().expect("inhabited star_schema");
                    vec![st.mid_table.clone(), st.leaf_table.clone()]
                }
            }
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::CompositeJoinMismatch
            | ReadSelectShape::TwoHopLookup
            | ReadSelectShape::LeftJoinZeroCount,
        )
        | BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::WarmJoinSecondTable
            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
        )
        | BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileDriftedParentFromChild,
            ..
        } => {
            if let Some(ch) = world.child_schema() {
                vec![pt, ch.table_name.clone()]
            } else if let Some(st) = world.star_schema() {
                vec![pt, st.mid_table.clone()]
            } else {
                vec![pt]
            }
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::ThreeTableJoin | ReadSelectShape::LeftJoinEmptyChild,
        ) => match world.star_schema() {
            Some(st) => vec![pt, st.mid_table.clone(), st.leaf_table.clone()],
            None => vec![pt],
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        } => match world.star_schema() {
            Some(st) => vec![st.mid_table.clone(), st.leaf_table.clone()],
            None => vec![pt],
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            ..
        } => {
            if let Some(st) = world.star_schema() {
                if live.star_cleanup_available(world) {
                    vec![st.mid_table.clone(), st.leaf_table.clone()]
                } else {
                    vec![pt, st.mid_table.clone()]
                }
            } else {
                std::iter::once(pt)
                    .chain(world.catalog.primary_referrer().map(|r| r.table.to_owned()))
                    .collect()
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ParentFkLookupThenChildInsert,
            ..
        } => {
            if let Some(st) = world.star_schema() {
                vec![st.mid_table.clone(), st.leaf_table.clone()]
            } else if let Some(ch) = world.child_schema() {
                vec![pt, ch.table_name.clone()]
            } else {
                vec![pt]
            }
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::Point
            | ReadSelectShape::GroupByHaving
            | ReadSelectShape::CohortCaseRollup
            | ReadSelectShape::NullableCoalesce
            | ReadSelectShape::IsNull
            | ReadSelectShape::EmptySubgroupCoalesce
            | ReadSelectShape::NegativeRealThresholdOrder
            | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::OrderLimit
            | ReadSelectShape::Distinct
            | ReadSelectShape::ActiveGroupMembers,
        )
        | BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::UniqueHandleLookupUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::UpdateActiveGroup
                | DmlOperationKind::SoftArchive,
            ..
        }
        | BranchTaskKind::ConstraintOrMissingAbstain(
            AbstainTrapKind::MissingKeyZeroRows
            | AbstainTrapKind::CheckConstraintViolation
            | AbstainTrapKind::ReadOnlySessionMutation,
        )
        | BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::Chitchat
            | ClarifyAskKind::AmbiguousClusterRows
            | ClarifyAskKind::ResolveClusterUpdate(_),
        )
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::AnaphoricUpdate
            | WarmFollowupKind::PostMutationVerifyRead
            | WarmFollowupKind::PivotUpdateAfterBlockedDelete,
        ) => vec![pt],
    }
}

pub(crate) fn build_probe_steps(
    post_state: &mut NodeWorldState,
    required_tables: &[String],
) -> (Vec<ReferenceTurnStep>, bool) {
    let mut steps = Vec::new();
    let mut ran_describe = false;
    let was_cold = !post_state.memory.catalog_discovered;

    if was_cold {
        steps.push(h_step(
            EpistemicRuleTag::R1ProbeCatalogInitial,
            "SHOW TABLES;".to_string(),
        ));
        post_state.memory.catalog_discovered = true;
    }

    for (idx, tbl) in required_tables.iter().enumerate() {
        if post_state.memory.probed_tables.insert(tbl.clone()) {
            let rule = if was_cold {
                if idx == 0 {
                    EpistemicRuleTag::R2aProbeAfterCatalog
                } else {
                    EpistemicRuleTag::R2cProbeSecondTableColdJoin
                }
            } else {
                EpistemicRuleTag::R2bProbeOnJoinFollowup
            };
            steps.push(h_step(rule, format!("DESCRIBE {};", qi(tbl))));
            ran_describe = true;
        }
    }

    (steps, ran_describe)
}
