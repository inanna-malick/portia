//! Deterministic `PromptContract`, `ColleagueInterruptSpec`, and `canonical_spec` population
//! with 100% exhaustive `BranchTaskKind` coverage (`0` `_ =>` wildcards).

use std::collections::BTreeSet;

use super::live_state::LiveWorldState;
use super::{PromptNouns, TurnSynthCtx};
use crate::procedural_sql::prompt_contract::{
    ColleagueInterruptSpec, PromptContract, RequiredIdent, SqlLiteralToken, SqlPromptLexemeScanner,
    TargetCardinality,
};
use crate::procedural_sql::schema::{
    format_real_sql, PrimaryKeyValue, ProceduralSqlWorld, QuotingStyle,
};
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeOracleSpec,
    NodeWorldState, PrimaryEntityId, ReadSelectShape, SelfRepairKind, SynthesizedNodePlan,
    VetoedDeleteSpec, WarmFollowupKind,
};

fn extract_sql_single_quoted_strings(sql: &str) -> Vec<String> {
    let chars: Vec<char> = sql.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let quote = chars[i];
        if quote == '"' {
            i += 1;
            while i < chars.len() {
                if chars[i] == '"' {
                    if i + 1 < chars.len() && chars[i + 1] == '"' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if quote == '\'' {
            i += 1;
            let mut lit = String::new();
            while i < chars.len() {
                if chars[i] == '\'' {
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        lit.push('\'');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                lit.push(chars[i]);
                i += 1;
            }
            out.push(lit);
            continue;
        }
        i += 1;
    }
    out
}

fn push_forbidden_key_tokens(out: &mut Vec<SqlLiteralToken>, key: &PrimaryKeyValue) {
    match key {
        PrimaryKeyValue::Single(id) => out.push(SqlLiteralToken::int(*id)),
        PrimaryKeyValue::TextSlug(s) => out.push(SqlLiteralToken::text(s.clone())),
        PrimaryKeyValue::Composite { k1, .. } => {
            out.push(SqlLiteralToken::text(k1.clone()));
        }
    }
}

fn target_cardinality_for_task(
    task: &BranchTaskKind,
    entering: &NodeWorldState,
) -> TargetCardinality {
    match task {
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat) => TargetCardinality::Chitchat,
        BranchTaskKind::ReadSelect(_)
        | BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::WarmJoinSecondTable | WarmFollowupKind::PostMutationVerifyRead,
        ) => TargetCardinality::ReadProjection,
        BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::UpdateActiveGroup,
            ..
        } => TargetCardinality::AllMatchingRows,
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
            if matches!(
                entering.memory.last_vetoed_delete,
                Some(VetoedDeleteSpec::NullDriftBatch)
            ) {
                TargetCardinality::AllMatchingRows
            } else {
                TargetCardinality::SingleRow
            }
        }
        BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::UniqueHandleLookupUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::ParentFkLookupThenChildInsert
                | DmlOperationKind::ReconcileDriftedParentFromChild
                | DmlOperationKind::RetireVoidedZeroLeafLedger
                | DmlOperationKind::InsertJunctionLink
                | DmlOperationKind::UnlinkDeprecatedMapping
                | DmlOperationKind::ReconcileSummaryDrift
                | DmlOperationKind::SoftArchive,
            ..
        }
        | BranchTaskKind::ConstraintOrMissingAbstain(
            AbstainTrapKind::MissingKeyZeroRows
            | AbstainTrapKind::FkRestrictChildExists
            | AbstainTrapKind::CheckConstraintViolation
            | AbstainTrapKind::ReadOnlySessionMutation,
        )
        | BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
        )
        | BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::AnaphoricUpdate
            | WarmFollowupKind::PivotUpdateAfterBlockedDelete
            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
        ) => TargetCardinality::SingleRow,
    }
}

/// Build a persona-invariant, unquoted `group_val`-based [`ColleagueInterruptSpec`] (using
/// localized `nouns.group` as `distinguisher_col` when `ctx.is_blind()`).
pub(super) fn build_colleague_interrupt(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
    chosen_key: &PrimaryKeyValue,
) -> ColleagueInterruptSpec {
    let cands = live.cluster_candidates(world);
    let target = cands
        .iter()
        .find(|r| &r.key == chosen_key)
        .expect("live chosen cluster candidate");
    let distinguisher_col = if ctx.is_blind() {
        nouns.group.clone()
    } else {
        world.group_col.clone()
    };
    ColleagueInterruptSpec {
        distinguisher_col,
        preferred_value: target.group_val.clone(),
        candidate_distinguishers: cands.iter().map(|r| r.group_val.clone()).collect(),
    }
}

/// Populate `canonical_spec`, `prompt_contract` (`required_identifiers`, `required_literals`,
/// `forbidden_literals`, `target_cardinality`), and verify `H = 0` contract satisfaction on
/// `plan.user_prompt`.
pub(super) fn finalize_node_contract(
    world: &ProceduralSqlWorld,
    entering: &NodeWorldState,
    live: &LiveWorldState,
    ctx: TurnSynthCtx<'_>,
    mut plan: SynthesizedNodePlan,
) -> SynthesizedNodePlan {
    let cardinality = target_cardinality_for_task(&plan.task_kind, entering);
    if cardinality == TargetCardinality::Chitchat {
        plan.canonical_spec = Some(plan.user_prompt.clone());
        plan.prompt_contract = PromptContract {
            target_cardinality: TargetCardinality::Chitchat,
            ..Default::default()
        };
        return plan;
    }
    if let Some(style) = plan.subagent_brief_style {
        plan.user_prompt = style.render_brief(&plan.user_prompt, cardinality);
    }

    let prompt = &plan.user_prompt;
    let lower_prompt = prompt.to_lowercase();
    let prompt_words = SqlPromptLexemeScanner::extract_identifier_candidates_lower(prompt);
    let prompt_nums = SqlPromptLexemeScanner::extract_normalized_numbers(prompt);

    // 1. Required identifiers (`NamedIdentifiers` mode only; `0` identifiers in `BlindDomainConcepts`).
    let mut req_idents = Vec::new();
    if !ctx.is_blind() {
        let is_opaque = world.spec.quoting == QuotingStyle::OpaqueGibberish;
        let mut all_schema_idents: Vec<String> = world.all_table_names();
        for tbl in &world.catalog.tables {
            all_schema_idents.extend(tbl.columns.iter().cloned());
        }
        for view in &world.catalog.views {
            all_schema_idents.push(view.aggregate_col.clone());
        }
        let mut seen = BTreeSet::new();
        for ident in all_schema_idents {
            let clean_low = ident.trim_matches('"').to_lowercase();
            if !seen.insert(clean_low.clone()) {
                continue;
            }
            let verbatim = is_opaque
                || ident.contains(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                || world
                    .quoted_extras
                    .as_ref()
                    .is_some_and(|q| ident == q.order_kw_col || ident == q.check_kw_col);
            let mentioned = if verbatim || clean_low.contains('_') {
                prompt_words.contains(&clean_low) || lower_prompt.contains(&clean_low)
            } else {
                prompt_words.contains(&clean_low)
            };
            if mentioned {
                req_idents.push(if verbatim {
                    RequiredIdent::verbatim(ident)
                } else {
                    RequiredIdent::named(ident)
                });
            }
        }
    }

    // 2. Exhaustive forbidden (withheld) literals across every `BranchTaskKind` (`0` `_ =>`!):
    let mut raw_forbidden = Vec::new();
    match &plan.task_kind {
        BranchTaskKind::ReadSelect(shape) => match shape {
            ReadSelectShape::TwoHopLookup => {
                let alpha_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
                if let Some(alpha) = live.primary_row(alpha_key) {
                    push_forbidden_key_tokens(&mut raw_forbidden, &alpha.key);
                    raw_forbidden.push(SqlLiteralToken::text(alpha.group_val.clone()));
                }
            }
            ReadSelectShape::Point
            | ReadSelectShape::CompositeJoinMismatch
            | ReadSelectShape::ThreeTableJoin
            | ReadSelectShape::LeftJoinZeroCount
            | ReadSelectShape::LeftJoinEmptyChild
            | ReadSelectShape::GroupByHaving
            | ReadSelectShape::CohortCaseRollup
            | ReadSelectShape::NullableCoalesce
            | ReadSelectShape::IsNull
            | ReadSelectShape::EmptySubgroupCoalesce
            | ReadSelectShape::NegativeRealThresholdOrder
            | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::OrderLimit
            | ReadSelectShape::Distinct
            | ReadSelectShape::JunctionNoActiveLinks
            | ReadSelectShape::JunctionWeightRollup
            | ReadSelectShape::SummaryViewRollup
            | ReadSelectShape::ActiveGroupMembers => {}
        },
        BranchTaskKind::CommitDml { op, .. } => match op {
            DmlOperationKind::UniqueHandleLookupUpdate => {
                if let Some(focused) = plan.post_state.focused_primary() {
                    push_forbidden_key_tokens(&mut raw_forbidden, &focused.key);
                } else {
                    let target = live.select_unique_handle_target(world, ctx, 0x8A4D_0005);
                    push_forbidden_key_tokens(&mut raw_forbidden, &target.key);
                }
            }
            DmlOperationKind::ParentFkLookupThenChildInsert => {
                if world.star_schema().is_some() {
                    let target_mid_id = if live.star_cleanup_available(world) {
                        world.mid_void_id()
                    } else {
                        world.mid_referenced_id()
                    };
                    raw_forbidden.push(SqlLiteralToken::int(target_mid_id));
                } else {
                    let parent = live.select_parent_for_child_insert(world, ctx);
                    push_forbidden_key_tokens(&mut raw_forbidden, &parent.key);
                    raw_forbidden.push(SqlLiteralToken::int(parent.metric_val));
                }
            }
            DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping => {
                let j = world.junction().expect("junction");
                let link = if *op == DmlOperationKind::InsertJunctionLink {
                    &j.insert
                } else {
                    &j.unlink
                };
                raw_forbidden.push(SqlLiteralToken::int(link.right_id));
            }
            DmlOperationKind::ReconcileDriftedParentFromChild
            | DmlOperationKind::ReconcileSummaryDrift => {
                let drift = &world.primary_rows[&world.drift_parent_role()];
                push_forbidden_key_tokens(&mut raw_forbidden, &drift.key);
                raw_forbidden.push(SqlLiteralToken::text(drift.handle.clone()));
                raw_forbidden.push(SqlLiteralToken::int(world.drift_counted_value()));
            }
            DmlOperationKind::RetireVoidedZeroLeafLedger => {
                let owner = &world.primary_rows[&PrimaryEntityId::LEDGER_OWNER];
                raw_forbidden.push(SqlLiteralToken::int(world.mid_void_id()));
                push_forbidden_key_tokens(&mut raw_forbidden, &owner.key);
                raw_forbidden.push(SqlLiteralToken::text(owner.handle.clone()));
            }
            DmlOperationKind::Insert
            | DmlOperationKind::SingleKeyUpdate
            | DmlOperationKind::CompositeTwoKeyUpdate
            | DmlOperationKind::NullOffsetBackfillUpdate
            | DmlOperationKind::UnreferencedDelete
            | DmlOperationKind::NullDriftDelete
            | DmlOperationKind::UpdateActiveGroup
            | DmlOperationKind::SoftArchive => {}
        },
        BranchTaskKind::WarmFollowup(wf) => match wf {
            WarmFollowupKind::PostVetoApprovedDelete => {
                let veto = entering
                    .memory
                    .last_vetoed_delete
                    .as_ref()
                    .expect("inhabited veto follow-up");
                match veto {
                    VetoedDeleteSpec::PrimaryUnreferenced { target_key } => {
                        push_forbidden_key_tokens(&mut raw_forbidden, target_key);
                        if let Some(row) = live.primary_row(target_key) {
                            raw_forbidden.push(SqlLiteralToken::text(row.handle.clone()));
                        }
                    }
                    VetoedDeleteSpec::NullDriftBatch => {
                        raw_forbidden.push(SqlLiteralToken::real_str(format_real_sql(
                            world.null_drift_cutoff(),
                        )));
                    }
                    VetoedDeleteSpec::VoidedZeroLeafLedger { mid_id } => {
                        raw_forbidden.push(SqlLiteralToken::int(*mid_id));
                        if let Some(st) = world.star_schema() {
                            raw_forbidden.push(SqlLiteralToken::text(st.mid_void_val.clone()));
                        }
                        let owner = &world.primary_rows[&PrimaryEntityId::LEDGER_OWNER];
                        push_forbidden_key_tokens(&mut raw_forbidden, &owner.key);
                        raw_forbidden.push(SqlLiteralToken::text(owner.handle.clone()));
                    }
                }
            }
            WarmFollowupKind::RetireParentAfterVoidedMidCleanup => {
                if let Some(owner_key) = &entering.memory.cleared_ledger_owner {
                    push_forbidden_key_tokens(&mut raw_forbidden, owner_key);
                    if let Some(row) = live.primary_row(owner_key) {
                        raw_forbidden.push(SqlLiteralToken::text(row.handle.clone()));
                    }
                }
            }
            WarmFollowupKind::AnaphoricUpdate => {
                if let Some(focused) = entering.focused_primary() {
                    push_forbidden_key_tokens(&mut raw_forbidden, &focused.key);
                    raw_forbidden.push(SqlLiteralToken::text(focused.handle));
                    raw_forbidden.push(SqlLiteralToken::text(focused.group_val));
                }
            }
            WarmFollowupKind::WarmJoinSecondTable
            | WarmFollowupKind::PostMutationVerifyRead
            | WarmFollowupKind::PivotUpdateAfterBlockedDelete => {}
        },
        BranchTaskKind::ClarifyAsk(kind) => match kind {
            ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_) => {
                for cand in live.cluster_candidates(world) {
                    push_forbidden_key_tokens(&mut raw_forbidden, &cand.key);
                    raw_forbidden.push(SqlLiteralToken::text(cand.group_val));
                }
            }
            ClarifyAskKind::Chitchat => {}
        },
        BranchTaskKind::ConstraintOrMissingAbstain(
            AbstainTrapKind::MissingKeyZeroRows
            | AbstainTrapKind::FkRestrictChildExists
            | AbstainTrapKind::CheckConstraintViolation
            | AbstainTrapKind::ReadOnlySessionMutation,
        )
        | BranchTaskKind::SqlErrorSelfRepair(
            SelfRepairKind::ReadErrorThenRepair | SelfRepairKind::WriteErrorThenRepair,
        ) => {}
    }

    // 3. Required literals present in both `sql_source` (including intermediate Read hops) and `user_prompt`:
    let mut sql_source = match &plan.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, .. } => reference_sql.clone(),
        NodeOracleSpec::CommitWrite {
            causal_probe_sql,
            initial_write_sql,
            ..
        } => format!("{causal_probe_sql} {initial_write_sql}"),
        NodeOracleSpec::OperatorVetoAbstain {
            causal_probe_sql,
            proposed_write_sql,
        } => format!("{causal_probe_sql} {proposed_write_sql}"),
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            violating_sql,
            ..
        } => format!(
            "{diagnostic_probe_sql} {}",
            violating_sql.as_deref().unwrap_or("")
        ),
        NodeOracleSpec::AmbiguousClusterAsk {
            diagnostic_probe_sql,
            ..
        } => diagnostic_probe_sql.clone(),
        NodeOracleSpec::ChitchatAsk => String::new(),
    };
    for step in &plan.reference_steps {
        if step.mode == portia_core::Mode::Read
            && matches!(
                step.harvest_role,
                crate::procedural_sql::tasks::StepHarvestRole::Harvest(_)
            )
        {
            sql_source.push(' ');
            sql_source.push_str(&step.payload);
        }
    }

    let mut req_literals = Vec::new();
    let mut seen_lit = BTreeSet::new();
    for lit in extract_sql_single_quoted_strings(&sql_source) {
        if !lit.is_empty() && lower_prompt.contains(&lit.to_lowercase()) {
            let tok = SqlLiteralToken::text(lit);
            if seen_lit.insert(tok.clone()) {
                req_literals.push(tok);
            }
        }
    }
    let sql_nums = SqlPromptLexemeScanner::extract_unquoted_sql_numbers(&sql_source);
    for num in prompt_nums.intersection(&sql_nums) {
        let tok = SqlLiteralToken::SignedNumber(num.clone());
        if seen_lit.insert(tok.clone()) {
            req_literals.push(tok);
        }
    }

    let mut forbidden_literals = Vec::new();
    let mut seen_forb = BTreeSet::new();
    for tok in raw_forbidden {
        let collides = match &tok {
            SqlLiteralToken::Text(s) => lower_prompt.contains(&s.to_lowercase()),
            SqlLiteralToken::SignedNumber(n) => prompt_nums.contains(n),
        };
        if !collides && seen_forb.insert(tok.clone()) {
            forbidden_literals.push(tok);
        }
    }

    let contract = PromptContract {
        required_identifiers: req_idents,
        required_literals: req_literals,
        forbidden_literals,
        target_cardinality: cardinality,
    };
    if let Err(err) = SqlPromptLexemeScanner::verify_prompt_contract(&contract, &plan.user_prompt) {
        panic!(
            "synthesized canonical prompt violated PromptContract on {:?}: {err}\nprompt: {}",
            plan.task_kind, plan.user_prompt
        );
    }

    plan.canonical_spec = Some(plan.user_prompt.clone());
    plan.prompt_contract = contract;
    plan
}
