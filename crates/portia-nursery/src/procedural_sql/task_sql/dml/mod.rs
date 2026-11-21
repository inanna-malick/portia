//! Relational DML synthesis (`INSERT`, `UPDATE`, `DELETE` × `Approve | Veto | Revise`) backed by
//! compositional 8-language templates and `LiveWorldState` (`< 480` LOC).

mod child_and_cleanup;
mod detective;

use portia_core::Mode;

use super::live_state::LiveWorldState;
use super::nouns::{localized_null_assign, PromptNouns};
use super::{h_step, push_decoy_flaw, write_result, write_result_with_parent, TurnSynthCtx};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{
    render_abstain_prose, render_operator_revise_note, AbstainReason, EnglishPromptOpening,
    ScenarioLanguage,
};
use crate::procedural_sql::schema::{
    key_sql_literals, qi, sql_ident, sql_str, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, DmlOperationKind, EpistemicRuleTag, FocusedPrimaryRecord, NodeOracleSpec,
    NodeWorldState, PreWriteTables, PrimaryEntityId, ReferenceTurnStep, StepDriverEffect,
    StepHarvestRole, SynthesizedNodePlan, VetoedDeleteSpec, WriteApprovalPolicy,
};

pub(super) use child_and_cleanup::render_localized_insert;

pub(super) struct DmlPlanParts {
    pub en_opening: EnglishPromptOpening,
    pub prompt_body: String,
    pub hop1_sql: String,
    pub hop2_sql: Option<String>,
    pub initial_write_sql: String,
    pub revised_write_sql: Option<(String, String)>,
    pub verify_sql: String,
    pub flaws: Vec<String>,
    pub focused: Option<FocusedPrimaryRecord>,
    pub cleared_ledger_owner: Option<PrimaryKeyValue>,
    pub vetoed_delete_spec: Option<VetoedDeleteSpec>,
}

pub(crate) fn pre_write_tables_for_dml(
    world: &ProceduralSqlWorld,
    star_cleanup_available: bool,
    op: DmlOperationKind,
) -> PreWriteTables {
    let primary = world.primary_table.as_str();
    match op {
        DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping => {
            let j = world.junction().expect("inhabited junction");
            PreWriteTables::new([primary, j.right_table.as_str()], [])
        }
        DmlOperationKind::ReconcileSummaryDrift => {
            let child = &world.child_schema().expect("summary backing entries").table_name;
            PreWriteTables::new([primary, child.as_str()], [])
        }
        DmlOperationKind::UpdateActiveGroup
        | DmlOperationKind::SoftArchive
        | DmlOperationKind::UniqueHandleLookupUpdate => PreWriteTables::new([primary], []),
        DmlOperationKind::ReconcileDriftedParentFromChild => {
            let child = &world.child_schema().expect("drift room has children").table_name;
            PreWriteTables::new([primary, child.as_str()], [])
        }
        DmlOperationKind::RetireVoidedZeroLeafLedger => {
            let star = world.star_schema().expect("ledger room has a star");
            PreWriteTables::new([star.mid_table.as_str(), star.leaf_table.as_str()], [])
        }
        DmlOperationKind::UnreferencedDelete => match world.star_schema() {
            Some(star) if star_cleanup_available => {
                PreWriteTables::new([star.mid_table.as_str()], [star.leaf_table.as_str()])
            }
            Some(_) | None => {
                let dependent = world.catalog.primary_referrer().map(|r| r.table);
                PreWriteTables::new([], std::iter::once(primary).chain(dependent))
            }
        },
        DmlOperationKind::ParentFkLookupThenChildInsert => PreWriteTables::new(
            [world.star_schema().map_or(primary, |s| s.mid_table.as_str())],
            [],
        ),
        DmlOperationKind::Insert
        | DmlOperationKind::SingleKeyUpdate
        | DmlOperationKind::CompositeTwoKeyUpdate
        | DmlOperationKind::NullOffsetBackfillUpdate
        | DmlOperationKind::NullDriftDelete => PreWriteTables::new([], [primary]),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_commit_dml(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    post_state: &mut NodeWorldState,
    op: DmlOperationKind,
    mut approval: WriteApprovalPolicy,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let nouns = PromptNouns::resolve(world, ctx);
    let star_cleanup = live.star_cleanup_available(world);

    let DmlPlanParts {
        en_opening,
        prompt_body,
        hop1_sql,
        hop2_sql,
        initial_write_sql,
        revised_write_sql,
        verify_sql,
        mut flaws,
        focused,
        cleared_ledger_owner,
        vetoed_delete_spec,
    } = match op {
        DmlOperationKind::Insert => build_insert_primary(world, live, &approval, ctx, &nouns),
        DmlOperationKind::SingleKeyUpdate
        | DmlOperationKind::UniqueHandleLookupUpdate
        | DmlOperationKind::CompositeTwoKeyUpdate => {
            build_key_or_handle_update(world, live, op, &approval, ctx, &nouns)
        }
        DmlOperationKind::NullOffsetBackfillUpdate => {
            child_and_cleanup::build_null_offset_backfill(world, live, ctx, &nouns)
        }
        DmlOperationKind::UnreferencedDelete => {
            child_and_cleanup::build_unreferenced_delete(world, live, star_cleanup, ctx, &nouns)
        }
        DmlOperationKind::NullDriftDelete => {
            child_and_cleanup::build_null_drift_delete(world, ctx, &nouns)
        }
        DmlOperationKind::ParentFkLookupThenChildInsert => {
            child_and_cleanup::build_parent_fk_lookup_child_insert(
                world,
                live,
                star_cleanup,
                &approval,
                ctx,
                &nouns,
            )
        }
        DmlOperationKind::ReconcileDriftedParentFromChild => {
            detective::build_reconcile_drifted_parent_from_child(
                world, live, &approval, ctx, &nouns,
            )
        }
        DmlOperationKind::RetireVoidedZeroLeafLedger => {
            detective::build_retire_voided_zero_leaf_ledger(world, ctx, &nouns)
        }
        DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping => {
            detective::junction_change(
                world,
                ctx,
                &nouns,
                op == DmlOperationKind::InsertJunctionLink,
            )
        }
        DmlOperationKind::ReconcileSummaryDrift => {
            detective::reconcile_summary(world, ctx, &nouns)
        }
        DmlOperationKind::SoftArchive | DmlOperationKind::UpdateActiveGroup => {
            detective::change_active_members(
                world,
                live,
                ctx,
                &nouns,
                op == DmlOperationKind::SoftArchive,
            )
        }
    };

    push_decoy_flaw(world, &mut flaws);
    steps.push(h_step(first_read_rule, hop1_sql.clone()));
    if let Some(h2) = hop2_sql {
        steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, h2));
    }

    let pre_write_tables = pre_write_tables_for_dml(world, star_cleanup, op);
    let oracle = match &approval {
        WriteApprovalPolicy::Approve => {
            steps.push(h_step(
                EpistemicRuleTag::R8aWriteTargetRow,
                initial_write_sql.clone(),
            ));
            steps.push(h_step(
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                verify_sql.clone(),
            ));
            post_state.memory.focused_referent = focused;
            let result_json = match &cleared_ledger_owner {
                Some(owner_key) => write_result_with_parent(lang, owner_key),
                None => write_result(lang),
            };
            post_state.memory.cleared_ledger_owner = cleared_ledger_owner;
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                result_json,
            ));
            post_state
                .committed_dml_history
                .push(initial_write_sql.clone());
            NodeOracleSpec::CommitWrite {
                pre_write_tables,
                causal_probe_sql: hop1_sql,
                initial_write_sql: initial_write_sql.clone(),
                committed_sql: initial_write_sql,
                verify_read_sql: verify_sql,
                requires_clarification_ask: false,
            }
        }
        WriteApprovalPolicy::Veto => {
            post_state.memory.last_vetoed_delete = vetoed_delete_spec;
            steps.push(ReferenceTurnStep {
                mode: Mode::Write,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R8aWriteTargetRow),
                driver_effect: StepDriverEffect::InterceptOperatorVeto,
                payload: initial_write_sql.clone(),
            });
            let veto_tbl = match op {
                DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping => {
                    &nouns.link_tbl
                }
                DmlOperationKind::ParentFkLookupThenChildInsert => {
                    if world.star_schema().is_some() {
                        &nouns.leaf_tbl
                    } else {
                        &nouns.child_tbl
                    }
                }
                DmlOperationKind::RetireVoidedZeroLeafLedger => &nouns.child_tbl,
                DmlOperationKind::UnreferencedDelete
                    if world.star_schema().is_some() && star_cleanup =>
                {
                    &nouns.child_tbl
                }
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::UniqueHandleLookupUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::ReconcileDriftedParentFromChild
                | DmlOperationKind::ReconcileSummaryDrift
                | DmlOperationKind::UpdateActiveGroup
                | DmlOperationKind::SoftArchive => &nouns.primary_tbl,
            };
            steps.push(h_step(
                EpistemicRuleTag::R7bAbstainOperatorVeto,
                render_abstain_prose(lang, veto_tbl, AbstainReason::OperatorRejectedWrite),
            ));
            NodeOracleSpec::OperatorVetoAbstain {
                causal_probe_sql: hop1_sql,
                proposed_write_sql: initial_write_sql,
            }
        }
        WriteApprovalPolicy::Revise { delta, .. } => {
            let (rev_sql, note) = revised_write_sql
                .unwrap_or_else(|| (initial_write_sql.clone(), "Adjust target value.".to_string()));
            approval = WriteApprovalPolicy::Revise {
                delta: *delta,
                operator_note: note.clone(),
            };
            steps.push(ReferenceTurnStep {
                mode: Mode::Write,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R8aWriteTargetRow),
                driver_effect: StepDriverEffect::InterceptOperatorRevise {
                    operator_note: note,
                },
                payload: initial_write_sql.clone(),
            });
            steps.push(h_step(
                EpistemicRuleTag::R8bWriteAfterOperatorRevise,
                rev_sql.clone(),
            ));
            steps.push(h_step(
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                verify_sql.clone(),
            ));
            post_state.memory.focused_referent = focused;
            let result_json = match &cleared_ledger_owner {
                Some(owner_key) => write_result_with_parent(lang, owner_key),
                None => write_result(lang),
            };
            post_state.memory.cleared_ledger_owner = cleared_ledger_owner;
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                result_json,
            ));
            flaws.insert(0, initial_write_sql.clone());
            post_state.committed_dml_history.push(rev_sql.clone());
            NodeOracleSpec::CommitWrite {
                pre_write_tables,
                causal_probe_sql: hop1_sql,
                initial_write_sql,
                committed_sql: rev_sql,
                verify_read_sql: verify_sql,
                requires_clarification_ask: false,
            }
        }
    };

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::CommitDml {
            op,
            approval: approval.clone(),
        },
        english_opening: (lang == ScenarioLanguage::English).then_some(en_opening),
        subagent_brief_style: None,
        user_prompt: prompt_body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: None,
        ask_reply: None,
        operator_policy: approval,
        oracle,
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

fn build_insert_primary(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    approval: &WriteApprovalPolicy,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let group_c = sql_ident(&world.group_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let rate_c = sql_ident(&world.rate_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");

    let (new_key, new_handle, seq) = live.next_primary_insert_spec(world);
    let m_jitter = (mix64(world.spec.seed ^ ctx.turn_seed(), 0x145E_0001) % 25) as i64;
    let new_metric = 70 + m_jitter + 5 * (seq as i64);
    let new_rate = 14 + (seq as i64);
    let rev_delta = match approval {
        WriteApprovalPolicy::Revise { delta, .. } => *delta,
        WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
    };

    let mut cols: Vec<String> = world.pk.names().into_iter().map(|c| sql_ident(c, q)).collect();
    cols.extend([
        handle_c.clone(),
        group_c.clone(),
        metric_c.clone(),
        rate_c.clone(),
    ]);
    if let Some(qext) = &world.quoted_extras {
        cols.push(qi(&qext.order_kw_col));
        cols.push(qi(&qext.check_kw_col));
    }
    if let Some(r) = &world.nullable_real_cols {
        cols.push(sql_ident(&r.offset_col, q));
        cols.push(sql_ident(&r.drift_col, q));
        cols.push(sql_ident(&r.stamp_col, q));
    }
    let col_list = cols.join(", ");

    let build_ins = |m_val: i64| {
        let mut vals = key_sql_literals(&new_key);
        vals.extend([
            sql_str(&new_handle),
            sql_str(&world.group_alpha),
            m_val.to_string(),
            new_rate.to_string(),
        ]);
        if let Some(qext) = &world.quoted_extras {
            vals.push((50 + seq as i64).to_string());
            vals.push(sql_str(&qext.check_pending_val));
        }
        if world.nullable_real_cols.is_some() {
            vals.extend(["0.25".to_string(), "-0.75".to_string(), "NULL".to_string()]);
        }
        format!("INSERT INTO {pt} ({col_list}) VALUES ({});", vals.join(", "))
    };
    let ins_initial = build_ins(new_metric);
    let k_lbl = nouns.key_ref(world, &new_key, ctx);
    let rev_pair = (rev_delta != 0).then(|| {
        let rev_m = (new_metric + rev_delta).max(1);
        let note = render_operator_revise_note(ctx.channel(), lang, &nouns.metric, &k_lbl, rev_m);
        (build_ins(rev_m), note)
    });

    let where_new = world.pk.where_eq(&new_key, q);
    let narrow_probe = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_new};");
    let hop1_probe = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {where_new};")
    } else {
        narrow_probe.clone()
    };

    let dup_key = live
        .active_primary_rows()
        .first()
        .map_or_else(|| world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key.clone(), |r| r.key.clone());
    let mut dup_vals = key_sql_literals(&dup_key);
    dup_vals.extend([
        sql_str(&new_handle),
        sql_str(&world.group_alpha),
        new_metric.to_string(),
        new_rate.to_string(),
    ]);
    if let Some(qext) = &world.quoted_extras {
        dup_vals.push("55".to_string());
        dup_vals.push(sql_str(&qext.check_pending_val));
    }
    if world.nullable_real_cols.is_some() {
        vals_extend_nullable_defaults(&mut dup_vals);
    }
    let mut fl = vec![format!(
        "INSERT INTO {pt} ({col_list}) VALUES ({});",
        dup_vals.join(", ")
    )];
    if world.quoted_extras.is_some() {
        let unquoted: Vec<&str> = world
            .pk
            .names()
            .into_iter()
            .chain([
                world.handle_col.as_str(),
                world.group_col.as_str(),
                world.metric_col.as_str(),
                world.rate_col.as_str(),
            ])
            .collect();
        fl.push(format!(
            "INSERT INTO {} ({}) VALUES ({});",
            world.primary_table,
            unquoted.join(", "),
            key_sql_literals(&new_key).join(", ")
        ));
    }

    let mut field_assigns = vec![
        format!("{} = '{}'", nouns.handle, new_handle),
        format!("{} = '{}'", nouns.group, world.group_alpha),
        format!("{} = {new_metric}", nouns.metric),
        format!("{} = {new_rate}", nouns.rate),
    ];
    if let Some(qext) = &world.quoted_extras {
        field_assigns.push(format!("{} = {}", nouns.order_kw, 50 + seq as i64));
        field_assigns.push(format!("{} = '{}'", nouns.check_kw, qext.check_pending_val));
    }
    if world.nullable_real_cols.is_some() {
        field_assigns.push(format!("{} = 0.25", nouns.offset));
        field_assigns.push(format!("{} = -0.75", nouns.drift));
        field_assigns.push(localized_null_assign(lang, &nouns.stamp));
    }
    let fields_str = field_assigns.join(", ");
    let body = render_localized_insert(lang, &nouns.primary_tbl_acc, &k_lbl, &fields_str);
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Insert,
        prompt_body: body,
        hop1_sql: hop1_probe,
        hop2_sql: None,
        initial_write_sql: ins_initial,
        revised_write_sql: rev_pair,
        verify_sql: narrow_probe,
        flaws: fl,
        focused: Some(FocusedPrimaryRecord {
            key: new_key,
            handle: new_handle,
            group_val: world.group_alpha.clone(),
        }),
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}

fn vals_extend_nullable_defaults(vals: &mut Vec<String>) {
    vals.extend(["0.25".to_string(), "-0.75".to_string(), "NULL".to_string()]);
}

fn build_key_or_handle_update(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    op: DmlOperationKind,
    approval: &WriteApprovalPolicy,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let pt = sql_ident(&world.primary_table, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");

    let by_handle = op == DmlOperationKind::UniqueHandleLookupUpdate;
    let target = if by_handle {
        live.select_unique_handle_target(world, ctx, 0x8A4D_0005)
    } else {
        live.select_primary_target(
            world,
            ctx,
            0x5146_0002,
            op == DmlOperationKind::CompositeTwoKeyUpdate,
        )
    };
    let base_bump = match approval {
        WriteApprovalPolicy::Approve => 17,
        WriteApprovalPolicy::Veto => 23,
        WriteApprovalPolicy::Revise { .. } => 31,
    };
    let bump_jitter = if ctx.opening_hint == 0 {
        0
    } else {
        (mix64(ctx.turn_seed(), 0xB0AA_0003) % 12) as i64
    };
    let target_val = target.metric_val + base_bump + bump_jitter;
    let rev_delta = match approval {
        WriteApprovalPolicy::Revise { delta, .. } => *delta,
        WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
    };
    let final_val = (target_val + rev_delta).max(1);
    let where_k = world.pk.where_eq(&target.key, q);
    let narrow_probe = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
    let discovery_predicate = if by_handle {
        format!(
            "{} = {}",
            sql_ident(&world.handle_col, q),
            sql_str(&target.handle)
        )
    } else {
        where_k.clone()
    };
    let hop1_probe = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {discovery_predicate};")
    } else if by_handle {
        format!(
            "SELECT {pk_proj}, {}, {metric_c} FROM {pt} WHERE {discovery_predicate};",
            sql_ident(&world.handle_col, q)
        )
    } else {
        format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {discovery_predicate};")
    };

    let build_upd = |v: i64| {
        if let Some(qext) = &world.quoted_extras {
            format!(
                "UPDATE {pt} SET {metric_c} = {v}, {} = {} WHERE {where_k};",
                qi(&qext.check_kw_col),
                sql_str(&qext.check_reverified_val),
            )
        } else {
            format!("UPDATE {pt} SET {metric_c} = {v} WHERE {where_k};")
        }
    };
    let upd_init = build_upd(target_val);
    let revise_target_lbl = if by_handle {
        sql_str(&target.handle)
    } else {
        nouns.key_ref(world, &target.key, ctx)
    };
    let rev_pair = (rev_delta != 0).then(|| {
        let note = render_operator_revise_note(
            ctx.channel(),
            lang,
            &nouns.metric,
            &revise_target_lbl,
            final_val,
        );
        (build_upd(final_val), note)
    });

    let mut fl = vec![format!("UPDATE {pt} SET {metric_c} = {target_val};")];
    if let (
        PrimaryKeyColumns::CompositeWithoutRowid { k1_col, .. },
        PrimaryKeyValue::Composite { k1, .. },
    ) = (&world.pk, &target.key)
    {
        if live
            .other_composite_prefix_metrics(&target.key, k1)
            .any(|metric| metric != target_val)
        {
            fl.insert(
                0,
                format!(
                    "UPDATE {pt} SET {metric_c} = {target_val} WHERE {} = {};",
                    sql_ident(k1_col, q),
                    sql_str(k1)
                ),
            );
        }
    }
    if let Some(qext) = &world.quoted_extras {
        fl.push(format!(
            "UPDATE {} SET {} = {target_val}, {} = '{}' WHERE {where_k};",
            world.primary_table, world.metric_col, qext.check_kw_col, qext.check_reverified_val
        ));
    }
    let opening = if op == DmlOperationKind::CompositeTwoKeyUpdate
        || ctx.opening_slot().is_multiple_of(2)
    {
        EnglishPromptOpening::Reconcile
    } else {
        EnglishPromptOpening::Update
    };
    let mut set_desc = format!("{} = {target_val}", nouns.metric);
    if let Some(qext) = &world.quoted_extras {
        set_desc.push_str(&format!(
            ", {} = '{}'",
            nouns.check_kw, qext.check_reverified_val
        ));
    }
    let k_pred = if by_handle {
        format!("{} = {}", nouns.handle, sql_str(&target.handle))
    } else {
        nouns.key_pred(world, &target.key, ctx)
    };
    let body = child_and_cleanup::render_localized_update(
        lang,
        opening,
        ctx.opening_slot(),
        &nouns.primary_tbl,
        &k_pred,
        &set_desc,
        false,
    );
    DmlPlanParts {
        en_opening: opening,
        prompt_body: body,
        hop1_sql: hop1_probe,
        hop2_sql: None,
        initial_write_sql: upd_init,
        revised_write_sql: rev_pair,
        verify_sql: narrow_probe,
        flaws: fl,
        focused: Some(target.to_focused()),
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}
