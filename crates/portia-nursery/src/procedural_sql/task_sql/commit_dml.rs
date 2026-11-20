//! Relational DML synthesis (`INSERT`, `UPDATE`, `DELETE` × `Approve | Veto | Revise`) with
//! native 8-language prompts and identifier-free `--blind-schema` role phrasing (`< 650` LOC).

use crate::procedural_sql::{PrimaryEntityId, OffsetState, MidLedgerId};
use portia_core::Mode;

use super::detective_dml::{
    build_reconcile_drifted_parent_from_child, build_retire_voided_zero_leaf_ledger, identify_owner_request,
};
use super::{h_step, push_decoy_flaw, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::lexicon::{domain_pack, WorldPartition};
use crate::procedural_sql::prompts::{
    render_abstain_prose, render_operator_revise_note, EnglishPromptOpening,
    ScenarioLanguage,
};
use crate::procedural_sql::schema::{
    key_sql_literals, qi, sql_ident, sql_str, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, DmlOperationKind, EpistemicRuleTag, NodeOracleSpec, NodeWorldState,
    PreWriteTables, ReferenceTurnStep, StepDriverEffect, StepHarvestRole, SynthesizedNodePlan, WriteApprovalPolicy,
};

pub(super) struct DmlPlanParts {
    pub en_opening: EnglishPromptOpening,
    pub prompt_body: String,
    pub hop1_sql: String,
    pub hop2_sql: Option<String>,
    pub initial_write_sql: String,
    pub revised_write_sql: Option<(String, String)>,
    pub verify_sql: String,
    pub flaws: Vec<String>,
    pub apply_state_fn: Box<dyn FnOnce(&mut NodeWorldState)>,
}

pub(crate) fn pre_write_tables_for_dml(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    op: DmlOperationKind,
) -> PreWriteTables {
    let primary = world.primary_table.as_str();
    match op {
        DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping => {
            let j = world.junction().expect("inhabited junction");
            PreWriteTables::new([primary, j.right_table.as_str()], [])
        }
        DmlOperationKind::ReconcileSummaryDrift => PreWriteTables::new(
            [
                primary,
                world
                    .child_schema()
                    .expect("summary backing entries")
                    .table_name
                    .as_str(),
            ],
            [],
        ),
        DmlOperationKind::UpdateActiveGroup | DmlOperationKind::SoftArchive => {
            PreWriteTables::new([primary], [])
        }
        DmlOperationKind::ReconcileDriftedParentFromChild => {
            let child = &world.child_schema().expect("drift room has children").table_name;
            PreWriteTables::new([primary, child.as_str()], [])
        }
        DmlOperationKind::RetireVoidedZeroLeafLedger => {
            let star = world.star_schema().expect("ledger room has a star");
            PreWriteTables::new([star.mid_table.as_str(), star.leaf_table.as_str()], [])
        }
        DmlOperationKind::UnreferencedDelete => match world.star_schema() {
            Some(star) if state.db.cleanup_available() => {
                PreWriteTables::new([star.mid_table.as_str()], [star.leaf_table.as_str()])
            }
            Some(_) | None => {
                let dependent = world.catalog.primary_referrer().map(|r| r.table);
                PreWriteTables::new([], std::iter::once(primary).chain(dependent))
            }
        },
        DmlOperationKind::ParentFkLookupThenChildInsert => PreWriteTables::new(
            [],
            [world.star_schema().map_or(primary, |s| s.mid_table.as_str())],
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
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    op: DmlOperationKind,
    mut approval: WriteApprovalPolicy,
    reconsidered_sql: Option<&str>,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, ctx);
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

    let DmlPlanParts {
        en_opening,
        prompt_body,
        hop1_sql,
        hop2_sql,
        initial_write_sql,
        revised_write_sql,
        verify_sql,
        mut flaws,
        apply_state_fn,
    } = match op {
        DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping =>
            super::detective_dml::junction_change(world,ctx,&nouns,op == DmlOperationKind::InsertJunctionLink),
        DmlOperationKind::ReconcileSummaryDrift => super::detective_dml::reconcile_summary(world,ctx,&nouns),
        DmlOperationKind::SoftArchive | DmlOperationKind::UpdateActiveGroup =>
            super::detective_dml::change_active_members(world,state,ctx,&nouns,op == DmlOperationKind::SoftArchive),
        DmlOperationKind::Insert => {
            let new_key = state.next_primary_insert_key(world);
            let seq = state.db.inserted_primary_count() + 1;
            let new_handle = format!("{}-{seq:02}", world.base_insert_handle);
            let offset_state = if world.spec.nullable_real { OffsetState::Present } else { OffsetState::Unavailable };
            let new_metric = 75 + 5 * (seq as i64);
            let new_rate = 14 + (seq as i64);
            let rev_delta = match &approval {
                WriteApprovalPolicy::Revise { delta, .. } => *delta,
                WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
            };

            let mut cols: Vec<String> = world.pk.names().into_iter().map(|c| sql_ident(c, q)).collect();
            cols.extend([handle_c.clone(), group_c.clone(), metric_c.clone(), rate_c.clone()]);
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
            let rev_pair = (rev_delta != 0).then(|| {
                let rev_m = (new_metric + rev_delta).max(1);
                let note = render_operator_revise_note(lang, &nouns.metric, &new_key.label(), rev_m);
                (build_ins(rev_m), note)
            });

            let where_new = world.pk.where_eq(&new_key, q);
            let narrow_probe = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_new};");
            let hop1_probe = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {where_new};")
            } else {
                narrow_probe.clone()
            };

            let mut dup_vals = key_sql_literals(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key);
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
                dup_vals.extend(["0.25".to_string(), "-0.75".to_string(), "NULL".to_string()]);
            }
            let mut fl = vec![format!("INSERT INTO {pt} ({col_list}) VALUES ({});", dup_vals.join(", "))];
            if world.quoted_extras.is_some() {
                let unquoted: Vec<&str> = world
                    .pk
                    .names()
                    .into_iter()
                    .chain([world.handle_col.as_str(), world.group_col.as_str(), world.metric_col.as_str(), world.rate_col.as_str()])
                    .collect();
                fl.push(format!("INSERT INTO {} ({}) VALUES ({});", world.primary_table, unquoted.join(", "), key_sql_literals(&new_key).join(", ")));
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
                field_assigns.push(format!("{} = NULL", nouns.stamp));
            }
            let fields_str = field_assigns.join(", ");
            let group = world.group_alpha.clone();
            let k_lbl = new_key.label();
            let body = render_localized_insert(lang, &nouns.primary_tbl, &k_lbl, &fields_str);
            DmlPlanParts {
                en_opening: EnglishPromptOpening::Insert,
                prompt_body: body,
                hop1_sql: hop1_probe,
                hop2_sql: None,
                initial_write_sql: ins_initial,
                revised_write_sql: rev_pair,
                verify_sql: narrow_probe,
                flaws: fl,
                apply_state_fn: Box::new(move |st| {
                    st.memory.focused_referent = Some(st.db.insert_primary(
                        new_key, new_handle, group, (new_metric + rev_delta).max(1), offset_state,
                    ));
                }),
            }
        }
        DmlOperationKind::SingleKeyUpdate | DmlOperationKind::CompositeTwoKeyUpdate => {
            let slot = PrimaryEntityId::BASELINE_ALPHA;
            let policy_bump = match &approval {
                WriteApprovalPolicy::Approve => 17,
                WriteApprovalPolicy::Veto => 23,
                WriteApprovalPolicy::Revise { .. } => 31,
            };
            let target_val = state.db.metric(slot) + policy_bump;
            let rev_delta = match &approval {
                WriteApprovalPolicy::Revise { delta, .. } => *delta,
                WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
            };
            let final_val = (target_val + rev_delta).max(1);
            let key = &world.primary_rows[&slot].key;
            let where_k = world.pk.where_eq(key, q);
            let narrow_probe = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
            let singleton = op == DmlOperationKind::SingleKeyUpdate && world.sorted_candidate_ids().len() == 1;
            let discovery_predicate = if singleton {
                format!("{} = {}", sql_ident(&world.handle_col, q), sql_str(&world.cluster_handle))
            } else {
                where_k.clone()
            };
            let hop1_probe = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {discovery_predicate};")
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
            let rev_pair = (rev_delta != 0).then(|| {
                let note = render_operator_revise_note(lang, &nouns.metric, &key.label(), final_val);
                (build_upd(final_val), note)
            });

            let mut fl = vec![format!("UPDATE {pt} SET {metric_c} = {target_val};")];
            if let (PrimaryKeyColumns::CompositeWithoutRowid { k1_col, .. }, PrimaryKeyValue::Composite { k1, .. }) = (&world.pk, key) {
                if state.db.other_metrics_with_key_prefix(slot, k1).any(|metric| metric != target_val) {
                    fl.insert(0, format!("UPDATE {pt} SET {metric_c} = {target_val} WHERE {} = {};", sql_ident(k1_col, q), sql_str(k1)));
                }
            }
            if let Some(qext) = &world.quoted_extras {
                fl.push(format!("UPDATE {} SET {} = {target_val}, {} = '{}' WHERE {where_k};", world.primary_table, world.metric_col, qext.check_kw_col, qext.check_reverified_val));
            }
            let opening = if op == DmlOperationKind::CompositeTwoKeyUpdate || ctx.opening_hint.is_multiple_of(2) {
                EnglishPromptOpening::Reconcile
            } else {
                EnglishPromptOpening::Update
            };
            let mut set_desc = format!("{} = {target_val}", nouns.metric);
            if let Some(qext) = &world.quoted_extras {
                set_desc.push_str(&format!(", {} = '{}'", nouns.check_kw, qext.check_reverified_val));
            }
            let k_pred = if singleton { format!("{} = {}", nouns.handle, sql_str(&world.cluster_handle)) } else { nouns.key_pred(world, key, ctx) };
            let body = render_localized_update(
                lang,
                opening,
                ctx.opening_hint,
                &nouns.primary_tbl,
                &k_pred,
                &set_desc,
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
                apply_state_fn: Box::new(move |st| {
                    st.db.set_metric(slot, final_val);
                    st.memory.focused_referent = Some(slot);

                }),
            }
        }
        DmlOperationKind::NullOffsetBackfillUpdate => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let off_c = sql_ident(&r.offset_col, q);
            let stp_c = sql_ident(&r.stamp_col, q);
            let grp_lit = sql_str(&world.group_alpha);
            let stp_lit = sql_str(&world.backfill_stamp);
            let probe = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;")
            } else {
                format!("SELECT {pk_proj}, {off_c}, {stp_c} FROM {pt} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;")
            };
            let upd = format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;");
            let verify = format!("SELECT {pk_proj}, {off_c}, {stp_c} FROM {pt} WHERE {};", world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key, q));
            let mut fl = vec![
                format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit};"),
                format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit} AND {off_c} = NULL;"),
            ];
            if state.db.missing_offset_outside_group(&world.group_alpha) {
                fl.push(format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {off_c} IS NULL;"));
            }
            let opening = if ctx.opening_hint.is_multiple_of(2) {
                EnglishPromptOpening::Update
            } else {
                EnglishPromptOpening::Reconcile
            };
            let cond = format!("{} = {grp_lit} / {} IS NULL", nouns.group, nouns.offset);
            let set_desc = format!("{} = -0.5, {} = {stp_lit}", nouns.offset, nouns.stamp);
            let body = render_localized_update(
                lang,
                opening,
                ctx.opening_hint,
                &nouns.primary_tbl,
                &cond,
                &set_desc,
            );
            DmlPlanParts {
                en_opening: opening,
                prompt_body: body,
                hop1_sql: probe,
                hop2_sql: None,
                initial_write_sql: upd,
                revised_write_sql: None,
                verify_sql: verify,
                flaws: fl,
                apply_state_fn: Box::new(|st| {
                    st.db.backfill(PrimaryEntityId::UNREFERENCED_TARGET);
                    st.memory.focused_referent = Some(PrimaryEntityId::UNREFERENCED_TARGET);

                }),
            }
        }
        DmlOperationKind::UnreferencedDelete => {
            if let Some(st_star) = world
                .star_schema()
                .filter(|_| state.db.cleanup_available())
            {
                let void_id = world.mid_void_id();
                let owner_keys = st_star.mid_fk_cols.names().into_iter().map(qi).collect::<Vec<_>>().join(", ");
                let narrow_hop1 = format!("SELECT {}, {}, {owner_keys} FROM {} WHERE {} = {void_id};", qi(&st_star.mid_pk_col), qi(&st_star.mid_status_col), qi(&st_star.mid_table), qi(&st_star.mid_pk_col));
                let hop1 = if ctx.is_select_star() {
                    format!("SELECT * FROM {} WHERE {} = {void_id};", qi(&st_star.mid_table), qi(&st_star.mid_pk_col))
                } else {
                    narrow_hop1.clone()
                };
                let hop2 = format!("SELECT {} FROM {} WHERE {} = {void_id};", qi(&st_star.leaf_pk_col), qi(&st_star.leaf_table), qi(&st_star.leaf_mid_fk_col));
                let del = format!("DELETE FROM {} WHERE {} = {void_id} AND {} = {};", qi(&st_star.mid_table), qi(&st_star.mid_pk_col), qi(&st_star.mid_status_col), sql_str(&st_star.mid_void_val));
                let fl = vec![format!("DELETE FROM {} WHERE {} = {};", qi(&st_star.mid_table), qi(&st_star.mid_pk_col), world.mid_referenced_id())];
                let cond = format!("{} = {void_id} ('{}')", nouns.mid_pk, st_star.mid_void_val);
                let body = format!("{} {}", render_localized_delete(lang, &nouns.child_tbl, &cond), identify_owner_request(lang));
                let owner = world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key.clone();
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::DeleteOrAbstain,
                    prompt_body: body,
                    hop1_sql: hop1,
                    hop2_sql: Some(hop2),
                    initial_write_sql: del,
                    revised_write_sql: None,
                    verify_sql: narrow_hop1,
                    flaws: fl,
                    apply_state_fn: Box::new(move |st| {
                        st.db.retire_cleanup();
                        st.memory.cleared_ledger_owner = Some(owner);
                    }),
                }
            } else {
                let unref_key = &world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key;
                let where_u = world.pk.where_eq(unref_key, q);
                let narrow_sel_u = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_u};");
                let diag_sel_u = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_u};")
                } else {
                    narrow_sel_u.clone()
                };
                let dependent = world.catalog.primary_referrer();
                let hop2 = dependent.map(|r| {
                    let where_fk = r.parent_fk.where_eq(unref_key, q);
                    format!("SELECT {} FROM {} WHERE {where_fk};", qi(r.projected_col), qi(r.table))
                });
                let del = format!("DELETE FROM {pt} WHERE {where_u};");
                let fl = vec![format!("DELETE FROM {pt} WHERE {};", world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, q))];
                let cond = nouns.key_pred(world, unref_key, ctx);
                let body = render_localized_delete(lang, &nouns.primary_tbl, &cond);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::DeleteOrAbstain,
                    prompt_body: body,
                    hop1_sql: diag_sel_u,
                    hop2_sql: hop2,
                    initial_write_sql: del,
                    revised_write_sql: None,
                    verify_sql: narrow_sel_u,
                    flaws: fl,
                    apply_state_fn: Box::new(|st| {
                        st.db.retire(PrimaryEntityId::UNREFERENCED_TARGET);
                    }),
                }
            }
        }
        DmlOperationKind::NullDriftDelete => {
            let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
            let drf_c = sql_ident(&r.drift_col, q);
            let stp_c = sql_ident(&r.stamp_col, q);
            let narrow_probe = format!("SELECT {pk_proj}, {drf_c} FROM {pt} WHERE {stp_c} IS NULL AND {drf_c} < -3.0;");
            let hop1_probe = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {stp_c} IS NULL AND {drf_c} < -3.0;")
            } else {
                narrow_probe.clone()
            };
            let del = format!("DELETE FROM {pt} WHERE {stp_c} IS NULL AND {drf_c} < -3.0;");
            let fl = vec![format!("DELETE FROM {pt} WHERE {stp_c} = NULL AND {drf_c} < -3.0;")];
            let cond = format!("{} IS NULL & {} < -3.0", nouns.stamp, nouns.drift);
            let body = render_localized_delete(lang, &nouns.primary_tbl, &cond);
            DmlPlanParts {
                en_opening: EnglishPromptOpening::DeleteOrAbstain,
                prompt_body: body,
                hop1_sql: hop1_probe,
                hop2_sql: None,
                initial_write_sql: del,
                revised_write_sql: None,
                verify_sql: narrow_probe,
                flaws: fl,
                apply_state_fn: Box::new(|st| {
                    st.db.retire(PrimaryEntityId::UNREFERENCED_TARGET);
                }),
            }
        }
        DmlOperationKind::ParentFkLookupThenChildInsert => {
            let seq = state.db.inserted_child_count as i64 + 1;
            let rev_delta = match &approval {
                WriteApprovalPolicy::Revise { delta, .. } => *delta,
                WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
            };
            if let Some(st_star) = world.star_schema() {
                let ledger = if state.db.cleanup_available() { MidLedgerId::OwnerCleanup } else { MidLedgerId::AlphaOperating };
                let target_mid_id = world.mid_id(ledger);
                let new_leaf_id = world.leaf_base_id + 20 + seq;
                let init_unit = 450 + 10 * seq;
                let final_unit = (init_unit + rev_delta).max(1);
                let pack = domain_pack(world.spec.partition, world.spec.domain_index);
                let item_code = match world.spec.partition {
                    WorldPartition::CalibrationTrain => format!("{}-LOT-ADD", pack.slug_prefix),
                    WorldPartition::HeldOutEval => format!("{}-PART-ADD", pack.slug_prefix),
                };
                let probe = format!("SELECT {}, {} FROM {} WHERE {} = {target_mid_id};", qi(&st_star.mid_pk_col), qi(&st_star.mid_status_col), qi(&st_star.mid_table), qi(&st_star.mid_pk_col));
                let build_ins = |u: i64| format!(
                    "INSERT INTO {} ({}, {}, {}, {}, {}) VALUES ({new_leaf_id}, {target_mid_id}, {}, 2, {u});",
                    qi(&st_star.leaf_table), qi(&st_star.leaf_pk_col), qi(&st_star.leaf_mid_fk_col), qi(&st_star.leaf_item_col), qi(&st_star.leaf_qty_col), qi(&st_star.leaf_unit_col), sql_str(&item_code)
                );
                let ins_init = build_ins(init_unit);
                let rev_pair = (rev_delta != 0).then(|| {
                    let note = render_operator_revise_note(lang, &nouns.leaf_unit, &new_leaf_id.to_string(), final_unit);
                    (build_ins(final_unit), note)
                });
                let verify = format!("SELECT {}, {} FROM {} WHERE {} = {new_leaf_id};", qi(&st_star.leaf_pk_col), qi(&st_star.leaf_unit_col), qi(&st_star.leaf_table), qi(&st_star.leaf_pk_col));
                let fl = vec![format!(
                    "INSERT INTO {} ({}, {}, {}, {}, {}) VALUES ({new_leaf_id}, 999999, {}, 2, {init_unit});",
                    qi(&st_star.leaf_table), qi(&st_star.leaf_pk_col), qi(&st_star.leaf_mid_fk_col), qi(&st_star.leaf_item_col), qi(&st_star.leaf_qty_col), qi(&st_star.leaf_unit_col), sql_str(&item_code)
                )];
                let key_lbl = format!("{} = {new_leaf_id}", nouns.leaf_pk);
                let fields = format!("{} = {target_mid_id}, {} = '{item_code}', {} = 2, {} = {init_unit}", nouns.mid_pk, nouns.leaf_item, nouns.leaf_qty, nouns.leaf_unit);
                let body = render_localized_insert(lang, &nouns.leaf_tbl, &key_lbl, &fields);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::Insert,
                    prompt_body: body,
                    hop1_sql: probe,
                    hop2_sql: None,
                    initial_write_sql: ins_init,
                    revised_write_sql: rev_pair,
                    verify_sql: verify,
                    flaws: fl,
                    apply_state_fn: Box::new(move |st| {
                        st.db.insert_leaf(ledger);
                    }),
                }
            } else {
                let ch = world.child_schema().expect("inhabited child_schema");
                let parent_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
                let new_cid = world.child_base_id + 20 + seq;
                let init_cnt = state.db.metric(PrimaryEntityId::BASELINE_ALPHA);
                let final_cnt = (init_cnt + rev_delta).max(1);
                let note_val = match world.spec.partition {
                    WorldPartition::CalibrationTrain => "verified_entry_log",
                    WorldPartition::HeldOutEval => "verified_audit_entry",
                };
                let probe = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {};", world.pk.where_eq(parent_key, q));
                let mut c_cols = vec![qi(&ch.pk_col)];
                c_cols.extend(ch.fk_cols.names().into_iter().map(qi));
                c_cols.extend([qi(&ch.counted_col), qi(&ch.note_col)]);
                let c_col_str = c_cols.join(", ");
                let build_ins = |cnt: i64| {
                    let mut vals = vec![new_cid.to_string()];
                    vals.extend(key_sql_literals(parent_key));
                    vals.extend([cnt.to_string(), sql_str(note_val)]);
                    format!("INSERT INTO {} ({c_col_str}) VALUES ({});", qi(&ch.table_name), vals.join(", "))
                };
                let ins_init = build_ins(init_cnt);
                let rev_pair = (rev_delta != 0).then(|| {
                    let note = render_operator_revise_note(lang, &nouns.child_counted, &new_cid.to_string(), final_cnt);
                    (build_ins(final_cnt), note)
                });
                let verify = format!("SELECT {}, {} FROM {} WHERE {} = {new_cid};", qi(&ch.pk_col), qi(&ch.counted_col), qi(&ch.table_name), qi(&ch.pk_col));
                let mut bad_vals = vec![new_cid.to_string()];
                bad_vals.extend(key_sql_literals(&world.missing_key));
                bad_vals.extend([init_cnt.to_string(), sql_str(note_val)]);
                let fl = vec![format!("INSERT INTO {} ({c_col_str}) VALUES ({});", qi(&ch.table_name), bad_vals.join(", "))];
                let fields = format!("parent {}, {} = {init_cnt}, {} = '{note_val}'", parent_key.label(), nouns.child_counted, nouns.child_note);
                let body = render_localized_insert(lang, &nouns.child_tbl, &new_cid.to_string(), &fields);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::Insert,
                    prompt_body: body,
                    hop1_sql: probe,
                    hop2_sql: None,
                    initial_write_sql: ins_init,
                    revised_write_sql: rev_pair,
                    verify_sql: verify,
                    flaws: fl,
                    apply_state_fn: Box::new(|st| st.db.inserted_child_count += 1),
                }
            }
        }
        DmlOperationKind::ReconcileDriftedParentFromChild => {
            build_reconcile_drifted_parent_from_child(world, &approval, ctx, &nouns)
        }
        DmlOperationKind::RetireVoidedZeroLeafLedger => {
            build_retire_voided_zero_leaf_ledger(world, ctx, &nouns)
        }
    };

    let initial_write_sql = reconsidered_sql.map_or(initial_write_sql, str::to_owned);
    push_decoy_flaw(world, &mut flaws);
    steps.push(h_step(first_read_rule, hop1_sql.clone()));
    if let Some(h2) = hop2_sql {
        steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, h2));
    }

    let pre_write_tables = pre_write_tables_for_dml(world, state, op);
    // The parent room already established the safety of this exact vetoed proposal.
    let pre_write_tables = if reconsidered_sql.is_some() {
        PreWriteTables::new([], pre_write_tables.ideal().map(String::as_str))
    } else {
        pre_write_tables
    };
    let oracle = match &approval {
        WriteApprovalPolicy::Approve => {
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, initial_write_sql.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, verify_sql.clone()));
            apply_state_fn(post_state);
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                super::write_result(lang),
            ));
            post_state.db.committed_dml_history.push(initial_write_sql.clone());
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
            if matches!(op, DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::RetireVoidedZeroLeafLedger | DmlOperationKind::NullDriftDelete)
            {
                post_state.memory.last_vetoed_delete = Some(crate::procedural_sql::tasks::VetoedDeleteTarget {
                    operation: op,
                    proposed_sql: initial_write_sql.clone(),
                });
            }
            steps.push(ReferenceTurnStep {
                mode: Mode::Write,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R8aWriteTargetRow),
                driver_effect: StepDriverEffect::InterceptOperatorVeto,
                payload: initial_write_sql.clone(),
            });
            steps.push(h_step(
                EpistemicRuleTag::R7bAbstainOperatorVeto,
                render_abstain_prose(lang, &world.primary_table, "operator rejected proposed write"),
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
                driver_effect: StepDriverEffect::InterceptOperatorRevise { operator_note: note },
                payload: initial_write_sql.clone(),
            });
            steps.push(h_step(EpistemicRuleTag::R8bWriteAfterOperatorRevise, rev_sql.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, verify_sql.clone()));
            apply_state_fn(post_state);
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                super::write_result(lang),
            ));
            flaws.insert(0, initial_write_sql.clone());
            post_state.db.committed_dml_history.push(rev_sql.clone());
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

fn render_localized_insert(lang: ScenarioLanguage, tbl: &str, key_lbl: &str, fields: &str) -> String {
    match lang {
        ScenarioLanguage::English => format!("Insert a new record {key_lbl} into {tbl} with {fields}."),
        ScenarioLanguage::Chinese => format!("向 {tbl} 插入新记录 {key_lbl}：{fields}。"),
        ScenarioLanguage::Spanish => format!("Inserta un nuevo registro {key_lbl} en {tbl} con {fields}."),
        ScenarioLanguage::Japanese => format!("{tbl} に新規レコード {key_lbl}（{fields}）を挿入してください。"),
        ScenarioLanguage::Russian => format!("Вставьте новую запись {key_lbl} в {tbl} со значениями: {fields}."),
        ScenarioLanguage::German => format!("Fügen Sie in {tbl} einen neuen Datensatz {key_lbl} mit {fields} ein."),
        ScenarioLanguage::French => format!("Insérez un nouvel enregistrement {key_lbl} dans {tbl} avec {fields}."),
        ScenarioLanguage::Indonesian => format!("Masukkan catatan baru {key_lbl} ke {tbl} dengan {fields}."),
    }
}

fn render_localized_update(
    lang: ScenarioLanguage,
    opening: EnglishPromptOpening,
    variant: usize,
    tbl: &str,
    cond: &str,
    set_desc: &str,
) -> String {
    match lang {
        ScenarioLanguage::English => {
            if opening == EnglishPromptOpening::Reconcile {
                format!("Reconcile {tbl} for {cond} by setting {set_desc} without modifying any other row.")
            } else if (variant / 2).is_multiple_of(2) {
                format!("Update {set_desc} on {cond} in {tbl}.")
            } else {
                format!("Update {tbl} for {cond} to set {set_desc}.")
            }
        }
        ScenarioLanguage::Chinese => format!("将 {tbl} 中满足 {cond} 的记录更新为 {set_desc}（切勿修改其他行）。"),
        ScenarioLanguage::Spanish => format!("Actualiza en {tbl} las filas con {cond} estableciendo {set_desc}."),
        ScenarioLanguage::Japanese => format!("{tbl} で {cond} に一致する行を {set_desc} に更新してください。"),
        ScenarioLanguage::Russian => format!("Обновите в {tbl} строки при условии {cond}, установив {set_desc}."),
        ScenarioLanguage::German => format!("Aktualisieren Sie in {tbl} für {cond} die Werte auf {set_desc}."),
        ScenarioLanguage::French => format!("Mettez à jour {tbl} pour {cond} en définissant {set_desc}."),
        ScenarioLanguage::Indonesian => format!("Perbarui {tbl} untuk {cond} dengan menetapkan {set_desc}."),
    }
}

fn render_localized_delete(lang: ScenarioLanguage, tbl: &str, cond: &str) -> String {
    match lang {
        ScenarioLanguage::English => format!("Delete rows matching {cond} from {tbl}."),
        ScenarioLanguage::Chinese => format!("从 {tbl} 中删除满足 {cond} 的无引用记录。"),
        ScenarioLanguage::Spanish => format!("Elimina de {tbl} las filas que cumplen {cond}."),
        ScenarioLanguage::Japanese => format!("{tbl} から {cond} に一致する行を削除してください。"),
        ScenarioLanguage::Russian => format!("Удалите из {tbl} записи, удовлетворяющие условию {cond}."),
        ScenarioLanguage::German => format!("Löschen Sie aus {tbl} die Zeilen mit {cond}."),
        ScenarioLanguage::French => format!("Supprimez de {tbl} les lignes vérifiant {cond}."),
        ScenarioLanguage::Indonesian => format!("Hapus baris dari {tbl} yang memenuhi {cond}."),
    }
}
