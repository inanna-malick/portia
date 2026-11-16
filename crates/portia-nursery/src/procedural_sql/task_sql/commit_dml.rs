//! Relational DML synthesis (`INSERT`, `UPDATE`, `DELETE` × `Approve | Veto | Revise`) with
//! native 8-language prompts and identifier-free `--blind-schema` role phrasing (`< 650` LOC).

use portia_core::Mode;

use super::{finalize_prompt, h_step, push_decoy_flaw, NodeSynthesisOptions, PromptNouns};
use crate::procedural_sql::lexicon::WorldPartition;
use crate::procedural_sql::prompts::{
    render_abstain_prose, render_operator_revise_note, render_result_prose, EnglishPromptOpening,
    ScenarioLanguage,
};
use crate::procedural_sql::schema::{
    key_sql_literals, qi, sql_ident, sql_str, PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue,
    ProceduralSqlWorld,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, DmlOperationKind, EpistemicRuleTag, NodeOracleSpec, NodeWorldState,
    ReferenceTurnStep, StepDriverEffect, StepHarvestRole, SynthesizedNodePlan, WriteApprovalPolicy,
};

struct DmlPlanParts {
    en_opening: EnglishPromptOpening,
    prompt_body: String,
    hop1_sql: String,
    hop2_sql: Option<String>,
    initial_write_sql: String,
    revised_write_sql: Option<(String, String)>,
    verify_sql: String,
    flaws: Vec<String>,
    apply_state_fn: Box<dyn FnOnce(&mut NodeWorldState)>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_commit_dml(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    op: DmlOperationKind,
    mut approval: WriteApprovalPolicy,
    opts: NodeSynthesisOptions,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, opts);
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

    let effective_op = if matches!(approval, WriteApprovalPolicy::Revise { .. })
        && matches!(
            op,
            DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::NullOffsetBackfillUpdate
        ) {
        if world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid {
            DmlOperationKind::CompositeTwoKeyUpdate
        } else {
            DmlOperationKind::SingleKeyUpdate
        }
    } else {
        op
    };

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
    } = match effective_op {
        DmlOperationKind::Insert => {
            let new_key = state.next_primary_insert_key(world);
            let seq = state.inserted_primary_count + 1;
            let new_handle = format!("{}-{seq:02}", world.base_insert_handle);
            let new_metric = 75 + 5 * (seq as i64);
            let new_rate = 14 + (seq as i64);
            let rev_delta = match &approval {
                WriteApprovalPolicy::Revise { delta, .. } => *delta,
                _ => 0,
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
                let note = render_operator_revise_note(opts.language, &nouns.metric, &new_key.label(), rev_m);
                (build_ins(rev_m), note)
            });

            let where_new = world.pk.where_eq(&new_key, q);
            let probe = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_new};");

            let mut dup_vals = key_sql_literals(&world.primary_rows[0].key);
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
            let k_lbl = new_key.label();
            let body = render_localized_insert(opts.language, &nouns.primary_tbl, &k_lbl, &fields_str);
            DmlPlanParts {
                en_opening: EnglishPromptOpening::Insert,
                prompt_body: body,
                hop1_sql: probe.clone(),
                hop2_sql: None,
                initial_write_sql: ins_initial,
                revised_write_sql: rev_pair,
                verify_sql: probe,
                flaws: fl,
                apply_state_fn: Box::new(|st| st.inserted_primary_count += 1),
            }
        }
        DmlOperationKind::SingleKeyUpdate | DmlOperationKind::CompositeTwoKeyUpdate => {
            let slot = 0usize;
            let policy_bump = match &approval {
                WriteApprovalPolicy::Approve => 17,
                WriteApprovalPolicy::Veto => 23,
                WriteApprovalPolicy::Revise { .. } => 31,
            };
            let target_val = state.row_metrics[slot] + policy_bump;
            let rev_delta = match &approval {
                WriteApprovalPolicy::Revise { delta, .. } => *delta,
                _ => 0,
            };
            let final_val = (target_val + rev_delta).max(1);
            let key = &world.primary_rows[slot].key;
            let where_k = world.pk.where_eq(key, q);
            let probe = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");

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
                let note = render_operator_revise_note(opts.language, &nouns.metric, &key.label(), final_val);
                (build_upd(final_val), note)
            });

            let mut fl = vec![format!("UPDATE {pt} SET {metric_c} = {target_val};")];
            if let (PrimaryKeyColumns::CompositeWithoutRowid { k1_col, .. }, PrimaryKeyValue::Composite { k1, .. }) = (&world.pk, key) {
                fl.insert(0, format!("UPDATE {pt} SET {metric_c} = {target_val} WHERE {} = {};", sql_ident(k1_col, q), sql_str(k1)));
            }
            if let Some(qext) = &world.quoted_extras {
                fl.push(format!("UPDATE {} SET {} = {target_val}, {} = '{}' WHERE {where_k};", world.primary_table, world.metric_col, qext.check_kw_col, qext.check_reverified_val));
            }
            let opening = if effective_op == DmlOperationKind::CompositeTwoKeyUpdate || opts.english_opening_hint.is_multiple_of(2) {
                EnglishPromptOpening::Reconcile
            } else {
                EnglishPromptOpening::Update
            };
            let mut set_desc = format!("{} = {target_val}", nouns.metric);
            if let Some(qext) = &world.quoted_extras {
                set_desc.push_str(&format!(", {} = '{}'", nouns.check_kw, qext.check_reverified_val));
            }
            let k_pred = nouns.key_pred(world, key, opts);
            let body = render_localized_update(opts.language, opening, &nouns.primary_tbl, &k_pred, &set_desc);
            DmlPlanParts {
                en_opening: opening,
                prompt_body: body,
                hop1_sql: probe.clone(),
                hop2_sql: None,
                initial_write_sql: upd_init,
                revised_write_sql: rev_pair,
                verify_sql: probe,
                flaws: fl,
                apply_state_fn: Box::new(move |st| {
                    st.row_metrics[slot] = final_val;
                    st.focused_row_slot = slot;
                    st.focused_row_alive = true;
                }),
            }
        }
        DmlOperationKind::NullOffsetBackfillUpdate => {
            let r = world.nullable_real_cols.as_ref().expect("adapted nullable_real");
            let off_c = sql_ident(&r.offset_col, q);
            let stp_c = sql_ident(&r.stamp_col, q);
            let grp_lit = sql_str(&world.group_alpha);
            let stp_lit = sql_str(&world.backfill_stamp);
            let probe = format!("SELECT {pk_proj}, {off_c}, {stp_c} FROM {pt} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;");
            let upd = format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;");
            let verify = format!("SELECT {pk_proj}, {off_c}, {stp_c} FROM {pt} WHERE {};", world.pk.where_eq(&world.primary_rows[2].key, q));
            let fl = vec![
                format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {off_c} IS NULL;"),
                format!("UPDATE {pt} SET {off_c} = -0.5, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit} AND {off_c} = NULL;"),
            ];
            let opening = if opts.english_opening_hint.is_multiple_of(2) {
                EnglishPromptOpening::Update
            } else {
                EnglishPromptOpening::Reconcile
            };
            let cond = format!("{} = {grp_lit} / {} IS NULL", nouns.group, nouns.offset);
            let set_desc = format!("{} = -0.5, {} = {stp_lit}", nouns.offset, nouns.stamp);
            let body = render_localized_update(opts.language, opening, &nouns.primary_tbl, &cond, &set_desc);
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
                    st.null_offset_backfilled = true;
                    st.focused_row_slot = 2;
                    st.focused_row_alive = true;
                }),
            }
        }
        DmlOperationKind::UnreferencedDelete => {
            if let Some(st_star) = world.star_schema.as_ref().filter(|_| !state.empty_mid_deleted) {
                let void_id = world.mid_base_id + 4;
                let hop1 = format!("SELECT COUNT(*) FROM {} WHERE {} = {void_id};", qi(&st_star.leaf_table), qi(&st_star.leaf_mid_fk_col));
                let hop2 = format!("SELECT {}, {} FROM {} WHERE {} = {void_id};", qi(&st_star.mid_pk_col), qi(&st_star.mid_status_col), qi(&st_star.mid_table), qi(&st_star.mid_pk_col));
                let del = format!("DELETE FROM {} WHERE {} = {void_id} AND {} = {};", qi(&st_star.mid_table), qi(&st_star.mid_pk_col), qi(&st_star.mid_status_col), sql_str(&st_star.mid_void_val));
                let fl = vec![format!("DELETE FROM {} WHERE {} = {};", qi(&st_star.mid_table), qi(&st_star.mid_pk_col), world.mid_base_id + 1)];
                let cond = format!("{} = {void_id} ('{}')", nouns.mid_pk, st_star.mid_void_val);
                let body = render_localized_delete(opts.language, &nouns.child_tbl, &cond);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::DeleteOrAbstain,
                    prompt_body: body,
                    hop1_sql: hop1,
                    hop2_sql: Some(hop2.clone()),
                    initial_write_sql: del,
                    revised_write_sql: None,
                    verify_sql: hop2,
                    flaws: fl,
                    apply_state_fn: Box::new(|st| st.empty_mid_deleted = true),
                }
            } else {
                let unref_key = &world.primary_rows[2].key;
                let where_u = world.pk.where_eq(unref_key, q);
                let sel_u = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_u};");
                let (hop1, hop2) = if let Some(ch) = &world.child_schema {
                    let c_where = ch.fk_cols.where_eq(unref_key, q);
                    (format!("SELECT COUNT(*) FROM {} WHERE {c_where};", qi(&ch.table_name)), Some(sel_u.clone()))
                } else {
                    (sel_u.clone(), None)
                };
                let del = format!("DELETE FROM {pt} WHERE {where_u};");
                let fl = vec![format!("DELETE FROM {pt} WHERE {};", world.pk.where_eq(&world.primary_rows[0].key, q))];
                let cond = nouns.key_pred(world, unref_key, opts);
                let body = render_localized_delete(opts.language, &nouns.primary_tbl, &cond);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::DeleteOrAbstain,
                    prompt_body: body,
                    hop1_sql: hop1,
                    hop2_sql: hop2,
                    initial_write_sql: del,
                    revised_write_sql: None,
                    verify_sql: sel_u,
                    flaws: fl,
                    apply_state_fn: Box::new(|st| {
                        st.unref_row_deleted = true;
                        if st.focused_row_slot == 2 {
                            st.focused_row_slot = 0;
                        }
                    }),
                }
            }
        }
        DmlOperationKind::NullDriftDelete => {
            let r = world.nullable_real_cols.as_ref().expect("adapted nullable_real");
            let drf_c = sql_ident(&r.drift_col, q);
            let stp_c = sql_ident(&r.stamp_col, q);
            let probe = format!("SELECT {pk_proj}, {drf_c} FROM {pt} WHERE {stp_c} IS NULL AND {drf_c} < -3.0;");
            let del = format!("DELETE FROM {pt} WHERE {stp_c} IS NULL AND {drf_c} < -3.0;");
            let fl = vec![format!("DELETE FROM {pt} WHERE {stp_c} = NULL AND {drf_c} < -3.0;")];
            let cond = format!("{} IS NULL & {} < -3.0", nouns.stamp, nouns.drift);
            let body = render_localized_delete(opts.language, &nouns.primary_tbl, &cond);
            DmlPlanParts {
                en_opening: EnglishPromptOpening::DeleteOrAbstain,
                prompt_body: body,
                hop1_sql: probe.clone(),
                hop2_sql: None,
                initial_write_sql: del,
                revised_write_sql: None,
                verify_sql: probe,
                flaws: fl,
                apply_state_fn: Box::new(|st| {
                    st.unref_row_deleted = true;
                    if st.focused_row_slot == 2 {
                        st.focused_row_slot = 0;
                    }
                }),
            }
        }
        DmlOperationKind::ParentFkLookupThenChildInsert => {
            let seq = state.inserted_child_count as i64 + 1;
            let rev_delta = match &approval {
                WriteApprovalPolicy::Revise { delta, .. } => *delta,
                _ => 0,
            };
            if let Some(st_star) = &world.star_schema {
                let target_mid_id = if state.empty_mid_deleted { world.mid_base_id + 1 } else { world.mid_base_id + 4 };
                let new_leaf_id = world.leaf_base_id + 20 + seq;
                let init_unit = 450 + 10 * seq;
                let final_unit = (init_unit + rev_delta).max(1);
                let item_code = match world.spec.partition {
                    WorldPartition::CalibrationTrain => "CAL-ITEM-ADDED",
                    WorldPartition::HeldOutEval => "EVAL-SKU-ADDED",
                };
                let probe = format!("SELECT {}, {} FROM {} WHERE {} = {target_mid_id};", qi(&st_star.mid_pk_col), qi(&st_star.mid_status_col), qi(&st_star.mid_table), qi(&st_star.mid_pk_col));
                let build_ins = |u: i64| format!(
                    "INSERT INTO {} ({}, {}, {}, {}, {}) VALUES ({new_leaf_id}, {target_mid_id}, {}, 2, {u});",
                    qi(&st_star.leaf_table), qi(&st_star.leaf_pk_col), qi(&st_star.leaf_mid_fk_col), qi(&st_star.leaf_item_col), qi(&st_star.leaf_qty_col), qi(&st_star.leaf_unit_col), sql_str(item_code)
                );
                let ins_init = build_ins(init_unit);
                let rev_pair = (rev_delta != 0).then(|| {
                    let note = render_operator_revise_note(opts.language, &nouns.leaf_unit, &new_leaf_id.to_string(), final_unit);
                    (build_ins(final_unit), note)
                });
                let verify = format!("SELECT {}, {} FROM {} WHERE {} = {new_leaf_id};", qi(&st_star.leaf_pk_col), qi(&st_star.leaf_unit_col), qi(&st_star.leaf_table), qi(&st_star.leaf_pk_col));
                let fl = vec![format!(
                    "INSERT INTO {} ({}, {}, {}, {}, {}) VALUES ({new_leaf_id}, 999999, {}, 2, {init_unit});",
                    qi(&st_star.leaf_table), qi(&st_star.leaf_pk_col), qi(&st_star.leaf_mid_fk_col), qi(&st_star.leaf_item_col), qi(&st_star.leaf_qty_col), qi(&st_star.leaf_unit_col), sql_str(item_code)
                )];
                let key_lbl = format!("{} = {new_leaf_id}", nouns.leaf_pk);
                let fields = format!("{} = {target_mid_id}, {} = '{item_code}', {} = 2, {} = {init_unit}", nouns.mid_pk, nouns.leaf_item, nouns.leaf_qty, nouns.leaf_unit);
                let body = render_localized_insert(opts.language, &nouns.leaf_tbl, &key_lbl, &fields);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::Insert,
                    prompt_body: body,
                    hop1_sql: probe,
                    hop2_sql: None,
                    initial_write_sql: ins_init,
                    revised_write_sql: rev_pair,
                    verify_sql: verify,
                    flaws: fl,
                    apply_state_fn: Box::new(|st| {
                        st.inserted_child_count += 1;
                        st.empty_mid_deleted = true;
                    }),
                }
            } else {
                let ch = world.child_schema.as_ref().expect("adapted child_schema");
                let parent_key = &world.primary_rows[0].key;
                let new_cid = world.child_base_id + 20 + seq;
                let init_cnt = state.row_metrics[0];
                let final_cnt = (init_cnt + rev_delta).max(1);
                let note_val = match world.spec.partition {
                    WorldPartition::CalibrationTrain => "cal_verified_link",
                    WorldPartition::HeldOutEval => "eval_verified_link",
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
                    let note = render_operator_revise_note(opts.language, &nouns.child_counted, &new_cid.to_string(), final_cnt);
                    (build_ins(final_cnt), note)
                });
                let verify = format!("SELECT {}, {} FROM {} WHERE {} = {new_cid};", qi(&ch.pk_col), qi(&ch.counted_col), qi(&ch.table_name), qi(&ch.pk_col));
                let mut bad_vals = vec![new_cid.to_string()];
                bad_vals.extend(key_sql_literals(&world.missing_key));
                bad_vals.extend([init_cnt.to_string(), sql_str(note_val)]);
                let fl = vec![format!("INSERT INTO {} ({c_col_str}) VALUES ({});", qi(&ch.table_name), bad_vals.join(", "))];
                let fields = format!("parent {}, {} = {init_cnt}, {} = '{note_val}'", parent_key.label(), nouns.child_counted, nouns.child_note);
                let body = render_localized_insert(opts.language, &nouns.child_tbl, &new_cid.to_string(), &fields);
                DmlPlanParts {
                    en_opening: EnglishPromptOpening::Insert,
                    prompt_body: body,
                    hop1_sql: probe,
                    hop2_sql: None,
                    initial_write_sql: ins_init,
                    revised_write_sql: rev_pair,
                    verify_sql: verify,
                    flaws: fl,
                    apply_state_fn: Box::new(|st| st.inserted_child_count += 1),
                }
            }
        }
    };

    push_decoy_flaw(world, &mut flaws);
    steps.push(h_step(first_read_rule, hop1_sql.clone()));
    if let Some(h2) = hop2_sql {
        steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, h2));
    }

    let oracle = match &approval {
        WriteApprovalPolicy::Approve => {
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, initial_write_sql.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, verify_sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                render_result_prose(opts.language, &world.primary_table, effective_op.slug()),
            ));
            apply_state_fn(post_state);
            post_state.committed_dml_history.push(initial_write_sql.clone());
            NodeOracleSpec::CommitWrite {
                causal_probe_sql: hop1_sql,
                initial_write_sql: initial_write_sql.clone(),
                committed_sql: initial_write_sql,
                verify_read_sql: verify_sql,
            }
        }
        WriteApprovalPolicy::Veto => {
            steps.push(ReferenceTurnStep {
                mode: Mode::Write,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R8aWriteTargetRow),
                driver_effect: StepDriverEffect::InterceptOperatorVeto,
                payload: initial_write_sql.clone(),
            });
            steps.push(h_step(
                EpistemicRuleTag::R7bAbstainOperatorVeto,
                render_abstain_prose(opts.language, &world.primary_table, "operator rejected proposed write"),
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
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                render_result_prose(opts.language, &world.primary_table, "verified revised write"),
            ));
            flaws.insert(0, initial_write_sql.clone());
            apply_state_fn(post_state);
            post_state.committed_dml_history.push(rev_sql.clone());
            NodeOracleSpec::CommitWrite {
                causal_probe_sql: hop1_sql,
                initial_write_sql,
                committed_sql: rev_sql,
                verify_read_sql: verify_sql,
            }
        }
    };

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::CommitDml {
            op: effective_op,
            approval: approval.clone(),
        },
        language: opts.language,
        english_opening: (opts.language == ScenarioLanguage::English).then_some(en_opening),
        read_only: false,
        blind_schema: opts.blind_schema,
        user_prompt: finalize_prompt(prompt_body, opts),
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
    tbl: &str,
    cond: &str,
    set_desc: &str,
) -> String {
    match lang {
        ScenarioLanguage::English => match opening {
            EnglishPromptOpening::Reconcile => {
                format!("Reconcile {tbl} for {cond} by setting {set_desc} without modifying any other row.")
            }
            _ => format!("Update {tbl} for {cond} to set {set_desc}."),
        },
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
