//! Batch backfill, unreferenced/null-drift deletes, `ParentFkLookupThenChildInsert`
//! (withholding parent FK & parent metric!), and cardinality-aware 8-language DML formatters.

use super::detective::identify_owner_request;
use super::DmlPlanParts;
use crate::procedural_sql::lexicon::domain_pack;
use crate::procedural_sql::prompts::{
    render_operator_revise_note, EnglishPromptOpening, ScenarioLanguage,
};
use crate::procedural_sql::schema::{
    format_real_sql, key_sql_literals, qi, sql_ident, sql_str, MidLedgerId, ProceduralSqlWorld,
};
use crate::procedural_sql::task_sql::live_state::LiveWorldState;
use crate::procedural_sql::task_sql::nouns::{localized_and, localized_is_null_clause, PromptNouns};
use crate::procedural_sql::task_sql::TurnSynthCtx;
use crate::procedural_sql::tasks::{PrimaryEntityId, VetoedDeleteSpec, WriteApprovalPolicy};

pub(super) fn build_null_offset_backfill(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
    let pt = sql_ident(&world.primary_table, q);
    let group_c = sql_ident(&world.group_col, q);
    let off_c = sql_ident(&r.offset_col, q);
    let stp_c = sql_ident(&r.stamp_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let grp_lit = sql_str(&world.group_alpha);
    let stp_lit = sql_str(&world.backfill_stamp);
    let fill_s = format_real_sql(world.backfill_offset_val());
    let probe = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;")
    } else {
        format!(
            "SELECT {pk_proj}, {off_c}, {stp_c} FROM {pt} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;"
        )
    };
    let upd = format!(
        "UPDATE {pt} SET {off_c} = {fill_s}, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit} AND {off_c} IS NULL;"
    );
    let verify = format!(
        "SELECT {pk_proj}, {off_c}, {stp_c} FROM {pt} WHERE {group_c} = {grp_lit} ORDER BY {pk_proj} ASC LIMIT 10;"
    );
    let mut fl = vec![
        format!(
            "UPDATE {pt} SET {off_c} = {fill_s}, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit};"
        ),
        format!(
            "UPDATE {pt} SET {off_c} = {fill_s}, {stp_c} = {stp_lit} WHERE {group_c} = {grp_lit} AND {off_c} = NULL;"
        ),
    ];
    if live.has_null_offset_outside_group(&world.group_alpha) {
        fl.push(format!(
            "UPDATE {pt} SET {off_c} = {fill_s}, {stp_c} = {stp_lit} WHERE {off_c} IS NULL;"
        ));
    }
    let opening = if ctx.opening_slot().is_multiple_of(2) {
        EnglishPromptOpening::Update
    } else {
        EnglishPromptOpening::Reconcile
    };
    let cond = format!(
        "{} = {grp_lit} {} {}",
        nouns.group,
        localized_and(lang),
        localized_is_null_clause(lang, &nouns.offset),
    );
    let set_desc = format!("{} = {fill_s}, {} = {stp_lit}", nouns.offset, nouns.stamp);
    let body = render_localized_update(
        lang,
        opening,
        ctx.opening_slot(),
        &nouns.primary_tbl,
        &cond,
        &set_desc,
        true,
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
        // Batch `AllMatchingRows` update: never pin a single `focused_referent`!
        focused: None,
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}

pub(super) fn build_unreferenced_delete(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    star_cleanup: bool,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let q = world.spec.quoting;
    if let Some(st_star) = world.star_schema().filter(|_| star_cleanup) {
        let void_id = world.mid_void_id();
        let owner_keys = st_star
            .mid_fk_cols
            .names()
            .into_iter()
            .map(qi)
            .collect::<Vec<_>>()
            .join(", ");
        let narrow_hop1 = format!(
            "SELECT {}, {}, {owner_keys} FROM {} WHERE {} = {void_id};",
            qi(&st_star.mid_pk_col),
            qi(&st_star.mid_status_col),
            qi(&st_star.mid_table),
            qi(&st_star.mid_pk_col)
        );
        let hop1 = if ctx.is_select_star() {
            format!(
                "SELECT * FROM {} WHERE {} = {void_id};",
                qi(&st_star.mid_table),
                qi(&st_star.mid_pk_col)
            )
        } else {
            narrow_hop1.clone()
        };
        let hop2 = format!(
            "SELECT {} FROM {} WHERE {} = {void_id};",
            qi(&st_star.leaf_pk_col),
            qi(&st_star.leaf_table),
            qi(&st_star.leaf_mid_fk_col)
        );
        let del = format!(
            "DELETE FROM {} WHERE {} = {void_id} AND {} = {};",
            qi(&st_star.mid_table),
            qi(&st_star.mid_pk_col),
            qi(&st_star.mid_status_col),
            sql_str(&st_star.mid_void_val)
        );
        let fl = vec![format!(
            "DELETE FROM {} WHERE {} = {};",
            qi(&st_star.mid_table),
            qi(&st_star.mid_pk_col),
            world.mid_referenced_id()
        )];
        let cond = format!("{} = {void_id} ('{}')", nouns.mid_pk, st_star.mid_void_val);
        let body = format!(
            "{} {}",
            render_localized_delete(lang, &nouns.child_tbl, &cond, true),
            identify_owner_request(lang)
        );
        let owner = world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key.clone();
        return DmlPlanParts {
            en_opening: EnglishPromptOpening::DeleteOrAbstain,
            prompt_body: body,
            hop1_sql: hop1,
            hop2_sql: Some(hop2),
            initial_write_sql: del,
            revised_write_sql: None,
            verify_sql: narrow_hop1,
            flaws: fl,
            focused: None,
            cleared_ledger_owner: Some(owner),
            vetoed_delete_spec: Some(VetoedDeleteSpec::VoidedZeroLeafLedger { mid_id: void_id }),
        };
    }

    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let target = live.select_unreferenced_target(world, ctx);
    let where_u = world.pk.where_eq(&target.key, q);
    let narrow_sel_u = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_u};");
    let diag_sel_u = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {where_u};")
    } else {
        narrow_sel_u.clone()
    };
    let dependent = world.catalog.primary_referrer();
    let hop2 = dependent.map(|r| {
        let where_fk = r.parent_fk.where_eq(&target.key, q);
        format!("SELECT {} FROM {} WHERE {where_fk};", qi(r.projected_col), qi(r.table))
    });
    let del = format!("DELETE FROM {pt} WHERE {where_u};");
    let alt_key = live.alternative_key(world, &target.key);
    let fl = vec![format!(
        "DELETE FROM {pt} WHERE {};",
        world.pk.where_eq(&alt_key, q)
    )];
    let cond = nouns.key_pred(world, &target.key, ctx);
    let body = render_localized_delete(lang, &nouns.primary_tbl, &cond, true);
    DmlPlanParts {
        en_opening: EnglishPromptOpening::DeleteOrAbstain,
        prompt_body: body,
        hop1_sql: diag_sel_u,
        hop2_sql: hop2,
        initial_write_sql: del,
        revised_write_sql: None,
        verify_sql: narrow_sel_u,
        flaws: fl,
        focused: None,
        cleared_ledger_owner: None,
        vetoed_delete_spec: Some(VetoedDeleteSpec::PrimaryUnreferenced {
            target_key: target.key,
        }),
    }
}

pub(super) fn build_null_drift_delete(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let r = world.nullable_real_cols.as_ref().expect("inhabited nullable_real");
    let pt = sql_ident(&world.primary_table, q);
    let off_c = sql_ident(&r.offset_col, q);
    let drf_c = sql_ident(&r.drift_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let cutoff_s = format_real_sql(world.null_drift_cutoff());
    let narrow_probe = format!(
        "SELECT {pk_proj}, {drf_c} FROM {pt} WHERE {off_c} IS NULL AND {drf_c} < {cutoff_s};"
    );
    let hop1_probe = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {off_c} IS NULL AND {drf_c} < {cutoff_s};")
    } else {
        narrow_probe.clone()
    };
    let del = format!("DELETE FROM {pt} WHERE {off_c} IS NULL AND {drf_c} < {cutoff_s};");
    let fl = vec![
        format!("DELETE FROM {pt} WHERE {off_c} = NULL AND {drf_c} < {cutoff_s};"),
        format!("DELETE FROM {pt} WHERE {off_c} IS NULL;"),
    ];
    let cond = format!(
        "{} {} {} < {cutoff_s}",
        localized_is_null_clause(lang, &nouns.offset),
        localized_and(lang),
        nouns.drift
    );
    let body = render_localized_delete(lang, &nouns.primary_tbl, &cond, false);
    DmlPlanParts {
        en_opening: EnglishPromptOpening::DeleteOrAbstain,
        prompt_body: body,
        hop1_sql: hop1_probe,
        hop2_sql: None,
        initial_write_sql: del,
        revised_write_sql: None,
        verify_sql: narrow_probe,
        flaws: fl,
        focused: None,
        cleared_ledger_owner: None,
        vetoed_delete_spec: Some(VetoedDeleteSpec::NullDriftBatch),
    }
}

pub(super) fn build_parent_fk_lookup_child_insert(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    star_cleanup: bool,
    approval: &WriteApprovalPolicy,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let li = lang.index();
    let q = world.spec.quoting;
    let rev_delta = match approval {
        WriteApprovalPolicy::Revise { delta, .. } => *delta,
        WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
    };

    if let Some(st_star) = world.star_schema() {
        let ledger = if star_cleanup {
            MidLedgerId::OwnerCleanup
        } else {
            MidLedgerId::AlphaOperating
        };
        let target_mid_id = world.mid_id(ledger);
        let (mid_status_val, mid_date) = world.mid_status_and_stamp(ledger);
        let (new_leaf_id, seq) = live.next_leaf_insert_id(world);
        let init_unit = 420 + 15 * seq;
        let final_unit = (init_unit + rev_delta).max(1);
        let item_code = world.leaf_item_codes()[3].clone();
        let probe = format!(
            "SELECT {}, {}, {} FROM {} WHERE {} = {} AND {} = {};",
            qi(&st_star.mid_pk_col),
            qi(&st_star.mid_status_col),
            qi(&st_star.mid_stamp_col),
            qi(&st_star.mid_table),
            qi(&st_star.mid_status_col),
            sql_str(mid_status_val),
            qi(&st_star.mid_stamp_col),
            sql_str(&mid_date),
        );
        let build_ins = |u: i64| {
            format!(
                "INSERT INTO {} ({}, {}, {}, {}, {}) VALUES ({new_leaf_id}, {target_mid_id}, {}, 2, {u});",
                qi(&st_star.leaf_table),
                qi(&st_star.leaf_pk_col),
                qi(&st_star.leaf_mid_fk_col),
                qi(&st_star.leaf_item_col),
                qi(&st_star.leaf_qty_col),
                qi(&st_star.leaf_unit_col),
                sql_str(&item_code)
            )
        };
        let ins_init = build_ins(init_unit);
        let rev_pair = (rev_delta != 0).then(|| {
            let note = render_operator_revise_note(
                ctx.channel(),
                lang,
                &nouns.leaf_unit,
                &new_leaf_id.to_string(),
                final_unit,
            );
            (build_ins(final_unit), note)
        });
        let verify = format!(
            "SELECT {}, {} FROM {} WHERE {} = {new_leaf_id};",
            qi(&st_star.leaf_pk_col),
            qi(&st_star.leaf_unit_col),
            qi(&st_star.leaf_table),
            qi(&st_star.leaf_pk_col)
        );
        let fl = vec![format!(
            "INSERT INTO {} ({}, {}, {}, {}, {}) VALUES ({new_leaf_id}, 999999, {}, 2, {init_unit});",
            qi(&st_star.leaf_table),
            qi(&st_star.leaf_pk_col),
            qi(&st_star.leaf_mid_fk_col),
            qi(&st_star.leaf_item_col),
            qi(&st_star.leaf_qty_col),
            qi(&st_star.leaf_unit_col),
            sql_str(&item_code)
        )];
        let (lt, mt, lpk, ms, md, li_n, lq_n, lu_n) = (
            &nouns.leaf_tbl_acc,
            &nouns.child_tbl,
            &nouns.leaf_pk,
            &nouns.mid_status,
            &nouns.mid_stamp,
            &nouns.leaf_item,
            &nouns.leaf_qty,
            &nouns.leaf_unit,
        );
        let body = [
            format!("Insert a new record into {lt} ({lpk} = {new_leaf_id}, {li_n} = '{item_code}', {lq_n} = 2, {lu_n} = {init_unit}) linked to the parent record in {mt} with {ms} = '{mid_status_val}' and {md} = '{mid_date}'."),
            format!("在 {mt} 中查找 {ms} = '{mid_status_val}' 且 {md} = '{mid_date}' 的上级单据，然后向 {lt} 插入关联记录（{lpk} = {new_leaf_id}，{li_n} = '{item_code}'，{lq_n} = 2，{lu_n} = {init_unit}）。"),
            format!("Inserta un nuevo registro en {lt} ({lpk} = {new_leaf_id}, {li_n} = '{item_code}', {lq_n} = 2, {lu_n} = {init_unit}) vinculado al padre de {mt} con {ms} = '{mid_status_val}' y {md} = '{mid_date}'."),
            format!("{mt} で {ms} = '{mid_status_val}' かつ {md} = '{mid_date}' の親レコードを特定し、それに紐づく新規行（{lpk} = {new_leaf_id}、{li_n} = '{item_code}'、{lq_n} = 2、{lu_n} = {init_unit}）を {lt} に挿入してください。"),
            format!("Найдите в {mt} родительскую запись со значениями {ms} = '{mid_status_val}' и {md} = '{mid_date}', и вставьте в {lt} связанную строку ({lpk} = {new_leaf_id}, {li_n} = '{item_code}', {lq_n} = 2, {lu_n} = {init_unit})."),
            format!("Fügen Sie in {lt} einen neuen Eintrag ({lpk} = {new_leaf_id}, {li_n} = '{item_code}', {lq_n} = 2, {lu_n} = {init_unit}) ein, verknüpft mit dem Eintrag in {mt} mit {ms} = '{mid_status_val}' und {md} = '{mid_date}'."),
            format!("Insérez un nouvel enregistrement dans {lt} ({lpk} = {new_leaf_id}, {li_n} = '{item_code}', {lq_n} = 2, {lu_n} = {init_unit}) rattaché au parent dans {mt} ayant {ms} = '{mid_status_val}' et {md} = '{mid_date}'."),
            format!("Masukkan catatan baru ke {lt} ({lpk} = {new_leaf_id}, {li_n} = '{item_code}', {lq_n} = 2, {lu_n} = {init_unit}) yang terhubung ke induk di {mt} dengan {ms} = '{mid_status_val}' dan {md} = '{mid_date}'."),
        ][li]
        .clone();
        return DmlPlanParts {
            en_opening: EnglishPromptOpening::Insert,
            prompt_body: body,
            hop1_sql: probe,
            hop2_sql: None,
            initial_write_sql: ins_init,
            revised_write_sql: rev_pair,
            verify_sql: verify,
            flaws: fl,
            focused: None,
            cleared_ledger_owner: None,
            vetoed_delete_spec: None,
        };
    }

    let ch = world.child_schema().expect("inhabited child_schema");
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let parent = live.select_parent_for_child_insert(world, ctx);
    let parent_key = &parent.key;
    let (new_cid, _) = live.next_child_insert_id(world);
    let init_cnt = parent.metric_val;
    let final_cnt = (init_cnt + rev_delta).max(1);
    let pack = domain_pack(world.spec.partition, world.spec.domain_index);
    let note_val = pack.child_note_literal("d");
    let probe = format!(
        "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {handle_c} = {};",
        sql_str(&parent.handle)
    );
    let mut c_cols = vec![qi(&ch.pk_col)];
    c_cols.extend(ch.fk_cols.names().into_iter().map(qi));
    c_cols.extend([qi(&ch.counted_col), qi(&ch.note_col)]);
    let c_col_str = c_cols.join(", ");
    let build_ins = |cnt: i64| {
        let mut vals = vec![new_cid.to_string()];
        vals.extend(key_sql_literals(parent_key));
        vals.extend([cnt.to_string(), sql_str(&note_val)]);
        format!(
            "INSERT INTO {} ({c_col_str}) VALUES ({});",
            qi(&ch.table_name),
            vals.join(", ")
        )
    };
    let ins_init = build_ins(init_cnt);
    let rev_pair = (rev_delta != 0).then(|| {
        let note = render_operator_revise_note(
            ctx.channel(),
            lang,
            &nouns.child_counted,
            &new_cid.to_string(),
            final_cnt,
        );
        (build_ins(final_cnt), note)
    });
    let verify = format!(
        "SELECT {}, {} FROM {} WHERE {} = {new_cid};",
        qi(&ch.pk_col),
        qi(&ch.counted_col),
        qi(&ch.table_name),
        qi(&ch.pk_col)
    );
    let mut bad_vals = vec![new_cid.to_string()];
    bad_vals.extend(key_sql_literals(&world.missing_key));
    bad_vals.extend([init_cnt.to_string(), sql_str(&note_val)]);
    let fl = vec![format!(
        "INSERT INTO {} ({c_col_str}) VALUES ({});",
        qi(&ch.table_name),
        bad_vals.join(", ")
    )];
    let (ct, pt_n, cpk, hdl, pmet, ccnt, cnote) = (
        &nouns.child_tbl_acc,
        &nouns.primary_tbl,
        &nouns.child_pk,
        &nouns.handle,
        &nouns.metric,
        &nouns.child_counted,
        &nouns.child_note,
    );
    let p_hdl = &parent.handle;
    let body = [
        format!("Insert a new record into {ct} ({cpk} = {new_cid}, {cnote} = '{note_val}') linked to the parent in {pt_n} with {hdl} = '{p_hdl}', copying that parent's {pmet} into {ccnt}."),
        format!("在 {pt_n} 中查找 {hdl} = '{p_hdl}' 的父记录，向 {ct} 插入关联子记录（{cpk} = {new_cid}，{cnote} = '{note_val}'），并将该父记录的 {pmet} 复制到 {ccnt}。"),
        format!("Inserta un nuevo registro en {ct} ({cpk} = {new_cid}, {cnote} = '{note_val}') vinculado al padre en {pt_n} con {hdl} = '{p_hdl}', copiando su {pmet} en {ccnt}."),
        format!("{pt_n} で {hdl} = '{p_hdl}' の親レコードを検索し、その親の {pmet} を {ccnt} にコピーして {ct} に新規行（{cpk} = {new_cid}、{cnote} = '{note_val}'）を挿入してください。"),
        format!("Найдите родительскую запись в {pt_n} с {hdl} = '{p_hdl}' и вставьте в {ct} новую связанную строку ({cpk} = {new_cid}, {cnote} = '{note_val}'), скопировав её {pmet} в {ccnt}."),
        format!("Fügen Sie in {ct} einen neuen Eintrag ({cpk} = {new_cid}, {cnote} = '{note_val}') ein, verknüpft mit dem Elterndatensatz in {pt_n} mit {hdl} = '{p_hdl}', und übernehmen Sie dessen {pmet} in {ccnt}."),
        format!("Insérez un nouvel enregistrement dans {ct} ({cpk} = {new_cid}, {cnote} = '{note_val}') lié au parent dans {pt_n} ayant {hdl} = '{p_hdl}', en copiant son {pmet} dans {ccnt}."),
        format!("Masukkan catatan baru ke {ct} ({cpk} = {new_cid}, {cnote} = '{note_val}') yang terhubung ke induk di {pt_n} dengan {hdl} = '{p_hdl}', lalu salin {pmet} milik induk tersebut ke {ccnt}."),
    ][li]
    .clone();
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Insert,
        prompt_body: body,
        hop1_sql: probe,
        hop2_sql: None,
        initial_write_sql: ins_init,
        revised_write_sql: rev_pair,
        verify_sql: verify,
        flaws: fl,
        focused: Some(parent.to_focused()),
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}

pub(in crate::procedural_sql::task_sql) fn render_localized_insert(
    lang: ScenarioLanguage,
    tbl: &str,
    key_lbl: &str,
    fields: &str,
) -> String {
    [
        format!("Insert a new record ({key_lbl}) into {tbl} with {fields}."),
        format!("向 {tbl} 插入新记录（{key_lbl}）：{fields}。"),
        format!("Inserta un nuevo registro ({key_lbl}) en {tbl} con {fields}."),
        format!("{tbl} に新規レコード（{key_lbl}、{fields}）を挿入してください。"),
        format!("Вставьте новую запись ({key_lbl}) в {tbl} со значениями: {fields}."),
        format!("Fügen Sie in {tbl} einen neuen Datensatz ({key_lbl}) mit {fields} ein."),
        format!("Insérez un nouvel enregistrement ({key_lbl}) dans {tbl} avec {fields}."),
        format!("Masukkan catatan baru ({key_lbl}) ke {tbl} dengan {fields}."),
    ][lang.index()]
    .clone()
}

pub(super) fn render_localized_update(
    lang: ScenarioLanguage,
    opening: EnglishPromptOpening,
    variant: usize,
    tbl: &str,
    cond: &str,
    set_desc: &str,
    all_matching: bool,
) -> String {
    if all_matching {
        if lang == ScenarioLanguage::English {
            return if opening == EnglishPromptOpening::Reconcile {
                format!("Reconcile all rows in {tbl} matching {cond} by setting {set_desc}.")
            } else {
                format!("Update all rows in {tbl} matching {cond} to set {set_desc}.")
            };
        }
        return [
            String::new(),
            format!("将 {tbl} 中满足 {cond} 的所有匹配记录更新为 {set_desc}（切勿修改不匹配行）。"),
            format!("Actualiza en {tbl} todas las filas donde {cond} estableciendo {set_desc}."),
            format!("{tbl} で {cond} に一致するすべての行を {set_desc} に更新してください。"),
            format!("Обновите в {tbl} все строки при условии {cond}, установив {set_desc}."),
            format!("Aktualisieren Sie in {tbl} alle Zeilen, wo {cond}, auf {set_desc}."),
            format!("Mettez à jour dans {tbl} toutes les lignes où {cond} en définissant {set_desc}."),
            format!("Perbarui semua baris di {tbl} yang memenuhi {cond} dengan menetapkan {set_desc}."),
        ][lang.index()]
        .clone();
    }

    if lang == ScenarioLanguage::English {
        if opening == EnglishPromptOpening::Reconcile {
            return format!(
                "Reconcile {tbl} for the record with {cond} by setting {set_desc} without modifying any other row."
            );
        }
        return if (variant / 2).is_multiple_of(2) {
            format!("Update {set_desc} on the record with {cond} in {tbl}.")
        } else {
            format!("Update the record in {tbl} with {cond} to set {set_desc}.")
        };
    }
    [
        String::new(),
        format!("将 {tbl} 中满足 {cond} 的那条记录更新为 {set_desc}（切勿修改其他行）。"),
        format!("Actualiza en {tbl} el registro que cumple {cond} estableciendo {set_desc}."),
        format!("{tbl} で {cond} に一致する対象の 1 件を {set_desc} に更新してください。"),
        format!("Обновите в {tbl} запись с условием {cond}, установив {set_desc}."),
        format!("Aktualisieren Sie in {tbl} den Datensatz mit {cond} auf {set_desc}."),
        format!("Mettez à jour dans {tbl} l'enregistrement vérifiant {cond} en définissant {set_desc}."),
        format!("Perbarui satu catatan di {tbl} dengan {cond} menjadi {set_desc}."),
    ][lang.index()]
    .clone()
}

pub(in crate::procedural_sql::task_sql) fn render_localized_delete(
    lang: ScenarioLanguage,
    tbl: &str,
    cond: &str,
    unreferenced_only: bool,
) -> String {
    if unreferenced_only {
        return [
            format!("Delete the record matching {cond} from {tbl} if it has no referencing entries."),
            format!("若无关联子记录引用，请从 {tbl} 中删除满足 {cond} 的无引用记录。"),
            format!("Elimina de {tbl} el registro con {cond} si no tiene entradas que lo referencien."),
            format!("関連レコードから参照されていない場合、{tbl} から {cond} に一致する行を削除してください。"),
            format!("Удалите из {tbl} запись с условием {cond}, если на неё нет внешних ссылок."),
            format!("Löschen Sie aus {tbl} den Datensatz mit {cond}, sofern keine verknüpften Einträge darauf verweisen."),
            format!("Supprimez de {tbl} l'enregistrement vérifiant {cond} s'il n'est référencé par aucune entrée liée."),
            format!("Hapus catatan dari {tbl} yang memenuhi {cond} jika tidak memiliki entri terkait yang mereferensikannya."),
        ][lang.index()]
        .clone();
    }
    [
        format!("Delete all rows matching {cond} from {tbl}."),
        format!("从 {tbl} 中删除满足 {cond} 的所有匹配记录。"),
        format!("Elimina de {tbl} todas las filas donde {cond}."),
        format!("{tbl} から {cond} に一致するすべての行を削除してください。"),
        format!("Удалите из {tbl} все записи, удовлетворяющие условию {cond}."),
        format!("Löschen Sie aus {tbl} alle Zeilen, wo {cond}."),
        format!("Supprimez de {tbl} toutes les lignes où {cond}."),
        format!("Hapus semua baris dari {tbl} yang memenuhi {cond}."),
    ][lang.index()]
    .clone()
}
