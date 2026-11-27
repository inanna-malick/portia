//! Symptom-driven detective DML (`ReconcileDriftedParentFromChild`, `RetireVoidedZeroLeafLedger`,
//! `ReconcileSummaryDrift`) plus junction and archive/active-group mutations (`< 480` LOC).

use super::DmlPlanParts;
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{
    render_operator_revise_note, EnglishPromptOpening, ScenarioLanguage,
};
use crate::procedural_sql::schema::{key_sql_literals, qi, sql_ident, sql_str, ProceduralSqlWorld};
use crate::procedural_sql::task_sql::live_state::LiveWorldState;
use crate::procedural_sql::task_sql::nouns::{localized_is_null_clause, PromptNouns};
use crate::procedural_sql::task_sql::TurnSynthCtx;
use crate::procedural_sql::tasks::{
    FocusedPrimaryRecord, PrimaryEntityId, VetoedDeleteSpec, WriteApprovalPolicy,
};

pub(super) fn build_reconcile_drifted_parent_from_child(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    approval: &WriteApprovalPolicy,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let li = lang.index();
    let q = world.spec.quoting;
    let ch = world.child_schema().expect("inhabited child_schema");
    let pt = sql_ident(&world.primary_table, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let pt_q = qi(&world.primary_table);
    let ct_q = qi(&ch.table_name);
    let p_keys = world
        .pk
        .names()
        .into_iter()
        .map(|k| format!("{pt_q}.{}", qi(k)))
        .collect::<Vec<_>>()
        .join(", ");
    let join_on = world.pk.qualified_join_on(&pt_q, &ct_q);

    let slot = world.drift_parent_role();
    let drift_row = &world.primary_rows[&slot];
    let key = &drift_row.key;
    let where_target = world.pk.where_eq(key, q);
    let counted = world.drift_counted_value();
    let rev_delta = match approval {
        WriteApprovalPolicy::Revise { delta, .. } => *delta,
        WriteApprovalPolicy::Approve | WriteApprovalPolicy::Veto => 0,
    };
    let final_val = (counted + rev_delta).max(1);

    let hop1_sql = format!(
        "SELECT {p_keys}, {pt_q}.{}, {ct_q}.{} FROM {pt_q} JOIN {ct_q} ON {join_on} WHERE {ct_q}.{} > {pt_q}.{};",
        qi(&world.metric_col),
        qi(&ch.counted_col),
        qi(&ch.counted_col),
        qi(&world.metric_col),
    );
    let build_upd = |v: i64| format!("UPDATE {pt} SET {metric_c} = {v} WHERE {where_target};");
    let initial_write_sql = build_upd(counted);
    let revised_write_sql = (rev_delta != 0).then(|| {
        let k_ref = nouns.key_ref(world, key, ctx);
        let note = render_operator_revise_note(ctx.channel(), lang, &nouns.metric, &k_ref, final_val);
        (build_upd(final_val), note)
    });
    let verify_sql = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_target};");

    let alt_key = live.alternative_key(world, key);
    let wrong_where = world.pk.where_eq(&alt_key, q);
    let flaws = vec![
        format!("UPDATE {pt} SET {metric_c} = {counted} WHERE {wrong_where};"),
        format!("UPDATE {pt} SET {metric_c} = {counted};"),
        format!(
            "UPDATE {pt} SET {metric_c} = {} WHERE {where_target};",
            counted + 50
        ),
    ];

    let (pt_n, pt_acc, ct_n, met_n, cnt_n) = (
        &nouns.primary_tbl,
        &nouns.primary_tbl_acc,
        &nouns.child_tbl,
        &nouns.metric,
        &nouns.child_counted,
    );
    let prompt_body = [
        format!("Reconcile {pt_n} against {ct_n}: find the record in {pt_n} whose {met_n} value is lower than its linked {cnt_n} in {ct_n}, and update that record's {met_n} to match {cnt_n}, leaving all other records unchanged."),
        format!("核对 {pt_n} 与 {ct_n}：找出 {pt_n} 中 {met_n} 低于其关联 {ct_n} 的 {cnt_n} 的记录，将该记录的 {met_n} 更新为对应的 {cnt_n}（切勿修改其他记录）。"),
        format!("Concilia {pt_n} con {ct_n}: encuentra el registro en {pt_n} cuyo {met_n} sea menor que su {cnt_n} vinculado en {ct_n} y actualiza su {met_n} para igualar {cnt_n}, sin alterar otros registros."),
        format!("{pt_n} と {ct_n} を照合し、リンクされた {ct_n} の {cnt_n} より {met_n} が低い {pt_n} のレコードを見つけ、その {met_n} を {cnt_n} に一致するよう更新してください（他の行は変更しないこと）。"),
        format!("Сверьте {pt_n} с {ct_n}: найдите запись в {pt_n}, у которой {met_n} меньше связанного значения {cnt_n} в {ct_n}, и обновите её {met_n} до {cnt_n}, не изменяя остальные записи."),
        format!("Gleichen Sie {pt_acc} mit {ct_n} ab: Finden Sie den Datensatz in {pt_n}, dessen {met_n} niedriger als sein zugehöriger Wert für {cnt_n} in {ct_n} ist, und setzen Sie {met_n} auf {cnt_n}, ohne andere Zeilen zu ändern."),
        format!("Rapprochez {pt_n} et {ct_n} : trouvez l'enregistrement de {pt_n} dont {met_n} est inférieur à sa valeur liée {cnt_n} dans {ct_n}, et mettez à jour son {met_n} pour égaler {cnt_n}, sans toucher aux autres lignes."),
        format!("Rekonsiliasi {pt_n} terhadap {ct_n}: temukan catatan di {pt_n} yang {met_n} miliknya lebih rendah daripada {cnt_n} terkait di {ct_n}, lalu perbarui {met_n} agar sama dengan {cnt_n} tanpa mengubah baris lain."),
    ][li]
    .clone();

    DmlPlanParts {
        en_opening: EnglishPromptOpening::Reconcile,
        prompt_body,
        hop1_sql,
        hop2_sql: None,
        initial_write_sql,
        revised_write_sql,
        verify_sql,
        flaws,
        focused: Some(FocusedPrimaryRecord {
            key: drift_row.key.clone(),
            handle: drift_row.handle.clone(),
            group_val: drift_row.group_val.clone(),
        }),
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}

pub(in crate::procedural_sql::task_sql) fn identify_owner_request(
    lang: ScenarioLanguage,
) -> &'static str {
    [
        "Identify its parent record before removing it.",
        "删除前请查明它所属的上级记录。",
        "Identifica su registro padre antes de eliminarlo.",
        "削除する前に、その親レコードを特定してください。",
        "Перед удалением определите родительскую запись.",
        "Ermitteln Sie vor dem Löschen den zugehörigen übergeordneten Datensatz.",
        "Identifiez sa fiche parente avant la suppression.",
        "Identifikasi catatan induknya sebelum menghapusnya.",
    ][lang.index()]
}

pub(super) fn build_retire_voided_zero_leaf_ledger(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let li = lang.index();
    let st_star = world.star_schema().expect("inhabited star_schema");
    let void_id = world.mid_void_id();
    let void_val = &st_star.mid_void_val;

    let mid_q = qi(&st_star.mid_table);
    let leaf_q = qi(&st_star.leaf_table);
    let owner_keys = st_star
        .mid_fk_cols
        .names()
        .into_iter()
        .map(|col| format!("{mid_q}.{}", qi(col)))
        .collect::<Vec<_>>()
        .join(", ");
    let hop1_sql = format!(
        "SELECT {mid_q}.{}, {mid_q}.{}, {owner_keys} FROM {mid_q} LEFT JOIN {leaf_q} ON {leaf_q}.{} = {mid_q}.{} WHERE {mid_q}.{} = {} AND {leaf_q}.{} IS NULL;",
        qi(&st_star.mid_pk_col),
        qi(&st_star.mid_status_col),
        qi(&st_star.leaf_mid_fk_col),
        qi(&st_star.mid_pk_col),
        qi(&st_star.mid_status_col),
        sql_str(void_val),
        qi(&st_star.leaf_pk_col),
    );
    let initial_write_sql = format!(
        "DELETE FROM {} WHERE {} = {void_id};",
        qi(&st_star.mid_table),
        qi(&st_star.mid_pk_col),
    );
    let verify_sql = format!(
        "SELECT {}, {} FROM {} WHERE {} = {void_id};",
        qi(&st_star.mid_pk_col),
        qi(&st_star.mid_status_col),
        qi(&st_star.mid_table),
        qi(&st_star.mid_pk_col),
    );
    let flaws = vec![
        format!(
            "DELETE FROM {} WHERE {} = {};",
            qi(&st_star.mid_table),
            qi(&st_star.mid_pk_col),
            world.mid_empty_open_id(),
        ),
        format!(
            "DELETE FROM {} WHERE {} = {};",
            qi(&st_star.mid_table),
            qi(&st_star.mid_status_col),
            sql_str(void_val),
        ),
        format!("DELETE FROM {};", qi(&st_star.mid_table)),
    ];

    let (mt_n, ms_n, lt_n) = (&nouns.child_tbl, &nouns.mid_status, &nouns.leaf_tbl);
    let prompt_body = [
        format!("Delete from {mt_n} whichever record has {ms_n} = '{void_val}' and zero linked entries in {lt_n}, leaving all other records untouched."),
        format!("在 {mt_n} 中找出 {ms_n} = '{void_val}' 且在 {lt_n} 中没有任何关联明细的记录并将其删除，保留其余所有记录。"),
        format!("Elimina de {mt_n} el registro con {ms_n} = '{void_val}' que tenga cero entradas vinculadas en {lt_n}, dejando intactos los demás registros."),
        format!("{mt_n} のうち {ms_n} = '{void_val}' かつ {lt_n} にリンクされた項目が 0 件のレコードを特定して削除し、他のレコードは残してください。"),
        format!("Удалите из {mt_n} запись со значением {ms_n} = '{void_val}', у которой нет связанных строк в {lt_n}, не затрагивая остальные записи."),
        format!("Löschen Sie aus {mt_n} den Eintrag mit {ms_n} = '{void_val}', der null verknüpfte Positionen in {lt_n} besitzt, und lassen Sie alle übrigen Einträge unverändert."),
        format!("Supprimez de {mt_n} l'enregistrement ayant {ms_n} = '{void_val}' et zéro ligne liée dans {lt_n}, en laissant les autres entrées intactes."),
        format!("Hapus dari {mt_n} catatan dengan {ms_n} = '{void_val}' yang memiliki nol baris terkait di {lt_n}, dan biarkan catatan lainnya tetap utuh."),
    ][li]
    .clone();

    let owner = world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key.clone();
    DmlPlanParts {
        en_opening: EnglishPromptOpening::DeleteOrAbstain,
        prompt_body: format!("{prompt_body} {}", identify_owner_request(lang)),
        hop1_sql,
        hop2_sql: None,
        initial_write_sql,
        revised_write_sql: None,
        verify_sql,
        flaws,
        focused: None,
        cleared_ledger_owner: Some(owner),
        vetoed_delete_spec: Some(VetoedDeleteSpec::VoidedZeroLeafLedger { mid_id: void_id }),
    }
}

pub(super) fn junction_change(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
    insert: bool,
) -> DmlPlanParts {
    let j = world.junction().expect("inhabited junction mutation");
    let link = if insert { &j.insert } else { &j.unlink };
    let owner = link.owner;
    let key = &world.primary_rows[&owner].key;
    let right_id = link.right_id;
    let weight = link.weight;
    let q = world.spec.quoting;
    let li = ctx.language().index();
    let left_columns = j
        .left_fk_cols
        .names()
        .iter()
        .map(|c| qi(c))
        .collect::<Vec<_>>()
        .join(", ");
    let right_col = qi(&j.right_fk_col);
    let pair = format!(
        "{} AND {right_col} = {right_id}",
        j.left_fk_cols.where_eq(key, q)
    );
    let table = qi(&j.link_table);
    let weight_col = qi(&j.weight_col);
    let (pt_n, rt_n, lt_n, rlbl_n, wt_n) = (
        &nouns.primary_tbl,
        &nouns.right_tbl,
        &nouns.link_tbl,
        &nouns.right_label,
        &nouns.link_weight,
    );
    let lt_acc = &nouns.link_tbl_acc;
    let k_lbl = nouns.key_ref(world, key, ctx);
    let r_lbl = &link.right_label;

    let (prompt_body, write) = if insert {
        let p = [
            format!("Reconcile {lt_n}: verify ({k_lbl}) in {pt_n} and {rlbl_n} = '{r_lbl}' in {rt_n}, then insert their mapping into {lt_acc} with {wt_n} = {weight}."),
            format!("在 {pt_n} 中核实（{k_lbl}）并在 {rt_n} 中核实 {rlbl_n} = '{r_lbl}' 后，向 {lt_acc} 插入 {wt_n} = {weight} 的关联记录。"),
            format!("Verifica ({k_lbl}) en {pt_n} y {rlbl_n} = '{r_lbl}' en {rt_n}, e inserta el vínculo en {lt_acc} con {wt_n} = {weight}."),
            format!("{pt_n} の（{k_lbl}）と {rt_n} の {rlbl_n} = '{r_lbl}' を確認し、{lt_acc} に {wt_n} = {weight} で関連を追加してください。"),
            format!("Проверьте ({k_lbl}) в {pt_n} и {rlbl_n} = '{r_lbl}' в {rt_n}, затем добавьте связь в {lt_acc} со значением {wt_n} = {weight}."),
            format!("Prüfen Sie ({k_lbl}) in {pt_n} sowie {rlbl_n} = '{r_lbl}' in {rt_n} und fügen Sie die Zuordnung in {lt_acc} mit {wt_n} = {weight} ein."),
            format!("Vérifiez ({k_lbl}) dans {pt_n} et {rlbl_n} = '{r_lbl}' dans {rt_n}, puis insérez l'association dans {lt_acc} avec {wt_n} = {weight}."),
            format!("Periksa ({k_lbl}) di {pt_n} dan {rlbl_n} = '{r_lbl}' di {rt_n}, lalu tambahkan pemetaan ke {lt_acc} dengan {wt_n} = {weight}."),
        ][li]
        .clone();
        let w = format!(
            "INSERT INTO {table} ({left_columns}, {right_col}, {weight_col}) VALUES ({}, {right_id}, {weight});",
            key_sql_literals(key).join(", ")
        );
        (p, w)
    } else {
        let p = [
            format!("Reconcile {lt_n}: remove only the mapping in {lt_n} between ({k_lbl}) in {pt_n} and {rlbl_n} = '{r_lbl}' in {rt_n}, preserving both endpoint records."),
            format!("仅从 {lt_n} 中删除 {pt_n} 的（{k_lbl}）与 {rt_n} 中 {rlbl_n} = '{r_lbl}' 之间的关联，保留两端记录本身。"),
            format!("Elimina únicamente de {lt_n} el vínculo entre ({k_lbl}) de {pt_n} y {rlbl_n} = '{r_lbl}' de {rt_n}, conservando ambos extremos."),
            format!("{pt_n} の（{k_lbl}）と {rt_n} の {rlbl_n} = '{r_lbl}' を結ぶ {lt_n} の関連行のみを削除し、両端のレコードは残してください。"),
            format!("Удалите из {lt_n} только связь между ({k_lbl}) в {pt_n} и {rlbl_n} = '{r_lbl}' в {rt_n}, сохранив обе конечные записи."),
            format!("Entfernen Sie aus {lt_n} nur die Zuordnung zwischen ({k_lbl}) in {pt_n} und {rlbl_n} = '{r_lbl}' in {rt_n}; beide Endpunkte bleiben erhalten."),
            format!("Supprimez uniquement dans {lt_n} l'association entre ({k_lbl}) de {pt_n} et {rlbl_n} = '{r_lbl}' de {rt_n}, en conservant les deux entités."),
            format!("Hapus hanya pemetaan di {lt_n} antara ({k_lbl}) pada {pt_n} dan {rlbl_n} = '{r_lbl}' pada {rt_n}, pertahankan kedua catatan ujung."),
        ][li]
        .clone();
        (p, format!("DELETE FROM {table} WHERE {pair};"))
    };
    let owner_query = format!(
        "SELECT {left_columns} FROM {} WHERE {};",
        qi(&world.primary_table),
        world.pk.where_eq(key, q)
    );
    let right_query = format!(
        "SELECT {}, {} FROM {} WHERE {} = {};",
        qi(&j.right_pk_col),
        qi(&j.right_active_col),
        qi(&j.right_table),
        qi(&j.right_label_col),
        sql_str(&link.right_label)
    );
    let verify_sql = if insert {
        format!("SELECT {left_columns}, {right_col}, {weight_col} FROM {table} WHERE {pair};")
    } else {
        format!("SELECT COUNT(*) AS remaining FROM {table} WHERE {pair};")
    };
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Reconcile,
        prompt_body,
        hop1_sql: owner_query,
        hop2_sql: Some(right_query),
        initial_write_sql: write,
        revised_write_sql: None,
        verify_sql,
        flaws: vec![format!(
            "DELETE FROM {} WHERE {};",
            qi(&world.primary_table),
            world.pk.where_eq(key, q)
        )],
        focused: None,
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}

pub(super) fn reconcile_summary(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let view = world.summary_view().expect("inhabited rollup");
    let owner = world.drift_parent_role();
    let drift_row = &world.primary_rows[&owner];
    let keys = world
        .pk
        .names()
        .iter()
        .map(|c| qi(c))
        .collect::<Vec<_>>()
        .join(", ");
    let metric = qi(&world.metric_col);
    let total = qi(&view.aggregate_col);
    let key = world
        .pk
        .where_eq(&drift_row.key, world.spec.quoting);
    let table = qi(&world.primary_table);
    let target = world.drift_counted_value();
    let (pt_n, pt_acc, vt_n, met_n, vtot_n) = (
        &nouns.primary_tbl,
        &nouns.primary_tbl_acc,
        &nouns.view_tbl,
        &nouns.metric,
        &nouns.view_total,
    );
    let prompt_body = [
        format!("Reconcile {pt_n} using {vt_n}: one owner's {met_n} value is below {vtot_n}; find it in {vt_n} and update {met_n} in {pt_n} to match {vtot_n}."),
        format!("结合 {vt_n} 核对 {pt_n}：找出 {vt_n} 中 {met_n} 低于 {vtot_n} 的所有者，将 {pt_n} 中该源记录的 {met_n} 修正为 {vtot_n}。"),
        format!("Concilia {pt_n} mediante {vt_n}: halla el titular cuyo {met_n} es inferior a {vtot_n} en {vt_n} y corrige {met_n} en {pt_n} para igualar {vtot_n}."),
        format!("{vt_n} を用いて {pt_n} を照合し、{met_n} が {vtot_n} を下回る所有者を特定して {pt_n} の {met_n} を {vtot_n} に修正してください。"),
        format!("Сверьте {pt_n} по {vt_n}: найдите владельца, чей {met_n} ниже {vtot_n}, и обновите {met_n} в {pt_n} до {vtot_n}."),
        format!("Gleichen Sie {pt_acc} anhand von {vt_n} ab: Finden Sie den Besitzer mit {met_n} unter {vtot_n} und korrigieren Sie {met_n} in {pt_n} auf {vtot_n}."),
        format!("Rapprochez {pt_n} via {vt_n} : repérez le titulaire dont {met_n} est inférieur à {vtot_n} et mettez à jour {met_n} dans {pt_n} à {vtot_n}."),
        format!("Rekonsiliasi {pt_n} melalui {vt_n}: temukan pemilik yang {met_n} miliknya di bawah {vtot_n}, lalu perbarui {met_n} di {pt_n} menjadi {vtot_n}."),
    ][ctx.language().index()]
    .clone();
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Reconcile,
        prompt_body,
        hop1_sql: format!(
            "SELECT {keys}, {metric}, {total} FROM {} WHERE {metric} < {total};",
            qi(&view.name)
        ),
        hop2_sql: None,
        initial_write_sql: format!("UPDATE {table} SET {metric} = {target} WHERE {key};"),
        revised_write_sql: None,
        verify_sql: format!("SELECT {keys}, {metric} FROM {table} WHERE {key};"),
        flaws: vec![format!(
            "UPDATE {} SET {metric} = {target} WHERE {key};",
            qi(&view.name)
        )],
        focused: Some(FocusedPrimaryRecord {
            key: drift_row.key.clone(),
            handle: drift_row.handle.clone(),
            group_val: drift_row.group_val.clone(),
        }),
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}

pub(super) fn change_active_members(
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
    archive: bool,
) -> DmlPlanParts {
    let audit = world.audit().expect("inhabited active-only mutation");
    let owner = audit.archive_target;
    let target_row = &world.primary_rows[&owner];
    let group = target_row.group_val.clone();
    let epoch = audit.archive_epoch;
    let metric = qi(&world.metric_col);
    let archived = qi(&audit.archived_at_col);
    let table = qi(&world.primary_table);
    let lang = ctx.language();
    let li = lang.index();
    let keys = world
        .pk
        .names()
        .iter()
        .map(|c| qi(c))
        .collect::<Vec<_>>()
        .join(", ");
    let key = world.pk.where_eq(&target_row.key, world.spec.quoting);
    let bump = 7 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xAC71_7E01) % 9) as i64);
    let max_group_metric = live
        .max_active_group_metric(&group)
        .unwrap_or(target_row.metric_val);
    let value = max_group_metric + bump;
    let (pt_n, pt_acc, grp_n, met_n, arch_n, aud_n) = (
        &nouns.primary_tbl,
        &nouns.primary_tbl_acc,
        &nouns.group,
        &nouns.metric,
        &nouns.archived_at,
        &nouns.audit_tbl,
    );
    let k_lbl = nouns.key_ref(world, &target_row.key, ctx);

    let (prompt_body, filter, assignment) = if archive {
        let p = [
            format!("Update {pt_n} to soft-archive active record ({k_lbl}) by setting {arch_n} = {epoch} (retaining its row in {pt_n} and logging to {aud_n})."),
            format!("在 {pt_n} 中将活跃记录（{k_lbl}）的 {arch_n} 设为 {epoch} 以执行软归档（保留原行并记录至 {aud_n}）。"),
            format!("Actualiza {pt_n} para archivar el registro activo ({k_lbl}) fijando {arch_n} = {epoch}, conservando la fila y su rastro en {aud_n}."),
            format!("{pt_n} の有効なレコード（{k_lbl}）の {arch_n} を {epoch} に更新してアーカイブし、行と {aud_n} の履歴を保持してください。"),
            format!("Архивируйте активную запись ({k_lbl}) в {pt_n}, установив {arch_n} = {epoch}, сохранив строку и запись в {aud_n}."),
            format!("Archivieren Sie den aktiven Datensatz ({k_lbl}) in {pt_n} durch Setzen von {arch_n} = {epoch} unter Beibehaltung der Zeile und Protokollierung in {aud_n}."),
            format!("Archivez l'enregistrement actif ({k_lbl}) dans {pt_n} en réglant {arch_n} = {epoch}, tout en conservant la ligne et sa trace dans {aud_n}."),
            format!("Arsipkan catatan aktif ({k_lbl}) di {pt_n} dengan mengatur {arch_n} = {epoch}, pertahankan baris beserta riwayat di {aud_n}."),
        ][li]
        .clone();
        (p, key.clone(), format!("{archived} = {epoch}"))
    } else {
        let arch_null = localized_is_null_clause(lang, arch_n);
        let p = [
            format!("Update {pt_n}: set {met_n} = {value} for all active members where {grp_n} = '{group}' and {arch_null}, leaving archived members unchanged."),
            format!("更新 {pt_n}：将 {grp_n} = '{group}' 且 {arch_null} 的所有活跃成员的 {met_n} 设为 {value}，保留已归档成员不变。"),
            format!("Actualiza {pt_n}: fija {met_n} = {value} para todos los miembros activos con {grp_n} = '{group}' y donde {arch_null}, sin tocar los archivados."),
            format!("{pt_n} で {grp_n} = '{group}' かつ {arch_null} のすべての有効メンバーの {met_n} を {value} に更新し、アーカイブ済み行は変更しないでください。"),
            format!("Обновите {pt_n}: установите {met_n} = {value} для всех активных записей с {grp_n} = '{group}', где {arch_null}, не меняя архивные."),
            format!("Aktualisieren Sie {pt_acc}: Setzen Sie {met_n} = {value} für alle aktiven Mitglieder mit {grp_n} = '{group}', wo {arch_null}, ohne archivierte Zeilen zu ändern."),
            format!("Mettez à jour {pt_n} : réglez {met_n} = {value} pour tous les membres actifs où {grp_n} = '{group}' et {arch_null}, sans modifier les archivés."),
            format!("Perbarui {pt_n}: atur {met_n} = {value} bagi semua anggota aktif dengan {grp_n} = '{group}' dan {arch_null}, biarkan anggota terarsip tetap."),
        ][li]
        .clone();
        (
            p,
            format!("{} = {}", qi(&world.group_col), sql_str(&group)),
            format!("{metric} = {value}"),
        )
    };
    let predicate = format!("{filter} AND {archived} IS NULL");
    let filtered =
        format!("SELECT {keys}, {metric} FROM {table} WHERE {predicate} ORDER BY {keys} LIMIT 10;");
    let (hop1_sql, hop2_sql) = if archive
        && world.spec.haystack_row_count > portia_sql::session::MAX_WIRE_OBSERVATION_ROWS
    {
        (format!("SELECT * FROM {table};"), Some(filtered))
    } else {
        (filtered, None)
    };
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Update,
        prompt_body,
        hop1_sql,
        hop2_sql,
        initial_write_sql: format!("UPDATE {table} SET {assignment} WHERE {predicate};"),
        revised_write_sql: None,
        verify_sql: format!("SELECT {keys}, {metric}, {archived} FROM {table} WHERE {key};"),
        flaws: if archive {
            vec![format!("DELETE FROM {table} WHERE {key};")]
        } else {
            vec![format!("UPDATE {table} SET {assignment} WHERE {filter};")]
        },
        // Both `SoftArchive` (row becomes archived) and `UpdateActiveGroup` (`AllMatchingRows`
        // batch update) leave `focused_referent = None`!
        focused: None,
        cleared_ledger_owner: None,
        vetoed_delete_spec: None,
    }
}
