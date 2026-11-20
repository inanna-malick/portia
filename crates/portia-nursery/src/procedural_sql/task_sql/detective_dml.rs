//! Symptom-driven detective DML synthesis (`ReconcileDriftedParentFromChild` &
//! `RetireVoidedZeroLeafLedger`) where user prompts describe the relational anomaly rather than
//! dictating the target primary key.

use crate::procedural_sql::{PrimaryEntityId};
use super::commit_dml::DmlPlanParts;
use super::{PromptNouns, TurnSynthCtx};
use crate::procedural_sql::prompts::{
    render_operator_revise_note, EnglishPromptOpening, ScenarioLanguage,
};
use crate::procedural_sql::schema::{qi, sql_ident, sql_str, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{NodeWorldState, WriteApprovalPolicy};

pub(super) fn build_reconcile_drifted_parent_from_child(
    world: &ProceduralSqlWorld,
    approval: &WriteApprovalPolicy,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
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
    let key = &world.primary_rows[&slot].key;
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
        let note = render_operator_revise_note(lang, &nouns.metric, &key.label(), final_val);
        (build_upd(final_val), note)
    });
    let verify_sql = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_target};");

    let wrong_where = world.pk.where_eq(&world.primary_rows[&world.alternative_id(slot)].key, q);
    let flaws = vec![
        format!("UPDATE {pt} SET {metric_c} = {counted} WHERE {wrong_where};"),
        format!("UPDATE {pt} SET {metric_c} = {counted};"),
        format!("UPDATE {pt} SET {metric_c} = {} WHERE {where_target};", counted + 50),
    ];

    let prompt_body = match lang {
        ScenarioLanguage::English => format!(
            "Reconcile {} against {}: find whichever record in {} has {} lower than a single linked {} entry in {}, and update that record's {} to match {}, leaving all other records unchanged.",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
            nouns.child_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::Chinese => format!(
            "核对 {} 与 {}：找出 {} 中 {} 低于其关联 {} 单条 {} 读数的记录，将该记录的 {} 更新为对应的 {}（切勿修改其他记录）。",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_tbl,
            nouns.child_counted,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::Spanish => format!(
            "Concilia {} con {}: encuentra el registro en {} cuyo {} sea menor que una entrada vinculada de {} en {} y actualiza su {} para igualar {}, dejando los demás registros sin cambios.",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
            nouns.child_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::Japanese => format!(
            "{} と {} を照合し、リンクされた {} の単一の {} より {} が低い {} のレコードを見つけ、そのレコードの {} を {} に一致するよう更新してください（他の行は変更しないこと）。",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.child_tbl,
            nouns.child_counted,
            nouns.metric,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::Russian => format!(
            "Сверьте {} с {}: найдите запись в {}, у которой {} меньше связанного значения {} в {}, и обновите её {} до {}, не изменяя остальные записи.",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
            nouns.child_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::German => format!(
            "Gleichen Sie {} mit {} ab: Finden Sie den Datensatz in {}, dessen {} niedriger als ein verknüpfter Eintrag {} in {} ist, und aktualisieren Sie dessen {} auf {}, ohne andere Zeilen zu ändern.",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
            nouns.child_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::French => format!(
            "Rapprochez {} et {} : trouvez l'enregistrement de {} dont {} est inférieur à une entrée liée de {} dans {}, et mettez à jour son {} pour égaler {}, sans toucher aux autres lignes.",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
            nouns.child_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
        ScenarioLanguage::Indonesian => format!(
            "Rekonsiliasi {} terhadap {}: temukan catatan di {} yang {} miliknya lebih rendah daripada entri {} terkait di {}, lalu perbarui {} catatan tersebut agar sama dengan {} tanpa mengubah baris lain.",
            nouns.primary_tbl,
            nouns.child_tbl,
            nouns.primary_tbl,
            nouns.metric,
            nouns.child_counted,
            nouns.child_tbl,
            nouns.metric,
            nouns.child_counted,
        ),
    };

    DmlPlanParts {
        en_opening: EnglishPromptOpening::Reconcile,
        prompt_body,
        hop1_sql,
        hop2_sql: None,
        initial_write_sql,
        revised_write_sql,
        verify_sql,
        flaws,
        apply_state_fn: Box::new(move |st: &mut NodeWorldState| {
            st.db.set_metric(slot, final_val);
            st.memory.focused_referent = Some(slot);

        }),
    }
}

pub(super) fn identify_owner_request(lang: ScenarioLanguage) -> &'static str {
    match lang {
        ScenarioLanguage::English => "Identify its parent record before removing it.",
        ScenarioLanguage::Chinese => "删除前请查明它属于哪条上级记录。",
        ScenarioLanguage::Spanish => "Identifica su registro padre antes de eliminarlo.",
        ScenarioLanguage::Japanese => "削除する前に、その親レコードを特定してください。",
        ScenarioLanguage::Russian => "Перед удалением определите родительскую запись.",
        ScenarioLanguage::German => "Ermittle vor dem Löschen den zugehörigen übergeordneten Datensatz.",
        ScenarioLanguage::French => "Identifiez sa fiche parente avant la suppression.",
        ScenarioLanguage::Indonesian => "Identifikasi catatan induknya sebelum menghapusnya.",
    }
}

pub(super) fn build_retire_voided_zero_leaf_ledger(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let lang = ctx.language();
    let st_star = world.star_schema().expect("inhabited star_schema");
    let void_id = world.mid_void_id();
    let void_val = &st_star.mid_void_val;

    let mid_q = qi(&st_star.mid_table);
    let leaf_q = qi(&st_star.leaf_table);
    let owner_keys = st_star.mid_fk_cols.names().into_iter()
        .map(|col| format!("{mid_q}.{}", qi(col))).collect::<Vec<_>>().join(", ");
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
            qi(&st_star.mid_table), qi(&st_star.mid_status_col), sql_str(void_val),
        ),
        format!("DELETE FROM {};", qi(&st_star.mid_table)),
    ];

    let prompt_body = match lang {
        ScenarioLanguage::English => format!(
            "Delete from {} whichever record has {} = '{void_val}' and zero linked entries in {}, leaving referenced or non-voided records untouched.",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::Chinese => format!(
            "在 {} 中找出 {} = '{void_val}' 且在 {} 中没有任何关联明细的记录并将其删除，保留其余有引用或非作废记录。",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::Spanish => format!(
            "Elimina de {} el registro con {} = '{void_val}' que tenga cero entradas vinculadas en {}, dejando intactos los demás registros.",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::Japanese => format!(
            "{} のうち {} = '{void_val}' かつ {} にリンクされた明細が 0 件のレコードを特定して削除し、他のレコードは残してください。",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::Russian => format!(
            "Удалите из {} запись со значением {} = '{void_val}', у которой нет связанных строк в {}, не затрагивая остальные записи.",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::German => format!(
            "Löschen Sie aus {} den Eintrag mit {} = '{void_val}', der null verknüpfte Positionen in {} besitzt, und lassen Sie alle übrigen Einträge unverändert.",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::French => format!(
            "Supprimez de {} l'enregistrement ayant {} = '{void_val}' et zéro ligne liée dans {}, en laissant les autres entrées intactes.",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
        ScenarioLanguage::Indonesian => format!(
            "Hapus dari {} catatan dengan {} = '{void_val}' yang memiliki nol baris terkait di {}, dan biarkan catatan lainnya tetap utuh.",
            nouns.child_tbl, nouns.mid_status, nouns.leaf_tbl,
        ),
    };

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
        apply_state_fn: Box::new(move |st: &mut NodeWorldState| {
            st.db.retire_cleanup();
            st.memory.cleared_ledger_owner = Some(owner);
        }),
    }
}

pub(super) fn junction_change(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
    insert: bool,
) -> DmlPlanParts {
    use crate::procedural_sql::schema::key_sql_literals;
    let j = world.junction().expect("inhabited junction mutation");
    let link = if insert { &j.insert } else { &j.unlink };
    let owner = link.owner;
    let key = &world.primary_rows[&owner].key;
    let right_id = link.right_id;
    let weight = link.weight;
    let q = world.spec.quoting;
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
    let (instruction, write) = if insert {
        let text = [
            "Verify both endpoints and add this mapping with the specified weight.",
            "核实两个端点后，按给定权重添加关联。",
            "Verifica ambos extremos y añade este vínculo con el peso indicado.",
            "両端を確認し、指定の重みで関連を追加してください。",
            "Проверьте обе стороны и добавьте эту связь с указанным весом.",
            "Prüfe beide Endpunkte und füge diese Zuordnung mit dem angegebenen Gewicht hinzu.",
            "Vérifie les deux extrémités et ajoute cette association avec le poids indiqué.",
            "Periksa kedua ujung lalu tambahkan relasi dengan bobot tersebut.",
        ][ctx.language().index()];
        (text, format!("INSERT INTO {table} ({left_columns}, {right_col}, {weight_col}) VALUES ({}, {right_id}, {weight});",key_sql_literals(key).join(", ")))
    } else {
        let text = [
            "Remove this deprecated mapping only. Preserve both endpoint records.",
            "仅移除这条已弃用的关联，保留两端记录。",
            "Quita solo este vínculo obsoleto y conserva ambos registros.",
            "この廃止済みの関連だけを解除し、両端のレコードは残してください。",
            "Удалите только устаревшую связь, сохранив обе конечные записи.",
            "Entferne nur diese veraltete Zuordnung. Beide Endpunkte müssen erhalten bleiben.",
            "Retire uniquement cette association obsolète en conservant les deux entités.",
            "Hapus hanya relasi usang ini. Pertahankan kedua entitas.",
        ][ctx.language().index()];
        (text, format!("DELETE FROM {table} WHERE {pair};"))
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
    let prompt = format!(
        "{} {} ↔ {}. {instruction}",
        nouns.primary_tbl,
        key.label(),
        link.right_label
    );
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Reconcile,
        prompt_body: if insert {
            format!("{prompt} ({weight})")
        } else {
            prompt
        },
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
        apply_state_fn: Box::new(move |s| {
            let rights = s.db.junction_links.entry(owner).or_default();
            if insert {
                rights.insert(right_id, weight);
            } else {
                rights.remove(&right_id);
            }
        }),
    }
}

pub(super) fn reconcile_summary(
    world: &ProceduralSqlWorld,
    ctx: TurnSynthCtx<'_>,
    nouns: &PromptNouns,
) -> DmlPlanParts {
    let view = world.summary_view().expect("inhabited rollup");
    let owner = world.drift_parent_role();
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
        .where_eq(&world.primary_rows[&owner].key, world.spec.quoting);
    let table = qi(&world.primary_table);
    let target = world.drift_counted_value();
    let instruction = ["One owner's stored metric is below its linked-entry total. Find it in the summary and correct the source record to that total.",
        "汇总中有一个所有者的已存指标低于其关联明细总量。找出它，把源记录修正为该总量。",
        "En el resumen, un titular tiene una métrica inferior al total de sus apuntes. Corrige el registro de origen para igualar el total.",
        "集計で保存値が関連明細の合計を下回る所有者を見つけ、元のレコードの値をその合計に修正してください。",
        "Найдите в сводке владельца, чей показатель ниже итога связанных записей, и исправьте значение в исходной записи.",
        "Finde in der Übersicht den Besitzer mit einem Wert unter seiner Belegsumme und korrigiere den Wert im Quelldatensatz.",
        "Dans le récapitulatif, repère le propriétaire dont la mesure est inférieure au total lié et corrige la valeur dans la fiche source.",
        "Temukan pemilik yang metriknya lebih rendah dari total entri terkait di ringkasan, lalu perbaiki nilai catatan sumber."][ctx.language().index()];
    DmlPlanParts {
        en_opening: EnglishPromptOpening::Reconcile,
        prompt_body: format!("{} — {instruction}", nouns.primary_tbl),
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
        apply_state_fn: Box::new(move |s| s.db.set_metric(owner, target)),
    }
}

pub(super) fn change_active_members(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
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
    let keys = world
        .pk
        .names()
        .iter()
        .map(|c| qi(c))
        .collect::<Vec<_>>()
        .join(", ");
    let key = world.pk.where_eq(&target_row.key, world.spec.quoting);
    let value = state.db.metric(owner) + 7;
    let (instruction, subject, filter, assignment) = if archive {
        let text = ["Archive this active record at the given epoch, retaining its row and audit history.","按给定时间归档该活跃记录，保留原行和审计历史。",
            "Archiva el registro activo con la época indicada, conservando la fila y el historial.","この有効なレコードを指定時刻でアーカイブし、行と監査履歴を保持してください。",
            "Архивируйте активную запись на указанное время, сохранив строку и журнал.","Archiviere diesen aktiven Datensatz zum angegebenen Zeitpunkt mit Zeile und Prüfverlauf.",
            "Archive cet enregistrement actif à la date indiquée et conserve la ligne et son historique.","Arsipkan catatan aktif ini pada waktu yang diberikan, pertahankan baris dan riwayat audit."][ctx.language().index()];
        (
            text,
            format!("{} {} · {epoch}", nouns.primary_tbl, target_row.key.label()),
            key.clone(),
            format!("{archived} = {epoch}"),
        )
    } else {
        let text = ["Set the metric for all active members of this group. Leave archived members unchanged.","将该组所有活跃成员的指标设为指定值，保留已归档成员原值。",
            "Fija la métrica de todos los miembros activos de este grupo. Conserva los valores archivados.","このグループの有効なメンバーだけの指標を設定し、アーカイブ済みの値は保持してください。",
            "Установите показатель активных участников группы. Сохраните значения архивных записей.","Setze den Wert aller aktiven Gruppenmitglieder. Archivierte Datensätze behalten ihren Wert.",
            "Règle la mesure des membres actifs de ce groupe et préserve les valeurs archivées.","Atur metrik semua anggota aktif grup ini. Pertahankan nilai anggota yang diarsipkan."][ctx.language().index()];
        (
            text,
            format!("{} = {group} · {} = {value}", nouns.group, nouns.metric),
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
        prompt_body: format!("{subject}. {instruction}"),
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
        apply_state_fn: Box::new(move |s| {
            if archive {
                s.db.archive(owner, epoch);
            } else {
                s.db.set_active_group_metric(&group, value);
            }
        }),
    }
}
