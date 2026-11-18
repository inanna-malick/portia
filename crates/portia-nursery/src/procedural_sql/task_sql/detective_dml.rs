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
    let ch = world.child_schema.as_ref().expect("inhabited child_schema");
    let pt = sql_ident(&world.primary_table, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let p_keys = world
        .pk
        .names()
        .into_iter()
        .map(|k| format!("p.{}", qi(k)))
        .collect::<Vec<_>>()
        .join(", ");
    let join_on = world.pk.qualified_join_on("p", "c");

    let slot = world.drift_parent_role();
    let key = &world.primary_rows[&slot].key;
    let where_target = world.pk.where_eq(key, q);
    let counted = world.drift_counted_value();
    let rev_delta = match approval {
        WriteApprovalPolicy::Revise { delta, .. } => *delta,
        _ => 0,
    };
    let final_val = (counted + rev_delta).max(1);

    let hop1_sql = format!(
        "SELECT {p_keys}, p.{}, c.{} FROM {} p JOIN {} c ON {join_on} WHERE c.{} > p.{};",
        qi(&world.metric_col),
        qi(&ch.counted_col),
        qi(&world.primary_table),
        qi(&ch.table_name),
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
    let st_star = world.star_schema.as_ref().expect("inhabited star_schema");
    let void_id = world.mid_void_id();
    let void_val = &st_star.mid_void_val;

    let owner_keys = st_star.mid_fk_cols.names().into_iter()
        .map(|col| format!("m.{}", qi(col))).collect::<Vec<_>>().join(", ");
    let hop1_sql = format!(
        "SELECT m.{}, m.{}, {owner_keys} FROM {} m LEFT JOIN {} l ON l.{} = m.{} WHERE m.{} = {} AND l.{} IS NULL;",
        qi(&st_star.mid_pk_col),
        qi(&st_star.mid_status_col),
        qi(&st_star.mid_table),
        qi(&st_star.leaf_table),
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
