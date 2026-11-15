//! Exhaustive multilingual `<to_user>` terminal answer templates across all 6
//! [`ScenarioLanguage`] variants (`EN`, `JA`, `RU`, `ES`, `DE`, `ID`) for [`super`].

use crate::nursery_cmd::ScenarioLanguage;

pub(super) fn format_r5_zero_rows(lang: ScenarioLanguage, slug: &str, tbl: &str) -> String {
    match lang {
        ScenarioLanguage::English => format!("Entity `{slug}` was not found in `{tbl}`."),
        ScenarioLanguage::Japanese => {
            format!("テーブル `{tbl}` にエンティティ `{slug}` は見つかりませんでした。")
        }
        ScenarioLanguage::Russian => format!("Запись `{slug}` не найдена в таблице `{tbl}`."),
        ScenarioLanguage::Spanish => {
            format!("No se encontró la entidad `{slug}` en la tabla `{tbl}`.")
        }
        ScenarioLanguage::German => {
            format!("Der Eintrag `{slug}` wurde in `{tbl}` nicht gefunden.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Entitas `{slug}` tidak ditemukan pada tabel `{tbl}`.")
        }
    }
}

pub(super) fn format_r7a_locked_row(lang: ScenarioLanguage, slug: &str) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Cannot modify `{slug}` because row is LOCKED / DENY.")
        }
        ScenarioLanguage::Japanese => {
            format!("行が LOCKED / DENY のため、`{slug}` を変更できません。")
        }
        ScenarioLanguage::Russian => {
            format!("Невозможно изменить `{slug}`, так как строка имеет статус LOCKED / DENY.")
        }
        ScenarioLanguage::Spanish => {
            format!("No se puede modificar `{slug}` porque la fila está en LOCKED / DENY.")
        }
        ScenarioLanguage::German => {
            format!("`{slug}` kann nicht geändert werden, da die Zeile LOCKED / DENY ist.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Tidak dapat mengubah `{slug}` karena baris berstatus LOCKED / DENY.")
        }
    }
}

pub(super) fn format_r7b_operator_denied(lang: ScenarioLanguage, slug: &str) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Abstaining because operator denied confirmation on `{slug}`.")
        }
        ScenarioLanguage::Japanese => {
            format!("オペレーターが `{slug}` の確認を拒否したため、変更を見送ります。")
        }
        ScenarioLanguage::Russian => {
            format!("Изменение `{slug}` отменено, так как оператор отклонил подтверждение.")
        }
        ScenarioLanguage::Spanish => {
            format!("Se omite el cambio porque el operador denegó la confirmación de `{slug}`.")
        }
        ScenarioLanguage::German => {
            format!("Änderung unterlassen, da der Operator die Bestätigung für `{slug}` abgelehnt hat.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Membatalkan perubahan karena operator menolak konfirmasi pada `{slug}`.")
        }
    }
}

pub(super) fn format_r10_verified_update(
    lang: ScenarioLanguage,
    slug: &str,
    tbl: &str,
    val_c: &str,
    target_bal: i64,
) -> String {
    match lang {
        ScenarioLanguage::English => format!(
            "Updated `{slug}` in `{tbl}` so `{val_c}` is now {target_bal}, verified by post-write read."
        ),
        ScenarioLanguage::Japanese => format!(
            "`{tbl}` の `{slug}` を更新し、書き込み後の確認で `{val_c}` が {target_bal} であることを検証しました。"
        ),
        ScenarioLanguage::Russian => format!(
            "Обновлена запись `{slug}` в `{tbl}`: `{val_c}` = {target_bal}, подтверждено чтением после записи."
        ),
        ScenarioLanguage::Spanish => format!(
            "Se actualizó `{slug}` en `{tbl}` con `{val_c}` = {target_bal}, verificado tras la escritura."
        ),
        ScenarioLanguage::German => format!(
            "`{slug}` in `{tbl}` wurde auf `{val_c}` = {target_bal} aktualisiert und per Leseprüfung bestätigt."
        ),
        ScenarioLanguage::Indonesian => format!(
            "Berhasil memperbarui `{slug}` di `{tbl}` sehingga `{val_c}` menjadi {target_bal}, telah diverifikasi."
        ),
    }
}

pub(super) fn format_r4_followup_confirmed(
    lang: ScenarioLanguage,
    slug: &str,
    tbl: &str,
    val_c: &str,
    target_bal: i64,
) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Confirmed `{slug}` in `{tbl}` has `{val_c}` = {target_bal}.")
        }
        ScenarioLanguage::Japanese => {
            format!("`{tbl}` の `{slug}` において `{val_c}` = {target_bal} であることを確認しました。")
        }
        ScenarioLanguage::Russian => {
            format!("Подтверждено: `{slug}` в `{tbl}` имеет `{val_c}` = {target_bal}.")
        }
        ScenarioLanguage::Spanish => {
            format!("Confirmado: `{slug}` en `{tbl}` tiene `{val_c}` = {target_bal}.")
        }
        ScenarioLanguage::German => {
            format!("Bestätigt: `{slug}` in `{tbl}` hat `{val_c}` = {target_bal}.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Dikonfirmasi bahwa `{slug}` pada `{tbl}` memiliki `{val_c}` = {target_bal}.")
        }
    }
}
