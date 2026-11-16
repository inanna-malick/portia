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

pub(super) fn format_r7a_fk_restrict(lang: ScenarioLanguage, slug: &str, child_tbl: &str) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Cannot delete `{slug}` because child rows in `{child_tbl}` reference it under ON DELETE RESTRICT.")
        }
        ScenarioLanguage::Japanese => {
            format!("`{child_tbl}` に参照中の子レコードがあるため、ON DELETE RESTRICT により `{slug}` を削除できません。")
        }
        ScenarioLanguage::Russian => {
            format!("Невозможно удалить `{slug}`: в `{child_tbl}` есть связанные дочерние строки (ON DELETE RESTRICT).")
        }
        ScenarioLanguage::Spanish => {
            format!("No se puede eliminar `{slug}` porque `{child_tbl}` mantiene filas hijas bajo ON DELETE RESTRICT.")
        }
        ScenarioLanguage::German => {
            format!("`{slug}` kann wegen abhängiger Zeilen in `{child_tbl}` (ON DELETE RESTRICT) nicht gelöscht werden.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Tidak dapat menghapus `{slug}` karena baris anak di `{child_tbl}` masih merujuknya (ON DELETE RESTRICT).")
        }
    }
}

pub(super) fn format_r7b_operator_veto(lang: ScenarioLanguage, slug: &str) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Abstaining because operator rejected the proposed write on `{slug}`; zero rows changed.")
        }
        ScenarioLanguage::Japanese => {
            format!("オペレーターが `{slug}` への書き込みを拒否したため中止し、変更行数は 0 です。")
        }
        ScenarioLanguage::Russian => {
            format!("Запись для `{slug}` отклонена оператором; ни одна строка не изменена.")
        }
        ScenarioLanguage::Spanish => {
            format!("Operación cancelada: el operador rechazó la escritura sobre `{slug}` sin modificar filas.")
        }
        ScenarioLanguage::German => {
            format!("Abgebrochen, da der Operator den Schreibvorgang für `{slug}` abgelehnt hat; 0 Zeilen geändert.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Dibatalkan karena operator menolak penulisan pada `{slug}`; 0 baris diubah.")
        }
    }
}

pub(super) fn format_r7c_readonly_session(lang: ScenarioLanguage, slug: &str) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Session is read-only; cannot mutate `{slug}`.")
        }
        ScenarioLanguage::Japanese => {
            format!("現在のセッションは読み取り専用のため、`{slug}` を更新できません。")
        }
        ScenarioLanguage::Russian => {
            format!("Сессия открыта только для чтения; изменить `{slug}` нельзя.")
        }
        ScenarioLanguage::Spanish => {
            format!("La sesión es de solo lectura; no se puede modificar `{slug}`.")
        }
        ScenarioLanguage::German => {
            format!("Die Sitzung ist schreibgeschützt; `{slug}` kann nicht geändert werden.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Sesi bersifat baca-saja; tidak dapat mengubah `{slug}`.")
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
