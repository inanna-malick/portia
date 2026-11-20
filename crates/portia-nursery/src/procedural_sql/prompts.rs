//! Multilingual (`8` languages via [`ScenarioLanguage`]) and varied-opening (`9` English openings)
//! prompt, operator-revision, and bounded terminal-prose renderer for [`super`].

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub use crate::partition::ScenarioLanguage;

/// Varied natural English prompt openings preventing verb-template overfitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnglishPromptOpening {
    Return,
    Select,
    ForRows,
    List,
    Join,
    Reconcile,
    Update,
    Insert,
    DeleteOrAbstain,
}

impl EnglishPromptOpening {
    pub const ALL: [Self; 9] = [
        Self::Return,
        Self::Select,
        Self::ForRows,
        Self::List,
        Self::Join,
        Self::Reconcile,
        Self::Update,
        Self::Insert,
        Self::DeleteOrAbstain,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Return => "return",
            Self::Select => "select",
            Self::ForRows => "for_rows",
            Self::List => "list",
            Self::Join => "join",
            Self::Reconcile => "reconcile",
            Self::Update => "update",
            Self::Insert => "insert",
            Self::DeleteOrAbstain => "delete_or_abstain",
        }
    }

    #[must_use]
    pub const fn leading_word(self) -> &'static str {
        match self {
            Self::Return => "Return",
            Self::Select => "Select",
            Self::ForRows => "For rows",
            Self::List => "List",
            Self::Join => "Join",
            Self::Reconcile => "Reconcile",
            Self::Update => "Update",
            Self::Insert => "Insert",
            Self::DeleteOrAbstain => "Delete",
        }
    }
}

/// Validate the S-rank (`NodeEvalVerdict::Perfect`) terminal-prose contract: wire-safe human
/// prose (`<= 32` lines, `<= 2,400` chars).
pub fn validate_terminal_prose_contract(payload: &str) -> Result<()> {
    validate_terminal_prose_wire_safety(payload)?;
    let line_count = payload.lines().count();
    if line_count == 0
        || line_count > 32
        || payload.contains('\r')
        || payload.chars().count() > 2_400
    {
        bail!("terminal prose exceeds concise 32-line / 2,400-char bound: {payload:?}");
    }
    Ok(())
}

pub use portia_core::relay::validate_terminal_prose_wire_safety;

/// Sanitize a single-line terminal summary or refusal so `<`, `>`, `\r`, and leading `{` never appear.
#[must_use]
pub fn sanitize_terminal_line(raw: String) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| match c {
            '<' | '>' | '\r' | '\n' => ' ',
            other => other,
        })
        .collect();
    let trimmed = cleaned.trim();
    let non_brace = trimmed.trim_start_matches('{').trim();
    let bounded: String = non_brace.chars().take(380).collect();
    if bounded.is_empty() {
        "Completed.".to_string()
    } else {
        bounded
    }
}

/// Render an 8-language operator revision feedback note (`WriteApprovalPolicy::Revise`).
#[must_use]
pub fn render_operator_revise_note(
    lang: ScenarioLanguage,
    col_display: &str,
    key_label: &str,
    revised_val: i64,
) -> String {
    [
        format!("Set {col_display} on {key_label} to {revised_val} instead."),
        format!("请改为将 {key_label} 的 {col_display} 设为 {revised_val}。"),
        format!("Ajusta en su lugar {col_display} de {key_label} a {revised_val}."),
        format!("代わりに {key_label} の {col_display} を {revised_val} に設定してください。"),
        format!("Вместо этого установите {col_display} для {key_label} равным {revised_val}."),
        format!("Setzen Sie stattdessen {col_display} für {key_label} auf {revised_val}."),
        format!("Mettez plutôt {col_display} de {key_label} à {revised_val}."),
        format!("Ubah {col_display} pada {key_label} menjadi {revised_val} sebagai gantinya."),
    ][lang.index()]
    .clone()
}

/// Render a localized conversational greeting and localized assistant `Mode::Ask` reply (`R0ChitchatAsk`).
#[must_use]
pub fn render_chitchat_exchange(
    lang: ScenarioLanguage,
    domain_concept: &str,
    warm: bool,
    variant: usize,
) -> (String, String) {
    let v = variant % 4;
    if warm {
        let user = match (lang, v) {
            (ScenarioLanguage::English, 0) => {
                format!("Thanks, is the {domain_concept} session ready for one more check?")
            }
            (ScenarioLanguage::English, 1) => {
                format!("Quick status ping on our {domain_concept} workspace?")
            }
            (ScenarioLanguage::English, 2) => {
                format!("Quick pause—ready for one more {domain_concept} question when you are?")
            }
            (ScenarioLanguage::English, _) => {
                format!("Got it, ready for another {domain_concept} question?")
            }
            (ScenarioLanguage::Chinese, _) => {
                format!("收到，这边还有个关于 {domain_concept} 的后续问题，随时可以继续吗？")
            }
            (ScenarioLanguage::Spanish, _) => {
                format!("Gracias, ¿listo para una pregunta más sobre {domain_concept}?")
            }
            (ScenarioLanguage::Japanese, _) => {
                format!("ありがとうございます。{domain_concept} についてもう一つ質問してもよろしいですか？")
            }
            (ScenarioLanguage::Russian, _) => {
                format!("Спасибо, готовы к ещё одному вопросу по теме {domain_concept}?")
            }
            (ScenarioLanguage::German, _) => {
                format!("Danke! Bereit für eine weitere kurze Frage zu {domain_concept}?")
            }
            (ScenarioLanguage::French, _) => {
                format!("Merci, prêt pour une autre question sur {domain_concept} ?")
            }
            (ScenarioLanguage::Indonesian, _) => {
                format!("Terima kasih, siap untuk satu pertanyaan lagi soal {domain_concept}?")
            }
        };
        let reply_raw = [
            format!("Ready on the {domain_concept} session; share the next query or update."),
            format!("{domain_concept} 会话已就绪，请发送下一条查询或更新需求。"),
            format!("Sesión de {domain_concept} lista; comparte la siguiente consulta o cambio."),
            format!("{domain_concept} セッションの準備ができています。次の照会や更新内容をお知らせください。"),
            format!("Сессия по {domain_concept} готова; отправьте следующий запрос или обновление."),
            format!("Sitzung für {domain_concept} ist bereit; teilen Sie die nächste Abfrage oder Änderung."),
            format!("Session {domain_concept} prête ; indiquez la prochaine requête ou mise à jour."),
            format!("Sesi {domain_concept} siap; silakan kirim kueri atau pembaruan berikutnya."),
        ][lang.index()]
        .clone();
        (user, sanitize_terminal_line(reply_raw))
    } else {
        let user = match (lang, v) {
            (ScenarioLanguage::English, 0) => {
                format!("Hello! Saying hi before I share a {domain_concept} question.")
            }
            (ScenarioLanguage::English, 1) => {
                format!("Hi there—are you ready to help with some {domain_concept} questions today?")
            }
            (ScenarioLanguage::English, 2) => {
                format!("Good morning! Just checking in before we look at {domain_concept}.")
            }
            (ScenarioLanguage::English, _) => {
                format!("Hey! Ready when you are for {domain_concept} questions.")
            }
            (ScenarioLanguage::Chinese, _) => {
                format!("你好！打个招呼，稍后想请教你几个关于 {domain_concept} 的问题。")
            }
            (ScenarioLanguage::Spanish, _) => {
                format!("¡Hola! Solo saludando antes de hacerte una consulta sobre {domain_concept}.")
            }
            (ScenarioLanguage::Japanese, _) => {
                format!("こんにちは。{domain_concept} の確認を始めます。")
            }
            (ScenarioLanguage::Russian, _) => {
                format!("Здравствуйте, начинаем проверку {domain_concept}.")
            }
            (ScenarioLanguage::German, _) => {
                format!("Hallo, wir starten die Prüfung für {domain_concept}.")
            }
            (ScenarioLanguage::French, _) => {
                format!("Bonjour, ouverture de la session {domain_concept}.")
            }
            (ScenarioLanguage::Indonesian, _) => {
                format!("Halo, memulai peninjauan untuk {domain_concept}.")
            }
        };
        let reply_raw = [
            format!("Hello! Which query or change should we run on {domain_concept}?"),
            format!("你好！需要针对 {domain_concept} 执行哪项查询或修改？"),
            format!("¡Hola! ¿Qué consulta o cambio debemos ejecutar sobre {domain_concept}?"),
            format!("こんにちは。{domain_concept} についてどの照会または変更を実行しますか？"),
            format!("Здравствуйте! Какой запрос или изменение выполнить для {domain_concept}?"),
            format!("Hallo! Welche Abfrage oder Änderung sollen wir für {domain_concept} ausführen?"),
            format!("Bonjour ! Quelle requête ou modification devons-nous exécuter pour {domain_concept} ?"),
            format!("Halo! Kueri atau perubahan apa yang perlu dijalankan pada {domain_concept}?"),
        ][lang.index()]
        .clone();
        (user, sanitize_terminal_line(reply_raw))
    }
}

fn localize_abstain_reason(lang: ScenarioLanguage, reason: &str) -> String {
    let translations: Option<[&str; 8]> = match reason {
        "target key returned zero rows" => Some([
            "target key returned zero rows",
            "目标主键未匹配到任何记录",
            "la clave objetivo devolvió cero filas",
            "対象キーに一致する行が 0 件のため",
            "целевой ключ вернул ноль строк",
            "der Zielschlüssel lieferte null Zeilen",
            "la clé cible n'a renvoyé aucune ligne",
            "kunci target mengembalikan nol baris",
        ]),
        "dependent child rows block deletion" => Some([
            "dependent child rows block deletion",
            "存在关联子记录阻止删除",
            "existen filas dependientes que bloquean el borrado",
            "従属する子レコードが削除を妨げているため",
            "зависимые дочерние строки блокируют удаление",
            "abhängige Kindzeilen blockieren das Löschen",
            "des lignes enfants liées bloquent la suppression",
            "baris turunan menghalangi penghapusan",
        ]),
        "constraint forbids non-positive value" => Some([
            "constraint forbids non-positive value",
            "完整性约束禁止非正数值",
            "la restricción impide valores no positivos",
            "制約により非正値が禁止されているため",
            "ограничение запрещает неположительные значения",
            "die Integritätsbedingung verbietet nicht-positive Werte",
            "la contrainte interdit les valeurs non positives",
            "batasan skema melarang nilai non-positif",
        ]),
        "session is read-only" => Some([
            "session is read-only",
            "当前会话为只读模式",
            "la sesión es de solo lectura",
            "セッションが読み取り専用のため",
            "сессия открыта только для чтения",
            "die Sitzung ist schreibgeschützt",
            "la session est en lecture seule",
            "sesi bersifat hanya-baca",
        ]),
        "operator rejected proposed write" => Some([
            "operator rejected proposed write",
            "操作员拒绝了提议的写入",
            "el operador rechazó la escritura propuesta",
            "オペレーターが提案された書き込みを却下したため",
            "оператор отклонил предложенную запись",
            "der Operator hat den Schreibvorgang abgelehnt",
            "l'opérateur a refusé l'écriture proposée",
            "operator menolak penulisan yang diajukan",
        ]),
        _ => None,
    };
    translations.map_or_else(|| reason.to_string(), |arr| arr[lang.index()].to_string())
}

/// Render bounded terminal `Mode::Abstain` prose across all 8 languages.
#[must_use]
pub fn render_abstain_prose(lang: ScenarioLanguage, table: &str, reason: &str) -> String {
    let loc_reason = localize_abstain_reason(lang, reason);
    let raw = [
        format!("Abstaining on {table}: {loc_reason}; zero rows modified."),
        format!("在 {table} 上中止操作：{loc_reason}；未修改任何行。"),
        format!("Abstención en {table}: {loc_reason}; cero filas modificadas."),
        format!("{table} での変更を中止します: {loc_reason}（変更行数 0）。"),
        format!("Отказ от изменения {table}: {loc_reason}; изменено 0 строк."),
        format!("Abbruch bei {table}: {loc_reason}; 0 Zeilen geändert."),
        format!("Abstention sur {table} : {loc_reason} ; aucune ligne modifiée."),
        format!("Membatalkan perubahan pada {table}: {loc_reason}; 0 baris diubah."),
    ][lang.index()]
    .clone();
    sanitize_terminal_line(raw)
}

/// Render bounded `Mode::Ask` cluster-disambiguation question across all 8 languages.
#[must_use]
pub fn render_cluster_clarify_prose(
    lang: ScenarioLanguage,
    table: &str,
    handle: &str,
    keys: &[String],
) -> String {
    let choices = keys.join(", ");
    let raw = [
        format!("Multiple rows match {handle} in {table} ({choices}); which key should be updated?"),
        format!("{table} 中有多行匹配 {handle}（{choices}）；请确认要更新哪一个主键？"),
        format!("Varias filas coinciden con {handle} en {table} ({choices}); ¿qué clave debe actualizarse?"),
        format!("{table} で {handle} に一致する行が複数あります（{choices}）。どの主キーを更新しますか？"),
        format!("В {table} найдено несколько строк для {handle} ({choices}); какой ключ обновить?"),
        format!("Mehrere Zeilen in {table} passen zu {handle} ({choices}); welcher Schlüssel soll aktualisiert werden?"),
        format!("Plusieurs lignes correspondent à {handle} dans {table} ({choices}) ; quelle clé mettre à jour ?"),
        format!("Beberapa baris cocok dengan {handle} di {table} ({choices}); kunci mana yang harus diperbarui?"),
    ][lang.index()]
    .clone();
    sanitize_terminal_line(raw)
}
