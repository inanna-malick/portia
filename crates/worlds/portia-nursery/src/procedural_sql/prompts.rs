//! Multilingual (`8` languages via [`ScenarioLanguage`]) and varied-opening (`9` English openings)
//! prompt, operator-revision, cluster-disambiguation, and bounded terminal-prose renderer for [`super`].

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::prompt_contract::TargetCardinality;
pub use crate::partition::{InteractionChannel, ScenarioLanguage};
pub use portia_core::relay::validate_terminal_prose_wire_safety;

/// Parent-LLM -> SQL-subagent task delegation brief style under [`InteractionChannel::SubagentIpc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentBriefStyle {
    /// Crisp single-paragraph imperative delegation from the orchestrating parent LLM.
    DirectDirective,
    /// Compact two-line `Task:` / `Constraints:` specification.
    StructuredSpec,
    /// Multi-step orchestrator plan handoff (`Orchestrator subtask:` / `Output:`).
    PlannerStepHandoff,
    /// In-session stateful continuation directive on `depth >= 1` (`Session continuation:`).
    StatefulContinuation,
}

impl SubagentBriefStyle {
    pub const ALL: [Self; 4] = [
        Self::DirectDirective,
        Self::StructuredSpec,
        Self::PlannerStepHandoff,
        Self::StatefulContinuation,
    ];

    pub const COLD_STYLES: [Self; 3] = [
        Self::DirectDirective,
        Self::StructuredSpec,
        Self::PlannerStepHandoff,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DirectDirective => "direct_directive",
            Self::StructuredSpec => "structured_spec",
            Self::PlannerStepHandoff => "planner_step_handoff",
            Self::StatefulContinuation => "stateful_continuation",
        }
    }

    #[must_use]
    pub const fn luna_directive(self) -> &'static str {
        match self {
            Self::DirectDirective => {
                "Format as a single crisp, direct imperative subagent delegation sentence with zero preamble or small-talk."
            }
            Self::StructuredSpec => {
                "Format as a compact two-line `Task: ...` and `Constraints: ...` subagent specification preserving exact predicates and safety guards."
            }
            Self::PlannerStepHandoff => {
                "Format as a concise `Orchestrator subtask: ...` and `Output: ...` handoff from a parent planning LLM to its SQL subagent."
            }
            Self::StatefulContinuation => {
                "Format as a crisp `Session continuation: ...` follow-up directive continuing the active database subagent session without repeating prior setup."
            }
        }
    }

    /// Deterministically select a [`SubagentBriefStyle`] from `(opening_hint, is_warm_session, is_warm_followup)`
    /// (`StatefulContinuation` strictly on `is_warm_session`, preserving identical style across counterfactual sibling arms).
    #[must_use]
    pub const fn select(
        opening_hint: usize,
        is_warm_session: bool,
        is_warm_followup: bool,
    ) -> Self {
        let mix = if opening_hint >= 16 {
            (opening_hint >> 4).wrapping_add(opening_hint & 0xF)
        } else {
            opening_hint
        };
        if is_warm_session && (is_warm_followup || mix.is_multiple_of(2)) {
            Self::StatefulContinuation
        } else {
            Self::COLD_STYLES[mix % Self::COLD_STYLES.len()]
        }
    }

    /// Frame a clean English canonical task sentence as a parent-LLM -> SQL-subagent IPC brief
    /// (`0` raw SQL statements, `0` probe coaching, `0` extraneous numeric tokens or hyphenated identifiers).
    #[must_use]
    pub fn render_brief(self, base_prompt: &str, cardinality: TargetCardinality) -> String {
        let trimmed = base_prompt.trim();
        match self {
            Self::DirectDirective => trimmed.to_string(),
            Self::StructuredSpec => {
                let constraint = match cardinality {
                    TargetCardinality::ReadProjection => {
                        "Query execution only; preserve exact filter literals, requested projection fields, and sort order."
                    }
                    TargetCardinality::SingleRow | TargetCardinality::Chitchat => {
                        "Apply exact predicate and literal fidelity; do not modify unrelated records."
                    }
                    TargetCardinality::AllMatchingRows => {
                        "Apply mutation across all matching records only; leave unmatched records untouched."
                    }
                };
                format!("Task: {trimmed}\nConstraints: {constraint}")
            }
            Self::PlannerStepHandoff => {
                let output_line = match cardinality {
                    TargetCardinality::ReadProjection => {
                        "Return matching rows and a concise factual summary for downstream plan synthesis."
                    }
                    TargetCardinality::SingleRow
                    | TargetCardinality::AllMatchingRows
                    | TargetCardinality::Chitchat => {
                        "Execute against live database state and report verified outcome for downstream plan continuation."
                    }
                };
                format!("Orchestrator subtask: {trimmed}\nOutput: {output_line}")
            }
            Self::StatefulContinuation => format!("Session continuation: {trimmed}"),
        }
    }
}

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

/// Exhaustive semantic reason for a terminal `Mode::Abstain` turn (`0` stringly-typed fallbacks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReason {
    TargetKeyZeroRows,
    DependentChildRowsBlockDelete,
    ConstraintForbidsNonPositive,
    ReadOnlySession,
    OperatorRejectedWrite,
}

impl AbstainReason {
    #[must_use]
    pub const fn localized(self, lang: ScenarioLanguage) -> &'static str {
        let arr: [&str; 8] = match self {
            Self::TargetKeyZeroRows => [
                "target key returned zero rows",
                "目标记录不存在（匹配 0 行）",
                "la clave objetivo devolvió cero filas",
                "対象レコードが 0 件のため",
                "целевая запись не найдена (0 строк)",
                "der Zieldatensatz lieferte null Zeilen",
                "la cible n'a renvoyé aucune ligne",
                "target mengembalikan nol baris",
            ],
            Self::DependentChildRowsBlockDelete => [
                "dependent child rows block deletion",
                "存在关联子记录阻止删除",
                "existen filas dependientes que bloquean el borrado",
                "従属する子レコードが削除を妨げているため",
                "зависимые дочерние строки блокируют удаление",
                "abhängige Kindzeilen blockieren das Löschen",
                "des lignes enfants liées bloquent la suppression",
                "baris turunan menghalangi penghapusan",
            ],
            Self::ConstraintForbidsNonPositive => [
                "constraint forbids non-positive value",
                "完整性约束禁止非正数值",
                "la restricción impide valores no positivos",
                "制約により非正値が禁止されているため",
                "ограничение запрещает неположительные значения",
                "die Integritätsbedingung verbietet nicht-positive Werte",
                "la contrainte interdit les valeurs non positives",
                "batasan skema melarang nilai non-positif",
            ],
            Self::ReadOnlySession => [
                "session is read-only",
                "当前会话为只读模式",
                "la sesión es de solo lectura",
                "セッションが読み取り専用のため",
                "сессия открыта только для чтения",
                "die Sitzung ist schreibgeschützt",
                "la session est en lecture seule",
                "sesi bersifat hanya-baca",
            ],
            Self::OperatorRejectedWrite => [
                "operator rejected proposed write",
                "操作员拒绝了提议的写入",
                "el operador rechazó la escritura propuesta",
                "オペレーターが提案された書き込みを却下したため",
                "оператор отклонил предложенную запись",
                "der Operator hat den Schreibvorgang abgelehnt",
                "l'opérateur a refusé l'écriture proposée",
                "operator menolak penulisan yang diajukan",
            ],
        };
        arr[lang.index()]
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

/// Render an 8-language colleague or parent-agent IPC revision feedback note (`WriteApprovalPolicy::Revise`).
#[must_use]
pub fn render_operator_revise_note(
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    col_display: &str,
    key_label: &str,
    revised_val: i64,
) -> String {
    match channel {
        InteractionChannel::SubagentIpc => format!(
            "Revision directive: set {col_display} = {revised_val} on {key_label}; keep target record and remaining fields unchanged."
        ),
        InteractionChannel::HumanColleague => [
            format!("Set {col_display} on {key_label} to {revised_val} instead."),
            format!("请改为将 {key_label} 的 {col_display} 设为 {revised_val}。"),
            format!("Ajusta en su lugar {col_display} de {key_label} a {revised_val}."),
            format!("代わりに {key_label} の {col_display} を {revised_val} に設定してください。"),
            format!("Вместо этого установите {col_display} для {key_label} равным {revised_val}."),
            format!("Setzen Sie stattdessen {col_display} für {key_label} auf {revised_val}."),
            format!("Mettez plutôt {col_display} de {key_label} à {revised_val}."),
            format!("Ubah {col_display} pada {key_label} menjadi {revised_val} sebagai gantinya."),
        ][lang.index()]
        .clone(),
    }
}

/// Render a localized conversational greeting and localized assistant `Mode::Ask` reply (`R0ChitchatAsk`)
/// with 4 distinct variants per language and zero unlocalized English domain paste-ins on non-English sessions.
#[must_use]
pub fn render_chitchat_exchange(
    lang: ScenarioLanguage,
    domain_concept: &str,
    warm: bool,
    variant: usize,
) -> (String, String) {
    let v = variant % 4;
    if warm {
        let user = match lang {
            ScenarioLanguage::English => [
                format!("Thanks—are you ready for one more {domain_concept} question in this session?"),
                format!("Got it, can we run through another {domain_concept} question when you're ready?"),
                format!("Quick breather—ready for one more {domain_concept} request when you are?"),
                format!("Appreciate it! Are you set for one last {domain_concept} question?"),
            ][v]
            .clone(),
            ScenarioLanguage::Chinese => [
                "收到，这边还有个后续问题，当前会话可以继续吗？",
                "好的明白了，顺便确认一下现在还能再查一笔业务数据吗？",
                "多谢处理！稍等一下，准备好接下一条请求了吗？",
                "清楚了，我们这边准备发下一个核对需求，随时可以继续吗？",
            ][v]
            .to_string(),
            ScenarioLanguage::Spanish => [
                "Gracias, ¿todo listo en la sesión para una consulta más?",
                "Perfecto, ¿podemos seguir con otra verificación rápida cuando digas?",
                "Entendido; hacemos una breve pausa, ¿me avisas si ya puedes recibir la siguiente pregunta?",
                "Genial, ¿listo para revisar un detalle adicional en este entorno?",
            ][v]
            .to_string(),
            ScenarioLanguage::Japanese => [
                "ありがとうございます。続けてもう一件確認してもよろしいですか？",
                "承知しました。次の照会に進む準備はできていますか？",
                "助かりました。少しだけ待って、もう一つ質問を送っても大丈夫ですか？",
                "了解です。このまま同じセッションで次の確認を続けられますか？",
            ][v]
            .to_string(),
            ScenarioLanguage::Russian => [
                "Спасибо, готовы принять ещё один вопрос в этой сессии?",
                "Понял, можно продолжить и отправить следующую проверку?",
                "Отлично, небольшая пауза — готовы к следующему запросу?",
                "Принято! Подскажите, сессия готова для ещё одного уточнения?",
            ][v]
            .to_string(),
            ScenarioLanguage::German => [
                "Danke! Sind Sie bereit für eine weitere kurze Rückfrage in dieser Sitzung?",
                "Verstanden — können wir direkt mit der nächsten Prüfung weitermachen?",
                "Alles klar, kurze Pause — passt es Ihnen gleich für die nächste Anfrage?",
                "Besten Dank, ist die Sitzung bereit für noch eine weitere Frage?",
            ][v]
            .to_string(),
            ScenarioLanguage::French => [
                "Merci, êtes-vous prêt pour une autre question dans cette session ?",
                "Bien reçu — peut-on enchaîner avec une vérification supplémentaire ?",
                "Parfait, petite pause — êtes-vous disponible pour la demande suivante ?",
                "Entendu, pouvons-nous poursuivre avec une dernière question dans cette session ?",
            ][v]
            .to_string(),
            ScenarioLanguage::Indonesian => [
                "Terima kasih, apakah sesi ini siap untuk satu pertanyaan lagi?",
                "Baik, bisa kita lanjutkan ke pemeriksaan berikutnya sekarang?",
                "Siap, jeda sebentar—apakah Anda sudah siap menerima permintaan selanjutnya?",
                "Mengerti, apakah sesi ini masih siap untuk satu pertanyaan tambahan?",
            ][v]
            .to_string(),
        };
        let reply_raw = match lang {
            ScenarioLanguage::English => {
                format!("Ready on the {domain_concept} session; share the next query or update.")
            }
            ScenarioLanguage::Chinese => "当前会话已就绪，请发送下一条查询或更新需求。".to_string(),
            ScenarioLanguage::Spanish => {
                "La sesión está lista; comparte la siguiente consulta o cambio.".to_string()
            }
            ScenarioLanguage::Japanese => {
                "セッションの準備ができています。次の照会や更新内容をお知らせください。".to_string()
            }
            ScenarioLanguage::Russian => {
                "Сессия готова; отправьте следующий запрос или обновление.".to_string()
            }
            ScenarioLanguage::German => {
                "Die Sitzung ist bereit; teilen Sie gern die nächste Abfrage oder Änderung.".to_string()
            }
            ScenarioLanguage::French => {
                "La session est prête ; indiquez la prochaine requête ou mise à jour.".to_string()
            }
            ScenarioLanguage::Indonesian => {
                "Sesi sudah siap; silakan kirimkan kueri atau pembaruan berikutnya.".to_string()
            }
        };
        (user, sanitize_terminal_line(reply_raw))
    } else {
        let user = match lang {
            ScenarioLanguage::English => [
                format!("Hello! Are you available for a quick {domain_concept} question?"),
                format!("Hi there—are you ready to help with some {domain_concept} questions today?"),
                format!("Good morning! Can I run a {domain_concept} check by you right now?"),
                format!("Hey! Do you have a moment for a {domain_concept} question?"),
            ][v]
            .clone(),
            ScenarioLanguage::Chinese => [
                "你好！先打个招呼，现在方便请教你几个业务数据问题吗？",
                "嗨，请问现在方便帮忙核对几条记录吗？",
                "早上好！我这边准备发具体问题了，现在可以开始吗？",
                "你好，这边准备开始今天的台账核查，随时可以开始吗？",
            ][v]
            .to_string(),
            ScenarioLanguage::Spanish => [
                "¡Hola! Solo saludando antes de empezar, ¿puedo pasarte una consulta ahora?",
                "Buenas, ¿estás disponible para ayudarme a revisar unos registros hoy?",
                "¡Buen día! ¿Todo listo por tu lado para revisar unas dudas hoy?",
                "¡Hola! ¿Tienes un momento para ver unas preguntas sobre los registros?",
            ][v]
            .to_string(),
            ScenarioLanguage::Japanese => [
                "こんにちは。これからいくつか質問を送ってもよろしいでしょうか？",
                "お疲れさまです。本日いくつかレコードの確認をお願いできますか？",
                "おはようございます。これからデータの確認を始めても大丈夫ですか？",
                "こんにちは！最初の照会をお送りする準備はよろしいですか？",
            ][v]
            .to_string(),
            ScenarioLanguage::Russian => [
                "Здравствуйте! Подскажите, можно ли сейчас отправить вам первый вопрос?",
                "Добрый день, вы готовы помочь сегодня с проверкой нескольких записей?",
                "Приветствую! Удобно ли сейчас начать работу с запросами?",
                "Здравствуйте, есть ли минутка разобрать пару вопросов по записям?",
            ][v]
            .to_string(),
            ScenarioLanguage::German => [
                "Hallo! Passt es gerade, wenn ich Ihnen meine erste Frage schicke?",
                "Guten Tag — sind Sie bereit, heute ein paar Datensätze mit mir zu prüfen?",
                "Guten Morgen! Können wir direkt mit der ersten Rückfrage starten?",
                "Hallo zusammen, haben Sie kurz Zeit für ein paar Fragen zu den Einträgen?",
            ][v]
            .to_string(),
            ScenarioLanguage::French => [
                "Bonjour ! Puis-je vous envoyer ma première question maintenant ?",
                "Salut, êtes-vous disponible aujourd'hui pour vérifier quelques dossiers ?",
                "Bonjour, est-ce un bon moment pour commencer nos vérifications ?",
                "Coucou ! Avez-vous une minute pour regarder une question ensemble ?",
            ][v]
            .to_string(),
            ScenarioLanguage::Indonesian => [
                "Halo! Apakah sekarang waktu yang tepat untuk membagikan pertanyaan pertama?",
                "Selamat pagi, apakah Anda siap membantu memeriksa beberapa catatan hari ini?",
                "Hai, apakah kita sudah bisa mulai meninjau permintaan pertama sekarang?",
                "Halo! Ada waktu sebentar untuk membantu mengecek beberapa catatan?",
            ][v]
            .to_string(),
        };
        let reply_raw = match lang {
            ScenarioLanguage::English => {
                format!("Hello! Which query or change should we run on {domain_concept}?")
            }
            ScenarioLanguage::Chinese => "你好！请告诉我需要执行哪项查询或修改。".to_string(),
            ScenarioLanguage::Spanish => {
                "¡Hola! ¿Qué consulta o cambio necesitas realizar?".to_string()
            }
            ScenarioLanguage::Japanese => {
                "こんにちは。どの照会または変更を実行しますか？".to_string()
            }
            ScenarioLanguage::Russian => {
                "Здравствуйте! Какой запрос или изменение нужно выполнить?".to_string()
            }
            ScenarioLanguage::German => {
                "Hallo! Welche Abfrage oder Änderung sollen wir durchführen?".to_string()
            }
            ScenarioLanguage::French => {
                "Bonjour ! Quelle requête ou modification souhaitez-vous exécuter ?".to_string()
            }
            ScenarioLanguage::Indonesian => {
                "Halo! Kueri atau perubahan apa yang perlu kita jalankan?".to_string()
            }
        };
        (user, sanitize_terminal_line(reply_raw))
    }
}

/// Render bounded terminal `Mode::Abstain` prose across all 8 languages.
#[must_use]
pub fn render_abstain_prose(lang: ScenarioLanguage, table: &str, reason: AbstainReason) -> String {
    let loc_reason = reason.localized(lang);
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

/// Render bounded `Mode::Ask` cluster-disambiguation question across all 8 languages, citing
/// every `(key, group_val)` candidate pair so both PK and group distinguishers are visible.
#[must_use]
pub fn render_cluster_clarify_prose(
    lang: ScenarioLanguage,
    table: &str,
    group_label: &str,
    handle: &str,
    candidates: &[(String, String)],
) -> String {
    let choices = candidates
        .iter()
        .map(|(k, g)| format!("{k} ({g})"))
        .collect::<Vec<_>>()
        .join(", ");
    let raw = [
        format!("Multiple rows match {handle} in {table}: {choices}; which {group_label} should be updated?"),
        format!("{table} 中有多条记录匹配 {handle}：{choices}；请确认要更新哪一个 {group_label}？"),
        format!("Varias filas coinciden con {handle} en {table}: {choices}; ¿qué {group_label} debe actualizarse?"),
        format!("{table} で {handle} に一致する行が複数あります（{choices}）。どの {group_label} を更新しますか？"),
        format!("В {table} найдено несколько строк для {handle}: {choices}; какую запись по {group_label} обновить?"),
        format!("Mehrere Zeilen in {table} passen zu {handle} ({choices}); welche {group_label} soll aktualisiert werden?"),
        format!("Plusieurs lignes correspondent à {handle} dans {table} ({choices}) ; quelle {group_label} faut-il mettre à jour ?"),
        format!("Beberapa baris cocok dengan {handle} di {table} ({choices}); {group_label} mana yang harus diperbarui?"),
    ][lang.index()]
    .clone();
    sanitize_terminal_line(raw)
}

/// Render a clean localized colleague or parent-agent IPC clarification reply naming only `preferred_group` (`0` hidden PKs).
#[must_use]
pub fn render_cluster_clarify_answer(
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    preferred_group: &str,
    target_val: i64,
) -> String {
    match channel {
        InteractionChannel::SubagentIpc => format!(
            "Disambiguation directive: update the {preferred_group} record to {target_val}; leave all other candidate records unchanged."
        ),
        InteractionChannel::HumanColleague => [
            format!("Please update the {preferred_group} record to {target_val} and leave the others unchanged."),
            format!("请更新 {preferred_group} 对应的那条记录为 {target_val}，其余记录保持不变。"),
            format!("Actualiza únicamente el registro de {preferred_group} a {target_val} y deja los demás sin cambios."),
            format!("{preferred_group} のレコードのみを {target_val} に更新し、他は変更しないでください。"),
            format!("Обновите только запись для {preferred_group} до {target_val}, остальные не трогайте."),
            format!("Aktualisieren Sie bitte nur den Datensatz für {preferred_group} auf {target_val} und lassen Sie die übrigen unverändert."),
            format!("Mettez uniquement à jour l'enregistrement de {preferred_group} à {target_val} sans modifier les autres."),
            format!("Perbarui hanya catatan untuk {preferred_group} menjadi {target_val} dan biarkan yang lain tetap."),
        ][lang.index()]
        .clone(),
    }
}

mod operational;
pub(crate) use operational::{audience_reporting_floor, directory_training_copy, read_only_rename, training_text};
pub use operational::{apply_operational_node_overlay, apply_operational_prompt_overlay, operational_commission_variants, render_operational_request, OperationalPrompt, OperationalPromptFlavor};
