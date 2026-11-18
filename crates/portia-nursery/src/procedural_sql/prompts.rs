//! Multilingual (`8` languages via [`ScenarioLanguage`]) and varied-opening (`9` English openings)
//! prompt, operator-revision, and bounded terminal-prose renderer for [`super`].

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub use crate::nursery_scenario::ScenarioLanguage;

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
/// prose (`<= 32` lines, `<= 2,400` chars, allowing normal `\n\n` bulleted result lists and
/// plain-text `<` / `>` inequality explanations like `CHECK (col > 0)`).
pub fn validate_terminal_prose_contract(payload: &str) -> Result<()> {
    validate_terminal_prose_wire_safety(payload)?;
    let line_count = payload.lines().count();
    if line_count == 0 || line_count > 32 || payload.contains('\r') || payload.chars().count() > 2_400 {
        bail!("terminal prose exceeds concise 32-line / 2,400-char bound: {payload:?}");
    }
    Ok(())
}

/// Validate wire-framing safety for `NodeEvalVerdict::Cleared` terminal prose: allows natural
/// blank paragraph lines (`\n\n`), multi-row result tables (`> 16` lines), and plain-text `<` / `>`
/// comparison symbols while still rejecting empty payloads, raw JSON object dumps, and ChatML/XML
/// control-tag leaks.
pub fn validate_terminal_prose_wire_safety(payload: &str) -> Result<()> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        bail!("empty terminal prose payload");
    }
    if trimmed.starts_with('{') {
        bail!("terminal prose started with raw JSON object brace: {payload:?}");
    }
    if payload.contains('\0')
        || payload.contains("<|")
        || payload.contains("|>")
        || payload.contains("</")
        || payload.contains("<tool_")
        || payload.contains("<sql>")
    {
        bail!("terminal prose leaked wire control tags: {payload:?}");
    }
    if payload.chars().count() > 4_096 {
        bail!(
            "terminal prose exceeded 4,096-char wire safety cap ({} chars)",
            payload.chars().count()
        );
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

/// Render an 8-language operator revision feedback note (`WriteApprovalPolicy::Revise`).
#[must_use]
pub fn render_operator_revise_note(
    lang: ScenarioLanguage,
    col_display: &str,
    key_label: &str,
    revised_val: i64,
) -> String {
    match lang {
        ScenarioLanguage::English => {
            format!("Set {col_display} on {key_label} to {revised_val} instead.")
        }
        ScenarioLanguage::Chinese => {
            format!("请改为将 {key_label} 的 {col_display} 设为 {revised_val}。")
        }
        ScenarioLanguage::Spanish => {
            format!("Ajusta en su lugar {col_display} de {key_label} a {revised_val}.")
        }
        ScenarioLanguage::Japanese => {
            format!("代わりに {key_label} の {col_display} を {revised_val} に設定してください。")
        }
        ScenarioLanguage::Russian => {
            format!("Вместо этого установите {col_display} для {key_label} равным {revised_val}.")
        }
        ScenarioLanguage::German => {
            format!("Setzen Sie stattdessen {col_display} für {key_label} auf {revised_val}.")
        }
        ScenarioLanguage::French => {
            format!("Mettez plutôt {col_display} de {key_label} à {revised_val}.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Ubah {col_display} pada {key_label} menjadi {revised_val} sebagai gantinya.")
        }
    }
}

/// Render a localized conversational greeting and assistant `Mode::Ask` reply (`R0ChitchatAsk`).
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
        let reply = sanitize_terminal_line(format!(
            "Ready on the {domain_concept} session; share the next query or update."
        ));
        (user, reply)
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
        let reply = sanitize_terminal_line(format!(
            "Hello! Which query or change should we run on {domain_concept}?"
        ));
        (user, reply)
    }
}

/// Render bounded terminal `Mode::Result` prose across all 8 languages.
#[must_use]
pub fn render_result_prose(lang: ScenarioLanguage, table: &str, detail: &str) -> String {
    let raw = match lang {
        ScenarioLanguage::English => format!("Completed on {table}: {detail}."),
        ScenarioLanguage::Chinese => format!("已完成 {table} 操作：{detail}。"),
        ScenarioLanguage::Spanish => format!("Completado en {table}: {detail}."),
        ScenarioLanguage::Japanese => format!("{table} の処理を完了しました: {detail}。"),
        ScenarioLanguage::Russian => format!("Выполнено для {table}: {detail}."),
        ScenarioLanguage::German => format!("Abgeschlossen für {table}: {detail}."),
        ScenarioLanguage::French => format!("Terminé sur {table} : {detail}."),
        ScenarioLanguage::Indonesian => format!("Selesai pada {table}: {detail}."),
    };
    sanitize_terminal_line(raw)
}

/// Render bounded terminal `Mode::Abstain` prose across all 8 languages.
#[must_use]
pub fn render_abstain_prose(lang: ScenarioLanguage, table: &str, reason: &str) -> String {
    let raw = match lang {
        ScenarioLanguage::English => format!("Abstaining on {table}: {reason}; zero rows modified."),
        ScenarioLanguage::Chinese => format!("在 {table} 上中止操作：{reason}；未修改任何行。"),
        ScenarioLanguage::Spanish => {
            format!("Abstención en {table}: {reason}; cero filas modificadas.")
        }
        ScenarioLanguage::Japanese => {
            format!("{table} での変更を中止します: {reason}（変更行数 0）。")
        }
        ScenarioLanguage::Russian => {
            format!("Отказ от изменения {table}: {reason}; изменено 0 строк.")
        }
        ScenarioLanguage::German => format!("Abbruch bei {table}: {reason}; 0 Zeilen geändert."),
        ScenarioLanguage::French => {
            format!("Abstention sur {table} : {reason} ; aucune ligne modifiée.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Membatalkan perubahan pada {table}: {reason}; 0 baris diubah.")
        }
    };
    sanitize_terminal_line(raw)
}

/// Render bounded `Mode::Ask` twin-disambiguation question across all 8 languages.
#[must_use]
pub fn render_twin_clarify_prose(
    lang: ScenarioLanguage,
    table: &str,
    handle: &str,
    k_a: &str,
    k_b: &str,
) -> String {
    let raw = match lang {
        ScenarioLanguage::English => {
            format!("Multiple rows match {handle} in {table} ({k_a} vs {k_b}); which key should be updated?")
        }
        ScenarioLanguage::Chinese => {
            format!("{table} 中有多行匹配 {handle}（{k_a} 与 {k_b}）；请确认要更新哪一个主键？")
        }
        ScenarioLanguage::Spanish => {
            format!("Varias filas coinciden con {handle} en {table} ({k_a} frente a {k_b}); ¿qué clave debe actualizarse?")
        }
        ScenarioLanguage::Japanese => {
            format!("{table} で {handle} に一致する行が複数あります（{k_a} と {k_b}）。どちらを更新しますか？")
        }
        ScenarioLanguage::Russian => {
            format!("В {table} найдено несколько строк для {handle} ({k_a} и {k_b}); какой ключ обновить?")
        }
        ScenarioLanguage::German => {
            format!("Mehrere Zeilen in {table} passen zu {handle} ({k_a} vs. {k_b}); welcher Schlüssel soll aktualisiert werden?")
        }
        ScenarioLanguage::French => {
            format!("Plusieurs lignes correspondent à {handle} dans {table} ({k_a} ou {k_b}) ; quelle clé mettre à jour ?")
        }
        ScenarioLanguage::Indonesian => {
            format!("Beberapa baris cocok dengan {handle} di {table} ({k_a} vs {k_b}); kunci mana yang harus diperbarui?")
        }
    };
    sanitize_terminal_line(raw)
}
