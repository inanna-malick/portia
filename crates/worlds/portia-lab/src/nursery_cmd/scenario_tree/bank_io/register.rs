//! Locale-specific register and equivalent ways to express public request operators.
//! Scope-bearing material has no default rewrite rule. In particular, the relation,
//! polarity, quantifiers, conditions, authority, dates and identifiers stay in order.
use portia_nursery::procedural_sql::{PersonaCard, ScenarioLanguage};

pub(super) struct Register {
    pub openings: [&'static str; 8],
    pub closings: [&'static str; 3],
    pub equivalents: &'static [&'static [&'static str]],
}

pub(super) fn register(language: ScenarioLanguage) -> Register {
    use ScenarioLanguage::*;
    match language {
        English => Register {
            openings: [
                "",
                "Hey, quick question.",
                "Could you help me check something?",
                "Following up from my shift.",
                "I'm putting together a report.",
                "A request came in from our team.",
                "Hi there.",
                "I'm reviewing this case.",
            ],
            closings: ["Thanks.", "Much appreciated.", "Thank you for checking."],
            equivalents: &[
                &["how many", "what number of", "what is the count of"],
                &[
                    "show me",
                    "tell me",
                    "let me know",
                    "could you tell me",
                    "i need to know",
                    "i would like to know",
                ],
                &["can you", "could you", "would you"],
                &["on this shift", "during this shift"],
                &["find out whether", "check whether", "determine whether"],
                &["including", "inclusive of"],
                &["excluding", "with the exception of"],
                &["keep", "retain"],
                &["remove", "delete"],
                &["list", "enumerate"],
                &["afterwards", "afterward"],
                &["before", "prior to"],
                &["again", "once more"],
                &["any matching", "any corresponding"],
                &["were on the roster", "appeared on the roster"],
                &["were scheduled", "were planned"],
                &["between midnight and", "from midnight until"],
                &[
                    "exclude test scans",
                    "leave out test scans",
                    "ignore test scans",
                ],
                &[
                    "including an empty list if there are none",
                    "returning an empty list if there are no matches",
                ],
                &["how long", "for how much time"],
                &["only if", "only on condition that"],
                &["at least", "no fewer than"],
                &["at most", "no more than"],
                &["do not change", "leave unchanged"],
                &["as of", "as at"],
            ],
        },
        Chinese => Register {
            openings: [
                "",
                "嗨，问个事。",
                "帮我核对件事。",
                "我在跟进交班事项。",
                "我在整理报告。",
                "团队那边有个请求。",
                "你好。",
                "我在复核这个情况。",
            ],
            closings: ["谢谢。", "麻烦了。", "多谢帮忙。"],
            equivalents: &[
                &["一共", "总共"],
                &["请告诉我", "我想知道"],
                &["全部", "所有"],
                &["包括", "包含"],
                &["不算", "不计入"],
                &["再次", "再一次"],
                &["平均耗时", "平均用时"],
                &["从午夜到", "自午夜至"],
            ],
        },
        Spanish => Register {
            openings: [
                "",
                "Hola, una consulta.",
                "¿Me ayudas con una comprobación?",
                "Estoy retomando el turno.",
                "Estoy preparando un informe.",
                "El equipo me ha pasado una petición.",
                "Buenas.",
                "Estoy revisando este caso.",
            ],
            closings: ["Gracias.", "Muchas gracias.", "Te agradezco la ayuda."],
            equivalents: &[
                &["cuántas", "qué cantidad de"],
                &["dime", "indícame"],
                &["muestra", "enseña"],
                &["incluyendo", "con inclusión de"],
                &["excluye", "deja fuera"],
                &["de nuevo", "otra vez"],
                &["en promedio", "de media"],
                &["antes de", "con anterioridad a"],
                &["durante", "a lo largo de"],
            ],
        },
        Japanese => Register {
            openings: [
                "",
                "ちょっと質問です。",
                "確認をお願いします。",
                "引き継ぎの件です。",
                "報告書をまとめています。",
                "チームからの依頼です。",
                "こんにちは。",
                "この件を見直しています。",
            ],
            closings: [
                "お願いします。",
                "ありがとうございます。",
                "よろしくお願いします。",
            ],
            equivalents: &[
                &["教えてください", "知らせてください"],
                &["含めて", "含め"],
                &["除いてください", "除外してください"],
                &["全件", "すべての件"],
                &["もう一度", "再度"],
                &["時点で", "段階で"],
            ],
        },
        Russian => Register {
            openings: [
                "",
                "Привет, есть вопрос.",
                "Помогите кое-что проверить.",
                "Вернусь к вопросу со смены.",
                "Я готовлю отчёт.",
                "От команды пришёл запрос.",
                "Добрый день.",
                "Я перепроверяю этот случай.",
            ],
            closings: ["Спасибо.", "Благодарю.", "Спасибо за помощь."],
            equivalents: &[
                &["сколько", "какое количество"],
                &["покажи", "покажите"],
                &["скажи", "уточни"],
                &["ещё раз", "повторно"],
                &["включая", "в том числе"],
                &["не учитывайте", "исключите"],
                &["в среднем", "в среднем выражении"],
                &["с полуночи", "начиная с полуночи"],
            ],
        },
        German => Register {
            openings: [
                "",
                "Hallo, kurze Frage.",
                "Könntest du mir bei einer Prüfung helfen?",
                "Ich komme auf die Übergabe zurück.",
                "Ich bereite einen Bericht vor.",
                "Unser Team hat eine Anfrage.",
                "Guten Tag.",
                "Ich prüfe diesen Fall.",
            ],
            closings: ["Danke.", "Vielen Dank.", "Danke fürs Nachsehen."],
            equivalents: &[
                &["wie viele", "wie viele insgesamt"],
                &["zeig mir", "nenne mir"],
                &["einschließlich", "inklusive"],
                &["ausklammern", "ausschließen"],
                &["im mittel", "im durchschnitt"],
                &["erneut", "noch einmal"],
                &["während der schicht", "im laufe der schicht"],
                &["gesamten", "kompletten"],
            ],
        },
        French => Register {
            openings: [
                "",
                "Salut, petite question.",
                "Tu peux m’aider à vérifier un point ?",
                "Je reprends le dossier de l’équipe.",
                "Je prépare un rapport.",
                "L’équipe m’a transmis une demande.",
                "Bonjour.",
                "Je revois ce dossier.",
            ],
            closings: ["Merci.", "Merci beaucoup.", "Merci pour ton aide."],
            equivalents: &[
                &["combien de", "quel nombre de"],
                &["indique-moi", "dis-moi"],
                &["montre-moi", "présente-moi"],
                &["y compris", "en incluant"],
                &["écarte", "exclus"],
                &["de nouveau", "encore une fois"],
                &["pendant", "au cours de"],
                &["la totalité du", "l’ensemble du"],
            ],
        },
        Indonesian => Register {
            openings: [
                "",
                "Halo, mau tanya.",
                "Bisa bantu saya memeriksa sesuatu?",
                "Saya menindaklanjuti serah terima sif.",
                "Saya sedang menyusun laporan.",
                "Ada permintaan dari tim.",
                "Selamat siang.",
                "Saya sedang meninjau kasus ini.",
            ],
            closings: ["Terima kasih.", "Makasih.", "Terima kasih atas bantuannya."],
            equivalents: &[
                &["berapa", "berapa banyak"],
                &["tampilkan", "tunjukkan"],
                &["termasuk", "mencakup"],
                &["abaikan", "jangan hitung"],
                &["sekali lagi", "kembali"],
                &["seluruh", "semua"],
                &["setelah", "sesudah"],
                &["pada sif", "di sif"],
                &["hingga", "sampai"],
            ],
        },
    }
}

pub(super) fn remove_frame<'a>(mut text: &'a str, reg: &Register) -> &'a str {
    text = text.trim();
    for opening in &reg.openings[1..] {
        if let Some(body) = text.strip_prefix(opening) {
            text = body.trim_start();
            break;
        }
    }
    for closing in &reg.closings {
        if let Some(body) = text.strip_suffix(closing) {
            text = body.trim_end();
            break;
        }
    }
    text
}

pub(super) fn persona_prompt(text: &str, language: ScenarioLanguage, card: PersonaCard) -> String {
    let reg = register(language);
    let i = PersonaCard::ALL
        .iter()
        .position(|p| *p == card)
        .expect("complete persona inventory");
    let body = remove_frame(text, &reg);
    let frame = reg.openings[i];
    if frame.is_empty() {
        return body.to_owned();
    }
    format!("{frame} {body}")
}

fn words(text: &str) -> Vec<String> {
    // CJK characters are tokens even without whitespace. Preserve signs, punctuation and
    // word order. Remove sentence-terminal punctuation only at the very end.
    let mut words = Vec::new();
    let mut word = String::new();
    for c in text
        .trim_end_matches(['.', '!', '。', '！'])
        .chars()
        .flat_map(char::to_lowercase)
    {
        if portia_nursery::procedural_sql::SqlPromptLexemeScanner::is_word_script_char(c) {
            word.push(c);
        } else {
            if !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
            if !c.is_whitespace() {
                words.push(c.to_string());
            }
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

fn kernel(value: &str, reg: &Register) -> Vec<String> {
    let mut tokens = words(remove_frame(value, reg));
    let mut rules: Vec<_> = reg
        .equivalents
        .iter()
        .enumerate()
        .flat_map(|(i, group)| {
            group
                .iter()
                .map(move |variant| (words(variant), format!("#{i}")))
        })
        .collect();
    rules.sort_by_key(|(tokens, _)| std::cmp::Reverse(tokens.len()));
    let mut result = Vec::new();
    let mut pos = 0;
    while pos < tokens.len() {
        if let Some((from, label)) = rules
            .iter()
            .find(|(from, _)| tokens[pos..].starts_with(from))
        {
            pos += from.len();
            result.push(label.clone());
        } else {
            result.push(std::mem::take(&mut tokens[pos]));
            pos += 1;
        }
    }
    result
}

pub(super) fn same_commission(source: &str, candidate: &str, lang: ScenarioLanguage) -> bool {
    let reg = register(lang);
    kernel(source, &reg) == kernel(candidate, &reg)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn localized_paraphrases_preserve_scope_and_reject_neighboring_commissions() {
        use ScenarioLanguage::*;
        let cases = [
            (English, "Tell me whether Hub 9 recorded the delivery, only if confirmed.", "I need to know whether Hub 9 recorded the delivery, only on condition that confirmed.", "Tell me whether Hub 9 made the delivery, only if confirmed."),
            (Chinese, "测试扫码不算。总共多少趟？", "测试扫码不计入。一共多少趟？", "测试扫码也算。总共多少趟？"),
            (Spanish, "Dime si hubo una salida. Excluye los escaneos de prueba.", "Indícame si hubo una salida. Deja fuera los escaneos de prueba.", "Dime si hubo una salida. Incluye los escaneos de prueba."),
            (Japanese, "シフト7の合計を教えてください。", "シフト7の合計を知らせてください。", "シフト8の合計を教えてください。"),
            (Russian, "Покажи отчёт, включая смену 7.", "Покажите отчёт, в том числе смену 7.", "Покажи отчёт, исключая смену 7."),
            (German, "Nenne mir den Mittelwert, einschließlich Schicht 7.", "Zeig mir den Mittelwert, inklusive Schicht 7.", "Nenne mir den Mittelwert, ohne Schicht 7."),
            (French, "Dis-moi combien de départs ont été enregistrés.", "Indique-moi quel nombre de départs ont été enregistrés.", "Dis-moi combien de départs ont eu lieu."),
            (Indonesian, "Tampilkan semua kiriman pada sif 7.", "Tunjukkan seluruh kiriman di sif 7.", "Tampilkan beberapa kiriman pada sif 7."),
        ];
        for (lang, src, good, bad) in cases {
            assert!(same_commission(src, good, lang), "{lang:?}: {good}");
            assert!(!same_commission(src, bad, lang), "{lang:?}: {bad}");
        }
        for invalid in [
            "Keep only A if B was reported.",
            "Only keep A if B occurred.",
            "Only keep B if A was reported.",
            "Only keep A if B was not reported.",
            "Only keep A if B was reported. Assume it was reported.",
        ] {
            assert!(
                !same_commission("Only keep A if B was reported.", invalid, English),
                "{invalid}"
            );
        }
    }
}
