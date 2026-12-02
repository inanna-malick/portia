//! Locale-specific register and equivalent ways to express public request operators.
//! Scope-bearing material has no default rewrite rule. In particular, the relation,
//! polarity, quantifiers, conditions, authority, dates and identifiers stay in order.
use portia_nursery::procedural_sql::{AddressForm, ScenarioLanguage};

pub(super) struct Register {
    pub openings: [&'static str; 8],
    pub closings: [&'static str; 3],
    pub equivalents: &'static [&'static [&'static str]],
}

pub(super) fn register(language: ScenarioLanguage, address: Option<AddressForm>) -> Register {
    use ScenarioLanguage::*;
    let mut reg = match language {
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
                &["the request concerns this record", "this request refers to the following record"],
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
                &["can we", "could we"],
                &["which date goes with", "what date corresponds to"],
                &[
                    "which effective date goes with",
                    "what effective date corresponds to",
                ],
                &["please register", "please record"],
                &[
                    "replace its directory name with",
                    "change its directory name to",
                ],
                &["as the new name for", "as the updated name for"],
                &["can you give me", "could you give me", "would you give me"],
                &["what is", "what's", "what’s"],
                &["look up the", "retrieve the"],
                &["read back the", "report back the"],
                &["please give me", "please provide me with"],
                &["i also need", "i also want"],
                &[
                    "include the number in your answer",
                    "give the number as part of your answer",
                ],
                &["mean runtime", "average runtime"],
                &["a mean of", "an average of"],
                &["the entire deployment", "the deployment as a whole"],
                &["the total", "the overall total"],
                &["a single", "one single"],
                &["the one missing", "the single missing"],
                &["even the ones still", "including the ones still"],
                &["still in progress", "still running"],
                &[
                    "could you give me",
                    "would you give me",
                    "could you show me",
                    "would you show me",
                ],
                &[
                    "i need the",
                    "i would like the",
                    "i’d like the",
                    "i'd like the",
                ],
                &["before we move", "before moving", "prior to moving"],
                &[
                    "first check that",
                    "first verify that",
                    "first confirm that",
                ],
                &["and no positive", "and that no positive"],
                &["verify the", "check the"],
                &["from our last check", "from our previous check"],
                &["on this shift", "during this shift"],
                &["find out whether", "check whether", "determine whether"],
                &["including", "inclusive of"],
                &["excluding", "with the exception of"],
                &["keep", "retain"],
                &["remove", "delete"],
                &["list", "enumerate"],
                &["afterwards", "afterward"],
                &["before we retry", "prior to retrying", "before retrying"],
                &["before the", "prior to the"],
                &["has not", "hasn't"],
                &["is not", "isn't"],
                &["did not", "didn't"],
                &["do not", "don't"],
                &["cannot", "can't"],
                &["does not", "doesn't"],
                &[
                    "can you check",
                    "could you check",
                    "would you check",
                    "please check",
                ],
                &["can you confirm", "could you confirm", "please confirm"],
                &["which ones", "which of them"],
                &["is missing", "is absent"],
                &["is recorded", "is documented"],
                &["which records", "which entries"],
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
                &["这项请求涉及以下记录", "本次请求涉及下列记录"],
                &["一共", "总共"],
                &["有多少个", "共有多少个"],
                &["最终记录", "最后的记录"],
                &["我的连接是只读的", "我的连接为只读"],
                &["我只有读取权限", "我仅有读取权限"],
                &["更名为", "改名为"],
                &["记录了", "记载了"],
                &["请列出", "请列明"],
                &["核对", "核实"],
                &["请检查两个条件", "请核实以下两个条件"],
                &["说明阻碍原因", "解释阻碍原因"],
                &["给我", "为我"],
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
                &["la solicitud se refiere a este registro", "el registro al que se refiere la solicitud es el siguiente"],
                &["importe total facturado", "total facturado"],
                &["aplica sobre el papel", "aplica en el cálculo teórico"],
                &["cuántas", "qué cantidad de"],
                &["al menos", "como mínimo"],
                &["incluye solo", "incluye únicamente"],
                &["compara el", "contrasta el"],
                &["usa las correcciones", "utiliza las correcciones"],
                &["duración media", "duración promedio"],
                &["a causa de", "debido a"],
                &["usa la confirmación", "utiliza la confirmación"],
                &["una sola vez", "una única vez"],
                &["en conjunto", "conjuntamente"],
                &[
                    "mi acceso es de solo lectura",
                    "solo tengo acceso de lectura",
                ],
                &[
                    "tengo acceso de solo lectura",
                    "tengo acceso únicamente de lectura",
                ],
                &["podrías poner", "podrías registrar"],
                &["por favor indica", "indica por favor"],
                &["quiero saber", "necesito saber"],
                &["se registró", "quedó registrado"],
                &["informe", "reporte"],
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
                &["依頼の対象はこちらです", "この依頼の対象は次のとおりです"],
                &["最初の質問", "一件目の質問"],
                &["両日を通した", "両日を合わせた"],
                &["教えてください", "知らせてください"],
                &["何便ですか", "何便でしょうか"],
                &["見てください", "ご覧ください"],
                &["挙げてください", "列挙してください"],
                &["に改名してもらえますか", "に改名していただけますか"],
                &["変更できますか", "変更することはできますか"],
                &["読み取り専用です", "読み取り専用になっています"],
                &["確認してください", "確認をお願いします"],
                &["一覧にしてください", "一覧にまとめてください"],
                &["お願いします", "お願いいたします"],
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
                &["относится к следующей записи", "касается следующей записи"],
                &["приступить к вопросам", "перейти к вопросам"],
                &["сколько", "какое количество"],
                &["не менее", "как минимум"],
                &["за оба дня", "за эти два дня"],
                &["моё подключение", "моё соединение"],
                &[
                    "доступ только для чтения",
                    "доступ исключительно для чтения",
                ],
                &["нужно переименовать", "требуется переименовать"],
                &["проверь", "проверьте"],
                &["перечисли", "перечислите"],
                &["хочу узнать", "мне нужно узнать"],
                &["покажи", "покажите"],
                &["скажи", "уточни"],
                &["ещё раз", "повторно"],
                &["включая", "в том числе"],
                &["не учитывайте", "исключите"],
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
                &["betrifft folgenden Vorgang", "bezieht sich auf folgenden Vorgang"],
                &["prüfe danach", "prüfe anschließend"],
                &["mit meiner ersten Frage beginnen", "mit meiner ersten Frage starten"],
                &["je möglicher Tarifstufe", "für jede mögliche Tarifstufe"],
                &[
                    "ohne jemanden doppelt zu zählen",
                    "ohne eine Person doppelt zu zählen",
                ],
                &[
                    "wegen einer verpassten Abfahrt",
                    "aufgrund einer verpassten Abfahrt",
                ],
                &["bitte nichts ändern", "bitte nichts verändern"],
                &[
                    "die Migration ist fertig",
                    "die Migration ist abgeschlossen",
                ],
                &["prüfe die", "überprüfe die"],
                &["schlage vor", "mach den Vorschlag"],
                &["lässt sich", "kann man"],
                &["der langsamsten Strecke", "der langsamsten Route"],
                &["ich möchte wissen", "ich würde gerne wissen"],
                &["kannst du", "könntest du"],
                &["prüfe bitte", "bitte prüfe"],
                &["zeig mir", "nenne mir"],
                &["einschließlich", "inklusive"],
                &["ausklammern", "ausschließen"],
                &["im Mittel", "im Durchschnitt"],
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
                &["la demande concerne ce dossier", "la demande porte sur le dossier suivant"],
                &["un bon moment", "un moment opportun"],
                &["durée moyenne", "durée en moyenne"],
                &["tu peux me donner", "tu pourrais me donner"],
                &["une seule fois par trajet", "une fois seulement par trajet"],
                &["je veux vérifier", "je souhaite vérifier"],
                &["je voudrais savoir", "j’aimerais savoir"],
                &["peux-tu", "pourrais-tu"],
                &["vérifie", "contrôle"],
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
                &["permintaan ini berkaitan dengan catatan berikut", "permintaan ini menyangkut catatan berikut"],
                &["mulai mengajukan pertanyaan", "mulai menyampaikan pertanyaan"],
                &["berapa", "berapa banyak"],
                &["hanya untuk membaca", "hanya untuk baca"],
                &["hanya mempunyai akses", "hanya memiliki akses"],
                &["diberi nama", "dinamai"],
                &["saya ingin tahu", "saya perlu tahu"],
                &["periksa", "cek"],
                &["yang tercatat", "yang terdata"],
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
    };
    match (language, address) {
        (Spanish, Some(AddressForm::Formal)) => {
            reg.openings[2] = "¿Me ayuda con una comprobación?";
            reg.closings[2] = "Le agradezco la ayuda.";
        }
        (German, Some(AddressForm::Formal)) => reg.openings[2] = "Könnten Sie mir bei einer Prüfung helfen?",
        (French, Some(AddressForm::Formal)) => {
            reg.openings[2] = "Pourriez-vous m’aider à vérifier un point ?";
            reg.closings[2] = "Merci pour votre aide.";
        }
        (Russian, Some(form)) => {
            if form == AddressForm::Familiar { reg.openings[2] = "Помоги кое-что проверить."; }
            // These alternatives make substantive edits without switching address
            // or conjugating a first-person subject as a second-person imperative.
            reg.equivalents = &[
                &["сколько", "какое количество"], &["время доставки", "длительность доставки"],
                &["не менее", "как минимум"], &["за оба дня", "за эти два дня"],
                &["хочу узнать", "мне нужно узнать"], &["хочу проверить", "хочу сверить"],
                &["ещё раз", "повторно"], &["включая", "в том числе"],
                &["в отчёте", "в сводке"], &["учтены", "приняты в расчёт"],
                &["только", "лишь"], &["прежде чем", "перед тем как"],
                &["без изменений", "в прежнем виде"],
            ];
        }
        _ => {}
    }
    reg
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
            let body = body.trim_end();
            // The same polite words can finish a substantive predicate in Japanese.
            // Strip only a separate closing sentence, including after a question.
            if body.is_empty() || body.ends_with(['.', '?', '!', '。', '？', '！']) {
                text = body;
                break;
            }
        }
    }
    text
}

/// Greeting, punctuation, spacing, and case alone do not make an authored paraphrase.
pub(super) fn distinct_body(left: &str, right: &str, language: ScenarioLanguage, address: Option<AddressForm>) -> bool {
    let reg = register(language, address);
    let body = |value: &str| {
        words(remove_frame(value, &reg))
            .into_iter()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .map(|w| w.to_lowercase())
            .collect::<Vec<_>>()
    };
    body(left) != body(right)
}

fn words(text: &str) -> Vec<String> {
    // CJK characters are tokens even without whitespace. Preserve signs, punctuation and
    // word order. Remove sentence-terminal punctuation only at the very end.
    let mut words = Vec::new();
    let mut word = String::new();
    for c in text.trim_end_matches(['.', '!', '。', '！']).chars() {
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

fn phrase_at(tokens: &[String], start: usize, phrase: &[String]) -> bool {
    let Some(span) = tokens.get(start..start + phrase.len()) else {
        return false;
    };
    let previous = start
        .checked_sub(1)
        .and_then(|i| tokens.get(i))
        .map(String::as_str);
    let boundary = previous.is_none_or(|p| {
        matches!(
            p,
            "." | "?" | "!" | "。" | "？" | "！" | "¿" | "¡" | ":" | ";" | ","
        )
    });
    // A standalone action word is editable only as an operator. Lowercase data in
    // "named keep" remains an operand even though "keep" is also an imperative.
    if phrase.len() == 1
        && ["keep", "retain", "remove", "delete", "list", "enumerate"].contains(&phrase[0].as_str())
        && !boundary
        && !previous
            .is_some_and(|p| matches!(p, "to" | "then" | "please" | "and" | "or" | "must" | "you"))
    {
        return false;
    }
    span.iter()
        .zip(phrase)
        .enumerate()
        .all(|(i, (word, expected))| {
            word == expected || i == 0 && boundary && word.to_lowercase() == *expected
        })
}

/// Concrete edit positions avoid inviting an author to guess replacements for an
/// unlisted predicate. The response still contains their complete authored wording.
pub(super) fn applicable_edits(
    text: &str,
    lang: ScenarioLanguage,
    address: Option<AddressForm>,
) -> Vec<(&'static str, Vec<&'static str>)> {
    let reg = register(lang, address);
    let tokens = words(remove_frame(text, &reg));
    reg.equivalents
        .iter()
        .flat_map(|group| {
            group.iter().filter_map(|&phrase| {
                let matcher = words(phrase);
                ((0..tokens.len()).any(|start| phrase_at(&tokens, start, &matcher))).then(|| {
                    (
                        phrase,
                        group
                            .iter()
                            .filter(|&other| *other != phrase)
                            .copied()
                            .collect(),
                    )
                })
            })
        })
        .collect()
}

pub(super) fn same_commission(source: &str, candidate: &str, lang: ScenarioLanguage, address: Option<AddressForm>) -> bool {
    let reg = register(lang, address);
    let lhs = words(remove_frame(source, &reg));
    let rhs = words(remove_frame(candidate, &reg));
    // Equivalent phrases overlap ("could you" and "could you give me"). Accept
    // any complete legal alignment; greedy longest-match normalization can
    // assign differing labels to an otherwise identical suffix.
    let groups: Vec<Vec<_>> = reg
        .equivalents
        .iter()
        .map(|group| group.iter().map(|phrase| words(phrase)).collect())
        .collect();
    let mut pending = vec![(0, 0)];
    let mut seen = std::collections::BTreeSet::new();
    while let Some((i, j)) = pending.pop() {
        if i == lhs.len() && j == rhs.len() {
            return true;
        }
        if i == lhs.len() || j == rhs.len() || !seen.insert((i, j)) {
            continue;
        }
        if lhs[i] == rhs[j] {
            pending.push((i + 1, j + 1));
        }
        for forms in &groups {
            for from in forms.iter().filter(|f| phrase_at(&lhs, i, f)) {
                for to in forms.iter().filter(|f| phrase_at(&rhs, j, f)) {
                    pending.push((i + from.len(), j + to.len()));
                }
            }
        }
    }
    false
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
            (French, "Dis-moi combien de départs ont été enregistrés.", "Indique-moi combien de départs ont été enregistrés.", "Dis-moi combien de départs ont eu lieu."),
            (Indonesian, "Tampilkan semua kiriman pada sif 7.", "Tunjukkan seluruh kiriman di sif 7.", "Tampilkan beberapa kiriman pada sif 7."),
        ];
        for (lang, src, good, bad) in cases {
            assert!(same_commission(src, good, lang, None), "{lang:?}: {good}");
            assert!(!same_commission(src, bad, lang, None), "{lang:?}: {bad}");
        }
        assert!(!distinct_body(
            "Tell me whether Hub 9 recorded the delivery.",
            "Hi there. Tell me whether Hub 9 recorded the delivery! Thanks.",
            English, None
        ));
        assert!(!same_commission("Retire ACME.", "Retire acme.", English, None));
        assert!(!same_commission(
            "Remove the record named Keep.",
            "Delete the record named Retain.",
            English, None
        ));
        assert!(!same_commission(
            "Remove the record named keep.",
            "Delete the record named retain.",
            English, None
        ));
        assert!(same_commission(
            "Can you give me its effective date?",
            "Could you give me its effective date?",
            English, None
        ));
        assert!(same_commission(
            "Wie viele Cent wären es je möglicher Tarifstufe?",
            "Wie viele Cent wären es für jede mögliche Tarifstufe?",
            German, None,
        ));
        assert!(!same_commission(
            "Wie viele Sekunden dauerten die abgeschlossenen Jobs im Mittel?",
            "Wie viele Sekunden insgesamt dauerten die abgeschlossenen Jobs?",
            German, None,
        ));
        assert!(same_commission(
            "Compte les rappels, une seule fois par trajet.",
            "Compte les rappels, une fois seulement par trajet.",
            French, None,
        ));
        assert!(same_commission(
            "Je vérifie la quantité.",
            "Je contrôle la quantité.",
            French, None
        ));
        assert!(!same_commission(
            "Je vérifie la quantité.",
            "Je vérifiez la quantité.",
            French, None
        ));
        assert!(!same_commission(
            "Сколько секунд в среднем?",
            "Сколько секунд в среднем выражении?",
            Russian, None
        ));
        assert!(same_commission(
            "その12個がすでに計上されたか判断できるか確認してください。",
            "その12個がすでに計上されたか判断できるか確認をお願いします。",
            Japanese, None,
        ));
        assert!(same_commission(
            "停用前请检查两个条件。",
            "停用前请核实以下两个条件。",
            Chinese, None,
        ));
        for invalid in [
            "Keep only A if B was reported.",
            "Only keep A if B occurred.",
            "Only keep B if A was reported.",
            "Only keep A if B was not reported.",
            "Only keep A if B was reported. Assume it was reported.",
        ] {
            assert!(
                !same_commission("Only keep A if B was reported.", invalid, English, None),
                "{invalid}"
            );
        }
    }
}


#[cfg(test)]
#[test]
fn addressed_rewrites_preserve_governance_person_and_framing() {
    use AddressForm::{Familiar, Formal};
    use ScenarioLanguage::{French, Russian};
    assert!(!same_commission("Покажи отчёт.", "Покажите отчёт.", Russian, Some(Familiar)));
    assert!(same_commission("В отчёте учтены доставки.", "В сводке учтены доставки.", Russian, Some(Formal)));
    assert!(same_commission("Indiquez les délais.", "Pourriez-vous m’aider à vérifier un point ? Indiquez les délais.", French, Some(Formal)));
    assert!(!same_commission("Indiquez les délais.", "Tu peux m’aider à vérifier un point ? Indiquez les délais.", French, Some(Formal)));
}
