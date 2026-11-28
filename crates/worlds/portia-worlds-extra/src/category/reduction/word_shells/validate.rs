//! Pure `H = 0` structural, placeholder, numeral, verbal-multiplier, and `LexiconDisjoint`
//! validation for `WordProblemShell` and `WordProblemShellBank`.

use std::collections::BTreeSet;

use super::lexicon_tables::{
    expand_english_stem_variants, BANNED_DE_WORDS, BANNED_EN_WORDS, BANNED_ES_WORDS,
    BANNED_FR_WORDS, CJK_NUMERAL_CHARACTERS, GSM8K_CLICHE_STEMS,
};
use super::{
    WordProblemDagShape, WordProblemFraming, WordProblemShell, WordProblemShellBank,
    WordShellError, WordShellLanguage, LUNA_WORD_SHELL_BANK_SCHEMA_VERSION,
};
use crate::category::lexicon::partition_stem_inventory;
use crate::category::tape::CategoryPartition;

/// Extract `(slot_tokens, stripped_text)` by replacing valid `{A}`..`{Z}` placeholders with
/// `" SLOTVAL "` and flagging any malformed `{` or `}` delimiters.
fn extract_placeholders_and_strip(
    shell_id: &str,
    template: &str,
) -> Result<(Vec<String>, String), WordShellError> {
    let mut slots = Vec::new();
    let mut stripped = String::with_capacity(template.len() + 16);
    let mut chars = template.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '{' {
            let mut name = String::new();
            let mut closed = false;
            for inner in chars.by_ref() {
                if inner == '}' {
                    closed = true;
                    break;
                }
                name.push(inner);
            }
            if !closed || name.is_empty() || !name.chars().all(|c| c.is_ascii_uppercase()) {
                return Err(WordShellError::InvalidShell {
                    shell_id: shell_id.to_owned(),
                    detail: format!("malformed brace token {{{name}}} in template"),
                });
            }
            slots.push(name);
            stripped.push_str(" SLOTVAL ");
        } else if ch == '}' {
            return Err(WordShellError::InvalidShell {
                shell_id: shell_id.to_owned(),
                detail: "unmatched closing '}' in template".to_owned(),
            });
        } else {
            stripped.push(ch);
        }
    }

    Ok((slots, stripped))
}

/// Validate a single [`WordProblemShell`] against all structural, placeholder, numeral, and
/// multilingual verbal-modifier invariants.
pub fn validate_word_problem_shell(shell: &WordProblemShell) -> Result<(), WordShellError> {
    if !shell.partition.permits_primary_fit_or_dev_render() {
        return Err(WordShellError::ForbiddenPartition {
            partition: shell.partition,
        });
    }
    if shell.shell_id.trim().is_empty() {
        return Err(WordShellError::InvalidShell {
            shell_id: shell.shell_id.clone(),
            detail: "shell_id must be non-empty".to_owned(),
        });
    }
    if shell.has_distractor != shell.framing.requires_distractor() {
        return Err(WordShellError::InvalidShell {
            shell_id: shell.shell_id.clone(),
            detail: format!(
                "has_distractor={} mismatches framing {:?}",
                shell.has_distractor, shell.framing
            ),
        });
    }
    for noun in &shell.noun_triple {
        let trimmed = noun.trim();
        if trimmed.is_empty() || !trimmed.chars().all(|c| c.is_ascii_alphabetic()) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!("invalid ASCII domain noun {noun:?} in noun_triple"),
            });
        }
        let stems = expand_english_stem_variants(trimmed);
        for cliche in GSM8K_CLICHE_STEMS {
            if stems.contains(*cliche) {
                return Err(WordShellError::LexiconCollision {
                    stem: trimmed.to_owned(),
                    detail: format!("collides with GSM8K cliche stem {cliche:?}"),
                });
            }
        }
    }

    let trimmed_tmpl = shell.template.trim();
    if trimmed_tmpl.chars().count() < 30 || trimmed_tmpl.chars().count() > 1_000 {
        return Err(WordShellError::InvalidShell {
            shell_id: shell.shell_id.clone(),
            detail: format!(
                "template length {} outside [30, 1000] chars",
                trimmed_tmpl.chars().count()
            ),
        });
    }

    for banned_wire in ["<|im_", "</think>", "<sql>", "</sql>", "<tool_call>"] {
        if trimmed_tmpl.contains(banned_wire) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!("template leaked wire marker {banned_wire:?}"),
            });
        }
    }

    let (found_slots, stripped) = extract_placeholders_and_strip(&shell.shell_id, trimmed_tmpl)?;
    let mut expected_slots: Vec<&str> = shell.dag_shape.required_core_slots().to_vec();
    if shell.has_distractor {
        expected_slots.push("U");
    }

    for &req in &expected_slots {
        let count = found_slots.iter().filter(|s| s.as_str() == req).count();
        if count != 1 {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!(
                    "required placeholder {{{req}}} appeared {count} times (expected exactly 1)"
                ),
            });
        }
    }
    for s in &found_slots {
        if !expected_slots.contains(&s.as_str()) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!("unexpected placeholder {{{s}}} for {:?}", shell.dag_shape),
            });
        }
    }

    for ch in stripped.chars() {
        if ch.is_ascii_digit() || ch.is_numeric() {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!("bare numeric character {ch:?} outside placeholder"),
            });
        }
        if CJK_NUMERAL_CHARACTERS.contains(&ch) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!("CJK numeral character {ch:?} outside placeholder"),
            });
        }
    }

    let words_lower: Vec<String> = stripped
        .split(|c: char| !c.is_alphabetic())
        .filter(|tok| !tok.is_empty() && *tok != "SLOTVAL")
        .map(str::to_lowercase)
        .collect();

    let stripped_no_slot = stripped.replace("SLOTVAL", "");
    match shell.language {
        WordShellLanguage::Ja => {
            if !stripped_no_slot
                .chars()
                .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c))
            {
                return Err(WordShellError::InvalidShell {
                    shell_id: shell.shell_id.clone(),
                    detail: "Japanese shell missing Hiragana/Katakana script".to_owned(),
                });
            }
            if let Some(ascii_ch) = stripped_no_slot.chars().find(char::is_ascii_alphabetic) {
                return Err(WordShellError::InvalidShell {
                    shell_id: shell.shell_id.clone(),
                    detail: format!(
                        "Japanese shell leaked untranslated ASCII character {ascii_ch:?}"
                    ),
                });
            }
        }
        WordShellLanguage::Zh => {
            let has_hanzi = stripped_no_slot
                .chars()
                .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
            let has_kana = stripped_no_slot
                .chars()
                .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
            if !has_hanzi || has_kana {
                return Err(WordShellError::InvalidShell {
                    shell_id: shell.shell_id.clone(),
                    detail: "Mandarin shell must contain Hanzi and zero Japanese Kana".to_owned(),
                });
            }
            if let Some(ascii_ch) = stripped_no_slot.chars().find(char::is_ascii_alphabetic) {
                return Err(WordShellError::InvalidShell {
                    shell_id: shell.shell_id.clone(),
                    detail: format!(
                        "Mandarin shell leaked untranslated ASCII character {ascii_ch:?}"
                    ),
                });
            }
        }
        WordShellLanguage::En => {
            check_foreign_words(&shell.shell_id, "English", &words_lower, &[
                "combien", "cuántos", "cuál", "jeweils", "problema",
            ])?;
        }
        WordShellLanguage::Es => {
            check_foreign_words(&shell.shell_id, "Spanish", &words_lower, &[
                "combien", "quel", "dans", "chaque", "avec", "sont", "wie", "viele", "jeweils",
            ])?;
        }
        WordShellLanguage::Fr => {
            check_foreign_words(&shell.shell_id, "French", &words_lower, &[
                "wie", "viele", "jeweils", "cuántos", "cuál", "problema",
            ])?;
        }
        WordShellLanguage::De => {
            check_foreign_words(&shell.shell_id, "German", &words_lower, &[
                "quel", "combien", "dans", "chaque", "cuántos", "cuál", "problema",
            ])?;
        }
    }

    let lang_banned_words: &[&str] = match shell.language {
        WordShellLanguage::En => BANNED_EN_WORDS,
        WordShellLanguage::Es => BANNED_ES_WORDS,
        WordShellLanguage::Fr => BANNED_FR_WORDS,
        WordShellLanguage::De => BANNED_DE_WORDS,
        WordShellLanguage::Ja | WordShellLanguage::Zh => &[],
    };
    for lower in &words_lower {
        if lang_banned_words.contains(&lower.as_str()) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!("forbidden verbal numeric modifier {lower:?}"),
            });
        }
    }

    let padded_lower = format!(" {} ", trimmed_tmpl.to_lowercase());
    let lang_banned: &[&str] = match shell.language {
        WordShellLanguage::En => &[
            " a {a}", " an {a}", " a {b}", " an {b}", " a {c}", " an {c}", " a {d}", " an {d}",
            " a {u}", " an {u}", " and {a} ", " and {b} ", " and {c} ", " and {d} ", " and {u} ",
            " or {a} ", " or {b} ", " or {c} ", " or {d} ", " or {u} ", "{a} and {", "{b} and {",
            "{c} and {", "another ", "one more", "per week", "per month", "per hour",
        ],
        WordShellLanguage::Es => &[
            "por semana", "por mes", "por hora", "{a} y {", "{b} y {", "{c} y {",
        ],
        WordShellLanguage::Fr => &[
            "tous les deux", "toutes les deux", "par semaine", "par mois", "par heure",
            "{a} et {", "{b} et {", "{c} et {",
        ],
        WordShellLanguage::De => &[
            "pro woche", "pro monat", "pro stunde", "{a} und {", "{b} und {", "{c} und {",
        ],
        WordShellLanguage::Ja => &[
            "倍", "半分", "半数", "ペア", "ダース", "両方", "双", "対", "組", "週間", "時間",
        ],
        WordShellLanguage::Zh => &[
            "倍", "一半", "半数", "半个", "对", "双", "打", "俩", "仨", "双方", "两者", "星期",
            "每周", "每月", "小时",
        ],
    };
    for pat in lang_banned {
        if padded_lower.contains(pat) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell.shell_id.clone(),
                detail: format!(
                    "forbidden {} numeric/unit pattern {pat:?}",
                    shell.language.iso_code()
                ),
            });
        }
    }

    Ok(())
}

fn check_foreign_words(
    shell_id: &str,
    lang_label: &str,
    words_lower: &[String],
    foreign_markers: &[&str],
) -> Result<(), WordShellError> {
    for &fw in foreign_markers {
        if words_lower.iter().any(|w| w == fw) {
            return Err(WordShellError::InvalidShell {
                shell_id: shell_id.to_owned(),
                detail: format!("{lang_label} shell leaked foreign marker {fw:?}"),
            });
        }
    }
    Ok(())
}

/// Validate an entire [`WordProblemShellBank`]: schema version, uniqueness, per-shell invariants,
/// `CalibrationFit ⊥ InternalDev ⊥ InternalFresh` stem disjointness, and stratum coverage.
pub fn validate_word_problem_shell_bank(
    bank: &WordProblemShellBank,
) -> Result<(), WordShellError> {
    if bank.schema_version != LUNA_WORD_SHELL_BANK_SCHEMA_VERSION {
        return Err(WordShellError::UnsupportedSchemaVersion {
            expected: LUNA_WORD_SHELL_BANK_SCHEMA_VERSION.to_owned(),
            found: bank.schema_version.clone(),
        });
    }
    if bank.total_shells != bank.shells.len() {
        return Err(WordShellError::ShellCountMismatch {
            declared: bank.total_shells,
            actual: bank.shells.len(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    let mut seen_templates = BTreeSet::new();
    let mut fit_stems = BTreeSet::new();
    let mut dev_stems = BTreeSet::new();
    let existing_lexicon_stems: BTreeSet<String> = CategoryPartition::ALL
        .into_iter()
        .flat_map(partition_stem_inventory)
        .collect();

    for shell in &bank.shells {
        if !seen_ids.insert(shell.shell_id.clone()) {
            return Err(WordShellError::DuplicateShellId {
                shell_id: shell.shell_id.clone(),
            });
        }
        let norm_tmpl = shell.template.trim().to_lowercase();
        if !seen_templates.insert(norm_tmpl) {
            return Err(WordShellError::DuplicateTemplate {
                shell_id: shell.shell_id.clone(),
            });
        }
        validate_word_problem_shell(shell)?;

        for noun in &shell.noun_triple {
            for stem in expand_english_stem_variants(noun) {
                if existing_lexicon_stems.contains(&stem) {
                    return Err(WordShellError::LexiconCollision {
                        stem,
                        detail: format!(
                            "shell {} collided with existing category::lexicon stem",
                            shell.shell_id
                        ),
                    });
                }
                match shell.partition {
                    CategoryPartition::CalibrationFit => {
                        fit_stems.insert(stem);
                    }
                    CategoryPartition::InternalDev => {
                        dev_stems.insert(stem);
                    }
                    CategoryPartition::InternalFresh => {
                        return Err(WordShellError::ForbiddenPartition {
                            partition: shell.partition,
                        });
                    }
                }
            }
        }
    }

    if let Some(clash) = fit_stems.intersection(&dev_stems).next() {
        return Err(WordShellError::LexiconCollision {
            stem: clash.clone(),
            detail: "CalibrationFit and InternalDev share a word-shell noun stem".to_owned(),
        });
    }

    for partition in [CategoryPartition::CalibrationFit, CategoryPartition::InternalDev] {
        for dag_shape in WordProblemDagShape::ALL {
            for lang in WordShellLanguage::ALL {
                if bank
                    .shells_matching(partition, Some(lang), None, Some(dag_shape), Some(false))?
                    .is_empty()
                {
                    return Err(WordShellError::NoMatchingShell {
                        detail: format!(
                            "missing clean shell for ({partition}, {lang}, {dag_shape})"
                        ),
                    });
                }
            }
            for framing in WordProblemFraming::ALL {
                if bank
                    .shells_matching(partition, None, Some(framing), Some(dag_shape), None)?
                    .is_empty()
                {
                    return Err(WordShellError::NoMatchingShell {
                        detail: format!("missing shell for ({partition}, {framing}, {dag_shape})"),
                    });
                }
            }
        }
    }

    Ok(())
}
