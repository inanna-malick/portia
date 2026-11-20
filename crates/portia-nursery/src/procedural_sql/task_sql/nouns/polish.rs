//! Key-predicate / key-reference formatting (`PromptNouns::key_pred`, `PromptNouns::key_ref`),
//! word-boundary FR/ES blind article contractions, and CJK intra-sentence space stripping.

use super::super::TurnSynthCtx;
use super::{display_ident, localized_and, PromptNouns};
use crate::procedural_sql::prompts::ScenarioLanguage;
use crate::procedural_sql::schema::{
    sql_ident, sql_str, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld,
};

impl PromptNouns {
    /// Format a natural key-matching predicate without raw `AND` or blind `('...', 12)` tuple coaching.
    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn key_pred(
        &self,
        world: &ProceduralSqlWorld,
        key: &PrimaryKeyValue,
        ctx: TurnSynthCtx<'_>,
    ) -> String {
        let lang = ctx.language();
        if !ctx.is_blind() {
            let q = world.spec.quoting;
            return match (&world.pk, key) {
                (PrimaryKeyColumns::Single { col }, PrimaryKeyValue::Single(v)) => {
                    format!("{} = {v}", sql_ident(col, q))
                }
                (PrimaryKeyColumns::TextSlug { col }, PrimaryKeyValue::TextSlug(s)) => {
                    format!("{} = {}", sql_ident(col, q), sql_str(s))
                }
                (
                    PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col },
                    PrimaryKeyValue::Composite { k1, k2 },
                ) => format!(
                    "{} = {} {} {} = {k2}",
                    sql_ident(k1_col, q),
                    sql_str(k1),
                    localized_and(lang),
                    sql_ident(k2_col, q),
                ),
                (
                    PrimaryKeyColumns::Single { .. },
                    PrimaryKeyValue::TextSlug(_) | PrimaryKeyValue::Composite { .. },
                )
                | (
                    PrimaryKeyColumns::TextSlug { .. },
                    PrimaryKeyValue::Single(_) | PrimaryKeyValue::Composite { .. },
                )
                | (
                    PrimaryKeyColumns::CompositeWithoutRowid { .. },
                    PrimaryKeyValue::Single(_) | PrimaryKeyValue::TextSlug(_),
                ) => unreachable!("PrimaryKeyColumns and PrimaryKeyValue match by WorldSpec"),
            };
        }
        self.blind_key_phrase(lang, key)
    }

    /// Format a concise key reference for `Insert`, `SoftArchive`, `junction_change`, and `Revise` notes.
    #[must_use]
    pub(in crate::procedural_sql::task_sql) fn key_ref(
        &self,
        world: &ProceduralSqlWorld,
        key: &PrimaryKeyValue,
        ctx: TurnSynthCtx<'_>,
    ) -> String {
        if !ctx.is_blind() {
            return match (&world.pk, key) {
                (PrimaryKeyColumns::Single { .. } | PrimaryKeyColumns::TextSlug { .. }, _) => {
                    key.label()
                }
                (
                    PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col },
                    PrimaryKeyValue::Composite { k1, k2 },
                ) => format!(
                    "{} = '{}' {} {} = {k2}",
                    display_ident(k1_col),
                    k1,
                    localized_and(ctx.language()),
                    display_ident(k2_col),
                ),
                (PrimaryKeyColumns::CompositeWithoutRowid { .. }, _) => unreachable!(),
            };
        }
        self.blind_key_phrase(ctx.language(), key)
    }

    fn blind_key_phrase(&self, lang: ScenarioLanguage, key: &PrimaryKeyValue) -> String {
        match key {
            PrimaryKeyValue::Single(id) => format!("{} = {id}", self.pk_cols),
            PrimaryKeyValue::TextSlug(s) => format!("{} = '{s}'", self.pk_cols),
            PrimaryKeyValue::Composite { k1, k2 } => [
                format!("scope tag '{k1}' and sequence number {k2}"),
                format!("范围标识 '{k1}' 且序号为 {k2}"),
                format!("etiqueta de ámbito '{k1}' y secuencia {k2}"),
                format!("スコープ識別 '{k1}' かつ連番 {k2}"),
                format!("метка области '{k1}' и порядковый номер {k2}"),
                format!("Bereichskennung '{k1}' und Folgenummer {k2}"),
                format!("identifiant de portée '{k1}' et numéro {k2}"),
                format!("penanda cakupan '{k1}' dan nomor urut {k2}"),
            ][lang.index()]
            .clone(),
        }
    }
}

fn is_cjk_or_fullwidth_punct(c: char) -> bool {
    matches!(
        u32::from(c),
        0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
            | 0x20000..=0x2FA1F
    )
}

fn replace_word_boundary_contractions(text: &str, rules: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut prev_char: Option<char> = None;
    while !rest.is_empty() {
        let at_word_start = prev_char.is_none_or(|c| !c.is_alphabetic() && !c.is_numeric());
        if at_word_start {
            if let Some(&(pat, rep)) = rules.iter().find(|&&(pat, _)| rest.starts_with(pat)) {
                out.push_str(rep);
                prev_char = rep.chars().last();
                rest = &rest[pat.len()..];
                continue;
            }
        }
        let ch = rest.chars().next().expect("non-empty slice");
        out.push(ch);
        prev_char = Some(ch);
        rest = &rest[ch.len_utf8()..];
    }
    out
}

/// Apply word-boundary French/Spanish article contractions in `BlindDomainConcepts` mode and
/// strip intra-sentence ASCII spaces between adjacent CJK/Kana/fullwidth-punctuation characters.
#[must_use]
pub(in crate::procedural_sql::task_sql) fn polish_localized_prompt(
    lang: ScenarioLanguage,
    is_blind: bool,
    raw: String,
) -> String {
    let contracted = if !is_blind {
        raw
    } else {
        match lang {
            ScenarioLanguage::French => replace_word_boundary_contractions(
                &raw,
                &[
                    ("de les ", "des "),
                    ("De les ", "Des "),
                    ("de le ", "du "),
                    ("De le ", "Du "),
                    ("à les ", "aux "),
                    ("À les ", "Aux "),
                    ("à le ", "au "),
                    ("À le ", "Au "),
                ],
            ),
            ScenarioLanguage::Spanish => replace_word_boundary_contractions(
                &raw,
                &[
                    ("de el ", "del "),
                    ("De el ", "Del "),
                    ("a el ", "al "),
                    ("A el ", "Al "),
                ],
            ),
            ScenarioLanguage::English
            | ScenarioLanguage::Chinese
            | ScenarioLanguage::Japanese
            | ScenarioLanguage::Russian
            | ScenarioLanguage::German
            | ScenarioLanguage::Indonesian => raw,
        }
    };

    if !matches!(lang, ScenarioLanguage::Chinese | ScenarioLanguage::Japanese) {
        return contracted;
    }

    let chars: Vec<char> = contracted.chars().collect();
    let mut out = String::with_capacity(contracted.len());
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == ' '
            && idx > 0
            && idx + 1 < chars.len()
            && is_cjk_or_fullwidth_punct(chars[idx - 1])
            && is_cjk_or_fullwidth_punct(chars[idx + 1])
        {
            continue;
        }
        out.push(ch);
    }
    out
}
