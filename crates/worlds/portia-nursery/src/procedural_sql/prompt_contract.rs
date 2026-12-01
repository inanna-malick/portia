//! Shared `H = 0` prompt guardrails (`PromptContract`), mid-room colleague clarification specs
//! (`ColleagueInterruptSpec`), and script-aware lexical/numeric boundary scanning
//! (`SqlPromptLexemeScanner`) shared across `portia-nursery` synthesis, `oracle` blind-schema
//! disclosure checks, and `portia-lab` prompt rewriting.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// Intended row-targeting scope communicated in a user request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetCardinality {
    #[default]
    ReadProjection,
    SingleRow,
    AllMatchingRows,
    Chitchat,
}

/// Physical SQL identifier that must remain resolvable in a `NamedIdentifiers` prompt
/// (e.g. `OpaqueGibberish` `cx_*` columns, quoted SQL keywords, or disambiguated PK columns).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequiredIdent {
    pub ident: String,
    #[serde(default)]
    pub require_verbatim: bool,
}

impl RequiredIdent {
    #[must_use]
    pub fn verbatim(ident: impl Into<String>) -> Self {
        Self {
            ident: ident.into(),
            require_verbatim: true,
        }
    }

    #[must_use]
    pub fn named(ident: impl Into<String>) -> Self {
        Self {
            ident: ident.into(),
            require_verbatim: false,
        }
    }
}

/// Exact scalar literal (string handle/code or signed number) constrained by [`PromptContract`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlLiteralToken {
    Text(String),
    SignedNumber(String),
}

impl SqlLiteralToken {
    #[must_use]
    pub fn text(s: impl Into<String>) -> Self {
        Self::Text(s.into())
    }

    #[must_use]
    pub fn int(n: i64) -> Self {
        Self::SignedNumber(n.to_string())
    }

    #[must_use]
    pub fn real_str(s: impl Into<String>) -> Self {
        Self::SignedNumber(s.into())
    }
}

/// Deterministic `H = 0` preservation and information-hiding contract for a node's prompt.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PromptContract {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_identifiers: Vec<RequiredIdent>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_literals: Vec<SqlLiteralToken>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forbidden_literals: Vec<SqlLiteralToken>,
    #[serde(default)]
    pub target_cardinality: TargetCardinality,
}

impl PromptContract {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.required_identifiers.is_empty()
            && self.required_literals.is_empty()
            && self.forbidden_literals.is_empty()
            && self.target_cardinality == TargetCardinality::default()
    }
}

/// Colleague's hidden target-record preference on mid-room `Mode::Ask` disambiguation turns
/// (e.g. naming the distinguishing group/tier `'steward_ops_east'` rather than a hidden PK).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColleagueInterruptSpec {
    pub distinguisher_col: String,
    pub preferred_value: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidate_distinguishers: Vec<String>,
}

/// Script-aware lexical & numeric token scanner for multilingual SQL prompts and replies.
pub struct SqlPromptLexemeScanner;

struct QuotedSpans {
    outside: String,
    values: Vec<(char, String)>,
}

impl QuotedSpans {
    fn scan(text: &str, prose: bool) -> Self {
        let mut outside = String::new();
        let mut values = Vec::new();
        let mut chars = text.char_indices().peekable();
        while let Some((start, ch)) = chars.next() {
            let close = match ch {
                '\'' if !prose || !text[..start].ends_with(SqlPromptLexemeScanner::is_word_script_char) => '\'',
                '"' => '"',
                '‘' if prose => '’',
                '“' if prose => '”',
                '«' if prose => '»',
                '»' if prose => '«',
                '‹' if prose => '›',
                '›' if prose => '‹',
                '„' if prose => '“',
                '‚' if prose => '‘',
                '「' if prose => '」',
                '『' if prose => '』',
                '`' if prose => '`',
                _ => { outside.push(ch); continue; }
            };
            let mut value = String::new();
            loop {
                match chars.next() {
                    Some((_, next)) if next != close => value.push(next),
                    Some(_) if chars.next_if(|(_, next)| *next == close).is_some() => value.push(close),
                    Some(_) => {
                        let value = if matches!(ch, '«' | '»' | '‹' | '›') { value.trim().to_owned() } else { value };
                        values.push((ch, value)); outside.push(' '); break;
                    }
                    None => { if prose { outside.push_str(&text[start..]); } break; }
                }
            }
        }
        Self { outside, values }
    }
}

pub(crate) struct PromptStrings {
    outside_lower: String,
    quoted_lower: BTreeSet<String>,
}

impl PromptStrings {
    pub(crate) fn new(prompt: &str) -> Self {
        let spans = QuotedSpans::scan(prompt, true);
        Self { outside_lower: spans.outside.to_lowercase(),
            quoted_lower: spans.values.into_iter().map(|(_, value)| value.to_lowercase()).collect() }
    }

    pub(crate) fn contains(&self, value: &str) -> bool {
        let lower = value.to_lowercase();
        self.quoted_lower.contains(&lower) || self.outside_lower.contains(&lower)
    }

    fn numbers(&self) -> BTreeSet<String> {
        let mut numbers = SqlPromptLexemeScanner::scan_numbers(&self.outside_lower, false);
        for quoted in &self.quoted_lower {
            numbers.extend(SqlPromptLexemeScanner::scan_numbers(quoted.trim(), true));
        }
        numbers
    }
}

impl SqlPromptLexemeScanner {
    /// True for bicameral/alphabetic script characters (Latin + Cyrillic) that form word tokens,
    /// excluding CJK Unified Ideographs, Hiragana, Katakana, and Hangul so identifiers embedded
    /// directly inside Japanese/Chinese text (`注文のtx_jwzpnrテーブル`) split cleanly at script
    /// boundaries while accented European words (`"références"`, `"ändern"`) stay intact.
    #[inline]
    #[must_use]
    pub fn is_word_script_char(c: char) -> bool {
        if c.is_ascii_alphanumeric() || c == '_' {
            return true;
        }
        if !c.is_alphabetic() {
            return false;
        }
        let u = u32::from(c);
        // Exclude CJK, Hiragana, Katakana, Bopomofo, Hangul, CJK Compatibility/Extensions:
        !(matches!(
            u,
            0x3040..=0x30FF
                | 0x3100..=0x312F
                | 0x31F0..=0x31FF
                | 0x3400..=0x4DBF
                | 0x4E00..=0x9FFF
                | 0xAC00..=0xD7AF
                | 0xF900..=0xFAFF
                | 0x20000..=0x2FA1F
        ))
    }

    /// Extract lowercase word tokens (plus hyphen-to-underscore normalized multi-segment forms
    /// like `cx-gbkspg` -> `cx_gbkspg`) from arbitrary multilingual prose.
    #[must_use]
    pub fn extract_identifier_candidates_lower(text: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if Self::is_word_script_char(ch) {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            } else if !cur.is_empty() {
                out.insert(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            out.insert(cur);
        }

        // Also scan hyphenated ASCII/word spans (`foo-bar-baz` -> `foo_bar_baz`) so hyphenation
        // cannot smuggle multi-segment `snake_case` physical identifiers in blind mode.
        let mut hyph = String::new();
        for ch in text.chars() {
            if Self::is_word_script_char(ch) || ch == '-' {
                for lc in ch.to_lowercase() {
                    hyph.push(lc);
                }
            } else if !hyph.is_empty() {
                let trimmed = hyph.trim_matches('-');
                if trimmed.contains('-') {
                    out.insert(trimmed.replace('-', "_"));
                }
                hyph.clear();
            }
        }
        let trimmed = hyph.trim_matches('-');
        if trimmed.contains('-') {
            out.insert(trimmed.replace('-', "_"));
        }
        out
    }

    /// Replace single-quoted SQL text literals (`'...'` with `''` escapes) and double-quoted SQL
    /// identifiers (`"..."` with `""` escapes) with spaces so SQL numeric scanning only sees
    /// true unquoted SQL numeric literals.
    #[must_use]
    pub fn strip_sql_quoted_spans(sql: &str) -> String {
        QuotedSpans::scan(sql, false).outside
    }

    #[cfg(test)]
    fn sql_text_literals(sql: &str) -> impl Iterator<Item = String> {
        QuotedSpans::scan(sql, false).values.into_iter()
            .filter_map(|(quote, value)| (quote == '\'').then_some(value))
    }

    #[must_use]
    pub fn explicit_prompt_literals(prompt: &str) -> BTreeSet<SqlLiteralToken> {
        let strings = PromptStrings::new(prompt);
        let numbers = strings.numbers();
        strings.quoted_lower.into_iter().map(SqlLiteralToken::Text).chain(
            numbers.into_iter().map(SqlLiteralToken::SignedNumber)
        ).collect()
    }

    #[must_use]
    pub fn normalized_literal(literal: &SqlLiteralToken) -> Vec<SqlLiteralToken> {
        match literal {
            SqlLiteralToken::Text(value) => vec![SqlLiteralToken::text(value.to_lowercase())],
            SqlLiteralToken::SignedNumber(value) => Self::normalize_number_interpretations(value)
                .into_iter().map(SqlLiteralToken::SignedNumber).collect(),
        }
    }

    /// Extract normalized signed numeric literals from unquoted SQL spans (`'...'` and `"..."` stripped).
    #[must_use]
    pub fn extract_unquoted_sql_numbers(sql: &str) -> BTreeSet<String> {
        Self::scan_numbers(&Self::strip_sql_quoted_spans(sql), false)
    }

    /// Extract normalized signed numeric literals from multilingual prose, normalizing European
    /// decimal commas (`-3,0` -> `-3.0`) and thousands grouping (`1,000,017` / `41\u{00a0}002`
    /// -> `1000017` / `41002`) while keeping `"-3.0"` and `"13.0"` distinct from `"3.0"` and
    /// skipping digits attached to underscore/hyphenated identifiers (`crash_cls_018e6a50_43`,
    /// `CLN-VIS-70-U22-01`).
    #[must_use]
    pub fn extract_normalized_numbers(text: &str) -> BTreeSet<String> {
        PromptStrings::new(text).numbers()
    }

    fn scan_numbers(text: &str, whole: bool) -> BTreeSet<String> {
        let chars: Vec<char> = text.chars().collect();
        let starts_number = |index| chars.get(index).is_some_and(char::is_ascii_digit) ||
            (chars.get(index) == Some(&'.') && chars.get(index + 1).is_some_and(char::is_ascii_digit));
        let mut out = BTreeSet::new();
        let mut i = 0;
        while i < chars.len() {
            let prev_is_slug_char = i > 0
                && (Self::is_word_script_char(chars[i - 1])
                    || (chars[i - 1] == '-'
                        && i >= 2
                        && Self::is_word_script_char(chars[i - 2])));
            let signed = matches!(chars[i], '+' | '-' | '\u{2212}')
                && starts_number(i + 1)
                && (i == 0 || !Self::is_word_script_char(chars[i - 1]));
            if !signed && !starts_number(i) {
                i += 1;
                continue;
            }
            let prev_attached = !signed && prev_is_slug_char;
            let start = i;
            let mut raw = String::new();
            if signed {
                raw.push(chars[i]);
                i += 1;
            }
            while i < chars.len() {
                let c = chars[i];
                let is_sep = (c == ',' || c == '.' || c == '\u{00a0}' || c == '\u{202f}')
                    && i + 1 < chars.len()
                    && chars[i + 1].is_ascii_digit();
                if c.is_ascii_digit() || is_sep {
                    raw.push(c);
                    i += 1;
                } else {
                    break;
                }
            }
            let unit_suffix = if chars.get(i) == Some(&'-') {
                let end = chars[i+1..].iter().position(|c|!Self::is_word_script_char(*c))
                    .map_or(chars.len(),|n|i+1+n);
                end > i+1 && chars.get(end) != Some(&'-') &&
                    Self::quantity_unit(&chars[i+1..end].iter().collect::<String>())
            } else { false };
            let next_attached = i < chars.len()
                && (Self::is_word_script_char(chars[i])
                    || (chars[i] == '-'
                        && i + 1 < chars.len()
                        && chars[i + 1].is_ascii_alphanumeric() && !unit_suffix));
            if !prev_attached && !next_attached && (!whole || (start == 0 && i == chars.len())) {
                for norm in Self::normalize_number_interpretations(&raw) {
                    out.insert(norm);
                }
            } else if start == i {
                i += 1;
            }
        }
        out
    }

    fn normalize_number_interpretations(raw: &str) -> Vec<String> {
        let digits = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
        let integer = |part: &str| -> Option<String> {
            if digits(part) { return Some(part.to_owned()); }
            let separator = part.chars().find(|ch| !ch.is_ascii_digit())?;
            if !matches!(separator, '.' | ',' | '\u{00a0}' | '\u{202f}') { return None; }
            let mut groups = part.split(separator);
            let first = groups.next()?;
            (digits(first) && first.len() <= 3 && groups.all(|group| group.len() == 3 && digits(group)))
                .then(|| part.replace(separator, ""))
        };
        let (sign, body) = raw.strip_prefix(['-', '−']).map_or(("", raw.strip_prefix('+').unwrap_or(raw)), |rest| ("-", rest));
        let mut forms = Vec::new();
        if body.matches('.').count() != 1 {
            if let Some(value) = integer(body) { forms.push(Self::canonical_num(sign, &value)); }
        }
        if let Some((index, decimal)) = body.rmatch_indices([',', '.']).next() {
            let (whole, fraction) = (&body[..index], &body[index + decimal.len()..]);
            if !whole.contains(decimal) && digits(fraction) {
                let whole = if whole.is_empty() { Some("0".into()) } else { integer(whole) };
                if let Some(whole) = whole { forms.push(Self::canonical_num(sign, &format!("{whole}.{fraction}"))); }
            }
        }
        forms
    }

    fn canonical_num(sign: &str, body: &str) -> String {
        if let Some((int_p, frac_p)) = body.split_once('.') {
            let trimmed_int = int_p.trim_start_matches('0');
            let norm_int = if trimmed_int.is_empty() { "0" } else { trimmed_int };
            let trimmed_frac = frac_p.trim_end_matches('0');
            if trimmed_frac.is_empty() {
                if norm_int == "0" {
                    "0".to_string()
                } else {
                    format!("{sign}{norm_int}")
                }
            } else {
                format!("{sign}{norm_int}.{trimmed_frac}")
            }
        } else {
            let trimmed = body.trim_start_matches('0');
            if trimmed.is_empty() {
                "0".to_string()
            } else {
                format!("{sign}{trimmed}")
            }
        }
    }

    fn quantity_unit(unit: &str) -> bool {
        matches!(unit,"cent"|"cents"|"dollar"|"dollars"|"second"|"seconds"|"minute"|"minutes"|"hour"|"hours"|"day"|"days"|"unit"|"units"|"person")
    }

    fn public_numeric_atoms(text: &str) -> Vec<&str> {
        text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | ':' | '.' | '/' | ',' | '%')))
            .map(|s|s.trim_matches(['.', ',', ':']))
            .filter(|s|s.bytes().any(|b|b.is_ascii_digit()))
            .map(|s| {
                // A hyphen joining an amount to its spelled-out unit does not change
                // the value. Lexical business codes such as PAL-123 or X-041 stay whole.
                if let Some((number,unit)) = s.rsplit_once('-') {
                    if !number.is_empty() && number.chars().all(|c|c.is_ascii_digit() || matches!(c,'-'|'+'|'.'|','))
                        && Self::quantity_unit(unit) { return number; }
                }
                s
            }).collect()
    }

    /// Bind visible physical values using their actual source spelling. The complete
    /// inventory is local; the model only sees the previously authored public request.
    pub fn verify_visible_value_spellings<'a>(values: impl Iterator<Item=&'a String>, source:&str, candidate:&str) -> Result<(),String> {
        let mut folded = String::new();
        let mut offsets = std::collections::BTreeMap::new();
        for (i,c) in source.char_indices() {
            offsets.insert(folded.len(),i);
            folded.extend(c.to_lowercase());
        }
        offsets.insert(folded.len(),source.len());
        for value in values.filter(|v|!v.is_empty()) {
            for (i,_) in folded.match_indices(value.as_str()) {
                let Some((&lo,&hi))=offsets.get(&i).zip(offsets.get(&(i+value.len()))) else {continue};
                if source[..lo].chars().next_back().is_some_and(Self::is_word_script_char) ||
                    source[hi..].chars().next().is_some_and(Self::is_word_script_char) { continue; }
                if !candidate.contains(&source[lo..hi]) {return Err("previously disclosed public value spelling changed".into());}
            }
        }
        Ok(())
    }

    /// Authored alternatives may put the scope first or repeat a reference. All
    /// public quantities, dates, clocks and coded handles must still name the same values.
    pub fn verify_authored_surface_values(source: &str, alternative: &str) -> Result<(),String> {
        let left: BTreeSet<_> = Self::public_numeric_atoms(source).into_iter().collect();
        let right: BTreeSet<_> = Self::public_numeric_atoms(alternative).into_iter().collect();
        if left != right { return Err(format!("public values differ: {left:?} / {right:?}")); }
        for (_,value) in QuotedSpans::scan(source,true).values {
            if !alternative.contains(&value) { return Err(format!("authored surface changed quoted value {value:?}")); }
        }
        Ok(())
    }

    /// Compares exact public values, including signed decimals, embedded customer codes,
    /// dates and clock separators. The operational sealer also constrains their scope.
    pub fn verify_surface_literals(contract: &PromptContract, source: &str, candidate: &str) -> Result<(), String> {
        if Self::public_numeric_atoms(source) != Self::public_numeric_atoms(candidate) {
            return Err("signed numeric, date, clock or identifier spelling changed".into());
        }
        for value in contract.required_literals.iter().filter_map(|v| match v {
            SqlLiteralToken::Text(v) => Some(v), SqlLiteralToken::SignedNumber(_) => None,
        }).chain(contract.required_identifiers.iter().filter(|i| i.require_verbatim).map(|i| &i.ident)) {
            if source.contains(value) && !candidate.contains(value) {
                return Err(format!("literal or identifier spelling changed: {value}"));
            }
        }
        let quoted = |s: &str| QuotedSpans::scan(s, true).values.into_iter().map(|(_,v)|v).collect::<Vec<_>>();
        if quoted(source) != quoted(candidate) {
            return Err("quoted public values changed".into());
        }
        Ok(())
    }

    /// Verify that `utterance` satisfies all required/forbidden identifier and literal constraints.
    pub fn verify_prompt_contract(contract: &PromptContract, utterance: &str) -> Result<(), String> {
        let lower_text = utterance.to_lowercase();
        let strings = PromptStrings::new(utterance);
        let word_tokens = Self::extract_identifier_candidates_lower(utterance);
        let num_tokens = strings.numbers();

        for req in &contract.required_identifiers {
            let target = req.ident.trim_matches(['"', '`', '[', ']']).to_lowercase();
            let present = if req.require_verbatim || target.contains('_') {
                word_tokens.contains(&target) || lower_text.contains(&target)
            } else {
                word_tokens.contains(&target)
            };
            if !present {
                return Err(format!(
                    "rewritten prompt dropped required identifier `{}`",
                    req.ident
                ));
            }
        }

        for lit in &contract.required_literals {
            match lit {
                SqlLiteralToken::Text(s) => {
                    if !strings.contains(s) {
                        return Err(format!(
                            "rewritten prompt dropped required string literal `{s}`"
                        ));
                    }
                }
                SqlLiteralToken::SignedNumber(n) => {
                    let targets = Self::normalize_number_interpretations(n);
                    if !targets.iter().any(|t| num_tokens.contains(t)) {
                        return Err(format!(
                            "rewritten prompt dropped required numeric literal `{n}`"
                        ));
                    }
                }
            }
        }

        for lit in &contract.forbidden_literals {
            match lit {
                SqlLiteralToken::Text(s) => {
                    if !s.is_empty() && strings.contains(s) {
                        return Err(format!(
                            "rewritten prompt leaked withheld string literal `{s}`"
                        ));
                    }
                }
                SqlLiteralToken::SignedNumber(n) => {
                    let targets = Self::normalize_number_interpretations(n);
                    if targets.iter().any(|t| num_tokens.contains(t)) {
                        return Err(format!(
                            "rewritten prompt leaked withheld numeric key `{n}`"
                        ));
                    }
                }
            }
        }

        Ok(())
    }

    /// Deterministic `H = 0` check returning physical schema identifiers from `world_idents_lower`
    /// mentioned in `prose` that were NOT already disclosed in `disclosed_idents_lower`.
    /// Single-word common nouns without `_` are only flagged if explicitly quoted (`"order"`,
    /// `` `order` ``) or vowel-free `OpaqueGibberish` (`tx_*`, `cx_*`, `tk_*`, `ck_*`).
    #[must_use]
    pub fn find_undisclosed_blind_identifiers(
        prose: &str,
        world_idents_lower: &BTreeSet<String>,
        disclosed_idents_lower: &BTreeSet<String>,
    ) -> Vec<String> {
        let spans = QuotedSpans::scan(prose, true);
        let mut candidates = Self::extract_identifier_candidates_lower(&spans.outside);
        let mut exact = BTreeSet::new();
        for (opener, value) in spans.values {
            let name = value.to_lowercase();
            if world_idents_lower.contains(&name) {
                if opener != '\'' { exact.insert(name.clone()); }
                candidates.insert(name);
            } else {
                candidates.extend(Self::extract_identifier_candidates_lower(&value));
            }
        }
        let mut leaked = Vec::new();
        for cand in candidates {
            if !world_idents_lower.contains(&cand) || disclosed_idents_lower.contains(&cand) {
                continue;
            }
            let is_structured_ident = cand.contains('_')
                || cand.starts_with("tx")
                || cand.starts_with("cx")
                || cand.starts_with("tk")
                || cand.starts_with("ck")
                || exact.contains(&cand);
            if is_structured_ident {
                leaked.push(cand);
            }
        }
        leaked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyphenated_units_count_as_public_quantities_but_business_codes_remain_opaque() {
        let contract = PromptContract { required_literals:vec![SqlLiteralToken::int(154)], ..Default::default() };
        for (text, has_amount) in [("a 154-cent rate correction",true),("a 154 cents rate",true),
            ("a 154-cent-review identifier",false),("case SKU-154-cent",false),("case 154-xyz",false)] {
            assert_eq!(SqlPromptLexemeScanner::verify_prompt_contract(&contract,text).is_ok(),has_amount,"{text}");
        }
    }

    #[test]
    fn seal_preserves_literal_spelling_dates_clock_and_magnitude() {
        let facts = PromptContract { required_literals:vec![SqlLiteralToken::text("North"),
            SqlLiteralToken::real_str("-2.50")], ..Default::default() };
        let source = "For 'North' on 2026-01-12 at 06:00 use -2.50 for job X-041.";
        assert!(SqlPromptLexemeScanner::verify_surface_literals(&facts,source,source).is_ok());
        for invalid in [
            source.replace("North","north"), source.replace("2026-01-12","2026-12-01"),
            source.replace("2026-01-12","2026 - 01 - 12"), source.replace("06:00","6:00"),
            source.replace("-2.50","2.50"), source.replace("-2.50","-2.5"),source.replace("X-041","X-41"),
        ] {
            assert!(SqlPromptLexemeScanner::verify_surface_literals(&facts,source,&invalid).is_err(),"{invalid}");
        }
    }

    #[test]
    fn cjk_and_accented_european_boundaries_scan_cleanly() {
        let tokens = SqlPromptLexemeScanner::extract_identifier_candidates_lower(
            "注文のtx_jwzpnrテーブルとréférencesおよびcx-gbkspgを確認",
        );
        assert!(tokens.contains("tx_jwzpnr"));
        assert!(tokens.contains("références"));
        assert!(tokens.contains("cx_gbkspg"));
    }

    #[test]
    fn synthesis_and_validation_decode_complete_quoted_values() {
        let sql = "SELECT \"O'Brien\" FROM t WHERE surname = 'O''Brien' AND region = 'north-east'";
        let literals: Vec<_> = SqlPromptLexemeScanner::sql_text_literals(sql).map(SqlLiteralToken::text).collect();
        assert_eq!(literals, [SqlLiteralToken::text("O'Brien"), SqlLiteralToken::text("north-east")]);
        let contract = PromptContract { required_literals: literals, forbidden_literals: vec![SqlLiteralToken::text("north")], ..Default::default() };
        for (text, valid) in [("Don't omit 'O''Brien' in 'north-east'.", true),
            ("Use 'O''Brien Jr.' in 'north-east'.", false), ("Use 'O''Brien' in 'north-east' or 'north'.", false)] {
            assert_eq!(SqlPromptLexemeScanner::verify_prompt_contract(&contract, text).is_ok(), valid);
        }
    }

    #[test]
    fn exact_quoted_identifiers_do_not_disclose_or_accuse_their_aliases() {
        let inventory = BTreeSet::from(["region-code".into(), "region_code".into()]);
        let visible = BTreeSet::from(["region-code".into()]);
        for (text, expected) in [("I checked \"region-code\".", vec![]), ("I checked 'region-code'.", vec![]), ("I checked `region-code` and region_code.", vec!["region_code"]),
            ("I checked \"region_code\".", vec!["region_code"])] {
            assert_eq!(SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(text, &inventory, &visible), expected);
        }
    }

    #[test]
    fn numeric_contracts_require_a_whole_numeric_quoted_value() {
        let contract = PromptContract { required_literals: vec![SqlLiteralToken::int(42)], ..Default::default() };
        for (text, valid) in [("Use 'Ward 42'.", false), ("Use \"42\".", true), ("Use '+42'.", true),
            ("Use '0.4.2'.", false), ("Use 'Desk 42' in group 42.", true)] {
            assert_eq!(SqlPromptLexemeScanner::verify_prompt_contract(&contract, text).is_ok(), valid);
        }
    }

    #[test]
    fn localized_decimal_and_grouped_thousands_normalize_cleanly() {
        let nums = SqlPromptLexemeScanner::extract_normalized_numbers(
            "drift below -3,0 bp on ID 1,000,017 (not 13.0) for 'crash_cls_018e6a50_43' and 'CLN-VIS-70-U22-01' or 注文の25772を更新",
        );
        assert!(nums.contains("-3"));
        assert!(nums.contains("1000017"));
        assert!(nums.contains("13"));
        assert!(nums.contains("25772"));
        assert!(!nums.contains("3"));
        assert!(!nums.contains("43"));
        assert!(!nums.contains("70"));
        assert!(!nums.contains("-70"));
        assert!(!nums.contains("1"));

        let sql_nums = SqlPromptLexemeScanner::extract_unquoted_sql_numbers(
            "UPDATE \"col_2\" SET v = 52 WHERE k = 'crash_cls_018e6a50_43' AND h = 'CLN-VIS-70-U22-01';",
        );
        assert_eq!(sql_nums, BTreeSet::from(["52".to_string()]));
    }
}
