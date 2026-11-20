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

    /// Extract normalized signed numeric literals from multilingual prose, normalizing European
    /// decimal commas (`-3,0` -> `-3.0`) and thousands grouping (`1,000,017` / `41\u{00a0}002`
    /// -> `1000017` / `41002`) while keeping `"-3.0"` and `"13.0"` distinct from `"3.0"`.
    #[must_use]
    pub fn extract_normalized_numbers(text: &str) -> BTreeSet<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = BTreeSet::new();
        let mut i = 0;
        while i < chars.len() {
            let neg = (chars[i] == '-' || chars[i] == '\u{2212}')
                && i + 1 < chars.len()
                && chars[i + 1].is_ascii_digit()
                && (i == 0 || !chars[i - 1].is_ascii_alphanumeric());
            if !neg && !chars[i].is_ascii_digit() {
                i += 1;
                continue;
            }
            // Skip digits embedded inside an identifier/handle like `U27` or `tx_01` unless it is
            // pure numeric after a separator: Still record standalone numbers cleanly.
            let prev_alpha = !neg && i > 0 && chars[i - 1].is_alphabetic();
            let start = i;
            if neg {
                i += 1;
            }
            let mut raw = String::new();
            if neg {
                raw.push('-');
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
            let next_alpha = i < chars.len() && chars[i].is_alphabetic();
            if !prev_alpha && !next_alpha {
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
        let (sign, body) = raw
            .strip_prefix('-')
            .map_or(("", raw), |rest| ("-", rest));
        let clean_spaces: String = body
            .chars()
            .filter(|&c| c != '\u{00a0}' && c != '\u{202f}')
            .collect();
        let mut forms = Vec::new();

        // Form 1: grouping stripped when `,` or `.` separates 3-digit groups (`1,000,017`).
        let comma_parts: Vec<&str> = clean_spaces.split(',').collect();
        if comma_parts.len() > 1
            && comma_parts[1..]
                .iter()
                .all(|p| p.len() == 3 && p.chars().all(|c| c.is_ascii_digit()))
        {
            forms.push(Self::canonical_num(sign, &comma_parts.join("")));
        }
        // Form 2: single `,` or `.` treated as decimal separator (`-3,0` or `-3.0`).
        if clean_spaces.matches([',', '.']).count() <= 1 {
            let dot_form = clean_spaces.replace(',', ".");
            forms.push(Self::canonical_num(sign, &dot_form));
        } else if !clean_spaces.contains('.') && clean_spaces.matches(',').count() == 1 {
            forms.push(Self::canonical_num(sign, &clean_spaces.replace(',', ".")));
        }
        if forms.is_empty() {
            let digits_only: String = clean_spaces.chars().filter(char::is_ascii_digit).collect();
            if !digits_only.is_empty() {
                forms.push(Self::canonical_num(sign, &digits_only));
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

    /// Verify that `utterance` satisfies all required/forbidden identifier and literal constraints.
    pub fn verify_prompt_contract(contract: &PromptContract, utterance: &str) -> Result<(), String> {
        let lower_text = utterance.to_lowercase();
        let word_tokens = Self::extract_identifier_candidates_lower(utterance);
        let num_tokens = Self::extract_normalized_numbers(utterance);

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
                    let s_low = s.to_lowercase();
                    if !lower_text.contains(&s_low) {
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
                    let s_low = s.to_lowercase();
                    if !s_low.is_empty() && lower_text.contains(&s_low) {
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
        let candidates = Self::extract_identifier_candidates_lower(prose);
        let lower_prose = prose.to_lowercase();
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
                || lower_prose.contains(&format!("\"{cand}\""))
                || lower_prose.contains(&format!("`{cand}`"));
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
    fn cjk_and_accented_european_boundaries_scan_cleanly() {
        let tokens = SqlPromptLexemeScanner::extract_identifier_candidates_lower(
            "注文のtx_jwzpnrテーブルとréférencesおよびcx-gbkspgを確認",
        );
        assert!(tokens.contains("tx_jwzpnr"));
        assert!(tokens.contains("références"));
        assert!(tokens.contains("cx_gbkspg"));
    }

    #[test]
    fn localized_decimal_and_grouped_thousands_normalize_cleanly() {
        let nums = SqlPromptLexemeScanner::extract_normalized_numbers(
            "drift below -3,0 bp on ID 1,000,017 (not 13.0)",
        );
        assert!(nums.contains("-3"));
        assert!(nums.contains("1000017"));
        assert!(nums.contains("13"));
        assert!(!nums.contains("3"));
    }
}
