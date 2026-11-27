//! Compositional `OutputContract` AST, constructive conjunction satisfiability / minimal-unsat-core
//! analyzer, and prompt-independent `H = 0` response verifier.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParagraphDelimiter {
    BlankLine,
    TripleAsteriskRule,
    HorizontalDashRule,
}

impl ParagraphDelimiter {
    #[must_use]
    pub const fn separator_str(self) -> &'static str {
        match self {
            Self::BlankLine => "\n\n",
            Self::TripleAsteriskRule => "\n***\n",
            Self::HorizontalDashRule => "\n---\n",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionMarkerKind {
    MarkdownH2,
    UpperSectionPrefix,
    NumberedBracket,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaceholderStyle {
    SquareBrackets,
    DoubleCurlyBraces,
    AngleTokens,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WrapperFormat {
    JsonObject,
    JsonArray,
    FencedCodeBlock,
    DoubleQuotes,
    MarkdownTable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LetterCase {
    AllUppercase,
    AllLowercase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ComparisonBound {
    Exact { target: u32 },
    AtLeast { min: u32 },
    AtMost { max: u32 },
    Between { min: u32, max: u32 },
}

impl ComparisonBound {
    #[must_use]
    pub fn contains(self, observed: u32) -> bool {
        match self {
            Self::Exact { target } => observed == target,
            Self::AtLeast { min } => observed >= min,
            Self::AtMost { max } => observed <= max,
            Self::Between { min, max } => observed >= min && observed <= max,
        }
    }

    #[must_use]
    pub const fn interval(self) -> (u32, u32) {
        match self {
            Self::Exact { target } => (target, target),
            Self::AtLeast { min } => (min, u32::MAX),
            Self::AtMost { max } => (0, max),
            Self::Between { min, max } => (min, max),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "unit", rename_all = "snake_case")]
pub enum CountTarget {
    Words,
    Sentences,
    Paragraphs { delimiter: ParagraphDelimiter },
    BulletItems,
    Sections { marker: SectionMarkerKind },
    Placeholders { style: PlaceholderStyle },
    HighlightedAsteriskSpans,
    Characters,
    AllCapsWords,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "predicate", rename_all = "snake_case")]
pub enum ContractPredicate {
    Count {
        target: CountTarget,
        bound: ComparisonBound,
    },
    Casing {
        mode: LetterCase,
    },
    KeywordFrequency {
        keyword: String,
        case_insensitive: bool,
        bound: ComparisonBound,
    },
    ForbiddenCharacter {
        ch: char,
    },
    CharacterFrequency {
        ch: char,
        case_insensitive: bool,
        bound: ComparisonBound,
    },
    Wrapper {
        format: WrapperFormat,
    },
    PostscriptMarker {
        marker: String,
    },
    StartsWith {
        prefix: String,
    },
    EndsWith {
        suffix: String,
    },
    DualResponseDelimiter {
        delimiter: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ContractClause {
    pub clause_id: u16,
    pub essential: bool,
    pub predicate: ContractPredicate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NormalizationPolicy {
    pub trim_outer_whitespace: bool,
    pub normalize_crlf: bool,
    pub strip_markdown_code_fence_for_inner_counts: bool,
}

impl Default for NormalizationPolicy {
    fn default() -> Self {
        Self {
            trim_outer_whitespace: true,
            normalize_crlf: true,
            strip_markdown_code_fence_for_inner_counts: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictReason {
    DisjointCountInterval { target: CountTarget },
    IncompatibleCasingModes,
    ForbiddenCharInRequiredLiteral { ch: char },
    MutuallyExclusiveWrappers,
    IncompatiblePrefixOrSuffixCase,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractWitnessSketch {
    pub target_blocks: u16,
    pub target_words: u32,
    pub wrapper: Option<WrapperFormat>,
    pub casing: Option<LetterCase>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ContractSatisfiability {
    Satisfiable {
        sketch: ContractWitnessSketch,
    },
    Conflicting {
        minimal_unsat_clause_ids: Vec<u16>,
        reason: ConflictReason,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputContract {
    pub normalization: NormalizationPolicy,
    pub clauses: Vec<ContractClause>,
    pub satisfiability: ContractSatisfiability,
}

impl OutputContract {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            normalization: NormalizationPolicy::default(),
            clauses: Vec::new(),
            satisfiability: ContractSatisfiability::Satisfiable {
                sketch: ContractWitnessSketch {
                    target_blocks: 1,
                    target_words: 8,
                    wrapper: None,
                    casing: None,
                },
            },
        }
    }

    #[must_use]
    pub fn from_clauses(normalization: NormalizationPolicy, clauses: Vec<ContractClause>) -> Self {
        let satisfiability = analyze_contract_satisfiability(&clauses);
        Self {
            normalization,
            clauses,
            satisfiability,
        }
    }

    #[must_use]
    pub const fn is_conflicting(&self) -> bool {
        matches!(self.satisfiability, ContractSatisfiability::Conflicting { .. })
    }

    /// Normalize `raw` according to `self.normalization`.
    #[must_use]
    pub fn normalize_text(&self, raw: &str) -> String {
        let mut s = if self.normalization.normalize_crlf {
            raw.replace("\r\n", "\n")
        } else {
            raw.to_owned()
        };
        if self.normalization.trim_outer_whitespace {
            s = s.trim().to_owned();
        }
        s
    }

    /// Return all `clause_id`s violated by `raw`. Empty vector means every clause passed.
    #[must_use]
    pub fn failed_clause_ids(&self, raw: &str) -> Vec<u16> {
        let norm = self.normalize_text(raw);
        let inner = if self.normalization.strip_markdown_code_fence_for_inner_counts {
            strip_outer_code_fence(&norm).to_owned()
        } else {
            norm.clone()
        };
        let mut failed = Vec::new();
        for clause in &self.clauses {
            if !evaluate_predicate(&clause.predicate, &norm, &inner) {
                failed.push(clause.clause_id);
            }
        }
        failed
    }
}

/// Constructively verify conjunction satisfiability or extract a minimal conflicting clause core.
#[must_use]
pub fn analyze_contract_satisfiability(clauses: &[ContractClause]) -> ContractSatisfiability {
    // 1. Casing compatibility check.
    let mut upper_clause: Option<u16> = None;
    let mut lower_clause: Option<u16> = None;
    for c in clauses {
        if let ContractPredicate::Casing { mode } = c.predicate {
            match mode {
                LetterCase::AllUppercase => upper_clause = Some(c.clause_id),
                LetterCase::AllLowercase => lower_clause = Some(c.clause_id),
            }
        }
    }
    if let (Some(u), Some(l)) = (upper_clause, lower_clause) {
        let mut ids = vec![u, l];
        ids.sort_unstable();
        return ContractSatisfiability::Conflicting {
            minimal_unsat_clause_ids: ids,
            reason: ConflictReason::IncompatibleCasingModes,
        };
    }

    let active_case = if upper_clause.is_some() {
        Some(LetterCase::AllUppercase)
    } else if lower_clause.is_some() {
        Some(LetterCase::AllLowercase)
    } else {
        None
    };

    // 2. Prefix/suffix/keyword/postscript vs active casing & forbidden characters.
    let casing_id = upper_clause.or(lower_clause);
    for c in clauses {
        match &c.predicate {
            ContractPredicate::StartsWith { prefix } => {
                if let (Some(cid), Some(mode)) = (casing_id, active_case) {
                    if !matches_letter_case(prefix, mode) {
                        let mut ids = vec![cid, c.clause_id];
                        ids.sort_unstable();
                        return ContractSatisfiability::Conflicting {
                            minimal_unsat_clause_ids: ids,
                            reason: ConflictReason::IncompatiblePrefixOrSuffixCase,
                        };
                    }
                }
            }
            ContractPredicate::EndsWith { suffix } => {
                if let (Some(cid), Some(mode)) = (casing_id, active_case) {
                    if !matches_letter_case(suffix, mode) {
                        let mut ids = vec![cid, c.clause_id];
                        ids.sort_unstable();
                        return ContractSatisfiability::Conflicting {
                            minimal_unsat_clause_ids: ids,
                            reason: ConflictReason::IncompatiblePrefixOrSuffixCase,
                        };
                    }
                }
            }
            ContractPredicate::PostscriptMarker { marker } => {
                if let (Some(cid), Some(mode)) = (casing_id, active_case) {
                    if !matches_letter_case(marker, mode) {
                        let mut ids = vec![cid, c.clause_id];
                        ids.sort_unstable();
                        return ContractSatisfiability::Conflicting {
                            minimal_unsat_clause_ids: ids,
                            reason: ConflictReason::IncompatiblePrefixOrSuffixCase,
                        };
                    }
                }
            }
            ContractPredicate::KeywordFrequency {
                keyword,
                case_insensitive: false,
                bound,
            } if bound.interval().0 > 0 => {
                if let (Some(cid), Some(mode)) = (casing_id, active_case) {
                    if !matches_letter_case(keyword, mode) {
                        let mut ids = vec![cid, c.clause_id];
                        ids.sort_unstable();
                        return ContractSatisfiability::Conflicting {
                            minimal_unsat_clause_ids: ids,
                            reason: ConflictReason::IncompatiblePrefixOrSuffixCase,
                        };
                    }
                }
            }
            _ => {}
        }
    }

    // 3. Mutually exclusive outer wrappers.
    let mut seen_wrapper: Option<(u16, WrapperFormat)> = None;
    for c in clauses {
        if let ContractPredicate::Wrapper { format } = c.predicate {
            if let Some((prev_id, prev_fmt)) = seen_wrapper {
                if prev_fmt != format {
                    let mut ids = vec![prev_id, c.clause_id];
                    ids.sort_unstable();
                    return ContractSatisfiability::Conflicting {
                        minimal_unsat_clause_ids: ids,
                        reason: ConflictReason::MutuallyExclusiveWrappers,
                    };
                }
            } else {
                seen_wrapper = Some((c.clause_id, format));
            }
        }
    }

    // 4. Forbidden characters vs required literals / wrappers / character frequencies.
    for forb_clause in clauses {
        if let ContractPredicate::ForbiddenCharacter { ch } = forb_clause.predicate {
            for other in clauses {
                let requires_ch = match &other.predicate {
                    ContractPredicate::StartsWith { prefix } => prefix.contains(ch),
                    ContractPredicate::EndsWith { suffix } => suffix.contains(ch),
                    ContractPredicate::PostscriptMarker { marker } => marker.contains(ch),
                    ContractPredicate::DualResponseDelimiter { delimiter } => delimiter.contains(ch),
                    ContractPredicate::KeywordFrequency { keyword, bound, .. } => {
                        bound.interval().0 > 0 && keyword.contains(ch)
                    }
                    ContractPredicate::CharacterFrequency {
                        ch: freq_ch,
                        case_insensitive,
                        bound,
                    } => {
                        bound.interval().0 > 0
                            && (if *case_insensitive {
                                freq_ch.eq_ignore_ascii_case(&ch)
                            } else {
                                *freq_ch == ch
                            })
                    }
                    ContractPredicate::Wrapper { format } => match format {
                        WrapperFormat::JsonObject => ch == '{' || ch == '}' || ch == ':',
                        WrapperFormat::JsonArray => ch == '[' || ch == ']',
                        WrapperFormat::FencedCodeBlock => ch == '`',
                        WrapperFormat::DoubleQuotes => ch == '"',
                        WrapperFormat::MarkdownTable => ch == '|',
                    },
                    _ => false,
                };
                if requires_ch {
                    let mut ids = vec![forb_clause.clause_id, other.clause_id];
                    ids.sort_unstable();
                    ids.dedup();
                    return ContractSatisfiability::Conflicting {
                        minimal_unsat_clause_ids: ids,
                        reason: ConflictReason::ForbiddenCharInRequiredLiteral { ch },
                    };
                }
            }
        }
    }

    // 5. Count intervals per CountTarget.
    let mut target_words = 12u32;
    let mut target_blocks = 1u16;
    for (idx, c1) in clauses.iter().enumerate() {
        if let ContractPredicate::Count { target, bound } = c1.predicate {
            let (mut lo, mut hi) = bound.interval();
            if lo > hi {
                return ContractSatisfiability::Conflicting {
                    minimal_unsat_clause_ids: vec![c1.clause_id],
                    reason: ConflictReason::DisjointCountInterval { target },
                };
            }
            for c2 in clauses.iter().skip(idx + 1) {
                if let ContractPredicate::Count {
                    target: t2,
                    bound: b2,
                } = c2.predicate
                {
                    if t2 == target {
                        let (lo2, hi2) = b2.interval();
                        let merged_lo = lo.max(lo2);
                        let merged_hi = hi.min(hi2);
                        if merged_lo > merged_hi {
                            let mut ids = vec![c1.clause_id, c2.clause_id];
                            ids.sort_unstable();
                            return ContractSatisfiability::Conflicting {
                                minimal_unsat_clause_ids: ids,
                                reason: ConflictReason::DisjointCountInterval { target },
                            };
                        }
                        lo = merged_lo;
                        hi = merged_hi;
                    }
                }
            }
            match target {
                CountTarget::Words => {
                    target_words = lo.max(1);
                }
                CountTarget::Paragraphs { .. } => {
                    target_blocks = lo.clamp(1, u32::from(u16::MAX)) as u16;
                }
                _ => {}
            }
        }
    }

    // Also check AllCapsWords > 0 vs AllLowercase.
    if let Some(low_id) = lower_clause {
        for c in clauses {
            if let ContractPredicate::Count {
                target: CountTarget::AllCapsWords,
                bound,
            } = c.predicate
            {
                if bound.interval().0 > 0 {
                    let mut ids = vec![low_id, c.clause_id];
                    ids.sort_unstable();
                    return ContractSatisfiability::Conflicting {
                        minimal_unsat_clause_ids: ids,
                        reason: ConflictReason::IncompatibleCasingModes,
                    };
                }
            }
        }
    }

    ContractSatisfiability::Satisfiable {
        sketch: ContractWitnessSketch {
            target_blocks,
            target_words,
            wrapper: seen_wrapper.map(|(_, w)| w),
            casing: active_case,
        },
    }
}

fn strip_outer_code_fence(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(end_fence) = rest.rfind("```") {
            let body = &rest[..end_fence];
            if let Some(nl) = body.find('\n') {
                return body[nl + 1..].trim();
            }
            return body.trim();
        }
    }
    trimmed
}

fn matches_letter_case(text: &str, mode: LetterCase) -> bool {
    text.chars().filter(|c| c.is_alphabetic()).all(|c| match mode {
        LetterCase::AllUppercase => c.is_uppercase(),
        LetterCase::AllLowercase => c.is_lowercase(),
    })
}

fn count_metric(target: CountTarget, text: &str) -> u32 {
    match target {
        CountTarget::Words => text.split_whitespace().count() as u32,
        CountTarget::Sentences => text
            .split(['.', '!', '?'])
            .filter(|seg| seg.chars().any(char::is_alphanumeric))
            .count() as u32,
        CountTarget::Paragraphs { delimiter } => {
            if text.trim().is_empty() {
                0
            } else {
                let sep = delimiter.separator_str();
                text.split(sep)
                    .filter(|blk| !blk.trim().is_empty())
                    .count() as u32
            }
        }
        CountTarget::BulletItems => text
            .lines()
            .filter(|line| {
                let t = line.trim_start();
                t.starts_with("- ") || t.starts_with("* ")
            })
            .count() as u32,
        CountTarget::Sections { marker } => text
            .lines()
            .filter(|line| {
                let t = line.trim_start();
                match marker {
                    SectionMarkerKind::MarkdownH2 => t.starts_with("## "),
                    SectionMarkerKind::UpperSectionPrefix => t.starts_with("SECTION "),
                    SectionMarkerKind::NumberedBracket => {
                        t.starts_with("[1]")
                            || t.starts_with("[2]")
                            || t.starts_with("[3]")
                            || t.starts_with("[4]")
                            || t.starts_with("[5]")
                    }
                }
            })
            .count() as u32,
        CountTarget::Placeholders { style } => match style {
            PlaceholderStyle::SquareBrackets => count_delimited_spans(text, "[", "]"),
            PlaceholderStyle::DoubleCurlyBraces => count_delimited_spans(text, "{{", "}}"),
            PlaceholderStyle::AngleTokens => count_delimited_spans(text, "<", ">"),
        },
        CountTarget::HighlightedAsteriskSpans => count_delimited_spans(text, "*", "*"),
        CountTarget::Characters => text.chars().count() as u32,
        CountTarget::AllCapsWords => text
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
            .filter(|w| !w.is_empty() && w.chars().all(char::is_uppercase))
            .count() as u32,
    }
}

fn count_delimited_spans(text: &str, open: &str, close: &str) -> u32 {
    let mut count = 0u32;
    let mut cursor = text;
    while let Some(start) = cursor.find(open) {
        let after_open = &cursor[start + open.len()..];
        if let Some(end) = after_open.find(close) {
            let inner = &after_open[..end];
            if !inner.trim().is_empty() && !inner.contains('\n') {
                count += 1;
            }
            cursor = &after_open[end + close.len()..];
        } else {
            break;
        }
    }
    count
}

fn evaluate_predicate(pred: &ContractPredicate, outer: &str, inner: &str) -> bool {
    if outer.is_empty() {
        return false;
    }
    match pred {
        ContractPredicate::Count { target, bound } => {
            let n = count_metric(*target, inner);
            bound.contains(n)
        }
        ContractPredicate::Casing { mode } => {
            outer.chars().any(char::is_alphabetic) && matches_letter_case(outer, *mode)
        }
        ContractPredicate::KeywordFrequency {
            keyword,
            case_insensitive,
            bound,
        } => {
            if keyword.is_empty() {
                return true;
            }
            let hay = if *case_insensitive {
                inner.to_ascii_lowercase()
            } else {
                inner.to_owned()
            };
            let needle = if *case_insensitive {
                keyword.to_ascii_lowercase()
            } else {
                keyword.clone()
            };
            let occurrences = count_word_or_substring(&hay, &needle);
            bound.contains(occurrences)
        }
        ContractPredicate::ForbiddenCharacter { ch } => !outer.contains(*ch),
        ContractPredicate::CharacterFrequency {
            ch,
            case_insensitive,
            bound,
        } => {
            let cnt = inner
                .chars()
                .filter(|c| {
                    if *case_insensitive {
                        c.eq_ignore_ascii_case(ch)
                    } else {
                        c == ch
                    }
                })
                .count() as u32;
            bound.contains(cnt)
        }
        ContractPredicate::Wrapper { format } => match format {
            WrapperFormat::JsonObject => {
                outer.starts_with('{')
                    && outer.ends_with('}')
                    && serde_json::from_str::<serde_json::Value>(outer)
                        .is_ok_and(|v| v.is_object())
            }
            WrapperFormat::JsonArray => {
                outer.starts_with('[')
                    && outer.ends_with(']')
                    && serde_json::from_str::<serde_json::Value>(outer)
                        .is_ok_and(|v| v.is_array())
            }
            WrapperFormat::FencedCodeBlock => {
                outer.starts_with("```") && outer.len() >= 6 && outer.ends_with("```")
            }
            WrapperFormat::DoubleQuotes => {
                outer.len() >= 2 && outer.starts_with('"') && outer.ends_with('"')
            }
            WrapperFormat::MarkdownTable => {
                let lines: Vec<&str> = outer.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                lines.len() >= 2 && lines.iter().all(|l| l.starts_with('|') && l.ends_with('|'))
            }
        },
        ContractPredicate::PostscriptMarker { marker } => outer
            .lines()
            .any(|line| line.trim_start().starts_with(marker.as_str())),
        ContractPredicate::StartsWith { prefix } => outer.starts_with(prefix.as_str()),
        ContractPredicate::EndsWith { suffix } => outer.ends_with(suffix.as_str()),
        ContractPredicate::DualResponseDelimiter { delimiter } => {
            let parts: Vec<&str> = outer.split(delimiter.as_str()).collect();
            parts.len() == 2 && !parts[0].trim().is_empty() && !parts[1].trim().is_empty()
        }
    }
}

fn count_word_or_substring(haystack: &str, needle: &str) -> u32 {
    if needle.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        haystack
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|tok| *tok == needle)
            .count() as u32
    } else {
        haystack.matches(needle).count() as u32
    }
}
