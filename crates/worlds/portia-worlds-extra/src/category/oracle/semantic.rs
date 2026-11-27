//! Semantic value, entity and token matching.

use super::anchors::{
    extract_anchored_bool, extract_anchored_rational, find_conclusion_anchor,
    parse_standalone_bools, parse_standalone_rationals,
};
use super::discourse::unwrap_structured_outer_text;
use super::options::is_ident_byte;
use super::{ContentFailureKind, ContentVerdict};
use crate::category::discourse::TopicDomainTag;
use crate::category::world::{CardinalDir, EntityAtom, EntityId, RationalValue, SemanticValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AnchoredMatch {
    Matched,
    WrongCandidate,
    MissingCandidate,
}

pub(super) const fn anchored_match_to_verdict(m: AnchoredMatch) -> ContentVerdict {
    match m {
        AnchoredMatch::Matched => ContentVerdict::ExactPass,
        AnchoredMatch::WrongCandidate => ContentVerdict::Failed {
            reason: ContentFailureKind::WrongValue,
        },
        AnchoredMatch::MissingCandidate => ContentVerdict::Failed {
            reason: ContentFailureKind::MissingExpectedValue,
        },
    }
}

pub(super) fn matches_anchored_semantic_value(
    text: &str,
    value: &SemanticValue,
    entities: &[EntityAtom],
) -> bool {
    evaluate_anchored_semantic_value(text, value, entities) == AnchoredMatch::Matched
}

pub(super) fn evaluate_anchored_semantic_value(
    text: &str,
    value: &SemanticValue,
    entities: &[EntityAtom],
) -> AnchoredMatch {
    match value {
        SemanticValue::Integer(v) => match extract_anchored_rational(text) {
            Some(c) if c == RationalValue::from_int(*v) => AnchoredMatch::Matched,
            Some(_) => AnchoredMatch::WrongCandidate,
            None => AnchoredMatch::MissingCandidate,
        },
        SemanticValue::Rational { value: rat, .. } => match extract_anchored_rational(text) {
            Some(c) if c == *rat => AnchoredMatch::Matched,
            Some(_) => AnchoredMatch::WrongCandidate,
            None => AnchoredMatch::MissingCandidate,
        },
        SemanticValue::Residue { value: rv, .. } => match extract_anchored_rational(text) {
            Some(c) if c == RationalValue::from_int(i64::from(*rv)) => AnchoredMatch::Matched,
            Some(_) => AnchoredMatch::WrongCandidate,
            None => AnchoredMatch::MissingCandidate,
        },
        SemanticValue::Bool(b) => match extract_anchored_bool(text) {
            Some(c) if c == *b => AnchoredMatch::Matched,
            Some(_) => AnchoredMatch::WrongCandidate,
            None => AnchoredMatch::MissingCandidate,
        },
        _ => {
            let unwrapped = unwrap_structured_outer_text(text);
            let trimmed = unwrapped.trim();
            if trimmed.is_empty() {
                return AnchoredMatch::MissingCandidate;
            }
            let scope = find_conclusion_anchor(trimmed).map_or(trimmed, |(after_cue, _)| after_cue);
            if is_placeholder_or_empty_tail(scope) {
                return AnchoredMatch::MissingCandidate;
            }
            let matched = match value {
                SemanticValue::Symbol(sym) => {
                    !sym.is_empty() && find_semantic_value_span(scope, value, entities, 0).is_some()
                }
                _ => matches_semantic_value(scope, value, entities),
            };
            if matched {
                AnchoredMatch::Matched
            } else if scope_has_non_scalar_candidate(scope, value, entities) {
                AnchoredMatch::WrongCandidate
            } else {
                AnchoredMatch::MissingCandidate
            }
        }
    }
}

fn scope_has_non_scalar_candidate(
    scope: &str,
    expected_kind: &SemanticValue,
    entities: &[EntityAtom],
) -> bool {
    if is_placeholder_or_empty_tail(scope) {
        return false;
    }
    match expected_kind {
        SemanticValue::Entity(_) | SemanticValue::EntitySequence(_) => entities
            .iter()
            .any(|e| find_semantic_value_span(scope, &SemanticValue::Entity(e.id), entities, 0).is_some()),
        SemanticValue::Interval { .. } | SemanticValue::Coord2D { .. } => {
            parse_standalone_rationals(scope).len() >= 2
        }
        SemanticValue::TopicTag(_) => {
            const ALL_TAGS: [TopicDomainTag; 12] = [
                TopicDomainTag::SymbolicCalculus,
                TopicDomainTag::DifferentialEquations,
                TopicDomainTag::LinearAlgebraProof,
                TopicDomainTag::CombinatorialCounting,
                TopicDomainTag::LogisticsInventory,
                TopicDomainTag::ChronicleHistory,
                TopicDomainTag::BotanicalCatalog,
                TopicDomainTag::ArchitecturalLayout,
                TopicDomainTag::SoftwareTelemetry,
                TopicDomainTag::CulinaryRatio,
                TopicDomainTag::AstronomicalTransit,
                TopicDomainTag::GeologicalStrata,
            ];
            ALL_TAGS.iter().any(|t| {
                topic_domain_aliases(*t)
                    .iter()
                    .any(|alias| contains_token_case_insensitive(scope, alias))
            })
        }
        SemanticValue::Symbol(_) => scope
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-'))
            .any(|tok| !tok.is_empty() && !is_placeholder_word(tok)),
        _ => !parse_standalone_rationals(scope).is_empty() || !parse_standalone_bools(scope).is_empty(),
    }
}

fn is_placeholder_word(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "tbd"
            | "todo"
            | "n/a"
            | "na"
            | "none"
            | "null"
            | "nil"
            | "unknown"
            | "undetermined"
            | "unspecified"
            | "pending"
            | "omitted"
            | "blank"
    )
}

pub(super) fn is_placeholder_or_empty_tail(tail: &str) -> bool {
    let cleaned = tail.trim_matches(|c: char| {
        c.is_ascii_whitespace()
            || matches!(
                c,
                '*' | '_' | ':' | ',' | '.' | ';' | '-' | '\'' | '"' | '`' | '(' | ')' | '[' | ']' | '?' | '!'
            )
    });
    if cleaned.is_empty() {
        return true;
    }
    is_placeholder_word(cleaned)
}

pub(super) fn matches_semantic_value(text: &str, value: &SemanticValue, entities: &[EntityAtom]) -> bool {
    find_semantic_value_span(text, value, entities, 0).is_some()
}

pub(super) fn find_semantic_value_span(
    text: &str,
    value: &SemanticValue,
    entities: &[EntityAtom],
    from: usize,
) -> Option<(usize, usize)> {
    if from > text.len() {
        return None;
    }
    let canonical = value.canonical_token(entities);
    let mut best: Option<(usize, usize)> =
        find_token_span_case_insensitive(text, &canonical, from);

    let mut consider = |cand: Option<(usize, usize)>| {
        if let Some((s, e)) = cand {
            if best.is_none_or(|(bs, _)| s < bs) {
                best = Some((s, e));
            }
        }
    };

    match value {
        SemanticValue::Bool(_) | SemanticValue::Integer(_) | SemanticValue::Residue { .. } => {}
        SemanticValue::Rational { value: rat, .. } => {
            consider(find_token_span_case_insensitive(text, &rat.to_string(), from));
            for alt in rational_decimal_representations(*rat) {
                consider(find_token_span_case_insensitive(text, &alt, from));
            }
        }
        SemanticValue::Entity(eid) => {
            for alias in entity_semantic_aliases(*eid, entities) {
                consider(find_token_span_case_insensitive(text, &alias, from));
            }
        }
        SemanticValue::EntitySequence(seq) => {
            if seq.is_empty() {
                return Some((from, from));
            }
            let mut cur = from;
            let mut first_start = None;
            let mut all_ok = true;
            for eid in seq {
                if let Some((s, e)) =
                    find_semantic_value_span(text, &SemanticValue::Entity(*eid), entities, cur)
                {
                    if first_start.is_none() {
                        first_start = Some(s);
                    }
                    cur = e;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                if let Some(s) = first_start {
                    consider(Some((s, cur)));
                }
            }
        }
        SemanticValue::Interval {
            start_tick,
            end_tick,
            ..
        } => {
            let s_tok = start_tick.to_string();
            let e_tok = end_tick.to_string();
            if let Some((s1, e1)) = find_token_span_case_insensitive(text, &s_tok, from) {
                if let Some((_s2, e2)) = find_token_span_case_insensitive(text, &e_tok, e1) {
                    consider(Some((s1, e2)));
                }
            }
        }
        SemanticValue::Coord2D { x, y, heading } => {
            let x_tok = x.to_string();
            let y_tok = y.to_string();
            let h_tok = match heading {
                CardinalDir::North => "north",
                CardinalDir::East => "east",
                CardinalDir::South => "south",
                CardinalDir::West => "west",
            };
            if let Some((sx, ex)) = find_token_span_case_insensitive(text, &x_tok, from) {
                if let Some((_sy, ey)) = find_token_span_case_insensitive(text, &y_tok, ex) {
                    if let Some((sh, eh)) = find_token_span_case_insensitive(text, h_tok, from) {
                        consider(Some((sx.min(sh), ey.max(eh))));
                    }
                }
            }
        }
        SemanticValue::Symbol(sym) => {
            if sym.contains('_') {
                consider(find_token_span_case_insensitive(
                    text,
                    &sym.replace('_', " "),
                    from,
                ));
                consider(find_token_span_case_insensitive(
                    text,
                    &sym.replace('_', "-"),
                    from,
                ));
            }
        }
        SemanticValue::TopicTag(tag) => {
            for alias in topic_domain_aliases(*tag) {
                consider(find_token_span_case_insensitive(text, alias, from));
            }
        }
    }

    best
}

fn rational_decimal_representations(rat: RationalValue) -> Vec<String> {
    if rat.den == 1 {
        return vec![rat.num.to_string()];
    }
    let mut out = Vec::new();
    let scale = 1_000_000i128;
    if let Some(scaled) = rat.num.checked_mul(scale) {
        if scaled % rat.den == 0 {
            let exact = scaled / rat.den;
            let sign = if exact < 0 { "-" } else { "" };
            let abs_v = exact.unsigned_abs();
            let whole = abs_v / (scale as u128);
            let frac = abs_v % (scale as u128);
            if frac == 0 {
                out.push(format!("{sign}{whole}"));
            } else {
                let frac_str = format!("{frac:06}");
                let trimmed_frac = frac_str.trim_end_matches('0');
                out.push(format!("{sign}{whole}.{trimmed_frac}"));
            }
        }
    }
    out
}

fn entity_semantic_aliases(eid: EntityId, entities: &[EntityAtom]) -> Vec<String> {
    let mut out = vec![
        format!("entity_{}", eid.0),
        format!("entity {}", eid.0),
        format!("entity #{}", eid.0),
        format!("slot_{}", eid.0),
        format!("slot {}", eid.0),
    ];
    if let Some(ent) = entities.iter().find(|e| e.id == eid) {
        out.push(ent.surface_ident.clone());
        if ent.surface_ident.contains('_') {
            out.push(ent.surface_ident.replace('_', " "));
            out.push(ent.surface_ident.replace('_', "-"));
        }
        let role_slug = ent.role.slug();
        out.push(format!("{role_slug}_{}", eid.0));
        out.push(format!("{role_slug} {}", eid.0));
        out.push(format!("{role_slug} #{}", eid.0));
    }
    out
}

const fn topic_domain_aliases(tag: TopicDomainTag) -> &'static [&'static str] {
    match tag {
        TopicDomainTag::SymbolicCalculus => &[
            "symbolic_calculus",
            "symbolic calculus",
            "symbolic-calculus",
            "symboliccalculus",
            "calculus",
        ],
        TopicDomainTag::DifferentialEquations => &[
            "differential_equations",
            "differential equations",
            "differential-equations",
            "differentialequations",
            "differential equation",
        ],
        TopicDomainTag::LinearAlgebraProof => &[
            "linear_algebra_proof",
            "linear algebra proof",
            "linear-algebra-proof",
            "linearalgebraproof",
            "linear algebra",
        ],
        TopicDomainTag::CombinatorialCounting => &[
            "combinatorial_counting",
            "combinatorial counting",
            "combinatorial-counting",
            "combinatorialcounting",
            "combinatorics",
        ],
        TopicDomainTag::LogisticsInventory => &[
            "logistics_inventory",
            "logistics inventory",
            "logistics-inventory",
            "logisticsinventory",
            "logistics",
        ],
        TopicDomainTag::ChronicleHistory => &[
            "chronicle_history",
            "chronicle history",
            "chronicle-history",
            "chroniclehistory",
            "historical chronicle",
            "history",
        ],
        TopicDomainTag::BotanicalCatalog => &[
            "botanical_catalog",
            "botanical catalog",
            "botanical-catalog",
            "botanicalcatalog",
            "botanical",
            "botany",
        ],
        TopicDomainTag::ArchitecturalLayout => &[
            "architectural_layout",
            "architectural layout",
            "architectural-layout",
            "architecturallayout",
            "architectural",
            "architecture",
        ],
        TopicDomainTag::SoftwareTelemetry => &[
            "software_telemetry",
            "software telemetry",
            "software-telemetry",
            "softwaretelemetry",
            "telemetry",
        ],
        TopicDomainTag::CulinaryRatio => &[
            "culinary_ratio",
            "culinary ratio",
            "culinary-ratio",
            "culinaryratio",
            "culinary",
        ],
        TopicDomainTag::AstronomicalTransit => &[
            "astronomical_transit",
            "astronomical transit",
            "astronomical-transit",
            "astronomicaltransit",
            "astronomical",
            "astronomy",
        ],
        TopicDomainTag::GeologicalStrata => &[
            "geological_strata",
            "geological strata",
            "geological-strata",
            "geologicalstrata",
            "geological",
            "geology",
        ],
    }
}

pub(super) fn contains_token_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    find_token_span_case_insensitive(haystack, needle, 0).is_some()
}

fn is_numeric_needle(n: &[u8]) -> bool {
    if n.is_empty() {
        return false;
    }
    let body = if n[0] == b'-' { &n[1..] } else { n };
    !body.is_empty()
        && body.iter().any(u8::is_ascii_digit)
        && body
            .iter()
            .all(|&b| b.is_ascii_digit() || b == b'.' || b == b'/')
}

fn find_token_span_case_insensitive(
    haystack: &str,
    needle: &str,
    from: usize,
) -> Option<(usize, usize)> {
    if needle.is_empty() {
        return Some((from.min(haystack.len()), from.min(haystack.len())));
    }
    if from >= haystack.len() {
        return None;
    }
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let hb = h.as_bytes();
    let nb = n.as_bytes();
    let numeric = is_numeric_needle(nb);

    let mut search_pos = from;
    while search_pos + nb.len() <= hb.len() {
        let rel = h[search_pos..].find(&n)?;
        let start = search_pos + rel;
        let end = start + nb.len();

        let boundary_ok = if numeric {
            let left_ok = if start == 0 {
                true
            } else {
                let prev = hb[start - 1];
                let prev_digit = start >= 2 && hb[start - 2].is_ascii_digit();
                if is_ident_byte(prev) {
                    false
                } else if prev == b'-' && nb[0] != b'-' {
                    // `10-42` is a range separator (`0` before `-`), whereas `= -42` is unary minus!
                    prev_digit
                } else {
                    !((prev == b'.' && prev_digit)
                        || (prev == b'/' && !nb.contains(&b'/') && prev_digit))
                }
            };
            let right_ok = if end >= hb.len() {
                true
            } else {
                let next = hb[end];
                let next_digit = end + 1 < hb.len() && hb[end + 1].is_ascii_digit();
                !(is_ident_byte(next)
                    || (next == b'.' && next_digit)
                    || (next == b'/' && !nb.contains(&b'/') && next_digit))
            };
            left_ok && right_ok
        } else {
            let left_ok = if is_ident_byte(nb[0]) {
                start == 0 || (!is_ident_byte(hb[start - 1]) && hb[start - 1] != b'-')
            } else {
                true
            };
            let right_ok = if is_ident_byte(nb[nb.len() - 1]) {
                end >= hb.len() || (!is_ident_byte(hb[end]) && hb[end] != b'-')
            } else {
                true
            };
            left_ok && right_ok
        };

        if boundary_ok {
            return Some((start, end));
        }
        search_pos = start + 1;
        while search_pos < h.len() && !h.is_char_boundary(search_pos) {
            search_pos += 1;
        }
    }
    None
}
