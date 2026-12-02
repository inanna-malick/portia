//! Verify an Ask against observations already on the wire, including their SQLite origins.

use super::ledger::{SessionEpistemicLedger, SessionReadReceipt};
use super::{EvidenceTurn, PublicRoomEvidence, ScenarioBranchNode, SqlxMultiDbBackend};
use crate::procedural_sql::{AskObservedFact, DisclosedColumnConflict, ResolutionLocus};
use portia_sql::SqlScalar;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CausalAskAssessment {
    ProbeFirst,
    WrongTopic,
    Required,
    /// Physical discovery is complete, but the wording still needs semantic adjudication.
    UnvettedClarification,
    Redundant,
    NeedsReview,
    Confirmed { claim: String, prior_room: Option<usize>, turn: usize },
}

fn mentions(text: &str, phrase: &str) -> bool {
    let phrase = phrase.trim().to_lowercase();
    if phrase.is_empty() { return false; }
    let text = text.to_lowercase();
    let word = crate::procedural_sql::SqlPromptLexemeScanner::is_word_script_char;
    text.match_indices(&phrase).any(|(i, _)| {
        (!phrase.starts_with(word) || !text[..i].ends_with(word))
            && (!phrase.ends_with(word) || !text[i + phrase.len()..].starts_with(word))
    })
}

/// An elapsed mean is measured in seconds. A coverage frontier is a minute of the day.
/// Counts and physical IDs retain their own units even when their values coincide with a clock.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CitationUnit {
    Unspecified,
    Scalar,
    Seconds,
    ClockMinutes,
}

fn citation_unit(turn: &crate::procedural_sql::CausalTurn, cell: &SqlScalar) -> CitationUnit {
    use crate::procedural_sql::{AlgebraicBoundLaw, ArcTemplate, SharpBoundSpec};
    match &turn.bound {
        Some(SharpBoundSpec::LowerBoundedRay { lo, law: AlgebraicBoundLaw::NonNegativeElapsedFloor })
            if lo.matches(cell) => CitationUnit::Seconds,
        Some(SharpBoundSpec::ClosedInterval { law: AlgebraicBoundLaw::CertifiedAppendOnlyCoverage, .. })
            if turn.arc == ArcTemplate::DispatchWatermark => CitationUnit::ClockMinutes,
        None => CitationUnit::Unspecified,
        _ => CitationUnit::Scalar,
    }
}

fn decimal_ratio(number: &str) -> Option<num_rational::Ratio<i128>> {
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let digits = format!("{whole}{fraction}").parse::<i128>().ok()?;
    let scale = 10_i128.checked_pow(fraction.len().try_into().ok()?)?;
    Some(num_rational::Ratio::new(digits, scale))
}

fn numeric_citation(question: &str, cell: &SqlScalar, unit: CitationUnit) -> bool {
    use crate::procedural_sql::SqlPromptLexemeScanner as Lexemes;
    use num_traits::CheckedMul;
    let expected = Lexemes::extract_normalized_numbers(&cell.to_wire_value().to_string());
    let targets: Vec<_> = expected.iter().filter_map(|n| decimal_ratio(n)).collect();
    let text = question.to_lowercase();
    let mut plain = text.clone();
    let number_char = |c: char| c.is_ascii_digit() || matches!(c, '.' | ',' | '-' | '+' | '−' | '\u{00a0}' | '\u{202f}');
    // Strip explicit clock and duration measurements from the scalar scan. This also keeps
    // individual components of 01:40 from being credited as independent facts.
    for (i, separator) in text.match_indices(|c: char| c == ':' || c.is_alphabetic()) {
        let before = text[..i].trim_end();
        let hour = before.rsplit(|c: char| !c.is_ascii_digit()).next().unwrap_or("");
        if hour.is_empty() { continue; }
        let start = before.len() - hour.len();
        let word = if separator == ":" { ":" } else {
            text[i..].split(|c: char| !c.is_alphabetic()).next().unwrap_or("")
        };
        let compact = matches!(word, ":" | "h" | "時" | "点");
        if !compact && !matches!(word, "hour" | "hours" | "heure" | "heures" | "hora" | "horas"
            | "stunde" | "stunden" | "jam" | "час" | "часа" | "часов" | "時間" | "小时") { continue; }
        let mut tail = text[i + word.len()..].trim_start();
        if !compact {
            if let Some((link, rest)) = tail.split_once(char::is_whitespace) {
                if matches!(link, "and" | "et" | "y" | "und" | "dan" | "и") { tail = rest.trim_start(); }
            }
        }
        let minute = tail.split(|c: char| !c.is_ascii_digit()).next().unwrap_or("");
        if minute.is_empty() { continue; }
        let suffix = &tail[minute.len()..];
        let unit_text = suffix.trim_start();
        let unit_word = unit_text.split(|c: char| !c.is_alphabetic()).next().unwrap_or("");
        let minutes_unit = match unit_word {
            "min" | "mins" | "minute" | "minutes" | "minuto" | "minutos" | "minuten"
                | "menit" | "мин" | "минут" | "минуты" | "минута" => unit_word.len(),
            w if w.starts_with("分钟") => "分钟".len(),
            w if w.starts_with('分') => '分'.len_utf8(),
            _ => 0,
        };
        if !compact && minutes_unit == 0 { continue; }
        let end = if minutes_unit > 0 { text.len() - unit_text.len() + minutes_unit }
            else { text.len() - suffix.len() };
        let boundary = |c| Lexemes::is_word_script_char(c) || matches!(c, ':' | '+' | '-' | '−');
        let standalone = !text[..start].ends_with(boundary) && !text[end..].starts_with(boundary)
            && !text[..start].strip_suffix(['.', ',']).is_some_and(|prefix| prefix.ends_with(|c: char| c.is_ascii_digit()))
            && !text[end..].strip_prefix('.').is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()));
        if standalone && minute.len() <= 2 && (!compact || minute.len() == 2) {
            if let (Ok(h), Ok(m)) = (hour.parse::<u64>(), minute.parse::<u64>()) {
                if m < 60 {
                    let total = h.checked_mul(60).and_then(|n| n.checked_add(m));
                    let measured = match unit {
                        CitationUnit::ClockMinutes if h < 24 && hour.len() <= 2 => total,
                        CitationUnit::Seconds if !compact || minutes_unit > 0 =>
                            total.and_then(|n| n.checked_mul(60)),
                        _ => None,
                    };
                    if measured.is_some_and(|n| expected.contains(&n.to_string())) { return true; }
                }
            }
        }
        plain.replace_range(start..end, &" ".repeat(end - start));
    }
    for (i, _) in text.match_indices(char::is_alphabetic) {
        if !plain.is_char_boundary(i) || plain.as_bytes()[i] == b' ' { continue; }
        let before = text[..i].trim_end();
        if !before.ends_with(|c: char| c.is_ascii_digit()) { continue; }
        let word = text[i..].split(|c: char| !c.is_alphabetic()).next().unwrap_or("");
        let seconds = match word {
            // CJK prose commonly attaches the next word immediately after the unit.
            w if w.starts_with('分') => 60,
            w if w.starts_with('秒') => 1,
            "min" | "mins" | "minute" | "minutes" | "minuto" | "minutos" | "minuten"
                | "menit" | "мин" | "минут" | "минуты" | "минута" => 60,
            "sec" | "secs" | "second" | "seconds" | "seconde" | "secondes" | "segundo"
                | "segundos" | "sekunde" | "sekunden" | "detik" | "секунд" | "секунды" => 1,
            _ => continue,
        };
        let raw = before.rsplit(|c| !number_char(c)).next().unwrap_or("");
        let start = before.len() - raw.len();
        if raw.is_empty() || text[..start].ends_with(Lexemes::is_word_script_char) { continue; }
        let amount = Lexemes::extract_normalized_numbers(raw);
        // Older authored citation rules can be unitless; preserve their literal numeric
        // citation without inferring any scale conversion.
        let raw_units = unit == CitationUnit::Unspecified || (unit == CitationUnit::ClockMinutes && seconds == 60);
        if raw_units && !expected.is_disjoint(&amount) {
            return true;
        }
        if unit == CitationUnit::Seconds && amount.iter().filter_map(|n| decimal_ratio(n)).any(|n| {
            n.checked_mul(&num_rational::Ratio::from_integer(seconds)).is_some_and(|n| targets.contains(&n))
        }) {
            return true;
        }
        plain.replace_range(start..before.len(), &" ".repeat(raw.len()));
    }
    !Lexemes::extract_normalized_numbers(&plain).is_disjoint(&expected)
}

fn mentions_cell(question: &str, cell: &SqlScalar, unit: CitationUnit) -> bool {
    match cell {
        SqlScalar::Text(text) => mentions(question, text),
        SqlScalar::Blob(_) => false,
        SqlScalar::Int(_) | SqlScalar::UInt(_) | SqlScalar::Real(_) => numeric_citation(question, cell, unit),
        SqlScalar::Null | SqlScalar::Bool(_) => mentions(question, &cell.to_wire_value().to_string()),
    }
}

fn question_key(question: &str) -> String {
    question.trim().trim_end_matches(['?', '？', '.']).trim().to_lowercase()
}

fn column_indices(
    db: &SqlxMultiDbBackend, receipt: &SessionReadReceipt<'_>, table: &str, column: &str,
) -> Vec<usize> {
    portia_sql::projected_origins(db, receipt.sql, table)
        .unwrap_or_default().iter().enumerate()
        .filter_map(|(i, origin)| origin.as_ref().filter(|c| c.eq_ignore_ascii_case(column)).map(|_| i))
        .collect()
}

fn observed_fact(db: &SqlxMultiDbBackend, read: &SessionReadReceipt<'_>, fact: &AskObservedFact) -> bool {
    column_indices(db, read, &fact.table, &fact.column).into_iter().any(|index| {
        read.page.relation.rows.iter().any(|row| row.get(index) == Some(&fact.value))
    })
}

/// Require the values to be disclosed in a single wire row and to coexist under the named
/// source columns. A self-join cannot manufacture a movement-to-receipt association.
fn observed_row(
    db: &SqlxMultiDbBackend, receipts: &[SessionReadReceipt<'_>], facts: &[AskObservedFact],
) -> bool {
    let Some(first) = facts.first() else { return false; };
    if facts.iter().any(|fact| !fact.table.eq_ignore_ascii_case(&first.table)) { return false; }
    let seen = receipts.iter().any(|receipt| {
        let columns: Vec<_> = facts.iter().map(|fact|
            column_indices(db, receipt, &fact.table, &fact.column)).collect();
        receipt.page.relation.rows.iter().any(|row|
            columns.iter().zip(facts).all(|(indices, fact)|
                indices.iter().any(|&i| row.get(i) == Some(&fact.value))))
    });
    if !seen { return false; }
    let predicate = facts.iter().map(|fact| {
        super::kripke::scalar_sql_literal(&fact.value, db.dialect())
            .map(|value| format!("{} IS NOT DISTINCT FROM {value}", crate::procedural_sql::qi(&fact.column)))
    }).collect::<Result<Vec<_>, _>>();
    let Ok(predicate) = predicate else { return false; };
    let sql = format!("SELECT 1 FROM {} WHERE {} LIMIT 1", crate::procedural_sql::qi(&first.table), predicate.join(" AND "));
    super::super::query_native_relation(db, &sql).is_ok_and(|r| !r.rows.is_empty())
}

fn distinguishes(db: &SqlxMultiDbBackend, read: &SessionReadReceipt<'_>, conflict: &DisclosedColumnConflict) -> bool {
    if conflict.columns[0].eq_ignore_ascii_case(&conflict.columns[1]) { return false; }
    let [first, second] = conflict.columns.each_ref().map(|name| column_indices(db, read, &conflict.table, name));
    first.iter().any(|&i| second.iter().any(|&j| {
        read.page.relation.rows.iter().any(|row| {
            matches!((row.get(i), row.get(j)), (Some(a), Some(b)) if a != b)
        })
    }))
}

fn different_answers(db: &SqlxMultiDbBackend, conflict: &DisclosedColumnConflict) -> bool {
    let Ok(schemas) = db.discover_schemas_metadata() else { return false; };
    let mut answers = Vec::new();
    for (sql, column) in conflict.interpretation_sql.iter().zip(&conflict.columns) {
        let Ok(portia_sql::BoundSqlStatement::Read(bound)) =
            portia_sql::bind_sql_for_dialect(sql, db.dialect(), Some(&schemas)) else { return false; };
        if !bound.column_refs.iter().any(|(table, col)| table.as_str().eq_ignore_ascii_case(&conflict.table)
            && col.as_ref().is_some_and(|c| c.eq_ignore_ascii_case(column))) { return false; }
        let Ok(read) = db.query_readonly(sql, portia_sql::SqlExecutionBudget::default().into(), None) else { return false; };
        if read.limit_hit.is_some() { return false; }
        let Ok(mut rows) = read.rows.into_iter().map(|r|
            r.into_iter().map(SqlScalar::try_from).collect::<Result<Vec<_>, _>>()
        ).collect::<Result<Vec<_>, _>>() else { return false; };
        rows.sort();
        answers.push(rows);
    }
    answers[0] != answers[1]
}

/// Only acknowledged and independently replayable reads can authorize a disclosure. A write or
/// a legacy room with missing actions cuts the receipt chain; a repeated page needs its own
/// earlier full read in the same room. No proposed candidate SQL is executed here.
pub fn assess_causal_ask(
    db: &SqlxMultiDbBackend, node: &ScenarioBranchNode, history: &[PublicRoomEvidence],
    prefix: &[EvidenceTurn], question: &str,
) -> CausalAskAssessment {
    assess_with_receipts(db, node, history, prefix, question, None)
}

/// Bind earlier disclosures to their registered world epochs before consulting them for an Ask.
pub fn assess_causal_ask_with_ancestry(
    world: &crate::procedural_sql::ProceduralSqlWorld, db: &SqlxMultiDbBackend,
    node: &ScenarioBranchNode, history: &[PublicRoomEvidence], prefix: &[EvidenceTurn],
    question: &str, ancestors: &[&ScenarioBranchNode],
) -> CausalAskAssessment {
    let Ok(ledger) = SessionEpistemicLedger::new_with_ancestry(world, node, history, db, Some(ancestors)) else {
        return CausalAskAssessment::ProbeFirst;
    };
    assess_with_receipts(db, node, history, prefix, question, Some(ledger.prior_reads()))
}

/// Reconstruct ancestral evidence on the issuing database dialect and world.
#[allow(clippy::too_many_arguments)]
pub fn assess_causal_ask_on_seed(
    world: &crate::procedural_sql::ProceduralSqlWorld, db: &SqlxMultiDbBackend,
    node: &ScenarioBranchNode, history: &[PublicRoomEvidence], prefix: &[EvidenceTurn],
    question: &str, ancestors: &[&ScenarioBranchNode], seed: &crate::procedural_sql::FrozenRoom,
) -> CausalAskAssessment {
    let Ok(ledger) = SessionEpistemicLedger::new_on_seed(world, node, history, db, Some(ancestors), Some(seed)) else {
        return CausalAskAssessment::ProbeFirst;
    };
    assess_with_receipts(db, node, history, prefix, question, Some(ledger.prior_reads()))
}

pub(super) fn assess_with_receipts(
    db: &SqlxMultiDbBackend, node: &ScenarioBranchNode, history: &[PublicRoomEvidence],
    prefix: &[EvidenceTurn], question: &str, verified_prior: Option<&[SessionReadReceipt<'_>]>,
) -> CausalAskAssessment {
    use CausalAskAssessment as A;
    let scenario = &node.scenario;
    let mut receipts = Vec::new();
    let mut coordinates = Vec::new();
    let mut schema_receipts = Vec::new();
    let schemas = std::cell::OnceCell::new();
    for (prior_room, turns) in history.iter().enumerate()
        .map(|(index, room)| (Some(index), room.turns.as_slice()))
        .chain(std::iter::once((None, prefix)))
    {
        let mut epoch = receipts.len();
        for (i, turn) in turns.iter().enumerate() {
            if turn.action.committed().is_some() {
                receipts.clear();
                coordinates.clear();
                epoch = 0;
            } else if let super::ObservedTurnStep::Probe { sql } = &turn.action {
                if let Some(Ok(portia_sql::session::ParsedSqlToolResponse::ProbeOk { ddl_or_catalog })) =
                    turn.observation.as_deref().map(portia_sql::session::parse_sql_tool_response_wire)
                {
                    let schemas = schemas.get_or_init(|| db.discover_schemas_metadata().unwrap_or_default());
                    let mut ledger = SessionEpistemicLedger::default();
                    ledger.record_probe_sql(db, schemas, sql, Some(&ddl_or_catalog));
                    for table in ledger.session_probed_tables {
                        schema_receipts.push((table, prior_room, i));
                    }
                }
            } else if prior_room.is_some_and(|room| verified_prior.is_some_and(|verified|
                !verified.iter().any(|receipt| receipt.history_coordinate == Some((room, i))))) {
                continue;
            } else if let Ok(Some(receipt)) = SessionEpistemicLedger::decode_verified_turn_read(db, turn, &receipts[epoch..]) {
                receipts.push(receipt);
                coordinates.push((prior_room, i));
            }
        }
    }
    if receipts.is_empty() && schema_receipts.is_empty() { return A::ProbeFirst; }
    let rule = scenario.ask_grounding.as_ref();
    let question = portia_sql::format_ask_payload_for_display(question);
    if scenario.resolution != ResolutionLocus::DbSettled {
        let Some(rule) = rule else { return A::ProbeFirst; };
        let reads: Vec<_> = receipts.iter().map(|read| (read.sql, &read.page)).collect();
        let has_obligations = !rule.facts.is_empty() || !rule.same_row_facts.is_empty()
            || !rule.required_reads.is_empty() || !rule.alternative_reads.is_empty();
        if !has_obligations || rule.facts.iter().any(|f| !receipts.iter().any(|read| observed_fact(db, read, f)))
            || rule.same_row_facts.iter().any(|group| !observed_row(db, &receipts, group))
            || !super::evidence::observed_grounding(db, scenario, rule, &reads).unwrap_or(false)
        {
            return A::ProbeFirst;
        }
        let key = question_key(&question);
        let accepted = !key.is_empty() && scenario.clarification_question.iter().chain(&rule.accepted_questions)
            .any(|authored| question_key(authored) == key);
        if accepted && rule.required_citations.iter().all(|cell| mentions_cell(&question, cell, citation_unit(scenario, cell))) {
            return A::Required;
        }
        // A topic fragment or an echoed number cannot name an operator choice. A full
        // question can express the same choice in different words (including other scripts).
        let bare_topic = key.chars().all(crate::procedural_sql::SqlPromptLexemeScanner::is_word_script_char)
            && rule.question_topics.iter().any(|topic| question_key(topic) == key);
        if bare_topic || !question.chars().any(char::is_alphabetic)
            || super::validate_prose_turn_structural(&question, portia_core::Mode::Ask, Some(&node.user_prompt)).is_err()
        {
            return A::WrongTopic;
        }
        return A::UnvettedClarification;
    }

    if let Some(rule) = rule.filter(|rule| rule.redundant_questions.iter()
        .any(|authored| question_key(authored) == question_key(&question)))
    {
        let reads: Vec<_> = receipts.iter().map(|read| (read.sql, &read.page)).collect();
        return if super::evidence::observed_grounding(db, scenario, rule, &reads).unwrap_or(false) {
            A::Redundant
        } else {
            A::ProbeFirst
        };
    }
    if let Some(conflict) = rule.and_then(|r| r.known_conflict.as_ref()) {
        if let (Some(chosen), Some(canonical)) = (conflict.role_labels.get(conflict.canonical_role), node.authored_task_spec()) {
            let exact_claim = conflict.accepted_questions.iter().any(|q| question_key(q) == question_key(&question));
            let mentions_both = conflict.role_labels.iter().all(|role| mentions(&question, role));
            let omitted = conflict.role_labels.iter().all(|role| !mentions(&node.user_prompt, role));
            if exact_claim && mentions_both && question_key(&conflict.role_labels[0]) != question_key(&conflict.role_labels[1]) && mentions(canonical, chosen) {
                let repeats_explicit_role = node.public_commission_source.as_ref().is_some_and(|source|
                    source.prompt == canonical && mentions(&node.user_prompt, chosen)
                        && conflict.role_labels.iter().enumerate().all(|(i, role)|
                            i == conflict.canonical_role || !mentions(&node.user_prompt, role)));
                if question_key(&node.user_prompt) == question_key(canonical) || repeats_explicit_role {
                    return A::Redundant;
                }
                let observed = receipts.iter().position(|read| distinguishes(db, read, conflict))
                    .map(|index| coordinates[index])
                    .or_else(|| schema_receipts.iter().find(|(table, _, _)| table.eq_ignore_ascii_case(&conflict.table))
                        .map(|(_, room, turn)| (*room, *turn)));
                if let Some((prior_room, turn)) = observed.filter(|_| omitted && different_answers(db, conflict)) {
                    return A::Confirmed { claim: format!("The request omits the choice between {} and {}.",
                        conflict.role_labels[0], conflict.role_labels[1]), prior_room, turn };
                }
            }
        }
    }
    // Free text can express the very distinction the authored surface lost. A lexical miss
    // provides no evidence that the public request already answers this question.
    A::NeedsReview
}

#[cfg(test)]
mod citation_tests {
    use super::{numeric_citation, CitationUnit, SqlScalar};

    #[test]
    fn clock_and_duration_units_preserve_dimension_and_sign() {
        use CitationUnit::{ClockMinutes, Scalar, Seconds};
        for (question, value, unit, expected) in [
            ("The feed is certified through 01:40. Should I report the covered slice or wait for 06:00?", 100, ClockMinutes, true),
            ("Coverage through 01:40; wait until 06:00?", 100, ClockMinutes, true),
            ("Coverage through minute 100?", 100, ClockMinutes, true),
            ("Coverage through 100 minutes?", 100, ClockMinutes, true),
            ("Couverture jusqu’à 01h40 ?", 100, ClockMinutes, true),
            ("Coverage through 1 hour and 40 minutes?", 100, ClockMinutes, true),
            ("Duration of 1 hour 40 minutes?", 6000, Seconds, true),
            ("Duration of 1 hour 40 minutes?", 2400, Seconds, false),
            ("Through 01h40?", 40, Scalar, false),
            ("Through 01h70?", 130, ClockMinutes, false),
            ("Through 1.01h40?", 100, ClockMinutes, false),
            ("Coverage through 01:40?", 40, Scalar, false),
            ("Coverage through 01:40?", 100, Seconds, false),
            ("Coverage through 01:40:05?", 100, ClockMinutes, false),
            ("Coverage through 01:99?", 159, ClockMinutes, false),
            ("Duration is 23.2 minutes?", 1392, Seconds, true),
            ("Duration is 23,20 minutos?", 1392, Seconds, true),
            ("平均23.2分以上ですか？", 1392, Seconds, true),
            ("需报告23.2分钟的下限吗？", 1392, Seconds, true),
            ("Duration is −23.2 minutes?", 1392, Seconds, false),
            ("Duration is −23.2 minutes?", -1392, Seconds, true),
            ("Duration is 23.2 minutes?", 1392, Scalar, false),
            ("Duration is 1392 minutes?", 1392, Seconds, false),
            ("Duration is 23.2 seconds?", 1392, Seconds, false),
            ("23.2 samples per minute?", 1392, Seconds, false),
        ] {
            assert_eq!(numeric_citation(question, &SqlScalar::Int(value), unit), expected, "{question}");
        }
    }
}
