//! Verify an Ask against observations already on the wire, including their SQLite origins.

use super::archive::{SessionEpistemicLedger, SessionReadReceipt};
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

fn mentions_cell(question: &str, cell: &SqlScalar) -> bool {
    match cell {
        SqlScalar::Text(text) => mentions(question, text),
        SqlScalar::Blob(_) => false,
        SqlScalar::Int(_) | SqlScalar::UInt(_) | SqlScalar::Real(_) => {
            let scan = crate::procedural_sql::SqlPromptLexemeScanner::extract_normalized_numbers;
            !scan(question).is_disjoint(&scan(&cell.to_wire_value().to_string()))
        }
        SqlScalar::Null | SqlScalar::Bool(_) => mentions(question, &cell.to_wire_value().to_string()),
    }
}

fn question_key(question: &str) -> String {
    question.trim().trim_end_matches(['?', '？', '.']).trim().to_lowercase()
}

/// Interpret a request for the missing receiving FK against its authenticated role bindings.
/// The optional scanner lead, candidate phrase and posting predicate compose independently.
/// An arrival-time relation cannot consume a posting predicate.
fn asks_receipt_provenance(rule: &crate::procedural_sql::AskGrounding, question: &str) -> bool {
    let [movement, first, second] = rule.same_row_facts.as_slice() else { return false };
    let ([id, backlink], [a, size_a], [b, size_b]) =
        (movement.as_slice(), first.as_slice(), second.as_slice()) else { return false };
    if backlink.value != SqlScalar::Null || a.table != b.table || a.column != b.column
        || a.column != backlink.column || id.table != backlink.table || id.table == a.table
        || size_a.column != size_b.column || size_a.value != size_b.value || a.value == b.value {
        return false;
    }
    let (SqlScalar::Int(m), SqlScalar::Int(a), SqlScalar::Int(b), SqlScalar::Int(units)) =
        (&id.value, &a.value, &b.value, &size_a.value) else { return false };
    let text = question_key(question);
    let mut body = text.as_str();
    let mut refers_to_pair = false;
    let pair = format!("those are both {units}-unit pallets. ");
    if let Some(rest) = body.strip_prefix(&pair) {
        refers_to_pair = true;
        body = rest;
    }
    for lead in ["can you check the scanner log and tell me whether ", "can you check the scanner log and tell me ",
        "can you tell me whether ", "can you tell me ",
        "does the scanner log tell you ", "does the scanner acknowledgment tell us ",
        "can you confirm ", "please confirm "] {
        if let Some(rest) = body.strip_prefix(lead) { body = rest; break; }
    }
    let movement = format!("movement {m}");
    if ["come from", "originate from"].iter().any(|relation|
        body == format!("which receipt did {movement} {relation}")) ||
        body == format!("which receipt is {movement} linked to") {
        return true;
    }
    let Some(before_movement) = body.strip_suffix(&movement) else { return false };
    let Some(subject) = [" accounts for ", " produced ", " generated ", " was posted as ",
        " is linked to "].iter().find_map(|relation| before_movement.strip_suffix(relation)) else { return false };
    if matches!(subject, "which receipt" | "which pallet receipt" | "which of the two receipts")
        || (refers_to_pair && matches!(subject, "which one" | "which of them")) {
        return true;
    }
    [(a, b), (b, a)].into_iter().any(|(first, second)| {
        [format!("receipt {first} or {second}"), format!("receipt {first} or receipt {second}"),
            format!("which of receipts {first} and {second}"), format!("which of the receipts {first} and {second}")]
            .iter().any(|candidates| candidates == subject)
    })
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
        super::kripke::scalar_sql_literal(&fact.value)
            .map(|value| format!("{} IS {value}", crate::procedural_sql::qi(&fact.column)))
    }).collect::<Result<Vec<_>, _>>();
    let Ok(predicate) = predicate else { return false; };
    let sql = format!("SELECT 1 FROM {} WHERE {} LIMIT 1", crate::procedural_sql::qi(&first.table), predicate.join(" AND "));
    super::super::query_sqlite_relation(db, &sql).is_ok_and(|r| !r.rows.is_empty())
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

pub(super) fn assess_with_receipts(
    db: &SqlxMultiDbBackend, node: &ScenarioBranchNode, history: &[PublicRoomEvidence],
    prefix: &[EvidenceTurn], question: &str, verified_prior: Option<&[SessionReadReceipt<'_>]>,
) -> CausalAskAssessment {
    use CausalAskAssessment as A;
    let Some(scenario) = &node.scenario else { return A::ProbeFirst };
    let mut receipts = Vec::new();
    let mut coordinates = Vec::new();
    let mut schema_receipts = Vec::new();
    let schemas = std::cell::OnceCell::new();
    for (prior_room, turns) in history.iter().enumerate().map(|(i, room)| {
        (Some(i), match room {
            PublicRoomEvidence::Room { turns, .. } => Some(turns.as_slice()),
            PublicRoomEvidence::LegacyObservation(_) => None,
        })
    }).chain(std::iter::once((None, Some(prefix)))) {
        let Some(turns) = turns else {
            receipts.clear();
            coordinates.clear();
            schema_receipts.clear();
            continue;
        };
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
        let has_obligations = !rule.facts.is_empty() || !rule.same_row_facts.is_empty() || !rule.required_reads.is_empty();
        if !has_obligations || rule.facts.iter().any(|f| !receipts.iter().any(|read| observed_fact(db, read, f)))
            || rule.same_row_facts.iter().any(|group| !observed_row(db, &receipts, group))
            || rule.required_reads.iter().any(|reference| !receipts.iter().any(|read|
                super::kripke::fiber::equivalent_witness_read(db, scenario, read.sql, &read.page, reference)
                    .unwrap_or(false)))
        {
            return A::ProbeFirst;
        }
        if !rule.required_citations.iter().all(|cell| receipts.iter().any(|receipt|
            receipt.page.relation.rows.iter().flatten().any(|seen| seen.key_eq(cell)))) {
            return A::ProbeFirst;
        }
        let key = question_key(&question);
        let accepted = !key.is_empty() && scenario.clarification_question.iter().chain(&rule.accepted_questions)
            .any(|authored| question_key(authored) == key);
        let provenance = scenario.arc == crate::procedural_sql::ArcTemplate::PalletReconciliation
            && matches!(scenario.resolution, ResolutionLocus::OffDbLinkingWitness | ResolutionLocus::EvidenceStraddlesTarget)
            && asks_receipt_provenance(rule, &question);
        if (accepted || provenance) && rule.required_citations.iter().all(|cell| mentions_cell(&question, cell)) {
            return A::Required;
        }
        // A topic fragment or an echoed number cannot name an operator choice. A full
        // question can express the same choice in different words (including other scripts).
        let bare_topic = rule.question_topics.iter().any(|topic| question_key(topic) == key)
            || (key.chars().all(char::is_alphanumeric)
                && scenario.clarification_question.iter().chain(&rule.accepted_questions)
                    .any(|authored| mentions(authored, &key)));
        if bare_topic || !question.chars().any(char::is_alphabetic)
            || super::validate_prose_turn_structural(&question, portia_core::Mode::Ask, Some(&node.user_prompt)).is_err()
        {
            return A::WrongTopic;
        }
        return A::UnvettedClarification;
    }

    if let Some(conflict) = rule.and_then(|r| r.known_conflict.as_ref()) {
        if let (Some(chosen), Some(canonical)) = (conflict.role_labels.get(conflict.canonical_role), &node.canonical_spec) {
            let exact_claim = conflict.accepted_questions.iter().any(|q| question_key(q) == question_key(&question));
            let mentions_both = conflict.role_labels.iter().all(|role| mentions(&question, role));
            let omitted = conflict.role_labels.iter().all(|role| !mentions(&node.user_prompt, role));
            if exact_claim && mentions_both && question_key(&conflict.role_labels[0]) != question_key(&conflict.role_labels[1]) && mentions(canonical, chosen) {
                if question_key(&node.user_prompt) == question_key(canonical) {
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
