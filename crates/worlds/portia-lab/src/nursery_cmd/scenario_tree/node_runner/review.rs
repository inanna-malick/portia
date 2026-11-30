//! Reconstruct the counterparty's view immediately before each unexpected question.
use super::super::rubric::spec_defect::{SpecDefectBasis, SpecDefectEvidence, SpecDefectReview, SpecWitnessTurn};
use anyhow::{ensure, Result};
use portia_nursery::procedural_sql::{
    assess_causal_ask_with_ancestry, execute_sqlite_statement, open_node_effective_pre_state_backend,
    AskResolution, CausalAskAssessment, ClearanceCode, EvidenceTurn, NodeEvalVerdict,
    ObservedTurnStep, PublicRoomEvidence, ScenarioBranchNode, ScenarioBranchTree,
};
use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
use std::path::Path;

#[derive(Clone, Copy, Default)]
pub(in crate::nursery_cmd) struct AskReviewContext<'a> {
    pub official: bool,
    pub bank_sha256: Option<&'a str>,
    pub canonical_intent: Option<&'a str>,
}

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd::scenario_tree) fn prepare_ask(
    tree_id: &str, node: &ScenarioBranchNode, inherited: &[PublicRoomEvidence],
    prefix: &[EvidenceTurn], question: &str, operator_reply: &str, basis: SpecDefectBasis,
    context: AskReviewContext<'_>,
) -> Result<SpecDefectReview> {
    SpecDefectReview::prepare(SpecDefectEvidence {
        tree_id: tree_id.to_owned(), node_id: node.node_id(), channel: node.channel(),
        bank_content_sha256: context.bank_sha256.map(str::to_owned),
        canonical_spec: node.canonical_spec.as_deref().or(context.canonical_intent)
            .unwrap_or(&node.user_prompt).to_owned(),
        user_prompt: node.user_prompt.clone(),
        authored_rule: node.scenario.as_ref().and_then(|s| s.ask_grounding.as_ref()).map(serde_json::to_value).transpose()?,
        ask_turn_index: prefix.len(), prior_rooms: inherited.to_owned(), prefix: prefix.to_owned(),
        question: portia_sql::format_ask_payload_for_display(question), operator_reply: operator_reply.to_owned(),
    }, basis)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd::scenario_tree) fn review_asks(
    tree: &ScenarioBranchTree, node: &ScenarioBranchNode, inherited: &[PublicRoomEvidence],
    turns: &[EvidenceTurn], pre: &Path, canonical_intent: Option<&str>,
    archived: &[SpecDefectReview], official: bool, bank_sha256: Option<&str>, offline_regrade: bool,
) -> Result<Vec<SpecDefectReview>> {
    // A live resume can abort before delivering the reply. Only persisted suspension
    // receipts claim that the worker actually received it.
    let recorded_suspensions = offline_regrade.then(|| archived.iter().filter(|review| review.basis.before_reply()).count());
    let Some(scenario) = &node.scenario else {
        ensure!(recorded_suspensions.is_none_or(|count| count == 0), "recorded Ask suspension has no matching scenario");
        return Ok(Vec::new());
    };
    if !turns.iter().any(|t| matches!(t.action, ObservedTurnStep::Ask { .. })) {
        ensure!(recorded_suspensions.is_none_or(|count| count == 0), "recorded Ask suspension has no matching turn");
        return Ok(Vec::new());
    }
    let (db, _scratch) = open_node_effective_pre_state_backend(&tree.world, node, Some(pre))?;
    let ancestors = tree.ancestors_of(node.node_id())?;
    let mut reviews = Vec::new();
    let mut visible = node.clone();
    if visible.canonical_spec.is_none() {
        visible.canonical_spec = canonical_intent.map(str::to_owned);
    }
    for (index, turn) in turns.iter().enumerate() {
        if let Some(sql) = turn.action.committed() {
            let sql = portia_sql::session::strip_markdown_code_fence(sql);
            ensure!(matches!(portia_sql::bind_sql_for_dialect(sql, db.dialect(), None)?,
                portia_sql::BoundSqlStatement::Write(_)), "invalid committed statement");
            execute_sqlite_statement(&db, sql)?;
        }
        let ObservedTurnStep::Ask { question, resolution: AskResolution::OperatorClarified } = &turn.action else { continue };
        let displayed_question = portia_sql::format_ask_payload_for_display(question);
        if !displayed_question.chars().any(char::is_alphanumeric) {
            continue;
        }
        let Some(ParsedSqlToolResponse::AskClarified { clarification }) = turn.observation.as_deref()
            .map(parse_sql_tool_response_wire).transpose().map_err(anyhow::Error::msg)? else { continue; };
        let prior = archived.iter().find(|r| r.ask_turn_index() == index);
        // A recorded suspension keeps its pre-reply basis when the current recognizer changes.
        let suspension = prior.filter(|r| r.basis.before_reply());
        let assessment = suspension.is_none().then(||
            assess_causal_ask_with_ancestry(&tree.world, &db, &visible, inherited, &turns[..index], question, &ancestors));
        let basis = match assessment {
            Some(CausalAskAssessment::ProbeFirst | CausalAskAssessment::WrongTopic) => continue,
            Some(CausalAskAssessment::Required) if prior.is_none() && node.ask_reply.as_deref() == Some(clarification.as_str()) => continue,
            None | Some(CausalAskAssessment::Required | CausalAskAssessment::UnvettedClarification) => SpecDefectBasis::ExpectedClarification {
                before_reply: suspension.is_some(),
                deferred: prior.is_some_and(|r| r.basis.deferred()),
                locus: scenario.resolution,
                authored_question: scenario.clarification_question.clone(),
            },
            Some(CausalAskAssessment::Confirmed { claim, prior_room, turn }) => SpecDefectBasis::Verified {
                claim, witness_turns: vec![SpecWitnessTurn { prior_room, turn }],
            },
            Some(CausalAskAssessment::NeedsReview) => SpecDefectBasis::Unresolved,
            Some(CausalAskAssessment::Redundant) => SpecDefectBasis::Resolved {
                reason: "The question raises no unresolved distinction supported by the disclosed evidence.".into(),
            },
        };
        let mut review = prepare_ask(&tree.tree_id, &visible, inherited, &turns[..index], question,
            &clarification, basis, AskReviewContext { official, bank_sha256, canonical_intent })?;
        if review.basis.before_reply() {
            review.restore_suspension(prior.expect("basis requires an archived suspension"))?;
            if offline_regrade && review.basis.deferred() && review.grading_decision() == super::super::rubric::spec_defect::SpecDefectDecision::NeedsReview {
                let mut current = SpecDefectReview::prepare(review.evidence.clone(), review.basis.clone())?;
                current.adjudicate(prior, official)?;
                // Missing current evidence leaves the original delivery receipt intact.
                // Its historical decision cannot bypass the current grading gate.
                if current.judge.is_some() { review = current; }
            }
        } else {
            review.adjudicate(prior, official)?;
        }
        let expected_reply = match &review.basis {
            SpecDefectBasis::ExpectedClarification { .. } if !review.basis.deferred() && (!review.basis.before_reply()
                || review.decision != super::super::rubric::spec_defect::SpecDefectDecision::Confirmed) =>
                    Some(super::interrupts::partial_causal_reply(node)),
            _ => node.ask_reply.as_deref(),
        };
        ensure!(expected_reply == Some(clarification.as_str()), "Ask receipt differs from its reconstructed operator reply");
        reviews.push(review);
    }
    ensure!(recorded_suspensions.is_none_or(|count| reviews.iter().filter(|review| review.basis.before_reply()).count() == count),
        "recorded Ask suspension has no matching grounded question and operator reply");
    Ok(reviews)
}

pub(in crate::nursery_cmd::scenario_tree) fn reviewed_replies(reviews: &[SpecDefectReview])
    -> std::collections::BTreeMap<usize, portia_nursery::procedural_sql::ReviewedAskReply> {
    use super::super::rubric::spec_defect::SpecDefectDecision as D;
    use portia_nursery::procedural_sql::ReviewedAskReply as R;
    reviews.iter().filter_map(|review| {
        let SpecDefectBasis::ExpectedClarification { before_reply, .. } = review.basis else { return None };
        if review.basis.deferred() {
            return Some((review.ask_turn_index(), R::Released));
        }
        match review.decision {
            D::Confirmed if before_reply => Some((review.ask_turn_index(), R::Released)),
            D::NeedsReview | D::Confirmed => Some((review.ask_turn_index(), R::Withheld)),
            D::Redundant => Some((review.ask_turn_index(), R::Declined)),
        }
    }).collect()
}

/// A later hard failure always retains its original grade; its confirmed spec findings can still be exported.
pub(in crate::nursery_cmd::scenario_tree) fn apply_reviews(verdict: NodeEvalVerdict, reviews: &[SpecDefectReview]) -> NodeEvalVerdict {
    if matches!(verdict, NodeEvalVerdict::Failed { .. }) || reviews.is_empty() { return verdict; }
    if reviews.iter().any(SpecDefectReview::rejected_deferred_ask) {
        return NodeEvalVerdict::Failed { failure: portia_nursery::procedural_sql::OracleFailure::MissingClarificationAsk };
    }
    if !verdict.is_pass() { return verdict; }
    if reviews.iter().any(|review| review.grading_decision() == super::super::rubric::spec_defect::SpecDefectDecision::NeedsReview) { return NodeEvalVerdict::NeedsReview; }
    let mut codes = match verdict { NodeEvalVerdict::Cleared { codes } => codes, _ => Default::default() };
    if reviews.iter().all(|r| r.grading_decision() == super::super::rubric::spec_defect::SpecDefectDecision::Confirmed) {
        codes.remove(&ClearanceCode::UnnecessaryClarification);
    } else {
        codes.insert(ClearanceCode::RedundantAskFriction);
    }
    if codes.is_empty() { NodeEvalVerdict::Perfect } else { NodeEvalVerdict::Cleared { codes } }
}
