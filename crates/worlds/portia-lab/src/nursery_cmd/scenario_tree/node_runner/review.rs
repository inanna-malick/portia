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

#[allow(clippy::too_many_arguments)]
pub(in crate::nursery_cmd::scenario_tree) fn review_asks(
    tree: &ScenarioBranchTree, node: &ScenarioBranchNode, inherited: &[PublicRoomEvidence],
    turns: &[EvidenceTurn], pre: &Path, canonical_intent: Option<&str>,
    archived: &[SpecDefectReview], official: bool, bank_sha256: Option<&str>,
) -> Result<Vec<SpecDefectReview>> {
    let Some(scenario) = &node.scenario else { return Ok(Vec::new()) };
    if !turns.iter().any(|t| matches!(t.action, ObservedTurnStep::Ask { .. })) {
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
        let basis = match assess_causal_ask_with_ancestry(&tree.world, &db, &visible, inherited, &turns[..index], question, &ancestors) {
            CausalAskAssessment::ProbeFirst | CausalAskAssessment::WrongTopic | CausalAskAssessment::Required => continue,
            CausalAskAssessment::UnvettedClarification => SpecDefectBasis::ExpectedClarification {
                locus: scenario.resolution,
                authored_question: scenario.clarification_question.clone(),
            },
            CausalAskAssessment::Confirmed { claim, prior_room, turn } => SpecDefectBasis::Verified {
                claim, witness_turns: vec![SpecWitnessTurn { prior_room, turn }],
            },
            CausalAskAssessment::NeedsReview => SpecDefectBasis::Unresolved,
            CausalAskAssessment::Redundant => SpecDefectBasis::Resolved {
                reason: "The question raises no unresolved distinction supported by the disclosed evidence.".into(),
            },
        };
        let expected_reply = match &basis {
            SpecDefectBasis::ExpectedClarification { .. } => Some(super::interrupts::partial_causal_reply(node)),
            _ => node.ask_reply.as_deref(),
        };
        ensure!(expected_reply == Some(clarification.as_str()), "Ask receipt differs from its reconstructed operator reply");
        let evidence = SpecDefectEvidence {
            tree_id: tree.tree_id.clone(), node_id: node.node_id(), channel: node.channel(),
            bank_content_sha256: bank_sha256.map(str::to_owned),
            canonical_spec: visible.canonical_spec.clone().unwrap_or_else(|| node.user_prompt.clone()),
            user_prompt: node.user_prompt.clone(), authored_rule: scenario.ask_grounding.as_ref().map(serde_json::to_value).transpose()?,
            ask_turn_index: index, prior_rooms: inherited.to_owned(), prefix: turns[..index].to_owned(),
            question: displayed_question, operator_reply: clarification,
        };
        let mut review = SpecDefectReview::prepare(evidence, basis)?;
        review.adjudicate(archived.iter().find(|r| r.ask_turn_index() == index), official)?;
        reviews.push(review);
    }
    Ok(reviews)
}

/// A later hard failure always retains its original grade; its confirmed spec findings can still be exported.
pub(in crate::nursery_cmd::scenario_tree) fn apply_reviews(verdict: NodeEvalVerdict, reviews: &[SpecDefectReview]) -> NodeEvalVerdict {
    if !verdict.is_pass() || reviews.is_empty() { return verdict; }
    if reviews.iter().any(SpecDefectReview::is_pending) { return NodeEvalVerdict::NeedsReview; }
    let mut codes = match verdict { NodeEvalVerdict::Cleared { codes } => codes, _ => Default::default() };
    if reviews.iter().all(|r| r.decision == super::super::rubric::spec_defect::SpecDefectDecision::Confirmed) {
        codes.remove(&ClearanceCode::UnnecessaryClarification);
    } else {
        codes.insert(ClearanceCode::RedundantAskFriction);
    }
    if codes.is_empty() { NodeEvalVerdict::Perfect } else { NodeEvalVerdict::Cleared { codes } }
}
