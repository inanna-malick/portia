//! Localized questions, counterparty replies and corrections. Evidence requirements,
//! SQL, verdicts, hidden mutations and consent decisions stay on the original node.

use super::*;
use crate::procedural_sql::{
    CausalTurn, OperationalSqlWorld, ResolutionLocus, ScenarioBranchTree, StepDriverEffect,
    WriteApprovalPolicy,
};
use anyhow::{ensure, Context, Result};
use portia_core::{Mode, SessionInterruptReply};
mod abstention;
mod clarification;
pub(crate) use clarification::audience_reporting_floor;
mod controls;
pub(super) use controls::render as render_control;
mod replies;

pub(super) struct Clarification {
    question: String,
    paraphrase: String,
    retry: String,
}

fn set_surface_channel(node: &mut ScenarioBranchNode, channel: InteractionChannel, language: ScenarioLanguage) {
    node.session.channel = channel;
    node.session.actor.language = language;
    node.subagent_brief_style = channel.is_subagent().then_some(crate::procedural_sql::SubagentBriefStyle::DirectDirective);
    if channel.is_subagent() {
        node.session.actor.language = ScenarioLanguage::English;
        node.session.actor.persona = crate::procedural_sql::PersonaCard::DirectEngineer;
        node.session.actor.actor_traits.clear();
        node.session.actor.schema_visibility = crate::procedural_sql::SchemaVisibility::BlindDomainConcepts;
        node.turn_hazards.clear();
        node.english_opening = None;
    }
}

/// Project only the public language and scripted conversational effects of an existing
/// node. The SQL, witness sets, bounds, approval action and branch coordinates are preserved.
pub fn apply_operational_node_overlay(
    world: &ProceduralSqlWorld,
    node: &mut ScenarioBranchNode,
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    flavor: OperationalPromptFlavor,
) -> Result<()> {
    node.restore_public_commission_source();
    if node
        .scenario
        .as_ref()
        .is_some_and(|turn| turn.calibration_exercise.is_some())
    {
        // The compiler authored this surface for a distinct training rule.
        set_surface_channel(node, channel, node.language());
        return Ok(());
    }
    let lang = if channel.is_subagent() {
        ScenarioLanguage::English
    } else {
        lang
    };
    if let Some(crate::procedural_sql::DbProjectionOp::Transfer { fixture, case }) = world.causal_state().map(|state| state.projection) {
        ensure!(lang == ScenarioLanguage::English && flavor == OperationalPromptFlavor::Plain,
            "the sealed external suite has a fixed English commissioning surface");
        node.user_prompt = if channel.is_subagent() {
            let turn = node.scenario.as_ref().context("missing external transfer turn")?;
            crate::procedural_sql::tasks::causal::transfer::ipc_request(fixture, case, turn.beat)
        } else {
            node.canonical_spec.clone().context("missing external commission")?
        };
        set_surface_channel(node, channel, lang);
        return Ok(());
    }
    if let Some(control) = world.operational().and_then(|w| w.control_script())
    {
        if controls::apply(world, node, control, channel, lang, flavor)? {
            return Ok(());
        }
    }
    let prompt = render_operational_request(world, node, channel, lang, flavor)
        .context("operational prompt overlay requires a matching story and physical world")?;
    let model = world.operational().context("operational world missing")?;
    let turn = node
        .scenario
        .as_ref()
        .context("operational scenario missing")?;
    let reply = replies::answer(model, turn.beat, lang, &node.operator_policy);
    let clarify = if turn.resolution == ResolutionLocus::DbSettled {
        None
    } else {
        Some(clarification::render(model, turn, lang)?)
    };
    let mut accepted = std::collections::BTreeSet::new();
    if clarify.is_some() {
        for language in ScenarioLanguage::ALL {
            let version = clarification::render(model, turn, language)?;
            accepted.insert(version.question);
            if turn
                .ask_grounding
                .as_ref()
                .is_some_and(|rule| rule.required_citations.is_empty())
            {
                accepted.insert(version.paraphrase);
            }
        }
    }
    // The same floor-change question is appropriate for an unknown attendance event
    // and unnecessary for a settled question about what these records establish.
    let mut redundant = std::collections::BTreeSet::new();
    if matches!(turn.read_obligation, crate::procedural_sql::ReadObligation::ClaimJustification { .. }) {
        for language in ScenarioLanguage::ALL {
            let paired = clarification::render(model, turn, language)?;
            redundant.extend([paired.question, paired.paraphrase]);
        }
    }
    let question = clarify.as_ref().map(|c| c.question.as_str());
    // Check before mutating: partial edits would leave a stale English reference inside the node.
    ensure!(
        clarify.is_none() || turn.ask_grounding.is_some(),
        "unresolved operational scenario lacks a grounding rule"
    );
    for step in &node.reference_steps {
        if matches!(
            step.driver_effect,
            StepDriverEffect::Execute {
                ask_reply: Some(SessionInterruptReply::ClarifyAnswer(_))
            }
        ) {
            ensure!(
                step.mode == Mode::Ask && question.is_some(),
                "recorded clarification does not match the operational story"
            );
        }
    }
    let result = if node.language() != lang && node.reference_steps.iter().any(|s| s.mode == Mode::Result) {
        Some(crate::procedural_sql::tree::operational::localized_result_cursor(world, node, lang)?)
    } else { None };
    set_surface_channel(node, channel, lang);
    node.user_prompt = prompt.user_prompt;
    node.canonical_spec = Some(prompt.canonical_spec);
    node.prompt_contract = prompt.prompt_contract;
    for step in &mut node.reference_steps {
        if let Some(result) = result.as_ref().filter(|_| step.mode == Mode::Result) {
            step.payload.clone_from(result);
        }
        if step.mode == Mode::Abstain {
            step.payload = abstention::explanation(model, &node.oracle, lang)?;
        }
        match &mut step.driver_effect {
            StepDriverEffect::Execute {
                ask_reply: Some(SessionInterruptReply::ClarifyAnswer(answer)),
            } => {
                step.payload = question.expect("validated clarification").to_owned();
                answer.clone_from(&reply);
            }
            StepDriverEffect::InterceptOperatorRevise { operator_note } => {
                operator_note.clone_from(&reply)
            }
            _ => {}
        }
    }
    if let WriteApprovalPolicy::Revise { operator_note, .. } = &mut node.operator_policy {
        operator_note.clone_from(&reply);
    }
    if node.ask_reply.is_some() {
        node.ask_reply = Some(reply);
    }
    if !redundant.is_empty() {
        let rule = node.scenario.as_mut().and_then(|turn| turn.ask_grounding.as_mut())
            .context("claim-support control lacks its evidence contract")?;
        rule.redundant_questions = redundant.into_iter().collect();
    }
    if let Some(clarify) = clarify {
        let turn = node.scenario.as_mut().expect("validated scenario");
        let grounding = turn.ask_grounding.as_mut().expect("validated grounding");
        accepted.extend(grounding.accepted_questions.iter().cloned());
        grounding.accepted_questions = accepted.into_iter().collect();
        grounding.otherwise_reply = Some(clarify.retry);
    }
    Ok(())
}

pub fn apply_operational_prompt_overlay(
    tree: &mut ScenarioBranchTree,
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    flavor: OperationalPromptFlavor,
) -> Result<()> {
    let mut nodes = tree.nodes.clone();
    for node in &mut nodes {
        apply_operational_node_overlay(&tree.world, node, channel, lang, flavor)?;
    }
    tree.nodes = nodes;
    tree.channel = channel;
    Ok(())
}
