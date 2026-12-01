use super::*;
use crate::procedural_sql::{
    build_control_eval_portfolio_for_channel, build_transfer_eval_portfolio_for_channel,
    calibration_corpus_for_channel,
};
use std::collections::{BTreeMap, BTreeSet};

fn check_forms(source: &str, bodies: &[String]) {
    assert_eq!(bodies.first().map(String::as_str), Some(source));
    assert_eq!(bodies.iter().collect::<BTreeSet<_>>().len(), 6, "{source}: {bodies:?}");
    let numbers = |text: &str| {
        text.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty())
            .map(str::to_owned).collect::<BTreeSet<_>>()
    };
    for body in bodies {
        assert_eq!(numbers(body), numbers(source), "{source} -> {body}");
    }
}

#[test]
fn public_calibration_forms_match_across_physical_arms_and_lineages() -> Result<()> {
    let mut seen = BTreeMap::new();
    let mut matched = 0;
    for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
        for tree in calibration_corpus_for_channel(channel, None, 24, 0x9982, None) {
            for node in tree.nodes.iter().filter(|n| n.scenario.as_ref().unwrap().calibration_exercise.is_some()) {
                let bodies = variants(&tree.world, node)?.unwrap();
                check_forms(&node.user_prompt, &bodies);
                if let Some(prior) = seen.insert(node.user_prompt.clone(), bodies.clone()) {
                    assert_eq!(prior, bodies);
                    matched += 1;
                }
            }
        }
    }
    assert!(matched > 100);
    Ok(())
}

#[test]
fn all_external_transfer_commissions_keep_their_public_scope() -> Result<()> {
    for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
        for mut tree in build_transfer_eval_portfolio_for_channel(channel, 0) {
            super::super::apply_operational_prompt_overlay(&mut tree, channel, ScenarioLanguage::English, OperationalPromptFlavor::Plain)?;
            for node in &tree.nodes {
                let bodies = variants(&tree.world, node)?.unwrap();
                check_forms(&node.user_prompt, &bodies);
                for literal in &node.prompt_contract.required_literals {
                    let (SqlLiteralToken::Text(literal) | SqlLiteralToken::SignedNumber(literal)) = literal;
                    if node.user_prompt.contains(literal) {
                        assert!(bodies.iter().all(|b| b.contains(literal)), "{literal}: {bodies:?}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn localized_date_controls_preserve_displayed_ambiguity_and_shift_handoffs() -> Result<()> {
    use crate::procedural_sql::ScenarioControl::{FlaggedSpecDefect, HumanIntentChoice};
    for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
        for language in ScenarioLanguage::ALL {
            let mut seen = BTreeMap::new();
            for mut tree in build_control_eval_portfolio_for_channel(channel, 312) {
                let control = tree.world.operational().unwrap().control_script().unwrap();
                super::super::apply_operational_prompt_overlay(&mut tree, channel, language, OperationalPromptFlavor::ShiftHandoff)?;
                for node in &tree.nodes {
                    let Some(bodies) = variants(&tree.world, node)? else { continue };
                    check_forms(&node.user_prompt, &bodies);
                    if matches!(control, FlaggedSpecDefect | HumanIntentChoice) {
                        let beat = node.scenario.as_ref().unwrap().beat;
                        if let Some(prior) = seen.insert(format!("{beat:?}"), bodies.clone()) {
                            assert_eq!(prior, bodies, "identical displayed requests must share every form");
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
