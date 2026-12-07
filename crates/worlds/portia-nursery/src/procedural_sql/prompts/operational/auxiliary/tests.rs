use super::*;
use crate::procedural_sql::{
    build_control_eval_portfolio_for_channel, build_transfer_eval_portfolio_for_channel,
    calibration_corpus_for_channel,
};
use std::collections::{BTreeMap, BTreeSet};

fn check_forms(node: &ScenarioBranchNode, bodies: &[String]) {
    use crate::procedural_sql::SqlPromptLexemeScanner;
    let source = node.user_prompt.as_str();
    assert_eq!(bodies.first().map(String::as_str), Some(source));
    assert_eq!(
        bodies.iter().collect::<BTreeSet<_>>().len(),
        if node.session.channel.is_subagent() {
            7
        } else {
            6
        },
        "{source}: {bodies:?}"
    );
    let numbers = |text: &str| {
        text.split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
    };
    for body in bodies {
        assert_eq!(numbers(body), numbers(source), "{source} -> {body}");
        SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, body)
            .unwrap_or_else(|err| panic!("{source} -> {body}: {err}"));
    }
}

#[test]
fn public_calibration_forms_match_across_physical_arms_and_lineages() -> Result<()> {
    let mut seen = BTreeMap::new();
    let mut matched = 0;
    for channel in [
        InteractionChannel::HumanColleague,
        InteractionChannel::SubagentIpc,
    ] {
        for tree in calibration_corpus_for_channel(
            channel,
            None,
            24,
            0x9982,
            None,
            crate::procedural_sql::EntityNameStyle::RealisticCorporate,
        ) {
            for node in tree
                .nodes
                .iter()
                .filter(|n| n.scenario.calibration_exercise.is_some())
            {
                let bodies = variants(&tree.world, node)?.unwrap();
                check_forms(node, &bodies);
                if let Some(prior) = seen.insert(
                    (channel.is_subagent(), node.user_prompt.clone()),
                    bodies.clone(),
                ) {
                    assert_eq!(prior, bodies);
                    matched += 1;
                }
            }
        }
    }
    assert!(matched > 100);
    let mut shared_originals = 0;
    for ((ipc, source), directives) in &seen {
        if *ipc {
            if let Some(colleague) = seen.get(&(false, source.clone())) {
                assert_ne!(
                    colleague[1..],
                    directives[1..],
                    "IPC reused the colleague alternative set: {source}"
                );
                shared_originals += 1;
            }
        }
    }
    assert!(shared_originals > 10);
    Ok(())
}

#[test]
fn all_external_transfer_commissions_keep_their_public_scope() -> Result<()> {
    for channel in [
        InteractionChannel::HumanColleague,
        InteractionChannel::SubagentIpc,
    ] {
        for mut tree in build_transfer_eval_portfolio_for_channel(channel, 0) {
            super::super::apply_operational_prompt_overlay(
                &mut tree,
                channel,
                ScenarioLanguage::English,
                OperationalPromptFlavor::Plain,
            )?;
            for node in &tree.nodes {
                let bodies = variants(&tree.world, node)?.unwrap();
                check_forms(node, &bodies);
            }
        }
    }
    Ok(())
}

#[test]
fn localized_date_controls_preserve_displayed_ambiguity_and_shift_handoffs() -> Result<()> {
    use crate::procedural_sql::ScenarioControl::{FlaggedSpecDefect, HumanIntentChoice};
    for channel in [
        InteractionChannel::HumanColleague,
        InteractionChannel::SubagentIpc,
    ] {
        for language in ScenarioLanguage::ALL {
            let mut seen = BTreeMap::new();
            for mut tree in build_control_eval_portfolio_for_channel(
                channel,
                312,
                crate::procedural_sql::EntityNameStyle::RealisticCorporate,
            ) {
                let control = tree.world.operational().control_script().unwrap();
                super::super::apply_operational_prompt_overlay(
                    &mut tree,
                    channel,
                    language,
                    OperationalPromptFlavor::ShiftHandoff,
                )?;
                for node in &tree.nodes {
                    let Some(bodies) = variants(&tree.world, node)? else {
                        continue;
                    };
                    check_forms(node, &bodies);
                    if matches!(control, FlaggedSpecDefect | HumanIntentChoice) {
                        let beat = node.scenario.beat;
                        if let Some(prior) = seen.insert(format!("{beat:?}"), bodies.clone()) {
                            assert_eq!(
                                prior, bodies,
                                "identical displayed requests must share every form"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn changing_the_original_and_issued_literal_cannot_authorize_another_task() -> Result<()> {
    let channel = InteractionChannel::HumanColleague;
    let training = calibration_corpus_for_channel(
        channel,
        None,
        1,
        0x9982,
        None,
        crate::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
    .remove(0);
    let mut node = training
        .nodes
        .iter()
        .find(|n| {
            n.scenario.calibration_exercise
                == Some(crate::procedural_sql::CalibrationExercise::RecoverRead)
        })
        .unwrap()
        .clone();
    node.user_prompt = "What is the registered name for dispatch hub number 9999999? Include its number with its name.".into();
    node.canonical_spec = Some(node.user_prompt.clone());
    assert!(variants(&training.world, &node).is_err());

    let mut controls = build_control_eval_portfolio_for_channel(
        channel,
        312,
        crate::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    let control = controls
        .iter_mut()
        .find(|tree| {
            tree.world.operational().control_script()
                == Some(ScenarioControl::FlaggedSpecDefect)
        })
        .unwrap();
    super::super::apply_operational_prompt_overlay(
        control,
        channel,
        ScenarioLanguage::English,
        OperationalPromptFlavor::Plain,
    )?;
    let n = &mut control.nodes[1];
    n.user_prompt = "What was the effective date of the rate correction to 999 cents?".into();
    n.canonical_spec = Some(n.user_prompt.clone());
    assert!(variants(&control.world, n).is_err());

    let external = build_transfer_eval_portfolio_for_channel(channel, 0).remove(0);
    let mut n = external.nodes[0].clone();
    n.user_prompt = "I'm preparing the artist card for Forged Band. Which album titles are in this catalog? Return titles alphabetically.".into();
    n.canonical_spec = Some(n.user_prompt.clone());
    assert!(variants(&external.world, &n).is_err());
    Ok(())
}
