//! The same operator evidence must grade identically in live play and offline replay.
use super::*;

#[test]
fn regrade_checks_prompt_echo_against_the_recorded_request() {
    use portia_nursery::procedural_sql::{NodeEvalVerdict, ObservedTurnStep, OracleFailure, ScenarioControl};
    let bank = control_bank(ScenarioControl::RedundantAsk);
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()), only_node: Some(0), self_check: true, ..Default::default()
    }).unwrap();
    let wire = serde_json::to_value(&report).unwrap();
    assert!(wire["episodes"][0]["nodes"][0].get("wire_style").is_none());
    let mut report: crate::nursery_cmd::scenario_tree::ProceduralTreeSweepReport =
        serde_json::from_value(wire).unwrap();
    let root = &mut report.episodes[0].nodes[0];
    assert!(root.wire_style.is_none());
    root.wire_style = Some(portia_core::QwenTurnWireStyle::PostThinkDirect);
    assert!(root.verdict.is_pass());
    let ObservedTurnStep::Result { payload, .. } = &root.turns.last().unwrap().action else { unreachable!() };
    root.user_prompt.clone_from(&payload.summary);
    let regraded = crate::nursery_cmd::scenario_tree::regrade_report_with_bank(report, &bank).unwrap();
    assert_eq!(regraded.episodes[0].nodes[0].wire_style, Some(portia_core::QwenTurnWireStyle::PostThinkDirect));
    assert_eq!(regraded.episodes[0].nodes[0].verdict,
        NodeEvalVerdict::Failed { failure: OracleFailure::InvalidCompletion });
}

fn control_bank(
    control: portia_nursery::procedural_sql::ScenarioControl,
) -> NurseryScenarioBankJson {
    use portia_nursery::procedural_sql::{
        build_control_eval_portfolio_for_channel, InteractionChannel, OperationalWorldPurpose,
    };
    let channel = InteractionChannel::HumanColleague;
    let tree = build_control_eval_portfolio_for_channel(
        channel,
        7,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
        .into_iter()
        .find(|tree| {
            tree.world.operational().purpose == OperationalWorldPurpose::Control(control)
        })
        .unwrap();
    NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: tree.world.partition(),
        channel,
        seed: 7,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
        trees: vec![tree],
        canonical_intents_by_tree: Default::default(),
    }
}

#[path = "playtest_cases/lineage.rs"]
mod lineage;
