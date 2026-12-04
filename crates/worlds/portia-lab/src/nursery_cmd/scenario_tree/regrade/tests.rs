use super::*;
use crate::nursery_cmd::scenario_tree::{
    build_eval_scenario_bank, run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig,
};
use crate::nursery_cmd::NurseryActFilter;

#[test]
fn missing_legacy_dialect_and_realization_regrade_as_sqlite() -> Result<()> {
    let bank = build_eval_scenario_bank(
        Some(NurseryActFilter::Development), None, 1, Some(12), 7, 1, 3, 3, false, None, 1, None,
    )?;
    let original = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        only_node: Some(0), loaded_bank: Some(bank.clone()), self_check: true, jobs: Some(1), ..Default::default()
    })?;
    let mut archive = serde_json::to_value(&original)?;
    let fields = archive.as_object_mut().context("missing JSON report")?;
    fields.remove("dialect");
    fields.remove("realization_sha256");
    let legacy = regrade_report_with_bank(serde_json::from_value(archive)?, &bank)?;
    assert_eq!(legacy.dialect, NurseryDialect::Sqlite);
    assert_eq!(legacy.episodes[0].nodes[0].verdict, original.episodes[0].nodes[0].verdict);
    Ok(())
}
