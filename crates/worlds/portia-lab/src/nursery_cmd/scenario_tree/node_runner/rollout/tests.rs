use anyhow::Result;
use crate::nursery_cmd::{
    build_eval_scenario_bank, run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig,
};
#[test]
fn calibration_rollout_rejects_heldout_and_unobserved_sources_before_worker_launch() -> Result<()> {
    let heldout = build_eval_scenario_bank(None, None, 1, None, 17, 1, 1, 1, false, None, 1, None)?;
    let mut cfg = ProceduralTreeRunConfig {
        record_calibration_rollout: true,
        loaded_bank: Some(heldout),
        structural_only: true,
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio("unreachable-recording-worker".into()),
        ..Default::default()
    };
    let err = run_procedural_nursery_tree_sweep(&cfg)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("requires CalibrationTrain bank and worlds"),
        "{err}"
    );
    cfg.loaded_bank.as_mut().unwrap().partition =
        portia_nursery::procedural_sql::WorldPartition::CalibrationTrain;
    let err = run_procedural_nursery_tree_sweep(&cfg)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("requires CalibrationTrain bank and worlds"),
        "{err}"
    );
    cfg.self_check = true;
    let err = run_procedural_nursery_tree_sweep(&cfg)
        .unwrap_err()
        .to_string();
    assert!(err.contains("requires a live worker"), "{err}");
    Ok(())
}
