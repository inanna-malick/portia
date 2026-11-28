use portia_core::Mode;
use portia_nursery::procedural_sql::*;

fn write_evidence_fixture() -> ScenarioBranchTree {
    let spec = stratified_world_spec(WorldPartition::CalibrationTrain, 0, 42);
    tree::build_calibration_fanout_on_world(ProceduralSqlWorld::new(spec), 0, 42, "cal_tree", None)
}

fn intent(task: BranchTaskKind) -> TurnIntentSpec {
    TurnIntentSpec {
        task,
        opening_hint: 0,
        diagnostic_style: DiagnosticReadStyle::NarrowColumns,
        turn_hazards: Vec::new(),
    }
}

#[path = "veto_and_write_evidence/write_receipts.rs"]
mod write_receipts;
#[path = "veto_and_write_evidence/schema_evidence.rs"]
mod schema_evidence;
#[path = "veto_and_write_evidence/counterfactual_reads.rs"]
mod counterfactual_reads;
#[path = "veto_and_write_evidence/client_rubric.rs"]
mod client_rubric;
