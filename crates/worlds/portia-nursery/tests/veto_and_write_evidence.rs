use portia_core::Mode;
use portia_nursery::procedural_sql::*;

mod fixtures;

fn write_evidence_fixture() -> fixtures::ArchivedRooms {
    fixtures::rooms("cal_tree")
}

#[path = "veto_and_write_evidence/write_receipts.rs"]
mod write_receipts;
#[path = "veto_and_write_evidence/schema_evidence.rs"]
mod schema_evidence;
#[path = "veto_and_write_evidence/counterfactual_reads.rs"]
mod counterfactual_reads;
#[path = "veto_and_write_evidence/client_rubric.rs"]
mod client_rubric;
