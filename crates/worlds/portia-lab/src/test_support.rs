//! Internal seams used by out-of-crate lab integration tests.
//! The lab's supported operator API lives in its command and report modules.

pub use crate::nursery_cmd::worker_slots::prewarm_qwen_slots;
pub use crate::nursery_cmd::oracle_capture::{
    bind_capture_protocols, prepare_harvest_geometry, run_oracle_capture_harvest_with_units,
};
pub use crate::nursery_cmd::oracle_capture::checkpoint::{
    checkpoint_files, synthetic_router_tokenizer,
};
pub use crate::nursery_cmd::oracle_capture::harvester::{
    reference_decode_policy, OnPolicyOracleHarvester,
    evidence::{verify_pairs, CaptureEntry, CaptureTrajectory, ObservationArm, OracleDecision},
    tape::OperationalTape,
};
pub use crate::nursery_cmd::oracle_capture::isobar_bridge::check_session_access as verify_session_access;
pub use crate::nursery_cmd::oracle_capture::obligations::assemble_oracle_obligations;
pub use crate::nursery_cmd::oracle_capture::procedural::{
    build_procedural_work_units, fit_evidence, harvest_single_procedural_node,
    ProceduralHarvestWorkUnit,
    rollout::{process_room, RegisteredReports, Rows},
};
pub use crate::nursery_cmd::scenario_tree::{
    bank_io::{schema_request::BankSchemaRequest, grammar::ReferenceSqlGrammar, test_support::prepare_bank_tree},
    bank_io::surfaces::{author_personas, check_public_prefixes},
    node_runner::{
        execute_single_scenario_node,
        interrupts::{confirm_write_with_savepoint_guard, localized_premature_ask_nudge},
        lineage::{changes_session_access, node_write_policy, observed_action, NodeParentFrontier, ResidentSnapshot},
        phase_observer::with_phase_observer,
        rollout::test_support::{
            acquire_rollout_source, rollout_source_identity, legacy_rollout_room, verify_rollout_source,
            replay_spans, post_think_rollout_source, thinking_budget_counts,
        },
    },
    regrade::apply_commits,
    twinned_bank::save_twinned_eval_banks,
};
pub use crate::worker_pool::{run_on_lab_runtime, worker_slot_trace_jsonl};
