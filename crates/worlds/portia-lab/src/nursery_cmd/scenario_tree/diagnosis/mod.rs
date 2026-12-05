//! Automated Claim-C state-history differential diagnostics (`PURE_ROUTER_FAULT`,
//! `HANDOFF_STATE_INCOMPATIBILITY`, `PLAN_OR_PAYLOAD_FAULT`) via `clone_kv_slot` forced-mode
//! replay and fresh `CartridgeBank::Base` trunk control replay (`USPTO §5`).

mod continuation;
mod from_report;
mod reconstruct;
mod pin;
mod runner;
#[cfg(test)]
mod tests;

pub use self::from_report::diagnose_failures_from_report;
#[cfg(any(test, feature = "test-support"))]
pub use self::from_report::diagnose_failures_from_report_with_worker;
pub(in crate::nursery_cmd) use self::runner::diagnose_failed_room_on_worker;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

/// Exhaustive `H = 0` Claim-C differential fault taxonomy (`0` wildcard arms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ClaimCFaultClass {
    PureRouterFault,
    HandoffStateIncompatibility,
    PlanOrPayloadFault,
}

/// Outcome of Trial 1 (`InterventionTrial`: retained adapted KV + 1-token forced oracle `m_alt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterventionTrialOutcome {
    PassedH0,
    FailedH0,
    SkippedAlreadySelectedOracleMode,
}

/// Outcome of Trial 2 (`USPTO §5.1`: fresh `CartridgeBank::Base` prefill of `0..k` + active Turn-`k` banks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreshBaseControlOutcome {
    PassedH0,
    FailedH0,
    SkippedPureColdBaseHistory,
}

/// Self-contained Claim-C differential diagnosis receipt attached to a failed room.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimCDiagnosis {
    pub diverging_turn_index: usize,
    pub ui_turn_index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_mode: Option<Mode>,
    pub forced_oracle_mode: Mode,
    pub retained_forced_trial: InterventionTrialOutcome,
    pub fresh_base_control_trial: FreshBaseControlOutcome,
    pub fault_class: ClaimCFaultClass,
    pub repaired_by_forced_mode: bool,
    pub repaired_by_fresh_base_prefill: bool,
    pub had_non_base_or_warm_history: bool,
}

impl ClaimCDiagnosis {
    #[must_use]
    pub const fn classify(
        diverging_turn_index: usize,
        ui_turn_index: usize,
        observed_mode: Option<Mode>,
        forced_oracle_mode: Mode,
        retained_forced_trial: InterventionTrialOutcome,
        fresh_base_control_trial: FreshBaseControlOutcome,
        had_non_base_or_warm_history: bool,
    ) -> Self {
        let fault_class = match (retained_forced_trial, fresh_base_control_trial) {
            (InterventionTrialOutcome::PassedH0, FreshBaseControlOutcome::PassedH0) => {
                ClaimCFaultClass::HandoffStateIncompatibility
            }
            (
                InterventionTrialOutcome::PassedH0,
                FreshBaseControlOutcome::FailedH0
                | FreshBaseControlOutcome::SkippedPureColdBaseHistory,
            ) => ClaimCFaultClass::PureRouterFault,
            (
                InterventionTrialOutcome::FailedH0
                | InterventionTrialOutcome::SkippedAlreadySelectedOracleMode,
                FreshBaseControlOutcome::PassedH0,
            ) => ClaimCFaultClass::HandoffStateIncompatibility,
            (
                InterventionTrialOutcome::FailedH0
                | InterventionTrialOutcome::SkippedAlreadySelectedOracleMode,
                FreshBaseControlOutcome::FailedH0
                | FreshBaseControlOutcome::SkippedPureColdBaseHistory,
            ) => ClaimCFaultClass::PlanOrPayloadFault,
        };
        let repaired_by_forced_mode =
            matches!(retained_forced_trial, InterventionTrialOutcome::PassedH0);
        let repaired_by_fresh_base_prefill =
            matches!(fresh_base_control_trial, FreshBaseControlOutcome::PassedH0);
        Self {
            diverging_turn_index,
            ui_turn_index,
            observed_mode,
            forced_oracle_mode,
            retained_forced_trial,
            fresh_base_control_trial,
            fault_class,
            repaired_by_forced_mode,
            repaired_by_fresh_base_prefill,
            had_non_base_or_warm_history,
        }
    }
}

/// Per-room entry in a standalone [`ClaimCDiagnosisReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosedRoomEntry {
    pub episode_index: usize,
    pub tree_id: String,
    pub node_id: usize,
    pub depth: usize,
    pub diagnosis: ClaimCDiagnosis,
}

/// Aggregate counts across [`ClaimCFaultClass`] buckets.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimCDiagnosisSummary {
    pub total_failed_rooms_diagnosed: usize,
    pub pure_router_fault: usize,
    pub handoff_state_incompatibility: usize,
    pub plan_or_payload_fault: usize,
}

impl ClaimCDiagnosisSummary {
    pub fn record(&mut self, class: ClaimCFaultClass) {
        self.total_failed_rooms_diagnosed += 1;
        match class {
            ClaimCFaultClass::PureRouterFault => self.pure_router_fault += 1,
            ClaimCFaultClass::HandoffStateIncompatibility => {
                self.handoff_state_incompatibility += 1
            }
            ClaimCFaultClass::PlanOrPayloadFault => self.plan_or_payload_fault += 1,
        }
    }
}

/// Report produced by `portia-lab nursery --diagnose-failures-from <REPORT.json>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimCDiagnosisReport {
    pub source_report_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_bank_sha256: Option<String>,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    pub summary: ClaimCDiagnosisSummary,
    pub rooms: Vec<DiagnosedRoomEntry>,
}
