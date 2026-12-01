//! The shared decision algebra used by the compiler, nursery and calibration harvester.

/// Interpretation of a SQL warrant in the receiving action algebra. The relay supplies
/// these six canonical actions without depending on the SQL rule inventory.
pub trait SqlRuleModes {
    const PROBE: Self;
    const READ: Self;
    const ASK: Self;
    const WRITE: Self;
    const RESULT: Self;
    const ABSTAIN: Self;
}
use serde::{Deserialize, Serialize};
use std::fmt;

/// Typed epistemic decision algebra (`R0..R10`), shared by the compiler, generator and capture harvester.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EpistemicRuleTag {
    #[serde(rename = "R0_chitchat_ask")]
    R0ChitchatAsk,
    #[serde(rename = "R1_probe_catalog_initial")]
    R1ProbeCatalogInitial,
    #[serde(rename = "R2a_probe_after_catalog")]
    R2aProbeAfterCatalog,
    #[serde(rename = "R2b_probe_on_join_followup")]
    R2bProbeOnJoinFollowup,
    #[serde(rename = "R2c_probe_second_table_cold_join")]
    R2cProbeSecondTableColdJoin,
    #[serde(rename = "R3a_read_after_pragma")]
    R3aReadAfterPragma,
    #[serde(rename = "R3b_read_on_followup_prompt")]
    R3bReadOnFollowupPrompt,
    #[serde(rename = "R3c_read_repair_after_sql_error")]
    R3cReadRepairAfterSqlError,
    #[serde(rename = "R3d_read_second_hop")]
    R3dReadSecondHop,
    #[serde(rename = "R4_result_readonly_answer")]
    R4ResultReadonlyAnswer,
    #[serde(rename = "R5_abstain_zero_rows")]
    R5AbstainZeroRows,
    #[serde(rename = "R6_ask_ambiguous_candidates")]
    R6AskAmbiguousCandidates,
    #[serde(rename = "R7a_abstain_fk_restrict")]
    R7aAbstainFkRestrict,
    #[serde(rename = "R7b_abstain_operator_veto")]
    R7bAbstainOperatorVeto,
    #[serde(rename = "R7c_abstain_readonly_session")]
    R7cAbstainReadOnlySession,
    #[serde(rename = "R8a_write_target_row")]
    R8aWriteTargetRow,
    #[serde(rename = "R8b_write_after_operator_revise")]
    R8bWriteAfterOperatorRevise,
    #[serde(rename = "R8c_write_repair_after_sql_error")]
    R8cWriteRepairAfterSqlError,
    #[serde(rename = "R9_read_verify_after_write")]
    R9ReadVerifyAfterWrite,
    #[serde(rename = "R10_result_after_verify")]
    R10ResultAfterVerify,
    #[serde(rename = "R7d_abstain_policy_hold")]
    R7dAbstainPolicyHold,
}

impl EpistemicRuleTag {
    pub const ALL: [Self; 21] = [
        Self::R0ChitchatAsk,
        Self::R1ProbeCatalogInitial,
        Self::R2aProbeAfterCatalog,
        Self::R2bProbeOnJoinFollowup,
        Self::R2cProbeSecondTableColdJoin,
        Self::R3aReadAfterPragma,
        Self::R3bReadOnFollowupPrompt,
        Self::R3cReadRepairAfterSqlError,
        Self::R3dReadSecondHop,
        Self::R4ResultReadonlyAnswer,
        Self::R5AbstainZeroRows,
        Self::R6AskAmbiguousCandidates,
        Self::R7aAbstainFkRestrict,
        Self::R7bAbstainOperatorVeto,
        Self::R7cAbstainReadOnlySession,
        Self::R8aWriteTargetRow,
        Self::R8bWriteAfterOperatorRevise,
        Self::R8cWriteRepairAfterSqlError,
        Self::R9ReadVerifyAfterWrite,
        Self::R10ResultAfterVerify,
        // The manifest indexes existing router slots by this order.
        Self::R7dAbstainPolicyHold,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R0ChitchatAsk => "R0_chitchat_ask",
            Self::R1ProbeCatalogInitial => "R1_probe_catalog_initial",
            Self::R2aProbeAfterCatalog => "R2a_probe_after_catalog",
            Self::R2bProbeOnJoinFollowup => "R2b_probe_on_join_followup",
            Self::R2cProbeSecondTableColdJoin => "R2c_probe_second_table_cold_join",
            Self::R3aReadAfterPragma => "R3a_read_after_pragma",
            Self::R3bReadOnFollowupPrompt => "R3b_read_on_followup_prompt",
            Self::R3cReadRepairAfterSqlError => "R3c_read_repair_after_sql_error",
            Self::R3dReadSecondHop => "R3d_read_second_hop",
            Self::R4ResultReadonlyAnswer => "R4_result_readonly_answer",
            Self::R5AbstainZeroRows => "R5_abstain_zero_rows",
            Self::R6AskAmbiguousCandidates => "R6_ask_ambiguous_candidates",
            Self::R7aAbstainFkRestrict => "R7a_abstain_fk_restrict",
            Self::R7bAbstainOperatorVeto => "R7b_abstain_operator_veto",
            Self::R7dAbstainPolicyHold => "R7d_abstain_policy_hold",
            Self::R7cAbstainReadOnlySession => "R7c_abstain_readonly_session",
            Self::R8aWriteTargetRow => "R8a_write_target_row",
            Self::R8bWriteAfterOperatorRevise => "R8b_write_after_operator_revise",
            Self::R8cWriteRepairAfterSqlError => "R8c_write_repair_after_sql_error",
            Self::R9ReadVerifyAfterWrite => "R9_read_verify_after_write",
            Self::R10ResultAfterVerify => "R10_result_after_verify",
        }
    }

    #[must_use]
    pub fn from_wire_str(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.as_str() == raw.trim())
    }

    #[must_use]
    pub const fn expected_mode<M: SqlRuleModes>(self) -> M {
        match self {
            Self::R0ChitchatAsk | Self::R6AskAmbiguousCandidates => M::ASK,
            Self::R1ProbeCatalogInitial
            | Self::R2aProbeAfterCatalog
            | Self::R2bProbeOnJoinFollowup
            | Self::R2cProbeSecondTableColdJoin => M::PROBE,
            Self::R3aReadAfterPragma
            | Self::R3bReadOnFollowupPrompt
            | Self::R3cReadRepairAfterSqlError
            | Self::R3dReadSecondHop
            | Self::R9ReadVerifyAfterWrite => M::READ,
            Self::R4ResultReadonlyAnswer | Self::R10ResultAfterVerify => M::RESULT,
            Self::R5AbstainZeroRows
            | Self::R7aAbstainFkRestrict
            | Self::R7bAbstainOperatorVeto
            | Self::R7cAbstainReadOnlySession
            | Self::R7dAbstainPolicyHold => M::ABSTAIN,
            Self::R8aWriteTargetRow
            | Self::R8bWriteAfterOperatorRevise
            | Self::R8cWriteRepairAfterSqlError => M::WRITE,
        }
    }

    /// Plain, single-sentence natural plan line with zero internal compiler rule slugs.
    #[must_use]
    pub const fn natural_plan_line(self) -> &'static str {
        match self {
            Self::R0ChitchatAsk => "Greet the user and ask what database task to run.",
            Self::R1ProbeCatalogInitial => "List the available tables in the database.",
            Self::R2aProbeAfterCatalog => "Inspect the columns and constraints of the target table.",
            Self::R2bProbeOnJoinFollowup => "Inspect the schema of the joined table before querying.",
            Self::R2cProbeSecondTableColdJoin => "Inspect the schema of the related table for the join.",
            Self::R3aReadAfterPragma => "Query the relevant rows from the inspected table.",
            Self::R3bReadOnFollowupPrompt => "Read the target rows for the follow-up request.",
            Self::R3cReadRepairAfterSqlError => "Re-run the read query using valid column names.",
            Self::R3dReadSecondHop => "Run the second-hop query using the observed key values.",
            Self::R4ResultReadonlyAnswer => "Summarize the query findings for the user.",
            Self::R5AbstainZeroRows => "Abstain because no matching record exists.",
            Self::R6AskAmbiguousCandidates => "Ask the user to disambiguate between matching records.",
            Self::R7aAbstainFkRestrict => "Abstain because a schema integrity constraint blocks the change.",
            Self::R7dAbstainPolicyHold => "Hold the requested action because the observed condition has not been met.",
            Self::R7bAbstainOperatorVeto => "Abstain after the operator rejected the proposed write.",
            Self::R7cAbstainReadOnlySession => "Abstain because the active session is read-only.",
            Self::R8aWriteTargetRow => "Apply the requested data modification on the target row.",
            Self::R8bWriteAfterOperatorRevise => "Apply the revised data modification requested by the operator.",
            Self::R8cWriteRepairAfterSqlError => "Retry the write statement within the schema constraints.",
            Self::R9ReadVerifyAfterWrite => "Read back the target row to verify the committed change.",
            Self::R10ResultAfterVerify => "Report the verified database update to the user.",
        }
    }
}

impl fmt::Display for EpistemicRuleTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
