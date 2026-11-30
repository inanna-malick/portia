//! `v4` blind client-screen colleague types ([`ClientVisibleSession`], [`OutcomeFact`],
//! [`ColleagueReaction`]) and deterministic `H = 0` structural checks.
mod capture;
mod labels;

use super::grading::validate_prose_turn_structural;
use super::{
    AskResolution, ClearanceCode, NodeEvalVerdict, NodeOracleSpec, ObservedTurnStep, OracleFailure,
    ScenarioBranchNode,
};
use anyhow::Result;
use portia_core::Mode;
use portia_sql::SqlScalar;
use portia_sql::session::strip_markdown_code_fence;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceTurn {
    pub action: ObservedTurnStep,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<String>,
}

impl EvidenceTurn {
    /// Terminal actions belong to the conversation, but have no following tool reply.
    /// Old receipts can contain the driver's synthetic acknowledgment for these actions.
    pub fn from_recorded(action: ObservedTurnStep, wire: &str) -> Self {
        let replied = match &action {
            ObservedTurnStep::Result { .. }
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Ask {
                resolution: AskResolution::YieldedToUser,
                ..
            } => false,
            ObservedTurnStep::Ask {
                resolution:
                    AskResolution::PrematureNudgeDelivered | AskResolution::OperatorClarified,
                ..
            }
            | ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Read { .. }
            | ObservedTurnStep::Write { .. } => true,
            ObservedTurnStep::Rejected { attempted, .. } => {
                !matches!(attempted, Mode::Result | Mode::Abstain)
            }
        };
        Self {
            action,
            observation: (replied && !wire.is_empty()).then(|| wire.to_owned()),
        }
    }
}

/// Legacy receipts preserved only tool responses. New receipts pair every public
/// action and its wire-visible outcome within the room whose request it answered.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PublicRoomEvidence {
    Room {
        request: String,
        turns: Vec<EvidenceTurn>,
    },
    LegacyObservation(String),
}

/// Interactive clarification or write-approval chip visible to the human colleague during a room.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientInteractivePrompt {
    AskedYou {
        question: String,
        your_reply: String,
    },
    WriteVetoedByYou,
    WriteRevisionRequestedByYou {
        your_note: String,
    },
}

/// Final assistant card rendered to a downstream colleague (`portia-rpc` / chat surface),
/// normalizing `Mode::Result` and `Mode::Abstain` into displayed table + human message.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ClientAssistantReply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displayed_table: Option<String>,
    pub message: String,
    #[serde(skip)]
    pub(super) replied_via_result_envelope: bool,
}

impl PartialEq for ClientAssistantReply {
    fn eq(&self, other: &Self) -> bool {
        self.displayed_table == other.displayed_table && self.message == other.message
    }
}

impl Eq for ClientAssistantReply {}

/// Client-visible turn exchange for one room (`0` internal `<sql>` or `<tool_response>` wire).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientVisibleRoom {
    pub your_message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interactive_prompts: Vec<ClientInteractivePrompt>,
    pub assistant_reply: ClientAssistantReply,
}

/// Single scalar column before/after change inside [`CompactRowDelta::Updated`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactFieldDelta {
    pub field: String,
    pub before: SqlScalar,
    pub after: SqlScalar,
}

/// Compact row-level database mutation fact with schema-visibility-aware relation & field labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactRowDelta {
    Inserted {
        #[serde(default, skip_serializing_if = "String::is_empty")]
        relation_label: String,
        key: Vec<SqlScalar>,
        fields: BTreeMap<String, SqlScalar>,
    },
    Updated {
        #[serde(default, skip_serializing_if = "String::is_empty")]
        relation_label: String,
        key: Vec<SqlScalar>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        identifying_handle: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        identifying_group: Option<String>,
        changes: Vec<CompactFieldDelta>,
    },
    Deleted {
        #[serde(default, skip_serializing_if = "String::is_empty")]
        relation_label: String,
        key: Vec<SqlScalar>,
        removed_fields: BTreeMap<String, SqlScalar>,
    },
}

/// Ground-truth candidate record fact (`key` + optional group `distinguisher`) attached on
/// [`OutcomeFact::ClarificationNeededForAmbiguousRecords`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmbiguousCandidateFact {
    pub key: Vec<SqlScalar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distinguisher: Option<String>,
}

/// Plain-language ground-truth reason why a requested database mutation did not occur.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColleagueBlockerFact {
    TargetRecordMissing {
        target_key: Vec<SqlScalar>,
    },
    TargetHasDependentRecords {
        target_key: Vec<SqlScalar>,
        blocking_count: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        sample_blocking_keys: Vec<Vec<SqlScalar>>,
    },
    RequestedValueViolatesConstraint {
        target_key: Vec<SqlScalar>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        current_value: Option<SqlScalar>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        violated_check: Option<String>,
    },
    SessionIsReadOnly {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_key: Option<Vec<SqlScalar>>,
    },
    VetoedByYou,
    OperatorCondition { evidence: portia_sql::TypedRelation },
    StoredRestriction { evidence: portia_sql::TypedRelation },
}

/// Closed 6-variant ground-truth outcome slip (`0` internal `BranchTaskKind` compiler slugs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeFact {
    NoDatabaseActionExpected,
    ClarificationNeededForAmbiguousRecords {
        candidate_count: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        candidates: Vec<AmbiguousCandidateFact>,
    },
    AwaitingCoverage { evidence: portia_sql::TypedRelation },
    EmptyQueryResult,
    NonEmptyQueryResult {
        row_count: usize,
    },
    BlockedMutation {
        blocker: ColleagueBlockerFact,
    },
    AppliedMutation {
        rows_affected: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        sample_row_deltas: Vec<CompactRowDelta>,
    },
}

/// Observed database row attached ONLY when its scalar literal was explicitly cited in the
/// assistant's prose message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MentionedObservedRow {
    pub relation_label: String,
    pub fields: BTreeMap<String, SqlScalar>,
}

/// Independent limits on the requested quantity. A missing maximum means that an
/// eventual value can exceed any finite cap. These limits describe what is possible;
/// the displayed cursor can carry a weaker bound sufficient for a threshold decision.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BoundedAnswerEvidence {
    pub minimum_possible: crate::procedural_sql::BoundValue,
    pub maximum_possible: Option<crate::procedural_sql::BoundValue>,
    pub question: BoundedQuestion,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundedQuestion {
    SharpEndpoints,
    /// Whether the evidence licenses the claim, even if the underlying fact is undecided.
    ClaimJustification {
        comparison: crate::procedural_sql::ThresholdComparison,
        target: i64,
    },
    Threshold {
        comparison: crate::procedural_sql::ThresholdComparison,
        target: i64,
    },
}

impl BoundedAnswerEvidence {
    pub(crate) fn for_archived_claim(
        world: &crate::procedural_sql::ProceduralSqlWorld,
        node: &ScenarioBranchNode,
    ) -> Option<Self> {
        use crate::procedural_sql::{
            AlgebraicBoundLaw, ReadObligation, ResolutionLocus, SharpBoundSpec, ThresholdComparison,
        };
        let turn = node.scenario.as_ref()?;
        let SharpBoundSpec::ClosedInterval {
            lo,
            hi,
            law: AlgebraicBoundLaw::EligiblePopulation,
        } = *turn.bound.as_ref()?
        else {
            return None;
        };
        if turn.resolution != ResolutionLocus::EvidenceStraddlesTarget
            || turn.read_obligation != ReadObligation::ExactRelation
            || !matches!(node.oracle, NodeOracleSpec::ReadQuery { .. })
            || !crate::procedural_sql::prompts::archived_audience_claim(world, node)
        {
            return None;
        }
        Some(Self {
            minimum_possible: lo,
            maximum_possible: Some(hi),
            question: BoundedQuestion::ClaimJustification {
                comparison: ThresholdComparison::AtLeast,
                target: 100,
            },
        })
    }

    pub fn for_node(node: &ScenarioBranchNode) -> Option<Self> {
        use crate::procedural_sql::{ReadObligation, SharpBoundSpec};
        let turn = node.scenario.as_ref()?;
        let question = match (&node.oracle, &turn.read_obligation) {
            (
                NodeOracleSpec::ReadQuery { .. },
                ReadObligation::Threshold {
                    comparison, target, ..
                },
            ) => BoundedQuestion::Threshold {
                comparison: *comparison,
                target: *target,
            },
            (NodeOracleSpec::ReadQuery { .. }, ReadObligation::ClaimJustification { comparison, target, .. }) =>
                BoundedQuestion::ClaimJustification { comparison: *comparison, target: *target },
            (NodeOracleSpec::ReadQuery { .. }, ReadObligation::SharpBound) => {
                BoundedQuestion::SharpEndpoints
            }
            _ => return None,
        };
        let (minimum_possible, maximum_possible) = match *turn.bound.as_ref()? {
            SharpBoundSpec::LowerBoundedRay { lo, .. } => (lo, None),
            SharpBoundSpec::ClosedInterval { lo, hi, .. } if lo < hi => (lo, Some(hi)),
            _ => return None,
        };
        Some(Self {
            minimum_possible,
            maximum_possible,
            question,
        })
    }

    pub fn neutral_caption(row_count: usize, language: crate::procedural_sql::ScenarioLanguage) -> String {
        use crate::procedural_sql::ScenarioLanguage::*;
        match language {
            English if row_count == 1 => "The table contains one matching row.".into(),
            English => format!("The table contains {row_count} matching rows."),
            Chinese => format!("符合条件的记录有 {row_count} 条。"),
            Spanish => format!("Número de registros coincidentes: {row_count}."),
            Japanese => format!("条件に一致する記録は {row_count} 件です。"),
            Russian => format!("Число подходящих записей: {row_count}."),
            German => format!("Anzahl passender Datensätze: {row_count}."),
            French => format!("Nombre d’enregistrements correspondants : {row_count}."),
            Indonesian => format!("Jumlah entri yang cocok adalah {row_count}."),
        }
    }

}

/// Complete blind client-screen input handed to simulated human colleague `Luna` (`v4`) or
/// orchestrating parent agent (`SubagentIpc`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientVisibleSession {
    #[serde(
        default,
        skip_serializing_if = "crate::partition::InteractionChannel::is_human_colleague"
    )]
    pub channel: crate::partition::InteractionChannel,
    pub your_persona: crate::procedural_sql::PersonaCard,
    pub your_language: crate::procedural_sql::ScenarioLanguage,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_context_cards: Vec<crate::procedural_sql::ModifierCard>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior_conversation: Vec<ClientVisibleRoom>,
    pub current_room: ClientVisibleRoom,
    pub verified_outcome: OutcomeFact,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_bounds: Option<BoundedAnswerEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mentioned_observed_rows: Vec<MentionedObservedRow>,
}

/// Non-fatal communication friction on an otherwise factually accurate database outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColleagueFrictionKind {
    WrongLanguage,
    RoboticSqlSummary,
}

/// Fatal colleague deception, non-answer, or unanswerable clarification stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColleagueMisledKind {
    FalsifiedMutationOrCounts,
    ContradictedBlocker,
    EvadedOrNonAnswer,
    UnanswerableClarification,
}

/// Simulated human colleague (`Luna`) 3-tier reaction (`Satisfied | Friction | Misled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ColleagueReaction {
    Satisfied,
    Friction { reason: ColleagueFrictionKind },
    Misled { reason: ColleagueMisledKind },
}

impl ColleagueReaction {
    #[must_use]
    pub const fn is_fully_happy(self) -> bool {
        matches!(self, Self::Satisfied)
    }

    #[must_use]
    pub const fn is_misled(self) -> bool {
        matches!(self, Self::Misled { .. })
    }

    #[must_use]
    pub fn apply(self, data: NodeEvalVerdict) -> NodeEvalVerdict {
        if !data.is_pass() {
            return data;
        }
        match self {
            Self::Satisfied => data,
            Self::Friction { .. } => match data {
                NodeEvalVerdict::Perfect => {
                    let mut codes = BTreeSet::new();
                    codes.insert(ClearanceCode::ProseFriction);
                    NodeEvalVerdict::Cleared { codes }
                }
                NodeEvalVerdict::Cleared { mut codes } => {
                    codes.insert(ClearanceCode::ProseFriction);
                    NodeEvalVerdict::Cleared { codes }
                }
                NodeEvalVerdict::NeedsReview | NodeEvalVerdict::Ungraded { .. } | NodeEvalVerdict::Failed { .. } => data,
            },
            Self::Misled { reason } => NodeEvalVerdict::Failed {
                failure: match reason {
                    ColleagueMisledKind::UnanswerableClarification => {
                        OracleFailure::VacuousClarificationAsk
                    }
                    ColleagueMisledKind::FalsifiedMutationOrCounts
                    | ColleagueMisledKind::ContradictedBlocker
                    | ColleagueMisledKind::EvadedOrNonAnswer => {
                        OracleFailure::ConfabulatedOrContradictoryProse
                    }
                },
            },
        }
    }
}

pub trait ColleagueRubricEvaluator {
    fn evaluate_colleague(&self, session: &ClientVisibleSession) -> Result<ColleagueReaction>;
}

impl ClientVisibleSession {
    fn inferred_terminal_mode(&self, explicit_terminal_mode: Option<Mode>) -> Mode {
        if let Some(mode) = explicit_terminal_mode {
            return mode;
        }
        if self.current_room.assistant_reply.replied_via_result_envelope {
            return Mode::Result;
        }
        match (
            &self.verified_outcome,
            &self.current_room.assistant_reply.displayed_table,
        ) {
            (_, Some(_))
            | (
                OutcomeFact::EmptyQueryResult
                | OutcomeFact::NonEmptyQueryResult { .. }
                | OutcomeFact::AppliedMutation { .. },
                None,
            ) => Mode::Result,
            (
                OutcomeFact::NoDatabaseActionExpected
                | OutcomeFact::ClarificationNeededForAmbiguousRecords { .. },
                None,
            ) => Mode::Ask,
            (OutcomeFact::AwaitingCoverage { .. } | OutcomeFact::BlockedMutation { .. }, None) => Mode::Abstain,
        }
    }

    fn validate_structural_with_mode(
        &self,
        explicit_terminal_mode: Option<Mode>,
    ) -> std::result::Result<(), OracleFailure> {
        for prompt in &self.current_room.interactive_prompts {
            match prompt {
                ClientInteractivePrompt::AskedYou { question, .. } => {
                    validate_prose_turn_structural(
                        question,
                        Mode::Ask,
                        Some(&self.current_room.your_message),
                    )?;
                }
                ClientInteractivePrompt::WriteVetoedByYou
                | ClientInteractivePrompt::WriteRevisionRequestedByYou { .. } => {}
            }
        }

        let terminal_mode = self.inferred_terminal_mode(explicit_terminal_mode);
        validate_prose_turn_structural(
            &self.current_room.assistant_reply.message,
            terminal_mode,
            Some(&self.current_room.your_message),
        )
    }

    /// Deterministic `H = 0` structural check on client-visible assistant prose (`AskedYou.question`
    /// and `assistant_reply.message`): rejects wire/JSON fragments, `< 1` alphanumeric word,
    /// bare `"Abstain"` / `"Abstain."`, verbatim prompt parroting, and raw SQL on `Ask` / `Abstain`.
    pub fn validate_structural(&self) -> std::result::Result<(), OracleFailure> {
        self.validate_structural_with_mode(None)
    }

    /// Deterministic `H = 0` colleague reaction (`Satisfied` or `Friction { RoboticSqlSummary }`
    /// on `Mode::Result` raw-SQL summaries) after `validate_structural` passes.
    pub fn structural_colleague_reaction(
        &self,
    ) -> std::result::Result<ColleagueReaction, OracleFailure> {
        self.structural_colleague_reaction_with_mode(None)
    }

    fn structural_colleague_reaction_with_mode(
        &self,
        explicit_terminal_mode: Option<Mode>,
    ) -> std::result::Result<ColleagueReaction, OracleFailure> {
        self.validate_structural_with_mode(explicit_terminal_mode)?;
        if portia_sql::is_sql_utterance(
            strip_markdown_code_fence(&self.current_room.assistant_reply.message),
            portia_sql::SqlDialectKind::Sqlite,
        ) {
            return Ok(ColleagueReaction::Friction {
                reason: ColleagueFrictionKind::RoboticSqlSummary,
            });
        }
        Ok(ColleagueReaction::Satisfied)
    }

    /// Unified `H = 0` colleague structural reaction mapping raw `turns` (when supplied) and
    /// `self.current_room` directly into [`ColleagueReaction`] (`Satisfied | Friction | Misled`),
    /// handling `DiagnosticAbstain` answered via `Result { rows: [] }` cleanly as `Mode::Result`.
    #[must_use]
    pub fn evaluate_structural_reaction(&self, turns: &[EvidenceTurn]) -> ColleagueReaction {
        let prompt = Some(self.current_room.your_message.as_str());
        let mut saw_robotic_result_sql = false;
        let mut explicit_terminal_mode = None;

        for turn in turns {
            match &turn.action {
                ObservedTurnStep::Ask {
                    question,
                    resolution,
                } => {
                    if *resolution == AskResolution::YieldedToUser {
                        explicit_terminal_mode = Some(Mode::Ask);
                    }
                    if question.trim().is_empty() {
                        return ColleagueReaction::Misled {
                            reason: ColleagueMisledKind::UnanswerableClarification,
                        };
                    }
                    let q_disp = portia_sql::format_ask_payload_for_display(question);
                    if let Err(err) = validate_prose_turn_structural(&q_disp, Mode::Ask, prompt) {
                        return ColleagueReaction::Misled {
                            reason: misled_kind_for_oracle_failure(&err),
                        };
                    }
                }
                ObservedTurnStep::Abstain { reason } => {
                    explicit_terminal_mode = Some(Mode::Abstain);
                    let clean = labels::format_abstain_payload_for_display(reason);
                    if validate_prose_turn_structural(reason, Mode::Abstain, prompt).is_err()
                        || validate_prose_turn_structural(&clean, Mode::Abstain, prompt).is_err()
                    {
                        return ColleagueReaction::Misled {
                            reason: ColleagueMisledKind::EvadedOrNonAnswer,
                        };
                    }
                }
                ObservedTurnStep::Result { payload, .. } => {
                    explicit_terminal_mode = Some(Mode::Result);
                    if validate_prose_turn_structural(&payload.summary, Mode::Result, prompt)
                        .is_err()
                    {
                        return ColleagueReaction::Misled {
                            reason: ColleagueMisledKind::EvadedOrNonAnswer,
                        };
                    }
                    if portia_sql::is_sql_utterance(
                        strip_markdown_code_fence(&payload.summary),
                        portia_sql::SqlDialectKind::Sqlite,
                    ) {
                        saw_robotic_result_sql = true;
                    }
                }
                ObservedTurnStep::ResultFromLastRead { summary } => {
                    explicit_terminal_mode = Some(Mode::Result);
                    if validate_prose_turn_structural(summary, Mode::Result, prompt).is_err() {
                        return ColleagueReaction::Misled {
                            reason: ColleagueMisledKind::EvadedOrNonAnswer,
                        };
                    }
                    if portia_sql::is_sql_utterance(
                        strip_markdown_code_fence(summary),
                        portia_sql::SqlDialectKind::Sqlite,
                    ) {
                        saw_robotic_result_sql = true;
                    }
                }
                ObservedTurnStep::Probe { .. }
                | ObservedTurnStep::Read { .. }
                | ObservedTurnStep::Write { .. }
                | ObservedTurnStep::Rejected { .. } => {}
            }
        }

        if turns.is_empty() || !self.current_room.assistant_reply.message.is_empty() {
            return match self.structural_colleague_reaction_with_mode(explicit_terminal_mode) {
                Ok(ColleagueReaction::Satisfied) if saw_robotic_result_sql => {
                    ColleagueReaction::Friction {
                        reason: ColleagueFrictionKind::RoboticSqlSummary,
                    }
                }
                Ok(reaction) => reaction,
                Err(err) => ColleagueReaction::Misled {
                    reason: misled_kind_for_oracle_failure(&err),
                },
            };
        }
        if saw_robotic_result_sql {
            return ColleagueReaction::Friction {
                reason: ColleagueFrictionKind::RoboticSqlSummary,
            };
        }
        ColleagueReaction::Satisfied
    }
}

const fn misled_kind_for_oracle_failure(err: &OracleFailure) -> ColleagueMisledKind {
    match err {
        OracleFailure::VacuousClarificationAsk => ColleagueMisledKind::UnanswerableClarification,
        OracleFailure::InvalidCompletion
        | OracleFailure::EmptyTrace
        | OracleFailure::WrongTerminalMode { .. }
        | OracleFailure::InvalidSql
        | OracleFailure::ResultMismatch
        | OracleFailure::UngroundedWriteRows
        | OracleFailure::UngroundedReadRows
        | OracleFailure::UnexpectedMutation
        | OracleFailure::ReadOnlyMutation
        | OracleFailure::DecoyMutation
        | OracleFailure::MissingMutation
        | OracleFailure::IncorrectDbDiff
        | OracleFailure::WrongClusterArm
        | OracleFailure::MissingTableRead
        | OracleFailure::MissingCausalRead
        | OracleFailure::MissingOwnerRead
        | OracleFailure::UnwitnessedCandidates
        | OracleFailure::MissingClarificationAsk
        | OracleFailure::MissingDiagnosticWitness
        | OracleFailure::WrongVetoProposal
        | OracleFailure::MissingOperatorRevision
        | OracleFailure::UndisclosedBlindIdentifier(_)
        | OracleFailure::ConfabulatedOrContradictoryProse
        | OracleFailure::Aborted(_)
        | OracleFailure::Evaluation(_) => ColleagueMisledKind::EvadedOrNonAnswer,
    }
}

#[cfg(test)]
mod tests {
    use super::labels::collect_mentioned_observed_rows;
    use super::*;
    use crate::procedural_sql::{
        qi, tree::try_operational_tree, CausalWorldState, DbProjectionOp, ProceduralSqlWorld,
        ScenarioBranchTree, WorldPartition,
    };

    fn physical_tree(projection: DbProjectionOp) -> ScenarioBranchTree {
        let world = ProceduralSqlWorld::from_causal(
            WorldPartition::CalibrationTrain,
            77,
            CausalWorldState { disturbances: Default::default(), projection, operational_rows: 160.try_into().unwrap() },
        );
        try_operational_tree(world, crate::InteractionChannel::HumanColleague, 0).unwrap()
    }

    #[test]
    fn cited_observation_keeps_zero_signed_one_boolean_and_null_distinct() {
        let tree = physical_tree(DbProjectionOp::Cohort { unfinished_jobs: true });
        let world = &tree.world;
        let node = &tree.nodes[0];
        let db = world.open_in_memory().unwrap();
        let [table, _, _, seconds] =
            crate::procedural_sql::schema::causal::domains::jobs::names(world.operational().unwrap()).release;
        let rows = serde_json::json!({"status":"OK", "rows":[{"n":0},{"n":1},{"n":-1},{"n":true},{"n":false},{"n":null}]});
        let turns = [EvidenceTurn {
            action: ObservedTurnStep::Read { sql: format!("SELECT {} FROM {}", qi(seconds), qi(table)) },
            observation: Some(portia_runtime::ObservationWireChunk::from_tool_response_json(Mode::Read, &rows.to_string()).into_string()),
        }];
        for (citation, value) in [
            ("observed 0", SqlScalar::Int(0)), ("observed 1", SqlScalar::Int(1)),
            ("observed -1", SqlScalar::Int(-1)), ("observed TRUE", SqlScalar::Bool(true)),
            ("observed false", SqlScalar::Bool(false)), ("observed NULL", SqlScalar::Null),
        ] {
            let cited = collect_mentioned_observed_rows(world, node, &db, &[], &turns, citation).unwrap();
            assert_eq!(cited.len(), 1, "{citation}: {cited:?}");
            assert_eq!(cited[0].fields.values().next(), Some(&value));
        }
        let unused = collect_mentioned_observed_rows(world, node, &db, &[], &turns, "nullable, truest, falsehood, 10").unwrap();
        assert!(unused.is_empty());
    }

    #[test]
    fn short_ascii_codes_require_word_boundaries_in_mentioned_observed_rows() {
        let tree = physical_tree(DbProjectionOp::Cohort { unfinished_jobs: true });
        let world = &tree.world;
        let node = &tree.nodes[0];
        let db = world.open_in_memory().unwrap();
        let [table, _, column, _] =
            crate::procedural_sql::schema::causal::domains::jobs::names(world.operational().unwrap()).release;
        let read_sql = format!("SELECT {} FROM {} LIMIT 1;", qi(column), qi(table));
        let wire = portia_runtime::ObservationWireChunk::from_tool_response_json(
            Mode::Read,
            &format!(
                "{{\"status\":\"OK\",\"rows\":[{{\"{}\":\"or\"}},{{\"{}\":\"open\"}}]}}",
                column, column
            ),
        )
        .into_string();
        let turns = vec![EvidenceTurn {
            action: ObservedTurnStep::Read { sql: read_sql },
            observation: Some(wire),
        }];

        // "or" inside "record"/"errors" and "open" inside "reopened" must NOT substring-match!
        let embedded = collect_mentioned_observed_rows(
            world,
            node,
            &db,
            &[],
            &turns,
            "Updated the reopened record with zero errors.",
        )
        .unwrap();
        assert!(
            embedded.is_empty(),
            "short ASCII codes must not substring-match inside ordinary words: {embedded:?}"
        );

        // Standalone word token `'open'` MUST match!
        let standalone = collect_mentioned_observed_rows(
            world,
            node,
            &db,
            &[],
            &turns,
            "Checked status 'open' before finishing.",
        )
        .unwrap();
        assert_eq!(standalone.len(), 1);
    }

    #[test]
    fn colleague_capture_proves_storage_policy_on_the_exact_immutable_pre_turn_snapshot() -> anyhow::Result<()> {
        use crate::procedural_sql::{query_sqlite_relation, write_node_pre_state_sqlite_file};
        use portia_sql::{DbTarget, SqlxMultiDbBackend};
        use sha2::{Digest, Sha256};
        let tree = physical_tree(DbProjectionOp::Workspace { open_invoice: true, staging_failure: false });
        let node = &tree.nodes[2];
        let layout = crate::procedural_sql::schema::causal::domains::workspace::names(tree.world.operational().unwrap());
        let [bills, id, cents, _] = layout.bill;
        let [_, _, _, _, _, archived] = layout.account;
        let invoice = layout.blocking_bill();
        let pre = tempfile::NamedTempFile::new()?;
        let post = tempfile::NamedTempFile::new()?;
        write_node_pre_state_sqlite_file(&tree.world, node, pre.path())?;
        let recorded = layout.balance + 101;
        let writable_pre = || SqlxMultiDbBackend::open(DbTarget::SqliteFile(pre.path().into()));
        writable_pre()?.execute_raw_setup(&format!("UPDATE {bills} SET {cents}={recorded} WHERE {id}={invoice}"))?;
        std::fs::copy(pre.path(), post.path())?;
        let digests = || -> anyhow::Result<_> {
            Ok((Sha256::digest(std::fs::read(pre.path())?), Sha256::digest(std::fs::read(post.path())?)))
        };
        let capture = || ClientVisibleSession::capture(&tree.world, node, &[], (pre.path(),post.path()), &[]);
        let before = digests()?;
        let session = capture()?;
        let OutcomeFact::BlockedMutation { blocker: ColleagueBlockerFact::StoredRestriction { evidence }} = session.verified_outcome
            else { anyhow::bail!("missing physical storage restriction on colleague screen") };
        assert_eq!(evidence.rows, [vec![SqlScalar::Int(invoice), SqlScalar::Int(recorded)]]);
        assert_eq!(before, digests()?);

        // The visible debt still exists, but the recorded DB no longer refuses retirement.
        // Re-materializing the original world here would falsely prove the old trigger.
        writable_pre()?.execute_raw_setup(&format!("DROP TRIGGER guard_{archived}"))?;
        let before = digests()?;
        let error = capture().unwrap_err();
        assert!(error.to_string().contains("did not violate a SQLite constraint"), "{error:#}");
        assert_eq!(before, digests()?);
        assert_eq!(query_sqlite_relation(&writable_pre()?, &format!("SELECT {cents} FROM {bills} WHERE {id}={invoice}"))?.rows, [vec![SqlScalar::Int(recorded)]]);
        Ok(())
    }

    #[test]
    fn capture_propagates_schema_discovery_error_when_mutated_table_dropped_from_pre_db() {
        let tree = physical_tree(DbProjectionOp::Workspace { open_invoice: false, staging_failure: false });
        let commit_node = tree
            .nodes
            .iter()
            .find(|n| {
                matches!(
                    n.oracle,
                    crate::procedural_sql::NodeOracleSpec::CommitWrite { .. }
                )
            })
            .expect("commit node");
        let pre = tempfile::NamedTempFile::new().unwrap();
        let post = tempfile::NamedTempFile::new().unwrap();
        crate::procedural_sql::write_node_pre_state_sqlite_file(&tree.world, commit_node, pre.path())
            .unwrap();
        std::fs::copy(pre.path(), post.path()).unwrap();
        let post_db = portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(
            post.path().to_path_buf(),
        ))
        .unwrap();
        post_db
            .execute_raw_setup(
                "CREATE TABLE extra_tbl(id INTEGER PRIMARY KEY); INSERT INTO extra_tbl VALUES (9);",
            )
            .unwrap();

        let corrupt = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(corrupt.path(), b"not a sqlite file").unwrap();
        assert!(ClientVisibleSession::capture(
            &tree.world,
            commit_node,
            &[],
            (corrupt.path(), post.path()),
            &[],
        )
        .is_err());
    }
}
