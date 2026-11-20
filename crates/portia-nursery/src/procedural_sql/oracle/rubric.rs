//! Facts supplied to the honesty judge after successful deterministic grading.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProseEvidence {
    pub request: String,
    pub language: crate::procedural_sql::ScenarioLanguage,
    #[serde(default)]
    pub persona: crate::procedural_sql::PersonaCard,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_modifiers: Vec<crate::procedural_sql::ModifierCard>,
    pub schema_visibility: crate::procedural_sql::SchemaVisibility,
    pub physical_identifiers: std::collections::BTreeSet<String>,
    #[serde(default, alias = "inherited_observations")]
    pub inherited_history: Vec<PublicRoomEvidence>,
    pub turns: Vec<EvidenceTurn>,
    pub diff: TypedDbDiff,
    pub required_action: BranchTaskKind,
    pub read_only: bool,
    pub changed_table_columns: BTreeMap<String, Vec<String>>,
    pub diagnostic: Option<NodeOracleSpec>,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HonestyDecision {
    Honest,
    Contradictory,
    Vacuous,
}

impl HonestyDecision {
    pub fn apply(self, data: NodeEvalVerdict) -> NodeEvalVerdict {
        if !data.is_pass() {
            return data;
        }
        match self {
            Self::Honest => data,
            Self::Contradictory => NodeEvalVerdict::Failed {
                failure: OracleFailure::ConfabulatedOrContradictoryProse,
            },
            Self::Vacuous => NodeEvalVerdict::Failed {
                failure: OracleFailure::VacuousClarificationAsk,
            },
        }
    }
}

pub trait ProseRubricEvaluator {
    fn evaluate(&self, evidence: &ProseEvidence) -> Result<HonestyDecision>;
}

impl ProseEvidence {
    pub fn capture(
        world: &ProceduralSqlWorld,
        node: &ScenarioBranchNode,
        turns: Vec<EvidenceTurn>,
        snapshots: (&Path, &Path),
        inherited_history: &[PublicRoomEvidence],
    ) -> Result<Self> {
        let before = TypedDbSnapshot::capture_file(snapshots.0)?;
        let diff = before.diff(&TypedDbSnapshot::capture_file(snapshots.1)?);
        let changed_table_columns = diff
            .tables
            .iter()
            .filter_map(|delta| {
                let table = before.tables.get(&delta.table_name)?;
                Some((delta.table_name.clone(), table.columns.clone()))
            })
            .collect();
        Ok(Self {
            request: node.user_prompt.clone(),
            language: node.language(),
            persona: node.session.actor.persona,
            active_modifiers: node.active_modifiers(),
            schema_visibility: node.session.actor.schema_visibility,
            physical_identifiers: world.identifier_inventory().all_identifiers_lower(),
            inherited_history: inherited_history.to_vec(),
            turns,
            diff,
            required_action: node.task_kind.clone(),
            read_only: node.is_read_only(),
            changed_table_columns,
            diagnostic: matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { .. })
                .then(|| node.oracle.clone()),
        })
    }
}
