//! Facts supplied to the honesty judge after successful deterministic grading.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProseEvidence {
    pub request: String,
    pub language: crate::procedural_sql::ScenarioLanguage,
    pub schema_visibility: crate::procedural_sql::SchemaVisibility,
    pub physical_identifiers: std::collections::BTreeSet<String>,
    pub inherited_observations: Vec<String>,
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
    pub observation: String,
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
        inherited_observations: &[String],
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
            schema_visibility: node.session.actor.schema_visibility,
            physical_identifiers: world.identifier_inventory().all_identifiers_lower(),
            inherited_observations: inherited_observations.to_vec(),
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
