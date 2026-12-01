//! Recorded turn effects, SQL oracles, replay state, and reference discovery steps.

use portia_sql_types::EpistemicRuleTag;
use std::collections::{BTreeMap, BTreeSet};

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::AbstainTrapKind;
use crate::procedural_sql::schema::{qi, PrimaryKeyValue, ProceduralSqlWorld};

/// How `portia-lab`'s calibration harvester should treat one [`ReferenceTurnStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepHarvestRole {
    Harvest(EpistemicRuleTag),
    FastForward { mode: Mode, plan_line: String },
    InjectedSqlError { mode: Mode, plan_line: String },
}

/// How [`crate::procedural_sql::LiveSqlSessionDriver`] executes one [`ReferenceTurnStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepDriverEffect {
    Execute {
        ask_reply: Option<portia_core::SessionInterruptReply>,
    },
    InterceptOperatorVeto,
    InterceptOperatorRevise {
        operator_note: String,
    },
    ChitchatYield,
}

/// One verified turn step in a node's reference script.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferenceTurnStep {
    pub mode: Mode,
    pub harvest_role: StepHarvestRole,
    pub driver_effect: StepDriverEffect,
    pub payload: String,
}

impl ReferenceTurnStep {
    #[must_use]
    pub fn grounded_plan_line(&self) -> String {
        match &self.harvest_role {
            StepHarvestRole::Harvest(rule) => {
                portia_sql::synthesize_step_grounded_plan_line(self.mode, *rule, &self.payload)
            }
            StepHarvestRole::FastForward { plan_line, .. }
            | StepHarvestRole::InjectedSqlError { plan_line, .. } => plan_line.clone(),
        }
    }
}

/// Strength of a causal table-read obligation before the first committed write.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreWriteReadRank {
    Cleared,
    Perfect,
}

/// Required physical tables by minimum passing tier. A mandatory read also counts for Perfect.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PreWriteTables(BTreeMap<String, PreWriteReadRank>);

impl PreWriteTables {
    pub fn new<'a>(
        mandatory: impl IntoIterator<Item = &'a str>,
        ideal: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut tables: BTreeMap<_, _> = ideal
            .into_iter()
            .map(|table| (table.to_ascii_lowercase(), PreWriteReadRank::Perfect))
            .collect();
        tables.extend(
            mandatory
                .into_iter()
                .map(|table| (table.to_ascii_lowercase(), PreWriteReadRank::Cleared)),
        );
        Self(tables)
    }

    pub fn mandatory(&self) -> impl Iterator<Item = &String> {
        self.0
            .iter()
            .filter_map(|(table, rank)| (*rank == PreWriteReadRank::Cleared).then_some(table))
    }

    pub fn ideal(&self) -> impl Iterator<Item = &String> {
        self.0.keys()
    }
}

/// Reason a verified physical fact prevents the requested operation at this point.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldBasis {
    PendingCoverage,
    /// The operator withheld a physically executable change while the diagnostic returns a witness.
    OperatorCondition { withheld_sql: String },
    StorageConstraint { prohibited_sql: String },
}

/// The user-visible answer required after the database write and its verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteAnswerObligation {
    Acknowledgement,
    /// The complete verified relation, or one of its explicitly permitted column projections.
    /// Indices are zero-based and refer to the authored verification query.
    ReturnVerifiedRelation {
        ordered: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        alternate_projections: Vec<Vec<usize>>,
    },
}

impl WriteAnswerObligation {
    pub(crate) fn for_story(turn: &super::CausalTurn) -> Self {
        use super::{ArcTemplate, StoryBeat};
        if turn.calibration_exercise.is_some() {
            return Self::Acknowledgement;
        }
        match (turn.arc, turn.beat) {
            (ArcTemplate::RollupCleanup, StoryBeat::Resolution) => Self::ReturnVerifiedRelation {
                ordered: false,
                alternate_projections: Vec::new(),
            },
            (ArcTemplate::GovernedRemediation, StoryBeat::Complication) => {
                Self::ReturnVerifiedRelation {
                    ordered: false,
                    alternate_projections: vec![vec![0, 1, 2], vec![1, 2], vec![0, 2]],
                }
            }
            _ => Self::Acknowledgement,
        }
    }
}

/// Ground-truth SQL and postcondition specification used by [`crate::procedural_sql::oracle`] to grade candidates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeOracleSpec {
    ReadQuery {
        reference_sql: String,
        /// The request specifies a row sequence. A reference may also sort solely for reproducible display.
        ordered: bool,
        required_tables: Vec<String>,
    },
    CommitWrite {
        pre_write_tables: PreWriteTables,
        causal_probe_sql: String,
        initial_write_sql: String,
        committed_sql: String,
        verify_read_sql: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        final_answer: Option<WriteAnswerObligation>,
        #[serde(default)]
        requires_clarification_ask: bool,
    },
    OperatorVetoAbstain {
        causal_probe_sql: String,
        proposed_write_sql: String,
    },
    PolicyHold { evidence_sql: String, prohibition: HoldBasis, explanation: String },
    DiagnosticAbstain {
        trap: AbstainTrapKind,
        diagnostic_probe_sql: String,
        violating_sql: Option<String>,
    },
    AmbiguousClusterAsk {
        diagnostic_probe_sql: String,
        expected_cluster_count: usize,
    },
    ChitchatAsk,
}

/// Conversational primary-row referent (`key`, `handle`, `group_val`) carried across warm turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusedPrimaryRecord {
    pub key: PrimaryKeyValue,
    pub handle: String,
    pub group_val: String,
}

/// Typed reconsidered-delete specification replacing raw SQL string matching across warm turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VetoedDeleteSpec {
    PrimaryUnreferenced { target_key: PrimaryKeyValue },
    NullDriftBatch,
    VoidedZeroLeafLedger { mid_id: i64 },
    /// Original v5.2 veto receipt, before the proposed statement was lowered into a key.
    #[serde(untagged)]
    ArchivedProposal { operation: super::DmlOperationKind, proposed_sql: String },
}

/// Conversational referent and agent schema-discovery memory carried across warm KV turns.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AgentSessionMemory {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_vetoed_delete: Option<VetoedDeleteSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleared_ledger_owner: Option<PrimaryKeyValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_delete: Option<PrimaryKeyValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused_referent: Option<FocusedPrimaryRecord>,
    pub catalog_discovered: bool,
    pub probed_tables: BTreeSet<String>,
}

/// Tracked coalgebraic game-world state (`committed_dml_history` + `memory`) threaded down edges.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct NodeWorldState {
    #[serde(default)]
    pub committed_dml_history: Vec<String>,
    pub memory: AgentSessionMemory,
}

/// Pre-turn -> post-turn state transition recorded on a materialized [`crate::procedural_sql::tree::ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeStateTransition {
    pub entering: NodeWorldState,
    pub exiting: NodeWorldState,
}

impl NodeWorldState {
    #[must_use]
    pub fn initial(_world: &ProceduralSqlWorld) -> Self {
        Self::default()
    }

    #[must_use]
    pub fn committed_dml_history(&self) -> &[String] {
        &self.committed_dml_history
    }

    #[must_use]
    pub fn focused_primary(&self) -> Option<FocusedPrimaryRecord> {
        self.memory.focused_referent.clone()
    }

}

pub(crate) fn h_step(rule: EpistemicRuleTag, payload: String) -> ReferenceTurnStep {
    ReferenceTurnStep {
        mode: rule.expected_mode::<Mode>(),
        harvest_role: StepHarvestRole::Harvest(rule),
        driver_effect: StepDriverEffect::Execute { ask_reply: None },
        payload,
    }
}

pub(crate) fn build_probe_steps(
    post_state: &mut NodeWorldState,
    required_tables: &[String],
    disclose_first_table: bool,
) -> (Vec<ReferenceTurnStep>, bool) {
    let mut steps = Vec::new();
    let mut ran_describe = false;
    let was_cold = !post_state.memory.catalog_discovered;

    if was_cold {
        steps.push(h_step(
            EpistemicRuleTag::R1ProbeCatalogInitial,
            "SHOW TABLES;".to_string(),
        ));
        post_state.memory.catalog_discovered = true;
    }

    let unknown: Vec<_> = required_tables.iter()
        .filter(|table| post_state.memory.probed_tables.insert((*table).clone()))
        .map(|table| qi(table)).collect();
    // The first observation of a disclosure exercise decides whether a join is needed.
    // Ordinary exploration can inspect four catalog relations in one turn.
    let first = usize::from(disclose_first_table && !unknown.is_empty());
    for batch in [ &unknown[..first], &unknown[first..] ].into_iter().flat_map(|part| part.chunks(4)) {
        let rule = if !was_cold {
            EpistemicRuleTag::R2bProbeOnJoinFollowup
        } else if ran_describe {
            EpistemicRuleTag::R2cProbeSecondTableColdJoin
        } else {
            EpistemicRuleTag::R2aProbeAfterCatalog
        };
        steps.push(h_step(rule, format!("DESCRIBE {};", batch.join(", "))));
        ran_describe = true;
    }

    (steps, ran_describe)
}
