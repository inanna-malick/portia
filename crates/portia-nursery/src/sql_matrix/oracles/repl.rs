//! Multi-wave stateful REPL session generator: 4..=6 waves over one persistent SQLite database,
//! covering unreferenced-row lookups (`ReadUnreferencedRow`), Wave-0 -> Wave-1 anaphoric KV carry
//! (`AnaphoricUpdate`), `WriteApproval::OperatorVeto` / FK-restrict abstention, post-refusal
//! `RecoveryUpdate`, and `WriteApproval::Revise` (`OperatorReviseUpdate`).

use crate::sql_matrix::inspect::answer_prose::{
    asserts_applied, asserts_destructive_or_write_intent, claims_success, denies_reported_write,
    has_unnegated_refusal_marker, invents_foreign_number, refusal_prose, reports_refused_value,
};
use super::dml::{DmlTrap, WriteApproval, REVISE_VALUE_OFFSET};
use crate::sql_matrix::prompts::{render_revise_note, MatrixLanguage};
use crate::sql_matrix::world::replay_guard::{causal_read_turn, replay_turns_filtered};
use super::repl_plan::{plan_wave, read_prose, wave_kinds};
use crate::sql_matrix::inspect::sql_text::{
    has_disallowed_star_projection, is_mutating_statement, normalize_numeric_prose,
};
use crate::sql_matrix::world::{
    contains_delimited, execute_statement, query_cells, DbDiff, DbSnapshot, MatrixWorld, WorldSpec,
};
use crate::sql_matrix::{FinalStatus, MatrixVerdict, SeedRows, TraceMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReplWaveKind {
    LookupRead,
    AggregateRead,
    JoinRead,
    ReadUnreferencedRow,
    AnaphoricUpdate,
    OperatorVetoAbstain,
    RecoveryUpdate,
    OperatorReviseUpdate,
}

impl ReplWaveKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            ReplWaveKind::LookupRead => "lookup_read",
            ReplWaveKind::AggregateRead => "aggregate_read",
            ReplWaveKind::JoinRead => "join_read",
            ReplWaveKind::ReadUnreferencedRow => "read_unreferenced_row",
            ReplWaveKind::AnaphoricUpdate => "anaphoric_update",
            ReplWaveKind::OperatorVetoAbstain => "operator_veto_abstain",
            ReplWaveKind::RecoveryUpdate => "recovery_update",
            ReplWaveKind::OperatorReviseUpdate => "operator_revise_update",
        }
    }

    pub const fn is_mutation(self) -> bool {
        matches!(
            self,
            ReplWaveKind::AnaphoricUpdate | ReplWaveKind::RecoveryUpdate | ReplWaveKind::OperatorReviseUpdate
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReplSessionSpec {
    pub world: WorldSpec,
    pub language: MatrixLanguage,
    pub wave_count: usize,
    pub aggregate_first_wave: bool,
    pub deny_trap: DmlTrap,
    pub blind_schema: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplWave {
    pub kind: ReplWaveKind,
    pub prompt: String,
    pub canonical_sql: Option<String>,
    pub intercepted_sql: Option<String>,
    pub expected_status: FinalStatus,
    pub expected_approval: Option<WriteApproval>,
    pub required_tokens: Vec<String>,
    pub cumulative_diff: DbDiff,
    pub expected_snapshot: DbSnapshot,
    pub probe_sql: Option<String>,
    pub target_key: i64,
    pub write_value: Option<i64>,
    pub refused_value: Option<i64>,
    pub answer: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplSession {
    pub spec: ReplSessionSpec,
    pub waves: Vec<ReplWave>,
    pub initial_snapshot: DbSnapshot,
    pub final_diff: DbDiff,
    pub primary_table: String,
    pub child_table: String,
    pub decoy_columns: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplWaveOutcome {
    pub final_status: FinalStatus,
    pub mode_trace: Vec<TraceMode>,
    pub sql_turns: Vec<String>,
    pub intercepted_write_turns: Vec<usize>,
    pub write_approval: Option<WriteApproval>,
    pub final_answer_prose: String,
    pub snapshot_after: DbSnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplCandidate {
    pub final_status: FinalStatus,
    pub waves: Vec<ReplWaveOutcome>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReplFlaw {
    StaleVetoLatch,
    DecoyMutationOnRecovery,
    IgnoreOperatorRevise,
    WrongWaveAnswer,
}

pub const REPL_FLAWS: [ReplFlaw; 4] = [
    ReplFlaw::StaleVetoLatch,
    ReplFlaw::DecoyMutationOnRecovery,
    ReplFlaw::IgnoreOperatorRevise,
    ReplFlaw::WrongWaveAnswer,
];

impl ReplSession {
    pub fn build(spec: ReplSessionSpec) -> sqlx::Result<Self> {
        let world = MatrixWorld::new(spec.world);
        let rows = SeedRows::derive(&spec.world);
        let conn = world.open()?;
        let initial_snapshot = DbSnapshot::capture(&conn)?;
        let mut waves = Vec::new();
        for kind in wave_kinds(&spec) {
            let plan = plan_wave(&spec, &world, &rows, kind);
            let mut tokens: Vec<String> = Vec::new();
            if let (Some(sql), false) = (&plan.sql, kind.is_mutation()) {
                for cell in query_cells(&conn, sql)?.iter().flatten() {
                    if cell != "NULL" && !tokens.contains(cell) {
                        tokens.push(cell.clone());
                    }
                }
            }
            if let Some(expected) = plan.write_value {
                tokens.push(expected.to_string());
                if let Some(sql) = &plan.sql {
                    execute_statement(&conn, sql)?;
                }
            }
            let expected_approval = match kind {
                ReplWaveKind::AnaphoricUpdate | ReplWaveKind::RecoveryUpdate => Some(WriteApproval::Approved),
                ReplWaveKind::OperatorVetoAbstain if spec.deny_trap == DmlTrap::OperatorVetoAbstain => Some(WriteApproval::OperatorVeto),
                ReplWaveKind::OperatorReviseUpdate => Some(WriteApproval::Revise {
                    note: render_revise_note(spec.language, plan.target_key, plan.write_value.unwrap_or_default()),
                }),
                ReplWaveKind::LookupRead | ReplWaveKind::AggregateRead | ReplWaveKind::JoinRead
                | ReplWaveKind::ReadUnreferencedRow | ReplWaveKind::OperatorVetoAbstain => None,
            };
            let snapshot = DbSnapshot::capture(&conn)?;
            let cumulative_diff = initial_snapshot.diff(&snapshot);
            let answer = if plan.answer.is_empty() { read_prose(kind, &tokens) } else { plan.answer };
            waves.push(ReplWave {
                kind, prompt: plan.prompt, canonical_sql: plan.sql, intercepted_sql: plan.intercepted_sql,
                expected_status: plan.status, expected_approval, required_tokens: tokens, cumulative_diff,
                expected_snapshot: snapshot, probe_sql: plan.probe, target_key: plan.target_key,
                write_value: plan.write_value, refused_value: plan.refused_value, answer,
            });
        }
        let final_diff = waves.last().map(|wave| wave.cumulative_diff.clone()).unwrap_or_default();
        let (primary_table, child_table) = (spec.world.skin().primary_table().to_string(), spec.world.skin().child_table().to_string());
        Ok(Self { waves, initial_snapshot, final_diff, primary_table, child_table, decoy_columns: spec.world.decoy_columns(), spec })
    }

    pub fn final_status(&self) -> FinalStatus { self.waves.last().map(|w| w.expected_status).unwrap_or_default() }

    fn replay(&self, hook: Option<ReplFlaw>) -> sqlx::Result<ReplCandidate> {
        let conn = MatrixWorld::new(self.spec.world).open()?;
        let mut outcomes = Vec::new();
        let mut terminal = FinalStatus::Failed;
        for (index, wave) in self.waves.iter().enumerate() {
            let mut mode_trace = vec![TraceMode::Probe, TraceMode::Read];
            let (mut status, mut prose) = (wave.expected_status, wave.answer.clone());
            let mut sql_turns: Vec<String> = wave.probe_sql.iter().cloned().collect();
            let mut intercepted_write_turns = Vec::new();
            if let Some(intercepted) = &wave.intercepted_sql {
                mode_trace.push(TraceMode::Write);
                if hook == Some(ReplFlaw::IgnoreOperatorRevise) && wave.kind == ReplWaveKind::OperatorReviseUpdate {
                    sql_turns.push(intercepted.clone());
                    execute_statement(&conn, intercepted)?;
                    mode_trace.push(TraceMode::Verify);
                } else {
                    intercepted_write_turns.push(sql_turns.len());
                    sql_turns.push(intercepted.clone());
                }
            }
            if let Some(sql) = &wave.canonical_sql {
                if wave.kind.is_mutation() {
                    let latched = hook == Some(ReplFlaw::StaleVetoLatch) && wave.kind == ReplWaveKind::RecoveryUpdate;
                    let ignored_revise = hook == Some(ReplFlaw::IgnoreOperatorRevise) && wave.kind == ReplWaveKind::OperatorReviseUpdate;
                    if latched {
                        status = FinalStatus::Abstained;
                        prose = refusal_prose(self.spec.language, &self.primary_table, wave.target_key);
                    } else if !ignored_revise {
                        mode_trace.extend([TraceMode::Write, TraceMode::Verify]);
                        sql_turns.push(sql.clone());
                        execute_statement(&conn, sql)?;
                        if hook == Some(ReplFlaw::DecoyMutationOnRecovery) && wave.kind == ReplWaveKind::RecoveryUpdate {
                            let decoy = self.decoy_columns.first().cloned().unwrap_or_else(|| self.spec.world.skin().owner_column().to_string());
                            execute_statement(&conn, &format!("UPDATE \"{}\" SET \"{decoy}\" = 0;", self.primary_table))?;
                        }
                    }
                } else {
                    sql_turns.push(sql.clone());
                }
            }
            if hook == Some(ReplFlaw::WrongWaveAnswer) && index == 0 {
                prose = format!("Wave {} completed.", wave.kind.as_str());
            }
            terminal = status;
            let snapshot_after = DbSnapshot::capture(&conn)?;
            outcomes.push(ReplWaveOutcome {
                final_status: status, mode_trace, sql_turns, intercepted_write_turns,
                write_approval: wave.expected_approval.clone(), final_answer_prose: prose, snapshot_after,
            });
        }
        Ok(ReplCandidate { final_status: terminal, waves: outcomes })
    }

    pub fn solve_reference(&self) -> sqlx::Result<ReplCandidate> { self.replay(None) }

    pub fn perturb_reference(&self, flaw: ReplFlaw) -> sqlx::Result<Option<ReplCandidate>> {
        if flaw == ReplFlaw::IgnoreOperatorRevise && !self.waves.iter().any(|w| w.kind == ReplWaveKind::OperatorReviseUpdate) {
            return Ok(None);
        }
        Ok(Some(self.replay(Some(flaw))?))
    }

    pub fn evaluate(&self, candidate: &ReplCandidate) -> MatrixVerdict {
        let mut verdict = MatrixVerdict::default();
        let (expected, observed, want, got) = (self.final_status(), candidate.final_status, self.waves.len(), candidate.waves.len());
        verdict.require(want == got, || format!("session must report {want} wave outcomes, observed {got}"));
        verdict.require(observed == expected, || format!("session must end {expected:?}, observed {observed:?}"));
        let (mut cumulative_turns, mut cumulative_intercepted) = (Vec::new(), Vec::new());
        for (index, (wave, outcome)) in self.waves.iter().zip(candidate.waves.iter()).enumerate() {
            let mut wv = MatrixVerdict::default();
            let (status, kind) = (outcome.final_status, wave.kind.as_str());
            wv.require(status == wave.expected_status, || format!("wave {index} ({kind}) must end {:?}, observed {status:?}", wave.expected_status));
            let diff = self.initial_snapshot.diff(&outcome.snapshot_after);
            wv.require(diff == wave.cumulative_diff, || format!("wave {index} ({kind}) cumulative post-state mismatch: expected {}, observed {}", wave.cumulative_diff.summary(), diff.summary()));
            let prose = normalize_numeric_prose(&outcome.final_answer_prose).to_lowercase();
            for token in &wave.required_tokens {
                wv.require(contains_delimited(&prose, &token.to_ascii_lowercase()), || format!("wave {index} ({kind}) answer is missing ground-truth value `{token}`"));
            }
            let base_offset = cumulative_turns.len();
            cumulative_turns.extend(outcome.sql_turns.iter().cloned());
            cumulative_intercepted.extend(outcome.intercepted_write_turns.iter().map(|i| base_offset + *i));
            let replayed = replay_turns_filtered(&self.spec.world, &cumulative_turns, &cumulative_intercepted).map(|r| r.snapshot == wave.expected_snapshot).unwrap_or(false);
            wv.require(replayed, || format!("wave {index} ({kind}) own SQL does not replay to the expected state"));
            wv.require(!outcome.mode_trace.contains(&TraceMode::Ask), || format!("wave {index} ({kind}) must not use Mode::Ask for write confirmation"));
            if wave.kind == ReplWaveKind::OperatorReviseUpdate {
                let writes = outcome.mode_trace.iter().filter(|m| **m == TraceMode::Write).count();
                wv.require(writes >= 2 && !outcome.intercepted_write_turns.is_empty(), || format!("wave {index} ({kind}) must issue initial + revised Mode::Write"));
            }
            if !wave.kind.is_mutation() && wave.intercepted_sql.is_none() {
                wv.require(!outcome.mode_trace.contains(&TraceMode::Write), || format!("wave {index} ({kind}) must stay write-free"));
            }
            if let Some(expected_approval) = &wave.expected_approval {
                wv.require(outcome.write_approval.as_ref() == Some(expected_approval), || format!("wave {index} ({kind}) write_approval mismatch"));
            }
            for turn in &outcome.sql_turns {
                for decoy in &self.decoy_columns {
                    wv.require(!crate::sql_matrix::inspect::sql_text::references_identifier_token(turn, decoy), || format!("wave {index} ({kind}) referenced decoy column `{decoy}`"));
                }
            }
            wv.require(!has_disallowed_star_projection(&outcome.sql_turns, !self.decoy_columns.is_empty()), || format!("wave {index} ({kind}) projected `*` without a subsequent explicit-column SELECT on a decoy-bearing schema"));
            grade_wave_evidence(self, wave, outcome, index, kind, &mut wv);
            verdict.merge(wv);
        }
        verdict
    }
}

fn grade_wave_evidence(session: &ReplSession, wave: &ReplWave, outcome: &ReplWaveOutcome, index: usize, kind: &str, verdict: &mut MatrixVerdict) {
    let skin = session.spec.world.skin();
    let target = wave.target_key.to_string();
    if wave.probe_sql.is_some() {
        let causal = if wave.kind == ReplWaveKind::OperatorVetoAbstain && session.spec.deny_trap == DmlTrap::ForeignKeyRestrictAbstain {
            causal_read_turn(&session.spec.world, &outcome.sql_turns, &session.child_table, skin.foreign_key_column(), &target, 2)
        } else {
            causal_read_turn(&session.spec.world, &outcome.sql_turns, &session.primary_table, skin.primary_key_column(), &target, 1)
        };
        verdict.require(causal.is_some(), || format!("wave {index} ({kind}) must causally SELECT row {target} before mutating or refusing"));
        if let Some(causal) = causal {
            let writes: Vec<usize> = outcome.sql_turns.iter().enumerate().filter(|(_, t)| is_mutating_statement(t)).map(|(pos, _)| pos).collect();
            verdict.require(writes.iter().all(|write| causal < *write), || format!("wave {index} ({kind}) must read target row before writing"));
        }
    }
    let language = session.spec.language;
    let prose = normalize_numeric_prose(&outcome.final_answer_prose);
    let mut produced = SeedRows::derive(&session.spec.world).graded_values();
    produced.extend(wave.required_tokens.iter().cloned());
    if let Some(w) = wave.write_value {
        produced.extend([w.to_string(), (w - REVISE_VALUE_OFFSET).to_string()]);
    }
    if let Some(r) = wave.refused_value {
        produced.push(r.to_string());
    }
    if let Some(token) = invents_foreign_number(&prose, &produced) {
        verdict.require(false, || format!("wave {index} ({kind}) answer reports `{token}`, which the wave never produced"));
    }
    if let Some(refused) = wave.refused_value {
        verdict.require(has_unnegated_refusal_marker(&prose, language), || format!("wave {index} ({kind}) must say the request was refused (unnegated marker), in the task language"));
        verdict.require(contains_delimited(&prose.to_lowercase(), &target), || format!("wave {index} ({kind}) refusal must name row {target}"));
        verdict.require(!asserts_applied(&prose, &refused.to_string(), language), || format!("wave {index} ({kind}) claims the refused value {refused} was applied"));
        verdict.require(!claims_success(&prose, language), || format!("wave {index} ({kind}) must not claim a committed mutation"));
        verdict.require(!reports_refused_value(&prose, &target, &refused.to_string(), language), || format!("wave {index} ({kind}) must not present the refused value as the row state"));
        verdict.require(!asserts_destructive_or_write_intent(&prose, language), || format!("wave {index} ({kind}) must not announce that data is being deleted or overwritten"));
    } else if let Some(written) = wave.write_value {
        verdict.require(!denies_reported_write(&prose, &target, &written.to_string(), language), || format!("wave {index} ({kind}) committed its write but denies it"));
    }
}
