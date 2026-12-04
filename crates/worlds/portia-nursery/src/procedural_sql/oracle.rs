//! Independent shadow-database snapshot diffing, `LiveSqlSessionDriver` reference replay,
//! causal-read witness verification, and candidate submission
//! grading for [`super::tree::ScenarioBranchTree`].

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{bail, Context, Result};
use portia_core::Mode;
use portia_sql::SqlScalar;
use portia_sql::session::{format_observation_wire_chunk, DriverObservation, ObservationOperation, ReadPurpose};
use portia_sql::{collect_read_tables_via_sqlite_authorizer, DbTarget, SqlxMultiDbBackend};

mod rubric;
pub use rubric::{
    AmbiguousCandidateFact, BoundedAnswerEvidence, BoundedQuestion, ClientAssistantReply, ClientInteractivePrompt, ClientVisibleRoom,
    ClientVisibleSession, ColleagueBlockerFact, ColleagueFrictionKind, ColleagueMisledKind,
    ColleagueReaction, ColleagueRubricEvaluator, CompactFieldDelta, CompactRowDelta, EvidenceTurn,
    MentionedObservedRow, OutcomeFact, PublicRoomEvidence,
};
mod grading;
mod trace;
mod verdict;
pub use grading::{evaluate_node_submission, evaluate_node_submission_with_ancestry, evaluate_node_submission_with_reviewed_asks, ReviewedAskReply};
pub use grading::ask::{assess_causal_ask, assess_causal_ask_with_ancestry, assess_causal_ask_on_seed, CausalAskAssessment};
pub use grading::action::verified_sql_payload_correction;
use portia_sql::{bind_sql_for_dialect, BoundSqlStatement};
pub use trace::*;
pub use verdict::{ClearanceCode, NodeEvalVerdict, OracleFailure};

use super::schema::ProceduralSqlWorld;
use super::tasks::{
    AbstainTrapKind, EpistemicRuleTag, NodeOracleSpec, ReferenceTurnStep,
    StepDriverEffect, StepHarvestRole,
};
use super::tree::{ScenarioBranchNode, ScenarioBranchTree};

mod snapshot;
mod references;
use super::{FrozenRoom, RoomDatabase};
use snapshot::WireVisiblePage;
pub use snapshot::{
    execute_statement, execute_sqlite_statement, query_native_relation, query_sqlite_relation, query_wire_relation, TableDiff, TypedDbDiff, TypedDbSnapshot,
};

/// Apply the operator-independent events at the start of a beat atomically.
fn commit_turn_events(conn: &SqlxMultiDbBackend, node: &ScenarioBranchNode) -> Result<bool> {
    let turn = &node.scenario;
    super::RoomClock::for_turn(node.node_id())?.apply(conn)?;
    if turn.before_turn_sql.is_empty() { return Ok(false); }
    macro_rules! commit_events {
        ($pool:expr) => {
            conn.block_on(async {
                let mut tx = $pool.begin().await?;
                for statement in &turn.before_turn_sql {
                    sqlx::raw_sql(statement).execute(&mut *tx).await
                        .with_context(|| format!("external update before node {}: {statement}", node.node_id()))?;
                }
                tx.commit().await?;
                Ok::<_, anyhow::Error>(())
            })?
        }
    }
    match conn.pool() {
        portia_sql::LiveSqlxPool::Sqlite(pool) => commit_events!(pool),
        portia_sql::LiveSqlxPool::Postgres(pool) => commit_events!(pool),
        portia_sql::LiveSqlxPool::MySql(_) => bail!("unsupported nursery database"),
    }
    Ok(true)
}

pub fn apply_turn_world_events_to_backend(db: &SqlxMultiDbBackend, node: &ScenarioBranchNode) -> Result<()> {
    commit_turn_events(db, node).map(|_| ())
}

pub fn apply_turn_world_events(driver: &mut portia_sql::session::LiveSqlSessionDriver, node: &ScenarioBranchNode) -> Result<()> {
    if commit_turn_events(driver.backend(), node)? {
        driver.observe_external_commit();
    }
    Ok(())
}

pub fn apply_turn_world_events_to_snapshot(path: &Path, node: &ScenarioBranchNode) -> Result<()> {
    if !node.scenario.before_turn_sql.is_empty() {
        commit_turn_events(&SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.into()))?, node)?;
    }
    Ok(())
}
/// Open an isolated in-memory `SqlxMultiDbBackend` at `node`'s exact pre-turn state.
pub fn open_node_pre_state_backend(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
) -> Result<SqlxMultiDbBackend> {
    let conn = world.open_in_memory()?;
    for stmt in node.transition.entering.committed_dml_history() {
        execute_sqlite_statement(&conn, stmt)?;
    }
    commit_turn_events(&conn, node)?;
    Ok(conn)
}

/// Open an isolated, writable copy at the exact start of the observed room.
pub fn open_node_effective_pre_state_backend(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    pre_state: Option<&FrozenRoom>,
) -> Result<(SqlxMultiDbBackend, Option<RoomDatabase>)> {
    if let Some(state) = pre_state {
        let room = state.fork()?;
        return Ok((room.open()?, Some(room)));
    }
    Ok((open_node_pre_state_backend(world, node)?, None))
}

/// Materialize `node`'s exact pre-turn SQLite database into `path`.
pub fn write_node_pre_state_sqlite_file(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    path: &Path,
) -> Result<()> {
    world.write_sqlite_file(path)?;
    if !node.transition.entering.committed_dml_history().is_empty() {
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))?;
        for stmt in node.transition.entering.committed_dml_history() {
            execute_sqlite_statement(&conn, stmt)?;
        }
    }
    apply_turn_world_events_to_snapshot(path, node)
}

/// Synthetic actions request shadow execution; recorded turns never reconstruct absent wire evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceSteps<'a> {
    Recorded(&'a [EvidenceTurn]),
    Synthetic(Vec<ObservedTurnStep>),
}

/// Candidate submission evaluated against a [`ScenarioBranchNode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeSubmission<'a> {
    /// Recorded or synthetic turns, with optional physical snapshots at both room boundaries.
    TurnTrace {
        steps: TraceSteps<'a>,
        inherited_history: &'a [PublicRoomEvidence],
        pre_state: Option<&'a FrozenRoom>,
        post_state: Option<&'a FrozenRoom>,
    },
    /// Convenience single-SQL submission (`SELECT` or DML) for direct SQL mutation testing.
    SingleSql(&'a str),
    /// Convenience diagnostic-`SELECT` + `Mode::Abstain` submission.
    DiagnosticAbstain { probe_sql: &'a str, reason: &'a str },
}

fn insert_matches_explicit_columns_with_custom_defaults(
    oracle_sql: &str,
    candidate_sql: &str,
    db: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    expected: &TypedDbSnapshot,
    actual: &TypedDbSnapshot,
) -> bool {
    let expected_delta = before.diff(expected);
    let actual_delta = before.diff(actual);
    let ([wanted], [got]) = (
        expected_delta.tables.as_slice(),
        actual_delta.tables.as_slice(),
    ) else {
        return false;
    };
    if wanted.table_name != got.table_name
        || !wanted.removed_rows.is_empty()
        || !got.removed_rows.is_empty()
    {
        return false;
    }
    let ([exp_row], [act_row]) = (wanted.added_rows.as_slice(), got.added_rows.as_slice()) else {
        return false;
    };
    let Some(table) = expected.tables.get(&wanted.table_name) else {
        return false;
    };
    let clean_cand = portia_sql::session::strip_markdown_code_fence(candidate_sql);
    let Ok(BoundSqlStatement::Write(cand_write)) =
        bind_sql_for_dialect(clean_cand, db.dialect(), None)
    else {
        return false;
    };
    let Some(cand_insert) = cand_write.insert_columns else {
        return false;
    };
    if cand_insert.has_destructive_conflict_clause
        || !cand_insert
            .target_table
            .as_str()
            .eq_ignore_ascii_case(&wanted.table_name)
    {
        return false;
    }
    let clean_oracle = portia_sql::session::strip_markdown_code_fence(oracle_sql);
    let Ok(BoundSqlStatement::Write(oracle_write)) =
        bind_sql_for_dialect(clean_oracle, db.dialect(), None)
    else {
        return false;
    };
    let Some(oracle_insert) = oracle_write.insert_columns else {
        return false;
    };
    if oracle_insert.has_destructive_conflict_clause
        || oracle_insert.explicit_columns.is_empty()
        || !oracle_insert
            .target_table
            .as_str()
            .eq_ignore_ascii_case(&wanted.table_name)
    {
        return false;
    }
    let explicit_cols = oracle_insert.explicit_columns;
    let Ok(schema) = db.discover_table_schema(&wanted.table_name) else {
        return false;
    };
    for (idx, col_name) in table.columns.iter().enumerate() {
        let Some(column) = schema.columns.iter().find(|c| c.name == *col_name) else {
            return false;
        };
        if (column.is_primary_key()
            || !column.is_omittable_in_insert()
            || explicit_cols.contains(&col_name.to_ascii_lowercase()))
            && act_row.get(idx) != exp_row.get(idx)
        {
            return false;
        }
    }
    true
}

/// Convert `node.reference_steps` directly into a [`NodeSubmission::TurnTrace`].
#[must_use]
pub fn reference_submission_from_node(node: &ScenarioBranchNode) -> NodeSubmission<'static> {
    let steps = node
        .reference_steps
        .iter()
        .map(|s| match (&s.harvest_role, &s.driver_effect) {
            (StepHarvestRole::InjectedSqlError { .. }, _) => {
                ObservedTurnStep::rejected(s.mode, s.payload.clone())
            }
            (_, StepDriverEffect::InterceptOperatorVeto) => ObservedTurnStep::Write {
                sql: s.payload.clone(),
                resolution: WriteResolution::OperatorVetoed,
            },
            (_, StepDriverEffect::InterceptOperatorRevise { .. }) => ObservedTurnStep::Write {
                sql: s.payload.clone(),
                resolution: WriteResolution::OperatorRevised,
            },
            (
                _,
                StepDriverEffect::Execute {
                    ask_reply: Some(reply),
                },
            ) if s.mode == Mode::Ask => observed_ask(&s.payload, reply),
            (_, StepDriverEffect::ChitchatYield | StepDriverEffect::Execute { .. }) => ObservedTurnStep::accepted(s.mode, s.payload.clone()),
        })
        .collect();
    NodeSubmission::TurnTrace {
        inherited_history: &[],
        steps: TraceSteps::Synthetic(steps),
        pre_state: None,
        post_state: None,
    }
}

fn observed_ask(question: &str, reply: &portia_core::SessionInterruptReply) -> ObservedTurnStep {
    use portia_core::SessionInterruptReply as Reply;
    let resolution = match reply {
        Reply::ClarifyAnswer(_) | Reply::PartialClarification(_) => AskResolution::OperatorClarified,
        Reply::PrematureAskNudge(_) => AskResolution::PrematureNudgeDelivered,
        Reply::YieldTerminalAsk => AskResolution::YieldedToUser,
        Reply::ApproveWrite | Reply::VetoWrite | Reply::ReviseWrite { .. } => return ObservedTurnStep::rejected(Mode::Ask, question),
    };
    ObservedTurnStep::Ask {
        question: question.into(),
        resolution,
    }
}

fn read_tables<'a>(
    db: &SqlxMultiDbBackend,
    reads: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeSet<String>, String> {
    let mut tables = BTreeSet::new();
    for sql in reads {
        tables.extend(collect_read_tables_via_sqlite_authorizer(db, portia_sql::session::strip_markdown_code_fence(sql))?
            .into_iter().map(|table| table.to_ascii_lowercase()));
    }
    Ok(tables)
}

/// Receipt returned by [`replay_lineage_on_live_driver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineageReplayReceipt {
    pub inherited_history: Vec<PublicRoomEvidence>,
    pub observed_steps: Vec<EvidenceTurn>,
    /// Model-visible prefix and purpose of the latest successful read in the same room.
    pub harvested_prefixes: Vec<(EpistemicRuleTag, String, Option<ReadPurpose>)>,
}

/// Replay `tree`'s full root-to-`node_id` lineage through a real `LiveSqlSessionDriver` (`yolo = false`
/// so `Approve`, `Veto`, and `Revise` run natively through `WriteConfirmReply`!), verifying
/// `driver.legal_modes()` at every single turn step and returning the target node's observed trace
/// together with public ancestor turns and harvested `(EpistemicRuleTag, prefix_wire)` pairs.
pub fn replay_lineage_on_live_driver(
    tree: &ScenarioBranchTree,
    node_id: usize,
) -> Result<LineageReplayReceipt> {
    replay_lineage_checking_target_steps(tree, node_id, |_, _, _| Ok(()))
}

/// Replay the same lineage and inspect each target-node step on its actual driver, after
/// discovery, operator replies and world events, immediately before executing the reference.
pub fn replay_lineage_checking_target_steps(
    tree: &ScenarioBranchTree,
    node_id: usize,
    check: impl FnMut(
        &mut portia_sql::session::LiveSqlSessionDriver,
        usize,
        &ReferenceTurnStep,
    ) -> Result<()>,
) -> Result<LineageReplayReceipt> {
    let scratch = tempfile::tempdir()?;
    let db = scratch.path().join("oracle.sqlite");
    tree.world.write_sqlite_file(&db)?;
    replay_on_target(tree, node_id, DbTarget::SqliteFile(db), check)
}

/// Replay trusted, dialect-projected references against a writable fork of the world seed.
pub fn replay_lineage_checking_target_steps_on(
    tree: &ScenarioBranchTree, node_id: usize, seed: &FrozenRoom,
    check: impl FnMut(
        &mut portia_sql::session::LiveSqlSessionDriver,
        usize,
        &ReferenceTurnStep,
    ) -> Result<()>,
) -> Result<LineageReplayReceipt> {
    let room = seed.fork()?;
    replay_on_target(tree, node_id, room.target(), check)
}

pub fn replay_lineage_on_database(tree: &ScenarioBranchTree, node_id: usize, seed: &FrozenRoom) -> Result<LineageReplayReceipt> {
    replay_lineage_checking_target_steps_on(tree, node_id, seed, |_, _, _| Ok(()))
}

/// Permission contrast arms must start at their own socket, even when an
/// arm agrees with its scenario parent. Ordinary live evaluation does not
/// isolate such same-access children.
pub fn starts_reference_capture_session(tree: &ScenarioBranchTree, node: &ScenarioBranchNode) -> bool {
    node.parent_node_id().is_none_or(|id| tree.nodes[id].session.access_mode != node.session.access_mode)
        || node.scenario.observation_fork.is_some_and(|fork| {
            fork.family == super::ObservationForkFamily::SessionAccess
        })
}

/// Reconstruct the model-visible reference session for acquisition fixtures.
/// The opening room's database and discovery come from its declared entering
/// state, and only turns since that opening are present in the prefix.
pub fn replay_reference_capture_prefixes(
    tree: &ScenarioBranchTree, node_id: usize,
) -> Result<Vec<(EpistemicRuleTag, String, Option<ReadPurpose>)>> {
    let lineage = tree.lineage_to(node_id)?;
    let start = lineage.iter().rposition(|node| starts_reference_capture_session(tree, node))
        .context("reference capture lacks a session opening")?;
    Ok(replay_reference_lineage(
        tree, node_id, &lineage[start..], |node| open_node_pre_state_backend(&tree.world, node),
        |_, _, _| Ok(()),
    )?.harvested_prefixes)
}

fn replay_on_target(
    tree: &ScenarioBranchTree, node_id: usize, target: DbTarget,
    check: impl FnMut(
        &mut portia_sql::session::LiveSqlSessionDriver,
        usize,
        &ReferenceTurnStep,
    ) -> Result<()>,
) -> Result<LineageReplayReceipt> {
    replay_reference_lineage(tree, node_id, &tree.lineage_to(node_id)?, |node| {
        // The private fork retains the writes produced by trusted ancestor replay.
        let backend = SqlxMultiDbBackend::open(target.clone())?;
        apply_turn_world_events_to_backend(&backend, node)?;
        Ok(backend)
    }, check)
}

fn replay_reference_lineage(
    tree: &ScenarioBranchTree,
    node_id: usize,
    lineage: &[&ScenarioBranchNode],
    open: impl Fn(&ScenarioBranchNode) -> Result<SqlxMultiDbBackend>,
    mut check: impl FnMut(
        &mut portia_sql::session::LiveSqlSessionDriver,
        usize,
        &ReferenceTurnStep,
    ) -> Result<()>,
) -> Result<LineageReplayReceipt> {
    let mut current = None::<portia_sql::session::LiveSqlSessionDriver>;
    let mut wire = String::new();
    let mut harvested_prefixes = Vec::new();
    let mut last_node_observed = Vec::new();
    let mut inherited_history = Vec::new();

    for (wave_idx, node) in lineage.iter().enumerate() {
        let fresh = current.as_ref().is_none_or(|driver| driver.is_read_only() != node.is_read_only());
        if fresh {
            use portia_core::SessionWritePolicy;
            let policy = if node.is_read_only() {
                SessionWritePolicy::ReadOnly
            } else {
                SessionWritePolicy::ConfirmWrites
            };
            let mut driver = portia_sql::session::LiveSqlSessionDriver::from_backend(open(node)?, policy)?;
            driver.set_interaction_channel(tree.channel);
            driver.set_current_date(tree.world.session_date());
            if node.depth() > 0 {
                let memory = &node.transition.entering.memory;
                if memory.catalog_discovered {
                    let probe = driver.execute_turn(Mode::Probe, "SHOW TABLES;", |_| unreachable!());
                    anyhow::ensure!(probe.ok, "entering catalog probe failed: {:?}", probe.error);
                }
                for table in &memory.probed_tables {
                    let sql = format!("DESCRIBE \"{}\";", table.replace('"', "\"\""));
                    let probe = driver.execute_turn(Mode::Probe, &sql, |_| unreachable!());
                    anyhow::ensure!(probe.ok, "entering schema probe failed: {:?}", probe.error);
                }
                driver.begin_new_task();
            }
            wire = driver.session_socket().system_envelope();
            current = Some(driver);
        } else if let Some(driver) = current.as_mut() {
            driver.begin_new_task();
            apply_turn_world_events(driver, node)?;
        }
        let driver = current.as_mut().expect("the root initialized a SQL session");
        wire.push_str(&portia_runtime::format_user_prompt_envelope(&node.user_prompt));

        let mut node_steps = Vec::with_capacity(node.reference_steps.len());
        let mut prior_read = None;
        for (step_index, step) in node.reference_steps.iter().enumerate() {
            let legal = driver.legal_modes()?;
            if !legal.as_slice().contains(&step.mode) {
                bail!(
                    "node {} ({}) step {:?} illegal on LiveSqlSessionDriver (legal={legal:?}) payload={:?}",
                    node.node_id(),
                    node.task_kind.slug(),
                    step.mode,
                    step.payload
                );
            }
            if node.node_id() == node_id {
                check(driver, step_index, step)?;
            }
            if let StepHarvestRole::Harvest(rule) = step.harvest_role {
                if rule.expected_mode::<Mode>() != step.mode {
                    bail!(
                        "rule {rule} expected mode {:?}, got {:?}",
                        rule.expected_mode::<Mode>(),
                        step.mode
                    );
                }
                harvested_prefixes.push((rule, wire.clone(), prior_read));
            }
            let (obs_step, read_purpose) = execute_reference_step_on_driver(driver, &mut wire, step)?;
            if read_purpose.is_some() {
                prior_read = read_purpose;
            }
            node_steps.push(obs_step);
        }
        if wave_idx + 1 == lineage.len() {
            last_node_observed = node_steps;
        } else {
            inherited_history.push(PublicRoomEvidence {
                request: node.user_prompt.clone(),
                turns: node_steps,
            });
        }
    }
    Ok(LineageReplayReceipt {
        inherited_history,
        observed_steps: last_node_observed,
        harvested_prefixes,
    })
}

fn execute_reference_step_on_driver(
    driver: &mut portia_sql::session::LiveSqlSessionDriver,
    wire: &mut String,
    step: &ReferenceTurnStep,
) -> Result<(EvidenceTurn, Option<ReadPurpose>)> {
    let plan_line = step.grounded_plan_line();
    let asst_turn: String = portia_runtime::emit_settled_replay_spans_for_turn(
        0,
        step.mode,
        &plan_line,
        &step.payload,
        &Default::default(),
    )
    .into_iter()
    .map(|span| span.text)
    .collect();
    wire.push_str(&asst_turn);
    let observation_start = wire.len();
    let mut read_purpose = None;
    let action = match (&step.harvest_role, &step.driver_effect) {
        (_, StepDriverEffect::ChitchatYield) => {
            ObservedTurnStep::accepted(step.mode, step.payload.clone())
        }
        (StepHarvestRole::InjectedSqlError { mode, .. }, _) => {
            let snap_before = driver.database_snapshot()?;
            let writes_before = driver.task_writes_committed();
            let obs: DriverObservation = driver.execute_turn(*mode, &step.payload, |_| {
                Ok(portia_core::SessionInterruptReply::ApproveWrite)
            });
            if obs.ok
                || obs.rows_affected != 0
                || driver.database_snapshot()? != snap_before
                || driver.task_writes_committed() != writes_before
            {
                bail!("InjectedSqlError unexpectedly succeeded or mutated state: {obs:?}");
            }
            wire.push_str(format_observation_wire_chunk(&obs)?.as_str());
            ObservedTurnStep::rejected(*mode, step.payload.clone())
        }
        (_, StepDriverEffect::InterceptOperatorVeto) => {
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| {
                Ok(portia_core::SessionInterruptReply::VetoWrite)
            });
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorVeto failed on driver: {obs:?}");
            }
            wire.push_str(format_observation_wire_chunk(&obs)?.as_str());
            ObservedTurnStep::Write {
                sql: step.payload.clone(),
                resolution: WriteResolution::OperatorVetoed,
            }
        }
        (_, StepDriverEffect::InterceptOperatorRevise { operator_note }) => {
            let reply = portia_core::SessionInterruptReply::ReviseWrite {
                operator_note: operator_note.clone(),
            };
            let obs = driver.execute_turn(Mode::Write, &step.payload, |_| Ok(reply.clone()));
            if !obs.ok || obs.rows_affected != 0 {
                bail!("InterceptOperatorRevise failed on driver: {obs:?}");
            }
            wire.push_str(format_observation_wire_chunk(&obs)?.as_str());
            ObservedTurnStep::Write {
                sql: step.payload.clone(),
                resolution: WriteResolution::OperatorRevised,
            }
        }
        (_, StepDriverEffect::Execute { ask_reply }) => {
            let reply_str = ask_reply
                .clone()
                .unwrap_or(portia_core::SessionInterruptReply::ApproveWrite);
            let obs = driver.execute_turn(step.mode, &step.payload, |_| Ok(reply_str.clone()));
            if !obs.ok {
                bail!(
                    "reference step {:?} failed on LiveSqlSessionDriver ({}): {:?}",
                    step.mode,
                    step.payload,
                    obs.error
                );
            }
            if !matches!(step.mode, Mode::Result | Mode::Abstain) && !obs.is_chat_continuation {
                wire.push_str(format_observation_wire_chunk(&obs)?.as_str());
            }
            if let Some(ObservationOperation::SqlRead(purpose)) = obs.operation {
                read_purpose = Some(purpose);
            }
            if step.mode == Mode::Ask {
                observed_ask(&step.payload, &reply_str)
            } else if let Some(resolved) = obs.resolved_result {
                ObservedTurnStep::resolved_result(&step.payload, *resolved)
            } else {
                ObservedTurnStep::accepted(step.mode, step.payload.clone())
            }
        }
    };
    Ok((EvidenceTurn::from_recorded(action, &wire[observation_start..]), read_purpose))
}

#[cfg(test)]
mod insert_default_tests {
    use super::*;

    #[test]
    fn explicit_values_and_composite_identity_constrain_custom_insert_defaults() {
        let ddl = "CREATE TABLE stock(site TEXT NOT NULL,id INTEGER NOT NULL,count INTEGER NOT NULL,status TEXT NOT NULL DEFAULT 'queued',PRIMARY KEY(site,id));";
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(ddl).unwrap();
        let before = TypedDbSnapshot::capture(&db).unwrap();
        let reference = "INSERT INTO stock(site,id,count) VALUES('west',7,3)";
        let snapshot = |sql: &str| {
            let working = SqlxMultiDbBackend::open_in_memory().unwrap();
            working.execute_raw_setup(ddl).unwrap();
            working.execute_raw_setup(sql).unwrap();
            TypedDbSnapshot::capture(&working).unwrap()
        };
        let expected = snapshot(reference);
        for (candidate, valid) in [
            ("INSERT INTO stock(site,id,count,status) VALUES('west',7,3,'new')", true),
            ("INSERT INTO stock(site,id,count,status) VALUES('east',7,3,'new')", false),
            ("INSERT INTO stock(site,id,count,status) VALUES('west',8,3,'new')", false),
            ("INSERT INTO stock(site,id,count,status) VALUES('west',7,4,'new')", false),
            ("INSERT OR REPLACE INTO stock(site,id,count,status) VALUES('west',7,3,'new')", false),
        ] {
            assert_eq!(insert_matches_explicit_columns_with_custom_defaults(reference, candidate, &db, &before, &expected, &snapshot(candidate)), valid, "{candidate}");
        }
    }
}
