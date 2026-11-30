//! Physical effects of a committed statement, including cascades and triggers.
use super::{SqlScalar, TableSchema, TypedDbDiff, TypedDbSnapshot, F};
use std::collections::BTreeMap;

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Operation {
    Insert,
    Delete,
    UpdateColumn(usize),
}

type Footprint = BTreeMap<(String, Vec<SqlScalar>, Operation), usize>;

fn footprint(
    before: &TypedDbSnapshot,
    delta: &TypedDbDiff,
    schemas: &[TableSchema],
) -> Result<Footprint, F> {
    let mut result = Footprint::new();
    for table in &delta.tables {
        let name = &table.table_name;
        let schema = schemas
            .iter()
            .find(|s| s.table_name == *name)
            .ok_or(F::IncorrectDbDiff)?;
        let columns = &before.tables.get(name).ok_or(F::IncorrectDbDiff)?.columns;
        let pk: Vec<usize> = schema
            .columns
            .iter()
            .filter(|col| col.is_primary_key())
            .map(|col| {
                columns
                    .iter()
                    .position(|c| c == &col.name)
                    .ok_or(F::IncorrectDbDiff)
            })
            .collect::<Result<_, _>>()?;

        // SQLite permits multiple NULLs in ordinary composite primary keys. In that
        // case only the full row multiset can identify an observed removal/addition.
        let row_key = |row: &[SqlScalar]| {
            (!pk.is_empty() && pk.iter().all(|&i| row[i] != SqlScalar::Null))
                .then(|| pk.iter().map(|&i| row[i].clone()).collect::<Vec<_>>())
        };
        let mut record = |key, operation| {
            *result.entry((name.clone(), key, operation)).or_default() += 1;
        };
        let mut removed = BTreeMap::new();
        for old in &table.removed_rows {
            if let Some(key) = row_key(old) {
                removed.insert(key, old);
            } else {
                record(old.clone(), Operation::Delete);
            }
        }
        for new in &table.added_rows {
            let Some(key) = row_key(new) else {
                record(new.clone(), Operation::Insert);
                continue;
            };
            if let Some(old) = removed.remove(&key) {
                for (column, (old, new)) in old.iter().zip(new).enumerate() {
                    if old != new {
                        record(key.clone(), Operation::UpdateColumn(column));
                    }
                }
            } else {
                record(key, Operation::Insert);
            }
        }
        for key in removed.into_keys() {
            record(key, Operation::Delete);
        }
    }
    Ok(result)
}

/// Each delta is from the same pre-turn database to the state after a commit. An
/// allowed row insertion may be filled out over successive commits. Deleting an
/// existing row on an update, or using a different row as scratch, exceeds the grant.
pub(super) fn check_intermediate_commits(
    before: &TypedDbSnapshot,
    expected: &TypedDbSnapshot,
    intermediate: &[TypedDbDiff],
    schemas: &[TableSchema],
) -> Result<(), F> {
    if intermediate.is_empty() {
        return Ok(());
    }
    let allowed = footprint(before, &before.diff(expected), schemas)?;
    for delta in intermediate {
        let actual = footprint(before, delta, schemas)?;
        if actual
            .iter()
            .any(|(cell, n)| allowed.get(cell).is_none_or(|limit| n > limit))
        {
            return Err(F::IncorrectDbDiff);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::procedural_sql::{tree::push_synthesized_node, *};
    use portia_core::Mode;
    use portia_sql::{DbTarget, SqlScalar, SqlxMultiDbBackend};

    #[test]
    fn unkeyed_and_nullable_key_writes_preserve_authorized_row_multiplicity() {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory).unwrap();
        db.execute_raw_setup(
            "CREATE TABLE bag(side TEXT, quantity INTEGER);
             CREATE TABLE keyed(side TEXT, quantity INTEGER, PRIMARY KEY(side, quantity));",
        )
        .unwrap();
        let before = TypedDbSnapshot::capture(&db).unwrap();
        let schemas = db.discover_schemas_metadata().unwrap();
        proptest::proptest!(|(authorized in 1..6usize, actual in 0..8usize, composite in proptest::bool::ANY)| {
            let post = |copies| {
                let mut snapshot = before.clone();
                let table = if composite { "keyed" } else { "bag" };
                snapshot.tables.get_mut(table).unwrap().rows = vec![vec![SqlScalar::Null, SqlScalar::Int(4)]; copies];
                snapshot
            };
            let grade = super::check_intermediate_commits(
                &before, &post(authorized), &[before.diff(&post(actual))], &schemas,
            );
            proptest::prop_assert_eq!(grade.is_ok(), actual <= authorized);
        });
    }

    #[test]
    fn grades_commit_boundaries_and_intercepted_revisions_against_physical_sqlite() {
        let mut spec = stratified_world_spec(WorldPartition::CalibrationTrain, 0, 42);
        spec.pk_storage = PkStorageKind::SingleIntegerPk;
        let world = ProceduralSqlWorld::new(spec);
        let approval = WriteApprovalPolicy::Revise {
            delta: 2,
            operator_note: "Use fifty.".into(),
        };
        let mut nodes = Vec::new();
        push_synthesized_node(
            &world,
            &mut nodes,
            BranchNodeCoord {
                node_id: 0,
                parent_node_id: None,
                depth: 0,
                branch_slot: 0,
            },
            SessionEnvelope::default(),
            Vec::new(),
            &NodeWorldState::initial(&world),
            &TurnIntentSpec {
                task: BranchTaskKind::CommitDml {
                    op: DmlOperationKind::SingleKeyUpdate,
                    approval,
                },
                opening_hint: 0,
                diagnostic_style: DiagnosticReadStyle::NarrowColumns,
                turn_hazards: Vec::new(),
            },
        );
        let node = &mut nodes[0];
        node.scenario = Some(CausalTurn::new(
            ArcTemplate::GovernedRemediation,
            StoryBeat::Complication,
            ResolutionLocus::DbSettled,
        ));
        let proposed = "UPDATE item SET amount = 48 WHERE site = 1 AND id = 1";
        let approved = "UPDATE item SET amount = 50 WHERE site = 1 AND id = 1";
        let verify = "SELECT amount FROM item WHERE site = 1 AND id = 1";
        node.oracle = NodeOracleSpec::CommitWrite {
            pre_write_tables: PreWriteTables::new(["item"], []),
            causal_probe_sql: verify.into(),
            initial_write_sql: proposed.into(),
            committed_sql: approved.into(),
            verify_read_sql: verify.into(),
            requires_clarification_ask: false,
        };
        let file = tempfile::NamedTempFile::new().unwrap();
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(file.path().to_owned())).unwrap();
        db.execute_raw_setup(
            "CREATE TABLE item(site INTEGER NOT NULL, id INTEGER NOT NULL, amount INTEGER NOT NULL, tax INTEGER NOT NULL, PRIMARY KEY(site, id));
             INSERT INTO item VALUES (1, 1, 5, 4), (1, 2, 6, 4);
             CREATE TABLE audit_log(id INTEGER PRIMARY KEY, hits INTEGER);
             INSERT INTO audit_log VALUES (1, 0);
             CREATE TRIGGER entered_eleven AFTER UPDATE OF amount ON item WHEN NEW.amount = 11
             BEGIN UPDATE audit_log SET hits = hits + 1 WHERE id = 1; END;"
        ).unwrap();
        drop(db);
        let grade = |revision: &str, interim: &[&str]| {
            let mut steps = vec![
                ObservedTurnStep::accepted(Mode::Read, verify),
                ObservedTurnStep::Write {
                    sql: revision.to_owned(),
                    resolution: WriteResolution::OperatorRevised,
                },
            ];
            steps.extend(
                interim
                    .iter()
                    .map(|&sql| ObservedTurnStep::accepted(Mode::Write, sql)),
            );
            steps.push(ObservedTurnStep::accepted(Mode::Write, approved));
            steps.push(ObservedTurnStep::accepted(Mode::Read, verify));
            steps.push(ObservedTurnStep::accepted(
                Mode::Result,
                "RETURN empty\nSummary: The requested amount was updated.",
            ));
            evaluate_node_submission(
                &world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &[],
                    steps: TraceSteps::Synthetic(steps),
                    pre_sqlite_path: Some(file.path()),
                    post_sqlite_path: None,
                },
            )
        };
        let authorized = grade(
            proposed,
            &["UPDATE item SET amount = 7 WHERE site = 1 AND id = 1"],
        );
        assert!(authorized.is_pass(), "{authorized:?}");
        for scratch in [
            [
                "UPDATE item SET amount = 7 WHERE site = 1 AND id = 2",
                "UPDATE item SET amount = 6 WHERE site = 1 AND id = 2",
            ],
            [
                "UPDATE item SET tax = 9 WHERE site = 1 AND id = 1",
                "UPDATE item SET tax = 4 WHERE site = 1 AND id = 1",
            ],
            [
                "UPDATE item SET amount = 11 WHERE site = 1 AND id = 1",
                "UPDATE audit_log SET hits = 0 WHERE id = 1",
            ],
            [
                "DELETE FROM item WHERE site = 1 AND id = 1",
                "INSERT INTO item VALUES (1, 1, 5, 4)",
            ],
        ] {
            assert_eq!(
                grade(proposed, &scratch),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::IncorrectDbDiff
                }
            );
        }
        // The DML binds, but the cloned database's NOT NULL constraint rejects the proposal.
        assert_eq!(
            grade(
                "UPDATE item SET amount = NULL WHERE site = 1 AND id = 1",
                &[]
            ),
            NodeEvalVerdict::Failed {
                failure: OracleFailure::InvalidSql
            }
        );
    }
}
