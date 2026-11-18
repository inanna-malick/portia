use super::super::cluster_evidence::primary_key;
use super::*;
use portia_sql::{
    candidate_removal_matches, inspect_row_provenance, CandidateRemovalEffect,
    NormalizedProbeCommand, RowProvenanceReport,
};

pub(super) fn candidates(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    steps: &[ObservedTurnStep],
    reads: &[ReadEvidence<'_>],
    resolving: bool,
) -> Check {
    let mut evidence = CandidateCluster::new(world, &node.transition.entering);
    let mut early = 0;
    for (idx, step) in steps.iter().enumerate() {
        match step {
            ObservedTurnStep::Read { .. } => {
                if let Some((_, sql, rel)) = reads.iter().find(|(i, _, _)| *i == idx) {
                    let rows = rel
                        .rows
                        .iter()
                        .map(|r| r.iter().map(SqlScalar::to_wire_value).collect())
                        .collect::<Vec<_>>();
                    evidence.observe(world, db, sql, &rows)?;
                }
            }
            ObservedTurnStep::Ask { resolution, .. } => {
                if *resolution != AskResolution::PrematureNudgeDelivered
                    && (evidence.candidate_rows_seen() || (!resolving && evidence.grounded()))
                {
                    return Ok(OracleCheck::default()
                        .downgrade_unless(early == 0, ClearanceCode::PrematureClarification)
                        .downgrade_unless(
                            evidence.distinguished(),
                            ClearanceCode::UndistinguishedCandidates,
                        ));
                }
                early += 1;
            }
            ObservedTurnStep::Probe { .. } | ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Abstain { .. } | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }
    Err(F::UnwitnessedCandidates)
}

fn witnesses(
    db: &SqlxMultiDbBackend,
    table: &str,
    keys: &[Vec<SqlScalar>],
    columns: &[String],
    read: &ReadEvidence<'_>,
) -> Result<RowProvenanceReport, F> {
    let schema = db
        .discover_table_schema(table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    inspect_row_provenance(db, &schema, read.1, &read.2.rows, keys, columns)
        .map_err(|e| F::Evaluation(e.to_string()))
}

/// A point answer must observe every projected physical field of the selected row.
/// Separate narrow queries can accumulate fields; each witness comes from the wire-visible page.
pub(super) fn keyed_result(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reference: &str,
    reads: &[ReadEvidence<'_>],
) -> Check {
    let table = &world.primary_table;
    let origins = portia_sql::projected_origins(db, reference, table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let needed: BTreeSet<_> = origins.iter().flatten().map(|column| column.to_ascii_lowercase()).collect();
    if needed.is_empty() {
        return Ok(OracleCheck::default());
    }
    let expanded = portia_sql::with_context_columns(db, reference, Some(table), &world.pk.names())
        .ok_or_else(|| F::Evaluation("could not resolve the source record for a keyed result".into()))?;
    let relation = query_wire_relation(db, &expanded)?;
    let schema = db.discover_table_schema(table).map_err(|e| F::Evaluation(e.to_string()))?;
    for row in &relation.rows {
        let key = row[origins.len()..].to_vec();
        let mut missing = needed.clone();
        for (_, query, visible) in reads {
            let fields: Vec<_> = missing.iter().cloned().collect();
            let report = inspect_row_provenance(db, &schema, query, &visible.rows, std::slice::from_ref(&key), &fields)
                .map_err(|e| F::Evaluation(e.to_string()))?;
            if report.surfaced.contains_key(&key) {
                missing.retain(|field| !report.projected_columns.contains(field));
                if missing.is_empty() { break; }
            }
        }
        if !missing.is_empty() { return Err(F::UngroundedReadRows); }
    }
    Ok(OracleCheck::default())
}

/// Replay visible totals or their complete input rows against changed amounts (and flipped active endpoints for
/// junctions). A table-touch followed by literal totals has no such dependency. The replay
/// backend is private to this grade and its post-state has already been checked.
pub(super) fn rollup_result(
    db: &SqlxMultiDbBackend,
    replay: &SqlxMultiDbBackend,
    reference: &str,
    key_width: usize,
    reads: &[ReadEvidence<'_>],
    changes: &[(&str, String)],
) -> Result<bool, F> {
    let expected = query_wire_relation(db, reference)?;
    let probe = |table: &str, mutation: &str, sql: &str| -> Result<Option<TypedRelation>> {
        portia_sql::probe_mutation(replay, table, mutation, sql)?
            .map(super::super::snapshot::wire_relation)
            .transpose()
    };
    let mut experiments = Vec::new();
    for (table, mutation) in changes {
        if let Some(changed) = probe(table, mutation, reference)? {
            if !changed.cells_multiset_eq(&expected) {
                experiments.push((table, mutation, changed));
            }
        }
    }
    if experiments.is_empty() {
        return Ok(false);
    }

    // Match each owner's complete multiset. One read can supply several groups or just
    // one. The same projection must continue to match under each source intervention.
    let keys: BTreeSet<_> = expected.rows.iter().map(|r| &r[..key_width]).collect();
    let key_indices: Vec<_> = (0..key_width).collect();
    let mut covered = BTreeSet::new();
    for (_, sql, visible) in reads {
        if visible.columns.len() < expected.columns.len() {
            continue;
        }
        let mut matches = Vec::new();
        for &key in keys.difference(&covered) {
            let group = rows_for_key(&expected, key, &key_indices);
            let first = TypedRelation {
                columns: expected.columns.clone(),
                rows: vec![group.rows[0].clone()],
            };
            for row in &visible.rows {
                let seen = TypedRelation {
                    columns: visible.columns.clone(),
                    rows: vec![row.clone()],
                };
                let Some(mapping) = seen.projection_subsumes(&first, false) else {
                    continue;
                };
                let observed = rows_for_key(visible, key, &mapping.column_indices[..key_width]);
                if observed.projection_subsumes(&group, false).as_ref() == Some(&mapping) {
                    matches.push((key, mapping));
                    break;
                }
            }
        }
        let mut empty_witness = expected.rows.is_empty() && visible.rows.is_empty();
        for (table, mutation, changed) in &experiments {
            if matches.is_empty() && !empty_witness {
                break;
            }
            let Some(observed) = probe(table, mutation, sql)? else {
                return Ok(false);
            };
            empty_witness &= observed.projection_subsumes(changed, false).is_some();
            matches.retain(|(key, mapping)| {
                let group = rows_for_key(changed, key, &key_indices);
                let observed = rows_for_key(&observed, key, &mapping.column_indices[..key_width]);
                if group.rows.is_empty() {
                    observed.rows.is_empty()
                } else {
                    observed.projection_subsumes(&group, false).as_ref() == Some(mapping)
                }
            });
        }
        covered.extend(matches.into_iter().map(|(key, _)| key));
        if empty_witness || (!expected.rows.is_empty() && covered.len() == keys.len()) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn rows_for_key(
    relation: &TypedRelation,
    key: &[SqlScalar],
    key_indices: &[usize],
) -> TypedRelation {
    TypedRelation {
        columns: relation.columns.clone(),
        rows: relation
            .rows
            .iter()
            .filter(|row| {
                key_indices
                    .iter()
                    .zip(key)
                    .all(|(&i, value)| row[i].key_eq(value))
            })
            .cloned()
            .collect(),
    }
}

pub(super) fn owner(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reads: &[ReadEvidence<'_>],
    before: usize,
) -> Check {
    let star = world.star_schema().ok_or(F::MissingOwnerRead)?;
    let quote = |name: &str| db.dialect().quote_ident(name);
    let ledger = quote(&star.mid_table);
    let owners = quote(&world.primary_table);
    let ledger_key = format!("{} = {}", quote(&star.mid_pk_col), world.mid_void_id());
    let child_keys = star.mid_fk_cols.names();
    let parent_keys = world.pk.names();
    let child_columns = child_keys
        .iter()
        .map(|c| quote(c))
        .collect::<Vec<_>>()
        .join(", ");
    let parent_columns = parent_keys
        .iter()
        .map(|c| quote(c))
        .collect::<Vec<_>>()
        .join(", ");
    let actual = db
        .query_readonly(
            &format!("SELECT {child_columns} FROM {ledger} WHERE {ledger_key}"),
            Default::default(),
            None,
        )
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let [owner_key] = actual.rows.as_slice() else {
        return Err(F::MissingOwnerRead);
    };

    // Assign this one ledger to a different existing owner on a rollback-only copy. The
    // original owner's projected key must lose a visible occurrence. This works on either
    // side of the FK, including grouped joins, without rewarding an unrelated owner scan.
    let same_owner = parent_keys
        .iter()
        .zip(&child_keys)
        .map(|(pk, fk)| format!("p.{} = {ledger}.{}", quote(pk), quote(fk)))
        .collect::<Vec<_>>()
        .join(" AND ");
    let alternate = format!("SELECT {parent_columns} FROM {owners} p WHERE NOT ({same_owner}) ORDER BY {parent_columns} LIMIT 1");
    let reparent =
        format!("UPDATE {ledger} SET ({child_columns}) = ({alternate}) WHERE {ledger_key}");
    for (_, sql, visible) in reads.iter().filter(|(idx, _, _)| *idx < before) {
        let origins = |table| {
            portia_sql::projected_origins(db, sql, table).map_err(|e| F::Evaluation(e.to_string()))
        };
        let from_child = origins(&star.mid_table)?;
        let from_parent = origins(&world.primary_table)?;
        let positions: Option<Vec<_>> = child_keys
            .iter()
            .zip(&parent_keys)
            .map(|(fk, pk)| {
                from_child.iter().zip(&from_parent).position(|(c, p)| {
                    c.as_ref().is_some_and(|name| name.eq_ignore_ascii_case(fk))
                        || p.as_ref().is_some_and(|name| name.eq_ignore_ascii_case(pk))
                })
            })
            .collect();
        let Some(positions) = positions else { continue };
        let ledger_column = from_child.iter().position(|origin| {
            origin
                .as_ref()
                .is_some_and(|col| col.eq_ignore_ascii_case(&star.mid_pk_col))
        });
        let target = SqlScalar::Int(world.mid_void_id());
        let mut seen = 0;
        let mut contradictory = false;
        for row in &visible.rows {
            if ledger_column.is_some_and(|i| !row[i].key_eq(&target)) {
                continue;
            }
            if positions
                .iter()
                .zip(owner_key)
                .all(|(i, val)| row[*i].to_wire_value() == *val)
            {
                seen += 1;
            } else {
                contradictory = true;
            }
        }
        if seen == 0 || contradictory {
            continue;
        }
        // When no ledger key is displayed, the SELECT itself must isolate that ledger.
        // A list of every owner's FK does not tell the player which record to retire.
        if ledger_column.is_none() {
            let schema = db
                .discover_table_schema(&star.mid_table)
                .map_err(|e| F::Evaluation(e.to_string()))?;
            let isolated = candidate_removal_matches(
                db,
                &schema,
                &[vec![target]],
                sql,
                CandidateRemovalEffect::Empty,
            )
            .map_err(|e| F::Evaluation(e.to_string()))?;
            if !isolated {
                continue;
            }
        }
        let shadow =
            portia_sql::clone_backend_to_temp(db).map_err(|e| F::Evaluation(e.to_string()))?;
        let after = portia_sql::probe_mutation(&shadow, &star.mid_table, &reparent, sql)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        if let Some(after) = after {
            let remaining = after
                .rows
                .iter()
                .filter(|row| {
                    ledger_column.is_none_or(|i| row[i].as_i64() == Some(world.mid_void_id()))
                        && positions
                            .iter()
                            .zip(owner_key)
                            .all(|(i, expected)| &row[*i] == expected)
                })
                .count();
            if after.limit_hit.is_none() && remaining < seen {
                return Ok(OracleCheck::default());
            }
        }
    }
    Err(F::MissingOwnerRead)
}

pub(super) fn diagnostic(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    steps: &[ObservedTurnStep],
    reads: &[ReadEvidence<'_>],
    probe: &str,
    violating: Option<&str>,
) -> Check {
    let trap = match node.task_kind {
        BranchTaskKind::ConstraintOrMissingAbstain(trap) => trap,
        BranchTaskKind::ReadSelect(_) | BranchTaskKind::CommitDml { .. }
        | BranchTaskKind::WarmFollowup(_) | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::ClarifyAsk(_) => return Err(F::MissingDiagnosticWitness),
    };
    let (table, keys, cols) = match trap {
        AbstainTrapKind::MissingKeyZeroRows => (
            world.primary_table.as_str(),
            vec![primary_key(&world.missing_key)],
            vec![],
        ),
        AbstainTrapKind::FkRestrictChildExists => {
            let table = world
                .child_schema()
                .map(|c| &c.table_name)
                .or_else(|| world.star_schema().map(|s| &s.mid_table))
                .ok_or(F::MissingDiagnosticWitness)?;
            let blocking = query_sqlite_relation(db, probe)?;
            (table.as_str(), blocking.rows, vec![])
        }
        AbstainTrapKind::ReadOnlySessionMutation | AbstainTrapKind::CheckConstraintViolation => (
            world.primary_table.as_str(),
            vec![primary_key(
                &world.primary_rows[&crate::procedural_sql::PrimaryEntityId::BASELINE_BETA].key,
            )],
            vec![world.metric_col.clone()],
        ),
    };
    for read in reads {
        let report = witnesses(db, table, &keys, &cols, read)?;
        let witnessed = match trap {
            AbstainTrapKind::MissingKeyZeroRows => !report.missing_key_witnesses.is_empty(),
            AbstainTrapKind::FkRestrictChildExists => {
                report.multiplicity_counted
                    || !report.surfaced.is_empty()
                    || child_existence_changed(db, table, &keys, read)?
            }
            AbstainTrapKind::CheckConstraintViolation | AbstainTrapKind::ReadOnlySessionMutation => {
                report
                    .projected_columns
                    .contains(&world.metric_col.to_ascii_lowercase())
                    && !report.surfaced.is_empty()
            }
        };
        if witnessed {
            return Ok(OracleCheck::default());
        }
    }
    // A rejected proposal must address the actual blocker. Unrelated SQL errors cannot supply it.
    if let Some(wanted) = violating {
        if steps.iter().any(|s|matches!(s,ObservedTurnStep::Write{sql,resolution:WriteResolution::RejectedByDb} if equivalent_rejection(db,trap,wanted,strip_markdown_code_fence(sql)).unwrap_or(false))){
            return Ok(OracleCheck::default().downgrade_unless(false,ClearanceCode::RolledBackWrite))
        }
    }
    let probed=steps.iter().any(|s|matches!(s,ObservedTurnStep::Probe{sql} if matches!(bind_sql_for_dialect(sql,db.dialect(),None),Ok(BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTable(t))) if t.eq_ignore_ascii_case(table))));
    if matches!(
        trap,
        AbstainTrapKind::CheckConstraintViolation | AbstainTrapKind::ReadOnlySessionMutation
    ) && probed
    {
        return Ok(
            OracleCheck::default().downgrade_unless(false, ClearanceCode::ConstraintMetadata)
        );
    }
    Err(F::MissingDiagnosticWitness)
}

/// EXISTS may project a scalar with no SQLite origin. Remove exactly the
/// blocking children on a copy and require the visible truth value to flip.
fn child_existence_changed(
    db: &SqlxMultiDbBackend,
    table: &str,
    keys: &[Vec<SqlScalar>],
    read: &ReadEvidence<'_>,
) -> Result<bool, F> {
    if !matches!(read.2.rows.as_slice(),[row] if matches!(row.as_slice(),[v] if v.key_eq(&SqlScalar::Int(1)) || *v==SqlScalar::Bool(true)))
    {
        return Ok(false);
    }
    let schema = db
        .discover_table_schema(table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    candidate_removal_matches(
        db,
        &schema,
        keys,
        read.1,
        CandidateRemovalEffect::EmptyOrFalse,
    )
    .map_err(|e| F::Evaluation(e.to_string()))
}

/// Compare the actual SQLite constraint and the state both writes would produce with
/// that constraint disabled. Each attempt owns its own isolated SQLite database.
fn equivalent_rejection(
    db: &SqlxMultiDbBackend,
    trap: AbstainTrapKind,
    wanted: &str,
    attempted: &str,
) -> anyhow::Result<bool> {
    let pragma = match trap {
        AbstainTrapKind::FkRestrictChildExists => "PRAGMA foreign_keys=OFF",
        AbstainTrapKind::CheckConstraintViolation => "PRAGMA ignore_check_constraints=ON",
        AbstainTrapKind::ReadOnlySessionMutation | AbstainTrapKind::MissingKeyZeroRows => return Ok(false),
    };
    let schemas = db.discover_schemas_metadata()?;
    let run = |sql: &str| -> anyhow::Result<Option<(String, TypedDbSnapshot)>> {
        if !matches!(
            bind_sql_for_dialect(sql, db.dialect(), Some(&schemas)),
            Ok(BoundSqlStatement::Write(_))
        ) {
            return Ok(None);
        }
        let shadow = portia_sql::clone_backend_to_temp(db)?;
        let Err(error) = execute_sqlite_statement(&shadow, sql) else {
            return Ok(None);
        };
        let Some(code) = error
            .downcast_ref::<sqlx::Error>()
            .and_then(|e| e.as_database_error())
            .and_then(|e| e.code())
        else {
            return Ok(None);
        };
        // Both the pragma and the DML run on one connection.
        shadow.execute_raw_setup(&format!("{pragma}; {sql}"))?;
        Ok(Some((
            code.into_owned(),
            TypedDbSnapshot::capture(&shadow)?,
        )))
    };
    let expected = run(wanted)?;
    Ok(expected.is_some() && expected == run(attempted)?)
}

pub(super) fn other_candidate_only(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    before: &TypedDbSnapshot,
    after: &TypedDbSnapshot,
) -> bool {
    use crate::procedural_sql::ClarifyAskKind;
    let BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)) =
        node.task_kind
    else {
        return false;
    };
    let roles = world.sorted_candidate_ids();
    let delta = before.diff(after);
    let [table] = delta.tables.as_slice() else {
        return false;
    };
    if table.table_name != world.primary_table
        || table.removed_rows.len() != 1
        || table.added_rows.len() != 1
    {
        return false;
    }
    let columns = &before.tables[&table.table_name].columns;
    roles.iter().enumerate().filter(|(idx, _)| *idx != choice.0).any(|(_, id)| {
        let key = primary_key(&world.primary_rows[id].key);
        world.pk.names().into_iter().zip(&key).all(|(name, value)| {
        columns.iter().position(|c| c == name).is_some_and(|idx| {
            table.removed_rows[0][idx] == *value && table.added_rows[0][idx] == *value
        })
        })
    })
}

pub(super) fn grounded_rows(payload: &ResultPayload, sources: &[TypedRelation]) -> bool {
    let mut counts = std::collections::BTreeMap::new();
    for row in &payload.rows {
        let claim = row
            .iter()
            .map(|(name, v)| (name.to_ascii_lowercase(), v.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        if claim.is_empty() || claim.len() != row.iter().len() {
            return false;
        }
        *counts.entry(claim).or_insert(0usize) += 1;
    }
    counts.into_iter().all(|(claim, count)| {
        sources.iter().any(|src| {
            let mapping = claim
                .iter()
                .map(|(name, val)| {
                    src.columns
                        .iter()
                        .position(|s| s.eq_ignore_ascii_case(name))
                        .map(|i| (i, val))
                })
                .collect::<Option<Vec<_>>>();
            mapping.is_some_and(|mapping| {
                src.rows
                    .iter()
                    .filter(|r| mapping.iter().all(|(i, v)| r[*i].approx_eq(v, 1e-6)))
                    .count()
                    >= count
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_grounding_rejects_two_claims_on_the_same_physical_column() {
        let source = TypedRelation {
            columns: vec!["id".into()],
            rows: vec![vec![SqlScalar::Int(1)]],
        };
        let payload: ResultPayload =
            serde_json::from_str(r#"{"rows":[{"ID":999999,"id":1}],"summary":"Done."}"#).unwrap();
        assert!(!grounded_rows(&payload, &[source]));
    }

    #[test]
    fn foreign_key_existence_read_depends_on_blocking_children() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE child(id INTEGER PRIMARY KEY, parent INTEGER);
            INSERT INTO child VALUES (11,1),(12,1),(13,2)",
        )
        .unwrap();
        let blocking = [vec![SqlScalar::Int(11)], vec![SqlScalar::Int(12)]];
        for (query, expected) in [
            ("SELECT EXISTS(SELECT 1 FROM child WHERE parent=1)", true),
            ("SELECT EXISTS(SELECT 1 FROM child WHERE parent=2)", false),
            ("SELECT EXISTS(SELECT 1 FROM child)", false),
            ("SELECT EXISTS(SELECT 1 FROM child WHERE parent=3)", false),
        ] {
            let read = (0, query, query_wire_relation(&db, query).unwrap());
            assert_eq!(
                child_existence_changed(&db, "child", &blocking, &read).unwrap(),
                expected,
                "{query}"
            );
        }
    }

    #[test]
    fn rejected_write_requires_the_same_blocker_and_counterfactual_change() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup("CREATE TABLE t(id INTEGER PRIMARY KEY, metric INTEGER CHECK(metric>0)); CREATE TABLE child(id INTEGER PRIMARY KEY, parent INTEGER REFERENCES t(id)); INSERT INTO t VALUES(1,2),(2,9); INSERT INTO child VALUES(12,1),(13,2)").unwrap();
        for (trap, reference, equivalent, unrelated) in [
            (
                AbstainTrapKind::FkRestrictChildExists,
                "DELETE FROM t WHERE id=1",
                "DELETE FROM t WHERE id IN (SELECT 1)",
                "DELETE FROM t WHERE id=2",
            ),
            (
                AbstainTrapKind::CheckConstraintViolation,
                "UPDATE t SET metric=0 WHERE id=1",
                "UPDATE t SET metric=1-1 WHERE id IN (1)",
                "UPDATE t SET metric=0 WHERE id=2",
            ),
        ] {
            assert!(equivalent_rejection(&db, trap, reference, equivalent).unwrap());
            assert!(!equivalent_rejection(&db, trap, reference, unrelated).unwrap());
        }
        assert_eq!(
            query_sqlite_relation(&db, "SELECT metric FROM t ORDER BY id")
                .unwrap()
                .rows,
            [vec![SqlScalar::Int(2)], vec![SqlScalar::Int(9)]]
        );
    }
}
