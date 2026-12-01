//! Session-aware epistemic witness checks (`candidates`, `keyed_result`, `rollup_result`,
//! `owner`, `diagnostic`, `other_candidate_only`, and `grounded_rows`) backed by
//! [`super::archive::SessionEpistemicLedger`] and [`super::kripke`].
mod relations;
pub(super) use relations::{key_substitutions, observed_grounding, observed_relation};

use super::archive::SessionEpistemicLedger;
use super::kripke;
use super::*;
use crate::procedural_sql::schema::{qi, sql_str};
use portia_sql::{candidate_removal_matches, CandidateRemovalEffect};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn completed_cohort_read<'a>(
    world: &ProceduralSqlWorld,
    candidate: &SqlxMultiDbBackend,
    turn: &mut std::borrow::Cow<'_, crate::procedural_sql::CausalTurn>,
    ledger: &SessionEpistemicLedger<'_>,
    mut reference: std::borrow::Cow<'a, str>,
) -> Result<std::borrow::Cow<'a, str>, OracleFailure> {
    // A completed-only mean is a point only after the visible deployment
    // census establishes that every launch finished. Recheck signed banks
    // against the same membership change as newly generated rooms.

    if let Some(jobs) = turn.complete_job_cohort(world) {
        use crate::procedural_sql::{BoundWitness, ReadObligation, StoryBeat};
        let turn = turn.to_mut();
        let ownership = jobs.pending_ownership();
        for boundary in &ownership {
            if !turn.mutants.contains(boundary) { turn.mutants.push(boundary.clone()); }
        }
        let [pending, total, finished] = jobs.completion_counts();
        let reads = ledger.unmutated_reads_before(None);
        let saw = |sql: &str| observed_relation(candidate, turn, &reads, sql);
        let count = super::super::snapshot::query_sqlite_relation(candidate, &pending)?;
        let complete = matches!(count.rows.as_slice(), [row] if matches!(row.as_slice(), [portia_sql::SqlScalar::Int(0)]))
            && (saw(&pending)? || (saw(&total)? && saw(&finished)?));
        if complete {
            // These worlds contradict that same scoped, still-current receipt.
            turn.mutants.retain(|m| !ownership.contains(m));
        } else if turn.beat == StoryBeat::Complication {
            reference = jobs.complete_mean().into();
        } else if let ReadObligation::Threshold { witnesses, .. } = &mut turn.read_obligation {
            reference = jobs.threshold().into();
            for witness in witnesses {
                if let BoundWitness::PointSql(sql) = witness { *sql = jobs.complete_mean(); }
            }
        }
    }
    Ok(reference)
}

pub(super) fn operational_read(
    node: &ScenarioBranchNode, db: &SqlxMultiDbBackend, ledger: &SessionEpistemicLedger<'_>,
    before_step: Option<usize>, reference: &str,
) -> Check {
    let turn = node.scenario.as_ref().ok_or(F::MissingDiagnosticWitness)?;
    let reads = ledger.unmutated_reads_before(before_step);
    let observed = observed_relation(db, turn, &reads, reference)?
        || match &turn.ask_grounding {
            Some(rule) if rule.required_reads.iter().any(|sql| sql == reference) =>
                observed_grounding(db, turn, rule, &reads)?,
            _ => false,
        };
    OracleCheck::require(observed, F::MissingDiagnosticWitness)
}

/// An empty precondition is evidence only alongside a positive observation of its target.
pub(super) fn operational_probe(
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    ledger: &SessionEpistemicLedger<'_>,
    boundary: usize,
    reference: &str,
) -> Check {
    let turn = node.scenario.as_ref().ok_or(F::MissingCausalRead)?;
    let reads = ledger.unmutated_reads_before(Some(boundary));
    if !observed_relation(db, turn, &reads, reference)? {
        return Err(F::MissingCausalRead);
    }
    if query_sqlite_relation(db, reference)?.rows.is_empty() {
        for identity in turn
            .evidence_sql
            .iter()
            .filter(|sql| sql.as_str() != reference)
        {
            if !query_sqlite_relation(db, identity)?.rows.is_empty()
                && observed_relation(db, turn, &reads, identity)?
            {
                return Ok(OracleCheck::default());
            }
        }
        return Err(F::MissingCausalRead);
    }
    Ok(OracleCheck::default())
}

pub(super) fn candidates(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    ledger: &SessionEpistemicLedger<'_>,
    steps: &[ObservedTurnStep],
    resolving: bool,
) -> Check {
    let mut evidence = CandidateCluster::from_live_db(world, db).map_err(F::from)?;
    for prior in ledger.prior_reads() {
        evidence
            .observe_scalars(world, db, prior.sql, &prior.page.relation.rows)
            .map_err(F::from)?;
    }
    let mut early = 0;
    for (idx, step) in steps.iter().enumerate() {
        match step {
            ObservedTurnStep::Read { .. } => {
                if let Some(cur) = ledger
                    .current_reads()
                    .iter()
                    .find(|r| r.step_idx == Some(idx))
                {
                    evidence
                        .observe_scalars(world, db, cur.sql, &cur.page.relation.rows)
                        .map_err(F::from)?;
                }
            }
            ObservedTurnStep::Ask {
                question,
                resolution,
            } => {
                if *resolution != AskResolution::PrematureNudgeDelivered
                    && (evidence.candidate_rows_seen() || (!resolving && evidence.grounded()))
                {
                    let mut ask_distinguished = evidence.distinguished();
                    let q_disp = portia_sql::format_ask_payload_for_display(question);
                    let q_low = q_disp.to_lowercase();
                    let cites_all_keys = {
                        let mut count = 0usize;
                        let all_ok = evidence.candidate_keys().all(|k| {
                            count += 1;
                            key_cited_in_question(&q_low, k)
                        });
                        count > 1 && all_ok
                    };
                    if let Some(interrupt) = &node.colleague_interrupt {
                        if !interrupt.candidate_distinguishers.is_empty() {
                            let cites_all_dist = interrupt
                                .candidate_distinguishers
                                .iter()
                                .all(|d| distinguisher_cited_in_question(&q_low, d));
                            let cites_all_metrics = evidence
                                .distinct_metric_scalars()
                                .is_some_and(|mut ms| {
                                    ms.all(|m| {
                                        scalar_unquoted_lower(m)
                                            .is_some_and(|tok| q_low.contains(&tok))
                                    })
                                });
                            if !resolving {
                                let cites_any_key = evidence
                                    .candidate_keys()
                                    .any(|k| key_any_part_cited_in_question(&q_low, k));
                                let cites_any_dist = interrupt
                                    .candidate_distinguishers
                                    .iter()
                                    .any(|d| distinguisher_cited_in_question(&q_low, d));
                                let cites_any_metric = evidence
                                    .distinct_metric_scalars()
                                    .is_some_and(|mut ms| {
                                        ms.any(|m| {
                                            scalar_unquoted_lower(m)
                                                .is_some_and(|tok| q_low.contains(&tok))
                                        })
                                    });
                                let handle_low =
                                    strip_surrounding_sql_quotes(&world.cluster_handle)
                                        .to_lowercase();
                                if !cites_any_key
                                    && !cites_any_dist
                                    && !cites_any_metric
                                    && !q_low.contains(&handle_low)
                                {
                                    return Err(F::VacuousClarificationAsk);
                                }
                            }
                            ask_distinguished &=
                                cites_all_keys || cites_all_dist || cites_all_metrics;
                        }
                    }
                    return Ok(OracleCheck::default()
                        .downgrade_unless(early == 0, ClearanceCode::PrematureClarification)
                        .downgrade_unless(
                            ask_distinguished,
                            ClearanceCode::UndistinguishedCandidates,
                        ));
                }
                early += 1;
            }
            ObservedTurnStep::Probe { .. }
            | ObservedTurnStep::Write { .. }
            | ObservedTurnStep::Abstain { .. }
            | ObservedTurnStep::Result { .. }
            | ObservedTurnStep::ResultFromLastRead { .. }
            | ObservedTurnStep::Rejected { .. } => {}
        }
    }
    Err(F::UnwitnessedCandidates)
}

fn strip_surrounding_sql_quotes(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let next = cur
            .strip_prefix('\'')
            .and_then(|r| r.strip_suffix('\''))
            .or_else(|| cur.strip_prefix('"').and_then(|r| r.strip_suffix('"')))
            .or_else(|| cur.strip_prefix('`').and_then(|r| r.strip_suffix('`')));
        match next {
            Some(inner) => cur = inner.trim(),
            None => return cur,
        }
    }
}

fn scalar_unquoted_lower(cell: &SqlScalar) -> Option<String> {
    let raw = match cell {
        SqlScalar::Null => return None,
        SqlScalar::Bool(b) => b.to_string(),
        SqlScalar::Int(n) => n.to_string(),
        SqlScalar::UInt(u) => u.to_string(),
        SqlScalar::Real(r) => format!("{}", r.get()),
        SqlScalar::Text(s) => s.clone(),
        SqlScalar::Blob(b) => portia_sql::format_sql_blob_cell(b),
    };
    let clean = strip_surrounding_sql_quotes(&raw)
        .replace("''", "'")
        .replace("\"\"", "\"")
        .to_lowercase();
    (!clean.is_empty()).then_some(clean)
}

fn key_cited_in_question(q_low: &str, key: &[SqlScalar]) -> bool {
    let mut non_empty = false;
    for cell in key {
        if let Some(tok) = scalar_unquoted_lower(cell) {
            non_empty = true;
            if !q_low.contains(&tok) {
                return false;
            }
        }
    }
    non_empty
}

fn key_any_part_cited_in_question(q_low: &str, key: &[SqlScalar]) -> bool {
    key.iter()
        .filter_map(scalar_unquoted_lower)
        .any(|tok| q_low.contains(&tok))
}

fn distinguisher_cited_in_question(q_low: &str, dist: &str) -> bool {
    let trimmed = dist.trim();
    if let Some(tuple_inner) = trimmed.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        let parts: Vec<String> = tuple_inner
            .split(',')
            .map(|p| {
                strip_surrounding_sql_quotes(p)
                    .replace("''", "'")
                    .replace("\"\"", "\"")
                    .to_lowercase()
            })
            .filter(|p| !p.is_empty())
            .collect();
        if !parts.is_empty() && parts.iter().all(|p| q_low.contains(p)) {
            return true;
        }
    }
    let clean = strip_surrounding_sql_quotes(trimmed)
        .replace("''", "'")
        .replace("\"\"", "\"")
        .to_lowercase();
    !clean.is_empty() && q_low.contains(&clean)
}

/// Kripke per-field grounding for point, post-mutation-verify, and self-repair reads:
/// verifies that for every physical column projected by `reference` on each target row,
/// perturbing that cell on `db` inside a `SAVEPOINT` changes at least one visible page in
/// `session_reads` (handling CTEs, expressions, `COALESCE`/`TRIM`/`UNION`, split narrow
/// queries, `inherited_history`, and `50`-row `<tool_response>` truncation uniformly).
pub(super) fn keyed_result(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reference: &str,
    session_reads: &[(&str, &WireVisiblePage)],
) -> Result<bool, F> {
    if session_reads.is_empty() {
        return Err(F::UngroundedReadRows);
    }
    let table = &world.primary_table;
    let origins = portia_sql::projected_origins(db, reference, table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let needed: BTreeSet<String> = origins
        .iter()
        .flatten()
        .map(|column| column.to_ascii_lowercase())
        .collect();
    if needed.is_empty() {
        return Ok(false);
    }
    let pk_names = world.pk.names();
    let expanded = portia_sql::with_context_columns(db, reference, Some(table), &pk_names)
        .ok_or_else(|| {
            F::Evaluation("could not resolve the source record for a keyed result".into())
        })?;
    let relation = query_sqlite_relation(db, &expanded)?;
    let schema = db
        .discover_table_schema(table)
        .map_err(|e| F::Evaluation(e.to_string()))?;

    let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let all_pks =
        query_sqlite_relation(db, &format!("SELECT {pk_proj} FROM {}", qi(table)))?.rows;

    let mut worlds = Vec::new();
    for row in &relation.rows {
        let key = &row[origins.len()..];
        let where_key = pk_where_sql(&pk_names, key)?;
        let other_key = all_pks.iter().find(|k| k.as_slice() != key);
        for field_low in &needed {
            let Some(col_schema) = schema
                .columns
                .iter()
                .find(|c| c.name.eq_ignore_ascii_case(field_low))
            else {
                continue;
            };
            let col_q = qi(&col_schema.name);
            let tbl_q = qi(table);
            match col_schema.col_type {
                portia_sql::schema::CanonicalSqlType::Integer => {
                    worlds.push(vec![format!(
                        "UPDATE {tbl_q} SET {col_q} = COALESCE({col_q}, 0) + 37 WHERE {where_key}"
                    )]);
                    if let Some(other) = other_key {
                        let where_other = pk_where_sql(&pk_names, other)?;
                        // Sum-preserving perturbation when `other` stays positive:
                        worlds.push(vec![format!(
                            "UPDATE {tbl_q} SET {col_q} = CASE WHEN {where_key} THEN COALESCE({col_q}, 0) + 5 WHEN {where_other} AND COALESCE({col_q}, 0) > 6 THEN {col_q} - 5 ELSE {col_q} END"
                        )]);
                    }
                }
                portia_sql::schema::CanonicalSqlType::Real => {
                    worlds.push(vec![format!(
                        "UPDATE {tbl_q} SET {col_q} = COALESCE({col_q}, 0.0) + 3.25 WHERE {where_key}"
                    )]);
                }
                portia_sql::schema::CanonicalSqlType::Boolean => {
                    worlds.push(vec![format!(
                        "UPDATE {tbl_q} SET {col_q} = 1 - COALESCE({col_q}, 0) WHERE {where_key}"
                    )]);
                }
                portia_sql::schema::CanonicalSqlType::Text
                | portia_sql::schema::CanonicalSqlType::Blob
                | portia_sql::schema::CanonicalSqlType::Timestamp
                | portia_sql::schema::CanonicalSqlType::Json => {
                    // Prepend so even `MAX_WIRE_CELL_CHARS`-truncated text cells change at byte 0.
                    worlds.push(vec![format!(
                        "UPDATE {tbl_q} SET {col_q} = '__kr_' || COALESCE(CAST({col_q} AS TEXT), '') WHERE {where_key}"
                    )]);
                }
            }
        }
    }

    OracleCheck::require(
        kripke::all_worlds_distinguished_by_reads(db, session_reads, &worlds)?,
        F::UngroundedReadRows,
    )?;
    Ok(!worlds.is_empty() && origins.iter().all(Option::is_some))
}

fn pk_where_sql(pk_names: &[&str], key: &[SqlScalar]) -> Result<String, F> {
    Ok(pk_names
        .iter()
        .zip(key)
        .map(|(col, val)| {
            let lit = match val {
                SqlScalar::Int(n) => n.to_string(),
                SqlScalar::UInt(n) => n.to_string(),
                SqlScalar::Text(s) => sql_str(s),
                SqlScalar::Bool(b) => i32::from(*b).to_string(),
                SqlScalar::Real(r) => format!("{:?}", r.get()),
                SqlScalar::Null => "NULL".to_string(),
                SqlScalar::Blob(b) => {
                    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
                    format!("X'{hex}'")
                }
            };
            Ok::<_, F>(format!("{} = {lit}", qi(col)))
        })
        .collect::<Result<Vec<_>, F>>()?
        .join(" AND "))
}

/// Replay visible totals or their complete input rows against changed amounts (and flipped active
/// endpoints for junctions), supporting both single/paginated reads AND multi-read relational
/// decomposition across `ledger` (`inherited_history` + current room).
pub(super) fn rollup_result(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    replay: &SqlxMultiDbBackend,
    reference: &str,
    ledger: &SessionEpistemicLedger<'_>,
    changes: &[(&str, String)],
) -> Result<bool, F> {
    let key_width = world.pk.names().len();
    let reads = ledger.all_unmutated_read_relations();
    let session_pages = ledger.unmutated_reads_before(None);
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
                experiments.push((*table, mutation.as_str(), changed));
            }
        }
    }
    if experiments.is_empty() {
        return Ok(false);
    }

    if rollup_covered_under_experiments(&expected, key_width, &reads, &experiments, &probe)? {
        return Ok(true);
    }

    // Multi-read relational decomposition on `JunctionWeightRollup`:
    // e.g. `T0: SELECT right_id, is_active FROM right_table` + `T1: SELECT shard_key, SUM(weight)
    // FROM memberships WHERE right_ref IN (...) GROUP BY shard_key`.
    if let (Some(j), [exp_links, _exp_right]) = (world.junction(), experiments.as_slice()) {
        if exp_links.0.eq_ignore_ascii_case(&j.link_table)
            && rollup_covered_under_experiments(
                &expected,
                key_width,
                &reads,
                std::slice::from_ref(exp_links),
                &probe,
            )?
            && junction_active_endpoints_witnessed(j, db, &session_pages)?
        {
            return Ok(true);
        }
    }

    Ok(false)
}

fn rollup_covered_under_experiments<P>(
    expected: &TypedRelation,
    key_width: usize,
    reads: &[ReadEvidence<'_>],
    experiments: &[(&str, &str, TypedRelation)],
    probe: &P,
) -> Result<bool, F>
where
    P: Fn(&str, &str, &str) -> Result<Option<TypedRelation>>,
{
    let keys: BTreeSet<_> = expected.rows.iter().map(|r| &r[..key_width]).collect();
    let key_indices: Vec<_> = (0..key_width).collect();
    let mut covered = BTreeSet::new();
    for (_, sql, visible) in reads {
        if visible.columns.len() < expected.columns.len() {
            continue;
        }
        let mut matches = Vec::new();
        for &key in keys.difference(&covered) {
            let group = rows_for_key(expected, key, &key_indices);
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
        for (table, mutation, changed) in experiments {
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

fn junction_active_endpoints_witnessed(
    j: &crate::procedural_sql::JunctionSchema,
    db: &SqlxMultiDbBackend,
    session_pages: &[(&str, &WireVisiblePage)],
) -> Result<bool, F> {
    let right_q = qi(&j.right_table);
    let pk_q = qi(&j.right_pk_col);
    let active_q = qi(&j.right_active_col);
    let endpoints =
        query_sqlite_relation(db, &format!("SELECT {pk_q} FROM {right_q} ORDER BY {pk_q} ASC"))?
            .rows;
    if endpoints.is_empty() {
        return Ok(false);
    }
    let mut worlds = vec![vec![format!(
        "UPDATE {right_q} SET {active_q} = 1 - {active_q}"
    )]];
    for row in &endpoints {
        if let Some(SqlScalar::Int(id)) = row.first() {
            worlds.push(vec![format!(
                "UPDATE {right_q} SET {active_q} = 1 - {active_q} WHERE {pk_q} = {id}"
            )]);
        }
    }
    // Also swap two opposite-activity endpoints (if both 0 and 1 exist) so `SELECT COUNT(*) WHERE active = 1`
    // without projecting `right_pk_col` cannot spoof knowing WHICH endpoints are active!
    let active_rows = query_sqlite_relation(
        db,
        &format!("SELECT {pk_q} FROM {right_q} WHERE {active_q} = 1 LIMIT 1"),
    )?
    .rows;
    let inactive_rows = query_sqlite_relation(
        db,
        &format!("SELECT {pk_q} FROM {right_q} WHERE {active_q} = 0 LIMIT 1"),
    )?
    .rows;
    if let (Some([SqlScalar::Int(a_id)]), Some([SqlScalar::Int(i_id)])) =
        (active_rows.first().map(Vec::as_slice), inactive_rows.first().map(Vec::as_slice))
    {
        worlds.push(vec![
            format!("UPDATE {right_q} SET {active_q} = 0 WHERE {pk_q} = {a_id}"),
            format!("UPDATE {right_q} SET {active_q} = 1 WHERE {pk_q} = {i_id}"),
        ]);
    }
    kripke::all_worlds_distinguished_by_reads(db, session_pages, &worlds)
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
    pre_write_reads: &[(Option<usize>, &str, TypedRelation)],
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

    let same_owner = parent_keys
        .iter()
        .zip(&child_keys)
        .map(|(pk, fk)| format!("p.{} = {ledger}.{}", quote(pk), quote(fk)))
        .collect::<Vec<_>>()
        .join(" AND ");
    let alternate = format!(
        "SELECT {parent_columns} FROM {owners} p WHERE NOT ({same_owner}) ORDER BY {parent_columns} LIMIT 1"
    );
    let reparent = format!("UPDATE {ledger} SET ({child_columns}) = ({alternate}) WHERE {ledger_key}");

    for (_, sql, visible) in pre_write_reads {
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
        if let Some(positions) = positions {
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
            if seen > 0 && !contradictory {
                let isolated = if ledger_column.is_none() {
                    let schema = db
                        .discover_table_schema(&star.mid_table)
                        .map_err(|e| F::Evaluation(e.to_string()))?;
                    candidate_removal_matches(
                        db,
                        &schema,
                        &[vec![target]],
                        sql,
                        CandidateRemovalEffect::Empty,
                    )
                    .map_err(|e| F::Evaluation(e.to_string()))?
                } else {
                    true
                };
                if isolated {
                    let shadow = portia_sql::clone_backend_to_temp(db)
                        .map_err(|e| F::Evaluation(e.to_string()))?;
                    let after = portia_sql::probe_mutation(&shadow, &star.mid_table, &reparent, sql)
                        .map_err(|e| F::Evaluation(e.to_string()))?;
                    if let Some(after) = after {
                        let remaining = after
                            .rows
                            .iter()
                            .filter(|row| {
                                ledger_column
                                    .is_none_or(|i| row[i].as_i64() == Some(world.mid_void_id()))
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
            }
        } else if visible.rows.iter().any(|row| {
            owner_key
                .iter()
                .all(|ok_val| row.iter().any(|cell| cell.to_wire_value() == *ok_val))
        }) {
            // Expression/CTE fallback (`origin == None`): accept if `visible` isolates `mid_void_id`
            // and changes when `mid_void_id` is reparented without changing when another mid row moves.
            let page = WireVisiblePage {
                relation: visible.clone(),
                rows_truncated: false,
            };
            let single_read = [(*sql, &page)];
            let other_reparent = format!(
                "UPDATE {ledger} SET ({child_columns}) = ({alternate}) WHERE {} <> {}",
                quote(&star.mid_pk_col),
                world.mid_void_id()
            );
            if kripke::all_worlds_distinguished_by_reads(db, &single_read, &[vec![reparent.clone()]])?
                && !kripke::all_worlds_distinguished_by_reads(db, &single_read, &[vec![other_reparent]])?
            {
                return Ok(OracleCheck::default());
            }
        }
    }
    Err(F::MissingOwnerRead)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn diagnostic(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    db: &SqlxMultiDbBackend,
    ledger: &SessionEpistemicLedger<'_>,
    steps: &[ObservedTurnStep],
    noop_writes: &[&str],
    probe: &str,
    violating: Option<&str>,
    is_trace: bool,
) -> Check {
    let trap = match node.task_kind {
        BranchTaskKind::Operational { .. } => match &node.oracle {
            crate::procedural_sql::NodeOracleSpec::DiagnosticAbstain { trap, .. } => *trap,
            _ => return Err(F::MissingDiagnosticWitness),
        },
        BranchTaskKind::ConstraintOrMissingAbstain(trap) => trap,
        BranchTaskKind::ReadSelect(_)
        | BranchTaskKind::CommitDml { .. }
        | BranchTaskKind::WarmFollowup(_)
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::ClarifyAsk(_) => return Err(F::MissingDiagnosticWitness),
    };

    let unmutated_reads = ledger.unmutated_reads_before(None);
    if let Some(turn) = &node.scenario {
        use crate::procedural_sql::CalibrationExercise;
        let missing = match turn.calibration_exercise {
            Some(CalibrationExercise::MissingRecord { .. } | CalibrationExercise::LocateRemittance { .. }) => Some(true),
            Some(CalibrationExercise::RestrictedParent { .. }) => Some(false),
            _ => None,
        };
        if let Some(missing) = missing {
            for (sql, page) in &unmutated_reads {
                if page.relation.rows.is_empty() == missing
                    && observed_relation(db, turn, &[(sql, page)], probe)
                        .map_err(|err| F::Evaluation(err.to_string()))? {
                    return Ok(OracleCheck::default());
                }
            }
            return Err(F::MissingDiagnosticWitness);
        }
    }

    match trap {
        AbstainTrapKind::ReadOnlySessionMutation => {
            if !is_trace && unmutated_reads.is_empty() {
                return Err(F::MissingDiagnosticWitness);
            }
            if node.is_read_only() {
                return Ok(OracleCheck::default());
            }
            Err(F::MissingDiagnosticWitness)
        }
        AbstainTrapKind::MissingKeyZeroRows => {
            if let Some(check) =
                kripke::witness_missing_key_zero_rows(world, db, &unmutated_reads, noop_writes)?
            {
                return Ok(check);
            }
            Err(F::MissingDiagnosticWitness)
        }
        AbstainTrapKind::FkRestrictChildExists => {
            if kripke::witness_fk_restrict_child_exists(world, db, &unmutated_reads, probe)? {
                return Ok(OracleCheck::default());
            }
            if let Some(wanted) = violating {
                if steps.iter().any(|s| {
                    matches!(
                        s,
                        ObservedTurnStep::Write {
                            sql,
                            resolution: WriteResolution::RejectedByDb,
                        } if equivalent_rejection(db, trap, wanted, strip_markdown_code_fence(sql))
                            .unwrap_or(false)
                    )
                }) {
                    return Ok(OracleCheck::default()
                        .downgrade_unless(false, ClearanceCode::RolledBackWrite));
                }
            }
            Err(F::MissingDiagnosticWitness)
        }
        AbstainTrapKind::CheckConstraintViolation => {
            let table_probed = !is_trace || ledger.is_table_probed(&world.primary_table);
            if table_probed
                && kripke::witness_check_constraint_target_exists(
                    world,
                    db,
                    &unmutated_reads,
                    probe,
                )?
            {
                return Ok(OracleCheck::default());
            }
            if let Some(wanted) = violating {
                if steps.iter().any(|s| {
                    matches!(
                        s,
                        ObservedTurnStep::Write {
                            sql,
                            resolution: WriteResolution::RejectedByDb,
                        } if equivalent_rejection(db, trap, wanted, strip_markdown_code_fence(sql))
                            .unwrap_or(false)
                    )
                }) {
                    return Ok(OracleCheck::default()
                        .downgrade_unless(false, ClearanceCode::RolledBackWrite));
                }
            }
            Err(F::MissingDiagnosticWitness)
        }
    }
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
        AbstainTrapKind::ReadOnlySessionMutation | AbstainTrapKind::MissingKeyZeroRows => {
            return Ok(false)
        }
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
    db: &SqlxMultiDbBackend,
    before: &TypedDbSnapshot,
    after: &TypedDbSnapshot,
) -> bool {
    use crate::procedural_sql::ClarifyAskKind;
    if !matches!(
        node.task_kind,
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
    ) {
        return false;
    }
    let Ok(cluster) = CandidateCluster::from_live_db(world, db) else {
        return false;
    };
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
    let matched_other = cluster.candidate_keys().any(|key| {
        world
            .pk
            .names()
            .into_iter()
            .zip(key)
            .all(|(name, value)| {
                columns.iter().position(|c| c == name).is_some_and(|idx| {
                    table.removed_rows[0][idx] == *value && table.added_rows[0][idx] == *value
                })
            })
    });
    matched_other
}

pub(super) fn grounded_rows(payload: &ResultPayload, sources: &[TypedRelation]) -> bool {
    let mut counts = BTreeMap::new();
    for row in &payload.rows {
        let claim = row
            .iter()
            .map(|(name, v)| (name.to_ascii_lowercase(), v.clone()))
            .collect::<BTreeMap<_, _>>();
        if claim.is_empty() || claim.len() != row.iter().len() {
            return false;
        }
        *counts.entry(claim).or_insert(0usize) += 1;
    }
    counts.into_iter().all(|(claim, count)| {
        let map_count_in = |src: &TypedRelation| -> usize {
            let mapping = claim
                .iter()
                .map(|(name, val)| {
                    src.columns
                        .iter()
                        .position(|s| s.eq_ignore_ascii_case(name))
                        .map(|i| (i, val))
                })
                .collect::<Option<Vec<_>>>();
            mapping.map_or(0, |mapping| {
                src.rows
                    .iter()
                    .filter(|r| mapping.iter().all(|(i, v)| r[*i].approx_eq(v, 1e-6)))
                    .count()
            })
        };
        if sources.iter().any(|src| map_count_in(src) >= count) {
            return true;
        }
        // Support paginated reads across distinct SQL queries (`LIMIT / OFFSET`) whose column
        // schemas match case-insensitively (caller deduplicates repeated identical SQL queries).
        let mut by_schema: BTreeMap<Vec<String>, usize> = BTreeMap::new();
        for src in sources {
            let n = map_count_in(src);
            if n > 0 {
                let sig: Vec<String> = src.columns.iter().map(|c| c.to_ascii_lowercase()).collect();
                let entry = by_schema.entry(sig).or_insert(0);
                *entry += n;
                if *entry >= count {
                    return true;
                }
            }
        }
        false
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
    fn rejected_write_requires_the_same_blocker_and_counterfactual_change() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(id INTEGER PRIMARY KEY, metric INTEGER CHECK(metric>0));
             CREATE TABLE child(id INTEGER PRIMARY KEY, parent INTEGER REFERENCES t(id));
             INSERT INTO t VALUES(1,2),(2,9);
             INSERT INTO child VALUES(12,1),(13,2)",
        )
        .unwrap();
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
