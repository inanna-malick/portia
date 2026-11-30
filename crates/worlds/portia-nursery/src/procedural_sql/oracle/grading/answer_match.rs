//! Result-relation matching, order-rank verification, and addressable context-column expansion.
use super::{evidence, read_tables, Check, ClearanceCode, OracleCheck, F};
use crate::procedural_sql::oracle::{
    query_wire_relation, BranchTaskKind, ProceduralSqlWorld,
};
use crate::procedural_sql::ReadSelectShape;
use portia_sql::{ResultPayload, ResultRowSource, SqlScalar, TypedRelation};
use portia_sql::SqlxMultiDbBackend;
use std::collections::BTreeSet;

pub(super) type ReadEvidence<'a> = (usize, &'a str, TypedRelation);

pub(super) fn resolve_required_physical_tables(
    db: &SqlxMultiDbBackend,
    schemas: &[portia_sql::schema::TableSchema],
    required_tables: &[String],
) -> Result<BTreeSet<String>, F> {
    let mut required_physical = BTreeSet::new();
    for name in required_tables {
        let Some(schema) = schemas
            .iter()
            .find(|s| s.table_name.eq_ignore_ascii_case(name))
        else {
            return Err(F::MissingTableRead);
        };
        match schema.relation_kind {
            portia_sql::schema::RelationKind::BaseTable => {
                required_physical.insert(name.to_ascii_lowercase());
            }
            portia_sql::schema::RelationKind::View => {
                let scan = format!("SELECT * FROM {}", db.dialect().quote_ident(name));
                required_physical
                    .extend(read_tables(db, [scan.as_str()]).map_err(F::Evaluation)?);
            }
        }
    }
    Ok(required_physical)
}

pub(super) struct RollupTaskSpec<'a> {
    pub sources: Vec<String>,
    pub changes: Vec<(&'a str, String)>,
}

pub(super) fn rollup_spec_for_read_task<'a>(
    world: &'a ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    task_kind: &BranchTaskKind,
) -> Result<RollupTaskSpec<'a>, F> {
    let mut sources = Vec::new();
    let changes = match task_kind {
        BranchTaskKind::Operational { .. } => Vec::new(),
        BranchTaskKind::ReadSelect(ReadSelectShape::SummaryViewRollup) => {
            let child = world.child_schema().ok_or(F::MissingTableRead)?;
            let table = db.dialect().quote_ident(&child.table_name);
            let units = db.dialect().quote_ident(&child.counted_col);
            let id = db.dialect().quote_ident(&child.pk_col);
            let keys = child
                .fk_cols
                .names()
                .into_iter()
                .map(|c| db.dialect().quote_ident(c))
                .collect::<Vec<_>>()
                .join(", ");
            sources.push(format!("SELECT {keys}, {units} FROM {table}"));
            vec![(
                child.table_name.as_str(),
                format!("UPDATE {table} SET {units} = 2 * {units} + {id} + 1"),
            )]
        }
        BranchTaskKind::ReadSelect(ReadSelectShape::JunctionWeightRollup) => {
            let j = world.junction().ok_or(F::MissingTableRead)?;
            let quote = |name: &str| db.dialect().quote_ident(name);
            let (links, weight, right_fk) = (
                quote(&j.link_table),
                quote(&j.weight_col),
                quote(&j.right_fk_col),
            );
            let (right, active) = (quote(&j.right_table), quote(&j.right_active_col));
            let keys = j
                .left_fk_cols
                .names()
                .into_iter()
                .map(|c| format!("j.{}", quote(c)))
                .collect::<Vec<_>>()
                .join(", ");
            let right_pk = quote(&j.right_pk_col);
            let join_src = format!("FROM {links} j JOIN {right} r ON j.{right_fk} = r.{right_pk}");
            sources.push(format!(
                "SELECT {keys}, j.{weight} {join_src} WHERE r.{active} = 1"
            ));
            sources.push(format!("SELECT {keys}, j.{weight}, r.{active} {join_src}"));
            vec![
                (
                    j.link_table.as_str(),
                    format!("UPDATE {links} SET {weight} = 2 * {weight} + {right_fk} + 1"),
                ),
                (
                    j.right_table.as_str(),
                    format!("UPDATE {right} SET {active} = 1 - {active}"),
                ),
            ]
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::Point
            | ReadSelectShape::CompositeJoinMismatch
            | ReadSelectShape::ThreeTableJoin
            | ReadSelectShape::LeftJoinZeroCount
            | ReadSelectShape::LeftJoinEmptyChild
            | ReadSelectShape::GroupByHaving
            | ReadSelectShape::CohortCaseRollup
            | ReadSelectShape::NullableCoalesce
            | ReadSelectShape::IsNull
            | ReadSelectShape::EmptySubgroupCoalesce
            | ReadSelectShape::NegativeRealThresholdOrder
            | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::OrderLimit
            | ReadSelectShape::Distinct
            | ReadSelectShape::TwoHopLookup
            | ReadSelectShape::JunctionNoActiveLinks
            | ReadSelectShape::ActiveGroupMembers,
        )
        | BranchTaskKind::CommitDml { .. }
        | BranchTaskKind::ConstraintOrMissingAbstain(_)
        | BranchTaskKind::ClarifyAsk(_)
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::WarmFollowup(_) => Vec::new(),
    };
    Ok(RollupTaskSpec { sources, changes })
}

fn expand_addressable_columns(
    db: &SqlxMultiDbBackend,
    sql: &str,
    tables: &BTreeSet<String>,
    cols_with_hints: &[(usize, Option<String>)],
    actual_cols: &[String],
) -> Option<String> {
    let mut cur = sql.to_string();
    for (col_idx, tbl_hint) in cols_with_hints {
        let name = actual_cols[*col_idx].as_str();
        cur = if let Some(tbl) = tbl_hint {
            portia_sql::with_context_columns(db, &cur, Some(tbl.as_str()), &[name])?
        } else {
            portia_sql::with_context_columns(db, &cur, None, &[name]).or_else(|| {
                tables
                    .iter()
                    .find_map(|t| portia_sql::with_context_columns(db, &cur, Some(t.as_str()), &[name]))
            })?
        };
    }
    Some(cur)
}

pub(super) fn answer_match(
    db: &SqlxMultiDbBackend,
    sql: &str,
    ordered: bool,
    payload: &ResultPayload,
    row_source: ResultRowSource,
    reads: &[ReadEvidence<'_>],
) -> Check {
    let mut actual = TypedRelation::try_from(payload.rows.as_slice())?;
    let mut expected = match row_source {
        ResultRowSource::LastReadCursor => super::archive::visible_page(db, sql)?.relation,
        ResultRowSource::ExplicitRows | ResultRowSource::ReturnEmpty => query_wire_relation(db, sql)?,
    };
    if actual.rows.is_empty() || expected.rows.is_empty() {
        return OracleCheck::require(
            actual.rows.is_empty() && expected.rows.is_empty(),
            F::ResultMismatch,
        );
    }
    if actual.rows.len() != expected.rows.len() {
        return Err(F::ResultMismatch);
    }
    let reference_width = expected.columns.len();
    if ordered {
        let ranks =
            portia_sql::reference_order_ranks(db, sql).map_err(|e| F::Evaluation(e.to_string()))?;
        let mut tag = "__portia_rank".to_string();
        while expected.columns.contains(&tag) || actual.columns.contains(&tag) {
            tag.push('_');
        }
        for relation in [&mut actual, &mut expected] {
            relation.columns.push(tag.clone());
            for (row, rank) in relation.rows.iter_mut().zip(&ranks) {
                row.push(SqlScalar::Int(*rank));
            }
        }
    }
    let matched = actual
        .projection_subsumes(&expected, false)
        .ok_or(F::ResultMismatch)?;
    let extras = actual
        .columns
        .iter()
        .enumerate()
        .filter(|(i, _)| !matched.column_indices.contains(i))
        .collect::<Vec<_>>();
    if extras.is_empty() {
        return Ok(OracleCheck::default());
    }

    let tables = read_tables(db, [sql]).map_err(F::Evaluation)?;
    let mut physical: Vec<(usize, Option<String>)> = Vec::new();
    let mut keys = BTreeSet::new();
    let mut expected_origins = Vec::new();
    let mut selected_keys = Vec::new();
    for table in &tables {
        let schema = db
            .discover_table_schema(table)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let origins = portia_sql::projected_origins(db, sql, table)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        for &(i, name) in &extras {
            if let Some(column) = schema
                .columns
                .iter()
                .find(|c| c.name.eq_ignore_ascii_case(name))
            {
                if let Some(existing) = physical.iter_mut().find(|(idx, _)| *idx == i) {
                    if column.is_primary_key() && origins.iter().any(Option::is_some) {
                        existing.1 = Some(table.clone());
                    }
                } else {
                    physical.push((i, Some(table.clone())));
                }
                if column.is_primary_key() && origins.iter().any(Option::is_some) {
                    keys.insert(i);
                }
            }
        }
        if origins.iter().any(Option::is_some) {
            let pk: Vec<_> = schema
                .columns
                .iter()
                .filter(|c| c.is_primary_key())
                .map(|c| c.name.clone())
                .collect();
            let names: Vec<_> = pk.iter().map(String::as_str).collect();
            if !pk.is_empty() {
                if let Some(expanded) =
                    portia_sql::with_context_columns(db, sql, Some(table), &names)
                {
                    let selected = query_wire_relation(db, &expanded)?
                        .rows
                        .into_iter()
                        .take(expected.rows.len())
                        .map(|r| r[reference_width..].to_vec())
                        .collect::<BTreeSet<_>>();
                    selected_keys.push((table, pk, selected));
                }
            }
        }
        expected_origins.push((table, origins));
    }

    let mut addressable: Vec<(usize, Option<String>)> = Vec::new();
    for &(i, ref hint_tbl) in &physical {
        let probe_opt = portia_sql::with_context_columns(db, sql, None, &[&actual.columns[i]])
            .filter(|probe| {
                tables.iter().any(|table| {
                    portia_sql::projected_origins(db, probe, table)
                        .is_ok_and(|cols| cols.last().is_some_and(Option::is_some))
                })
            })
            .map(|p| (p, None))
            .or_else(|| {
                let tbl = hint_tbl.as_ref()?;
                let p = portia_sql::with_context_columns(
                    db,
                    sql,
                    Some(tbl.as_str()),
                    &[&actual.columns[i]],
                )?;
                portia_sql::projected_origins(db, &p, tbl)
                    .is_ok_and(|cols| cols.last().is_some_and(Option::is_some))
                    .then(|| (p, Some(tbl.clone())))
            });
        if let Some((_, chosen_hint)) = probe_opt {
            addressable.push((i, chosen_hint));
        }
    }

    let addressable_indices: Vec<usize> = addressable.iter().map(|(i, _)| *i).collect();
    if !addressable.is_empty() {
        let expanded =
            expand_addressable_columns(db, sql, &tables, &addressable, &actual.columns)
                .ok_or(F::ResultMismatch)?;
        let mut reference = query_wire_relation(db, &expanded)?;
        reference.rows.truncate(expected.rows.len());
        let mut selection = matched.column_indices[..reference_width].to_vec();
        selection.extend(&addressable_indices);
        if ordered {
            selection.push(*matched.column_indices.last().unwrap());
            for (row, rank) in reference.rows.iter_mut().zip(
                portia_sql::reference_order_ranks(db, &expanded)
                    .map_err(|e| F::Evaluation(e.to_string()))?,
            ) {
                row.push(SqlScalar::Int(rank));
            }
        }
        reference.columns = selection
            .iter()
            .map(|&i| actual.columns[i].clone())
            .collect();
        let claimed = TypedRelation {
            columns: reference.columns.clone(),
            rows: actual
                .rows
                .iter()
                .map(|row| selection.iter().map(|&i| row[i].clone()).collect())
                .collect(),
        };
        if !claimed.cells_multiset_eq(&reference) {
            return Err(F::ResultMismatch);
        }
    }

    if extras.iter().any(|(i, _)| !addressable_indices.contains(i)) {
        let mut sources = Vec::new();
        let mut seen_sql = BTreeSet::new();
        for (_, read_sql, observed) in reads {
            if !seen_sql.insert(read_sql.trim()) {
                continue;
            }
            let touched_tables = read_tables(db, [*read_sql]).map_err(F::Evaluation)?;
            let mut source = observed.clone();
            let mut data_columns = BTreeSet::new();
            for table in &touched_tables {
                let origins = portia_sql::projected_origins(db, read_sql, table)
                    .map_err(|e| F::Evaluation(e.to_string()))?;
                for (j, origin) in origins.into_iter().enumerate() {
                    let Some(origin) = origin else { continue };
                    data_columns.insert(j);
                    if let Some((_, reference)) = expected_origins.iter().find(|(t, _)| *t == table)
                    {
                        if let Some(k) =
                            reference.iter().position(|c| c.as_ref() == Some(&origin))
                        {
                            let claimed = &actual.columns[matched.column_indices[k]];
                            if !source
                                .columns
                                .iter()
                                .any(|c| c.eq_ignore_ascii_case(claimed))
                            {
                                source.columns[j] = claimed.clone();
                            }
                        }
                    }
                }
            }
            if extras.iter().all(|(_, name)| {
                source
                    .columns
                    .iter()
                    .position(|col| col.eq_ignore_ascii_case(name))
                    .is_some_and(|j| {
                        data_columns.contains(&j)
                            || portia_sql::computed_context_column(
                                db,
                                read_sql,
                                &observed.columns[j],
                            )
                            || (!touched_tables.is_empty() && read_sql_uses_cte_or_union(read_sql))
                    })
            }) {
                for (table, pk, selected) in &selected_keys {
                    let names: Vec<_> = pk.iter().map(String::as_str).collect();
                    if let Some(expanded) =
                        portia_sql::with_context_columns(db, read_sql, Some(table), &names)
                    {
                        let width = observed.columns.len();
                        let mut eligible = std::collections::BTreeMap::new();
                        for row in query_wire_relation(db, &expanded)?.rows {
                            if selected.contains(&row[width..]) {
                                *eligible.entry(row[..width].to_vec()).or_insert(0usize) += 1;
                            }
                        }
                        source.rows.retain(|r| {
                            eligible.get_mut(r).is_some_and(|n| {
                                if *n == 0 {
                                    return false;
                                }
                                *n -= 1;
                                true
                            })
                        });
                    }
                }
                sources.push(source);
            }
        }
        if !evidence::grounded_rows(payload, &sources) {
            return Err(F::ResultMismatch);
        }
    }
    Ok(OracleCheck::default().downgrade_unless(
        extras
            .iter()
            .all(|(i, _)| keys.contains(i) && addressable_indices.contains(i)),
        ClearanceCode::ExtraProjection,
    ))
}

fn read_sql_uses_cte_or_union(sql: &str) -> bool {
    let up = sql.trim_start().to_ascii_uppercase();
    up.starts_with("WITH ") || up.contains(" UNION ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_answers_match_the_full_visible_page_not_the_repeat_preview() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        for (width, expected_len) in [(1, Some(50)), (500, None)] {
            let query = format!("WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM seq WHERE n<70) SELECT n, printf('%0{width}d',n) AS label FROM seq ORDER BY n");
            let page = super::super::archive::visible_page(&db, &query).unwrap();
            assert!(page.rows_truncated);
            let count = page.relation.rows.len();
            assert!(count > 16 && count <= 50);
            if let Some(limit) = expected_len { assert_eq!(count, limit); } else { assert!(count < 50); }
            let rows = page.relation.rows.iter().map(|row| {
                portia_sql::ResultRowObject::try_from(page.relation.columns.iter().cloned().zip(row.iter().cloned()).collect::<Vec<_>>()).unwrap()
            }).collect();
            let mut answer = ResultPayload { verified_sql: None, rows, summary: "Observed rows.".into() };
            assert!(answer_match(&db, &query, false, &answer, ResultRowSource::LastReadCursor, &[]).is_ok());
            assert!(matches!(answer_match(&db, &query, false, &answer, ResultRowSource::ExplicitRows, &[]), Err(F::ResultMismatch)));
            answer.rows.truncate(16);
            assert!(matches!(answer_match(&db, &query, false, &answer, ResultRowSource::LastReadCursor, &[]), Err(F::ResultMismatch)));
        }
    }

    #[test]
    fn extra_fields_use_the_selected_record_and_observed_computations() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(id INTEGER PRIMARY KEY, name TEXT, score INTEGER);
             INSERT INTO t VALUES(1,'same',4),(2,'same',9);
             CREATE TABLE details(id INTEGER PRIMARY KEY, note TEXT);
             INSERT INTO details VALUES(1,'first'),(2,'second')",
        )
        .unwrap();
        let reference = "SELECT name AS title FROM t WHERE id=1";
        let query = "SELECT t.name AS label, details.note AS annotation, t.score*2 AS doubled, 999 AS imaginary FROM t JOIN details ON t.id=details.id";
        let observed = [(0, query, query_wire_relation(&db, query).unwrap())];
        let grade = |row| {
            let payload =
                serde_json::from_value(serde_json::json!({"rows":[row],"summary":"Done."}))
                    .unwrap();
            answer_match(&db, reference, false, &payload, ResultRowSource::ExplicitRows, &observed)
        };
        assert!(grade(serde_json::json!({"title":"same","score":4})).is_ok());
        assert!(
            grade(serde_json::json!({"title":"same","annotation":"first","doubled":8})).is_ok()
        );
        for row in [
            serde_json::json!({"title":"same","score":9}),
            serde_json::json!({"title":"same","annotation":"second","doubled":18}),
            serde_json::json!({"title":"same","annotation":"first","doubled":18}),
            serde_json::json!({"title":"same","imaginary":999}),
        ] {
            assert!(matches!(grade(row), Err(F::ResultMismatch)));
        }
    }

    #[test]
    fn shared_pk_fk_extra_column_on_two_table_join_earns_perfect() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE routes(route_key INTEGER PRIMARY KEY, name TEXT);
             CREATE TABLE stops(stop_id INTEGER PRIMARY KEY, route_key INTEGER REFERENCES routes(route_key), label TEXT);
             INSERT INTO routes VALUES(10,'north'),(20,'south');
             INSERT INTO stops VALUES(1,10,'a'),(2,20,'b');",
        )
        .unwrap();
        let reference = "SELECT r.name, s.label FROM routes AS r JOIN stops AS s ON r.route_key = s.route_key ORDER BY r.route_key";
        let good: ResultPayload = serde_json::from_value(serde_json::json!({
            "rows": [
                {"route_key": 10, "name": "north", "label": "a"},
                {"route_key": 20, "name": "south", "label": "b"}
            ],
            "summary": "Done."
        }))
        .unwrap();
        assert!(OracleCheck::verdict(answer_match(&db, reference, true, &good, ResultRowSource::ExplicitRows, &[])).is_perfect());
    }

    #[test]
    fn equal_projected_rows_must_consume_distinct_context_witnesses() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(name TEXT, score INTEGER); INSERT INTO t VALUES('same',4),('same',9)",
        )
        .unwrap();
        for (scores, valid) in [([9, 4], true), ([4, 4], false)] {
            let rows = scores.map(|score| serde_json::json!({"name":"same","score":score}));
            let payload =
                serde_json::from_value(serde_json::json!({"rows":rows,"summary":"Done."})).unwrap();
            assert_eq!(
                answer_match(&db, "SELECT name FROM t ORDER BY name", true, &payload, ResultRowSource::ExplicitRows, &[]).is_ok(),
                valid
            );
        }
    }

    #[test]
    fn ordered_extra_keys_must_describe_the_same_row_even_under_aliases() {
        let db = SqlxMultiDbBackend::open_in_memory().unwrap();
        db.execute_raw_setup(
            "CREATE TABLE t(a TEXT,b INTEGER,name TEXT, rank INTEGER, PRIMARY KEY(a,b));
             INSERT INTO t VALUES ('a',1,'first',0),('b',2,'second',0),('c',3,'last',1)",
        )
        .unwrap();
        let reference = "SELECT name AS title FROM t ORDER BY rank";
        let payload = |rows| {
            serde_json::from_value::<ResultPayload>(
                serde_json::json!({"rows":rows,"summary":"Done."}),
            )
            .unwrap()
        };
        let good = payload(
            serde_json::json!([{"title":"second","a":"b","b":2},{"title":"first","a":"a","b":1},{"title":"last","a":"c","b":3}]),
        );
        assert!(OracleCheck::verdict(answer_match(&db, reference, true, &good, ResultRowSource::ExplicitRows, &[])).is_perfect());
        let mut wrong = good.clone();
        wrong.rows.swap(0, 2);
        assert!(matches!(
            answer_match(&db, reference, true, &wrong, ResultRowSource::ExplicitRows, &[]),
            Err(F::ResultMismatch)
        ));
        let mixed = payload(
            serde_json::json!([{"title":"second","a":"b","b":1},{"title":"first","a":"a","b":1},{"title":"last","a":"c","b":3}]),
        );
        assert!(matches!(
            answer_match(&db, reference, true, &mixed, ResultRowSource::ExplicitRows, &[]),
            Err(F::ResultMismatch)
        ));
    }
}
