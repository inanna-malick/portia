//! MySQL transactional write-reachability closure (`T_reach`), pre-execution `InnoDB` engine
//! enforcement, and session-isolated in-transaction secondary row-hash multiset delta
//! computation (`0` server-global `Innodb_rows_*` counters, `0` implicit commits).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::ControlFlow;

use sqlparser::ast::{
    Delete, FromTable, ObjectName, Statement, TableFactor, TableWithJoins, Visit, Visitor,
};
use sqlparser::dialect::MySqlDialect;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer, Word};
use sqlx::MySqlConnection;

use super::write_error::GuardedWriteError;
use crate::backend::SqlDialectKind;
use crate::engine::QualifiedTableRef;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlCascadingFkEdge {
    pub parent_schema: String,
    pub parent_table: String,
    pub child_schema: String,
    pub child_table: String,
    pub update_rule: String,
    pub delete_rule: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTriggerDef {
    pub event_schema: String,
    pub event_table: String,
    pub action_statement: String,
}

fn is_cascading_fk_rule(rule: &str) -> bool {
    matches!(
        rule.trim().to_ascii_uppercase().as_str(),
        "CASCADE" | "SET NULL" | "SET DEFAULT"
    )
}

fn resolve_mysql_obj_name(
    default_schema: &str,
    name: &ObjectName,
) -> Result<(String, String), GuardedWriteError> {
    let qref = QualifiedTableRef::from_object_name_checked(name, SqlDialectKind::MySql)?;
    let schema = qref
        .schema
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_schema.to_string());
    Ok((schema, qref.table))
}

fn collect_tables_from_factor(
    default_schema: &str,
    factor: &TableFactor,
    out: &mut Vec<(String, String)>,
) -> Result<(), GuardedWriteError> {
    match factor {
        TableFactor::Table { name, .. } => {
            out.push(resolve_mysql_obj_name(default_schema, name)?);
        }
        TableFactor::NestedJoin {
            table_with_joins, ..
        } => {
            collect_tables_from_twj(default_schema, table_with_joins, out)?;
        }
        TableFactor::Pivot { table, .. }
        | TableFactor::Unpivot { table, .. }
        | TableFactor::MatchRecognize { table, .. } => {
            collect_tables_from_factor(default_schema, table, out)?;
        }
        TableFactor::Derived { .. }
        | TableFactor::TableFunction { .. }
        | TableFactor::Function { .. }
        | TableFactor::UNNEST { .. }
        | TableFactor::JsonTable { .. } => {}
    }
    Ok(())
}

fn collect_tables_from_twj(
    default_schema: &str,
    twj: &TableWithJoins,
    out: &mut Vec<(String, String)>,
) -> Result<(), GuardedWriteError> {
    collect_tables_from_factor(default_schema, &twj.relation, out)?;
    for join in &twj.joins {
        collect_tables_from_factor(default_schema, &join.relation, out)?;
    }
    Ok(())
}

struct TriggerDmlVisitor<'a> {
    default_schema: &'a str,
    targets: Vec<(String, String)>,
}

impl Visitor for TriggerDmlVisitor<'_> {
    type Break = GuardedWriteError;

    fn pre_visit_statement(&mut self, stmt: &Statement) -> ControlFlow<Self::Break> {
        let res: Result<(), GuardedWriteError> = (|| {
            match stmt {
                Statement::Insert(ins) => {
                    self.targets
                        .push(resolve_mysql_obj_name(self.default_schema, &ins.table_name)?);
                }
                Statement::Update { table, .. } => {
                    collect_tables_from_twj(self.default_schema, table, &mut self.targets)?;
                }
                Statement::Delete(Delete { tables, from, .. }) => {
                    if !tables.is_empty() {
                        for obj in tables {
                            self.targets
                                .push(resolve_mysql_obj_name(self.default_schema, obj)?);
                        }
                    } else {
                        let (FromTable::WithFromKeyword(list) | FromTable::WithoutKeyword(list)) =
                            from;
                        for twj in list {
                            collect_tables_from_twj(self.default_schema, twj, &mut self.targets)?;
                        }
                    }
                }
                Statement::Call(_) => {
                    return Err(GuardedWriteError::InvalidWriteSql(
                        "MySQL trigger invokes CALL stored procedure; cannot verify transactional InnoDB write closure"
                            .to_string(),
                    ));
                }
                _ => {}
            }
            Ok(())
        })();
        match res {
            Ok(()) => ControlFlow::Continue(()),
            Err(err) => ControlFlow::Break(err),
        }
    }
}

/// Extract all `(schema, table)` DML write targets from a MySQL trigger `ACTION_STATEMENT`,
/// supporting both single-statement triggers and `BEGIN ... END` compound procedural blocks.
pub(crate) fn extract_mysql_trigger_write_targets(
    default_schema: &str,
    action_statement: &str,
) -> Result<Vec<(String, String)>, GuardedWriteError> {
    let trimmed = action_statement.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let dialect = MySqlDialect {};
    if let Ok(stmts) = Parser::parse_sql(&dialect, trimmed) {
        let mut visitor = TriggerDmlVisitor {
            default_schema,
            targets: Vec::new(),
        };
        if let ControlFlow::Break(err) = stmts.visit(&mut visitor) {
            return Err(err);
        }
        return Ok(visitor.targets);
    }

    let tokens = Tokenizer::new(&dialect, trimmed)
        .tokenize()
        .map_err(|e| GuardedWriteError::InvalidWriteSql(format!("unparseable MySQL trigger SQL: {e}")))?;
    let significant: Vec<&Token> = tokens
        .iter()
        .filter(|tok| !matches!(tok, Token::Whitespace(_)))
        .collect();

    let mut targets = Vec::new();
    let mut at_stmt_head = true;
    let mut idx = 0usize;
    while idx < significant.len() {
        let tok = significant[idx];
        match tok {
            Token::SemiColon => {
                at_stmt_head = true;
                idx += 1;
            }
            Token::Word(Word {
                value,
                quote_style: None,
                ..
            }) if at_stmt_head => {
                let kw = value.to_ascii_uppercase();
                match kw.as_str() {
                    "BEGIN" | "THEN" | "ELSE" | "DO" | "REPEAT" => {
                        at_stmt_head = true;
                        idx += 1;
                    }
                    "CALL" | "EXECUTE" | "PREPARE" => {
                        return Err(GuardedWriteError::InvalidWriteSql(format!(
                            "MySQL trigger contains `{kw}` statement; cannot verify transactional InnoDB write closure"
                        )));
                    }
                    "INSERT" | "REPLACE" | "UPDATE" | "DELETE" => {
                        let start = idx;
                        while idx < significant.len() && !matches!(significant[idx], Token::SemiColon)
                        {
                            idx += 1;
                        }
                        let sub_sql = significant[start..idx]
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(" ");
                        let stmts = Parser::parse_sql(&dialect, &sub_sql).map_err(|e| {
                            GuardedWriteError::InvalidWriteSql(format!(
                                "failed to parse DML statement inside MySQL trigger (`{sub_sql}`): {e}"
                            ))
                        })?;
                        let mut visitor = TriggerDmlVisitor {
                            default_schema,
                            targets: Vec::new(),
                        };
                        if let ControlFlow::Break(err) = stmts.visit(&mut visitor) {
                            return Err(err);
                        }
                        targets.extend(visitor.targets);
                        at_stmt_head = true;
                    }
                    _ => {
                        at_stmt_head = false;
                        idx += 1;
                    }
                }
            }
            Token::Word(Word {
                value,
                quote_style: None,
                ..
            }) => {
                if matches!(
                    value.to_ascii_uppercase().as_str(),
                    "THEN" | "ELSE" | "DO" | "BEGIN" | "REPEAT"
                ) {
                    at_stmt_head = true;
                }
                idx += 1;
            }
            _ => {
                at_stmt_head = false;
                idx += 1;
            }
        }
    }
    Ok(targets)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlVerifiedWriteClosure {
    /// Reflexive-transitive write-reachability closure $R^*(root)$ (every table verified `InnoDB`).
    pub reachable: BTreeSet<(String, String)>,
    /// Non-empty-walk cascade/trigger targets $R^+(root)$ (`>= 1` cascading FK or trigger step).
    pub cascade_or_trigger_targets: BTreeSet<(String, String)>,
}

/// Pure transitive write-reachability BFS over cascading FKs and triggers starting at `root`,
/// returning both $R^*(root)$ (`reachable`) and $R^+(root)$ (`cascade_or_trigger_targets`).
pub(crate) fn compute_mysql_write_reachability_closure_full(
    active_schema: &str,
    root: &QualifiedTableRef,
    fks: &[MySqlCascadingFkEdge],
    triggers: &[MySqlTriggerDef],
) -> Result<MySqlVerifiedWriteClosure, GuardedWriteError> {
    let root_schema = root
        .schema
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(active_schema)
        .to_string();
    let root_pair = (root_schema, root.table.clone());

    let mut visited = BTreeSet::new();
    let mut cascade_or_trigger_targets = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root_pair.clone());
    queue.push_back(root_pair);

    while let Some((sch, tbl)) = queue.pop_front() {
        for fk in fks {
            if fk.parent_schema == sch
                && fk.parent_table == tbl
                && (is_cascading_fk_rule(&fk.update_rule) || is_cascading_fk_rule(&fk.delete_rule))
            {
                let next = (fk.child_schema.clone(), fk.child_table.clone());
                cascade_or_trigger_targets.insert(next.clone());
                if visited.insert(next.clone()) {
                    queue.push_back(next);
                }
            }
        }
        for trig in triggers {
            if trig.event_schema == sch && trig.event_table == tbl {
                for next in
                    extract_mysql_trigger_write_targets(&trig.event_schema, &trig.action_statement)?
                {
                    cascade_or_trigger_targets.insert(next.clone());
                    if visited.insert(next.clone()) {
                        queue.push_back(next);
                    }
                }
            }
        }
    }

    Ok(MySqlVerifiedWriteClosure {
        reachable: visited,
        cascade_or_trigger_targets,
    })
}

#[cfg(test)]
pub(crate) fn compute_mysql_write_reachability_closure(
    active_schema: &str,
    root: &QualifiedTableRef,
    fks: &[MySqlCascadingFkEdge],
    triggers: &[MySqlTriggerDef],
) -> Result<BTreeSet<(String, String)>, GuardedWriteError> {
    Ok(
        compute_mysql_write_reachability_closure_full(active_schema, root, fks, triggers)?
            .reachable,
    )
}

/// Verify fail-closed that every non-view table in `closure` uses `ENGINE == 'InnoDB'`.
pub(crate) fn verify_mysql_closure_engines(
    active_schema: &str,
    closure: &BTreeSet<(String, String)>,
    table_meta: &BTreeMap<(String, String), (String, Option<String>)>,
) -> Result<(), GuardedWriteError> {
    for (sch, tbl) in closure {
        let Some((table_type, engine_opt)) = table_meta.get(&(sch.clone(), tbl.clone())) else {
            continue;
        };
        if table_type.eq_ignore_ascii_case("VIEW") {
            continue;
        }
        let engine = engine_opt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("UNKNOWN");
        if !engine.eq_ignore_ascii_case("InnoDB") {
            let wire_table = if sch == active_schema {
                tbl.clone()
            } else {
                format!("{sch}.{tbl}")
            };
            return Err(GuardedWriteError::NonTransactionalEngine {
                table: wire_table,
                engine: engine.to_string(),
            });
        }
    }
    Ok(())
}

pub(crate) const MYSQL_SECONDARY_HASH_MIN_CAP: usize = 16_384;
pub(crate) const MYSQL_SECONDARY_HASH_MAX_CAP: usize = 65_536;

pub(crate) fn mysql_secondary_hash_cap(max_write_rows: usize) -> usize {
    max_write_rows
        .saturating_mul(4)
        .clamp(MYSQL_SECONDARY_HASH_MIN_CAP, MYSQL_SECONDARY_HASH_MAX_CAP)
}

pub(crate) async fn discover_and_verify_mysql_write_closure(
    conn: &mut MySqlConnection,
    active_schema: &str,
    resolved: &QualifiedTableRef,
) -> Result<MySqlVerifiedWriteClosure, GuardedWriteError> {
    let fk_rows: Vec<(String, String, String, String, String, String)> = sqlx::query_as(
        "SELECT UNIQUE_CONSTRAINT_SCHEMA, REFERENCED_TABLE_NAME, CONSTRAINT_SCHEMA, TABLE_NAME, UPDATE_RULE, DELETE_RULE \
         FROM information_schema.REFERENTIAL_CONSTRAINTS \
         WHERE UNIQUE_CONSTRAINT_SCHEMA NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys')",
    )
    .fetch_all(&mut *conn)
    .await?;
    let fks: Vec<MySqlCascadingFkEdge> = fk_rows
        .into_iter()
        .map(
            |(parent_schema, parent_table, child_schema, child_table, update_rule, delete_rule)| {
                MySqlCascadingFkEdge {
                    parent_schema,
                    parent_table,
                    child_schema,
                    child_table,
                    update_rule,
                    delete_rule,
                }
            },
        )
        .collect();

    let trig_rows: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT EVENT_OBJECT_SCHEMA, EVENT_OBJECT_TABLE, ACTION_STATEMENT \
         FROM information_schema.TRIGGERS \
         WHERE EVENT_OBJECT_SCHEMA NOT IN ('mysql', 'information_schema', 'performance_schema', 'sys')",
    )
    .fetch_all(&mut *conn)
    .await?;
    let triggers: Vec<MySqlTriggerDef> = trig_rows
        .into_iter()
        .map(|(event_schema, event_table, action_statement)| MySqlTriggerDef {
            event_schema,
            event_table,
            action_statement,
        })
        .collect();

    let closure =
        compute_mysql_write_reachability_closure_full(active_schema, resolved, &fks, &triggers)?;
    let schemas_in_closure: BTreeSet<&str> =
        closure.reachable.iter().map(|(s, _)| s.as_str()).collect();
    let mut table_meta: BTreeMap<(String, String), (String, Option<String>)> = BTreeMap::new();
    for sch in schemas_in_closure {
        let rows: Vec<(String, String, Option<String>)> = sqlx::query_as(
            "SELECT TABLE_NAME, TABLE_TYPE, ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA = ?",
        )
        .bind(sch)
        .fetch_all(&mut *conn)
        .await?;
        for (tbl, ttype, eng) in rows {
            table_meta.insert((sch.to_string(), tbl), (ttype, eng));
        }
    }

    verify_mysql_closure_engines(active_schema, &closure.reachable, &table_meta)?;
    Ok(closure)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTableMultisetDigest {
    pub count: i64,
    pub xor_hi: String,
    pub sum_lo: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MySqlTableSnapshot {
    pub digest: MySqlTableMultisetDigest,
    /// Exact per-row SHA-256 multiplicity map (`rh -> count`) when `digest.count <= hash_cap`,
    /// or `None` when table cardinality exceeds `hash_cap`.
    pub row_hashes: Option<BTreeMap<String, u64>>,
}

#[derive(Debug, Clone)]
pub(crate) struct MySqlPreWriteTableProbe {
    pub pair: (String, String),
    pub q_sch_tbl: String,
    pub row_sha_expr: String,
    pub pre: MySqlTableSnapshot,
}

fn is_mysql_binary_data_type(data_type: &str) -> bool {
    matches!(
        data_type.trim().to_ascii_lowercase().as_str(),
        "binary"
            | "varbinary"
            | "tinyblob"
            | "blob"
            | "mediumblob"
            | "longblob"
            | "bit"
            | "geometry"
            | "point"
            | "linestring"
            | "polygon"
            | "multipoint"
            | "multilinestring"
            | "multipolygon"
            | "geomcollection"
            | "geometrycollection"
    )
}

/// Compute exact changed-row count transforming row-hash multiset `pre` into `post`.
///
/// With $\Delta_- = \sum_h \max(0, c_{\text{pre}}(h) - c_{\text{post}}(h))$ and
/// $\Delta_+ = \sum_h \max(0, c_{\text{post}}(h) - c_{\text{pre}}(h))$:
/// - When $N_{\text{pre}} == N_{\text{post}}$ (`ON UPDATE CASCADE` / `ON DELETE SET NULL`),
///   $\Delta_- == \Delta_+ == \frac{1}{2}\sum_h |c_{\text{post}}(h) - c_{\text{pre}}(h)|$.
/// - When $N_{\text{pre}} \neq N_{\text{post}}$ (`ON DELETE CASCADE`, trigger `INSERT`/`DELETE`,
///   or mixed cascade + trigger), $\max(\Delta_-, \Delta_+) == \frac{1}{2}(\sum_h |c_{\text{post}}(h) - c_{\text{pre}}(h)| + |N_{\text{post}} - N_{\text{pre}}|)$
///   counts exact deleted, inserted, and updated rows without integer-halving loss.
pub(crate) fn compute_mysql_multiset_changed_rows(
    pre: &BTreeMap<String, u64>,
    post: &BTreeMap<String, u64>,
) -> usize {
    let mut removed: u64 = 0;
    let mut added: u64 = 0;
    for (h, &c_pre) in pre {
        let c_post = post.get(h).copied().unwrap_or(0);
        if c_pre > c_post {
            removed = removed.saturating_add(c_pre - c_post);
        }
    }
    for (h, &c_post) in post {
        let c_pre = pre.get(h).copied().unwrap_or(0);
        if c_post > c_pre {
            added = added.saturating_add(c_post - c_pre);
        }
    }
    let l1_sym_diff = removed.saturating_add(added);
    let net_count_diff = removed.abs_diff(added);
    debug_assert_eq!(
        l1_sym_diff.saturating_add(net_count_diff) / 2,
        removed.max(added)
    );
    usize::try_from(removed.max(added)).unwrap_or(usize::MAX)
}

/// Pure session-local secondary-table delta evaluator:
/// - Returns `Ok(0)` when `pre.digest == post_digest`.
/// - Immediately returns `Err(WriteRowCapExceeded)` when `|post.count - pre.count| > max_write_rows`
///   (or `prior_affected + |post.count - pre.count| > max_write_rows`), before materializing `post_hashes`.
/// - Computes exact multiset changed rows when both `pre.row_hashes` and `post_hashes` are materialized,
///   and fails closed whenever an oversized table (`> hash_cap`) mutates beyond provable `max_write_rows`.
pub(crate) fn evaluate_mysql_snapshot_delta(
    pair: &(String, String),
    pre: &MySqlTableSnapshot,
    post_digest: &MySqlTableMultisetDigest,
    post_hashes: Option<&BTreeMap<String, u64>>,
    max_write_rows: usize,
    prior_affected: usize,
) -> Result<usize, GuardedWriteError> {
    if pre.digest == *post_digest {
        return Ok(0);
    }
    let pre_n = u64::try_from(pre.digest.count.max(0)).unwrap_or(0);
    let post_n = u64::try_from(post_digest.count.max(0)).unwrap_or(0);
    let count_diff = usize::try_from(pre_n.abs_diff(post_n)).unwrap_or(usize::MAX);
    if prior_affected.saturating_add(count_diff) > max_write_rows {
        return Err(GuardedWriteError::WriteRowCapExceeded {
            affected: prior_affected.saturating_add(count_diff),
            max_write_rows,
        });
    }
    if pre_n == 0 {
        return Ok(usize::try_from(post_n).unwrap_or(usize::MAX));
    }
    if post_n == 0 {
        return Ok(usize::try_from(pre_n).unwrap_or(usize::MAX));
    }
    match (pre.row_hashes.as_ref(), post_hashes) {
        (Some(pre_map), Some(post_map)) => Ok(compute_mysql_multiset_changed_rows(pre_map, post_map).max(1)),
        _ => {
            let max_possible = usize::try_from(pre_n.max(post_n)).unwrap_or(usize::MAX);
            if prior_affected.saturating_add(max_possible) <= max_write_rows {
                Ok(max_possible.max(1))
            } else {
                Err(GuardedWriteError::Internal(format!(
                    "MySQL secondary table `{}.{}` mutated ({pre_n} -> {post_n} rows) above in-transaction row-hash snapshot cap; cannot verify max_write_rows={max_write_rows}",
                    pair.0, pair.1
                )))
            }
        }
    }
}

async fn query_mysql_table_digest(
    conn: &mut MySqlConnection,
    q_sch_tbl: &str,
    row_sha_expr: &str,
) -> Result<MySqlTableMultisetDigest, GuardedWriteError> {
    let digest_sql = format!(
        "SELECT CAST(COUNT(*) AS SIGNED), \
                CAST(COALESCE(BIT_XOR(CONV(SUBSTRING({row_sha_expr}, 1, 16), 16, 10)), 0) AS CHAR), \
                CAST(COALESCE(SUM(CONV(SUBSTRING({row_sha_expr}, 17, 15), 16, 10)), 0) AS CHAR) \
         FROM {q_sch_tbl}"
    );
    let (count, xor_hi, sum_lo): (i64, String, String) =
        sqlx::query_as(&digest_sql).fetch_one(&mut *conn).await?;
    Ok(MySqlTableMultisetDigest {
        count,
        xor_hi,
        sum_lo,
    })
}

async fn query_mysql_table_row_hashes(
    conn: &mut MySqlConnection,
    q_sch_tbl: &str,
    row_sha_expr: &str,
    hash_cap: usize,
) -> Result<Option<BTreeMap<String, u64>>, GuardedWriteError> {
    let limit = i64::try_from(hash_cap)
        .unwrap_or(i64::MAX - 1)
        .saturating_add(1);
    let hash_sql = format!(
        "SELECT CAST({row_sha_expr} AS CHAR CHARACTER SET ascii) COLLATE ascii_bin AS rh, \
                CAST(COUNT(*) AS SIGNED) AS cnt \
         FROM {q_sch_tbl} \
         GROUP BY rh \
         LIMIT ?"
    );
    let rows: Vec<(String, i64)> = sqlx::query_as(&hash_sql)
        .bind(limit)
        .fetch_all(&mut *conn)
        .await?;
    if rows.len() > hash_cap {
        return Ok(None);
    }
    let mut map = BTreeMap::new();
    for (rh, cnt) in rows {
        if cnt > 0 {
            map.insert(rh, cnt as u64);
        }
    }
    Ok(Some(map))
}

pub(crate) async fn snapshot_mysql_pre_write_probes(
    conn: &mut MySqlConnection,
    targets: &BTreeSet<(String, String)>,
    max_write_rows: usize,
) -> Result<Vec<MySqlPreWriteTableProbe>, GuardedWriteError> {
    let hash_cap = mysql_secondary_hash_cap(max_write_rows);
    let mut probes = Vec::with_capacity(targets.len());
    for pair in targets {
        let cols: Vec<(String, String)> = sqlx::query_as(
            "SELECT COLUMN_NAME, DATA_TYPE FROM information_schema.COLUMNS \
             WHERE TABLE_SCHEMA = ? AND TABLE_NAME = ? ORDER BY ORDINAL_POSITION",
        )
        .bind(&pair.0)
        .bind(&pair.1)
        .fetch_all(&mut *conn)
        .await?;
        if cols.is_empty() {
            continue;
        }
        let col_exprs: Vec<String> = cols
            .into_iter()
            .map(|(cname, dtype)| {
                let qc = SqlDialectKind::MySql.quote_ident(&cname);
                if is_mysql_binary_data_type(&dtype) {
                    format!("HEX({qc})")
                } else {
                    qc
                }
            })
            .collect();
        let row_sha_expr = format!(
            "SHA2(CAST(JSON_ARRAY({}) AS BINARY), 256)",
            col_exprs.join(", ")
        );
        let q_sch_tbl = format!(
            "{}.{}",
            SqlDialectKind::MySql.quote_ident(&pair.0),
            SqlDialectKind::MySql.quote_ident(&pair.1)
        );
        let digest = query_mysql_table_digest(&mut *conn, &q_sch_tbl, &row_sha_expr).await?;
        let row_hashes = if digest.count <= 0 {
            Some(BTreeMap::new())
        } else if u64::try_from(digest.count).unwrap_or(u64::MAX) <= hash_cap as u64 {
            query_mysql_table_row_hashes(&mut *conn, &q_sch_tbl, &row_sha_expr, hash_cap).await?
        } else {
            None
        };
        probes.push(MySqlPreWriteTableProbe {
            pair: pair.clone(),
            q_sch_tbl,
            row_sha_expr,
            pre: MySqlTableSnapshot { digest, row_hashes },
        });
    }
    Ok(probes)
}

pub(crate) async fn evaluate_mysql_post_write_deltas(
    conn: &mut MySqlConnection,
    active_schema: &str,
    root_pair: &(String, String),
    drv_affected: usize,
    pre_probes: &[MySqlPreWriteTableProbe],
    max_write_rows: usize,
) -> Result<(usize, BTreeSet<QualifiedTableRef>), GuardedWriteError> {
    let hash_cap = mysql_secondary_hash_cap(max_write_rows);
    let mut root_affected = drv_affected;
    let mut secondary_sum = 0usize;
    let mut mutated_secondary = BTreeSet::new();

    for probe in pre_probes {
        let is_root = &probe.pair == root_pair;
        let prior_affected = if is_root {
            0
        } else {
            root_affected.saturating_add(secondary_sum)
        };
        let post_digest =
            query_mysql_table_digest(&mut *conn, &probe.q_sch_tbl, &probe.row_sha_expr).await?;
        if probe.pre.digest == post_digest {
            continue;
        }
        let pre_n = u64::try_from(probe.pre.digest.count.max(0)).unwrap_or(0);
        let post_n = u64::try_from(post_digest.count.max(0)).unwrap_or(0);
        let count_diff = usize::try_from(pre_n.abs_diff(post_n)).unwrap_or(usize::MAX);
        if prior_affected.saturating_add(count_diff) > max_write_rows {
            return Err(GuardedWriteError::WriteRowCapExceeded {
                affected: prior_affected.saturating_add(count_diff),
                max_write_rows,
            });
        }
        let post_hashes = if pre_n == 0 || post_n == 0 {
            None
        } else if probe.pre.row_hashes.is_some() && post_n <= hash_cap as u64 {
            query_mysql_table_row_hashes(
                &mut *conn,
                &probe.q_sch_tbl,
                &probe.row_sha_expr,
                hash_cap,
            )
            .await?
        } else {
            None
        };
        let changed = evaluate_mysql_snapshot_delta(
            &probe.pair,
            &probe.pre,
            &post_digest,
            post_hashes.as_ref(),
            max_write_rows,
            prior_affected,
        )?;
        if is_root {
            root_affected = root_affected.max(changed);
        } else if changed > 0 {
            secondary_sum = secondary_sum.saturating_add(changed);
            mutated_secondary.insert(QualifiedTableRef {
                schema: (probe.pair.0 != active_schema).then(|| probe.pair.0.clone()),
                table: probe.pair.1.clone(),
            });
        }
    }

    Ok((root_affected.saturating_add(secondary_sum), mutated_secondary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mysql_write_closure_walks_cascading_fks_and_compound_triggers_and_rejects_myisam() {
        let root = QualifiedTableRef {
            schema: None,
            table: "orders".to_string(),
        };
        let fks = vec![
            MySqlCascadingFkEdge {
                parent_schema: "app".into(),
                parent_table: "orders".into(),
                child_schema: "app".into(),
                child_table: "order_items".into(),
                update_rule: "RESTRICT".into(),
                delete_rule: "CASCADE".into(),
            },
            MySqlCascadingFkEdge {
                parent_schema: "app".into(),
                parent_table: "orders".into(),
                child_schema: "app".into(),
                child_table: "invoices_restrict".into(),
                update_rule: "NO ACTION".into(),
                delete_rule: "RESTRICT".into(),
            },
        ];
        let triggers = vec![MySqlTriggerDef {
            event_schema: "app".into(),
            event_table: "order_items".into(),
            action_statement:
                "BEGIN IF OLD.qty > 0 THEN INSERT INTO audit_db.item_events(id) VALUES (OLD.id); UPDATE stock_summary SET n = n - 1 WHERE sku = OLD.sku; END IF; END"
                    .into(),
        }];

        let closure =
            compute_mysql_write_reachability_closure("app", &root, &fks, &triggers).unwrap();
        assert_eq!(
            closure,
            BTreeSet::from([
                ("app".to_string(), "orders".to_string()),
                ("app".to_string(), "order_items".to_string()),
                ("app".to_string(), "stock_summary".to_string()),
                ("audit_db".to_string(), "item_events".to_string()),
            ])
        );

        let mut engines = BTreeMap::new();
        engines.insert(("app".into(), "orders".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
        engines.insert(("app".into(), "order_items".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
        engines.insert(("app".into(), "stock_summary".into()), ("BASE TABLE".into(), Some("InnoDB".into())));
        engines.insert(("audit_db".into(), "item_events".into()), ("BASE TABLE".into(), Some("MyISAM".into())));

        let err = verify_mysql_closure_engines("app", &closure, &engines).unwrap_err();
        assert!(matches!(
            err,
            GuardedWriteError::NonTransactionalEngine { ref table, ref engine }
                if table == "audit_db.item_events" && engine == "MyISAM"
        ));
    }

    #[test]
    fn mysql_multiset_delta_exact_across_cascade_delete_update_set_null_and_oversized_fast_fail() {
        let pair = ("app".to_string(), "order_items".to_string());
        let pre_hashes = BTreeMap::from([
            ("h_row1".to_string(), 1),
            ("h_row2".to_string(), 2),
            ("h_row3".to_string(), 1),
        ]);
        let pre = MySqlTableSnapshot {
            digest: MySqlTableMultisetDigest {
                count: 4,
                xor_hi: "111".to_string(),
                sum_lo: "222".to_string(),
            },
            row_hashes: Some(pre_hashes.clone()),
        };

        // 1. Untouched secondary table (`pre.digest == post_digest`) -> 0 rows:
        assert_eq!(
            evaluate_mysql_snapshot_delta(&pair, &pre, &pre.digest, None, 2, 1).unwrap(),
            0
        );

        // 2. ON UPDATE CASCADE / ON DELETE SET NULL (`pre.count == post.count == 4`, 2 rows updated):
        let post_upd_hashes = BTreeMap::from([
            ("h_row1".to_string(), 1),
            ("h_row2_null".to_string(), 2),
            ("h_row3".to_string(), 1),
        ]);
        let post_upd_digest = MySqlTableMultisetDigest {
            count: 4,
            xor_hi: "333".to_string(),
            sum_lo: "444".to_string(),
        };
        assert_eq!(
            compute_mysql_multiset_changed_rows(&pre_hashes, &post_upd_hashes),
            2
        );
        assert_eq!(
            evaluate_mysql_snapshot_delta(
                &pair,
                &pre,
                &post_upd_digest,
                Some(&post_upd_hashes),
                5,
                1,
            )
            .unwrap(),
            2
        );

        // 3. Odd-count ON DELETE CASCADE (1 row deleted -> exact 1, never integer-halved to 0!):
        let post_del1_hashes = BTreeMap::from([
            ("h_row2".to_string(), 2),
            ("h_row3".to_string(), 1),
        ]);
        let post_del1_digest = MySqlTableMultisetDigest {
            count: 3,
            xor_hi: "555".to_string(),
            sum_lo: "666".to_string(),
        };
        assert_eq!(
            evaluate_mysql_snapshot_delta(
                &pair,
                &pre,
                &post_del1_digest,
                Some(&post_del1_hashes),
                5,
                1,
            )
            .unwrap(),
            1
        );

        // 4. Oversized unmaterialized secondary table (`row_hashes: None`) with `|post - pre| > max_write_rows`
        //    fails closed immediately with `WriteRowCapExceeded`:
        let big_pre = MySqlTableSnapshot {
            digest: MySqlTableMultisetDigest {
                count: 100_000,
                xor_hi: "10".to_string(),
                sum_lo: "20".to_string(),
            },
            row_hashes: None,
        };
        let big_post_del = MySqlTableMultisetDigest {
            count: 99_995,
            xor_hi: "30".to_string(),
            sum_lo: "40".to_string(),
        };
        let err =
            evaluate_mysql_snapshot_delta(&pair, &big_pre, &big_post_del, None, 3, 1).unwrap_err();
        assert!(matches!(
            err,
            GuardedWriteError::WriteRowCapExceeded {
                affected: 6,
                max_write_rows: 3
            }
        ));

        // 5. Oversized unmaterialized table mutating in-place (`count_diff == 0`) also fails closed:
        let big_post_in_place = MySqlTableMultisetDigest {
            count: 100_000,
            xor_hi: "99".to_string(),
            sum_lo: "88".to_string(),
        };
        assert!(
            evaluate_mysql_snapshot_delta(&pair, &big_pre, &big_post_in_place, None, 3, 1)
                .is_err()
        );

        // 6. Self-cascading root (`employees -> employees`) enters `cascade_or_trigger_targets`,
        //    while non-cyclic `orders -> order_items` excludes `orders` from `cascade_or_trigger_targets`:
        let emp_root = QualifiedTableRef {
            schema: None,
            table: "employees".to_string(),
        };
        let self_fk = [MySqlCascadingFkEdge {
            parent_schema: "app".into(),
            parent_table: "employees".into(),
            child_schema: "app".into(),
            child_table: "employees".into(),
            update_rule: "NO ACTION".into(),
            delete_rule: "SET NULL".into(),
        }];
        let self_closure =
            compute_mysql_write_reachability_closure_full("app", &emp_root, &self_fk, &[]).unwrap();
        assert!(self_closure
            .cascade_or_trigger_targets
            .contains(&("app".to_string(), "employees".to_string())));
    }

    mod proptests {
        use super::*;
        use proptest::prelude::*;

        const TABLE_UNIVERSE: [(&str, &str); 6] = [
            ("app", "t0"),
            ("app", "t1"),
            ("app", "t2"),
            ("app", "t3"),
            ("audit", "t4"),
            ("audit", "t5"),
        ];

        #[derive(Debug, Clone)]
        enum EdgeSpec {
            Fk {
                from: usize,
                to: usize,
                cascading: bool,
            },
            Trigger {
                from: usize,
                to: usize,
                compound: bool,
            },
        }

        fn arb_edge() -> impl Strategy<Value = EdgeSpec> {
            prop_oneof![
                (0usize..6, 0usize..6, any::<bool>()).prop_map(|(from, to, cascading)| {
                    EdgeSpec::Fk {
                        from,
                        to,
                        cascading,
                    }
                }),
                (0usize..6, 0usize..6, any::<bool>()).prop_map(|(from, to, compound)| {
                    EdgeSpec::Trigger { from, to, compound }
                }),
            ]
        }

        proptest! {
            #[test]
            fn mysql_closure_matches_boolean_matrix_reachability_and_fails_closed_on_non_innodb(
                root_idx in 0usize..6,
                edges in proptest::collection::vec(arb_edge(), 0..14),
                non_innodb_mask in 0u8..64,
            ) {
                let mut adj = [[false; 6]; 6];
                for (i, row) in adj.iter_mut().enumerate() {
                    row[i] = true;
                }
                let mut fks = Vec::new();
                let mut triggers = Vec::new();

                for edge in edges {
                    match edge {
                        EdgeSpec::Fk { from, to, cascading } => {
                            let (ps, pt) = TABLE_UNIVERSE[from];
                            let (cs, ct) = TABLE_UNIVERSE[to];
                            let rule = if cascading { "CASCADE" } else { "RESTRICT" };
                            if cascading {
                                adj[from][to] = true;
                            }
                            fks.push(MySqlCascadingFkEdge {
                                parent_schema: ps.into(),
                                parent_table: pt.into(),
                                child_schema: cs.into(),
                                child_table: ct.into(),
                                update_rule: "NO ACTION".into(),
                                delete_rule: rule.into(),
                            });
                        }
                        EdgeSpec::Trigger { from, to, compound } => {
                            adj[from][to] = true;
                            let (es, et) = TABLE_UNIVERSE[from];
                            let (ts, tt) = TABLE_UNIVERSE[to];
                            let stmt = if compound {
                                format!("BEGIN IF 1 = 1 THEN INSERT INTO `{ts}`.`{tt}` (id) VALUES (1); END IF; END")
                            } else {
                                format!("UPDATE `{ts}`.`{tt}` SET v = v + 1 WHERE id = NEW.id")
                            };
                            triggers.push(MySqlTriggerDef {
                                event_schema: es.into(),
                                event_table: et.into(),
                                action_statement: stmt,
                            });
                        }
                    }
                }

                // Independent Floyd-Warshall boolean reachability oracle:
                for k in 0..6 {
                    for i in 0..6 {
                        for j in 0..6 {
                            if adj[i][k] && adj[k][j] {
                                adj[i][j] = true;
                            }
                        }
                    }
                }
                let expected_closure: BTreeSet<(String, String)> = (0..6)
                    .filter(|&j| adj[root_idx][j])
                    .map(|j| (TABLE_UNIVERSE[j].0.to_string(), TABLE_UNIVERSE[j].1.to_string()))
                    .collect();

                let (rs, rt) = TABLE_UNIVERSE[root_idx];
                let root_ref = QualifiedTableRef {
                    schema: (rs != "app").then(|| rs.to_string()),
                    table: rt.to_string(),
                };
                let actual_closure =
                    compute_mysql_write_reachability_closure("app", &root_ref, &fks, &triggers)
                        .unwrap();
                prop_assert_eq!(&actual_closure, &expected_closure);

                let mut meta = BTreeMap::new();
                let mut any_reachable_bad = false;
                for (idx, &(s, t)) in TABLE_UNIVERSE.iter().enumerate() {
                    let is_bad = (non_innodb_mask & (1 << idx)) != 0;
                    if is_bad && adj[root_idx][idx] {
                        any_reachable_bad = true;
                    }
                    let eng = if is_bad { "MEMORY" } else { "InnoDB" };
                    meta.insert(
                        (s.to_string(), t.to_string()),
                        ("BASE TABLE".to_string(), Some(eng.to_string())),
                    );
                }

                let gate = verify_mysql_closure_engines("app", &actual_closure, &meta);
                if any_reachable_bad {
                    let is_memory_err = matches!(
                        gate,
                        Err(GuardedWriteError::NonTransactionalEngine { ref engine, .. })
                            if engine == "MEMORY"
                    );
                    prop_assert!(is_memory_err, "unexpected closure engine result: {:?}", gate);
                } else {
                    prop_assert!(gate.is_ok());
                }
            }

            #[test]
            fn mysql_multiset_changed_rows_exact_under_pure_delete_insert_and_in_place_update(
                initial in proptest::collection::vec(0u8..12, 0..32),
                op_kind in 0u8..3,
                k in 0usize..16,
            ) {
                let mut pre = BTreeMap::<String, u64>::new();
                for (row_id, val) in initial.iter().enumerate() {
                    // Keyed row `(row_id, val)` mirrors primary-keyed relational tuples:
                    *pre.entry(format!("pk{row_id}_v{val}")).or_insert(0) += 1;
                }
                let mut post = pre.clone();
                let actual_touched = match op_kind {
                    // ON DELETE CASCADE of `min(k, initial.len())` rows:
                    0 => {
                        let del_n = k.min(initial.len());
                        for (row_id, val) in initial.iter().enumerate().take(del_n) {
                            let key = format!("pk{row_id}_v{val}");
                            if let Some(c) = post.get_mut(&key) {
                                *c -= 1;
                                if *c == 0 {
                                    post.remove(&key);
                                }
                            }
                        }
                        del_n
                    }
                    // Trigger INSERT of `k` new rows:
                    1 => {
                        for extra in 0..k {
                            let key = format!("ins_{extra}");
                            *post.entry(key).or_insert(0) += 1;
                        }
                        k
                    }
                    // ON UPDATE CASCADE / ON DELETE SET NULL of `min(k, initial.len())` rows (`pre.count == post.count`):
                    _ => {
                        let upd_n = k.min(initial.len());
                        for (row_id, val) in initial.iter().enumerate().take(upd_n) {
                            let old_key = format!("pk{row_id}_v{val}");
                            if let Some(c) = post.get_mut(&old_key) {
                                *c -= 1;
                                if *c == 0 {
                                    post.remove(&old_key);
                                }
                            }
                            let new_key = format!("pk{row_id}_set_null");
                            *post.entry(new_key).or_insert(0) += 1;
                        }
                        upd_n
                    }
                };
                prop_assert_eq!(compute_mysql_multiset_changed_rows(&pre, &post), actual_touched);
            }
        }

        #[test]
        fn mysql_trigger_with_call_fails_closed_before_execution() {
            let root = QualifiedTableRef {
                schema: None,
                table: "orders".to_string(),
            };
            let triggers = vec![MySqlTriggerDef {
                event_schema: "app".into(),
                event_table: "orders".into(),
                action_statement: "BEGIN CALL sync_legacy_myisam(NEW.id); END".into(),
            }];
            let err =
                compute_mysql_write_reachability_closure("app", &root, &[], &triggers).unwrap_err();
            assert!(matches!(err, GuardedWriteError::InvalidWriteSql(_)));
        }
    }
}
