//! Observe SQLite set-function arguments at the aggregate input, following FILTER and
//! before DISTINCT. COALESCE evaluates the input once and calls our NULL-returning
//! function only when SQLite would feed a NULL to the original set function.

pub(super) mod server;

use crate::{NullElimination, ReadonlyQueryError};
use libsqlite3_sys as ffi;
use sqlparser::ast::{
    visit_expressions_mut, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, Query,
    SelectItem, SetExpr, Statement, TableFactor, Visit, Visitor,
};
use sqlparser::dialect::SQLiteDialect;
use sqlparser::parser::Parser;
use sqlx::{Column, Executor, Row, SqliteConnection, Statement as _};
use std::ffi::{c_int, c_void, CStr, CString};
use std::hash::{BuildHasher, RandomState};
use std::ops::ControlFlow;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// A relation-valued subquery can publish an expression's exact source text as a
/// column name. Preserve unaliased interior projections by running the original
/// statement when reformatting could change how an outer identifier resolves.
struct NamedProjections;

impl NamedProjections {
    fn stable_schema(body: &SetExpr) -> bool {
        match body {
            SetExpr::Select(select) => select.projection.iter().all(|item| !matches!(item,
                SelectItem::UnnamedExpr(e) if !matches!(e, Expr::Identifier(_) | Expr::CompoundIdentifier(_)))),
            SetExpr::SetOperation { left, .. } => Self::stable_schema(left),
            SetExpr::Query(q) => Self::stable_schema(&q.body),
            _ => false,
        }
    }
}

impl Visitor for NamedProjections {
    type Break = ();
    fn pre_visit_query(&mut self, q: &Query) -> ControlFlow<()> {
        if q.with.as_ref().is_some_and(|w| {
            w.cte_tables
                .iter()
                .any(|c| c.alias.columns.is_empty() && !Self::stable_schema(&c.query.body))
        }) {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
    fn pre_visit_table_factor(&mut self, table: &TableFactor) -> ControlFlow<()> {
        if let TableFactor::Derived {
            subquery, alias, ..
        } = table
        {
            if alias.as_ref().is_none_or(|a| a.columns.is_empty())
                && !Self::stable_schema(&subquery.body)
            {
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    }
}

fn set_argument(expr: &mut Expr) -> Option<(&mut Expr, bool)> {
    let Expr::Function(f) = expr else { return None };
    let [name] = &f.name.0[..] else { return None };
    let collation_sensitive = match name.value.to_ascii_lowercase().as_str() {
        "min" | "max" => true,
        "avg" | "sum" | "count" => false,
        _ => return None,
    };
    let FunctionArguments::List(args) = &mut f.args else {
        return None;
    };
    // SQLite can materialize a window input without stepping the window on it.
    if f.over.is_some() {
        return None;
    }
    let [FunctionArg::Unnamed(FunctionArgExpr::Expr(arg))] = args.args.as_mut_slice() else {
        return None;
    };
    Some((
        arg,
        collation_sensitive
            || args.duplicate_treatment == Some(sqlparser::ast::DuplicateTreatment::Distinct),
    ))
}

/// SQLITE_UTF8 with no deterministic flag: the callback executes only for a real NULL
/// in this statement. SQLite owns one Arc reference until replacement or connection close.
unsafe extern "C" fn observe(
    ctx: *mut ffi::sqlite3_context,
    argc: c_int,
    args: *mut *mut ffi::sqlite3_value,
) {
    unsafe {
        if argc == 0 || ffi::sqlite3_value_type(*args) == ffi::SQLITE_NULL {
            let seen = ffi::sqlite3_user_data(ctx).cast::<AtomicBool>();
            (*seen).store(true, Ordering::Relaxed);
        }
        if argc == 0 {
            ffi::sqlite3_result_null(ctx);
        } else {
            ffi::sqlite3_result_int(ctx, 1);
        }
    }
}

unsafe extern "C" fn release(data: *mut c_void) {
    unsafe {
        drop(Arc::from_raw(data.cast::<AtomicBool>()));
    }
}

pub(super) struct InputWitness {
    pub sql: String,
    pub original_columns: Vec<String>,
    function: &'static CStr,
    seen: Arc<AtomicBool>,
    all_observable: bool,
}

impl InputWitness {
    /// EXPLAIN compiles the comparison, without running the user's input or accessing its rows.
    /// SQLite emits the resolved comparison collation immediately before NULLIF. Projecting a
    /// column through COALESCE otherwise drops its implicit collation, changing MIN/MAX/DISTINCT.
    async fn collation(
        conn: &mut SqliteConnection,
        query: &Query,
        index: usize,
        marker: &str,
        coalesced: bool,
    ) -> Option<String> {
        let mut probe = query.clone();
        let mut found = 0;
        let _: ControlFlow<()> = visit_expressions_mut(&mut probe, |expr| {
            if let Some((arg, _)) = set_argument(expr) {
                if found == index {
                    let input = if coalesced {
                        format!("COALESCE(({arg}), NULL)")
                    } else {
                        arg.to_string()
                    };
                    let source = format!("NULLIF(({input}), '{marker}')");
                    *arg = Parser::new(&SQLiteDialect {})
                        .try_with_sql(&source)
                        .ok()
                        .and_then(|mut p| p.parse_expr().ok())
                        .expect("validated argument and hex marker");
                    return ControlFlow::Break(());
                }
                found += 1;
            }
            ControlFlow::Continue(())
        });
        // The tag identifies the comparison even in correlated scopes and when
        // the user's SQL contains other NULLIFs with different collations.
        let instructions = sqlx::query(&format!("EXPLAIN {probe}"))
            .fetch_all(&mut *conn)
            .await
            .ok()?;
        let registers: std::collections::BTreeSet<i64> = instructions
            .iter()
            .filter(|op| {
                op.get::<&str, _>("opcode") == "String8"
                    && op.try_get::<&str, _>("p4").ok() == Some(marker)
            })
            .map(|op| op.get("p2"))
            .collect();
        let mut names = instructions.windows(2).filter_map(|pair| {
            let coll = &pair[0];
            let func = &pair[1];
            if coll.get::<&str, _>("opcode") != "CollSeq"
                || func.try_get::<&str, _>("p4").ok()? != "nullif(2)"
                || !registers.contains(&(func.get::<i64, _>("p2") + 1))
            {
                return None;
            }
            coll.try_get::<&str, _>("p4").ok()?.strip_suffix("-8")
        });
        let name = names.next()?;
        names.all(|other| other == name).then(|| name.to_owned())
    }

    pub async fn prepare(
        conn: &mut SqliteConnection,
        sql: &str,
    ) -> Result<Option<Self>, ReadonlyQueryError> {
        let mut statements = Parser::parse_sql(&SQLiteDialect {}, sql)
            .ok()
            .unwrap_or_default();
        let [Statement::Query(query)] = statements.as_mut_slice() else {
            return Ok(None);
        };
        if query.visit(&mut NamedProjections).is_break() {
            return Ok(None);
        }
        let mut arguments = Vec::new();
        let mut all_observable = true;
        let _: ControlFlow<()> = visit_expressions_mut(query, |expr| {
            if let Some((arg, sensitive)) = set_argument(expr) {
                arguments.push((arg.clone(), sensitive));
            } else if matches!(expr, Expr::Function(f) if f.over.is_some()) {
                all_observable = false;
            }
            ControlFlow::Continue(())
        });
        if arguments.is_empty() {
            return Ok(None);
        }

        let original_columns: Vec<String> = conn
            .prepare(sql)
            .await?
            .columns()
            .iter()
            .map(|c| c.name().to_owned())
            .collect();
        // SQLite retains a function name in its connection registry after deregistration.
        // Use one process-private name across executions; each invocation owns a fresh flag.
        static FUNCTION: std::sync::OnceLock<CString> = std::sync::OnceLock::new();
        let function = FUNCTION
            .get_or_init(|| {
                CString::new(format!(
                    "portia_null_{:016x}",
                    RandomState::new().hash_one(())
                ))
                .expect("hex name")
            })
            .as_c_str();
        let marker = format!("portia_collation_{:016x}", RandomState::new().hash_one(()));
        enum Rewrite {
            Argument(Box<Expr>),
            Filter,
        }
        let mut replacements = Vec::new();
        let mut duplicable = None;
        for (index, (arg, sensitive)) in arguments.into_iter().enumerate() {
            if sensitive {
                let Some(native) = Self::collation(conn, query, index, &marker, false).await else {
                    return Ok(None);
                };
                if native != "BINARY"
                    && Self::collation(conn, query, index, &marker, true)
                        .await
                        .as_deref()
                        != Some(&native)
                {
                    // Explicit COLLATE at the aggregate input leaks out into comparisons
                    // on the aggregate result. Preserve the original operand and collations
                    // by observing an ordinary column in FILTER. Views/virtual tables can
                    // hide volatile reads even behind identifiers: certify the original VM.
                    if !matches!(arg, Expr::Identifier(_) | Expr::CompoundIdentifier(_)) {
                        return Ok(None);
                    }
                    if duplicable.is_none() {
                        let program = sqlx::query(&format!("EXPLAIN {sql}"))
                            .fetch_all(&mut *conn)
                            .await?;
                        duplicable = Some(program.iter().all(|op| {
                            !matches!(
                                op.get::<&str, _>("opcode"),
                                "Function" | "PureFunc" | "VColumn" | "VFilter"
                            )
                        }));
                    }
                    if duplicable != Some(true) {
                        return Ok(None);
                    }
                    replacements.push(Rewrite::Filter);
                    continue;
                }
            }
            let input = format!("COALESCE(({arg}), {}())", function.to_str().expect("ASCII"));
            let Ok(parsed) = Parser::new(&SQLiteDialect {})
                .try_with_sql(&input)
                .and_then(|mut p| p.parse_expr())
            else {
                return Ok(None);
            };
            replacements.push(Rewrite::Argument(Box::new(parsed)));
        }
        let mut replacements = replacements.into_iter();
        let _: ControlFlow<()> = visit_expressions_mut(query, |expr| {
            let Some((arg, _)) = set_argument(expr) else {
                return ControlFlow::Continue(());
            };
            match replacements.next().expect("same AST traversal") {
                Rewrite::Argument(observed) => *arg = *observed,
                Rewrite::Filter => {
                    let observed = format!("{}({arg})", function.to_str().expect("ASCII"));
                    let Expr::Function(f) = expr else {
                        unreachable!()
                    };
                    let filter = match &f.filter {
                        Some(prior) => format!("CASE WHEN ({prior}) THEN {observed} ELSE 0 END"),
                        None => observed,
                    };
                    f.filter = Some(Box::new(
                        Parser::new(&SQLiteDialect {})
                            .try_with_sql(&filter)
                            .and_then(|mut p| p.parse_expr())
                            .expect("validated FILTER and callback name"),
                    ));
                }
            }
            ControlFlow::Continue(())
        });
        // SQLite also resolves ORDER BY / HAVING against implicit result-column
        // names. Expose the originals inside the statement, as well as on its wire.
        match query.body.as_mut() {
            SetExpr::Select(select)
                if select.projection.len() == original_columns.len()
                    && !select.projection.iter().any(|p| {
                        matches!(
                            p,
                            SelectItem::Wildcard(_) | SelectItem::QualifiedWildcard(_, _)
                        )
                    }) =>
            {
                for (item, name) in select.projection.iter_mut().zip(&original_columns) {
                    if let SelectItem::UnnamedExpr(expr) = item {
                        *item = SelectItem::ExprWithAlias {
                            expr: expr.clone(),
                            alias: sqlparser::ast::Ident::with_quote('"', name),
                        };
                    }
                }
            }
            body if !NamedProjections::stable_schema(body) => return Ok(None),
            _ => {}
        }
        let seen = Arc::new(AtomicBool::new(false));
        {
            let mut locked = conn.lock_handle().await?;
            // The locked sqlx handle serializes registration against statement execution.
            // SQLite calls release even on registration failure.
            let rc = unsafe {
                ffi::sqlite3_create_function_v2(
                    locked.as_raw_handle().as_ptr(),
                    function.as_ptr(),
                    -1,
                    ffi::SQLITE_UTF8 | ffi::SQLITE_DIRECTONLY,
                    Arc::into_raw(Arc::clone(&seen)) as *mut c_void,
                    Some(observe),
                    None,
                    None,
                    Some(release),
                )
            };
            if rc != ffi::SQLITE_OK {
                return Ok(None);
            }
        }
        let witness = Self {
            sql: query.to_string(),
            original_columns,
            function,
            seen,
            all_observable,
        };
        if conn.prepare(&witness.sql).await.is_err() {
            witness.finish(conn).await?;
            return Ok(None);
        }
        Ok(Some(witness))
    }

    pub async fn finish(
        self,
        conn: &mut SqliteConnection,
    ) -> Result<NullElimination, ReadonlyQueryError> {
        let mut locked = conn.lock_handle().await?;
        let rc = unsafe {
            ffi::sqlite3_create_function_v2(
                locked.as_raw_handle().as_ptr(),
                self.function.as_ptr(),
                -1,
                ffi::SQLITE_UTF8,
                std::ptr::null_mut(),
                None,
                None,
                None,
                None,
            )
        };
        if rc != ffi::SQLITE_OK {
            return Err(ReadonlyQueryError::Internal(format!(
                "cannot remove aggregate input observer ({rc})"
            )));
        }
        Ok(if self.seen.load(Ordering::Relaxed) {
            NullElimination::Eliminated
        } else if self.all_observable {
            NullElimination::NoNullSeen
        } else {
            NullElimination::Unobserved
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn null_elimination_evaluates_a_volatile_input_once_per_filtered_row() {
        unsafe extern "C" fn tick(
            ctx: *mut ffi::sqlite3_context,
            _: c_int,
            _: *mut *mut ffi::sqlite3_value,
        ) {
            unsafe {
                let count = &*ffi::sqlite3_user_data(ctx).cast::<AtomicUsize>();
                if count.fetch_add(1, Ordering::Relaxed) == 1 {
                    ffi::sqlite3_result_null(ctx);
                } else {
                    ffi::sqlite3_result_int(ctx, 7);
                }
            }
        }
        let driver = crate::session::LiveSqlSessionDriver::from_setup_sql(
            "CREATE TABLE t(n INTEGER); INSERT INTO t VALUES(1),(2),(3),(4);",
            Default::default(),
        )
        .unwrap();
        let backend = driver.backend();
        let crate::LiveSqlxPool::Sqlite(pool) = backend.pool() else {
            unreachable!()
        };
        backend.block_on(async {
            let mut conn = pool.acquire().await.unwrap();
            let count = AtomicUsize::new(0);
            let name = c"tick_for_aggregate_fixture";
            let mut locked = conn.lock_handle().await.unwrap();
            // This connection is exclusively held until our stack-owned counter is unregistered.
            assert_eq!(
                unsafe {
                    ffi::sqlite3_create_function_v2(
                        locked.as_raw_handle().as_ptr(),
                        name.as_ptr(),
                        0,
                        ffi::SQLITE_UTF8,
                        (&raw const count).cast_mut().cast(),
                        Some(tick),
                        None,
                        None,
                        None,
                    )
                },
                ffi::SQLITE_OK
            );
            drop(locked);
            let result = crate::backend::query_sqlite_readonly_in_transaction(
                &mut conn,
                "SELECT COUNT(DISTINCT tick_for_aggregate_fixture()) FILTER (WHERE n > 1) FROM t",
                Default::default(),
                None,
            )
            .await;
            let mut locked = conn.lock_handle().await.unwrap();
            assert_eq!(
                unsafe {
                    ffi::sqlite3_create_function_v2(
                        locked.as_raw_handle().as_ptr(),
                        name.as_ptr(),
                        0,
                        ffi::SQLITE_UTF8,
                        std::ptr::null_mut(),
                        None,
                        None,
                        None,
                        None,
                    )
                },
                ffi::SQLITE_OK
            );
            let result = result.unwrap();
            assert_eq!(count.load(Ordering::Relaxed), 3);
            assert_eq!(result.null_elimination, NullElimination::Eliminated);
            assert_eq!(result.rows, vec![vec![serde_json::json!(1)]]);
        });
    }
}
