//! Authoritative SQLite connection hardening policy, `SAVEPOINT` rollback, and C-level bytecode
//! `authorizer` provenance.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rusqlite::config::DbConfig;
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
use rusqlite::{Connection, DatabaseName};

use super::types::EngineError;

/// Default busy-wait timeout (`5,000 ms`) applied across all live, read-only, and shadow SQLite handles.
pub const DEFAULT_SQLITE_BUSY_TIMEOUT_MS: u64 = 5_000;

/// Single authoritative SQLite connection policy shared across `LiveSqliteDailyDriver` (live RW,
/// `SQLITE_OPEN_READ_ONLY`, and external `from_connection` handles), shadow in-memory clones, and
/// nursery seed environments.
///
/// Enforces at both C `sqlite3_db_config` level (transaction- and authorizer-independent) and SQL
/// `PRAGMA` level:
/// - `busy_timeout = 5000ms`
/// - `SQLITE_DBCONFIG_ENABLE_FKEY = true` + `PRAGMA foreign_keys = ON`
/// - `SQLITE_DBCONFIG_DQS_DML = false`
/// - `SQLITE_DBCONFIG_DEFENSIVE = true`
/// - `SQLITE_DBCONFIG_TRUSTED_SCHEMA = false` + `PRAGMA trusted_schema = OFF`
/// - `PRAGMA query_only = ON` when `read_only` (or when `conn` itself is a read-only handle), else `OFF`
pub fn configure_hardened_sqlite_with_mode(
    conn: &Connection,
    read_only: bool,
) -> Result<(), EngineError> {
    let handle_is_ro = conn.is_readonly(DatabaseName::Main).unwrap_or(false);
    let effective_read_only = read_only || handle_is_ro;

    conn.busy_timeout(Duration::from_millis(DEFAULT_SQLITE_BUSY_TIMEOUT_MS))?;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_ENABLE_FKEY, true)?;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_DQS_DML, false)?;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true)?;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_TRUSTED_SCHEMA, false)?;

    conn.execute_batch(if effective_read_only {
        "PRAGMA foreign_keys = ON; PRAGMA trusted_schema = OFF; PRAGMA query_only = ON;"
    } else {
        "PRAGMA foreign_keys = ON; PRAGMA trusted_schema = OFF; PRAGMA query_only = OFF;"
    })?;
    Ok(())
}

/// Hardens a `rusqlite::Connection` using [`configure_hardened_sqlite_with_mode`] (`read_only = false`,
/// automatically preserving `query_only = ON` if the underlying SQLite handle was opened read-only).
pub fn configure_hardened_sqlite(conn: &Connection) -> Result<(), EngineError> {
    configure_hardened_sqlite_with_mode(conn, false)
}

/// List all non-system user tables in `conn` ordered by table name.
pub fn list_sqlite_user_tables(conn: &Connection) -> Result<Vec<String>, rusqlite::Error> {
    let mut stmt = conn.prepare(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
    )?;
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Roll back and release a named SQLite `SAVEPOINT` (`ROLLBACK TO SAVEPOINT <sp>; RELEASE SAVEPOINT <sp>;`).
pub fn rollback_and_release_savepoint(conn: &Connection, sp_name: &str) -> Result<(), String> {
    let sql = format!("ROLLBACK TO SAVEPOINT {sp_name}; RELEASE SAVEPOINT {sp_name};");
    conn.execute_batch(&sql)
        .map_err(|e| format!("failed to roll back SAVEPOINT {sp_name}: {e}"))
}

/// Return `true` iff `p_low` (lowercase pragma name) is on the explicit read-only schema
/// introspection pragma whitelist.
fn is_read_only_introspection_pragma(p_low: &str) -> bool {
    matches!(
        p_low,
        "table_info"
            | "table_xinfo"
            | "index_list"
            | "index_info"
            | "index_xinfo"
            | "foreign_key_list"
            | "database_list"
            | "collation_list"
            | "table_list"
            | "function_list"
            | "module_list"
            | "pragma_list"
            | "compile_options"
            | "integrity_check"
            | "quick_check"
            | "foreign_key_check"
    )
}

/// RAII guard holding a read-only SQLite bytecode `authorizer` attached to `conn` across both
/// `prepare` and statement execution (`stmt.query`), automatically detaching `conn.authorizer(None)`
/// and re-asserting `SQLITE_DBCONFIG_ENABLE_FKEY = true` + `PRAGMA foreign_keys = ON` on drop.
pub struct ReadOnlyAuthorizerGuard<'a> {
    conn: &'a Connection,
    read_tables: Arc<Mutex<BTreeSet<String>>>,
}

impl<'a> ReadOnlyAuthorizerGuard<'a> {
    /// Install the read-only SQLite authorizer on `conn` and return a guard collecting every
    /// non-system user table accessed during statement compilation and execution.
    pub fn install(conn: &'a Connection) -> Self {
        let read_tables: Arc<Mutex<BTreeSet<String>>> = Arc::new(Mutex::new(BTreeSet::new()));
        let tables_hook = Arc::clone(&read_tables);

        conn.authorizer(Some(move |ctx: AuthContext<'_>| -> Authorization {
            match ctx.action {
                AuthAction::Read { table_name, .. } => {
                    let lower = table_name.to_lowercase();
                    if !lower.starts_with("sqlite_") {
                        if let Ok(mut guard) = tables_hook.lock() {
                            guard.insert(lower);
                        }
                    }
                    Authorization::Allow
                }
                AuthAction::Select | AuthAction::Function { .. } | AuthAction::Recursive => {
                    Authorization::Allow
                }
                AuthAction::Pragma {
                    pragma_name,
                    pragma_value,
                } => {
                    let p_low = pragma_name.to_lowercase();
                    if p_low == "table_info" || p_low == "table_xinfo" {
                        if let Some(val) = pragma_value {
                            let t = val.trim();
                            let cleaned = if t.starts_with('[') && t.ends_with(']') && t.len() >= 2
                            {
                                t[1..t.len() - 1].to_lowercase()
                            } else {
                                t.trim_matches(['\'', '"', '`']).to_lowercase()
                            };
                            if !cleaned.is_empty() && !cleaned.starts_with("sqlite_") {
                                if let Ok(mut guard) = tables_hook.lock() {
                                    guard.insert(cleaned);
                                }
                            }
                        }
                        Authorization::Allow
                    } else if is_read_only_introspection_pragma(&p_low) {
                        Authorization::Allow
                    } else {
                        Authorization::Deny
                    }
                }
                _ => Authorization::Deny,
            }
        }));

        Self { conn, read_tables }
    }

    /// Snapshot the lowercase user tables observed so far by the active authorizer hook.
    #[must_use]
    pub fn collected_tables(&self) -> BTreeSet<String> {
        self.read_tables
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl Drop for ReadOnlyAuthorizerGuard<'_> {
    fn drop(&mut self) {
        self.conn
            .authorizer(None::<fn(AuthContext<'_>) -> Authorization>);
        let _ = self
            .conn
            .set_db_config(DbConfig::SQLITE_DBCONFIG_ENABLE_FKEY, true);
        let _ = self.conn.execute_batch("PRAGMA foreign_keys = ON;");
    }
}

/// Extract every user table read by `sql` using SQLite's bytecode `authorizer` hook during
/// `conn.prepare(sql)`, capturing base tables across `JOIN`s, CTEs, subqueries, and
/// `UNION` / `INTERSECT` / `EXCEPT` set operations.
pub fn collect_read_tables_via_sqlite_authorizer(
    conn: &Connection,
    sql: &str,
) -> Result<BTreeSet<String>, String> {
    let guard = ReadOnlyAuthorizerGuard::install(conn);
    conn.prepare(sql).map(|_| ()).map_err(|e| e.to_string())?;
    Ok(guard.collected_tables())
}
