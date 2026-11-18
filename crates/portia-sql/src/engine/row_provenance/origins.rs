//! Retrieve physical result-column names from SQLite's own compiled query, including
//! columns renamed by nested CTEs, joins and derived tables.
use crate::{EngineError, LiveSqlxPool, SqlxMultiDbBackend};
use libsqlite3_sys as sqlite;
use std::ffi::{CStr, CString};

pub(super) fn projected_origins(
    db: &SqlxMultiDbBackend,
    sql: &str,
    table: &str,
) -> Result<Vec<Option<String>>, EngineError> {
    let LiveSqlxPool::Sqlite(pool) = db.pool() else {
        return Err(EngineError::Backend(
            "SQLite projection metadata required".into(),
        ));
    };
    let sql = CString::new(sql).map_err(|e| EngineError::Backend(e.to_string()))?;
    db.runtime.block_on(async {
        let mut conn = pool.acquire().await?;
        let mut handle = conn.lock_handle().await?;
        let raw = handle.as_raw_handle().as_ptr();
        let mut stmt = std::ptr::null_mut();
        // SAFETY: lock_handle grants exclusive access. sql is NUL-terminated and
        // lives throughout preparation. SQLite owns the metadata strings until
        // statement finalization. We copy them before finalizing and never step SQL.
        unsafe {
            if sqlite::sqlite3_prepare_v2(raw, sql.as_ptr(), -1, &mut stmt, std::ptr::null_mut())
                != sqlite::SQLITE_OK
            {
                return Err(EngineError::Backend(
                    CStr::from_ptr(sqlite::sqlite3_errmsg(raw))
                        .to_string_lossy()
                        .into_owned(),
                ));
            }
            let origins = (0..sqlite::sqlite3_column_count(stmt))
                .map(|i| {
                    let table_name = sqlite::sqlite3_column_table_name(stmt, i);
                    let origin = sqlite::sqlite3_column_origin_name(stmt, i);
                    let db_name = sqlite::sqlite3_column_database_name(stmt, i);
                    if origin.is_null()
                        || table_name.is_null()
                        || db_name.is_null()
                        || CStr::from_ptr(db_name).to_bytes() != b"main"
                        || !CStr::from_ptr(table_name)
                            .to_bytes()
                            .eq_ignore_ascii_case(table.as_bytes())
                    {
                        None
                    } else {
                        Some(
                            CStr::from_ptr(origin)
                                .to_string_lossy()
                                .to_ascii_lowercase(),
                        )
                    }
                })
                .collect();
            sqlite::sqlite3_finalize(stmt);
            Ok(origins)
        }
    })
}
