//! Physical SQL schemas, SQLite materialization, session drivers, and snapshot inventories.

use std::path::Path;

use anyhow::{Context, Result};
use portia_sql::session::LiveSqlSessionDriver;
use portia_sql::{DbTarget, SqlxMultiDbBackend};

pub(crate) mod causal;
mod physical;
mod rooms;
pub use rooms::{FrozenRoom, NurseryDatabaseSweep, NurseryDialect, RoomClock, RoomDatabase};

pub use causal::{ShrinkCoordinate, CausalWorldState, OperationalDisturbances, OperationalAnswerModifier, DbProjectionOp, DispatchFrontier, ReceiptEvidence, RemittanceAllocation, StatementRecipientStorage};
pub(crate) use physical::with_sqlite;
pub(crate) use physical::BillingInquiry;
pub use physical::{PhysicalLexiconPack, OperationalSqlWorld, OperationalWorldPurpose, ProceduralSqlWorld, ScenarioControl};
#[must_use]
pub fn qi(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

#[must_use]
pub fn sql_str(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "''"))
}

impl ProceduralSqlWorld {
    /// Open a fresh in-memory `SqlxMultiDbBackend` populated with [`Self::setup_sql`].
    pub fn open_in_memory(&self) -> Result<SqlxMultiDbBackend> {
        let conn = SqlxMultiDbBackend::open_in_memory().context("open in-memory SQLite")?;
        conn.execute_raw_setup(&self.setup_sql())
            .context("execute procedural setup_sql")?;
        Ok(conn)
    }

    /// Materialize [`Self::setup_sql`] into a SQLite file at `path`.
    pub fn write_sqlite_file(&self, path: &Path) -> Result<()> {
        if path.exists() {
            std::fs::remove_file(path)
                .with_context(|| format!("remove existing sqlite file {path:?}"))?;
        }
        let conn = SqlxMultiDbBackend::open(DbTarget::SqliteFile(path.to_path_buf()))
            .with_context(|| format!("open sqlite file {path:?}"))?;
        conn.execute_raw_setup(&self.setup_sql())
            .with_context(|| format!("seed sqlite file {path:?}"))?;
        Ok(())
    }

    /// Open an undiscovered `LiveSqlSessionDriver` on this world under `policy` with optional `additional_dml`.
    pub fn open_session_driver_with_policy(
        &self,
        policy: portia_core::SessionWritePolicy,
        additional_dml: &[String],
    ) -> Result<LiveSqlSessionDriver> {
        let mut setup = self.setup_sql();
        for stmt in additional_dml {
            setup.push_str(stmt);
            if !stmt.trim_end().ends_with(';') {
                setup.push(';');
            }
            setup.push('\n');
        }
        LiveSqlSessionDriver::from_setup_sql(&setup, policy)
            .context("open LiveSqlSessionDriver on ProceduralSqlWorld")
    }

    /// Open an undiscovered `LiveSqlSessionDriver` on this world with optional `additional_dml`,
    /// failing closed on contradictory `(read_only: true, yolo: true)` flags via [`portia_core::SessionWritePolicy`].
    pub fn open_session_driver(
        &self,
        read_only: bool,
        yolo: bool,
        additional_dml: &[String],
    ) -> Result<LiveSqlSessionDriver> {
        let policy = portia_core::SessionWritePolicy::try_from_dto_flags(read_only, yolo)?;
        self.open_session_driver_with_policy(policy, additional_dml)
    }
}

pub use causal::{ExternalTransferCase, ExternalTransferFixture};
