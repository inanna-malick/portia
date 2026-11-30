//! Replayable choices behind the database projection of an operational world.

pub(crate) mod domains;

use std::num::NonZeroU16;

pub(crate) mod tracers;

use serde::{Deserialize, Serialize};

use super::super::tasks::ArcTemplate;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchFrontier { ShiftComplete, IngestLagging }

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptEvidence { LinkedPosted, LinkedMissing, UnlinkedMovement, OffDatabase }

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DbProjectionOp {
    Dispatch { frontier: DispatchFrontier, observed_miss: bool },
    Receiving { evidence: ReceiptEvidence },
    Billing { retained_history: bool },
    Cohort { unfinished_jobs: bool },
    CohortRollup { window_scoped_cap: bool },
    Rollup { retry_fanout: bool },
    Workspace { open_invoice: bool },
}

impl DbProjectionOp {
    pub const fn arc(self) -> ArcTemplate {
        match self {
            Self::Dispatch { .. } => ArcTemplate::DispatchWatermark,
            Self::Receiving { .. } => ArcTemplate::PalletReconciliation,
            Self::Billing { .. } => ArcTemplate::BitemporalBilling,
            Self::Cohort { .. } | Self::CohortRollup { .. } => ArcTemplate::CensoredCohort,
            Self::Rollup { .. } => ArcTemplate::RollupCleanup,
            Self::Workspace { .. } => ArcTemplate::GovernedRemediation,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CausalWorldState {
    pub projection: DbProjectionOp,
    pub operational_rows: NonZeroU16,
}

/// Serialize a physical witness after checking every SQLite foreign key.
pub(crate) fn sqlite_image(db: &portia_sql::SqlxMultiDbBackend) -> anyhow::Result<Vec<u8>> {
    use portia_sql::LiveSqlxPool;
    let LiveSqlxPool::Sqlite(p) = db.pool() else {
        anyhow::bail!("witness requires SQLite");
    };
    db.block_on(async {
        let mut conn = p.acquire().await?;
        let violations: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM pragma_foreign_key_check")
            .fetch_one(&mut *conn)
            .await?;
        anyhow::ensure!(
            violations == 0,
            "witness projection violates {violations} foreign keys"
        );
        Ok(conn.serialize(None).await?.to_vec())
    })
}
