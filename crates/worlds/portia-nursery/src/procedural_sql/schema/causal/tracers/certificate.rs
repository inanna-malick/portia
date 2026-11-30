//! Replay each admissible integer endpoint through the same SQLite physical projection.
use super::{dispatch, receiving, DbProjectionOp, Tracer};
use crate::procedural_sql::schema::causal::sqlite_image;
use crate::procedural_sql::{AlgebraicBoundLaw, OperationalSqlWorld, SharpBoundSpec};
use anyhow::{anyhow, ensure, Result};
use portia_sql::{DbTarget, LiveSqlxPool, SqlxMultiDbBackend};

fn open(t: &Tracer, seed: &str) -> Result<SqlxMultiDbBackend> {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory)?;
    let (extra_ddl, extra_seed) = super::super::entity::BusinessEntity::for_tracer(t).disturbance_sql(t.disturbances);
    db.execute_raw_setup(&format!("PRAGMA foreign_keys=ON;{}{extra_ddl}{seed}{extra_seed}", t.ddl()))?;
    Ok(db)
}

impl Tracer {
    fn law_endpoints(&self, db: &SqlxMultiDbBackend) -> Result<(i64, i64, AlgebraicBoundLaw)> {
        let LiveSqlxPool::Sqlite(pool) = db.pool() else {
            anyhow::bail!("witness requires SQLite");
        };
        match self.projection {
            DbProjectionOp::Dispatch { .. } => {
                // One authentic in-window observation is sufficient for existence on this append-only feed.
                // To exclude all hidden misses requires certified coverage of the same source, site and shift.
                let query=self.sql("SELECT EXISTS(SELECT 1 FROM $events e JOIN $runs r ON e.$run=r.$run WHERE r.$site=? AND r.$shift=7 AND e.$source='$carrier' AND e.$kind='$miss' AND e.$valid_min>=0 AND e.$valid_min<360), MAX($through_min) FROM $frontiers WHERE $site=? AND $shift=7 AND $source='$carrier' AND $certified=1");
                let (miss, through): (i64, Option<i64>) =
                    db.block_on(sqlx::query_as(&query).bind(self.site).bind(self.site).fetch_one(pool))?;
                let upper = i64::from(miss != 0 || through.is_none_or(|v| v < 360));
                Ok((miss, upper, AlgebraicBoundLaw::CertifiedAppendOnlyCoverage))
            }
            DbProjectionOp::Receiving { .. } => {
                let receipts=self.sql("SELECT $receipt,$units FROM $receipts WHERE $order_id=? AND $shift=7 AND $bin=? ORDER BY $receipt");
                let movements=self.sql("SELECT $receipt,$units FROM $movements WHERE $order_id=? AND $shift=7 AND $bin=?");
                let received: Vec<(i64, i64)> = db.block_on(
                    sqlx::query_as(&receipts)
                        .bind(self.tag)
                        .bind(self.site)
                        .fetch_all(pool),
                )?;
                let posted: Vec<(Option<i64>, i64)> = db.block_on(
                    sqlx::query_as(&movements)
                        .bind(self.tag)
                        .bind(self.site)
                        .fetch_all(pool),
                )?;
                let (a, b) = (i64::from(self.receipt_a()), i64::from(self.receipt_b()));
                ensure!(
                    received == [(a, 12), (b, 12)],
                    "two distinct 12-unit receipts must be present"
                );
                let [(link, 12)] = posted.as_slice() else {
                    anyhow::bail!("the shift needs exactly one 12-unit movement")
                };
                let (lo, hi) = match link {
                    Some(id) if *id == a => (1, 1),
                    Some(id) if *id == b => (0, 0),
                    None => (0, 1),
                    Some(other) => return Err(anyhow!("unrecognized receipt {other}")),
                };
                Ok((lo, hi, AlgebraicBoundLaw::ReceiptConservation))
            }
            _ => unreachable!(),
        }
    }

    pub(crate) fn verify_fiber(&self) -> Result<SharpBoundSpec> {
        let ((lo, seed_lo), (hi, seed_hi)) = match self.projection {
            DbProjectionOp::Dispatch { .. } => {
                let witness = |upper| {
                    let h = self.dispatch_completion(upper);
                    (i64::from(h.any_miss()), dispatch::seed(self, h))
                };
                (witness(false), witness(true))
            }
            DbProjectionOp::Receiving { .. } => {
                let witness = |upper| {
                    let h = self.receipt_completion(upper);
                    (
                        i64::from(h.receipt == self.receipt_a()),
                        receiving::seed(self, h),
                    )
                };
                (witness(false), witness(true))
            }
            _ => unreachable!(),
        };
        let actual = open(self, &self.seed())?;
        let (outer_lo, outer_hi, law) = self.law_endpoints(&actual)?;
        ensure!(
            (outer_lo, outer_hi) == (lo, hi),
            "endpoint completions fail to attain physical outer bound"
        );
        let projection = sqlite_image(&actual)?;
        for seed in [seed_lo, seed_hi] {
            ensure!(
                sqlite_image(&open(self, &seed)?)? == projection,
                "endpoint changes visible SQLite bytes"
            );
        }
        Ok(if lo == hi {
            SharpBoundSpec::Point { value: lo.into(), law }
        } else {
            SharpBoundSpec::ClosedInterval { lo: lo.into(), hi: hi.into(), law }
        })
    }
}

pub(crate) fn verify_witnesses(world: &OperationalSqlWorld) -> Result<()> {
    Tracer::from_world(world).verify_fiber().map(|_| ())
}
