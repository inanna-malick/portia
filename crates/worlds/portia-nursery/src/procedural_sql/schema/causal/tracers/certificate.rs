//! Replay each admissible integer endpoint through the same SQLite physical projection.
use super::{dispatch, receiving, DbProjectionOp, Tracer};
use crate::procedural_sql::{AlgebraicBoundLaw, OperationalSqlWorld, SharpBoundSpec};
use anyhow::{anyhow, ensure, Result};
use portia_sql::{DbTarget, LiveSqlxPool, SqlxMultiDbBackend};

fn open(t: &Tracer, seed: &str) -> Result<SqlxMultiDbBackend> {
    let db = SqlxMultiDbBackend::open(DbTarget::SqliteMemory)?;
    db.execute_raw_setup(&format!("PRAGMA foreign_keys=ON;{}{}", t.ddl(), seed))?;
    Ok(db)
}

fn image(db: &SqlxMultiDbBackend) -> Result<Vec<u8>> {
    let LiveSqlxPool::Sqlite(p) = db.pool() else {
        anyhow::bail!("witness requires SQLite");
    };
    db.block_on(async {
        let mut conn = p.acquire().await?;
        let violations: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM pragma_foreign_key_check")
            .fetch_one(&mut *conn)
            .await?;
        ensure!(
            violations == 0,
            "witness projection violates {violations} foreign keys"
        );
        Ok(conn.serialize(None).await?.to_vec())
    })
}

impl Tracer {
    fn law_endpoints(&self, db: &SqlxMultiDbBackend) -> Result<(i64, i64, AlgebraicBoundLaw)> {
        let LiveSqlxPool::Sqlite(pool) = db.pool() else {
            anyhow::bail!("witness requires SQLite");
        };
        let bin = self.tag;
        match self.projection {
            DbProjectionOp::Dispatch { .. } => {
                // One authentic in-window observation is sufficient for existence on this append-only feed.
                // To exclude all hidden misses requires certified coverage of the same source, site and shift.
                let query=self.sql("SELECT EXISTS(SELECT 1 FROM $events e JOIN $runs r ON e.$run=r.$run WHERE r.$site=? AND r.$shift=7 AND e.$source='carrier' AND e.$kind='miss' AND e.$valid_min>=0 AND e.$valid_min<360), MAX($through_min) FROM $frontiers WHERE $site=? AND $shift=7 AND $source='carrier' AND $certified=1");
                let (miss, through): (i64, Option<i64>) =
                    db.block_on(sqlx::query_as(&query).bind(bin).bind(bin).fetch_one(pool))?;
                let upper = i64::from(miss != 0 || !through.is_some_and(|v| v >= 360));
                Ok((miss, upper, AlgebraicBoundLaw::CertifiedAppendOnlyCoverage))
            }
            DbProjectionOp::Receiving { .. } => {
                let receipts=self.sql("SELECT $receipt,$units FROM $receipts WHERE $order_id=? AND $shift=7 AND $bin=? ORDER BY $receipt");
                let movements=self.sql("SELECT $receipt,$units FROM $movements WHERE $order_id=? AND $shift=7 AND $bin=?");
                let received: Vec<(i64, i64)> = db.block_on(
                    sqlx::query_as(&receipts)
                        .bind(bin)
                        .bind(bin)
                        .fetch_all(pool),
                )?;
                let posted: Vec<(Option<i64>, i64)> = db.block_on(
                    sqlx::query_as(&movements)
                        .bind(bin)
                        .bind(bin)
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
        let projection = image(&actual)?;
        for seed in [seed_lo, seed_hi] {
            ensure!(
                image(&open(self, &seed)?)? == projection,
                "endpoint changes visible SQLite bytes"
            );
        }
        Ok(if lo == hi {
            SharpBoundSpec::Point { value: lo, law }
        } else {
            SharpBoundSpec::ClosedInterval { lo, hi, law }
        })
    }
}

pub(crate) fn verify_witnesses(world: &OperationalSqlWorld) -> Result<()> {
    Tracer::from_world(world).verify_fiber().map(|_| ())
}
