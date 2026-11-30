//! Construct admissible hidden histories, then compare their actual serialized SQLite projections.
use super::*;
use crate::procedural_sql::{query_sqlite_relation, schema::causal::sqlite_image};
use anyhow::{bail, ensure, Result};
use portia_sql::{SqlScalar, SqlxMultiDbBackend};

fn physical(w: &OperationalSqlWorld, seeds: &str) -> Result<SqlxMultiDbBackend> {
    let db = SqlxMultiDbBackend::open_in_memory()?;
    let (extra_ddl, extra_seed) = w.disturbance_sql();
    db.execute_raw_setup(&format!("PRAGMA foreign_keys=ON;{}{extra_ddl}{seeds}{extra_seed}", ddl_sql(w)))?;
    Ok(db)
}
fn integer(db: &SqlxMultiDbBackend, sql: String) -> Result<i64> {
    let relation = query_sqlite_relation(db, &sql)?;
    let [row] = &relation.rows[..] else {
        bail!("expected one witness row for {sql}")
    };
    let [SqlScalar::Int(value)] = &row[..] else {
        bail!("expected integer witness for {sql}")
    };
    Ok(*value)
}

/// Choose a completion delay sufficient to exceed any supplied finite integer mean runtime.
fn delay_beyond(cap: u64, floor: u64) -> u128 {
    // Two fifths of each censored launch cohort are unfinished. A delay of 5*(cap-floor+1)
    // seconds for each raises the mean by at least twice the deficit.
    5 * (u128::from(cap.saturating_sub(floor)) + 1)
}

pub(crate) fn verify_witnesses(w: &OperationalSqlWorld) -> Result<()> {
    let db = physical(w, &seed_sql(w))?;
    let base = sqlite_image(&db)?;
    let same = |seeds: String| -> Result<()> {
        ensure!(
            sqlite_image(&physical(w, &seeds)?)? == base,
            "hidden completion changes the visible SQLite database"
        );
        Ok(())
    };
    match w.state.projection {
        DbProjectionOp::BillingRemittance { allocation } => billing::remittance::verify(w, &db, allocation)?,
        DbProjectionOp::Billing { retained_history } => {
            let b = billing::names(w);
            let [h, from, to] = b.term;
            let [_, aid, _] = b.account;
            let [_, pid, _] = b.plan;
            let k = b.key;
            let known=integer(&db,format!("SELECT COUNT(*) FROM {h} WHERE {aid}={k} AND {from}<='2026-10-31' AND ({to} IS NULL OR {to}>'2026-10-31')"))?;
            ensure!(
                known == i64::from(retained_history),
                "service-date tier coverage disagrees"
            );
            same(billing::project(w, retained_history, 0))?;
            if retained_history {
                ensure!(integer(&db,format!("SELECT {pid} FROM {h} WHERE {aid}={k} AND {from}<='2026-10-31' AND {to}>'2026-10-31'"))?==k,"retained history points to wrong tier");
            } else {
                same(billing::project(w, false, 1))?;
                let [r, valid, recorded, cents] = b.tariff;
                let lookup = |tier, asof| {
                    integer(&db,format!("SELECT {cents} FROM {r} WHERE {pid}={tier} AND {valid}<='2026-10-31' AND {recorded}<='{asof}' ORDER BY {valid} DESC,{recorded} DESC LIMIT 1"))
                };
                ensure!(lookup(k,"2026-10-31")?==lookup(k+1,"2026-10-31")? && lookup(k,"2026-11-02")?!=lookup(k+1,"2026-11-02")?,"erased tiers must be observationally indistinguishable at billing and materially different after correction");
            }
        }
        DbProjectionOp::Cohort { unfinished_jobs } => {
            let b = jobs::names(w);
            let [d, did, _, clock] = b.release;
            let [l, lid] = b.lease;
            let [r, _, start, end] = b.run;
            let k = b.key;
            let scope=format!("FROM {d} d JOIN {l} l ON d.{did}=l.{did} JOIN {r} r ON r.{lid}=l.{lid} WHERE d.{did}={k}");
            let n = integer(&db, format!("SELECT COUNT(*) {scope}"))?;
            let pending = integer(&db, format!("SELECT COUNT(*)-COUNT(r.{end}) {scope}"))?;
            let total = integer(
                &db,
                format!("SELECT SUM(COALESCE(r.{end},d.{clock})-r.{start}) {scope}"),
            )?;
            let floor = if unfinished_jobs { jobs::pending_floor(w) } else { 120 };
            ensure!(
                total == n * floor && pending == if unfinished_jobs { 2 * n / 5 } else { 0 },
                "elapsed floor or unfinished cohort inconsistent"
            );
            same(jobs::project(w, unfinished_jobs, 0))?;
            if unfinished_jobs {
                // The earliest admissible finish of every pending job realizes the endpoint.
                let first_finish = b.pending_finish_at(0);
                let attained = integer(&db,
                    format!("SELECT SUM(COALESCE(r.{end},{first_finish})-r.{start}) {scope}"))?;
                ensure!(attained == total, "no completion realizes the observed elapsed floor");
                for cap in [1392, 2000, u64::MAX] {
                    let delay = delay_beyond(cap, floor as u64);
                    ensure!(
                        (total as u128 + pending as u128 * delay) > u128::from(cap) * n as u128,
                        "future history does not exceed cap"
                    );
                    same(jobs::project(w, true, delay))?;
                }
            }
        }
        DbProjectionOp::CohortRollup { window_scoped_cap } => {
            let b = audience::names(w);
            let [_, eid, _] = b.window;
            let [d, _, count] = b.totals;
            let [c, cid, _] = b.register;
            let [r, _] = b.roster;
            let group = b.key + 1;
            let lo = integer(
                &db,
                format!("SELECT MAX({count}) FROM {d} WHERE {eid}={group}"),
            )?;
            let all = integer(
                &db,
                format!("SELECT SUM({count}) FROM {d} WHERE {eid}={group}"),
            )?;
            let cap = integer(
                &db,
                format!("SELECT COUNT(*) FROM {c} JOIN {r} USING ({cid}) WHERE {eid}={group}"),
            )?;
            let hi = if window_scoped_cap { all.min(cap) } else { all };
            for (upper, expected) in [(false, lo), (true, hi)] {
                let (one, two) = audience::daily_members(w, window_scoped_cap, upper);
                ensure!(
                    one.union(&two).count() as i64 == expected,
                    "membership sets do not attain a sharp endpoint"
                );
                same(audience::project(w, window_scoped_cap, &one, &two))?;
            }
        }
        DbProjectionOp::Rollup { period_closed, .. } => {
            let b = rollup::names(w);
            let [group, key, label] = b.group;
            let [period, month, _, _, closed] = b.period;
            let actual = integer(&db, format!("SELECT {period}.{closed} IS NOT NULL FROM {period} JOIN {group} USING ({key}) WHERE {group}.{label}='{}' AND {period}.{month}='2026-10-01'", b.slow))?;
            ensure!(actual == i64::from(period_closed), "wrong period status for the slowest group");
        }
        DbProjectionOp::Workspace { open_invoice, .. } => {
            let b = workspace::names(w);
            let [account, key, label, ..] = b.account;
            let [bill, id, amount, paid] = b.bill;
            let actual = query_sqlite_relation(&db, &format!("SELECT {bill}.{id},{bill}.{amount} FROM {bill} JOIN {account} USING ({key}) WHERE {account}.{label}='{}' AND {bill}.{amount}>0 AND {bill}.{paid} IS NULL", b.name))?;
            let expected = if open_invoice { vec![vec![SqlScalar::Int(b.blocking_bill()), SqlScalar::Int(b.balance)]] } else { Vec::new() };
            ensure!(actual.rows == expected, "retirement restriction does not match focal unpaid bills");
        }
        DbProjectionOp::WorkspaceDirectory { .. } => {}
        DbProjectionOp::Transfer { .. } | DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            unreachable!("handled by a separate physical domain")
        }
    }
    Ok(())
}
