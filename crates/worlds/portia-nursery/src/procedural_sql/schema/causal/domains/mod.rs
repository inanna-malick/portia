//! Operational relations for the billing, deployment, analytics, and access-control arcs.
use crate::procedural_sql::{DbProjectionOp, OperationalSqlWorld, WorldPartition};
pub(crate) mod billing;
pub(crate) mod jobs;
pub(crate) mod audience;
pub(crate) mod rollup;

pub(super) fn dimensions(world: &OperationalSqlWorld) -> (i64, i64) {
    let partition = match world.partition {
        WorldPartition::CalibrationTrain => 1, WorldPartition::HeldOutEval => 2,
    };
    let key = partition * 1_000_000_000 + (world.seed % 900_000) as i64 * 1000;
    (key, i64::from(world.state.operational_rows.get()))
}

pub(crate) fn ddl_sql(world: &OperationalSqlWorld) -> String {
    match world.state.projection {
        DbProjectionOp::Billing { .. } => billing::ddl(world),
        DbProjectionOp::Cohort { .. } => jobs::ddl(world),
        DbProjectionOp::CohortRollup { .. } => audience::ddl(world),
        DbProjectionOp::Rollup { .. } => rollup::ddl(world),
        _ => unreachable!("non-billing projection delegated to billing domain"),
    }
}

pub(crate) fn seed_sql(world: &OperationalSqlWorld) -> String {
    match world.state.projection {
        DbProjectionOp::Billing { retained_history } => billing::seed(world, retained_history),
        DbProjectionOp::Cohort { unfinished_jobs } => jobs::seed(world, unfinished_jobs),
        DbProjectionOp::CohortRollup { window_scoped_cap } => audience::seed(world, window_scoped_cap),
        DbProjectionOp::Rollup { retry_fanout } => rollup::seed(world,retry_fanout),
        _ => unreachable!("non-billing projection delegated to billing domain"),
    }
}
