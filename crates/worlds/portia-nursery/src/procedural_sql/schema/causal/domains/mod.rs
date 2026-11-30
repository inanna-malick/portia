//! Operational relations for the billing, deployment, analytics, and access-control arcs.
use crate::procedural_sql::{DbProjectionOp, OperationalSqlWorld, WorldPartition};
pub(crate) mod billing;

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
        _ => unreachable!("non-billing projection delegated to billing domain"),
    }
}

pub(crate) fn seed_sql(world: &OperationalSqlWorld) -> String {
    match world.state.projection {
        DbProjectionOp::Billing { retained_history } => billing::seed(world, retained_history),
        _ => unreachable!("non-billing projection delegated to billing domain"),
    }
}
