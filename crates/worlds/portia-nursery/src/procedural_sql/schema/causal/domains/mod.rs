//! Operational relations for the billing, deployment, analytics, and access-control arcs.
use crate::procedural_sql::{DbProjectionOp, OperationalSqlWorld, WorldPartition};
pub(crate) mod audience;
pub(crate) mod billing;
pub(crate) mod jobs;
pub(crate) mod rollup;
mod witnesses;
pub(crate) mod workspace;
pub(crate) use witnesses::verify_witnesses;

/// Fictional place names shared by an organization's branches and its operating area.
fn place(partition: WorldPartition, key: u64) -> String {
    let roots = match partition {
        WorldPartition::CalibrationTrain => ["Alder", "Briar", "Elm", "Fern", "Hazel", "Larch", "Maple", "Moss", "Oak", "Pine", "Reed", "Willow"],
        WorldPartition::HeldOutEval => ["Ash", "Birch", "Cedar", "Clear", "Copper", "Flint", "Gold", "Iron", "Lime", "Rose", "Silver", "Stone"],
    };
    let endings = ["bank", "bourne", "bridge", "brook", "burn", "combe", "crest", "dale", "field", "ford", "haven", "hill", "mere", "ridge", "vale", "wick"];
    format!("{}{}", roots[(key % 12) as usize], endings[((key >> 16) % 16) as usize])
}

fn organization(w: &OperationalSqlWorld, legacy: &str, anodyne_stem: &str, trades: &[&str]) -> String {
    w.public_label(legacy, ' ', anodyne_stem, 0, |key| {
        format!("{} {}", place(w.partition, key), trades[((key >> 32) % trades.len() as u64) as usize])
    })
}

fn project(w: &OperationalSqlWorld, kind: &str, anodyne_stem: &str, codenames: &[&str]) -> String {
    w.public_label(kind, '-', anodyne_stem, 0, |key| {
        let name = codenames[(key % codenames.len() as u64) as usize];
        let series = 1 + ((key >> 24) % 99);
        format!("{kind} {name}-{series:02}")
    })
}

pub(super) fn dimensions(world: &OperationalSqlWorld) -> (i64, i64) {
    let partition = match world.partition {
        WorldPartition::CalibrationTrain => 1,
        WorldPartition::HeldOutEval => 2,
    };
    let key = partition * 1_000_000_000 + (world.seed % 900_000) as i64 * 1000;
    (key, i64::from(world.state.operational_rows.get()))
}

pub(crate) fn ddl_sql(world: &OperationalSqlWorld) -> String {
    match world.state.projection {
        DbProjectionOp::Billing { .. } => billing::ddl(world),
        DbProjectionOp::BillingRemittance { .. } => billing::remittance::ddl(world),
        DbProjectionOp::Cohort { .. } => jobs::ddl(world),
        DbProjectionOp::CohortRollup { .. } => audience::ddl(world),
        DbProjectionOp::Rollup { .. } => rollup::ddl(world),
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => workspace::ddl(world),
        DbProjectionOp::Transfer { .. } | DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            unreachable!("handled by the selected physical domain")
        }
    }
}

pub(crate) fn seed_sql(world: &OperationalSqlWorld) -> String {
    match world.state.projection {
        DbProjectionOp::Billing { retained_history } => billing::seed(world, retained_history),
        DbProjectionOp::BillingRemittance { allocation } => billing::remittance::seed(world, allocation),
        DbProjectionOp::Cohort { unfinished_jobs } => jobs::seed(world, unfinished_jobs),
        DbProjectionOp::CohortRollup { window_scoped_cap } => {
            audience::seed(world, window_scoped_cap)
        }
        DbProjectionOp::Rollup { retry_fanout, period_closed } => rollup::seed(world, retry_fanout, period_closed),
        DbProjectionOp::Workspace { open_invoice, .. } => workspace::seed(world, open_invoice),
        DbProjectionOp::WorkspaceDirectory { .. } => workspace::seed(world, false),
        DbProjectionOp::Transfer { .. } | DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            unreachable!("handled by the selected physical domain")
        }
    }
}

pub(crate) fn domain_slug(world: &OperationalSqlWorld) -> String {
    let family = match world.state.projection {
        DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. } => billing::names(world).account[0],
        DbProjectionOp::Cohort { .. } => jobs::names(world).release[0],
        DbProjectionOp::CohortRollup { .. } => audience::names(world).window[0],
        DbProjectionOp::Rollup { .. } => rollup::names(world).group[0],
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => workspace::names(world).account[0],
        DbProjectionOp::Transfer { .. } | DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            unreachable!("handled by the selected physical domain")
        }
    };
    let (base, _) = dimensions(world);
    let site = if matches!(world.state.projection, DbProjectionOp::CohortRollup { .. }) {
        base + 1
    } else {
        base
    };
    format!("{family}_{site}")
}
