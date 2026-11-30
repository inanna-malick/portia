//! Three-beat operational scenarios lowered into ordinary nursery query and write oracles.
use crate::procedural_sql::*;
mod audience;
pub(crate) use audience::claim_boundaries as audience_claim_boundaries;
pub(crate) mod billing;
mod jobs;
mod rollup;
#[cfg(test)]
mod tests;
mod workspace;

pub(super) fn read(sql: String, tables: &[&str]) -> NodeOracleSpec {
    read_with_order(sql, tables, false)
}

pub(super) fn read_with_order(sql: String, tables: &[&str], ordered: bool) -> NodeOracleSpec {
    NodeOracleSpec::ReadQuery {
        reference_sql: sql,
        ordered,
        required_tables: tables.iter().map(|s| (*s).to_owned()).collect(),
    }
}

pub(super) fn mutant(kind: PredicateBoundary, sql: String) -> PredicateMutant {
    PredicateMutant { kind, sql }
}

pub(crate) fn node(
    world: &ProceduralSqlWorld,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let world = world.operational().expect("operational scenario");
    match world.state.projection {
        DbProjectionOp::BillingRemittance { .. } => billing::node(world, true, beat, coord, session, entering),
        DbProjectionOp::Billing { retained_history } => {
            billing::node(world, retained_history, beat, coord, session, entering)
        }
        DbProjectionOp::Cohort { unfinished_jobs } => {
            jobs::node(world, unfinished_jobs, beat, coord, session, entering)
        }
        DbProjectionOp::CohortRollup { window_scoped_cap } => {
            audience::node(world, window_scoped_cap, beat, coord, session, entering)
        }
        DbProjectionOp::Rollup { .. } => rollup::node(world, beat, coord, session, entering),
        DbProjectionOp::Workspace { open_invoice, .. } => {
            workspace::node(world, open_invoice, beat, coord, session, entering)
        }
        DbProjectionOp::WorkspaceDirectory { .. } => workspace::node(world, false, beat, coord, session, entering),
        DbProjectionOp::Transfer { .. } | DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            unreachable!("handled by the selected physical domain")
        }
    }
}
