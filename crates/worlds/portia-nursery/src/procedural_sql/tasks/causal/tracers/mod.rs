//! Three-beat operational turns lowered into the ordinary live SQL node and evidence ledger.
use crate::procedural_sql::schema::causal::tracers::Tracer;
use crate::procedural_sql::{
    AskObservedFact, BranchNodeCoord, CausalTurn, DbProjectionOp, NodeOracleSpec,
    NodeWorldState, PredicateBoundary, PredicateMutant, ProceduralSqlWorld, ScenarioBranchNode,
    SessionEnvelope, StoryBeat,
};
use portia_sql::SqlScalar;

mod dispatch;
mod receiving;
#[cfg(test)]
mod tests;

pub(crate) struct Turn {
    causal: CausalTurn,
    request: String,
    oracle: NodeOracleSpec,
    reply: String,
}

impl Tracer {
    fn read(&self, sql: &str, tables: &[&str]) -> NodeOracleSpec {
        NodeOracleSpec::ReadQuery {
            reference_sql: self.sql(sql),
            ordered: false,
            required_tables: tables.iter().map(|name| self.name(name)).collect(),
        }
    }

    fn mutant(&self, kind: PredicateBoundary, sql: &str) -> PredicateMutant {
        PredicateMutant {
            kind,
            sql: self.sql(sql),
        }
    }

    fn fact(&self, table: &str, column: &str, value: SqlScalar) -> AskObservedFact {
        AskObservedFact {
            table: self.name(table),
            column: self.name(column),
            value,
        }
    }


}

pub(crate) fn node(
    world: &ProceduralSqlWorld,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let t = Tracer::from_world(world.operational().expect("operational tracer node"));
    let turn = match t.projection {
        DbProjectionOp::Dispatch {
            frontier,
            observed_miss,
        } => dispatch::turn(&t, beat, frontier, observed_miss),
        DbProjectionOp::Receiving { evidence } => receiving::turn(&t, beat, evidence, world.partition()),
        _ => unreachable!("this family uses a different story"),
    };
    let mut node = ScenarioBranchNode::operational(
        coord,
        session,
        entering,
        turn.causal,
        turn.oracle,
        turn.request,
    );
    node.ask_reply = Some(turn.reply);
    node
}
