//! Archived oracle regression inputs. The JSON contains only the queried rooms and
//! their physical world specifications; every grade still runs the current SQLite oracle.
use portia_nursery::procedural_sql::{
    BranchTaskKind, ProceduralSqlWorld, ProceduralWorldSpec, ScenarioBranchNode,
};
use std::{collections::BTreeMap, sync::OnceLock};

#[derive(serde::Deserialize)]
struct Fixture {
    spec: ProceduralWorldSpec,
    world: Option<ProceduralSqlWorld>,
    nodes: Vec<ScenarioBranchNode>,
}

fn fixture(name: &str) -> &'static Fixture {
    static FIXTURES: OnceLock<BTreeMap<String, Fixture>> = OnceLock::new();
    &FIXTURES
        .get_or_init(|| serde_json::from_str(include_str!("legacy_oracle_nodes.json")).unwrap())
        [name]
}

pub struct ArchivedRooms {
    pub world: ProceduralSqlWorld,
    pub nodes: Vec<ScenarioBranchNode>,
}

pub fn rooms(name: &str) -> ArchivedRooms {
    let archived = fixture(name);
    ArchivedRooms {
        world: archived
            .world
            .clone()
            .unwrap_or_else(|| ProceduralSqlWorld::new(archived.spec.clone())),
        nodes: archived.nodes.clone(),
    }
}

pub fn room(name: &str, task: &BranchTaskKind) -> ScenarioBranchNode {
    fixture(name)
        .nodes
        .iter()
        .find(|node| &node.task_kind == task)
        .expect("task in named regression fixture")
        .clone()
}
