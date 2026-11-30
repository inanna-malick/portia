//! Frozen inputs for legacy physical-graph and receipt regressions. Production
//! generators never import these rooms. Tests create SQLite from the original
//! schema specifications and replay the saved SQL against the actual backend.
use crate::procedural_sql::{BranchTaskKind, ProceduralSqlWorld, ScenarioBranchNode, SessionEnvelope};
use std::{collections::BTreeMap, sync::OnceLock};

pub(super) fn named(name: &str) -> ScenarioBranchNode {
    static ROOMS: OnceLock<BTreeMap<String, ScenarioBranchNode>> = OnceLock::new();
    let rooms = ROOMS.get_or_init(|| {
        serde_json::from_str(include_str!("../../../tests/fixtures/archived_oracle_rooms.json"))
            .expect("invalid archived oracle regression rooms")
    });
    rooms.get(name).unwrap_or_else(|| panic!("missing archived oracle room {name}")).clone()
}

pub(super) fn for_case(
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    task: &BranchTaskKind,
) -> ScenarioBranchNode {
    let key = format!(
        "{} {:?} {:?} {:?} {} {} {:?} {:?}",
        world.partition().as_str(),
        world.spec.topology,
        world.spec.pk_storage,
        world.spec.quoting,
        world.seed(),
        task.slug(),
        session.access_mode,
        session.actor.schema_visibility,
    );
    named(&key)
}
