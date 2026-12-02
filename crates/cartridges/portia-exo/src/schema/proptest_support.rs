//! Shared adversarial `proptest` leaf strategies and `collapse_frames` key-permuted tool wire
//! generators for `portia-exo`.

pub use portia_core::coords::proptest_support::{
    arb_hostile_json_string, arb_hostile_tml_string, arb_loop_site_coord,
};

use super::declare_algebra::sample_permuted_tool_wire_json;
use super::ToolSchemaDef;
use crate::types::{ActorId, WorkspaceRelPath};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;

/// Adversarial valid [`ActorId`] generator covering `"root"`, `-`/`_` boundaries, and nested `/` hierarchies.
pub fn arb_actor_id() -> BoxedStrategy<ActorId> {
    let seg = "[A-Za-z0-9][A-Za-z0-9_-]{0,11}";
    prop_oneof![
        1 => Just(ActorId::root()),
        6 => proptest::collection::vec(seg, 1..=4).prop_map(|parts| {
            let joined = parts.join("/");
            ActorId::new(joined).unwrap_or_else(|_| ActorId::root())
        }),
    ]
    .boxed()
}

/// Adversarial valid [`WorkspaceRelPath`] generator covering `"."`, nested directories, spaces,
/// punctuation, hidden files, and unicode segments.
pub fn arb_workspace_rel_path() -> BoxedStrategy<WorkspaceRelPath> {
    let seg = prop_oneof![
        "[a-zA-Z0-9_-]{1,12}",
        "\\.[a-zA-Z0-9_-]{1,10}",
        "[a-zA-Z0-9]{1,6} [a-zA-Z0-9_-]{1,6}\\.py",
        "mod_[\\u{00e9}\\u{03b1}\\u{03b2}a-z]{1,6}\\.rs",
    ];
    prop_oneof![
        1 => Just(WorkspaceRelPath::root_dot()),
        6 => proptest::collection::vec(seg, 1..=4).prop_map(|parts| {
            let joined = parts.join("/");
            WorkspaceRelPath::new(joined).unwrap_or_else(|_| WorkspaceRelPath::root_dot())
        }),
    ]
    .boxed()
}

/// Lower `def` via [`sample_permuted_tool_wire_json`] (`collapse_frames`) into an adversarial
/// key-permuted direct JSON object strategy (`{...}`, zero `{"name","args"}` wrapper).
pub fn arbitrary_permuted_tool_wire_json(def: &ToolSchemaDef) -> BoxedStrategy<String> {
    let owned_def = def.clone();
    (
        any::<u64>(),
        proptest::collection::vec(arb_hostile_json_string(), 1..=4),
    )
        .prop_map(move |(seed, pool)| sample_permuted_tool_wire_json(&owned_def, seed, &pool))
        .boxed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::automaton::parse_channel_payload;
    use crate::schema::all_exo_tool_schemas;
    use crate::schema::declare_algebra::{
        arbitrary_permuted_tool_wire_json as declare_arb_wire, render_exo_tool_declare_json,
        EXO_TOOL_DECLARE_JSON,
    };

    #[test]
    fn exo_declare_json_matches_canonical_byte0_const() {
        assert_eq!(render_exo_tool_declare_json(), EXO_TOOL_DECLARE_JSON);
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 32,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn prop_actor_id_and_rel_path_bijections_hold(
            actor in arb_actor_id(),
            rel in arb_workspace_rel_path(),
        ) {
            let bookmark = actor.to_jj_bookmark();
            prop_assert_eq!(ActorId::from_jj_bookmark(&bookmark), Ok(actor.clone()));
            let slug = actor.to_workspace_slug();
            prop_assert_eq!(ActorId::from_workspace_slug(&slug), Ok(actor));
            prop_assert_eq!(WorkspaceRelPath::new(rel.as_str()), Ok(rel));
        }

        #[test]
        fn prop_schema_collapsed_permuted_wire_decodes_strictly(
            (channel, wire) in proptest::strategy::Union::new(
                all_exo_tool_schemas()
                    .into_iter()
                    .map(|def| {
                        let ch = def.channel;
                        declare_arb_wire(&def).prop_map(move |w| (ch, w))
                    })
                    .collect::<Vec<_>>()
            )
        ) {
            prop_assert!(
                parse_channel_payload(portia_core::exo::ExoWireProfile::LegacyJson, channel, &wire).is_ok(),
                "rejected wire on {channel}: {wire}"
            );
        }
    }
}
