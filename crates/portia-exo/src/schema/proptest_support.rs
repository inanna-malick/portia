//! Shared adversarial `proptest` leaf strategies for `portia-exo` (`ADR-15`).
//!
//! Exposes hostile string, `ActorId`, `WorkspaceRelPath`, and `LoopSiteCoord` generators so
//! downstream `Tests_i` worktrees never fall back to sanitized `[a-z0-9_]+` toy inputs.

pub use portia_core::coords::proptest_support::{
    arb_hostile_json_string, arb_hostile_tml_string, arb_loop_site_coord,
};

use crate::types::{ActorId, WorkspaceRelPath};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;

/// Adversarial valid [`ActorId`] generator covering `"root"`, `-`/`_` boundaries, and nested `/` hierarchies (`ADR-02`, `ADR-15`).
pub fn arb_actor_id() -> BoxedStrategy<ActorId> {
    let seg = "[A-Za-z0-9][A-Za-z0-9_-]{0,11}";
    prop_oneof![
        2 => Just(ActorId::root()),
        5 => proptest::collection::vec(seg, 1..=4).prop_map(|parts| {
            let joined = parts.join("/");
            ActorId::new(joined).unwrap_or_else(|_| ActorId::root())
        }),
    ]
    .boxed()
}

/// Adversarial valid [`WorkspaceRelPath`] generator covering `"."`, nested directories, spaces,
/// punctuation, hidden files, and unicode segments (`ADR-15`).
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
