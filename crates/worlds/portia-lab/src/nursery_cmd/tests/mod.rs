//! Unit & integration test suite for `portia_lab::nursery_cmd` (`<= 8` `.rs` files per dir).

pub(super) use super::*;
pub(super) use crate::synth_user::{ChatCompletionRequest, ChatCompletionTransport};
pub(super) use portia_core::Mode;
pub(super) use portia_runtime::StdioQwenWorkerClient;
pub(super) use portia_worlds_extra::rust_ast::offline_sweep::*;

pub(crate) mod bank_distribution;
mod live_clarification;
mod luna_rewriter_tests;
mod offline_sweep_tests;
mod oracle_capture_tests;
pub(in crate::nursery_cmd) use oracle_capture_tests::fixture::checkpoint_worker;
mod scenario_tree_and_lexicon;
mod subagent_channel_tests;
mod subgame_markov_and_playtest_tests;
mod worker_and_cli_tests;

// Shared with the nursery's SQLite oracle regression tests.
#[path = "../../../../portia-nursery/tests/fixtures/mod.rs"]
pub(super) mod archived_oracle;

/// The v5.2 human bank supplies the clinic branches (episode 24), vault archive (16),
/// drift (18) and handle lookups (23, 29). The full v5.2 calibration bank supplies
/// the kiln trajectories (1). Their saved nodes use dense IDs within each excerpt.
pub(super) fn archived_tree(name: &str) -> portia_nursery::ScenarioBranchTree {
    let archived_oracle::ArchivedRooms { world, nodes } = archived_oracle::rooms(name);
    let tree = portia_nursery::ScenarioBranchTree {
        tree_id: name.into(),
        episode_index: 0,
        channel: nodes[0].channel(),
        act: world.spec.act,
        schema_archetype: world.spec.schema_archetype,
        branch_factor: nodes.iter().map(|n| n.coord.branch_slot + 1).max().unwrap(),
        max_depth: nodes.iter().map(|n| n.depth() + 1).max().unwrap(),
        world,
        nodes,
    };
    tree.validate_topology().expect("valid archived scenario");
    tree
}
