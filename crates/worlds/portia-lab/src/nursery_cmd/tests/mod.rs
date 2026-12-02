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
pub(in crate::nursery_cmd) use oracle_capture_tests::fixture::{checkpoint_worker, write_procedural_oracle_worker_for_rooms};
mod scenario_tree_and_lexicon;
mod subagent_channel_tests;
mod subgame_markov_and_playtest_tests;
mod worker_and_cli_tests;
