//! Unit & integration test suite for `portia_lab::nursery_cmd` (`<= 350` LOC per file, pure
//! `portia-runtime` + `portia-compiler` + `portia-sql` dependencies).

pub(super) use super::*;
pub(super) use portia_core::LayerIndex;
pub(super) use portia_nursery::nursery_scenario::{DomainSkin, ScenarioLanguage};
pub(super) use portia_nursery::roguelite_lattice::RogueliteStressVector;

mod beam_tree_mock;
mod beam_tree_suite;
mod lexicon_and_matrix_pool;
mod live_openai_sweep_tests;
mod offline_sweep_tests;
mod oracle_capture_e2e;
mod oracle_capture_fixture;
mod oracle_capture_roots_and_jobs;
mod worker_and_cli_tests;
