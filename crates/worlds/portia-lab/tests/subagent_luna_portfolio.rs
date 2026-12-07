//! Subagent IPC, Luna rewrite, and calibration surface integration portfolio.
#[path = "fixtures/oracle_capture/mod.rs"]
mod fixture;
#[path = "fixtures/bank_distribution.rs"]
mod bank_distribution;

use anyhow::Result;
use portia_core::Mode;
use portia_lab::nursery_cmd::*;
use portia_lab::synth_user::*;
use portia_nursery::procedural_sql::*;

#[path = "subagent_luna_cases/subagent_channel_tests.rs"]
mod subagent_channel_tests;
#[path = "subagent_luna_cases/luna_rewriter_tests.rs"]
mod luna_rewriter_tests;
#[path = "subagent_luna_cases/bank_distribution_tests.rs"]
mod bank_distribution_tests;

#[test]
fn small_calibration_luna_banks_have_eligible_edits_for_every_public_prefix() -> anyhow::Result<()> {
    let mut trees = calibration_corpus_for_channel(
        InteractionChannel::HumanColleague,
        None,
        6,
        DEFAULT_ORACLE_CAPTURE_SEED,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    portia_lab::test_support::author_personas(&mut trees)?;
    portia_lab::test_support::check_public_prefixes(&trees)
}
