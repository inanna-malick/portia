//! Operator replay of the full sealed calibration surfaces.
use crate::bank_distribution::assert_calibration_distribution;
use std::collections::BTreeSet;
use portia_lab::nursery_cmd::scenario_tree::StoredPromptSurface;
use portia_nursery::procedural_sql::InteractionChannel;

#[test]
#[ignore = "full live SQLite replay and shadow grading of the sealed colleague bank"]
fn signed_operational_banks_preserve_both_fold_distributions_colleague_luna() -> anyhow::Result<()> {
    verify_signed_calibration(InteractionChannel::HumanColleague, "calibration_operational_24w_colleague.json", StoredPromptSurface::Luna)
}

#[test]
#[ignore = "full live SQLite replay and shadow grading of the sealed canonical colleague surface"]
fn signed_operational_banks_preserve_both_fold_distributions_colleague_canonical() -> anyhow::Result<()> {
    verify_signed_calibration(InteractionChannel::HumanColleague, "calibration_operational_24w_colleague.json", StoredPromptSurface::Canonical)
}

#[test]
#[ignore = "full live SQLite replay and shadow grading of the sealed IPC bank"]
fn signed_operational_banks_preserve_both_fold_distributions_subagent() -> anyhow::Result<()> {
    verify_signed_calibration(InteractionChannel::SubagentIpc, "calibration_operational_24w_subagent.json", StoredPromptSurface::Canonical)
}


fn verify_signed_calibration(expected_channel: InteractionChannel, calibration: &str, surface: portia_lab::nursery_cmd::scenario_tree::StoredPromptSurface) -> anyhow::Result<()> {
    use anyhow::Context;
    use sha2::{Digest, Sha256};
    let dir = std::env::var_os("PORTIA_SEALED_NURSERY_BANK_DIR").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank"));
    let path = dir.join(calibration);
    let mut train = portia_lab::load_scenario_bank_json(&path)?;
    train.select_prompt_surface(Some(surface))?;
    assert_eq!(train.channel, expected_channel);
    assert_calibration_distribution(&train);
    let identity = train.content_identity()?;
    portia_lab::verify_scenario_bank_sqlite_h0(&train)
        .with_context(|| format!("verifying all rooms in {calibration} ({})", identity.bank_content_sha256))?;
    let rooms: usize = train.trees.iter().map(|tree| tree.nodes.len()).sum();
    let seeds: BTreeSet<_> = train.trees.iter().map(|tree| tree.world.seed()).collect();
    println!("{}", serde_json::json!({
        "bank": calibration,
        "prompt_surface": surface,
        "bank_content_sha256": identity.bank_content_sha256,
        "file_sha256": format!("{:x}", Sha256::digest(std::fs::read(&path)?)),
        "channel": train.channel,
        "partition": train.partition,
        "independent_worlds": seeds.len(),
        "trees": train.trees.len(),
        "rooms_replayed_and_graded": rooms,
    }));
    Ok(())
}
