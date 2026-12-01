//! Procedural `oracle_capture` end-to-end, 20-rule `OrientTrunk` (`40` slots), and `--jobs 3`
//! deterministic parity test submodule.

mod e2e;
pub(super) mod fixture;
mod operational;
mod parallel_jobs;
mod signed_wire;

/// Publish two independent calibration roots for the CLI's PostThinkDirect worker smoke.
#[test]
#[ignore = "writes the operator test bank at PORTIA_POSTTHINK_SMOKE_BANK"]
fn write_two_room_postthink_smoke_bank() -> anyhow::Result<()> {
    use crate::nursery_cmd::{
        build_calibration_scenario_bank, load_scenario_bank_json, save_verified_scenario_bank_json,
        DEFAULT_ORACLE_CAPTURE_SEED,
    };
    use anyhow::Context;
    use std::{collections::BTreeSet, path::PathBuf};

    let path = PathBuf::from(
        std::env::var_os("PORTIA_POSTTHINK_SMOKE_BANK")
            .context("PORTIA_POSTTHINK_SMOKE_BANK must name the output bank")?,
    );
    let mut bank =
        build_calibration_scenario_bank(None, 2, DEFAULT_ORACLE_CAPTURE_SEED, None, 1, false)?;
    // Counterfactual trees of the same procedural world share its seed.
    let mut seeds = BTreeSet::new();
    bank.trees.retain(|tree| seeds.insert(tree.world.seed()));
    anyhow::ensure!(
        bank.trees.len() == 2,
        "expected two independent calibration worlds"
    );
    for tree in &mut bank.trees {
        let root = tree.nodes.first().context("calibration tree has no root")?;
        anyhow::ensure!(
            root.node_id() == 0 && root.depth() == 0 && root.parent_node_id().is_none(),
            "invalid root for calibration tree {}",
            tree.tree_id
        );
        tree.nodes.truncate(1);
        tree.max_depth = 1;
        tree.branch_factor = 1;
    }
    save_verified_scenario_bank_json(&bank, &path)?;
    let loaded = load_scenario_bank_json(&path)?;
    anyhow::ensure!(
        loaded.trees == bank.trees,
        "persisted calibration roots differ from procedural source"
    );
    Ok(())
}
