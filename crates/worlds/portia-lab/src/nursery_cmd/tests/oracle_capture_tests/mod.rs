//! Procedural `oracle_capture` end-to-end, 20-rule `OrientTrunk` (`40` slots), and `--jobs 3`
//! deterministic parity test submodule.

mod e2e;
pub(super) mod fixture;
mod frontier;
mod operational;
mod parallel_jobs;
mod phase_banks;
mod rollout_reports;
mod signed_wire;

/// Publish two independent calibration roots for the CLI's PostThinkDirect worker smoke.
#[test]
#[ignore = "writes the operator test bank at PORTIA_POSTTHINK_SMOKE_BANK"]
fn write_two_room_postthink_smoke_bank() -> anyhow::Result<()> {
    write_postthink_smoke_bank(None)
}

/// Public SQL histories from the same task family on independent fit and guard seed worlds.
#[test]
#[ignore = "writes the operator test bank at PORTIA_POSTTHINK_SMOKE_BANK"]
fn write_two_dispatch_root_postthink_bank() -> anyhow::Result<()> {
    write_postthink_smoke_bank(Some(
        portia_nursery::procedural_sql::ArcTemplate::DispatchWatermark,
    ))
}

/// Disjoint access and FK cohorts each have two Fit worlds and one independent Guard.
#[test]
#[ignore = "writes the six-world placement fixture at PORTIA_POSTTHINK_SMOKE_BANK"]
fn write_placement_twin_bank() -> anyhow::Result<()> {
    use crate::nursery_cmd::{save_verified_scenario_bank_json, NurseryScenarioBankJson, NURSERY_SCENARIO_BANK_SCHEMA_V4};
    use portia_nursery::procedural_sql::{CalibrationExercise, ObservationForkFamily};
    use portia_nursery::{InteractionChannel, WorldPartition};
    let channel = InteractionChannel::HumanColleague;
    let trees = operational::semantic_trees(
        channel,
        &[(711, 24), (712, 32), (713, 40)],
        &[(714, 24), (721, 32), (715, 40)],
        |family, parent| match family {
            ObservationForkFamily::SessionAccess => parent.is_some_and(|p|
                p.scenario.calibration_exercise == Some(CalibrationExercise::ReadOnly)),
            ObservationForkFamily::RestrictedMutation => parent.is_none(),
            _ => false,
        },
    )?;
    let bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: WorldPartition::CalibrationTrain,
        channel,
        seed: 711,
        trees,
        surface: None,
        luna_seal: None,
        selected_prompt_surface: None,
        rewriter_model: None,
        canonical_intents_by_tree: Default::default(),
    };
    save_verified_scenario_bank_json(&bank, std::path::Path::new(&std::env::var_os("PORTIA_POSTTHINK_SMOKE_BANK")
        .ok_or_else(|| anyhow::anyhow!("missing placement fixture output"))?))
}

fn write_postthink_smoke_bank(
    family: Option<portia_nursery::procedural_sql::ArcTemplate>,
) -> anyhow::Result<()> {
    use anyhow::Context;
    let path = std::path::PathBuf::from(
        std::env::var_os("PORTIA_POSTTHINK_SMOKE_BANK")
            .context("PORTIA_POSTTHINK_SMOKE_BANK must name the output bank")?,
    );
    write_postthink_smoke_bank_at(&path, family, 1)?;
    if let Some(output) = std::env::var_os("PORTIA_POSTTHINK_TABLE_LEXICON") {
        let bank = crate::nursery_cmd::load_scenario_bank_json(&path)?;
        let names: std::collections::BTreeSet<_> =
            bank.trees.iter().flat_map(|tree| tree.world.all_table_names()).collect();
        std::fs::write(output, serde_json::to_vec(&names)?)?;
    }
    Ok(())
}

fn write_postthink_smoke_bank_at(
    path: &std::path::Path,
    family: Option<portia_nursery::procedural_sql::ArcTemplate>,
    arms_per_world: usize,
) -> anyhow::Result<()> {
    use crate::nursery_cmd::{
        build_calibration_scenario_bank, load_scenario_bank_json, save_verified_scenario_bank_json,
        DEFAULT_ORACLE_CAPTURE_SEED,
    };
    use anyhow::Context;
    use std::collections::BTreeMap;
    let world_count = family.map_or(2, |_| {
        portia_nursery::procedural_sql::ArcTemplate::REPORTED.len() + 1
    });
    let mut bank = build_calibration_scenario_bank(
        None,
        world_count,
        // Two independent four-table dispatch catalogs fit in one DESCRIBE each.
        // This seed was selected from catalog cardinality before forwarding any checkpoint.
        if family.is_some() {
            7
        } else {
            DEFAULT_ORACLE_CAPTURE_SEED
        },
        None,
        1,
        false,
    )?;
    // Counterfactual trees of the same procedural world share its seed.
    let mut arms_by_seed = BTreeMap::new();
    bank.trees.retain(|tree| {
        if family.is_some_and(|arc| tree.world.operational().story_arc() != arc) {
            return false;
        }
        let count = arms_by_seed.entry(tree.world.seed()).or_insert(0);
        if *count == arms_per_world {
            return false;
        }
        *count += 1;
        true
    });
    anyhow::ensure!(
        arms_by_seed.len() == 2 && bank.trees.len() == 2 * arms_per_world,
        "expected two independent calibration worlds with {arms_per_world} arms each"
    );
    for tree in &mut bank.trees {
        if family.is_some() {
            anyhow::ensure!(
                tree.world.table_count() == 4,
                "expected one four-table DESCRIBE"
            );
        }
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
    save_verified_scenario_bank_json(&bank, path)?;
    let loaded = load_scenario_bank_json(path)?;
    anyhow::ensure!(
        loaded.trees == bank.trees,
        "persisted calibration roots differ from procedural source"
    );
    Ok(())
}
