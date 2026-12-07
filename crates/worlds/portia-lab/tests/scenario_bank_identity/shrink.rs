#[path = "worker.rs"]
mod worker;

use super::{pass, read, write};
use anyhow::Result;
use portia_lab::{
    load_scenario_bank_json, nursery_cmd::shrink_failures_with_worker,
    save_verified_scenario_bank_json, NurseryScenarioBankJson, ProceduralTreeRunConfig,
};
use portia_nursery::procedural_sql::{
    tree::try_operational_tree, CausalWorldState, DbProjectionOp, EntityNameStyle,
    OperationalDisturbances, OperationalWorldPurpose, ProceduralSqlWorld, RowShrinkPolicy,
    ScenarioControl, WorldPartition,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs, path::Path};
use worker::{ScriptedWorker, TransportFault};

const MODEL: &str = "Qwen/Qwen3.5-0.8B";
const SOURCE_EPISODE: usize = 8;
const SOURCE_SEED: u64 = 72;

fn authored_bank(
    purpose: OperationalWorldPurpose,
    projection: DbProjectionOp,
    disturbances: OperationalDisturbances,
) -> Result<NurseryScenarioBankJson> {
    let (mut bank, _) = super::physical_dispatch_bank(WorldPartition::HeldOutEval, 71);
    let world = ProceduralSqlWorld::for_purpose(
        purpose,
        SOURCE_SEED,
        CausalWorldState::new(projection, 152u16.try_into()?, disturbances)
            .with_entity_names(EntityNameStyle::AnodyneFixture),
    )?;
    bank.trees
        .push(try_operational_tree(world, bank.channel, SOURCE_EPISODE)?);
    portia_lab::test_support::author_personas(&mut bank.trees)?;
    Ok(bank)
}

fn billing_bank() -> Result<NurseryScenarioBankJson> {
    // Both customer tickets use billing facts that survive removal of the postings ledger.
    authored_bank(
        OperationalWorldPurpose::Control(ScenarioControl::ContextSwitchHygiene),
        DbProjectionOp::Billing {
            retained_history: true,
        },
        OperationalDisturbances {
            nullable_facet: true,
            linked_history: true,
            join_fanout: true,
            ..Default::default()
        },
    )
}

/// Capture a bound reference report and mark its selected room as the historical failure.
fn failure_report(dir: &Path, episode: usize, node: usize) {
    pass(
        dir,
        &[
            "--load-bank-json",
            "source.json",
            "--self-check",
            "--model",
            MODEL,
            "--prompt-surface",
            "canonical",
            "--max-turns",
            "2",
            "--only-episode",
            &episode.to_string(),
            "--only-node",
            &node.to_string(),
            "--out-json",
            "history.json",
        ],
    );
    let mut report = read(dir, "history.json");
    let episodes = report["episodes"].as_array_mut().unwrap();
    assert_eq!(episodes.len(), 1);
    let nodes = episodes[0]["nodes"].as_array_mut().unwrap();
    let target = nodes.iter_mut().find(|n| n["node_id"] == node).unwrap();
    target["verdict"] = json!({"failed": {"failure": "result_mismatch"}});
    write(dir, "history.json", &report);
}

fn run(
    dir: &Path,
    budget: usize,
    fails: impl Fn(OperationalDisturbances) -> bool,
) -> Result<Value> {
    run_with_fault(dir, budget, fails, TransportFault::None)
}

fn run_with_fault(
    dir: &Path,
    budget: usize,
    fails: impl Fn(OperationalDisturbances) -> bool,
    fault: TransportFault,
) -> Result<Value> {
    let mut bank = load_scenario_bank_json(&dir.join("source.json"))?;
    bank.select_prompt_surface(Some(
        portia_lab::nursery_cmd::StoredPromptSurface::Canonical,
    ))?;
    let config = ProceduralTreeRunConfig {
        model: MODEL.into(),
        load_bank_path: Some(dir.join("source.json")),
        loaded_bank: Some(bank),
        max_turns: 37,
        structural_only: true,
        ..Default::default()
    };
    let mut calls = BTreeSet::new();
    let report = shrink_failures_with_worker(
        &config,
        &dir.join("history.json"),
        &dir.join("twins.json"),
        Some(&dir.join("pairs.json")),
        RowShrinkPolicy::PreserveRows,
        budget,
        |tree, target| {
            let state = *tree.world.causal_state();
            assert!(
                calls.insert((tree.episode_index, target, state)),
                "repeated worker evaluation: {state:?}"
            );
            let mut worker = ScriptedWorker::lineage(tree, target, fails(state.disturbances))?;
            worker.fault = fault;
            Ok(worker)
        },
    )?;
    let receipt = serde_json::to_value(report)?;
    assert_eq!(receipt, read(dir, "pairs.json"));
    assert_eq!(receipt["outcomes"].as_array().unwrap().len(), 1);
    assert_eq!(receipt["outcomes"][0]["eval_count"], calls.len());
    Ok(receipt)
}

#[test]
fn proptest_valuetree_shrinker_isolates_hamming1_boundary_twin_and_exports_valid_bank() -> Result<()>
{
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let bank = billing_bank()?;
    save_verified_scenario_bank_json(&bank, &dir.join("source.json"))?;
    let original = read(dir, "source.json");
    assert!(original["trees"]
        .as_array()
        .unwrap()
        .iter()
        .all(|t| t.get("source_episode_index").is_none()));
    assert!(original["bank_inventory"]
        .as_object()
        .unwrap()
        .values()
        .all(|entry| entry.get("source_episode_index").is_none()));
    failure_report(dir, SOURCE_EPISODE, 1);
    let first = run(dir, 24, |axes| axes.join_fanout)?;
    assert_eq!(first["source_max_turns"], 2);
    assert_eq!(first["max_turns"], 2);
    assert_eq!(first["prompt_surface"], "canonical");
    let outcome = &first["outcomes"][0];
    let effective_max_turns = bank.trees[1].world.table_count() + 12;
    assert_eq!(outcome["effective_max_turns"], effective_max_turns);
    assert_eq!(outcome["outcome"], "isolated_twin", "{outcome:#}");
    assert_eq!(outcome["episode_index"], SOURCE_EPISODE);
    assert_eq!(outcome["node_id"], 1);
    assert_eq!(outcome["eval_count"], 4);
    for entry in outcome["trace"].as_array().unwrap() {
        let state: CausalWorldState = serde_json::from_value(entry["state"].clone())?;
        assert_eq!(
            entry["grade"],
            if state.disturbances.join_fanout {
                "fail"
            } else {
                "pass"
            }
        );
        let modes = entry["modes"].as_array().unwrap();
        assert!(modes.contains(&json!("Read")));
        assert_eq!(modes.last(), Some(&json!("Result")));
    }
    assert_eq!(outcome["flipped_coordinate"], "join_fanout");
    assert_eq!(outcome["pass_episode_index"], 0);
    assert_eq!(outcome["fail_episode_index"], 1);
    assert_eq!(
        first["source_report_sha256"],
        format!("{:x}", Sha256::digest(fs::read(dir.join("history.json"))?))
    );
    assert_eq!(first["source_bank_sha256"], original["bank_content_sha256"]);
    assert_eq!(first["issued_bank_sha256"], original["bank_content_sha256"]);

    let twins = load_scenario_bank_json(&dir.join("twins.json"))?;
    assert_eq!(twins.trees.len(), 2);
    assert!(twins
        .trees
        .iter()
        .all(|arm| arm.world.table_count() + 12 < effective_max_turns));
    assert_ne!(twins.trees[0].tree_id, twins.trees[1].tree_id);
    let root = bank.trees[1].world.causal_state();
    for (i, tree) in twins.trees.iter().enumerate() {
        assert_eq!(tree.episode_index, i);
        assert_eq!(tree.source_episode_index, Some(SOURCE_EPISODE));
        assert_eq!(tree.world.seed(), SOURCE_SEED);
        assert_eq!(
            *tree.world.causal_state(),
            CausalWorldState {
                disturbances: OperationalDisturbances {
                    join_fanout: i == 1,
                    ..Default::default()
                },
                ..*root
            }
        );
        assert_eq!(
            tree.nodes[1].public_commission_source,
            bank.trees[1].nodes[1].public_commission_source
        );
        assert_eq!(
            tree.nodes[1].user_prompt,
            bank.trees[1].nodes[1].user_prompt
        );
    }
    let published = read(dir, "twins.json");
    assert_eq!(first["out_bank_sha256"], published["bank_content_sha256"]);
    for tree in &twins.trees {
        assert_eq!(
            published["bank_inventory"][&tree.tree_id]["source_episode_index"],
            SOURCE_EPISODE
        );
    }
    pass(
        dir,
        &[
            "--load-bank-json",
            "twins.json",
            "--self-check",
            "--out-json",
            "reference.json",
        ],
    );
    let h0 = read(dir, "reference.json");
    assert_eq!(
        h0["overall"]["nodes"],
        twins.trees.iter().map(|t| t.nodes.len()).sum::<usize>()
    );
    assert_eq!(h0["overall"]["passed"], h0["overall"]["nodes"]);
    assert_eq!(h0["overall"]["pass_rate"], 1.0);
    assert_eq!(h0["bank_content_sha256"], first["out_bank_sha256"]);
    assert_eq!(h0["realization_sha256"].as_str().unwrap().len(), 64);
    let bytes = fs::read(dir.join("pairs.json"))?;
    assert_eq!(first, run(dir, 24, |axes| axes.join_fanout)?);
    assert_eq!(bytes, fs::read(dir.join("pairs.json"))?);
    let mut tampered = published;
    tampered["trees"][0]["source_episode_index"] = json!(9);
    write(dir, "tampered.json", &tampered);
    let error = load_scenario_bank_json(&dir.join("tampered.json")).unwrap_err();
    assert!(format!("{error:#}").contains("SHA-256"), "{error:#}");
    let mut stale_report = read(dir, "history.json");
    stale_report["bank_content_sha256"] = json!("0".repeat(64));
    write(dir, "history.json", &stale_report);
    let error = run(dir, 24, |_| {
        panic!("authenticated input must be checked before worker launch")
    })
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("does not match supplied scenario bank"),
        "{error:#}"
    );
    assert_eq!(bytes, fs::read(dir.join("pairs.json"))?);
    Ok(())
}

#[test]
fn floor_budget_and_nonreproducing_root_have_distinct_receipts() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    save_verified_scenario_bank_json(&billing_bank()?, &dir.join("source.json"))?;
    failure_report(dir, SOURCE_EPISODE, 1);
    let measured =
        |budget, fail| -> Result<Value> { Ok(run(dir, budget, |_| fail)?["outcomes"][0].clone()) };
    let floor = measured(24, true)?;
    assert_eq!(floor["outcome"], "floor_still_fails");
    assert_eq!(floor["eval_count"], 4);
    let state: CausalWorldState = serde_json::from_value(floor["minimal_fail_state"].clone())?;
    assert_eq!(state.disturbances, OperationalDisturbances::default());
    let budget = measured(1, true)?;
    assert_eq!(budget["outcome"], "budget_exhausted");
    assert_eq!(budget["eval_count"], 1);
    let root = measured(24, false)?;
    assert_eq!(root["outcome"], "non_reproducible_at_root");
    assert_eq!(root["eval_count"], 1);
    Ok(())
}

#[test]
fn pinned_transfer_archive_skips_worker_launch_through_operator_cli() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    pass(
        dir,
        &[
            "--act",
            "transfer",
            "--bank-only",
            "--save-bank-json",
            "source.json",
        ],
    );
    failure_report(dir, 0, 0);
    pass(
        dir,
        &[
            "--load-bank-json",
            "source.json",
            "--model",
            MODEL,
            "--prompt-surface",
            "canonical",
            "--shrink-failures-from",
            "history.json",
            "--structural-only",
            "--out-bank-json",
            "twins.json",
            "--out-shrink-report-json",
            "pairs.json",
        ],
    );
    let receipt = read(dir, "pairs.json");
    assert_eq!(receipt["outcomes"][0]["outcome"], "skipped_pinned_transfer");
    assert_eq!(receipt["outcomes"][0]["eval_count"], 0);
}

#[test]
fn standard_public_treatment_uses_authored_episode_after_twin_reindexing() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let bank = authored_bank(
        OperationalWorldPurpose::Standard,
        DbProjectionOp::Rollup {
            retry_fanout: false,
            period_closed: false,
        },
        OperationalDisturbances {
            join_fanout: true,
            ..Default::default()
        },
    )?;
    let treatment = bank.trees[1].nodes[0]
        .public_commission_source
        .as_ref()
        .unwrap()
        .treatment;
    assert!(treatment.is_some());
    save_verified_scenario_bank_json(&bank, &dir.join("source.json"))?;
    failure_report(dir, SOURCE_EPISODE, 1);
    let receipt = run(dir, 2, |axes| axes.join_fanout)?;
    assert_eq!(
        receipt["outcomes"][0]["outcome"], "isolated_twin",
        "{receipt:#}"
    );
    let twins = load_scenario_bank_json(&dir.join("twins.json"))?;
    assert_eq!(twins.trees.len(), 2);
    for (i, tree) in twins.trees.iter().enumerate() {
        assert_eq!(tree.episode_index, i);
        assert_eq!(tree.source_episode_index, Some(SOURCE_EPISODE));
        for node in &tree.nodes {
            let source = node.public_commission_source.as_ref().unwrap();
            assert_eq!(source.treatment, treatment);
            assert_eq!(
                node.user_prompt,
                bank.trees[1].nodes[node.node_id()].user_prompt
            );
        }
    }
    // A runtime rewrite carries no seal for replacing this authored public request.
    let mut report = read(dir, "history.json");
    report["prompt_surface"] = Value::Null;
    report["rewriter_model"] = json!("runtime-rewriter");
    let target = &mut report["episodes"][0]["nodes"][0];
    target["canonical_intent"] = target["user_prompt"].clone();
    target["user_prompt"] = json!("An unsealed replacement.");
    write(dir, "unsealed-report.json", &report);
    super::rejected(
        dir,
        &[
            "--shrink-failures-from",
            "unsealed-report.json",
            "--load-bank-json",
            "source.json",
            "--out-bank-json",
            "unsealed-bank.json",
            "--model",
            MODEL,
            "--cartridge",
            "none",
            "--structural-only",
        ],
        "unsealed replacement for an authored public prompt",
    );
    assert!(!dir.join("unsealed-bank.json").exists());
    Ok(())
}

#[test]
fn capped_search_exports_the_measured_adjacent_pair() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let bank = authored_bank(
        OperationalWorldPurpose::Control(ScenarioControl::ContextSwitchHygiene),
        DbProjectionOp::Billing {
            retained_history: true,
        },
        OperationalDisturbances {
            nullable_facet: true,
            linked_history: true,
            ..Default::default()
        },
    )?;
    save_verified_scenario_bank_json(&bank, &dir.join("source.json"))?;
    failure_report(dir, SOURCE_EPISODE, 1);
    let receipt = run(dir, 2, |axes| axes.nullable_facet)?;
    let target = &receipt["outcomes"][0];
    assert_eq!(target["outcome"], "isolated_twin", "{target:#}");
    assert_eq!(target["search_stop"], "evaluation_budget");
    assert_eq!(target["eval_count"], 2);
    assert_eq!(target["flipped_coordinate"], "nullable_facet");
    assert!(target.get("minimal_fail_state").is_none());
    let twins = load_scenario_bank_json(&dir.join("twins.json"))?;
    let failed = *bank.trees[1].world.causal_state();
    assert_eq!(target["observed_fail_state"], serde_json::to_value(failed)?);
    assert_eq!(*twins.trees[1].world.causal_state(), failed);
    assert_eq!(
        twins.trees[0].world.causal_state().disturbances,
        OperationalDisturbances {
            linked_history: true,
            ..Default::default()
        }
    );
    Ok(())
}

#[test]
fn ancestor_transport_abort_and_target_restore_error_cannot_publish_twins() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    save_verified_scenario_bank_json(&billing_bank()?, &dir.join("source.json"))?;
    failure_report(dir, SOURCE_EPISODE, 1);
    let mut archive = read(dir, "history.json");
    archive.as_object_mut().unwrap().remove("max_turns");
    write(dir, "history.json", &archive);
    for (fault, node, diagnostic) in [
        (TransportFault::AncestorSample, 0, "scripted sample failure"),
        (TransportFault::TargetRestore, 1, "scripted restore failure"),
    ] {
        let receipt = run_with_fault(dir, 24, |_| false, fault)?;
        assert_eq!(receipt["source_max_turns"], Value::Null);
        assert_eq!(receipt["max_turns"], 37);
        let target = &receipt["outcomes"][0];
        assert_eq!(target["outcome"], "non_reproducible_at_root", "{target:#}");
        assert_eq!(target["eval_count"], 1);
        let root = &target["trace"][0];
        assert_eq!(root["grade"], "inapplicable");
        let reason = root["invalid_reason"].as_str().unwrap();
        assert!(
            reason.contains(&format!("node {node}")) && reason.contains(diagnostic),
            "{reason}"
        );
        assert!(receipt["out_bank_sha256"].is_null());
        assert!(!dir.join("twins.json").exists());
    }
    Ok(())
}

#[test]
fn entity_name_style_cli_and_shrinker_isolate_corporate_twin_and_guard_luna_surface() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path();

    // 1. Operator CLI builds an anodyne bank upfront and rejects combining `--entity-names` with `--load-bank-json`.
    pass(
        dir,
        &[
            "--entity-names",
            "anodyne-fixture",
            "--episodes",
            "2",
            "--bank-only",
            "--save-bank-json",
            "anodyne-bank.json",
        ],
    );
    let anodyne_raw = read(dir, "anodyne-bank.json");
    assert!(anodyne_raw["trees"].as_array().unwrap().iter().all(|tree| {
        tree["world"]["operational"]["state"]["entity_names"] == "anodyne_fixture"
    }));
    pass(
        dir,
        &[
            "--load-bank-json",
            "anodyne-bank.json",
            "--self-check",
            "--out-json",
            "anodyne-check.json",
        ],
    );
    assert_eq!(read(dir, "anodyne-check.json")["overall"]["pass_rate"], 1.0);
    super::rejected(
        dir,
        &[
            "--load-bank-json",
            "anodyne-bank.json",
            "--entity-names",
            "anodyne-fixture",
            "--self-check",
        ],
        "--entity-names",
    );

    // 2. Shrinker isolates `flipped_coordinate == "entity_names"` on a `RealisticCorporate` authored bank.
    let (mut bank, _) = super::physical_dispatch_bank(WorldPartition::HeldOutEval, 71);
    let world = ProceduralSqlWorld::for_purpose(
        OperationalWorldPurpose::Standard,
        SOURCE_SEED,
        CausalWorldState::new(
            DbProjectionOp::Rollup {
                retry_fanout: false,
                period_closed: false,
            },
            152u16.try_into()?,
            OperationalDisturbances::default(),
        ),
    )?;
    bank.trees
        .push(try_operational_tree(world, bank.channel, SOURCE_EPISODE)?);
    portia_lab::test_support::author_personas(&mut bank.trees)?;
    save_verified_scenario_bank_json(&bank, &dir.join("corporate.json"))?;
    pass(
        dir,
        &[
            "--load-bank-json",
            "corporate.json",
            "--self-check",
            "--model",
            MODEL,
            "--max-turns",
            "2",
            "--only-episode",
            &SOURCE_EPISODE.to_string(),
            "--only-node",
            "1",
            "--out-json",
            "corp-history.json",
        ],
    );
    let mut history = read(dir, "corp-history.json");
    history["episodes"][0]["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["node_id"] == 1)
        .unwrap()["verdict"] = json!({"failed": {"failure": "result_mismatch"}});
    write(dir, "corp-history.json", &history);

    let loaded = load_scenario_bank_json(&dir.join("corporate.json"))?;
    let config = ProceduralTreeRunConfig {
        model: MODEL.into(),
        load_bank_path: Some(dir.join("corporate.json")),
        loaded_bank: Some(loaded),
        max_turns: 37,
        structural_only: true,
        ..Default::default()
    };
    let report = shrink_failures_with_worker(
        &config,
        &dir.join("corp-history.json"),
        &dir.join("corp-twins.json"),
        Some(&dir.join("corp-pairs.json")),
        RowShrinkPolicy::PreserveRows,
        24,
        |tree, target| {
            let state = *tree.world.causal_state();
            ScriptedWorker::lineage(tree, target, state.entity_names.is_realistic())
        },
    )?;
    let receipt = serde_json::to_value(report)?;
    let outcome = &receipt["outcomes"][0];
    assert_eq!(outcome["outcome"], "isolated_twin", "{outcome:#}");
    assert_eq!(outcome["flipped_coordinate"], "entity_names");
    assert_eq!(outcome["eval_count"], 2);

    let twins = load_scenario_bank_json(&dir.join("corp-twins.json"))?;
    assert_eq!(twins.trees.len(), 2);
    assert_eq!(
        twins.trees[0].world.causal_state().entity_names,
        EntityNameStyle::AnodyneFixture
    );
    assert_eq!(
        twins.trees[1].world.causal_state().entity_names,
        EntityNameStyle::RealisticCorporate
    );
    assert!(twins.trees[0].world.seed_sql().contains("fixture_route_"));
    assert!(!twins.trees[1].world.seed_sql().contains("fixture_route_"));
    assert_ne!(
        twins.trees[0].nodes[1].reference_steps,
        twins.trees[1].nodes[1].reference_steps
    );
    pass(
        dir,
        &[
            "--load-bank-json",
            "corp-twins.json",
            "--self-check",
            "--out-json",
            "corp-twins-check.json",
        ],
    );
    assert_eq!(read(dir, "corp-twins-check.json")["overall"]["pass_rate"], 1.0);

    // 3. Rewritten (`Luna`) reports mark entity-name flips inapplicable instead of publishing unsealed twins.
    let mut luna_history = read(dir, "corp-history.json");
    luna_history["prompt_surface"] = Value::Null;
    luna_history["rewriter_model"] = json!("luna-runtime");
    write(dir, "luna-history.json", &luna_history);

    let luna_loaded = load_scenario_bank_json(&dir.join("corporate.json"))?;
    let luna_config = ProceduralTreeRunConfig {
        model: MODEL.into(),
        load_bank_path: Some(dir.join("corporate.json")),
        loaded_bank: Some(luna_loaded),
        max_turns: 37,
        structural_only: true,
        ..Default::default()
    };
    let luna_report = shrink_failures_with_worker(
        &luna_config,
        &dir.join("luna-history.json"),
        &dir.join("luna-twins.json"),
        Some(&dir.join("luna-pairs.json")),
        RowShrinkPolicy::PreserveRows,
        24,
        |tree, target| {
            let state = *tree.world.causal_state();
            ScriptedWorker::lineage(tree, target, state.entity_names.is_realistic())
        },
    )?;
    let luna_receipt = serde_json::to_value(luna_report)?;
    assert_eq!(luna_receipt["outcomes"][0]["outcome"], "inapplicable_neighbors");
    assert_eq!(luna_receipt["outcomes"][0]["trace"][1]["grade"], "inapplicable");
    assert!(!dir.join("luna-twins.json").exists());
    Ok(())
}
