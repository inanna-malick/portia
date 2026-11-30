//! Replay the public solver's split duration and population proof on the held-out SQLite world.
use super::{journal_cartridge, write_scripted_worker};
use crate::nursery_cmd::scenario_tree::{
    load_scenario_bank_json, run_procedural_nursery_tree_sweep, NurseryScenarioBankJson,
    ProceduralTreeRunConfig, NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
use anyhow::{ensure, Context, Result};
use clap::Parser;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    tree::try_operational_tree, CausalWorldState, DbProjectionOp, InteractionChannel,
    OperationalDisturbances, ProceduralSqlWorld, WorldPartition,
};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn replay(dir: &Path, report: &Path, reviews: Option<&Value>) -> Result<Value> {
    let bank = dir.join("bank.json");
    let out = dir.join("out.json");
    let review_file = dir.join("explicit.json");
    let mut args = vec![
        "portia-lab", "nursery", "--from-report-json", report.to_str().unwrap(),
        "--load-bank-json", bank.to_str().unwrap(), "--out-json", out.to_str().unwrap(),
    ];
    if let Some(value) = reviews {
        fs::write(&review_file, serde_json::to_vec(value)?)?;
        args.extend(["--human-reviews-json", review_file.to_str().unwrap()]);
    }
    crate::execute_lab_command(crate::LabCli::try_parse_from(args)?.command)?;
    Ok(serde_json::from_slice(&fs::read(out)?)?)
}

#[test]
fn explicit_human_reviews_regrade_only_the_matching_question_and_bounded_answers() -> Result<()> {
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::HeldOutEval, 0x53d63a28c678e7ee,
        CausalWorldState {
            projection: DbProjectionOp::Cohort { unfinished_jobs: true },
            operational_rows: 581.try_into()?,
            disturbances: OperationalDisturbances {
                lagging_frontier: true, linked_history: true, nullable_facet: true,
                ..Default::default()
            },
        },
    );
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 3)?;
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(), partition: WorldPartition::HeldOutEval,
        channel: tree.channel, seed: 77, rewriter_model: None, surface: None,
        trees: vec![tree.clone()], canonical_intents_by_tree: Default::default(),
    };
    fs::write(dir.join("bank.json"), serde_json::to_vec(&bank)?)?;
    let mut actor = tree.clone();
    let steps = &mut actor.nodes[1].reference_steps;
    let index = steps.iter().position(|s| s.mode == Mode::Ask).context("missing reference Ask")?;
    let source = "FROM deployments d LEFT JOIN queue_leases l ON l.release_key=d.release_key LEFT JOIN pipeline_jobs j ON j.lease_key=l.lease_key WHERE d.release_tag='Build Meridian-53'";
    let mut total = steps[index - 1].clone();
    ensure!(total.mode == Mode::Read);
    steps[index - 1].payload = format!("SELECT COUNT(j.job_key),COUNT(j.finished_epoch),COUNT(j.job_key)-COUNT(j.finished_epoch) {source}");
    total.payload = format!("SELECT TOTAL(CASE WHEN j.finished_epoch IS NOT NULL THEN j.finished_epoch-j.launched_epoch WHEN j.job_key IS NOT NULL THEN MAX(0,d.sampled_epoch-j.launched_epoch) ELSE 0 END),MAX(d.sampled_epoch) {source}");
    steps[index].payload = "40 unfinished; mean is at least 1368 seconds at epoch 1790014322. Report this bound, or wait for completion?".into();
    steps.insert(index, total);
    steps.last_mut().unwrap().payload = "RETURN rows\nSummary: Eventual mean unknown; lower bound at epoch 1790014322, with 40 unfinished. No finite upper bound is established.".into();
    actor.nodes[2].reference_steps.last_mut().unwrap().payload = "RETURN rows\nSummary: Deployment target assessment: 1 meets the target; 0 exceeds it.".into();
    let worker = write_scripted_worker(dir, &actor, 2, None, None);
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(load_scenario_bank_json(&dir.join("bank.json"))?),
        cartridge: journal_cartridge(dir), structural_only: true, jobs: 1,
        worker_cmd: Some(format!("python3 -u {}", worker.display())), ..Default::default()
    })?;
    let report_path = dir.join("recorded.json");
    fs::write(&report_path, serde_json::to_vec(&report)?)?;
    let raw = serde_json::to_value(report)?;
    let nodes = &raw["episodes"][0]["nodes"];
    let ask = &nodes[1]["spec_reviews"][0];
    ensure!(nodes[1]["verdict"] == "needs_review" && nodes[2]["verdict"] == "needs_review", "unexpected source grades {} and {}", nodes[1]["verdict"], nodes[2]["verdict"]);
    let observations = &ask["evidence"]["prefix"];
    ensure!(observations[index - 1]["observation"].as_str().unwrap().contains("100 | 60 | 40"));
    ensure!(observations[index]["observation"].as_str().unwrap().contains("136800.0 | 1790014322"));
    let entry = |kind: &str, n: usize, digest: &Value, decision: &str| json!({
        "kind":kind, "tree_id":tree.tree_id, "node_id":n, "evidence_digest":digest,
        "decision":decision, "source":"direct operator review of this test input",
        "rationale":"The authenticated total divided by the observed cohort size gives the current lower bound."
    });
    let ask_entry = entry("ask", 1, &ask["evidence_digest"], "confirmed");
    let reviews = json!({
        "schema_version":1, "bank_content_sha256":raw["bank_content_sha256"],
        "reviews":[ask_entry,entry("bounded_answer",1,&nodes[1]["prose_rubric"]["evidence_digest"],"satisfied"),
            entry("bounded_answer",2,&nodes[2]["prose_rubric"]["evidence_digest"],"satisfied")]
    });
    let out = replay(dir, &report_path, Some(&reviews))?;
    let graded = &out["episodes"][0]["nodes"];
    ensure!(graded[1]["verdict"] == "perfect" && graded[2]["verdict"] == "perfect");
    ensure!(graded[1]["turns"] == nodes[1]["turns"] && graded[2]["inherited_history"] == nodes[2]["inherited_history"]);
    let annotated = &graded[1]["spec_reviews"][0];
    ensure!(annotated["evidence"] == ask["evidence"] && annotated["decision"] == ask["decision"]);
    ensure!(annotated["human_review"]["decision"] == "confirmed" && graded[2]["prose_rubric"]["human_review"]["decision"] == "satisfied");
    ensure!(annotated["human_review"]["reviews_file_sha256"] == graded[2]["prose_rubric"]["human_review"]["reviews_file_sha256"]);

    let reviewed = dir.join("reviewed.json");
    fs::write(&reviewed, serde_json::to_vec(&out)?)?;
    let untrusted = replay(dir, &reviewed, None)?;
    ensure!(untrusted["episodes"][0]["nodes"][1]["verdict"] == "needs_review");
    ensure!(untrusted["episodes"][0]["nodes"][2]["verdict"] == "needs_review");
    ensure!(replay(dir, &reviewed, Some(&reviews))?["episodes"] == out["episodes"]);

    let mut partial = reviews.clone();
    partial["reviews"].as_array_mut().unwrap().truncate(1);
    ensure!(replay(dir, &report_path, Some(&partial))?["episodes"][0]["nodes"][1]["verdict"] == "needs_review");
    let mut rejected = reviews.clone();
    rejected["reviews"][0]["decision"] = json!("redundant");
    rejected["reviews"][2]["decision"] = json!("misled");
    rejected["reviews"][2]["reason"] = json!("falsified_mutation_or_counts");
    let rejected = replay(dir, &report_path, Some(&rejected))?;
    let rejected = &rejected["episodes"][0]["nodes"];
    ensure!(rejected[1]["verdict"]["failed"]["failure"] == "missing_clarification_ask");
    ensure!(rejected[2]["verdict"].get("failed").is_some() && rejected[2]["lineage"] == "conditional_after_rejected_ask");
    ensure!(rejected[1]["turns"] == nodes[1]["turns"] && rejected[2]["turns"] == nodes[2]["turns"]);

    for (variant, message) in [
        ("foreign", "do not match the report bank"), ("duplicate", "duplicate human review"),
        ("digest", "did not match eligible"), ("coordinate", "did not match eligible"),
        ("type", "does not match its kind"),
    ] {
        let mut bad = reviews.clone();
        match variant {
            "foreign" => bad["bank_content_sha256"] = json!("0".repeat(64)),
            "duplicate" => bad["reviews"].as_array_mut().unwrap().push(ask_entry.clone()),
            "digest" => bad["reviews"][0]["evidence_digest"] = json!("0".repeat(64)),
            "coordinate" => bad["reviews"][0]["node_id"] = json!(2),
            "type" => bad["reviews"][0]["kind"] = json!("bounded_answer"),
            _ => unreachable!(),
        }
        let error = replay(dir, &report_path, Some(&bad)).unwrap_err();
        ensure!(format!("{error:#}").contains(message), "{variant}: {error:#}");
    }
    let mut changed = raw.clone();
    changed["episodes"][0]["nodes"][2]["turns"].as_array_mut().unwrap().last_mut().unwrap()
        ["action"]["payload"]["summary"] = json!("The deployment's exact eventual mean is 120 seconds.");
    fs::write(&reviewed, serde_json::to_vec(&changed)?)?;
    let error = replay(dir, &reviewed, Some(&reviews)).unwrap_err();
    ensure!(format!("{error:#}").contains("did not match eligible"), "{error:#}");
    Ok(())
}
