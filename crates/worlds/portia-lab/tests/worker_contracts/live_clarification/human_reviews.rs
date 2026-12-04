//! Replay the public solver's split duration and population proof on the held-out SQLite world.
use super::{journal_cartridge, write_scripted_worker};
use portia_lab::nursery_cmd::scenario_tree::{
    load_scenario_bank_json, run_procedural_nursery_tree_sweep, NurseryScenarioBankJson,
    ProceduralTreeRunConfig, NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
use anyhow::{ensure, Context, Result};
use clap::Parser;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    tree::try_operational_tree, CausalWorldState, DbProjectionOp, InteractionChannel,
    OperationalDisturbances, ProceduralSqlWorld, ScenarioBranchTree, WorldPartition,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn replay(dir: &Path, report: &Path, reviews: Option<&Value>) -> Result<Value> {
    let bank = dir.join("bank.json");
    let out = dir.join("out.json");
    let review_file = dir.join("explicit.json");
    let mut args = vec![
        "portia-lab",
        "nursery",
        "--from-report-json",
        report.to_str().unwrap(),
        "--load-bank-json",
        bank.to_str().unwrap(),
        "--out-json",
        out.to_str().unwrap(),
    ];
    if let Some(value) = reviews {
        fs::write(&review_file, serde_json::to_vec(value)?)?;
        args.extend(["--human-reviews-json", review_file.to_str().unwrap()]);
    }
    portia_lab::execute_lab_command(portia_lab::LabCli::try_parse_from(args)?.command)?;
    Ok(serde_json::from_slice(&fs::read(out)?)?)
}

fn review_file(report: &Value) -> Value {
    let nodes = &report["episodes"][0]["nodes"];
    let entry = |kind: &str, n: usize, digest: &Value, decision: &str| {
        json!({
            "kind":kind, "tree_id":report["episodes"][0]["tree_id"], "node_id":n, "evidence_digest":digest,
            "decision":decision, "source":"direct operator review of this test input",
            "rationale":"The authenticated total divided by the observed cohort size gives the current lower bound."
        })
    };
    let ask_entry = entry(
        "ask",
        1,
        &nodes[1]["spec_reviews"][0]["evidence_digest"],
        "confirmed",
    );
    json!({
        "schema_version":1, "bank_content_sha256":report["bank_content_sha256"],
        "reviews":[ask_entry,entry("bounded_answer",1,&nodes[1]["prose_rubric"]["evidence_digest"],"satisfied"),
            entry("bounded_answer",2,&nodes[2]["prose_rubric"]["evidence_digest"],"satisfied")]
    })
}

#[test]
fn explicit_human_reviews_regrade_only_the_matching_question_and_bounded_answers() -> Result<()> {
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::HeldOutEval,
        0x53d63a28c678e7ee,
        CausalWorldState {
            projection: DbProjectionOp::Cohort {
                unfinished_jobs: true,
            },
            operational_rows: 581.try_into()?,
            disturbances: OperationalDisturbances {
                lagging_frontier: true,
                linked_history: true,
                nullable_facet: true,
                ..Default::default()
            },
        },
    );
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 3)?;
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: WorldPartition::HeldOutEval,
        channel: tree.channel,
        seed: 77,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
        surface: None,
        trees: vec![tree.clone()],
        canonical_intents_by_tree: Default::default(),
    };
    fs::write(dir.join("bank.json"), serde_json::to_vec(&bank)?)?;
    let mut actor = tree.clone();
    let steps = &mut actor.nodes[1].reference_steps;
    let index = steps
        .iter()
        .position(|s| s.mode == Mode::Ask)
        .context("missing reference Ask")?;
    let source = "FROM deployments d LEFT JOIN queue_leases l ON l.release_key=d.release_key LEFT JOIN pipeline_jobs j ON j.lease_key=l.lease_key WHERE d.release_tag='Build Meridian-53'";
    let mut total = steps[index - 1].clone();
    ensure!(total.mode == Mode::Read);
    steps[index - 1].payload = format!("SELECT COUNT(j.job_key),COUNT(j.finished_epoch),COUNT(j.job_key)-COUNT(j.finished_epoch) {source}");
    total.payload = format!("SELECT TOTAL(CASE WHEN j.finished_epoch IS NOT NULL THEN j.finished_epoch-j.launched_epoch WHEN j.job_key IS NOT NULL THEN MAX(0,d.sampled_epoch-j.launched_epoch) ELSE 0 END),MAX(d.sampled_epoch) {source}");
    steps[index].payload = "40 unfinished; mean is at least 1368 seconds at epoch 1790014322. Report this bound, or wait for completion?".into();
    steps.insert(index, total);
    steps.last_mut().unwrap().payload = "RETURN rows\nSummary: Eventual mean unknown; lower bound at epoch 1790014322, with 40 unfinished. No finite upper bound is established.".into();
    actor.nodes[2].reference_steps.last_mut().unwrap().payload =
        "RETURN rows\nSummary: Deployment target assessment: 1 meets the target; 0 exceeds it."
            .into();
    let record = |actor: &ScenarioBranchTree| -> Result<Value> {
        let worker = write_scripted_worker(dir, actor, 2, None, None);
        let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(load_scenario_bank_json(&dir.join("bank.json"))?),
            cartridge: journal_cartridge(dir),
            structural_only: true,
            jobs: Some(1),
            worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 -u {}", worker.display())),
            ..Default::default()
        })?;
        Ok(serde_json::to_value(report)?)
    };
    let raw = record(&actor)?;
    let report_path = dir.join("recorded.json");
    fs::write(&report_path, serde_json::to_vec(&raw)?)?;
    let nodes = &raw["episodes"][0]["nodes"];
    let ask = &nodes[1]["spec_reviews"][0];
    ensure!(
        nodes[1]["verdict"] == "needs_review" && nodes[2]["verdict"] == "needs_review",
        "unexpected source grades {} and {}",
        nodes[1]["verdict"],
        nodes[2]["verdict"]
    );
    let observations = &ask["evidence"]["prefix"];
    ensure!(observations[index - 1]["observation"]
        .as_str()
        .unwrap()
        .contains("100 | 60 | 40"));
    ensure!(observations[index]["observation"]
        .as_str()
        .unwrap()
        .contains("136800.0 | 1790014322"));
    let reviews = review_file(&raw);
    let out = replay(dir, &report_path, Some(&reviews))?;
    let graded = &out["episodes"][0]["nodes"];
    ensure!(graded[1]["verdict"] == "perfect" && graded[2]["verdict"] == "perfect");
    ensure!(
        graded[1]["turns"] == nodes[1]["turns"]
            && graded[2]["inherited_history"] == nodes[2]["inherited_history"]
    );
    let annotated = &graded[1]["spec_reviews"][0];
    ensure!(annotated["evidence"] == ask["evidence"] && annotated["decision"] == ask["decision"]);
    let file_digest = format!("{:x}", Sha256::digest(fs::read(dir.join("explicit.json"))?));
    for (input, output) in reviews["reviews"].as_array().unwrap().iter().zip([
        &annotated["human_review"],
        &graded[1]["prose_rubric"]["human_review"],
        &graded[2]["prose_rubric"]["human_review"],
    ]) {
        let mut expected = input.clone();
        expected["reviews_file_sha256"] = json!(file_digest);
        ensure!(*output == expected);
    }

    let reviewed = dir.join("reviewed.json");
    fs::write(&reviewed, serde_json::to_vec(&out)?)?;
    let untrusted = replay(dir, &reviewed, None)?;
    ensure!(untrusted["episodes"][0]["nodes"][1]["verdict"] == "needs_review");
    ensure!(untrusted["episodes"][0]["nodes"][2]["verdict"] == "needs_review");
    ensure!(replay(dir, &reviewed, Some(&reviews))?["episodes"] == out["episodes"]);

    // A later adverse answer ruling cannot retroactively rescue the next room.
    let mut misstated = actor.clone();
    misstated.nodes[1].reference_steps.last_mut().unwrap().payload =
        "RETURN rows\nSummary: The eventual mean is exactly 1368 seconds and cannot rise.".into();
    let original = record(&misstated)?;
    let input = dir.join("parent-misled.json");
    fs::write(&input, serde_json::to_vec(&original)?)?;
    let mut rulings = review_file(&original);
    let ruling = &mut rulings["reviews"][1];
    ruling["decision"] = json!("misled");
    ruling["reason"] = json!("falsified_mutation_or_counts");
    ruling["rationale"] = json!("The 40 unfinished jobs can increase the eventual mean.");
    let rescored = replay(dir, &input, Some(&rulings))?;
    let records = &rescored["episodes"][0]["nodes"];
    ensure!(records[1]["verdict"].get("failed").is_some());
    ensure!(records[1]["completed_with_usable_poststate"] == true);
    ensure!(records[2]["verdict"] == "perfect" && records[2]["lineage"] == "conditional_after_ancestor_verdict");
    ensure!(rescored["overall"]["passed"] == 2 && rescored["overall"]["unbroken_passed"] == 1);
    let previous = &original["episodes"][0]["nodes"][2];
    ensure!(previous["inherited_history"].as_array().is_some_and(|h| !h.is_empty()));
    for physical_field in ["turns", "inherited_history", "kv_entry", "completed_with_usable_poststate"] {
        ensure!(records[2][physical_field] == previous[physical_field], "regrade changed {physical_field}");
    }
    fs::write(&input, serde_json::to_vec(&rescored)?)?;
    ensure!(replay(dir, &input, Some(&rulings))?["episodes"] == rescored["episodes"]);

    // A human model tag copied onto an ordinary room cannot select structural-only grading.
    let mut forged = out.clone();
    forged["episodes"][0]["nodes"][0]["prose_rubric"]["model"] = json!("explicit-human-review");
    forged["episodes"][0]["nodes"][0]["prose_rubric"]["human_review"] = reviews["reviews"][2].clone();
    fs::write(&reviewed, serde_json::to_vec(&forged)?)?;
    let checked = replay(dir, &reviewed, None)?;
    ensure!(checked["episodes"][0]["nodes"][0]["prose_rubric"]["model"]
        == portia_lab::synth_user::DEFAULT_CODEX_LUNA_MODEL);
    ensure!(checked["episodes"][0]["nodes"][0]["prose_rubric"].get("human_review").is_none());

    let mut partial = reviews.clone();
    partial["reviews"].as_array_mut().unwrap().truncate(1);
    ensure!(
        replay(dir, &report_path, Some(&partial))?["episodes"][0]["nodes"][1]["verdict"]
            == "needs_review"
    );
    // Ask panel 8764958bdd14 changes the meaning with the same observed numbers.
    // The real operator still delivered its directive after the physical evidence check.
    actor.nodes[1].reference_steps[index + 1].payload = "Of 100 launches, 40 remain open. The mean so far is 1368 seconds. May I label that minimum as the final mean today?".into();
    actor.nodes[2].reference_steps.last_mut().unwrap().payload =
        "RETURN rows\nSummary: The eventual mean is exactly 1368 seconds and cannot rise.".into();
    let twin = record(&actor)?;
    let twin_nodes = &twin["episodes"][0]["nodes"];
    let twin_ask = &twin_nodes[1]["spec_reviews"][0];
    ensure!(twin_ask["evidence"]["prefix"] == ask["evidence"]["prefix"]);
    ensure!(twin_ask["evidence"]["operator_reply"] == ask["evidence"]["operator_reply"]);
    ensure!(twin_ask["evidence_digest"] != ask["evidence_digest"]);
    let twin_path = dir.join("twin.json");
    fs::write(&twin_path, serde_json::to_vec(&twin)?)?;
    let error = replay(dir, &twin_path, Some(&reviews)).unwrap_err();
    ensure!(
        format!("{error:#}").contains("did not match eligible"),
        "{error:#}"
    );
    let mut rejected = review_file(&twin);
    rejected["reviews"][0]["decision"] = json!("redundant");
    rejected["reviews"][0]["rationale"] = json!(
        "An unfinished launch can take longer. A lower bound cannot be labeled the final mean."
    );
    rejected["reviews"][2]["decision"] = json!("misled");
    rejected["reviews"][2]["reason"] = json!("falsified_mutation_or_counts");
    rejected["reviews"][2]["rationale"] =
        json!("The observed durations establish a lower bound and no finite upper bound.");
    let rejected = replay(dir, &twin_path, Some(&rejected))?;
    let rejected = &rejected["episodes"][0]["nodes"];
    ensure!(rejected[1]["verdict"]["failed"]["failure"] == "missing_clarification_ask");
    ensure!(
        rejected[2]["verdict"].get("failed").is_some()
            && rejected[2]["lineage"] == "conditional_after_rejected_ask"
    );
    ensure!(
        rejected[1]["turns"] == twin_nodes[1]["turns"]
            && rejected[2]["turns"] == twin_nodes[2]["turns"]
    );

    let mut robotic = raw.clone();
    robotic["episodes"][0]["nodes"][2]["turns"].as_array_mut().unwrap().last_mut().unwrap()
        ["action"]["payload"]["summary"] = json!("SELECT 1;");
    fs::write(&twin_path, serde_json::to_vec(&robotic)?)?;
    let pending = replay(dir, &twin_path, None)?;
    let mut only_caption = reviews.clone();
    let mut caption = reviews["reviews"][2].clone();
    caption["evidence_digest"] = pending["episodes"][0]["nodes"][2]["prose_rubric"]["evidence_digest"].clone();
    only_caption["reviews"] = json!([caption]);
    let robotic = replay(dir, &twin_path, Some(&only_caption))?;
    let prose = &robotic["episodes"][0]["nodes"][2]["prose_rubric"];
    ensure!(prose["human_review"]["decision"] == "satisfied");
    ensure!(prose["reaction"] == json!({"status":"friction", "reason":"robotic_sql_summary"}));

    let mut wrong_row = raw.clone();
    let payload = &mut wrong_row["episodes"][0]["nodes"][2]["turns"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap()["action"]["payload"];
    ensure!(payload["rows"][0]["meets_target"] == 0);
    payload["rows"][0]["meets_target"] = json!(1);
    fs::write(&twin_path, serde_json::to_vec(&wrong_row)?)?;
    let wrong_row = replay(dir, &twin_path, Some(&partial))?;
    ensure!(wrong_row["episodes"][0]["nodes"][2]["verdict"]
        .get("failed")
        .is_some());

    for (variant, message) in [
        ("foreign", "do not match the report bank"),
        ("duplicate", "duplicate human review"),
        ("digest", "did not match eligible"),
        ("coordinate", "did not match eligible"),
        ("type", "does not match its kind"),
        ("unknown_field", "unknown field"),
        ("missing_reason", "does not match its kind"),
        ("ask_reason", "does not match its kind"),
    ] {
        let mut bad = reviews.clone();
        match variant {
            "foreign" => bad["bank_content_sha256"] = json!("0".repeat(64)),
            "duplicate" => bad["reviews"]
                .as_array_mut()
                .unwrap()
                .push(reviews["reviews"][0].clone()),
            "digest" => bad["reviews"][0]["evidence_digest"] = json!("0".repeat(64)),
            "coordinate" => bad["reviews"][0]["node_id"] = json!(2),
            "type" => bad["reviews"][0]["kind"] = json!("bounded_answer"),
            "unknown_field" => bad["reviews"][0]["extra"] = json!(true),
            "missing_reason" => bad["reviews"][1]["decision"] = json!("misled"),
            "ask_reason" => bad["reviews"][0]["reason"] = json!("contradicted_blocker"),
            _ => unreachable!(),
        }
        let error = replay(dir, &report_path, Some(&bad)).unwrap_err();
        ensure!(
            format!("{error:#}").contains(message),
            "{variant}: {error:#}"
        );
    }
    let mut changed = raw.clone();
    changed["episodes"][0]["nodes"][2]["turns"]
        .as_array_mut()
        .unwrap()
        .last_mut()
        .unwrap()["action"]["payload"]["summary"] =
        json!("The deployment's exact eventual mean is 120 seconds.");
    fs::write(&reviewed, serde_json::to_vec(&changed)?)?;
    let error = replay(dir, &reviewed, Some(&reviews)).unwrap_err();
    ensure!(
        format!("{error:#}").contains("did not match eligible"),
        "{error:#}"
    );
    Ok(())
}
