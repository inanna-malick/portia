//! Exercise the publication, self-check and archived regrade command paths without a model.
use clap::Parser;
use portia_lab::{execute_lab_command, LabCli};
use portia_nursery::procedural_sql::WorldPartition;
use serde_json::Value;
use std::{fs, path::Path};

fn nursery(dir: &Path, args: &[&str]) -> anyhow::Result<()> {
    let args = ["portia-lab".to_owned(), "nursery".to_owned()]
        .into_iter()
        .chain(args.iter().map(|arg| {
            if arg.ends_with(".json") {
                dir.join(arg).display().to_string()
            } else {
                (*arg).to_owned()
            }
        }));
    execute_lab_command(LabCli::try_parse_from(args)?.command)
}
fn pass(dir: &Path, args: &[&str]) {
    nursery(dir, args).unwrap_or_else(|err| panic!("{args:?}: {err:#}"));
}
fn rejected(dir: &Path, args: &[&str], message: &str) {
    let err = nursery(dir, args).unwrap_err();
    assert!(format!("{err:#}").contains(message), "{err:#}");
}
fn read(dir: &Path, name: &str) -> Value {
    serde_json::from_slice(&fs::read(dir.join(name)).unwrap()).unwrap()
}
fn write(dir: &Path, name: &str, json: &Value) {
    fs::write(dir.join(name), serde_json::to_vec(json).unwrap()).unwrap();
}

#[test]
fn materialized_bank_binds_filtered_replay_and_preserves_archived_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    pass(
        dir,
        &[
            "--bank-only",
            "--seed",
            "463",
            "--episodes",
            "2",
            "--max-nodes",
            "1",
            "--save-bank-json",
            "bank.json",
        ],
    );
    pass(
        dir,
        &[
            "--load-bank-json",
            "bank.json",
            "--self-check",
            "--only-episode",
            "0",
            "--out-json",
            "report.json",
        ],
    );
    let report = read(dir, "report.json");
    let bank = read(dir, "bank.json");
    assert_eq!(report["bank_content_sha256"], bank["bank_content_sha256"]);
    assert_eq!(report["bank_inventory"], bank["bank_inventory"]);
    assert_eq!(report["bank_partition"], bank["partition"]);
    assert_eq!(report["bank_inventory"].as_object().unwrap().len(), 2);
    assert_eq!(report["episodes"].as_array().unwrap().len(), 1);
    assert_eq!(report["bank_content_sha256"].as_str().unwrap().len(), 64);
    let regrade = [
        "--from-report-json",
        "report.json",
        "--load-bank-json",
        "input.json",
        "--out-json",
        "out.json",
    ];
    let mut reordered = bank.clone();
    let tree = reordered["trees"][0].as_object_mut().unwrap();
    let nodes = tree.remove("nodes").unwrap();
    let tree_id = tree.remove("tree_id").unwrap();
    tree.insert("nodes".into(), nodes);
    tree.insert("tree_id".into(), tree_id);
    write(dir, "input.json", &reordered);
    pass(dir, &regrade);
    assert_eq!(read(dir, "out.json")["overall"], report["overall"]);
    let good_output = fs::read(dir.join("out.json")).unwrap();

    let typed: portia_lab::NurseryScenarioBankJson = serde_json::from_value(bank.clone()).unwrap();
    assert_eq!(serde_json::to_value(&typed).unwrap(), bank);
    let ambiguous = serde_json::to_string(&bank).unwrap().replacen(
        r#""seed":463"#,
        r#""seed":9,"seed":463"#,
        1,
    );
    assert!(
        serde_json::from_str::<portia_lab::NurseryScenarioBankJson>(&ambiguous)
            .unwrap_err()
            .to_string()
            .contains("duplicate JSON object key")
    );
    let mut altered = bank.clone();
    let alternate_prompt = "Different instruction on an unselected tree.";
    altered["trees"][1]["nodes"][0]["user_prompt"] = alternate_prompt.into();
    assert!(
        serde_json::from_value::<portia_lab::NurseryScenarioBankJson>(altered.clone()).is_err()
    );
    write(dir, "input.json", &altered);
    rejected(
        dir,
        &regrade,
        "authored canonical spec and issued canonical prompt differ",
    );
    altered["trees"][1]["nodes"][0]["canonical_spec"] = alternate_prompt.into();
    write(dir, "input.json", &altered);
    rejected(dir, &regrade, "SHA-256");
    let mut extra = bank.clone();
    extra["trees"][1]["unrecognized"] = true.into();
    write(dir, "input.json", &extra);
    rejected(dir, &regrade, "SHA-256");
    let mut duplicate_tree = bank.clone();
    duplicate_tree["trees"][1]["tree_id"] = duplicate_tree["trees"][0]["tree_id"].clone();
    write(dir, "input.json", &duplicate_tree);
    rejected(dir, &regrade, "duplicate bank tree ID");
    let mut downgraded = bank.clone();
    downgraded["schema_version"] = "portia-nursery-bank-v3".into();
    write(dir, "input.json", &downgraded);
    rejected(
        dir,
        &regrade,
        r#"unsupported scenario bank version "portia-nursery-bank-v3""#,
    );
    let mut stale_projection = bank.clone();
    let tree_id = bank["trees"][0]["tree_id"].as_str().unwrap();
    stale_projection["materialized_sql_sha256_by_tree"][tree_id] = "0".repeat(64).into();
    write(dir, "input.json", &stale_projection);
    rejected(dir, &regrade, "SHA-256");
    let mut unsigned = bank.clone();
    unsigned
        .as_object_mut()
        .unwrap()
        .remove("bank_content_sha256");
    write(dir, "input.json", &unsigned);
    rejected(dir, &regrade, "bank identity");

    pass(
        dir,
        &[
            "--bank-only",
            "--seed",
            "464",
            "--episodes",
            "2",
            "--max-nodes",
            "1",
            "--save-bank-json",
            "input.json",
        ],
    );
    rejected(dir, &regrade, "does not match supplied scenario bank");
    let (calibration, _) = physical_dispatch_bank(WorldPartition::CalibrationTrain, 463);
    portia_lab::save_verified_scenario_bank_json(&calibration, &dir.join("input.json")).unwrap();
    // Even a matching digest and inventory cannot authorize regrade under another partition.
    let calibration = read(dir, "input.json");
    let mut wrong_partition = report.clone();
    for key in ["bank_content_sha256", "bank_inventory", "bank_surface"] {
        wrong_partition[key] = calibration[key].clone();
    }
    assert_ne!(
        wrong_partition["bank_partition"],
        calibration["bank_partition"]
    );
    write(dir, "report.json", &wrong_partition);
    rejected(dir, &regrade, "does not match supplied scenario bank");
    write(dir, "input.json", &bank);
    let mut duplicate = report.clone();
    let nodes = duplicate["episodes"][0]["nodes"].as_array_mut().unwrap();
    nodes.push(nodes[0].clone());
    duplicate["episodes"][0]["explored_nodes"] = 2.into();
    write(dir, "report.json", &duplicate);
    rejected(dir, &regrade, "duplicate or mismatched report coordinate");
    let mut changed_inventory = report.clone();
    changed_inventory["bank_inventory"] = serde_json::json!({});
    write(dir, "report.json", &changed_inventory);
    rejected(dir, &regrade, "does not match supplied scenario bank");

    let mut archive = report;
    for key in ["bank_content_sha256", "bank_inventory", "bank_partition"] {
        archive.as_object_mut().unwrap().remove(key);
    }
    // Keep the original bytes of an archived report, even when new readers do
    // not model all historical evidence fields.
    archive["legacy_observation"] = "archived evidence".into();
    write(dir, "report.json", &archive);
    pass(
        dir,
        &[
            "--from-report-json",
            "report.json",
            "--out-json",
            "copy.json",
        ],
    );
    assert_eq!(
        fs::read(dir.join("copy.json")).unwrap(),
        fs::read(dir.join("report.json")).unwrap()
    );
    rejected(dir, &regrade, "read-only");
    assert_eq!(fs::read(dir.join("out.json")).unwrap(), good_output);
}

fn physical_dispatch_bank(
    partition: WorldPartition,
    seed: u64,
) -> (portia_lab::NurseryScenarioBankJson, String) {
    use portia_lab::{NurseryScenarioBankJson, NURSERY_SCENARIO_BANK_SCHEMA_V4};
    use portia_nursery::procedural_sql::{
        tree::try_operational_tree, CausalWorldState, DbProjectionOp, DispatchFrontier,
        InteractionChannel, ProceduralSqlWorld,
    };
    use sha2::{Digest, Sha256};
    let channel = InteractionChannel::HumanColleague;
    let world = ProceduralSqlWorld::try_from_causal(
        partition,
        seed,
        CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Dispatch {
                frontier: DispatchFrontier::ShiftComplete,
                observed_miss: true,
            },
            operational_rows: 152u16.try_into().unwrap(),
        },
    )
    .unwrap();
    let expected = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&(world.ddl_sql(), world.seed_sql())).unwrap())
    );
    let tree = try_operational_tree(world, channel, 0).unwrap();
    let bank = NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition,
        channel,
        seed,
        luna_seal: None,
        selected_prompt_surface: None,
        rewriter_model: None,
        trees: vec![tree],
        canonical_intents_by_tree: Default::default(),
    };
    (bank, expected)
}

#[test]
fn bank_verification_reports_the_first_failing_tree_in_document_order() {
    use portia_nursery::procedural_sql::tree::try_operational_tree;

    let (mut bank, _) = physical_dispatch_bank(WorldPartition::HeldOutEval, 72);
    let other = try_operational_tree(bank.trees[0].world.clone(), bank.channel, 1).unwrap();
    bank.trees.push(other);
    let mut invalid_nodes = Vec::new();
    for (index, tree) in bank.trees.iter_mut().enumerate() {
        let mut reads = tree.nodes.iter_mut().filter_map(|node| {
            let id = node.node_id();
            let read = node.reference_steps.iter_mut().find(|step| step.mode == portia_core::Mode::Read)?;
            Some((id, read))
        });
        // The earlier tree fails later in its lineage than its concurrent neighbor.
        let (id, read) = if index == 0 {
            reads.next_back()
        } else {
            reads.next()
        }
        .unwrap();
        read.payload.push_str(" -- operator note");
        invalid_nodes.push(id);
    }
    assert!(invalid_nodes[0] > invalid_nodes[1]);

    for id in invalid_nodes {
        let err = portia_lab::verify_scenario_bank_sqlite_h0(&bank).unwrap_err();
        let first = &bank.trees[0].tree_id;
        assert!(
            err.to_string().starts_with(&format!("live SQLite lineage replay failed on tree {first} node {id} (")),
            "{err:#}"
        );
        assert!(
            format!("{err:#}").contains("disallows the reference"),
            "{err:#}"
        );
        bank.trees.reverse();
    }
}

#[test]
fn physical_bank_save_load_and_replay_bind_the_database_the_worker_opens() {
    use portia_lab::{load_scenario_bank_json, save_verified_scenario_bank_json};
    let (bank, expected) = physical_dispatch_bank(WorldPartition::HeldOutEval, 72);
    let tree_id = bank.trees[0].tree_id.clone();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let path = dir.join("bank.json");
    save_verified_scenario_bank_json(&bank, &path).unwrap();
    let mut disallowed = bank.clone();
    let opening = &mut disallowed.trees[0].nodes[0];
    let read_step = opening
        .reference_steps
        .iter_mut()
        .find(|s| s.mode == portia_core::Mode::Read)
        .unwrap();
    // The same harmless SQLite comment is still outside the model's mounted SQL grammar.
    read_step.payload.push_str(" -- operator note");
    let node_id = opening.node_id();
    portia_nursery::procedural_sql::replay_lineage_on_live_driver(&disallowed.trees[0], node_id)
        .unwrap();
    let err = save_verified_scenario_bank_json(&disallowed, &path).unwrap_err();
    assert!(
        format!("{err:#}").contains("disallows the reference"),
        "{err:#}"
    );
    let wire = read(dir, "bank.json");
    assert_eq!(wire["materialized_sql_sha256_by_tree"][&tree_id], expected);
    assert_eq!(
        wire["bank_inventory"][&tree_id]["domain_index"],
        Value::Null
    );
    assert_eq!(load_scenario_bank_json(&path).unwrap(), bank);
    pass(
        dir,
        &[
            "--load-bank-json",
            "bank.json",
            "--self-check",
            "--only-node",
            "0",
            "--out-json",
            "report.json",
        ],
    );
    pass(
        dir,
        &[
            "--load-bank-json",
            "bank.json",
            "--from-report-json",
            "report.json",
            "--out-json",
            "replay.json",
        ],
    );
    assert_eq!(
        read(dir, "replay.json")["bank_content_sha256"],
        wire["bank_content_sha256"]
    );
}

#[test]
fn normal_sweeps_keep_requested_limits_and_report_the_complete_source_shape() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let run = |args: &[&str]| {
        let mut cli = vec![
            "--self-check", "--seed", "7", "--episodes", "1", "--branch-factor", "4",
            "--user-turns", "6", "--max-nodes", "2", "--out-json", "shape.json",
        ];
        cli.extend_from_slice(args);
        pass(dir, &cli);
        read(dir, "shape.json")
    };

    let direct = run(&[]);
    let published = run(&["--save-bank-json", "shape-bank.json"]);
    let loaded = run(&["--load-bank-json", "shape-bank.json"]);
    let root_only = run(&["--load-bank-json", "shape-bank.json", "--only-node", "0"]);
    let empty = run(&[
        "--load-bank-json", "shape-bank.json", "--only-node", "0", "--difficulty-tier", "xhard",
    ]);
    let source = serde_json::json!({"max_children_per_parent": 1, "depth_levels": 2});
    for answer in [&direct, &published, &loaded, &root_only, &empty] {
        assert_eq!(answer["branch_factor"], 4);
        assert_eq!(answer["max_depth"], 6);
        assert_eq!(answer["source_tree_shape"], source);
        assert_eq!(answer["bank_content_sha256"], direct["bank_content_sha256"]);
    }
    assert_eq!(direct["overall"]["nodes"], 2);
    assert_eq!(root_only["overall"]["nodes"], 1);
    assert_eq!(empty["total_episodes"], 0);
    assert_eq!(empty["overall"]["nodes"], 0);
    assert!(read(dir, "shape-bank.json").get("source_tree_shape").is_none());

    pass(dir, &[
        "--act", "standard", "--self-check", "--only-episode", "4", "--only-node", "0",
        "--out-json", "standard-shape.json",
    ]);
    let standard = read(dir, "standard-shape.json");
    assert_eq!(standard["branch_factor"], 3);
    assert_eq!(standard["max_depth"], portia_lab::DEFAULT_NURSERY_TREE_DEPTH);
    assert_eq!(standard["source_tree_shape"], serde_json::json!({
        "max_children_per_parent": 1, "depth_levels": 3
    }));
    assert_eq!(standard["bank_inventory"].as_object().unwrap().len(), 72);
    assert_eq!(standard["overall"]["nodes"], 1);

    pass(dir, &[
        "--self-check", "--episodes", "1", "--max-nodes", "1", "--out-json", "root-shape.json",
    ]);
    assert_eq!(read(dir, "root-shape.json")["source_tree_shape"], serde_json::json!({
        "max_children_per_parent": 0, "depth_levels": 1
    }));

    let mut altered = loaded.clone();
    altered["source_tree_shape"]["max_children_per_parent"] = 3.into();
    write(dir, "changed-shape.json", &altered);
    rejected(dir, &[
        "--from-report-json", "changed-shape.json", "--load-bank-json", "shape-bank.json",
    ], "source tree shape does not match bank inventory");

    // Historical v3 files can retain the recorded materialized depth value.
    let mut archived = loaded;
    archived.as_object_mut().unwrap().remove("source_tree_shape");
    archived["max_depth"] = 2.into();
    write(dir, "old-shape.json", &archived);
    pass(dir, &[
        "--from-report-json", "old-shape.json", "--load-bank-json", "shape-bank.json",
        "--out-json", "regraded-shape.json",
    ]);
    let archived = read(dir, "regraded-shape.json");
    assert_eq!(archived["max_depth"], 2);
    assert!(archived.get("source_tree_shape").is_none());
}

#[path = "scenario_bank_identity/shrink.rs"]
mod shrink;
