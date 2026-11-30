//! Exercise the publication, self-check and archived regrade command paths without a model.
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn nursery(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_portia-lab"))
        .current_dir(dir)
        .arg("nursery")
        .args(args)
        .output()
        .unwrap()
}
fn pass(dir: &Path, args: &[&str]) {
    let out = nursery(dir, args);
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
fn rejected(dir: &Path, args: &[&str], message: &str) {
    let out = nursery(dir, args);
    assert!(!out.status.success(), "{args:?} succeeded unexpectedly");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains(message),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

    let mut altered = bank.clone();
    altered["trees"][1]["nodes"][0]["user_prompt"] =
        "Different instruction on an unselected tree.".into();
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
    rejected(dir, &regrade, "current publication format");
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
    pass(
        dir,
        &[
            "--bank-only",
            "--build-calibration-bank",
            "--seed",
            "463",
            "--episodes",
            "1",
            "--scale-band",
            "sweet-spot",
            "--save-bank-json",
            "input.json",
        ],
    );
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
