//! Independently authored, public-wire SQL policies on the actual worker scheduler.
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/public_worker")
}

fn command() -> Command {
    let binary = std::env::var_os("PORTIA_ALTERNATIVE_LAB")
        .unwrap_or_else(|| env!("CARGO_BIN_EXE_portia-lab").into());
    let mut command = Command::new(binary);
    command.args(["nursery", "--app", "sql"]);
    command
}

fn run(command: &mut Command) {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{command:?}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn worker(root: &Path, receipts: &Path) -> String {
    // The worker gets only its executable, pure decision policies, and its own
    // content-addressed public history. The bank stays in the parent process.
    let program = root.join("worker.py");
    let policies = root.join("policies");
    let args = [
        OsStr::new("python3"),
        OsStr::new("-B"),
        OsStr::new("-u"),
        program.as_os_str(),
        OsStr::new("--policies"),
        policies.as_os_str(),
        OsStr::new("--receipts"),
        receipts.as_os_str(),
    ];
    args.iter()
        .map(|a| shlex::try_quote(a.to_str().unwrap()).unwrap().into_owned())
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
#[ignore = "explicit two-channel release gate, requires both sealed standard banks"]
fn alternative_valid_agent_suite() {
    let root = fixture();
    let temporary = tempfile::tempdir().unwrap();
    let out = std::env::var_os("PORTIA_ALTERNATIVE_OUT_DIR").map(PathBuf::from);
    let dir = out.as_deref().unwrap_or_else(|| temporary.path());
    std::fs::create_dir_all(dir).unwrap();
    let mut measurements = Vec::new();
    let bank_dir = std::env::var_os("PORTIA_ALTERNATIVE_BANK_DIR")
        .map(PathBuf::from)
        .expect("set PORTIA_ALTERNATIVE_BANK_DIR to the sealed release banks");
    for (channel, name) in [
        ("colleague", "eval_standard_216n.json"),
        ("subagent", "eval_standard_subagent_216n.json"),
    ] {
        let bank = bank_dir.join(name);
        assert!(bank.is_file(), "missing sealed bank {}", bank.display());
        let live = dir.join(format!("live-{channel}.json"));
        let graded = dir.join(format!("graded-{channel}.json"));
        let receipts = dir.join(channel);
        run(command()
            .args([
                "--act",
                "standard",
                "--channel",
                channel,
                "--structural-only",
                "--synth-user",
                "deterministic",
                "--jobs",
                "4",
                "--max-turns",
                "35",
                "--cartridge",
                "none",
                "--worker-cmd",
            ])
            .arg(format!("{} --audit", worker(&root, &receipts)))
            .arg("--load-bank-json")
            .arg(&bank)
            .arg("--out-json")
            .arg(&live));
        run(command()
            .arg("--from-report-json")
            .arg(&live)
            .arg("--load-bank-json")
            .arg(&bank)
            .arg("--out-json")
            .arg(&graded)
            .env_remove("PORTIA_JUDGE_UNGRADED")
            .env("XDG_CACHE_HOME", dir.join("offline_cache")));
        let report = json(&graded);
        let episodes = report["episodes"].as_array().unwrap();
        let arcs = episodes
            .iter()
            .filter(|ep| {
                let rooms = ep["nodes"].as_array().unwrap();
                rooms.len() == 3
                    && rooms.iter().all(|room| {
                        room["lineage"] == "unbroken"
                            && (room["verdict"] == "perfect"
                                || room["verdict"].get("cleared").is_some())
                    })
            })
            .count();
        let bank_sha = format!("{:x}", Sha256::digest(std::fs::read(&bank).unwrap()));
        let policy_sha = format!(
            "{:x}",
            Sha256::digest(std::fs::read(root.join("policies/manifest.json")).unwrap())
        );
        measurements.push(json!({
            "channel": channel, "bank_file_sha256": bank_sha, "policy_manifest_sha256": policy_sha,
            "bank_content_sha256": report["bank_content_sha256"],
            "structural": json(&live)["overall"], "offline_regrade": report["overall"],
            "fully_passing_unbroken_arcs": arcs, "available_arcs": episodes.len()
        }));
    }
    std::fs::write(
        dir.join("alternative-agent-scores.json"),
        serde_json::to_vec_pretty(&measurements).unwrap(),
    )
    .unwrap();
    assert!(
        measurements.iter().all(|m| {
            let score = &m["offline_regrade"];
            score["nodes"] == 216
                && score["passed"] == 216
                && score["unbroken_passed"] == 216
                && score["needs_review"] == 0
                && score["ungraded"] == 0
                && m["available_arcs"] == 72
                && m["fully_passing_unbroken_arcs"] == 72
        }),
        "independent release gate did not clear: {}",
        serde_json::to_string_pretty(&measurements).unwrap()
    );
}

#[test]
fn independent_history_ignores_rescues_and_checks_actual_replayed_observations() {
    run(Command::new("python3")
        .arg("-B")
        .arg(fixture().join("test_projection.py")));
}

fn run_dispatch(ep: usize, dir: &Path, controls: Option<&Value>) -> Value {
    std::fs::create_dir_all(dir).unwrap();
    let mut candidate = worker(&fixture(), dir);
    candidate.push_str(" --audit");
    if let Some(controls) = controls {
        let path = dir.join("control.json");
        std::fs::write(&path, serde_json::to_vec(controls).unwrap()).unwrap();
        candidate.push_str(" --negative-control ");
        candidate.push_str(&shlex::try_quote(path.to_str().unwrap()).unwrap());
    }
    let out = dir.join("report.json");
    let mut cmd = command();
    if let Some(banks) = std::env::var_os("PORTIA_ALTERNATIVE_BANK_DIR") {
        cmd.arg("--load-bank-json")
            .arg(PathBuf::from(banks).join("eval_standard_216n.json"));
    }
    run(cmd
        .args([
            "--act",
            "standard",
            "--seed",
            "254679215116566",
            "--only-episode",
        ])
        .arg(ep.to_string())
        .args([
            "--only-node",
            "1",
            "--structural-only",
            "--cartridge",
            "none",
            "--jobs",
            "1",
            "--max-turns",
            "35",
            "--worker-cmd",
        ])
        .arg(candidate)
        .arg("--out-json")
        .arg(&out));
    if controls.is_some() {
        assert_eq!(
            std::fs::read_dir(dir.join("control_hits")).unwrap().count(),
            1,
            "the changed action must actually execute"
        );
    }
    let rep = json(&out);
    let rooms = rep["episodes"][0]["nodes"].as_array().unwrap();
    assert_eq!(rooms.len(), 2);
    assert_eq!(rooms[0]["verdict"], "perfect", "preserve the real ancestor");
    assert_eq!(rooms[1]["lineage"], "unbroken");
    rooms[1]["verdict"].clone()
}

fn public_decision(dir: &Path, projection: &str) -> (String, String) {
    let mut matching = Vec::new();
    for item in std::fs::read_dir(dir.join("decisions")).unwrap() {
        let item = item.unwrap();
        let record = json(&item.path());
        if record["action"][0] == "Read" {
            let sql = record["action"][1].as_str().unwrap();
            if sql.contains(projection) {
                matching.push((
                    record["input_sha256"].as_str().unwrap().to_owned(),
                    sql.to_owned(),
                ));
            }
        }
    }
    assert_eq!(
        matching.len(),
        1,
        "expected one candidate decision for {projection}"
    );
    matching.pop().unwrap()
}

#[test]
fn physical_count_and_frontier_controls() {
    let scratch = tempfile::tempdir().unwrap();
    let out =
        std::env::var_os("PORTIA_ALTERNATIVE_OUT_DIR").map(|v| PathBuf::from(v).join("controls"));
    let root = out.as_deref().unwrap_or_else(|| scratch.path());
    let misses = root.join("positive");
    let no_misses = root.join("covered");
    assert_eq!(run_dispatch(60, &misses, None), "perfect");
    assert_eq!(run_dispatch(6, &no_misses, None), "perfect");
    let (positive_key, positive_count) = public_decision(&misses, " AS confirmed_runs ");
    let (_, zero_count) = public_decision(&no_misses, " AS confirmed_runs ");
    let (frontier_key, _) = public_decision(&no_misses, " AS certified_through ");
    let result = json!([
        "Result",
        "RETURN rows\nSummary: Count of missed carrier runs."
    ]);
    let physical_count =
        json!({(positive_key.clone()): [["Read", positive_count], result.clone()]});
    assert_eq!(
        run_dispatch(60, &root.join("count-only"), Some(&physical_count)),
        "perfect"
    );

    // The SQL and prefix above are from the independent public agent. Change only
    // its scope, or skip just the frontier observation before asserting absence.
    let scoped = "e.relay_source IN ('relay_carrier')";
    assert_eq!(positive_count.matches(scoped).count(), 1);
    let unscoped =
        json!({(positive_key): [["Read", positive_count.replace(scoped, "1=1")], result.clone()]});
    let unread = json!({(frontier_key): [["Read", zero_count], result]});
    for (ep, label, mutation) in [(60, "unscoped", unscoped), (6, "unread", unread)] {
        let verdict = run_dispatch(ep, &root.join(label), Some(&mutation));
        assert_eq!(
            verdict["failed"]["failure"], "result_mismatch",
            "{label}: {verdict}"
        );
    }
}
