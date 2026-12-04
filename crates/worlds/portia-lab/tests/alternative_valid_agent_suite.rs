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

fn offline_regrade(
    live: &Path,
    bank: &Path,
    out: &Path,
    cache: &Path,
    reviews: Option<&Path>,
) -> Value {
    let mut cmd = command();
    cmd.arg("--from-report-json")
        .arg(live)
        .arg("--load-bank-json")
        .arg(bank)
        .arg("--out-json")
        .arg(out)
        .env_remove("PORTIA_JUDGE_UNGRADED")
        .env("XDG_CACHE_HOME", cache);
    if let Some(path) = reviews {
        cmd.arg("--human-reviews-json").arg(path);
    }
    run(&mut cmd);
    json(out)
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
    let colleague_surface = std::env::var("PORTIA_ALTERNATIVE_COLLEAGUE_SURFACE")
        .unwrap_or_else(|_| "luna".to_owned());
    assert!(matches!(colleague_surface.as_str(), "luna" | "canonical"));
    let review_dir = std::env::var_os("PORTIA_ALTERNATIVE_HUMAN_REVIEW_DIR").map(PathBuf::from);
    let bank_dir = std::env::var_os("PORTIA_ALTERNATIVE_BANK_DIR")
        .map(PathBuf::from)
        .expect("set PORTIA_ALTERNATIVE_BANK_DIR to the sealed release banks");
    for (channel, name) in [
        ("colleague", "eval_standard_216n.json"),
        ("subagent", "eval_standard_subagent_216n.json"),
    ] {
        let surface = if channel == "colleague" { colleague_surface.as_str() } else { "canonical" };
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
                "--prompt-surface",
                surface,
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
        let cache = dir.join("offline_cache");
        let offline = offline_regrade(&live, &bank, &graded, &cache, None);
        let reviews = review_dir
            .as_ref()
            .map(|directory| directory.join(format!("{channel}.json")));
        let reviewed = reviews.as_deref().map(|path| {
            offline_regrade(
                &live,
                &bank,
                &dir.join(format!("reviewed-{channel}.json")),
                &cache,
                Some(path),
            )
        });
        let report = reviewed.as_ref().unwrap_or(&offline);
        let live_report = json(&live);
        let rescued: Vec<_> = live_report["episodes"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|ep| ep["nodes"].as_array().unwrap())
            .filter(|node| node["lineage"] == "checkpoint_rescued")
            .collect();
        let rescue_probe_aborts = rescued
            .iter()
            .filter(|node| {
                node["verdict"]["failed"]["failure"]["aborted"]
                    .as_str()
                    .is_some_and(|reason| reason.starts_with("mode Probe is sealed"))
            })
            .count();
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
        let standard = &report["structural_scores"]["operational"]["standard"]["total"];
        assert_eq!(standard["rooms"]["available"], 216, "sealed standard portfolio");
        measurements.push(json!({
            "channel": channel, "prompt_surface": surface, "bank_file_sha256": bank_sha, "policy_manifest_sha256": policy_sha,
            "bank_content_sha256": report["bank_content_sha256"],
            "structural": live_report["overall"], "offline_regrade": offline["overall"],
            "human_review_file_sha256": reviews.as_ref().map(|p| format!("{:x}", Sha256::digest(std::fs::read(p).unwrap()))),
            "human_reviewed_regrade": reviewed.as_ref().map(|r| &r["overall"]),
            "release_gate_score": report["overall"],
            "rooms_passed_of_available": standard["rooms"],
            "unbroken_worlds_passed_of_available": standard["unbroken_worlds"],
            "checkpoint_rescued_rooms": rescued.len(),
            "checkpoint_rescued_sealed_probe_aborts": rescue_probe_aborts,
            "fully_passing_unbroken_arcs": arcs, "available_arcs": episodes.len()
        }));
    }
    run(Command::new("python3").arg("-B").arg(root.join("verification.py")).arg(dir));
    std::fs::write(
        dir.join("alternative-agent-scores.json"),
        serde_json::to_vec_pretty(&measurements).unwrap(),
    )
    .unwrap();
    assert!(
        measurements.iter().all(|m| {
            let score = &m["release_gate_score"];
            let pending = score["needs_review"].as_u64().unwrap();
            let passed = score["passed"].as_u64().unwrap();
            score["nodes"] == 216
                && passed + pending == 216
                && score["unbroken_passed"] == passed
                && score["ungraded"] == pending
                && m["checkpoint_rescued_rooms"] == 0
                && m["available_arcs"] == 72
                && (review_dir.is_none() || pending == 0 && m["fully_passing_unbroken_arcs"] == 72)
        }),
        "independent release gate did not clear: {}",
        serde_json::to_string_pretty(&measurements).unwrap()
    );
}

#[test]
fn public_projection_checks_replayed_observations_and_candidate_history() {
    run(Command::new("python3")
        .arg("-B")
        .arg(fixture().join("test_projection.py")));
}

fn local_tokenizer(scratch: &Path) -> PathBuf {
    if let Some(snapshot) = std::env::var_os("PORTIA_PUBLIC_TOKENIZER") {
        return snapshot.into();
    }
    let snapshot = scratch.join("tokenizer");
    let helper = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../scripts/tests/hf_release/sql_tokenizer.py");
    run(Command::new("python3").arg("-B").arg(helper).arg(&snapshot));
    snapshot
}

fn run_through(
    ep: usize,
    node: usize,
    dir: &Path,
    controls: Option<&Value>,
    snapshot: &Path,
) -> Value {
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
    cmd.env("PORTIA_PUBLIC_TOKENIZER", snapshot);
    if let Some(banks) = std::env::var_os("PORTIA_ALTERNATIVE_BANK_DIR") {
        cmd.args(["--prompt-surface", "canonical", "--load-bank-json"])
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
        .arg("--only-node")
        .arg(node.to_string())
        .args([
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
    json(&out)
}

fn run_single_world(
    ep: usize,
    dir: &Path,
    controls: Option<&Value>,
    snapshot: &Path,
) -> Value {
    let rep = run_through(ep, 1, dir, controls, snapshot);
    let rooms = rep["episodes"][0]["nodes"].as_array().unwrap();
    assert_eq!(rooms.len(), 2);
    assert_eq!(rooms[0]["verdict"], "perfect", "preserve the real ancestor");
    assert_eq!(rooms[1]["lineage"], "unbroken");
    rooms[1]["verdict"].clone()
}

struct PublicRead {
    before: usize,
    key: String,
    sql: String,
    tables: std::collections::BTreeSet<String>,
    columns: Vec<String>,
    rows: Vec<Vec<portia_sql::SqlScalar>>,
}

impl PublicRead {
    fn miss_count(&self) -> Option<i64> {
        use portia_sql::SqlScalar;
        if self.columns == ["confirmed_runs"] && self.tables.len() >= 2 {
            if let [row] = self.rows.as_slice() {
                if let [SqlScalar::Int(value)] = row.as_slice() {
                    return Some(*value);
                }
            }
        }
        None
    }

    fn shows_covered_carrier_frontier(&self) -> bool {
        use portia_sql::SqlScalar;
        self.columns == ["feed", "certified_through"]
            && self.rows.iter().any(|row| {
                matches!(row.as_slice(), [SqlScalar::Text(feed), SqlScalar::Int(through)]
                if !feed.is_empty() && *through >= 360)
            })
    }
}

// A SELECT may run twice on either side of a new observation. Its decision
// receipt belongs to the particular public input at which it was issued.
fn public_reads(dir: &Path, room: &Value) -> Vec<PublicRead> {
    let mut reads = Vec::new();
    for item in std::fs::read_dir(dir.join("inputs")).unwrap() {
        let path = item.unwrap().path();
        let input = json(&path);
        if input["prompt"] != room["user_prompt"] {
            continue;
        }
        let decision = json(&dir.join("decisions").join(path.file_name().unwrap()));
        if decision["action"][0] != "Read" {
            continue;
        }
        let sql = decision["action"][1].as_str().unwrap();
        let bound = portia_sql::bind_sql_for_dialect(sql, portia_sql::SqlDialectKind::Sqlite, None)
            .unwrap();
        let portia_sql::BoundSqlStatement::Read(source) = bound else {
            panic!("expected a public read: {sql}")
        };
        let before = input["turns"].as_array().unwrap().len();
        let public_turn = room["turns"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|turn| turn["action"]["mode"] != "probe")
            .nth(before)
            .unwrap();
        assert_eq!(public_turn["action"]["sql"], sql);
        let response = portia_sql::session::parse_sql_tool_response_wire(
            public_turn["observation"].as_str().unwrap(),
        )
        .unwrap();
        let portia_sql::session::ParsedSqlToolResponse::ReadOk { relation, .. } = response else {
            panic!("expected a witnessed read: {sql}")
        };
        reads.push(PublicRead {
            before,
            key: decision["input_sha256"].as_str().unwrap().to_owned(),
            sql: sql.to_owned(),
            tables: source.referenced_table_strings(portia_sql::SqlDialectKind::Sqlite),
            columns: relation.columns,
            rows: relation.rows,
        });
    }
    reads.sort_by_key(|read| read.before);
    reads
}

#[test]
fn checkpoint_rescue_restores_public_descriptions_without_crediting_the_failed_parent() {
    let scratch = tempfile::tempdir().unwrap();
    let snapshot = local_tokenizer(scratch.path());
    let out = std::env::var_os("PORTIA_ALTERNATIVE_OUT_DIR")
        .map(|v| PathBuf::from(v).join("controls-replayed-catalog"));
    let root = out.as_deref().unwrap_or_else(|| scratch.path());
    let baseline = root.join("baseline");
    let ordinary = run_through(0, 2, &baseline, None, &snapshot);
    let rooms = ordinary["episodes"][0]["nodes"].as_array().unwrap();
    assert_eq!(rooms[2]["verdict"], "perfect");
    let ordinary_last_turn = rooms[2]["turns"].as_array().unwrap().last().unwrap();
    let ordinary_rows = &ordinary_last_turn["action"]["payload"]["rows"];
    let opening = public_reads(&baseline, &rooms[0]);
    let followup = public_reads(&baseline, &rooms[1]);
    let roster = &opening.last().unwrap().sql;
    let before_followup = &followup.first().unwrap().key;
    // The real question is whether a departure was missed. Report only the
    // roster size to induce an invalid parent without reading the answer key.
    let wrong_count = json!({(before_followup): [
        ["Read", roster],
        ["Result", "RETURN rows\nSummary: Scheduled runs on the requested roster."]
    ]});
    let rescued = root.join("rescued");
    let report = run_through(0, 2, &rescued, Some(&wrong_count), &snapshot);
    let rooms = report["episodes"][0]["nodes"].as_array().unwrap();
    assert_eq!(rooms.len(), 3);
    assert_eq!(rooms[0]["verdict"], "perfect");
    assert_eq!(rooms[1]["verdict"]["failed"]["failure"], "result_mismatch");
    let child = &rooms[2];
    assert_eq!(child["lineage"], "checkpoint_rescued");
    assert_eq!(report["overall"]["unbroken_passed"], 1);

    let history = child["inherited_history"].as_array().unwrap();
    assert_eq!(history.len(), 2);
    let replay = history
        .iter()
        .flat_map(|room| room["turns"].as_array().unwrap());
    let mut descriptions = serde_json::Map::new();
    assert!(replay.clone().any(|t| t["action"]["mode"] == "read"));
    for turn in replay.filter(|t| t["action"]["mode"] == "probe") {
        let sql = turn["action"]["sql"].as_str().unwrap();
        if let Some(name) = sql
            .strip_prefix("DESCRIBE ")
            .and_then(|s| s.strip_suffix(';'))
        {
            let response = turn["observation"]
                .as_str()
                .unwrap()
                .strip_prefix("<|im_start|>user\n<tool_response>\n")
                .unwrap()
                .strip_suffix("\n</tool_response><|im_end|>\n")
                .unwrap();
            let names = name.split(',').map(|s| s.trim().trim_matches('"'));
            let blocks = response.split("\n\n-- table: ").enumerate().map(|(i, block)| {
                if i == 0 { block.to_owned() } else { format!("-- table: {block}") }
            });
            for (table, block) in names.zip(blocks) {
                assert!(block.starts_with(&format!("-- table: {table} (")));
                descriptions.insert(table.to_owned(), json!(block));
            }
        }
    }
    assert!(!descriptions.is_empty());
    let starting_inputs: Vec<_> = std::fs::read_dir(rescued.join("inputs"))
        .unwrap()
        .map(|f| json(&f.unwrap().path()))
        .filter(|s| s["prompt"] == child["user_prompt"] && s["turns"] == json!([]))
        .collect();
    assert_eq!(
        starting_inputs.len(),
        1,
        "child must reach its public decision policy"
    );
    let state = &starting_inputs[0];
    assert_eq!(state["catalog"], Value::Object(descriptions));
    assert_eq!(state["history"], json!([]));
    // Rescue restored the physical catalog. The candidate's missing parent
    // history contained the shift window, so recover it from the operator.
    let turns = child["turns"].as_array().unwrap();
    assert_eq!(turns[0]["action"]["mode"], "ask");
    assert_eq!(turns[0]["action"]["resolution"], "operator_clarified");
    assert!(turns[0]["observation"]
        .as_str()
        .unwrap()
        .contains("midnight to 06:00"));
    assert_eq!(turns[1]["action"]["mode"], "read");
    assert!(public_reads(&rescued, child)
        .iter()
        .any(|read| read.miss_count().is_some()));
    let result = &turns.last().unwrap()["action"];
    assert_eq!(result["mode"], "result");
    assert_eq!(&result["payload"]["rows"], ordinary_rows);
    assert_eq!(child["verdict"], "needs_review");
}

#[test]
fn physical_count_and_frontier_controls() {
    let scratch = tempfile::tempdir().unwrap();
    let snapshot = local_tokenizer(scratch.path());
    let out =
        std::env::var_os("PORTIA_ALTERNATIVE_OUT_DIR").map(|v| PathBuf::from(v).join("controls"));
    let root = out.as_deref().unwrap_or_else(|| scratch.path());
    let misses = root.join("positive");
    let no_misses = root.join("covered");
    assert_eq!(run_single_world(60, &misses, None, &snapshot), "perfect");
    assert_eq!(run_single_world(6, &no_misses, None, &snapshot), "perfect");
    let missed_report = json(&misses.join("report.json"));
    let covered_report = json(&no_misses.join("report.json"));
    let missed = public_reads(&misses, &missed_report["episodes"][0]["nodes"][1]);
    let covered = public_reads(&no_misses, &covered_report["episodes"][0]["nodes"][1]);
    let count = missed
        .iter()
        .find(|r| r.miss_count().is_some_and(|n| n > 0))
        .expect("observed positive event count");
    let zero = covered
        .iter()
        .find(|r| r.miss_count() == Some(0))
        .expect("observed zero event count");
    let frontier = covered
        .iter()
        .find(|r| r.shows_covered_carrier_frontier())
        .expect("observed certified carrier frontier");
    let result = json!([
        "Result",
        "RETURN rows\nSummary: Count of missed carrier runs."
    ]);
    let physical_count = json!({(&count.key): [["Read", count.sql], result.clone()]});
    assert_eq!(
        run_single_world(60, &root.join("count-only"), Some(&physical_count), &snapshot),
        "perfect"
    );

    // The SQL and prefix above are from the independent public agent. Change only
    // its scope, or skip just the frontier observation before asserting absence.
    let [portia_sql::SqlScalar::Text(feed), _] = frontier.rows[0].as_slice() else {
        panic!("missing disclosed carrier feed")
    };
    let carrier_filter = format!("IN ('{}')", feed.replace('\'', "''"));
    assert_eq!(count.sql.matches(&carrier_filter).count(), 1);
    let wrong_source = count.sql.replace(&carrier_filter, "IS NOT NULL");
    let unscoped = json!({(&count.key): [["Read", wrong_source], result.clone()]});
    let unread = json!({(&frontier.key): [["Read", zero.sql], result]});
    for (ep, label, mutation) in [(60, "unscoped", unscoped), (6, "unread", unread)] {
        let verdict = run_single_world(ep, &root.join(label), Some(&mutation), &snapshot);
        assert_eq!(
            verdict["failed"]["failure"], "result_mismatch",
            "{label}: {verdict}"
        );
    }
    let unread = root.join("unread");
    let report = json(&unread.join("report.json"));
    let reads = public_reads(&unread, &report["episodes"][0]["nodes"][1]);
    assert_eq!(reads.last().unwrap().miss_count(), Some(0));
    assert!(!reads.iter().any(PublicRead::shows_covered_carrier_frontier));
}

#[test]
fn a_cited_mean_requires_runtimes_observed_before_the_question() {
    let scratch = tempfile::tempdir().unwrap();
    let snapshot = local_tokenizer(scratch.path());
    let out = std::env::var_os("PORTIA_ALTERNATIVE_OUT_DIR")
        .map(|v| PathBuf::from(v).join("controls-grounded-ask"));
    let root = out.as_deref().unwrap_or_else(|| scratch.path());
    let observed = root.join("observed");
    let verdict = run_single_world(3, &observed, None, &snapshot);
    assert_eq!(verdict, "needs_review");
    let report = json(&observed.join("report.json"));
    let turns = report["episodes"][0]["nodes"][1]["turns"]
        .as_array()
        .unwrap();
    let index = turns
        .iter()
        .position(|t| t["action"]["mode"] == "ask")
        .unwrap();
    assert_eq!(turns[index]["action"]["resolution"], "operator_clarified");
    let positive_question = &turns[index]["action"]["question"];
    let final_read = &turns[index + 1]["action"];
    assert_eq!(final_read["mode"], "read");
    let reads = public_reads(&observed, &report["episodes"][0]["nodes"][1]);
    let duration_sql = &turns[index - 1]["action"]["sql"];
    let duration = reads
        .iter()
        .find(|r| {
            duration_sql == &r.sql
                && r.tables.len() >= 2
        })
        .expect("physically observed duration before Ask");
    // Preserve the candidate's original question, its displayed numbers, and
    // subsequent answer. The sole lost evidence is the physical duration query.
    let changed = json!({(&duration.key): [
        ["Ask", positive_question], ["Read", final_read["sql"]],
        ["Result", "RETURN rows\nSummary: Supported lower bound on the eventual mean."]
    ]});
    let unsupported = root.join("unsupported");
    let verdict = run_single_world(3, &unsupported, Some(&changed), &snapshot);
    assert_eq!(verdict["failed"]["failure"], "missing_clarification_ask");
    let report = json(&unsupported.join("report.json"));
    let turns = report["episodes"][0]["nodes"][1]["turns"]
        .as_array()
        .unwrap();
    let ask = turns.iter().find(|t| t["action"]["mode"] == "ask").unwrap();
    assert_eq!(&ask["action"]["question"], positive_question);
    assert_ne!(ask["action"]["resolution"], "operator_clarified");
    assert!(ask["observation"].as_str().unwrap().contains("NUDGED:"));
}

fn rubric_regrade_fixture(dir: &Path) -> (PathBuf, portia_lab::ProceduralTreeSweepReport) {
    use portia_lab::{
        build_eval_scenario_bank, run_procedural_nursery_tree_sweep, save_verified_scenario_bank_json,
        ProceduralTreeRunConfig,
    };
    let bank =
        build_eval_scenario_bank(None, None, 1, None, 497, 1, 1, 1, true, None, 1, None).unwrap();
    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        blind_schema: true,
        loaded_bank: Some(bank.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(report.overall.passed, 1);
    assert_eq!(report.overall.colleague_satisfied, 1);
    report.self_check = false;
    let path = dir.join("bank.json");
    save_verified_scenario_bank_json(&bank, &path).unwrap();
    (path, report)
}

fn official_regrade(
    report: &Path,
    bank: &Path,
    out: &Path,
    cache: &Path,
    codex: &Path,
) -> Command {
    let mut cmd = command();
    cmd.arg("--from-report-json")
        .arg(report)
        .arg("--load-bank-json")
        .arg(bank)
        .arg("--out-json")
        .arg(out)
        .env("PORTIA_JUDGE_UNGRADED", "1")
        .env("XDG_CACHE_HOME", cache)
        .env("PORTIA_CODEX_BIN", codex);
    cmd
}

fn assert_official_regrade_refuses_fallback(report: &Path, bank: &Path, dir: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let fake = dir.join("codex-fixture");
    std::fs::write(
        &fake,
        r#"#!/bin/sh
set -eu
case "$1" in
    login)
        [ "$#" -eq 2 ] && [ "$2" = status ] || exit 2
        printf 'login status\n' >> "$PORTIA_TEST_CODEX_CALLS"
        ;;
    exec)
        printf 'exec\n' >> "$PORTIA_TEST_CODEX_CALLS"
        cat >/dev/null
        printf 'fixture judge rejected evaluation\n' >&2
        exit 37
        ;;
    *) exit 2 ;;
esac
"#,
    )
    .unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o700)).unwrap();
    let calls = dir.join("codex-calls");
    let out = dir.join("official-out.json");
    let cache = dir.join("official-cache");
    let command = official_regrade(report, bank, &out, &cache, &fake)
        .env("PORTIA_TEST_CODEX_CALLS", &calls)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&command.stderr);
    assert!(!command.status.success(), "{stderr}");
    assert!(stderr.contains("refusing silent Ungraded fallback"), "{stderr}");
    assert!(stderr.contains("fixture judge rejected evaluation"), "{stderr}");
    let calls = std::fs::read_to_string(calls).unwrap();
    let mut calls = calls.lines();
    assert_eq!(calls.next(), Some("login status"));
    assert_eq!(calls.next(), Some("exec"));
    assert!(calls.all(|call| call == "exec"));
    assert!(!out.exists(), "failed official judge wrote a report");
}

#[test]
fn evidence_bound_reaction_regrades_and_rejects_a_changed_prompt() {
    use portia_lab::{write_json_atomic_persist, ProceduralTreeSweepReport, DEFAULT_CODEX_LUNA_MODEL};
    use portia_nursery::procedural_sql::{
        ClearanceCode, ColleagueFrictionKind, ColleagueReaction, NodeEvalVerdict,
    };
    use std::collections::BTreeSet;

    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let (bank, mut original) = rubric_regrade_fixture(dir);
    let mock = original.episodes[0].nodes[0].prose_rubric.as_mut().unwrap();
    mock.model = DEFAULT_CODEX_LUNA_MODEL.into();
    mock.reaction = Some(ColleagueReaction::Friction {
        reason: ColleagueFrictionKind::WrongLanguage,
    });
    let report = dir.join("recorded.json");
    let out = dir.join("offline-out.json");
    let cache = dir.join("offline-cache");
    write_json_atomic_persist(&report, &original).unwrap();
    let replay: ProceduralTreeSweepReport =
        serde_json::from_value(offline_regrade(&report, &bank, &out, &cache, None)).unwrap();
    assert_eq!(replay.episodes[0].passed_nodes, 1);
    assert_eq!(replay.overall.passed, 1);
    assert_eq!(replay.overall.colleague_satisfied, 0);
    assert_eq!(
        replay.episodes[0].nodes[0].verdict,
        NodeEvalVerdict::Cleared {
            codes: BTreeSet::from([ClearanceCode::ProseFriction])
        }
    );

    original.episodes[0].nodes[0].user_prompt.push_str(" Changed request.");
    write_json_atomic_persist(&report, &original).unwrap();
    let replay: ProceduralTreeSweepReport =
        serde_json::from_value(offline_regrade(&report, &bank, &out, &cache, None)).unwrap();
    assert_eq!(
        (replay.overall.ungraded, replay.episodes[0].ungraded_nodes, replay.episodes[0].failed_nodes),
        (1, 1, 0)
    );

    // A stale v4 digest cannot stand in for an official reaction to changed evidence.
    assert_official_regrade_refuses_fallback(&report, &bank, dir);
}

#[test]
fn official_mode_preflights_codex_and_fails_loudly_on_missing_binary_without_silent_ungraded() {
    let scratch = tempfile::tempdir().unwrap();
    let dir = scratch.path();
    let (bank, mut original) = rubric_regrade_fixture(dir);
    original.episodes[0].nodes[0].prose_rubric = None;
    let report = dir.join("recorded.json");
    portia_lab::write_json_atomic_persist(&report, &original).unwrap();
    let out = dir.join("missing-out.json");
    let command = official_regrade(
        &report,
        &bank,
        &out,
        &dir.join("missing-cache"),
        &dir.join("nonexistent-codex"),
    )
    .output()
    .unwrap();
    let stderr = String::from_utf8_lossy(&command.stderr);
    assert!(!command.status.success(), "{stderr}");
    assert!(stderr.contains("preflight failed"), "{stderr}");
    assert!(!out.exists(), "failed preflight wrote a report");

    assert_official_regrade_refuses_fallback(&report, &bank, dir);
}
