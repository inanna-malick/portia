//! Exercise the advertised copy-last-read switch across separate blind CLI invocations.
use std::path::Path;
use std::process::Command;

use serde_json::Value;

fn play(dir: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_portia-lab"))
        .args(["nursery", "--app", "sql", "--playtest-dir"])
        .arg(dir)
        .arg("--self-check")
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?}\n{}\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn copy_last_read_returns_the_players_reversed_route_report_with_its_sql_witness() {
    let session = tempfile::tempdir().unwrap();
    let dir = session.path();
    play(
        dir,
        &[
            "--seed",
            "7",
            "--act",
            "standard",
            "--only-episode",
            "4",
            "--only-node",
            "0",
            "--synth-user",
            "deterministic",
        ],
    );
    let state_path = dir.join("playtest_state.json");
    let state: Value = serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
    let mut reversed = String::new();
    let summary = "The table shows the October mean delivery latency in minutes for each route.";
    for step in state["tree"]["nodes"][0]["reference_steps"]
        .as_array()
        .unwrap()
    {
        let payload = step["payload"].as_str().unwrap();
        match step["mode"].as_str().unwrap().to_ascii_lowercase().as_str() {
            "probe" => {
                play(
                    dir,
                    &["--playtest-mode", "probe", "--playtest-payload", payload],
                );
            }
            "read" => {
                let (by_route, _) = payload.rsplit_once(" ORDER BY ").unwrap();
                reversed = format!("{by_route} ORDER BY 1 DESC;");
                let read = play(
                    dir,
                    &["--playtest-mode", "read", "--playtest-payload", &reversed],
                );
                assert!(read.contains("--playtest-copy-last-read"), "{read}");
            }
            "result" => {
                let verdict = play(
                    dir,
                    &[
                        "--playtest-mode",
                        "result",
                        "--playtest-copy-last-read",
                        "--playtest-payload",
                        summary,
                    ],
                );
                assert!(verdict.contains("tier=PERFECT"), "{verdict}");
                assert!(verdict.contains("[PLAYTEST PATH FINISHED]"), "{verdict}");
            }
            mode => panic!("unexpected route report step {mode}"),
        }
    }
    let state: Value = serde_json::from_slice(&std::fs::read(state_path).unwrap()).unwrap();
    let result = &state["room_turns"].as_array().unwrap().last().unwrap()["action"];
    assert_eq!(result["mode"], "result");
    assert_eq!(result["row_source"], "last_read_cursor");
    assert_eq!(result["payload"]["verified_sql"], reversed);
    assert_eq!(result["payload"]["summary"], summary);
    assert_eq!(result["payload"]["rows"].as_array().unwrap().len(), 2);
}
