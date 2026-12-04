//! Operator-path parity across one resident checkpoint and fresh stdio workers.
use super::{
    semantic_rooms, Fixture, ProceduralTreeSweepReport, ScenarioNodeReceipt, CPU_ENV, FAMILY,
};
use anyhow::{ensure, Context, Result};
use portia_core::CartridgeRequestSpec;
use portia_lab::FrontierBatchReceipt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Instant,
};

fn scripts() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts")
}

struct Daemon {
    child: Child,
    url: String,
    previous_mount: RefCell<Option<(Option<String>, u64)>>,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Daemon {
    fn start(fixture: &Fixture, root: &Path) -> Result<Self> {
        let start = Instant::now();
        let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
        let child = Command::new(python)
            .arg(scripts().join("portia_qwen_http_worker.py"))
            .arg("--model-path")
            .arg(&fixture.checkpoint)
            .args([
                "--model-family",
                FAMILY,
                "--http-host",
                "127.0.0.1",
                "--http-port",
                "0",
            ])
            .arg("--blob-dir")
            .arg(root.join("blobs"))
            .envs(CPU_ENV.iter().copied())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut daemon = Self {
            child,
            url: String::new(),
            previous_mount: RefCell::default(),
        };
        let mut lines = BufReader::new(daemon.child.stderr.take().unwrap()).lines();
        for line in lines.by_ref() {
            let line = line?;
            if let Ok(banner) = serde_json::from_str::<Value>(&line) {
                if banner["status"] == "http_daemon_listening" {
                    daemon.url = banner["url"]
                        .as_str()
                        .context("daemon banner url")?
                        .to_owned();
                    assert!(daemon.url.starts_with("http://127.0.0.1:"));
                    assert_eq!(banner["worker_pid"], daemon.child.id());
                    break;
                }
            }
            eprintln!("{line}");
        }
        ensure!(!daemon.url.is_empty(), "worker exited before listening");
        std::thread::spawn(move || {
            for line in lines.map_while(Result::ok) {
                eprintln!("{line}");
            }
        });
        eprintln!(
            "[resident-parity] startup_ms={} pid={}",
            start.elapsed().as_millis(),
            daemon.child.id()
        );
        Ok(daemon)
    }

    fn check_health(&self, manifest: Option<&Path>) -> Result<()> {
        let health: Value = portia_lab::test_support::run_on_lab_runtime(async {
            Ok(reqwest::get(format!("{}/health", self.url))
                .await?
                .error_for_status()?
                .json()
                .await?)
        })?;
        assert_eq!(health["worker_pid"], self.child.id());
        assert_eq!(health["checkpoint_load_count"], 1);
        assert_eq!(health["non_empty_kv_slots"], 0);
        let digest = manifest
            .map(|path| fs::read(path).map(|b| format!("{:x}", Sha256::digest(b))))
            .transpose()?;
        assert_eq!(
            health["provenance"]["cartridge_mounted"],
            manifest.is_some()
        );
        assert_eq!(health["provenance"]["cartridge_sha256"], json!(digest));
        let epoch = health["mount_epoch"]
            .as_u64()
            .context("missing mount epoch")?;
        if let Some((previous, previous_epoch)) =
            self.previous_mount.replace(Some((digest.clone(), epoch)))
        {
            if digest == previous {
                assert_eq!(epoch, previous_epoch);
            } else {
                assert_eq!(
                    epoch,
                    previous_epoch + 1,
                    "mount must advance exactly once from {previous_epoch}"
                );
            }
        }
        eprintln!("[resident-parity] mount_epoch={epoch} pid={} checkpoint_load_count=1 non_empty_kv_slots=0", self.child.id());
        Ok(())
    }
}

fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| path.display().to_string())
}

#[derive(Debug, PartialEq)]
struct Sweep {
    rooms: Vec<ScenarioNodeReceipt>,
    frontier: FrontierBatchReceipt,
}

#[derive(Debug, PartialEq)]
struct Harvest {
    frontier: Value,
    transcript: Value,
    sidecar: String,
    activation_digests: Vec<String>,
}

struct Arm<'a> {
    fixture: &'a Fixture,
    manifest: Option<&'a Path>,
    transport: Option<&'a Daemon>,
    directory: PathBuf,
    jobs: usize,
}

impl Arm<'_> {
    fn invoke(&self, capture: bool) -> Result<Value> {
        let start = Instant::now();
        let binary = env!("CARGO_BIN_EXE_portia-lab");
        let report = self
            .directory
            .join(if capture { "receipt.json" } else { "eval.json" });
        let mut cmd = Command::new(binary);
        cmd.args(["nursery", "--app", "sql", "--model"])
            .arg(&self.fixture.checkpoint)
            .args(["--model-family", FAMILY, "--cartridge"])
            .arg(self.manifest.unwrap_or(Path::new("none")))
            .arg("--load-bank-json")
            .arg(self.directory.parent().unwrap().join("bank.json"))
            .args([
                "--jobs",
                &self.jobs.to_string(),
                "--worker-sharing",
                "frontier-batch",
            ])
            .arg("--out-json")
            .arg(&report)
            .envs(CPU_ENV.iter().copied())
            .env("PORTIA_SCRIPTS_DIR", scripts());
        if let Some(daemon) = self.transport {
            cmd.arg("--worker-url").arg(&daemon.url);
        }
        if capture {
            cmd.arg("--oracle-capture-out")
                .arg(self.directory.join("capture.json"))
                .args([
                    "--calibration-thinking-tokens",
                    "3",
                    "--target-layer",
                    "1",
                    "--max-batch-size",
                    "2",
                ]);
        } else {
            cmd.args([
                "--record-calibration-rollout",
                "--structural-only",
                "--decode-preset",
                "wind-tunnel-rapid",
                "--max-turns",
                "4",
                "--max-batch-size",
                "2",
            ]);
        }
        let output = cmd.output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        ensure!(output.status.success(), "{cmd:?} failed: {stderr}");
        let starts = stderr.matches("status=starting_worker ").count();
        eprintln!(
            "[resident-parity] arm={} operation={} elapsed_ms={} fresh_worker_starts={starts}",
            self.directory.file_name().unwrap().to_string_lossy(),
            if capture { "harvest" } else { "eval" },
            start.elapsed().as_millis()
        );
        assert_eq!(starts, usize::from(self.transport.is_none()), "{stderr}");
        if let Some(daemon) = self.transport {
            daemon.check_health(self.manifest)?;
        }
        read(&report)
    }

    fn evaluate(&self) -> Result<Sweep> {
        let report: ProceduralTreeSweepReport = serde_json::from_value(self.invoke(false)?)?;
        let slots = report
            .episodes
            .iter()
            .flat_map(|e| &e.nodes)
            .map(|r| r.worker_slot)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            slots.len(),
            self.jobs,
            "each ready slot must execute a real room"
        );
        let rooms = semantic_rooms(&report);
        assert_eq!(rooms.len(), 4);
        assert!(rooms.iter().any(|r| !r.turns.is_empty()
            && r.rollout
                .as_ref()
                .is_some_and(|rollout| rollout.spans.iter().any(|s| matches!(
                    s.kind,
                    portia_runtime::EpisodeSpanKind::AssistantRelaySpan { .. }
                ) && !s
                    .token_ids
                    .is_empty()))));
        let frontier = report
            .frontier_batch
            .context("missing live frontier receipt")?;
        assert_eq!(frontier.actual_max_batch_size, 2);
        assert_eq!(
            frontier.actual_by_operation,
            portia_runtime::FrontierBatchWidths {
                prefill: 2,
                raw: 0,
                constrained: 2,
            }
        );
        for room in &rooms {
            assert!(!room.verdict.is_ungraded(), "ungraded room: {:?}", room.verdict);
            assert_eq!(
                room.verdict.is_pass(),
                self.manifest.is_some(),
                "unexpected grade: {:?}",
                room.verdict
            );
            let modes: Vec<_> = room.turns.iter().map(|turn| turn.action.mode()).collect();
            assert_eq!(
                modes,
                [
                    portia_core::Mode::Probe,
                    portia_core::Mode::Probe,
                    portia_core::Mode::Read,
                    portia_core::Mode::Result
                ]
            );
            let spans = &room
                .rollout
                .as_ref()
                .context("missing recorded room")?
                .spans;
            let mut thoughts = spans.iter().filter(|span| {
                matches!(
                    span.kind,
                    portia_runtime::EpisodeSpanKind::AssistantRelaySpan {
                        phase: portia_core::relay::RelayPhase::ThinkingBody,
                        ..
                    }
                )
            });
            ensure!(
                thoughts.clone().next().is_some()
                    && thoughts.all(|s| s.text == "</think>" && s.token_ids == [248069]),
                "expected the model to emit its native thought closer on every turn"
            );
        }
        assert_eq!(report.jobs, self.jobs);
        eprintln!(
            "[resident-parity] live_jobs={} actual_widths={:?} rooms={}",
            report.jobs,
            frontier.actual_by_operation,
            rooms.len()
        );
        Ok(Sweep { rooms, frontier })
    }

    fn harvest(&self) -> Result<Harvest> {
        let receipt = self.invoke(true)?;
        assert_eq!(receipt["reference_trees_acquired"], 2);
        assert_eq!(receipt["reference_trees_reused"], 0);
        let frontier = receipt["reference_frontier_batch"].clone();
        assert_eq!(frontier["actual_max_batch_size"], 2);
        let capture = read(&self.directory.join("capture.json"))?;
        let sidecar = self.directory.join(
            capture["activations_safetensors"]
                .as_str()
                .context("missing sidecar")?,
        );
        let bytes = fs::read(sidecar)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!(capture["activations_safetensors_sha256"], digest);
        let transcript = json!([
            capture["oracle_decisions"],
            capture["capture_row_token_ids"],
            capture["capture_row_banks"],
            capture["operational_tape"]
        ]);
        let rows = capture["capture_row_token_ids"]
            .as_array()
            .context("missing captured token IDs")?
            .len();
        assert!(rows > 0);
        assert_eq!(receipt["total_captured_states"], rows);
        eprintln!("[resident-parity] capture_rows={rows} actual_widths={} activation_sidecar_sha256={digest}", frontier["actual_by_operation"]);
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let mut activation_digests = Vec::new();
        for name in ["activations.1", "residuals.1"] {
            let tensor = tensors.tensor(name)?;
            assert_eq!(tensor.dtype(), safetensors::Dtype::F64);
            assert_eq!(tensor.shape().first(), Some(&rows));
            assert!(!tensor.data().is_empty());
            activation_digests.push(format!("{:x}", Sha256::digest(tensor.data())));
        }
        Ok(Harvest {
            frontier,
            transcript,
            sidecar: digest,
            activation_digests,
        })
    }
}

#[test]
fn resident_http_qwen_hot_swaps_cartridges_with_single_checkpoint_load_and_stdio_parity(
) -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let mut fixture = Fixture::generate(root, &[Path::new("--resident-parity")])?;
    for tree in &mut fixture.bank.trees {
        // Both cold rooms in each SQLite world are immediately ready. Four jobs
        // therefore exercise four distinct slots while capture has two tree peers.
        tree.nodes.truncate(1);
        let mut second = tree.nodes[0].clone();
        second.coord.node_id = 1;
        tree.nodes.push(second);
    }
    fs::write(root.join("bank.json"), serde_json::to_vec(&fixture.bank)?)?;
    let CartridgeRequestSpec::ExplicitFile(original) = &fixture.cartridge else {
        unreachable!()
    };
    let mut overlay = read(original)?;
    // Isolate the Read intervention: a mounted thinking bank deliberately never closes
    // in the frontier stress fixture, which would consume the operator's full thinking budget.
    overlay["banks"]
        .as_object_mut()
        .unwrap()
        .remove("ThinkingStance");
    let a = root.join("a.json");
    fs::write(&a, serde_json::to_vec(&overlay)?)?;
    overlay["banks"]["ModePayload:Read"]["0"][0]["w_down"][18][0] = json!(3.);
    let b = root.join("b.json");
    fs::write(&b, serde_json::to_vec(&overlay)?)?;
    let arms = [
        ("stock", None, 2),
        ("a", Some(a.as_path()), 4),
        ("b", Some(b.as_path()), 2),
        ("unmounted", None, 2),
    ];
    let mut expected = Vec::new();
    for transport in ["stdio", "http"] {
        let daemon = (transport == "http")
            .then(|| Daemon::start(&fixture, root))
            .transpose()?;
        for (i, (name, manifest, jobs)) in arms.iter().copied().enumerate() {
            let directory = root.join(format!("{transport}-{name}"));
            fs::create_dir(&directory)?;
            let arm = Arm {
                fixture: &fixture,
                manifest,
                transport: daemon.as_ref(),
                directory,
                jobs,
            };
            let result = (arm.evaluate()?, arm.harvest()?);
            if let (Some(daemon), "stock") = (&daemon, name) {
                // Replay one actual stock failure and identify the physical worker that graded it.
                let trace = arm.directory.join("shrink.jsonl");
                let pairs = arm.directory.join("pairs.json");
                let output = Command::new(env!("CARGO_BIN_EXE_portia-lab"))
                    .args(["nursery", "--app", "sql", "--structural-only", "--model"])
                    .arg(&fixture.checkpoint)
                    .args(["--model-family", FAMILY, "--cartridge", "none", "--worker-url"])
                    .arg(&daemon.url)
                    .arg("--load-bank-json").arg(root.join("bank.json"))
                    .arg("--shrink-failures-from").arg(arm.directory.join("eval.json"))
                    .arg("--only-episode").arg(fixture.bank.trees[0].episode_index.to_string())
                    .args(["--only-node", "0", "--max-shrink-evals", "1"])
                    .arg("--out-bank-json").arg(arm.directory.join("twins.json"))
                    .arg("--out-shrink-report-json").arg(&pairs)
                    .arg("--trace-jsonl").arg(&trace)
                    .envs(CPU_ENV.iter().copied())
                    .env("PORTIA_SCRIPTS_DIR", scripts())
                    .output()?;
                ensure!(output.status.success(), "shrink failed: {}", String::from_utf8_lossy(&output.stderr));
                let report = read(&pairs)?;
                let targets = report["outcomes"].as_array().context("shrink outcomes")?;
                assert_eq!(targets.len(), 1, "{report}");
                assert_eq!(targets[0]["eval_count"], 1, "{report}");
                assert_eq!(targets[0]["trace"][0]["grade"], "fail", "{report}");
                let events: Vec<Value> = fs::read_to_string(trace)?.lines()
                    .map(serde_json::from_str).collect::<serde_json::Result<_>>()?;
                assert!(events.iter().any(|e| e["event"] == "worker_slot_ready"
                    && e["worker_pid"] == daemon.child.id()));
                daemon.check_health(None)?;
            }
            if let Some(baseline) = expected.get(i) {
                assert_eq!(&result, baseline, "{transport} {name}");
            } else {
                expected.push(result);
            }
        }
    }
    assert_eq!(expected[0], expected[3], "stock did not round-trip");
    let emitted = |sweep: &Sweep| {
        sweep
            .rooms
            .iter()
            .filter_map(|r| r.rollout.as_ref())
            .flat_map(|rollout| &rollout.spans)
            .filter(|s| {
                matches!(
                    s.kind,
                    portia_runtime::EpisodeSpanKind::AssistantRelaySpan { .. }
                )
            })
            .flat_map(|s| s.token_ids.iter().copied())
            .collect::<Vec<_>>()
    };
    assert_ne!(
        emitted(&expected[0].0),
        emitted(&expected[1].0),
        "Read overlay never affected generated tokens"
    );
    assert_ne!(
        expected[1].1.activation_digests, expected[2].1.activation_digests,
        "distinct Read gains did not affect measured activations"
    );
    Ok(())
}

#[test]
fn resident_http_capture_rejects_different_local_checkpoint_shards_without_rollouts() -> Result<()>
{
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let mut fixture = Fixture::new(root)?;
    let daemon = Daemon::start(&fixture, root)?;
    let local = root.join("capture-source/models--Qwen--Qwen3.5-0.8B/snapshots/frontier-fixture");
    fs::create_dir_all(&local)?;
    let mut changed = false;
    for file in fs::read_dir(&fixture.checkpoint)? {
        let file = file?;
        if file.file_type()?.is_file() {
            let copy = local.join(file.file_name());
            fs::copy(file.path(), &copy)?;
            if !changed
                && copy
                    .extension()
                    .is_some_and(|extension| extension == "safetensors")
            {
                // Change a payload byte while preserving all tensor headers and tokenizer files.
                let mut bytes = fs::read(&copy)?;
                *bytes.last_mut().context("empty checkpoint shard")? ^= 1;
                fs::write(copy, bytes)?;
                changed = true;
            }
        }
    }
    assert!(changed, "fixture must contain a checkpoint shard");
    fixture.checkpoint = local;
    fs::write(root.join("bank.json"), serde_json::to_vec(&fixture.bank)?)?;
    let directory = root.join("capture");
    fs::create_dir(&directory)?;
    let failure = Arm {
        fixture: &fixture,
        manifest: None,
        transport: Some(&daemon),
        directory: directory.clone(),
        jobs: 2,
    }
    .invoke(true)
    .unwrap_err()
    .to_string();
    assert!(
        failure.contains("capture checkpoint shards differ from the installed weights"),
        "{failure}"
    );
    assert!(!directory.join("capture.json").exists());
    daemon.check_health(None)?;
    Ok(())
}
