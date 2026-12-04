//! Scalar, serialized shared and true frontier equivalence on a real CPU checkpoint.
mod capture;
mod cohort;
mod mixed_raw;
mod resident;
mod worlds;

use portia_lab::nursery_cmd::scenario_tree::{
    run_procedural_nursery_tree_sweep, NurseryScenarioBankJson, ParentKvCounts,
    ProceduralTreeRunConfig, ProceduralTreeSweepReport, ScenarioNodeReceipt,
    NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
use portia_lab::WorkerSharing;
use anyhow::{ensure, Context, Result};
use portia_core::{relay::RelayPhase, CartridgeBank, CartridgeRequestSpec, Mode};
use portia_nursery::procedural_sql::{NurseryDialect, WorldPartition};
use portia_runtime::{EpisodeSpanKind, ThinkingSampling, TurnDecodePolicy};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const FAMILY: &str = "Qwen/Qwen3.5-0.8B";
const CPU_ENV: &[(&str, &str)] = &[
    ("CUDA_VISIBLE_DEVICES", "-1"),
    ("PORTIA_DEVICE", "cpu"),
    ("PORTIA_DTYPE", "float32"),
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
];
const ARMS: [(usize, WorkerSharing); 4] = [
    (1, WorkerSharing::SharedVram),
    (8, WorkerSharing::SharedVram),
    (8, WorkerSharing::FrontierBatch),
    (8, WorkerSharing::Auto),
];

struct Fixture {
    checkpoint: PathBuf,
    cartridge: CartridgeRequestSpec,
    command: String,
    traces: PathBuf,
    bank: NurseryScenarioBankJson,
}

impl Fixture {
    fn new(root: &Path) -> Result<Self> {
        Self::generate(root, &[])
    }

    fn generate(root: &Path, fixture_options: &[&Path]) -> Result<Self> {
        let resident_parity = fixture_options.contains(&Path::new("--resident-parity"));
        let (trees, lexicon, order_key) = worlds::trees(resident_parity)?;
        let bank = NurseryScenarioBankJson {
            schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
            partition: WorldPartition::CalibrationTrain,
            channel: worlds::CHANNEL,
            seed: worlds::SEED,
            trees: trees.into(),
            surface: None,
            luna_seal: None,
            selected_prompt_surface: None,
            rewriter_model: None,
            canonical_intents_by_tree: Default::default(),
        };
        let checkpoint = root.join("models--Qwen--Qwen3.5-0.8B/snapshots/frontier-fixture");
        let traces = checkpoint.parent().unwrap().join("forward-traces");
        fs::create_dir_all(&traces)?;
        let manifest = root.join("banks.json");
        let tables = root.join("tables.json");
        fs::write(&tables, serde_json::to_vec(&lexicon)?)?;
        let scripts = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../scripts/tests/hf_release")
            .canonicalize()?;
        let entry = scripts.join("frontier_sql.py");
        let python = std::env::var("PORTIA_PYTHON").unwrap_or_else(|_| "python3".into());
        let run_python = |args: &[&Path]| -> Result<()> {
            let output = Command::new(&python)
                .arg(&entry)
                .args(args)
                .envs(CPU_ENV.iter().copied())
                .output()?;
            ensure!(
                output.status.success(),
                "fixture Python failed ({})\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(())
        };
        let mut arguments = vec![
            checkpoint.as_path(), manifest.as_path(), tables.as_path(),
            Path::new("--order-key"), Path::new(&order_key),
        ];
        arguments.extend_from_slice(fixture_options);
        run_python(&arguments)?;
        run_python(&[Path::new("check-banks"), &checkpoint, &manifest])?;
        let mut args = vec!["env".to_owned()];
        args.extend(CPU_ENV.iter().map(|(k, v)| format!("{k}={v}")));
        for name in ["PORTIA_SCRIPTS_DIR", "PYTHONPATH"] {
            args.push(format!("{name}={}", scripts.display()));
        }
        args.extend([
            python,
            entry.display().to_string(),
            "serve".into(),
            "--model-path".into(),
            checkpoint.display().to_string(),
            "--model-family".into(),
            FAMILY.into(),
            "--cartridge-json".into(),
            manifest.display().to_string(),
        ]);
        let command = shlex::try_join(args.iter().map(String::as_str))?;
        let cartridge = CartridgeRequestSpec::ExplicitFile(manifest);
        Ok(Self {
            checkpoint,
            cartridge,
            command,
            traces,
            bank,
        })
    }

    fn forward_traces(&self) -> Result<Vec<Forward>> {
        let files = fs::read_dir(&self.traces)?.collect::<std::io::Result<Vec<_>>>()?;
        // A capable worker should load exactly one model in each of the four allocations.
        assert_eq!(
            files.len(),
            1,
            "expected one physical model process, got {files:?}"
        );
        let path = files[0].path();
        let mut traces = Vec::new();
        for line in fs::read_to_string(&path)?.lines() {
            traces.push(serde_json::from_str::<Forward>(line)?);
        }
        fs::remove_file(path)?;
        Ok(traces)
    }

    fn config(
        &self,
        jobs: usize,
        worker_sharing: WorkerSharing,
        sampling: ThinkingSampling,
    ) -> ProceduralTreeRunConfig {
        ProceduralTreeRunConfig {
            dialect: NurseryDialect::Sqlite,
            record_calibration_rollout: true,
            model: FAMILY.into(),
            cartridge: self.cartridge.clone(),
            worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(self.command.clone()),
            seed: worlds::SEED,
            channel: worlds::CHANNEL,
            loaded_bank: Some(self.bank.clone()),
            episodes: 2,
            max_turns: 8,
            jobs: (worker_sharing == WorkerSharing::SharedVram || jobs == 1).then_some(jobs),
            worker_sharing,
            max_batch_size: (worker_sharing == WorkerSharing::FrontierBatch).then_some(8),
            structural_only: true,
            decode_policy_override: Some(TurnDecodePolicy {
                max_thinking_tokens: 3,
                max_payload_tokens: 32,
                thinking_sampling: sampling,
                ..TurnDecodePolicy::WIND_TUNNEL_RAPID
            }),
            ..Default::default()
        }
    }
}

#[derive(Debug, Deserialize)]
struct Forward {
    op: String,
    widths: Vec<[usize; 2]>,
    lanes: Vec<Lane>,
    status: String,
    error: Option<String>,
    capture_rows: usize,
    captured_slots: Vec<String>,
    masked_rows: usize,
    constrained_consumes: usize,
}

#[derive(Debug, Deserialize)]
struct Lane {
    op: String,
    phase: Option<String>,
    source: Option<String>,
    destination: Option<String>,
    slot: Option<String>,
    prefix: Option<String>,
    persistence: String,
}

impl Lane {
    fn payload_sample(&self) -> bool {
        self.op == "sample_token" && self.phase.as_deref() == Some("PayloadBody")
    }
}

impl Forward {
    fn width(&self) -> usize {
        self.widths.iter().map(|shape| shape[0]).max().unwrap_or(0)
    }

    fn decode_width(&self) -> usize {
        self.widths
            .iter()
            .filter(|shape| shape[1] == 1)
            .map(|shape| shape[0])
            .max()
            .unwrap_or(0)
    }

    fn max_width(traces: &[Self]) -> usize {
        traces.iter().map(Self::width).max().unwrap_or(0)
    }

    fn ensure_ok(traces: &[Self]) {
        for row in traces {
            assert_ne!(
                row.status, "error",
                "{} {:?}: {:?}",
                row.op, row.lanes, row.error
            );
        }
    }
}

fn check_live(report: &ProceduralTreeSweepReport, traces: &[Forward], batched: bool) {
    let failures: Vec<_> = report
        .retained_failures
        .iter()
        .map(|room| (room.episode_index, room.node_id, &room.failure))
        .collect();
    assert_eq!(
        report.parent_kv,
        Some(ParentKvCounts {
            cold: 8,
            resident: 6,
            replayed: 0
        }),
        "failed rooms: {failures:?}"
    );
    let rooms: Vec<_> = report
        .episodes
        .iter()
        .flat_map(|episode| &episode.nodes)
        .collect();
    assert_eq!(rooms.len(), 14);
    assert_eq!(rooms.iter().map(|room| room.depth).max(), Some(2));
    assert!(
        rooms
            .iter()
            .all(|room| room.verdict.is_pass() && room.turns.len() >= 2),
        "failed rooms: {failures:?}"
    );
    let budget_flags: std::collections::BTreeSet<_> = rooms.iter()
        .filter(|room| room.depth == 0)
        .map(|room| room.turns[0].thinking_budget_forced)
        .collect();
    assert_eq!(budget_flags, [false, true].into_iter().collect());
    assert!(rooms
        .iter()
        .all(|room| room.turns.iter().all(|turn| turn.plan == "Check")));
    assert!(rooms
        .iter()
        .filter(|room| room.depth == 0)
        .all(|room| room
            .turns
            .iter()
            .any(|turn| turn.action.mode() == Mode::Probe
                && turn.observation.contains("CREATE TABLE"))));
    assert!(rooms.iter().all(|room| room
        .turns
        .iter()
        .any(|turn| turn.action.mode() == Mode::Read && turn.observation.contains("row)"))));
    for room in rooms {
        let rollout = room.rollout.as_ref().expect("recorded room");
        let settled_openers: Vec<_> = rollout.settled_spans.iter().filter(|span|
            matches!(span.kind, portia_runtime::EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index: 0, .. })
        ).collect();
        assert_eq!(settled_openers.len(), room.turns.len());
        assert!(settled_openers.iter().all(|span| span.requested_bank == CartridgeBank::Base
            && span.text == portia_core::relay::SETTLED_TURN_OPEN_MODE_FRAMING && !span.token_ids.is_empty()));
        let spans = &rollout.spans;
        assert!(spans
            .iter()
            .any(|s| s.resolved_bank == CartridgeBank::ThinkingStance && !s.token_ids.is_empty()));
        assert!(spans
            .iter()
            .any(|s| s.resolved_bank == CartridgeBank::ModePayload(Mode::Read) && s.text == " *"));
        assert!(spans
            .iter()
            .filter(|s| s.thinking_budget_forced)
            .all(|s| s.token_ids == [248069]));
    }
    let mut forks = std::collections::BTreeMap::<_, Vec<_>>::new();
    for lane in traces.iter().flat_map(|r| &r.lanes) {
        if let ("clone_kv_slot", Some(source), Some(destination)) = (
            lane.op.as_str(),
            lane.source.as_deref(),
            lane.destination.as_deref(),
        ) {
            if source.contains("nursery_parent.") && source != destination {
                forks.entry(source).or_default().push(destination);
            }
        }
    }
    assert_eq!(
        forks
            .values()
            .filter(|children| children.len() == 2)
            .count(),
        2,
        "the two roots must each be cloned into both real children: {forks:?}"
    );
    Forward::ensure_ok(traces);
    if batched {
        let metrics = report
            .frontier_batch
            .as_ref()
            .expect("missing frontier sweep receipt");
        assert_eq!(metrics.effective_max_batch_size, 8);
        assert_eq!(report.jobs, 8);
        let active_slots = traces.iter().flat_map(|row| &row.lanes)
            .filter(|lane| lane.op == "generate_raw_tokens")
            .filter_map(|lane| lane.slot.as_deref()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(active_slots.len(), 8, "raw thinking must reach all eight live slots");
        assert!(Forward::max_width(traces) <= 8);
    } else {
        assert!(report.frontier_batch.is_none());
        assert_eq!(Forward::max_width(traces), 1);
    }
}

fn check_physical_widths(traces: &[Forward], widths: portia_runtime::FrontierBatchWidths) {
    assert!(
        widths.raw == 8 && widths.constrained > 1,
        "physical widths {widths:?}"
    );
    assert!(
        traces
            .iter()
            .any(|r| r.decode_width() > 1
                && r.lanes.iter().any(|lane| lane.op == "generate_raw_tokens")),
        "raw thinking never executed an actual [B,1] forward"
    );
    assert!(
        traces
            .iter()
            .any(|r| r.decode_width() > 1 && r.constrained_consumes > 1),
        "no actual [B,1] forward consumed two constrained payload draws"
    );
    assert!(
        traces
            .iter()
            .any(|r| r.masked_rows > 1 && r.lanes.iter().any(Lane::payload_sample)),
        "llguidance never applied two live parser masks in a payload sample batch"
    );
}

fn semantic_rooms(report: &ProceduralTreeSweepReport) -> Vec<ScenarioNodeReceipt> {
    report
        .episodes
        .iter()
        .flat_map(|episode| &episode.nodes)
        .map(|room| ScenarioNodeReceipt {
            elapsed_ms: 0,
            worker_slot: 0,
            ..room.clone()
        })
        .collect()
}

fn thoughts(report: &ProceduralTreeSweepReport) -> Vec<u32> {
    report
        .episodes
        .iter()
        .flat_map(|episode| &episode.nodes)
        .flat_map(|room| &room.rollout.as_ref().unwrap().spans)
        .filter(|span| {
            matches!(
                span.kind,
                EpisodeSpanKind::AssistantRelaySpan {
                    phase: RelayPhase::ThinkingBody,
                    ..
                }
            )
        })
        .flat_map(|span| span.token_ids.iter().copied())
        .collect()
}

#[test]
fn eight_live_sql_rooms_match_scalar_shared_auto_and_frontier_on_real_hybrid_cpu() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let fixture = Fixture::new(temp.path())?;
    let mut greedy = None;
    let (mut timed_auto, mut timed_explicit) = (0, 0);
    for (name, sampling) in [
        ("greedy", ThinkingSampling::GREEDY),
        (
            "seeded",
            ThinkingSampling::new(0.65, 1., 0.02)
                .unwrap()
                .with_seed(419),
        ),
    ] {
        let mut scalar = None;
        for (jobs, mode) in ARMS {
            // Exercise both scalar launch policies without repeating the 14-room sweep.
            let (jobs, mode) = if name == "seeded" && jobs == 8 && mode == WorkerSharing::SharedVram {
                (1, WorkerSharing::Auto)
            } else {
                (jobs, mode)
            };
            let report = run_procedural_nursery_tree_sweep(&fixture.config(jobs, mode, sampling))
                .with_context(|| format!("{name} {mode:?} with {jobs} jobs"))?;
            let traces = fixture.forward_traces()?;
            check_live(
                &report,
                &traces,
                jobs > 1 && mode != WorkerSharing::SharedVram,
            );
            eprintln!(
                "[frontier-fixture] {name} {mode:?} ({jobs} jobs) verified {:?}",
                report.parent_kv
            );
            if let Some(metrics) = &report.frontier_batch {
                let width = metrics
                    .actual_max_batch_size
                    .min(Forward::max_width(&traces));
                match mode {
                    WorkerSharing::Auto => timed_auto = timed_auto.max(width),
                    WorkerSharing::FrontierBatch => timed_explicit = timed_explicit.max(width),
                    _ => unreachable!("serialized worker reported frontier batching"),
                }
                eprintln!("[frontier-fixture] {name} {mode:?} actual forward widths {:?}, masked payload lanes {}",
                    metrics.actual_by_operation, traces.iter().map(|r| r.masked_rows).max().unwrap_or(0));
            }
            let rooms = semantic_rooms(&report);
            if let Some((expected_rooms, expected_kv)) = &scalar {
                assert_eq!(&rooms, expected_rooms, "{name} {mode:?}");
                assert_eq!(&report.parent_kv, expected_kv);
            } else {
                let generated = thoughts(&report);
                if let Some(greedy) = &greedy {
                    assert_ne!(
                        &generated, greedy,
                        "seeded sampling did not exercise a different draw"
                    );
                } else {
                    greedy = Some(generated);
                }
                let bank_sha = report
                    .bank_identity
                    .context("missing measured SQLite bank identity")?
                    .bank_content_sha256;
                let (fixed, widths) = cohort::run(&fixture, sampling, bank_sha)?;
                let traces = fixture.forward_traces()?;
                Forward::ensure_ok(&traces);
                check_physical_widths(&traces, widths);
                if sampling == ThinkingSampling::GREEDY {
                    let mixed = traces.iter().any(|row| {
                        row.decode_width() == 2 && row.lanes.len() == 2
                            && row.lanes.iter().all(|lane| lane.op == "generate_raw_tokens"
                                && lane.prefix.as_deref().is_some_and(|slot| slot.ends_with(".pre_turn"))
                                && lane.slot.as_deref().is_some_and(|slot| slot.ends_with(".default")))
                            && row.lanes[0].persistence != row.lanes[1].persistence
                    });
                    assert!(mixed, "the mixed-persistence snapshot read never reached a 2-lane HF decode");
                }
                assert_eq!(fixed, rooms, "{name} deterministic frontier");
                eprintln!(
                    "[frontier-fixture] {name} deterministic live waves exercised {widths:?}"
                );
                scalar = Some((rooms, report.parent_kv));
            }
        }
    }
    assert!(timed_auto > 1 && timed_explicit > 1,
        "timed live schedulers never coalesced a physical batch (auto {timed_auto}, explicit {timed_explicit})");
    Ok(())
}

#[test]
fn eight_live_sql_rooms_capture_matches_real_hybrid_cpu() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let fixture = Fixture::new(temp.path())?;
    capture::check(&fixture, temp.path())
}
