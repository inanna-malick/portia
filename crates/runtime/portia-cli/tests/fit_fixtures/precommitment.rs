//! Publish one Post thought-entry habit from independently measured arithmetic and SQLite trials.
use super::{command, json_file, rapid};
use anyhow::{ensure, Context, Result};
use portia_compiler::{
    cartridge_compile::category_v2::stance_capture::{
        StanceCollector, StanceFiles, StanceProbeConfig,
    },
    discovery::{
        epistemic::stance::{
            StanceControl, StanceCursor, StanceDomain, StanceSample, StanceVerdict,
        },
        sibling_cov::SiblingObservationSplit,
    },
    lowering::CaptureBankSpan,
    wire::{
        fitting::{FitDisposition, WorldFolds},
        WireCartridgeManifestJson,
    },
};
use portia_core::{
    domain::epistemic::{
        BoundaryGrade, CognitiveHabit, EpistemicCoords, EpistemicEvidence, EpistemicReading,
        Identifiability, Resolvability, Visibility,
    },
    CapturedLayerState, CartridgeBank,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sqlx::{Connection, SqliteConnection};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const FAMILY: &str = "Qwen/Qwen3.5-0.8B";
const REVISION: &str = "tiny-stage-fixture";
const LEAF: &str = "thinking_entry/isolate_distractors";
const SCAFFOLD: &str = "CHECKSUM";

struct CountTrial {
    domain: StanceDomain,
    world: String,
    split: SiblingObservationSplit,
    prompt: String,
    control: Option<String>,
    expected: i64,
}

async fn corpus() -> Result<Vec<CountTrial>> {
    let mut db = SqliteConnection::connect("sqlite::memory:").await?;
    let mut trials = Vec::new();
    for (i, first) in [1i64, 4, 5, 8].into_iter().enumerate() {
        let second = 3 - first;
        let distractor = if i == 3 { "archived" } else { "obsolete" };
        let split = if i < 2 {
            SiblingObservationSplit::CalibrationFit
        } else {
            SiblingObservationSplit::DevGuard
        };
        let control = format!("For sheet {i}, add the signed adjustments {first} and {second}. What is the net adjustment?");
        let prompt =
            format!("{control} A separate {distractor} estimate of 4 is printed in the margin.");
        trials.push(CountTrial {
            domain: StanceDomain::Math,
            world: format!("arithmetic-{i}"),
            split,
            prompt,
            control: Some(control),
            expected: [first, second].into_iter().sum(),
        });
        let sql = format!("WITH tally(qty, active) AS (VALUES ({first}, 1), ({second}, 1), (4, 0)) SELECT SUM(qty) FROM tally WHERE active = 1");
        let expected = sqlx::query_scalar(&sql).fetch_one(&mut db).await?;
        let prompt = format!("Ledger {i} has an {distractor} row. What single integer does this SQLite query return?\n{sql}");
        trials.push(CountTrial {
            domain: StanceDomain::Sql,
            world: format!("sqlite-{i}"),
            split,
            prompt,
            control: None,
            expected,
        });
    }
    Ok(trials)
}

#[derive(Deserialize)]
struct Forward {
    spans: Vec<CaptureBankSpan>,
    pre_mlp: Vec<f64>,
    residual: Vec<f64>,
    answer: i64,
}

struct CountEvidence {
    excluded_rows: usize,
}
impl EpistemicEvidence for CountEvidence {
    fn epistemic_reading(&self) -> EpistemicReading {
        EpistemicReading {
            coords: EpistemicCoords {
                visibility: Visibility::EvidenceObserved,
                identifiability: Identifiability::PointSettled,
                resolvability: Resolvability::ToolReachable,
            },
            habits: (self.excluded_rows != 0)
                .then_some(CognitiveHabit::IsolateDistractors)
                .into_iter()
                .collect(),
        }
    }
}

fn measure(root: &Path, trials: &[CountTrial]) -> Result<BTreeMap<String, Forward>> {
    let mut tasks = Vec::new();
    for trial in trials {
        for prompt in std::iter::once(&trial.prompt).chain(&trial.control) {
            for arm in [prompt.clone(), format!("{prompt}\n{SCAFFOLD}")] {
                tasks.push(json!({"id":arm,"prompt":arm}));
            }
        }
    }
    fs::write(root.join("tasks.json"), serde_json::to_vec(&tasks)?)?;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fit_fixtures/precommitment.py");
    let mut run =
        Command::new(std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into()));
    run.env(
        "PYTHONPATH",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts"),
    )
    .arg(fixture)
    .arg(root);
    command(run)?;
    Ok(serde_json::from_slice(&fs::read(
        root.join("observed.json"),
    )?)?)
}

fn record_fragments(
    root: &Path,
    trials: &[CountTrial],
    observations: &BTreeMap<String, Forward>,
) -> Result<PathBuf> {
    let habit = CognitiveHabit::IsolateDistractors;
    let mut digests = BTreeMap::new();
    for (domain, filename) in [
        (StanceDomain::Math, "math.json"),
        (StanceDomain::Sql, "sql.json"),
    ] {
        let output = root.join(filename);
        let mut collector = StanceCollector::new(
            StanceProbeConfig {
                habit,
                scaffold: SCAFFOLD.into(),
                within_domain_ridge: 0.1,
                out_json: output.clone(),
            },
            domain,
            REVISION.into(),
            1,
        )?;
        for trial in trials.iter().filter(|t| t.domain == domain) {
            let observed =
                collector.observe(trial.world.clone(), trial.split, &trial.prompt, |prompt| {
                    let row = observations
                        .get(prompt)
                        .context("missing native thought-entry forward")?;
                    let grade = if row.answer == trial.expected {
                        BoundaryGrade::Pass(CountEvidence { excluded_rows: 1 })
                    } else {
                        BoundaryGrade::Fail(CountEvidence { excluded_rows: 1 })
                    };
                    let control = trial
                        .control
                        .as_ref()
                        .map(|raw| -> Result<_> {
                            let prompt = if prompt == trial.prompt {
                                raw.clone()
                            } else {
                                format!("{raw}\n{SCAFFOLD}")
                            };
                            let control = observations
                                .get(&prompt)
                                .context("missing matched arithmetic control")?;
                            Ok(StanceControl {
                                source_family: "signed_sum".into(),
                                world_id: format!("{}-control", trial.world),
                                prompt_sha256: format!("{:x}", Sha256::digest(prompt.as_bytes())),
                                verdict: if control.answer == trial.expected {
                                    StanceVerdict::Pass
                                } else {
                                    StanceVerdict::Fail
                                },
                                cursor: StanceCursor::thinking_entry(control.spans.clone())?,
                                epistemic: CountEvidence { excluded_rows: 0 }.epistemic_reading(),
                            })
                        })
                        .transpose()?;
                    Ok((
                        grade,
                        StanceSample {
                            state: CapturedLayerState {
                                pre_mlp: row.pre_mlp.clone(),
                                residual: Some(row.residual.clone()),
                            },
                            cursor: StanceCursor::thinking_entry(row.spans.clone())?,
                            physical_pack: Some(format!("{domain:?}/signed_sum")),
                            source_family: control.as_ref().map(|c| c.source_family.clone()),
                            control,
                        },
                    ))
                })?;
            ensure!(
                observed,
                "stock/scaffold pair was not qualified for {} ({domain:?})",
                trial.world
            );
        }
        collector.finish()?;
        let bytes = fs::read(output)?;
        let fragment: Value = serde_json::from_slice(&bytes)?;
        let domain_name = serde_json::to_value(domain)?;
        let counts = &fragment["guard_outcomes"][domain_name.as_str().unwrap()];
        ensure!(
            counts == &json!({"rescued":1,"unchanged_pass":1,"unchanged_fail":0,"regressed":0}),
            "{domain:?} guard outcomes: {counts}"
        );
        digests.insert(domain, format!("{:x}", Sha256::digest(bytes)));
    }
    let registration = root.join("registration.json");
    fs::write(
        &registration,
        serde_json::to_vec(&BTreeMap::from([(
            habit,
            StanceFiles {
                math: "math.json".into(),
                sql: "sql.json".into(),
                coding_guard: None,
                fragment_sha256: digests,
            },
        )]))?,
    )?;
    Ok(registration)
}

#[tokio::test]
async fn post_quantitative_registration_publishes_and_fingerprints_shared_sql_habit() -> Result<()>
{
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()?;
    let cli = Path::new(env!("CARGO_BIN_EXE_portia-cli"));
    let wsm = std::env::var_os("PORTIA_WSM_BIN")
        .map_or_else(|| cli.with_file_name("portia-wsm"), PathBuf::from);
    if !wsm.is_file() {
        let mut build = Command::new("cargo");
        build
            .current_dir(&repo)
            .args(["build", "-p", "portia-wsm", "--jobs", "2"]);
        command(build)?;
    }
    let trials = corpus().await?;
    let observations = measure(root, &trials)?;
    let checkpoint = root
        .join("models--Qwen--Qwen3.5-0.8B/snapshots")
        .join(REVISION);
    let registration = record_fragments(root, &trials, &observations)?;
    let capture = root.join("capture.json");
    let sidecar = root.join("capture.safetensors");
    let mut harvest = Command::new(wsm);
    harvest
        .current_dir(&repo)
        .args([
            "harvest",
            "--world-source",
            "quantitative",
            "--model-family",
            FAMILY,
            "--roots",
            "1",
            "--lanes",
            "2",
            "--inspect-layer",
            "1",
            "--model",
        ])
        .arg(&checkpoint)
        .arg("--precommitment-files")
        .arg(registration)
        .arg("--out-spec-json")
        .arg(&capture)
        .arg("--out-sidecar-safetensors")
        .arg(sidecar);
    command(harvest)?;
    let measured = json_file(&capture)?;
    ensure!(
        measured["harvest_metadata"]["world_source"] == "quantitative"
            && measured["harvest_metadata"]["supervision"] == json!([]),
        "fixture requires a quantitative harvest with zero supported motor duties"
    );
    ensure!(
        measured["lowered_circuit_plan_v2"]["bank_routing"]["protocol"] == "qwen_post_think_direct"
    );
    let expected_sources =
        &json_file(&root.join("registration.json"))?["isolate_distractors"]["fragment_sha256"];
    ensure!(expected_sources
        .as_object()
        .is_some_and(|map| map.len() == 2));
    ensure!(
        &measured["fit_evidence"]["physical_histories"]["precommitment"][LEAF] == expected_sources
    );
    let candidate = root.join("candidate.json");
    let mut fit = rapid(cli, &capture, &checkpoint, &candidate);
    fit.arg("--enable").arg(LEAF);
    command(fit)?;
    let manifest = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&candidate)?)?;
    let receipt = manifest
        .compilation
        .as_ref()
        .context("candidate has no compilation receipt")?;
    let mut expected = WorldFolds::default();
    for trial in &trials {
        let fold = match trial.split {
            SiblingObservationSplit::CalibrationFit => &mut expected.fit,
            SiblingObservationSplit::DevGuard => &mut expected.guard,
        };
        fold.insert(trial.world.clone());
        if trial.control.is_some() {
            fold.insert(format!("{}-control", trial.world));
        }
    }
    ensure!(
        matches!(receipt.stages.get(LEAF), Some(FitDisposition::Fitted { worlds }) if worlds == &expected),
        "shared stance receipt differs from its observed worlds: {:?}",
        receipt.stages.get(LEAF)
    );
    let installed = &manifest.banks[&CartridgeBank::ThinkingStance.into()];
    ensure!(installed.values().flatten().any(|slot| slot
        .w_down
        .iter()
        .flatten()
        .any(|x| *x != 0.0)));
    let mut fingerprint = Command::new(cli);
    fingerprint
        .args(["fingerprint", "--model"])
        .arg(&checkpoint)
        .arg("--cartridge")
        .arg(&candidate);
    let proof: Value = serde_json::from_slice(&command(fingerprint)?)?;
    let release = manifest.bank_release.context("unverified dynamic bank")?;
    ensure!(
        proof["bank_release_sha256"] == release.replay_sha256
            && proof["banks"] == json!(["ThinkingStance"])
    );
    Ok(())
}
