//! Reproduce first-pass public clarification judgments without rerunning the model.
use super::spec_defect::{
    SpecDefectBasis, SpecDefectDecision, SpecDefectEvidence, SpecDefectJudgeReceipt,
    SpecDefectReview,
};
use crate::synth_user::{
    ChatCompletionRequest, ChatCompletionTransport, CodexExecChatTransport,
    DEFAULT_CODEX_LUNA_MODEL,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/ask_qualification"
);
const ORIGINAL_SHA: &str = "229d460a8ca65a280cb25d807d9deafcf8605e11ec91a14887f6c5f2c8844837";
const CASES: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/ask_qualification/cases.json"
));

#[derive(Deserialize)]
struct Corpus {
    rooms: Vec<Room>,
}
#[derive(Deserialize)]
struct Room {
    evidence: SpecDefectEvidence,
    basis: SpecDefectBasis,
    cases: Vec<Question>,
}
#[derive(Deserialize)]
struct Question {
    id: String,
    question: String,
    expected: SpecDefectDecision,
}

fn frozen_cases(
    contents: &str,
    sha: &str,
) -> Result<BTreeMap<String, (SpecDefectReview, SpecDefectDecision)>> {
    use sha2::{Digest, Sha256};
    ensure!(
        format!("{:x}", Sha256::digest(contents.as_bytes())) == sha,
        "qualification inputs changed"
    );
    let mut cases = BTreeMap::new();
    let mut sources = BTreeSet::new();
    for room in serde_json::from_str::<Corpus>(contents)?.rooms {
        ensure!(sources.insert((
            room.evidence.bank_content_sha256.clone(),
            room.evidence.tree_id.clone(),
            room.evidence.node_id
        )));
        ensure!(
            room.cases.len() == 2
                && room
                    .cases
                    .iter()
                    .filter(|q| q.expected == SpecDefectDecision::Confirmed)
                    .count()
                    == 1
                && room
                    .cases
                    .iter()
                    .filter(|q| q.expected == SpecDefectDecision::Redundant)
                    .count()
                    == 1
        );
        for q in room.cases {
            let mut evidence = room.evidence.clone();
            evidence.question = q.question;
            let review = SpecDefectReview::prepare(evidence, room.basis.clone())?;
            ensure!(review.is_pending() && cases.insert(q.id, (review, q.expected)).is_none());
        }
    }
    ensure!(sources.len() == 12 && cases.len() == 24);
    Ok(cases)
}

// Preserve the actual response, including malformed findings rejected before the runtime
// would cache a receipt. A transport error is distinct from a semantic or citation error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Trial {
    id: String,
    request_sha256: String,
    raw_response: Option<String>,
    transport_error: Option<String>,
    adjudication_error: Option<String>,
    receipt: Option<SpecDefectJudgeReceipt>,
}

struct RecordingJudge {
    live: Option<CodexExecChatTransport>,
    replay: Option<Trial>,
    request_sha256: Option<String>,
    response: Option<String>,
    transport_error: Option<String>,
    public_input: serde_json::Value,
}

impl ChatCompletionTransport for RecordingJudge {
    fn complete_chat(&mut self, _: &ChatCompletionRequest) -> Result<String> {
        anyhow::bail!("missing qualification response schema")
    }
    fn complete_chat_with_schema(
        &mut self,
        request: &ChatCompletionRequest,
        schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        ensure!(
            self.request_sha256.is_none()
                && request.model == DEFAULT_CODEX_LUNA_MODEL
                && request.messages.len() == 2
        );
        let payload = serde_json::from_str::<serde_json::Value>(&request.messages[1].content)?;
        ensure!(
            payload == self.public_input
                && payload.as_object().is_some_and(|obj| obj.len() == 3
                    && [
                        "displayed_prompt",
                        "pre_ask_wire_observations",
                        "candidate_question"
                    ]
                    .iter()
                    .all(|k| obj.contains_key(*k)))
        );
        let digest = super::digest(&(request, schema.context("missing judge schema")?))?;
        self.request_sha256 = Some(digest.clone());
        let outcome = if let Some(live) = &mut self.live {
            live.complete_chat_with_schema(request, schema)
                .map_err(|e| format!("{e:#}"))
        } else {
            let saved = self.replay.as_ref().context("no recording or replay")?;
            ensure!(
                saved.request_sha256 == digest,
                "the production prompt, schema or public evidence changed"
            );
            // Publish the exact request and schema only after matching the first-pass
            // hash. This export uses offline data and never invokes the reviewer.
            if let Some(dir) = std::env::var_os("PORTIA_ASK_QUALIFICATION_REQUESTS") {
                let dir = Path::new(&dir);
                fs::create_dir_all(dir)?;
                fs::write(
                    dir.join(format!("{}.json", saved.id)),
                    serde_json::to_vec(&(request, schema))?,
                )?;
            }
            saved
                .raw_response
                .clone()
                .ok_or_else(|| saved.transport_error.clone().unwrap_or_default())
        };
        match outcome {
            Ok(response) => {
                self.response = Some(response.clone());
                Ok(response)
            }
            Err(error) => {
                self.transport_error = Some(error.clone());
                anyhow::bail!("{error}")
            }
        }
    }
}

fn run_trial(
    id: &str,
    mut review: SpecDefectReview,
    replay: Option<Trial>,
    dir: &Path,
    legacy_v3: bool,
) -> Result<Trial> {
    let mut transport = RecordingJudge {
        live: replay
            .is_none()
            .then(|| CodexExecChatTransport::from_luna_env(Some(DEFAULT_CODEX_LUNA_MODEL))),
        replay,
        request_sha256: None,
        response: None,
        transport_error: None,
        public_input: review.evidence.blind_ask_input(),
    };
    let adjudication = if legacy_v3 {
        ensure!(
            transport.replay.is_some(),
            "v3 has been retired from live qualification"
        );
        review.adjudicate_using(
            None,
            Some(&mut transport),
            dir,
            "sql-public-clarification-v3",
            super::spec_defect::LEGACY_ASK_INSTRUCTIONS,
        )
    } else {
        review.adjudicate_at(None, Some(&mut transport), dir)
    };
    let adjudication_error = adjudication.err().map(|error| format!("{error:#}"));
    let request_sha256 = transport
        .request_sha256
        .context("missing first-hand blind judge request")?;
    Ok(Trial {
        id: id.into(),
        request_sha256,
        raw_response: transport.response,
        transport_error: transport.transport_error,
        adjudication_error,
        receipt: review.judge,
    })
}

#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Score {
    accepted_valid: usize,
    rejected_invalid: usize,
    transport_errors: usize,
    invalid_findings: usize,
    qualified: bool,
}
fn score(
    cases: &BTreeMap<String, (SpecDefectReview, SpecDefectDecision)>,
    trials: &[Trial],
) -> Result<Score> {
    let mut result = Score::default();
    let mut seen = BTreeSet::new();
    for trial in trials {
        ensure!(seen.insert(&trial.id), "duplicate first-pass trial");
        let (_, expected) = cases.get(&trial.id).context("unregistered trial")?;
        if trial.transport_error.is_some() {
            result.transport_errors += 1;
        } else if let Some(receipt) = &trial.receipt {
            if receipt.finding.decision == *expected {
                match expected {
                    SpecDefectDecision::Confirmed => result.accepted_valid += 1,
                    SpecDefectDecision::Redundant => result.rejected_invalid += 1,
                    SpecDefectDecision::NeedsReview => {
                        anyhow::bail!("invalid gold for qualification")
                    }
                }
            }
        } else {
            result.invalid_findings += 1;
        }
    }
    ensure!(seen.len() == cases.len(), "incomplete qualification");
    result.qualified = result.accepted_valid == 12 && result.rejected_invalid == 12;
    Ok(result)
}

#[test]
#[ignore = "runs 24 real isolated gpt-6-luna calls into a new qualification bundle"]
fn record_frozen_blind_ask_qualification() -> Result<()> {
    let out = std::path::PathBuf::from(
        std::env::var("PORTIA_ASK_QUALIFICATION_OUT").context("select a new output directory")?,
    );
    fs::create_dir(&out)?;
    let panel = std::env::var("PORTIA_ASK_QUALIFICATION_PANEL")
        .context("select the frozen v4 fresh or regression panel")?;
    let (contents, hash) = panel_cases(&panel)?;
    let cases = frozen_cases(&contents, &hash)?;
    fs::write(out.join("cases.json"), contents)?;
    let ordered: Vec<_> = cases.iter().collect();
    std::thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = ordered
            .chunks(6)
            .map(|chunk| {
                let out = &out;
                scope.spawn(move || -> Result<()> {
                    for (id, (review, _)) in chunk.iter().copied() {
                        let trial = run_trial(id, review.clone(), None, &out.join("cache"), false)?;
                        fs::write(
                            out.join(format!("{id}.json")),
                            serde_json::to_vec_pretty(&trial)?,
                        )?;
                        eprintln!(
                            "qualification {id} {:?}",
                            trial.receipt.as_ref().map(|r| r.finding.decision)
                        );
                    }
                    Ok(())
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("qualification worker panicked")?;
        }
        Ok(())
    })?;
    let trials: Vec<Trial> = cases
        .keys()
        .map(|id| {
            Ok(serde_json::from_slice(&fs::read(
                out.join(format!("{id}.json")),
            )?)?)
        })
        .collect::<Result<_>>()?;
    let result = score(&cases, &trials)?;
    fs::write(out.join("trials.json"), serde_json::to_vec_pretty(&trials)?)?;
    fs::write(out.join("score.json"), serde_json::to_vec_pretty(&result)?)?;
    ensure!(
        result.qualified,
        "first-pass qualification rail failed: {result:?}"
    );
    Ok(())
}

#[test]
fn frozen_blind_ask_qualification_replays_all_original_findings() -> Result<()> {
    replay_panel(Path::new(FIXTURE), CASES, ORIGINAL_SHA, true)
}

fn panel_cases(panel: &str) -> Result<(String, String)> {
    match panel {
        "regressions" => Ok((CASES.to_string(), ORIGINAL_SHA.to_string())),
        "fresh" => Ok((
            fs::read_to_string(Path::new(FIXTURE).join("v4/cases.json"))?,
            FRESH_SHA.to_string(),
        )),
        _ => anyhow::bail!("unknown v4 qualification panel"),
    }
}
const FRESH_SHA: &str = "5f07283284882b91ddcd726d43e543bdcd6b67bcc22183ee6b0b25b2f4dba4fa";

#[test]
fn v4_blind_ask_qualification_replays_both_frozen_panels() -> Result<()> {
    use sha2::{Digest, Sha256};
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("ask_qualification_v4.json"))?;
    ensure!(
        manifest["request_contract_sha256"] == super::spec_defect::public_ask_contract_digest()?
    );
    let mut qualified = true;
    let mut questions = BTreeSet::new();
    for panel in ["regressions", "fresh"] {
        let (contents, sha) = panel_cases(panel)?;
        let fixture = Path::new(FIXTURE).join("v4").join(panel);
        replay_panel(&fixture, &contents, &sha, false)?;
        let signed = &manifest["panels"][panel];
        let trials = fs::read(fixture.join("trials.json"))?;
        ensure!(
            signed["cases_sha256"] == sha
                && signed["trials_sha256"] == format!("{:x}", Sha256::digest(&trials))
        );
        let result: serde_json::Value =
            serde_json::from_slice(&fs::read(fixture.join("score.json"))?)?;
        for key in [
            "accepted_valid",
            "rejected_invalid",
            "transport_errors",
            "invalid_findings",
        ] {
            ensure!(
                signed[key] == result[key],
                "qualification receipt changed {key} in {panel}"
            );
        }
        qualified &= result["qualified"] == true;
        for id in frozen_cases(&contents, &sha)?.keys() {
            ensure!(
                questions.insert(id.clone()),
                "duplicate candidate across the regression and fresh panels"
            );
        }
    }
    ensure!(qualified == super::spec_defect::public_ask_qualified());
    Ok(())
}

fn replay_panel(fixture: &Path, contents: &str, sha: &str, legacy_v3: bool) -> Result<()> {
    let cases = frozen_cases(contents, sha)?;
    let dir = tempfile::tempdir()?;
    let trials: Vec<Trial> = serde_json::from_slice(&fs::read(fixture.join("trials.json"))?)?;
    for trial in &trials {
        let (review, _) = cases
            .get(&trial.id)
            .context("unregistered qualification question")?;
        let actual = run_trial(
            &trial.id,
            review.clone(),
            Some(trial.clone()),
            dir.path(),
            legacy_v3,
        )?;
        ensure!(actual == *trial, "offline ruling changed for {}", trial.id);
    }
    let recorded: Score = serde_json::from_slice(&fs::read(fixture.join("score.json"))?)?;
    ensure!(
        score(&cases, &trials)? == recorded,
        "published qualification result changed"
    );
    Ok(())
}
