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

fn frozen_cases() -> Result<BTreeMap<String, (SpecDefectReview, SpecDefectDecision)>> {
    use sha2::{Digest, Sha256};
    ensure!(
        format!("{:x}", Sha256::digest(CASES.as_bytes()))
            == "229d460a8ca65a280cb25d807d9deafcf8605e11ec91a14887f6c5f2c8844837",
        "qualification inputs changed"
    );
    let mut cases = BTreeMap::new();
    let mut sources = BTreeSet::new();
    for room in serde_json::from_str::<Corpus>(CASES)?.rooms {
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
    let adjudication_error = review
        .adjudicate_at(None, Some(&mut transport), dir)
        .err()
        .map(|error| format!("{error:#}"));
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
    let cases = frozen_cases()?;
    fs::write(out.join("cases.json"), CASES)?;
    let ordered: Vec<_> = cases.iter().collect();
    std::thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = ordered
            .chunks(6)
            .map(|chunk| {
                let out = &out;
                scope.spawn(move || -> Result<()> {
                    for (id, (review, _)) in chunk.iter().copied() {
                        let trial = run_trial(id, review.clone(), None, &out.join("cache"))?;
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
    let cases = frozen_cases()?;
    let dir = tempfile::tempdir()?;
    let trials: Vec<Trial> =
        serde_json::from_slice(&fs::read(Path::new(FIXTURE).join("trials.json"))?)?;
    for trial in &trials {
        let (review, _) = cases
            .get(&trial.id)
            .context("unregistered qualification question")?;
        let actual = run_trial(&trial.id, review.clone(), Some(trial.clone()), dir.path())?;
        ensure!(actual == *trial, "offline ruling changed for {}", trial.id);
    }
    let recorded: Score =
        serde_json::from_slice(&fs::read(Path::new(FIXTURE).join("score.json"))?)?;
    ensure!(
        score(&cases, &trials)? == recorded,
        "published qualification result changed"
    );
    Ok(())
}
