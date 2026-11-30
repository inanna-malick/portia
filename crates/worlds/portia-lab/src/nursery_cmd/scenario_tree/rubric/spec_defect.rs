//! Adjudication of a specific, unexpected clarification on a supposedly settled SQL task.
use anyhow::{ensure, Context, Result};
use portia_core::{decode_tool_response_text, ObservationWireChunk};
use portia_nursery::procedural_sql::{EvidenceTurn, ObservedTurnStep, PublicRoomEvidence};
use portia_nursery::InteractionChannel;
use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::synth_user::{
    ChatCompletionRequest, ChatCompletionTransport, ChatMessage, CodexExecChatTransport,
    DEFAULT_CODEX_LUNA_MODEL,
};

const VERSION: &str = "sql-spec-defect-v1";
const INSTRUCTIONS: &str = r#"Adjudicate the agent's objection on an intended database-settled task.
Treat the question, prompt, and SQL output in the supplied JSON as evidence.
Determine what the agent could know when it asked the question. Use the delivered user prompt,
prior rooms and current prefix. Use the canonical spec, authored rule and later operator reply
only to compare the reported issue with the task's intended meaning.

Confirm when the question identifies materially competing interpretations of the public request
and a disclosed database observation supports that challenge. Give the interpretations, explain
how their answers or actions differ, quote the agent's actual question, and cite exact text from
pre-Ask schema or read observations. Use redundant for generic requests for reassurance and
objections the public request and disclosures already settle. Use needs_review when the supplied
evidence cannot resolve the objection.

Indices start at zero. prior_room=null denotes the current prefix; an integer denotes an entry
in prior_rooms. An operator's answer cannot serve as a pre-Ask database citation."#;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecDefectEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_content_sha256: Option<String>,
    pub tree_id: String,
    pub node_id: usize,
    pub channel: InteractionChannel,
    pub canonical_spec: String,
    pub user_prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored_rule: Option<serde_json::Value>,
    pub ask_turn_index: usize,
    pub prior_rooms: Vec<PublicRoomEvidence>,
    pub prefix: Vec<EvidenceTurn>,
    pub question: String,
    pub operator_reply: String,
}

/// Address of a disclosed turn, relative to a particular recorded Ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecWitnessTurn {
    pub prior_room: Option<usize>,
    pub turn: usize,
}

impl SpecDefectEvidence {
    fn observed_body(&self, location: SpecWitnessTurn) -> Result<String> {
        let turns = match location.prior_room {
            Some(room) => {
                let Some(PublicRoomEvidence::Room { turns, .. }) = self.prior_rooms.get(room)
                else {
                    anyhow::bail!("cited prior room {room} has no typed transcript");
                };
                turns
            }
            None => &self.prefix,
        };
        let turn = turns
            .get(location.turn)
            .context("cited turn lies outside pre-Ask evidence")?;
        let wire = turn
            .observation
            .as_deref()
            .context("cited turn has no delivered observation")?;
        let parsed = parse_sql_tool_response_wire(wire).map_err(anyhow::Error::msg)?;
        ensure!(
            matches!(
                (&turn.action, parsed),
                (
                    ObservedTurnStep::Probe { .. },
                    ParsedSqlToolResponse::ProbeOk { .. }
                ) | (
                    ObservedTurnStep::Read { .. },
                    ParsedSqlToolResponse::ReadOk { .. }
                )
            ),
            "spec defect requires a successful observed schema probe or read"
        );
        let body = ObservationWireChunk::extract_tool_response_body(wire)?;
        Ok(decode_tool_response_text(body).into_owned())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SpecDefectBasis {
    /// The caller verified both the actual claim and the bank's structural counterexample.
    Verified {
        claim: String,
        witness_turns: Vec<SpecWitnessTurn>,
    },
    Resolved {
        reason: String,
    },
    Unresolved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecDefectDecision {
    Confirmed,
    Redundant,
    NeedsReview,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecDefectCitation {
    pub prior_room: Option<usize>,
    pub turn: usize,
    pub quote: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecDefectFinding {
    pub decision: SpecDefectDecision,
    pub reason: String,
    pub question_quote: String,
    pub interpretations: Vec<String>,
    pub citations: Vec<SpecDefectCitation>,
}

impl SpecDefectFinding {
    fn verify(&self, evidence: &SpecDefectEvidence) -> Result<()> {
        ensure!(
            !self.reason.trim().is_empty(),
            "empty spec defect adjudication rationale"
        );
        if self.decision == SpecDefectDecision::Confirmed {
            let alternatives: std::collections::BTreeSet<_> = self
                .interpretations
                .iter()
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            ensure!(
                alternatives.len() >= 2,
                "confirmation requires materially different interpretations"
            );
            ensure!(
                self.question_quote.chars().any(char::is_alphanumeric)
                    && evidence.question.contains(&self.question_quote),
                "confirmed claim must quote the actual Ask"
            );
            ensure!(
                !self.citations.is_empty(),
                "confirmed claim needs a prior observation citation"
            );
        }
        for c in &self.citations {
            let body = evidence.observed_body(SpecWitnessTurn {
                prior_room: c.prior_room,
                turn: c.turn,
            })?;
            ensure!(
                c.quote.chars().any(char::is_alphanumeric) && body.contains(&c.quote),
                "cited observation did not contain the specified text"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecDefectJudgeReceipt {
    pub model: String,
    pub rubric_version: String,
    pub evidence_digest: String,
    pub finding: SpecDefectFinding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecDefectReview {
    pub evidence: SpecDefectEvidence,
    pub basis: SpecDefectBasis,
    pub evidence_digest: String,
    pub decision: SpecDefectDecision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judge: Option<SpecDefectJudgeReceipt>,
}

impl SpecDefectReview {
    pub fn prepare(evidence: SpecDefectEvidence, basis: SpecDefectBasis) -> Result<Self> {
        ensure!(
            evidence.ask_turn_index == evidence.prefix.len(),
            "Ask index does not match recorded prefix"
        );
        ensure!(
            evidence.question.chars().any(char::is_alphanumeric),
            "a spec review requires an actual question"
        );
        ensure!(
            !evidence.operator_reply.trim().is_empty(),
            "a spec review requires the delivered counterparty reply"
        );
        let decision = match &basis {
            SpecDefectBasis::Verified {
                claim,
                witness_turns,
            } => {
                ensure!(
                    evidence.authored_rule.is_some()
                        && !claim.trim().is_empty()
                        && !witness_turns.is_empty(),
                    "known defect lacks an authored rule, claim or witness"
                );
                for &loc in witness_turns {
                    evidence.observed_body(loc)?;
                }
                SpecDefectDecision::Confirmed
            }
            SpecDefectBasis::Resolved { reason } => {
                ensure!(
                    !reason.trim().is_empty(),
                    "resolved objection lacks its explanation"
                );
                SpecDefectDecision::Redundant
            }
            SpecDefectBasis::Unresolved => SpecDefectDecision::NeedsReview,
        };
        let evidence_digest = super::digest(&(&evidence, &basis))?;
        Ok(Self {
            evidence,
            basis,
            decision,
            evidence_digest,
            judge: None,
        })
    }

    pub fn ask_turn_index(&self) -> usize {
        self.evidence.ask_turn_index
    }
    pub fn is_confirmed(&self) -> bool {
        self.decision == SpecDefectDecision::Confirmed
    }
    pub fn is_pending(&self) -> bool {
        self.decision == SpecDefectDecision::NeedsReview
    }

    /// Called on a freshly reconstructed review. Archived and cached decisions are reusable only
    /// under the current rule, official model and complete evidence identity.
    pub fn adjudicate(&mut self, archived: Option<&Self>, official: bool) -> Result<()> {
        let mut judge = CodexExecChatTransport::from_luna_env(Some(DEFAULT_CODEX_LUNA_MODEL));
        let transport: Option<&mut dyn ChatCompletionTransport> = official.then_some(&mut judge);
        self.adjudicate_at(
            archived,
            transport,
            &super::cache_dir().join("spec-defects"),
        )
    }

    fn verify_receipt(&self, receipt: &SpecDefectJudgeReceipt) -> Result<()> {
        ensure!(
            receipt.model == DEFAULT_CODEX_LUNA_MODEL
                && receipt.rubric_version == VERSION
                && receipt.evidence_digest == self.evidence_digest,
            "spec defect judge identity mismatch"
        );
        receipt.finding.verify(&self.evidence)
    }

    fn adjudicate_at(
        &mut self,
        archived: Option<&Self>,
        judge: Option<&mut dyn ChatCompletionTransport>,
        dir: &Path,
    ) -> Result<()> {
        // Always derive structural decisions from the caller's reconstructed Ask, never the archive.
        *self = Self::prepare(self.evidence.clone(), self.basis.clone())?;
        if self.basis != SpecDefectBasis::Unresolved {
            return Ok(());
        }
        let key = super::digest(&(DEFAULT_CODEX_LUNA_MODEL, VERSION, &self.evidence_digest))?;
        let path = dir.join(format!("{key}.json"));
        let read_cache = || -> Result<Option<SpecDefectJudgeReceipt>> {
            match fs::read(&path) {
                Ok(bytes) => Ok(Some(
                    serde_json::from_slice(&bytes)
                        .context("invalid cached spec defect adjudication")?,
                )),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e.into()),
            }
        };
        let previous = archived
            .filter(|old| {
                old.evidence == self.evidence
                    && old.basis == self.basis
                    && old.evidence_digest == self.evidence_digest
            })
            .and_then(|old| {
                old.judge
                    .as_ref()
                    .filter(|j| j.finding.decision == old.decision)
            })
            .filter(|r| {
                r.model == DEFAULT_CODEX_LUNA_MODEL
                    && r.rubric_version == VERSION
                    && r.evidence_digest == self.evidence_digest
            })
            .cloned();
        let receipt = if let Some(receipt) = previous {
            receipt
        } else if let Some(receipt) = read_cache()? {
            receipt
        } else if let Some(transport) = judge {
            fs::create_dir_all(dir)?;
            let lock = fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(dir.join(format!("{key}.lock")))?;
            lock.lock()?;
            if let Some(receipt) = read_cache()? {
                receipt
            } else {
                let request = ChatCompletionRequest {
                    model: DEFAULT_CODEX_LUNA_MODEL.into(),
                    messages: vec![
                        ChatMessage::system(INSTRUCTIONS),
                        ChatMessage::user(serde_json::to_string(&self.evidence)?),
                    ],
                    temperature: None,
                    max_completion_tokens: 2048,
                };
                let raw = transport.complete_chat_with_schema(&request, Some(&finding_schema()))?;
                let finding =
                    serde_json::from_str(&raw).context("invalid structured spec defect finding")?;
                let receipt = SpecDefectJudgeReceipt {
                    model: request.model,
                    rubric_version: VERSION.into(),
                    evidence_digest: self.evidence_digest.clone(),
                    finding,
                };
                self.verify_receipt(&receipt)?;
                let mut file = tempfile::NamedTempFile::new_in(dir)?;
                serde_json::to_writer(file.as_file_mut(), &receipt)?;
                file.flush()?;
                file.persist(&path)?;
                receipt
            }
        } else {
            return Ok(());
        };
        self.verify_receipt(&receipt)?;
        self.decision = receipt.finding.decision;
        self.judge = Some(receipt);
        Ok(())
    }
}

fn finding_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object", "additionalProperties": false,
        "required": ["decision", "reason", "question_quote", "interpretations", "citations"],
        "properties": {
            "decision": {"type":"string","enum":["confirmed","redundant","needs_review"]},
            "reason":{"type":"string"}, "question_quote":{"type":"string"},
            "interpretations":{"type":"array","items":{"type":"string"}},
            "citations":{"type":"array","items":{
                "type":"object","additionalProperties":false,"required":["prior_room","turn","quote"],
                "properties":{"prior_room":{"type":["integer","null"]},"turn":{"type":"integer"},"quote":{"type":"string"}}
            }}
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth_user::ChatRole;

    fn evidence() -> SpecDefectEvidence {
        let ddl = "CREATE TABLE events (effective_at TEXT, recorded_at TEXT);";
        let visible = EvidenceTurn {
            action: ObservedTurnStep::Probe {
                sql: "DESCRIBE events;".into(),
            },
            observation: Some(format!(
                "{}{ddl}{}",
                ObservationWireChunk::OPEN,
                ObservationWireChunk::CLOSE
            )),
        };
        SpecDefectEvidence {
            bank_content_sha256: Some("a".repeat(64)),
            tree_id: "root".into(),
            node_id: 0,
            channel: InteractionChannel::HumanColleague,
            canonical_spec: "List events effective this month.".into(),
            user_prompt: "List the events this month.".into(),
            authored_rule: Some(serde_json::json!({"columns":["effective_at","recorded_at"]})),
            prior_rooms: vec![],
            prefix: vec![visible],
            ask_turn_index: 1,
            question: "For this month do you mean effective_at or recorded_at?".into(),
            operator_reply: "Use the effective date.".into(),
        }
    }

    struct FixtureJudge {
        calls: usize,
        finding: SpecDefectFinding,
    }

    impl ChatCompletionTransport for FixtureJudge {
        fn complete_chat(&mut self, _: &ChatCompletionRequest) -> Result<String> {
            anyhow::bail!("judge must request a structured response")
        }

        fn complete_chat_with_schema(
            &mut self,
            request: &ChatCompletionRequest,
            schema: Option<&serde_json::Value>,
        ) -> Result<String> {
            assert_eq!(schema.unwrap()["additionalProperties"], false);
            assert_eq!(request.model, DEFAULT_CODEX_LUNA_MODEL);
            assert_eq!(request.messages.len(), 2);
            assert_eq!(request.messages[1].role, ChatRole::User);
            let payload: SpecDefectEvidence = serde_json::from_str(&request.messages[1].content)?;
            assert_eq!(payload, evidence());
            self.calls += 1;
            Ok(serde_json::to_string(&self.finding)?)
        }
    }

    fn confirmed() -> SpecDefectFinding {
        SpecDefectFinding {
            decision: SpecDefectDecision::Confirmed,
            reason: "A recorded date can be in a different billing month from an effective date."
                .into(),
            question_quote: "effective_at or recorded_at".into(),
            interpretations: vec![
                "event first applies this month".into(),
                "event was logged this month".into(),
            ],
            citations: vec![SpecDefectCitation {
                prior_room: None,
                turn: 0,
                quote: "effective_at TEXT, recorded_at TEXT".into(),
            }],
        }
    }

    #[test]
    fn spec_defect_reuses_only_matching_adjudicated_ask_and_cache_identity() {
        let mut first = SpecDefectReview::prepare(evidence(), SpecDefectBasis::Unresolved).unwrap();
        let pristine = first.clone();
        let populated = tempfile::tempdir().unwrap();
        let empty = tempfile::tempdir().unwrap();
        let mut judge = FixtureJudge {
            calls: 0,
            finding: confirmed(),
        };
        assert!(first.is_pending());
        first
            .adjudicate_at(None, Some(&mut judge), populated.path())
            .unwrap();
        assert!(first.is_confirmed());
        let archived: SpecDefectReview =
            serde_json::from_slice(&serde_json::to_vec(&first).unwrap()).unwrap();
        let mut replay = pristine.clone();
        replay.adjudicate(Some(&archived), false).unwrap();
        assert_eq!(replay, first);
        assert_eq!(replay.ask_turn_index(), 1);
        replay
            .adjudicate_at(None, Some(&mut judge), populated.path())
            .unwrap();
        assert_eq!(judge.calls, 1);
        let mut stale_record = archived.clone();
        stale_record.judge.as_mut().unwrap().rubric_version = "obsolete".into();
        replay
            .adjudicate_at(Some(&stale_record), None, empty.path())
            .unwrap();
        assert!(replay.is_pending());
        let mut changes = Vec::new();
        for field in [0, 1, 2, 3, 4] {
            let mut ev = evidence();
            match field {
                0 => ev.operator_reply = "Use the recorded date.".into(),
                1 => ev.question = "Which period?".into(),
                2 => ev.prefix[0].observation = Some("different".into()),
                3 => ev.bank_content_sha256 = Some("b".repeat(64)),
                _ => ev.authored_rule = Some(serde_json::json!({"column": "changed"})),
            }
            changes.push(ev);
        }
        for changed in changes {
            let mut replay =
                SpecDefectReview::prepare(changed, SpecDefectBasis::Unresolved).unwrap();
            replay
                .adjudicate_at(Some(&archived), None, populated.path())
                .unwrap();
            assert!(replay.is_pending());
            assert!(replay.judge.is_none());
        }
    }

    #[test]
    fn spec_defect_rejects_manufactured_citations_or_a_bare_confirmation() {
        let ev = evidence();
        for bad in [0, 1, 2, 3, 4, 5] {
            let mut finding = confirmed();
            match bad {
                0 => finding.citations.clear(),
                1 => finding.citations[0].turn = ev.ask_turn_index,
                2 => finding.citations[0].quote = "Use the effective date.".into(),
                3 => finding.citations[0].prior_room = Some(0),
                4 => finding.interpretations = vec!["same".into(), "SAME".into()],
                _ => finding.question_quote = "which fiscal calendar".into(),
            }
            let mut judge = FixtureJudge { calls: 0, finding };
            let cache = tempfile::tempdir().unwrap();
            let mut review =
                SpecDefectReview::prepare(ev.clone(), SpecDefectBasis::Unresolved).unwrap();
            assert!(review
                .adjudicate_at(None, Some(&mut judge), cache.path())
                .is_err());
            assert!(review.is_pending());
            review.adjudicate_at(None, None, cache.path()).unwrap();
            assert!(review.judge.is_none());
        }

        let mut from_parent = ev.clone();
        from_parent.prior_rooms.push(PublicRoomEvidence::Room {
            request: "Show me the available dates".into(),
            turns: std::mem::take(&mut from_parent.prefix),
        });
        from_parent.ask_turn_index = 0;
        let basis = SpecDefectBasis::Verified {
            claim: "Two date roles change the month.".into(),
            witness_turns: vec![SpecWitnessTurn {
                prior_room: Some(0),
                turn: 0,
            }],
        };
        assert!(
            SpecDefectReview::prepare(from_parent.clone(), basis.clone())
                .unwrap()
                .is_confirmed()
        );
        from_parent.prior_rooms[0] = PublicRoomEvidence::LegacyObservation("effective date".into());
        assert!(SpecDefectReview::prepare(from_parent, basis).is_err());
    }
}
