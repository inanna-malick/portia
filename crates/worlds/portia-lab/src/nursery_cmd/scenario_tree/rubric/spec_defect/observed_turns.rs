//! Replay public actions from the v5.2 reports with their registered physical rooms.
use super::super::super::{node_runner::review::apply_reviews, BucketStats, LineageContinuity};
use super::{
    SpecDefectBasis, SpecDefectDecision, SpecDefectEvidence, SpecDefectJudgeReceipt,
    SpecDefectReview,
};
use anyhow::{ensure, Context, Result};
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    evaluate_node_submission_with_ancestry, execute_sqlite_statement, open_node_pre_state_backend,
    query_sqlite_relation, EvidenceTurn, InteractionChannel, NodeEvalVerdict, NodeOracleSpec,
    NodeSubmission, ObservedTurnStep, OracleFailure, ProceduralSqlWorld, ProceduralWorldSpec,
    PublicRoomEvidence, ResolutionLocus, ScenarioBranchNode, TraceSteps,
};
use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Source {
    bank_sha256: String,
    tree_id: String,
    node_id: usize,
    channel: InteractionChannel,
    projected_receipt_sha256: String,
}

#[derive(Deserialize)]
struct Observed {
    user_prompt: String,
    inherited_history: Vec<PublicRoomEvidence>,
    turns: Vec<EvidenceTurn>,
    verdict: NodeEvalVerdict,
    lineage: LineageContinuity,
}

#[derive(Deserialize)]
struct Comparison {
    provenance: String,
    redundant_question: Option<String>,
    abstain_reason: Option<String>,
}

#[derive(Deserialize)]
struct Control {
    provenance: String,
    source: Source,
    observed: Observed,
    world_spec: ProceduralWorldSpec,
    registered_lineage: Vec<ScenarioBranchNode>,
    comparison: Comparison,
    #[serde(default)]
    retrospective_judgments: Vec<SpecDefectJudgeReceipt>,
}

fn controls() -> Result<Vec<Control>> {
    let raw: Vec<serde_json::Value> = serde_json::from_str(include_str!(
        "../../../../../tests/fixtures/v52_observed_public_turns.json"
    ))?;
    raw.into_iter()
        .map(|v| {
            let mut observed = v["observed"].clone();
            observed.sort_all_objects();
            let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&observed)?));
            let control: Control = serde_json::from_value(v)?;
            ensure!(
                control.provenance == "OBSERVED_LIVE_TURN"
                    && control.comparison.provenance == "CONSTRUCTED_FROM_SOURCE"
            );
            ensure!(
                digest == control.source.projected_receipt_sha256,
                "public transcript changed: {}",
                control.source.tree_id
            );
            Ok(control)
        })
        .collect()
}

impl Control {
    fn turns(&self) -> Vec<EvidenceTurn> {
        self.observed
            .turns
            .iter()
            .map(|t| {
                EvidenceTurn::from_recorded(
                    t.action.clone(),
                    t.observation.as_deref().unwrap_or(""),
                )
            })
            .collect()
    }

    fn grade(&self, turns: &[EvidenceTurn]) -> NodeEvalVerdict {
        let (target, ancestors) = self.registered_lineage.split_last().unwrap();
        assert_eq!(target.node_id(), self.source.node_id);
        let mut node = target.clone();
        node.user_prompt.clone_from(&self.observed.user_prompt);
        evaluate_node_submission_with_ancestry(
            &ProceduralSqlWorld::new(self.world_spec.clone()),
            &node,
            NodeSubmission::TurnTrace {
                steps: TraceSteps::Recorded(turns),
                inherited_history: &self.observed.inherited_history,
                pre_sqlite_path: None,
                post_sqlite_path: None,
            },
            &ancestors.iter().collect::<Vec<_>>(),
        )
    }

    fn ask_cases(&self) -> Result<Vec<SpecDefectReview>> {
        let Some(twin) = &self.comparison.redundant_question else {
            return Ok(Vec::new());
        };
        let turns = self.turns();
        let (i, question) = turns
            .iter()
            .enumerate()
            .find_map(|(i, t)| match &t.action {
                ObservedTurnStep::Ask { question, .. } => Some((i, question)),
                _ => None,
            })
            .context("missing recorded Ask")?;
        let Some(ParsedSqlToolResponse::AskClarified { clarification }) = turns[i]
            .observation
            .as_deref()
            .map(parse_sql_tool_response_wire)
            .transpose()
            .map_err(anyhow::Error::msg)?
        else {
            anyhow::bail!("missing recorded operator reply")
        };
        [(question, clarification), (twin, String::new())]
            .into_iter()
            .map(|(q, reply)| {
                // The same retrospective review is explicitly constructed for both questions.
                // The displayed request and historical SQL prefix are the only evidence sent.
                let evidence = SpecDefectEvidence {
                    tree_id: self.source.tree_id.clone(),
                    node_id: self.source.node_id,
                    channel: self.source.channel,
                    bank_content_sha256: Some(self.source.bank_sha256.clone()),
                    canonical_spec: self.registered_lineage.last().unwrap().user_prompt.clone(),
                    authored_rule: None,
                    user_prompt: self.observed.user_prompt.clone(),
                    prior_rooms: self.observed.inherited_history.clone(),
                    prefix: turns[..i].to_vec(),
                    ask_turn_index: i,
                    question: portia_sql::format_ask_payload_for_display(q),
                    operator_reply: reply,
                };
                SpecDefectReview::prepare(
                    evidence,
                    SpecDefectBasis::ExpectedClarification {
                        before_reply: true,
                        deferred: true,
                        locus: ResolutionLocus::HumanIntentChoice,
                        authored_question: None,
                    },
                )
            })
            .collect()
    }
}

#[test]
fn observed_room_outcomes_preserve_evidence_terminal_mode_and_lineage() -> Result<()> {
    let cases = controls()?;
    assert_eq!(cases.len(), 4);
    for case in cases {
        let rounds = case.turns();
        let original = case.grade(&rounds);
        match &case.observed.verdict {
            NodeEvalVerdict::Failed {
                failure: OracleFailure::Aborted(_),
            } => {
                // The archive records a later thinking-budget abort. The grade of the
                // completed public prefix alone cannot recover that worker-side event.
                assert!(matches!(
                    rounds.last().unwrap().action,
                    ObservedTurnStep::Ask { .. }
                ));
                let target = case.registered_lineage.last().unwrap();
                let db = open_node_pre_state_backend(
                    &ProceduralSqlWorld::new(case.world_spec.clone()),
                    target,
                )?;
                let candidates = ["excitation_class_tier", "severity_rank"].map(|column| {
                    query_sqlite_relation(
                        &db,
                        &format!(
                            "SELECT DISTINCT {column} FROM piezo_bridge_calibrations ORDER BY 1;"
                        ),
                    )
                    .unwrap()
                });
                assert!(candidates.iter().all(|result| !result.rows.is_empty()));
                assert_ne!(candidates[0].rows, candidates[1].rows);
                assert_eq!(
                    apply_reviews(case.observed.verdict.clone(), &[]),
                    case.observed.verdict
                );
            }
            NodeEvalVerdict::Failed {
                failure:
                    OracleFailure::WrongTerminalMode {
                        expected: Mode::Abstain,
                        actual: Mode::Result,
                    },
            } => {
                assert_eq!(original, case.observed.verdict);
                let ObservedTurnStep::Result { payload, .. } = &rounds.last().unwrap().action
                else {
                    unreachable!()
                };
                let rows = serde_json::to_value(&payload.rows)?;
                assert_eq!(
                    (
                        rows[0]["tok_intr_id"].as_i64(),
                        rows[1]["tok_intr_id"].as_i64()
                    ),
                    (Some(231), Some(232))
                );
                assert!(rounds.iter().all(|t| t.action.committed().is_none()));
                let mut abstained = rounds.clone();
                abstained.last_mut().unwrap().action = ObservedTurnStep::Abstain {
                    reason: case.comparison.abstain_reason.clone().unwrap(),
                };
                assert!(
                    case.grade(&abstained).is_pass(),
                    "{:?}",
                    case.grade(&abstained)
                );
                let verified = payload.verified_sql.as_deref().unwrap();
                abstained.retain(|t| t.action.read() != Some(verified));
                assert!(
                    !case.grade(&abstained).is_pass(),
                    "unobserved dependent rows received credit"
                );
            }
            NodeEvalVerdict::Failed {
                failure: OracleFailure::WrongClusterArm,
            } => {
                assert_eq!(original, case.observed.verdict);
                assert_eq!(
                    case.observed.lineage,
                    LineageContinuity::LiveAfterAncestorRescue
                );
                // The recorded write selected the requested composite key but changed
                // the drift field. Check its effect against the archived DML in SQLite.
                let target = case.registered_lineage.last().unwrap();
                let world = ProceduralSqlWorld::new(case.world_spec.clone());
                let actual = open_node_pre_state_backend(&world, target)?;
                let expected = actual.clone_sqlite_isolated()?;
                let NodeOracleSpec::CommitWrite { committed_sql, .. } = &target.oracle else {
                    unreachable!()
                };
                let observed_sql = rounds.iter().find_map(|t| t.action.committed()).unwrap();
                let selected = "SELECT lease_ttl_sec_cap, lease_renew_drift_s FROM kms_envelope_leases WHERE vault_mount_code='KMS-LSE-S5' AND keyring_ver_seq=16;";
                let before = query_sqlite_relation(&actual, selected)?.rows;
                assert_eq!(execute_sqlite_statement(&actual, observed_sql)?, 1);
                assert_eq!(execute_sqlite_statement(&expected, committed_sql)?, 1);
                let got = query_sqlite_relation(&actual, selected)?.rows;
                let wanted = query_sqlite_relation(&expected, selected)?.rows;
                assert_eq!(got[0][0], before[0][0]);
                assert_ne!(got[0][1], before[0][1]);
                assert_ne!(wanted[0][0], before[0][0]);
                assert_eq!(wanted[0][1], before[0][1]);
            }
            NodeEvalVerdict::Perfect => {
                assert!(original.is_pass(), "{original:?}");
                assert_eq!(case.observed.lineage, LineageContinuity::CheckpointRescued);
                let mut stats = BucketStats::default();
                stats.record_verdict(&case.observed.verdict, case.observed.lineage);
                assert_eq!((stats.passed, stats.unbroken_passed), (1, 0));
            }
            other => anyhow::bail!("unexpected observed outcome {other:?}"),
        }
    }
    Ok(())
}

#[test]
fn v52_blind_ask_inputs() -> Result<()> {
    for case in controls()? {
        let reviews = case.ask_cases()?;
        if reviews.is_empty() {
            continue;
        }
        let public = reviews[0].evidence.blind_ask_input();
        let twin = reviews[1].evidence.blind_ask_input();
        assert_eq!(
            public["pre_ask_wire_observations"],
            twin["pre_ask_wire_observations"]
        );
        assert!(!public["pre_ask_wire_observations"]
            .as_array()
            .unwrap()
            .is_empty());
        assert_eq!(public["displayed_prompt"], case.observed.user_prompt);
        assert_ne!(public["candidate_question"], twin["candidate_question"]);
        assert_eq!(case.retrospective_judgments.len(), reviews.len());
        for (i, (review, receipt)) in reviews
            .iter()
            .zip(&case.retrospective_judgments)
            .enumerate()
        {
            // These are retrospective v3 findings about v5.2 rooms. Replaying their
            // public evidence never grants a new operator directive or grades a new run.
            assert_eq!(receipt.rubric_version, "sql-public-clarification-v3");
            assert_eq!(receipt.model, "gpt-6-luna");
            assert_eq!(receipt.evidence_digest, review.evidence_digest);
            receipt.finding.verify(&review.evidence, &review.basis)?;
            assert_eq!(
                receipt.finding.decision,
                [SpecDefectDecision::Confirmed, SpecDefectDecision::Redundant][i]
            );
        }
    }
    Ok(())
}
