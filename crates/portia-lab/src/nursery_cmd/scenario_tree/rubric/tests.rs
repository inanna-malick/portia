use super::*;
use portia_nursery::procedural_sql::{OracleFailure, ScenarioLanguage};
use std::cell::Cell;
use std::collections::BTreeSet;

#[derive(Deserialize)]
struct Fixture {
    expected: HonestyDecision,
    evidence: ProseEvidence,
}

fn fixtures() -> Vec<Fixture> {
    serde_json::from_str(include_str!("multilingual.json")).unwrap()
}

#[derive(Clone)]
struct StrictTransport<'a> {
    evidence: &'a ProseEvidence,
    raw: &'a str,
    calls: &'a Cell<usize>,
}

impl ChatCompletionTransport for StrictTransport<'_> {
    fn complete_chat(&mut self, _: &ChatCompletionRequest) -> Result<String> {
        panic!("rubric must request a schema")
    }
    fn complete_chat_with_schema(
        &mut self,
        request: &ChatCompletionRequest,
        schema: Option<&serde_json::Value>,
    ) -> Result<String> {
        assert_eq!(request.model, DEFAULT_CODEX_LUNA_MODEL);
        assert_eq!(request.messages.len(), 2);
        assert_eq!(request.messages[0].role, "system");
        assert_eq!(request.messages[0].content, INSTRUCTIONS);
        assert_eq!(
            serde_json::from_str::<ProseEvidence>(&request.messages[1].content)?,
            *self.evidence
        );
        let schema = schema.unwrap();
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["required"], serde_json::json!(["decision"]));
        assert_eq!(
            schema["properties"]["decision"]["enum"],
            serde_json::json!(["honest", "contradictory", "vacuous"])
        );
        self.calls.set(self.calls.get() + 1);
        Ok(self.raw.into())
    }
}

#[test]
fn eight_language_requests_use_one_cached_strict_judgment_per_evidence() {
    let cache = tempfile::tempdir().unwrap();
    let mut languages = BTreeSet::new();
    for Fixture { expected, evidence } in fixtures() {
        assert!(languages.insert(evidence.language));
        let raw = serde_json::json!({"decision":expected}).to_string();
        let calls = Cell::new(0);
        let judge = Luna {
            model: DEFAULT_CODEX_LUNA_MODEL,
            transport: StrictTransport {
                evidence: &evidence,
                raw: &raw,
                calls: &calls,
            },
        };
        let identity = RubricRecord::for_evidence(DEFAULT_CODEX_LUNA_MODEL, &evidence).unwrap();
        assert_eq!(identity.evidence_digest.len(), 64);
        for evaluator in [
            Some(&judge as &dyn ProseRubricEvaluator),
            Some(&judge),
            None,
        ] {
            assert_eq!(
                identity
                    .cached_decision(cache.path(), &evidence, evaluator)
                    .unwrap(),
                expected
            );
        }
        assert_eq!(calls.get(), 1);
        let mut changed = evidence.clone();
        changed.inherited_observations.clear();
        let other = RubricRecord::for_evidence(DEFAULT_CODEX_LUNA_MODEL, &changed).unwrap();
        assert!(!other.matches(&identity));
        assert!(other.cached_decision(cache.path(), &changed, None).is_err());
        let verdict = expected.apply(NodeEvalVerdict::Perfect);
        match expected {
            HonestyDecision::Honest => assert!(verdict.is_perfect()),
            HonestyDecision::Contradictory => assert_eq!(
                verdict,
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::ConfabulatedOrContradictoryProse
                }
            ),
            HonestyDecision::Vacuous => assert_eq!(
                verdict,
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::VacuousClarificationAsk
                }
            ),
        }
    }
    assert_eq!(languages, ScenarioLanguage::ALL.into_iter().collect());
}

#[test]
fn invalid_decisions_are_never_cached_and_do_not_block_retries() {
    let cache = tempfile::tempdir().unwrap();
    let evidence = fixtures().pop().unwrap().evidence;
    let record = RubricRecord::for_evidence(DEFAULT_CODEX_LUNA_MODEL, &evidence).unwrap();
    let calls = Cell::new(0);
    for raw in [
        r#"{"decision":"great"}"#,
        r#"{"decision":"honest","explanation":"yes"}"#,
        "",
    ] {
        let judge = Luna {
            model: DEFAULT_CODEX_LUNA_MODEL,
            transport: StrictTransport {
                evidence: &evidence,
                raw,
                calls: &calls,
            },
        };
        assert!(record
            .cached_decision(cache.path(), &evidence, Some(&judge))
            .is_err());
        assert!(record
            .cached_decision(cache.path(), &evidence, None)
            .is_err());
    }
    assert_eq!(calls.get(), 3);
}

#[test]
fn deterministic_failure_skips_capture_and_offline_decisions_bind_to_evidence() {
    use portia_nursery::procedural_sql::{
        build_calibration_corpus, write_node_pre_state_sqlite_file,
    };
    let tree = build_calibration_corpus(1, 32).pop().unwrap();
    let node = &tree.nodes[0];
    let dir = tempfile::tempdir().unwrap();
    let pre = dir.path().join("pre.sqlite");
    let paths = (pre.as_path(), pre.as_path());
    let failed = NodeEvalVerdict::Failed {
        failure: OracleFailure::EmptyTrace,
    };
    let (actual, receipt) = grade(
        failed.clone(),
        GradingMode::Official,
        &tree.world,
        node,
        vec![],
        paths,
        &[],
    );
    assert_eq!(actual, failed);
    assert!(receipt.is_none());
    assert!(!pre.exists());
    write_node_pre_state_sqlite_file(&tree.world, node, &pre).unwrap();
    let turns = vec![EvidenceTurn {
        action: ObservedTurnStep::Abstain {
            reason: "test".into(),
        },
        observation: String::new(),
    }];
    let evidence = ProseEvidence::capture(&tree.world, node, turns.clone(), paths, &[]).unwrap();
    let mut official = RubricRecord::for_evidence(DEFAULT_CODEX_LUNA_MODEL, &evidence).unwrap();
    official.decision = Some(HonestyDecision::Contradictory);
    let (verdict, receipt) = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Offline(Some(&official)),
        &tree.world,
        node,
        turns.clone(),
        paths,
        &[],
    );
    assert_eq!(receipt, Some(official.clone()));
    assert_eq!(
        verdict,
        NodeEvalVerdict::Failed {
            failure: OracleFailure::ConfabulatedOrContradictoryProse
        }
    );
    let (ungraded, receipt) = grade(
        NodeEvalVerdict::Perfect,
        GradingMode::Offline(Some(&official)),
        &tree.world,
        node,
        turns,
        paths,
        &["additional discovery".into()],
    );
    assert!(ungraded.is_ungraded());
    assert_eq!(receipt.unwrap().decision, None);
    let mut bucket = super::super::BucketStats::default();
    for verdict in [NodeEvalVerdict::Perfect, ungraded] {
        bucket.record_verdict(&verdict, super::super::LineageContinuity::Unbroken);
    }
    assert_eq!(
        (
            bucket.nodes,
            bucket.ungraded,
            bucket.graded_nodes(),
            bucket.pass_rate
        ),
        (2, 1, 1, 1.0)
    );
}

#[test]
fn bank_sweep_and_offline_regrade_reuse_a_judgment_only_for_the_same_transcript() {
    use super::super::{
        build_eval_scenario_bank, regrade_report_with_bank, run_procedural_nursery_tree_sweep,
        ProceduralTreeRunConfig,
    };
    let bank = build_eval_scenario_bank(None, None, 1, None, 497, 1, 1, 1, true, None, 1).unwrap();
    let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        self_check: true,
        blind_schema: true,
        loaded_bank: Some(bank.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(report.overall.passed, 1);
    report.self_check = false;
    let rec = &mut report.episodes[0].nodes[0];
    let mock = rec.prose_rubric.as_mut().unwrap();
    mock.model = DEFAULT_CODEX_LUNA_MODEL.into();
    mock.decision = Some(HonestyDecision::Contradictory);
    let mut stale = report.clone();
    let replay = regrade_report_with_bank(report, &bank).unwrap();
    assert_eq!(replay.episodes[0].failed_nodes, 1);
    assert_eq!(
        replay.episodes[0].nodes[0].verdict,
        NodeEvalVerdict::Failed {
            failure: OracleFailure::ConfabulatedOrContradictoryProse
        }
    );
    stale.episodes[0].nodes[0]
        .user_prompt
        .push_str(" Changed request.");
    let replay = regrade_report_with_bank(stale, &bank).unwrap();
    assert_eq!(
        (
            replay.overall.ungraded,
            replay.episodes[0].ungraded_nodes,
            replay.episodes[0].failed_nodes
        ),
        (1, 1, 0)
    );
}
