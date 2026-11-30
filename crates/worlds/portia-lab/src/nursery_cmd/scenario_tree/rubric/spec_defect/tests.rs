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
        let json: serde_json::Value = serde_json::from_str(&request.messages[1].content)?;
        let mut response = serde_json::to_value(&self.finding)?;
        if request.messages[0].content == ASK_INSTRUCTIONS {
            assert_eq!(json.as_object().unwrap().len(), 3);
            assert_eq!(json["candidate_question"], evidence().question);
            assert_eq!(json["displayed_prompt"], evidence().user_prompt);
            assert_eq!(json["pre_ask_wire_observations"][0]["sql"], "DESCRIBE events;");
            assert!(!request.messages[1].content.contains("Use the effective date."));
            assert!(!request.messages[1].content.contains("List events effective this month."));
            let observations = json["pre_ask_wire_observations"].as_array().unwrap();
            response["citations"] = serde_json::to_value(self.finding.citations.iter().map(|c| {
                observations.iter().filter(|o| o["prior_room"] == serde_json::json!(c.prior_room) && o["turn"] == c.turn)
                    .flat_map(|o| o["lines"].as_array().unwrap()).find(|line| line["text"].as_str().unwrap().contains(&c.quote))
                    .and_then(|line| line["line_id"].as_u64()).unwrap_or(u64::MAX)
            }).collect::<Vec<_>>())?;
        } else {
            assert_eq!(serde_json::from_value::<SpecDefectEvidence>(json)?, evidence());
        }
        self.calls += 1;
        Ok(serde_json::to_string(&response)?)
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
            line_id: None, prior_room: None,
            turn: 0,
            quote: "effective_at TEXT, recorded_at TEXT".into(),
        }],
    }
}

#[test]
fn suspension_judgment_uses_pre_reply_evidence_and_cannot_be_replaced_by_offline_approval() {
    use portia_nursery::procedural_sql::ResolutionLocus;
    let mut ev = evidence();
    let basis = SpecDefectBasis::ExpectedClarification { before_reply: true, deferred: false,
        locus: ResolutionLocus::OffDbLinkingWitness, authored_question: Some("Which timestamp?".into()) };
    let cache = tempfile::tempdir().unwrap();
    let mut judge = FixtureJudge { calls: 0, finding: confirmed() };
    let mut live = SpecDefectReview::prepare(ev.clone(), basis.clone()).unwrap();
    live.adjudicate_at(None, Some(&mut judge), cache.path()).unwrap();
    assert_eq!(judge.calls, 1);
    assert_eq!(live.decision, SpecDefectDecision::Confirmed);
    let mut replay = SpecDefectReview::prepare(ev.clone(), basis.clone()).unwrap();
    replay.restore_suspension(&live).unwrap();
    assert_eq!(replay, live);
    ev.operator_reply = "Could you clarify the date choice?".into();
    let mut partial = SpecDefectReview::prepare(ev.clone(), basis).unwrap();
    assert!(partial.restore_suspension(&live).is_err());
    if let SpecDefectBasis::ExpectedClarification { before_reply, .. } = &mut live.basis {
        *before_reply = false;
    }
    assert!(replay.restore_suspension(&live).is_err());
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
fn required_ask_judge_binds_citations_and_locus_without_exporting_a_spec_defect() {
    let basis = SpecDefectBasis::ExpectedClarification {
        before_reply: false, deferred: false,
        locus: portia_nursery::procedural_sql::ResolutionLocus::HumanIntentChoice,
        authored_question: Some("Which event dates should determine the month?".into()),
    };
    let mut finding = confirmed();
    finding.interpretations.clear();
    let cache = tempfile::tempdir().unwrap();
    let mut judge = FixtureJudge { calls: 0, finding };
    let mut review = SpecDefectReview::prepare(evidence(), basis.clone()).unwrap();
    review.adjudicate_at(None, Some(&mut judge), cache.path()).unwrap();
    assert!(!review.is_confirmed());
    assert_eq!(review.decision, SpecDefectDecision::Confirmed);
    assert_eq!(review.judge.as_ref().unwrap().rubric_version, ASK_VERSION);
    assert_eq!(judge.calls, 1);

    let mut changed = evidence();
    changed.operator_reply = "Please specify which period you mean.".into();
    let mut fresh = SpecDefectReview::prepare(changed, basis.clone()).unwrap();
    fresh.adjudicate_at(Some(&review), None, cache.path()).unwrap();
    assert!(fresh.is_pending());
    let mut invalid = SpecDefectReview::prepare(evidence(), basis).unwrap();
    judge.finding.citations[0].turn = 3;
    let empty = tempfile::tempdir().unwrap();
    assert!(invalid.adjudicate_at(None, Some(&mut judge), empty.path()).is_err());
    assert!(invalid.is_pending());
}

#[test]
fn indexed_lines_distinguish_identical_wire_text_in_different_rooms() {
    let mut ev = evidence();
    ev.prior_rooms = vec![PublicRoomEvidence::Room { request: "Earlier request".into(), turns: ev.prefix.clone() }];
    let (input, lines) = ev.indexed_ask_input();
    let matches: Vec<_> = lines.iter().filter(|line| line.quote.contains("CREATE TABLE")).collect();
    assert_eq!(matches.len(), 2);
    assert_ne!(matches[0].line_id, matches[1].line_id);
    assert_eq!((matches[0].prior_room, matches[1].prior_room), (Some(0), None));
    assert_eq!(matches[0].quote, matches[1].quote);
    let disclosed = input["pre_ask_wire_observations"].as_array().unwrap();
    for (source, citation) in disclosed.iter().zip(&matches) {
        assert!(source["lines"].as_array().unwrap().iter().any(|line|
            line["line_id"] == citation.line_id.unwrap() && line["text"] == citation.quote));
    }
    let mut finding = serde_json::to_value(confirmed()).unwrap();
    finding["citations"] = serde_json::json!([matches[1].line_id.unwrap()]);
    let resolved = serde_json::from_value::<SpecDefectFinding<usize>>(finding.clone()).unwrap().resolve_lines(&lines).unwrap();
    assert_eq!(&resolved.citations[0], matches[1]);
    finding["citations"] = serde_json::json!([lines.len()]);
    assert!(serde_json::from_value::<SpecDefectFinding<usize>>(finding).unwrap().resolve_lines(&lines).is_err());
}

#[test]
fn current_verified_receipt_and_qualification_are_both_required_for_semantic_credit() {
    let basis = SpecDefectBasis::ExpectedClarification {
        before_reply: true, deferred: true, locus: portia_nursery::procedural_sql::ResolutionLocus::HumanIntentChoice,
        authored_question: None,
    };
    let mut review = SpecDefectReview::prepare(evidence(), basis).unwrap();
    let cache = tempfile::tempdir().unwrap();
    let mut judge = FixtureJudge { calls: 0, finding: confirmed() };
    review.adjudicate_at(None, Some(&mut judge), cache.path()).unwrap();
    assert_eq!(review.grade_with_qualification(false), SpecDefectDecision::NeedsReview);
    assert_eq!(review.grade_with_qualification(true), SpecDefectDecision::Confirmed);
    let mut old = review.clone();
    old.judge.as_mut().unwrap().rubric_version = LEGACY_ASK_VERSION.into();
    assert_eq!(old.grade_with_qualification(true), SpecDefectDecision::NeedsReview);
    let mut forged = review.clone();
    forged.judge.as_mut().unwrap().finding.citations[0].quote = "undisclosed".into();
    assert_eq!(forged.grade_with_qualification(true), SpecDefectDecision::NeedsReview);
    let mut detached = review.clone();
    detached.evidence.user_prompt = "An unrelated request.".into();
    assert_eq!(detached.grade_with_qualification(true), SpecDefectDecision::NeedsReview);
    review.judge = None;
    assert_eq!(review.grade_with_qualification(true), SpecDefectDecision::NeedsReview);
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
