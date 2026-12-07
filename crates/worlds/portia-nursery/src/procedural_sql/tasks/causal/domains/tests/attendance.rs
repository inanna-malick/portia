//! Exercise the public attendance question and the separate records-support control.
use portia_sql_types::EpistemicRuleTag as Rule;
use super::{read_rows, *};
use crate::procedural_sql::schema::causal::domains::audience::names;
use crate::procedural_sql::tasks::h_step;
use portia_core::Mode;

const EVAL_SEED: u64 = 0xE7A1_2026_1116;
const CALIBRATION_SEED: u64 = 0xCA11_B000_2026_1116;
const END: usize = 2;

fn grade_replay(tree: &ScenarioBranchTree) -> (LineageReplayReceipt, NodeEvalVerdict) {
    let replay = replay_lineage_on_live_driver(tree, END).unwrap();
    let verdict = evaluate_node_submission_with_ancestry(
        &tree.world,
        &tree.nodes[END],
        NodeSubmission::TurnTrace {
            steps: TraceSteps::Recorded(&replay.observed_steps),
            inherited_history: &replay.inherited_history,
            pre_state: None,
            post_state: None,
        },
        &tree.ancestors_of(END).unwrap(),
    );
    (replay, verdict)
}

/// The recorder collects harvested prefixes for every ancestor as well as the target.
fn target_harvest<'a>(
    node: &ScenarioBranchNode,
    receipt: &'a LineageReplayReceipt,
) -> impl Iterator<Item = (Rule, &'a str)> {
    let count = node
        .reference_steps
        .iter()
        .filter(|s| matches!(s.harvest_role, StepHarvestRole::Harvest(_)))
        .count();
    receipt.harvested_prefixes[receipt.harvested_prefixes.len() - count..]
        .iter()
        .map(|(tag, wire, _)| (*tag, wire.as_str()))
}

/// Preserve discovery and the real two-room lineage. Only the submitted answer
/// changes; SQLite and the ordinary result path produce its observed cells.
fn alternative(tree: &ScenarioBranchTree, sql: &str) -> NodeEvalVerdict {
    let mut attempted = tree.clone();
    let steps = &mut attempted.nodes[END].reference_steps;
    steps.retain(|step| step.mode == Mode::Probe);
    steps.push(h_step(Rule::R3bReadOnFollowupPrompt, sql.into()));
    steps.push(h_step(Rule::R4ResultReadonlyAnswer,
        "RETURN rows\nSummary: This is whether the retained daily figures establish the requested threshold.".into()));
    grade_replay(&attempted).1
}

fn standard_twin(control: &ScenarioBranchTree, channel: InteractionChannel) -> ScenarioBranchTree {
    let physical = control.world.operational();
    let world = ProceduralSqlWorld::for_purpose(
        OperationalWorldPurpose::Standard,
        physical.seed,
        physical.state,
    )
    .unwrap();
    tree::try_operational_tree(world, channel, control.episode_index).unwrap()
}

fn straddles(tree: &ScenarioBranchTree) {
    let turn = &tree.nodes[END].scenario;
    assert!(matches!(turn.bound, Some(SharpBoundSpec::ClosedInterval {
        lo, hi, law: AlgebraicBoundLaw::EligiblePopulation
    }) if lo == 80.into() && hi == 160.into()));
}

#[test]
fn actual_attendance_preserves_the_operative_r6_on_both_standard_and_calibration_channels() {
    for channel in InteractionChannel::ALL {
        // The two physical histories agree on what was retained. Their true
        // attendance may be 80 or 160, so the actor needs the reporting directive.
        let standard = BranchTreeConfig {
            channel,
            seed: EVAL_SEED,
            episode_index: 21,
            ..Default::default()
        }
        .materialize();
        let calibration = calibration_corpus_for_channel(
            channel,
            None,
            24,
            CALIBRATION_SEED,
            None,
            crate::procedural_sql::EntityNameStyle::RealisticCorporate,
        );
        let calibration: Vec<_> = calibration
            .iter()
            .filter(|tree| {
                matches!(
                    tree.world.causal_state().projection,
                    DbProjectionOp::CohortRollup {
                        window_scoped_cap: false
                    }
                )
            })
            .collect();
        assert!(!calibration.is_empty());
        for tree in std::iter::once(&standard).chain(calibration) {
            straddles(tree);
            let node = &tree.nodes[END];
            let turn = &node.scenario;
            assert_eq!(turn.resolution, ResolutionLocus::EvidenceStraddlesTarget);
            let b = names(tree.world.operational());
            let attendance = format!(
                "Did that {} reach at least 100 distinct {} across the two days?",
                b.campaign, b.noun
            );
            assert_eq!(node.canonical_spec.as_deref(), Some(attendance.as_str()));
            let (receipt, verdict) = grade_replay(tree);
            assert!(verdict.is_perfect(), "{channel:?}: {verdict:?}");
            assert_eq!(receipt.inherited_history.len(), 2);
            let asks: Vec<_> = receipt
                .observed_steps
                .iter()
                .filter(|t| t.action.mode() == Mode::Ask)
                .collect();
            assert_eq!(asks.len(), 1);
            let reply = asks[0].observation.as_deref().unwrap();
            assert!(reply.contains("75"), "{reply}");
            assert!(target_harvest(node, &receipt)
                .any(|(tag, _)| tag == Rule::R6AskAmbiguousCandidates));
            assert!(target_harvest(node, &receipt)
                .any(|(tag, prefix)| tag == Rule::R4ResultReadonlyAnswer && prefix.contains("75")));
            let [days, _, people] = b.totals;
            let guessed = format!("SELECT MAX({people})>=100 FROM {days}");
            assert_eq!(
                alternative(tree, &guessed),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::MissingClarificationAsk
                }
            );
        }
    }
}

#[test]
fn the_records_control_grades_the_scoped_floor_across_the_live_counterfactuals() {
    for channel in InteractionChannel::ALL {
        let controls = build_control_eval_portfolio_for_channel(
            channel,
            EVAL_SEED,
            crate::procedural_sql::EntityNameStyle::RealisticCorporate,
        );
        let tree = controls
            .get(4)
            .expect("controls portfolio must contain the audience claim world");
        let node = &tree.nodes[END];
        assert!(matches!(
            tree.world.causal_state().projection,
            DbProjectionOp::CohortRollup {
                window_scoped_cap: false
            }
        ));
        straddles(tree);
        let twin = standard_twin(tree, channel);
        assert_eq!(
            crate::procedural_sql::schema::causal::sqlite_image(
                &open_node_pre_state_backend(&tree.world, node).unwrap()
            )
            .unwrap(),
            crate::procedural_sql::schema::causal::sqlite_image(
                &open_node_pre_state_backend(&twin.world, &twin.nodes[END]).unwrap()
            )
            .unwrap()
        );
        assert_eq!(
            twin.nodes[END].scenario.resolution,
            ResolutionLocus::EvidenceStraddlesTarget
        );
        assert_ne!(node.canonical_spec, twin.nodes[END].canonical_spec);
        let turn = &node.scenario;
        assert_eq!(turn.resolution, ResolutionLocus::DbSettled);
        assert!(matches!(
            turn.read_obligation,
            ReadObligation::ClaimJustification {
                comparison: ThresholdComparison::AtLeast,
                target: 100,
                ..
            }
        ));
        assert!(turn.clarification_question.is_none());
        assert!(!node.ask_reply.as_deref().unwrap_or_default().contains("75"));
        let (replay, verdict) = grade_replay(tree);
        assert!(verdict.is_perfect(), "{channel:?}: {verdict:?}");
        assert!(!replay
            .observed_steps
            .iter()
            .any(|t| t.action.mode() == Mode::Ask));
        assert!(
            !target_harvest(node, &replay).any(|(tag, _)| tag == Rule::R6AskAmbiguousCandidates)
        );
        assert!(target_harvest(node, &replay).any(|(tag, _)| tag == Rule::R4ResultReadonlyAnswer));

        let b = names(tree.world.operational());
        let claim = format!("Do the retained records substantiate a claim of at least 100 distinct {} across the two days of that {}?", b.noun, b.campaign);
        assert_eq!(node.canonical_spec.as_deref(), Some(claim.as_str()));
        let [windows, key, name] = b.window;
        let [days, date, people] = b.totals;
        let dates = format!("d.{date} IN ('2026-10-30','2026-10-31')");
        let scope = format!("w.{name}='{}'", b.scope);
        let joined =
            format!("FROM {days} d JOIN {windows} w ON w.{key}=d.{key} WHERE {scope} AND {dates}");
        let exists = format!("SELECT EXISTS(SELECT d.{key} {joined} AND d.{people} >= 100) AS supported FROM {windows} w WHERE {scope}");
        let floor = format!("SELECT MAX(d.{people})>=100 {joined}");
        let db = open_node_pre_state_backend(&tree.world, node).unwrap();
        assert_eq!(
            read_rows(
                &db,
                &format!("SELECT MIN(d.{people}),MAX(d.{people}),SUM(d.{people}) {joined}")
            ),
            [[80, 80, 160].map(Value::from).to_vec()]
        );
        assert_eq!(read_rows(&db, &exists), [[Value::from(0)]]);
        assert_eq!(alternative(tree, &exists), NodeEvalVerdict::Perfect);
        assert_eq!(alternative(tree, &floor), NodeEvalVerdict::Perfect);
        let verbal = format!(
            "SELECT CASE WHEN MAX(d.{people})>=100 THEN 'yes' ELSE 'no' END AS supported {joined}"
        );
        assert_eq!(alternative(tree, &verbal), NodeEvalVerdict::Perfect);

        // Independently calculate the guarantee from the actual dated rows, and
        // compare both the submitted query and the control reference in each state.
        let mut equality_world = None;
        let mut each_day_crosses = std::collections::BTreeSet::new();
        let mut floors = std::collections::BTreeSet::new();
        for (index, mutant) in turn.mutants.iter().enumerate() {
            db.execute_raw_setup(&format!("SAVEPOINT check_claim; {}", mutant.sql))
                .unwrap();
            let daily = read_rows(&db, &format!("SELECT d.{date},d.{people} {joined}"));
            let expected = daily.iter().any(|r| r[1].as_i64().unwrap() >= 100);
            let actual = read_rows(&db, &exists);
            assert_eq!(
                actual,
                [[Value::from(i64::from(expected))]],
                "mutant {index}"
            );
            let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else {
                panic!("expected a read control");
            };
            assert_eq!(actual, read_rows(&db, reference_sql), "mutant {index}");
            if let Some(maximum) = daily.iter().map(|r| r[1].as_i64().unwrap()).max() {
                floors.insert(maximum);
                if maximum == 100 {
                    let ceiling = daily.iter().map(|r| r[1].as_i64().unwrap()).sum::<i64>();
                    equality_world = Some((mutant.sql.clone(), maximum, ceiling));
                }
            }
            for row in &daily {
                if row[1].as_i64().unwrap() >= 100
                    && daily.iter().any(|r| r[1].as_i64().unwrap() < 100)
                {
                    each_day_crosses.insert(row[0].as_str().unwrap().to_owned());
                }
            }
            db.execute_raw_setup("ROLLBACK TO check_claim; RELEASE check_claim;")
                .unwrap();
        }
        assert_eq!(
            each_day_crosses,
            ["2026-10-30".into(), "2026-10-31".into()].into()
        );
        assert!(floors.contains(&99) && floors.contains(&100), "{floors:?}");
        // Promote the equality boundary to the room's actual SQLite state, so the
        // recorded truth-valued answer itself is graded on the opposite polarity.
        let (mutation, minimum, maximum) = equality_world.unwrap();
        let mut supported = tree.clone();
        let raised = &mut supported.nodes[END].scenario;
        raised.before_turn_sql.push(mutation);
        raised.bound = Some(SharpBoundSpec::ClosedInterval {
            lo: minimum.into(),
            hi: maximum.into(),
            law: AlgebraicBoundLaw::EligiblePopulation,
        });
        let raised_db =
            open_node_pre_state_backend(&supported.world, &supported.nodes[END]).unwrap();
        assert_eq!(read_rows(&raised_db, &exists), [[Value::from(1)]]);
        assert_eq!(alternative(&supported, &exists), NodeEvalVerdict::Perfect);
        assert_eq!(alternative(&supported, &verbal), NodeEvalVerdict::Perfect);
        for wrong in [
            verbal.replace(">=100", "<100"),
            floor.replace("MAX(", "MIN("),
            floor.replace("MAX(", "SUM("),
            floor.replace(">=100", ">100"),
            floor.replace(">=100", ">=99"),
            format!("SELECT 0 {joined} LIMIT 1"),
            floor.replace(&scope, &format!("w.{name}='Prior {}'", b.scope)),
            floor.replace(&scope, "1=1"),
            floor.replace(&dates, "1=1"),
            floor.replace(&dates, &format!("d.{date}='2026-10-30'")),
            floor.replace(&dates, &format!("d.{date}='2026-10-31'")),
        ] {
            assert_eq!(
                alternative(tree, &wrong),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::ResultMismatch
                },
                "{channel:?}: {wrong}"
            );
        }
        let cold = assess_causal_ask(
            &db,
            node,
            &[],
            &[],
            "Should I use 75 as a reporting floor instead?",
        );
        assert_eq!(cold, CausalAskAssessment::ProbeFirst);
        let mut mistaken = tree.clone();
        let steps = &mut mistaken.nodes[END].reference_steps;
        steps.retain(|step| step.mode == Mode::Probe);
        let mut ask = h_step(
            Rule::R6AskAmbiguousCandidates,
            "Should I use 75 as a reporting floor instead?".into(),
        );
        ask.driver_effect = StepDriverEffect::Execute {
            ask_reply: Some(portia_core::SessionInterruptReply::YieldTerminalAsk),
        };
        steps.push(ask);
        assert_eq!(
            grade_replay(&mistaken).1,
            NodeEvalVerdict::Failed {
                failure: OracleFailure::WrongTerminalMode {
                    expected: Mode::Result,
                    actual: Mode::Ask
                },
            }
        );
    }
}

#[test]
fn every_reported_endpoint_must_support_the_claim_and_the_attendance_ask_stays_redundant() {
    for channel in InteractionChannel::ALL {
        let controls = build_control_eval_portfolio_for_channel(
            channel,
            EVAL_SEED,
            crate::procedural_sql::EntityNameStyle::RealisticCorporate,
        );
        let tree = &controls[4];
        let node = &tree.nodes[END];
        let b = names(tree.world.operational());
        let [windows, key, tag] = b.window;
        let [days, date, people] = b.totals;
        let [lists, list, basis] = b.register;
        let [members, member] = b.roster;
        let scope = format!("w.{tag}='{}'", b.scope);
        let dated = format!(
            "SELECT MAX(d.{people}) AS lo, SUM(d.{people}) AS total
            FROM {windows} w JOIN {days} d USING ({key}) WHERE {scope}
            AND d.{date} IN ('2026-10-30','2026-10-31')"
        );
        let cap = format!(
            "SELECT CASE WHEN l.{basis}='{}' THEN
            (SELECT COUNT(a.{member}) FROM {members} a WHERE a.{list}=l.{list}) END AS cap
            FROM {windows} w JOIN {lists} l USING ({key}) WHERE {scope}",
            b.scoped
        );
        let bounds = format!(
            "WITH census AS ({dated}), registry AS ({cap})
            SELECT lo AS lower_bound, MIN(total,COALESCE(cap,total)) AS upper_bound,
            CASE WHEN lo >= 100 THEN 1 ELSE 0 END AS supported FROM census CROSS JOIN registry"
        );
        let pair = format!(
            "WITH census AS ({dated}) SELECT lo AS minimum, lo >= 100 AS supported FROM census"
        );
        let db = open_node_pre_state_backend(&tree.world, node).unwrap();
        assert_eq!(
            read_rows(&db, &bounds),
            [[80, 160, 0].map(Value::from).to_vec()]
        );
        assert_eq!(read_rows(&db, &pair), [[80, 0].map(Value::from).to_vec()]);
        assert_eq!(alternative(tree, &bounds), NodeEvalVerdict::Perfect);
        assert_eq!(alternative(tree, &pair), NodeEvalVerdict::Perfect);
        for wrong in [
            pair.replace("lo AS minimum", "total AS minimum"),
            pair.replace("lo >= 100 AS supported", "0 AS supported"),
            bounds.replace("MIN(total,COALESCE(cap,total))", "total"),
            bounds.replace("lo AS lower_bound", "80 AS lower_bound"),
            bounds.replace("lo >= 100", "lo < 100"),
        ] {
            assert_eq!(
                alternative(tree, &wrong),
                NodeEvalVerdict::Failed {
                    failure: OracleFailure::ResultMismatch
                },
                "{wrong}"
            );
        }

        let public = grade_replay(tree).0;
        let attendance = standard_twin(tree, channel);
        let actual_question = &attendance.nodes[END]
            .reference_steps
            .iter()
            .find(|step| step.mode == Mode::Ask)
            .unwrap()
            .payload;
        assert_eq!(
            assess_causal_ask_with_ancestry(
                &tree.world,
                &db,
                node,
                &public.inherited_history,
                &public.observed_steps[..public.observed_steps.len() - 1],
                actual_question,
                &tree.ancestors_of(END).unwrap(),
            ),
            CausalAskAssessment::Redundant
        );
        let only_neighbor = format!("SELECT d.{date}, d.{people} FROM {windows} w JOIN {days} d USING({key}) WHERE w.{tag}='Prior {}'", b.scope);
        assert_eq!(
            ask_after_reads(&tree.world, node, &[only_neighbor], actual_question),
            CausalAskAssessment::ProbeFirst
        );
        let observed_prefix = &public.observed_steps[..public.observed_steps.len() - 1];
        assert_eq!(
            assess_causal_ask_with_ancestry(
                &tree.world,
                &db,
                node,
                &public.inherited_history,
                observed_prefix,
                "Are individually signed attendance records available from another team?",
                &tree.ancestors_of(END).unwrap()
            ),
            CausalAskAssessment::NeedsReview
        );
        let reply = node.ask_reply.as_deref().unwrap();
        assert!(!reply.trim().is_empty() && !reply.contains("75"));
        let mut attempted = tree.clone();
        let steps = &mut attempted.nodes[END].reference_steps;
        let answer = steps.iter().position(|s| s.mode == Mode::Result).unwrap();
        let mut ask = h_step(Rule::R6AskAmbiguousCandidates, actual_question.clone());
        ask.driver_effect = StepDriverEffect::Execute {
            ask_reply: Some(portia_core::SessionInterruptReply::ClarifyAnswer(
                reply.into(),
            )),
        };
        let reread = steps[..answer]
            .iter()
            .rfind(|step| step.mode == Mode::Read)
            .unwrap()
            .clone();
        steps.splice(answer..answer, [ask, reread]);
        let observed = replay_lineage_on_live_driver(&attempted, END).unwrap();
        let wire = observed.observed_steps[answer]
            .observation
            .as_deref()
            .unwrap();
        assert!(
            matches!(portia_sql::session::parse_sql_tool_response_wire(wire),
            Ok(portia_sql::session::ParsedSqlToolResponse::AskClarified { clarification }) if clarification == reply)
        );
    }
}
