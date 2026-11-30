//! Script the worker's decisions and let the real relay, SQLite driver, and runner handle each turn.
use crate::nursery_cmd::scenario_tree::*;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    build_three_act_eval_portfolio, BranchTaskKind, ClarifyAskKind, ScenarioBranchNode,
    ScenarioBranchTree, ScenarioOutcomeStatus, WarmFollowupKind, WorldPartition,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const WORKER: &str = r#"
import json, sys
from pathlib import Path
root = Path(__file__).parent
rooms = json.loads((root / "rooms.json").read_text())
room = -1
for line in sys.stdin:
    request = json.loads(line)
    op = request["op"]
    response = {"status": "prefilled", "token_ids": [4]}
    if op == "runtime_metadata":
        response = {"status": "runtime_metadata", "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}, "available_banks": []}
    elif op == "reset_session":
        room += 1
        index = 0
    elif op == "sample_token":
        token, piece, ids = rooms[room][index]
        index += 1
        response = {"status": "sampled_token", "token_id": token, "token_piece": piece, "token_ids": ids}
    elif op == "consume_token":
        response = {"status": "consumed_token", "token_ids": [request["token_id"]]}
    elif request.get("token_batches"):
        response["token_ids"] = [tid for batch in request["token_batches"] for tid in batch]
    elif op == "prefill" and room >= 0 and index:
        wire = request.get("text", "")
        start = wire.find("<tool_response>")
        end = wire.find("</tool_response>", start)
        if start >= 0 and end > start:
            observation = wire[start + len("<tool_response>"):end].strip()
            if observation.startswith(("NUDGED: ", "CLARIFIED: ")):
                with (root / "replies.jsonl").open("a") as stream:
                    print(json.dumps([room, observation.split(": ", 1)[1]]), file=stream)
    print(json.dumps(response), flush=True)
"#;

fn play(
    tree: &ScenarioBranchTree,
    leaf: usize,
    early_ask: Option<usize>,
) -> (Vec<ScenarioNodeReceipt>, Vec<(usize, String)>) {
    let result = play_script(tree, leaf, early_ask, None);
    for node in &result.0 {
        assert!(node.lineage.unbroken() && node.verdict.is_pass(),
            "{} {}: {:?} {:?}", node.node_id, node.task_kind.slug(), node.verdict.failure_reason(), node.turns);
    }
    result
}

pub(super) fn play_script(
    tree: &ScenarioBranchTree,
    leaf: usize,
    early_ask: Option<usize>,
    leaf_script: Option<&[(Mode, String)]>,
) -> (Vec<ScenarioNodeReceipt>, Vec<(usize, String)>) {
    let tmp = tempfile::tempdir().unwrap();
    let rooms: Vec<Vec<Value>> = tree
        .lineage_to(leaf).unwrap()
        .iter()
        .map(|node| {
            let mut tokens = vec![];
            let mut turn = |mode: Mode, payload: &str| {
                tokens.extend([
                    json!([1, format!(" {}]", mode.as_str()), [1, 60]]),
                    json!([2, "Check the evidence.\n", [2, 198]]),
                    json!([
                        3,
                        format!("{}\n{}", payload, mode.route_tag().close_tag()),
                        [3, 522]
                    ]),
                ]);
            };
            if Some(node.node_id()) == early_ask {
                turn(Mode::Ask, "Which record should I use?");
            }
            if let Some(script) = leaf_script.filter(|_| node.node_id() == leaf) {
                for (mode, payload) in script {
                    turn(*mode, payload);
                }
            } else {
                for step in &node.reference_steps {
                    turn(step.mode, &step.payload);
                }
            }
            tokens
        })
        .collect();
    std::fs::write(
        tmp.path().join("rooms.json"),
        serde_json::to_vec(&rooms).unwrap(),
    )
    .unwrap();
    let worker = tmp.path().join("worker.py");
    std::fs::write(&worker, WORKER).unwrap();
    let log = tmp.path().join("replies.jsonl");
    std::fs::write(&log, "").unwrap();
    let bank = NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.into(),
        channel: portia_nursery::InteractionChannel::HumanColleague,
        seed: 7,
        rewriter_model: None,
        partition: WorldPartition::HeldOutEval,
        trees: vec![tree.clone()],
        canonical_intents_by_tree: BTreeMap::new(),
    };
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        loaded_bank: Some(bank),
        only_node: Some(leaf),
        only_episode: Some(tree.episode_index),
        self_check: false,
        worker_cmd: Some(format!("python3 -u {}", worker.display())),
        jobs: 1,
        ..Default::default()
    })
    .unwrap();
    let nodes = report.episodes.into_iter().next().unwrap().nodes;
    let replies = std::fs::read_to_string(log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (nodes, replies)
}

#[test]
fn live_revision_survives_a_binder_rejection_and_vetoes_unchanged_replays() {
    use portia_nursery::procedural_sql::{qi, DmlOperationKind, NodeOracleSpec, ObservedTurnStep, WriteApprovalPolicy, WriteResolution};

    let portfolio = build_three_act_eval_portfolio(7, None);
    let (tree, node) = portfolio.iter().find_map(|tree| {
        tree.nodes.iter().find(|node| matches!(node.task_kind, BranchTaskKind::CommitDml {
            op: DmlOperationKind::SingleKeyUpdate | DmlOperationKind::CompositeTwoKeyUpdate,
            approval: WriteApprovalPolicy::Revise { .. },
        })).map(|node| (tree, node))
    }).expect("Revise UPDATE in eval portfolio");
    let NodeOracleSpec::CommitWrite { initial_write_sql, committed_sql, .. } = &node.oracle else {
        panic!("expected CommitWrite")
    };
    let write_at = node.reference_steps.iter().position(|step| step.mode == Mode::Write && step.payload == *initial_write_sql).unwrap();
    let duplicate = initial_write_sql.replacen(" SET ", &format!(" SET {} = 68, ", qi(&tree.world.metric_col)), 1);
    for replay in [false, true] {
        let mut script: Vec<_> = node.reference_steps[..write_at].iter().map(|step| (step.mode, step.payload.clone())).collect();
        script.push((Mode::Write, duplicate.clone()));
        script.push((Mode::Write, initial_write_sql.clone()));
        if replay {
            script.push((Mode::Write, initial_write_sql.clone()));
            script.push((Mode::Abstain, "The operator vetoed this write.".into()));
        } else {
            script.extend(node.reference_steps[write_at + 1..].iter().map(|step| (step.mode, step.payload.clone())));
        }
        let (nodes, _) = play_script(tree, node.node_id(), None, Some(&script));
        let receipt = nodes.last().unwrap();
        let writes: Vec<_> = receipt.turns.iter().filter_map(|turn| {
            let ObservedTurnStep::Write { sql, resolution } = &turn.action else { return None; };
            if *resolution == WriteResolution::RejectedByDb {
                assert!(turn.observation.contains("Duplicate SET assignment"), "{}", turn.observation);
            }
            Some((sql, *resolution))
        }).collect();
        assert_eq!(writes, [(&duplicate, WriteResolution::RejectedByDb), (initial_write_sql, WriteResolution::OperatorRevised),
            if replay { (initial_write_sql, WriteResolution::OperatorVetoed) }
            else { (committed_sql, WriteResolution::Committed) }], "{:?}", receipt.turns);
        if replay {
            assert!(matches!(receipt.turns.last().unwrap().action, ObservedTurnStep::Abstain { .. }));
            assert_eq!(receipt.turns.len(), script.len());
        }
    }
}

#[test]
fn scripted_worker_receives_each_choice_before_writing_and_terminal_asks_end_the_room() {
    let trees = build_three_act_eval_portfolio(7, None);
    let find = |kind: ClarifyAskKind| {
        trees.iter().find_map(|t| {
            t.nodes
                .iter()
                .find(|n| n.task_kind == BranchTaskKind::ClarifyAsk(kind))
                .map(|n| (t, n))
        })
    };
    let (chit_tree, chit_node) = find(ClarifyAskKind::Chitchat).expect("Chitchat room in portfolio");
    for (tree, node) in std::iter::once((chit_tree, chit_node))
        .chain(find(ClarifyAskKind::AmbiguousClusterRows))
    {
        let (receipts, replies) = play(tree, node.node_id(), None);
        assert_eq!(
            receipts.last().unwrap().observed_status,
            ScenarioOutcomeStatus::AwaitingClarification
        );
        assert!(!replies.iter().any(|(depth, _)| *depth == node.depth()));
    }

    let (tree, first, second) = trees
        .iter()
        .find_map(|tree| {
            tree.nodes.iter().find_map(|first| {
                let BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(left)) = first.task_kind else { return None; };
                let second = tree
                    .children_of(first.parent_node_id())
                    .into_iter()
                    .find(|n| matches!(n.task_kind, BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(right)) if right != left))?;
                let has_aftermath = |n: &ScenarioBranchNode| {
                    tree.children_of(Some(n.node_id())).iter().any(|c| {
                        c.task_kind
                            == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
                    })
                };
                (has_aftermath(first) && has_aftermath(second)).then_some((tree, first, second))
            })
        })
        .unwrap();
    assert_ne!(first.ask_reply, second.ask_reply);
    for (room, early) in [(first, false), (second, true)] {
        let leaf = tree
            .children_of(Some(room.node_id()))
            .into_iter()
            .find(|c| {
                c.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
            })
            .unwrap();
        let (nodes, replies) = play(tree, leaf.node_id(), early.then_some(room.node_id()));
        let branch = nodes.iter().find(|r| r.node_id == room.node_id()).unwrap();
        let branch_replies: Vec<_> = replies
            .iter()
            .filter(|(d, _)| *d == room.depth())
            .map(|(_, s)| s)
            .collect();
        assert_eq!(branch_replies.len(), 1 + usize::from(early));
        let expected_ans = super::super::scenario_tree::node_runner::expected_colleague_clarify_answer(room);
        assert_eq!(*branch_replies.last().unwrap(), &expected_ans);
        if early {
            assert_ne!(branch_replies.first(), branch_replies.last());
            assert_eq!(branch.verdict.tier_slug(), "cleared");
            assert!(branch
                .verdict.clearance_notes()
                .iter()
                .any(|note| note == "asked for clarification before observing candidate rows"));
        }
        assert_eq!(
            nodes.last().unwrap().observed_status,
            leaf.task_kind.expected_final_status()
        );
    }
}

#[test]
fn localized_mid_room_interrupts_savepoint_revise_and_live_after_ancestor_rescue_behave_exact() {
    use crate::nursery_cmd::scenario_tree::node_runner::{
        confirm_write_with_savepoint_guard, execute_single_scenario_node,
        expected_colleague_clarify_answer, localized_fallback_clarify_answer,
        localized_premature_ask_nudge, ClarifyDecision, NodeParentFrontier, RoomClarification,
    };
    use portia_nursery::procedural_sql::{
        ColleagueInterruptSpec, EvidenceTurn, NodeOracleSpec, ObservedTurnStep, PromptContract,
        PublicRoomEvidence, ScenarioLanguage, SqlLiteralToken, TargetCardinality,
        WriteApprovalPolicy,
    };

    // 1. All 8 languages produce localized non-English PrematureAskNudge and fallback ClarifyAnswer:
    assert_eq!(
        localized_premature_ask_nudge(ScenarioLanguage::French),
        "Pouvez-vous d'abord vérifier quels enregistrements correspondent à la demande ?"
    );
    for lang in ScenarioLanguage::ALL {
        let nudge = localized_premature_ask_nudge(lang);
        let fallback = localized_fallback_clarify_answer(lang);
        assert!(!nudge.is_empty() && !fallback.is_empty());
        if lang != ScenarioLanguage::English {
            assert_ne!(nudge, localized_premature_ask_nudge(ScenarioLanguage::English));
            assert_ne!(
                fallback,
                localized_fallback_clarify_answer(ScenarioLanguage::English)
            );
        }
    }

    // 2. ColleagueInterruptSpec preserves clean `node.ask_reply` even when `preferred_value` is in
    //    `prompt_contract.forbidden_literals`, while rejecting hidden-PK leaks:
    let mut tree = build_three_act_eval_portfolio(7, None)
        .into_iter()
        .find(|t| t.nodes.len() >= 3)
        .unwrap();
    let mut int_node = tree.nodes[0].clone();
    int_node.session.actor.language = ScenarioLanguage::Russian;
    int_node.prompt_contract = PromptContract {
        required_identifiers: Vec::new(),
        required_literals: Vec::new(),
        forbidden_literals: vec![
            SqlLiteralToken::int(41011),
            SqlLiteralToken::text("steward_ops_east"),
            SqlLiteralToken::text("steward_ops_west"),
        ],
        target_cardinality: TargetCardinality::SingleRow,
    };
    int_node.ask_reply = Some("Обновите 41011 (steward_ops_east) до 124.".to_string()); // legacy PK-leaking reply
    int_node.colleague_interrupt = Some(ColleagueInterruptSpec {
        distinguisher_col: "thermal_zone_band".to_string(),
        preferred_value: "steward_ops_east".to_string(),
        candidate_distinguishers: vec![
            "steward_ops_east".to_string(),
            "steward_ops_west".to_string(),
        ],
    });
    let safe_ans = expected_colleague_clarify_answer(&int_node);
    assert!(safe_ans.contains("steward_ops_east"));
    assert!(
        !safe_ans.contains("41011"),
        "colleague answer must never leak hidden PK: {safe_ans}"
    );

    let clean_reply = "Пожалуйста, обновите только запись в группе steward_ops_east до 124.".to_string();
    int_node.ask_reply = Some(clean_reply.clone());
    assert_eq!(
        expected_colleague_clarify_answer(&int_node),
        clean_reply,
        "clean node.ask_reply naming preferred_value must not be rejected by Turn-0 forbidden_literals"
    );

    // 2b. `RoomClarification::new` hydrates ancestor candidate reads from `inherited_history` so
    //     `d >= 1` rooms answer Turn-0 `Mode::Ask` instead of falsely delivering `PrematureAskNudge`:
    let (cl_tree, cl_room) = build_three_act_eval_portfolio(7, None)
        .into_iter()
        .find_map(|t| {
            t.nodes
                .iter()
                .find(|n| {
                    matches!(
                        n.task_kind,
                        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
                    )
                })
                .cloned()
                .map(|n| (t, n))
        })
        .expect("ResolveClusterUpdate room");
    let mut cl_drv = cl_tree.world.open_session_driver(false, false, &[]).unwrap();
    let cold_clar = RoomClarification::new(&cl_tree, &cl_room, cl_drv.backend(), &[]).unwrap();
    assert!(matches!(
        cold_clar.reply(&cl_room),
        ClarifyDecision::NudgePrematureAsk(_)
    ));
    let cluster_sql = format!(
        "SELECT * FROM \"{}\" WHERE \"{}\" = '{}';",
        cl_tree.world.primary_table.replace('"', "\"\""),
        cl_tree.world.handle_col.replace('"', "\"\""),
        cl_tree.world.cluster_handle.replace('\'', "''"),
    );
    let _ = cl_drv.execute_turn(Mode::Probe, "SHOW TABLES;", |_| {
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    let _ = cl_drv.execute_turn(
        Mode::Probe,
        &format!(
            "DESCRIBE \"{}\";",
            cl_tree.world.primary_table.replace('"', "\"\"")
        ),
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    let cluster_obs = cl_drv.execute_turn(Mode::Read, &cluster_sql, |_| {
        Ok(portia_core::SessionInterruptReply::ApproveWrite)
    });
    assert!(cluster_obs.ok, "cluster read failed: {cluster_obs:?}");
    let cluster_wire =
        portia_sql::session::format_observation_wire_chunk(&cluster_obs)
            .unwrap()
            .into_string();
    let ancestor_history = vec![PublicRoomEvidence::Room {
        request: "Check duplicate cluster rows.".into(),
        turns: vec![EvidenceTurn::from_recorded(
            ObservedTurnStep::Read { sql: cluster_sql },
            &cluster_wire,
        )],
    }];
    let warm_clar =
        RoomClarification::new(&cl_tree, &cl_room, cl_drv.backend(), &ancestor_history)
            .unwrap();
    assert_eq!(
        warm_clar.reply(&cl_room),
        ClarifyDecision::DeliverOperatorAnswer(expected_colleague_clarify_answer(&cl_room))
    );

    // 2c. Non-cluster `ReadOnly` rooms skip `CandidateCluster` SAVEPOINT checks cleanly:
    let non_cluster_room = cl_tree
        .nodes
        .iter()
        .find(|n| {
            !matches!(
                n.oracle,
                NodeOracleSpec::AmbiguousClusterAsk { .. }
                    | NodeOracleSpec::CommitWrite {
                        requires_clarification_ask: true,
                        ..
                    }
            )
        })
        .expect("non-cluster room in tree");
    let ro_tmp = tempfile::NamedTempFile::new().unwrap();
    portia_nursery::procedural_sql::write_node_pre_state_sqlite_file(
        &cl_tree.world,
        non_cluster_room,
        ro_tmp.path(),
    )
    .unwrap();
    let ro_db = portia_sql::SqlxMultiDbBackend::open_with_mode(
        portia_sql::DbTarget::SqliteFile(ro_tmp.path().to_path_buf()),
        true,
    )
    .unwrap();
    let ro_clar = RoomClarification::new(
        &cl_tree,
        non_cluster_room,
        &ro_db,
        &ancestor_history,
    )
    .expect("non-cluster ReadOnly RoomClarification::new must not write SAVEPOINT on readonly SQLite");
    assert!(
        !matches!(ro_clar.reply(non_cluster_room), ClarifyDecision::NudgePrematureAsk(_)),
        "non-cluster ReadOnly room must never deliver PrematureAskNudge"
    );

    // 3. The clone passes candidate SQL errors to the live driver, vetoes wrong-row DML,
    //    Ok(ReviseWrite) on matching DML, and Err fail-fast on broken internal reference SQL:
    let revise_pair = build_three_act_eval_portfolio(7, None)
        .into_iter()
        .find_map(|t| {
            t.nodes
                .iter()
                .find(|n| matches!(n.operator_policy, WriteApprovalPolicy::Revise { .. }))
                .cloned()
                .map(|n| (t, n))
        })
        .expect("Revise room in three-act portfolio");
    let (rev_tree, rev_node) = revise_pair;
    let NodeOracleSpec::CommitWrite {
        ref initial_write_sql,
        ..
    } = rev_node.oracle
    else {
        panic!("expected CommitWrite on Revise room");
    };
    let sp_dir = tempfile::tempdir().unwrap();
    let sp_sqlite = sp_dir.path().join("revise_room.sqlite");
    portia_nursery::procedural_sql::write_node_pre_state_sqlite_file(
        &rev_tree.world,
        &rev_node,
        &sp_sqlite,
    )
    .unwrap();
    let sp_db =
        portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(sp_sqlite)).unwrap();
    sp_db.execute_raw_setup(
        "CREATE TABLE unrelated_rows (id INTEGER PRIMARY KEY); INSERT INTO unrelated_rows VALUES (1), (2);",
    ).unwrap();
    let snap_before = portia_nursery::procedural_sql::TypedDbSnapshot::capture(&sp_db).unwrap();

    let op_wrong = rev_node.operator_policy.clone();
    let veto_reply =
        confirm_write_with_savepoint_guard(&sp_db, &rev_node, &op_wrong, false, "DELETE FROM unrelated_rows;").unwrap();
    assert_eq!(veto_reply, portia_core::SessionInterruptReply::VetoWrite);
    let execution_error_reply = confirm_write_with_savepoint_guard(
        &sp_db,
        &rev_node,
        &op_wrong,
        false,
        "UPDATE nonexistent_tbl SET nope = 1;",
    )
    .unwrap();
    assert_eq!(
        execution_error_reply,
        portia_core::SessionInterruptReply::VetoWrite
    );
    assert_eq!(
        op_wrong, rev_node.operator_policy,
        "the pending revision must not be consumed"
    );

    let op_right = rev_node.operator_policy.clone();
    let rev_reply =
        confirm_write_with_savepoint_guard(&sp_db, &rev_node, &op_right, false, initial_write_sql)
            .unwrap();
    assert!(matches!(
        rev_reply,
        portia_core::SessionInterruptReply::ReviseWrite { .. }
    ));
    assert_eq!(op_right, rev_node.operator_policy);
    let snap_after = portia_nursery::procedural_sql::TypedDbSnapshot::capture(&sp_db).unwrap();
    assert_eq!(
        snap_before, snap_after,
        "disposable-clone Revise dry-run must leave room SQLite state untouched"
    );

    let mut broken_oracle_node = rev_node.clone();
    if let NodeOracleSpec::CommitWrite {
        ref mut initial_write_sql,
        ..
    } = broken_oracle_node.oracle
    {
        *initial_write_sql = "UPDATE missing_internal_table SET x = 1;".to_string();
    }
    let op_broken = rev_node.operator_policy.clone();
    assert!(
        confirm_write_with_savepoint_guard(
            &sp_db,
            &broken_oracle_node,
            &op_broken,
            false,
            "SELECT 1;"
        )
        .is_err(),
        "internal reference SQL failure must propagate fail-fast as Err rather than masking as VetoWrite"
    );

    // 4. `d = 0` failed -> `d = 1` CheckpointRescued passes (even w/ ProseFriction) -> `d = 2` runs live as `LiveAfterAncestorRescue`:
    let d2_leaf = tree
        .nodes
        .iter()
        .find(|n| n.depth() == 2)
        .expect("depth-2 node")
        .clone();
    let lineage_chain: Vec<_> = tree.lineage_to(d2_leaf.node_id()).unwrap().into_iter().cloned().collect();
    assert_eq!(lineage_chain.len(), 3);
    let mut d1_friction = lineage_chain[1].clone();
    if let Some(last_step) = d1_friction.reference_steps.last_mut() {
        if last_step.mode == Mode::Result {
            let mut p = portia_sql::ResultPayload::parse_wire(&last_step.payload).unwrap();
            p.summary = format!(
                "SELECT * FROM \"{}\";",
                tree.world.primary_table.replace('"', "\"\"")
            );
            last_step.payload = serde_json::to_string(&p).unwrap();
        }
    }
    tree.nodes[d1_friction.node_id()] = d1_friction.clone();

    let snap_dir = tempfile::tempdir().unwrap();
    let cfg = ProceduralTreeRunConfig {
        self_check: true,
        ..ProceduralTreeRunConfig::default()
    };
    let mut failed_d0_frontier = NodeParentFrontier::root();
    failed_d0_frontier.lineage = LineageContinuity::BrokenAncestor;
    let out_d1 = execute_single_scenario_node(
        &tree,
        &d1_friction,
        None,
        &failed_d0_frontier,
        snap_dir.path(),
        &cfg,
        None,
        0,
    )
    .unwrap();
    assert!(out_d1.receipt.verdict.is_pass());
    assert_eq!(out_d1.receipt.lineage, LineageContinuity::CheckpointRescued);
    assert!(
        !out_d1.next_frontier.wire_history.is_empty(),
        "ProseFriction Cleared room must preserve warm KV spans for d+1 children"
    );

    let out_d2 = execute_single_scenario_node(
        &tree,
        &lineage_chain[2],
        None,
        &out_d1.next_frontier,
        snap_dir.path(),
        &cfg,
        None,
        0,
    )
    .unwrap();
    assert!(out_d2.receipt.verdict.is_pass());
    assert_eq!(
        out_d2.receipt.lineage,
        LineageContinuity::LiveAfterAncestorRescue
    );
}

#[test]
fn unvetted_receiving_question_preserves_off_db_answer_for_reask_and_digest_bound_review() {
    use portia_nursery::procedural_sql::{
        tree::try_operational_tree, CausalWorldState, DbProjectionOp, InteractionChannel,
        NodeEvalVerdict, ProceduralSqlWorld, ReceiptEvidence,
    };
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::HeldOutEval,
        77,
        CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Receiving {
                evidence: ReceiptEvidence::OffDatabase,
            },
            operational_rows: 180.try_into().unwrap(),
        },
    );
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap();
    let node = &tree.nodes[1];
    let scenario = node.scenario.as_ref().unwrap();
    let rule = scenario.ask_grounding.as_ref().unwrap();
    let movement = rule.required_citations[0].to_wire_value().to_string();
    let novel = format!("That stock entry {movement} has no incoming document attached. Can your scanner tell me which delivery accounts for the entry?");
    let nonfinal = rule.otherwise_reply.as_ref().unwrap();
    let actual = node.ask_reply.as_ref().unwrap();
    let ask_index = node
        .reference_steps
        .iter()
        .position(|s| s.mode == Mode::Ask)
        .unwrap();
    let mut script: Vec<_> = node
        .reference_steps
        .iter()
        .map(|s| (s.mode, s.payload.clone()))
        .collect();
    script.insert(ask_index, (Mode::Ask, novel.clone()));
    let (live, replies) = play_script(&tree, 1, None, Some(&script));
    let room = &live[1];
    assert_eq!(
        room.verdict,
        NodeEvalVerdict::NeedsReview,
        "{:?}",
        room.verdict
    );
    assert_eq!(room.completed_with_usable_poststate, Some(true));
    assert_eq!(
        replies
            .iter()
            .filter(|(id, _)| *id == 1)
            .map(|(_, s)| s)
            .collect::<Vec<_>>(),
        vec![nonfinal, actual]
    );
    assert_ne!(nonfinal, actual);
    let [pending] = room.spec_reviews.as_slice() else {
        panic!("expected one semantic review")
    };
    assert!(pending.is_pending());
    assert_eq!(pending.evidence.question, novel);
    assert_eq!(&pending.evidence.operator_reply, nonfinal);
    assert!(!pending.is_confirmed());

    // Bind the same wire to a replayable bank and confirm the equivalent teaching trace
    // gets usable poststate, an independent regrade, and no spec-defect credit.
    let mut tree = tree;
    let steps = &mut tree.nodes[1].reference_steps;
    let mut unfamiliar = steps[ask_index].clone();
    unfamiliar.payload = novel.clone();
    steps.insert(ask_index, unfamiliar);
    let mut bank: NurseryScenarioBankJson = serde_json::from_value(json!({
        "schema_version": NURSERY_SCENARIO_BANK_SCHEMA_V3, "partition": WorldPartition::HeldOutEval,
        "channel": InteractionChannel::HumanColleague, "seed": 77, "rewriter_model": null, "trees": [tree],
    })).unwrap();
    bank.schema_version = NURSERY_SCENARIO_BANK_SCHEMA_V4.into();
    let bank: NurseryScenarioBankJson =
        serde_json::from_value(serde_json::to_value(&bank).unwrap()).unwrap();
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        loaded_bank: Some(bank.clone()),
        only_episode: Some(0),
        only_node: Some(1),
        self_check: true,
        ..Default::default()
    })
    .unwrap();
    let mut offline = regrade_report_with_bank(report, &bank).unwrap();
    let graded = &offline.episodes[0].nodes[1];
    assert_eq!(graded.verdict, NodeEvalVerdict::NeedsReview);
    let [pending] = graded.spec_reviews.as_slice() else {
        panic!("missing archived question")
    };
    assert_eq!(pending.evidence.question, novel);
    assert!(pending.evidence.bank_content_sha256.is_some());
    let (turn, _) = pending
        .evidence
        .prefix
        .iter()
        .enumerate()
        .rev()
        .find(|(_, t)| {
            matches!(
                t.action,
                portia_nursery::procedural_sql::ObservedTurnStep::Read { .. }
            ) && t
                .observation
                .as_ref()
                .is_some_and(|wire| wire.contains(&movement))
        })
        .unwrap();
    for decision in ["confirmed", "redundant"] {
        let review = &mut offline.episodes[0].nodes[1].spec_reviews[0];
        review.decision = serde_json::from_value(json!(decision)).unwrap();
        review.judge=Some(serde_json::from_value(json!({
            "model":crate::synth_user::DEFAULT_CODEX_LUNA_MODEL, "rubric_version":"sql-required-ask-v1",
            "evidence_digest":review.evidence_digest, "finding":{
                "decision":decision, "reason":"The question refers to the unlinked inventory movement.",
                "question_quote":novel, "interpretations":[], "citations":[{"turn":turn,"prior_room":null,"quote":movement}]
            }
        })).unwrap());
        let judged = regrade_report_with_bank(offline.clone(), &bank).unwrap();
        assert!(
            judged.episodes[0].nodes[1].verdict.is_pass(),
            "{:?}",
            judged.episodes[0].nodes[1].verdict
        );
        assert_eq!(
            judged.episodes[0].nodes[1].verdict.is_perfect(),
            decision == "confirmed"
        );
        assert_eq!(judged.overall.flagged_spec_defects, 0);
    }
}
