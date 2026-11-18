//! Script the worker's decisions and let the real relay, SQLite driver, and runner handle each turn.
use crate::nursery_cmd::scenario_tree::*;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    build_three_act_eval_portfolio, BranchTaskKind, ClarifyAskKind, ScenarioBranchNode,
    ScenarioBranchTree, ScenarioOutcomeStatus, TwinChoice, WarmFollowupKind, WorldPartition,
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
    if op == "reset_session":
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
            observation = json.loads(wire[start + len("<tool_response>"):end].strip())
            if "clarification" in observation:
                with (root / "replies.jsonl").open("a") as stream:
                    print(json.dumps([room, observation["clarification"]]), file=stream)
    print(json.dumps(response), flush=True)
"#;

fn play(
    tree: &ScenarioBranchTree,
    leaf: usize,
    early_ask: Option<usize>,
) -> (Vec<ScenarioNodeReceipt>, Vec<(usize, String)>) {
    let tmp = tempfile::tempdir().unwrap();
    let rooms: Vec<Vec<Value>> = tree
        .lineage_to(leaf)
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
            for step in &node.reference_steps {
                turn(step.mode, &step.payload);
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
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.into(),
        seed: 7,
        rewriter_model: None,
        partition: WorldPartition::HeldOutEval,
        trees: vec![tree.clone()],
        canonical_intents_by_tree: BTreeMap::new(),
    };
    let report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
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
    for n in &nodes {
        assert!(
            n.lineage.unbroken() && n.verdict.is_pass(),
            "{} {}: {:?} {:?}",
            n.node_id,
            n.task_kind.slug(),
            n.verdict.failure_reason(),
            n.turns
        );
    }
    let replies = std::fs::read_to_string(log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (nodes, replies)
}

#[test]
fn scripted_worker_receives_each_choice_before_writing_and_terminal_asks_end_the_room() {
    let trees = build_three_act_eval_portfolio(7, None);
    let find = |kind: ClarifyAskKind| {
        trees
            .iter()
            .find_map(|t| {
                t.nodes
                    .iter()
                    .find(|n| n.task_kind == BranchTaskKind::ClarifyAsk(kind))
                    .map(|n| (t, n))
            })
            .unwrap()
    };
    for kind in [ClarifyAskKind::Chitchat, ClarifyAskKind::AmbiguousTwinRows] {
        let (tree, node) = find(kind);
        let (receipts, replies) = play(tree, node.node_id(), None);
        assert_eq!(
            receipts.last().unwrap().observed_status,
            ScenarioOutcomeStatus::AwaitingClarification
        );
        assert!(!replies.iter().any(|(depth, _)| *depth == node.depth()));
    }

    let target =
        |choice| BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinResolveUpdate(choice));
    let (tree, first, second) = trees
        .iter()
        .find_map(|tree| {
            tree.nodes.iter().find_map(|first| {
                if first.task_kind != target(TwinChoice::First) {
                    return None;
                }
                let second = tree
                    .children_of(first.parent_node_id())
                    .into_iter()
                    .find(|n| n.task_kind == target(TwinChoice::Second))?;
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
        assert_eq!(
            Some(*branch_replies.last().unwrap()),
            room.ask_reply.as_ref()
        );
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
