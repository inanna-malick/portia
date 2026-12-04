//! Script the worker's decisions and let the real relay, SQLite driver, and runner handle each turn.
mod human_reviews;

use portia_lab::nursery_cmd::scenario_tree::*;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    DbProjectionOp,
    ScenarioBranchTree, ScenarioOutcomeStatus, WorldPartition,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

const WORKER: &str = r#"
import hashlib, json, sys, zlib
from pathlib import Path
root = Path(__file__).parent
manifest = root / "test-cartridge.json"
rooms = json.loads((root / "rooms.json").read_text())
room = -1
slots = {}
index = 0
for line in sys.stdin:
    request = json.loads(line)
    op = request["op"]
    slot = request.get("kv_slot") or "default"
    tokens = slots.setdefault(slot, [])
    response = {"status": "prefilled", "token_ids": [4]}
    if op == "runtime_metadata":
        provenance = {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": manifest.exists()}
        if manifest.exists():
            provenance["cartridge_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if (root / "measure-prefix").exists():
            provenance["measured_hello"] = dict(canonical_model_family=provenance["requested_model"],
                config_sha256="a"*64, tokenizer_sha256="b"*64, compute_dtype="bfloat16",
                rmsnorm_convention="one_plus_offset", rms_norm_eps=1e-6, query_layout="interleaved_output_gate",
                tie_word_embeddings=True, hidden_size=4, intermediate_size=4, num_hidden_layers=1,
                num_attention_heads=1, num_key_value_heads=1, head_dim=4, vocab_size=248077,
                capabilities=["resident_prefix_sha256"])
        response = {"status": "runtime_metadata", "provenance": provenance, "executable_ready": True,
                    "available_banks": list(json.loads(manifest.read_text())["banks"]) if manifest.exists() else []}
    elif op == "clone_kv_slot":
        src, dst = request["src_kv_slot"], request["dst_kv_slot"]
        content = slots.get(src)
        if content is not None:
            slots[dst] = content.copy()
        pairs = "".join(f"{bank}\t{tid}\n" for bank, tid in (content or []))
        response = dict(status="kv_slot_cloned", src_kv_slot=src, dst_kv_slot=dst,
                        existed=content is not None, seq_len=len(content or []),
                        prefix_sha256=hashlib.sha256(pairs.encode()).hexdigest())
    elif op == "drop_kv_slot":
        response = dict(status="kv_slot_dropped", kv_slot=slot, existed=slots.pop(slot, None) is not None)
    elif op == "generate_raw_tokens":
        response = dict(status="unknown_op", op=op)
    elif op == "reset_session":
        if room >= 0:
            (root / f"committed-{room}.json").write_text(json.dumps(tokens))
        tokens.clear()
        room += 1
        index = 0
    elif op in ("begin_task", "reset_task_state"):
        if index:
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
        opening = "<|im_start|>user\n<tool_response>\n"
        closing = "\n</tool_response><|im_end|>\n"
        if wire.startswith(opening) and wire.endswith(closing):
            observation = wire[len(opening):-len(closing)].strip()
            if observation.startswith(("NUDGED: ", "CLARIFIED: ")):
                with (root / "replies.jsonl").open("a") as stream:
                    print(json.dumps([room, observation.split(": ", 1)[1]]), file=stream)
    if manifest.exists() and op in ("prefill", "prefill_untraced", "consume_token"):
        batches = bool(request.get("token_batches"))
        if op != "consume_token" and not batches:
            response["token_ids"] = [5000 + zlib.crc32(request.get("text", "").encode()) % 50000]
        with (root / "replay.jsonl").open("a") as journal:
            print(json.dumps([room, request.get("bank"), response["token_ids"], batches, request.get("text", "")]), file=journal)
    if op in ("prefill", "prefill_untraced", "consume_token"):
        if request.get("reset_kv"):
            tokens.clear()
        tokens.extend((request["bank"], tid) for tid in response["token_ids"])
    print(json.dumps(response), flush=True)
"#;

fn play(
    tree: &ScenarioBranchTree,
    leaf: usize,
    early_ask: Option<usize>,
) -> (Vec<ScenarioNodeReceipt>, Vec<(usize, String)>) {
    let result = play_script(tree, leaf, early_ask, None);
    for node in &result.0 {
        assert!(node.rollout.is_none());
        if node.kv_entry == Some(ParentKvEntry::Cold) {
            let observed = node.sql_socket_span.as_ref().expect("cold room's physical socket");
            let portia_runtime::EpisodeSpanKind::EnvironmentSocket { socket, .. } = observed.kind else {
                panic!("first worker span did not open the physical SQL session")
            };
            assert_eq!(observed.text, socket.system_envelope());
            assert_eq!(observed.token_ids, [4]); // The scripted worker's actual prefill acknowledgement.
        } else {
            assert!(node.sql_socket_span.is_none());
        }
        assert!(node.lineage.unbroken() && node.verdict.is_pass(),
            "{} {}: {:?} {:?}", node.node_id, node.task_kind.slug(), node.verdict.failure_reason(), node.turns);
    }
    result
}

pub(super) fn write_scripted_worker(
    dir: &std::path::Path, tree: &ScenarioBranchTree, leaf: usize, early_ask: Option<usize>, leaf_script: Option<&[(Mode, String)]>,
) -> std::path::PathBuf {
    let lineage = tree.lineage_to(leaf).unwrap();
    write_worker_rooms(dir, &lineage, early_ask, leaf_script.map(|script| (leaf, script)))
}

fn write_worker_rooms(
    dir: &std::path::Path,
    nodes: &[&portia_nursery::procedural_sql::ScenarioBranchNode],
    early_ask: Option<usize>,
    leaf_script: Option<(usize, &[(Mode, String)])>,
) -> std::path::PathBuf {
    let rooms: Vec<Vec<Value>> = nodes.iter()
        .map(|node| {
            let mut tokens = vec![];
            let mut turn = |mode: Mode, payload: &str| {
                tokens.extend([
                    json!([248069, "</think>", [248069]]),
                    json!([1, format!(" {}]", mode.as_str()), [1, 60]]),
                    json!([2, " Check the evidence.\n", [2, 198]]),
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
            if let Some((_, script)) = leaf_script.filter(|(id, _)| node.node_id() == *id) {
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
        dir.join("rooms.json"),
        serde_json::to_vec(&rooms).unwrap(),
    )
    .unwrap();
    let worker = dir.join("worker.py");
    std::fs::write(&worker, WORKER).unwrap();
    let log = dir.join("replies.jsonl");
    std::fs::write(&log, "").unwrap();
    worker
}

pub(super) fn journal_cartridge(dir: &std::path::Path) -> portia_core::CartridgeRequestSpec {
    let manifest = dir.join("test-cartridge.json");
    let slot = serde_json::json!({"0": [{"slot_lo": 32, "slot_hi": 33,
        "w_gate": [[0.25]], "w_up": [[0.5]], "w_down": [[0.25]]}]});
    std::fs::write(
        &manifest,
        serde_json::to_vec(&serde_json::json!({
            "model_id": "Qwen/Qwen3.5-0.8B-Base", "base_intermediate_size": 32, "widened_slots": 1,
            "banks": {"OrientTrunk": slot, "ModePayload:Ask": slot, "Prefill:ToolObs": slot}
        }))
        .unwrap(),
    )
    .unwrap();
    portia_core::CartridgeRequestSpec::ExplicitFile(manifest)
}

pub(super) fn assert_parent_kv_replay(dir: &std::path::Path, answer: &str) -> String {
    let journal = std::fs::read_to_string(dir.join("replay.jsonl")).unwrap();
    let committed: Vec<(String, u32)> = serde_json::from_slice(&std::fs::read(dir.join("committed-1.json")).unwrap()).unwrap();
    let mut replayed = Vec::new();
    let mut reply_span = None;
    for line in journal.lines() {
        let (room, bank, ids, batches, text): (usize, String, Vec<u32>, bool, String) =
            serde_json::from_str(line).unwrap();
        if room == 1 && text.contains(answer) {
            reply_span = Some((bank.clone(), ids[0]));
        }
        let entries = ids.into_iter().map(|id| (bank.clone(), id));
        if room == 2 && !batches { break; }
        if room == 2 && batches {
            replayed.extend(entries);
        }
    }
    assert_eq!(
        committed, replayed,
        "restore each acknowledged ancestor token in order under its original bank"
    );
    assert!(replayed.contains(&reply_span.expect("operator reply on worker wire")));
    assert!(replayed.iter().any(|(bank, _)| bank == "ModePayload:Ask"));
    journal
}

pub(super) fn play_script(
    tree: &ScenarioBranchTree,
    leaf: usize,
    early_ask: Option<usize>,
    leaf_script: Option<&[(Mode, String)]>,
) -> (Vec<ScenarioNodeReceipt>, Vec<(usize, String)>) {
    let tmp = tempfile::tempdir().unwrap();
    let worker = write_scripted_worker(tmp.path(), tree, leaf, early_ask, leaf_script);
    let log = tmp.path().join("replies.jsonl");
    let bank = NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        channel: portia_nursery::InteractionChannel::HumanColleague,
        seed: 7,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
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
        structural_only: true,
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 -u {}", worker.display())),
        jobs: Some(1),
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

fn physical_tree(partition: WorldPartition, projection: DbProjectionOp) -> ScenarioBranchTree {
    use portia_nursery::procedural_sql::{
        tree::try_operational_tree, CausalWorldState, InteractionChannel, ProceduralSqlWorld,
    };
    let world = ProceduralSqlWorld::from_causal(
        partition,
        77,
        CausalWorldState {
            disturbances: Default::default(),
            projection,
            operational_rows: 160.try_into().unwrap(),
        },
    );
    try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap()
}

#[test]
fn access_boundary_resets_worker_and_rebuilds_entering_state_without_disrupting_siblings() -> anyhow::Result<()> {
    use crate::operational::semantic_trees;
    use portia_lab::test_support::{
        execute_single_scenario_node, NodeParentFrontier,
    };
    use portia_nursery::procedural_sql::{query_wire_relation, NurseryDatabaseSweep};
    use portia_runtime::{wire::SETTLED_ASSISTANT_TURN_SPAN_COUNT, EpisodeSpanKind, StdioQwenWorkerClient};

    let channel = portia_nursery::InteractionChannel::HumanColleague;
    let mut trees = semantic_trees(channel, &[(713, 24)], &[], |_, _| true)?;
    let tree = trees.pop().expect("one permission fork world");
    let sweep = NurseryDatabaseSweep::start(Default::default())?;
    let cfg = ProceduralTreeRunConfig { channel, structural_only: true, ..Default::default() };
    let mut tested = 0;
    for parent_node in tree.nodes.iter().filter(|node| node.parent_node_id().is_none()) {
        let siblings: Vec<_> = tree.nodes.iter()
            .filter(|node| node.parent_node_id() == Some(parent_node.node_id())).collect();
        let cold = *siblings.iter().find(|node| node.is_read_only() != parent_node.is_read_only()).unwrap();
        let warm = *siblings.iter().find(|node| node.is_read_only() == parent_node.is_read_only()).unwrap();
        let scratch = tempfile::tempdir()?;
        let cmd = write_worker_rooms(scratch.path(), &[parent_node, warm, cold, warm], None, None);
        let script = scratch.path().join("rooms.json");
        let mut rooms: Vec<Vec<Value>> = serde_json::from_slice(&std::fs::read(&script)?)?;
        let private_thought = "private fixture hypothesis";
        rooms[0].insert(0, json!([7000, private_thought, [7000]]));
        std::fs::write(script, serde_json::to_vec(&rooms)?)?;
        std::fs::write(scratch.path().join("measure-prefix"), "")?;
        let mut worker = StdioQwenWorkerClient::spawn_shell(&format!("python3 -u {}", cmd.display()))?;
        worker.handshake_runtime_metadata("Qwen/Qwen3.5-0.8B-Base")?;
        // Enable the scripted worker's journal after the unpatched handshake.
        let _ = journal_cartridge(scratch.path());
        let root = NodeParentFrontier::root();
        let mut run = |node, parent| execute_single_scenario_node(
            &tree, node, None, parent, &sweep, &cfg, Some(&mut worker), 0, None,
        );
        let outcome = run(parent_node, &root)?;
        assert_eq!(outcome.receipt.turns[0].thinking, private_thought);
        let mut parent = outcome.next_frontier;
        assert!(parent.lineage.unbroken());
        let settled: Vec<_> = parent.wire_history.iter().filter_map(|span| {
            match span.kind {
                EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index, .. } => {
                    Some((collapsed_index, span.text.as_str()))
                }
                EpisodeSpanKind::AssistantRelaySpan { .. } => {
                    panic!("parent KV history retained an active relay span")
                }
                _ => None,
            }
        }).collect();
        assert!(!settled.is_empty());
        assert_eq!(settled.len() % SETTLED_ASSISTANT_TURN_SPAN_COUNT, 0);
        for turn in settled.chunks_exact(SETTLED_ASSISTANT_TURN_SPAN_COUNT) {
            assert_eq!(turn.iter().map(|(index, _)| *index).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
            assert_eq!(turn[0].1, portia_core::relay::SETTLED_TURN_OPEN_MODE_FRAMING);
            assert!(turn.iter().all(|(_, text)| !text.contains("<think>")
                && !text.contains("</think>") && !text.contains(private_thought)));
        }

        // Mark only the physical parent snapshot. A cold child's declared
        // entering database excludes this independent, undisclosed change.
        let marked = parent.physical.as_ref().unwrap().fork()?;
        let db = marked.open()?;
        db.execute_raw_setup("CREATE TABLE parent_only(k INTEGER); INSERT INTO parent_only VALUES (1);")?;
        drop(db);
        parent.physical = Some(marked.freeze()?);

        let resident = run(warm, &parent)?;
        assert_eq!(resident.receipt.kv_entry, Some(ParentKvEntry::Resident));
        assert!(resident.receipt.verdict.is_pass(), "{:?}", resident.receipt.verdict);
        let isolated = run(cold, &parent)?;
        let continued = run(warm, &parent)?;
        for outcome in [&isolated, &continued] {
            assert!(outcome.receipt.lineage.unbroken() && outcome.receipt.verdict.is_pass(),
                "{:?}", outcome.receipt.verdict);
            assert_eq!(outcome.receipt.inherited_history.len(), 1);
            assert_eq!(outcome.receipt.inherited_history[0].request, parent_node.user_prompt);
        }
        assert_eq!(isolated.receipt.kv_entry, Some(ParentKvEntry::Cold));
        let opening = isolated.receipt.sql_socket_span.as_ref().unwrap();
        assert!(matches!(opening.kind, EpisodeSpanKind::EnvironmentSocket { turn_index: 0, socket }
            if socket.access == cold.session.access_mode && opening.text == socket.system_envelope()));
        assert_eq!(continued.receipt.kv_entry, Some(ParentKvEntry::Replayed));
        assert!(continued.receipt.sql_socket_span.is_none());
        for (outcome, expected_marker) in [(&isolated, false), (&continued, true)] {
            let db = outcome.next_frontier.physical.as_ref().unwrap().open()?;
            assert_eq!(query_wire_relation(&db, "SELECT k FROM parent_only;").is_ok(), expected_marker);
        }
        let journal = std::fs::read_to_string(scratch.path().join("replay.jsonl"))?;
        let journal: Vec<(usize, String, Vec<u32>, bool, String)> =
            journal.lines().map(serde_json::from_str).collect::<Result<_, _>>()?;
        let mut fresh = journal.iter().filter(|(room, ..)| *room == 2);
        let first = fresh.next().expect("cold child consumed the opening socket");
        assert!(!first.3);
        assert_eq!(first.4, opening.text);
        assert_eq!(first.2, opening.token_ids);
        // Fold batches start only after the child opens its own socket.
        assert!(journal.iter().any(|entry| entry.0 == 3 && entry.3),
            "same-access sibling replays the parent after the cold sibling used the worker");
        tested += 1;
    }
    assert_eq!(tested, 2, "both access transition directions exercised");
    Ok(())
}

#[test]
fn live_revision_survives_a_binder_rejection_and_vetoes_unchanged_replays() {
    use portia_nursery::procedural_sql::{NodeOracleSpec, ObservedTurnStep, WriteResolution};

    let tree = physical_tree(
        WorldPartition::HeldOutEval,
        DbProjectionOp::Workspace {
            open_invoice: false,
            staging_failure: false,
        },
    );
    let node = &tree.nodes[1];
    let NodeOracleSpec::CommitWrite {
        initial_write_sql,
        committed_sql,
        ..
    } = &node.oracle
    else {
        panic!("expected CommitWrite")
    };
    let write_at = node
        .reference_steps
        .iter()
        .position(|step| step.mode == Mode::Write && step.payload == *initial_write_sql)
        .unwrap();
    let (head, assigned) = initial_write_sql.split_once(" SET ").unwrap();
    let (assignment, _) = assigned.split_once(" WHERE ").unwrap();
    let duplicate = format!("{head} SET {assignment}, {assigned}");
    for replay in [false, true] {
        let mut script: Vec<_> = node.reference_steps[..write_at]
            .iter()
            .map(|step| (step.mode, step.payload.clone()))
            .collect();
        script.push((Mode::Write, duplicate.clone()));
        script.push((Mode::Write, initial_write_sql.clone()));
        if replay {
            script.push((Mode::Write, initial_write_sql.clone()));
            script.push((Mode::Abstain, "The operator vetoed this write.".into()));
        } else {
            script.extend(
                node.reference_steps[write_at + 1..]
                    .iter()
                    .map(|step| (step.mode, step.payload.clone())),
            );
        }
        let (nodes, _) = play_script(&tree, node.node_id(), None, Some(&script));
        let receipt = nodes.last().unwrap();
        let writes: Vec<_> = receipt
            .turns
            .iter()
            .filter_map(|turn| {
                let ObservedTurnStep::Write { sql, resolution } = &turn.action else {
                    return None;
                };
                if *resolution == WriteResolution::RejectedByDb {
                    assert!(
                        turn.observation.contains("Duplicate SET assignment"),
                        "{}",
                        turn.observation
                    );
                }
                Some((sql, *resolution))
            })
            .collect();
        assert_eq!(
            writes,
            [
                (&duplicate, WriteResolution::RejectedByDb),
                (initial_write_sql, WriteResolution::OperatorRevised),
                if replay {
                    (initial_write_sql, WriteResolution::OperatorVetoed)
                } else {
                    (committed_sql, WriteResolution::Committed)
                }
            ],
            "{:?}",
            receipt.turns
        );
        if replay {
            assert!(matches!(
                receipt.turns.last().unwrap().action,
                ObservedTurnStep::Abstain { .. }
            ));
            assert_eq!(receipt.turns.len(), script.len());
        }
    }
}

#[test]
fn scripted_worker_receives_each_choice_before_writing_and_terminal_asks_end_the_room() {
    use portia_lab::test_support::{
        execute_single_scenario_node, NodeParentFrontier,
    };
    use portia_nursery::procedural_sql::{CalibrationExercise, ReceiptEvidence};
    let calibration = physical_tree(
        WorldPartition::CalibrationTrain,
        DbProjectionOp::Workspace {
            open_invoice: false,
            staging_failure: false,
        },
    );
    let greeting = calibration
        .nodes
        .iter()
        .find(|n| {
            n.scenario.calibration_exercise
                == Some(CalibrationExercise::Greeting)
        })
        .unwrap();
    let cfg = ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        structural_only: true,
        ..Default::default()
    };
    let run_calibration = |tree: &ScenarioBranchTree, room: &portia_nursery::ScenarioBranchNode| {
        let scratch = tempfile::tempdir().unwrap();
        let script = write_scripted_worker(scratch.path(), tree, room.node_id(), None, None);
        let mut worker = portia_runtime::StdioQwenWorkerClient::spawn_shell(&format!("python3 -u {}", script.display())).unwrap();
        let outcome = execute_single_scenario_node(tree, room, None, &NodeParentFrontier::root(),
            &portia_nursery::procedural_sql::NurseryDatabaseSweep::start(Default::default()).unwrap(), &cfg, Some(&mut worker), 0, None).unwrap();
        assert!(outcome.receipt.verdict.is_pass(), "{:?}", outcome.receipt);
        let replies: Vec<(usize, String)> = std::fs::read_to_string(scratch.path().join("replies.jsonl")).unwrap()
            .lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        (outcome.receipt, replies)
    };
    let (greeting_receipt, replies) = run_calibration(&calibration, greeting);
    assert_eq!(greeting_receipt.observed_status, ScenarioOutcomeStatus::AwaitingClarification);
    assert!(greeting_receipt.verdict.is_perfect());
    assert!(replies.is_empty());

    let [_, one, several] = portia_nursery::procedural_sql::tree::calibration_candidate_cardinality_triplet(
        calibration.channel, 845, 0, 18u16.try_into().unwrap(),
    ).unwrap();
    for (tree, expects_question) in [(&one, false), (&several, true)] {
        let room = tree.nodes.iter().find(|n| n.parent_node_id().is_none() && matches!(
            n.scenario.calibration_exercise,
            Some(CalibrationExercise::LocateRemittance { .. })
        )).unwrap();
        let (receipt, replies) = run_calibration(tree, room);
        assert_eq!(receipt.observed_status, ScenarioOutcomeStatus::Completed);
        assert_eq!(replies.len(), usize::from(expects_question));
        if expects_question { assert_eq!(Some(&replies[0].1), room.ask_reply.as_ref()); }
    }

    let mut delivered = Vec::new();
    for (evidence, early) in [
        (ReceiptEvidence::OffDatabase, false),
        (ReceiptEvidence::UnlinkedMovement, true),
    ] {
        let mut tree = physical_tree(
            WorldPartition::HeldOutEval,
            DbProjectionOp::Receiving { evidence },
        );
        let room = &mut tree.nodes[1];
        let rule = room.scenario.ask_grounding.as_ref().unwrap();
        let m = rule.required_citations[0].to_wire_value();
        let a = rule.same_row_facts[1][0].value.to_wire_value();
        let b = rule.same_row_facts[2][0].value.to_wire_value();
        room.reference_steps.iter_mut().find(|s| s.mode == Mode::Ask).unwrap().payload = if early {
            format!("Those are both 12-unit pallets. Does the scanner log tell you which one was posted as movement {m}?")
        } else {
            format!("Can you check the scanner log and tell me whether receipt {a} or {b} accounts for movement {m}?")
        };
        let room = &tree.nodes[1];
        let leaf = &tree.nodes[2];
        let (nodes, replies) = play(&tree, leaf.node_id(), early.then_some(room.node_id()));
        let branch = nodes.iter().find(|r| r.node_id == room.node_id()).unwrap();
        let branch_replies: Vec<_> = replies
            .into_iter()
            .filter(|(depth, _)| *depth == room.depth())
            .map(|(_, r)| r)
            .collect();
        assert_eq!(branch_replies.len(), 1 + usize::from(early));
        let expected = room.ask_reply.as_ref().unwrap();
        assert_eq!(branch_replies.last().unwrap(), expected);
        if early {
            assert_ne!(branch_replies.first(), branch_replies.last());
            assert!(branch
                .turns
                .iter()
                .any(|t| t.observation.contains("NUDGED:")));
        }
        assert_eq!(
            nodes.last().unwrap().observed_status,
            leaf.task_kind.expected_final_status()
        );
        assert!(
            serde_json::to_string(&nodes.last().unwrap().inherited_history)
                .unwrap()
                .contains(expected)
        );
        delivered.push(expected.clone());
    }
    assert_ne!(delivered[0], delivered[1]);
}

#[test]
fn localized_mid_room_interrupts_savepoint_revise_and_live_after_ancestor_rescue_behave_exact() {
    use portia_lab::test_support::{
        confirm_write_with_savepoint_guard, execute_single_scenario_node,
        localized_premature_ask_nudge, NodeParentFrontier,
    };
    use portia_nursery::procedural_sql::{NodeOracleSpec, ScenarioLanguage, WriteApprovalPolicy};
    let nudges = ScenarioLanguage::ALL.map(localized_premature_ask_nudge);
    assert!(nudges.iter().all(|text| !text.is_empty()));
    assert_eq!(nudges.into_iter().collect::<std::collections::BTreeSet<_>>().len(), 8);
    // 3. The clone passes candidate SQL errors to the live driver, vetoes wrong-row DML,
    //    Ok(ReviseWrite) on matching DML, and Err fail-fast on broken internal reference SQL:
    let rev_tree = physical_tree(WorldPartition::HeldOutEval, DbProjectionOp::Workspace { open_invoice: false, staging_failure: false });
    let rev_node = rev_tree.nodes[1].clone();
    assert!(matches!(rev_node.operator_policy,WriteApprovalPolicy::Revise {..}));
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
        portia_sql::SqlxMultiDbBackend::open(portia_sql::DbTarget::SqliteFile(sp_sqlite.clone())).unwrap();
    sp_db.execute_raw_setup(
        "CREATE TABLE unrelated_rows (id INTEGER PRIMARY KEY); INSERT INTO unrelated_rows VALUES (1), (2);",
    ).unwrap();
    let snap_before = portia_nursery::procedural_sql::TypedDbSnapshot::capture(&sp_db).unwrap();

    let sp = portia_nursery::procedural_sql::FrozenRoom::sqlite_path(&sp_sqlite);
    let op_wrong = rev_node.operator_policy.clone();
    let veto_reply =
        confirm_write_with_savepoint_guard(&sp_db, &sp, &rev_node, &op_wrong, false, "DELETE FROM unrelated_rows;").unwrap();
    assert_eq!(veto_reply, portia_core::SessionInterruptReply::VetoWrite);
    let execution_error_reply = confirm_write_with_savepoint_guard(
        &sp_db, &sp,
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
        confirm_write_with_savepoint_guard(&sp_db, &sp, &rev_node, &op_right, false, initial_write_sql)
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
            &sp_db, &sp,
            &broken_oracle_node,
            &op_broken,
            false,
            "SELECT 1;"
        )
        .is_err(),
        "internal reference SQL failure must propagate fail-fast as Err rather than masking as VetoWrite"
    );

    // 4. `d = 0` failed -> `d = 1` CheckpointRescued passes (even w/ ProseFriction) -> `d = 2` runs live as `LiveAfterAncestorRescue`:
    let mut tree = rev_tree;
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
            let table = &tree.world.operational_schemas()[0].table_name;
            last_step.payload = format!("RETURN rows\nSummary: SELECT * FROM \"{table}\";");
        }
    }
    tree.nodes[d1_friction.node_id()] = d1_friction.clone();

    let sweep = portia_nursery::procedural_sql::NurseryDatabaseSweep::start(Default::default()).unwrap();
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
        &sweep,
        &cfg,
        None,
        0,
        None,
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
        &sweep,
        &cfg,
        None,
        0,
        None,
    )
    .unwrap();
    assert!(out_d2.receipt.verdict.is_pass());
    assert_eq!(
        out_d2.receipt.lineage,
        LineageContinuity::LiveAfterAncestorRescue
    );
}

#[test]
fn deferred_receiving_ask_preserves_the_real_answer_and_conditional_child_on_regrade() {
    use portia_nursery::procedural_sql::{NodeEvalVerdict, ObservedTurnStep, OracleFailure, ReceiptEvidence};
    let tree = physical_tree(WorldPartition::HeldOutEval, DbProjectionOp::Receiving { evidence: ReceiptEvidence::OffDatabase });
    let node = &tree.nodes[1];
    let rule = node.scenario.ask_grounding.as_ref().unwrap();
    let movement = rule.required_citations[0].to_wire_value().to_string();
    let actual = node.ask_reply.clone().unwrap();
    let nonfinal = rule.otherwise_reply.clone().unwrap();
    let index = node.reference_steps.iter().position(|s| s.mode == Mode::Ask).unwrap();
    let canonical = node.reference_steps[index].payload.clone();
    let bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(), partition: WorldPartition::HeldOutEval,
        channel: tree.channel, seed: 77, trees: vec![tree.clone()], surface: None, rewriter_model: None,
        luna_seal: None, selected_prompt_surface: None, canonical_intents_by_tree: BTreeMap::new(),
    };
    let bank: NurseryScenarioBankJson = serde_json::from_value(serde_json::to_value(bank).unwrap()).unwrap();

    let valid = format!("That stock entry {movement} has no incoming document attached. Can your scanner tell me which delivery accounts for the entry?");
    let invalid = format!("Did those receipts both arrive before stock entry {movement}?");
    for (question, decision) in [(valid, "confirmed"), (invalid, "redundant")] {
        let mut actor = tree.clone();
        actor.nodes[1].reference_steps[index].payload = question.clone();
        let scratch = tempfile::tempdir().unwrap();
        let worker = write_scripted_worker(scratch.path(), &actor, 2, None, None);
        let raw = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(bank.clone()), cartridge: journal_cartridge(scratch.path()),
            structural_only: true, jobs: Some(1), worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 -u {}", worker.display())), ..Default::default()
        }).unwrap();
        assert!(raw.episodes[0].nodes.iter().all(|room|
            room.wire_style == Some(portia_core::QwenTurnWireStyle::PostThinkDirect)));
        let journal = assert_parent_kv_replay(scratch.path(), &actual);
        let replies = std::fs::read_to_string(scratch.path().join("replies.jsonl")).unwrap();
        assert!(replies.lines().filter_map(|line| serde_json::from_str::<(usize,String)>(line).ok())
            .any(|(room,reply)| room == 1 && reply == actual));
        let parent = &raw.episodes[0].nodes[1];
        assert_eq!(parent.verdict, NodeEvalVerdict::NeedsReview, "{:?}", parent.turns);
        assert_eq!(parent.completed_with_usable_poststate, Some(true));
        let [frame] = parent.spec_reviews.as_slice() else { panic!("one suspended Ask") };
        assert!(frame.basis.deferred() && frame.is_pending() && frame.judge.is_none());
        assert_eq!(frame.evidence.question, question);
        assert_eq!(frame.evidence.operator_reply, actual);
        assert_eq!(frame.evidence.bank_content_sha256, raw.bank_identity.as_ref().map(|id| id.bank_content_sha256.clone()));
        let child = &raw.episodes[0].nodes[2];
        assert!(child.lineage.unbroken() && child.verdict.is_perfect());
        assert!(child.turns.iter().any(|turn| turn.action.committed().is_some()));
        let pending = regrade_report_with_bank(raw.clone(), &bank).unwrap();
        assert_eq!(pending.episodes[0].nodes[1].spec_reviews, parent.spec_reviews);

        use portia_lab::nursery_cmd::scenario_tree::spec_defect::SpecDefectDecision;
        let finding: SpecDefectDecision = serde_json::from_value(json!(decision)).unwrap();
        let confirmed = finding == SpecDefectDecision::Confirmed;
        assert_eq!(frame.grading_decision(), SpecDefectDecision::NeedsReview);
        assert_eq!(pending.episodes[0].nodes[1].verdict, NodeEvalVerdict::NeedsReview);
        assert_eq!(pending.episodes[0].nodes[1].turns, parent.turns);
        let mut conditional_child = child.clone();
        conditional_child.lineage = LineageContinuity::ConditionalAfterAncestorVerdict;
        assert_eq!(pending.episodes[0].nodes[2], conditional_child);

        // A recorded decision with a missing judge receipt cannot replace the operator's delivery.
        let mut missing_receipt = pending.clone();
        let review = &mut missing_receipt.episodes[0].nodes[1].spec_reviews[0];
        review.decision = finding;
        assert_eq!(review.grading_decision(), SpecDefectDecision::NeedsReview);
        let error = regrade_report_with_bank(missing_receipt, &bank).unwrap_err();
        assert!(format!("{error:#}").contains("lacks its judge receipt"), "{error:#}");

        let turn = frame.evidence.prefix.iter().rposition(|t| matches!(t.action, ObservedTurnStep::Read { .. })
            && t.observation.as_ref().is_some_and(|wire| wire.contains(&movement))).unwrap();
        for version in ["sql-public-clarification-v3", "sql-public-clarification-v4", "sql-public-clarification-v5"] {
            let mut adjudicated = pending.clone();
            let review = &mut adjudicated.episodes[0].nodes[1].spec_reviews[0];
            review.decision = finding;
            let citation = if version == "sql-public-clarification-v5" {
                let input = review.evidence.blind_ask_input();
                let line = input["pre_ask_wire_observations"].as_array().unwrap().iter()
                    .filter(|o| o["prior_room"].is_null() && o["turn"] == turn)
                    .flat_map(|o| o["lines"].as_array().unwrap()).find(|l| l["text"].as_str().unwrap().contains(&movement)).unwrap();
                json!({"prior_room":null, "turn":turn, "quote":line["text"], "line_id":line["line_id"]})
            } else {
                json!({"prior_room":null, "turn":turn, "quote":movement})
            };
            review.judge = Some(serde_json::from_value(json!({
                "model": portia_lab::synth_user::DEFAULT_CODEX_LUNA_MODEL, "rubric_version": version,
                "evidence_digest": review.evidence_digest, "finding": { "decision": finding,
                    "reason": "Compared receipt provenance and arrival order.", "question_quote": question,
                    "interpretations": [], "citations": [citation] }
            })).unwrap());
            let allowed = review.grading_decision();
            if version != "sql-public-clarification-v5" {
                assert_eq!(allowed, SpecDefectDecision::NeedsReview);
            }
            let graded = regrade_report_with_bank(adjudicated, &bank).unwrap();
            let (checked, descendant) = (&graded.episodes[0].nodes[1], &graded.episodes[0].nodes[2]);
            assert_eq!(checked.spec_reviews[0].grading_decision(), allowed);
            assert_eq!(checked.spec_reviews[0].evidence, frame.evidence);
            assert_eq!(checked.wire_style, parent.wire_style);
            assert_eq!(checked.turns, parent.turns);
            assert_eq!(checked.inherited_history, parent.inherited_history);
            assert_eq!(descendant.turns, child.turns);
            assert_eq!(descendant.inherited_history, child.inherited_history);
            assert!(descendant.verdict.is_perfect());
            assert_eq!(checked.completed_with_usable_poststate, Some(true));
            if allowed == SpecDefectDecision::NeedsReview {
                assert_eq!(checked.verdict, NodeEvalVerdict::NeedsReview);
                assert_eq!(descendant, &pending.episodes[0].nodes[2]);
                assert_eq!(graded.overall, pending.overall);
                assert_eq!(graded.structural_scores, pending.structural_scores);
            } else {
                assert_eq!(allowed, finding);
                assert_eq!(version, "sql-public-clarification-v5");
                assert_eq!(checked.verdict, if confirmed { NodeEvalVerdict::Perfect } else {
                    NodeEvalVerdict::Failed { failure: OracleFailure::MissingClarificationAsk }
                });
                assert_eq!(graded.overall.passed, if confirmed { 3 } else { 2 });
                assert_eq!(graded.overall.unbroken_passed, if confirmed { 3 } else { 1 });
                assert_eq!(descendant.lineage, if confirmed { LineageContinuity::Unbroken } else {
                    LineageContinuity::ConditionalAfterRejectedAsk
                });
                if !confirmed { assert_eq!(graded.by_lineage[&descendant.lineage].passed, 1); }
                let standard = &graded.structural_scores.as_ref().unwrap().operational.as_ref().unwrap().standard.as_ref().unwrap().total;
                assert_eq!((standard.rooms.available, standard.rooms.fully_observed, standard.rooms.passed), (3, 3, if confirmed { 3 } else { 2 }));
                assert_eq!((standard.unbroken_worlds.available, standard.unbroken_worlds.fully_observed, standard.unbroken_worlds.passed),
                    (1, 1, usize::from(confirmed)));
                assert_eq!(graded.overall.graded_nodes(), 3);
            }
            assert_eq!(graded.overall.flagged_spec_defects, 0);
            let replayed = regrade_report_with_bank(graded.clone(), &bank).unwrap();
            assert_eq!(replayed.episodes, graded.episodes);
        }
        assert_eq!(std::fs::read_to_string(scratch.path().join("replies.jsonl")).unwrap(), replies);
        assert_eq!(std::fs::read_to_string(scratch.path().join("replay.jsonl")).unwrap(), journal);

        // A saved partial from the preceding protocol can still be followed by a real canonical retry.
        // A later review cannot substitute a delivered directive for that historic partial.
        if confirmed {
            let mut historical = raw.clone();
            let rooms = &mut historical.episodes[0].nodes;
            let room = &mut rooms[1];
            let mut partial = room.turns[index].clone();
            partial.observation = partial.observation.replace(&actual, &nonfinal);
            assert_ne!(partial.observation, room.turns[index].observation);
            let ObservedTurnStep::Ask { question, .. } = &mut room.turns[index].action else { unreachable!() };
            *question = canonical.clone();
            room.turns.insert(index, partial);
            room.spec_reviews.clear();
            let steps = room.turns.iter().map(|turn| {
                portia_nursery::procedural_sql::EvidenceTurn::from_recorded(turn.action.clone(), &turn.observation)
            }).collect();
            let turns = &mut rooms[2].inherited_history[1].turns;
            *turns = steps;
            let restored = regrade_report_with_bank(historical, &bank).unwrap();
            let legacy = &restored.episodes[0].nodes[1].spec_reviews[0];
            assert_eq!(legacy.evidence.operator_reply, nonfinal);
            assert!(legacy.is_pending() && !legacy.basis.before_reply());
            let mut forged = raw.clone();
            forged.episodes[0].nodes[1].spec_reviews.clear();
            assert!(regrade_report_with_bank(forged, &bank).is_err());
            let mut missing_turn = raw.clone();
            missing_turn.episodes[0].nodes[1].turns.remove(index);
            let error = regrade_report_with_bank(missing_turn, &bank).unwrap_err();
            assert!(error.to_string().contains("suspension has no matching"), "{error:#}");
        }
    }
}
