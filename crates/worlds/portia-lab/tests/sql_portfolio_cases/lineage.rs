use portia_lab::nursery_cmd::scenario_tree::{LineageContinuity, ProceduralTreeRunConfig};
use portia_lab::test_support::{execute_single_scenario_node, NodeParentFrontier};
use portia_nursery::procedural_sql::NodeOracleSpec;

#[test]
fn checkpoint_rescue_replays_external_update_in_wire_and_physical_child_database() {
    use portia_nursery::procedural_sql::NurseryDialect;
    for dialect in [NurseryDialect::Sqlite, NurseryDialect::Postgres] {
        check_rescued_room(dialect);
    }
}

fn check_rescued_room(dialect: portia_nursery::procedural_sql::NurseryDialect) {
    use portia_nursery::procedural_sql::{
        query_native_relation, tree::try_operational_tree, CausalWorldState, DbProjectionOp,
        InteractionChannel, NurseryDatabaseSweep, ObservedTurnStep, ProceduralSqlWorld, PublicRoomEvidence, WorldPartition,
    };

    // A settled invoice permits the operator to revise the proposal down to the
    // failing production webhook while its healthy staging peer remains enabled.
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::HeldOutEval,
        77,
        CausalWorldState::new(
            DbProjectionOp::Workspace {
                open_invoice: false,
                staging_failure: false,
            },
            std::num::NonZeroU16::new(160).unwrap(),
            Default::default(),
        ),
    );
    let tree = try_operational_tree(world, InteractionChannel::HumanColleague, 0).unwrap().for_dialect(dialect).unwrap();
    let middle = &tree.nodes[1];
    let NodeOracleSpec::CommitWrite {
        committed_sql,
        verify_read_sql,
        ..
    } = &middle.oracle
    else {
        panic!("expected the webhook revision");
    };
    let sweep = NurseryDatabaseSweep::start(dialect).unwrap();
    let room = sweep.world(&tree.world).unwrap().fork().unwrap();
    let db = room.open().unwrap();
    let original = query_native_relation(&db, verify_read_sql).unwrap();
    let events = &middle.scenario.before_turn_sql;
    assert!(!events.is_empty());
    for event in events {
        db.execute_raw_setup(event).unwrap();
    }
    let migrated = query_native_relation(&db, verify_read_sql).unwrap();
    assert_ne!(original, migrated);
    db.execute_raw_setup(committed_sql).unwrap();
    let revised = query_native_relation(&db, verify_read_sql).unwrap();
    assert_ne!(migrated, revised);

    let out = execute_single_scenario_node(
        &tree,
        &tree.nodes[2],
        None,
        &NodeParentFrontier::root(),
        &sweep,
        &ProceduralTreeRunConfig {
            self_check: true, dialect,
            ..Default::default()
        },
        None,
        0,
        None,
    )
    .unwrap();
    assert_eq!(
        out.receipt.lineage,
        LineageContinuity::CheckpointRescued
    );
    assert!(out.receipt.verdict.is_pass(), "{:?}", out.receipt);
    let PublicRoomEvidence { turns, .. } = &out.receipt.inherited_history[1];
    let observed: Vec<_> = turns
        .iter()
        .filter_map(|turn| {
            if !matches!(&turn.action, ObservedTurnStep::Read { sql } if sql == verify_read_sql) {
                return None;
            }
            match portia_sql::session::parse_sql_tool_response_wire(
                turn.observation.as_deref().unwrap(),
            )
            .unwrap()
            {
                portia_sql::session::ParsedSqlToolResponse::ReadOk { relation, .. } => {
                    Some(relation.rows)
                }
                other => panic!("expected webhook read, got {other:?}"),
            }
        })
        .collect();
    assert_eq!(observed, [migrated.rows, revised.rows.clone()]);
    let child = out.next_frontier.physical.unwrap();
    assert_eq!(child.dialect(), dialect);
    let child_db = child.open().unwrap();
    assert_eq!(
        query_native_relation(&child_db, verify_read_sql).unwrap(),
        revised
    );
}

#[test]
fn generated_spanish_canary_rewrites_only_dispatched_lineages_before_rejection() -> anyhow::Result<()> {
    use std::{collections::BTreeSet, fs, os::unix::fs::PermissionsExt, process::Command};
    let dir = tempfile::tempdir()?;
    let transport = dir.path().join("fixture.py");
    let log = dir.path().join("rewrites.jsonl");
    let report_file = dir.path().join("report.json");
    fs::write(&transport, r#"#!/usr/bin/env python3
import json, os, pathlib, sys
if "-o" in sys.argv:
    prompt = sys.stdin.read()
    assert "Target language: Spanish (es)" in prompt
    if "Semantic intent to express naturally:\n" in prompt:
        intent = prompt.split("Semantic intent to express naturally:\n")[1].split("\n\nReturn JSON")[0]
    else:
        intent = prompt.split("Canonical user request:\n")[1].split("\nRewrite the canonical user request")[0]
    with open(os.environ["REWRITES_LOG"], "a") as log:
        print(json.dumps(intent), file=log)
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_text(json.dumps({"utterance": intent}))
    sys.exit()
closing_label = False
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "reset_session":
        closing_label = False
        response = {"status": "prefilled", "token_ids": [1]}
    elif op in ("prefill", "prefill_untraced", "begin_task"):
        response = {"status": "prefilled", "token_ids": [i for batch in req.get("token_batches", []) for i in batch] or [1]}
    elif op == "runtime_metadata":
        response = {"status": "runtime_metadata", "available_banks": [], "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}}
    elif op == "clone_kv_slot":
        response = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        response = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "consume_token":
        response = {"status": "consumed_token", "token_ids": [req["token_id"]]}
    elif op == "sample_token":
        phase = str(req.get("phase")).lower()
        if phase == "thinkingbody":
            token, piece = 248069, "</think>"
        elif phase in ("mode_label", "modelabel"):
            token, piece = (60, "]") if closing_label else (22041, " Hold")
            closing_label = not closing_label
        elif phase in ("planbody", "plan_body"):
            token, piece = 198, " Stop.\n"
        else:
            token, piece = 151668, "Hold.\n</to_user>"
        response = {"status": "sampled_token", "token_id": token, "token_piece": piece, "token_ids": [token]}
    else:
        response = {"status": "unknown_op", "op": str(op)}
    print(json.dumps(response), flush=True)
"#)?;
    fs::set_permissions(&transport, fs::Permissions::from_mode(0o755))?;
    let run = Command::new(env!("CARGO_BIN_EXE_portia-lab"))
        .args(["nursery", "--app", "sql", "--act", "development", "--language", "es",
            "--synth-user", "luna", "--canary-before-full", "--structural-only",
            "--jobs", "1", "--cartridge", "none", "--worker-cmd"])
        .arg(&transport)
        .arg("--out-json").arg(&report_file)
        .env("PORTIA_CODEX_BIN", &transport).env("REWRITES_LOG", &log)
        .output()?;
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert_eq!(run.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("canary gate failed:"), "{stderr}");
    let report: portia_lab::ProceduralTreeSweepReport = serde_json::from_reader(fs::File::open(report_file)?)?;
    let gate = report.canary_gate.unwrap();
    assert!(!gate.passed);
    assert_eq!(gate.scored_rooms, 6);
    let rooms: BTreeSet<_> = report.episodes.iter().flat_map(|e| e.nodes.iter().chain(&e.lineage_setup))
        .map(|room| room.user_prompt.clone()).collect();
    let rewritten = fs::read_to_string(log)?.lines().map(serde_json::from_str)
        .collect::<Result<BTreeSet<String>, _>>()?;
    assert_eq!(rooms, rewritten);
    Ok(())
}
