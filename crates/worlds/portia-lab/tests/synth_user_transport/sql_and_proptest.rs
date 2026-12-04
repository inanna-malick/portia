use super::*;

const MODEL: &str = "Qwen/Qwen3.5-4B";
pub(super) const FIXTURE_THINKING: &str = "Consider the available evidence.";

const SCRIPTED_TURN_WORKER: &str = r#"
slots = {}
last_tool_observation = {}
tail_start = None
retained = None
settled_prefix_len = None
samples = iter(piece for turn in turns for piece in turn)
thinking_step = 0
sampled_id = None
with open(sys.argv[1], "w", encoding="utf-8") as log:
    for line in sys.stdin:
        req = json.loads(line)
        print(json.dumps(req), file=log, flush=True)
        op = req["op"]
        slot = req.get("kv_slot") or "default"
        if op == "runtime_metadata":
            resp = dict(status="runtime_metadata", executable_ready=True, available_banks=[],
                        provenance=dict(requested_model=model, resolved_model_family=model))
        elif op == "reset_session":
            slots[slot] = []
            last_tool_observation.pop(slot, None)
            resp = dict(status="prefilled", token_ids=[])
        elif op in ("reset_task_state", "begin_task"):
            assert last_tool_observation[slot] in slots[slot], "warm task must inherit prior tool observation"
            resp = dict(status="prefilled", token_ids=[])
        elif op == "clone_kv_slot":
            src, dst = req["src_kv_slot"], req["dst_kv_slot"]
            if ".__pre_turn_" in src:
                assert tail_start is not None
                retained = slots[dst][tail_start:]
                settled_prefix_len = len(slots[src])
            else:
                assert slots[src], "pre-turn snapshot must include the opening prefix"
            slots[dst] = slots[src].copy()
            resp = dict(status="kv_slot_cloned", src_kv_slot=src, dst_kv_slot=dst, existed=True)
        elif op == "drop_kv_slot":
            prefix = slots.pop(slot)
            active = slot.split(".__pre_turn_", 1)[0]
            assert prefix == slots[active][:settled_prefix_len]
            assert retained == slots[active][settled_prefix_len + 1:], "replay changed retained IDs or banks"
            tail_start = retained = settled_prefix_len = None
            resp = dict(status="kv_slot_dropped", kv_slot=slot, existed=True)
        elif op == "prefill":
            tokens = slots.setdefault(slot, [])
            if req["reset_kv"]:
                tokens.clear()
            batches = req.get("token_batches", [])
            ids = ([tid for batch in batches for tid in batch] if batches else
                   [10000 + zlib.crc32(req["text"].encode()) % 60000])
            if req["text"] == "<|im_start|>assistant\n[MODE:":
                assert retained is not None and len(tokens) == settled_prefix_len
            tokens.extend((req["bank"], tid) for tid in ids)
            if "<tool_response>" in req["text"]:
                last_tool_observation[slot] = tokens[-1]
            if req["text"] == "\n\n[MODE:":
                tail_start = len(tokens)
            resp = dict(status="prefilled", token_ids=ids)
        elif op == "generate_raw_tokens":
            resp = dict(status="unknown_op", op=op)
        elif op == "sample_token":
            if req["phase"] == "ThinkingBody":
                tid, piece = ((91001, thought) if thinking_step == 0 else (248069, "</think>"))
                thinking_step ^= 1
            else:
                tid, piece = next(samples)
            sampled_id = tid
            resp = dict(status="sampled_token", token_id=tid, token_piece=piece, token_ids=[tid])
        elif op == "consume_token":
            tid = req["token_id"]
            assert tid == sampled_id, "consume must acknowledge the single proposed ID"
            sampled_id = None
            slots[slot].append((req["bank"], tid))
            resp = dict(status="consumed_token", token_ids=[tid])
        else:
            resp = dict(status="unknown_op", op=op)
        print(json.dumps(resp), flush=True)
"#;

pub(super) fn spawn_scripted_turn_worker(
    script: &std::path::Path,
    log: &std::path::Path,
    turns: &str,
) -> StdioQwenWorkerClient {
    std::fs::write(
        script,
        format!("import json, sys, zlib\nmodel = {MODEL:?}\nthought = {FIXTURE_THINKING:?}\nturns = {turns}\n{SCRIPTED_TURN_WORKER}"),
    ).unwrap();
    let mut worker = StdioQwenWorkerClient::spawn_argv(
        "python3",
        &[
            script.to_str().unwrap().to_owned(),
            log.to_str().unwrap().to_owned(),
        ],
        portia_runtime::MountedCartridgeState::UnpatchedBaseTrunk,
        Default::default(),
        Default::default(),
    )
    .unwrap();
    worker.handshake_runtime_metadata(MODEL).unwrap();
    assert_eq!(
        worker.provenance.protocol_family(),
        Some(MODEL.parse().unwrap())
    );
    worker
}

#[test]
fn warm_synth_user_call_inherits_tool_observation_from_previous_call() {
    let mut env = portia_sql::session::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE inventory (id INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    )
    .unwrap();
    let coord = RustFixture::new(ScenarioLanguage::English, RustDomain::BgpNoc, 8, 91);
    let transport = MockRecordingChatTransport::with_replies([
        Ok("Inspect the catalog."),
        Ok("Inspect the inventory table."),
    ]);
    let mut user = OpenAiChatSynthUserEnv::new(transport, "mock");
    let script = tempfile::NamedTempFile::new().unwrap();
    let log = tempfile::NamedTempFile::new().unwrap();
    let mut worker = spawn_scripted_turn_worker(
        script.path(),
        log.path(),
        r#"[
        [(74636, " Probe"), (60, "]"), (801, " Inspect the catalog.\n"),
         (901, "SHOW TABLES;"), (93001, "\n</sql>")],
        [(74636, " Probe"), (60, "]"), (802, " Check inventory.\n"),
         (902, 'DESCRIBE "inventory";'), (93001, "\n</sql>")],
    ]"#,
    );
    let mut kv_has_tool_obs = false;
    for (reset, plan) in [(true, "Inspect the catalog."), (false, "Check inventory.")] {
        let receipt = run_synth_user_epistemic_episode(
            &mut env,
            &mut user,
            &mut worker,
            &coord,
            1,
            reset,
            &mut kv_has_tool_obs,
        )
        .unwrap();
        assert_eq!(
            receipt.events.len(),
            1,
            "{:?}",
            receipt.summary.termination_reason
        );
        assert_eq!(receipt.events[0].thinking, FIXTURE_THINKING);
        assert_eq!(receipt.events[0].plan, plan);
        assert!(receipt.events[0].observation.is_ok());
        assert!(kv_has_tool_obs);
    }
}
