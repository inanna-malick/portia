use super::*;

#[test]
fn warm_synth_user_call_inherits_tool_observation_from_previous_call() {
    let mut env = portia_sql::session::LiveSqlSessionDriver::from_setup_sql(
        "CREATE TABLE inventory (id INTEGER PRIMARY KEY);",
        portia_core::SessionWritePolicy::ConfirmWrites,
    ).unwrap();
    let coord = RustFixture::new(ScenarioLanguage::English, RustDomain::BgpNoc, 8, 91);
    let transport = MockRecordingChatTransport::with_replies([
        Ok("Inspect the catalog."), Ok("Inspect the inventory table."),
    ]);
    let mut user = OpenAiChatSynthUserEnv::new(transport, "mock");
    let script = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(script.path(), r#"import json, sys
plans = iter(['Inspect the catalog.', 'Check inventory.'])
samples = iter([(74636, ' Probe'), (60, ']'), (901, 'SHOW TABLES;\n</sql>'),
                (74636, ' Probe'), (60, ']'), (902, 'DESCRIBE "inventory";\n</sql>')])
for line in sys.stdin:
    req = json.loads(line)
    op = req['op']
    if op in ('reset_session', 'begin_task', 'prefill'):
        reply = dict(status='prefilled', token_ids=[1])
    elif op == 'sample_token':
        tid, piece = next(samples)
        reply = dict(status='sampled_token', token_id=tid, token_piece=piece, token_ids=[tid])
    elif op == 'consume_token':
        reply = dict(status='consumed_token', token_ids=[req['token_id']])
    elif op == 'generate_raw_tokens':
        reply = dict(status='generated_raw_tokens', emitted_token_ids=[9011], text=next(plans),
                     stop_reason={'kind':'stop_token', 'token_id':248069})
    else:
        reply = dict(status='unknown_op', op=op)
    print(json.dumps(reply), flush=True)
"#).unwrap();
    let mut worker = StdioQwenWorkerClient::spawn_shell(&format!("python3 {:?}", script.path())).unwrap();
    worker.provenance.resolved_model_family = Some("Qwen/Qwen3.5-4B".parse().unwrap());
    let mut kv_has_tool_obs = false;
    for (reset, plan) in [(true, "Inspect the catalog."), (false, "Check inventory.")] {
        let receipt = run_synth_user_epistemic_episode(
            &mut env, &mut user, &mut worker, &coord, 1, reset, &mut kv_has_tool_obs,
        ).unwrap();
        assert_eq!(receipt.events.len(), 1, "{:?}", receipt.summary.termination_reason);
        assert_eq!(receipt.events[0].plan, plan);
        assert!(receipt.events[0].observation.is_ok());
        assert!(kv_has_tool_obs);
    }
}
