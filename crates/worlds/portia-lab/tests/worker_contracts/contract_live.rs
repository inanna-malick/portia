//! Physical worker contracts, plus opt-in signed checkpoint baseline publication.
use portia_sql_types::EpistemicRuleTag;

#[path = "contract_live/signed_wire_capture.rs"]
pub(crate) mod signed_wire_capture;

#[test]
fn harvester_projects_only_cursor_commits_to_the_physical_fork_row() {
    use portia_lab::test_support::OnPolicyOracleHarvester;
    use portia_runtime::{CalibrationHistoryEntry, StdioQwenWorkerClient};

    let tmp = tempfile::tempdir().unwrap();
    let py = tmp.path().join("result_fork_worker.py");
    std::fs::write(
        &py,
        r#"import json, sys
D = 8
lit_q = []
plan_step = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    cap = req.get("capture_layers") or []
    captured = {str(cap[0]): {"pre_mlp": [1.0]*D, "residual": [1.0]*D}} if cap else {}
    if op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req.get("src_kv_slot") or "default", "dst_kv_slot": req.get("dst_kv_slot") or "default", "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot") or "default", "existed": True}
    elif op == "reset_session":
        plan_step = 0
        lit_q = []
        resp = {"status": "prefilled", "token_ids": []}
    elif op in ("prefill", "prefill_untraced"):
        if req.get("text") == "\nPlan:":
            plan_step = 0
        ids = [i for batch in req.get("token_batches", []) for i in batch] if req.get("token_batches") else list(req.get("text", "").encode())
        resp = {"status": "prefilled", "token_ids": ids, "captured_layers": captured, "top_token_ids": [200]}
    elif op == "generate_raw_tokens":
        text = ".</think>"
        resp = dict(status="generated_raw_tokens", emitted_token_ids=list(text.encode()), text=text,
                    stop_reason={"kind":"stop_delimiter"})
    elif op == "sample_token":
        phase = req.get("phase")
        if phase == "PlanBody":
            if plan_step == 0:
                plan_step = 1
                resp = {"status": "sampled_token", "token_id": 301, "token_piece": " Summarize rows.", "token_ids": [301], "top_token_ids": [301, 200]}
            else:
                resp = {"status": "sampled_token", "token_id": 198, "token_piece": "\n", "token_ids": [198], "top_token_ids": [198, 200]}
        else:
            resp = {"status": "error", "message": "bad phase"}
    elif op == "consume_token":
        tid = int(req["token_id"])
        resp = {"status": "consumed_token", "token_ids": [tid], "captured_layers": captured, "top_token_ids": [200]}
    else:
        resp = {"status": "prefilled", "token_ids": []}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();
    let mut worker =
        StdioQwenWorkerClient::spawn_shell(&format!("python3 -u {:?}", py)).expect("spawn worker");
    let tokenizer = portia_lab::test_support::synthetic_router_tokenizer(&[]).unwrap();
    let mut h = OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 22, 8, 8).unwrap();
    let prefix = [CalibrationHistoryEntry::UserPrompt("Summarize query result.".into())];

    h.capture_unattached_rule_turn(
        &prefix,
        EpistemicRuleTag::R10ResultAfterVerify,
        r#"{"rows":[],"summary":"Updated 1 record."}"#,
    )
    .expect("capture empty-rows R10");
    h.capture_unattached_rule_turn(
        &prefix,
        EpistemicRuleTag::R4ResultReadonlyAnswer,
        r#"{"rows":[{"id":7}],"summary":"Returned 1 matching row."}"#,
    )
    .expect("capture nonempty-rows R4");

    assert!(h.empty_result_fork_rows.is_empty());
    assert!(h.nonempty_result_fork_rows.is_empty());
    for (rule, body) in [
        (EpistemicRuleTag::R10ResultAfterVerify, "RETURN empty\nSummary: No rows."),
        (EpistemicRuleTag::R4ResultReadonlyAnswer, "RETURN rows\nSummary: One row."),
    ] {
        h.capture_unattached_rule_turn(&prefix, rule, body).unwrap();
    }
    assert_eq!(h.row_token_ids.len(), h.pre_rows.len());
    assert_eq!(h.empty_result_fork_rows.len(), 1);
    assert_eq!(h.nonempty_result_fork_rows.len(), 1);
    assert_eq!(h.row_token_ids[h.empty_result_fork_rows[0]], tokenizer.tokenize_str("e")[0]);
    assert_eq!(h.row_token_ids[h.nonempty_result_fork_rows[0]], tokenizer.tokenize_str("r")[0]);
}
