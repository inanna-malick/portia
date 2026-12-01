use super::*;
use portia_core::relay::GenerationStopReason;

#[test]
fn generate_raw_tokens_batch_wire_request_and_response_serde() {
    let req = WorkerRequest::GenerateRawTokensBatch {
        request: GenerateRawTokensBatchRequest {
            prompts_token_ids: Some(vec![vec![10, 20], vec![30]]),
            prompts_text: None,
            max_new_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(7),
            stop_token_ids: vec![11],
            stop_text_delimiters: vec!["\n\n".to_owned()],
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        },
    };
    let wire = req.to_wire_json_with_slot(Some("slot-ignored")).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(parsed["op"], "generate_raw_tokens_batch");
    assert!(parsed.get("kv_slot").is_none());
    assert_eq!(parsed["stop_text_delimiters"], serde_json::json!(["\n\n"]));
    let req_back: WorkerRequest = serde_json::from_str(&wire).unwrap();
    assert_eq!(req_back, req);

    let py_reply_json = serde_json::json!({
        "status": "generated_raw_tokens_batch",
        "items": [
            {
                "emitted_token_ids": [42, 43],
                "text": "#### 18",
                "stop_reason": {"kind": "stop_delimiter"},
                "seq_len_after": 4,
                "mux_any_active": true,
                "final_mux_state": 1,
                "tensor_vm_any_active": true
            },
            {
                "emitted_token_ids": [99],
                "text": "#### 9",
                "stop_reason": {"kind": "stop_token", "token_id": 151643},
                "seq_len_after": 3
            }
        ]
    });
    let resp: WorkerResponse = serde_json::from_value(py_reply_json).unwrap();
    match resp {
        WorkerResponse::GeneratedRawTokensBatch { ref reply } => {
            assert_eq!(reply.items.len(), 2);
            assert_eq!(reply.items[0].text, "#### 18");
            assert_eq!(reply.items[0].stop_reason, GenerationStopReason::StopDelimiter);
            assert_eq!(reply.items[0].final_mux_state, Some(1));
            assert_eq!(reply.items[0].tensor_vm_any_active, Some(true));
            assert_eq!(reply.items[1].stop_reason.token_id(), Some(151_643));
        }
        other => panic!("expected GeneratedRawTokensBatch, got {other:?}"),
    }
    let resp_roundtrip: WorkerResponse =
        serde_json::from_str(&serde_json::to_string(&resp).unwrap()).unwrap();
    assert_eq!(resp_roundtrip, resp);
}
