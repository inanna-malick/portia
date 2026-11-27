use super::*;
use portia_core::{ComputeDtype, QueryLayout, RmsNormWeightConvention};
use portia_runtime::MountedCartridgeState;
use std::collections::BTreeSet;

fn synth_hello(
    canonical_model_family: &str,
    vocab_size: usize,
    eos_token_ids: Vec<u32>,
) -> MeasuredWorkerHello {
    MeasuredWorkerHello {
        canonical_model_family: canonical_model_family.to_string(),
        config_sha256: "1".repeat(64),
        tokenizer_sha256: "2".repeat(64),
        compute_dtype: ComputeDtype::Bfloat16,
        rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
        rms_norm_eps: 1e-6,
        query_layout: QueryLayout::Plain,
        tie_word_embeddings: false,
        hidden_size: 2048,
        intermediate_size: 8192,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size,
        mounted_banks_sha256: None,
        eos_token_ids,
        capabilities: BTreeSet::from(["generate_raw_tokens".to_string()]),
    }
}

#[test]
fn cross_family_stop_token_resolution_guards_falcon3_phi4_qwen3_and_qwen35() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. `Falcon3-3B-Base` (`vocab_size = 131_072`, `eos = [11]`): NEVER includes OOB `151643`/`151645`!
    let falcon_dir = tmp.path().join("Falcon3-3B-Base");
    fs::create_dir_all(&falcon_dir).unwrap();
    let falcon_hello = synth_hello("tiiuae/Falcon3-3B-Base", 131_072, vec![11]);
    let falcon_stops = resolve_row_a2_stop_token_ids(
        Some(&falcon_hello),
        Some("tiiuae/Falcon3-3B-Base"),
        &falcon_dir,
        None,
        false,
    );
    assert_eq!(falcon_stops, vec![11]);
    assert!(falcon_stops.iter().all(|&t| (t as usize) < 131_072));

    // Even if a synthetic small-vocab Qwen checkpoint has `vocab_size = 64`, OOB `151643` is excluded.
    let tiny_qwen_hello = synth_hello("Qwen/Qwen3-0.6B-Base", 64, vec![2]);
    let tiny_stops = resolve_row_a2_stop_token_ids(
        Some(&tiny_qwen_hello),
        Some("Qwen/Qwen3-0.6B-Base"),
        &falcon_dir,
        None,
        true,
    );
    assert_eq!(tiny_stops, vec![2]);

    // 2. `Phi-4-mini-instruct` (`vocab_size = 200_064`): `151643..151645 < 200_064` are regular BPE
    //    tokens in Phi-4 and MUST NOT be added; `eos_token_ids` + `tokenizer.json` `<|end|>` / `<|user|>` ARE resolved!
    let phi4_dir = tmp.path().join("Phi-4-mini-instruct");
    fs::create_dir_all(&phi4_dir).unwrap();
    fs::write(
        phi4_dir.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "added_tokens": [
                {"id": 199_999, "content": "<|endoftext|>", "special": true},
                {"id": 200_019, "content": "<|user|>", "special": true},
                {"id": 200_020, "content": "<|end|>", "special": true}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let phi4_hello = synth_hello("microsoft/Phi-4-mini-instruct", 200_064, vec![199_999]);
    let phi4_completion_stops = resolve_row_a2_stop_token_ids(
        Some(&phi4_hello),
        Some("microsoft/Phi-4-mini-instruct"),
        &phi4_dir,
        None,
        false,
    );
    assert_eq!(phi4_completion_stops, vec![199_999, 200_020]);
    assert!(!phi4_completion_stops.contains(&151_643));
    assert!(!phi4_completion_stops.contains(&151_645));

    let phi4_chat_stops = resolve_row_a2_stop_token_ids(
        Some(&phi4_hello),
        Some("microsoft/Phi-4-mini-instruct"),
        &phi4_dir,
        None,
        true,
    );
    assert_eq!(phi4_chat_stops, vec![199_999, 200_020, 200_019]);

    // 3. `Qwen3-0.6B-Base` (`vocab_size = 151_936`, `eos = [151643]`): includes both `151643` & `151645`
    //    (plus `151644` on chat-turn suites).
    let qwen3_dir = tmp.path().join("Qwen3-0.6B-Base");
    fs::create_dir_all(&qwen3_dir).unwrap();
    let qwen3_hello = synth_hello("Qwen/Qwen3-0.6B-Base", 151_936, vec![151_643]);
    assert_eq!(
        resolve_row_a2_stop_token_ids(
            Some(&qwen3_hello),
            Some("Qwen/Qwen3-0.6B-Base"),
            &qwen3_dir,
            None,
            false,
        ),
        vec![151_643, 151_645]
    );
    assert_eq!(
        resolve_row_a2_stop_token_ids(
            Some(&qwen3_hello),
            Some("Qwen/Qwen3-0.6B-Base"),
            &qwen3_dir,
            None,
            true,
        ),
        vec![151_643, 151_645, 151_644]
    );

    // 4. `Qwen3.5-0.8B` (`vocab_size = 248_320`): resolves `248046`/`248044`/`248045`, NOT `151643..151645`.
    let qwen35_hello = synth_hello("Qwen/Qwen3.5-0.8B", 248_320, vec![248_046, 248_044]);
    let qwen35_stops = resolve_row_a2_stop_token_ids(
        Some(&qwen35_hello),
        Some("Qwen/Qwen3.5-0.8B"),
        &qwen3_dir,
        None,
        true,
    );
    assert_eq!(qwen35_stops, vec![248_046, 248_044, 248_045]);
}

#[test]
fn batch_size_defaults_env_override_and_wire_payload_selection() {
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::GsmTest), 16);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::GsmHard), 16);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::Bbh27), 16);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::BbhCompose), 16);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::TopicFenceMath), 16);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::TopicFenceMl), 16);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::IfEvalOdd299), 8);
    assert_eq!(default_row_a2_batch_size(WsmSuiteKind::IfEvalAll541), 8);

    assert_eq!(
        parse_row_a2_batch_size_override(WsmSuiteKind::IfEvalOdd299, None).unwrap(),
        8
    );
    assert_eq!(
        parse_row_a2_batch_size_override(WsmSuiteKind::IfEvalOdd299, Some("  ")).unwrap(),
        8
    );
    assert_eq!(
        parse_row_a2_batch_size_override(WsmSuiteKind::GsmTest, Some("1")).unwrap(),
        1
    );
    assert_eq!(
        parse_row_a2_batch_size_override(WsmSuiteKind::GsmTest, Some("32")).unwrap(),
        32
    );
    assert!(parse_row_a2_batch_size_override(WsmSuiteKind::GsmTest, Some("0")).is_err());
    assert!(parse_row_a2_batch_size_override(WsmSuiteKind::GsmTest, Some("abc")).is_err());

    let tok_chunk = vec![
        RowA2PreparedPrompt {
            text: "p0".to_owned(),
            cpu_token_ids: Some(vec![10, 11]),
        },
        RowA2PreparedPrompt {
            text: "p1".to_owned(),
            cpu_token_ids: Some(vec![20]),
        },
    ];
    let req_toks =
        build_batch_wire_request(&tok_chunk, 320, &[11], &["\n\n".to_owned()], None, None);
    assert_eq!(
        req_toks.prompts_token_ids,
        Some(vec![vec![10, 11], vec![20]])
    );
    assert_eq!(req_toks.prompts_text, None);
    assert_eq!(req_toks.stop_text_delimiters, vec!["\n\n".to_owned()]);

    let mixed_chunk = vec![
        RowA2PreparedPrompt {
            text: "p0".to_owned(),
            cpu_token_ids: Some(vec![10, 11]),
        },
        RowA2PreparedPrompt {
            text: "p1_phi4".to_owned(),
            cpu_token_ids: None,
        },
    ];
    let req_texts = build_batch_wire_request(&mixed_chunk, 2048, &[200_020], &[], None, None);
    assert_eq!(req_texts.prompts_token_ids, None);
    assert_eq!(
        req_texts.prompts_text,
        Some(vec!["p0".to_owned(), "p1_phi4".to_owned()])
    );
    assert!(req_texts.stop_text_delimiters.is_empty());
}

#[test]
fn batched_chunk_executor_seamlessly_falls_back_on_legacy_mock_worker_unknown_op() {
    let tmp = tempfile::tempdir().unwrap();
    let mock_py = tmp.path().join("mock_worker.py");
    let log_jsonl = tmp.path().join("ops.jsonl");
    fs::write(
        &mock_py,
        r#"import json, os, sys
log_path = os.environ["MOCK_LOG"]
mode = os.environ["MOCK_MODE"]
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(req) + "\n")
    if op == "generate_raw_tokens_batch":
        if mode == "legacy_no_batch":
            print(json.dumps({"status": "unknown_op", "op": op}), flush=True)
        else:
            rows = req.get("prompts_token_ids") or req.get("prompts_text") or []
            items = [
                {
                    "emitted_token_ids": [100 + i, 101 + i],
                    "text": f"batch_ans_{i}",
                    "stop_reason": "other_stop_token",
                    "seq_len_after": 5 + i,
                    "tensor_vm_any_active": True,
                }
                for i in range(len(rows))
            ]
            print(json.dumps({"status": "generated_raw_tokens_batch", "items": items}), flush=True)
    elif op == "prefill":
        print(json.dumps({"status": "prefilled", "token_ids": [1, 2, 3]}), flush=True)
    elif op == "generate_raw_tokens":
        p = req.get("prompt_token_ids") or [9]
        tag = p[0]
        print(json.dumps({
            "status": "generated_raw_tokens",
            "emitted_token_ids": [tag],
            "text": f"single_{tag}",
            "stop_reason": "endoftext_151643",
            "raw_stop_token_id": 151643,
            "seq_len_after": 4,
        }), flush=True)
    else:
        print(json.dumps({"status": "unknown_op", "op": str(op)}), flush=True)
"#,
    )
    .unwrap();

    let prompts: Vec<RowA2PreparedPrompt> = (0..5_u32)
        .map(|i| RowA2PreparedPrompt {
            text: format!("Question {i}"),
            cpu_token_ids: Some(vec![50 + i]),
        })
        .collect();

    // 1. Batched-capable worker processes 5 items in 2 chunks (`3 + 2`) via `generate_raw_tokens_batch`:
    let mut w_batch = StdioQwenWorkerClient::spawn_shell(&format!(
        "MOCK_LOG='{}' MOCK_MODE='batch_ok' python3 '{}'",
        log_jsonl.display(),
        mock_py.display()
    ))
    .unwrap();
    let mut can_batch = true;
    let out_batch = execute_row_a2_prompts_chunked(
        &mut w_batch,
        &prompts,
        3,
        &mut can_batch,
        320,
        &[11],
        &["\n\n".to_owned()],
        None,
        None,
    )
    .unwrap();
    assert!(can_batch);
    assert_eq!(out_batch.len(), 5);
    assert_eq!(out_batch[0].text, "batch_ans_0");
    assert_eq!(out_batch[0].emitted_tokens, 2);
    assert!(out_batch[0].fired);
    assert_eq!(out_batch[3].text, "batch_ans_0");
    drop(w_batch);

    let batch_reqs: Vec<serde_json::Value> = fs::read_to_string(&log_jsonl)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(batch_reqs.len(), 2);
    assert_eq!(batch_reqs[0]["op"], "generate_raw_tokens_batch");
    assert_eq!(
        batch_reqs[0]["stop_text_delimiters"],
        serde_json::json!(["\n\n"])
    );
    assert_eq!(batch_reqs[0]["stop_token_ids"], serde_json::json!([11]));

    // 2. Legacy mock worker returning `unknown_op` falls back once to single-item `GenerateRawTokens`:
    let log_fallback = tmp.path().join("ops_fallback.jsonl");
    let _ = MountedCartridgeState::UnpatchedBaseTrunk;
    let mut w_legacy = StdioQwenWorkerClient::spawn_shell(&format!(
        "MOCK_LOG='{}' MOCK_MODE='legacy_no_batch' python3 '{}'",
        log_fallback.display(),
        mock_py.display()
    ))
    .unwrap();
    let mut can_batch_legacy = true;
    let out_legacy = execute_row_a2_prompts_chunked(
        &mut w_legacy,
        &prompts,
        3,
        &mut can_batch_legacy,
        320,
        &[151_643],
        &["\n\n".to_owned()],
        None,
        None,
    )
    .unwrap();
    assert!(!can_batch_legacy);
    assert_eq!(out_legacy.len(), 5);
    for (i, g) in out_legacy.iter().enumerate() {
        assert_eq!(g.text, format!("single_{}", 50 + i));
    }
    drop(w_legacy);

    let fb_reqs: Vec<serde_json::Value> = fs::read_to_string(&log_fallback)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Exactly 1 `generate_raw_tokens_batch` probe + 5 `generate_raw_tokens` calls (chunk 2 does not re-probe!).
    assert_eq!(fb_reqs.len(), 6);
    assert_eq!(fb_reqs[0]["op"], "generate_raw_tokens_batch");
    assert!(fb_reqs[1..]
        .iter()
        .all(|r| r["op"] == "generate_raw_tokens"));
}
