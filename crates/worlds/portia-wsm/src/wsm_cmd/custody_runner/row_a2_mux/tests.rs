use super::*;
use portia_arch::model_identity::{ResolvedStopProfile, RoleBoundaryRequirement};
use portia_worlds_extra::category::ModelObservation;
use lark_bpe_proptest::synthetic_checkpoint_vocab;
use portia_core::{ComputeDtype, MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention};
use portia_runtime::MountedCartridgeState;
use std::collections::BTreeSet;
use std::fs;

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
        resident_pin_sha256: None,
        recurrent_shutter_sha256: None,
        mounted_banks_sha256: None,
        eos_token_ids,
        capabilities: BTreeSet::from(["generate_raw_tokens".to_string()]),
    }
}

#[test]
fn cross_family_stop_token_resolution_guards_falcon3_phi4_qwen3_and_qwen35() {
    use portia_worlds_extra::category::{GenerationTokenBudget, ObservedStopReason};
    use serde_json::json;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let write =
        |name: &str, data: serde_json::Value| fs::write(path.join(name), data.to_string()).unwrap();
    let decode = |name, width, eos, raw: Option<&[u8]>| {
        ResolvedStopProfile::from_checkpoint(
            Some(path),
            raw,
            Some(&synth_hello(name, width, eos)),
            RoleBoundaryRequirement::GradeDecoded,
        )
        .unwrap()
    };
    let budget = GenerationTokenBudget(12);
    for (family, width, base) in [
        ("Qwen3-0.6B-Base", 151_936, 151_643u32),
        ("Qwen3.5-0.8B-Base", 248_320, 248_044),
    ] {

        write(
            "tokenizer.json",
            synthetic_checkpoint_vocab(base + 16, &[(base, "<|endoftext|>", true),
            (base + 1, "<|im_start|>", true), (base + 2, "<|im_end|>", true),
            (base + 15, "</tool_call>", false)]),
        );
        let stops = decode(family, width, vec![base], None);
        assert_eq!(stops.stop_ids(true), vec![base, base + 2, base + 1]);
        assert_eq!(stops.stop_ids(false), vec![base, base + 2]);
        assert_eq!(stops.tool_call_close(), Some(base + 15));
        for (id, leak) in [(151_644, base == 151_643), (base + 1, true)] {
            let obs = ModelObservation::from_generation(&stops,
                "normal text".into(),
                vec![id, base + 2],
                GenerationStopReason::StopToken { token_id: base + 2 },
                budget,
            );
            assert_eq!(obs.emitted_role_turn_leak(), leak);
            if !leak {
                assert_eq!(
                    obs.stop_reason,
                    ObservedStopReason::MessageEndToken {
                        token_id: (base + 2).into()
                    }
                );
            }
        }
        assert_eq!(
            ObservedStopReason::from_generation(&stops, GenerationStopReason::StopToken { token_id: base }, budget),
            ObservedStopReason::EndOfTextToken {
                token_id: base.into()
            }
        );
    }
    // The effective worker backend wins over stale adjacent decoder IDs.
    write(
        "tokenizer_config.json",
        json!({"added_tokens_decoder":{"151644":{"content":"<|im_start|>","special":true}}}),
    );
    let bytes =
        synthetic_checkpoint_vocab(12, &[(7, "<|im_start|>", true)]).to_string();
    assert_eq!(
        decode("opaque", 100, vec![11], Some(bytes.as_bytes())).stop_ids(true),
        vec![11, 7]
    );

    write(
        "tokenizer.json",
        synthetic_checkpoint_vocab(200_027, &[(11, "<custom_eos>", false),(199_999, "<|endoftext|>", true),
                (200_019,"<|assistant|>",true),(200_020,"<|end|>",true),(200_021,"<|user|>",true),
                (200_022,"<|system|>",true),(200_023,"<|tool|>",true),(200_025,"<|tool_call|>",true),(200_026,"<|/tool_call|>",true)]),
    );
    write(
        "special_tokens_map.json",
        json!({"eos_token":"<|endoftext|>","unk_token":"<|endoftext|>"}),
    );
    write(
        "tokenizer_config.json",
        json!({"added_tokens_decoder":{
            "199999":{"content":"<|endoftext|>","special":true},
            "200019":{"content":"<|assistant|>","special":true},"200020":{"content":"<|end|>","special":true},
            "200021":{"content":"<|user|>","special":true},"200022":{"content":"<|system|>","special":true},"200023":{"content":"<|tool|>","special":true},
            "200025":{"content":"<|tool_call|>","special":true},"200026":{"content":"<|/tool_call|>","special":true}
        }}),
    );
    let phi = decode("Phi-4-mini", 200_064, vec![200_020, 199_999], None);
    assert_eq!(phi.stop_ids(false), vec![200_020, 199_999]);
    assert_eq!(
        phi.stop_ids(true),
        vec![200_020, 199_999, 200_021, 200_019, 200_022, 200_023]
    );
    assert_eq!(phi.tool_call_open(), Some(200_025));
    assert_eq!(phi.tool_call_close(), Some(200_026));
    assert!(matches!(
        ObservedStopReason::classify(&phi, 200_023.into()),
        ObservedStopReason::NextRoleTurnLeak { .. }
    ));
    assert!(matches!(
        ObservedStopReason::classify(&phi, 199_999.into()),
        ObservedStopReason::EndOfTextToken { .. }
    ));

    write(
        "tokenizer_config.json",
        json!({"chat_template":"{# <|tool|> #}{% for m in messages %}{{ '<|' ~ m.role ~ '|>' ~ m.content }}{% endfor %}{{ '<|assistant|>' }}"}),
    );
    write(
        "special_tokens_map.json",
        json!({"eos_token":{"content":"<custom_eos>"}}),
    );
    write("tokenizer.json", synthetic_checkpoint_vocab(16, &[(11, "<custom_eos>", false)]));
    let falcon = decode("Falcon3", 131_072, vec![], None);
    assert_eq!(falcon.stop_ids(true), vec![11]);
    for (text, leak) in [
        ("user", false),
        ("literal <|im_start|>", false),
        ("answer\n<|user|>\nfollowup", true),
    ] {
        let obs = ModelObservation::from_generation(&falcon,
            text.into(),
            vec![2051, 2115, 5517],
            GenerationStopReason::StopToken { token_id: 11 },
            budget,
        );
        assert_eq!(obs.emitted_role_turn_leak(), leak);
    }

    // The model name and a wide vocabulary do not attest any role boundary.
    assert_eq!(
        decode("Qwen3.5", 248_320, vec![11], None).stop_ids(true),
        vec![11]
    );
}

#[test]
fn effective_worker_tokenizer_excludes_unmatched_local_eos_and_role_ids() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path();
    fs::write(
        input.join("config.json"),
        r#"{"vocab_size":100,"eos_token_id":42}"#,
    )
    .unwrap();
    fs::write(
        input.join("generation_config.json"),
        r#"{"eos_token_id":42}"#,
    )
    .unwrap();
    fs::write(
        input.join("tokenizer_config.json"),
        r#"{"eos_token":"ordinary"}"#,
    )
    .unwrap();
    fs::write(
        input.join("tokenizer.json"),
        r#"{"added_tokens":[{"id":23,"content":"<|im_start|>","special":true}]}"#,
    )
    .unwrap();
    let actual = synthetic_checkpoint_vocab(43, &[(42,"ordinary",false),(7,"<|im_start|>",true)]).to_string();
    let mut worker = tokenizer_worker(input, &actual);
    worker.provenance.measured_hello = Some(synth_hello("opaque", 100, vec![11]));
    worker.provenance.resolved_model_path = Some(input.to_string_lossy().into_owned());
    let (stops, _) = crate::wsm_cli::worker_tokenizer(
        &mut worker,
        "opaque",
        false,
        RoleBoundaryRequirement::GradeDecoded,
    )
    .unwrap();
    assert_eq!(stops.stop_ids(true), vec![11, 7]);
}

fn tokenizer_worker(input: &Path, actual: &str) -> StdioQwenWorkerClient {
    let script = input.join("worker.py");
    fs::write(&script, format!(r#"import json,sys
data = b'{actual}'
for line in sys.stdin:
    req=json.loads(line)
    assert req["op"]=="effective_tokenizer_chunk"
    print(json.dumps(dict(status="effective_tokenizer_chunk",total_bytes=len(data),hex=data.hex())),flush=True)
"#)).unwrap();
    let mut worker =
        StdioQwenWorkerClient::spawn_shell(&format!("exec python3 -u {:?}", script)).unwrap();
    worker.provenance.effective_tokenizer_sha256 =
        Some(hex::encode(Sha256::digest(actual.as_bytes())));
    worker
}

#[test]
fn falcon_role_grades_require_bound_evidence_and_custody_requires_atomic_stops() {
    use crate::wsm_cli::{worker_tokenizer, RoleBoundaryRequirement::*};
    use portia_worlds_extra::category::{
        generate_discourse_twin_pair, synthesize_reference_discourse_observation,
        CategoryDomainKind, CategoryGrader, CategoryPartition, CategoryWorldSpec,
        DiscourseTwinRecipe, GenerationTokenBudget, LatentRootId, StandardCategoryGrader,
        TerminationVerdict, ToolCreditPolicy,
    };
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path();
    let actual = synthetic_checkpoint_vocab(12, &[(11,"<|endoftext|>",true)]).to_string();
    let mut worker = tokenizer_worker(input, &actual);
    let instruct = "tiiuae/Falcon3-3B-Instruct";
    let base = "tiiuae/Falcon3-3B-Base";
    let generic = "custom/llama";
    worker.provenance.measured_hello = Some(synth_hello(generic, 131_072, vec![11]));
    for use_case in [GradeDecoded, StopOnRoleToken] {
        let error = worker_tokenizer(&mut worker, instruct, false, use_case).unwrap_err();
        assert!(error
            .to_string()
            .contains("role-boundary evidence unavailable"));
    }
    let (stops, _) = worker_tokenizer(&mut worker, instruct, false, StopTokensOnly).unwrap();
    assert_eq!(stops.stop_ids(false), vec![11]);

    fs::write(
        input.join("config.json"),
        r#"{"model_type":"llama","eos_token_id":11}"#,
    )
    .unwrap();
    fs::write(input.join("tokenizer.json"), &actual).unwrap();
    fs::write(
        input.join("tokenizer_config.json"),
        r#"{"eos_token":"<|endoftext|>"}"#,
    )
    .unwrap();
    let matched_hello = |family| {
        let mut hello = synth_hello(family, 131_072, vec![11]);
        (hello.config_sha256, hello.tokenizer_sha256) =
            portia_arch::model_identity::compute_raw_config_and_tokenizer_digests(input).unwrap();
        hello
    };
    worker.provenance.resolved_model_path = Some(input.to_string_lossy().into_owned());
    for name in [generic, instruct] {
        worker.provenance.measured_hello = Some(matched_hello(name));
        let error = worker_tokenizer(&mut worker, instruct, false, GradeDecoded).unwrap_err();
        assert!(error
            .to_string()
            .contains("role-boundary evidence unavailable"));
    }
    let pair = generate_discourse_twin_pair(
        LatentRootId::new(
            CategoryPartition::CalibrationFit,
            CategoryDomainKind::Discourse,
            808,
            1,
        ),
        DiscourseTwinRecipe::CompletionBoundarySingleVsMulti,
    );
    let CategoryWorldSpec::Discourse(world) = &pair.left else {
        unreachable!()
    };
    let reference = synthesize_reference_discourse_observation(world);
    let grade = |tokens: &ResolvedStopProfile, appended: &str| {
        let obs = ModelObservation::from_generation(tokens,
            format!("{}{}", reference.response_text, appended),
            vec![2051, 2115, 5517, 100846],
            GenerationStopReason::StopToken { token_id: 11 },
            GenerationTokenBudget(96),
        );
        StandardCategoryGrader
            .grade_discourse(world, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall)
            .termination
    };
    // The historical Base worker's attested identity and role-free checkpoint
    // config preserve its sole EOS. Ordinary pieces do not induce a role.
    worker.provenance.measured_hello = Some(matched_hello(base));
    let (stops, _) = worker_tokenizer(&mut worker, base, false, StopOnRoleToken).unwrap();
    assert_eq!(stops.stop_ids(true), vec![11]);
    assert_eq!(grade(&stops, ""), TerminationVerdict::CleanStop);

    let template = "{{ '<|system|>' }} {{ '<|user|>' }} {{ '<|assistant|>' }}";
    fs::write(
        input.join("tokenizer_config.json"),
        serde_json::json!({"chat_template": template}).to_string(),
    )
    .unwrap();
    worker.provenance.measured_hello = Some(matched_hello(generic));
    let (stops, _) = worker_tokenizer(&mut worker, instruct, false, GradeDecoded).unwrap();
    assert_eq!(stops.stop_ids(true), vec![11]);
    for fragment in ["<", "|", "assistant", "|>"] {
        assert_eq!(grade(&stops, fragment), TerminationVerdict::CleanStop);
    }
    for marker in ["<|system|>", "<|user|>", "<|assistant|>"] {
        assert_eq!(
            grade(&stops, marker),
            TerminationVerdict::NextTurnRoleHallucination
        );
    }
    let error = worker_tokenizer(&mut worker, instruct, false, StopOnRoleToken).unwrap_err();
    assert!(error.to_string().contains("atomic early stop unsupported"));
}

#[test]
fn decoder_cannot_reassign_an_ordinary_bpe_id_to_a_role() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("tokenizer.json"),
        synthetic_checkpoint_vocab(8, &[(7,"ordinary",false)]).to_string(),
    )
    .unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"7":{"content":"<|im_start|>","special":true}}}"#,
    )
    .unwrap();
    let error = ResolvedStopProfile::from_checkpoint(
        Some(dir.path()),
        None,
        None,
        RoleBoundaryRequirement::GradeDecoded,
    )
    .unwrap_err();
    assert!(error.to_string().contains("conflict"));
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
                    "stop_reason": {"kind": "stop_delimiter"},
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
            "stop_reason": {"kind": "stop_token", "token_id": 151643},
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
