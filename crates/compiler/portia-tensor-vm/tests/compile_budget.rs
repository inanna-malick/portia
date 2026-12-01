//! Wall-clock budgets run apart from the CPU-heavy randomized property suite.

use portia_tensor_vm::{
    compile_bpe_chunk_lexer_from_tokenizer_json, compile_tensor_vm_from_tokenizer_json,
    NormWeightKind, TensorVmBundle, TensorVmConfig,
};
use std::time::Instant;

#[test]
fn hf_tokenizer_json_64k_vocab_compiles_under_200ms() {
    let mut vocab_entries = String::with_capacity(1_400_000);
    vocab_entries.push_str("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    let mut id = 0u32;
    for b in 33u8..=126u8 {
        if b == b'"' || b == b'\\' {
            continue;
        }
        if id > 0 {
            vocab_entries.push(',');
        }
        vocab_entries.push_str(&format!("\"{}\":{id}", b as char));
        id += 1;
    }
    vocab_entries.push_str(&format!(
        ",\"\\u0120\":{id},\"\\u010a\":{},\"\\\"\":{},\"\\\\\":{}",
        id + 1,
        id + 2,
        id + 3
    ));
    id += 4;
    while id < 65_530 {
        vocab_entries.push_str(&format!(",\"\\u0120tok_{id}\":{id}"));
        id += 1;
    }
    vocab_entries.push_str(
        "}},\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[\
        {\"id\":65530,\"content\":\"<|endoftext|>\",\"special\":true},\
        {\"id\":65531,\"content\":\"<|im_start|>\",\"special\":true},\
        {\"id\":65532,\"content\":\"<|im_end|>\",\"special\":true}]}",
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let tok_path = tmp.path().join("tokenizer.json");
    std::fs::write(&tok_path, vocab_entries).expect("write tokenizer.json");

    let t0 = Instant::now();
    let lex_only =
        compile_bpe_chunk_lexer_from_tokenizer_json(&tok_path, &[]).expect("compile 65k HF lexer");
    let lex_elapsed = t0.elapsed();
    // Strict `< 0.20s` budget in release (`~0.015s`), relaxed to `< 0.30s` under unoptimized `-O0` debug + parallel test load.
    let budget = if cfg!(debug_assertions) { 0.30 } else { 0.20 };
    assert!(
        lex_elapsed.as_secs_f64() < budget,
        "65k HF lexer compilation took {:.3}s (exceeded {budget:.2}s budget)",
        lex_elapsed.as_secs_f64()
    );
    assert_eq!(lex_only.vocab_size, 65_533);

    let bundle = compile_tensor_vm_from_tokenizer_json(&tok_path, TensorVmConfig::default())
        .expect("compile 65k HF bundle");
    assert_eq!(bundle.lexer.vocab_size, 65_533);
    assert!(bundle.manifest.core_vm_tables_bytes < 1_000_000);

    // Roundtrip save & SHA-256 verified reload:
    let bdir = tmp.path().join("bundle");
    bundle.save_to_dir(&bdir).expect("save bundle");
    let reloaded = TensorVmBundle::load_from_dir(&bdir).expect("reload bundle");
    assert_eq!(reloaded.manifest, bundle.manifest);
    assert_eq!(reloaded.lexer.lexer_table, bundle.lexer.lexer_table);
}

#[test]
fn universal_ifeval_64k_hf_bundle_budget_and_roundtrip() {
    let mut vocab_entries = String::with_capacity(1_400_000);
    vocab_entries.push_str("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    let mut id = 0u32;
    for b in 33u8..=126u8 {
        if b == b'"' || b == b'\\' {
            continue;
        }
        if id > 0 {
            vocab_entries.push(',');
        }
        vocab_entries.push_str(&format!("\"{}\":{id}", b as char));
        id += 1;
    }
    vocab_entries.push_str(&format!(
        ",\"\\u0120\":{id},\"\\u010a\":{},\"\\\"\":{},\"\\\\\":{}",
        id + 1,
        id + 2,
        id + 3
    ));
    id += 4;
    for w in [
        "\\u0120commas",
        "\\u0120lowercase",
        "\\u0120uppercase",
        "\\u0120quotes",
        "\\u0120postscript",
        "\\u0120json",
        "\\u0120paragraphs",
        "\\u0120bullet",
        "\\u0120highlighted",
        "\\u0120words",
        "\\u0120sentences",
        "assistant",
    ] {
        vocab_entries.push_str(&format!(",\"{w}\":{id}"));
        id += 1;
    }
    while id < 65_528 {
        vocab_entries.push_str(&format!(",\"\\u0120tok_{id}\":{id}"));
        id += 1;
    }
    vocab_entries.push_str(
        "}},\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[\
        {\"id\":65528,\"content\":\"<think>\",\"special\":true},\
        {\"id\":65529,\"content\":\"</think>\",\"special\":true},\
        {\"id\":65530,\"content\":\"<|endoftext|>\",\"special\":true},\
        {\"id\":65531,\"content\":\"<|im_start|>\",\"special\":true},\
        {\"id\":65532,\"content\":\"<|im_end|>\",\"special\":true}]}",
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let tok_path = tmp.path().join("tokenizer.json");
    std::fs::write(&tok_path, vocab_entries).expect("write tokenizer.json");

    let t0 = Instant::now();
    let bundle = compile_tensor_vm_from_tokenizer_json(
        &tok_path,
        TensorVmConfig::ifeval_universal(NormWeightKind::OnePlusOffset),
    )
    .expect("compile universal IFEval 65k HF bundle");
    let elapsed = t0.elapsed();
    // Strict `< 0.20s` full-bundle budget in `--release`, relaxed to `< 1.0s` under `-O0` debug + parallel proptest load.
    let budget = if cfg!(debug_assertions) { 1.00 } else { 0.20 };
    assert!(
        elapsed.as_secs_f64() < budget,
        "universal IFEval 65k compile took {:.3}s (> {budget:.2}s)",
        elapsed.as_secs_f64()
    );
    assert!(
        bundle.manifest.core_vm_tables_bytes < 1_000_000,
        "core_vm_tables_bytes = {} >= 1 MB",
        bundle.manifest.core_vm_tables_bytes
    );

    let bdir = tmp.path().join("ifeval_bundle");
    bundle.save_to_dir(&bdir).expect("save bundle");
    let reloaded = TensorVmBundle::load_from_dir(&bdir).expect("reload bundle");
    assert_eq!(reloaded.manifest, bundle.manifest);
    assert_eq!(reloaded.mealy, bundle.mealy);
}

#[test]
fn export_universal_ifeval_bundle_when_env_set() {
    let Ok(tok_path) = std::env::var("PORTIA_EXPORT_IFEVAL_TOK_JSON") else {
        return;
    };
    let out_dir = std::env::var("PORTIA_EXPORT_IFEVAL_OUT_DIR")
        .expect("PORTIA_EXPORT_IFEVAL_OUT_DIR must be set with PORTIA_EXPORT_IFEVAL_TOK_JSON");
    let bundle = compile_tensor_vm_from_tokenizer_json(
        std::path::Path::new(&tok_path),
        TensorVmConfig::ifeval_universal(NormWeightKind::Direct),
    )
    .expect("compile universal IFEval bundle");
    bundle
        .save_to_dir(std::path::Path::new(&out_dir))
        .expect("save universal IFEval bundle");
}

#[test]
fn lexer_uses_checkpoint_decoder_for_role_tokens_and_literal_added_pieces() {
    use portia_tensor_vm::lexer::{parse_hf_tokenizer_json_entries, parse_hf_tokenizer_json_str};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(
        &path,
        r#"{"model":{"vocab":{"Ġ0":0}},"decoder":{"type":"ByteLevel"}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{
        "1":{"content":"<|im_end|>","special":true},"2":{"content":"Ġ","special":false},
        "3":{"content":"</think>","special":true}}}"#,
    )
    .unwrap();
    let entries = parse_hf_tokenizer_json_entries(&path, &[]).unwrap();
    assert_eq!(entries[0].piece_bytes, b" 0");
    assert!(entries[1].is_stop && entries[1].is_special);
    assert_eq!(entries[2].piece_bytes, "Ġ".as_bytes());
    assert!(!entries[2].is_special);
    assert!(entries[3].is_special && !entries[3].is_stop);
    assert!(
        parse_hf_tokenizer_json_str(r#"{"model":{"vocab":{"x":4294967295}}}"#, &[], "remote")
            .is_err()
    );
}
