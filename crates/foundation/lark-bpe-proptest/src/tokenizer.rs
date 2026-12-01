use crate::{GrammarHarnessError, TokenizerHarness};
use serde_json::Value;
use std::{collections::HashSet, path::Path, sync::Arc};
use toktrie::{TokRxInfo, TokTrie, TokenizerEnv};
use toktrie_hf_tokenizers::ByteTokenizer;

const EOS_ID: u32 = 256;
const INKLING_NATURAL_VOCAB_LIMIT: u64 = 199_998;
const INKLING_ENDOFTEXT_ID: u64 = 199_999;
const SYNTHETIC_INKLING_UNUSED_199998: &str = "\x00__llg_unused_199998__\x00";
const SYNTHETIC_INKLING_EOS: &str = "\x00__llg_eos__\x00";
const EOS_NAMES: &[&str] = &[
    "</s>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<｜end▁of▁sentence｜>",
    "<eos>",
    SYNTHETIC_INKLING_EOS,
];

struct SyntheticBpeEnv {
    trie: TokTrie,
}

pub(crate) fn is_eos_token(trie: &TokTrie, token_id: u32) -> bool {
    trie.eos_tokens().contains(&token_id)
}

pub(crate) fn is_ordinary_payload_token(trie: &TokTrie, token_id: u32) -> bool {
    if token_id as usize >= trie.vocab_size() || is_eos_token(trie, token_id) {
        return false;
    }
    let token_bytes = trie.token(token_id);
    !(token_bytes.is_empty()
        || token_bytes.len() > 1 && token_bytes[0] == TokTrie::SPECIAL_TOKEN_MARKER)
}

impl TokenizerEnv for SyntheticBpeEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, mut bytes: &[u8]) -> Vec<u32> {
        let mut tokens = Vec::new();
        while !bytes.is_empty() {
            let (token, len) = self.trie.prefix_token_id(bytes);
            let (token, len) = if !is_ordinary_payload_token(&self.trie, token) {
                (u32::from(bytes[0]), 1)
            } else {
                (token, len)
            };
            tokens.push(token);
            bytes = &bytes[len..];
        }
        tokens
    }

    fn tokenize_is_canonical(&self) -> bool {
        // Longest-prefix matching defines this synthetic tokenizer's canonical split.
        true
    }
}

fn init_error(error: impl std::fmt::Display) -> GrammarHarnessError {
    GrammarHarnessError::TokenizerInit(error.to_string())
}

fn initialize<T>(
    f: impl FnOnce() -> Result<T, GrammarHarnessError>,
) -> Result<T, GrammarHarnessError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("tokenizer dependency panicked");
        init_error(message)
    })?
}

fn identified_eos(json: &Value) -> Result<u32, GrammarHarnessError> {
    let mut eos = None;
    for token in json["added_tokens"].as_array().into_iter().flatten() {
        if token["content"]
            .as_str()
            .is_some_and(|name| EOS_NAMES.contains(&name))
        {
            let id = token["id"]
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| init_error("recognized EOS has no valid token ID"))?;
            // The adapter scans added tokens in ascending ID order: the last wins.
            eos = Some(eos.map_or(id, |previous: u32| previous.max(id)));
        }
    }
    eos.ok_or_else(|| init_error("tokenizer has no recognized EOS added token"))
}

/// Replace Inkling `tml_v0` `<|unused|>` (`199_998`) and `<|endoftext|>` (`199_999`) with
/// NUL-guarded synthetic special placeholders (`"\x00__llg_unused_199998__\x00"` and
/// `"\x00__llg_eos__\x00"`) while stripping all control tokens `> 199_999`, so `0..=199_999`
/// stays contiguous with `tok_eos == 199_999` and source files containing literal
/// `"<|endoftext|>"` or `"<|unused|>"` tokenize strictly into plain BPE `< 199_998` (`D-10`,
/// `ADR-06`, `ADR-12`).
fn normalize_inkling_reserved_special_tokens(json: &mut Value) -> Option<Vec<u8>> {
    let natural_vocab_count = json
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
        .map_or(0, |v| {
            v.values()
                .filter(|val| {
                    val.as_u64()
                        .is_some_and(|tid| tid < INKLING_NATURAL_VOCAB_LIMIT)
                })
                .count() as u64
        });
    let has_inkling_eos = json["added_tokens"].as_array().is_some_and(|arr| {
        arr.iter().any(|entry| {
            entry.get("id").and_then(Value::as_u64) == Some(INKLING_ENDOFTEXT_ID)
                && entry
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|c| c == "<|endoftext|>" || c == SYNTHETIC_INKLING_EOS)
        })
    });
    if natural_vocab_count != INKLING_NATURAL_VOCAB_LIMIT || !has_inkling_eos {
        return None;
    }

    if let Some(vocab) = json
        .get_mut("model")
        .and_then(|m| m.get_mut("vocab"))
        .and_then(Value::as_object_mut)
    {
        vocab.retain(|_, val| {
            val.as_u64()
                .is_some_and(|tid| tid < INKLING_NATURAL_VOCAB_LIMIT)
        });
    }

    let added = json.get_mut("added_tokens")?.as_array_mut()?;
    added.retain(|entry| {
        let id = entry.get("id").and_then(Value::as_u64);
        id.is_some_and(|tid| tid < INKLING_NATURAL_VOCAB_LIMIT)
    });
    added.push(serde_json::json!({
        "id": INKLING_NATURAL_VOCAB_LIMIT,
        "content": SYNTHETIC_INKLING_UNUSED_199998,
        "special": true,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
    }));
    added.push(serde_json::json!({
        "id": INKLING_ENDOFTEXT_ID,
        "content": SYNTHETIC_INKLING_EOS,
        "special": true,
        "single_word": false,
        "lstrip": false,
        "rstrip": false,
        "normalized": false,
    }));
    serde_json::to_vec(json).ok()
}

impl TokenizerHarness {
    /// Access the underlying `TokEnv`.
    #[must_use]
    pub const fn tok_env(&self) -> &toktrie::TokEnv {
        &self.tok_env
    }

    /// Load an HF byte-level or byte-fallback tokenizer with an identifiable EOS. A
    /// checkpoint directory or its `tokenizer.json` includes the adjacent decoder table.
    /// Padding and truncation are disabled so verification sees the complete input.
    pub fn from_hf_tokenizer_json(path: &Path) -> Result<Self, GrammarHarnessError> {
        let bytes = safetensors_surgeon::read_checkpoint_tokenizer(path).map_err(init_error)?;
        Self::from_hf_tokenizer_json_bytes(&bytes)
    }

    /// Build the grammar tokenizer from the same checkpoint bytes used by a caller's BPE encoder.
    pub fn from_hf_tokenizer_json_bytes(bytes: &[u8]) -> Result<Self, GrammarHarnessError> {
        let mut json: Value = serde_json::from_slice(bytes).map_err(init_error)?;
        let normalized_bytes = normalize_inkling_reserved_special_tokens(&mut json);
        let is_inkling_synthetic_eos = normalized_bytes.is_some();
        let effective_bytes = normalized_bytes.as_deref().unwrap_or(bytes);
        let eos = identified_eos(&json)?;
        initialize(|| {
            let mut tokenizer =
                ByteTokenizer::from_json_bytes(effective_bytes).map_err(init_error)?;
            if eos >= tokenizer.tokrx_info().vocab_size {
                return Err(init_error("tokenizer EOS metadata is inconsistent"));
            }
            if is_inkling_synthetic_eos {
                tokenizer.set_eos_token(eos);
            }
            let info = tokenizer.tokrx_info();
            if info.tok_eos != eos {
                return Err(init_error("tokenizer EOS metadata is inconsistent"));
            }
            tokenizer.hf_tokenizer.with_padding(None);
            tokenizer
                .hf_tokenizer
                .with_truncation(None)
                .map_err(init_error)?;
            let tok_env = tokenizer.into_tok_env(None).map_err(init_error)?;
            if !tok_env.tok_trie().is_special_token(eos) {
                return Err(init_error(
                    "EOS token must have a special-token representation",
                ));
            }
            Ok(Self { tok_env })
        })
    }

    /// Create a longest-prefix byte tokenizer. IDs 0..=255 are the corresponding
    /// bytes, EOS is 256, and distinct multi-byte merges follow in input order.
    /// Empty and single-byte merges are ignored; marker-prefixed merges are errors.
    pub fn synthetic_byte_bpe(
        extra_merged_tokens: &[Vec<u8>],
        eos_token_bytes: &[u8],
    ) -> Result<Self, GrammarHarnessError> {
        if eos_token_bytes.is_empty() {
            return Err(init_error("EOS spelling must not be empty"));
        }
        let mut eos = eos_token_bytes.to_vec();
        if eos[0] != TokTrie::SPECIAL_TOKEN_MARKER || eos.len() == 1 {
            eos.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
        }
        let mut words: Vec<_> = (0..=255).map(|byte| vec![byte]).collect();
        words.push(eos);
        let mut seen = HashSet::new();
        for token in extra_merged_tokens.iter().filter(|token| token.len() > 1) {
            if token[0] == TokTrie::SPECIAL_TOKEN_MARKER {
                return Err(init_error(
                    "merged tokens must not start with the special marker",
                ));
            }
            if seen.insert(token) {
                words.push(token.clone());
            }
        }
        let vocab_size = u32::try_from(words.len()).map_err(init_error)?;
        // TokTrie reserves the all-ones value of its 24-bit token-ID field.
        if vocab_size > 0x00ff_ffff {
            return Err(init_error(
                "vocabulary exceeds toktrie's token-ID representation",
            ));
        }
        words.iter().try_fold(0_u32, |total, word| {
            let len = u32::try_from(word.len()).map_err(init_error)?;
            total
                .checked_add(len)
                .ok_or_else(|| init_error("token bytes exceed toktrie's offset representation"))
        })?;
        initialize(|| {
            let trie = TokTrie::from(&TokRxInfo::new(vocab_size, EOS_ID), &words);
            Ok(Self {
                tok_env: Arc::new(SyntheticBpeEnv { trie }),
            })
        })
    }

    /// Encode using the environment's canonical tokenizer without adding EOS.
    /// HF normalization and literal special-token recognition remain observable;
    /// string verification rejects encodings that do not preserve ordinary bytes.
    pub fn tokenize_str(&self, text: &str) -> Vec<u32> {
        self.tok_env.tokenize(text)
    }
}

/// A complete dense WordLevel checkpoint for testing real tokenizer row identities at
/// arbitrary offsets. Named pieces can be marked ordinary or special independently.
pub fn synthetic_checkpoint_vocab(size: u32, bindings: &[(u32, &str, bool)]) -> Value {
    let named: std::collections::BTreeMap<_, _> =
        bindings.iter().map(|&(id, name, _)| (id, name)).collect();
    let vocab: serde_json::Map<_, _> = (0..size).map(|id| {
        (named.get(&id).map_or_else(|| format!("row{id}"), |s| (*s).into()), id.into())
    }).collect();
    let added: Vec<_> = bindings.iter().map(|&(id, content, special)| serde_json::json!({
        "id": id, "content": content, "special": special, "normalized": !special,
        "single_word": false, "lstrip": false, "rstrip": false
    })).collect();
    serde_json::json!({"version":"1.0", "added_tokens":added, "model":{
        "type":"WordLevel","vocab":vocab,"unk_token":"row0"
    }})
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    #[test]
    fn secondary_eos_is_terminal_and_never_ordinary_payload() {
        use crate::{GrammarUnderTest, GrammarVerifier, TraceVerdict};
        use proptest::{
            strategy::{Strategy, ValueTree},
            test_runner::{Config, TestRunner},
        };
        let base = TokenizerHarness::synthetic_byte_bpe(&[b"end".to_vec()], b"<eos>").unwrap();
        let trie = base.tok_env().tok_trie().with_eos_tokens(&[256, 257]);
        assert!(is_eos_token(&trie, 257));
        assert!(!is_ordinary_payload_token(&trie, 257));
        assert!(is_ordinary_payload_token(&trie, 255));
        assert!(!is_ordinary_payload_token(&trie, u32::MAX));
        let harness = TokenizerHarness {
            tok_env: Arc::new(toktrie::TokEnvWithTrie::new(base.tok_env().clone(), trie)),
        };
        let verifier =
            GrammarVerifier::new(harness.clone(), GrammarUnderTest::Regex("ok".into())).unwrap();
        for eos in [256, 257] {
            assert!(verifier
                .verify_token_sequence(&[111, 107, eos])
                .unwrap()
                .is_accepted());
            assert!(matches!(
                verifier
                    .verify_token_sequence(&[111, 107, eos, 97])
                    .unwrap(),
                TraceVerdict::MaskRejectedAtStep { step_index: 3, .. }
            ));
        }
        assert!(matches!(
            verifier.verify_string_under_partition("okend", &[111, 107, 257]),
            Err(GrammarHarnessError::PartitionBytesMismatch)
        ));
        assert!(matches!(
            verifier.verify_string_greedy("okend"),
            Err(GrammarHarnessError::PartitionBytesMismatch)
        ));
        let strategy = crate::strategies::arb_token_partition_for_bytes(harness, b"end".to_vec());
        let mut runner = TestRunner::new(Config {
            failure_persistence: None,
            ..Config::default()
        });
        for _ in 0..128 {
            assert_eq!(
                strategy.new_tree(&mut runner).unwrap().current(),
                vec![101, 110, 100]
            );
        }
    }

    fn hf_fixture() -> Value {
        json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{"id": 3, "content": "<eos>", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": false,
                "vocab": {"a": 0, "b": 1, "ab": 2, "<eos>": 3},
                "merges": ["a b"]}
        })
    }

    fn load_json(json: &Value) -> Result<TokenizerHarness, GrammarHarnessError> {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        serde_json::to_writer(&mut file, json).unwrap();
        TokenizerHarness::from_hf_tokenizer_json(file.path())
    }

    #[test]
    fn checkpoint_loader_merges_split_decoder_while_backend_bytes_remain_standalone() {
        let dir = tempfile::tempdir().unwrap();
        let raw = serde_json::to_vec(&hf_fixture()).unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), &raw).unwrap();
        let cfg = json!({"added_tokens_decoder": {"4": {
            "content": "</think>", "special": false, "normalized": false
        }}});
        std::fs::write(dir.path().join("tokenizer_config.json"), cfg.to_string()).unwrap();
        let raw = TokenizerHarness::from_hf_tokenizer_json_bytes(&raw).unwrap();
        let effective = TokenizerHarness::from_hf_tokenizer_json(dir.path()).unwrap();
        assert_eq!(raw.tok_env().tok_trie().vocab_size(), 4);
        assert_eq!(effective.tok_env().tok_trie().vocab_size(), 5);
        assert_eq!(effective.tokenize_str("</think>"), [4]);
        assert_eq!(effective.tok_env().tok_trie().decode(&[4]), b"</think>");
    }

    #[test]
    #[ignore = "requires local Qwen3 and Qwen3.5 Base tokenizer checkpoints"]
    fn native_qwen_decoder_matches_pretrained_controls() {
        for (env, width, controls, mode) in [
            ("PORTIA_QWEN3_BASE_TOKENIZER", 151_669, 151_665, 22_808),
            ("PORTIA_WIRE_BASELINE_BASE_TOKENIZER", 248_077, 248_066, 22_098),
        ] {
            let path = std::env::var_os(env).expect(env);
            let harness = TokenizerHarness::from_hf_tokenizer_json(Path::new(&path)).unwrap();
            assert_eq!(harness.tok_env().tok_trie().vocab_size(), width);
            for (offset, piece) in ["<tool_response>", "</tool_response>", "<think>", "</think>"].iter().enumerate() {
                let id = controls + offset as u32;
                assert_eq!(harness.tokenize_str(piece), [id]);
                assert_eq!(harness.tok_env().tok_trie().decode(&[id]), piece.as_bytes());
            }
            assert_eq!(harness.tokenize_str("\n\n[MODE:"), [271, 58, mode, 25]);
        }
    }

    #[test]
    fn synthetic_bytes_ids_and_longest_prefix_are_stable() {
        let harness = TokenizerHarness::synthetic_byte_bpe(
            &[
                b"ab".to_vec(),
                b"abc".to_vec(),
                b"ab".to_vec(),
                vec![],
                vec![b'a'],
            ],
            b"<eos>",
        )
        .unwrap();
        let trie = harness.tok_env().tok_trie();
        assert_eq!(trie.vocab_size(), 259);
        assert_eq!(trie.eos_token(), EOS_ID);
        for byte in 0..=255 {
            assert_eq!(trie.token(byte), &[byte as u8]);
        }
        assert_eq!(harness.tokenize_str("abcabz"), [258, 257, b'z' as u32]);
        assert!(harness.tok_env().tokenize_is_canonical());
    }

    #[test]
    fn eos_spelling_is_not_content_and_marker_only_eos_is_distinct() {
        for eos in [&b"<eos>"[..], &b"\xff<eos>"[..], &b"\xff"[..]] {
            let harness = TokenizerHarness::synthetic_byte_bpe(&[], eos).unwrap();
            let trie = harness.tok_env().tok_trie();
            assert!(trie.is_special_token(EOS_ID));
            assert_ne!(trie.token(EOS_ID), trie.token(255));
            let encoded = harness.tokenize_str("<eos>");
            assert!(!encoded.contains(&EOS_ID));
            assert_eq!(trie.decode(&encoded), b"<eos>");
        }
        let harness = TokenizerHarness::synthetic_byte_bpe(&[b"abcd".to_vec()], b"ab").unwrap();
        assert_eq!(harness.tok_env().tokenize_bytes(b"\xffabcd"), [255, 257]);
    }

    #[test]
    fn synthetic_rejects_empty_eos_and_special_merges() {
        for result in [
            TokenizerHarness::synthetic_byte_bpe(&[], b""),
            TokenizerHarness::synthetic_byte_bpe(&[b"\xff<special>".to_vec()], b"<eos>"),
        ] {
            assert!(matches!(result, Err(GrammarHarnessError::TokenizerInit(_))));
        }
    }

    #[test]
    fn synthetic_merges_accept_partial_utf8() {
        let harness =
            TokenizerHarness::synthetic_byte_bpe(&[vec![0xf0, 0x9f], vec![0xa6, 0x80]], b"<eos>")
                .unwrap();
        assert_eq!(harness.tokenize_str("🦀"), [257, 258]);
    }

    #[test]
    fn hf_loads_real_bpe_and_retains_literal_special_tokens() {
        let harness = load_json(&hf_fixture()).unwrap();
        assert_eq!(harness.tokenize_str("abab"), [2, 2]);
        assert_eq!(harness.tokenize_str("<eos>"), [3]);
        assert_eq!(harness.tok_env().eos_token(), 3);
    }

    #[test]
    fn replay_offsets_follow_decoded_non_eos_special_tokens() {
        use crate::{GrammarUnderTest, GrammarVerifier};
        let mut json = hf_fixture();
        let mut special = json["added_tokens"][0].clone();
        special["id"] = json!(4);
        special["content"] = json!("<|im_start|>");
        json["added_tokens"].as_array_mut().unwrap().push(special);
        json["model"]["vocab"]["<|im_start|>"] = json!(4);
        let harness = load_json(&json).unwrap();
        assert_eq!(harness.tok_env().tok_trie().decode(&[4]), b"<|im_start|>");
        let verifier = GrammarVerifier::new(
            harness,
            GrammarUnderTest::Lark(r#"start: <|im_start|> ("a" | "b")"#.into()),
        )
        .unwrap();
        let partition = verifier.classify_unforced_trace(&[4, 0]).unwrap();
        assert_eq!(partition.steps[1].byte_offset, 12);
        let fork = verifier
            .first_unforced_divergence(&[4, 0], &[4, 1])
            .unwrap()
            .unwrap();
        assert_eq!((fork.locus_index, fork.byte_offset), (1, 12));
    }

    #[test]
    fn hf_verification_rejects_normalized_bytes_and_literal_eos() {
        let mut json = hf_fixture();
        json["normalizer"] = json!({"type": "Lowercase"});
        let harness = load_json(&json).unwrap();
        assert_eq!(harness.tokenize_str("AB"), [2]);
        let verifier = crate::GrammarVerifier::new(
            harness,
            crate::GrammarUnderTest::Regex("[a-z]+".to_string()),
        )
        .unwrap();
        for text in ["AB", "<eos>"] {
            assert!(matches!(
                verifier.verify_string_greedy(text),
                Err(GrammarHarnessError::PartitionBytesMismatch)
            ));
        }
    }

    #[test]
    fn hf_eos_choice_matches_the_adapters_deterministic_order() {
        let mut json = hf_fixture();
        json["model"]["vocab"]["</s>"] = json!(4);
        let mut additional = json["added_tokens"][0].clone();
        additional["id"] = json!(4);
        additional["content"] = json!("</s>");
        json["added_tokens"]
            .as_array_mut()
            .unwrap()
            .insert(0, additional);
        assert_eq!(load_json(&json).unwrap().tok_env().eos_token(), 4);
    }

    #[test]
    fn hf_disables_padding_and_truncation() {
        let mut json = hf_fixture();
        json["truncation"] = json!({"direction": "Right", "max_length": 1,
            "strategy": "LongestFirst", "stride": 0});
        json["padding"] = json!({"strategy": {"Fixed": 5}, "direction": "Right",
            "pad_to_multiple_of": null, "pad_id": 3, "pad_type_id": 0,
            "pad_token": "<eos>"});
        let harness = load_json(&json).unwrap();
        assert_eq!(harness.tokenize_str("abab"), [2, 2]);
        assert_eq!(harness.tokenize_str("a"), [0]);
    }

    #[test]
    fn hf_rejects_missing_eos_and_unsupported_decoder() {
        let mut missing = hf_fixture();
        missing["added_tokens"] = json!([]);
        let mut unsupported = hf_fixture();
        unsupported["decoder"] = json!({"type": "WordPiece", "prefix": "##", "cleanup": true});
        for json in [missing, unsupported] {
            assert!(matches!(
                load_json(&json),
                Err(GrammarHarnessError::TokenizerInit(_))
            ));
        }
    }

    #[test]
    fn hf_maps_file_and_native_panics_to_initialization_errors() {
        let mut malformed = tempfile::NamedTempFile::new().unwrap();
        malformed.write_all(b"not JSON").unwrap();
        assert!(matches!(
            TokenizerHarness::from_hf_tokenizer_json(malformed.path()),
            Err(GrammarHarnessError::TokenizerInit(_))
        ));
        let mut json = hf_fixture();
        json["decoder"] = json!({"type": "ByteFallback"});
        json["model"]["vocab"]["<0xZZ>"] = json!(4);
        assert!(matches!(
            load_json(&json),
            Err(GrammarHarnessError::TokenizerInit(_))
        ));
        assert!(matches!(
            TokenizerHarness::from_hf_tokenizer_json(Path::new("/nonexistent/tokenizer.json")),
            Err(GrammarHarnessError::TokenizerInit(_))
        ));
    }

    #[test]
    fn hf_replaces_inkling_endoftext_and_unused_with_nul_guarded_synthetic_eos() {
        let mut vocab = serde_json::Map::with_capacity(INKLING_NATURAL_VOCAB_LIMIT as usize);
        let mut next_id = 0usize;
        for ch in 32u8..=126u8 {
            vocab.insert((ch as char).to_string(), json!(next_id));
            next_id += 1;
        }
        for idx in next_id..(INKLING_NATURAL_VOCAB_LIMIT as usize) {
            vocab.insert(format!("tok\t{idx}"), json!(idx));
        }
        let mut json = hf_fixture();
        json["model"]["vocab"] = Value::Object(vocab);
        json["model"]["merges"] = json!([]);
        // HF assigns appended tokens sequentially, including reserved rows between controls.
        json["added_tokens"] = Value::Array(
            (INKLING_NATURAL_VOCAB_LIMIT..=200_028)
                .map(|id| {
                    let content = match id {
                        199_998 => "<|unused|>".to_owned(),
                        199_999 => "<|endoftext|>".to_owned(),
                        200_006 => "<|content_model_end_sampling|>".to_owned(),
                        200_010 => "<|end_message|>".to_owned(),
                        200_028 => "<|begin_of_text|>".to_owned(),
                        _ => format!("<|reserved_{id}|>"),
                    };
                    json!({"id": id, "content": content, "special": true, "single_word": false,
                        "lstrip": false, "rstrip": false, "normalized": false})
                })
                .collect(),
        );
        let harness = load_json(&json).expect("load Inkling-shaped 200k tokenizer");
        assert_eq!(harness.tok_env().eos_token(), 199_999);
        assert!(!is_ordinary_payload_token(
            harness.tok_env().tok_trie(),
            199_998
        ));
        assert!(!is_ordinary_payload_token(
            harness.tok_env().tok_trie(),
            199_999
        ));

        let hostile = "<|endoftext|><|unused|><|end_message|>";
        let encoded = harness.tokenize_str(hostile);
        assert!(!encoded.is_empty());
        assert!(
            encoded
                .iter()
                .all(|&tid| u64::from(tid) < INKLING_NATURAL_VOCAB_LIMIT),
            "literal <|endoftext|> / <|unused|> must tokenize strictly < 199_998, got {encoded:?}"
        );
        let verifier = crate::GrammarVerifier::new(
            harness,
            crate::GrammarUnderTest::Regex("[<|>a-z_]+".to_string()),
        )
        .expect("compile regex verifier");
        assert!(verifier
            .verify_string_greedy(hostile)
            .expect("verify hostile literal special strings")
            .is_accepted());

        if let Some(home) = std::env::var_os("HOME") {
            let snapshots_dir = Path::new(&home)
                .join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
            if let Ok(entries) = std::fs::read_dir(snapshots_dir) {
                for entry in entries.flatten() {
                    let real_tok = entry.path().join("tokenizer.json");
                    if real_tok.is_file() {
                        let real_harness = TokenizerHarness::from_hf_tokenizer_json(&real_tok)
                            .expect("real Inkling-2-Mini tokenizer.json must load cleanly");
                        assert_eq!(real_harness.tok_env().eos_token(), 199_999);
                        let real_ids = real_harness
                            .tokenize_str("fixture containing <|endoftext|> and <|unused|> text");
                        assert!(
                            real_ids
                                .iter()
                                .all(|&tid| u64::from(tid) < INKLING_NATURAL_VOCAB_LIMIT),
                            "real Inkling tokenizer emitted >= 199_998 for literal <|endoftext|>: {real_ids:?}"
                        );
                    }
                }
            }
        }
    }
}
