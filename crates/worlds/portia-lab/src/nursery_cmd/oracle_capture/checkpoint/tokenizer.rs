//! The worker supplies the serialized backend it actually used. Its SHA-256 identifies both
//! the recovery source and the immutable vocabulary used to replay a published capture.
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_arch::bpe_encoder::TokenizerBinding;
use sha2::{Digest, Sha256};
use std::path::Path;

pub(in crate::nursery_cmd::oracle_capture) struct CaptureTokenizer {
    pub(in crate::nursery_cmd::oracle_capture) bytes: Vec<u8>,
    pub(in crate::nursery_cmd::oracle_capture) sha256: String,
    pub(in crate::nursery_cmd::oracle_capture) harness: TokenizerHarness,
}

/// Decode a mode only when the ranked token's actual bytes identify exactly one legal
/// spelling at the mode cursor. A shared prefix (including a space by itself) gives no choice.
pub(in crate::nursery_cmd) fn mode_first_tokens(
    harness: &TokenizerHarness,
) -> std::collections::BTreeMap<u32, portia_core::Mode> {
    use portia_core::Mode;
    let trie = harness.tok_env().tok_trie();
    let max_suffix_bytes = Mode::ALL
        .iter()
        .map(|mode| mode.as_str().len())
        .max()
        .expect("mode labels are nonempty")
        + b"]\n".len();
    (0..trie.info().vocab_size)
        .filter_map(|id| {
            let raw = trie.token(id);
            let spelling = raw.strip_prefix(b" ").unwrap_or(raw);
            if spelling.is_empty() || spelling.len() > max_suffix_bytes {
                return None;
            }
            let mut matches = Mode::ALL.into_iter().filter(|mode| {
                let label = mode.as_str().as_bytes();
                label.starts_with(spelling)
                    || matches!(spelling.strip_prefix(label), Some(b"]" | b"]\n"))
            });
            let mode = matches.next()?;
            matches.next().is_none().then_some((id, mode))
        })
        .collect()
}

/// Mirror the worker's incremental UTF-8 decoder at each physical token boundary.
pub(in crate::nursery_cmd) fn encode_span(
    harness: &TokenizerHarness,
    text: &str,
) -> Result<Vec<(u32, String)>> {
    let ids = harness.tokenize_str(text);
    let trie = harness.tok_env().tok_trie();
    ensure!(
        !ids.is_empty() && trie.decode(&ids) == text.as_bytes(),
        "tokenizer cannot reproduce capture span {text:?}"
    );
    let mut consumed = 0;
    let mut emitted = 0;
    let mut tokens = Vec::with_capacity(ids.len());
    for id in ids {
        consumed += trie.decode(&[id]).len();
        let visible = text.floor_char_boundary(consumed);
        tokens.push((id, text[emitted..visible].to_owned()));
        emitted = visible;
    }
    ensure!(
        emitted == text.len(),
        "capture token partition ended within a UTF-8 scalar"
    );
    Ok(tokens)
}

impl CaptureTokenizer {
    pub(in crate::nursery_cmd::oracle_capture) fn from_export(
        bytes: Vec<u8>,
        sha256: String,
        checkpoint: &Path,
    ) -> Result<Self> {
        ensure!(
            sha256 == format!("{:x}", Sha256::digest(&bytes)),
            "worker tokenizer checksum mismatch"
        );
        let harness = TokenizerHarness::from_hf_tokenizer_json_bytes(&bytes)?;
        let native = safetensors_surgeon::read_checkpoint_tokenizer(checkpoint)?;
        if native != bytes {
            // Transformers can serialize the same tokenizer differently (e.g. BPE merge
            // pairs vs strings). Compare the actual ID-to-byte table, including special
            // markers and EOS, before allowing this checkpoint to supply weight geometry.
            let local = TokenizerHarness::from_hf_tokenizer_json_bytes(&native)?;
            let source = local.tok_env().tok_trie();
            let worker = harness.tok_env().tok_trie();
            ensure!(
                source.vocab_size() == worker.vocab_size()
                    && source.eos_tokens() == worker.eos_tokens(),
                "checkpoint and worker effective vocabularies disagree on width or EOS"
            );
            for id in 0..worker.info().vocab_size {
                ensure!(
                    source.token(id) == worker.token(id),
                    "checkpoint and worker disagree on token {id}"
                );
            }
        }
        Ok(Self {
            bytes,
            sha256,
            harness,
        })
    }

    pub(in crate::nursery_cmd::oracle_capture) fn publish(
        &self,
        capture: &Path,
    ) -> Result<TokenizerBinding> {
        TokenizerBinding::publish(capture, &self.bytes)
    }
}

/// Reopen the tokenizer bound by a published oracle capture. Decode the same bytes that
/// were hashed, independently of today's checkpoint cache or installed Transformers version.
pub fn open_capture_tokenizer(capture: &Path) -> Result<TokenizerHarness> {
    let (_, bytes) = TokenizerBinding::open_optional(capture)?
        .context("capture does not bind an effective tokenizer")?;
    Ok(TokenizerHarness::from_hf_tokenizer_json_bytes(&bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_utf8_emits_completed_scalars_at_their_observed_token() -> Result<()> {
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[vec![b'A', 0xc3]], b"<eos>")?;
        assert_eq!(
            encode_span(&tokenizer, "Aé")?,
            [(257, "A".to_owned()), (0xa9, "é".to_owned())]
        );
        Ok(())
    }

    fn backend(token: &str) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":true},
            "added_tokens": [{"id":1,"content":"<eos>","special":true,"single_word":false,
                "lstrip":false,"rstrip":false,"normalized":false}],
            "model": {"type":"BPE","vocab":{token:0},"merges":[]},
        }))?)
    }

    #[test]
    fn ranks_only_unambiguous_canonical_mode_prefixes_and_framed_suffixes() -> Result<()> {
        use portia_core::Mode;
        let tokens: &[(&[u8], Option<Mode>)] = &[
            (b" Ask", Some(Mode::Ask)),
            (b" Pr", Some(Mode::Probe)),
            (b" Hold]", Some(Mode::Abstain)),
            (b" Result]\n", Some(Mode::Result)),
            (b" Re", None),
            (b" ABSTAIN", None),
            (b" Abstain", None),
            (b" Result]\n\n", None),
            (b" Result!", None),
        ];
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(
            &tokens.iter().map(|(text, _)| text.to_vec()).collect::<Vec<_>>(),
            b"<eos>",
        )?;
        let trie = tokenizer.tok_env().tok_trie();
        let modes = mode_first_tokens(&tokenizer);
        for &(text, expected) in tokens {
            let id = (0..trie.info().vocab_size)
                .find(|&id| trie.token(id) == text)
                .context("synthetic tokenizer is missing a test token")?;
            assert_eq!(modes.get(&id).copied(), expected, "{text:?}");
        }
        assert!(!modes.contains_key(&u32::from(b' ')));
        Ok(())
    }

    #[test]
    #[ignore = "requires cached Qwen3 and Qwen3.5 checkpoint tokenizers"]
    fn both_checkpoint_families_bind_physical_header_and_result_readouts() -> Result<()> {
        use portia_core::Mode;
        let mut result_ids = Vec::new();
        for (model, starters) in [
            ("Qwen/Qwen3-0.6B-Base", [77278, 4457, 20437, 9645, 5714, 22749]),
            ("Qwen/Qwen3.5-0.8B-Base", [74636, 4310, 19814, 9357, 5536, 22041]),
        ] {
            let path = portia_compiler::find_latest_hf_snapshot(model).context("missing requested snapshot")?;
            let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&path)?;
            let modes = mode_first_tokens(&tokenizer);
            for (mode, starter_id) in Mode::ALL.into_iter().zip(starters) {
                let label = format!(" {}", mode.as_str());
                let header = encode_span(&tokenizer, &format!("{label}]"))?;
                assert_eq!(header, [(starter_id, label), (60, "]".to_owned())]);
                assert_eq!(modes.get(&starter_id), Some(&mode));
            }
            let trie = tokenizer.tok_env().tok_trie();
            let ids: Vec<_> = ["rows", "empty"].into_iter().map(|branch| {
                let body = format!("RETURN {branch}\n");
                let byte = portia_sql::ResultPayload::selector_byte(&body).unwrap();
                let mut end = 0;
                tokenizer.tokenize_str(&body).into_iter().find(|id| {
                    end += trie.decode(&[*id]).len();
                    end > byte
                }).unwrap()
            }).collect();
            assert_ne!(ids[0], ids[1]);
            result_ids.push(ids);
        }
        assert_ne!(result_ids[0], result_ids[1]);
        Ok(())
    }

    #[test]
    fn verifies_the_native_vocabulary_and_retains_each_published_binding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let checkpoint = dir.path().join("checkpoint");
        std::fs::create_dir(&checkpoint)?;
        let source = checkpoint.join("tokenizer.json");
        let first = dir.path().join("first.json");
        let second = dir.path().join("second.json");
        let bytes = backend("x")?;
        std::fs::write(&source, &bytes)?;
        let old = CaptureTokenizer::from_export(
            bytes.clone(),
            format!("{:x}", Sha256::digest(&bytes)),
            &checkpoint,
        )?;
        let old_binding = old.publish(&first)?;
        std::fs::write(&first, serde_json::to_vec(&old_binding)?)?;
        assert_eq!(old_binding.filename(), "effective_tokenizer.json");

        let bytes = backend("y")?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        assert!(CaptureTokenizer::from_export(bytes.clone(), digest.clone(), &checkpoint).is_err());
        std::fs::write(&source, &bytes)?;
        let new = CaptureTokenizer::from_export(bytes, digest, &checkpoint)?;
        let new_binding = new.publish(&second)?;
        assert_ne!(
            new_binding.filename(),
            old_binding.filename()
        );
        assert_eq!(
            new.publish(&second)?.filename(),
            new_binding.filename()
        );
        std::fs::write(&second, serde_json::to_vec(&new_binding)?)?;
        assert_eq!(
            open_capture_tokenizer(&second)?
                .tok_env()
                .tok_trie()
                .decode(&[0]),
            b"y"
        );
        assert_eq!(
            open_capture_tokenizer(&first)?
                .tok_env()
                .tok_trie()
                .decode(&[0]),
            b"x"
        );
        std::fs::write(dir.path().join(new_binding.filename()), b"{}")?;
        assert!(new.publish(&second).is_err());
        assert!(open_capture_tokenizer(&second).is_err());
        Ok(())
    }
}
