//! Worker fixture with the installed checkpoint's exact tokenizer.
use crate::fixture::{write_oracle_checkpoint, write_worker_command};
use portia_core::Mode;
use std::{collections::BTreeMap, path::Path};

pub(super) fn write_checkpoint_tokenized_worker(dir: &Path, tokenizer: &Path, installed: &lark_bpe_proptest::TokenizerHarness) -> String {
    let mode_ids = Mode::ALL.map(|mode| {
        let label = format!(" {}", mode.as_str());
        let [token] = installed.tokenize_str(&label)[..] else { panic!("expected one token for {label}") };
        token as usize
    });
    write_oracle_checkpoint(dir, installed.tok_env().tok_trie().vocab_size(), mode_ids);
    std::fs::copy(tokenizer, dir.join("tokenizer.json")).unwrap();
    if let Some(config) = tokenizer.parent().map(|p| p.join("tokenizer_config.json")).filter(|p| p.is_file()) {
        std::fs::copy(config, dir.join("tokenizer_config.json")).unwrap();
    }
    let exported = dir.join("fixture-worker-tokenizer.json");
    std::fs::write(&exported, safetensors_surgeon::read_checkpoint_tokenizer(tokenizer).unwrap()).unwrap();
    write_worker_command(dir, BTreeMap::new(), Default::default(), mode_ids, Some(&exported), &exported)
}
