//! Tiny-checkpoint tokenizer with Qwen3's physical tool, chat and FIM rows.
use std::path::Path;
use std::sync::OnceLock;

use portia_core::{bpe::TOKEN_CLOSE_BRACKET, Mode};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

pub(super) fn write(checkpoint: &Path) {
    static TOKENIZER: OnceLock<Vec<u8>> = OnceLock::new();
    std::fs::write(
        checkpoint.join("tokenizer.json"),
        TOKENIZER.get_or_init(build),
    )
    .unwrap();
}

fn build() -> Vec<u8> {
    const FIRST_ADDED: u32 = 151_643;
    let router: BTreeMap<_, _> = Mode::ALL.into_iter()
        .zip([77278, 4457, 20437, 9645, 5714, 22749])
        .map(|(mode, id)| (id, format!(" {}", mode.as_str())))
        .chain([(TOKEN_CLOSE_BRACKET, "]".to_owned())])
        .collect();
    let vocab: Map<String, Value> = (0..FIRST_ADDED)
        .map(|id| (router.get(&id).cloned().unwrap_or_else(|| format!("base_{id}")), id.into()))
        .collect();
    let pieces = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
        "<|quad_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<tool_call>",
        "</tool_call>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
        "<tool_response>",
        "</tool_response>",
    ];
    let mut added: Vec<_> = pieces
        .iter()
        .zip(FIRST_ADDED..)
        .map(|(piece, id)| {
            let special = !matches!(id, 151_657 | 151_658 | 151_665 | 151_666);
            json!({
                "id": id, "content": piece, "special": special,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
            })
        })
        .collect();
    added.extend(router.into_iter().map(|(id, piece)| json!({
        "id": id, "content": piece, "special": false,
        "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
    })));
    serde_json::to_vec(&json!({
        "version": "1.0", "model": { "type": "BPE", "vocab": vocab, "merges": [] },
        "decoder": {"type": "Fuse"},
        "added_tokens": added,
    }))
    .unwrap()
}
