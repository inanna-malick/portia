//! Zero-resize special-token rewriter for `Inkling-2-Mini` (`tokenizer.json`,
//! `tokenizer_config.json`, and optional `special_tokens_map.json`).

use crate::read::{exists, json};
use crate::SurgeonError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Padded `embed.weight` row count on `thinkingmachines/Inkling-2-Mini`.
pub const INKLING_VOCAB_SIZE: usize = 201_024;

/// Unpadded `lm_head` / `unembed` active vocabulary limit (`0..200_058`).
pub const INKLING_UNPADDED_VOCAB_SIZE: usize = 200_058;

/// Reserved multimodal image placeholder token (`<|unused_200054|>`) in `Inkling2Processor`.
pub const INKLING_IMAGE_TOKEN_ID: usize = 200_054;

const DEFAULT_IMAGE_TOKEN_STR: &str = "<|unused_200054|>";
const BASE_UNUSED_TOKEN_ID: usize = 199_998;

/// Zero-resize rewrite mapping one `<|unused_...|>` special token `< 200_058` to a new token string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokenRewriteSpec {
    pub token_id: usize,
    pub expected_old_token: String,
    pub new_token: String,
}

impl SpecialTokenRewriteSpec {
    /// Build a rewrite spec for a standard `Inkling-2-Mini` unused slot (`199_998` -> `<|unused|>`,
    /// `id` -> `<|unused_{id}|>`).
    #[must_use]
    pub fn from_unused(token_id: usize, new_token: impl Into<String>) -> Self {
        let expected_old_token = if token_id == BASE_UNUSED_TOKEN_ID {
            "<|unused|>".to_owned()
        } else {
            format!("<|unused_{token_id}|>")
        };
        Self {
            token_id,
            expected_old_token,
            new_token: new_token.into(),
        }
    }
}

fn tok_err(msg: impl Into<String>) -> SurgeonError {
    SurgeonError::TokenizerMismatch(msg.into())
}

fn io_err(path: &Path, source: std::io::Error) -> SurgeonError {
    SurgeonError::Io {
        path: path.to_owned(),
        source,
    }
}

fn atomic_write_pretty_json(dest: &Path, value: &Value) -> Result<(), SurgeonError> {
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| io_err(dest, e))?;
    let mut formatted = serde_json::to_vec_pretty(value).map_err(|source| SurgeonError::Json {
        path: dest.to_owned(),
        source,
    })?;
    formatted.push(b'\n');
    tmp.write_all(&formatted).map_err(|e| io_err(dest, e))?;
    tmp.as_file().sync_all().map_err(|e| io_err(dest, e))?;
    tmp.persist(dest).map_err(|e| io_err(dest, e.error))?;
    Ok(())
}

/// Map from rewritten special token ID (`usize`) to its new special-token string.
pub type RewrittenSpecialTokens = BTreeMap<usize, String>;

/// Rewrite `<|unused_...|>` special tokens in `tokenizer.json`, `tokenizer_config.json`, and
/// optional `special_tokens_map.json` with strict zero-resize, collision, and `image_token` guards.
///
/// Supports both distinct `(input_dir, output_dir)` and in-place `input_dir == output_dir` updates.
pub fn patch_inkling_tokenizer_dir(
    input_dir: &Path,
    output_dir: &Path,
    specs: &[SpecialTokenRewriteSpec],
) -> Result<RewrittenSpecialTokens, SurgeonError> {
    if specs.is_empty() {
        return Err(tok_err("special token rewrite specs must not be empty"));
    }

    let mut reserved_image_tokens = BTreeSet::from([DEFAULT_IMAGE_TOKEN_STR.to_owned()]);
    let proc_cfg_path = input_dir.join("processor_config.json");
    if exists(&proc_cfg_path)? {
        let proc_cfg = json(&proc_cfg_path)?;
        if let Some(img_tok) = proc_cfg.get("image_token").and_then(Value::as_str) {
            reserved_image_tokens.insert(img_tok.to_owned());
        }
    }

    let mut by_id: BTreeMap<usize, &SpecialTokenRewriteSpec> = BTreeMap::new();
    let mut by_old_str: BTreeMap<&str, &SpecialTokenRewriteSpec> = BTreeMap::new();
    let mut new_strs: BTreeMap<&str, usize> = BTreeMap::new();

    for spec in specs {
        if spec.token_id == INKLING_IMAGE_TOKEN_ID {
            return Err(tok_err(format!(
                "token_id {} is reserved for Inkling2Processor image_token and cannot be rewritten",
                INKLING_IMAGE_TOKEN_ID
            )));
        }
        if spec.token_id >= INKLING_UNPADDED_VOCAB_SIZE {
            return Err(tok_err(format!(
                "token_id {} exceeds unpadded vocabulary bound [0, {}); tokenizer resize is forbidden",
                spec.token_id, INKLING_UNPADDED_VOCAB_SIZE
            )));
        }
        if spec.expected_old_token.is_empty() || spec.new_token.is_empty() {
            return Err(tok_err(format!(
                "token_id {} has an empty expected_old_token or new_token",
                spec.token_id
            )));
        }
        if reserved_image_tokens.contains(&spec.expected_old_token)
            || reserved_image_tokens.contains(&spec.new_token)
        {
            return Err(tok_err(format!(
                "token_id {} touches reserved image_token string",
                spec.token_id
            )));
        }
        if by_id.insert(spec.token_id, spec).is_some() {
            return Err(tok_err(format!(
                "duplicate token_id {} in special token rewrite specs",
                spec.token_id
            )));
        }
        if by_old_str
            .insert(spec.expected_old_token.as_str(), spec)
            .is_some()
        {
            return Err(tok_err(format!(
                "duplicate expected_old_token {:?} in special token rewrite specs",
                spec.expected_old_token
            )));
        }
        if new_strs
            .insert(spec.new_token.as_str(), spec.token_id)
            .is_some()
        {
            return Err(tok_err(format!(
                "duplicate new_token {:?} in special token rewrite specs",
                spec.new_token
            )));
        }
    }
    for spec in specs {
        if let Some(other) = by_old_str.get(spec.new_token.as_str()) {
            if other.token_id != spec.token_id {
                return Err(tok_err(format!(
                    "new_token {:?} for id {} collides with expected_old_token of id {}",
                    spec.new_token, spec.token_id, other.token_id
                )));
            }
        }
    }

    let tok_json_in = input_dir.join("tokenizer.json");
    let tok_cfg_in = input_dir.join("tokenizer_config.json");
    if !exists(&tok_json_in)? {
        return Err(io_err(
            &tok_json_in,
            std::io::Error::new(std::io::ErrorKind::NotFound, "missing tokenizer.json"),
        ));
    }
    if !exists(&tok_cfg_in)? {
        return Err(io_err(
            &tok_cfg_in,
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing tokenizer_config.json",
            ),
        ));
    }

    let mut tok_out = json(&tok_json_in)?;
    let mut cfg_out = json(&tok_cfg_in)?;

    // 1. Validate & patch tokenizer.json -> added_tokens and optional model.vocab
    let orig_added_len;
    {
        let added_tokens = tok_out
            .get_mut("added_tokens")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| tok_err("tokenizer.json missing array field 'added_tokens'"))?;
        orig_added_len = added_tokens.len();
        let mut seen_target_ids = BTreeSet::new();
        for entry in added_tokens.iter_mut() {
            let obj = entry
                .as_object_mut()
                .ok_or_else(|| tok_err("tokenizer.json added_tokens entry must be an object"))?;
            let id_u64 = obj
                .get("id")
                .and_then(Value::as_u64)
                .ok_or_else(|| tok_err("tokenizer.json added_tokens entry missing integer 'id'"))?;
            let tid = usize::try_from(id_u64)
                .map_err(|_| tok_err("tokenizer.json added_tokens id overflows usize"))?;
            let content = obj.get("content").and_then(Value::as_str).ok_or_else(|| {
                tok_err("tokenizer.json added_tokens entry missing string 'content'")
            })?;

            if let Some(spec) = by_id.get(&tid) {
                if content != spec.expected_old_token && content != spec.new_token {
                    return Err(tok_err(format!(
                        "tokenizer.json added_tokens id={tid} has unexpected content {content:?} (expected {:?})",
                        spec.expected_old_token
                    )));
                }
                obj.insert("content".into(), Value::String(spec.new_token.clone()));
                obj.insert("special".into(), Value::Bool(true));
                if !seen_target_ids.insert(tid) {
                    return Err(tok_err(format!(
                        "duplicate added_tokens entry for id={tid} in tokenizer.json"
                    )));
                }
            }
        }
        if seen_target_ids.len() != by_id.len() {
            let missing: Vec<usize> = by_id
                .keys()
                .copied()
                .filter(|id| !seen_target_ids.contains(id))
                .collect();
            return Err(tok_err(format!(
                "target token IDs {:?} missing from tokenizer.json added_tokens; adding new tokens is forbidden",
                missing
            )));
        }
        let mut all_added_contents = BTreeSet::new();
        for entry in added_tokens.iter() {
            let content = entry["content"]
                .as_str()
                .expect("validated added_tokens content string");
            if !all_added_contents.insert(content.to_owned()) {
                return Err(tok_err(format!(
                    "duplicate token content {content:?} in tokenizer.json added_tokens"
                )));
            }
        }
    }

    let orig_model_vocab_len = if let Some(vocab_val) = tok_out
        .get_mut("model")
        .and_then(Value::as_object_mut)
        .and_then(|m| m.get_mut("vocab"))
    {
        let vocab_obj = vocab_val
            .as_object()
            .ok_or_else(|| tok_err("tokenizer.json model.vocab must be an object"))?;
        let orig_len = vocab_obj.len();
        let mut rewritten_vocab = serde_json::Map::with_capacity(orig_len);
        for (k, v) in vocab_obj {
            let vid = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    tok_err("tokenizer.json model.vocab values must be non-negative integers")
                })?;
            if let Some(spec) = by_old_str.get(k.as_str()) {
                if vid != spec.token_id {
                    return Err(tok_err(format!(
                        "tokenizer.json model.vocab[{k:?}] has id {vid}, expected {}",
                        spec.token_id
                    )));
                }
                if rewritten_vocab
                    .insert(spec.new_token.clone(), Value::from(vid))
                    .is_some()
                {
                    return Err(tok_err(format!(
                        "collision on {:?} in tokenizer.json model.vocab",
                        spec.new_token
                    )));
                }
            } else {
                if let Some(&owner_tid) = new_strs.get(k.as_str()) {
                    if owner_tid != vid {
                        return Err(tok_err(format!(
                            "new_token {k:?} (for id {owner_tid}) collides with existing model.vocab entry at id {vid}"
                        )));
                    }
                }
                if let Some(spec_for_vid) = by_id.get(&vid) {
                    if k != &spec_for_vid.expected_old_token && k != &spec_for_vid.new_token {
                        return Err(tok_err(format!(
                            "tokenizer.json model.vocab maps {k:?} -> {vid}, conflicting with rewrite for id {vid}"
                        )));
                    }
                }
                if rewritten_vocab.insert(k.clone(), v.clone()).is_some() {
                    return Err(tok_err(format!(
                        "collision on {k:?} in tokenizer.json model.vocab"
                    )));
                }
            }
        }
        if rewritten_vocab.len() != orig_len {
            return Err(tok_err(
                "tokenizer.json model.vocab length mutated during zero-resize rewrite",
            ));
        }
        *vocab_val = Value::Object(rewritten_vocab);
        Some(orig_len)
    } else {
        None
    };

    // 2. Validate & patch tokenizer_config.json (supporting both `transformers` v4 `added_tokens_decoder`
    //    and `transformers` v5 `TokenizersBackend` where `added_tokens` lives solely in `tokenizer.json`)
    if !cfg_out.is_object() {
        return Err(tok_err("tokenizer_config.json root must be a JSON object"));
    }
    let orig_cfg_vocab_size = cfg_out.get("vocab_size").cloned();
    let orig_decoder_len = if let Some(decoder_val) = cfg_out.get_mut("added_tokens_decoder") {
        let decoder_map = decoder_val.as_object_mut().ok_or_else(|| {
            tok_err("tokenizer_config.json field 'added_tokens_decoder' must be an object")
        })?;
        let orig_len = decoder_map.len();
        for (&tid, spec) in &by_id {
            let key = tid.to_string();
            let entry = decoder_map
                .get_mut(&key)
                .and_then(Value::as_object_mut)
                .ok_or_else(|| {
                    tok_err(format!(
                        "tokenizer_config.json added_tokens_decoder missing object entry {key:?}"
                    ))
                })?;
            let cur = entry
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    tok_err(format!(
                        "tokenizer_config.json added_tokens_decoder[{key:?}] missing string 'content'"
                    ))
                })?;
            if cur != spec.expected_old_token && cur != spec.new_token {
                return Err(tok_err(format!(
                    "tokenizer_config.json added_tokens_decoder[{key:?}] has unexpected content {cur:?} (expected {:?})",
                    spec.expected_old_token
                )));
            }
            entry.insert("content".into(), Value::String(spec.new_token.clone()));
            entry.insert("special".into(), Value::Bool(true));
        }

        let mut decoder_contents = BTreeSet::new();
        for (k, v) in decoder_map.iter() {
            if let Some(c) = v.get("content").and_then(Value::as_str) {
                if !decoder_contents.insert(c.to_owned()) {
                    return Err(tok_err(format!(
                        "duplicate content {c:?} at added_tokens_decoder[{k:?}]"
                    )));
                }
            }
        }
        Some(orig_len)
    } else {
        None
    };

    if let Some(extra_val) = cfg_out.get_mut("extra_special_tokens") {
        if let Some(extra_obj) = extra_val.as_object() {
            for (role_key, val) in extra_obj {
                if let Some(s) = val.as_str() {
                    if new_strs.contains_key(s) {
                        return Err(tok_err(format!(
                            "new_token {s:?} collides with extra_special_tokens[{role_key:?}]"
                        )));
                    }
                }
            }
        } else if let Some(extra_arr) = extra_val.as_array_mut() {
            rewrite_special_token_list(
                extra_arr,
                &by_old_str,
                &new_strs,
                "tokenizer_config.json extra_special_tokens",
            )?;
        }
    }

    if let Some(arr) = cfg_out
        .get_mut("additional_special_tokens")
        .and_then(Value::as_array_mut)
    {
        rewrite_special_token_list(
            arr,
            &by_old_str,
            &new_strs,
            "tokenizer_config.json additional_special_tokens",
        )?;
    }

    if tok_out["added_tokens"].as_array().map(Vec::len) != Some(orig_added_len)
        || orig_decoder_len.is_some_and(|orig_len| {
            cfg_out["added_tokens_decoder"]
                .as_object()
                .map(serde_json::Map::len)
                != Some(orig_len)
        })
        || cfg_out.get("vocab_size") != orig_cfg_vocab_size.as_ref()
        || orig_model_vocab_len.is_some_and(|orig_len| {
            tok_out["model"]["vocab"]
                .as_object()
                .map(serde_json::Map::len)
                != Some(orig_len)
        })
    {
        return Err(tok_err(
            "tokenizer vocabulary length mutated during zero-resize patch",
        ));
    }

    // 3. Optional special_tokens_map.json
    let spec_map_in = input_dir.join("special_tokens_map.json");
    let patched_spec_map = if exists(&spec_map_in)? {
        let mut sm = json(&spec_map_in)?;
        if let Some(obj) = sm.as_object_mut() {
            for (k, v) in obj.iter() {
                if k != "additional_special_tokens" {
                    if let Some(s) = v.as_str() {
                        if new_strs.contains_key(s) {
                            return Err(tok_err(format!(
                                "new_token {s:?} collides with special_tokens_map.json[{k:?}]"
                            )));
                        }
                    }
                }
            }
            if let Some(arr) = obj
                .get_mut("additional_special_tokens")
                .and_then(Value::as_array_mut)
            {
                rewrite_special_token_list(
                    arr,
                    &by_old_str,
                    &new_strs,
                    "special_tokens_map.json additional_special_tokens",
                )?;
            }
        }
        Some(sm)
    } else {
        None
    };

    // 4. Persist outputs atomically after all validations pass
    fs::create_dir_all(output_dir).map_err(|e| io_err(output_dir, e))?;
    atomic_write_pretty_json(&output_dir.join("tokenizer.json"), &tok_out)?;
    atomic_write_pretty_json(&output_dir.join("tokenizer_config.json"), &cfg_out)?;
    if let Some(sm) = &patched_spec_map {
        atomic_write_pretty_json(&output_dir.join("special_tokens_map.json"), sm)?;
    }
    if input_dir != output_dir && exists(&proc_cfg_path)? {
        let dest_proc = output_dir.join("processor_config.json");
        let mut src_f = File::open(&proc_cfg_path).map_err(|e| io_err(&proc_cfg_path, e))?;
        let mut tmp =
            tempfile::NamedTempFile::new_in(output_dir).map_err(|e| io_err(&dest_proc, e))?;
        std::io::copy(&mut src_f, &mut tmp).map_err(|e| io_err(&dest_proc, e))?;
        tmp.as_file()
            .sync_all()
            .map_err(|e| io_err(&dest_proc, e))?;
        tmp.persist(&dest_proc)
            .map_err(|e| io_err(&dest_proc, e.error))?;
    }

    Ok(by_id
        .into_iter()
        .map(|(tid, spec)| (tid, spec.new_token.clone()))
        .collect())
}

fn rewrite_special_token_list(
    arr: &mut [Value],
    by_old_str: &BTreeMap<&str, &SpecialTokenRewriteSpec>,
    new_strs: &BTreeMap<&str, usize>,
    label: &str,
) -> Result<(), SurgeonError> {
    let mut seen = BTreeSet::new();
    for item in arr.iter_mut() {
        if let Some(s) = item.as_str() {
            let updated = if let Some(spec) = by_old_str.get(s) {
                spec.new_token.clone()
            } else {
                s.to_owned()
            };
            if !seen.insert(updated.clone()) && new_strs.contains_key(updated.as_str()) {
                return Err(tok_err(format!("duplicate token {updated:?} in {label}")));
            }
            *item = Value::String(updated);
        }
    }
    Ok(())
}
