//! Qwen3 ChatML stop-token, non-contiguous tool-token (`151657, 151658, 151665, 151666`),
//! physical `BF16` row equivalence class (`1` on `0.6B/1.7B-Base` vs `2` on `4B-Base`), and
//! intervening FIM-row (`151659..=151664`) preservation verifier (`numerics::checkpoint::tool_tokens`).

use crate::error::V2CompilerError;
use crate::numerics::checkpoint::io::ResolvedCheckpointLayout;
use crate::numerics::checkpoint::rows::load_exact_selective_raw_rows;
use portia_core::bpe::{
    QWEN3_EOS_ENDOFTEXT, QWEN3_FIM_PROTECTED_IDS, QWEN3_IM_END, QWEN3_IM_START,
    QWEN3_TOOL_CALL_CLOSE, QWEN3_TOOL_CALL_OPEN, QWEN3_TOOL_RESPONSE_CLOSE,
    QWEN3_TOOL_RESPONSE_OPEN, QWEN3_TOOL_TOKEN_IDS,
};
pub use portia_core::QwenToolTokenWitness;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const EXPECTED_QWEN3_TOKEN_BINDINGS: [(u32, &str); 13] = [
    (QWEN3_EOS_ENDOFTEXT, "<|endoftext|>"),
    (QWEN3_IM_START, "<|im_start|>"),
    (QWEN3_IM_END, "<|im_end|>"),
    (QWEN3_TOOL_CALL_OPEN, "<tool_call>"),
    (QWEN3_TOOL_CALL_CLOSE, "</tool_call>"),
    (151_659, "<|fim_prefix|>"),
    (151_660, "<|fim_middle|>"),
    (151_661, "<|fim_suffix|>"),
    (151_662, "<|fim_pad|>"),
    (151_663, "<|repo_name|>"),
    (151_664, "<|file_sep|>"),
    (QWEN3_TOOL_RESPONSE_OPEN, "<tool_response>"),
    (QWEN3_TOOL_RESPONSE_CLOSE, "</tool_response>"),
];

/// Compute a deterministic SHA-256 digest over the protected Qwen3 FIM rows `151659..=151664`
/// across `embed_tensor_key` and (when untied) `output_head_tensor_key`.
pub fn compute_qwen3_fim_rows_sha256(
    checkpoint_dir: &Path,
    layout: &ResolvedCheckpointLayout,
) -> Result<String, V2CompilerError> {
    let fim_indices: Vec<usize> = QWEN3_FIM_PROTECTED_IDS
        .into_iter()
        .map(|id| id as usize)
        .collect();
    let embed_rows =
        load_exact_selective_raw_rows(checkpoint_dir, &layout.embed_tensor_key, &fim_indices)?;
    let mut hasher = Sha256::new();
    hasher.update(b"qwen3_fim_rows_v1\0embed\0");
    for &id in &QWEN3_FIM_PROTECTED_IDS {
        let bytes = embed_rows.get(&(id as usize)).ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!("missing FIM row {id} in embed_tokens"))
        })?;
        hasher.update(id.to_le_bytes());
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    if !layout.output_head_binding.is_tied()
        && layout.output_head_tensor_key != layout.embed_tensor_key
    {
        let head_rows = load_exact_selective_raw_rows(
            checkpoint_dir,
            &layout.output_head_tensor_key,
            &fim_indices,
        )?;
        hasher.update(b"\0output_head\0");
        for &id in &QWEN3_FIM_PROTECTED_IDS {
            let bytes = head_rows.get(&(id as usize)).ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!("missing FIM row {id} in output_head"))
            })?;
            hasher.update(id.to_le_bytes());
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Verify Qwen3 ChatML stop IDs (`151643, 151644, 151645`), non-contiguous tool-call token IDs
/// (`151657, 151658, 151665, 151666`), intervening protected FIM tokens (`151659..=151664`), and
/// physical row SHA-256 equivalence classes (`1` on `0.6B/1.7B-Base` vs `2` on `4B-Base`) without
/// assuming `special == true` in `tokenizer.json`.
pub fn verify_qwen3_tool_and_stop_tokens(
    checkpoint_dir: &Path,
    layout: &ResolvedCheckpointLayout,
) -> Result<QwenToolTokenWitness, V2CompilerError> {
    let tok_path = checkpoint_dir.join("tokenizer.json");
    let raw = safetensors_surgeon::read_checkpoint_tokenizer(&tok_path).map_err(|e| V2CompilerError::InvalidConfig {
        context: "verify_qwen3_tool_and_stop_tokens",
        reason: format!("failed to read {}: {e}", tok_path.display()),
    })?;
    let doc: Value =
        serde_json::from_slice(&raw).map_err(|e| V2CompilerError::InvalidConfig {
            context: "verify_qwen3_tool_and_stop_tokens",
            reason: format!("invalid JSON in {}: {e}", tok_path.display()),
        })?;

    let mut id_to_str: BTreeMap<u32, String> = BTreeMap::new();
    let mut str_to_id: BTreeMap<String, u32> = BTreeMap::new();

    if let Some(vocab_obj) = doc
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(Value::as_object)
    {
        for (tok_str, id_val) in vocab_obj {
            let Some(id_u64) = id_val.as_u64() else {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "non-integer token ID for {tok_str:?} in model.vocab of {}",
                        tok_path.display()
                    ),
                });
            };
            let Ok(id_u32) = u32::try_from(id_u64) else {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "token ID {id_u64} overflows u32 for {tok_str:?} in {}",
                        tok_path.display()
                    ),
                });
            };
            if let Some(prev_str) = id_to_str.insert(id_u32, tok_str.clone()) {
                if &prev_str != tok_str {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "verify_qwen3_tool_and_stop_tokens",
                        reason: format!(
                            "duplicate token ID {id_u32} in model.vocab ({prev_str:?} vs {tok_str:?}) in {}",
                            tok_path.display()
                        ),
                    });
                }
            }
            str_to_id.insert(tok_str.clone(), id_u32);
        }
    }
    if let Some(added_arr) = doc.get("added_tokens").and_then(Value::as_array) {
        let mut seen_added_ids = BTreeSet::new();
        let mut seen_added_strs = BTreeSet::new();
        for (idx, entry) in added_arr.iter().enumerate() {
            let Some(id_u64) = entry.get("id").and_then(Value::as_u64) else {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "missing integer `id` on added_tokens[{idx}] in {}",
                        tok_path.display()
                    ),
                });
            };
            let Some(content) = entry.get("content").and_then(Value::as_str) else {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "missing string `content` on added_tokens[{idx}] in {}",
                        tok_path.display()
                    ),
                });
            };
            let Ok(id_u32) = u32::try_from(id_u64) else {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "added_tokens[{idx}] id {id_u64} overflows u32 in {}",
                        tok_path.display()
                    ),
                });
            };
            if !seen_added_ids.insert(id_u32) {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "duplicate added_tokens id {id_u32} ({content:?}) in {}",
                        tok_path.display()
                    ),
                });
            }
            if !seen_added_strs.insert(content.to_string()) {
                return Err(V2CompilerError::InvalidConfig {
                    context: "verify_qwen3_tool_and_stop_tokens",
                    reason: format!(
                        "duplicate added_tokens content {content:?} (id={id_u32}) in {}",
                        tok_path.display()
                    ),
                });
            }
            if let Some(prev_str) = id_to_str.get(&id_u32) {
                if prev_str != content {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "verify_qwen3_tool_and_stop_tokens",
                        reason: format!(
                            "token ID collision on {id_u32} ({prev_str:?} vs {content:?}) in {}",
                            tok_path.display()
                        ),
                    });
                }
            }
            if let Some(&prev_id) = str_to_id.get(content) {
                if prev_id != id_u32 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "verify_qwen3_tool_and_stop_tokens",
                        reason: format!(
                            "token string collision on {content:?} (id {prev_id} vs {id_u32}) in {}",
                            tok_path.display()
                        ),
                    });
                }
            }
            id_to_str.insert(id_u32, content.to_string());
            str_to_id.insert(content.to_string(), id_u32);
        }
    }

    for (expected_id, expected_str) in EXPECTED_QWEN3_TOKEN_BINDINGS {
        let actual_str = id_to_str.get(&expected_id).map(String::as_str);
        let actual_id = str_to_id.get(expected_str).copied();
        if actual_str != Some(expected_str) || actual_id != Some(expected_id) {
            return Err(V2CompilerError::InvalidConfig {
                context: "verify_qwen3_tool_and_stop_tokens",
                reason: format!(
                    "Qwen3 token round-trip mismatch in {}: expected ({expected_id} <-> {expected_str:?}), got id->str={actual_str:?}, str->id={actual_id:?}",
                    tok_path.display()
                ),
            });
        }
    }

    let tool_indices: Vec<usize> = QWEN3_TOOL_TOKEN_IDS
        .into_iter()
        .map(|id| id as usize)
        .collect();
    let embed_tool_rows =
        load_exact_selective_raw_rows(checkpoint_dir, &layout.embed_tensor_key, &tool_indices)?;
    let untied_head_rows = (!layout.output_head_binding.is_tied()
        && layout.output_head_tensor_key != layout.embed_tensor_key)
        .then(|| {
            load_exact_selective_raw_rows(
                checkpoint_dir,
                &layout.output_head_tensor_key,
                &tool_indices,
            )
        })
        .transpose()?;

    let mut tool_row_sha256_by_id = BTreeMap::new();
    let mut distinct_shas = BTreeSet::new();
    for &id in &QWEN3_TOOL_TOKEN_IDS {
        let mut h = Sha256::new();
        let emb_bytes = embed_tool_rows.get(&(id as usize)).ok_or_else(|| {
            V2CompilerError::WireIntegrity(format!("missing tool row {id} in embed_tokens"))
        })?;
        h.update(emb_bytes);
        if let Some(ref head_map) = untied_head_rows {
            let head_bytes = head_map.get(&(id as usize)).ok_or_else(|| {
                V2CompilerError::WireIntegrity(format!("missing tool row {id} in output_head"))
            })?;
            h.update(b"\0");
            h.update(head_bytes);
        }
        let digest = format!("{:x}", h.finalize());
        distinct_shas.insert(digest.clone());
        tool_row_sha256_by_id.insert(id, digest);
    }

    let fim_rows_sha256 = compute_qwen3_fim_rows_sha256(checkpoint_dir, layout)?;
    Ok(QwenToolTokenWitness {
        eos_endoftext_id: QWEN3_EOS_ENDOFTEXT,
        im_start_id: QWEN3_IM_START,
        im_end_id: QWEN3_IM_END,
        tool_token_ids: QWEN3_TOOL_TOKEN_IDS,
        protected_fim_ids: QWEN3_FIM_PROTECTED_IDS,
        distinct_tool_row_classes: distinct_shas.len(),
        tool_row_sha256_by_id,
        fim_rows_sha256,
    })
}
