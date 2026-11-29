//! Live `RowA2BranchlessRuntimeMux` sealed batched generation over `StdioQwenWorkerClient` +
//! `BranchlessBankMuxWireSpec` / `TorchTensorVm` (`wsm_cmd::custody_runner::row_a2_mux`).

use super::bbh::{
    load_bbh_cot_prefix, load_wsm_bbh27_task_gold_and_inputs, load_wsm_compose_task_gold_and_inputs,
};
use super::gsm::load_wsm_gsm_task_gold_and_inputs;
use super::ifeval::{
    format_qwen3_chatml_ifeval_doc_for_checkpoint, format_single_turn_chat_for_checkpoint,
    load_ifeval_instruction_counts, resolve_checkpoint_chat_template_style,
};
use super::topic_fence::{
    extract_first_abcd_letter_40, load_optional_jsonl_meta, stage_topic_fence_runner_links,
};
use super::write_sealed_file_mode_0600;
use crate::wsm_cmd::custody_preflight::{CustodyPreflightReceipt, WsmSuiteKind};
use anyhow::{bail, ensure, Context, Result};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::bpe::{TOKEN_IM_END, TOKEN_IM_START};
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensBatchRequest, GenerateRawTokensReply,
    GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{
    CartridgeBank, NormalizedWireChunk, MeasuredWorkerHello, PenOwner,
    INKLING_NATURAL_VOCAB_LIMIT,
};
use portia_runtime::{
    RuntimeError, StdioQwenWorkerClient, WorkerFatalError, WorkerRequest, WorkerResponse,
};
use portia_worlds_extra::category::{
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub const ROW_A2_GENERATION_ATTESTATION_FILENAME: &str = "row_a2_generation_attestation.json";
pub const ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1: &str = "portia-row-a2-generation-attestation-v1";
pub const ROW_A2_BATCH_SIZE_ENV: &str = "PORTIA_ROW_A2_BATCH_SIZE";

const QWEN35_ENDOFTEXT_TOKEN_ID: u32 = 248_044;

/// Sealed `0600` provenance attestation emitted inside `isolated_arm_dir` by
/// `generate_sealed_row_a2_mux_predictions` (`Astra B12`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowA2GenerationAttestation {
    pub schema_version: String,
    pub suite: WsmSuiteKind,
    pub checkpoint_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    pub mux_spec_sha256: Option<String>,
    pub tensor_vm_bundle_sha256: Option<String>,
    pub generations_sha256: String,
    pub grammar_used: bool,
    pub host_text_branching: bool,
    pub single_pass_greedy: bool,
    pub item_count: usize,
}

pub(super) struct RowA2AttestationInputs<'a> {
    pub checkpoint_sha256: &'a str,
    pub cartridge_sha256: Option<&'a str>,
    pub mux_spec_sha256: Option<&'a str>,
    pub tensor_vm_bundle_sha256: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RowA2PreparedPrompt {
    text: String,
    cpu_token_ids: Option<Vec<u32>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RowA2RawGeneration {
    text: String,
    stop_reason: QwenStopReason,
    emitted_tokens: usize,
    fired: bool,
}

pub(super) fn write_sealed_row_a2_generation_attestation(
    arm_dir: &Path,
    suite: WsmSuiteKind,
    inputs: &RowA2AttestationInputs<'_>,
    generations_bytes: &[u8],
    item_count: usize,
) -> Result<RowA2GenerationAttestation> {
    let generations_sha256 = hex::encode(Sha256::digest(generations_bytes));
    let att = RowA2GenerationAttestation {
        schema_version: ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1.to_string(),
        suite,
        checkpoint_sha256: inputs.checkpoint_sha256.to_string(),
        cartridge_sha256: inputs.cartridge_sha256.map(str::to_owned),
        mux_spec_sha256: inputs.mux_spec_sha256.map(str::to_owned),
        tensor_vm_bundle_sha256: inputs.tensor_vm_bundle_sha256.map(str::to_owned),
        generations_sha256,
        grammar_used: false,
        host_text_branching: false,
        single_pass_greedy: true,
        item_count,
    };
    let att_path = arm_dir.join(ROW_A2_GENERATION_ATTESTATION_FILENAME);
    write_sealed_file_mode_0600(&att_path, &serde_json::to_vec_pretty(&att)?)?;
    Ok(att)
}

#[must_use]
pub(super) const fn default_row_a2_batch_size(suite: WsmSuiteKind) -> usize {
    match suite {
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => 8,
        WsmSuiteKind::GsmTest
        | WsmSuiteKind::GsmHard
        | WsmSuiteKind::Bbh27
        | WsmSuiteKind::BbhCompose
        | WsmSuiteKind::TopicFenceMath
        | WsmSuiteKind::TopicFenceMl => 16,
    }
}

fn parse_row_a2_batch_size_override(
    suite: WsmSuiteKind,
    raw_override: Option<&str>,
) -> Result<usize> {
    let Some(trimmed) = raw_override.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(default_row_a2_batch_size(suite));
    };
    let parsed: usize = trimmed.parse().with_context(|| {
        format!(
            "invalid {ROW_A2_BATCH_SIZE_ENV}={trimmed:?}: expected a positive integer batch size"
        )
    })?;
    ensure!(
        parsed >= 1,
        "{ROW_A2_BATCH_SIZE_ENV} must be >= 1, got {parsed}"
    );
    Ok(parsed)
}

fn resolve_row_a2_batch_size(suite: WsmSuiteKind) -> Result<usize> {
    let raw = std::env::var(ROW_A2_BATCH_SIZE_ENV).ok();
    parse_row_a2_batch_size_override(suite, raw.as_deref())
}

#[inline]
fn push_bounded_stop_id(out: &mut Vec<u32>, tid: u32, vocab_size: Option<usize>) {
    if vocab_size.is_none_or(|v| (tid as usize) < v) && !out.contains(&tid) {
        out.push(tid);
    }
}

fn extract_json_eos_token_ids(val: &serde_json::Value) -> Vec<u32> {
    let mut ids = Vec::new();
    let Some(raw) = val.get("eos_token_id") else {
        return ids;
    };
    if let Some(n) = raw.as_u64().and_then(|x| u32::try_from(x).ok()) {
        ids.push(n);
    } else if let Some(arr) = raw.as_array() {
        for item in arr {
            if let Some(n) = item.as_u64().and_then(|x| u32::try_from(x).ok()) {
                if !ids.contains(&n) {
                    ids.push(n);
                }
            }
        }
    }
    ids
}

fn read_checkpoint_special_added_tokens(checkpoint_dir: &Path) -> BTreeMap<String, u32> {
    let mut out = BTreeMap::new();
    let tok_path = checkpoint_dir.join("tokenizer.json");
    let Ok(bytes) = fs::read(&tok_path) else {
        return out;
    };
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return out;
    };
    let Some(added) = doc
        .get("added_tokens")
        .and_then(serde_json::Value::as_array)
    else {
        return out;
    };
    for entry in added {
        let is_special = entry
            .get("special")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        if !is_special {
            continue;
        }
        let Some(content) = entry.get("content").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(id) = entry
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .and_then(|x| u32::try_from(x).ok())
        else {
            continue;
        };
        out.insert(content.to_owned(), id);
    }
    out
}

fn local_bpe_confirms_exact_token(
    local_bpe: Option<&HfPlainBpeEncoder>,
    piece: &str,
    expected_id: u32,
) -> bool {
    local_bpe.is_some_and(|enc| {
        enc.encode_plain(piece)
            .ok()
            .is_some_and(|toks| toks.as_slice() == [expected_id])
    })
}

/// Dynamically resolve cross-family stop token IDs from `measured_hello.eos_token_ids` (plus
/// checkpoint `generation_config.json` / `tokenizer.json` `special: true` turn-end markers),
/// appending Qwen3 `151643`/`151645`/`151644` ONLY when `< vocab_size` AND (`Qwen` family or
/// `local_bpe` / `tokenizer.json` confirms those special tokens exist).
pub(super) fn resolve_row_a2_stop_token_ids(
    measured_hello: Option<&MeasuredWorkerHello>,
    resolved_family: Option<&str>,
    checkpoint_dir: &Path,
    local_bpe: Option<&HfPlainBpeEncoder>,
    include_turn_open_stop: bool,
) -> Vec<u32> {
    let vocab_size = measured_hello.map(|mh| mh.vocab_size);
    let mut stop_ids = Vec::new();

    if let Some(mh) = measured_hello {
        for &tid in &mh.eos_token_ids {
            push_bounded_stop_id(&mut stop_ids, tid, vocab_size);
        }
    }

    let gen_cfg_path = checkpoint_dir.join("generation_config.json");
    if let Ok(raw) = fs::read(&gen_cfg_path) {
        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) {
            for tid in extract_json_eos_token_ids(&val) {
                push_bounded_stop_id(&mut stop_ids, tid, vocab_size);
            }
        }
    }

    let special_map = read_checkpoint_special_added_tokens(checkpoint_dir);
    let unk_token_id: Option<u32> = fs::read(checkpoint_dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .and_then(|val| {
            let unk_val = val.get("unk_token")?;
            let unk_str = unk_val
                .as_str()
                .or_else(|| unk_val.get("content").and_then(serde_json::Value::as_str))?;
            special_map.get(unk_str).copied()
        });
    for key in ["<|im_end|>", "<|endoftext|>", "<|end|>", "<|eot_id|>"] {
        if let Some(&tid) = special_map.get(key) {
            push_bounded_stop_id(&mut stop_ids, tid, vocab_size);
        }
    }
    if include_turn_open_stop {
        for key in ["<|im_start|>", "<|user|>", "<|start_header_id|>"] {
            if let Some(&tid) = special_map.get(key) {
                push_bounded_stop_id(&mut stop_ids, tid, vocab_size);
            }
        }
    }

    let fam_hint = measured_hello
        .map(|mh| mh.canonical_model_family.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| resolved_family.filter(|s| !s.trim().is_empty()));
    let fam_low = fam_hint.map_or_else(
        || {
            checkpoint_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase()
        },
        str::to_ascii_lowercase,
    );
    let is_qwen35 = fam_low.contains("qwen3.5") || fam_low.contains("qwen3_5");
    let is_qwen3 = fam_low.contains("qwen") && !is_qwen35;

    let bpe_confirms_qwen3 =
        local_bpe_confirms_exact_token(local_bpe, "<|endoftext|>", QWEN3_ENDOFTEXT_TOKEN_ID)
            && local_bpe_confirms_exact_token(local_bpe, "<|im_end|>", QWEN3_IM_END_TOKEN_ID);
    let tok_json_confirms_qwen3 = special_map.get("<|endoftext|>").copied()
        == Some(QWEN3_ENDOFTEXT_TOKEN_ID)
        && special_map.get("<|im_end|>").copied() == Some(QWEN3_IM_END_TOKEN_ID);

    if is_qwen35 {
        push_bounded_stop_id(&mut stop_ids, TOKEN_IM_END, vocab_size);
        push_bounded_stop_id(&mut stop_ids, QWEN35_ENDOFTEXT_TOKEN_ID, vocab_size);
        if include_turn_open_stop {
            push_bounded_stop_id(&mut stop_ids, TOKEN_IM_START, vocab_size);
        }
    } else if is_qwen3
        || bpe_confirms_qwen3
        || tok_json_confirms_qwen3
        || (measured_hello.is_none() && stop_ids.is_empty())
    {
        if include_turn_open_stop {
            push_bounded_stop_id(&mut stop_ids, QWEN3_IM_END_TOKEN_ID, vocab_size);
            push_bounded_stop_id(&mut stop_ids, QWEN3_ENDOFTEXT_TOKEN_ID, vocab_size);
            push_bounded_stop_id(&mut stop_ids, QWEN3_IM_START_TOKEN_ID, vocab_size);
        } else {
            push_bounded_stop_id(&mut stop_ids, QWEN3_ENDOFTEXT_TOKEN_ID, vocab_size);
            push_bounded_stop_id(&mut stop_ids, QWEN3_IM_END_TOKEN_ID, vocab_size);
        }
    }

    if let Some(unk_id) = unk_token_id {
        if stop_ids.len() > 1 {
            stop_ids.retain(|&id| id != unk_id);
        }
    }
    stop_ids
}

mod worker;
#[cfg(test)]
use worker::build_batch_wire_request;
#[cfg(test)]
pub(super) use worker::generate_raw_mux_prompt_on_worker;
use worker::{
    encode_gsm_shot_prefix_ids, execute_row_a2_prompts_chunked, prepare_prompt,
    prepare_segmented_tail_prompt, stop_reason_to_finish_str,
};
mod generation;
pub(super) use generation::generate_sealed_row_a2_mux_predictions;

#[cfg(test)]
mod tests;
