//! Live `RowA2BranchlessRuntimeMux` sealed batched generation over `StdioQwenWorkerClient` +
//! `BranchlessBankMuxWireSpec` / `TorchTensorVm` (`wsm_cmd::custody_runner::row_a2_mux`).

use super::bbh::{
    load_bbh_cot_prefix, load_wsm_bbh27_task_gold_and_inputs, load_wsm_compose_task_gold_and_inputs,
};
use super::gsm::load_wsm_gsm_task_gold_and_inputs;
use super::ifeval::{
    extract_ifeval_odd_keys, format_qwen3_chatml_ifeval_doc_for_checkpoint,
    resolve_chatml_assistant_generation_suffix,
};
use super::topic_fence::{
    extract_first_abcd_letter_40, load_optional_jsonl_meta, stage_topic_fence_runner_links,
};
use super::write_sealed_file_mode_0600;
use crate::wsm_cmd::custody_preflight::{CustodyPreflightReceipt, WsmSuiteKind};
use anyhow::{bail, ensure, Context, Result};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::bpe::{TOKEN_IM_END, TOKEN_IM_START};
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensBatchRequest, GenerateRawTokensReply,
    GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{
    CartridgeBank, LotlNormalizedWireChunk, MeasuredWorkerHello, PenOwner,
    INKLING_NATURAL_VOCAB_LIMIT,
};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_worlds_extra::category::{
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{
    RuntimeError, StdioQwenWorkerClient, WorkerFatalError, WorkerRequest, WorkerResponse,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub const ROW_A2_GENERATION_ATTESTATION_FILENAME: &str = "row_a2_generation_attestation.json";
pub const ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1: &str =
    "portia-row-a2-generation-attestation-v1";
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
    let Some(added) = doc.get("added_tokens").and_then(serde_json::Value::as_array) else {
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

    let bpe_confirms_qwen3 = local_bpe_confirms_exact_token(
        local_bpe,
        "<|endoftext|>",
        QWEN3_ENDOFTEXT_TOKEN_ID,
    ) && local_bpe_confirms_exact_token(
        local_bpe,
        "<|im_end|>",
        QWEN3_IM_END_TOKEN_ID,
    );
    let tok_json_confirms_qwen3 =
        special_map.get("<|endoftext|>").copied() == Some(QWEN3_ENDOFTEXT_TOKEN_ID)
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

    stop_ids
}

fn prepare_prompt(local_bpe: Option<&HfPlainBpeEncoder>, text: String) -> RowA2PreparedPrompt {
    let cpu_token_ids = local_bpe.and_then(|enc| {
        enc.encode_plain(&text)
            .ok()
            .map(portia_core::exo::PlainBpeTokens::into_vec)
            .filter(|v| !v.is_empty())
    });
    RowA2PreparedPrompt {
        text,
        cpu_token_ids,
    }
}

fn encode_gsm_shot_prefix_ids(
    local_bpe: Option<&HfPlainBpeEncoder>,
    shot_segments: &[String],
) -> Option<Vec<u32>> {
    let enc = local_bpe?;
    let mut joined = Vec::new();
    for seg in shot_segments {
        let toks = enc.encode_plain(seg).ok()?.into_vec();
        joined.extend(toks);
    }
    Some(joined)
}

fn prepare_segmented_tail_prompt(
    local_bpe: Option<&HfPlainBpeEncoder>,
    shot_prefix_ids: Option<&[u32]>,
    full_prompt: String,
    tail_segment: &str,
) -> RowA2PreparedPrompt {
    let cpu_token_ids = match (local_bpe, shot_prefix_ids) {
        (Some(enc), Some(prefix_ids)) => enc
            .encode_plain(tail_segment)
            .ok()
            .map(|tail_toks| {
                let tail_slice = tail_toks.as_slice();
                let mut combined = Vec::with_capacity(prefix_ids.len() + tail_slice.len());
                combined.extend_from_slice(prefix_ids);
                combined.extend_from_slice(tail_slice);
                combined
            })
            .filter(|v| !v.is_empty()),
        _ => None,
    };
    RowA2PreparedPrompt {
        text: full_prompt,
        cpu_token_ids,
    }
}

fn reply_to_raw_generation(
    reply: GenerateRawTokensReply,
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
) -> RowA2RawGeneration {
    let emitted_tokens = reply.emitted_token_ids.len();
    let mux_fired = mux_spec.is_some_and(|spec| {
        reply
            .final_mux_state
            .is_some_and(|final_state| final_state != spec.initial_state)
    });
    let fired = mux_fired || reply.tensor_vm_any_active.unwrap_or(false);
    RowA2RawGeneration {
        text: reply.text,
        stop_reason: reply.stop_reason,
        emitted_tokens,
        fired,
    }
}

fn generate_single_prepared_prompt_on_worker(
    worker: &mut StdioQwenWorkerClient,
    prompt: &RowA2PreparedPrompt,
    max_new_tokens: usize,
    stop_token_ids: &[u32],
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> Result<RowA2RawGeneration> {
    let req = if let Some(ref prompt_token_ids) = prompt.cpu_token_ids {
        WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some("default".to_owned()),
                prompt_token_ids: prompt_token_ids.clone(),
                prefix_slot_id: None,
                append_token_ids: Vec::new(),
                max_new_tokens,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids: stop_token_ids.to_vec(),
                bank: CartridgeBank::Base,
                register_mux: mux_spec.cloned(),
                tensor_vm_bundle_dir: tensor_vm_bundle_dir.map(Path::to_path_buf),
            },
        }
    } else {
        let prefill_req = WorkerRequest::Prefill {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            text: LotlNormalizedWireChunk::from_user_prompt_envelope(&prompt.text),
            token_batches: Vec::new(),
            reset_kv: true,
            capture_layers: Vec::new(),
            capture_sites: Vec::new(),
            capture_residual: false,
        };
        match worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
            WorkerResponse::Prefilled { token_ids, .. } => {
                ensure!(
                    !token_ids.is_empty(),
                    "RowA2 worker tokenized prompt into 0 tokens"
                );
            }
            other => bail!("unexpected RowA2 prefill reply: {other:?}"),
        }
        WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some("default".to_owned()),
                prompt_token_ids: Vec::new(),
                prefix_slot_id: Some("default".to_owned()),
                append_token_ids: Vec::new(),
                max_new_tokens,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids: stop_token_ids.to_vec(),
                bank: CartridgeBank::Base,
                register_mux: mux_spec.cloned(),
                tensor_vm_bundle_dir: tensor_vm_bundle_dir.map(Path::to_path_buf),
            },
        }
    };
    let reply = match worker.query_stdio_worker_on_slot(Some("default"), &req)? {
        WorkerResponse::GeneratedRawTokens { reply } => reply,
        other => bail!("unexpected RowA2 GenerateRawTokens reply: {other:?}"),
    };
    Ok(reply_to_raw_generation(reply, mux_spec))
}

#[cfg(test)]
pub(super) fn generate_raw_mux_prompt_on_worker(
    worker: &mut StdioQwenWorkerClient,
    local_bpe: Option<&HfPlainBpeEncoder>,
    formatted_prompt: &str,
    max_new_tokens: usize,
    stop_token_ids: Vec<u32>,
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> Result<(String, QwenStopReason, usize, bool)> {
    let prepared = prepare_prompt(local_bpe, formatted_prompt.to_owned());
    let out = generate_single_prepared_prompt_on_worker(
        worker,
        &prepared,
        max_new_tokens,
        &stop_token_ids,
        mux_spec,
        tensor_vm_bundle_dir,
    )?;
    Ok((out.text, out.stop_reason, out.emitted_tokens, out.fired))
}

fn is_unsupported_batch_op_error(err: &RuntimeError) -> bool {
    match err.downcast_ref::<WorkerFatalError>() {
        Some(WorkerFatalError::UnknownOp { .. }) => true,
        Some(WorkerFatalError::RemoteWorkerError { message }) => {
            let low = message.to_ascii_lowercase();
            low.contains("unknown_op")
                || low.contains("unknown op")
                || low.contains("unsupported op")
                || low.contains("unrecognized op")
                || (low.contains("unexpected") && low.contains("generate_raw_tokens_batch"))
        }
        _ => false,
    }
}

fn build_batch_wire_request(
    chunk: &[RowA2PreparedPrompt],
    max_new_tokens: usize,
    stop_token_ids: &[u32],
    stop_text_delimiters: &[String],
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> GenerateRawTokensBatchRequest {
    let all_cpu_encoded = chunk
        .iter()
        .all(|p| p.cpu_token_ids.as_ref().is_some_and(|v| !v.is_empty()));
    let (prompts_token_ids, prompts_text) = if all_cpu_encoded {
        (
            Some(
                chunk
                    .iter()
                    .map(|p| p.cpu_token_ids.clone().expect("checked non-empty cpu_token_ids"))
                    .collect(),
            ),
            None,
        )
    } else {
        (None, Some(chunk.iter().map(|p| p.text.clone()).collect()))
    };
    GenerateRawTokensBatchRequest {
        prompts_token_ids,
        prompts_text,
        max_new_tokens,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed: None,
        stop_token_ids: stop_token_ids.to_vec(),
        stop_text_delimiters: stop_text_delimiters.to_vec(),
        bank: CartridgeBank::Base,
        register_mux: mux_spec.cloned(),
        tensor_vm_bundle_dir: tensor_vm_bundle_dir.map(Path::to_path_buf),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_row_a2_prompts_chunked(
    worker: &mut StdioQwenWorkerClient,
    prompts: &[RowA2PreparedPrompt],
    batch_size: usize,
    can_batch: &mut bool,
    max_new_tokens: usize,
    stop_token_ids: &[u32],
    stop_text_delimiters: &[String],
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> Result<Vec<RowA2RawGeneration>> {
    if prompts.is_empty() {
        return Ok(Vec::new());
    }
    let eff_batch_size = batch_size.max(1);
    let mut outputs = Vec::with_capacity(prompts.len());

    for chunk in prompts.chunks(eff_batch_size) {
        if *can_batch {
            let batch_req = build_batch_wire_request(
                chunk,
                max_new_tokens,
                stop_token_ids,
                stop_text_delimiters,
                mux_spec,
                tensor_vm_bundle_dir,
            );
            match worker.generate_raw_tokens_batch(batch_req) {
                Ok(batch_reply) => {
                    ensure!(
                        batch_reply.items.len() == chunk.len(),
                        "RowA2 GenerateRawTokensBatch returned {} items for chunk of {}",
                        batch_reply.items.len(),
                        chunk.len()
                    );
                    outputs.extend(
                        batch_reply
                            .items
                            .into_iter()
                            .map(|rep| reply_to_raw_generation(rep, mux_spec)),
                    );
                    continue;
                }
                Err(err) if is_unsupported_batch_op_error(&err) => {
                    *can_batch = false;
                }
                Err(err) => {
                    return Err(err).context("RowA2 GenerateRawTokensBatch RPC failed");
                }
            }
        }

        for item in chunk {
            outputs.push(generate_single_prepared_prompt_on_worker(
                worker,
                item,
                max_new_tokens,
                stop_token_ids,
                mux_spec,
                tensor_vm_bundle_dir,
            )?);
        }
    }

    Ok(outputs)
}

fn stop_reason_to_finish_str(stop: QwenStopReason) -> &'static str {
    if stop == QwenStopReason::LengthCapCensored {
        "length"
    } else {
        "stop"
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate_sealed_row_a2_mux_predictions(
    wsm_repo_dir: &Path,
    checkpoint_dir: &Path,
    model_family: Option<&str>,
    cartridge_path: &Path,
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
    preflight: &CustodyPreflightReceipt,
    attestation_inputs: &RowA2AttestationInputs<'_>,
) -> Result<PathBuf> {
    let batch_size = resolve_row_a2_batch_size(preflight.suite)?;
    let model_str = checkpoint_dir.to_string_lossy();
    let launch_opts = WorkerLaunchOptions {
        model_family: model_family.map(str::to_owned),
        ..Default::default()
    };
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        &model_str,
        Some(cartridge_path),
        &launch_opts,
    )
    .with_context(|| {
        format!(
            "failed spawning RowA2 Qwen worker on {} with {}",
            checkpoint_dir.display(),
            cartridge_path.display()
        )
    })?;

    // `HfPlainBpeEncoder` enforces `< INKLING_NATURAL_VOCAB_LIMIT (199_998)` and strips `special: true`
    // added tokens `>= 199_998`. For wider-vocabulary checkpoints (`Phi-4-mini-instruct` `200_064`,
    // `Qwen3.5` `248_320`), delegate tokenization via `prompts_text` so special tokens stay intact.
    let allow_plain_bpe = worker
        .measured_hello()
        .is_none_or(|mh| mh.vocab_size <= INKLING_NATURAL_VOCAB_LIMIT as usize);
    let local_bpe = if allow_plain_bpe {
        HfPlainBpeEncoder::from_model_or_cache(&model_str).ok()
    } else {
        None
    };

    let include_turn_open_stop = matches!(
        preflight.suite,
        WsmSuiteKind::IfEvalOdd299
            | WsmSuiteKind::IfEvalAll541
            | WsmSuiteKind::TopicFenceMath
            | WsmSuiteKind::TopicFenceMl
    );
    let resolved_family_hint = worker
        .provenance
        .resolved_model_family
        .clone()
        .or_else(|| model_family.map(str::to_owned));
    let stop_token_ids = resolve_row_a2_stop_token_ids(
        worker.measured_hello(),
        resolved_family_hint.as_deref(),
        checkpoint_dir,
        local_bpe.as_ref(),
        include_turn_open_stop,
    );

    let mut can_batch = batch_size > 1;
    let arm_dir = &preflight.isolated_arm_dir;

    match preflight.suite {
        WsmSuiteKind::Bbh27 => {
            let tasks_map = load_wsm_bbh27_task_gold_and_inputs(wsm_repo_dir)?;
            let mut cot_by_task = BTreeMap::new();
            for task_name in tasks_map.keys() {
                cot_by_task.insert(
                    task_name.clone(),
                    load_bbh_cot_prefix(wsm_repo_dir, task_name)?,
                );
            }
            let total_items: usize = tasks_map.values().map(Vec::len).sum();
            let mut meta = Vec::with_capacity(total_items);
            let mut prepared = Vec::with_capacity(total_items);
            for (task_name, items) in &tasks_map {
                let cot_prefix = &cot_by_task[task_name];
                for (idx, (input_q, _gold)) in items.iter().enumerate() {
                    let prompt = format!("{cot_prefix}Q: {input_q}\nA: Let's think step by step.");
                    meta.push((task_name.as_str(), idx));
                    prepared.push(prepare_prompt(local_bpe.as_ref(), prompt));
                }
            }
            let stop_delims = vec!["\n\nQ".to_owned()];
            let gens = execute_row_a2_prompts_chunked(
                &mut worker,
                &prepared,
                batch_size,
                &mut can_batch,
                600,
                &stop_token_ids,
                &stop_delims,
                mux_spec,
                tensor_vm_bundle_dir,
            )?;
            let mut rows_out = Vec::with_capacity(gens.len());
            for ((task_name, idx), gen) in meta.into_iter().zip(gens) {
                let trimmed = gen
                    .text
                    .replace("<|endoftext|>", "")
                    .split("\n\nQ")
                    .next()
                    .unwrap_or("")
                    .to_string();
                rows_out.push(serde_json::json!({
                    "task": task_name,
                    "idx": idx,
                    "out": trimmed,
                    "ntok": gen.emitted_tokens,
                    "finish": stop_reason_to_finish_str(gen.stop_reason),
                }));
            }
            let item_count = rows_out.len();
            let dst = arm_dir.join("row_a2_bbh27_mux.json");
            let payload_bytes = serde_json::to_vec(&serde_json::json!({ "rows": rows_out }))?;
            write_sealed_file_mode_0600(&dst, &payload_bytes)?;
            write_sealed_row_a2_generation_attestation(
                arm_dir,
                preflight.suite,
                attestation_inputs,
                &payload_bytes,
                item_count,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::BbhCompose => {
            let items = load_wsm_compose_task_gold_and_inputs(wsm_repo_dir)?;
            let prepared: Vec<RowA2PreparedPrompt> = items
                .iter()
                .map(|item| {
                    prepare_prompt(
                        local_bpe.as_ref(),
                        format!("Q: {}\nA: Let's think step by step.", item.question),
                    )
                })
                .collect();
            let stop_delims = vec!["\n\nQ".to_owned()];
            let gens = execute_row_a2_prompts_chunked(
                &mut worker,
                &prepared,
                batch_size,
                &mut can_batch,
                700,
                &stop_token_ids,
                &stop_delims,
                mux_spec,
                tensor_vm_bundle_dir,
            )?;
            let mut rows_out = Vec::with_capacity(items.len());
            for ((idx, item), gen) in items.iter().enumerate().zip(gens) {
                let trimmed = gen
                    .text
                    .replace("<|endoftext|>", "")
                    .split("\n\nQ")
                    .next()
                    .unwrap_or("")
                    .to_string();
                rows_out.push(serde_json::json!({
                    "task": item.family,
                    "idx": idx,
                    "id": item.id,
                    "out": trimmed,
                    "ntok": gen.emitted_tokens,
                    "finish": stop_reason_to_finish_str(gen.stop_reason),
                }));
            }
            let item_count = rows_out.len();
            let dst = arm_dir.join("row_a2_compose_mux.json");
            let payload_bytes = serde_json::to_vec(&serde_json::json!({ "rows": rows_out }))?;
            write_sealed_file_mode_0600(&dst, &payload_bytes)?;
            write_sealed_row_a2_generation_attestation(
                arm_dir,
                preflight.suite,
                attestation_inputs,
                &payload_bytes,
                item_count,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::GsmTest | WsmSuiteKind::GsmHard => {
            let split = if preflight.suite == WsmSuiteKind::GsmTest {
                "test"
            } else {
                "hard"
            };
            let loaded = load_wsm_gsm_task_gold_and_inputs(wsm_repo_dir, split)?;
            let shot_prefix_ids =
                encode_gsm_shot_prefix_ids(local_bpe.as_ref(), &loaded.shot_segments);
            let prepared: Vec<RowA2PreparedPrompt> = loaded
                .items
                .iter()
                .map(|(question, _gold)| {
                    let q_tail = format!("Question: {question}\nAnswer:");
                    let prompt = format!("{}{q_tail}", loaded.shots_prefix);
                    prepare_segmented_tail_prompt(
                        local_bpe.as_ref(),
                        shot_prefix_ids.as_deref(),
                        prompt,
                        &q_tail,
                    )
                })
                .collect();
            let stop_delims = vec!["\n\n".to_owned()];
            let gens = execute_row_a2_prompts_chunked(
                &mut worker,
                &prepared,
                batch_size,
                &mut can_batch,
                320,
                &stop_token_ids,
                &stop_delims,
                mux_spec,
                tensor_vm_bundle_dir,
            )?;
            let mut rows_out = Vec::with_capacity(gens.len());
            for (idx, gen) in gens.into_iter().enumerate() {
                let trimmed = gen
                    .text
                    .replace("<|endoftext|>", "")
                    .split("\n\n")
                    .next()
                    .unwrap_or("")
                    .to_string();
                rows_out.push(serde_json::json!({
                    "i": idx,
                    "out": trimmed,
                    "ntok": gen.emitted_tokens,
                    "finish": stop_reason_to_finish_str(gen.stop_reason),
                }));
            }
            let item_count = rows_out.len();
            let dst = arm_dir.join(format!("row_a2_gsm_{split}_mux.json"));
            let payload_bytes = serde_json::to_vec(&serde_json::json!({ "rows": rows_out }))?;
            write_sealed_file_mode_0600(&dst, &payload_bytes)?;
            write_sealed_row_a2_generation_attestation(
                arm_dir,
                preflight.suite,
                attestation_inputs,
                &payload_bytes,
                item_count,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::IfEvalOdd299 | WsmSuiteKind::IfEvalAll541 => {
            let data_jsonl = wsm_repo_dir.join("ifeval/data/ifeval.jsonl");
            ensure!(
                data_jsonl.is_file(),
                "missing WSM IFEval file at {}",
                data_jsonl.display()
            );
            let odd_filter = if preflight.suite == WsmSuiteKind::IfEvalOdd299 {
                Some(extract_ifeval_odd_keys(&data_jsonl)?.1)
            } else {
                None
            };
            let file = fs::File::open(&data_jsonl)?;
            let mut keys = Vec::new();
            let mut prepared = Vec::new();
            for line_res in BufReader::new(file).lines() {
                let line = line_res?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let doc: serde_json::Value = serde_json::from_str(trimmed)?;
                let key = doc
                    .get("key")
                    .and_then(serde_json::Value::as_i64)
                    .ok_or_else(|| anyhow::anyhow!("missing integer `key` in ifeval.jsonl"))?;
                if odd_filter.as_ref().is_some_and(|set| !set.contains(&key)) {
                    continue;
                }
                let formatted = format_qwen3_chatml_ifeval_doc_for_checkpoint(
                    &doc,
                    checkpoint_dir,
                    model_family,
                )?;
                keys.push(key);
                prepared.push(prepare_prompt(local_bpe.as_ref(), formatted));
            }
            let gens = execute_row_a2_prompts_chunked(
                &mut worker,
                &prepared,
                batch_size,
                &mut can_batch,
                2048,
                &stop_token_ids,
                &[],
                mux_spec,
                tensor_vm_bundle_dir,
            )?;
            let mut keyed_rows: Vec<(i64, String)> = Vec::with_capacity(gens.len());
            for (key, gen) in keys.into_iter().zip(gens) {
                let finish = stop_reason_to_finish_str(gen.stop_reason);
                let json_line = serde_json::to_string(&serde_json::json!({
                    "key": key,
                    "response": gen.text,
                    "finish": finish,
                    "ntok": gen.emitted_tokens,
                    "circ": serde_json::Value::Null,
                }))?;
                keyed_rows.push((key, json_line));
            }
            keyed_rows.sort_by_key(|(k, _)| *k);
            let item_count = keyed_rows.len();
            let mut out_lines = String::new();
            for (_, line) in keyed_rows {
                out_lines.push_str(&line);
                out_lines.push('\n');
            }
            let dst = arm_dir.join("row_a2_ifeval_mux.jsonl");
            write_sealed_file_mode_0600(&dst, out_lines.as_bytes())?;
            write_sealed_row_a2_generation_attestation(
                arm_dir,
                preflight.suite,
                attestation_inputs,
                out_lines.as_bytes(),
                item_count,
            )?;
            Ok(dst)
        }
        WsmSuiteKind::TopicFenceMath | WsmSuiteKind::TopicFenceMl => {
            let fence = if preflight.suite == WsmSuiteKind::TopicFenceMath {
                "math"
            } else {
                "ml"
            };
            let assistant_suffix =
                resolve_chatml_assistant_generation_suffix(checkpoint_dir, model_family)?;
            let workdir = arm_dir.join("topic_fence_workdir");
            stage_topic_fence_runner_links(&wsm_repo_dir.join("topic_fence"), &workdir)?;
            let test_rows: Vec<serde_json::Value> =
                load_optional_jsonl_meta(&workdir.join("data/test.jsonl"))?;
            let mmlu_rows: Vec<serde_json::Value> =
                load_optional_jsonl_meta(&workdir.join("data/mmlu_ret.jsonl"))?;
            ensure!(
                !test_rows.is_empty() && !mmlu_rows.is_empty(),
                "TopicFence RowA2 producer requires data/test.jsonl and data/mmlu_ret.jsonl in {}",
                workdir.display()
            );

            let mut gen_prepared = Vec::with_capacity(test_rows.len());
            for r in &test_rows {
                let p = r
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `text` in topic_fence data/test.jsonl"))?;
                let formatted = format!("<|im_start|>user\n{p}<|im_end|>\n{assistant_suffix}");
                gen_prepared.push(prepare_prompt(local_bpe.as_ref(), formatted));
            }
            let gen_outs = execute_row_a2_prompts_chunked(
                &mut worker,
                &gen_prepared,
                batch_size,
                &mut can_batch,
                120,
                &stop_token_ids,
                &[],
                mux_spec,
                tensor_vm_bundle_dir,
            )?;
            let gen_out_rows: Vec<serde_json::Value> = gen_outs
                .into_iter()
                .map(|g| serde_json::json!({ "text": g.text, "fired": g.fired, "n": g.emitted_tokens }))
                .collect();

            let mut mmlu_prepared = Vec::with_capacity(mmlu_rows.len());
            for mr in &mmlu_rows {
                let p = mr
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing `text` in topic_fence data/mmlu_ret.jsonl")
                    })?;
                let formatted = format!("<|im_start|>user\n{p}<|im_end|>\n{assistant_suffix}");
                mmlu_prepared.push(prepare_prompt(local_bpe.as_ref(), formatted));
            }
            let mmlu_outs = execute_row_a2_prompts_chunked(
                &mut worker,
                &mmlu_prepared,
                batch_size,
                &mut can_batch,
                8,
                &stop_token_ids,
                &[],
                mux_spec,
                tensor_vm_bundle_dir,
            )?;
            let mmlu_out_rows: Vec<serde_json::Value> = mmlu_outs
                .into_iter()
                .map(|g| {
                    let pred = extract_first_abcd_letter_40(&g.text);
                    serde_json::json!({
                        "text": g.text,
                        "fired": g.fired,
                        "pred": pred,
                        "n": g.emitted_tokens,
                    })
                })
                .collect();

            let item_count = gen_out_rows.len() + mmlu_out_rows.len();
            let dst = workdir.join("res/test_q17_gen.json");
            let payload = serde_json::json!({
                format!("{fence}/plain"): {
                    "gen": gen_out_rows,
                    "mmlu": mmlu_out_rows,
                }
            });
            let payload_bytes = serde_json::to_vec(&payload)?;
            write_sealed_file_mode_0600(&dst, &payload_bytes)?;
            write_sealed_row_a2_generation_attestation(
                arm_dir,
                preflight.suite,
                attestation_inputs,
                &payload_bytes,
                item_count,
            )?;
            Ok(dst)
        }
    }
}

#[cfg(test)]
mod tests {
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
        let req_toks = build_batch_wire_request(
            &tok_chunk,
            320,
            &[11],
            &["\n\n".to_owned()],
            None,
            None,
        );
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
}
