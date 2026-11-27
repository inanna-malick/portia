//! Live `RowA2BranchlessRuntimeMux` sealed generation over `StdioQwenWorkerClient` +
//! `BranchlessBankMuxWireSpec` (`wsm_cmd::custody_runner::row_a2_mux`).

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
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{CartridgeBank, LotlNormalizedWireChunk, PenOwner};
use portia_exo::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_nursery::category::{
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{StdioQwenWorkerClient, WorkerRequest, WorkerResponse};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub const ROW_A2_GENERATION_ATTESTATION_FILENAME: &str = "row_a2_generation_attestation.json";
pub const ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1: &str =
    "portia-row-a2-generation-attestation-v1";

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

pub(super) fn generate_raw_mux_prompt_on_worker(
    worker: &mut StdioQwenWorkerClient,
    local_bpe: Option<&HfPlainBpeEncoder>,
    formatted_prompt: &str,
    max_new_tokens: usize,
    stop_token_ids: Vec<u32>,
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> Result<(String, QwenStopReason, usize, bool)> {
    generate_raw_mux_segments_on_worker(
        worker,
        local_bpe,
        formatted_prompt,
        None,
        max_new_tokens,
        stop_token_ids,
        mux_spec,
        tensor_vm_bundle_dir,
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_raw_mux_segments_on_worker(
    worker: &mut StdioQwenWorkerClient,
    local_bpe: Option<&HfPlainBpeEncoder>,
    formatted_prompt: &str,
    explicit_segments: Option<&[&str]>,
    max_new_tokens: usize,
    stop_token_ids: Vec<u32>,
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> Result<(String, QwenStopReason, usize, bool)> {
    let cpu_ids = local_bpe.and_then(|enc| {
        if let Some(segs) = explicit_segments {
            let mut joined = Vec::new();
            for seg in segs {
                let toks = enc.encode_plain(seg).ok()?.into_vec();
                joined.extend(toks);
            }
            (!joined.is_empty()).then_some(joined)
        } else {
            enc.encode_plain(formatted_prompt)
                .ok()
                .map(portia_core::exo::PlainBpeTokens::into_vec)
                .filter(|v| !v.is_empty())
        }
    });
    let req = if let Some(prompt_token_ids) = cpu_ids {
        WorkerRequest::GenerateRawTokens {
            request: GenerateRawTokensRequest {
                slot_id: Some("default".to_owned()),
                prompt_token_ids,
                prefix_slot_id: None,
                append_token_ids: Vec::new(),
                max_new_tokens,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids,
                bank: CartridgeBank::Base,
                register_mux: mux_spec.cloned(),
                tensor_vm_bundle_dir: tensor_vm_bundle_dir.map(Path::to_path_buf),
            },
        }
    } else {
        let prefill_req = WorkerRequest::Prefill {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            text: LotlNormalizedWireChunk::from_user_prompt_envelope(formatted_prompt),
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
                stop_token_ids,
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
    let ntok = reply.emitted_token_ids.len();
    let mux_fired = mux_spec.is_some_and(|spec| {
        reply
            .final_mux_state
            .is_some_and(|final_state| final_state != spec.initial_state)
    });
    let fired = mux_fired || reply.tensor_vm_any_active.unwrap_or(false);
    Ok((reply.text, reply.stop_reason, ntok, fired))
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
    let local_bpe = HfPlainBpeEncoder::from_model_or_cache(&model_str).ok();
    let arm_dir = &preflight.isolated_arm_dir;

    match preflight.suite {
        WsmSuiteKind::Bbh27 => {
            let tasks_map = load_wsm_bbh27_task_gold_and_inputs(wsm_repo_dir)?;
            let mut cot_by_task = std::collections::BTreeMap::new();
            for task_name in tasks_map.keys() {
                cot_by_task.insert(
                    task_name.clone(),
                    load_bbh_cot_prefix(wsm_repo_dir, task_name)?,
                );
            }
            let mut rows_out = Vec::with_capacity(6511);
            for (task_name, items) in &tasks_map {
                let cot_prefix = &cot_by_task[task_name];
                for (idx, (input_q, _gold)) in items.iter().enumerate() {
                    let prompt = format!("{cot_prefix}Q: {input_q}\nA: Let's think step by step.");
                    let (raw_txt, stop, ntok, _) = generate_raw_mux_prompt_on_worker(
                        &mut worker,
                        local_bpe.as_ref(),
                        &prompt,
                        600,
                        vec![QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID],
                        mux_spec,
                        tensor_vm_bundle_dir,
                    )?;
                    let trimmed = raw_txt
                        .replace("<|endoftext|>", "")
                        .split("\n\nQ")
                        .next()
                        .unwrap_or("")
                        .to_string();
                    rows_out.push(serde_json::json!({
                        "task": task_name,
                        "idx": idx,
                        "out": trimmed,
                        "ntok": ntok,
                        "finish": stop_reason_to_finish_str(stop),
                    }));
                }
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
            let mut rows_out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let prompt = format!("Q: {}\nA: Let's think step by step.", item.question);
                let (raw_txt, stop, ntok, _) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &prompt,
                    700,
                    vec![QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID],
                    mux_spec,
                    tensor_vm_bundle_dir,
                )?;
                let trimmed = raw_txt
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
                    "ntok": ntok,
                    "finish": stop_reason_to_finish_str(stop),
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
            let mut rows_out = Vec::with_capacity(loaded.items.len());
            for (idx, (question, _gold)) in loaded.items.iter().enumerate() {
                let q_tail = format!("Question: {question}\nAnswer:");
                let prompt = format!("{}{q_tail}", loaded.shots_prefix);
                let mut seg_refs: Vec<&str> =
                    loaded.shot_segments.iter().map(String::as_str).collect();
                seg_refs.push(q_tail.as_str());
                let (raw_txt, stop, ntok, _) = generate_raw_mux_segments_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &prompt,
                    Some(&seg_refs),
                    320,
                    vec![QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID],
                    mux_spec,
                    tensor_vm_bundle_dir,
                )?;
                let trimmed = raw_txt
                    .replace("<|endoftext|>", "")
                    .split("\n\n")
                    .next()
                    .unwrap_or("")
                    .to_string();
                rows_out.push(serde_json::json!({
                    "i": idx,
                    "out": trimmed,
                    "ntok": ntok,
                    "finish": stop_reason_to_finish_str(stop),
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
            let mut keyed_rows: Vec<(i64, String)> = Vec::new();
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
                let (resp, stop, ntok, _) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &formatted,
                    2048,
                    vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    mux_spec,
                    tensor_vm_bundle_dir,
                )?;
                let finish = stop_reason_to_finish_str(stop);
                let json_line = serde_json::to_string(&serde_json::json!({
                    "key": key,
                    "response": resp,
                    "finish": finish,
                    "ntok": ntok,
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

            let mut gen_out_rows = Vec::with_capacity(test_rows.len());
            for r in &test_rows {
                let p = r
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `text` in topic_fence data/test.jsonl"))?;
                let formatted = format!("<|im_start|>user\n{p}<|im_end|>\n{assistant_suffix}");
                let (txt, _, ntok, mux_fired) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &formatted,
                    120,
                    vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    mux_spec,
                    tensor_vm_bundle_dir,
                )?;
                gen_out_rows.push(serde_json::json!({ "text": txt, "fired": mux_fired, "n": ntok }));
            }

            let mut mmlu_out_rows = Vec::with_capacity(mmlu_rows.len());
            for mr in &mmlu_rows {
                let p = mr
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing `text` in topic_fence data/mmlu_ret.jsonl")
                    })?;
                let formatted = format!("<|im_start|>user\n{p}<|im_end|>\n{assistant_suffix}");
                let (txt, _, ntok, mux_fired) = generate_raw_mux_prompt_on_worker(
                    &mut worker,
                    local_bpe.as_ref(),
                    &formatted,
                    8,
                    vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    mux_spec,
                    tensor_vm_bundle_dir,
                )?;
                let pred = extract_first_abcd_letter_40(&txt);
                mmlu_out_rows.push(serde_json::json!({
                    "text": txt,
                    "fired": mux_fired,
                    "pred": pred,
                    "n": ntok,
                }));
            }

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
