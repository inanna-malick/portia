//! Live `RowA2BranchlessRuntimeMux` sealed batched generation over `StdioQwenWorkerClient` +
//! `BranchlessBankMuxWireSpec` / `TorchTensorVm` (`wsm_cmd::custody_runner::row_a2_mux`).

use super::bbh::{
    load_bbh_cot_prefix, load_wsm_bbh27_task_gold_and_inputs, load_wsm_compose_task_gold_and_inputs,
};
use super::gsm::load_wsm_gsm_task_gold_and_inputs;
use super::ifeval::{
    format_qwen3_chatml_ifeval_doc_for_checkpoint, format_single_turn_chat_for_checkpoint,
    resolve_checkpoint_chat_template_style, visit_ifeval_dataset,
};
use super::topic_fence::{
    extract_first_abcd_letter_40, load_optional_jsonl_meta, stage_topic_fence_runner_links,
};
use super::write_sealed_file_mode_0600;
use crate::wsm_cmd::custody_preflight::{CustodyPreflightReceipt, WsmSuiteKind};
use anyhow::{bail, ensure, Context, Result};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensBatchRequest, GenerateRawTokensReply,
    GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{
    CartridgeBank, NormalizedWireChunk, PenOwner,
};
use portia_runtime::{
    RuntimeError, StdioQwenWorkerClient, WorkerFatalError, WorkerRequest, WorkerResponse,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const ROW_A2_GENERATION_ATTESTATION_FILENAME: &str = "row_a2_generation_attestation.json";
pub const ROW_A2_GENERATION_ATTESTATION_SCHEMA_V1: &str = "portia-row-a2-generation-attestation-v1";
pub const ROW_A2_BATCH_SIZE_ENV: &str = "PORTIA_ROW_A2_BATCH_SIZE";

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
