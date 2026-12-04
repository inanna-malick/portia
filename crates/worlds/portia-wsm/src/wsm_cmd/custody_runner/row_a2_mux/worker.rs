use super::*;

pub(super) fn prepare_prompt(
    local_bpe: Option<&HfPlainBpeEncoder>,
    text: String,
) -> RowA2PreparedPrompt {
    let cpu_token_ids = local_bpe.and_then(|enc| {
        enc.encode_checkpoint_wire(&text)
            .ok()
            .filter(|v| !v.is_empty())
    });
    RowA2PreparedPrompt {
        text,
        cpu_token_ids,
    }
}

pub(super) fn encode_gsm_shot_prefix_ids(
    local_bpe: Option<&HfPlainBpeEncoder>,
    shot_segments: &[String],
) -> Option<Vec<u32>> {
    let enc = local_bpe?;
    let mut joined = Vec::new();
    for seg in shot_segments {
        let toks = enc.encode_checkpoint_wire(seg).ok()?;
        joined.extend(toks);
    }
    Some(joined)
}

pub(super) fn prepare_segmented_tail_prompt(
    local_bpe: Option<&HfPlainBpeEncoder>,
    shot_prefix_ids: Option<&[u32]>,
    full_prompt: String,
    tail_segment: &str,
) -> RowA2PreparedPrompt {
    let cpu_token_ids = match (local_bpe, shot_prefix_ids) {
        (Some(enc), Some(prefix_ids)) => enc
            .encode_checkpoint_wire(tail_segment)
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
                phase: None,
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
                kv_persistence: Default::default(),
                tensor_vm_bundle_dir: tensor_vm_bundle_dir.map(Path::to_path_buf),
            },
        }
    } else {
        let prefill_req = WorkerRequest::Prefill {
            bank: CartridgeBank::Base,
            pen: PenOwner::HarnessPen,
            text: NormalizedWireChunk::from_user_prompt_envelope(&prompt.text),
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
                phase: None,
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
                kv_persistence: Default::default(),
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
pub(in crate::wsm_cmd::custody_runner) fn generate_raw_mux_prompt_on_worker(
    worker: &mut StdioQwenWorkerClient,
    local_bpe: Option<&HfPlainBpeEncoder>,
    formatted_prompt: &str,
    max_new_tokens: usize,
    stop_token_ids: Vec<u32>,
    mux_spec: Option<&BranchlessBankMuxWireSpec>,
    tensor_vm_bundle_dir: Option<&Path>,
) -> Result<(String, GenerationStopReason, usize, bool)> {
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

pub(super) fn build_batch_wire_request(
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
                    .map(|p| {
                        p.cpu_token_ids
                            .clone()
                            .expect("checked non-empty cpu_token_ids")
                    })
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
pub(super) fn execute_row_a2_prompts_chunked(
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

pub(super) fn stop_reason_to_finish_str(stop: GenerationStopReason) -> &'static str {
    match stop {
        GenerationStopReason::LengthCapCensored => "length",
        GenerationStopReason::StopToken { .. } | GenerationStopReason::StopDelimiter => "stop",
    }
}
