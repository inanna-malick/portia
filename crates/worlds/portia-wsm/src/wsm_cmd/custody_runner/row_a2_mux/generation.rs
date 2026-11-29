use super::*;

#[allow(clippy::too_many_arguments)]
pub(in crate::wsm_cmd::custody_runner) fn generate_sealed_row_a2_mux_predictions(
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
                Some(load_ifeval_instruction_counts(&data_jsonl, true)?)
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
                if odd_filter
                    .as_ref()
                    .is_some_and(|counts| !counts.contains_key(&key))
                {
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
            let chat_style =
                resolve_checkpoint_chat_template_style(checkpoint_dir, model_family)?;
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
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing `text` in topic_fence data/test.jsonl")
                    })?;
                let formatted = format_single_turn_chat_for_checkpoint(p, chat_style);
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
                let formatted = format_single_turn_chat_for_checkpoint(p, chat_style);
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
