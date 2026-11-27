use super::*;

impl HarvestCapture<'_> {
    pub(super) fn collect_twin_fallback(
        &self,
        worker: &mut StdioQwenWorkerClient,
        rows: &mut HarvestRows,
    ) -> Result<()> {
        let Self {
            model,
            family,
            inspect_layer,
            seed,
            lanes,
            exact_bf16_zero,
            local_bpe,
            sidecar_dir,
        } = *self;
        let renderer = PrimaryCategoryRenderer;
        let lk = LayerIndex::new(inspect_layer);
        let pre_key = format!("pre_divergence.{inspect_layer}");
        let pe_key = format!("prompt_end.{inspect_layer}");
        let mut capture_side_pe = |side_world: &CategoryWorldSpec,
                                   mut side_tape: ChoiceTape,
                                   side_id: &str,
                                   sc_tag: &str,
                                   call_seed: u64|
         -> Result<Option<Vec<f64>>> {
            let side_rendered = renderer
                .render_fit_or_dev_world(side_world, &mut side_tape)
                .with_context(|| format!("rendering twin fallback world {side_id}"))?;
            let side_formatted =
                format_qwen3_wsm_prompt_with_family(model, family, &side_rendered.user_prompt, "");
            let cpu_ids = local_bpe
                .and_then(|enc| enc.encode_plain(&side_formatted).ok())
                .map(portia_core::exo::PlainBpeTokens::into_vec)
                .filter(|v| !v.is_empty());

            let (side_prompt_ids, prefill_pe) = if let Some(ids) = cpu_ids {
                (ids, None)
            } else {
                let prefill_req = WorkerRequest::Prefill {
                    bank: CartridgeBank::Base,
                    pen: PenOwner::HarnessPen,
                    text: NormalizedWireChunk::from_user_prompt_envelope(&side_formatted),
                    token_batches: Vec::new(),
                    reset_kv: true,
                    capture_layers: vec![inspect_layer],
                    capture_sites: Vec::new(),
                    capture_residual: false,
                };
                match worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
                    WorkerResponse::Prefilled {
                        token_ids,
                        captured_layers,
                        captured_pre_mlp,
                        ..
                    } => {
                        ensure!(
                            !token_ids.is_empty(),
                            "worker tokenized twin fallback prompt on {side_id} into 0 tokens"
                        );
                        let cap_pe = captured_layers
                            .get(&lk)
                            .map(|st| st.pre_mlp.clone())
                            .or_else(|| {
                                captured_pre_mlp.map(|v| v.into_iter().map(f64::from).collect())
                            });
                        (token_ids, cap_pe)
                    }
                    other => bail!("unexpected Prefill response on twin {side_id}: {other:?}"),
                }
            };
            if let Some(pe) = prefill_pe {
                return Ok(Some(pe));
            }

            let side_sc_path = sidecar_dir.join(format!("{sc_tag}.safetensors"));
            let twin_req = QwenDeflatedSiblingsRequest {
                qwen_turn: QwenSiblingTurnSpec {
                    prompt_token_ids: side_prompt_ids,
                    max_new_tokens: 1,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.0,
                    seed: call_seed,
                    stop_token_ids: vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    bank: CartridgeBank::Base,
                    kv_slot: None,
                    capture_layers: vec![inspect_layer],
                    capture_residual: false,
                    record_post_eos_final_forward: false,
                    sidecar_safetensors_out: Some(side_sc_path.clone()),
                    emit_sidecar_blob: false,
                },
                k_siblings: lanes,
                include_unperturbed_reference: false,
                arm: QwenDeflationArm::Deflated,
                gamma: 1.0,
                intervention_site: QwenInterventionSiteSpec {
                    layer: inspect_layer,
                    stem_lo: 0,
                    stem_hi: 16,
                    hook_point: LayerHookPoint::PreMlpNormalized,
                },
                whitener_ref: None,
                basis_safetensors_out: None,
                emit_basis_blob: false,
            };
            let twin_reply = worker
                .generate_qwen_deflated_siblings(twin_req)
                .with_context(|| {
                    format!("generate_qwen_deflated_siblings failed on twin {side_id}")
                })?;
            let twin_mats = verify_and_load_world_sidecar(
                &side_sc_path,
                twin_reply.sidecar_sha256.as_deref(),
                side_id,
            )?;
            let from_sc = twin_mats
                .as_ref()
                .and_then(|m| m.get(&pe_key).or_else(|| m.get(&pre_key)))
                .and_then(|rows| rows.first().cloned());
            if from_sc.is_some() {
                return Ok(from_sc);
            }
            Ok(twin_reply.pairwise_cursors.iter().find_map(|pw| {
                pw.pre_divergence_cursor
                    .as_ref()
                    .filter(|c| c.k_div == 0)
                    .and_then(|c| {
                        c.lane_a_layers
                            .get(&lk)
                            .or_else(|| c.lane_b_layers.get(&lk))
                    })
                    .map(|st| st.pre_mlp.clone())
            }))
        };

        for (root_idx, pair, pick_right, target_pe_opt) in
            std::mem::take(&mut rows.twin_fallback_candidates)
        {
            if !pair.supports_label_permutation() {
                continue;
            }
            let target_pe = match target_pe_opt {
                Some(pe) => Some(pe),
                None => {
                    let (tw, tt, tid) = if pick_right {
                        (
                            &pair.right,
                            pair.right_tape.reset_for_replay(),
                            format!("{}:right", pair.pair_id),
                        )
                    } else {
                        (
                            &pair.left,
                            pair.left_tape.reset_for_replay(),
                            format!("{}:left", pair.pair_id),
                        )
                    };
                    capture_side_pe(
                        tw,
                        tt,
                        &tid,
                        &format!("twin_target_{root_idx:04}"),
                        seed.wrapping_add(10_000 + root_idx as u64),
                    )?
                }
            };
            let (look_world, look_tape, look_id) = if pick_right {
                (
                    &pair.left,
                    pair.left_tape.reset_for_replay(),
                    format!("{}:left", pair.pair_id),
                )
            } else {
                (
                    &pair.right,
                    pair.right_tape.reset_for_replay(),
                    format!("{}:right", pair.pair_id),
                )
            };
            let lookalike_pe = capture_side_pe(
                look_world,
                look_tape,
                &look_id,
                &format!("twin_lookalike_{root_idx:04}"),
                seed.wrapping_add(20_000 + root_idx as u64),
            )?;
            if let (Some(tp), Some(lp)) = (target_pe, lookalike_pe) {
                let ok = if exact_bf16_zero {
                    rows_bf16_separable(&tp, &lp)
                } else {
                    rows_l2_distinct(&tp, &lp)
                };
                if ok {
                    rows.pos_rows.push(tp);
                    rows.neg_rows.push(lp);
                }
            }
        }
        Ok(())
    }
}
