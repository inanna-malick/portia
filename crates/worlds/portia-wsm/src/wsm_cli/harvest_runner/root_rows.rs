use super::*;

impl HarvestCapture<'_> {
    pub(super) fn collect_root_rows(
        &self,
        worker: &mut StdioQwenWorkerClient,
        roots: usize,
    ) -> Result<HarvestRows> {
        let Self {
            model,
            family,
            inspect_layer,
            seed,
            lanes,
            world_source,
            magnitude_band,
            exact_bf16_zero,
            protect_stock_pass_stems,
            equation_trigger_cursor,
            local_bpe,
            sidecar_dir,
        } = *self;
        let use_unperturbed_ref = protect_stock_pass_stems || equation_trigger_cursor;
        let grader = StandardCategoryGrader;
        let renderer = PrimaryCategoryRenderer;
        let mut pos_rows: Vec<Vec<f64>> = Vec::new();
        let mut neg_rows: Vec<Vec<f64>> = Vec::new();
        let mut prompt_end_rows: Vec<Vec<f64>> = Vec::new();
        let mut stock_pass_off_rows: Vec<Vec<f64>> = Vec::new();
        let mut sibling_pairs: Vec<SiblingPairObservation> = Vec::new();
        let mut root_records: Vec<WsmHarvestRootRecord> = Vec::with_capacity(roots);
        let mut zero_pass_roots: Vec<WsmHarvestRootRecord> = Vec::new();
        let mut twin_fallback_candidates: Vec<(usize, TwinPair, bool, Option<Vec<f64>>)> =
            Vec::with_capacity(roots);

        for root_idx in 0..roots {
            let (domain, pair, pick_right, world, world_id, user_prompt_text) = match world_source {
                WsmWorldSource::LunaWordShells => {
                    let root_id = LatentRootId::new(
                        CategoryPartition::CalibrationFit,
                        CategoryDomainKind::Reduction,
                        seed,
                        root_idx as u64,
                    );
                    let word_pair =
                        generate_word_shell_twin_in_profile(root_id, root_idx, magnitude_band)
                            .context("generating CalibrationFit Luna word-shell twin for harvest")?;
                    let pick_right = match word_pair.recipe {
                        WordShellTwinRecipe::MagnitudePanic
                        | WordShellTwinRecipe::RedHerringDistractor => true,
                        WordShellTwinRecipe::FramingFlip
                        | WordShellTwinRecipe::MultilingualFlip => root_idx % 2 == 1,
                    };
                    let pair = word_pair.to_category_twin_pair();
                    let (world, world_id, prompt_text) = if pick_right {
                        (
                            pair.right.clone(),
                            format!("{}:right", pair.pair_id),
                            word_pair.right.rendered_prompt.user_prompt,
                        )
                    } else {
                        (
                            pair.left.clone(),
                            format!("{}:left", pair.pair_id),
                            word_pair.left.rendered_prompt.user_prompt,
                        )
                    };
                    (
                        CategoryDomainKind::Reduction,
                        pair,
                        pick_right,
                        world,
                        world_id,
                        prompt_text,
                    )
                }
                WsmWorldSource::Category => {
                    let domain = if root_idx.is_multiple_of(2) {
                        CategoryDomainKind::Discourse
                    } else {
                        CategoryDomainKind::Reduction
                    };
                    let step = root_idx / 2;
                    let root_id = LatentRootId::new(
                        CategoryPartition::CalibrationFit,
                        domain,
                        seed,
                        root_idx as u64,
                    );
                    let pair = match domain {
                        CategoryDomainKind::Discourse => {
                            let recipe =
                                DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                            generate_discourse_twin_pair(root_id, recipe)
                        }
                        CategoryDomainKind::Reduction => {
                            let recipe =
                                ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                            generate_reduction_twin_pair(root_id, recipe)
                        }
                    };
                    let pick_right = matches!(pair.target_side(), Some(TwinTargetSide::Right));
                    let (world, mut tape, world_id) = if pick_right {
                        (
                            pair.right.clone(),
                            pair.right_tape.reset_for_replay(),
                            format!("{}:right", pair.pair_id),
                        )
                    } else {
                        (
                            pair.left.clone(),
                            pair.left_tape.reset_for_replay(),
                            format!("{}:left", pair.pair_id),
                        )
                    };
                    let rendered = renderer
                        .render_fit_or_dev_world(&world, &mut tape)
                        .context("rendering CalibrationFit world for wsm harvest")?;
                    (
                        domain,
                        pair,
                        pick_right,
                        world,
                        world_id,
                        rendered.user_prompt,
                    )
                }
            };
            let formatted =
                format_qwen3_wsm_prompt_with_family(model, family, &user_prompt_text, "");

            let prompt_token_ids = if let Some(ids) = local_bpe
                .and_then(|enc| enc.encode_plain(&formatted).ok())
                .map(portia_core::exo::PlainBpeTokens::into_vec)
                .filter(|v| !v.is_empty())
            {
                ids
            } else {
                let prefill_req = WorkerRequest::Prefill {
                    bank: CartridgeBank::Base,
                    pen: PenOwner::HarnessPen,
                    text: NormalizedWireChunk::from_user_prompt_envelope(&formatted),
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
                            "worker tokenized harvest prompt into 0 tokens"
                        );
                        token_ids
                    }
                    other => bail!("unexpected Prefill response during wsm harvest: {other:?}"),
                }
            };

            let world_sc_path = sidecar_dir.join(format!("root_{root_idx:04}.safetensors"));
            let max_new_tokens = 128usize;
            let req = QwenDeflatedSiblingsRequest {
                qwen_turn: QwenSiblingTurnSpec {
                    prompt_token_ids: prompt_token_ids.clone(),
                    max_new_tokens,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.0,
                    seed: seed.wrapping_add(root_idx as u64),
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
                    sidecar_safetensors_out: Some(world_sc_path.clone()),
                    emit_sidecar_blob: false,
                },
                k_siblings: if use_unperturbed_ref {
                    lanes.saturating_sub(1).max(1)
                } else {
                    lanes
                },
                include_unperturbed_reference: use_unperturbed_ref,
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
            let reply = worker
                .generate_qwen_deflated_siblings(req)
                .with_context(|| format!("generate_qwen_deflated_siblings failed on {world_id}"))?;
            ensure!(
                reply.qwen_siblings.len() == lanes,
                "expected {lanes} sibling lanes on {world_id}, got {}",
                reply.qwen_siblings.len()
            );

            let world_sc_mats = verify_and_load_world_sidecar(
                &world_sc_path,
                reply.sidecar_sha256.as_deref(),
                &world_id,
            )?;
            let pre_key = format!("pre_divergence.{inspect_layer}");
            let post_key = format!("post_divergence_mean.{inspect_layer}");
            let pe_key = format!("prompt_end.{inspect_layer}");
            let lk = LayerIndex::new(inspect_layer);
            let mut target_pe_opt: Option<Vec<f64>> = None;
            if let Some(pe_mat) = world_sc_mats.as_ref().and_then(|m| m.get(&pe_key)) {
                if let Some(first_pe) = pe_mat.first() {
                    prompt_end_rows.push(first_pe.clone());
                    target_pe_opt = Some(first_pe.clone());
                }
            }
            if target_pe_opt.is_none() {
                target_pe_opt = reply.pairwise_cursors.iter().find_map(|pw| {
                    pw.pre_divergence_cursor
                        .as_ref()
                        .filter(|c| c.k_div == 0)
                        .and_then(|c| {
                            c.lane_a_layers
                                .get(&lk)
                                .or_else(|| c.lane_b_layers.get(&lk))
                        })
                        .map(|st| st.pre_mlp.clone())
                });
            }

            #[derive(Clone, Copy, PartialEq, Eq)]
            enum LaneGradeState {
                Pass,
                Fail,
                CensoredOrUnscored,
            }
            let mut lane_states = Vec::with_capacity(lanes);
            let mut lane_has_eq = Vec::with_capacity(lanes);
            let mut pass_lanes = 0usize;
            let mut fail_lanes = 0usize;
            let mut censored_lanes = 0usize;
            for lane in &reply.qwen_siblings {
                let cot_body = lane.text.split("####").next().unwrap_or(&lane.text);
                lane_has_eq.push(cot_body.contains('='));
                let stop_tag = serde_json::to_value(lane.stop_reason)?
                    .as_str()
                    .unwrap_or("other_stop_token")
                    .to_string();
                let obs = ModelObservation {
                    response_text: lane.text.clone(),
                    emitted_token_ids: lane.emitted_token_ids.clone(),
                    stop_reason: ObservedStopReason::from_qwen_worker_stop(
                        &stop_tag,
                        lane.raw_stop_token_id,
                        max_new_tokens as u32,
                    ),
                    observed_tool_calls: 0,
                };
                let v =
                    grader.grade_world(&world, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
                if lane.stop_reason.is_censored()
                    || matches!(
                        v.scoreability,
                        Scoreability::CensoredAtCap | Scoreability::UnscoredOpenRoute
                    )
                {
                    censored_lanes += 1;
                    lane_states.push(LaneGradeState::CensoredOrUnscored);
                } else if v.is_strict_pass() {
                    pass_lanes += 1;
                    lane_states.push(LaneGradeState::Pass);
                } else {
                    fail_lanes += 1;
                    lane_states.push(LaneGradeState::Fail);
                }
            }

            let ref_passed = use_unperturbed_ref
                && lane_states.first().copied() == Some(LaneGradeState::Pass);
            if ref_passed
                && (protect_stock_pass_stems
                    || (equation_trigger_cursor && !lane_has_eq.first().copied().unwrap_or(false)))
            {
                let ref_stem_key = format!("ref_stem.{inspect_layer}");
                if let Some(stem_mat) = world_sc_mats.as_ref().and_then(|m| m.get(&ref_stem_key)) {
                    stock_pass_off_rows.extend(stem_mat.iter().cloned());
                } else if let Some(ref pe0) = target_pe_opt {
                    stock_pass_off_rows.push(pe0.clone());
                }
            }

            let skip_root_pos = protect_stock_pass_stems && ref_passed;
            let mut world_pairs: Vec<SiblingPairObservation> = Vec::new();
            if !skip_root_pos && !reply.pairwise_cursors.is_empty() {
                let mut non_ident_ord = 0usize;
                for pw in &reply.pairwise_cursors {
                    let is_divergent = pw.verdict != SiblingPairVerdictKind::IdenticalNoDivergence
                        && pw.k_div.is_some();
                    let cur_ord = non_ident_ord;
                    if is_divergent {
                        non_ident_ord += 1;
                    } else {
                        continue;
                    }
                    let (a_i, b_i) = (pw.lane_a, pw.lane_b);
                    if a_i >= lane_states.len() || b_i >= lane_states.len() {
                        continue;
                    }
                    let a_is_pass = if equation_trigger_cursor {
                        match (
                            lane_states[a_i],
                            lane_has_eq[a_i],
                            lane_states[b_i],
                            lane_has_eq[b_i],
                        ) {
                            (LaneGradeState::Pass, true, LaneGradeState::Fail, _)
                            | (LaneGradeState::Pass, true, LaneGradeState::Pass, false) => true,
                            (LaneGradeState::Fail, _, LaneGradeState::Pass, true)
                            | (LaneGradeState::Pass, false, LaneGradeState::Pass, true) => false,
                            _ => continue,
                        }
                    } else {
                        match (lane_states[a_i], lane_states[b_i]) {
                            (LaneGradeState::Pass, LaneGradeState::Fail) => true,
                            (LaneGradeState::Fail, LaneGradeState::Pass) => false,
                            _ => continue,
                        }
                    };
                    let k_div = pw.k_div.expect("checked is_some");

                    let pre_a = world_sc_mats
                        .as_ref()
                        .and_then(|m| m.get(&pre_key))
                        .and_then(|rows| rows.get(2 * cur_ord).cloned())
                        .or_else(|| {
                            pw.pre_divergence_cursor
                                .as_ref()
                                .filter(|c| c.k_div == k_div)
                                .and_then(|c| c.lane_a_layers.get(&lk))
                                .map(|st| st.pre_mlp.clone())
                        })
                        .or_else(|| {
                            if k_div == 0 {
                                world_sc_mats
                                    .as_ref()
                                    .and_then(|m| m.get(&pe_key))
                                    .and_then(|rows| rows.get(a_i).cloned())
                            } else {
                                None
                            }
                        });
                    let pre_b = world_sc_mats
                        .as_ref()
                        .and_then(|m| m.get(&pre_key))
                        .and_then(|rows| rows.get(2 * cur_ord + 1).cloned())
                        .or_else(|| {
                            pw.pre_divergence_cursor
                                .as_ref()
                                .filter(|c| c.k_div == k_div)
                                .and_then(|c| c.lane_b_layers.get(&lk))
                                .map(|st| st.pre_mlp.clone())
                        })
                        .or_else(|| {
                            if k_div == 0 {
                                world_sc_mats
                                    .as_ref()
                                    .and_then(|m| m.get(&pe_key))
                                    .and_then(|rows| rows.get(b_i).cloned())
                            } else {
                                None
                            }
                        });
                    let (Some(pre_a), Some(pre_b)) = (pre_a, pre_b) else {
                        bail!(
                        "missing pre_divergence activation row at layer {inspect_layer} for {world_id} lanes ({a_i}, {b_i}) at k_div={k_div}"
                    );
                    };

                    let post_a = pw.post_divergence_span.as_ref().and_then(|sp| {
                        if !sp.has_nonempty_suffix() {
                            return None;
                        }
                        sp.sidecar_row_range
                            .and_then(|(lo, _)| {
                                world_sc_mats
                                    .as_ref()
                                    .and_then(|m| m.get(&post_key))
                                    .and_then(|rows| rows.get(lo).cloned())
                            })
                            .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
                    });
                    let post_b = pw.post_divergence_span_b.as_ref().and_then(|sp| {
                        if !sp.has_nonempty_suffix() {
                            return None;
                        }
                        sp.sidecar_row_range
                            .and_then(|(lo, _)| {
                                world_sc_mats
                                    .as_ref()
                                    .and_then(|m| m.get(&post_key))
                                    .and_then(|rows| rows.get(lo).cloned())
                            })
                            .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
                    });

                    let (pre_pos, pre_neg) = if a_is_pass {
                        (pre_a, pre_b)
                    } else {
                        (pre_b, pre_a)
                    };
                    let (post_pos, post_neg) = match (post_a, post_b) {
                        (Some(pa), Some(pb)) => {
                            if a_is_pass {
                                (Some(pa), Some(pb))
                            } else {
                                (Some(pb), Some(pa))
                            }
                        }
                        _ => (None, None),
                    };

                    let (pos_idx, neg_idx) = if a_is_pass { (a_i, b_i) } else { (b_i, a_i) };
                    world_pairs.push(SiblingPairObservation {
                        pair_id: format!("{world_id}:pass{pos_idx}_vs_fail{neg_idx}@k{k_div}"),
                        split: SiblingObservationSplit::CalibrationFit,
                        layer_idx: Some(inspect_layer),
                        hook_point: Some(
                            portia_core::relay::protocol::LayerHookPoint::PreMlpNormalized,
                        ),
                        world_weight: 1.0,
                        k_div: Some(k_div),
                        pre_divergence_pos_row: Some(pre_pos),
                        pre_divergence_neg_row: Some(pre_neg),
                        post_divergence_pos_mean: post_pos,
                        post_divergence_neg_mean: post_neg,
                    });
                }
            } else if !skip_root_pos {
                for a_i in 0..lanes {
                    for b_i in (a_i + 1)..lanes {
                        let a_is_pass = match (lane_states[a_i], lane_states[b_i]) {
                            (LaneGradeState::Pass, LaneGradeState::Fail) => true,
                            (LaneGradeState::Fail, LaneGradeState::Pass) => false,
                            _ => continue,
                        };
                        let part = partition_qwen_sibling_tokens(
                            prompt_token_ids.len(),
                            &reply.qwen_siblings[a_i],
                            &reply.qwen_siblings[b_i],
                        );
                        let k_div = match part {
                            SiblingDivergenceVerdict::Diverged { cursor, .. }
                            | SiblingDivergenceVerdict::StrictPrefix { cursor, .. } => cursor.k_div,
                            SiblingDivergenceVerdict::IdenticalNoDivergence { .. } => continue,
                        };
                        if k_div > 0 {
                            bail!(
                            "missing pre_divergence activation row at layer {inspect_layer} for {world_id} lanes ({a_i}, {b_i}) at k_div={k_div}"
                        );
                        }
                        let pe_mat = (k_div == 0)
                            .then(|| world_sc_mats.as_ref().and_then(|m| m.get(&pe_key)))
                            .flatten();
                        let (Some(ra), Some(rb)) = (
                            pe_mat.and_then(|r| r.get(a_i).cloned()),
                            pe_mat.and_then(|r| r.get(b_i).cloned()),
                        ) else {
                            continue;
                        };
                        let (pre_pos, pre_neg, pos_idx, neg_idx) = if a_is_pass {
                            (ra, rb, a_i, b_i)
                        } else {
                            (rb, ra, b_i, a_i)
                        };
                        world_pairs.push(SiblingPairObservation {
                            pair_id: format!("{world_id}:pass{pos_idx}_vs_fail{neg_idx}@k{k_div}"),
                            split: SiblingObservationSplit::CalibrationFit,
                            layer_idx: Some(inspect_layer),
                            hook_point: Some(
                                portia_core::relay::protocol::LayerHookPoint::PreMlpNormalized,
                            ),
                            world_weight: 1.0,
                            k_div: Some(k_div),
                            pre_divergence_pos_row: Some(pre_pos),
                            pre_divergence_neg_row: Some(pre_neg),
                            post_divergence_pos_mean: None,
                            post_divergence_neg_mean: None,
                        });
                    }
                }
            }

            let n_wp = world_pairs.len();
            if n_wp > 0 {
                let w_inv = 1.0 / (n_wp as f64);
                for mut wp in world_pairs {
                    wp.world_weight = w_inv;
                    let pre_distinct =
                        match (&wp.pre_divergence_pos_row, &wp.pre_divergence_neg_row) {
                            (Some(a), Some(b)) => {
                                if exact_bf16_zero {
                                    rows_bf16_separable(a, b)
                                } else {
                                    rows_l2_distinct(a, b)
                                }
                            }
                            _ => false,
                        };
                    if pre_distinct {
                        if let (Some(ref pr), Some(ref nr)) =
                            (&wp.pre_divergence_pos_row, &wp.pre_divergence_neg_row)
                        {
                            pos_rows.push(pr.clone());
                            neg_rows.push(nr.clone());
                        }
                    }
                    sibling_pairs.push(wp);
                }
            }

            let root_rec = WsmHarvestRootRecord {
                root_index: root_idx,
                world_id,
                domain,
                lanes_evaluated: lanes,
                pass_lanes,
                fail_lanes,
                censored_or_unscored_lanes: censored_lanes,
                divergent_pairs_emitted: n_wp,
            };
            if pass_lanes == 0 {
                zero_pass_roots.push(root_rec.clone());
            }
            root_records.push(root_rec);
            twin_fallback_candidates.push((root_idx, pair, pick_right, target_pe_opt));
        }
        Ok(HarvestRows {
            pos_rows,
            neg_rows,
            prompt_end_rows,
            stock_pass_off_rows,
            sibling_pairs,
            root_records,
            zero_pass_roots,
            twin_fallback_candidates,
        })
    }
}
