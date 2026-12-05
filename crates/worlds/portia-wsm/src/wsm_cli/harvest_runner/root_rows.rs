use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneGradeState { Pass, Fail, CensoredOrUnscored }

#[derive(Clone, Copy, Debug, PartialEq)]
enum GateSide { First, Second }
impl GateSide {
    fn order<T>(self, a: T, b: T) -> (T,T) {
        match self { Self::First => (a,b), Self::Second => (b,a) }
    }
}

fn sibling_labels(a: (LaneGradeState, bool), b: (LaneGradeState, bool), equation: bool)
    -> Option<(HarvestSupervisionMode, GateSide)> {
    use HarvestSupervisionMode::{StochasticRescue, EquationStyle};
    use LaneGradeState::{Pass, Fail};
    match (a,b) {
        ((Fail,_), (Pass, eq)) if !equation || eq => Some((StochasticRescue, GateSide::First)),
        ((Pass,eq), (Fail,_)) if !equation || eq => Some((StochasticRescue, GateSide::Second)),
        ((Pass,true), (Pass,false)) if equation => Some((EquationStyle, GateSide::First)),
        ((Pass,false), (Pass,true)) if equation => Some((EquationStyle, GateSide::Second)),
        _ => None,
    }
}

/// The gate sees the normalized MLP input; a same-site intervention changes the later block output.
struct SiblingLaneCursor {
    lane: usize,
    gate: GateActivation,
    block_output: Vec<f64>,
}

struct MeasuredSiblingGate {
    mode: HarvestSupervisionMode,
    observation: SiblingPairObservation,
    on: GateActivation,
    off: GateActivation,
    correction: CorrectionObservation,
}

impl HarvestCapture<'_> {
    pub(super) fn collect_root_rows(
        &self,
        worker: &mut StdioQwenWorkerClient,
        roots: usize,
        partition: CategoryPartition,
    ) -> Result<HarvestRows> {
        ensure!(partition.permits_primary_fit_or_dev_render(), "sealed roots cannot enter harvest");
        let Self {
            ref prompt_style,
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
            capture_path,
            stop_tokens,
            ..
        } = *self;
        let use_unperturbed_ref = protect_stock_pass_stems || equation_trigger_cursor;
        let grader = StandardCategoryGrader;
        let renderer = PrimaryCategoryRenderer;
        let mut groups = BTreeMap::<HarvestSupervisionMode, GateRows>::new();
        let mut prompt_end_rows: Vec<Vec<f64>> = Vec::new();
        let mut stock_pass_off_rows: Vec<Vec<f64>> = Vec::new();
        let mut sibling_pairs: Vec<SiblingPairObservation> = Vec::new();
        let mut root_records: Vec<WsmHarvestRootRecord> = Vec::with_capacity(roots);
        let mut zero_pass_roots: Vec<WsmHarvestRootRecord> = Vec::new();
        let mut twin_fallback_candidates: Vec<TwinPair> =
            Vec::with_capacity(roots);

        for root_idx in 0..roots {
            let (domain, pair, world, world_id, user_prompt_text) = match world_source {
                WsmWorldSource::Quantitative => {
                    let root_id = LatentRootId::new(
                        partition,
                        CategoryDomainKind::Reduction,
                        seed,
                        root_idx as u64,
                    );
                    let (pair, rendered) = generate_quantitative_twin(root_id, root_idx, magnitude_band)
                        .context("generating CalibrationFit quantitative twin for harvest")?;
                    let world = pair.right.clone();
                    let world_id = format!("{}:right", pair.pair_id);
                    (CategoryDomainKind::Reduction, pair, world, world_id, rendered.right.user_prompt)
                }
                WsmWorldSource::Category => {
                    let domain = if root_idx.is_multiple_of(2) {
                        CategoryDomainKind::Discourse
                    } else {
                        CategoryDomainKind::Reduction
                    };
                    let step = root_idx / 2;
                    let root_id = LatentRootId::new(
                        partition,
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
                        world,
                        world_id,
                        rendered.user_prompt,
                    )
                }
            };
            let formatted =
                prompt_style.render_prompt(&user_prompt_text, "")?;

            let prompt_token_ids = if let Some(ids) = local_bpe
                .and_then(|enc| enc.encode_checkpoint_wire(&formatted).ok())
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

            let world_sc_path = sidecar_dir.join(format!("{partition}_root_{root_idx:04}.safetensors"));
            let max_new_tokens = 128usize;
            let basis_path = sidecar_dir.join(format!("{partition}_root_{root_idx:04}.basis.safetensors"));
            let site = QwenInterventionSiteSpec { layer: inspect_layer, stem_lo: 0, stem_hi: 16, hook_point: LayerHookPoint::PreMlpNormalized };
            let req = QwenDeflatedSiblingsRequest {
                qwen_turn: QwenSiblingTurnSpec {
                    prompt_token_ids: prompt_token_ids.clone(),
                    max_new_tokens,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.0,
                    seed: seed.wrapping_add(root_idx as u64),
                    stop_token_ids: stop_tokens.stop_ids(true),
                    bank: CartridgeBank::Base,
                    kv_slot: None,
                    capture_layers: vec![inspect_layer],
                    capture_residual: true,
                    record_post_eos_final_forward: false,
                    sidecar_safetensors_out: Some(world_sc_path.clone()),
                    emit_sidecar_blob: false,
                    ..Default::default()
                },
                k_siblings: if use_unperturbed_ref {
                    lanes.saturating_sub(1).max(1)
                } else {
                    lanes
                },
                include_unperturbed_reference: use_unperturbed_ref,
                arm: QwenDeflationArm::Deflated,
                gamma: 1.0,
                intervention_site: site,
                whitener_ref: None,
                basis_safetensors_out: Some(basis_path.clone()),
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
            let post_key = format!("post_divergence_mean.{inspect_layer}");
            let lk = LayerIndex::new(inspect_layer);
            let target_pe_opt = world_sc_mats.as_ref().and_then(|m| GateActivation::read(m, "prompt_end", inspect_layer, 0))
                .or_else(|| reply.pairwise_cursors.iter()
                    .filter_map(|pw| pw.pre_divergence_cursor.as_ref()).filter(|c| c.k_div == 0)
                    .find_map(|c| c.lane_a_layers.get(&lk).or_else(|| c.lane_b_layers.get(&lk)).and_then(GateActivation::captured)));
            if let Some(pe) = &target_pe_opt { prompt_end_rows.push(pe.pre_mlp.clone()); }
            let mut lane_states = Vec::with_capacity(lanes);
            let mut lane_has_eq = Vec::with_capacity(lanes);
            let mut pass_lanes = 0usize;
            let mut fail_lanes = 0usize;
            let mut censored_lanes = 0usize;
            for lane in &reply.qwen_siblings {
                let cot_body = lane.text.split("####").next().unwrap_or(&lane.text);
                lane_has_eq.push(cot_body.contains('='));
                let obs = ModelObservation::from_generation(
                    stop_tokens,
                    lane.text.clone(),
                    lane.emitted_token_ids.clone(),
                    lane.stop_reason,
                    GenerationTokenBudget(max_new_tokens),
                );
                let v =
                    grader.grade_world(&world, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
                if lane.emitted_token_ids.is_empty() || lane.stop_reason.is_censored() || v.termination != portia_worlds_extra::category::TerminationVerdict::CleanStop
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
                    stock_pass_off_rows.push(pe0.pre_mlp.clone());
                }
            }

            let skip_root_pos = protect_stock_pass_stems && ref_passed;
            // Workers that return no basis can supply only stock histories. A partial
            // or inconsistent artifact receipt can never identify the applied operation.
            let basis_digest = match (&reply.basis_safetensors_path, &reply.basis_sha256) {
                (Some(path), Some(sha)) if path == &basis_path && basis_path.is_file() => Some(sha),
                (None, None) if !basis_path.exists() => None,
                _ => bail!("incomplete or displaced deflation basis for {world_id}"),
            };
            let cursor = |index: usize, offset: usize| -> Option<supervision::GateCursor> {
                let lane = &reply.qwen_siblings[index];
                let mut tokens = prompt_token_ids.clone();
                tokens.extend_from_slice(lane.emitted_token_ids.get(..offset)?);
                use portia_compiler::lowering::{SiblingForward, RecordedDeflation};
                let intervention = if lane.is_unperturbed_reference {
                    SiblingForward::Reference { reference_prompt_tokens: prompt_token_ids.len() }
                } else {
                    SiblingForward::Deflated(RecordedDeflation {
                        basis_sha256: basis_digest?.clone(), site, prompt_tokens: prompt_token_ids.len(),
                        preceding_siblings: index.checked_sub(usize::from(use_unperturbed_ref))?,
                    })
                };
                Some(supervision::GateCursor { tokens, intervention: Some(intervention) })
            };
            let observed_pair = |mode: HarvestSupervisionMode, side: GateSide, offset: usize,
                                 a: SiblingLaneCursor, b: SiblingLaneCursor, post_means| {
                let (mut on, mut off) = side.order(a, b);
                on.gate.cursor = cursor(on.lane, offset);
                off.gate.cursor = cursor(off.lane, offset);
                let observation = SiblingPairObservation {
                    pair_id: format!("{world_id}:{}:{}_vs_{}@k{offset}", mode.obligation(), on.lane, off.lane),
                    layer_idx: Some(inspect_layer),
                    hook_point: Some(LayerHookPoint::PreMlpNormalized),
                    world_weight: 1.0,
                    capture: SiblingCapture::PreDecision(StrictPreDecisionPair {
                        offset,
                        positive: on.gate.pre_mlp.clone(),
                        negative: off.gate.pre_mlp.clone(),
                    }),
                    post_means,
                };
                MeasuredSiblingGate { mode, observation, on: on.gate, off: off.gate,
                    correction: CorrectionObservation::BlockOutput { on: on.block_output, off: off.block_output } }
            };
            let block_output = |prefix: &str, row: usize| {
                world_sc_mats.as_ref()?.get(&format!("{prefix}_post_mlp_residual.{inspect_layer}"))?.get(row).cloned()
            };
            let mut world_pairs = Vec::new();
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
                    let Some((mode, side)) = sibling_labels((lane_states[a_i], lane_has_eq[a_i]),
                        (lane_states[b_i], lane_has_eq[b_i]), equation_trigger_cursor) else { continue };
                    let k_div = pw.k_div.expect("checked is_some");

                    let capture_at = |lane, row, inline: Option<&portia_core::CapturedLayerState>| {
                        let mats = world_sc_mats.as_ref();
                        let gate = mats.and_then(|m| GateActivation::read(m, "pre_divergence", inspect_layer, row))
                            .or_else(|| inline.and_then(GateActivation::captured))
                            .or_else(|| if k_div == 0 { mats.and_then(|m| GateActivation::read(m, "prompt_end", inspect_layer, lane)) } else { None })?;
                        let output = block_output("pre_divergence", row)
                            .or_else(|| (k_div == 0).then(|| block_output("prompt_end", lane)).flatten())?;
                        Some(SiblingLaneCursor { lane, gate, block_output: output })
                    };
                    let cursor = pw.pre_divergence_cursor.as_ref().filter(|c| c.k_div == k_div);
                    let pre_a = capture_at(a_i, 2*cur_ord, cursor.and_then(|c| c.lane_a_layers.get(&lk)));
                    let pre_b = capture_at(b_i, 2*cur_ord+1, cursor.and_then(|c| c.lane_b_layers.get(&lk)));
                    let (Some(pre_a), Some(pre_b)) = (pre_a, pre_b) else {
                        bail!(
                        "missing gate or post-MLP same-cursor observation at layer {inspect_layer} for {world_id} lanes ({a_i}, {b_i}) at k_div={k_div}"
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

                    let post_means = post_a.zip(post_b).map(|(a, b)| {
                        let (positive, negative) = side.order(a,b);
                        PostDivergenceMeanPair { positive, negative }
                    });
                    world_pairs.push(observed_pair(mode, side, k_div, pre_a, pre_b, post_means));
                }
            } else if !skip_root_pos {
                for a_i in 0..lanes {
                    for b_i in (a_i + 1)..lanes {
                        let Some((mode, side)) = sibling_labels((lane_states[a_i], lane_has_eq[a_i]),
                        (lane_states[b_i], lane_has_eq[b_i]), equation_trigger_cursor) else { continue };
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
                        let pe = |lane| Some(SiblingLaneCursor {
                            lane,
                            gate: GateActivation::read(world_sc_mats.as_ref()?, "prompt_end", inspect_layer, lane)?,
                            block_output: block_output("prompt_end", lane)?,
                        });
                        let (Some(ra), Some(rb)) = (pe(a_i), pe(b_i)) else {
                            bail!("missing prompt-end residual or gate feature for {world_id} lanes {a_i}/{b_i}")
                        };
                        world_pairs.push(observed_pair(mode, side, k_div, ra, rb, None));
                    }
                }
            }

            let n_wp = world_pairs.len();
            if n_wp > 0 {
                if let Some(sha) = basis_digest {
                    ensure!(reply.rank_valid_mask.len() == lanes - usize::from(use_unperturbed_ref)
                        && reply.rank_valid_mask.iter().filter(|ok| **ok).count() == reply.basis_rank, "inconsistent sibling rank receipt");
                    portia_compiler::lowering::DeflationBasis::publish(&basis_path, capture_path, sha, site, &prompt_token_ids, &reply.rank_valid_mask)?;
                }
                let w_inv = 1.0 / (n_wp as f64);
                for MeasuredSiblingGate { mode, observation: mut wp, on, off, correction } in world_pairs {
                    wp.world_weight = w_inv;
                    if let Some(rows) = wp.pre_decision() {
                        let distinct = if exact_bf16_zero {
                            rows_bf16_separable(&rows.positive, &rows.negative)
                        } else {
                            rows_l2_distinct(&rows.positive, &rows.negative)
                        };
                        if distinct {
                            groups.entry(mode).or_default().push(
                                on, off, &pair.root_id, HarvestPack::of(&pair),
                                HarvestFitWitness::Sibling { pair_id: wp.pair_id.clone() }, correction);
                        }
                    }
                    if partition == CategoryPartition::InternalDev {
                        if let SiblingCapture::PreDecision(c) = wp.capture {
                            wp.capture = SiblingCapture::DevGuard {
                                offset: Some(c.offset),
                                observations: portia_compiler::discovery::sibling_cov::GuardSideObservation::Both {
                                    positive: c.positive,
                                    negative: c.negative,
                                },
                            };
                        }
                        wp.post_means = None;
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
            twin_fallback_candidates.push(pair);
        }
        Ok(HarvestRows {
            groups,
            prompt_end_rows,
            stock_pass_off_rows,
            sibling_pairs,
            root_records,
            zero_pass_roots,
            twin_fallback_candidates,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failure_rescue_and_equation_style_have_independent_signs() {
        use LaneGradeState::{Pass, Fail, CensoredOrUnscored};
        let good = (Pass, true);
        let bad = (Fail, false);
        assert_eq!(sibling_labels(good, bad, false), Some((HarvestSupervisionMode::StochasticRescue, GateSide::Second)));
        assert_eq!(sibling_labels(bad, good, true), Some((HarvestSupervisionMode::StochasticRescue, GateSide::First)));
        assert_eq!(sibling_labels(good, (Pass,false), true), Some((HarvestSupervisionMode::EquationStyle, GateSide::First)));
        assert_eq!(sibling_labels(good, (Pass,false), false), None);
        assert_eq!(sibling_labels(good, (CensoredOrUnscored,false), true), None);
    }
}
