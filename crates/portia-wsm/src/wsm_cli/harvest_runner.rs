//! Same-world multi-lane `CalibrationFit` sibling continuation harvester (`wsm harvest`) with
//! optional `--exact-bf16-zero` background-prefix sidecar capture.

use super::format_qwen3_wsm_prompt_with_family;
use super::harvest_support::{
    build_harvest_topology_witness, capture_harvest_bf16_background_rows,
    infer_snapshot_revision_from_dir, load_required_harvest_norm_weight, parse_dtype,
    resolve_effective_harvest_ckpt_dir, rows_bf16_separable, rows_l2_distinct,
    verify_and_load_world_sidecar, write_sidecar_atomic, WsmHarvestMetadata, WsmHarvestRootRecord,
};
use crate::write_json_atomic_persist;
use crate::wsm_cmd::bf16_gate::MIN_LIVE_BF16_SILENCE_PREFIXES;
use anyhow::{bail, ensure, Context, Result};
use portia_compiler::cartridge_compile::category_v2::{
    CategorySlotObligationSpec, CategoryV2CompileInputSpec,
};
use portia_compiler::cartridge_compile::MountTarget;
use portia_compiler::discovery::sibling_cov::{SiblingObservationSplit, SiblingPairObservation};
use portia_compiler::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
    LoweredCircuitPlan, StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_compiler::Qwen35CheckpointConfig;
use portia_core::relay::protocol::sibling_deflation::{
    partition_qwen_sibling_tokens, LayerHookPoint, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenSiblingTurnSpec, SiblingDivergenceVerdict,
    SiblingPairVerdictKind,
};
use portia_core::{
    CartridgeBank, ComputeDtype, LayerIndex, LotlNormalizedWireChunk, MountPolicy, PenOwner,
};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_worlds_extra::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryWorldSpec, ChoiceTape, DiscourseTwinRecipe, LatentRootId,
    ModelObservation, ObservedStopReason, PrimaryCategoryRenderer, ReductionTwinRecipe,
    Scoreability, StandardCategoryGrader, ToolCreditPolicy, TwinPair, TwinTargetSide,
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{StdioQwenWorkerClient, WorkerRequest, WorkerResponse};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    run_wsm_harvest_with_worker_and_options(
        worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        false,
        MIN_LIVE_BF16_SILENCE_PREFIXES,
        out_spec_json,
        out_sidecar_safetensors,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker_and_options(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    ensure!(roots >= 1, "--roots must be >= 1, got {roots}");
    ensure!(
        lanes >= 2,
        "--lanes must be >= 2 to pair same-world PASS vs FAIL continuations, got {lanes}"
    );
    if exact_bf16_zero {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }

    let effective_dtype = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.compute_dtype)
        .or_else(|| worker.provenance.dtype.as_deref().and_then(parse_dtype))
        .unwrap_or(ComputeDtype::Bfloat16);
    let effective_ckpt_dir = resolve_effective_harvest_ckpt_dir(worker, model);
    let ckpt_dir = effective_ckpt_dir.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "wsm harvest requires a real local checkpoint snapshot directory (`resolved_model_path` or local `--model` with config.json) for {model:?}"
        )
    })?;
    let resolved_family = resolve_model_family(model, model_family)?
        .or_else(|| {
            ckpt_dir
                .to_str()
                .and_then(|s| resolve_model_family(s, model_family).ok().flatten())
        })
        .or_else(|| {
            worker
                .provenance
                .resolved_model_family
                .clone()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| model_family.map(|s| s.trim().to_string()))
        .unwrap_or_else(|| "Qwen/Qwen3-0.6B-Base".to_string());
    let topo = build_harvest_topology_witness(ckpt_dir, &resolved_family, effective_dtype)?;
    let norm_vec = load_required_harvest_norm_weight(ckpt_dir)?;
    let checkpoint_revision = worker
        .provenance
        .checkpoint_revision
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| infer_snapshot_revision_from_dir(ckpt_dir));
    let local_bpe = ckpt_dir
        .to_str()
        .and_then(|s| HfPlainBpeEncoder::from_model_or_cache(s).ok())
        .or_else(|| HfPlainBpeEncoder::from_model_or_cache(model).ok());
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;
    let tmp_sc_dir = tempfile::tempdir().context("failed creating harvest sidecar tempdir")?;

    let mut pos_rows: Vec<Vec<f64>> = Vec::new();
    let mut neg_rows: Vec<Vec<f64>> = Vec::new();
    let mut prompt_end_rows: Vec<Vec<f64>> = Vec::new();
    let mut sibling_pairs: Vec<SiblingPairObservation> = Vec::new();
    let mut root_records: Vec<WsmHarvestRootRecord> = Vec::with_capacity(roots);
    let mut zero_pass_roots: Vec<WsmHarvestRootRecord> = Vec::new();
    let mut twin_fallback_candidates: Vec<(usize, TwinPair, bool, Option<Vec<f64>>)> =
        Vec::with_capacity(roots);

    for root_idx in 0..roots {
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
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                generate_discourse_twin_pair(root_id, recipe)
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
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
        let formatted = format_qwen3_wsm_prompt_with_family(
            model,
            model_family.or(Some(resolved_family.as_str())),
            &rendered.user_prompt,
            "",
        );

        let prompt_token_ids = if let Some(ids) = local_bpe
            .as_ref()
            .and_then(|enc| enc.encode_plain(&formatted).ok())
            .map(portia_core::exo::PlainBpeTokens::into_vec)
            .filter(|v| !v.is_empty())
        {
            ids
        } else {
            let prefill_req = WorkerRequest::Prefill {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                text: LotlNormalizedWireChunk::from_user_prompt_envelope(&formatted),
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

        let world_sc_path = tmp_sc_dir
            .path()
            .join(format!("root_{root_idx:04}.safetensors"));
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
                    .and_then(|c| c.lane_a_layers.get(&lk).or_else(|| c.lane_b_layers.get(&lk)))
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
        let mut pass_lanes = 0usize;
        let mut fail_lanes = 0usize;
        let mut censored_lanes = 0usize;
        for lane in &reply.qwen_siblings {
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
            let v = grader.grade_world(&world, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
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

        let mut world_pairs: Vec<SiblingPairObservation> = Vec::new();
        if !reply.pairwise_cursors.is_empty() {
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
                let a_is_pass = match (lane_states[a_i], lane_states[b_i]) {
                    (LaneGradeState::Pass, LaneGradeState::Fail) => true,
                    (LaneGradeState::Fail, LaneGradeState::Pass) => false,
                    _ => continue,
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
                    hook_point: Some(portia_core::relay::protocol::LayerHookPoint::PreMlpNormalized),
                    world_weight: 1.0,
                    k_div: Some(k_div),
                    pre_divergence_pos_row: Some(pre_pos),
                    pre_divergence_neg_row: Some(pre_neg),
                    post_divergence_pos_mean: post_pos,
                    post_divergence_neg_mean: post_neg,
                });
            }
        } else {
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
                        hook_point: Some(portia_core::relay::protocol::LayerHookPoint::PreMlpNormalized),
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
                let pre_distinct = match (&wp.pre_divergence_pos_row, &wp.pre_divergence_neg_row) {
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

    let mut supervision_source = "same_world_pre_divergence";
    if pos_rows.is_empty() {
        supervision_source = "twin_prompt_end";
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
            let side_formatted = format_qwen3_wsm_prompt_with_family(
                model,
                model_family.or(Some(resolved_family.as_str())),
                &side_rendered.user_prompt,
                "",
            );
            let cpu_ids = local_bpe
                .as_ref()
                .and_then(|enc| enc.encode_plain(&side_formatted).ok())
                .map(portia_core::exo::PlainBpeTokens::into_vec)
                .filter(|v| !v.is_empty());

            let (side_prompt_ids, prefill_pe) = if let Some(ids) = cpu_ids {
                (ids, None)
            } else {
                let prefill_req = WorkerRequest::Prefill {
                    bank: CartridgeBank::Base,
                    pen: PenOwner::HarnessPen,
                    text: LotlNormalizedWireChunk::from_user_prompt_envelope(&side_formatted),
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

            let side_sc_path = tmp_sc_dir.path().join(format!("{sc_tag}.safetensors"));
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
                    .and_then(|c| c.lane_a_layers.get(&lk).or_else(|| c.lane_b_layers.get(&lk)))
                    .map(|st| st.pre_mlp.clone())
            }))
        };

        for (root_idx, pair, pick_right, target_pe_opt) in twin_fallback_candidates {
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
                    pos_rows.push(tp);
                    neg_rows.push(lp);
                }
            }
        }
    }

    ensure!(
        !pos_rows.is_empty() && pos_rows.len() == neg_rows.len(),
        "wsm harvest found no distinct pre-decision (positive, negative) activation pairs across {roots} root(s)"
    );
    let d = norm_vec.len();
    let (background_prefixes_captured, bg_rows) = if exact_bf16_zero {
        let cap = capture_harvest_bf16_background_rows(
            worker,
            ckpt_dir,
            inspect_layer,
            d,
            num_background_prefixes,
            tmp_sc_dir.path(),
        )?;
        (cap.prefixes_captured, cap.rows)
    } else {
        (0usize, Vec::new())
    };
    for (label, rows) in [
        ("positive_activations", &pos_rows),
        ("negative_activations", &neg_rows),
        ("prompt_end_activations", &prompt_end_rows),
        ("background_activations", &bg_rows),
    ] {
        for (idx, row) in rows.iter().enumerate() {
            ensure!(
                row.len() == d && row.iter().all(|v| v.is_finite()),
                "harvest {label}[{idx}] dimension/finiteness mismatch: len={} (expected {d})",
                row.len()
            );
        }
    }

    let mut readout = vec![0.0_f64; d];
    let inv_n = 1.0 / (pos_rows.len() as f64);
    for (pr, nr) in pos_rows.iter().zip(neg_rows.iter()) {
        for (dst, (&p_i, &n_i)) in readout.iter_mut().zip(pr.iter().zip(nr.iter())) {
            *dst += (p_i - n_i) * inv_n;
        }
    }
    let norm_r = readout.iter().map(|v| v * v).sum::<f64>().sqrt();
    ensure!(
        norm_r > 1e-12 && norm_r.is_finite(),
        "wsm harvest produced degenerate zero/near-zero pre-decision readout vector (norm={norm_r:.3e})"
    );
    for v in &mut readout {
        *v /= norm_r;
    }

    let inline_norm_weight = norm_vec.clone();
    let norm_mat = vec![norm_vec];
    let mut sidecar_map: BTreeMap<String, &[Vec<f64>]> = BTreeMap::new();
    sidecar_map.insert("geometry.norm_weight".to_string(), norm_mat.as_slice());
    sidecar_map.insert("positive_activations".to_string(), pos_rows.as_slice());
    sidecar_map.insert("negative_activations".to_string(), neg_rows.as_slice());
    if !prompt_end_rows.is_empty() {
        sidecar_map.insert("prompt_end_activations".to_string(), prompt_end_rows.as_slice());
    }
    if !bg_rows.is_empty() {
        sidecar_map.insert("background_activations".to_string(), bg_rows.as_slice());
    }

    write_sidecar_atomic(out_sidecar_safetensors, &sidecar_map)?;
    let (mut binding_rcpt, _) =
        bind_and_verify_activation_sidecar(out_sidecar_safetensors, None, None)
            .map_err(|e| anyhow::anyhow!("failed binding harvest sidecar: {e}"))?;

    let sidecar_ref_path = if out_spec_json.parent() == out_sidecar_safetensors.parent() {
        out_sidecar_safetensors
            .file_name()
            .map(PathBuf::from)
            .unwrap_or_else(|| out_sidecar_safetensors.to_path_buf())
    } else {
        std::env::current_dir()
            .context("failed resolving current_dir for sidecar_ref_path")?
            .join(out_sidecar_safetensors)
    };
    binding_rcpt.sidecar_rel_path = sidecar_ref_path.to_string_lossy().into_owned();

    let has_post_midpoints = sibling_pairs
        .iter()
        .any(|p| p.post_divergence_pos_mean.is_some() && p.post_divergence_neg_mean.is_some());
    let mut domain_meta = BTreeMap::new();
    domain_meta.insert("total_roots".to_string(), roots.to_string());
    domain_meta.insert("lanes_per_root".to_string(), lanes.to_string());
    domain_meta.insert(
        "zero_pass_root_count".to_string(),
        zero_pass_roots.len().to_string(),
    );
    domain_meta.insert(
        "zero_pass_root_ids".to_string(),
        zero_pass_roots
            .iter()
            .map(|r| r.world_id.as_str())
            .collect::<Vec<_>>()
            .join(","),
    );
    domain_meta.insert("inspect_layer".to_string(), inspect_layer.to_string());
    domain_meta.insert("hook_point".to_string(), "pre_mlp_normalized".to_string());
    domain_meta.insert(
        "measured_capture_dtype".to_string(),
        effective_dtype.as_str().to_string(),
    );
    domain_meta.insert(
        "supervision_source".to_string(),
        supervision_source.to_string(),
    );
    if exact_bf16_zero {
        domain_meta.insert("exact_bf16_zero".to_string(), "true".to_string());
        domain_meta.insert(
            "background_prefixes_captured".to_string(),
            background_prefixes_captured.to_string(),
        );
        domain_meta.insert(
            "background_activation_rows".to_string(),
            bg_rows.len().to_string(),
        );
    }

    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(topo.clone()),
        domain_spec: CircuitDomainSpec::Custom {
            domain_name: "wsm_category_harvest".to_string(),
            metadata: domain_meta,
        },
        circuit: None,
        capture_stages: Vec::new(),
        sidecar_bindings: vec![binding_rcpt.clone()],
    };

    let base_inter = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.intermediate_size)
        .filter(|&m| m > 0)
        .or_else(|| {
            let ckpt_dir = effective_ckpt_dir.as_deref()?;
            Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir)
                .ok()
                .map(|c| c.base_intermediate_size)
                .filter(|&m| m > 0)
                .or_else(|| {
                    let cfg_bytes = fs::read(ckpt_dir.join("config.json")).ok()?;
                    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes).ok()?;
                    cfg_val
                        .get("intermediate_size")
                        .or_else(|| {
                            cfg_val
                                .get("text_config")
                                .and_then(|tc| tc.get("intermediate_size"))
                        })
                        .and_then(serde_json::Value::as_u64)
                        .map(|v| v as usize)
                        .filter(|&m| m > 0)
                })
        });

    let all_pre_distinct = !sibling_pairs.is_empty()
        && sibling_pairs
            .iter()
            .all(|p| match (&p.pre_divergence_pos_row, &p.pre_divergence_neg_row) {
                (Some(a), Some(b)) => {
                    if exact_bf16_zero {
                        rows_bf16_separable(a, b)
                    } else {
                        rows_l2_distinct(a, b)
                    }
                }
                _ => false,
            });

    let slot_obligations = if exact_bf16_zero {
        vec![CategorySlotObligationSpec {
            obligation_id: "category_v2_slot_0".to_string(),
            layer_idx: inspect_layer,
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            stratum: None,
            pos0_activations: Vec::new(),
            positive_activations: Vec::new(),
            negative_activations: Vec::new(),
            background_activations: Vec::new(),
            target_readout_vector: readout.clone(),
            promote_unembed: None,
            suppress_unembed: None,
            write_scale: 0.25,
            require_exact_bf16_zero: Some(true),
            explicit_native_slot_index: None,
            ..Default::default()
        }]
    } else {
        Vec::new()
    };

    let spec = CategoryV2CompileInputSpec {
        lowered_circuit_plan_v2: Some(plan),
        sidecar_bindings: vec![binding_rcpt.clone()],
        model_family: Some(resolved_family),
        checkpoint_revision,
        base_intermediate_size: base_inter,
        widened_slots: Some(1),
        activations_safetensors: Some(sidecar_ref_path),
        activations_safetensors_sha256: Some(binding_rcpt.raw_safetensors_sha256.clone()),
        activations_logical_sha256: Some(binding_rcpt.logical_capture_sha256.clone()),
        use_strict_pre_divergence_cursors: all_pre_distinct,
        sibling_cov_gamma: if has_post_midpoints { 1.0 } else { 0.0 },
        sibling_pairs: sibling_pairs.clone(),
        target_layer: Some(inspect_layer),
        target_readout_vector: readout,
        norm_weight: inline_norm_weight,
        write_scale: 0.25,
        slot_obligations,
        rmsnorm_convention: Some(topo.rmsnorm_convention),
        ..Default::default()
    };

    let harvest_meta = WsmHarvestMetadata {
        total_roots: roots,
        lanes_per_root: lanes,
        inspect_layer,
        hook_point: LayerHookPoint::PreMlpNormalized,
        zero_pass_root_count: zero_pass_roots.len(),
        zero_pass_roots,
        roots: root_records,
        divergent_pairs_count: sibling_pairs.len(),
        measured_capture_dtype: effective_dtype.as_str().to_string(),
        supervision_source: supervision_source.to_string(),
        exact_bf16_zero,
        background_prefixes_captured,
        background_activation_rows: bg_rows.len(),
    };

    let mut spec_doc = serde_json::to_value(&spec)?;
    let mut pairs_json = serde_json::to_value(&sibling_pairs)?;
    if let Some(arr) = pairs_json.as_array_mut() {
        for obj_val in arr {
            if let Some(map) = obj_val.as_object_mut() {
                map.insert("layer_idx".to_string(), serde_json::json!(inspect_layer));
                map.insert(
                    "hook_point".to_string(),
                    serde_json::to_value(LayerHookPoint::PreMlpNormalized)?,
                );
            }
        }
    }
    if !sibling_pairs.is_empty() {
        spec_doc["sibling_pairs"] = pairs_json;
    } else {
        spec_doc["harvested_sibling_pairs"] = pairs_json;
    }
    spec_doc["harvest_metadata"] = serde_json::to_value(&harvest_meta)?;

    let _: CategoryV2CompileInputSpec = serde_json::from_value(spec_doc.clone())
        .context("internal error: generated harvest JSON failed CategoryV2CompileInputSpec round-trip")?;
    write_json_atomic_persist(out_spec_json, &spec_doc)?;
    Ok(harvest_meta)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_wsm_harvest_cmd(
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<()> {
    if exact_bf16_zero {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }
    let launch_opts = WorkerLaunchOptions {
        model_family: model_family.map(|s| s.trim().to_string()),
        ..Default::default()
    };
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        model,
        Some(Path::new("none")),
        &launch_opts,
    )
    .with_context(|| format!("failed spawning Qwen worker for wsm harvest on {model:?}"))?;
    let meta = run_wsm_harvest_with_worker_and_options(
        &mut worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        exact_bf16_zero,
        num_background_prefixes,
        out_spec_json,
        out_sidecar_safetensors,
    )?;
    println!("{}", serde_json::to_string_pretty(&meta)?);
    Ok(())
}
