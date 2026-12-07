//! Release publication against an analytic native checkpoint with the deployed
//! sigmoid Top-8 router, expert SwiGLU, ShortConv gain and softcapped Coda readout.
use super::*;
use crate::{
    dequantize_mxfp8_alcove_payload_cols, is_mxfp8_expert_layer, HydratedInklingSkeleton,
    InklingCompilerError, VerifiedQuietAlcove, RUNG1_MXFP8_QUIET_ALCOVES,
};
use portia_core::{CartridgeBank, VisitStepIndex};
use portia_numerics::{dot_f64, StateMatrix};
use safetensors_surgeon::inkling::InklingAlcovePayload;

mod fixture;
use fixture::{axis, skeleton, D};

const NEUTRAL: usize = 36;
const BACKGROUND: u32 = 7;
const GREEN: u32 = 6;
const OTHER_CARRIER: u32 = 8;

fn history(fold: Fold, pivot: Pivot, token: u32, sample: usize) -> StageHistory {
    let id = format!("{fold:?}-{token}-{sample}");
    StageHistory {
        repo: format!("{fold:?}-repo-{sample}"),
        episode: id.clone(),
        id,
        fold,
        pivot,
        preferred_token_id: 32,
        competitor_token_id: 33,
        spans: vec![HistorySpan {
            token_ids: vec![
                token,
                16 + sample as u32 + if fold == Fold::Guard { 1024 } else { 0 },
            ],
            bank: CartridgeBank::Base,
        }],
    }
}

fn capture() -> StageCapture {
    let mut stages = Vec::new();
    for visit in [0, 44, 45, 46, 47] {
        let is_vocab = visit == 0 || visit == 47;
        let mut histories = Vec::new();
        for fold in [Fold::Fit, Fold::Guard] {
            if !is_vocab {
                for (index, room) in RUNG1_MXFP8_QUIET_ALCOVES.into_iter().enumerate() {
                    if room.layer_index().get() + 24 == visit {
                        for sample in 0..12 {
                            histories.push(history(
                                fold,
                                Pivot::QuietAlcove(room),
                                1 + index as u32,
                                sample,
                            ));
                        }
                    }
                }
                for sample in 0..12 {
                    histories.push(history(fold, Pivot::OffCursor, GREEN, sample));
                }
            }
            let count = if fold == Fold::Guard && !is_vocab {
                399
            } else {
                12
            };
            for sample in 0..count {
                histories.push(history(fold, Pivot::Background, BACKGROUND, sample));
            }
        }
        stages.push(VisitStage {
            target: if is_vocab {
                InklingTarget::VocabIsa
            } else {
                InklingTarget::QuietAlcoves
            },
            visit_step: VisitStepIndex::new(visit),
            requires: Default::default(),
            histories,
        });
    }
    StageCapture {
        checkpoint_sha256: "c".repeat(64),
        stages,
    }
}

struct NativeModel<'a>(&'a HydratedInklingSkeleton);

impl InklingStageDriver for NativeModel<'_> {
    fn forward(
        &mut self,
        request: &ForwardRequest<'_>,
    ) -> Result<ForwardResponse, InklingCompilerError> {
        let visit = request.histories[0].visit_step;
        let site = self.0.topology.step_to_site(visit).unwrap();
        let layer = site.layer.get();
        // Two actual tokens identify a cluster and an independently sampled
        // nuisance coordinate. The Guard fold never exposes repository labels
        // to the numerical driver.
        let xs: Vec<_> = request
            .histories
            .iter()
            .map(|history| {
                let tokens = &history.spans[0].token_ids;
                let mut x = axis(0);
                x[tokens[0] as usize] = 3.;
                x[30] = (tokens[1] as f64).sin() * 0.001;
                let rms = (dot_f64(&x, &x) / D as f64 + 1e-6).sqrt();
                x.iter_mut().for_each(|v| *v /= rms);
                x
            })
            .collect();
        let edits: Vec<_> = request
            .predecessor_manifest
            .into_iter()
            .flat_map(|m| &m.inkling_brakes)
            .flat_map(|b| &b.alcoves)
            .filter(|a| a.layer_index.get() == layer)
            .collect();
        let router = if let Some((weights, bias)) = self.0.routers.get(&layer) {
            let mut rows: Vec<_> = (0..weights.nrows())
                .map(|i| weights.row(i).to_vec())
                .collect();
            let mut bias = bias.clone();
            for edit in &edits {
                let expert = edit.expert_index.as_usize();
                rows[expert] = edit.router_row.iter().copied().map(f64::from).collect();
                bias[expert] = f64::from(edit.router_bias);
            }
            Some(crate::simulate_inkling_topk_router(
                &StateMatrix::from_rows("cursor inputs", &xs)?,
                &StateMatrix::from_rows("mounted router", &rows)?,
                &bias,
                8,
                crate::INKLING_ROUTED_SCALING_FACTOR,
            )?)
        } else {
            None
        };
        let observations = request
            .histories
            .iter()
            .zip(xs)
            .enumerate()
            .map(|(i, (h, x))| {
                let mut coda = if h.spans[0].token_ids[0] == OTHER_CARRIER {
                    axis(35)
                } else {
                    axis(NEUTRAL)
                };
                if let Some(router) = &router {
                    for edit in &edits {
                        let Some(rank) = router.topk_indices[i]
                            .iter()
                            .position(|&e| e == edit.expert_index.as_usize())
                        else {
                            continue;
                        };
                        let (wg_cols, wu_cols, wd_cols) = if is_mxfp8_expert_layer(layer) {
                            dequantize_mxfp8_alcove_payload_cols(
                                &edit.payload,
                                D,
                                self.0.config.moe_intermediate_size,
                            )
                            .expect("valid MXFP8 payload")
                        } else {
                            match &edit.payload {
                                InklingAlcovePayload::SingleSlot {
                                    w_gate,
                                    w_up,
                                    w_down,
                                } => (
                                    vec![w_gate.iter().copied().map(f64::from).collect()],
                                    vec![w_up.iter().copied().map(f64::from).collect()],
                                    vec![w_down.iter().copied().map(f64::from).collect()],
                                ),
                                InklingAlcovePayload::MultiSlice {
                                    w_gate,
                                    w_up,
                                    w_down,
                                    active_slices,
                                } => {
                                    let slices = active_slices.get();
                                    (
                                        (0..slices)
                                            .map(|s| {
                                                w_gate[s * D..(s + 1) * D]
                                                    .iter()
                                                    .copied()
                                                    .map(f64::from)
                                                    .collect()
                                            })
                                            .collect(),
                                        (0..slices)
                                            .map(|s| {
                                                w_up[s * D..(s + 1) * D]
                                                    .iter()
                                                    .copied()
                                                    .map(f64::from)
                                                    .collect()
                                            })
                                            .collect(),
                                        (0..slices)
                                            .map(|s| {
                                                (0..D)
                                                    .map(|r| f64::from(w_down[r * slices + s]))
                                                    .collect()
                                            })
                                            .collect(),
                                    )
                                }
                            }
                        };
                        for s in 0..wg_cols.len() {
                            let act = crate::softcapped_swiglu(
                                dot_f64(&x, &wg_cols[s]),
                                dot_f64(&x, &wu_cols[s]),
                                4.,
                                25.,
                            );
                            for (j, y) in coda.iter_mut().enumerate() {
                                *y += router.topk_weights[i][rank]
                                    * act
                                    * wd_cols[s][j]
                                    * self.0.post_mlp_sconv[&layer].cursor_gain_at(j);
                            }
                        }
                    }
                }
                let head = self.0.lexical_lm_head_rows.as_ref().unwrap();
                let y = crate::unweighted_rms_norm(&coda, crate::INKLING_RMS_EPS);
                let pos = head.row(h.preferred_token_id as usize);
                let neg = head.row(h.competitor_token_id as usize);
                let positive = (dot_f64(pos, &y) / 30.0).tanh();
                let negative = (dot_f64(neg, &y) / 30.0).tanh();
                let margin = 30. * (positive - negative);
                let grad: Vec<_> = pos
                    .iter()
                    .zip(neg)
                    .map(|(&p, &n)| (1. - positive * positive) * p - (1. - negative * negative) * n)
                    .collect();
                let gradient =
                    crate::unweighted_rms_jvp(&coda, &grad, crate::INKLING_RMS_EPS).unwrap();
                StageObservation {
                    id: h.id.to_owned(),
                    mlp_in: x.clone(),
                    resid_post: x,
                    h_final: coda,
                    margin_cotangent: gradient,
                    preferred_logit: 30. * positive,
                    competitor_logit: 30. * negative,
                    margin,
                    logits: Vec::new(),
                    l23_attention_input: None,
                    router_top8: router.as_ref().map(|r| r.topk_indices[i].clone()),
                    router_scores: router.as_ref().map(|r| r.selection_scores.row(i).to_vec()),
                }
            })
            .collect();
        Ok(ForwardResponse {
            observations,
            checkpoint_sha256: request.checkpoint_sha256.into(),
            worker_pid: 1,
            model_loads: 1,
            max_weight_drift: 0.,
        })
    }
}

#[test]
fn sealed_native_recipe_requires_all_three_mxfp8_quiet_routers_rejects_nvfp4_l18_and_calibrates_isa() {
    let skeleton = skeleton();
    let mut capture = capture();
    let compile = |capture: &StageCapture| {
        compile_staged(
            capture,
            &StageSelection::ReleaseSealed,
            skeleton.config.moe_intermediate_size,
            Some(&skeleton),
            &mut NativeModel(&skeleton),
        )
    };
    let result = compile(&capture).unwrap();
    let brakes = result.manifest.inkling_brakes.as_ref().unwrap();
    assert_eq!(brakes.alcoves.len(), 3);
    assert_eq!(result.manifest.vocab_patches.len(), 15);
    assert_eq!(
        result
            .manifest
            .vocab_patches
            .iter()
            .filter(|r| r.unembed_row.is_some())
            .count(),
        13
    );
    assert_eq!(result.receipt.brake_prefits.len(), 3);
    let mut fits = result.receipt.stages.iter().map(|s| (&s.key, &s.fit));
    assert!(fits
        .clone()
        .any(|(key, f)| key == "VocabIsa@0"
            && matches!(f, PhysicalStageFit::VocabEmbed { rows: 15 })));
    assert!(fits.any(|(key,f)| key == "VocabIsa@47" && matches!(f, PhysicalStageFit::VocabReadout{log_partition_drift} if log_partition_drift.abs() < 1e-4)));
    let mut count = 0;
    for stage in result
        .receipt
        .stages
        .iter()
        .filter(|s| s.key.starts_with("QuietAlcoves"))
    {
        assert!(stage.gate1_certified);
        let PhysicalStageFit::QuietAlcoves { audits } = &stage.fit else {
            panic!("missing Law-7 evidence at {}", stage.key)
        };
        assert_eq!(audits.len(), 1);
        assert!(audits[0].law7_passed);
        assert_eq!(audits[0].max_off_diagonal_crosstalk_rate, 0.);
        assert_eq!(audits[0].expert_indices.len(), stage.calibration.len());
        assert!(portia_core::provenance::is_valid_sha256_hex(
            &result.receipt.brake_prefits[&stage.key]
        ));
        assert!(stage
            .guard
            .iter()
            .any(|g| g.deployed_margin > g.predecessor_margin));
        for outcome in stage.calibration.values() {
            let crate::ConformalGuardAudit::Calibrated { threshold } = outcome else {
                panic!("missing threshold for {}", stage.key)
            };
            assert_eq!(threshold.n_bg, 399);
            assert!(threshold.certified_fpr_bound <= crate::DEFAULT_CONFORMAL_ALPHA);
            count += 1;
        }
    }
    assert_eq!(count, 3);

    // Witness: NVFP4 `L18` (`visit 42`, `L18Expert4`) quiet-alcove stage must fail closed up front at `validate()`!
    let mut nvfp4_l18 = capture.clone();
    nvfp4_l18.stages.push(VisitStage {
        target: InklingTarget::QuietAlcoves,
        visit_step: VisitStepIndex::new(42),
        requires: Default::default(),
        histories: vec![history(
            Fold::Fit,
            Pivot::QuietAlcove(VerifiedQuietAlcove::L18Expert4),
            15,
            999,
        )],
    });
    assert!(nvfp4_l18.validate().is_err());

    let mut shifted = capture.clone();
    let unembed = shifted.stages.last_mut().unwrap();
    for h in unembed
        .histories
        .iter_mut()
        .filter(|h| h.fold == Fold::Guard && h.pivot == Pivot::Background)
    {
        h.spans[0].token_ids[0] = OTHER_CARRIER;
    }
    assert!(compile(&shifted)
        .err()
        .unwrap()
        .to_string()
        .contains("partition differs from donor mass"));
    let quiet = capture
        .stages
        .iter_mut()
        .find(|s| s.visit_step.get() == 44)
        .unwrap();
    for h in quiet.histories.iter_mut().filter(|h| h.fold == Fold::Guard) {
        h.repo = "guard-single".into();
    }
    assert!(compile(&capture)
        .err()
        .unwrap()
        .to_string()
        .contains("Gate-1"));
    let removed = RUNG1_MXFP8_QUIET_ALCOVES[0];
    for stage in &mut capture.stages {
        stage
            .histories
            .retain(|h| h.pivot != Pivot::QuietAlcove(removed));
    }
    assert!(compile(&capture)
        .err()
        .unwrap()
        .to_string()
        .contains("upstream quiet alcove"));
}
