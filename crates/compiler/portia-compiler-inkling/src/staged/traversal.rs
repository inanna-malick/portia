use super::*;
use crate::{
    collect_causal_downstream_queries, d1_visit_step_to_site_and_disposition,
    merge_outlier_coords_with_empirical,
    recipe::{fit_margin_deficit_slot, MarginDeficitFit, MarginDeficitSolution},
    site_feeds_cross_loop_messages, HydratedInklingSkeleton, InklingCompilerError,
};
use portia_arch::wire::{
    fitting::{
        CompilationMode, CompilationReceipt, FitDisposition, FitOmission, NumericalFitTransaction,
        WorldFolds,
    },
    WireSiteCartridgeManifestJson, WireSoftcapSpec,
};
use portia_core::WireBankKey;
use portia_numerics::StateMatrix;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Deployed stock, predecessor and co-mounted margins at the same recorded Guard cursor.
#[derive(Debug, Serialize, Deserialize)]
pub struct GuardCursor {
    pub id: String,
    pub stock_margin: f64,
    pub predecessor_margin: f64,
    pub deployed_margin: f64,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhysicalStageFit {
    VocabEmbed {
        rows: usize,
    },
    VocabReadout {
        log_partition_drift: f64,
    },
    QuietAlcoves {
        audits: Vec<crate::Law7BiorthogonalLayerAudit>,
    },
    L23Antitilt {
        receipt: crate::L23GeodesicAntitiltReceipt,
    },
    NativeMarginSufficient,
    MarginDeficitSlot {
        pass_scale: [f32; 3],
        protected_readers: usize,
        masked_coords: Vec<usize>,
        max_fit_error: f64,
    },
}
#[derive(Debug, Serialize, Deserialize)]
pub struct InklingStageEvidence {
    pub fit: PhysicalStageFit,
    pub key: String,
    pub predecessor_sha256: Option<String>,
    pub guard: Vec<GuardCursor>,
    pub gate1_certified: bool,
    pub calibration: BTreeMap<String, crate::ConformalGuardAudit>,
    pub background_kl: Option<crate::EntropyWeightedKlReport>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct InklingStageReceipt {
    pub checkpoint_sha256: String,
    pub selected: BTreeSet<InklingTarget>,
    /// Digest of each provisional brake executable preceding the first receiver fit.
    pub brake_prefits: BTreeMap<String, String>,
    pub stages: Vec<InklingStageEvidence>,
}
pub struct InklingPublication {
    pub manifest: WireSiteCartridgeManifestJson,
    pub receipt: InklingStageReceipt,
}
fn forward(
    driver: &mut impl InklingStageDriver,
    sha: &str,
    manifest: Option<&WireSiteCartridgeManifestJson>,
    stage: &VisitStage,
    histories: &[&StageHistory],
) -> Result<Vec<StageObservation>, InklingCompilerError> {
    let request = ForwardRequest {
        checkpoint_sha256: sha,
        predecessor_manifest: manifest,
        histories: histories
            .iter()
            .map(|h| ForwardHistory {
                id: &h.id,
                visit_step: stage.visit_step,
                cursor_offset: h.spans.iter().map(|s| s.token_ids.len()).sum::<usize>() - 1,
                include_distribution: stage.target == InklingTarget::L23Antitilt
                    && h.pivot == Pivot::Background,
                spans: &h.spans,
                preferred_token_id: h.preferred_token_id,
                competitor_token_id: h.competitor_token_id,
            })
            .collect(),
    };
    let out = driver
        .forward(&request)
        .map_err(|e| invalid(format!("{}: {e}", stage.key())))?;
    if out.checkpoint_sha256 != sha
        || out.model_loads != 1
        || out.worker_pid == 0
        || out.max_weight_drift != 0.0
        || out.observations.len() != histories.len()
    {
        return Err(invalid(
            "checkpoint, model lifetime, restored weights or response count differs from request",
        ));
    }
    for (h, o) in histories.iter().zip(&out.observations) {
        let d = o.mlp_in.len();
        if o.id != h.id
            || d == 0
            || o.h_final.len() != d
            || o.l23_attention_input.as_ref().is_some_and(|x| x.len() != d)
            || o.logits
                .iter()
                .chain(&o.h_final)
                .chain(o.l23_attention_input.iter().flatten())
                .chain(o.router_scores.iter().flatten())
                .any(|x| !x.is_finite())
            || o.margin_cotangent.len() != d
            || o.resid_post.len() != d
            || o.mlp_in
                .iter()
                .chain(&o.resid_post)
                .chain(&o.margin_cotangent)
                .any(|x| !x.is_finite())
            || ![o.preferred_logit, o.competitor_logit, o.margin]
                .iter()
                .all(|x| x.is_finite())
            || ((o.preferred_logit - o.competitor_logit) - o.margin).abs() > 1e-5
        {
            return Err(invalid(format!("invalid measurements for {}", h.id)));
        }
    }
    Ok(out.observations)
}

fn fit_receiver(
    stage: &VisitStage,
    rows: &[(&StageHistory, &StageObservation)],
    skeleton: Option<&HydratedInklingSkeleton>,
    knobs: InklingFitKnobs,
    manifest: &mut WireSiteCartridgeManifestJson,
) -> Result<PhysicalStageFit, InklingCompilerError> {
    let Some(bank) = stage.target.bank() else {
        return crate::recipe::stage_native::fit_native_stage(
            stage,
            rows,
            skeleton.ok_or_else(|| invalid("native stage requires a hydrated skeleton"))?,
            manifest,
            knobs,
        );
    };
    let (site, disposition) = d1_visit_step_to_site_and_disposition(stage.visit_step)?;
    let inputs = StateMatrix::from_rows(
        "stage receiver",
        &rows
            .iter()
            .map(|(_, o)| o.mlp_in.clone())
            .collect::<Vec<_>>(),
    )?;
    let grads = StateMatrix::from_rows(
        "stage Coda cotangent",
        &rows
            .iter()
            .map(|(_, o)| o.margin_cotangent.clone())
            .collect::<Vec<_>>(),
    )?;
    let margins: Vec<_> = rows
        .iter()
        .map(|(h, o)| {
            if h.pivot.is_target() {
                o.margin
            } else {
                knobs.target_margin
            }
        })
        .collect();
    let protected = skeleton
        .map(|s| {
            collect_causal_downstream_queries(
                &s.reader_query_bank,
                site,
                site_feeds_cross_loop_messages(s.topology, site),
            )
        })
        .transpose()?
        .flatten();
    let queries: Vec<_> = protected
        .as_ref()
        .into_iter()
        .flat_map(|p| (0..p.nrows()).map(|i| p.row(i).to_vec()))
        .collect();
    let masked = if site.layer.get() == 23 && inputs.hidden_dim() > 1 {
        merge_outlier_coords_with_empirical(&inputs, (inputs.hidden_dim() / 16).clamp(1, 12))?
    } else {
        Vec::new()
    };
    let fit = MarginDeficitFit {
        receiver_inputs: &inputs,
        margin_cotangents: &grads,
        predecessor_margins: &margins,
        protected_queries: &queries,
        masked_coords: &masked,
        target_margin: knobs.target_margin,
    };
    match fit_margin_deficit_slot(
        fit,
        manifest.base_intermediate_size,
        disposition.pass_scale(),
    )? {
        MarginDeficitSolution::NativeSufficient => Ok(PhysicalStageFit::NativeMarginSufficient),
        MarginDeficitSolution::Fitted {
            entry,
            max_fit_error,
        } => {
            manifest
                .banks
                .entry(WireBankKey(bank))
                .or_default()
                .entry(site)
                .or_default()
                .push(entry);
            manifest.widened_slots = 1;
            manifest.softcapped_swiglu = Some(WireSoftcapSpec::default());
            Ok(PhysicalStageFit::MarginDeficitSlot {
                pass_scale: disposition.pass_scale(),
                protected_readers: queries.len(),
                masked_coords: masked,
                max_fit_error,
            })
        }
    }
}
fn has_weights(m: &WireSiteCartridgeManifestJson) -> bool {
    m.widened_slots > 0 || !m.vocab_patches.is_empty() || m.inkling_brakes.is_some()
}
struct Measured<'a> {
    fit: PhysicalStageFit,
    stage: &'a VisitStage,
    guard: Vec<&'a StageHistory>,
    stock: Vec<StageObservation>,
    pred: Vec<StageObservation>,
    pred_digest: Option<String>,
}

fn verify_guard(
    prior: Measured<'_>,
    deployed: &[StageObservation],
    knobs: InklingFitKnobs,
    mode: CompilationMode,
    skeleton: Option<&HydratedInklingSkeleton>,
    manifest: &WireSiteCartridgeManifestJson,
) -> Result<InklingStageEvidence, InklingCompilerError> {
    let mut positive = Vec::new();
    let mut background = BTreeMap::<&str, f64>::new();
    let mut guard = Vec::new();
    for (((h, s), p), d) in prior
        .guard
        .iter()
        .zip(&prior.stock)
        .zip(&prior.pred)
        .zip(deployed)
    {
        let gain = d.margin - p.margin;
        if prior.stage.target == InklingTarget::VocabIsa {
            // The fitted vocabulary obeys its joint partition constraint. Neutral
            // carrier probes can label arbitrary coordinates of the partition.
        } else if h.pivot.is_target() {
            // A readout already above target may legitimately keep its native margin.
            if gain < -1e-5
                || d.margin < s.margin - 1e-5
                || (p.margin < knobs.target_margin && gain <= 0.0)
            {
                return Err(invalid(format!("Guard {} regressed or failed to improve at {}: stock {}, predecessor {}, deployed {}",h.id,prior.stage.key(),s.margin,p.margin,d.margin)));
            }
            if p.margin < knobs.target_margin {
                positive.push(gain)
            }
        } else {
            background
                .entry(h.repo.as_str())
                .and_modify(|v| *v = v.max(gain.abs()))
                .or_insert(gain.abs());
            if h.pivot == Pivot::OffCursor && (d.margin - s.margin).abs() >= 1e-4 {
                return Err(invalid(format!("off-cursor leakage at {}", h.id)));
            }
        }
        guard.push(GuardCursor {
            id: h.id.clone(),
            stock_margin: s.margin,
            predecessor_margin: p.margin,
            deployed_margin: d.margin,
        });
    }
    let background_kl = if prior.stage.target == InklingTarget::L23Antitilt {
        let logits = |observations: &[StageObservation]| {
            let rows: Vec<_> = prior
                .guard
                .iter()
                .zip(observations)
                .filter(|(h, _)| h.pivot == Pivot::Background)
                .map(|(_, o)| o.logits.clone())
                .collect();
            StateMatrix::from_rows("antitilt background posterior", &rows)
        };
        let audit = crate::shannon_entropy_weighted_kl_from_logits(
            &logits(&prior.pred)?,
            &logits(deployed)?,
            None,
            crate::DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
        )?;
        if !audit.within_budget {
            return Err(invalid(
                "L23 antitilt exceeds background entropy-weighted KL budget",
            ));
        }
        Some(audit)
    } else {
        None
    };
    let guard_rows: Vec<_> = prior.guard.iter().copied().zip(deployed).collect();
    let (gate1_certified, calibration) = match prior.stage.target {
        InklingTarget::VocabIsa => {
            crate::recipe::stage_native::verify_vocab_guard(
                prior.stage,
                &guard_rows,
                skeleton.ok_or_else(|| invalid("missing ISA geometry during verification"))?,
                manifest,
            )?;
            // A global vocabulary patch has a geometry and partition certificate.
            // Gate-1 is specific to a gated drive.
            (false, BTreeMap::new())
        }
        InklingTarget::QuietAlcoves => crate::recipe::stage_native::verify_quiet_guard(
            prior.stage,
            &guard_rows,
            skeleton.ok_or_else(|| invalid("missing router during verification"))?,
            manifest,
            knobs,
            &prior.pred,
        )?,
        InklingTarget::L23Antitilt
        | InklingTarget::Role(_)
        | InklingTarget::Plan(_)
        | InklingTarget::Payload(_) => {
            use crate::ConformalGuardAudit;
            let scores: Vec<_> = background.values().copied().collect();
            let audit = ConformalGuardAudit::calibrate(&scores, &positive, knobs.conformal_alpha)?;
            (
                audit.certified(),
                BTreeMap::from([("margin_gain".to_owned(), audit)]),
            )
        }
    };
    if mode == CompilationMode::ReleaseSealed
        && prior.stage.target != InklingTarget::VocabIsa
        && !gate1_certified
    {
        return Err(invalid(format!(
            "{} lacks conformal Gate-1 certification",
            prior.stage.key()
        )));
    }
    Ok(InklingStageEvidence {
        key: prior.stage.key(),
        fit: prior.fit,
        predecessor_sha256: prior.pred_digest.clone(),
        guard,
        gate1_certified,
        calibration,
        background_kl,
    })
}

/// Identify missing obligations before mounting any provisional brake.
fn unsupported(stage: &VisitStage, mode: CompilationMode) -> Option<FitOmission> {
    for (fold, no_pos, no_neg) in [
        (
            Fold::Fit,
            FitOmission::NoFitPositive,
            FitOmission::NoFitNegative,
        ),
        (
            Fold::Guard,
            FitOmission::NoGuardPositive,
            FitOmission::NoGuardNegative,
        ),
    ] {
        let rows: Vec<_> = stage.histories.iter().filter(|h| h.fold == fold).collect();
        if rows.is_empty()
            || (stage.target != InklingTarget::VocabIsa
                && !rows.iter().any(|h| h.pivot.is_target()))
        {
            return Some(no_pos);
        }
        let needs_background = match stage.target {
            InklingTarget::VocabIsa => stage.visit_step.get() == 47,
            InklingTarget::QuietAlcoves | InklingTarget::L23Antitilt => true,
            InklingTarget::Role(_) | InklingTarget::Plan(_) | InklingTarget::Payload(_) => {
                mode == CompilationMode::ReleaseSealed
            }
        };
        if needs_background && !rows.iter().any(|h| h.pivot == Pivot::Background) {
            return Some(no_neg);
        }
    }
    None
}

/// Remove this receiver's provisional brake before recomputing it under its physical predecessors.
fn detach_receiver_brake(
    manifest: &mut WireSiteCartridgeManifestJson,
    stage: &VisitStage,
) -> Result<(), InklingCompilerError> {
    if let Some(brakes) = &mut manifest.inkling_brakes {
        match stage.target {
            InklingTarget::QuietAlcoves => {
                let layer = portia_core::RecurrentLoopTopology::INKLING_2_MINI_3PASS
                    .step_to_site(stage.visit_step)
                    .ok_or_else(|| invalid("brake has invalid visit"))?
                    .layer;
                brakes
                    .alcoves
                    .retain(|a| a.layer_index.get() != layer.get());
            }
            InklingTarget::L23Antitilt => brakes.antitilt = None,
            InklingTarget::VocabIsa
            | InklingTarget::Role(_)
            | InklingTarget::Plan(_)
            | InklingTarget::Payload(_) => {}
        }
        if brakes.alcoves.is_empty() && brakes.antitilt.is_none() {
            manifest.inkling_brakes = None;
        }
    }
    Ok(())
}

pub fn compile_staged(
    capture: &StageCapture,
    selection: &StageSelection,
    intermediate_size: usize,
    skeleton: Option<&HydratedInklingSkeleton>,
    driver: &mut impl InklingStageDriver,
) -> Result<InklingPublication, InklingCompilerError> {
    capture.validate()?;
    let selected = selection.selected(capture)?;
    let knobs = selection.knobs();
    let mode = selection.mode();
    if !(knobs.target_margin.is_finite()
        && knobs.target_margin.abs() < 60.0
        && knobs.conformal_alpha > 0.0
        && knobs.conformal_alpha <= crate::MAX_GATE1_CONFORMAL_ALPHA)
        || intermediate_size == 0
    {
        return Err(invalid(
            "invalid intermediate width, target margin or conformal alpha",
        ));
    }
    if mode == CompilationMode::ReleaseSealed {
        capture.verify_release_recipe()?;
        if skeleton.is_none() {
            return Err(invalid(
                "ReleaseSealed requires checkpoint skeleton geometry",
            ));
        }
    }
    let mut manifest = WireSiteCartridgeManifestJson {
        base_intermediate_size: intermediate_size,
        model_id: Some(portia_arch::model_identity::INKLING_2_MINI_MODEL_ID.to_owned()),
        ..Default::default()
    };
    let mut schedule: Vec<_> = capture.stages.iter().collect();
    schedule.sort_by_key(|s| s.order());
    let mut stages = BTreeMap::new();
    let mut measured = Vec::new();
    use portia_arch::wire::stage_replay::{CausalFitSchedule, PhysicalStageBatch};
    let mut omissions = BTreeMap::new();
    let batches = schedule
        .iter()
        .enumerate()
        .map(|(i, &stage)| {
            let targets = capture.dependencies(stage);
            let predecessors: BTreeSet<_> = schedule[..i]
                .iter()
                .enumerate()
                .filter_map(|(j, s)| {
                    (targets.contains(&s.target) || s.target == stage.target).then_some(j)
                })
                .collect();
            let omission = if !selected.contains(&stage.target) {
                Some(FitOmission::OperatorDisabled)
            } else if predecessors.iter().any(|j| omissions.contains_key(j)) {
                Some(FitOmission::UpstreamUnavailable)
            } else {
                unsupported(stage, mode)
            };
            if let Some(reason) = omission {
                omissions.insert(i, reason);
            }
            PhysicalStageBatch {
                stages: stage,
                receivers: BTreeSet::from([i]),
                predecessors,
            }
        })
        .collect();
    let causal = CausalFitSchedule::new(batches)?;
    if let Some((&i, reason)) = omissions.first_key_value() {
        if mode == CompilationMode::ReleaseSealed {
            return Err(invalid(format!(
                "{} missing support: {reason:?}",
                schedule[i].key()
            )));
        }
    }
    let mut packs = BTreeMap::new();
    let mut transaction = Vec::new();
    let mut brake_prefits = BTreeMap::new();
    // Qualify the subtractive controls on stock before fitting a positive drive.
    // A later causal capture recomputes each brake under its actual predecessors.
    for (i, &stage) in schedule.iter().enumerate() {
        if omissions.contains_key(&i)
            || !matches!(
                stage.target,
                InklingTarget::QuietAlcoves | InklingTarget::L23Antitilt
            )
        {
            continue;
        }
        let fit: Vec<_> = stage
            .histories
            .iter()
            .filter(|h| h.fold == Fold::Fit)
            .collect();
        if !fit.iter().any(|h| h.pivot.is_target()) {
            continue;
        }
        let observations = forward(
            driver,
            &capture.checkpoint_sha256,
            has_weights(&manifest).then_some(&manifest),
            stage,
            &fit,
        )?;
        fit_receiver(
            stage,
            &fit.into_iter().zip(&observations).collect::<Vec<_>>(),
            skeleton,
            knobs,
            &mut manifest,
        )
        .map_err(|e| invalid(format!("{} provisional brake: {e}", stage.key())))?;
        brake_prefits.insert(stage.key(), manifest.physical_executable_sha256()?);
    }

    causal.execute(|ordinal, stage, _, _| {
        let key = stage.key();
        if let Some(&reason) = omissions.get(&ordinal) {
            stages.insert(key, FitDisposition::Omitted { reason });
            return Ok(());
        }
        detach_receiver_brake(&mut manifest, stage)?;
        let fit: Vec<_> = stage
            .histories
            .iter()
            .filter(|h| h.fold == Fold::Fit)
            .collect();
        let guard: Vec<_> = stage
            .histories
            .iter()
            .filter(|h| h.fold == Fold::Guard)
            .collect();
        let mount = has_weights(&manifest).then_some(&manifest);
        let pred_digest = mount.map(|m| m.physical_executable_sha256()).transpose()?;
        let stock = forward(driver, &capture.checkpoint_sha256, None, stage, &guard)?;
        let pred = if mount.is_none() {
            stock.clone()
        } else {
            forward(driver, &capture.checkpoint_sha256, mount, stage, &guard)?
        };
        let inputs = forward(driver, &capture.checkpoint_sha256, mount, stage, &fit)?;
        transaction.push((key.clone(), pred_digest.clone(), digest(&inputs)?));
        let rows = fit.iter().copied().zip(&inputs).collect::<Vec<_>>();
        let fit_proof = fit_receiver(stage, &rows, skeleton, knobs, &mut manifest)
            .map_err(|e| invalid(format!("{}: {e}", stage.key())))?;
        let worlds = WorldFolds {
            fit: fit.iter().map(|h| h.episode.clone()).collect(),
            guard: guard.iter().map(|h| h.episode.clone()).collect(),
        };
        stages.insert(
            key.clone(),
            FitDisposition::Fitted {
                worlds: worlds.clone(),
            },
        );
        packs.insert(key, worlds);
        measured.push(Measured {
            fit: fit_proof,
            stage,
            guard,
            pred,
            stock,
            pred_digest,
        });
        Ok::<_, InklingCompilerError>(())
    })?;
    if !has_weights(&manifest) {
        return Err(invalid("no staged physical edit to publish"));
    }
    let mut receipt = InklingStageReceipt {
        checkpoint_sha256: capture.checkpoint_sha256.clone(),
        selected,
        brake_prefits,
        stages: Vec::new(),
    };
    let mut measurements = BTreeMap::new();
    for item in measured {
        let out = forward(
            driver,
            &capture.checkpoint_sha256,
            Some(&manifest),
            item.stage,
            &item.guard,
        )?;
        let evidence = verify_guard(item, &out, knobs, mode, skeleton, &manifest)?;
        measurements.insert(
            evidence.key.clone(),
            evidence
                .guard
                .iter()
                .map(|g| {
                    (
                        format!("guard_delta/{}", g.id),
                        g.deployed_margin - g.stock_margin,
                    )
                })
                .collect(),
        );
        receipt.stages.push(evidence);
    }
    let executable_sha256 = manifest.physical_executable_sha256()?;
    manifest.compilation = Some(CompilationReceipt {
        native_origin: None,
        mode,
        plan_sha256: digest(
            &capture
                .stages
                .iter()
                .map(|s| (&s.target, s.visit_step, &s.requires))
                .collect::<Vec<_>>(),
        )?,
        capture_sha256: digest(capture)?,
        fit_knobs_sha256: match selection {
            StageSelection::WindTunnelRapid { knobs: Some(k), .. } => Some(digest(k)?),
            StageSelection::WindTunnelRapid { knobs: None, .. } | StageSelection::ReleaseSealed => {
                None
            }
        },
        rapid_selection: None,
        numerical: Some(NumericalFitTransaction {
            request_sha256: digest(&transaction)?,
            response_sha256: digest(&receipt)?,
            coefficients_sha256: executable_sha256.clone(),
        }),
        executable_sha256,
        interference: None,
        measurements,
        required_packs: capture.stages.iter().map(VisitStage::key).collect(),
        packs,
        stages,
    });
    manifest.verify_schema_integrity()?;
    Ok(InklingPublication { manifest, receipt })
}
