//! Physical native and vocabulary operands for predecessor-mounted stage fits.
use super::*;
use crate::alcove::L23_SELF_VENTRILOQUISM_COPY_HEADS;
use crate::vocab_isa::{channel_embed_patches, compile_role_envelope_vocab_patches};
use safetensors_surgeon::inkling::L23AttentionGeodesicPatchSpec;

fn invalid(reason: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::InvalidSpec {
        context: "inkling_native_stage",
        reason: reason.into(),
    }
}

/// First physical stage. Install only input rows, so the final Coda measurement
/// uses the checkpoint's original output head until the unembed stage.
fn fit_stage_embed(
    skeleton: &HydratedInklingSkeleton,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    let embed = SparseVocabTable::from_skeleton_embed(skeleton)?;
    let opts = VocabIsaCompileOptions::default();
    let norm = Some(skeleton.embed_norm_weight.as_slice());
    let bound = embed.vocab_bound().min(INKLING_UNPADDED_VOCAB_SIZE);
    crate::vocab_isa::verify_exo_isa_in_bounds_with_limit(bound as u32)?;
    let mut rows = channel_embed_patches(
        &embed,
        &ExoChannel::ALL,
        &skeleton.default_tint_ids_by_channel(),
        norm,
        bound,
        &opts,
    )?;
    rows.extend(compile_role_envelope_vocab_patches(
        &embed,
        &skeleton.default_tint_ids_by_role(),
        bound,
        norm,
        opts.tint_alpha,
        opts.eps,
    )?);
    Ok(rows)
}

/// Terminal Coda stage. A full channel cohort enables the supervised readout.
/// With an empty cohort use the checkpoint tint directions and measure the
/// partition constraint on the supplied Fit carrier. A partial label map is
/// an incomplete supervised request.
fn fit_stage_vocab(
    skeleton: &HydratedInklingSkeleton,
    positive_by_channel: &BTreeMap<ExoChannel, StateMatrix>,
    background_h_final: &StateMatrix,
) -> Result<(Vec<WireVocabChannelPatchJson>, f64), InklingCompilerError> {
    if !(positive_by_channel.is_empty() || positive_by_channel.len() == ExoChannel::ALL.len()) {
        return Err(invalid(
            "supervised vocabulary fitting requires all Exo channels",
        ));
    }
    let embed = SparseVocabTable::from_skeleton_embed(skeleton)?;
    let unembed = SparseVocabTable::from_skeleton_unembed(skeleton)?;
    let options = VocabIsaCompileOptions::default();
    let norm = &skeleton.final_norm_weight;
    if background_h_final.hidden_dim() != skeleton.config.hidden_size
        || background_h_final.nrows() == 0
    {
        return Err(invalid("missing measured Coda carrier states"));
    }
    let rows = compile_exo_isa_vocab_patches_multidepth(
        &embed,
        &unembed,
        &skeleton.default_tint_ids_by_channel(),
        &skeleton.default_tint_ids_by_role(),
        (!positive_by_channel.is_empty()).then_some(positive_by_channel),
        Some(background_h_final),
        Some(norm),
        Some(&skeleton.embed_norm_weight),
        Some(background_h_final),
        None,
        &options,
    )?;
    let log_partition_drift = verify_donor_partition(skeleton, &rows, background_h_final)?;
    Ok((rows, log_partition_drift))
}

fn verify_donor_partition(
    skeleton: &HydratedInklingSkeleton,
    rows: &[WireVocabChannelPatchJson],
    background_h_final: &StateMatrix,
) -> Result<f64, InklingCompilerError> {
    let unembed = SparseVocabTable::from_skeleton_unembed(skeleton)?;
    let norm = &skeleton.final_norm_weight;
    let eps = VocabIsaCompileOptions::default().eps;
    // Verify the FP32 rows that will actually be serialized. The neutral carrier
    // is the mean of individually RMS-normalized measured background histories.
    let d = background_h_final.hidden_dim();
    let mut carrier = vec![0.0; d];
    for row in 0..background_h_final.nrows() {
        let y = weighted_rms_norm(background_h_final.row(row), norm, eps)?;
        for (v, h) in carrier.iter_mut().zip(y) {
            *v += h / background_h_final.nrows() as f64;
        }
    }
    let mass = |z: f64| (30.0 * (z / 30.0).tanh()).exp();
    let mut source = 0.0;
    for donor in [
        portia_core::exo::TOK_INVOKE_TOOL_JSON,
        portia_core::exo::TOK_INVOKE_TOOL_TEXT,
    ] {
        let u = unembed
            .get_row(donor)
            .ok_or_else(|| invalid("missing neutral ISA donor"))?;
        source += mass(dot_f64(&carrier, u));
    }
    let emitted = rows
        .iter()
        .filter_map(|r| r.unembed_row.as_ref())
        .map(|u| {
            mass(
                u.iter()
                    .zip(&carrier)
                    .map(|(&w, &y)| f64::from(w) * y)
                    .sum(),
            )
        })
        .sum::<f64>();
    if rows.len() != 15 || !emitted.is_finite() || (emitted.ln() - source.ln()).abs() > 1e-4 {
        return Err(invalid(format!(
            "serialized ISA partition differs from donor mass ({emitted} vs {source})"
        )));
    }
    Ok(emitted.ln() - source.ln())
}

/// Affected attention rows for the terminal brake. The staged driver measures
/// the full distributional KL after applying these exact row replacements.
fn fit_stage_antitilt(
    skeleton: &HydratedInklingSkeleton,
    headwind: &StateMatrix,
    background: &StateMatrix,
) -> Result<(L23AttentionGeodesicPatchSpec, L23GeodesicAntitiltReceipt), InklingCompilerError> {
    let sink = skeleton
        .l23_sink_proj
        .as_ref()
        .ok_or_else(|| invalid("missing L23 sink projection"))?;
    let gate = skeleton
        .l23_o_gate_proj
        .as_ref()
        .ok_or_else(|| invalid("missing L23 output gate projection"))?;
    let options = L23CopyHeadAntitiltOptions {
        copy_heads: L23_SELF_VENTRILOQUISM_COPY_HEADS
            .into_iter()
            .filter(|&h| h < sink.nrows())
            .collect(),
        ..Default::default()
    };
    let (patch, receipt) =
        compile_l23_geodesic_copy_head_antitilt(sink, gate, headwind, background, &options)?;
    if receipt.mean_sink_tilt_logit_delta <= 0.0 || receipt.mean_o_gate_tilt_logit_delta >= 0.0 {
        return Err(invalid(
            "copy-head rotation did not damp the measured Fit headwind",
        ));
    }
    Ok((patch, receipt))
}

fn fit_stage_quiet(
    skeleton: &HydratedInklingSkeleton,
    rooms: &[QuietAlcoveObligation],
    negative: &BTreeMap<usize, StateMatrix>,
    background: &BTreeMap<usize, StateMatrix>,
) -> Result<Vec<crate::alcove::CompiledBiorthogonalLayerAlcoves>, InklingCompilerError> {
    let protected_unembed = extract_skeleton_protected_unembed_rows(skeleton);
    let enriched_rooms: Vec<QuietAlcoveObligation> = rooms
        .iter()
        .cloned()
        .map(|mut qob| {
            if qob.room.mxfp8_protected_unembed_rows.is_none() {
                qob.room.mxfp8_protected_unembed_rows = protected_unembed.clone();
            }
            qob
        })
        .collect();
    let compiled = compile_upstream_quiet_alcoves(
        skeleton.config.moe_intermediate_size,
        &enriched_rooms,
        negative,
        background,
        &skeleton.routers,
        Some(&skeleton.post_mlp_sconv),
        Some(&skeleton.reader_query_bank),
        AlcoveHabitatPolicy::UpstreamQuietOnly,
    )?;
    for layer in &compiled {
        if !layer.audit.law7_passed {
            return Err(invalid(format!(
                "quiet alcove routing failed at layer {}",
                layer.layer_index
            )));
        }
    }
    Ok(compiled)
}

pub(super) type FitRow<'a> = (
    &'a crate::staged::StageHistory,
    &'a crate::staged::StageObservation,
);

/// Consume only Fit data at the requested physical site. The caller owns the
/// immutable upstream projection and the independent deployed Guard forward.
pub fn fit_native_stage(
    stage: &crate::staged::VisitStage,
    rows: &[FitRow<'_>],
    skeleton: &HydratedInklingSkeleton,
    manifest: &mut WireSiteCartridgeManifestJson,
    knobs: crate::staged::InklingFitKnobs,
) -> Result<crate::staged::PhysicalStageFit, InklingCompilerError> {
    use crate::staged::{Fold, InklingTarget, PhysicalStageFit, Pivot};
    if rows
        .iter()
        .any(|(h, o)| h.fold != Fold::Fit || h.id != o.id)
    {
        return Err(invalid("Fit cursor identity or fold mismatch"));
    }
    let width = skeleton.config.hidden_size;
    match stage.target {
        InklingTarget::Role(_) | InklingTarget::Plan(_) | InklingTarget::Payload(_) => {
            Err(invalid("slot receiver passed to native fitting"))
        }
        InklingTarget::VocabIsa if stage.visit_step.get() == 0 => {
            manifest.vocab_patches = fit_stage_embed(skeleton)?;
            Ok(PhysicalStageFit::VocabEmbed {
                rows: manifest.vocab_patches.len(),
            })
        }
        InklingTarget::VocabIsa => {
            let mut by_ch: BTreeMap<ExoChannel, Vec<Vec<f64>>> = BTreeMap::new();
            let mut background = Vec::new();
            for (h, o) in rows {
                if o.h_final.len() != width {
                    return Err(invalid("vocabulary capture lacks measured h_final"));
                }
                if h.pivot.is_target() {
                    if let Some(ch) = ExoChannel::from_token_id(h.preferred_token_id) {
                        by_ch.entry(ch).or_default().push(o.h_final.clone());
                    }
                } else if h.pivot == Pivot::Background {
                    background.push(o.h_final.clone());
                }
            }
            let positive: BTreeMap<_, _> = by_ch
                .into_iter()
                .map(|(ch, x)| Ok((ch, StateMatrix::from_rows("vocab Fit channel", &x)?)))
                .collect::<Result<_, InklingCompilerError>>()?;
            let (patches, log_partition_drift) = fit_stage_vocab(
                skeleton,
                &positive,
                &StateMatrix::from_rows("vocab Fit background", &background)?,
            )?;
            if !patches
                .iter()
                .map(|p| (&p.embed_row, p.token_id))
                .eq(manifest
                    .vocab_patches
                    .iter()
                    .map(|p| (&p.embed_row, p.token_id)))
            {
                return Err(invalid(
                    "vocabulary readout requires its exact predecessor embed rows",
                ));
            }
            manifest.vocab_patches = patches;
            Ok(PhysicalStageFit::VocabReadout {
                log_partition_drift,
            })
        }
        InklingTarget::L23Antitilt => {
            let mut tilt = Vec::new();
            let mut background = Vec::new();
            for (h, o) in rows {
                let x = o
                    .l23_attention_input
                    .as_ref()
                    .filter(|x| x.len() == width)
                    .ok_or_else(|| invalid("L23 attention input was not measured"))?;
                if h.pivot.is_target() {
                    tilt.push(x.clone());
                } else {
                    background.push(x.clone());
                }
            }
            let (patch, receipt) = fit_stage_antitilt(
                skeleton,
                &StateMatrix::from_rows("L23 Fit headwind", &tilt)?,
                &StateMatrix::from_rows("L23 Fit background", &background)?,
            )?;
            manifest
                .inkling_brakes
                .get_or_insert_with(Default::default)
                .antitilt = Some(patch);
            Ok(PhysicalStageFit::L23Antitilt { receipt })
        }
        InklingTarget::QuietAlcoves => {
            let site = skeleton
                .topology
                .step_to_site(stage.visit_step)
                .ok_or_else(|| invalid("invalid quiet alcove visit"))?;
            let layer = site.layer.get();
            if is_nvfp4_expert_layer(layer) {
                return Err(invalid(format!(
                    "quiet alcove Fit rejects packed 4-bit NVFP4 layer {layer} (< {INKLING_MXFP8_EXPERT_START_LAYER}); target MXFP8 Coda layers L20..22"
                )));
            }
            let mut groups: BTreeMap<VerifiedQuietAlcove, Vec<FitRow<'_>>> = BTreeMap::new();
            let mut negative = Vec::new();
            let mut background = Vec::new();
            for &(h, o) in rows {
                if o.mlp_in.len() != width || o.margin_cotangent.len() != width {
                    return Err(invalid("quiet alcove capture has wrong width"));
                }
                match h.pivot {
                    Pivot::QuietAlcove(room)
                        if room.layer_index().get() == layer
                            && RUNG1_MXFP8_QUIET_ALCOVES.contains(&room) =>
                    {
                        if o.margin < knobs.target_margin {
                            groups.entry(room).or_default().push((h, o));
                        } else {
                            negative.push(o.mlp_in.clone());
                        }
                    }
                    Pivot::OffCursor => negative.push(o.mlp_in.clone()),
                    Pivot::Background => background.push(o.mlp_in.clone()),
                    Pivot::QuietAlcove(_)
                    | Pivot::CotEndHandoff
                    | Pivot::KDivPreCursor
                    | Pivot::CodeFenceHinge => {
                        return Err(invalid(
                            "quiet alcove Fit targets require a matching upstream expert",
                        ))
                    }
                }
            }
            if groups.is_empty() {
                return Ok(PhysicalStageFit::NativeMarginSufficient);
            }
            let mut rooms = Vec::new();
            for (expert, anchors) in groups {
                let positive = StateMatrix::from_rows(
                    "alcove Fit headwind",
                    &anchors
                        .iter()
                        .map(|(_, o)| o.mlp_in.clone())
                        .collect::<Vec<_>>(),
                )?;
                // The pref-minus-comp gradient points away from the unwanted
                // token. Size this correction by each measured logit deficit.
                let mut down = vec![0.0; width];
                for (_, obs) in &anchors {
                    let grad = &obs.margin_cotangent;
                    let norm2 = dot_f64(grad, grad);
                    if norm2 <= 1e-12 {
                        return Err(invalid("quiet alcove operand has zero Coda gain"));
                    }
                    let amplitude =
                        (knobs.target_margin - obs.margin) / (norm2 * anchors.len() as f64);
                    for (v, g) in down.iter_mut().zip(grad) {
                        *v += g * amplitude;
                    }
                }
                rooms.push(QuietAlcoveObligation::new(expert, positive, down));
            }
            let negative = BTreeMap::from([(
                layer,
                StateMatrix::from_rows("alcove Fit green", &negative)?,
            )]);
            let background = BTreeMap::from([(
                layer,
                StateMatrix::from_rows("alcove Fit background", &background)?,
            )]);
            let compiled = fit_stage_quiet(skeleton, &rooms, &negative, &background)?;
            let brakes = manifest.inkling_brakes.get_or_insert_with(Default::default);
            let audits = compiled
                .into_iter()
                .map(|layer| {
                    brakes.alcoves.extend(layer.alcoves);
                    layer.audit
                })
                .collect();
            Ok(PhysicalStageFit::QuietAlcoves { audits })
        }
    }
}

mod guard;
pub use guard::{verify_quiet_guard, verify_vocab_guard};
