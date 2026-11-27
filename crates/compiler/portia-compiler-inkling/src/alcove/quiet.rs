use super::*;

/// Multi-layer behavioral alcove obligation bound to a [`VerifiedQuietAlcove`].
#[derive(Debug, Clone, PartialEq)]
pub struct QuietAlcoveObligation {
    pub alcove: VerifiedQuietAlcove,
    pub room: AlcoveRoomObligation,
}

impl QuietAlcoveObligation {
    #[must_use]
    pub fn new(alcove: VerifiedQuietAlcove, x_pos: StateMatrix, readout_w_down: Vec<f64>) -> Self {
        Self {
            alcove,
            room: AlcoveRoomObligation::from_verified_alcove(alcove, x_pos, readout_w_down),
        }
    }
}

/// Compile zero-widening behavioral alcoves across `UPSTREAM_QUIET_ALCOVES` (`L20.e33`, `L21.e8`,
/// `L22.e113`, `L18.{e4, e78}`) enforcing the `Plate 38A` Lobotomy Guard (`0` `L23` replacements unless
/// `AlcoveHabitatPolicy::ExplicitAllowHighDutyL23`), `RouterSlotDisposition::QuietAlcove` (`z_router(x_bg) <= -4.5`
/// against `tau8_bg_min`), and `/ g_i` `ShortConv` cursor precompensation when `post_conv_calibrated == true`.
#[allow(clippy::too_many_arguments)]
pub fn compile_upstream_quiet_alcoves(
    moe_intermediate_size: usize,
    obligations: &[QuietAlcoveObligation],
    x_green_by_layer: &BTreeMap<usize, StateMatrix>,
    x_bg_by_layer: &BTreeMap<usize, StateMatrix>,
    routers_by_layer: &BTreeMap<usize, (StateMatrix, Vec<f64>)>,
    sconv_by_layer: Option<&BTreeMap<usize, ShortConvWeights>>,
    reader_query_bank: Option<&InklingReaderQueryBank>,
    policy: AlcoveHabitatPolicy,
) -> Result<Vec<CompiledBiorthogonalLayerAlcoves>, InklingCompilerError> {
    if obligations.is_empty() {
        return Err(InklingCompilerError::EmptyInput {
            context: "compile_upstream_quiet_alcoves",
        });
    }
    let upstream_set: BTreeSet<VerifiedQuietAlcove> = UPSTREAM_QUIET_ALCOVES.into_iter().collect();
    let mut by_layer: BTreeMap<usize, Vec<AlcoveRoomObligation>> = BTreeMap::new();

    for ob in obligations {
        if policy == AlcoveHabitatPolicy::UpstreamQuietOnly && !upstream_set.contains(&ob.alcove) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves::plate_38a_guard",
                reason: format!(
                    "alcove {:?} (L{}.e{}) fires 40%-91% in Warm Conversation / Literary prose (Plate 38A); use UPSTREAM_QUIET_ALCOVES (L20.e33, L21.e8, L22.e113, L18.{{e4,e78}}) + compile_l23_geodesic_copy_head_antitilt",
                    ob.alcove,
                    ob.alcove.layer_index(),
                    ob.alcove.expert_index()
                ),
            });
        }
        if ob.room.expert_index.get() != ob.alcove.expert_index().get() {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_upstream_quiet_alcoves",
                reason: format!(
                    "room expert_index={} mismatches {:?} expert_index={}",
                    ob.room.expert_index.get(),
                    ob.alcove,
                    ob.alcove.expert_index()
                ),
            });
        }

        let layer_idx = ob.alcove.layer_index().get();
        let mut rm = ob.room.clone();
        if rm.post_conv_calibrated {
            if let Some(sconv_map) = sconv_by_layer {
                let sconv =
                    sconv_map
                        .get(&layer_idx)
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: "compile_upstream_quiet_alcoves::sconv",
                            reason: format!("missing post_mlp_sconv for layer {layer_idx}"),
                        })?;
                let d = rm.readout_w_down.len();
                let mut guarded = match rm.dynamic_outlier_k {
                    Some(k) => merge_outlier_coords_with_empirical(&rm.x_pos, k.clamp(1, d))?,
                    None => EMPIRICAL_OUTLIER_COORDS
                        .into_iter()
                        .filter(|&c| c < d)
                        .collect(),
                };
                for c in sconv.near_singular_coords(MIN_STATIC_SCONV_CURSOR_GAIN) {
                    if !guarded.contains(&c) {
                        guarded.push(c);
                    }
                }
                let q_rows: Vec<Vec<f64>> = if let Some(qbank) = reader_query_bank {
                    collect_causal_downstream_queries(
                        qbank,
                        LoopSiteCoord::from_layer(LayerIndex::new(layer_idx)),
                        false,
                    )?
                    .map(|pq| (0..pq.nrows()).map(|r| pq.row(r).to_vec()).collect())
                    .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let delta_guarded =
                    project_orthogonal_two_pass(&rm.readout_w_down, &q_rows, &guarded, 1e-12)?;
                rm.readout_w_down = (0..d)
                    .map(|i| {
                        let g_i = sconv.cursor_gain_at(i);
                        if g_i.abs() < MIN_STATIC_SCONV_CURSOR_GAIN {
                            0.0
                        } else {
                            delta_guarded[i] / g_i
                        }
                    })
                    .collect();
                rm.post_conv_calibrated = false;
            }
        }
        by_layer.entry(layer_idx).or_default().push(rm);
    }

    let quiet_opts = StaticRouterOptions {
        disposition: RouterSlotDisposition::QuietAlcove,
        ..StaticRouterOptions::quiet_alcove()
    };
    let mut compiled_layers = Vec::with_capacity(by_layer.len());
    for (layer_idx, layer_rooms) in by_layer {
        let xg =
            x_green_by_layer
                .get(&layer_idx)
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "compile_upstream_quiet_alcoves",
                    reason: format!("missing x_green_by_layer for layer {layer_idx}"),
                })?;
        let xb =
            x_bg_by_layer
                .get(&layer_idx)
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "compile_upstream_quiet_alcoves",
                    reason: format!("missing x_bg_by_layer for layer {layer_idx}"),
                })?;
        let (brw, brb) =
            routers_by_layer
                .get(&layer_idx)
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "compile_upstream_quiet_alcoves",
                    reason: format!("missing base router for layer {layer_idx}"),
                })?;
        let mut layer_opts = quiet_opts.clone();
        let untouched_cnt = brw.nrows().saturating_sub(layer_rooms.len());
        if untouched_cnt > 0 && untouched_cnt < layer_opts.top_k {
            layer_opts.top_k = (untouched_cnt / 2).max(1);
        }
        compiled_layers.push(compile_biorthogonal_layer_alcoves(
            LayerIndex::new(layer_idx),
            moe_intermediate_size,
            &layer_rooms,
            xg,
            xb,
            brw,
            brb,
            &layer_opts,
        )?);
    }
    Ok(compiled_layers)
}
