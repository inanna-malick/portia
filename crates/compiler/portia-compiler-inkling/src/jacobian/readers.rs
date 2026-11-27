use super::*;

/// Complete `BlockAttnRes` (and optional cross-loop `message_input`) reader query table for an
/// `Inkling2Loop` checkpoint (`56` depth-wise reader rows on `Inkling-2-Mini`: `layers.0` has
/// `attention_input = None`, `19` sliding layers have `[1, d]`, Global layers `5, 11, 17, 23`
/// have `num_queries = 3` `[3, d]`, all `24` layers have `[1, d]` `mlp_input`, plus `[1, d]` `final_input`).
#[derive(Debug, Clone, PartialEq)]
pub struct InklingReaderQueryBank {
    pub topology: RecurrentLoopTopology,
    pub hidden_size: usize,
    pub attention_input_queries: BTreeMap<usize, StateMatrix>,
    pub mlp_input_queries: BTreeMap<usize, StateMatrix>,
    pub final_input_query: StateMatrix,
    pub message_input_queries: Option<StateMatrix>,
}

impl InklingReaderQueryBank {
    /// Validate shapes across all depth-wise `BlockAttnRes` and optional `message_input` reader queries.
    ///
    /// Enforces `layers.0` `attention_input == None`, `[3, d]` (`num_queries = 3`) on Global layers
    /// (`l % 6 == 5` when `total_physical_layers == 24`), `[1, d]` on sliding `attention_input`,
    /// `[1, d]` on all `mlp_input` and `final_input` queries.
    pub fn try_new(
        topology: RecurrentLoopTopology,
        hidden_size: usize,
        attention_input_queries: BTreeMap<usize, StateMatrix>,
        mlp_input_queries: BTreeMap<usize, StateMatrix>,
        final_input_query: StateMatrix,
        message_input_queries: Option<StateMatrix>,
    ) -> Result<Self, InklingCompilerError> {
        let total_layers = topology.total_physical_layers();
        if hidden_size == 0 || total_layers == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingReaderQueryBank::try_new",
                reason: "hidden_size and total_physical_layers must be > 0".to_string(),
            });
        }
        if final_input_query.nrows() != 1 || final_input_query.hidden_dim() != hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "InklingReaderQueryBank::final_input_query",
                expected: hidden_size,
                actual: final_input_query.nrows() * final_input_query.hidden_dim(),
            });
        }
        if attention_input_queries.contains_key(&0) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "InklingReaderQueryBank::attention_input_queries",
                reason: "layers.0 has attention_input = None in Inkling2Loop".to_string(),
            });
        }
        for (&l, q_mat) in &attention_input_queries {
            if l >= total_layers {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingReaderQueryBank::attention_input_queries",
                    reason: format!("layer index {l} >= total_physical_layers ({total_layers})"),
                });
            }
            if q_mat.hidden_dim() != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::attention_input_queries",
                    expected: hidden_size,
                    actual: q_mat.hidden_dim(),
                });
            }
            let expected_q = if l % 6 == 5 { 3usize } else { 1usize };
            if q_mat.nrows() != expected_q {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::attention_input_num_queries",
                    expected: expected_q,
                    actual: q_mat.nrows(),
                });
            }
        }
        for l in 0..total_layers {
            let Some(mq) = mlp_input_queries.get(&l) else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "InklingReaderQueryBank::mlp_input_queries",
                    reason: format!("missing mlp_input.query for layer {l}"),
                });
            };
            if mq.nrows() != 1 || mq.hidden_dim() != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::mlp_input_queries",
                    expected: hidden_size,
                    actual: mq.nrows() * mq.hidden_dim(),
                });
            }
        }
        if let Some(msg_q) = &message_input_queries {
            if msg_q.hidden_dim() != hidden_size {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "InklingReaderQueryBank::message_input_queries",
                    expected: hidden_size,
                    actual: msg_q.hidden_dim(),
                });
            }
        }
        Ok(Self {
            topology,
            hidden_size,
            attention_input_queries,
            mlp_input_queries,
            final_input_query,
            message_input_queries,
        })
    }

    /// Total depth-wise `BlockAttnRes` query count across all layers + `final_input` (`56` on `Inkling-2-Mini`).
    #[must_use]
    pub fn total_depthwise_reader_count(&self) -> usize {
        let attn_cnt: usize = self
            .attention_input_queries
            .values()
            .map(StateMatrix::nrows)
            .sum();
        let mlp_cnt: usize = self
            .mlp_input_queries
            .values()
            .map(StateMatrix::nrows)
            .sum();
        attn_cnt + mlp_cnt + self.final_input_query.nrows()
    }
}

/// Collect strictly the `BlockAttnRes` (and optional cross-loop `message_input`) query rows
/// causally downstream of an MoE write at `site = (layer, visit)` (`Spec 02 §5.2`):
/// - Coda `L23` (`"23"`): `1` reader (`final_input`).
/// - Coda `L22` (`"22"`): `5` readers (`L23.attention_input` `[3, d]` + `L23.mlp_input` `[1, d]` + `final_input` `[1, d]`).
/// - Final-pass Core `17@2`: `15` readers (`L18..23` Coda `[14, d]` + `final_input` `[1, d]`).
/// - Earlier-pass Core (`visit < loop_passes - 1`, e.g. `17@0`, `17@1`): only same-pass `layers.(layer+1 .. loop_end)`
///   `BlockAttnRes` readers (because `b_states` resets before Coda!), plus `message_input_queries`
///   when `include_cross_loop_messages == true`.
pub fn collect_causal_downstream_queries(
    bank: &InklingReaderQueryBank,
    site: LoopSiteCoord,
    include_cross_loop_messages: bool,
) -> Result<Option<StateMatrix>, InklingCompilerError> {
    if bank.topology.site_to_step(site).is_none() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "collect_causal_downstream_queries",
            reason: format!("site {site} is invalid for topology {:?}", bank.topology),
        });
    }
    if include_cross_loop_messages && bank.message_input_queries.is_none() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "collect_causal_downstream_queries",
            reason:
                "include_cross_loop_messages=true requires message_input_queries in InklingReaderQueryBank"
                    .to_string(),
        });
    }
    let l = site.layer.get();
    let v = site.visit.get();
    let prelude_end = bank.topology.prelude_layers;
    let loop_end = prelude_end + bank.topology.loop_layers;
    let total_layers = bank.topology.total_physical_layers();

    let mut blocks: Vec<&StateMatrix> = Vec::new();
    let is_non_final_loop_pass =
        l >= prelude_end && l < loop_end && v + 1 < bank.topology.loop_passes;

    if is_non_final_loop_pass {
        // `b_states` resets at the start of the next loop pass (`hidden, b_states = pre_h, pre_b`),
        // so only same-pass Core layers `(l + 1)..loop_end` read `b_states` / `partial_state` directly.
        for dl in (l + 1)..loop_end {
            if let Some(aq) = bank.attention_input_queries.get(&dl) {
                blocks.push(aq);
            }
            if let Some(mq) = bank.mlp_input_queries.get(&dl) {
                blocks.push(mq);
            }
        }
        if include_cross_loop_messages {
            let msg_q = bank
                .message_input_queries
                .as_ref()
                .expect("checked message_input_queries is Some");
            blocks.push(msg_q);
        }
    } else {
        for dl in (l + 1)..total_layers {
            if let Some(aq) = bank.attention_input_queries.get(&dl) {
                blocks.push(aq);
            }
            if let Some(mq) = bank.mlp_input_queries.get(&dl) {
                blocks.push(mq);
            }
        }
        blocks.push(&bank.final_input_query);
    }

    if blocks.is_empty() {
        Ok(None)
    } else {
        Ok(Some(StateMatrix::vstack(
            "causal_downstream_queries",
            &blocks,
        )?))
    }
}

/// Empirically discover the top-$K$ (`K = 8..16`) RMS-normalized carrier outlier coordinates
/// from calibration `states` (`Spec 02 §5.2`).
pub fn discover_top_k_rms_outlier_coords(
    states: &StateMatrix,
    k: usize,
) -> Result<Vec<usize>, InklingCompilerError> {
    discover_top_k_rms_outlier_coords_with_eps(states, k, INKLING_RMS_EPS)
}

/// Empirically discover the top-$K$ RMS-normalized carrier outlier coordinates with explicit `eps`.
pub fn discover_top_k_rms_outlier_coords_with_eps(
    states: &StateMatrix,
    k: usize,
    eps: f64,
) -> Result<Vec<usize>, InklingCompilerError> {
    let n = states.nrows();
    let d = states.hidden_dim();
    if k == 0 || k > d {
        return Err(InklingCompilerError::InvalidSpec {
            context: "discover_top_k_rms_outlier_coords",
            reason: format!("k={k} must lie in 1..={d}"),
        });
    }
    let mut sq_accum = vec![0.0_f64; d];
    for r in 0..n {
        let hat = unweighted_rms_norm(states.row(r), eps);
        for (j, &hj) in hat.iter().enumerate() {
            sq_accum[j] += hj * hj;
        }
    }
    let inv_n = 1.0 / (n as f64);
    let mut ranked: Vec<(usize, f64)> = sq_accum
        .into_iter()
        .enumerate()
        .map(|(j, sq)| (j, (sq * inv_n).sqrt()))
        .collect();
    ranked.sort_by(|(ia, va), (ib, vb)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
    Ok(ranked.into_iter().take(k).map(|(idx, _)| idx).collect())
}

/// Discover the top-$K$ (`K = 8..16`) empirical RMS outlier coordinates from `states` and union
/// them in sorted order with [`EMPIRICAL_OUTLIER_COORDS`] (`< hidden_dim`).
pub fn merge_outlier_coords_with_empirical(
    states: &StateMatrix,
    k: usize,
) -> Result<Vec<usize>, InklingCompilerError> {
    let d = states.hidden_dim();
    let k_clamped = k.min(d).max(1);
    let dynamic = discover_top_k_rms_outlier_coords(states, k_clamped)?;
    let mut union_set: BTreeSet<usize> = dynamic.into_iter().collect();
    for &c in &EMPIRICAL_OUTLIER_COORDS {
        if c < d {
            union_set.insert(c);
        }
    }
    Ok(union_set.into_iter().collect())
}

/// Compute a causally-scoped readout target at `site` using [`collect_causal_downstream_queries`],
/// dynamic top-$K$ (`K = 8..16`) RMS outlier discovery unioned with [`EMPIRICAL_OUTLIER_COORDS`],
/// and 4-tap `ShortConv` `(1 + w_conv[:, 3]) / sqrt(5)` cursor precompensation.
#[allow(clippy::too_many_arguments)]
pub fn compute_causal_site_readout_target(
    site: LoopSiteCoord,
    reader_bank: &InklingReaderQueryBank,
    calibration_states: &StateMatrix,
    dynamic_outlier_k: usize,
    block_state_v: &[f64],
    h_final: &[f64],
    alpha_block_fin: f64,
    norm_weight: &[f64],
    unembed_pos: &[f64],
    unembed_negs: &StateMatrix,
    raw_logit_pos: f64,
    raw_logits_neg: &[f64],
    sconv: &ShortConvWeights,
    target_logit_delta: f64,
) -> Result<CodaReadoutTarget, InklingCompilerError> {
    let causal_queries = collect_causal_downstream_queries(reader_bank, site, false)?;
    let outlier_coords =
        merge_outlier_coords_with_empirical(calibration_states, dynamic_outlier_k)?;
    let opts = CodaReadoutOptions {
        target_logit_delta,
        outlier_coords,
        ..CodaReadoutOptions::default()
    };
    compute_coda_l23_readout_target(
        block_state_v,
        h_final,
        alpha_block_fin,
        norm_weight,
        unembed_pos,
        unembed_negs,
        raw_logit_pos,
        raw_logits_neg,
        sconv,
        causal_queries.as_ref(),
        &opts,
    )
}
