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

/// Return `true` iff an MoE write at `site` feeds a subsequent loop pass's cross-loop
/// `MessageAttnRes` (`visit_step < 30` on `Inkling-2-Mini`: Pass 0 `v6..17` and Pass 1 `v18..29`;
/// `false` on Pass 2 `v30..41` and Coda `v42..47` where no later loop pass exists).
#[inline]
#[must_use]
pub fn site_feeds_cross_loop_messages(
    topology: RecurrentLoopTopology,
    site: LoopSiteCoord,
) -> bool {
    let Some(step) = topology.site_to_step(site) else {
        return false;
    };
    let non_final_loop_end =
        topology.prelude_layers + topology.loop_layers * topology.loop_passes.saturating_sub(1);
    step.get() >= topology.prelude_layers && step.get() < non_final_loop_end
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
/// them in sorted order with the checkpoint-specific empirical coordinates.
pub fn merge_outlier_coords_with_empirical(
    states: &StateMatrix,
    k: usize,
) -> Result<Vec<usize>, InklingCompilerError> {
    let d = states.hidden_dim();
    let k_clamped = k.min(d).max(1);
    let dynamic = discover_top_k_rms_outlier_coords(states, k_clamped)?;
    let mut union_set: BTreeSet<usize> = dynamic.into_iter().collect();
    union_set.extend(crate::empirical_outlier_coords_for_dim(d));
    Ok(union_set.into_iter().collect())
}

/// Compute a causally-scoped readout target at `site` using [`collect_causal_downstream_queries`],
/// dynamic top-$K$ (`K = 8..16`) RMS outlier discovery unioned with [`crate::EMPIRICAL_OUTLIER_COORDS`],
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
    let include_cross_loop_messages =
        site_feeds_cross_loop_messages(reader_bank.topology, site);
    let causal_queries =
        collect_causal_downstream_queries(reader_bank, site, include_cross_loop_messages)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::{LayerIndex, VisitIndex};

    #[test]
    fn pass0_and_pass1_orthogonalize_against_48_message_queries_while_pass2_and_coda_preserve_48_dof() {
        let d = 96usize;
        let topology = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
        let mk_axis = |idx: usize| -> Vec<f64> {
            let mut v = vec![0.0_f64; d];
            v[idx] = 1.0;
            v
        };
        // Depthwise `56` queries occupy axes `0..16`, while `48` `MessageAttnRes` queries occupy axes `32..80`:
        let mut attn_q = BTreeMap::new();
        let mut mlp_q = BTreeMap::new();
        for l in 0..24usize {
            if l > 0 {
                let qr = if l % 6 == 5 { 3 } else { 1 };
                let rows: Vec<Vec<f64>> = (0..qr).map(|k| mk_axis((l + k) % 16)).collect();
                attn_q.insert(l, StateMatrix::from_rows("aq", &rows).unwrap());
            }
            mlp_q.insert(l, StateMatrix::from_rows("mq", &[mk_axis(l % 16)]).unwrap());
        }
        let final_q = StateMatrix::from_rows("fq", &[mk_axis(16)]).unwrap();
        let msg_rows: Vec<Vec<f64>> = (0..48).map(|m| mk_axis(32 + m)).collect();
        let msg_q = StateMatrix::from_rows("msg48", &msg_rows).unwrap();
        let bank =
            InklingReaderQueryBank::try_new(topology, d, attn_q, mlp_q, final_q, Some(msg_q.clone()))
                .unwrap();
        assert_eq!(bank.total_depthwise_reader_count(), 56);
        assert_eq!(msg_q.nrows(), 48);

        let cal = StateMatrix::from_rows("cal", &[mk_axis(17), mk_axis(18)]).unwrap();
        let v_blk = mk_axis(19);
        let mut h_fin = vec![0.1_f64; d];
        h_fin[20] = 1.5;
        let norm_w = vec![1.0_f64; d];
        // Put target readout contrast squarely across `MessageAttnRes` subspace (`axes 32..80`) + free axis `85`:
        let mut u_pos = vec![0.0_f64; d];
        for m in 0..48 {
            u_pos[32 + m] = 0.25;
        }
        u_pos[85] = 0.5;
        let u_negs = StateMatrix::from_rows("un", &[mk_axis(21)]).unwrap();
        // Unit lag-0 ShortConv (`(1 + (sqrt(5) - 1)) / sqrt(5) == 1.0`) so `w_down == delta_v4`:
        let sconv =
            ShortConvWeights::from_cursor_tap(vec![5.0_f64.sqrt() - 1.0; d], None, 4).unwrap();

        // Pass 0 (`v6..17`, e.g. `12@0` = v12 and `17@0` = v17) & Pass 1 (`v18..29`, e.g. `12@1` = v24 and `17@1` = v29):
        for pass_01_site in [
            LoopSiteCoord::new(LayerIndex::new(12), VisitIndex::new(0)),
            LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(0)),
            LoopSiteCoord::new(LayerIndex::new(12), VisitIndex::new(1)),
            LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(1)),
        ] {
            assert!(site_feeds_cross_loop_messages(topology, pass_01_site));
            let tgt = compute_causal_site_readout_target(
                pass_01_site,
                &bank,
                &cal,
                2,
                &v_blk,
                &h_fin,
                0.5,
                &norm_w,
                &u_pos,
                &u_negs,
                0.2,
                &[-0.1],
                &sconv,
                2.0,
            )
            .unwrap();
            let w_norm = l2_norm(&tgt.w_down).max(1e-12);
            let msg_leak_sq: f64 = (0..msg_q.nrows())
                .map(|r| {
                    let d_dot = dot_f64(msg_q.row(r), &tgt.w_down);
                    d_dot * d_dot
                })
                .sum();
            let rel_leak = msg_leak_sq.sqrt() / w_norm;
            assert!(
                rel_leak < 1e-12,
                "Pass 0/1 site {pass_01_site} must orthogonalize against all 48 MessageAttnRes rows (got ||Q_msg @ w_down||_2 / ||w_down||_2 = {rel_leak:.3e})"
            );
        }

        // Pass 2 (`v30..41`, e.g. `17@2` = v41) & Coda (`v42..47`, e.g. `20@0` = v44, `22@0` = v46):
        for late_site in [
            LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2)),
            LoopSiteCoord::from_layer(LayerIndex::new(20)),
            LoopSiteCoord::from_layer(LayerIndex::new(22)),
        ] {
            assert!(!site_feeds_cross_loop_messages(topology, late_site));
            let tgt = compute_causal_site_readout_target(
                late_site,
                &bank,
                &cal,
                2,
                &v_blk,
                &h_fin,
                0.5,
                &norm_w,
                &u_pos,
                &u_negs,
                0.2,
                &[-0.1],
                &sconv,
                2.0,
            )
            .unwrap();
            let w_norm = l2_norm(&tgt.w_down).max(1e-12);
            let mut nonzero_msg_dof = 0usize;
            let msg_energy_sq: f64 = (0..msg_q.nrows())
                .map(|r| {
                    let d_dot = dot_f64(msg_q.row(r), &tgt.w_down);
                    if d_dot.abs() > 1e-4 * w_norm {
                        nonzero_msg_dof += 1;
                    }
                    d_dot * d_dot
                })
                .sum();
            let rel_energy = msg_energy_sq.sqrt() / w_norm;
            assert!(
                rel_energy > 0.70 && nonzero_msg_dof == 48,
                "Pass 2 / Coda site {late_site} must preserve all 48 MessageAttnRes degrees of freedom (got rel_energy={rel_energy:.4}, nonzero_dof={nonzero_msg_dof}/48)"
            );
        }
    }
}
