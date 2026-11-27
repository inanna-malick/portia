use super::*;

/// Forward outputs `(output [d], alpha [S], normed_blocks [S, d])` of `Inkling2LoopBlockAttentionResidual`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockAttnResForwardResult {
    pub output: Vec<f64>,
    pub alpha: Vec<f64>,
    pub normed_blocks: StateMatrix,
}

/// Exact `Inkling2LoopBlockAttentionResidual` forward pass over `S` stacked block residuals `[S, d]`.
pub fn block_attn_res_forward(
    block_states: &StateMatrix,
    query: &[f64],
    eps: f64,
) -> Result<BlockAttnResForwardResult, InklingCompilerError> {
    let s_cnt = block_states.nrows();
    let d = block_states.hidden_dim();
    if query.len() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "block_attn_res_forward::query",
            expected: d,
            actual: query.len(),
        });
    }
    if query.iter().any(|x| !x.is_finite()) {
        return Err(InklingCompilerError::NonFinite {
            context: "block_attn_res_forward::query",
        });
    }
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();
    let mut normed_data = Vec::with_capacity(s_cnt * d);
    let mut logits = Vec::with_capacity(s_cnt);
    for s in 0..s_cnt {
        let hat_v = unweighted_rms_norm(block_states.row(s), eps);
        logits.push(dot_f64(&hat_v, query) * inv_sqrt_d);
        normed_data.extend_from_slice(&hat_v);
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum_exp: f64 = exps.iter().sum();
    let alpha: Vec<f64> = exps.iter().map(|&e| e / sum_exp).collect();

    let mut output = vec![0.0_f64; d];
    for s in 0..s_cnt {
        let a_s = alpha[s];
        let row = &normed_data[s * d..(s + 1) * d];
        for j in 0..d {
            output[j] += a_s * row[j];
        }
    }
    let normed_blocks =
        StateMatrix::try_new("block_attn_res_forward::normed", s_cnt, d, normed_data)?;
    Ok(BlockAttnResForwardResult {
        output,
        alpha,
        normed_blocks,
    })
}

/// Two-channel `BlockAttentionResidual` Jacobian (`J_total = J_value + J_routing_tag`) and `AtP*` pullback decomposition.
#[derive(Debug, Clone)]
pub struct BlockAttnResJacobianResult {
    pub output: Vec<f64>,
    pub alpha: Vec<f64>,
    pub normed_blocks: StateMatrix,
    pub jacobian_total: Option<Vec<Mat<f64>>>,
    pub jacobian_value: Option<Vec<Mat<f64>>>,
    pub jacobian_routing_tag: Option<Vec<Mat<f64>>>,
    pub pullback_total: Option<StateMatrix>,
    pub pullback_value: Option<StateMatrix>,
    pub pullback_routing_tag: Option<StateMatrix>,
    pub value_attr: Vec<f64>,
    pub routing_tag_attr: Vec<f64>,
    pub total_attr: Vec<f64>,
}

/// Compute exact two-channel `BlockAttnRes` Jacobian:
/// `J_value[i] = alpha_i * J_rms(v_i)` and
/// `J_routing_tag[i] = (1/sqrt(d)) * (sum_j alpha_j (delta_{ij} - alpha_i) hat_v_j) * q^T * J_rms(v_i)`
/// `= (alpha_i / sqrt(d)) * (hat_v_i - output) * (J_rms(v_i) q)^T`, with `J_total[i] = J_value[i] + J_routing_tag[i]`.
pub fn block_attn_res_jacobian(
    block_states: &StateMatrix,
    query: &[f64],
    cotangent: Option<&[f64]>,
    delta_block_states: Option<&StateMatrix>,
    eps: f64,
    materialize_matrix: bool,
) -> Result<BlockAttnResJacobianResult, InklingCompilerError> {
    let s_cnt = block_states.nrows();
    let d = block_states.hidden_dim();
    if let Some(g_x) = cotangent {
        if g_x.len() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "block_attn_res_jacobian::cotangent",
                expected: d,
                actual: g_x.len(),
            });
        }
        if g_x.iter().any(|x| !x.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "block_attn_res_jacobian::cotangent",
            });
        }
    }
    if let Some(dbs) = delta_block_states {
        if dbs.nrows() != s_cnt || dbs.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "block_attn_res_jacobian::delta_block_states",
                expected: s_cnt * d,
                actual: dbs.nrows() * dbs.hidden_dim(),
            });
        }
    }
    if !materialize_matrix && cotangent.is_none() {
        return Err(InklingCompilerError::InvalidSpec {
            context: "block_attn_res_jacobian",
            reason: "either materialize_matrix must be true or cotangent must be Some".to_string(),
        });
    }

    let fwd = block_attn_res_forward(block_states, query, eps)?;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();

    let mut diffs: Vec<Vec<f64>> = Vec::with_capacity(s_cnt);
    let mut jrms_q: Vec<Vec<f64>> = Vec::with_capacity(s_cnt);
    for i in 0..s_cnt {
        // sum_j alpha_j (delta_{ij} - alpha_i) hat_v_j == alpha_i * (hat_v_i - output)
        let hat_vi = fwd.normed_blocks.row(i);
        diffs.push(
            hat_vi
                .iter()
                .zip(&fwd.output)
                .map(|(&h, &o)| h - o)
                .collect(),
        );
        jrms_q.push(unweighted_rms_jvp(block_states.row(i), query, eps)?);
    }

    let (mut j_val_opt, mut j_tag_opt, mut j_tot_opt) = (None, None, None);
    if materialize_matrix {
        let mut j_vals = Vec::with_capacity(s_cnt);
        let mut j_tags = Vec::with_capacity(s_cnt);
        let mut j_tots = Vec::with_capacity(s_cnt);
        for i in 0..s_cnt {
            let j_rms = unweighted_rms_jacobian(block_states.row(i), eps)?;
            let a_i = fwd.alpha[i];
            let scale_tag = a_i * inv_sqrt_d;
            let diff_i = &diffs[i];
            let jq_i = &jrms_q[i];
            let jv = Mat::from_fn(d, d, |r, c| a_i * j_rms[(r, c)]);
            let jt = Mat::from_fn(d, d, |r, c| scale_tag * diff_i[r] * jq_i[c]);
            let jtot = Mat::from_fn(d, d, |r, c| jv[(r, c)] + jt[(r, c)]);
            j_vals.push(jv);
            j_tags.push(jt);
            j_tots.push(jtot);
        }
        j_val_opt = Some(j_vals);
        j_tag_opt = Some(j_tags);
        j_tot_opt = Some(j_tots);
    }

    let (pb_val, pb_tag, pb_tot, val_attr, tag_attr) = if let Some(g_x) = cotangent {
        let mut pv_data = Vec::with_capacity(s_cnt * d);
        let mut pt_data = Vec::with_capacity(s_cnt * d);
        let mut ptot_data = Vec::with_capacity(s_cnt * d);
        let mut v_attr = Vec::with_capacity(s_cnt);
        let mut t_attr = Vec::with_capacity(s_cnt);
        let delta_src = delta_block_states.unwrap_or(block_states);

        for i in 0..s_cnt {
            let a_i = fwd.alpha[i];
            let jrms_gx = unweighted_rms_jvp(block_states.row(i), g_x, eps)?;
            let dot_diff = dot_f64(&diffs[i], g_x);
            let tag_scale = a_i * inv_sqrt_d * dot_diff;
            let pv_row: Vec<f64> = jrms_gx.iter().map(|&v| a_i * v).collect();
            let pt_row: Vec<f64> = jrms_q[i].iter().map(|&v| tag_scale * v).collect();
            let delta_row = delta_src.row(i);
            v_attr.push(dot_f64(&pv_row, delta_row));
            t_attr.push(dot_f64(&pt_row, delta_row));
            for j in 0..d {
                ptot_data.push(pv_row[j] + pt_row[j]);
            }
            pv_data.extend_from_slice(&pv_row);
            pt_data.extend_from_slice(&pt_row);
        }
        (
            Some(StateMatrix::try_new("pb_value", s_cnt, d, pv_data)?),
            Some(StateMatrix::try_new("pb_routing_tag", s_cnt, d, pt_data)?),
            Some(StateMatrix::try_new("pb_total", s_cnt, d, ptot_data)?),
            v_attr,
            t_attr,
        )
    } else {
        let j_vals = j_val_opt.as_ref().expect("materialized j_val");
        let j_tags = j_tag_opt.as_ref().expect("materialized j_tag");
        let frob = |m: &Mat<f64>| -> f64 {
            let mut sq = 0.0_f64;
            for r in 0..m.nrows() {
                for c in 0..m.ncols() {
                    sq += m[(r, c)] * m[(r, c)];
                }
            }
            sq.sqrt()
        };
        (
            None,
            None,
            None,
            j_vals.iter().map(frob).collect(),
            j_tags.iter().map(frob).collect(),
        )
    };

    let total_attr = val_attr
        .iter()
        .zip(&tag_attr)
        .map(|(&va, &ta)| va + ta)
        .collect();

    Ok(BlockAttnResJacobianResult {
        output: fwd.output,
        alpha: fwd.alpha,
        normed_blocks: fwd.normed_blocks,
        jacobian_total: j_tot_opt,
        jacobian_value: j_val_opt,
        jacobian_routing_tag: j_tag_opt,
        pullback_total: pb_tot,
        pullback_value: pb_val,
        pullback_routing_tag: pb_tag,
        value_attr: val_attr,
        routing_tag_attr: tag_attr,
        total_attr,
    })
}

/// Evaluate `Inkling2LoopBlockAttentionResidual` across a multi-query `[Q, d]` reader matrix
/// (such as `num_queries = 3` `[Q, K, V]` on Global layers `5, 11, 17, 23`).
pub fn block_attn_res_multi_query_forward(
    block_states: &StateMatrix,
    queries: &StateMatrix,
    eps: f64,
) -> Result<Vec<BlockAttnResForwardResult>, InklingCompilerError> {
    if queries.hidden_dim() != block_states.hidden_dim() {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "block_attn_res_multi_query_forward::queries",
            expected: block_states.hidden_dim(),
            actual: queries.hidden_dim(),
        });
    }
    (0..queries.nrows())
        .map(|q_idx| block_attn_res_forward(block_states, queries.row(q_idx), eps))
        .collect()
}

/// Evaluate exact two-channel `BlockAttnRes` Jacobians across a `[Q, d]` multi-query reader matrix
/// (`num_queries = 3` on Global layers `5, 11, 17, 23`), with optional per-query cotangents `[Q, d]`.
pub fn block_attn_res_multi_query_jacobian(
    block_states: &StateMatrix,
    queries: &StateMatrix,
    cotangents: Option<&StateMatrix>,
    delta_block_states: Option<&StateMatrix>,
    eps: f64,
    materialize_matrix: bool,
) -> Result<Vec<BlockAttnResJacobianResult>, InklingCompilerError> {
    let q_cnt = queries.nrows();
    let d = block_states.hidden_dim();
    if queries.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "block_attn_res_multi_query_jacobian::queries",
            expected: d,
            actual: queries.hidden_dim(),
        });
    }
    if let Some(cots) = cotangents {
        if cots.nrows() != q_cnt || cots.hidden_dim() != d {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "block_attn_res_multi_query_jacobian::cotangents",
                expected: q_cnt * d,
                actual: cots.nrows() * cots.hidden_dim(),
            });
        }
    }
    (0..q_cnt)
        .map(|q_idx| {
            let cot_row = cotangents.map(|c| c.row(q_idx));
            block_attn_res_jacobian(
                block_states,
                queries.row(q_idx),
                cot_row,
                delta_block_states,
                eps,
                materialize_matrix,
            )
        })
        .collect()
}
