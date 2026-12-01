use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResolvedKeyPrefix {
    Standard(InklingKeyLayout),
    BareLayers,
}

impl ResolvedKeyPrefix {
    #[inline]
    #[must_use]
    pub(super) const fn layer_prefix(self) -> &'static str {
        match self {
            Self::Standard(layout) => layout.layer_prefix(),
            Self::BareLayers => "layers",
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn vocab_keys(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Standard(layout) => Some(layout.vocab_keys()),
            Self::BareLayers => None,
        }
    }
}

pub(super) fn detect_key_prefix<'a>(
    explicit: Option<InklingKeyLayout>,
    tensor_names: impl IntoIterator<Item = &'a str>,
) -> Result<ResolvedKeyPrefix, SurgeonError> {
    if let Some(l) = explicit {
        return Ok(ResolvedKeyPrefix::Standard(l));
    }
    let names: Vec<&'a str> = tensor_names.into_iter().collect();
    if let Ok(std_layout) = detect_inkling_key_layout(names.iter().copied()) {
        return Ok(ResolvedKeyPrefix::Standard(std_layout));
    }
    if names.iter().any(|k| k.starts_with("layers.")) {
        return Ok(ResolvedKeyPrefix::BareLayers);
    }
    Err(SurgeonError::ConfigMismatch(
        "could not detect Inkling2Loop tensor key layout from checkpoint".into(),
    ))
}

pub(super) enum AlcoveExpertLayout {
    /// 3D stacked experts `[E, 2*I, d]` + `[E, d, I]` (`TmlRaw` `w13_weight` or HF `gate_up_proj` / `.blocks`).
    Stacked3D {
        gu_data: String,
        gu_scale: Option<String>,
        dn_data: String,
        dn_scale: Option<String>,
        amax_gu: Option<String>,
        amax_dn: Option<String>,
    },
    /// 2D `HfSplit` fused per-expert `{p}.experts.{e}.gate_up_proj[.blocks]` `[2*I, d]` + `down_proj[.blocks]` `[d, I]`.
    HfSplitFused2D { uses_blocks_suffix: bool },
    /// 2D `HfSplit` separate per-expert `{p}.experts.{e}.{gate_proj,up_proj}[.blocks]` `[I, d]` + `down_proj[.blocks]` `[d, I]`.
    HfSplitSeparate2D { uses_blocks_suffix: bool },
}

pub(super) struct ResolvedAlcoveLayer {
    pub(super) router_weight: String,
    pub(super) router_bias: String,
    pub(super) base_experts: usize,
    pub(super) expert_layout: AlcoveExpertLayout,
}

pub(super) fn resolve_alcove_layer(
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
    layer_idx: usize,
    sample_expert: usize,
) -> Result<ResolvedAlcoveLayer, SurgeonError> {
    let p = format!("{layer_prefix}.{layer_idx}.mlp");
    let router_weight = format!("{p}.gate.weight");
    let rw_info = headers
        .get(&router_weight)
        .ok_or_else(|| SurgeonError::MissingTensor {
            name: router_weight.clone(),
        })?;
    let [base_experts, _] = rw_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: router_weight,
            actual: rw_info.shape.clone(),
        });
    };
    let base_experts = *base_experts;

    let bias_e = format!("{p}.gate.e_score_correction_bias");
    let bias_raw = format!("{p}.gate.bias");
    let router_bias = if headers.contains_key(&bias_e) {
        bias_e
    } else if headers.contains_key(&bias_raw) {
        bias_raw
    } else {
        return Err(SurgeonError::MissingTensor { name: bias_e });
    };

    // 1. Check 3D stacked families (`gate_up_proj[.blocks]` / `w13_weight[.blocks]`).
    let stacked_families: [(String, Vec<String>, String, Vec<String>); 4] = [
        (
            format!("{p}.experts.gate_up_proj.blocks"),
            vec![format!("{p}.experts.gate_up_proj.scales")],
            format!("{p}.experts.down_proj.blocks"),
            vec![format!("{p}.experts.down_proj.scales")],
        ),
        (
            format!("{p}.experts.w13_weight.blocks"),
            vec![format!("{p}.experts.w13_weight.scales")],
            format!("{p}.experts.w2_weight.blocks"),
            vec![format!("{p}.experts.w2_weight.scales")],
        ),
        (
            format!("{p}.experts.gate_up_proj"),
            vec![
                format!("{p}.experts.gate_up_proj_scale"),
                format!("{p}.experts.gate_up_proj_scale_inv"),
            ],
            format!("{p}.experts.down_proj"),
            vec![
                format!("{p}.experts.down_proj_scale"),
                format!("{p}.experts.down_proj_scale_inv"),
            ],
        ),
        (
            format!("{p}.experts.w13_weight"),
            vec![format!("{p}.experts.w13_weight_scale")],
            format!("{p}.experts.w2_weight"),
            vec![format!("{p}.experts.w2_weight_scale")],
        ),
    ];

    if let Some((gu_data, gu_sc_cands, dn_data, dn_sc_cands)) = stacked_families
        .into_iter()
        .find(|(gu, _, dn, _)| headers.contains_key(gu) && headers.contains_key(dn))
    {
        let gu_scale = gu_sc_cands.into_iter().find(|k| headers.contains_key(k));
        let dn_scale = dn_sc_cands.into_iter().find(|k| headers.contains_key(k));
        let per_exp_1d = |cands: &[String]| -> Option<String> {
            cands.iter().find_map(|k| {
                headers
                    .get(k)
                    .filter(|info| info.shape.as_slice() == [base_experts] && base_experts > 1)
                    .map(|_| k.clone())
            })
        };
        let amax_gu = per_exp_1d(&[
            format!("{p}.experts.w13_weight_amax"),
            format!("{p}.experts.gate_up_proj_amax"),
        ]);
        let amax_dn = per_exp_1d(&[
            format!("{p}.experts.w2_weight_amax"),
            format!("{p}.experts.down_proj_amax"),
        ]);
        return Ok(ResolvedAlcoveLayer {
            router_weight,
            router_bias,
            base_experts,
            expert_layout: AlcoveExpertLayout::Stacked3D {
                gu_data,
                gu_scale,
                dn_data,
                dn_scale,
                amax_gu,
                amax_dn,
            },
        });
    }

    // 2. Check 2D per-expert `HfSplit` layouts (`experts.{e}.gate_up_proj[.blocks]` or `experts.{e}.{gate_proj,up_proj}[.blocks]`).
    let ep = format!("{p}.experts.{sample_expert}");
    for uses_blocks in [true, false] {
        let suf = if uses_blocks { ".blocks" } else { "" };
        if headers.contains_key(&format!("{ep}.gate_up_proj{suf}"))
            && headers.contains_key(&format!("{ep}.down_proj{suf}"))
        {
            return Ok(ResolvedAlcoveLayer {
                router_weight,
                router_bias,
                base_experts,
                expert_layout: AlcoveExpertLayout::HfSplitFused2D {
                    uses_blocks_suffix: uses_blocks,
                },
            });
        }
        if headers.contains_key(&format!("{ep}.gate_proj{suf}"))
            && headers.contains_key(&format!("{ep}.up_proj{suf}"))
            && headers.contains_key(&format!("{ep}.down_proj{suf}"))
        {
            return Ok(ResolvedAlcoveLayer {
                router_weight,
                router_bias,
                base_experts,
                expert_layout: AlcoveExpertLayout::HfSplitSeparate2D {
                    uses_blocks_suffix: uses_blocks,
                },
            });
        }
    }

    Err(SurgeonError::MissingTensor {
        name: format!("{p}.experts.gate_up_proj.blocks"),
    })
}

pub(super) struct ValidatedAlcoveSlices<'a> {
    pub(super) active_slices: usize,
    pub(super) w_gate: &'a [f32],
    pub(super) w_up: &'a [f32],
    pub(super) w_down: &'a [f32],
}

pub(super) fn validate_alcove_payload<'a>(
    alcove: &'a InklingDormantAlcoveSpec,
    hidden_size: usize,
    moe_inter: usize,
    tensor_label: &str,
) -> Result<ValidatedAlcoveSlices<'a>, SurgeonError> {
    match &alcove.payload {
        InklingAlcovePayload::SingleSlot { w_gate, w_up, w_down } => {
            for buf in [w_gate, w_up, w_down] {
                if buf.len() != hidden_size {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: tensor_label.to_owned(),
                        expected: hidden_size,
                        actual: buf.len(),
                    });
                }
                check_finite_slice(tensor_label, buf, hidden_size, 0)?;
            }
            Ok(ValidatedAlcoveSlices {
                active_slices: 1,
                w_gate,
                w_up,
                w_down,
            })
        }
        InklingAlcovePayload::MultiSlice {
            active_slices,
            w_gate,
            w_up,
            w_down,
        } => {
            let s = active_slices.get();
            if s > moe_inter {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "layer {} expert {} active_slices ({s}) exceeds moe_intermediate_size ({moe_inter})",
                    alcove.layer_index, alcove.expert_index
                )));
            }
            let expected = s * hidden_size;
            for (cols, buf) in [(hidden_size, w_gate), (hidden_size, w_up), (s, w_down)] {
                if buf.len() != expected {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: tensor_label.to_owned(),
                        expected,
                        actual: buf.len(),
                    });
                }
                check_finite_slice(tensor_label, buf, cols, 0)?;
            }
            Ok(ValidatedAlcoveSlices {
                active_slices: s,
                w_gate,
                w_up,
                w_down,
            })
        }
    }
}

pub(super) fn encode_2d_matrix_into(
    rows: usize,
    cols: usize,
    row_fn: impl Fn(usize, &mut [f32]),
    tensor_name: &str,
    dtype: Dtype,
    row_coord_base: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32), SurgeonError> {
    let is_mxfp8 = dtype == Dtype::F8_E4M3;
    let elem_bytes = dtype.bitsize() / 8;
    let mut data_bytes = Vec::with_capacity(rows * cols * elem_bytes);
    let mut scale_bytes = if is_mxfp8 {
        if !cols.is_multiple_of(MXFP8_BLOCK_SIZE) {
            return Err(SurgeonError::ConfigMismatch(format!(
                "MXFP8 tensor {tensor_name:?} trailing axis ({cols}) must be divisible by {MXFP8_BLOCK_SIZE}"
            )));
        }
        Vec::with_capacity(rows * (cols / MXFP8_BLOCK_SIZE))
    } else {
        Vec::new()
    };
    let mut scratch = vec![0.0_f32; cols];
    let mut max_abs = 0.0_f32;

    for r in 0..rows {
        scratch.fill(0.0);
        row_fn(r, &mut scratch);
        for &v in &scratch {
            max_abs = max_abs.max(v.abs());
        }
        if is_mxfp8 {
            quantize_mxfp8_1x32_into(&scratch, tensor_name, &mut data_bytes, &mut scale_bytes)?;
        } else {
            encode_dense_row_into(tensor_name, dtype, &scratch, row_coord_base + r, &mut data_bytes)?;
        }
    }
    Ok((data_bytes, scale_bytes, max_abs))
}

pub(super) fn verify_layer_router_biases(
    checkpoint_dir: &Path,
    router_bias_key: &str,
    base_experts: usize,
    alcoves: &[InklingDormantAlcoveSpec],
    gate: AlcoveRouterBiasGate,
) -> Result<(), SurgeonError> {
    if gate.top_k == 0 || !gate.eps_bg.is_finite() || gate.eps_bg < 0.0 {
        return Err(SurgeonError::ConfigMismatch(format!(
            "invalid AlcoveRouterBiasGate: top_k={} eps_bg={}",
            gate.top_k, gate.eps_bg
        )));
    }
    let (_, raw_biases) = read_checkpoint_tensor_f64(checkpoint_dir, &[router_bias_key])?;
    if raw_biases.len() != base_experts {
        return Err(SurgeonError::BufferLengthMismatch {
            name: router_bias_key.to_owned(),
            expected: base_experts,
            actual: raw_biases.len(),
        });
    }
    let patched_set: BTreeSet<usize> = alcoves.iter().map(|a| a.expert_index.as_usize()).collect();
    let mut untouched: Vec<f64> = raw_biases
        .iter()
        .enumerate()
        .filter(|(idx, _)| !patched_set.contains(idx))
        .map(|(_, &b)| b)
        .collect();
    untouched.sort_by(|a, b| b.total_cmp(a));

    for a in alcoves {
        let b_cand = f64::from(a.router_bias);
        if !b_cand.is_finite() || b_cand <= -1.0 {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {} expert {} router_bias ({b_cand:.5}) <= -1.0 deadlocks post-sigmoid Inkling2LoopTopKRouter",
                a.layer_index, a.expert_index
            )));
        }
        if untouched.len() >= gate.top_k {
            let b_kth = untouched[gate.top_k - 1];
            let ceiling = b_kth - gate.eps_bg;
            if b_cand >= ceiling {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "layer {} expert {} router_bias ({b_cand:.5}) >= b_({}) - eps_bg ({ceiling:.5}); violates 0% background top-{} theorem",
                    a.layer_index, a.expert_index, gate.top_k, gate.top_k
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_2d_scale_header(
    name: &str,
    info: &TensorInfo,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(), SurgeonError> {
    if info.dtype != Dtype::U8 {
        return Err(SurgeonError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: info.dtype,
        });
    }
    let [r, c] = info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: name.to_owned(),
            actual: info.shape.clone(),
        });
    };
    if (*r, *c) != (expected_rows, expected_cols) {
        return Err(SurgeonError::DimensionMismatch {
            name: name.to_owned(),
            expected: (expected_rows, expected_cols),
            actual: (*r, *c),
        });
    }
    Ok(())
}

fn lower_sparse_2d_rows_into_plan(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    candidate_keys: &[String],
    hidden_size: usize,
    rows_by_index: BTreeMap<usize, Vec<f32>>,
) -> Result<(), SurgeonError> {
    if rows_by_index.is_empty() {
        return Ok(());
    }
    let resolved_key = candidate_keys
        .iter()
        .find(|k| headers.contains_key(k.as_str()))
        .cloned()
        .ok_or_else(|| SurgeonError::MissingTensor {
            name: candidate_keys[0].clone(),
        })?;
    let info = &headers[&resolved_key];
    if !matches!(info.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
        return Err(SurgeonError::UnsupportedDtype {
            name: resolved_key,
            dtype: info.dtype,
        });
    }
    let [num_rows, num_cols] = info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: resolved_key,
            actual: info.shape.clone(),
        });
    };
    if *num_rows == 0 || *num_cols != hidden_size {
        return Err(SurgeonError::DimensionMismatch {
            name: resolved_key,
            expected: ((*num_rows).max(1), hidden_size),
            actual: (*num_rows, *num_cols),
        });
    }
    for (&row_idx, row) in &rows_by_index {
        if row_idx >= *num_rows {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: resolved_key,
                row_index: row_idx,
                num_rows: *num_rows,
            });
        }
        if row.len() != hidden_size {
            return Err(SurgeonError::BufferLengthMismatch {
                name: resolved_key,
                expected: hidden_size,
                actual: row.len(),
            });
        }
        check_finite_slice(&resolved_key, row, hidden_size, row_idx)?;
    }
    patch_plan
        .expected_shapes
        .insert(resolved_key.clone(), (*num_rows, hidden_size));
    patch_plan.insert_edit(resolved_key, TensorEdit::ReplaceRows2D { rows_by_index, append: None })
}

pub(in crate::inkling) fn lower_l23_attention_geodesic_patch(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
    hidden_size: usize,
    patch: L23AttentionGeodesicPatchSpec,
) -> Result<(), SurgeonError> {
    let l = patch.layer_index;
    let sink_candidates = [
        format!("{layer_prefix}.{l}.self_attn.sink_proj.weight"),
        format!("{layer_prefix}.{l}.attn.attn_sink_proj.weight"),
        format!("{layer_prefix}.{l}.self_attn.attn_sink_proj.weight"),
    ];
    lower_sparse_2d_rows_into_plan(
        patch_plan,
        headers,
        &sink_candidates,
        hidden_size,
        patch.sink_proj_rows,
    )?;

    let gate_candidates = [
        format!("{layer_prefix}.{l}.self_attn.o_proj.gate_proj.weight"),
        format!("{layer_prefix}.{l}.attn.gate_attn.weight"),
        format!("{layer_prefix}.{l}.self_attn.gate_attn.weight"),
    ];
    lower_sparse_2d_rows_into_plan(
        patch_plan,
        headers,
        &gate_candidates,
        hidden_size,
        patch.o_gate_proj_rows,
    )
}
