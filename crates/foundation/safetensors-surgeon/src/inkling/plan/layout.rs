use super::*;

pub(super) struct ResolvedLayerKeys {
    pub(super) router_weight: String,
    pub(super) router_bias: String,
    pub(super) gu_data: String,
    pub(super) gu_scale: Option<String>,
    pub(super) dn_data: String,
    pub(super) dn_scale: Option<String>,
    pub(super) per_expert_aux: Vec<String>,
}

pub(super) fn discover_present_moe_layers(
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
) -> Vec<usize> {
    let prefix = format!("{layer_prefix}.");
    let suffix = ".mlp.gate.weight";
    let mut layers = BTreeSet::new();
    for key in headers.keys() {
        if let Some(mid) = key
            .strip_prefix(&prefix)
            .and_then(|rest| rest.strip_suffix(suffix))
        {
            if !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(idx) = mid.parse::<usize>() {
                    layers.insert(idx);
                }
            }
        }
    }
    layers.into_iter().collect()
}

pub(super) fn resolve_layer_keys(
    headers: &BTreeMap<String, TensorInfo>,
    layer_prefix: &str,
    layer_idx: usize,
    base_experts: usize,
) -> Result<ResolvedLayerKeys, SurgeonError> {
    let p = format!("{layer_prefix}.{layer_idx}.mlp");
    let router_weight = format!("{p}.gate.weight");
    if !headers.contains_key(&router_weight) {
        return Err(SurgeonError::MissingTensor { name: router_weight });
    }

    let bias_e = format!("{p}.gate.e_score_correction_bias");
    let bias_raw = format!("{p}.gate.bias");
    let router_bias = if headers.contains_key(&bias_e) {
        bias_e
    } else if headers.contains_key(&bias_raw) {
        bias_raw
    } else {
        return Err(SurgeonError::MissingTensor { name: bias_e });
    };

    let families: [(String, Vec<String>, String, Vec<String>); 4] = [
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

    let Some((gu_data, gu_sc_cands, dn_data, dn_sc_cands)) = families
        .into_iter()
        .find(|(gu, _, dn, _)| headers.contains_key(gu) && headers.contains_key(dn))
    else {
        return Err(SurgeonError::MissingTensor {
            name: format!("{p}.experts.gate_up_proj.blocks"),
        });
    };

    let gu_scale = gu_sc_cands.into_iter().find(|k| headers.contains_key(k));
    let dn_scale = dn_sc_cands.into_iter().find(|k| headers.contains_key(k));

    // Discover per-expert auxiliary scales (`global_scale` / `amax`), skipping layer-global `[1]` scalars.
    let aux_candidates = [
        format!("{p}.experts.gate_up_proj.global_scale"),
        format!("{p}.experts.down_proj.global_scale"),
        format!("{p}.experts.w13_weight.global_scale"),
        format!("{p}.experts.w2_weight.global_scale"),
        format!("{p}.experts.gate_up_proj_amax"),
        format!("{p}.experts.down_proj_amax"),
        format!("{p}.experts.w13_weight_amax"),
        format!("{p}.experts.w2_weight_amax"),
    ];
    let mut per_expert_aux = Vec::new();
    for aux in aux_candidates {
        if let Some(info) = headers.get(&aux) {
            if info.shape.is_empty() || (info.shape.as_slice() == [1] && base_experts > 1) {
                continue;
            }
            per_expert_aux.push(aux);
        }
    }

    Ok(ResolvedLayerKeys {
        router_weight,
        router_bias,
        gu_data,
        gu_scale,
        dn_data,
        dn_scale,
        per_expert_aux,
    })
}

pub(in crate::inkling) fn check_finite_slice(
    name: &str,
    values: &[f32],
    cols: usize,
    row_offset: usize,
) -> Result<(), SurgeonError> {
    let stride = cols.max(1);
    if let Some(idx) = values.iter().position(|v| !v.is_finite()) {
        return Err(SurgeonError::NonFiniteResult {
            name: name.to_owned(),
            row: row_offset + idx / stride,
            col: if cols > 0 { idx % stride } else { 0 },
        });
    }
    Ok(())
}

pub(in crate::inkling) fn encode_dense_row_into(
    name: &str,
    dtype: Dtype,
    row_values: &[f32],
    row_coord: usize,
    out: &mut Vec<u8>,
) -> Result<(), SurgeonError> {
    for (col, &val) in row_values.iter().enumerate() {
        if !val.is_finite() {
            return Err(SurgeonError::NonFiniteResult {
                name: name.to_owned(),
                row: row_coord,
                col,
            });
        }
        match dtype {
            Dtype::BF16 => {
                let encoded = bf16::from_f32(val);
                if !encoded.to_f32().is_finite() {
                    return Err(SurgeonError::NonFiniteResult {
                        name: name.to_owned(),
                        row: row_coord,
                        col,
                    });
                }
                out.extend_from_slice(&encoded.to_le_bytes());
            }
            Dtype::F16 => {
                let encoded = f16::from_f32(val);
                if !encoded.to_f32().is_finite() {
                    return Err(SurgeonError::NonFiniteResult {
                        name: name.to_owned(),
                        row: row_coord,
                        col,
                    });
                }
                out.extend_from_slice(&encoded.to_le_bytes());
            }
            Dtype::F32 => {
                out.extend_from_slice(&val.to_le_bytes());
            }
            other => {
                return Err(SurgeonError::UnsupportedDtype {
                    name: name.to_owned(),
                    dtype: other,
                });
            }
        }
    }
    Ok(())
}

pub(in crate::inkling) fn lower_vocab_patches(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    embed_key: &str,
    unembed_key: &str,
    hidden_size: usize,
    enforce_modula_vocab_norms: bool,
    vocab_patches: Vec<VocabRowPatchSpec>,
) -> Result<(), SurgeonError> {
    if vocab_patches.is_empty() {
        return Ok(());
    }
    let embed_info = headers
        .get(embed_key)
        .ok_or_else(|| SurgeonError::MissingTensor {
            name: embed_key.to_owned(),
        })?;
    let [embed_rows, embed_cols] = embed_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: embed_key.to_owned(),
            actual: embed_info.shape.clone(),
        });
    };
    if *embed_cols != hidden_size {
        return Err(SurgeonError::DimensionMismatch {
            name: embed_key.to_owned(),
            expected: (*embed_rows, hidden_size),
            actual: (*embed_rows, *embed_cols),
        });
    }

    let needs_unembed = vocab_patches.iter().any(|vp| vp.unembed_row.is_some());
    let unembed_rows_opt = if needs_unembed {
        let unembed_info = headers
            .get(unembed_key)
            .ok_or_else(|| SurgeonError::MissingTensor {
                name: unembed_key.to_owned(),
            })?;
        let [u_rows, u_cols] = unembed_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: unembed_key.to_owned(),
                actual: unembed_info.shape.clone(),
            });
        };
        if *u_cols != hidden_size {
            return Err(SurgeonError::DimensionMismatch {
                name: unembed_key.to_owned(),
                expected: (*u_rows, hidden_size),
                actual: (*u_rows, *u_cols),
            });
        }
        Some(*u_rows)
    } else {
        None
    };

    let mut seen_tokens = BTreeSet::new();
    let mut embed_rows_by_idx = BTreeMap::new();
    let mut unembed_rows_by_idx = BTreeMap::new();

    for vp in vocab_patches {
        let tid = vp.token_id.as_usize();
        if !seen_tokens.insert(vp.token_id) {
            return Err(SurgeonError::ConfigMismatch(format!(
                "duplicate VocabRowPatchSpec for token_id={}",
                vp.token_id
            )));
        }
        if tid >= *embed_rows {
            return Err(SurgeonError::RowIndexOutOfBounds {
                name: embed_key.to_owned(),
                row_index: tid,
                num_rows: *embed_rows,
            });
        }
        if enforce_modula_vocab_norms {
            verify_modula_vocab_patch_norms(&vp, hidden_size, 1e-4)?;
        } else {
            if vp.embed_row.len() != hidden_size {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: embed_key.to_owned(),
                    expected: hidden_size,
                    actual: vp.embed_row.len(),
                });
            }
            check_finite_slice(embed_key, &vp.embed_row, hidden_size, tid)?;
        }
        embed_rows_by_idx.insert(tid, vp.embed_row);

        if let Some(u_row) = vp.unembed_row {
            let u_rows = unembed_rows_opt.expect("checked needs_unembed");
            if tid >= u_rows {
                return Err(SurgeonError::RowIndexOutOfBounds {
                    name: unembed_key.to_owned(),
                    row_index: tid,
                    num_rows: u_rows,
                });
            }
            if !enforce_modula_vocab_norms {
                if u_row.len() != hidden_size {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: unembed_key.to_owned(),
                        expected: hidden_size,
                        actual: u_row.len(),
                    });
                }
                check_finite_slice(unembed_key, &u_row, hidden_size, tid)?;
            }
            unembed_rows_by_idx.insert(tid, u_row);
        }
    }

    patch_plan
        .expected_shapes
        .insert(embed_key.to_owned(), (*embed_rows, hidden_size));
    patch_plan.insert_edit(
        embed_key,
        TensorEdit::ReplaceRows2D {
            append: None,
            rows_by_index: embed_rows_by_idx,
        },
    )?;
    if let Some(u_rows) = unembed_rows_opt {
        patch_plan
            .expected_shapes
            .insert(unembed_key.to_owned(), (u_rows, hidden_size));
        patch_plan.insert_edit(
            unembed_key,
            TensorEdit::ReplaceRows2D {
                append: None,
                rows_by_index: unembed_rows_by_idx,
            },
        )?;
    }
    Ok(())
}
