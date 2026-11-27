use super::layout::validate_2d_scale_header;
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_fused_experts(
    layer_prefix: &str,
    layer_idx: usize,
    hidden_size: usize,
    expected_moe_intermediate_size: Option<usize>,
    headers: &BTreeMap<String, TensorInfo>,
    alcoves: &[InklingDormantAlcoveSpec],
    patch_plan: &mut CheckpointPatchPlan,
    uses_blocks_suffix: bool,
    gate_up_packing: GateUpPacking,
) -> Result<(), SurgeonError> {
    let suf = if uses_blocks_suffix { ".blocks" } else { "" };
    for a in alcoves {
        let ep = format!("{layer_prefix}.{layer_idx}.mlp.experts.{}", a.expert_index);
        let gu_key = format!("{ep}.gate_up_proj{suf}");
        let dn_key = format!("{ep}.down_proj{suf}");
        let gu_info = headers
            .get(&gu_key)
            .ok_or_else(|| SurgeonError::MissingTensor { name: gu_key.clone() })?;
        let dn_info = headers
            .get(&dn_key)
            .ok_or_else(|| SurgeonError::MissingTensor { name: dn_key.clone() })?;
        if gu_info.dtype == Dtype::U8 || dn_info.dtype == Dtype::U8 {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {layer_idx} expert {} stores packed U8 NVFP4 weights",
                a.expert_index
            )));
        }
        if gu_info.dtype != dn_info.dtype {
            return Err(SurgeonError::UnsupportedDtype {
                name: dn_key,
                dtype: dn_info.dtype,
            });
        }
        let [gu_r, gu_c] = gu_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: gu_key,
                actual: gu_info.shape.clone(),
            });
        };
        let [dn_r, dn_c] = dn_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: dn_key,
                actual: dn_info.shape.clone(),
            });
        };
        let moe_inter = *dn_c;
        if let Some(exp_inter) = expected_moe_intermediate_size {
            if moe_inter != exp_inter {
                return Err(SurgeonError::DimensionMismatch {
                    name: dn_key,
                    expected: (hidden_size, exp_inter),
                    actual: (*dn_r, moe_inter),
                });
            }
        }
        if (*dn_r != hidden_size) || (*gu_r, *gu_c) != (2 * moe_inter, hidden_size) {
            return Err(SurgeonError::DimensionMismatch {
                name: gu_key,
                expected: (2 * moe_inter, hidden_size),
                actual: (*gu_r, *gu_c),
            });
        }

        let resolved_packing = gate_up_packing.resolve(&gu_key);
        let ValidatedAlcoveSlices {
            active_slices: active_s,
            w_gate: wg,
            w_up: wu,
            w_down: wd,
        } = validate_alcove_payload(a, hidden_size, moe_inter, &gu_key)?;
        let (gu_b, gu_s, _) = encode_2d_matrix_into(
            2 * moe_inter,
            hidden_size,
            |row_in_gu, dst| {
                let (is_up, slice_idx) = match resolved_packing {
                    ResolvedGateUpPacking::ConcatenatedHalves => {
                        if row_in_gu < moe_inter {
                            (false, row_in_gu)
                        } else {
                            (true, row_in_gu - moe_inter)
                        }
                    }
                    ResolvedGateUpPacking::InterleavedPairs => (row_in_gu % 2 == 1, row_in_gu / 2),
                };
                if slice_idx < active_s {
                    let src = if is_up { wu } else { wg };
                    let lo = slice_idx * hidden_size;
                    dst.copy_from_slice(&src[lo..lo + hidden_size]);
                }
            },
            &gu_key,
            gu_info.dtype,
            0,
        )?;
        let (dn_b, dn_s, _) = encode_2d_matrix_into(
            hidden_size,
            moe_inter,
            |r, dst| {
                let lo = r * active_s;
                dst[..active_s].copy_from_slice(&wd[lo..lo + active_s]);
            },
            &dn_key,
            dn_info.dtype,
            0,
        )?;
        if gu_info.dtype == Dtype::F8_E4M3 {
            let gu_sc_key = if uses_blocks_suffix {
                format!("{ep}.gate_up_proj.scales")
            } else {
                format!("{ep}.gate_up_proj_scale")
            };
            let dn_sc_key = if uses_blocks_suffix {
                format!("{ep}.down_proj.scales")
            } else {
                format!("{ep}.down_proj_scale")
            };
            let gu_sc_info = headers
                .get(&gu_sc_key)
                .ok_or_else(|| SurgeonError::MissingTensor {
                    name: gu_sc_key.clone(),
                })?;
            let dn_sc_info = headers
                .get(&dn_sc_key)
                .ok_or_else(|| SurgeonError::MissingTensor {
                    name: dn_sc_key.clone(),
                })?;
            validate_2d_scale_header(
                &gu_sc_key,
                gu_sc_info,
                2 * moe_inter,
                hidden_size / MXFP8_BLOCK_SIZE,
            )?;
            validate_2d_scale_header(&dn_sc_key, dn_sc_info, hidden_size, moe_inter / MXFP8_BLOCK_SIZE)?;
            patch_plan.insert_edit(
                gu_sc_key,
                TensorEdit::ReplaceMatrix2D {
                    rows: 2 * moe_inter,
                    cols: hidden_size / MXFP8_BLOCK_SIZE,
                    data_bytes: gu_s,
                },
            )?;
            patch_plan.insert_edit(
                dn_sc_key,
                TensorEdit::ReplaceMatrix2D {
                    rows: hidden_size,
                    cols: moe_inter / MXFP8_BLOCK_SIZE,
                    data_bytes: dn_s,
                },
            )?;
        }
        patch_plan.insert_edit(
            gu_key,
            TensorEdit::ReplaceMatrix2D {
                rows: 2 * moe_inter,
                cols: hidden_size,
                data_bytes: gu_b,
            },
        )?;
        patch_plan.insert_edit(
            dn_key,
            TensorEdit::ReplaceMatrix2D {
                rows: hidden_size,
                cols: moe_inter,
                data_bytes: dn_b,
            },
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_separate_experts(
    layer_prefix: &str,
    layer_idx: usize,
    hidden_size: usize,
    expected_moe_intermediate_size: Option<usize>,
    headers: &BTreeMap<String, TensorInfo>,
    alcoves: &[InklingDormantAlcoveSpec],
    patch_plan: &mut CheckpointPatchPlan,
    uses_blocks_suffix: bool,
) -> Result<(), SurgeonError> {
    let suf = if uses_blocks_suffix { ".blocks" } else { "" };
    for a in alcoves {
        let ep = format!("{layer_prefix}.{layer_idx}.mlp.experts.{}", a.expert_index);
        let g_key = format!("{ep}.gate_proj{suf}");
        let u_key = format!("{ep}.up_proj{suf}");
        let dn_key = format!("{ep}.down_proj{suf}");
        let g_info = headers
            .get(&g_key)
            .ok_or_else(|| SurgeonError::MissingTensor { name: g_key.clone() })?;
        let u_info = headers
            .get(&u_key)
            .ok_or_else(|| SurgeonError::MissingTensor { name: u_key.clone() })?;
        let dn_info = headers
            .get(&dn_key)
            .ok_or_else(|| SurgeonError::MissingTensor { name: dn_key.clone() })?;
        if g_info.dtype == Dtype::U8 || u_info.dtype == Dtype::U8 || dn_info.dtype == Dtype::U8 {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {layer_idx} expert {} stores packed U8 NVFP4 weights",
                a.expert_index
            )));
        }
        if g_info.dtype != u_info.dtype || g_info.dtype != dn_info.dtype {
            return Err(SurgeonError::UnsupportedDtype {
                name: dn_key,
                dtype: dn_info.dtype,
            });
        }
        let [g_r, g_c] = g_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: g_key,
                actual: g_info.shape.clone(),
            });
        };
        let [u_r, u_c] = u_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: u_key,
                actual: u_info.shape.clone(),
            });
        };
        let [dn_r, dn_c] = dn_info.shape.as_slice() else {
            return Err(SurgeonError::NotMatrix2D {
                name: dn_key,
                actual: dn_info.shape.clone(),
            });
        };
        let moe_inter = *dn_c;
        if let Some(exp_inter) = expected_moe_intermediate_size {
            if moe_inter != exp_inter {
                return Err(SurgeonError::DimensionMismatch {
                    name: dn_key,
                    expected: (hidden_size, exp_inter),
                    actual: (*dn_r, moe_inter),
                });
            }
        }
        if (*dn_r != hidden_size)
            || (*g_r, *g_c) != (moe_inter, hidden_size)
            || (*u_r, *u_c) != (moe_inter, hidden_size)
        {
            return Err(SurgeonError::DimensionMismatch {
                name: g_key,
                expected: (moe_inter, hidden_size),
                actual: (*g_r, *g_c),
            });
        }

        let ValidatedAlcoveSlices {
            active_slices: active_s,
            w_gate: wg,
            w_up: wu,
            w_down: wd,
        } = validate_alcove_payload(a, hidden_size, moe_inter, &g_key)?;
        let (g_b, g_s, _) = encode_2d_matrix_into(
            moe_inter,
            hidden_size,
            |s_idx, dst| {
                if s_idx < active_s {
                    let lo = s_idx * hidden_size;
                    dst.copy_from_slice(&wg[lo..lo + hidden_size]);
                }
            },
            &g_key,
            g_info.dtype,
            0,
        )?;
        let (u_b, u_s, _) = encode_2d_matrix_into(
            moe_inter,
            hidden_size,
            |s_idx, dst| {
                if s_idx < active_s {
                    let lo = s_idx * hidden_size;
                    dst.copy_from_slice(&wu[lo..lo + hidden_size]);
                }
            },
            &u_key,
            u_info.dtype,
            0,
        )?;
        let (dn_b, dn_s, _) = encode_2d_matrix_into(
            hidden_size,
            moe_inter,
            |r, dst| {
                let lo = r * active_s;
                dst[..active_s].copy_from_slice(&wd[lo..lo + active_s]);
            },
            &dn_key,
            dn_info.dtype,
            0,
        )?;

        if g_info.dtype == Dtype::F8_E4M3 {
            for (base_name, rows, cols, sc_bytes) in [
                (
                    if uses_blocks_suffix {
                        format!("{ep}.gate_proj.scales")
                    } else {
                        format!("{ep}.gate_proj_scale")
                    },
                    moe_inter,
                    hidden_size / MXFP8_BLOCK_SIZE,
                    g_s,
                ),
                (
                    if uses_blocks_suffix {
                        format!("{ep}.up_proj.scales")
                    } else {
                        format!("{ep}.up_proj_scale")
                    },
                    moe_inter,
                    hidden_size / MXFP8_BLOCK_SIZE,
                    u_s,
                ),
                (
                    if uses_blocks_suffix {
                        format!("{ep}.down_proj.scales")
                    } else {
                        format!("{ep}.down_proj_scale")
                    },
                    hidden_size,
                    moe_inter / MXFP8_BLOCK_SIZE,
                    dn_s,
                ),
            ] {
                let sc_info = headers
                    .get(&base_name)
                    .ok_or_else(|| SurgeonError::MissingTensor {
                        name: base_name.clone(),
                    })?;
                validate_2d_scale_header(&base_name, sc_info, rows, cols)?;
                patch_plan.insert_edit(
                    base_name,
                    TensorEdit::ReplaceMatrix2D {
                        rows,
                        cols,
                        data_bytes: sc_bytes,
                    },
                )?;
            }
        }

        patch_plan.insert_edit(
            g_key,
            TensorEdit::ReplaceMatrix2D {
                rows: moe_inter,
                cols: hidden_size,
                data_bytes: g_b,
            },
        )?;
        patch_plan.insert_edit(
            u_key,
            TensorEdit::ReplaceMatrix2D {
                rows: moe_inter,
                cols: hidden_size,
                data_bytes: u_b,
            },
        )?;
        patch_plan.insert_edit(
            dn_key,
            TensorEdit::ReplaceMatrix2D {
                rows: hidden_size,
                cols: moe_inter,
                data_bytes: dn_b,
            },
        )?;
    }

    Ok(())
}
