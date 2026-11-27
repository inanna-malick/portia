use super::*;

pub(in crate::inkling) fn validate_mxfp8_scale_header(
    name: &str,
    info: &TensorInfo,
    expected_e: usize,
    expected_d1: usize,
    expected_d2: usize,
) -> Result<(), SurgeonError> {
    if info.dtype != Dtype::U8 {
        return Err(SurgeonError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: info.dtype,
        });
    }
    let [e, d1, d2] = info.shape.as_slice() else {
        return Err(SurgeonError::UnexpectedRank {
            name: name.to_owned(),
            expected_rank: 3,
            actual: info.shape.clone(),
        });
    };
    if (*e, *d1, *d2) != (expected_e, expected_d1, expected_d2) {
        return Err(SurgeonError::DimensionMismatch {
            name: name.to_owned(),
            expected: (expected_d1, expected_d2),
            actual: (*d1, *d2),
        });
    }
    Ok(())
}

pub(super) fn widen_aux_zero(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    key: &str,
    base_experts: usize,
    k_nz: NonZeroUsize,
) -> Result<(), SurgeonError> {
    let info = &headers[key];
    if info.shape.first().copied() != Some(base_experts) {
        return Err(SurgeonError::ConfigMismatch(format!(
            "auxiliary tensor {key:?} leading axis {:?} does not match base_experts={base_experts}",
            info.shape
        )));
    }
    let edit = match info.shape.len() {
        1 => TensorEdit::AppendVec1D {
            fill: RowFill::Zeros { added_rows: k_nz },
        },
        2 => TensorEdit::AppendRows2D {
            fill: RowFill::Zeros { added_rows: k_nz },
        },
        3 => TensorEdit::append_experts_zeros(k_nz),
        _ => {
            return Err(SurgeonError::UnexpectedRank {
                name: key.to_owned(),
                expected_rank: 3,
                actual: info.shape.clone(),
            });
        }
    };
    patch_plan.insert_edit(key.to_owned(), edit)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_active_layer(
    patch_plan: &mut CheckpointPatchPlan,
    headers: &BTreeMap<String, TensorInfo>,
    lkeys: ResolvedLayerKeys,
    expert_dtype: Dtype,
    packing: GateUpPacking,
    base_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    k_nz: NonZeroUsize,
    dead_router_bias: f32,
    layer_spec: InklingLayerExpertSpec,
) -> Result<(), SurgeonError> {
    let k_append = k_nz.get();
    let k_active = layer_spec.router_biases.len();
    if k_active == 0 || k_active > k_append {
        return Err(SurgeonError::ConfigMismatch(format!(
            "layer {} router_biases length ({k_active}) must lie in 1..={k_append}",
            layer_spec.layer_index
        )));
    }
    if layer_spec.router_rows.len() != k_active * hidden_size {
        return Err(SurgeonError::BufferLengthMismatch {
            name: lkeys.router_weight,
            expected: k_active * hidden_size,
            actual: layer_spec.router_rows.len(),
        });
    }
    check_finite_slice(
        &lkeys.router_weight,
        &layer_spec.router_rows,
        hidden_size,
        base_experts,
    )?;
    check_finite_slice(&lkeys.router_bias, &layer_spec.router_biases, 1, base_experts)?;

    let active_slices = match &layer_spec.payload {
        InklingExpertPayload::SingleSlotPerExpert {
            w_gate,
            w_up,
            w_down_cols,
        } => {
            let expected_len = k_active * hidden_size;
            for (label, buf) in [
                (&lkeys.gu_data, w_gate),
                (&lkeys.gu_data, w_up),
                (&lkeys.dn_data, w_down_cols),
            ] {
                if buf.len() != expected_len {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: label.clone(),
                        expected: expected_len,
                        actual: buf.len(),
                    });
                }
            }
            check_finite_slice(&lkeys.gu_data, w_gate, hidden_size, base_experts * 2 * moe_inter)?;
            check_finite_slice(&lkeys.gu_data, w_up, hidden_size, base_experts * 2 * moe_inter)?;
            check_finite_slice(&lkeys.dn_data, w_down_cols, k_active, base_experts * hidden_size)?;
            1usize
        }
        InklingExpertPayload::MultiSlicePerExpert {
            active_slices,
            w_gate,
            w_up,
            w_down,
        } => {
            let s = active_slices.get();
            if s > moe_inter {
                return Err(SurgeonError::ConfigMismatch(format!(
                    "layer {} active_slices ({s}) exceeds moe_intermediate_size ({moe_inter})",
                    layer_spec.layer_index
                )));
            }
            let expected_len = k_active * s * hidden_size;
            for (label, buf) in [
                (&lkeys.gu_data, w_gate),
                (&lkeys.gu_data, w_up),
                (&lkeys.dn_data, w_down),
            ] {
                if buf.len() != expected_len {
                    return Err(SurgeonError::BufferLengthMismatch {
                        name: label.clone(),
                        expected: expected_len,
                        actual: buf.len(),
                    });
                }
            }
            check_finite_slice(&lkeys.gu_data, w_gate, hidden_size, base_experts * 2 * moe_inter)?;
            check_finite_slice(&lkeys.gu_data, w_up, hidden_size, base_experts * 2 * moe_inter)?;
            check_finite_slice(&lkeys.dn_data, w_down, s, base_experts * hidden_size)?;
            s
        }
    };

    // Pad router rows and biases up to `k_append` when `k_active < k_append`.
    let mut router_rows = layer_spec.router_rows;
    if k_active < k_append {
        router_rows.resize(k_append * hidden_size, 0.0);
    }
    let mut router_biases = layer_spec.router_biases;
    if k_active < k_append {
        router_biases.resize(k_append, dead_router_bias);
    }

    patch_plan.insert_edit(
        lkeys.router_weight,
        TensorEdit::AppendRows2D {
            fill: RowFill::Values {
                added_rows: k_nz,
                data: router_rows,
            },
        },
    )?;
    patch_plan.insert_edit(
        lkeys.router_bias,
        TensorEdit::AppendVec1D {
            fill: RowFill::Values {
                added_rows: k_nz,
                data: router_biases,
            },
        },
    )?;

    let resolved_packing = packing.resolve(&lkeys.gu_data);
    let elem_bytes = expert_dtype.bitsize() / 8;
    let is_mxfp8 = expert_dtype == Dtype::F8_E4M3;

    let gu_total_elems = k_append * (2 * moe_inter) * hidden_size;
    let dn_total_elems = k_append * hidden_size * moe_inter;
    let mut gu_bytes = Vec::with_capacity(gu_total_elems * elem_bytes);
    let mut dn_bytes = Vec::with_capacity(dn_total_elems * elem_bytes);
    let mut gu_scales = if is_mxfp8 {
        Vec::with_capacity(gu_total_elems / MXFP8_BLOCK_SIZE)
    } else {
        Vec::new()
    };
    let mut dn_scales = if is_mxfp8 {
        Vec::with_capacity(dn_total_elems / MXFP8_BLOCK_SIZE)
    } else {
        Vec::new()
    };

    // Single reusable row scratch buffer (`<= max(hidden_size, moe_inter)` floats, ~9 KiB).
    let mut dn_row_scratch = vec![0.0_f32; moe_inter];
    let zero_gu_row_bytes = hidden_size * elem_bytes;
    let zero_gu_row_scales = hidden_size / MXFP8_BLOCK_SIZE;

    for e_idx in 0..k_append {
        if e_idx >= k_active {
            // Dead-padded trailing expert on target layer.
            gu_bytes.resize(gu_bytes.len() + (2 * moe_inter) * zero_gu_row_bytes, 0u8);
            dn_bytes.resize(dn_bytes.len() + hidden_size * moe_inter * elem_bytes, 0u8);
            if is_mxfp8 {
                gu_scales.resize(
                    gu_scales.len() + (2 * moe_inter) * zero_gu_row_scales,
                    MXFP8_NEUTRAL_SCALE_E8M0,
                );
                dn_scales.resize(
                    dn_scales.len() + hidden_size * (moe_inter / MXFP8_BLOCK_SIZE),
                    MXFP8_NEUTRAL_SCALE_E8M0,
                );
            }
            continue;
        }

        // Encode `gate_up_proj[e_idx]` (`[2 * moe_inter, hidden_size]`) row-by-row.
        for row_in_gu in 0..(2 * moe_inter) {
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

            if slice_idx >= active_slices {
                gu_bytes.resize(gu_bytes.len() + zero_gu_row_bytes, 0u8);
                if is_mxfp8 {
                    gu_scales.resize(gu_scales.len() + zero_gu_row_scales, MXFP8_NEUTRAL_SCALE_E8M0);
                }
                continue;
            }

            let src_row = match &layer_spec.payload {
                InklingExpertPayload::SingleSlotPerExpert { w_gate, w_up, .. } => {
                    let src = if is_up { w_up } else { w_gate };
                    &src[e_idx * hidden_size..(e_idx + 1) * hidden_size]
                }
                InklingExpertPayload::MultiSlicePerExpert { w_gate, w_up, .. } => {
                    let src = if is_up { w_up } else { w_gate };
                    let start = (e_idx * active_slices + slice_idx) * hidden_size;
                    &src[start..start + hidden_size]
                }
            };

            if is_mxfp8 {
                quantize_mxfp8_1x32_into(src_row, &lkeys.gu_data, &mut gu_bytes, &mut gu_scales)?;
            } else {
                encode_dense_row_into(
                    &lkeys.gu_data,
                    expert_dtype,
                    src_row,
                    (base_experts + e_idx) * (2 * moe_inter) + row_in_gu,
                    &mut gu_bytes,
                )?;
            }
        }

        // Encode `down_proj[e_idx]` (`[hidden_size, moe_inter]`) row-by-row.
        dn_row_scratch.fill(0.0);
        for r in 0..hidden_size {
            match &layer_spec.payload {
                InklingExpertPayload::SingleSlotPerExpert { w_down_cols, .. } => {
                    dn_row_scratch[0] = w_down_cols[r * k_active + e_idx];
                }
                InklingExpertPayload::MultiSlicePerExpert { w_down, .. } => {
                    let start = (e_idx * hidden_size + r) * active_slices;
                    dn_row_scratch[..active_slices].copy_from_slice(&w_down[start..start + active_slices]);
                }
            }
            if is_mxfp8 {
                quantize_mxfp8_1x32_into(&dn_row_scratch, &lkeys.dn_data, &mut dn_bytes, &mut dn_scales)?;
            } else {
                encode_dense_row_into(
                    &lkeys.dn_data,
                    expert_dtype,
                    &dn_row_scratch,
                    (base_experts + e_idx) * hidden_size + r,
                    &mut dn_bytes,
                )?;
            }
        }
    }

    patch_plan.insert_edit(
        lkeys.gu_data,
        TensorEdit::AppendExperts3D {
            fill: RawSliceFill::Bytes {
                added_experts: k_nz,
                data_bytes: gu_bytes,
            },
        },
    )?;
    patch_plan.insert_edit(
        lkeys.dn_data,
        TensorEdit::AppendExperts3D {
            fill: RawSliceFill::Bytes {
                added_experts: k_nz,
                data_bytes: dn_bytes,
            },
        },
    )?;

    if is_mxfp8 {
        patch_plan.insert_edit(
            lkeys.gu_scale.expect("validated MXFP8 gu_scale"),
            TensorEdit::AppendExperts3D {
                fill: RawSliceFill::Bytes {
                    added_experts: k_nz,
                    data_bytes: gu_scales,
                },
            },
        )?;
        patch_plan.insert_edit(
            lkeys.dn_scale.expect("validated MXFP8 dn_scale"),
            TensorEdit::AppendExperts3D {
                fill: RawSliceFill::Bytes {
                    added_experts: k_nz,
                    data_bytes: dn_scales,
                },
            },
        )?;
    }

    for aux in lkeys.per_expert_aux {
        widen_aux_zero(patch_plan, headers, &aux, base_experts, k_nz)?;
    }

    Ok(())
}
