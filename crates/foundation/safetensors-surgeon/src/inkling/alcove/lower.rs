use super::*;

pub(super) fn lower_alcove_plan(
    spec: InklingAlcovePatchPlan,
    checkpoint_dir: &Path,
) -> Result<CheckpointPatchPlan, SurgeonError> {
    if spec.hidden_size == 0 {
        return Err(SurgeonError::ConfigMismatch(
            "InklingAlcovePatchPlan hidden_size must be positive".into(),
        ));
    }
    let has_l23_attn = spec.l23_attention_patch.as_ref().is_some_and(|p| !p.is_empty());
    if spec.alcoves.is_empty() && spec.vocab_patches.is_empty() && !has_l23_attn {
        return Err(SurgeonError::ConfigMismatch(
            "InklingAlcovePatchPlan must specify at least one alcove, vocab_patch, or l23_attention_patch"
                .into(),
        ));
    }

    let headers = load_checkpoint_headers(checkpoint_dir)?;
    let prefix = detect_key_prefix(spec.layout, headers.keys().map(String::as_str))?;

    let mut patch_plan = CheckpointPatchPlan {
        output_strategy: spec.output_strategy,
        config_intermediate_size: None,
        config_num_experts: None,
        ..CheckpointPatchPlan::default()
    };

    // 1. Lower zero-resize vocabulary row patches (enforcing Modula hypersphere norms when enabled).
    if !spec.vocab_patches.is_empty() {
        let Some((embed_key, unembed_key)) = prefix.vocab_keys() else {
            return Err(SurgeonError::ConfigMismatch(
                "bare `layers.*` partial checkpoint has no embed/unembed layout for vocab_patches".into(),
            ));
        };
        lower_vocab_patches(
            &mut patch_plan,
            &headers,
            embed_key,
            unembed_key,
            spec.hidden_size,
            spec.enforce_modula_vocab_norms,
            spec.vocab_patches,
        )?;
    }

    // 1b. Lower optional zero-widening L23 geodesic attention (`sink_proj` + `o_proj.gate_proj`) patch.
    let layer_prefix = prefix.layer_prefix();
    if let Some(attn_patch) = spec.l23_attention_patch {
        if !attn_patch.is_empty() {
            lower_l23_attention_geodesic_patch(
                &mut patch_plan,
                &headers,
                layer_prefix,
                spec.hidden_size,
                attn_patch,
            )?;
        }
    }

    if spec.alcoves.is_empty() {
        return Ok(patch_plan);
    }

    // 2. Group alcoves by layer, rejecting duplicate `(layer_index, expert_index)` targets.
    let mut seen_coords = BTreeSet::new();
    let mut by_layer: BTreeMap<usize, Vec<InklingDormantAlcoveSpec>> = BTreeMap::new();
    for alcove in spec.alcoves {
        if !seen_coords.insert((alcove.layer_index, alcove.expert_index)) {
            return Err(SurgeonError::DuplicateTensorTarget {
                name: format!(
                    "{layer_prefix}.{}.mlp.experts.{}",
                    alcove.layer_index, alcove.expert_index
                ),
            });
        }
        by_layer.entry(alcove.layer_index.get()).or_default().push(alcove);
    }

    let hidden_size = spec.hidden_size;
    for (layer_idx, alcoves) in by_layer {
        let resolved = resolve_alcove_layer(
            &headers,
            layer_prefix,
            layer_idx,
            alcoves[0].expert_index.as_usize(),
        )?;
        let base_experts = resolved.base_experts;
        if base_experts == 0 {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {layer_idx} base_experts must be > 0"
            )));
        }
        let rw_info = &headers[&resolved.router_weight];
        if rw_info.shape.as_slice() != [base_experts, hidden_size] {
            let [r, c] = rw_info.shape.as_slice() else {
                return Err(SurgeonError::NotMatrix2D {
                    name: resolved.router_weight,
                    actual: rw_info.shape.clone(),
                });
            };
            return Err(SurgeonError::DimensionMismatch {
                name: resolved.router_weight,
                expected: (base_experts, hidden_size),
                actual: (*r, *c),
            });
        }
        let rb_info = &headers[&resolved.router_bias];
        if rb_info.shape.as_slice() != [base_experts] {
            return Err(SurgeonError::UnexpectedRank {
                name: resolved.router_bias,
                expected_rank: 1,
                actual: rb_info.shape.clone(),
            });
        }

        let mut router_rows_by_idx = BTreeMap::new();
        let mut router_bias_by_idx = BTreeMap::new();
        for a in &alcoves {
            let e_idx = a.expert_index.as_usize();
            if e_idx >= base_experts {
                return Err(SurgeonError::RowIndexOutOfBounds {
                    name: resolved.router_weight.clone(),
                    row_index: e_idx,
                    num_rows: base_experts,
                });
            }
            if a.router_row.len() != hidden_size {
                return Err(SurgeonError::BufferLengthMismatch {
                    name: resolved.router_weight.clone(),
                    expected: hidden_size,
                    actual: a.router_row.len(),
                });
            }
            check_finite_slice(&resolved.router_weight, &a.router_row, hidden_size, e_idx)?;
            check_finite_slice(&resolved.router_bias, &[a.router_bias], 1, e_idx)?;
            router_rows_by_idx.insert(e_idx, a.router_row.clone());
            router_bias_by_idx.insert(e_idx, a.router_bias);
        }

        if let Some(gate) = spec.router_bias_gate {
            verify_layer_router_biases(
                checkpoint_dir,
                &resolved.router_bias,
                base_experts,
                &alcoves,
                gate,
            )?;
        }

        patch_plan
            .expected_shapes
            .insert(resolved.router_weight.clone(), (base_experts, hidden_size));
        patch_plan.insert_edit(
            resolved.router_weight,
            TensorEdit::ReplaceRows2D {
                append: None,
                rows_by_index: router_rows_by_idx,
            },
        )?;
        patch_plan.insert_edit(
            resolved.router_bias,
            TensorEdit::ReplaceVec1D {
                values_by_index: router_bias_by_idx,
            },
        )?;

        match resolved.expert_layout {
            AlcoveExpertLayout::Stacked3D {
                gu_data,
                gu_scale,
                dn_data,
                dn_scale,
                amax_gu,
                amax_dn,
            } => {
                let gu_info = &headers[&gu_data];
                let dn_info = &headers[&dn_data];
                if gu_info.dtype == Dtype::U8 || dn_info.dtype == Dtype::U8 {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} stores packed U8 NVFP4 weights; alcove surgery requires MXFP8 or BF16/F16/F32"
                    )));
                }
                if gu_info.dtype != dn_info.dtype {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: dn_data,
                        dtype: dn_info.dtype,
                    });
                }
                if !matches!(
                    gu_info.dtype,
                    Dtype::F8_E4M3 | Dtype::BF16 | Dtype::F16 | Dtype::F32
                ) {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: gu_data,
                        dtype: gu_info.dtype,
                    });
                }
                let [gu_e, gu_d1, gu_d2] = gu_info.shape.as_slice() else {
                    return Err(SurgeonError::UnexpectedRank {
                        name: gu_data,
                        expected_rank: 3,
                        actual: gu_info.shape.clone(),
                    });
                };
                let [dn_e, dn_d1, dn_d2] = dn_info.shape.as_slice() else {
                    return Err(SurgeonError::UnexpectedRank {
                        name: dn_data,
                        expected_rank: 3,
                        actual: dn_info.shape.clone(),
                    });
                };
                let moe_inter = *dn_d2;
                if *gu_e != base_experts || *dn_e != base_experts || moe_inter == 0 {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} invalid 3D expert dimensions ({gu_e}, {dn_e}, moe_inter={moe_inter})"
                    )));
                }
                if let Some(exp_inter) = spec.expected_moe_intermediate_size {
                    if moe_inter != exp_inter {
                        return Err(SurgeonError::DimensionMismatch {
                            name: dn_data,
                            expected: (hidden_size, exp_inter),
                            actual: (*dn_d1, moe_inter),
                        });
                    }
                }
                if *dn_d1 != hidden_size {
                    return Err(SurgeonError::DimensionMismatch {
                        name: dn_data,
                        expected: (hidden_size, moe_inter),
                        actual: (*dn_d1, moe_inter),
                    });
                }
                if (*gu_d1, *gu_d2) != (2 * moe_inter, hidden_size) {
                    return Err(SurgeonError::DimensionMismatch {
                        name: gu_data,
                        expected: (2 * moe_inter, hidden_size),
                        actual: (*gu_d1, *gu_d2),
                    });
                }
                let is_mxfp8 = gu_info.dtype == Dtype::F8_E4M3;
                if is_mxfp8 {
                    let Some(gu_sc_k) = &gu_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{gu_data}_scale"),
                        });
                    };
                    let Some(dn_sc_k) = &dn_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{dn_data}_scale"),
                        });
                    };
                    validate_mxfp8_scale_header(
                        gu_sc_k,
                        &headers[gu_sc_k],
                        base_experts,
                        2 * moe_inter,
                        hidden_size / MXFP8_BLOCK_SIZE,
                    )?;
                    validate_mxfp8_scale_header(
                        dn_sc_k,
                        &headers[dn_sc_k],
                        base_experts,
                        hidden_size,
                        moe_inter / MXFP8_BLOCK_SIZE,
                    )?;
                }

                let resolved_packing = spec.gate_up_packing.resolve(&gu_data);
                let mut gu_slices = BTreeMap::new();
                let mut dn_slices = BTreeMap::new();
                let mut gu_sc_slices = BTreeMap::new();
                let mut dn_sc_slices = BTreeMap::new();
                let mut amax_gu_map = BTreeMap::new();
                let mut amax_dn_map = BTreeMap::new();

                for a in &alcoves {
                    let ValidatedAlcoveSlices {
                        active_slices: active_s,
                        w_gate: wg,
                        w_up: wu,
                        w_down: wd,
                    } = validate_alcove_payload(a, hidden_size, moe_inter, &gu_data)?;
                    let (gu_b, gu_s, gu_max) = encode_2d_matrix_into(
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
                                ResolvedGateUpPacking::InterleavedPairs => {
                                    (row_in_gu % 2 == 1, row_in_gu / 2)
                                }
                            };
                            if slice_idx < active_s {
                                let src = if is_up { wu } else { wg };
                                let lo = slice_idx * hidden_size;
                                dst.copy_from_slice(&src[lo..lo + hidden_size]);
                            }
                        },
                        &gu_data,
                        gu_info.dtype,
                        a.expert_index.as_usize() * (2 * moe_inter),
                    )?;
                    let (dn_b, dn_s, dn_max) = encode_2d_matrix_into(
                        hidden_size,
                        moe_inter,
                        |r, dst| {
                            let lo = r * active_s;
                            dst[..active_s].copy_from_slice(&wd[lo..lo + active_s]);
                        },
                        &dn_data,
                        dn_info.dtype,
                        a.expert_index.as_usize() * hidden_size,
                    )?;
                    debug_assert!(
                        !is_mxfp8
                            || (gu_s.len() == (2 * moe_inter) * (hidden_size / MXFP8_BLOCK_SIZE)
                                && dn_s.len() == hidden_size * (moe_inter / MXFP8_BLOCK_SIZE))
                    );
                    let _ = MXFP8_NEUTRAL_SCALE_E8M0;
                    let e_idx = a.expert_index.as_usize();
                    gu_slices.insert(e_idx, gu_b);
                    dn_slices.insert(e_idx, dn_b);
                    if is_mxfp8 {
                        gu_sc_slices.insert(e_idx, gu_s);
                        dn_sc_slices.insert(e_idx, dn_s);
                    }
                    amax_gu_map.insert(e_idx, gu_max);
                    amax_dn_map.insert(e_idx, dn_max);
                }

                patch_plan.insert_edit(
                    gu_data,
                    TensorEdit::ReplaceExperts3D {
                        slices_by_index: gu_slices,
                    },
                )?;
                patch_plan.insert_edit(
                    dn_data,
                    TensorEdit::ReplaceExperts3D {
                        slices_by_index: dn_slices,
                    },
                )?;
                if is_mxfp8 {
                    patch_plan.insert_edit(
                        gu_scale.expect("validated MXFP8 gu_scale"),
                        TensorEdit::ReplaceExperts3D {
                            slices_by_index: gu_sc_slices,
                        },
                    )?;
                    patch_plan.insert_edit(
                        dn_scale.expect("validated MXFP8 dn_scale"),
                        TensorEdit::ReplaceExperts3D {
                            slices_by_index: dn_sc_slices,
                        },
                    )?;
                }
                if let Some(ag_key) = amax_gu {
                    patch_plan.insert_edit(
                        ag_key,
                        TensorEdit::ReplaceVec1D {
                            values_by_index: amax_gu_map,
                        },
                    )?;
                }
                if let Some(ad_key) = amax_dn {
                    patch_plan.insert_edit(
                        ad_key,
                        TensorEdit::ReplaceVec1D {
                            values_by_index: amax_dn_map,
                        },
                    )?;
                }
            }
            AlcoveExpertLayout::HfSplitFused2D { uses_blocks_suffix } => split_experts::lower_fused_experts(
                layer_prefix,
                layer_idx,
                hidden_size,
                spec.expected_moe_intermediate_size,
                &headers,
                &alcoves,
                &mut patch_plan,
                uses_blocks_suffix,
                spec.gate_up_packing,
            )?,
            AlcoveExpertLayout::HfSplitSeparate2D { uses_blocks_suffix } => {
                split_experts::lower_separate_experts(
                    layer_prefix,
                    layer_idx,
                    hidden_size,
                    spec.expected_moe_intermediate_size,
                    &headers,
                    &alcoves,
                    &mut patch_plan,
                    uses_blocks_suffix,
                )?
            }
        }
    }

    Ok(patch_plan)
}
