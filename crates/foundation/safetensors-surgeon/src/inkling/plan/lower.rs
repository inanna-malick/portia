use super::*;

pub(super) fn lower_inkling_plan(
    spec: InklingMoEWidenPlan,
    checkpoint_dir: &Path,
) -> Result<CheckpointPatchPlan, SurgeonError> {
    if spec.hidden_size == 0 {
        return Err(SurgeonError::ConfigMismatch(
            "InklingMoEWidenPlan hidden_size must be positive".into(),
        ));
    }
    let has_l23_attn = spec.l23_attention_patch.as_ref().is_some_and(|p| !p.is_empty());
    if spec.added_experts == 0 && spec.vocab_patches.is_empty() && !has_l23_attn {
        return Err(SurgeonError::ConfigMismatch(
            "InklingMoEWidenPlan must specify added_experts > 0, non-empty vocab_patches, or l23_attention_patch".into(),
        ));
    }
    if spec.added_experts == 0 && !spec.target_layers.is_empty() {
        return Err(SurgeonError::ConfigMismatch(
            "target_layers provided while added_experts == 0".into(),
        ));
    }
    if spec.added_experts > 0 && !spec.dead_router_bias.is_finite() {
        return Err(SurgeonError::ConfigMismatch(
            "dead_router_bias must be finite".into(),
        ));
    }

    let headers = load_checkpoint_headers(checkpoint_dir)?;
    let layout = match spec.layout {
        Some(explicit) => explicit,
        None => detect_inkling_key_layout(headers.keys().map(String::as_str))?,
    };

    let mut patch_plan = CheckpointPatchPlan {
        output_strategy: spec.output_strategy,
        ..CheckpointPatchPlan::default()
    };

    // 1. Lower untied vocabulary row replacements (`embed` and optional `unembed` / `lm_head`).
    if !spec.vocab_patches.is_empty() {
        let (embed_key, unembed_key) = layout.vocab_keys();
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
    if let Some(attn_patch) = spec.l23_attention_patch {
        if !attn_patch.is_empty() {
            lower_l23_attention_geodesic_patch(
                &mut patch_plan,
                &headers,
                layout.layer_prefix(),
                spec.hidden_size,
                attn_patch,
            )?;
        }
    }

    // 2. Lower uniform 3D MoE widening (`E -> E + K`) across all discovered MoE layers.
    let Some(k_nz) = NonZeroUsize::new(spec.added_experts) else {
        return Ok(patch_plan);
    };
    let k_append = k_nz.get();
    if spec.target_layers.is_empty() {
        return Err(SurgeonError::ConfigMismatch(
            "InklingMoEWidenPlan with added_experts > 0 requires at least one target layer".into(),
        ));
    }

    let layer_prefix = layout.layer_prefix();
    let present_layers = discover_present_moe_layers(&headers, layer_prefix);
    if present_layers.is_empty() {
        return Err(SurgeonError::ConfigMismatch(format!(
            "no MoE layers discovered under prefix {layer_prefix:?}"
        )));
    }

    let first_rw_key = format!("{layer_prefix}.{}.mlp.gate.weight", present_layers[0]);
    let first_rw_info = &headers[&first_rw_key];
    let [base_experts, rw_cols] = first_rw_info.shape.as_slice() else {
        return Err(SurgeonError::NotMatrix2D {
            name: first_rw_key,
            actual: first_rw_info.shape.clone(),
        });
    };
    let base_experts = *base_experts;
    if base_experts == 0 {
        return Err(SurgeonError::ConfigMismatch(
            "checkpoint base num_local_experts must be positive".into(),
        ));
    }
    if *rw_cols != spec.hidden_size {
        return Err(SurgeonError::DimensionMismatch {
            name: first_rw_key,
            expected: (base_experts, spec.hidden_size),
            actual: (base_experts, *rw_cols),
        });
    }
    let new_experts = base_experts
        .checked_add(k_append)
        .ok_or_else(|| SurgeonError::SafetensorsFormat {
            path: checkpoint_dir.to_owned(),
            message: "num_local_experts overflow".into(),
        })?;

    let present_set: BTreeSet<usize> = present_layers.iter().copied().collect();
    let mut specs_by_layer = BTreeMap::new();
    for layer_spec in spec.target_layers {
        if !present_set.contains(&layer_spec.layer_index) {
            return Err(SurgeonError::ConfigMismatch(format!(
                "target MoE layer {} missing from checkpoint layers {:?}",
                layer_spec.layer_index, present_layers
            )));
        }
        let dup_key = format!("{layer_prefix}.{}.mlp.gate.weight", layer_spec.layer_index);
        if specs_by_layer
            .insert(layer_spec.layer_index, layer_spec)
            .is_some()
        {
            return Err(SurgeonError::DuplicateTensorTarget { name: dup_key });
        }
    }

    if spec.update_config_num_experts {
        patch_plan.config_num_experts = Some(ConfigNumExpertsUpdate {
            expected_old_experts: base_experts,
            new_experts,
        });
    }

    for layer_idx in present_layers {
        let lkeys = resolve_layer_keys(&headers, layer_prefix, layer_idx, base_experts)?;
        let rw_info = &headers[&lkeys.router_weight];
        if rw_info.shape.as_slice() != [base_experts, spec.hidden_size] {
            let [r, c] = rw_info.shape.as_slice() else {
                return Err(SurgeonError::NotMatrix2D {
                    name: lkeys.router_weight,
                    actual: rw_info.shape.clone(),
                });
            };
            return Err(SurgeonError::DimensionMismatch {
                name: lkeys.router_weight,
                expected: (base_experts, spec.hidden_size),
                actual: (*r, *c),
            });
        }
        let rb_info = &headers[&lkeys.router_bias];
        if rb_info.shape.as_slice() != [base_experts] {
            return Err(SurgeonError::UnexpectedRank {
                name: lkeys.router_bias,
                expected_rank: 1,
                actual: rb_info.shape.clone(),
            });
        }

        let gu_info = &headers[&lkeys.gu_data];
        let dn_info = &headers[&lkeys.dn_data];
        let [gu_e, gu_d1, gu_d2] = gu_info.shape.as_slice() else {
            return Err(SurgeonError::UnexpectedRank {
                name: lkeys.gu_data,
                expected_rank: 3,
                actual: gu_info.shape.clone(),
            });
        };
        let [dn_e, dn_d1, dn_d2] = dn_info.shape.as_slice() else {
            return Err(SurgeonError::UnexpectedRank {
                name: lkeys.dn_data,
                expected_rank: 3,
                actual: dn_info.shape.clone(),
            });
        };
        if *gu_e != base_experts || *dn_e != base_experts {
            return Err(SurgeonError::ConfigMismatch(format!(
                "layer {layer_idx} expert axis mismatch: expected {base_experts}, got ({gu_e}, {dn_e})"
            )));
        }

        match gu_info.dtype {
            Dtype::U8 => {
                // Packed NVFP4 layer (e.g. layers.0..19): only dead-expert zero padding is valid.
                if dn_info.dtype != Dtype::U8 {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: lkeys.dn_data,
                        dtype: dn_info.dtype,
                    });
                }
                if specs_by_layer.contains_key(&layer_idx) {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} stores packed U8 NVFP4 weights; target MXFP8 or BF16/F16/F32 layers instead"
                    )));
                }
                patch_plan
                    .expected_shapes
                    .insert(lkeys.router_weight.clone(), (base_experts, spec.hidden_size));
                patch_plan.insert_edit(
                    lkeys.router_weight,
                    TensorEdit::AppendRows2D {
                        fill: RowFill::Zeros { added_rows: k_nz },
                    },
                )?;
                patch_plan.insert_edit(
                    lkeys.router_bias,
                    TensorEdit::AppendVec1D {
                        fill: RowFill::Values {
                            added_rows: k_nz,
                            data: vec![spec.dead_router_bias; k_append],
                        },
                    },
                )?;
                patch_plan.insert_edit(lkeys.gu_data, TensorEdit::append_experts_zeros(k_nz))?;
                patch_plan.insert_edit(lkeys.dn_data, TensorEdit::append_experts_zeros(k_nz))?;
                if let Some(gu_sc) = lkeys.gu_scale {
                    widen_aux_zero(&mut patch_plan, &headers, &gu_sc, base_experts, k_nz)?;
                }
                if let Some(dn_sc) = lkeys.dn_scale {
                    widen_aux_zero(&mut patch_plan, &headers, &dn_sc, base_experts, k_nz)?;
                }
                for aux in lkeys.per_expert_aux {
                    widen_aux_zero(&mut patch_plan, &headers, &aux, base_experts, k_nz)?;
                }
            }
            Dtype::F8_E4M3 | Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                if dn_info.dtype != gu_info.dtype {
                    return Err(SurgeonError::UnsupportedDtype {
                        name: lkeys.dn_data,
                        dtype: dn_info.dtype,
                    });
                }
                let moe_inter = *dn_d2;
                if moe_inter == 0 {
                    return Err(SurgeonError::ConfigMismatch(format!(
                        "layer {layer_idx} moe_intermediate_size must be positive"
                    )));
                }
                if let Some(expected_inter) = spec.expected_moe_intermediate_size {
                    if moe_inter != expected_inter {
                        return Err(SurgeonError::DimensionMismatch {
                            name: lkeys.dn_data,
                            expected: (spec.hidden_size, expected_inter),
                            actual: (*dn_d1, moe_inter),
                        });
                    }
                }
                if *dn_d1 != spec.hidden_size {
                    return Err(SurgeonError::DimensionMismatch {
                        name: lkeys.dn_data,
                        expected: (spec.hidden_size, moe_inter),
                        actual: (*dn_d1, moe_inter),
                    });
                }
                if (*gu_d1, *gu_d2) != (2 * moe_inter, spec.hidden_size) {
                    return Err(SurgeonError::DimensionMismatch {
                        name: lkeys.gu_data,
                        expected: (2 * moe_inter, spec.hidden_size),
                        actual: (*gu_d1, *gu_d2),
                    });
                }

                let is_mxfp8 = gu_info.dtype == Dtype::F8_E4M3;
                if is_mxfp8 {
                    if !spec.hidden_size.is_multiple_of(MXFP8_BLOCK_SIZE)
                        || !moe_inter.is_multiple_of(MXFP8_BLOCK_SIZE)
                    {
                        return Err(SurgeonError::ConfigMismatch(format!(
                            "MXFP8 layer {layer_idx} requires hidden_size ({}) and moe_inter ({moe_inter}) divisible by {MXFP8_BLOCK_SIZE}",
                            spec.hidden_size
                        )));
                    }
                    let Some(gu_sc_key) = &lkeys.gu_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{}_scale", lkeys.gu_data),
                        });
                    };
                    let Some(dn_sc_key) = &lkeys.dn_scale else {
                        return Err(SurgeonError::MissingTensor {
                            name: format!("{}_scale", lkeys.dn_data),
                        });
                    };
                    validate_mxfp8_scale_header(
                        gu_sc_key,
                        &headers[gu_sc_key],
                        base_experts,
                        2 * moe_inter,
                        spec.hidden_size / MXFP8_BLOCK_SIZE,
                    )?;
                    validate_mxfp8_scale_header(
                        dn_sc_key,
                        &headers[dn_sc_key],
                        base_experts,
                        spec.hidden_size,
                        moe_inter / MXFP8_BLOCK_SIZE,
                    )?;
                }

                patch_plan
                    .expected_shapes
                    .insert(lkeys.router_weight.clone(), (base_experts, spec.hidden_size));

                if let Some(layer_spec) = specs_by_layer.remove(&layer_idx) {
                    lower_active_layer(
                        &mut patch_plan,
                        &headers,
                        lkeys,
                        gu_info.dtype,
                        spec.gate_up_packing,
                        base_experts,
                        spec.hidden_size,
                        moe_inter,
                        k_nz,
                        spec.dead_router_bias,
                        layer_spec,
                    )?;
                } else {
                    patch_plan.insert_edit(
                        lkeys.router_weight,
                        TensorEdit::AppendRows2D {
                            fill: RowFill::Zeros { added_rows: k_nz },
                        },
                    )?;
                    patch_plan.insert_edit(
                        lkeys.router_bias,
                        TensorEdit::AppendVec1D {
                            fill: RowFill::Values {
                                added_rows: k_nz,
                                data: vec![spec.dead_router_bias; k_append],
                            },
                        },
                    )?;
                    patch_plan.insert_edit(lkeys.gu_data, TensorEdit::append_experts_zeros(k_nz))?;
                    patch_plan.insert_edit(lkeys.dn_data, TensorEdit::append_experts_zeros(k_nz))?;
                    if is_mxfp8 {
                        patch_plan.insert_edit(
                            lkeys.gu_scale.expect("validated MXFP8 gu_scale"),
                            TensorEdit::append_experts_repeated_byte(k_nz, MXFP8_NEUTRAL_SCALE_E8M0),
                        )?;
                        patch_plan.insert_edit(
                            lkeys.dn_scale.expect("validated MXFP8 dn_scale"),
                            TensorEdit::append_experts_repeated_byte(k_nz, MXFP8_NEUTRAL_SCALE_E8M0),
                        )?;
                    }
                    for aux in lkeys.per_expert_aux {
                        widen_aux_zero(&mut patch_plan, &headers, &aux, base_experts, k_nz)?;
                    }
                }
            }
            other => {
                return Err(SurgeonError::UnsupportedDtype {
                    name: lkeys.gu_data,
                    dtype: other,
                });
            }
        }
    }

    Ok(patch_plan)
}
