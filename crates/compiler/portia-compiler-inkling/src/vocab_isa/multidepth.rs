use super::*;

/// Multi-depth (`Turn 1 / 4 / 7+ / >= 8,192` depth-bucketed within-group covariance) Fisher ISA compiler
/// projecting all `embed_row`s onto $S^{d-1}(\sqrt{d})$ (with `tint_alpha = 0.60`, common `{200049, 200057}`
/// donor orthogonal complement projection, and cross-channel 2-pass QR) and all `unembed_row`s onto $S^{d-1}(1.0)$.
///
/// Input embedding rows keep the [`ExoWireProfile::LegacyJson`] donors (`200_049` on the `11` JSON
/// opcodes). Use [`compile_exo_isa_vocab_patches_multidepth_for_profile`] to select a donor set per
/// wire profile.
#[allow(clippy::too_many_arguments)]
pub fn compile_exo_isa_vocab_patches_multidepth<E, U>(
    embed_weight: &E,
    unembed_weight: &U,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: Option<&BTreeMap<ExoChannel, StateMatrix>>,
    h_bg: Option<&StateMatrix>,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: Option<&MultiDepthVocabMetadata>,
    options: &VocabIsaCompileOptions,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError>
where
    E: VocabRowSource + ?Sized,
    U: VocabRowSource + ?Sized,
{
    compile_exo_isa_vocab_patches_multidepth_for_profile(
        embed_weight,
        unembed_weight,
        tint_ids_by_channel,
        tint_ids_by_role,
        h_pos_by_channel,
        h_bg,
        norm_weight,
        embed_norm_weight,
        carrier_states,
        multidepth,
        options,
        ExoWireProfile::LegacyJson,
    )
}

/// Wire-profile aware multi-depth ISA compiler.
///
/// `profile` selects the input `embed.weight` donor through
/// [`ExoChannel::embed_donor_token_id_for_profile`]: [`ExoWireProfile::LegacyJson`] keeps `200_049`
/// `TOK_INVOKE_TOOL_JSON` on the `11` JSON opcodes, while [`ExoWireProfile::NativeSympathetic`] draws
/// every one of the `13` channels from `200_057` `TOK_INVOKE_TOOL_TEXT` because the native coding
/// toolset emits plain-text / CLI / patch / fold syntax instead of JSON objects. Untied `unembed`
/// donors stay on [`ExoChannel::unembed_donor_token_id`].
#[allow(clippy::too_many_arguments)]
pub fn compile_exo_isa_vocab_patches_multidepth_for_profile<E, U>(
    embed_weight: &E,
    unembed_weight: &U,
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    tint_ids_by_role: &BTreeMap<ExoRoleEnvelope, Vec<u32>>,
    h_pos_by_channel: Option<&BTreeMap<ExoChannel, StateMatrix>>,
    h_bg: Option<&StateMatrix>,
    norm_weight: Option<&[f64]>,
    embed_norm_weight: Option<&[f64]>,
    carrier_states: Option<&StateMatrix>,
    multidepth: Option<&MultiDepthVocabMetadata>,
    options: &VocabIsaCompileOptions,
    profile: ExoWireProfile,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError>
where
    E: VocabRowSource + ?Sized,
    U: VocabRowSource + ?Sized,
{
    let d = embed_weight.hidden_dim();
    if unembed_weight.hidden_dim() != d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_exo_isa_vocab_patches::hidden_dim",
            expected: d,
            actual: unembed_weight.hidden_dim(),
        });
    }
    if !options.target_logit_delta.is_finite()
        || options.target_logit_delta <= 0.0
        || (h_pos_by_channel.is_some() && h_bg.is_none())
    {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_exo_isa_vocab_patches",
            reason:
                "target_logit_delta must be > 0 and h_bg is required when h_pos_by_channel is Some"
                    .to_string(),
        });
    }
    if !options.logit_softcap.is_finite() || options.logit_softcap <= 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_exo_isa_vocab_patches",
            reason: format!(
                "logit_softcap ({}) must be finite and > 0",
                options.logit_softcap
            ),
        });
    }
    if !options.depth_penalty.is_finite() || options.depth_penalty < 0.0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "compile_exo_isa_vocab_patches",
            reason: format!(
                "depth_penalty ({}) must be finite and >= 0",
                options.depth_penalty
            ),
        });
    }

    let unpadded_v = unembed_weight
        .vocab_bound()
        .min(INKLING_UNPADDED_VOCAB_SIZE);
    if embed_weight.vocab_bound() < unpadded_v {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "compile_exo_isa_vocab_patches::embed_rows",
            expected: unpadded_v,
            actual: embed_weight.vocab_bound(),
        });
    }

    let bounds = verify_exo_isa_in_bounds_with_limit(unpadded_v as u32)?;
    let target_channels: Vec<ExoChannel> = if options.patch_native_text_unembed {
        ExoChannel::ALL.to_vec()
    } else {
        bounds.cloned_channels.clone()
    };

    let mut patches = channel_embed_patches_for_profile(
        embed_weight,
        &target_channels,
        tint_ids_by_channel,
        embed_norm_weight,
        unpadded_v,
        options,
        profile,
    )?;
    let mut donor_groups: BTreeMap<u32, Vec<ExoChannel>> = BTreeMap::new();
    for &ch in &target_channels {
        donor_groups
            .entry(ch.unembed_donor_token_id())
            .or_default()
            .push(ch);
    }

    let get_unembed_row = |tid: u32, ctx: &'static str| -> Result<&[f64], InklingCompilerError> {
        if (tid as usize) >= unpadded_v {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("{ctx}: token_id={tid} >= unpadded_v={unpadded_v}"),
            });
        }
        unembed_weight
            .get_row(tid)
            .ok_or_else(|| InklingCompilerError::VocabBounds {
                reason: format!("{ctx}: missing unembed row token_id={tid}"),
            })
    };

    let mut common_unembed_donors = Vec::with_capacity(donor_groups.len());
    for &did in donor_groups.keys() {
        common_unembed_donors.push(get_unembed_row(did, "common_unembed_donors")?.to_vec());
    }

    let mut tint_unembed_means: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    for (&ch, tids) in tint_ids_by_channel {
        if !tids.is_empty() && tids.iter().all(|&t| (t as usize) < unpadded_v) {
            let mut mean_u = vec![0.0_f64; d];
            let mut valid_cnt = 0usize;
            for &t in tids {
                if let Some(r) = unembed_weight.get_row(t) {
                    for j in 0..d {
                        mean_u[j] += r[j];
                    }
                    valid_cnt += 1;
                }
            }
            if valid_cnt > 0 {
                let inv_k = 1.0 / (valid_cnt as f64);
                for v in &mut mean_u {
                    *v *= inv_k;
                }
                let orth_u =
                    project_orthogonal_two_pass(&mean_u, &common_unembed_donors, &[], 1e-12)?;
                tint_unembed_means.insert(
                    ch,
                    if l2_norm(&orth_u) > 1e-12 {
                        orth_u
                    } else {
                        mean_u
                    },
                );
            }
        }
    }

    let mut unembed_rows: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
    if let Some(h_pos_map) = h_pos_by_channel {
        unembed_rows = calibrate_unembed_rows(
            unembed_weight,
            unpadded_v,
            d,
            &target_channels,
            &donor_groups,
            &tint_unembed_means,
            get_unembed_row,
            h_pos_map,
            h_bg,
            norm_weight,
            carrier_states,
            multidepth,
            options,
        )?;
    } else {
        let mut cold_qr_bank: Vec<Vec<f64>> = Vec::with_capacity(target_channels.len());
        for &ch in &target_channels {
            let u_donor = get_unembed_row(ch.unembed_donor_token_id(), "cold_donor")?;
            let u_norm = l2_norm(u_donor);
            if u_norm <= 1e-12 {
                return Err(InklingCompilerError::DegenerateReadout {
                    context: "compile_exo_isa_vocab_patches::cold",
                    reason: format!("zero donor unembed row at {}", ch.unembed_donor_token_id()),
                });
            }
            let Some(self_t) = tint_unembed_means.get(&ch) else {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "compile_exo_isa_vocab_patches::cold",
                    reason: format!("missing tint_unembed_means for {ch}"),
                });
            };
            let others: Vec<&Vec<f64>> = tint_unembed_means
                .iter()
                .filter(|(&k, _)| k != ch)
                .map(|(_, v)| v)
                .collect();
            let contrast: Vec<f64> = if others.is_empty() {
                self_t.clone()
            } else {
                let inv_o = 1.0 / (others.len() as f64);
                (0..d)
                    .map(|j| self_t[j] - others.iter().map(|o| o[j]).sum::<f64>() * inv_o)
                    .collect()
            };
            let qr_c = two_pass_gs_against_orthonormal(&contrast, &cold_qr_bank);
            let c_unit_vec = if l2_norm(&qr_c) > 1e-9 {
                let q = normalize_unit_vec(&qr_c).expect("norm > 1e-9");
                cold_qr_bank.push(q.clone());
                Some(q)
            } else {
                normalize_unit_vec(&contrast)
            };
            let mix: Vec<f64> = (0..d)
                .map(|j| {
                    let c_unit = c_unit_vec.as_ref().map_or(0.0, |q| q[j]);
                    (1.0 - options.tint_alpha) * (u_donor[j] / u_norm) + options.tint_alpha * c_unit
                })
                .collect();
            unembed_rows.insert(ch, project_unembed_to_unit_sphere(&mix)?);
        }

        if options.conserve_joint_mass || options.conserve_donor_mass {
            let src_opt = carrier_states.or(h_bg);
            let y_neut = if let Some(src) = src_opt {
                normalize_final_states(src, norm_weight, options.eps)?.mean_row()
            } else {
                let mut don_rows = Vec::with_capacity(donor_groups.len() * d);
                for &don_id in donor_groups.keys() {
                    don_rows.extend_from_slice(get_unembed_row(don_id, "cold_u_dons")?);
                }
                let dm = StateMatrix::try_new("cold_u_dons", donor_groups.len(), d, don_rows)?;
                normalize_final_states(&dm, norm_weight, options.eps)?.mean_row()
            };
            let yn_norm = l2_norm(&y_neut);
            if yn_norm > 1e-8 {
                let mu_hat: Vec<f64> = y_neut.iter().map(|&v| v / yn_norm).collect();
                let mut v_perp_by_ch: BTreeMap<ExoChannel, Vec<f64>> = BTreeMap::new();
                for &ch in &target_channels {
                    v_perp_by_ch.insert(
                        ch,
                        project_orth_unit_against_axis(&unembed_rows[&ch], &mu_hat),
                    );
                }
                if options.conserve_joint_mass {
                    let mut don_soft = Vec::with_capacity(donor_groups.len());
                    for &d_id in donor_groups.keys() {
                        let u_d = get_unembed_row(d_id, "cold_joint_donor")?;
                        don_soft.push(softcap_logit(dot_f64(&y_neut, u_d), options.logit_softcap));
                    }
                    let lse_don = logsumexp_f64(&don_soft);
                    let theta_0 = bisect_shared_carrier_theta0(
                        &y_neut,
                        &mu_hat,
                        yn_norm,
                        lse_don,
                        &target_channels,
                        &v_perp_by_ch,
                        None,
                        options.logit_softcap,
                    )?;
                    let (cos_t0, sin_t0) = (theta_0.cos(), theta_0.sin());
                    for &ch in &target_channels {
                        let vp = &v_perp_by_ch[&ch];
                        let spherical: Vec<f64> = (0..d)
                            .map(|j| cos_t0 * mu_hat[j] + sin_t0 * vp[j])
                            .collect();
                        unembed_rows.insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                    }
                } else {
                    for (&don_id, g_chs) in &donor_groups {
                        if g_chs.len() > 1 {
                            let u_d = get_unembed_row(don_id, "cold_group_donor")?;
                            let s_don = softcap_logit(dot_f64(&y_neut, u_d), options.logit_softcap);
                            let theta_g = bisect_shared_carrier_theta0(
                                &y_neut,
                                &mu_hat,
                                yn_norm,
                                s_don,
                                g_chs,
                                &v_perp_by_ch,
                                None,
                                options.logit_softcap,
                            )?;
                            let (cos_tg, sin_tg) = (theta_g.cos(), theta_g.sin());
                            for &ch in g_chs {
                                let vp = &v_perp_by_ch[&ch];
                                let spherical: Vec<f64> = (0..d)
                                    .map(|j| cos_tg * mu_hat[j] + sin_tg * vp[j])
                                    .collect();
                                unembed_rows
                                    .insert(ch, project_unembed_to_unit_sphere(&spherical)?);
                            }
                        }
                    }
                }
            }
        }
    }

    for (patch, ch) in patches.iter_mut().zip(target_channels) {
        patch.unembed_row = Some(to_sphere_polished_f32(
            &unembed_rows[&ch],
            1.0,
            "compile_exo_isa_vocab_patches::unembed_row",
        )?);
    }
    let role_patches = compile_role_envelope_vocab_patches(
        embed_weight,
        tint_ids_by_role,
        unpadded_v,
        embed_norm_weight,
        options.tint_alpha,
        options.eps,
    )?;
    patches.extend(role_patches);
    Ok(patches)
}

/// Untied input `embed.weight` rows for `target_channels` using the
/// [`ExoWireProfile::LegacyJson`] donors.
pub(crate) fn channel_embed_patches<E: VocabRowSource + ?Sized>(
    embed_weight: &E,
    target_channels: &[ExoChannel],
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    embed_norm_weight: Option<&[f64]>,
    unpadded_v: usize,
    options: &VocabIsaCompileOptions,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    channel_embed_patches_for_profile(
        embed_weight,
        target_channels,
        tint_ids_by_channel,
        embed_norm_weight,
        unpadded_v,
        options,
        ExoWireProfile::LegacyJson,
    )
}

/// Wire-profile aware untied input `embed.weight` rows for `target_channels`.
pub(crate) fn channel_embed_patches_for_profile<E: VocabRowSource + ?Sized>(
    embed_weight: &E,
    target_channels: &[ExoChannel],
    tint_ids_by_channel: &BTreeMap<ExoChannel, Vec<u32>>,
    embed_norm_weight: Option<&[f64]>,
    unpadded_v: usize,
    options: &VocabIsaCompileOptions,
    profile: ExoWireProfile,
) -> Result<Vec<WireVocabChannelPatchJson>, InklingCompilerError> {
    for &ch in target_channels {
        let Some(tids) = tint_ids_by_channel.get(&ch) else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "compile_exo_isa_vocab_patches",
                reason: format!("missing tint_ids_by_channel for {ch}"),
            });
        };
        if tids.is_empty() || tids.iter().any(|&t| (t as usize) >= unpadded_v) {
            return Err(InklingCompilerError::VocabBounds {
                reason: format!("invalid tint_ids_by_channel for {ch} (unpadded_v={unpadded_v})"),
            });
        }
    }

    let common_embed_donors = build_common_embed_donor_basis(
        embed_weight,
        &[TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT],
        embed_norm_weight,
        options.eps,
    )?;
    let mut cross_channel_qr_bank: Vec<Vec<f64>> = Vec::with_capacity(target_channels.len());
    let mut patches = Vec::with_capacity(target_channels.len());
    for &ch in target_channels {
        let e_row = if ch.original_unused_str().is_some() {
            compile_channel_embed_row_with_qr_bank(
                embed_weight,
                ch.embed_donor_token_id_for_profile(profile),
                &tint_ids_by_channel[&ch],
                options.tint_alpha,
                embed_norm_weight,
                options.eps,
                &common_embed_donors,
                &mut cross_channel_qr_bank,
            )?
            .0
        } else {
            let nat_e = embed_weight.get_row(ch.token_id()).ok_or_else(|| {
                InklingCompilerError::VocabBounds {
                    reason: format!("missing native channel embed row {}", ch.token_id()),
                }
            })?;
            project_embed_to_modula_sphere(nat_e)?
        };
        patches.push(WireVocabChannelPatchJson {
            label: format!("channel:{}", ch.as_str()),
            token_id: ch.token_id(),
            token_str: ch.token_str().to_string(),
            donor_token_id: ch.unembed_donor_token_id(),
            embed_row: to_sphere_polished_f32(
                &e_row,
                (embed_weight.hidden_dim() as f64).sqrt(),
                "compile_exo_isa_vocab_patches::embed_row",
            )?,
            unembed_row: None,
        });
    }

    Ok(patches)
}
