use super::*;

/// Publish a complete activation tensor by atomically replacing the destination file.
pub fn write_states_safetensors_atomic(
    states: &D1StatesTensors,
    dest: &Path,
) -> Result<(), InklingCompilerError> {
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| bundle_io_err(dest, e.to_string()))?;
    }
    let n_sites = states.site_visits.len();
    let d = states.hidden_size;
    let n_anchors = states.n_anchors;
    if d == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "write_states_safetensors_atomic",
            reason: "hidden_size must be >= 1".to_string(),
        });
    }
    let expected = n_anchors * n_sites * d;
    if states.mlp_in_bf16.len() != expected || states.resid_post_bf16.len() != expected {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "write_states_safetensors_atomic",
            expected,
            actual: states.mlp_in_bf16.len().min(states.resid_post_bf16.len()),
        });
    }

    let encode_bf16 = |vals: &[bf16], ctx: &'static str| -> Result<Vec<u8>, InklingCompilerError> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            if !v.to_f32().is_finite() {
                return Err(InklingCompilerError::NonFinite { context: ctx });
            }
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    };
    let mlp_bytes = encode_bf16(&states.mlp_in_bf16, "write_states::mlp_in")?;
    let res_bytes = encode_bf16(&states.resid_post_bf16, "write_states::resid_post")?;
    let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
    let mut sv_bytes = Vec::with_capacity(n_sites * 2);
    for &sv in &states.site_visits {
        if sv < 0 || sv >= max_visits {
            return Err(InklingCompilerError::InvalidSpec {
                context: "write_states_safetensors_atomic::site_visits",
                reason: format!("site_visits entry {sv} out of range 0..{max_visits}"),
            });
        }
        sv_bytes.extend_from_slice(&sv.to_le_bytes());
    }

    let eff_hf_mask = states.effective_h_final_present()?;
    let (hf_bytes_opt, hf_present_bytes_opt) = match (&states.h_final_bf16, eff_hf_mask) {
        (Some(hf), Some(mask)) => {
            if hf.len() != n_anchors * d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "write_states::h_final",
                    expected: n_anchors * d,
                    actual: hf.len(),
                });
            }
            let mut sanitized = hf.clone();
            for (r, &present) in mask.iter().enumerate() {
                if !present {
                    let s = r * d;
                    sanitized[s..s + d].fill(bf16::ZERO);
                }
            }
            let mask_bytes: Vec<u8> = mask.into_iter().map(u8::from).collect();
            (
                Some(encode_bf16(&sanitized, "write_states::h_final")?),
                Some(mask_bytes),
            )
        }
        _ => (None, None),
    };

    let (alpha_bytes_opt, alpha_present_bytes_opt, alpha_cols) = match (
        &states.final_input_alpha_bf16,
        states.final_input_alpha_cols,
    ) {
        (Some(alpha), cols) if cols >= 1 => {
            if alpha.len() != n_anchors * cols {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "write_states::final_input_alpha",
                    expected: n_anchors * cols,
                    actual: alpha.len(),
                });
            }
            let mask = match &states.final_input_alpha_present {
                Some(m) => {
                    if m.len() != n_anchors {
                        return Err(InklingCompilerError::DimensionMismatch {
                            context: "write_states::final_input_alpha_present",
                            expected: n_anchors,
                            actual: m.len(),
                        });
                    }
                    m.clone()
                }
                None => vec![true; n_anchors],
            };
            if mask.iter().any(|&b| b) {
                let mut sanitized = alpha.clone();
                for (r, &present) in mask.iter().enumerate() {
                    if !present {
                        let s = r * cols;
                        sanitized[s..s + cols].fill(bf16::ZERO);
                    }
                }
                let mask_bytes: Vec<u8> = mask.into_iter().map(u8::from).collect();
                (
                    Some(encode_bf16(&sanitized, "write_states::final_input_alpha")?),
                    Some(mask_bytes),
                    cols,
                )
            } else {
                (None, None, 0)
            }
        }
        _ => (None, None, 0),
    };

    let u_cap = states.captured_lm_head_token_ids.len();
    if states.captured_lm_head_rows_bf16.len() != u_cap * d {
        return Err(InklingCompilerError::DimensionMismatch {
            context: "write_states::d1_captured_lm_head_rows",
            expected: u_cap * d,
            actual: states.captured_lm_head_rows_bf16.len(),
        });
    }
    let (cap_ids_bytes_opt, cap_rows_bytes_opt) = if u_cap > 0 {
        let mut id_bytes = Vec::with_capacity(u_cap * 4);
        let mut prev_tid: Option<i32> = None;
        for &tid in &states.captured_lm_head_token_ids {
            if tid < 0 || prev_tid.is_some_and(|p| p >= tid) {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "write_states_safetensors_atomic::d1_captured_lm_head_token_ids",
                    reason: "d1_captured_lm_head_token_ids must be non-negative and strictly sorted"
                        .to_string(),
                });
            }
            prev_tid = Some(tid);
            id_bytes.extend_from_slice(&tid.to_le_bytes());
        }
        let row_bytes = encode_bf16(
            &states.captured_lm_head_rows_bf16,
            "write_states::d1_captured_lm_head_rows",
        )?;
        (Some(id_bytes), Some(row_bytes))
    } else {
        (None, None)
    };

    let mut meta = HashMap::new();
    for (k, v) in &states.extra_metadata {
        meta.insert(k.clone(), v.clone());
    }
    if meta.contains_key("site_visits") {
        let visits_json = serde_json::to_string(&states.site_visits)
            .map_err(|e| bundle_io_err(dest, e.to_string()))?;
        meta.insert("site_visits".to_string(), visits_json);
    }
    if meta.contains_key("visit_steps_json") {
        let visits_json = serde_json::to_string(&states.site_visits)
            .map_err(|e| bundle_io_err(dest, e.to_string()))?;
        meta.insert("visit_steps_json".to_string(), visits_json);
    }
    meta.insert(
        "schema_version".to_string(),
        D1_BUNDLE_SCHEMA_VERSION.to_string(),
    );
    meta.insert("n_anchors".to_string(), n_anchors.to_string());
    meta.insert("n_sites".to_string(), n_sites.to_string());
    meta.insert("hidden_size".to_string(), d.to_string());

    let mut views = vec![
        (
            "mlp_in",
            TensorView::new(Dtype::BF16, vec![n_anchors, n_sites, d], &mlp_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ),
        (
            "resid_post",
            TensorView::new(Dtype::BF16, vec![n_anchors, n_sites, d], &res_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ),
        (
            "site_visits",
            TensorView::new(Dtype::I16, vec![n_sites], &sv_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ),
    ];
    if let (Some(ref hf_bytes), Some(ref hf_mask_bytes)) = (&hf_bytes_opt, &hf_present_bytes_opt) {
        views.push((
            "h_final",
            TensorView::new(Dtype::BF16, vec![n_anchors, d], hf_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ));
        views.push((
            "h_final_present",
            TensorView::new(Dtype::BOOL, vec![n_anchors], hf_mask_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ));
    }
    if let (Some(ref alpha_bytes), Some(ref alpha_mask_bytes)) =
        (&alpha_bytes_opt, &alpha_present_bytes_opt)
    {
        views.push((
            "final_input_alpha",
            TensorView::new(Dtype::BF16, vec![n_anchors, alpha_cols], alpha_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ));
        views.push((
            "final_input_alpha_present",
            TensorView::new(Dtype::BOOL, vec![n_anchors], alpha_mask_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ));
    }
    if let (Some(ref cap_ids_bytes), Some(ref cap_rows_bytes)) =
        (&cap_ids_bytes_opt, &cap_rows_bytes_opt)
    {
        views.push((
            "d1_captured_lm_head_token_ids",
            TensorView::new(Dtype::I32, vec![u_cap], cap_ids_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ));
        views.push((
            "d1_captured_lm_head_rows",
            TensorView::new(Dtype::BF16, vec![u_cap, d], cap_rows_bytes)
                .map_err(|e| bundle_io_err(dest, e.to_string()))?,
        ));
    }
    write_tensor_views_atomic(dest, views, meta)
}

pub(super) fn write_tensor_views_atomic(
    dest: &Path,
    views: Vec<(&str, TensorView<'_>)>,
    meta: HashMap<String, String>,
) -> Result<(), InklingCompilerError> {
    let tmp = sibling_tmp_path(dest);
    let ser_res = (|| -> Result<(), InklingCompilerError> {
        serialize_to_file(views, Some(meta), &tmp)
            .map_err(|e| bundle_io_err(&tmp, format!("serialize_to_file: {e}")))?;
        let written_f = OpenOptions::new()
            .write(true)
            .open(&tmp)
            .map_err(|e| bundle_io_err(&tmp, format!("reopening states tmp for fsync: {e}")))?;
        written_f
            .sync_all()
            .map_err(|e| bundle_io_err(&tmp, format!("sync_all states tmp: {e}")))
    })();
    if let Err(err) = ser_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        bundle_io_err(dest, format!("rename tmp -> dest failed: {e}"))
    })
}
