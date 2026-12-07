use super::*;

/// Append a capture slab under the destination bundle lock, returning (first row, row count).
/// The input remains available for retry. Publishing replaces the destination atomically.
pub fn append_d1_states_safetensors(
    dest: &Path,
    incoming: &Path,
) -> Result<(usize, usize), InklingCompilerError> {
    let incoming_bytes =
        std::fs::read(incoming).map_err(|e| bundle_io_err(incoming, e.to_string()))?;
    let new = StateTensorViews::read(&incoming_bytes, incoming)?;
    new.validate_slab(incoming)?;
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let _lock = super::super::acquire_d1_bundle_lock(parent)?;
    let existing_bytes = match std::fs::read(dest) {
        Ok(bytes) => Some(bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(bundle_io_err(dest, e.to_string())),
    };
    let old = existing_bytes
        .as_deref()
        .map(|bytes| StateTensorViews::read(bytes, dest))
        .transpose()?;
    if let Some(old) = &old {
        old.validate_slab(dest)?;
        if old.site_visits != new.site_visits || old.mlp_in.shape()[2] != new.mlp_in.shape()[2] {
            return Err(bundle_io_err(
                dest,
                "incompatible ordered site_visits or hidden size",
            ));
        }
    }
    let first_row = old.as_ref().map_or(0, |v| v.mlp_in.shape()[0]);
    let rows = new.mlp_in.shape()[0];
    let hidden = new.mlp_in.shape()[2];
    let total = first_row
        .checked_add(rows)
        .ok_or_else(|| bundle_io_err(dest, "row count overflow"))?;
    let mut metadata = old.as_ref().map(|v| v.metadata.clone()).unwrap_or_default();
    for (k, v) in &new.metadata {
        if metadata.get(k).is_some_and(|previous| previous != v)
            && k != "n_anchors"
            && k != "site_visits"
            && k != "visit_steps_json"
        {
            return Err(bundle_io_err(
                dest,
                format!("incompatible metadata for {k}"),
            ));
        }
        metadata.insert(k.clone(), v.clone());
    }
    if let Some(n) = metadata.get_mut("n_anchors") {
        *n = total.to_string();
    }
    if metadata.contains_key("site_visits") {
        let visits_json = serde_json::to_string(&new.site_visits)
            .map_err(|e| bundle_io_err(dest, e.to_string()))?;
        metadata.insert("site_visits".to_owned(), visits_json);
    }
    if metadata.contains_key("visit_steps_json") {
        let visits_json = serde_json::to_string(&new.site_visits)
            .map_err(|e| bundle_io_err(dest, e.to_string()))?;
        metadata.insert("visit_steps_json".to_owned(), visits_json);
    }

    let mut tensors = Vec::new();
    for (name, prior, next) in [
        ("mlp_in", old.as_ref().map(|v| &v.mlp_in), &new.mlp_in),
        (
            "resid_post",
            old.as_ref().map(|v| &v.resid_post),
            &new.resid_post,
        ),
    ] {
        let bytes = match prior {
            Some(prior) if prior.dtype() != next.dtype() => {
                return Err(bundle_io_err(
                    dest,
                    format!("incompatible {name} dtype across slabs"),
                ));
            }
            Some(prior) => std::borrow::Cow::Owned([prior.data(), next.data()].concat()),
            None => std::borrow::Cow::Borrowed(next.data()),
        };
        let mut shape = next.shape().to_vec();
        shape[0] = total;
        tensors.push((name, next.dtype(), shape, bytes));
    }

    let elem_byte_width = |dt: Dtype| -> Result<usize, InklingCompilerError> {
        match dt {
            Dtype::BF16 => Ok(2),
            Dtype::F32 => Ok(4),
            other => Err(bundle_io_err(
                dest,
                format!("unsupported optional tensor dtype {other:?}"),
            )),
        }
    };

    type RawSafetensorEntry<'a> = (&'static str, Dtype, Vec<usize>, std::borrow::Cow<'a, [u8]>);

    let merge_optional_native = |name: &'static str,
                                 mask_name: &'static str,
                                 prior_view: Option<&TensorView<'_>>,
                                 prior_mask: Option<&[bool]>,
                                 next_view: Option<&TensorView<'_>>,
                                 next_mask: Option<&[bool]>,
                                 cols: usize,
                                 shape_out: Vec<usize>,
                                 out_tensors: &mut Vec<RawSafetensorEntry<'_>>|
     -> Result<(), InklingCompilerError> {
        let dt = match (prior_view, next_view) {
            (None, None) => return Ok(()),
            (Some(p), Some(n)) => {
                if p.dtype() != n.dtype() {
                    return Err(bundle_io_err(
                        dest,
                        format!("incompatible {name} dtype across slabs"),
                    ));
                }
                p.dtype()
            }
            (Some(p), None) => p.dtype(),
            (None, Some(n)) => n.dtype(),
        };
        let bw = elem_byte_width(dt)?;
        let row_bytes = cols * bw;
        let p_mask: Vec<bool> = match (prior_view, prior_mask) {
            (Some(_), Some(m)) => m.to_vec(),
            (Some(_), None) => vec![true; first_row],
            (None, _) => vec![false; first_row],
        };
        let n_mask: Vec<bool> = match (next_view, next_mask) {
            (Some(_), Some(m)) => m.to_vec(),
            (Some(_), None) => vec![true; rows],
            (None, _) => vec![false; rows],
        };
        if !p_mask.iter().any(|&b| b) && !n_mask.iter().any(|&b| b) {
            return Ok(());
        }
        let mut merged_bytes = Vec::with_capacity(total * row_bytes);
        if let Some(p) = prior_view {
            let raw = p.data();
            for (r, &present) in p_mask.iter().enumerate() {
                if present {
                    let s = r * row_bytes;
                    merged_bytes.extend_from_slice(&raw[s..s + row_bytes]);
                } else {
                    merged_bytes.resize(merged_bytes.len() + row_bytes, 0u8);
                }
            }
        } else {
            merged_bytes.resize(first_row * row_bytes, 0u8);
        }
        if let Some(n) = next_view {
            let raw = n.data();
            for (r, &present) in n_mask.iter().enumerate() {
                if present {
                    let s = r * row_bytes;
                    merged_bytes.extend_from_slice(&raw[s..s + row_bytes]);
                } else {
                    merged_bytes.resize(merged_bytes.len() + row_bytes, 0u8);
                }
            }
        } else {
            merged_bytes.resize(merged_bytes.len() + rows * row_bytes, 0u8);
        }
        let mask_bytes: Vec<u8> = p_mask.into_iter().chain(n_mask).map(u8::from).collect();
        out_tensors.push((name, dt, shape_out, std::borrow::Cow::Owned(merged_bytes)));
        out_tensors.push((
            mask_name,
            Dtype::BOOL,
            vec![total],
            std::borrow::Cow::Owned(mask_bytes),
        ));
        Ok(())
    };

    merge_optional_native(
        "h_final",
        "h_final_present",
        old.as_ref().and_then(|v| v.h_final.as_ref()),
        old.as_ref().and_then(|v| v.h_final_present.as_deref()),
        new.h_final.as_ref(),
        new.h_final_present.as_deref(),
        hidden,
        vec![total, hidden],
        &mut tensors,
    )?;

    let alpha_cols_opt = match (
        old.as_ref().and_then(|v| {
            v.final_input_alpha
                .as_ref()
                .map(|_| v.final_input_alpha_cols)
        }),
        new.final_input_alpha
            .as_ref()
            .map(|_| new.final_input_alpha_cols),
    ) {
        (None, None) => None,
        (Some(c1), Some(c2)) => {
            if c1 != c2 {
                return Err(bundle_io_err(
                    dest,
                    format!("incompatible final_input_alpha column count {c1} vs {c2}"),
                ));
            }
            Some(c1)
        }
        (Some(c), None) | (None, Some(c)) => Some(c),
    };
    if let Some(acols) = alpha_cols_opt {
        merge_optional_native(
            "final_input_alpha",
            "final_input_alpha_present",
            old.as_ref().and_then(|v| v.final_input_alpha.as_ref()),
            old.as_ref()
                .and_then(|v| v.final_input_alpha_present.as_deref()),
            new.final_input_alpha.as_ref(),
            new.final_input_alpha_present.as_deref(),
            acols,
            vec![total, acols],
            &mut tensors,
        )?;
    }

    let decode_cap_rows_bf16 =
        |view_opt: Option<&TensorView<'_>>| -> Result<Vec<bf16>, InklingCompilerError> {
            let Some(v) = view_opt else {
                return Ok(Vec::new());
            };
            match v.dtype() {
                Dtype::BF16 => {
                    let mut out = Vec::with_capacity(v.data().len() / 2);
                    for c in v.data().chunks_exact(2) {
                        let val = bf16::from_bits(u16::from_le_bytes([c[0], c[1]]));
                        if !val.to_f32().is_finite() {
                            return Err(InklingCompilerError::NonFinite {
                                context: "append_d1_states::d1_captured_lm_head_rows",
                            });
                        }
                        out.push(val);
                    }
                    Ok(out)
                }
                Dtype::F32 => {
                    let mut out = Vec::with_capacity(v.data().len() / 4);
                    for c in v.data().chunks_exact(4) {
                        let val = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if !val.is_finite() {
                            return Err(InklingCompilerError::NonFinite {
                                context: "append_d1_states::d1_captured_lm_head_rows",
                            });
                        }
                        out.push(bf16::from_f32(val));
                    }
                    Ok(out)
                }
                other => Err(bundle_io_err(
                    dest,
                    format!("unsupported d1_captured_lm_head_rows dtype {other:?}"),
                )),
            }
        };

    let old_cap_ids = old
        .as_ref()
        .map_or(&[][..], |v| v.captured_lm_head_token_ids.as_slice());
    let old_cap_rows =
        decode_cap_rows_bf16(old.as_ref().and_then(|v| v.captured_lm_head_rows.as_ref()))?;
    let new_cap_ids = new.captured_lm_head_token_ids.as_slice();
    let new_cap_rows = decode_cap_rows_bf16(new.captured_lm_head_rows.as_ref())?;
    if !old_cap_ids.is_empty() || !new_cap_ids.is_empty() {
        let mut by_tid: BTreeMap<i32, &[bf16]> = BTreeMap::new();
        for (idx, &tid) in old_cap_ids.iter().enumerate() {
            let s = idx * hidden;
            by_tid.insert(tid, &old_cap_rows[s..s + hidden]);
        }
        for (idx, &tid) in new_cap_ids.iter().enumerate() {
            let s = idx * hidden;
            by_tid
                .entry(tid)
                .or_insert(&new_cap_rows[s..s + hidden]);
        }
        let u_total = by_tid.len();
        let mut id_bytes = Vec::with_capacity(u_total * 4);
        let mut row_bytes = Vec::with_capacity(u_total * hidden * 2);
        for (tid, row) in by_tid {
            id_bytes.extend_from_slice(&tid.to_le_bytes());
            for &v in row {
                row_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        tensors.push((
            "d1_captured_lm_head_token_ids",
            Dtype::I32,
            vec![u_total],
            std::borrow::Cow::Owned(id_bytes),
        ));
        tensors.push((
            "d1_captured_lm_head_rows",
            Dtype::BF16,
            vec![u_total, hidden],
            std::borrow::Cow::Owned(row_bytes),
        ));
    }

    let visits = new
        .site_visits
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    tensors.push((
        "site_visits",
        Dtype::I16,
        vec![new.site_visits.len()],
        std::borrow::Cow::Owned(visits),
    ));
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            TensorView::new(*dtype, shape.clone(), bytes)
                .map(|view| (*name, view))
                .map_err(|e| bundle_io_err(dest, e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    write_tensor_views_atomic(dest, views, metadata)?;
    Ok((first_row, rows))
}

/// Truncate trailing orphaned pre-streamed anchor rows in `states.safetensors` down to
/// `max_anchors` (used when an episode times out mid-tool-execution after `generate_span` already
/// appended a trailing state row before the turn completed).
pub fn truncate_d1_states_safetensors_to_anchors(
    states_path: &Path,
    max_anchors: usize,
) -> Result<bool, InklingCompilerError> {
    if !states_path.is_file() || std::fs::metadata(states_path).is_ok_and(|m| m.len() == 0) {
        return Ok(false);
    }
    let mut states = D1StatesTensors::read_from_safetensors_path(states_path)?;
    if states.n_anchors <= max_anchors {
        return Ok(false);
    }
    states.truncate_anchors(max_anchors);
    write_states_safetensors_atomic(&states, states_path)?;
    Ok(true)
}
