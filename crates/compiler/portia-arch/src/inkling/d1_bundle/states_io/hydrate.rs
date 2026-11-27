use super::*;

/// Read `states.safetensors` from `path` into [`D1StatesTensors`].
pub fn read_d1_states_safetensors(path: &Path) -> Result<D1StatesTensors, InklingCompilerError> {
    D1StatesTensors::read_from_safetensors_path(path)
}

fn decode_view_f64_checked(
    view: &TensorView<'_>,
    states_path: &Path,
    context: &'static str,
) -> Result<Vec<f64>, InklingCompilerError> {
    let raw = view.data();
    let vals: Vec<f64> = match view.dtype() {
        Dtype::F64 => raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        Dtype::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f64())
            .collect(),
        Dtype::F16 => raw
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f64())
            .collect(),
        Dtype::F8_E4M3 => raw
            .iter()
            .map(|&b| f64::from(safetensors_surgeon::decode_f8_e4m3fn(b)))
            .collect(),
        other => {
            return Err(bundle_io_err(
                states_path,
                format!("unsupported dtype {other:?} in {context}"),
            ));
        }
    };
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(InklingCompilerError::NonFinite { context });
    }
    Ok(vals)
}

/// Hydrate [`HydratedLabStatesBundle`] directly from an already-opened, SHA-256-verified `File` handle.
pub fn hydrate_lab_states_from_open_file(
    file: &File,
    states_path: &Path,
) -> Result<HydratedLabStatesBundle, InklingCompilerError> {
    let meta = file
        .metadata()
        .map_err(|e| bundle_io_err(states_path, e.to_string()))?;
    if meta.len() == 0 {
        return Err(bundle_io_err(states_path, "empty states.safetensors file"));
    }
    // SAFETY: read-only mapping of an immutable open states.safetensors file descriptor.
    let mmap = unsafe { MmapOptions::new().map(file) }
        .map_err(|e| bundle_io_err(states_path, e.to_string()))?;
    let views = StateTensorViews::read(&mmap, states_path)?;
    let n_anchors = views.mlp_in.shape()[0];
    let mlp_in_flat = decode_view_f64_checked(
        &views.mlp_in,
        states_path,
        "HydratedLabStatesBundle::mlp_in",
    )?;
    let resid_post_flat = decode_view_f64_checked(
        &views.resid_post,
        states_path,
        "HydratedLabStatesBundle::resid_post",
    )?;
    let h_final_flat = views
        .h_final
        .as_ref()
        .map(|h| decode_view_f64_checked(h, states_path, "HydratedLabStatesBundle::h_final"))
        .transpose()?;
    let h_final_present = match (&h_final_flat, views.h_final_present) {
        (Some(_), Some(mask)) => Some(mask),
        (Some(_), None) => Some(vec![true; n_anchors]),
        (None, _) => None,
    };
    let final_input_alpha_flat = views
        .final_input_alpha
        .as_ref()
        .map(|a| {
            decode_view_f64_checked(a, states_path, "HydratedLabStatesBundle::final_input_alpha")
        })
        .transpose()?;
    let final_input_alpha_cols = if final_input_alpha_flat.is_some() {
        views.final_input_alpha_cols
    } else {
        0
    };
    let final_input_alpha_present = match (&final_input_alpha_flat, views.final_input_alpha_present)
    {
        (Some(_), Some(mask)) => Some(mask),
        (Some(_), None) => Some(vec![true; n_anchors]),
        (None, _) => None,
    };
    Ok(HydratedLabStatesBundle {
        n_anchors,
        n_sites: views.site_visits.len(),
        hidden_size: views.mlp_in.shape()[2],
        site_visits: views.site_visits.into_iter().map(|v| v as usize).collect(),
        mlp_in_flat,
        resid_post_flat,
        h_final_flat,
        h_final_present,
        final_input_alpha_flat,
        final_input_alpha_cols,
        final_input_alpha_present,
    })
}
