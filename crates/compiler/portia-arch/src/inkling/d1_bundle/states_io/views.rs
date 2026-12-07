use super::*;

/// Borrowed state tensors retain their original dtype while sharing shape and visit validation.
pub(super) struct StateTensorViews<'a> {
    pub(super) mlp_in: TensorView<'a>,
    pub(super) resid_post: TensorView<'a>,
    pub(super) h_final: Option<TensorView<'a>>,
    pub(super) h_final_present: Option<Vec<bool>>,
    pub(super) final_input_alpha: Option<TensorView<'a>>,
    pub(super) final_input_alpha_cols: usize,
    pub(super) final_input_alpha_present: Option<Vec<bool>>,
    pub(super) captured_lm_head_token_ids: Vec<i32>,
    pub(super) captured_lm_head_rows: Option<TensorView<'a>>,
    pub(super) site_visits: Vec<i16>,
    pub(super) metadata: HashMap<String, String>,
    pub(super) unknown_tensor: Option<String>,
}

fn decode_bool_mask_view(
    view: &TensorView<'_>,
    expected_rows: usize,
    name: &str,
    path: &Path,
) -> Result<Vec<bool>, InklingCompilerError> {
    if view.dtype() != Dtype::BOOL || view.shape() != [expected_rows] {
        return Err(bundle_io_err(
            path,
            format!(
                "expected BOOL {name} [{expected_rows}], got {:?} {:?}",
                view.dtype(),
                view.shape()
            ),
        ));
    }
    let mut out = Vec::with_capacity(expected_rows);
    for &b in view.data() {
        match b {
            0 => out.push(false),
            1 => out.push(true),
            other => {
                return Err(bundle_io_err(
                    path,
                    format!("invalid BOOL byte {other} in {name}"),
                ));
            }
        }
    }
    Ok(out)
}

impl<'a> StateTensorViews<'a> {
    pub(super) fn read(bytes: &'a [u8], path: &Path) -> Result<Self, InklingCompilerError> {
        let err = |detail| bundle_io_err(path, detail);
        let tensors = SafeTensors::deserialize(bytes).map_err(|e| err(e.to_string()))?;
        let (_, header) = SafeTensors::read_metadata(bytes).map_err(|e| err(e.to_string()))?;
        let metadata = header.metadata().clone().unwrap_or_default();
        let mlp_in = tensors.tensor("mlp_in").map_err(|e| err(e.to_string()))?;
        let resid_post = tensors
            .tensor("resid_post")
            .map_err(|e| err(e.to_string()))?;
        let [rows, sites, hidden] = mlp_in.shape() else {
            return Err(err(format!("expected 3D mlp_in, got {:?}", mlp_in.shape())));
        };
        if *hidden == 0 || mlp_in.shape() != resid_post.shape() {
            return Err(err(format!(
                "incompatible state shapes {:?} and {:?}",
                mlp_in.shape(),
                resid_post.shape()
            )));
        }
        let h_final = tensors.tensor("h_final").ok();
        if let Some(h) = &h_final {
            if h.shape() != [*rows, *hidden] {
                return Err(err(format!(
                    "expected h_final [{rows}, {hidden}], got {:?}",
                    h.shape()
                )));
            }
        }
        let h_final_present = tensors
            .tensor("h_final_present")
            .ok()
            .map(|v| decode_bool_mask_view(&v, *rows, "h_final_present", path))
            .transpose()?;
        if h_final_present.is_some() && h_final.is_none() {
            return Err(err("h_final_present tensor exists without h_final".into()));
        }

        let final_input_alpha = tensors.tensor("final_input_alpha").ok();
        let final_input_alpha_cols = if let Some(alpha) = &final_input_alpha {
            match alpha.shape() {
                [r] if *r == *rows => 1usize,
                [r, cols] if *r == *rows && *cols >= 1 => *cols,
                other => {
                    return Err(err(format!(
                        "expected final_input_alpha [{rows}] or [{rows}, C], got {other:?}"
                    )));
                }
            }
        } else {
            0usize
        };
        let final_input_alpha_present = tensors
            .tensor("final_input_alpha_present")
            .ok()
            .map(|v| decode_bool_mask_view(&v, *rows, "final_input_alpha_present", path))
            .transpose()?;
        if final_input_alpha_present.is_some() && final_input_alpha.is_none() {
            return Err(err(
                "final_input_alpha_present tensor exists without final_input_alpha".into(),
            ));
        }

        // Older captures can carry the ordered visit array as a JSON string in metadata.
        let parse_meta_visits = |key: &str| -> Result<Option<Vec<i16>>, InklingCompilerError> {
            metadata
                .get(key)
                .map(|value| {
                    serde_json::from_str::<Vec<i16>>(value)
                        .map_err(|e| err(format!("invalid {key} metadata: {e}")))
                })
                .transpose()
        };
        let meta_sv = parse_meta_visits("site_visits")?;
        let meta_vs_json = parse_meta_visits("visit_steps_json")?;
        if let (Some(ref a), Some(ref b)) = (&meta_sv, &meta_vs_json) {
            if a != b {
                return Err(err(
                    "metadata site_visits and visit_steps_json disagree".into()
                ));
            }
        }
        let legacy_visits = meta_sv.or(meta_vs_json);
        let site_visits = if let Ok(visits) = tensors.tensor("site_visits") {
            if visits.dtype() != Dtype::I16 || visits.shape() != [*sites] {
                return Err(err(format!(
                    "expected I16 site_visits [{sites}], got {:?} {:?}",
                    visits.dtype(),
                    visits.shape()
                )));
            }
            let ids: Vec<_> = visits
                .data()
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            if legacy_visits.as_ref().is_some_and(|legacy| *legacy != ids) {
                return Err(err("tensor and metadata site_visits disagree".into()));
            }
            ids
        } else {
            legacy_visits.ok_or_else(|| err("missing ordered site_visits".into()))?
        };
        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
        if site_visits.len() != *sites || site_visits.iter().any(|v| !(0..max_visits).contains(v)) {
            return Err(err(format!(
                "invalid site_visits {site_visits:?} for {sites} sites in 0..{max_visits}"
            )));
        }
        let cap_ids_view = tensors.tensor("d1_captured_lm_head_token_ids").ok();
        let cap_rows_view = tensors.tensor("d1_captured_lm_head_rows").ok();
        let (captured_lm_head_token_ids, captured_lm_head_rows) =
            match (cap_ids_view, cap_rows_view) {
                (None, None) => (Vec::new(), None),
                (Some(_), None) | (None, Some(_)) => {
                    return Err(err(
                        "d1_captured_lm_head_token_ids and d1_captured_lm_head_rows must be present together"
                            .into(),
                    ));
                }
                (Some(ids_v), Some(rows_v)) => {
                    if ids_v.dtype() != Dtype::I32 || ids_v.shape().len() != 1 {
                        return Err(err(format!(
                            "expected I32 1D d1_captured_lm_head_token_ids, got {:?} {:?}",
                            ids_v.dtype(),
                            ids_v.shape()
                        )));
                    }
                    let u_len = ids_v.shape()[0];
                    if !matches!(rows_v.dtype(), Dtype::BF16 | Dtype::F32)
                        || rows_v.shape() != [u_len, *hidden]
                    {
                        return Err(err(format!(
                            "expected BF16/F32 d1_captured_lm_head_rows [{u_len}, {hidden}], got {:?} {:?}",
                            rows_v.dtype(),
                            rows_v.shape()
                        )));
                    }
                    let mut parsed_ids = Vec::with_capacity(u_len);
                    for chunk in ids_v.data().chunks_exact(4) {
                        let tid = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if tid < 0 {
                            return Err(err(format!(
                                "negative token_id {tid} in d1_captured_lm_head_token_ids"
                            )));
                        }
                        if parsed_ids.last().is_some_and(|&prev| prev >= tid) {
                            return Err(err(
                                "d1_captured_lm_head_token_ids must be strictly sorted ascending"
                                    .into(),
                            ));
                        }
                        parsed_ids.push(tid);
                    }
                    if u_len == 0 {
                        (Vec::new(), None)
                    } else {
                        (parsed_ids, Some(rows_v))
                    }
                }
            };

        let unknown_tensor = tensors
            .names()
            .into_iter()
            .find(|name| {
                !matches!(
                    *name,
                    "mlp_in"
                        | "resid_post"
                        | "h_final"
                        | "h_final_present"
                        | "final_input_alpha"
                        | "final_input_alpha_present"
                        | "d1_captured_lm_head_token_ids"
                        | "d1_captured_lm_head_rows"
                        | "site_visits"
                )
            })
            .map(str::to_owned);
        Ok(Self {
            mlp_in,
            resid_post,
            h_final,
            h_final_present,
            final_input_alpha,
            final_input_alpha_cols,
            final_input_alpha_present,
            captured_lm_head_token_ids,
            captured_lm_head_rows,
            site_visits,
            metadata,
            unknown_tensor,
        })
    }

    pub(super) fn validate_slab(&self, path: &Path) -> Result<(), InklingCompilerError> {
        if let Some(name) = &self.unknown_tensor {
            return Err(bundle_io_err(
                path,
                format!("cannot append unrecognized tensor {name}"),
            ));
        }
        if self.mlp_in.dtype() != self.resid_post.dtype()
            || !matches!(self.mlp_in.dtype(), Dtype::BF16 | Dtype::F32)
            || self
                .h_final
                .as_ref()
                .is_some_and(|h| !matches!(h.dtype(), Dtype::BF16 | Dtype::F32))
            || self
                .final_input_alpha
                .as_ref()
                .is_some_and(|a| !matches!(a.dtype(), Dtype::BF16 | Dtype::F32))
        {
            return Err(bundle_io_err(
                path,
                "expected BF16 or F32 state tensors with matching mlp_in and resid_post dtype",
            ));
        }
        Ok(())
    }
}
