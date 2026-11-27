//! `states.safetensors` (`BF16 [N_anchors, n_sites, D]`) open-FD readers, lossless hydrator,
//! atomic writer, and orphan-row truncator (`[R2-15]`).

use super::{bundle_io_err, sibling_tmp_path, D1_BUNDLE_SCHEMA_VERSION};
use crate::inkling::{HydratedLabStatesBundle, InklingCompilerError};
use half::{bf16, f16};
use memmap2::MmapOptions;
use portia_core::coords::RecurrentLoopTopology;
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::path::Path;

/// Borrowed state tensors retain their original dtype while sharing shape and visit validation.
struct StateTensorViews<'a> {
    mlp_in: TensorView<'a>,
    resid_post: TensorView<'a>,
    h_final: Option<TensorView<'a>>,
    h_final_present: Option<Vec<bool>>,
    final_input_alpha: Option<TensorView<'a>>,
    final_input_alpha_cols: usize,
    final_input_alpha_present: Option<Vec<bool>>,
    site_visits: Vec<i16>,
    metadata: HashMap<String, String>,
    unknown_tensor: Option<String>,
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
    fn read(bytes: &'a [u8], path: &Path) -> Result<Self, InklingCompilerError> {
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
            site_visits,
            metadata,
            unknown_tensor,
        })
    }

    fn validate_slab(&self, path: &Path) -> Result<(), InklingCompilerError> {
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

/// Raw `bfloat16` activation payload written to or read from `states.safetensors`.
#[derive(Debug, Clone, PartialEq)]
pub struct D1StatesTensors {
    pub site_visits: Vec<i16>,
    pub n_anchors: usize,
    pub hidden_size: usize,
    pub mlp_in_bf16: Vec<bf16>,
    pub resid_post_bf16: Vec<bf16>,
    pub h_final_bf16: Option<Vec<bf16>>,
    pub h_final_present: Option<Vec<bool>>,
    pub final_input_alpha_bf16: Option<Vec<bf16>>,
    pub final_input_alpha_cols: usize,
    pub final_input_alpha_present: Option<Vec<bool>>,
    pub extra_metadata: BTreeMap<String, String>,
}

impl D1StatesTensors {
    /// Construct validated `BF16` state tensors from `f32` slices (`[n_anchors, n_sites, hidden_size]`).
    pub fn from_f32_slices(
        site_visits: Vec<i16>,
        n_anchors: usize,
        hidden_size: usize,
        mlp_in: &[f32],
        resid_post: &[f32],
        h_final: Option<&[f32]>,
    ) -> Result<Self, InklingCompilerError> {
        if site_visits.is_empty() || hidden_size == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::from_f32_slices",
                reason: "site_visits must be non-empty and hidden_size >= 1".to_string(),
            });
        }
        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
        for &sv in &site_visits {
            if sv < 0 || sv >= max_visits {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "D1StatesTensors::site_visits",
                    reason: format!("site_visits entry {sv} out of range 0..{max_visits}"),
                });
            }
        }
        let expected_len = n_anchors * site_visits.len() * hidden_size;
        if mlp_in.len() != expected_len || resid_post.len() != expected_len {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::from_f32_slices",
                expected: expected_len,
                actual: mlp_in.len().min(resid_post.len()),
            });
        }
        if mlp_in.iter().any(|v| !v.is_finite()) || resid_post.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "D1StatesTensors::from_f32_slices",
            });
        }
        let h_final_bf16 = match h_final {
            Some(hf) => {
                if hf.len() != n_anchors * hidden_size {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final",
                        expected: n_anchors * hidden_size,
                        actual: hf.len(),
                    });
                }
                if hf.iter().any(|v| !v.is_finite()) {
                    return Err(InklingCompilerError::NonFinite {
                        context: "D1StatesTensors::h_final",
                    });
                }
                Some(hf.iter().copied().map(bf16::from_f32).collect())
            }
            None => None,
        };
        let h_final_present = h_final_bf16.as_ref().map(|_| vec![true; n_anchors]);
        Ok(Self {
            site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16: mlp_in.iter().copied().map(bf16::from_f32).collect(),
            resid_post_bf16: resid_post.iter().copied().map(bf16::from_f32).collect(),
            h_final_bf16,
            h_final_present,
            final_input_alpha_bf16: None,
            final_input_alpha_cols: 0,
            final_input_alpha_present: None,
            extra_metadata: BTreeMap::new(),
        })
    }

    /// Attach an explicit per-anchor `h_final_present` mask, zeroing unmeasured rows in `h_final_bf16`
    /// (or dropping `h_final_bf16` if zero rows remain measured).
    pub fn with_h_final_present(mut self, present: Vec<bool>) -> Result<Self, InklingCompilerError> {
        if present.len() != self.n_anchors {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::with_h_final_present",
                expected: self.n_anchors,
                actual: present.len(),
            });
        }
        if !present.iter().any(|&b| b) {
            self.h_final_bf16 = None;
            self.h_final_present = None;
            return Ok(self);
        }
        let Some(ref mut hf) = self.h_final_bf16 else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::with_h_final_present",
                reason: "cannot mark h_final_present=true when h_final_bf16 is None".to_string(),
            });
        };
        if hf.len() != self.n_anchors * self.hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::with_h_final_present::h_final_len",
                expected: self.n_anchors * self.hidden_size,
                actual: hf.len(),
            });
        }
        for (row_idx, &is_present) in present.iter().enumerate() {
            if !is_present {
                let start = row_idx * self.hidden_size;
                hf[start..start + self.hidden_size].fill(bf16::ZERO);
            }
        }
        self.h_final_present = Some(present);
        Ok(self)
    }

    /// Attach per-anchor `final_input_alpha` reader weights (`[n_anchors, cols]`) and optional presence mask.
    pub fn with_final_input_alpha_f32(
        mut self,
        cols: usize,
        alpha: &[f32],
        present: Option<Vec<bool>>,
    ) -> Result<Self, InklingCompilerError> {
        if cols == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::with_final_input_alpha_f32",
                reason: "cols must be >= 1".to_string(),
            });
        }
        if alpha.len() != self.n_anchors * cols {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::with_final_input_alpha_f32",
                expected: self.n_anchors * cols,
                actual: alpha.len(),
            });
        }
        if alpha.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "D1StatesTensors::with_final_input_alpha_f32",
            });
        }
        let mask = match present {
            Some(m) => {
                if m.len() != self.n_anchors {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::with_final_input_alpha_f32::present",
                        expected: self.n_anchors,
                        actual: m.len(),
                    });
                }
                m
            }
            None => vec![true; self.n_anchors],
        };
        if !mask.iter().any(|&b| b) {
            self.final_input_alpha_bf16 = None;
            self.final_input_alpha_cols = 0;
            self.final_input_alpha_present = None;
            return Ok(self);
        }
        let mut buf: Vec<bf16> = alpha.iter().copied().map(bf16::from_f32).collect();
        for (row_idx, &is_present) in mask.iter().enumerate() {
            if !is_present {
                let start = row_idx * cols;
                buf[start..start + cols].fill(bf16::ZERO);
            }
        }
        self.final_input_alpha_bf16 = Some(buf);
        self.final_input_alpha_cols = cols;
        self.final_input_alpha_present = Some(mask);
        Ok(self)
    }

    /// Validate and return the effective per-anchor `h_final_present` mask (`None` iff zero rows have `h_final`).
    pub fn effective_h_final_present(&self) -> Result<Option<Vec<bool>>, InklingCompilerError> {
        match (&self.h_final_bf16, &self.h_final_present) {
            (None, None) => Ok(None),
            (None, Some(mask)) => {
                if mask.len() != self.n_anchors {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final_present",
                        expected: self.n_anchors,
                        actual: mask.len(),
                    });
                }
                if mask.iter().any(|&b| b) {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "D1StatesTensors::h_final_present",
                        reason: "h_final_present has true entries while h_final_bf16 is None"
                            .to_string(),
                    });
                }
                Ok(None)
            }
            (Some(_), None) => Ok(Some(vec![true; self.n_anchors])),
            (Some(_), Some(mask)) => {
                if mask.len() != self.n_anchors {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final_present",
                        expected: self.n_anchors,
                        actual: mask.len(),
                    });
                }
                if !mask.iter().any(|&b| b) {
                    Ok(None)
                } else {
                    Ok(Some(mask.clone()))
                }
            }
        }
    }

    /// Construct zero-initialized `BF16` state tensors (`[n_anchors, n_sites, hidden_size]`).
    pub fn zeros(
        site_visits: Vec<i16>,
        n_anchors: usize,
        hidden_size: usize,
    ) -> Result<Self, InklingCompilerError> {
        let len = n_anchors * site_visits.len() * hidden_size;
        Self::from_f32_slices(
            site_visits,
            n_anchors,
            hidden_size,
            &vec![0.0_f32; len],
            &vec![0.0_f32; len],
            None,
        )
    }

    /// Truncate trailing anchor rows down to `max_anchors` in-place.
    pub fn truncate_anchors(&mut self, max_anchors: usize) {
        if max_anchors < self.n_anchors {
            let stride = self.site_visits.len() * self.hidden_size;
            self.mlp_in_bf16.truncate(max_anchors * stride);
            self.resid_post_bf16.truncate(max_anchors * stride);
            if let Some(ref mut hf) = self.h_final_bf16 {
                hf.truncate(max_anchors * self.hidden_size);
            }
            if let Some(ref mut mask) = self.h_final_present {
                mask.truncate(max_anchors);
                if !mask.iter().any(|&b| b) {
                    self.h_final_bf16 = None;
                    self.h_final_present = None;
                }
            }
            if let Some(ref mut alpha) = self.final_input_alpha_bf16 {
                alpha.truncate(max_anchors * self.final_input_alpha_cols);
            }
            if let Some(ref mut amask) = self.final_input_alpha_present {
                amask.truncate(max_anchors);
                if !amask.iter().any(|&b| b) {
                    self.final_input_alpha_bf16 = None;
                    self.final_input_alpha_cols = 0;
                    self.final_input_alpha_present = None;
                }
            }
            self.n_anchors = max_anchors;
        }
    }

    /// Read raw `BF16` tensors and `__metadata__` losslessly from an existing `states.safetensors`.
    pub fn read_from_safetensors_path(path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
        Self::read_from_safetensors_file(&file, path)
    }

    /// Read raw `BF16` tensors and `__metadata__` from an already-opened `File` handle.
    pub(crate) fn read_from_safetensors_file(
        file: &File,
        path: &Path,
    ) -> Result<Self, InklingCompilerError> {
        let meta = file
            .metadata()
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        if meta.len() == 0 {
            return Err(bundle_io_err(path, "empty states.safetensors"));
        }
        // SAFETY: Read-only mapping of an immutable states.safetensors file scoped strictly to this function.
        let mmap = unsafe { MmapOptions::new().map(file) }
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        let views = StateTensorViews::read(&mmap, path)?;
        let n_anchors = views.mlp_in.shape()[0];
        let hidden_size = views.mlp_in.shape()[2];

        let decode_bf16_vec =
            |view: &TensorView<'_>, ctx: &'static str| -> Result<Vec<bf16>, InklingCompilerError> {
                match view.dtype() {
                    Dtype::BF16 => {
                        let mut out = Vec::with_capacity(view.data().len() / 2);
                        for c in view.data().chunks_exact(2) {
                            let val = bf16::from_bits(u16::from_le_bytes([c[0], c[1]]));
                            if !val.to_f32().is_finite() {
                                return Err(InklingCompilerError::NonFinite { context: ctx });
                            }
                            out.push(val);
                        }
                        Ok(out)
                    }
                    Dtype::F32 => {
                        let mut out = Vec::with_capacity(view.data().len() / 4);
                        for c in view.data().chunks_exact(4) {
                            let val = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if !val.is_finite() {
                                return Err(InklingCompilerError::NonFinite { context: ctx });
                            }
                            out.push(bf16::from_f32(val));
                        }
                        Ok(out)
                    }
                    other => Err(bundle_io_err(
                        path,
                        format!("unsupported dtype {other:?} in {ctx}"),
                    )),
                }
            };

        let mlp_in_bf16 = decode_bf16_vec(&views.mlp_in, "D1StatesTensors::mlp_in")?;
        let resid_post_bf16 = decode_bf16_vec(&views.resid_post, "D1StatesTensors::resid_post")?;
        let h_final_bf16 = views
            .h_final
            .as_ref()
            .map(|h| decode_bf16_vec(h, "D1StatesTensors::h_final"))
            .transpose()?;
        let h_final_present = match (&h_final_bf16, views.h_final_present) {
            (Some(_), Some(mask)) => Some(mask),
            (Some(_), None) => Some(vec![true; n_anchors]),
            (None, _) => None,
        };
        let final_input_alpha_bf16 = views
            .final_input_alpha
            .as_ref()
            .map(|a| decode_bf16_vec(a, "D1StatesTensors::final_input_alpha"))
            .transpose()?;
        let final_input_alpha_cols = if final_input_alpha_bf16.is_some() {
            views.final_input_alpha_cols
        } else {
            0
        };
        let final_input_alpha_present =
            match (&final_input_alpha_bf16, views.final_input_alpha_present) {
                (Some(_), Some(mask)) => Some(mask),
                (Some(_), None) => Some(vec![true; n_anchors]),
                (None, _) => None,
            };
        Ok(Self {
            site_visits: views.site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16,
            resid_post_bf16,
            h_final_bf16,
            h_final_present,
            final_input_alpha_bf16,
            final_input_alpha_cols,
            final_input_alpha_present,
            extra_metadata: views.metadata.into_iter().collect(),
        })
    }
}

pub(crate) type MergedOptionalBf16Rows = (Option<Vec<bf16>>, Option<Vec<bool>>);

/// Merge optional `BF16` row-major matrices (`[n, width]`) across existing and incoming anchor rows,
/// preserving measured rows via an explicit `present` mask and zero-padding unmeasured rows (`B10`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_optional_row_bf16(
    existing_n: usize,
    existing_vals: Option<Vec<bf16>>,
    existing_present: Option<Vec<bool>>,
    incoming_n: usize,
    incoming_vals: Option<&[bf16]>,
    incoming_present: Option<&[bool]>,
    width: usize,
    context: &'static str,
) -> Result<MergedOptionalBf16Rows, InklingCompilerError> {
    let resolve_mask = |n: usize,
                        has_vals: bool,
                        mask_opt: Option<&[bool]>|
     -> Result<Vec<bool>, InklingCompilerError> {
        match (has_vals, mask_opt) {
            (false, None) => Ok(vec![false; n]),
            (false, Some(m)) => {
                if m.len() != n {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context,
                        expected: n,
                        actual: m.len(),
                    });
                }
                if m.iter().any(|&b| b) {
                    return Err(InklingCompilerError::InvalidSpec {
                        context,
                        reason: "presence mask contains true while tensor values are None"
                            .to_string(),
                    });
                }
                Ok(vec![false; n])
            }
            (true, None) => Ok(vec![true; n]),
            (true, Some(m)) => {
                if m.len() != n {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context,
                        expected: n,
                        actual: m.len(),
                    });
                }
                Ok(m.to_vec())
            }
        }
    };

    let ex_mask = resolve_mask(
        existing_n,
        existing_vals.is_some(),
        existing_present.as_deref(),
    )?;
    let in_mask = resolve_mask(incoming_n, incoming_vals.is_some(), incoming_present)?;
    let total_n = existing_n + incoming_n;
    let mut total_mask = Vec::with_capacity(total_n);
    total_mask.extend_from_slice(&ex_mask);
    total_mask.extend_from_slice(&in_mask);

    if !total_mask.iter().any(|&b| b) {
        return Ok((None, None));
    }

    let mut total_vals = Vec::with_capacity(total_n * width);
    match existing_vals {
        Some(mut ex_v) => {
            if ex_v.len() != existing_n * width {
                return Err(InklingCompilerError::DimensionMismatch {
                    context,
                    expected: existing_n * width,
                    actual: ex_v.len(),
                });
            }
            for (r, &present) in ex_mask.iter().enumerate() {
                if !present {
                    let s = r * width;
                    ex_v[s..s + width].fill(bf16::ZERO);
                }
            }
            total_vals.extend_from_slice(&ex_v);
        }
        None => {
            total_vals.resize(existing_n * width, bf16::ZERO);
        }
    }
    match incoming_vals {
        Some(in_v) => {
            if in_v.len() != incoming_n * width {
                return Err(InklingCompilerError::DimensionMismatch {
                    context,
                    expected: incoming_n * width,
                    actual: in_v.len(),
                });
            }
            for (r, &present) in in_mask.iter().enumerate() {
                let s = r * width;
                if present {
                    total_vals.extend_from_slice(&in_v[s..s + width]);
                } else {
                    total_vals.resize(total_vals.len() + width, bf16::ZERO);
                }
            }
        }
        None => {
            total_vals.resize(total_vals.len() + incoming_n * width, bf16::ZERO);
        }
    }

    Ok((Some(total_vals), Some(total_mask)))
}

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
pub(crate) fn hydrate_lab_states_from_open_file(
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
            decode_view_f64_checked(
                a,
                states_path,
                "HydratedLabStatesBundle::final_input_alpha",
            )
        })
        .transpose()?;
    let final_input_alpha_cols = if final_input_alpha_flat.is_some() {
        views.final_input_alpha_cols
    } else {
        0
    };
    let final_input_alpha_present =
        match (&final_input_alpha_flat, views.final_input_alpha_present) {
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

    let (alpha_bytes_opt, alpha_present_bytes_opt, alpha_cols) =
        match (&states.final_input_alpha_bf16, states.final_input_alpha_cols) {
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

    let mut meta = HashMap::new();
    for (k, v) in &states.extra_metadata {
        meta.insert(k.clone(), v.clone());
    }
    if meta.contains_key("site_visits") {
        let visits_json =
            serde_json::to_string(&states.site_visits).map_err(|e| bundle_io_err(dest, e.to_string()))?;
        meta.insert("site_visits".to_string(), visits_json);
    }
    if meta.contains_key("visit_steps_json") {
        let visits_json =
            serde_json::to_string(&states.site_visits).map_err(|e| bundle_io_err(dest, e.to_string()))?;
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
    write_tensor_views_atomic(dest, views, meta)
}

fn write_tensor_views_atomic(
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
    let _lock = super::acquire_d1_bundle_lock(parent)?;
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
        let visits_json =
            serde_json::to_string(&new.site_visits).map_err(|e| bundle_io_err(dest, e.to_string()))?;
        metadata.insert("site_visits".to_owned(), visits_json);
    }
    if metadata.contains_key("visit_steps_json") {
        let visits_json =
            serde_json::to_string(&new.site_visits).map_err(|e| bundle_io_err(dest, e.to_string()))?;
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

    type RawSafetensorEntry<'a> = (
        &'static str,
        Dtype,
        Vec<usize>,
        std::borrow::Cow<'a, [u8]>,
    );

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
        let mask_bytes: Vec<u8> = p_mask
            .into_iter()
            .chain(n_mask)
            .map(u8::from)
            .collect();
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

#[cfg(test)]
mod slab_append_tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Slab {
        dtype: Dtype,
        visits: [i16; 2],
        metadata_only_visits: bool,
        hidden: usize,
        h_final: bool,
    }

    impl Slab {
        fn write(self, path: &Path, rows: usize, batch: u32) {
            let make_cells = |count: usize, channel: u32| {
                let mut bytes = Vec::new();
                for i in 0..count as u32 {
                    let value = batch * 32 + channel * 8 + i;
                    match self.dtype {
                        // A round trip through BF16 erases the low-order F32 bits.
                        Dtype::F32 => bytes.extend_from_slice(&(0x3f80_0001 + value).to_le_bytes()),
                        Dtype::BF16 => {
                            bytes.extend_from_slice(&(0x3f80 + value as u16).to_le_bytes())
                        }
                        _ => unreachable!(),
                    }
                }
                bytes
            };
            let shape = vec![rows, self.visits.len(), self.hidden];
            let mlp = make_cells(shape.iter().product(), 0);
            let resid = make_cells(shape.iter().product(), 1);
            let h_final = make_cells(rows * self.hidden, 2);
            let visits: Vec<_> = self.visits.into_iter().flat_map(i16::to_le_bytes).collect();
            let mut tensors = vec![
                (
                    "mlp_in",
                    TensorView::new(self.dtype, shape.clone(), &mlp).unwrap(),
                ),
                (
                    "resid_post",
                    TensorView::new(self.dtype, shape, &resid).unwrap(),
                ),
            ];
            let mut meta = HashMap::from([
                (format!("source_{batch}"), format!("batch {batch}")),
                ("n_anchors".to_owned(), rows.to_string()),
            ]);
            if self.metadata_only_visits {
                meta.insert(
                    "site_visits".to_owned(),
                    serde_json::to_string(&self.visits).unwrap(),
                );
            } else {
                tensors.push((
                    "site_visits",
                    TensorView::new(Dtype::I16, vec![2], &visits).unwrap(),
                ));
            }
            if self.h_final {
                tensors.push((
                    "h_final",
                    TensorView::new(self.dtype, vec![rows, self.hidden], &h_final).unwrap(),
                ));
            }
            serialize_to_file(tensors, Some(meta), path).unwrap();
        }
    }

    const BASE: Slab = Slab {
        dtype: Dtype::F32,
        visits: [47, 41],
        metadata_only_visits: false,
        hidden: 2,
        h_final: true,
    };

    #[test]
    fn append_preserves_native_dtype_payloads_visit_order_and_metadata() {
        for dtype in [Dtype::F32, Dtype::BF16] {
            let tmp = tempfile::tempdir().unwrap();
            let dest = tmp.path().join("states.safetensors");
            let staged = tmp.path().join("incoming.safetensors");
            let slab = Slab { dtype, ..BASE };
            slab.write(&staged, 2, 0);
            let old_bytes = std::fs::read(&staged).unwrap();
            assert_eq!(
                append_d1_states_safetensors(&dest, &staged).unwrap(),
                (0, 2)
            );
            Slab {
                metadata_only_visits: true,
                ..slab
            }
            .write(&staged, 1, 1);
            let new_bytes = std::fs::read(&staged).unwrap();
            assert_eq!(
                append_d1_states_safetensors(&dest, &staged).unwrap(),
                (2, 1)
            );

            let merged = std::fs::read(&dest).unwrap();
            let tensors = SafeTensors::deserialize(&merged).unwrap();
            let before = SafeTensors::deserialize(&old_bytes).unwrap();
            let after = SafeTensors::deserialize(&new_bytes).unwrap();
            for (name, shape) in [
                ("mlp_in", vec![3, 2, 2]),
                ("resid_post", vec![3, 2, 2]),
                ("h_final", vec![3, 2]),
            ] {
                let tensor = tensors.tensor(name).unwrap();
                let left = before.tensor(name).unwrap();
                let right = after.tensor(name).unwrap();
                assert_eq!(tensor.dtype(), dtype, "{name}");
                assert_eq!(tensor.shape(), shape, "{name}");
                assert_eq!(
                    tensor.data(),
                    [left.data(), right.data()].concat(),
                    "{name}"
                );
            }
            let visits = tensors.tensor("site_visits").unwrap();
            assert_eq!(visits.dtype(), Dtype::I16);
            assert_eq!(visits.shape(), &[2]);
            assert_eq!(visits.data(), &[47, 0, 41, 0]);
            let (_, header) = SafeTensors::read_metadata(&merged).unwrap();
            let meta = header.metadata().as_ref().unwrap();
            assert_eq!(meta["source_0"], "batch 0");
            assert_eq!(meta["source_1"], "batch 1");
            assert_eq!(meta["n_anchors"], "3");
        }
    }

    #[test]
    fn partial_h_final_append_preserves_measured_rows_with_bool_mask_and_native_dtype() {
        for dtype in [Dtype::F32, Dtype::BF16] {
            // Case A: existing has h_final (2 rows), incoming lacks h_final (1 sibling row).
            let tmp = tempfile::tempdir().unwrap();
            let dest = tmp.path().join("states_a.safetensors");
            let staged = tmp.path().join("incoming_a.safetensors");
            Slab { dtype, ..BASE }.write(&staged, 2, 0);
            let old_bytes = std::fs::read(&staged).unwrap();
            assert_eq!(
                append_d1_states_safetensors(&dest, &staged).unwrap(),
                (0, 2)
            );
            Slab {
                dtype,
                h_final: false,
                ..BASE
            }
            .write(&staged, 1, 1);
            assert_eq!(
                append_d1_states_safetensors(&dest, &staged).unwrap(),
                (2, 1)
            );

            let merged = std::fs::read(&dest).unwrap();
            let st = SafeTensors::deserialize(&merged).unwrap();
            let before = SafeTensors::deserialize(&old_bytes).unwrap();
            let hf = st.tensor("h_final").unwrap();
            let hf_mask = st.tensor("h_final_present").unwrap();
            assert_eq!(hf.dtype(), dtype);
            assert_eq!(hf.shape(), &[3, 2]);
            assert_eq!(hf_mask.dtype(), Dtype::BOOL);
            assert_eq!(hf_mask.shape(), &[3]);
            assert_eq!(hf_mask.data(), &[1, 1, 0]);
            let left_hf = before.tensor("h_final").unwrap().data();
            let pad_len = if dtype == Dtype::F32 { 8 } else { 4 };
            assert_eq!(hf.data(), [left_hf, &vec![0u8; pad_len][..]].concat());

            let hyd = HydratedLabStatesBundle::from_safetensors_path(&dest).unwrap();
            assert!(hyd.h_final_row(0).unwrap().is_some());
            assert!(hyd.h_final_row(1).unwrap().is_some());
            assert!(hyd.h_final_row(2).unwrap().is_none());

            // Case B: existing lacks h_final (1 row), incoming has h_final (2 rows).
            let dest_b = tmp.path().join("states_b.safetensors");
            Slab {
                dtype,
                h_final: false,
                ..BASE
            }
            .write(&staged, 1, 0);
            assert_eq!(
                append_d1_states_safetensors(&dest_b, &staged).unwrap(),
                (0, 1)
            );
            Slab { dtype, ..BASE }.write(&staged, 2, 1);
            let right_bytes = std::fs::read(&staged).unwrap();
            assert_eq!(
                append_d1_states_safetensors(&dest_b, &staged).unwrap(),
                (1, 2)
            );
            let merged_b = std::fs::read(&dest_b).unwrap();
            let st_b = SafeTensors::deserialize(&merged_b).unwrap();
            let right_st = SafeTensors::deserialize(&right_bytes).unwrap();
            assert_eq!(st_b.tensor("h_final_present").unwrap().data(), &[0, 1, 1]);
            assert_eq!(
                st_b.tensor("h_final").unwrap().data(),
                [&vec![0u8; pad_len][..], right_st.tensor("h_final").unwrap().data()].concat()
            );
            let hyd_b = HydratedLabStatesBundle::from_safetensors_path(&dest_b).unwrap();
            assert!(hyd_b.h_final_row(0).unwrap().is_none());
            assert!(hyd_b.h_final_row(1).unwrap().is_some());
            assert!(hyd_b.h_final_row(2).unwrap().is_some());
        }
    }

    #[test]
    fn incompatible_slabs_leave_both_files_intact() {
        for (base, incoming) in [
            (
                BASE,
                Slab {
                    dtype: Dtype::BF16,
                    ..BASE
                },
            ),
            (BASE, Slab { hidden: 3, ..BASE }),
            (
                BASE,
                Slab {
                    visits: [41, 47],
                    ..BASE
                },
            ),
            (
                BASE,
                Slab {
                    visits: [41, 47],
                    metadata_only_visits: true,
                    ..BASE
                },
            ),
            (
                Slab {
                    metadata_only_visits: true,
                    visits: [47, 41],
                    ..BASE
                },
                Slab {
                    visits: [41, 47],
                    ..BASE
                },
            ),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let dest = tmp.path().join("states.safetensors");
            let staged = tmp.path().join("incoming.safetensors");
            base.write(&dest, 2, 0);
            incoming.write(&staged, 1, 1);
            let old = std::fs::read(&dest).unwrap();
            let new = std::fs::read(&staged).unwrap();
            assert!(append_d1_states_safetensors(&dest, &staged).is_err());
            assert_eq!(std::fs::read(&dest).unwrap(), old);
            assert_eq!(std::fs::read(&staged).unwrap(), new);
        }
    }
}
