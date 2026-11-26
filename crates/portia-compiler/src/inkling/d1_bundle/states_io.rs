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

/// Raw `bfloat16` activation payload written to or read from `states.safetensors`.
#[derive(Debug, Clone, PartialEq)]
pub struct D1StatesTensors {
    pub site_visits: Vec<i16>,
    pub n_anchors: usize,
    pub hidden_size: usize,
    pub mlp_in_bf16: Vec<bf16>,
    pub resid_post_bf16: Vec<bf16>,
    pub h_final_bf16: Option<Vec<bf16>>,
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
        Ok(Self {
            site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16: mlp_in.iter().copied().map(bf16::from_f32).collect(),
            resid_post_bf16: resid_post.iter().copied().map(bf16::from_f32).collect(),
            h_final_bf16,
            extra_metadata: BTreeMap::new(),
        })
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
        let (_, hdr_meta) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| bundle_io_err(path, format!("reading safetensors metadata: {e}")))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| bundle_io_err(path, format!("deserializing safetensors: {e}")))?;

        let mut extra_metadata = BTreeMap::new();
        if let Some(m) = hdr_meta.metadata() {
            for (k, v) in m {
                extra_metadata.insert(k.clone(), v.clone());
            }
        }

        let sv_view = st
            .tensor("site_visits")
            .map_err(|e| bundle_io_err(path, format!("missing `site_visits`: {e}")))?;
        if sv_view.dtype() != Dtype::I16 || sv_view.shape().len() != 1 {
            return Err(bundle_io_err(
                path,
                format!(
                    "expected 1D I16 `site_visits`, got {:?} {:?}",
                    sv_view.dtype(),
                    sv_view.shape()
                ),
            ));
        }
        let n_sites = sv_view.shape()[0];
        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
        let mut site_visits = Vec::with_capacity(n_sites);
        for chunk in sv_view.data().chunks_exact(2) {
            let sv = i16::from_le_bytes([chunk[0], chunk[1]]);
            if sv < 0 || sv >= max_visits {
                return Err(bundle_io_err(
                    path,
                    format!("site_visits entry {sv} out of range 0..{max_visits}"),
                ));
            }
            site_visits.push(sv);
        }

        let mlp_view = st
            .tensor("mlp_in")
            .map_err(|e| bundle_io_err(path, format!("missing `mlp_in`: {e}")))?;
        let res_view = st
            .tensor("resid_post")
            .map_err(|e| bundle_io_err(path, format!("missing `resid_post`: {e}")))?;
        if mlp_view.shape().len() != 3
            || mlp_view.shape() != res_view.shape()
            || mlp_view.shape()[1] != n_sites
        {
            return Err(bundle_io_err(
                path,
                format!(
                    "mismatched 3D shapes: mlp_in={:?}, resid_post={:?}, n_sites={n_sites}",
                    mlp_view.shape(),
                    res_view.shape()
                ),
            ));
        }
        let n_anchors = mlp_view.shape()[0];
        let hidden_size = mlp_view.shape()[2];
        if hidden_size == 0 {
            return Err(bundle_io_err(path, "hidden_size must be >= 1"));
        }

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

        let mlp_in_bf16 = decode_bf16_vec(&mlp_view, "D1StatesTensors::mlp_in")?;
        let resid_post_bf16 = decode_bf16_vec(&res_view, "D1StatesTensors::resid_post")?;
        let h_final_bf16 = if let Ok(hf_view) = st.tensor("h_final") {
            if hf_view.shape() != [n_anchors, hidden_size] {
                return Err(bundle_io_err(
                    path,
                    format!("invalid `h_final` shape {:?}", hf_view.shape()),
                ));
            }
            Some(decode_bf16_vec(&hf_view, "D1StatesTensors::h_final")?)
        } else {
            None
        };

        Ok(Self {
            site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16,
            resid_post_bf16,
            h_final_bf16,
            extra_metadata,
        })
    }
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
    let st = SafeTensors::deserialize(&mmap)
        .map_err(|e| bundle_io_err(states_path, format!("deserializing states.safetensors: {e}")))?;

    let sv_view = st
        .tensor("site_visits")
        .map_err(|e| bundle_io_err(states_path, format!("missing `site_visits`: {e}")))?;
    if sv_view.dtype() != Dtype::I16 || sv_view.shape().len() != 1 {
        return Err(bundle_io_err(
            states_path,
            format!(
                "expected 1D I16 `site_visits`, got {:?} {:?}",
                sv_view.dtype(),
                sv_view.shape()
            ),
        ));
    }
    let n_sites = sv_view.shape()[0];
    if sv_view.data().len() != n_sites * 2 {
        return Err(bundle_io_err(
            states_path,
            "corrupt `site_visits` byte length",
        ));
    }
    let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps();
    let mut site_visits = Vec::with_capacity(n_sites);
    for chunk in sv_view.data().chunks_exact(2) {
        let v = i16::from_le_bytes([chunk[0], chunk[1]]);
        if v < 0 || (v as usize) >= max_visits {
            return Err(bundle_io_err(
                states_path,
                format!("site_visits entry {v} out of range 0..{max_visits}"),
            ));
        }
        site_visits.push(v as usize);
    }

    let mlp_view = st
        .tensor("mlp_in")
        .map_err(|e| bundle_io_err(states_path, format!("missing `mlp_in`: {e}")))?;
    let res_view = st
        .tensor("resid_post")
        .map_err(|e| bundle_io_err(states_path, format!("missing `resid_post`: {e}")))?;
    if mlp_view.shape().len() != 3 || mlp_view.shape() != res_view.shape() {
        return Err(bundle_io_err(
            states_path,
            format!(
                "mismatched 3D shapes: mlp_in={:?}, resid_post={:?}",
                mlp_view.shape(),
                res_view.shape()
            ),
        ));
    }
    let n_anchors = mlp_view.shape()[0];
    if mlp_view.shape()[1] != n_sites {
        return Err(bundle_io_err(
            states_path,
            format!(
                "mlp_in n_sites={} != site_visits len={n_sites}",
                mlp_view.shape()[1]
            ),
        ));
    }
    let hidden_size = mlp_view.shape()[2];
    if hidden_size == 0 {
        return Err(bundle_io_err(states_path, "hidden_size must be > 0"));
    }

    let mlp_in_flat = decode_view_f64_checked(&mlp_view, states_path, "HydratedLabStatesBundle::mlp_in")?;
    let resid_post_flat =
        decode_view_f64_checked(&res_view, states_path, "HydratedLabStatesBundle::resid_post")?;
    let h_final_flat = if let Ok(hf_view) = st.tensor("h_final") {
        if hf_view.shape() != [n_anchors, hidden_size] {
            return Err(bundle_io_err(
                states_path,
                format!(
                    "expected `h_final` shape [{n_anchors}, {hidden_size}], got {:?}",
                    hf_view.shape()
                ),
            ));
        }
        Some(decode_view_f64_checked(
            &hf_view,
            states_path,
            "HydratedLabStatesBundle::h_final",
        )?)
    } else {
        None
    };

    Ok(HydratedLabStatesBundle {
        n_anchors,
        n_sites,
        hidden_size,
        site_visits,
        mlp_in_flat,
        resid_post_flat,
        h_final_flat,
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
    let hf_bytes_opt = match &states.h_final_bf16 {
        Some(hf) => {
            if hf.len() != n_anchors * d {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "write_states::h_final",
                    expected: n_anchors * d,
                    actual: hf.len(),
                });
            }
            Some(encode_bf16(hf, "write_states::h_final")?)
        }
        None => None,
    };

    let mut meta = HashMap::new();
    for (k, v) in &states.extra_metadata {
        meta.insert(k.clone(), v.clone());
    }
    meta.insert(
        "schema_version".to_string(),
        D1_BUNDLE_SCHEMA_VERSION.to_string(),
    );
    meta.insert("n_anchors".to_string(), n_anchors.to_string());
    meta.insert("n_sites".to_string(), n_sites.to_string());
    meta.insert("hidden_size".to_string(), d.to_string());

    let tmp = sibling_tmp_path(dest);
    let ser_res = (|| -> Result<(), InklingCompilerError> {
        let mut views = vec![
            (
                "mlp_in",
                TensorView::new(Dtype::BF16, vec![n_anchors, n_sites, d], &mlp_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ),
            (
                "resid_post",
                TensorView::new(Dtype::BF16, vec![n_anchors, n_sites, d], &res_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ),
            (
                "site_visits",
                TensorView::new(Dtype::I16, vec![n_sites], &sv_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ),
        ];
        if let Some(ref hf_bytes) = hf_bytes_opt {
            views.push((
                "h_final",
                TensorView::new(Dtype::BF16, vec![n_anchors, d], hf_bytes)
                    .map_err(|e| bundle_io_err(&tmp, e.to_string()))?,
            ));
        }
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
