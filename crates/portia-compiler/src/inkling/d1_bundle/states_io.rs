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
    site_visits: Vec<i16>,
    metadata: HashMap<String, String>,
    unknown_tensor: Option<String>,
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
        // Older captures can carry the ordered visit array as a JSON string in metadata.
        let legacy_visits = metadata
            .get("site_visits")
            .map(|value| {
                serde_json::from_str::<Vec<i16>>(value)
                    .map_err(|e| err(format!("invalid site_visits metadata: {e}")))
            })
            .transpose()?;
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
            .find(|name| !matches!(*name, "mlp_in" | "resid_post" | "h_final" | "site_visits"))
            .map(str::to_owned);
        Ok(Self {
            mlp_in,
            resid_post,
            h_final,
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
        Ok(Self {
            site_visits: views.site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16,
            resid_post_bf16,
            h_final_bf16,
            extra_metadata: views.metadata.into_iter().collect(),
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
    let views = StateTensorViews::read(&mmap, states_path)?;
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
    Ok(HydratedLabStatesBundle {
        n_anchors: views.mlp_in.shape()[0],
        n_sites: views.site_visits.len(),
        hidden_size: views.mlp_in.shape()[2],
        site_visits: views.site_visits.into_iter().map(|v| v as usize).collect(),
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
    if let Some(ref hf_bytes) = hf_bytes_opt {
        views.push((
            "h_final",
            TensorView::new(Dtype::BF16, vec![n_anchors, d], hf_bytes)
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
        if old.h_final.is_some() != new.h_final.is_some() {
            return Err(bundle_io_err(
                dest,
                "both slabs must agree on the presence of h_final",
            ));
        }
    }
    let first_row = old.as_ref().map_or(0, |v| v.mlp_in.shape()[0]);
    let rows = new.mlp_in.shape()[0];
    let total = first_row
        .checked_add(rows)
        .ok_or_else(|| bundle_io_err(dest, "row count overflow"))?;
    let mut metadata = old.as_ref().map(|v| v.metadata.clone()).unwrap_or_default();
    for (k, v) in &new.metadata {
        if metadata.get(k).is_some_and(|previous| previous != v)
            && k != "n_anchors"
            && k != "site_visits"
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

    let mut tensors = Vec::new();
    for (name, prior, next) in [
        ("mlp_in", old.as_ref().map(|v| &v.mlp_in), Some(&new.mlp_in)),
        (
            "resid_post",
            old.as_ref().map(|v| &v.resid_post),
            Some(&new.resid_post),
        ),
        (
            "h_final",
            old.as_ref().and_then(|v| v.h_final.as_ref()),
            new.h_final.as_ref(),
        ),
    ] {
        let Some(next) = next else { continue };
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
    fn incompatible_slabs_leave_both_files_intact() {
        for (base, incoming) in [
            (
                BASE,
                Slab {
                    h_final: false,
                    ..BASE
                },
            ),
            (
                Slab {
                    h_final: false,
                    ..BASE
                },
                BASE,
            ),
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
