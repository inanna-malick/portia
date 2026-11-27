//! Floating point decoding and the lab state slab view.

use super::bundle_io_err as skel_io_err;
use crate::inkling::InklingCompilerError;
use half::{bf16, f16};
use memmap2::MmapOptions;
use portia_core::coords::RecurrentLoopTopology;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use std::fs::File;
use std::path::Path;

pub fn decode_tensor_f64(
    view: &TensorView<'_>,
    context: &'static str,
) -> Result<(Vec<usize>, Vec<f64>), InklingCompilerError> {
    let raw = view.data();
    let vals: Vec<f64> = match view.dtype() {
        Dtype::F64 => raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8B")))
            .collect(),
        Dtype::F32 => raw
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes(c.try_into().expect("4B"))))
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
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!("unsupported floating-point dtype {other:?}"),
            });
        }
    };
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(InklingCompilerError::NonFinite { context });
    }
    Ok((view.shape().to_vec(), vals))
}

/// Memory-mapped `states.safetensors` payload from a Unified `lab-capture` / `lab-eval-patch` bundle
/// (`mlp_in: [N_anchors, n_sites, D]`, `resid_post: [N_anchors, n_sites, D]`, `site_visits: [n_sites] I16`).
#[derive(Debug, Clone)]
pub struct HydratedLabStatesBundle {
    pub n_anchors: usize,
    pub n_sites: usize,
    pub hidden_size: usize,
    pub site_visits: Vec<usize>,
    pub mlp_in_flat: Vec<f64>,
    pub resid_post_flat: Vec<f64>,
    pub h_final_flat: Option<Vec<f64>>,
    pub h_final_present: Option<Vec<bool>>,
    pub final_input_alpha_flat: Option<Vec<f64>>,
    pub final_input_alpha_cols: usize,
    pub final_input_alpha_present: Option<Vec<bool>>,
}

impl HydratedLabStatesBundle {
    /// Mmap `states.safetensors` directly into `fp64` calibration buffers (`0` JSON float ferry).
    pub fn from_safetensors_path(states_path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(states_path).map_err(|e| skel_io_err(states_path, e.to_string()))?;
        let meta = file
            .metadata()
            .map_err(|e| skel_io_err(states_path, e.to_string()))?;
        if meta.len() == 0 {
            return Err(skel_io_err(states_path, "empty states.safetensors file"));
        }
        // SAFETY: read-only mapping of an existing non-empty states.safetensors artifact.
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| skel_io_err(states_path, e.to_string()))?;
        let (_, header) = SafeTensors::read_metadata(&mmap)
            .map_err(|e| skel_io_err(states_path, format!("reading states metadata: {e}")))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| skel_io_err(states_path, format!("deserializing states.safetensors: {e}")))?;
        let st_meta = header.metadata().clone().unwrap_or_default();

        let parse_meta_visits = |key: &str| -> Result<Option<Vec<i16>>, InklingCompilerError> {
            st_meta
                .get(key)
                .map(|raw| {
                    serde_json::from_str::<Vec<i16>>(raw).map_err(|e| {
                        skel_io_err(states_path, format!("invalid {key} metadata: {e}"))
                    })
                })
                .transpose()
        };
        let meta_sv = parse_meta_visits("site_visits")?;
        let meta_vs_json = parse_meta_visits("visit_steps_json")?;
        if let (Some(ref a), Some(ref b)) = (&meta_sv, &meta_vs_json) {
            if a != b {
                return Err(skel_io_err(
                    states_path,
                    "metadata site_visits and visit_steps_json disagree",
                ));
            }
        }
        let legacy_visits = meta_sv.or(meta_vs_json);

        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps();
        let site_visits_i16: Vec<i16> = if let Ok(sv_view) = st.tensor("site_visits") {
            if sv_view.dtype() != Dtype::I16 || sv_view.shape().len() != 1 {
                return Err(skel_io_err(
                    states_path,
                    format!(
                        "expected 1D I16 `site_visits`, got {:?} {:?}",
                        sv_view.dtype(),
                        sv_view.shape()
                    ),
                ));
            }
            let n_sv = sv_view.shape()[0];
            if sv_view.data().len() != n_sv * 2 {
                return Err(skel_io_err(states_path, "corrupt `site_visits` byte length"));
            }
            let ids: Vec<i16> = sv_view
                .data()
                .chunks_exact(2)
                .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
                .collect();
            if legacy_visits.as_ref().is_some_and(|legacy| *legacy != ids) {
                return Err(skel_io_err(
                    states_path,
                    "tensor and metadata site_visits disagree",
                ));
            }
            ids
        } else {
            legacy_visits
                .ok_or_else(|| skel_io_err(states_path, "missing ordered `site_visits`"))?
        };
        let n_sites = site_visits_i16.len();
        let mut site_visits = Vec::with_capacity(n_sites);
        for v in site_visits_i16 {
            if v < 0 || (v as usize) >= max_visits {
                return Err(skel_io_err(
                    states_path,
                    format!("site_visits entry {v} out of range 0..{max_visits}"),
                ));
            }
            site_visits.push(v as usize);
        }

        let mlp_view = st
            .tensor("mlp_in")
            .map_err(|e| skel_io_err(states_path, format!("missing `mlp_in`: {e}")))?;
        let res_view = st
            .tensor("resid_post")
            .map_err(|e| skel_io_err(states_path, format!("missing `resid_post`: {e}")))?;
        if mlp_view.shape().len() != 3 || mlp_view.shape() != res_view.shape() {
            return Err(skel_io_err(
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
            return Err(skel_io_err(
                states_path,
                format!(
                    "mlp_in n_sites={} != site_visits len={n_sites}",
                    mlp_view.shape()[1]
                ),
            ));
        }
        let hidden_size = mlp_view.shape()[2];
        if hidden_size == 0 {
            return Err(skel_io_err(states_path, "hidden_size must be > 0"));
        }
        let (_, mlp_in_flat) = decode_tensor_f64(&mlp_view, "HydratedLabStatesBundle::mlp_in")?;
        let (_, resid_post_flat) =
            decode_tensor_f64(&res_view, "HydratedLabStatesBundle::resid_post")?;

        let decode_bool_mask =
            |name: &str, expected_len: usize| -> Result<Option<Vec<bool>>, InklingCompilerError> {
                let Ok(mask_view) = st.tensor(name) else {
                    return Ok(None);
                };
                if mask_view.dtype() != Dtype::BOOL || mask_view.shape() != [expected_len] {
                    return Err(skel_io_err(
                        states_path,
                        format!(
                            "expected BOOL `{name}` [{expected_len}], got {:?} {:?}",
                            mask_view.dtype(),
                            mask_view.shape()
                        ),
                    ));
                }
                let mut mask = Vec::with_capacity(expected_len);
                for &b in mask_view.data() {
                    match b {
                        0 => mask.push(false),
                        1 => mask.push(true),
                        other => {
                            return Err(skel_io_err(
                                states_path,
                                format!("corrupt BOOL byte {other} in `{name}`"),
                            ));
                        }
                    }
                }
                Ok(Some(mask))
            };

        let h_final_flat = if let Ok(hf_view) = st.tensor("h_final") {
            if hf_view.shape() != [n_anchors, hidden_size] {
                return Err(skel_io_err(
                    states_path,
                    format!(
                        "expected `h_final` shape [{n_anchors}, {hidden_size}], got {:?}",
                        hf_view.shape()
                    ),
                ));
            }
            Some(decode_tensor_f64(&hf_view, "HydratedLabStatesBundle::h_final")?.1)
        } else {
            None
        };
        let raw_hf_mask = decode_bool_mask("h_final_present", n_anchors)?;
        if raw_hf_mask.is_some() && h_final_flat.is_none() {
            return Err(skel_io_err(
                states_path,
                "`h_final_present` tensor exists without `h_final`",
            ));
        }
        let h_final_present = match (&h_final_flat, raw_hf_mask) {
            (Some(_), Some(mask)) => Some(mask),
            (Some(_), None) => Some(vec![true; n_anchors]),
            (None, None) => None,
            (None, Some(_)) => unreachable!(),
        };

        let (final_input_alpha_flat, final_input_alpha_cols) =
            if let Ok(alpha_view) = st.tensor("final_input_alpha") {
                let cols = match alpha_view.shape() {
                    [rows] if *rows == n_anchors => 1usize,
                    [rows, c] if *rows == n_anchors && *c >= 1 => *c,
                    other => {
                        return Err(skel_io_err(
                            states_path,
                            format!(
                                "expected `final_input_alpha` shape [{n_anchors}] or [{n_anchors}, C], got {other:?}"
                            ),
                        ));
                    }
                };
                (
                    Some(
                        decode_tensor_f64(
                            &alpha_view,
                            "HydratedLabStatesBundle::final_input_alpha",
                        )?
                        .1,
                    ),
                    cols,
                )
            } else {
                (None, 0usize)
            };
        let raw_alpha_mask = decode_bool_mask("final_input_alpha_present", n_anchors)?;
        if raw_alpha_mask.is_some() && final_input_alpha_flat.is_none() {
            return Err(skel_io_err(
                states_path,
                "`final_input_alpha_present` tensor exists without `final_input_alpha`",
            ));
        }
        let final_input_alpha_present = match (&final_input_alpha_flat, raw_alpha_mask) {
            (Some(_), Some(mask)) => Some(mask),
            (Some(_), None) => Some(vec![true; n_anchors]),
            (None, None) => None,
            (None, Some(_)) => unreachable!(),
        };

        Ok(Self {
            n_anchors,
            n_sites,
            hidden_size,
            site_visits,
            mlp_in_flat,
            resid_post_flat,
            h_final_flat,
            h_final_present,
            final_input_alpha_flat,
            final_input_alpha_cols,
            final_input_alpha_present,
        })
    }

    pub fn h_final_row(
        &self,
        anchor_id: usize,
    ) -> Result<Option<&[f64]>, InklingCompilerError> {
        if anchor_id >= self.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::h_final_row",
                reason: format!(
                    "anchor_id={anchor_id} out of bounds ({})",
                    self.n_anchors
                ),
            });
        }
        if let Some(ref mask) = self.h_final_present {
            if mask.len() != self.n_anchors {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedLabStatesBundle::h_final_present",
                    expected: self.n_anchors,
                    actual: mask.len(),
                });
            }
            if !mask[anchor_id] {
                return Ok(None);
            }
        }
        let Some(ref hf) = self.h_final_flat else {
            return Ok(None);
        };
        if hf.len() != self.n_anchors * self.hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "HydratedLabStatesBundle::h_final_flat",
                expected: self.n_anchors * self.hidden_size,
                actual: hf.len(),
            });
        }
        let base = anchor_id * self.hidden_size;
        Ok(Some(&hf[base..base + self.hidden_size]))
    }

    pub fn final_input_alpha_row(
        &self,
        anchor_id: usize,
    ) -> Result<Option<&[f64]>, InklingCompilerError> {
        if anchor_id >= self.n_anchors {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::final_input_alpha_row",
                reason: format!(
                    "anchor_id={anchor_id} out of bounds ({})",
                    self.n_anchors
                ),
            });
        }
        if let Some(ref mask) = self.final_input_alpha_present {
            if mask.len() != self.n_anchors {
                return Err(InklingCompilerError::DimensionMismatch {
                    context: "HydratedLabStatesBundle::final_input_alpha_present",
                    expected: self.n_anchors,
                    actual: mask.len(),
                });
            }
            if !mask[anchor_id] {
                return Ok(None);
            }
        }
        let Some(ref flat) = self.final_input_alpha_flat else {
            return Ok(None);
        };
        let cols = self.final_input_alpha_cols;
        if cols == 0 || flat.len() != self.n_anchors * cols {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "HydratedLabStatesBundle::final_input_alpha_flat",
                expected: self.n_anchors * cols.max(1),
                actual: flat.len(),
            });
        }
        let base = anchor_id * cols;
        Ok(Some(&flat[base..base + cols]))
    }

    #[must_use]
    pub fn visit_slot(&self, visit_step: usize) -> Option<usize> {
        self.site_visits.iter().position(|&v| v == visit_step)
    }

    pub fn mlp_in_row(
        &self,
        anchor_id: usize,
        site_slot: usize,
    ) -> Result<&[f64], InklingCompilerError> {
        if anchor_id >= self.n_anchors || site_slot >= self.n_sites {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::mlp_in_row",
                reason: format!(
                    "index (anchor_id={anchor_id}, site_slot={site_slot}) out of bounds ({}, {})",
                    self.n_anchors, self.n_sites
                ),
            });
        }
        let base = (anchor_id * self.n_sites + site_slot) * self.hidden_size;
        Ok(&self.mlp_in_flat[base..base + self.hidden_size])
    }

    pub fn resid_post_row(
        &self,
        anchor_id: usize,
        site_slot: usize,
    ) -> Result<&[f64], InklingCompilerError> {
        if anchor_id >= self.n_anchors || site_slot >= self.n_sites {
            return Err(InklingCompilerError::InvalidSpec {
                context: "HydratedLabStatesBundle::resid_post_row",
                reason: format!(
                    "index (anchor_id={anchor_id}, site_slot={site_slot}) out of bounds ({}, {})",
                    self.n_anchors, self.n_sites
                ),
            });
        }
        let base = (anchor_id * self.n_sites + site_slot) * self.hidden_size;
        Ok(&self.resid_post_flat[base..base + self.hidden_size])
    }
}
