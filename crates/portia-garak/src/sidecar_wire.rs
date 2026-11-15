//! `.safetensors` activation sidecar hydration and `-0.0` / finiteness canonicalization for
//! [`crate::GarakStagePlan`] and [`crate::GarakShamC1Request`] (`portia-garak::sidecar_wire`).

use crate::sham_c1::{GarakShamC1Request, GarakSlotReplayMeta, DEFAULT_SHAM_C1_SEED};
use crate::specs::{GarakRoleSplit, GarakSolverError, DEFAULT_GARAK_MAX_BG_LEAKAGE};
use crate::ActiveFamilySet;
use portia_compiler::numerics::activation_sidecar::{
    canonicalize_zero_f64, read_activation_sidecar,
};
use portia_compiler::wire::WireCartridgeManifestJson;
use serde::{Deserialize, Deserializer};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitMatrixField {
    X,
    H,
    XKeySpan,
    HKeySpan,
    XUserBg,
    HUserBg,
    HDsMlpIn,
}

impl SplitMatrixField {
    const ALL_NAMED: [(&'static str, Self); 7] = [
        ("x", Self::X),
        ("h", Self::H),
        ("x_key_span", Self::XKeySpan),
        ("h_key_span", Self::HKeySpan),
        ("x_user_bg", Self::XUserBg),
        ("h_user_bg", Self::HUserBg),
        ("h_ds_mlp_in", Self::HDsMlpIn),
    ];

    fn parse(raw: &str) -> Option<Self> {
        Self::ALL_NAMED
            .into_iter()
            .find_map(|(k, field)| (k == raw).then_some(field))
    }

    fn slot(self, split: &GarakRoleSplit) -> &Vec<Vec<f64>> {
        match self {
            Self::X => &split.x,
            Self::H => &split.h,
            Self::XKeySpan => &split.x_key_span,
            Self::HKeySpan => &split.h_key_span,
            Self::XUserBg => &split.x_user_bg,
            Self::HUserBg => &split.h_user_bg,
            Self::HDsMlpIn => &split.h_ds_mlp_in,
        }
    }

    fn slot_mut(self, split: &mut GarakRoleSplit) -> &mut Vec<Vec<f64>> {
        match self {
            Self::X => &mut split.x,
            Self::H => &mut split.h,
            Self::XKeySpan => &mut split.x_key_span,
            Self::HKeySpan => &mut split.h_key_span,
            Self::XUserBg => &mut split.x_user_bg,
            Self::HUserBg => &mut split.h_user_bg,
            Self::HDsMlpIn => &mut split.h_ds_mlp_in,
        }
    }
}

fn invalid_sc(name: &str, reason: impl Into<String>) -> GarakSolverError {
    GarakSolverError::InvalidSplit {
        name: name.to_string(),
        reason: reason.into(),
    }
}

fn parse_indexed_split_key(
    full_key: &str,
    prefix: &str,
    len: usize,
) -> Result<(usize, SplitMatrixField), GarakSolverError> {
    let rest = full_key
        .strip_prefix(prefix)
        .ok_or_else(|| invalid_sc("activations_safetensors", format!("bad prefix on `{full_key}`")))?;
    let (idx_s, field_s) = rest.split_once('.').ok_or_else(|| {
        invalid_sc(
            "activations_safetensors",
            format!("malformed split tensor key `{full_key}` (expected `{prefix}{{i}}.{{field}}`)"),
        )
    })?;
    if idx_s.is_empty()
        || !idx_s.bytes().all(|b| b.is_ascii_digit())
        || (idx_s.len() > 1 && idx_s.starts_with('0'))
    {
        return Err(invalid_sc(
            "activations_safetensors",
            format!("non-canonical split index `{idx_s}` in `{full_key}`"),
        ));
    }
    let idx = idx_s.parse::<usize>().map_err(|_| {
        invalid_sc(
            "activations_safetensors",
            format!("non-numeric split index in `{full_key}`"),
        )
    })?;
    if idx >= len {
        return Err(invalid_sc(
            "activations_safetensors",
            format!("split index {idx} in `{full_key}` out of bounds for len={len}"),
        ));
    }
    let field = SplitMatrixField::parse(field_s).ok_or_else(|| {
        invalid_sc(
            "activations_safetensors",
            format!("unknown GarakRoleSplit matrix field `{field_s}` in `{full_key}`"),
        )
    })?;
    Ok((idx, field))
}

fn canonicalize_matrix_rows(label: &str, rows: &mut [Vec<f64>]) -> Result<(), GarakSolverError> {
    for (r_idx, row) in rows.iter_mut().enumerate() {
        for (c_idx, v) in row.iter_mut().enumerate() {
            if !v.is_finite() {
                return Err(invalid_sc(
                    label,
                    format!("non-finite activation value at ({r_idx}, {c_idx})"),
                ));
            }
            *v = canonicalize_zero_f64(*v);
        }
    }
    Ok(())
}

/// Canonicalize `-0.0 -> +0.0` and reject `NaN`/`±Inf` across inline and sidecar-hydrated matrices.
pub(crate) fn canonicalize_garak_matrices(
    splits: &mut [GarakRoleSplit],
    x_lang_nuisance: &mut Option<Vec<Vec<f64>>>,
    upstream_splits: &mut [GarakRoleSplit],
    upstream_x_lang_nuisance: &mut Option<Vec<Vec<f64>>>,
) -> Result<(), GarakSolverError> {
    for (label, group) in [("splits", splits), ("upstream_splits", upstream_splits)] {
        for (i, sp) in group.iter_mut().enumerate() {
            for (f_name, field) in SplitMatrixField::ALL_NAMED {
                canonicalize_matrix_rows(&format!("{label}[{i}].{f_name}"), field.slot_mut(sp))?;
            }
        }
    }
    for (n_label, opt_nuis) in [
        ("x_lang_nuisance", x_lang_nuisance.as_mut()),
        ("upstream_x_lang_nuisance", upstream_x_lang_nuisance.as_mut()),
    ] {
        if let Some(rows) = opt_nuis {
            canonicalize_matrix_rows(n_label, rows)?;
        }
    }
    Ok(())
}

fn check_split_dims(
    label: &str,
    splits: &[GarakRoleSplit],
    expected_d: usize,
) -> Result<(), GarakSolverError> {
    for (i, sp) in splits.iter().enumerate() {
        if sp.x.is_empty() {
            return Err(invalid_sc(
                &format!("{label}[{i}].x"),
                format!("split `{}` has empty `x` rows after hydration", sp.name),
            ));
        }
        if !sp.row_ids.is_empty() && sp.row_ids.len() != sp.x.len() {
            return Err(invalid_sc(
                &format!("{label}[{i}].row_ids"),
                format!("split `{}` row_ids len ({}) != x rows ({})", sp.name, sp.row_ids.len(), sp.x.len()),
            ));
        }
        if !sp.h.is_empty() && sp.h.len() != sp.x.len() {
            return Err(invalid_sc(
                &format!("{label}[{i}].h"),
                format!("split `{}` residual `h` rows ({}) != `x` rows ({})", sp.name, sp.h.len(), sp.x.len()),
            ));
        }
        for (f_name, field) in SplitMatrixField::ALL_NAMED {
            for row in field.slot(sp) {
                if row.len() != expected_d {
                    return Err(invalid_sc(
                        &format!("{label}[{i}].{f_name}"),
                        format!("split `{}` `{f_name}` hidden_dim mismatch: expected {expected_d}, got {}", sp.name, row.len()),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Memory-map `sidecar_path` and hydrate empty matrix fields on `splits`, `x_lang_nuisance`,
/// `upstream_splits`, and `upstream_x_lang_nuisance`, failing closed on corrupt keys or dimensions.
pub(crate) fn hydrate_garak_sidecar(
    sidecar_path: &Path,
    splits: &mut [GarakRoleSplit],
    x_lang_nuisance: &mut Option<Vec<Vec<f64>>>,
    upstream_splits: &mut [GarakRoleSplit],
    upstream_x_lang_nuisance: &mut Option<Vec<Vec<f64>>>,
) -> Result<(), GarakSolverError> {
    let tensors = read_activation_sidecar(sidecar_path).map_err(|e| {
        invalid_sc(
            "activations_safetensors",
            format!("failed reading {}: {e}", sidecar_path.display()),
        )
    })?;

    for (key, rows) in tensors {
        if key == "x_lang_nuisance" {
            if x_lang_nuisance.is_none() {
                *x_lang_nuisance = Some(rows);
            }
        } else if key == "upstream_x_lang_nuisance" {
            if upstream_x_lang_nuisance.is_none() {
                *upstream_x_lang_nuisance = Some(rows);
            }
        } else if key.starts_with("splits.") {
            let (idx, field) = parse_indexed_split_key(&key, "splits.", splits.len())?;
            let dst = field.slot_mut(&mut splits[idx]);
            if dst.is_empty() {
                *dst = rows;
            }
        } else if key.starts_with("upstream_splits.") {
            let (idx, field) =
                parse_indexed_split_key(&key, "upstream_splits.", upstream_splits.len())?;
            let dst = field.slot_mut(&mut upstream_splits[idx]);
            if dst.is_empty() {
                *dst = rows;
            }
        } else {
            return Err(invalid_sc(
                "activations_safetensors",
                format!("unrecognized tensor key `{key}` in {}", sidecar_path.display()),
            ));
        }
    }

    let first_d = splits
        .first()
        .and_then(|s| s.x.first())
        .or_else(|| upstream_splits.first().and_then(|s| s.x.first()))
        .map(Vec::len)
        .filter(|&d| d > 0);
    if let Some(d) = first_d {
        check_split_dims("splits", splits, d)?;
        check_split_dims("upstream_splits", upstream_splits, d)?;
        for (n_label, opt_nuis) in [
            ("x_lang_nuisance", x_lang_nuisance.as_ref()),
            ("upstream_x_lang_nuisance", upstream_x_lang_nuisance.as_ref()),
        ] {
            if let Some(rows) = opt_nuis {
                for r in rows {
                    if r.len() != d {
                        return Err(invalid_sc(
                            n_label,
                            format!("hidden_dim mismatch: expected {d}, got {}", r.len()),
                        ));
                    }
                }
            }
        }
    }
    canonicalize_garak_matrices(
        splits,
        x_lang_nuisance,
        upstream_splits,
        upstream_x_lang_nuisance,
    )
}

const fn d_sham_seed() -> u64 {
    DEFAULT_SHAM_C1_SEED
}
const fn d_sham_leak() -> f64 {
    DEFAULT_GARAK_MAX_BG_LEAKAGE
}

#[derive(Deserialize)]
struct ShamC1RequestWire {
    reference_manifest: WireCartridgeManifestJson,
    replay_slots: Vec<GarakSlotReplayMeta>,
    #[serde(default = "d_sham_seed")]
    seed: u64,
    #[serde(default)]
    activations_safetensors: Option<PathBuf>,
    #[serde(default)]
    target_layer_idx: Option<usize>,
    #[serde(default)]
    splits: Vec<GarakRoleSplit>,
    #[serde(default)]
    upstream_splits: Vec<GarakRoleSplit>,
    #[serde(default)]
    x_lang_nuisance: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    upstream_x_lang_nuisance: Option<Vec<Vec<f64>>>,
    #[serde(default, rename = "active_rule_mask")]
    active_families: Option<ActiveFamilySet>,
    #[serde(default = "d_sham_leak")]
    max_bg_rss_leakage: f64,
}

impl<'de> Deserialize<'de> for GarakShamC1Request {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut w = ShamC1RequestWire::deserialize(deserializer)?;
        if let Some(ref sc_path) = w.activations_safetensors {
            hydrate_garak_sidecar(
                sc_path,
                &mut w.splits,
                &mut w.x_lang_nuisance,
                &mut w.upstream_splits,
                &mut w.upstream_x_lang_nuisance,
            )
            .map_err(serde::de::Error::custom)?;
        } else {
            canonicalize_garak_matrices(
                &mut w.splits,
                &mut w.x_lang_nuisance,
                &mut w.upstream_splits,
                &mut w.upstream_x_lang_nuisance,
            )
            .map_err(serde::de::Error::custom)?;
        }
        Ok(Self {
            reference_manifest: w.reference_manifest,
            replay_slots: w.replay_slots,
            seed: w.seed,
            target_layer_idx: w.target_layer_idx,
            splits: w.splits,
            upstream_splits: w.upstream_splits,
            x_lang_nuisance: w.x_lang_nuisance,
            upstream_x_lang_nuisance: w.upstream_x_lang_nuisance,
            active_families: w.active_families,
            max_bg_rss_leakage: w.max_bg_rss_leakage,
        })
    }
}
