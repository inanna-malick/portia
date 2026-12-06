//! `.safetensors` activation sidecar hydration, `R2-23` single-FD raw+logical SHA-256 binding,
//! mixed inline+sidecar rejection, dimension consistency validation, and zero-ferry canonical
//! `capture_sha256` digest computation (`cartridge_compile::prepare::sidecar_hydration`).

use crate::cartridge_compile::{CompileCartridgeInputSpec, CompilerWeightGeometrySpec};
use crate::cartridge_compile::gpu_fit::VerifiedActivationSidecar;
use crate::error::V2CompilerError;
use crate::ir::{bind_and_verify_activation_sidecar, SidecarBindingReceipt};
use crate::numerics::activation_sidecar::canonicalize_zero_f64;
use crate::wire::layer::{parse_canonical_layer_key, LayerMap};
use anyhow::{bail, Context, Result};
use portia_core::LayerIndex;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

fn parse_layer_suffix(tensor_name: &str, prefix: &str, sidecar_path: &Path) -> Result<LayerIndex> {
    let raw = tensor_name
        .strip_prefix(prefix)
        .ok_or_else(|| anyhow::anyhow!("internal prefix mismatch on {tensor_name:?}"))?;
    parse_canonical_layer_key(raw).map_err(|reason| {
        anyhow::anyhow!(
            "invalid layer suffix in tensor `{tensor_name}` of activation sidecar {}: {reason}",
            sidecar_path.display()
        )
    })
}

fn canonicalize_rows_in_place(label: &str, rows: &mut [Vec<f64>]) -> Result<()> {
    for (r_idx, row) in rows.iter_mut().enumerate() {
        for (c_idx, v) in row.iter_mut().enumerate() {
            if !v.is_finite() {
                bail!("non-finite activation value at ({r_idx}, {c_idx}) in `{label}`");
            }
            *v = canonicalize_zero_f64(*v);
        }
    }
    Ok(())
}

fn canonicalize_capture_matrices_in_place(spec: &mut CompileCartridgeInputSpec) -> Result<()> {
    for (lk, rows) in &mut spec.activations {
        canonicalize_rows_in_place(&format!("activations.{lk}"), rows)?;
    }
    if let Some(ref mut res_map) = spec.residuals {
        for (lk, rows) in res_map {
            canonicalize_rows_in_place(&format!("residuals.{lk}"), rows)?;
        }
    }
    Ok(())
}

/// Resolve `spec.activations_safetensors` (relative to `input_json.parent()`), reject mixed
/// inline+sidecar matrices fail-closed, verify optional `SidecarBindingReceipt` /
/// `activations_safetensors_sha256` on a single open FD (`R2-23`), hydrate capture + geometry
/// matrices, and canonicalize `-0.0 -> +0.0`.
pub fn hydrate_and_verify_sql_sidecar(
    spec: &mut CompileCartridgeInputSpec,
    input_json: &Path,
    expected_binding: Option<&SidecarBindingReceipt>,
) -> Result<Option<SidecarBindingReceipt>> {
    hydrate_sidecar(spec, input_json, expected_binding, None)
}

fn hydrate_sidecar(
    spec: &mut CompileCartridgeInputSpec,
    input_json: &Path,
    expected_binding: Option<&SidecarBindingReceipt>,
    verified: Option<&VerifiedActivationSidecar>,
) -> Result<Option<SidecarBindingReceipt>> {
    let Some(ref rel_or_abs) = spec.activations_safetensors else {
        if spec.activations_safetensors_sha256.is_some() || expected_binding.is_some() {
            bail!(
                "capture {} specifies a sidecar SHA-256 binding without `activations_safetensors`",
                input_json.display()
            );
        }
        if let Some(pairs) = &spec.sibling_pairs {
            pairs.validate(spec, &spec.activations, &Default::default())?;
        }
        spec.fit_evidence.verify_semantic_binding(None)?;
        canonicalize_capture_matrices_in_place(spec)?;
        return Ok(None);
    };

    if !spec.activations.is_empty() {
        bail!(
            "capture {} mixes inline `activations` with `activations_safetensors` sidecar (mixed inline+sidecar JSON is forbidden)",
            input_json.display()
        );
    }
    if spec.residuals.as_ref().is_some_and(|m| !m.is_empty()) {
        bail!(
            "capture {} mixes inline `residuals` with `activations_safetensors` sidecar (mixed inline+sidecar JSON is forbidden)",
            input_json.display()
        );
    }

    let sidecar_path = if rel_or_abs.is_relative() {
        match input_json.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(parent) => parent.join(rel_or_abs),
            None => rel_or_abs.clone(),
        }
    } else {
        rel_or_abs.clone()
    };

    if let (Some(inline_sha), Some(binding)) =
        (spec.activations_safetensors_sha256.as_deref(), expected_binding)
    {
        if !inline_sha.trim().eq_ignore_ascii_case(binding.raw_safetensors_sha256.trim()) {
            return Err(anyhow::Error::new(V2CompilerError::SidecarBindingMismatch {
                path: sidecar_path.display().to_string(),
                expected: binding.raw_safetensors_sha256.clone(),
                actual: inline_sha.to_string(),
            }));
        }
    }

    let exp_raw = expected_binding
        .map(|b| b.raw_safetensors_sha256.as_str())
        .or(spec.activations_safetensors_sha256.as_deref());
    let exp_logical = expected_binding.map(|b| b.logical_capture_sha256.as_str());

    let (mut receipt, mut tensors) = if let Some(snapshot) = verified {
        snapshot.verify_binding(&sidecar_path, exp_raw, exp_logical)?;
        (snapshot.receipt().clone(), snapshot.geometry().clone())
    } else {
        match bind_and_verify_activation_sidecar(&sidecar_path, exp_raw, exp_logical) {
            Ok(pair) => pair,
            Err(e @ V2CompilerError::SidecarBindingMismatch { .. }) => {
                return Err(anyhow::Error::new(e));
            }
            Err(e) => {
                return Err(anyhow::Error::new(e)).with_context(|| {
                    format!(
                        "failed loading `activations_safetensors` sidecar {} referenced by {}",
                        sidecar_path.display(),
                        input_json.display()
                    )
                });
            }
        }
    };
    let semantic_source=tensors.remove("semantic_history_sha256");
    spec.fit_evidence.verify_semantic_binding(semantic_source.as_deref())?;
    receipt.sidecar_rel_path = rel_or_abs.to_string_lossy().into_owned();

    let mut lanes: [LayerMap<Vec<Vec<f64>>>; 2] = Default::default();
    let mut sc_act: LayerMap<Vec<Vec<f64>>> = BTreeMap::new();
    let mut sc_res: LayerMap<Vec<Vec<f64>>> = BTreeMap::new();
    let mut sc_geom: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();

    for (name, rows) in tensors {
        if name.starts_with("activations.") {
            sc_act.insert(parse_layer_suffix(&name, "activations.", &sidecar_path)?, rows);
        } else if name.starts_with("sibling_pairs.post_pos_mean.") {
            lanes[0].insert(parse_layer_suffix(&name, "sibling_pairs.post_pos_mean.", &sidecar_path)?, rows);
        } else if name.starts_with("sibling_pairs.post_neg_mean.") {
            lanes[1].insert(parse_layer_suffix(&name, "sibling_pairs.post_neg_mean.", &sidecar_path)?, rows);
        } else if name.starts_with("residuals.") {
            sc_res.insert(parse_layer_suffix(&name, "residuals.", &sidecar_path)?, rows);
        } else if name.starts_with("geometry.") {
            sc_geom.insert(name, rows);
        } else {
            bail!(
                "unexpected tensor key `{name}` in SQL activation sidecar {} \
                 (expected `activations.<layer>`, `residuals.<layer>`, `background_activations.<layer>`, `sibling_pairs.post_{{pos,neg}}_mean.<layer>`, or `geometry.*`)",
                sidecar_path.display()
            );
        }
    }

    let tape_only_sidecar = sc_act.is_empty()
        && sc_res.is_empty()
        && lanes.iter().all(BTreeMap::is_empty)
        && !spec.fit_evidence.physical_histories.is_empty();
    if sc_act.is_empty() && !tape_only_sidecar {
        bail!(
            "activation sidecar {} contains no `activations.<layer>` tensors",
            sidecar_path.display()
        );
    }

    match &spec.sibling_pairs {
        Some(pairs) => pairs.validate(spec, &sc_act, &lanes)?,
        None if lanes.iter().any(|sign| !sign.is_empty()) => bail!("sibling lane tensors require verified pair records"),
        None => {}
    }

    spec.activations = sc_act;
    if !sc_res.is_empty() {
        spec.residuals = Some(sc_res);
    }

    if !sc_geom.is_empty() {
        let sc_desc = sidecar_path.display().to_string();
        let geom = spec.compiler_weight_geometry.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "sidecar {sc_desc} contains `geometry.*` tensors while `compiler_weight_geometry` metadata is absent"
            )
        })?;
        geom.restore_safetensors_matrices(sc_geom, &sc_desc)?;
    }

    canonicalize_capture_matrices_in_place(spec)?;
    Ok(Some(receipt))
}

/// Resolve `spec.activations_safetensors` (relative to `input_json.parent()`), hydrate empty
/// inline `activations`, `residuals`, and `background_activations` maps fail-closed (rejecting
/// mixed inline+sidecar JSON), verify `activations_safetensors_sha256` if set, and canonicalize
/// `-0.0 -> +0.0` across all capture matrices.
pub(crate) fn hydrate_sql_sidecar_if_present(
    spec: &mut CompileCartridgeInputSpec,
    input_json: &Path,
) -> Result<()> {
    let expected = declared_sidecar(spec)?;
    hydrate_and_verify_sql_sidecar(spec, input_json, expected.as_ref()).map(|_| ())
}

fn declared_sidecar(spec: &CompileCartridgeInputSpec) -> Result<Option<SidecarBindingReceipt>> {
    #[derive(serde::Deserialize)]
    struct PlanBindings {
        #[serde(default)]
        sidecar_bindings: Vec<SidecarBindingReceipt>,
    }
    let bindings = spec.lowered_circuit_plan.as_ref().map(|raw| serde_json::from_str::<PlanBindings>(raw.get()))
        .transpose()?.map(|plan| plan.sidecar_bindings).unwrap_or_default();
    Ok(match bindings.as_slice() {
        [] => None,
        [receipt] if spec.activations_safetensors.as_deref() == Some(Path::new(&receipt.sidecar_rel_path)) => Some(receipt.clone()),
        _ => bail!("capture sidecar path does not identify the SQL plan's activation receipt"),
    })
}

pub(crate) fn hydrate_sql_sidecar_from_snapshot(
    spec: &mut CompileCartridgeInputSpec,
    input_json: &Path,
    snapshot: &VerifiedActivationSidecar,
) -> Result<()> {
    let expected = declared_sidecar(spec)?.context("bound SQL readout hydration requires its authored activation receipt")?;
    if &expected != snapshot.declared() {
        bail!("sidecar snapshot belongs to a different SQL plan binding");
    }
    hydrate_sidecar(spec, input_json, Some(&expected), Some(snapshot)).map(|_| ())
}

fn feed_matrix_f64(hasher: &mut Sha256, label: &str, rows: &[Vec<f64>]) -> Result<()> {
    hasher.update((rows.len() as u64).to_le_bytes());
    for (r_idx, row) in rows.iter().enumerate() {
        hasher.update((row.len() as u64).to_le_bytes());
        for (c_idx, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                bail!("non-finite activation value at ({r_idx}, {c_idx}) in `{label}`");
            }
            hasher.update(canonicalize_zero_f64(v).to_le_bytes());
        }
    }
    Ok(())
}

fn feed_layer_map_f64(
    hasher: &mut Sha256,
    tag: &[u8],
    label: &str,
    map: &LayerMap<Vec<Vec<f64>>>,
) -> Result<()> {
    hasher.update(tag);
    hasher.update((map.len() as u64).to_le_bytes());
    for (lk, rows) in map {
        hasher.update((lk.get() as u64).to_le_bytes());
        feed_matrix_f64(hasher, &format!("{label}.{lk}"), rows)?;
    }
    Ok(())
}

fn canonicalize_json_numbers(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::String(_) => {}
        serde_json::Value::Number(n) => {
            if !n.is_i64() && !n.is_u64() && n.as_f64() == Some(0.0) {
                *n = serde_json::Number::from_f64(0.0).expect("0.0 is finite JSON number");
            }
        }
        serde_json::Value::Array(arr) => arr.iter_mut().for_each(canonicalize_json_numbers),
        serde_json::Value::Object(map) => map.values_mut().for_each(canonicalize_json_numbers),
    }
}

/// Compute a representation-invariant `SHA-256` over `spec`'s non-matrix metadata JSON plus raw
/// IEEE-754 `f64` matrix bytes (`O(1)` `mem::take` swap across activation, residual, background,
/// and `CompilerWeightGeometrySpec` 2D matrices; canonicalizes `-0.0 -> +0.0`, rejecting `NaN`/`±Inf`
/// fail-closed without allocating `serde_json::Value` trees over 200+ MB geometry tables).
pub fn compute_canonical_capture_sha256(spec: &mut CompileCartridgeInputSpec) -> Result<String> {
    canonicalize_capture_matrices_in_place(spec)?;
    let acts = std::mem::take(&mut spec.activations);
    let res = spec.residuals.take();
    let sc_path = spec.activations_safetensors.take();
    let sc_sha = spec.activations_safetensors_sha256.take();
    let mut geom_mats = spec
        .compiler_weight_geometry
        .as_mut()
        .map(CompilerWeightGeometrySpec::take_safetensors_matrices);

    let meta_result = serde_json::to_value(&*spec).and_then(|mut v| {
        canonicalize_json_numbers(&mut v);
        serde_json::to_vec(&v)
    });

    let mut geom_canon_err: Option<anyhow::Error> = None;
    if let Some(ref mut gm) = geom_mats {
        for (name, rows) in gm.iter_mut() {
            if let Err(e) = canonicalize_rows_in_place(name, rows) {
                geom_canon_err = Some(e);
                break;
            }
        }
    }

    let mut hasher = Sha256::new();
    let hash_geom_res: Result<()> = match geom_canon_err {
        Some(e) => Err(e),
        None => {
            if let Ok(ref meta_bytes) = meta_result {
                hasher.update(b"portia_capture_v2_canonical\0");
                hasher.update((meta_bytes.len() as u64).to_le_bytes());
                hasher.update(meta_bytes);
                if let Some(ref gm) = geom_mats {
                    hasher.update(b"geometry_matrices\0");
                    hasher.update((gm.len() as u64).to_le_bytes());
                    for (name, rows) in gm {
                        hasher.update((name.len() as u64).to_le_bytes());
                        hasher.update(name.as_bytes());
                        feed_matrix_f64(&mut hasher, name, rows)?;
                    }
                } else {
                    hasher.update(b"geometry_none\0");
                }
            }
            Ok(())
        }
    };

    spec.activations = acts;
    spec.residuals = res;
    spec.activations_safetensors = sc_path;
    spec.activations_safetensors_sha256 = sc_sha;
    if let (Some(geom), Some(gm)) = (spec.compiler_weight_geometry.as_mut(), geom_mats) {
        geom.restore_safetensors_matrices(gm, "<in-memory-canonical-sha256>")?;
    }

    let _ = meta_result.context("failed to serialize CompileCartridgeInputSpec metadata")?;
    hash_geom_res?;
    feed_layer_map_f64(&mut hasher, b"activations\0", "activations", &spec.activations)?;
    match spec.residuals {
        Some(ref r_map) if !r_map.is_empty() => {
            feed_layer_map_f64(&mut hasher, b"residuals_some\0", "residuals", r_map)?;
        }
        Some(_) | None => hasher.update(b"residuals_none\0"),
    }
    hasher.update(b"bg_none\0");
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;

    #[test]
    fn canonical_sha256_unifies_neg_zero_and_pos_zero_and_rejects_non_finite_or_bad_layer_keys() {
        let dir = tempfile::tempdir().unwrap();
        let l22 = LayerIndex::new(22);
        let mk_spec = |z: f64| CompileCartridgeInputSpec {
            activations: BTreeMap::from([(l22, vec![vec![z, 1.5, z, -2.25]])]),
            residuals: Some(BTreeMap::from([(l22, vec![vec![z, 6.0, 0.0, -9.0]])])),
            ..CompileCartridgeInputSpec::default()
        };
        assert_eq!((-0.0_f64).to_bits(), 0x8000_0000_0000_0000);
        let (mut spec_neg, mut spec_pos) = (mk_spec(-0.0), mk_spec(0.0));
        let (sha_neg, sha_pos) = (
            compute_canonical_capture_sha256(&mut spec_neg).unwrap(),
            compute_canonical_capture_sha256(&mut spec_pos).unwrap(),
        );
        assert_eq!(sha_neg, sha_pos);
        assert_eq!(spec_neg.activations[&l22][0][0].to_bits(), 0);

        let sc_path = dir.path().join("neg_zero.safetensors");
        let (raw_act, raw_res) = (
            vec![vec![-0.0_f64, 1.5, -0.0, -2.25]],
            vec![vec![-0.0_f64, 6.0, -0.0, -9.0]],
        );
        write_f64_row_matrices_sidecar(
            &sc_path,
            &BTreeMap::from([
                ("activations.22".into(), raw_act.as_slice()),
                ("residuals.22".into(), raw_res.as_slice()),
            ]),
        )
        .unwrap();
        let mut sc_spec = CompileCartridgeInputSpec {
            activations_safetensors: Some(sc_path.clone()),
            ..CompileCartridgeInputSpec::default()
        };
        let dummy = dir.path().join("cap.json");
        let rcpt = hydrate_and_verify_sql_sidecar(&mut sc_spec, &dummy, None)
            .unwrap()
            .unwrap();
        sc_spec.activations_safetensors_sha256 = Some(rcpt.raw_safetensors_sha256.clone());
        assert_eq!(compute_canonical_capture_sha256(&mut sc_spec).unwrap(), sha_pos);

        // Mixed inline + sidecar JSON must fail closed:
        let mut mixed = CompileCartridgeInputSpec {
            activations_safetensors: Some(sc_path.clone()),
            activations: BTreeMap::from([(l22, raw_act.clone())]),
            ..CompileCartridgeInputSpec::default()
        };
        assert!(hydrate_sql_sidecar_if_present(&mut mixed, &dummy).is_err());

        // Tampered raw SHA-256 must surface SidecarBindingMismatch:
        let mut bad_sha_spec = CompileCartridgeInputSpec {
            activations_safetensors: Some(sc_path),
            activations_safetensors_sha256: Some("0".repeat(64)),
            ..CompileCartridgeInputSpec::default()
        };
        let err = hydrate_sql_sidecar_if_present(&mut bad_sha_spec, &dummy).unwrap_err();
        assert!(matches!(
            err.downcast_ref::<V2CompilerError>(),
            Some(V2CompilerError::SidecarBindingMismatch { .. })
        ));

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_spec = spec_pos.clone();
            bad_spec.activations.get_mut(&l22).unwrap()[0][1] = bad;
            assert!(compute_canonical_capture_sha256(&mut bad_spec).is_err());
        }

        let bad_key_sc = dir.path().join("bad_layer_key.safetensors");
        write_f64_row_matrices_sidecar(
            &bad_key_sc,
            &BTreeMap::from([("activations.022".into(), raw_act.as_slice())]),
        )
        .unwrap();
        let mut bad_key_spec = CompileCartridgeInputSpec {
            activations_safetensors: Some(bad_key_sc),
            ..CompileCartridgeInputSpec::default()
        };
        assert!(hydrate_sql_sidecar_if_present(&mut bad_key_spec, &dummy).is_err());
    }

    #[test]
    fn geometry_and_seal_sidecar_hydrates_only_when_physical_histories_are_present() {
        use crate::cartridge_compile::gpu_fit::{
            AcquisitionMount, EvidenceFold, EvidenceRole, FitEvidence, PhysicalFitHistories,
        };
        use crate::lowering::{CaptureBankSpan, CaptureHistory};
        use portia_core::CartridgeBank;

        let dir = tempfile::tempdir().unwrap();
        let dummy = dir.path().join("tape_only.json");
        let sc_path = dir.path().join("tape_only.json.activations.safetensors");

        let mut fit = FitEvidence::default();
        fit.physical_histories = PhysicalFitHistories {
            acquisition: Some(AcquisitionMount::stock("a".repeat(64)).unwrap()),
            tapes: vec![CaptureHistory {
                world_id: "w0".into(),
                pack: "journal".into(),
                fold: EvidenceFold::Fit,
                role: EvidenceRole::Positive,
                intervention: None,
                spans: vec![CaptureBankSpan {
                    requested_bank: CartridgeBank::OrientTrunk,
                    bank: CartridgeBank::Base,
                    token_ids: vec![7],
                }],
            }],
            rows: BTreeMap::from([("R1".into(), vec![Some(0)])]),
            ..PhysicalFitHistories::default()
        };
        let seal = vec![fit.semantic_binding().unwrap().unwrap()];
        let eigvecs = vec![vec![1.0_f64, 0.0], vec![0.0, 1.0]];
        write_f64_row_matrices_sidecar(
            &sc_path,
            &BTreeMap::from([
                ("semantic_history_sha256".into(), seal.as_slice()),
                ("geometry.vocab_top_k_eigvecs".into(), eigvecs.as_slice()),
            ]),
        )
        .unwrap();

        let mut valid_spec = CompileCartridgeInputSpec {
            fit_evidence: fit,
            activations_safetensors: Some(sc_path.clone()),
            compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
                norm_weight: vec![1.0, 1.0],
                ..CompilerWeightGeometrySpec::default()
            }),
            ..CompileCartridgeInputSpec::default()
        };
        let rcpt = hydrate_and_verify_sql_sidecar(&mut valid_spec, &dummy, None)
            .unwrap()
            .unwrap();
        assert!(valid_spec.activations.is_empty());
        assert_eq!(
            valid_spec
                .compiler_weight_geometry
                .as_ref()
                .unwrap()
                .vocab_top_k_eigvecs,
            eigvecs
        );
        let opened = VerifiedActivationSidecar::open(
            &dummy,
            &SidecarBindingReceipt {
                sidecar_rel_path: "tape_only.json.activations.safetensors".into(),
                raw_safetensors_sha256: rcpt.raw_safetensors_sha256,
                logical_capture_sha256: rcpt.logical_capture_sha256,
            },
        )
        .unwrap();
        assert!(opened.geometry().contains_key("geometry.vocab_top_k_eigvecs"));

        // Without `physical_histories`, an activation-free sidecar must still fail closed.
        let empty_sc = dir.path().join("no_histories.safetensors");
        write_f64_row_matrices_sidecar(
            &empty_sc,
            &BTreeMap::from([("geometry.vocab_top_k_eigvecs".into(), eigvecs.as_slice())]),
        )
        .unwrap();
        let mut no_histories = CompileCartridgeInputSpec {
            activations_safetensors: Some(empty_sc),
            compiler_weight_geometry: Some(CompilerWeightGeometrySpec {
                norm_weight: vec![1.0, 1.0],
                ..CompilerWeightGeometrySpec::default()
            }),
            ..CompileCartridgeInputSpec::default()
        };
        assert!(hydrate_sql_sidecar_if_present(&mut no_histories, &dummy).is_err());
    }
}
