//! Materialize in-memory control documents in a private test directory for readback by the exporter.
use super::native_api::{realize_native_category, NativeRealization, TargetReadoutPolicy};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    ops::Deref,
    path::{Path, PathBuf},
};

#[allow(dead_code)]
#[derive(Debug)]
pub struct Fixture {
    native: NativeRealization,
    pub out_json: PathBuf,
    pub sham_c1_out_json: Option<PathBuf>,
    pub label_permuted_out_json: Option<PathBuf>,
    pub slot_ablation_out_jsons: Vec<PathBuf>,
}
impl Deref for Fixture {
    type Target = NativeRealization;
    fn deref(&self) -> &NativeRealization {
        &self.native
    }
}

pub fn realize_fixture(input: &Path, synthetic: bool, output: &Path) -> Result<Fixture> {
    realize_fixture_at(input, synthetic, output, None)
}

pub fn realize_fixture_at(
    input: &Path,
    synthetic: bool,
    output: &Path,
    checkpoint: Option<&Path>,
) -> Result<Fixture> {
    let mut doc: Value = serde_json::from_slice(&fs::read(input)?)?;
    let synthetic = synthetic
        || doc["allow_synthetic_fixture_targets"]
            .as_bool()
            .unwrap_or(false);
    let native = if synthetic {
        realize_native_category(input, TargetReadoutPolicy::AllowSyntheticFixtures, None)?
    } else {
        use portia_arch::wire::deployment::InstalledSubstrate;
        use safetensors::{
            tensor::{serialize_to_file, TensorView},
            Dtype,
        };
        let dir = tempfile::tempdir()?;
        let width = doc["base_intermediate_size"].as_u64().unwrap_or(8);
        fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&json!({"intermediate_size":width}))?,
        )?;
        fs::write(dir.path().join("tokenizer.json"), b"{}")?;
        serialize_to_file(
            [("fixture", TensorView::new(Dtype::BF16, vec![1], &[0, 0])?)],
            None,
            &dir.path().join("model.safetensors"),
        )?;
        let physical_dir = checkpoint.unwrap_or_else(|| dir.path());
        let installed = InstalledSubstrate::read(physical_dir)?;
        let plan = if doc.get("lowered_circuit_plan_v2").is_some() {
            &mut doc["lowered_circuit_plan_v2"]
        } else {
            &mut doc
        };
        let compat = plan["topology"]
            .get_mut("compatibility")
            .context("missing fixture checkpoint topology")?;
        if checkpoint.is_none() {
            let source: portia_core::provenance::CheckpointCompatibilityKey =
                serde_json::from_value(compat.clone())?;
            *compat = serde_json::to_value(
                portia_arch::model_identity::compute_snapshot_compatibility_key(
                    physical_dir,
                    Some(source.canonical_model_family()),
                    source.compute_dtype(),
                    source.git_tree_digest().map(str::to_owned),
                )?,
            )?;
        }
        doc["fit_evidence"]["stages"] = json!({});
        doc["fit_evidence"]["installed_substrate_sha256"] = json!(installed.sha256);
        let mut rebound =
            tempfile::NamedTempFile::new_in(input.parent().context("fixture input parent")?)?;
        serde_json::to_writer(&mut rebound, &doc)?;
        rebound.flush()?;
        realize_native_category(
            rebound.path(),
            TargetReadoutPolicy::ProductionCheckpointOnly,
            Some(physical_dir),
        )?
    };
    let path_option = |key: &str| doc[key].as_str().map(PathBuf::from);
    let mut fixture = Fixture {
        out_json: output.into(),
        sham_c1_out_json: None,
        label_permuted_out_json: None,
        slot_ablation_out_jsons: vec![],
        native,
    };
    for control in &fixture.native.controls {
        if let Some(stale) = &control.superseded_path {
            match fs::remove_file(stale) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
        portia_arch::report::write_json_atomic_persist(&control.path, &control.document)?;
        if Some(&control.path) == path_option("emit_sham_c1_out").as_ref() {
            fixture.sham_c1_out_json = Some(control.path.clone());
        }
        if Some(&control.path) == path_option("emit_label_permuted_out").as_ref() {
            fixture.label_permuted_out_json = Some(control.path.clone());
        }
        if control.document.get("slot_ablation_metadata").is_some() {
            fixture.slot_ablation_out_jsons.push(control.path.clone());
        }
    }
    portia_arch::report::write_json_atomic_persist(
        output,
        &fixture.annotated_manifest(&fixture.manifest)?,
    )?;
    Ok(fixture)
}
