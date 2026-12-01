//! Stage native controls before publishing the verified positive manifest.
use crate::cartridge_compile::category_v2::{NativeControlArtifact, NativeRealization};
use crate::wire::WireCartridgeManifestJson;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

fn destination(path: &Path) -> Result<PathBuf> {
    let name = path.file_name().context("missing publication filename")?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    Ok(dir.canonicalize()?.join(name))
}

impl NativeRealization {
    /// Attach non-executable measurements to the verified manifest. Controls remain diagnostic.
    pub fn annotated_manifest(&self, manifest: &WireCartridgeManifestJson) -> Result<Value> {
        let mut doc = serde_json::to_value(manifest)?;
        let fields = doc.as_object_mut().context("expected a manifest object")?;
        for (key, value) in &self.annotations {
            ensure!(
                matches!(
                    key.as_str(),
                    "placement_kind"
                        | "dev_neg_max_gate_bf16"
                        | "dev_neg_exact_zero_fraction"
                        | "dev_neg_rows_checked"
                        | "native_slot_ablation_certificates"
                ) && !fields.contains_key(key),
                "invalid native measurement field {key}"
            );
            fields.insert(key.clone(), value.clone());
        }
        Ok(doc)
    }

    /// Publish the release produced by the verified compiler. All artifacts must have fresh paths.
    pub(super) fn publish_verified(&self, out: &Path, manifest: &WireCartridgeManifestJson) -> Result<()> {
        ensure!(
            self.installed,
            "a native fixture cannot be published as a verified fit"
        );
        let receipt = manifest
            .compilation
            .as_ref()
            .context("missing native compilation receipt")?;
        ensure!(
            receipt.capture_sha256 == self.source_sha256,
            "native realization and receipt cover different inputs"
        );
        manifest.verify_schema_integrity_allowing_identity()?;
        if self.controls.is_empty() && !self.realized_groups.is_empty() {
            for (layer, entries) in &self.manifest.permanent_static {
                ensure!(
                    manifest
                        .permanent_static
                        .get(layer)
                        .is_some_and(|all| entries.iter().all(|e| all.contains(e))),
                    "joined fit dropped native static slots"
                );
            }
            for (key, layers) in &self.manifest.banks {
                let bank = manifest
                    .banks
                    .get(key)
                    .context("joined fit dropped a native phase bank")?;
                for (layer, entries) in layers {
                    ensure!(
                        bank.get(layer)
                            .is_some_and(|all| entries.iter().all(|e| all.contains(e))),
                        "joined fit dropped native bank slots"
                    );
                }
            }
            ensure!(
                self.manifest
                    .pin_intents
                    .iter()
                    .all(|s| manifest.pin_intents.contains(s))
                    && self
                        .manifest
                        .native_slot_replacements
                        .iter()
                        .all(|s| manifest.native_slot_replacements.contains(s))
                    && self
                        .manifest
                        .mode_grammars
                        .iter()
                        .all(|(k, v)| manifest.mode_grammars.get(k) == Some(v)),
                "joined fit differs from native realization"
            );
            if let Some(audits) = &self.manifest.bisimulation_receipt {
                let joined = manifest
                    .bisimulation_receipt
                    .as_ref()
                    .context("joined native audits missing")?;
                for mut a in audits.headwind_audits.clone() {
                    a.executable_sha256.clone_from(&receipt.executable_sha256);
                    ensure!(
                        joined.headwind_audits.contains(&a),
                        "joined fit dropped signed native damping evidence"
                    );
                }
                for mut a in audits.margin_assists.clone() {
                    a.executable_sha256.clone_from(&receipt.executable_sha256);
                    ensure!(
                        joined.margin_assists.contains(&a),
                        "joined fit dropped signed native margin evidence"
                    );
                }
            }
        } else {
            ensure!(
                manifest.physical_executable_sha256()?
                    == self.manifest.physical_executable_sha256()?,
                "native coefficients differ from the evaluated realization"
            );
        }
        let active = self.annotated_manifest(manifest)?;
        publish_documents(out, &active, &self.controls)
    }
}

fn publish_documents(out: &Path, active: &Value, controls: &[NativeControlArtifact]) -> Result<()> {
    let mut names = BTreeSet::new();
    let mut pending = Vec::with_capacity(controls.len() + 1);
    for (path, doc) in controls
        .iter()
        .map(|c| (c.path.as_path(), &c.document))
        .chain(std::iter::once((out, active)))
    {
        let dest = destination(path)?;
        ensure!(
            names.insert(dest.clone())
                && fs::symlink_metadata(&dest)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            "native publication destination is occupied or duplicated: {}",
            dest.display()
        );
        let mut temp =
            NamedTempFile::new_in(dest.parent().context("missing publication directory")?)?;
        serde_json::to_writer_pretty(temp.as_file_mut(), doc)?;
        temp.write_all(b"\n")?;
        temp.as_file().sync_all()?;
        pending.push((dest, temp));
    }
    for control in controls {
        if let Some(path) = &control.superseded_path {
            let dest = destination(path)?;
            ensure!(
                !names.contains(&dest)
                    && fs::symlink_metadata(dest)
                        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
                "an incompatible label control already occupies a release destination"
            );
        }
    }
    let mut committed = Vec::new();
    for (dest, temp) in pending {
        if let Err(error) = temp.persist_noclobber(&dest) {
            for path in committed {
                fs::remove_file(path).context("rolling back staged native control")?;
            }
            return Err(error.into());
        }
        committed.push(dest);
    }
    Ok(())
}

#[test]
fn native_controls_are_staged_before_the_positive_and_preserve_existing_files() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("positive.json");
    let path = dir.path().join("sham.json");
    let mut control = NativeControlArtifact {
        path: path.clone(),
        document: serde_json::json!({"sham":true}),
        superseded_path: Some(out.clone()),
    };
    let active = serde_json::json!({"active":true});
    assert!(publish_documents(&out, &active, std::slice::from_ref(&control)).is_err());
    assert!(!out.exists() && !path.exists());
    control.superseded_path = None;
    fs::write(&path, b"independent").unwrap();
    assert!(publish_documents(&out, &active, std::slice::from_ref(&control)).is_err());
    assert!(!out.exists());
    assert_eq!(fs::read(&path).unwrap(), b"independent");
    let fresh = dir.path().join("fresh.json");
    control.path = fresh.clone();
    publish_documents(&out, &active, &[control]).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(out).unwrap()).unwrap(),
        active
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(fresh).unwrap()).unwrap()["sham"],
        true
    );
}
