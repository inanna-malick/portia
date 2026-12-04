//! Bind recovery to the executable, worker, checkpoint and exact materialized work units.
use super::super::{
    parallel::frontier::ReferenceAcquisition, procedural::ProceduralHarvestWorkUnit, CaptureWorker, HarvestGeometrySetup, OracleCaptureHarvestConfig,
};
use anyhow::Result;
use anyhow::Context;
use portia_arch::wire::deployment::InstalledSubstrate;
use portia_runtime::hash_local_file_sha256;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

pub(super) fn digest(value: &impl Serialize) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

#[cfg(any(test, feature = "test-support"))]
pub fn checkpoint_files(path: &Path) -> Result<BTreeMap<String, String>> {
    Ok(InstalledSubstrate::read(path)?.files)
}

#[derive(Serialize)]
pub(super) struct Source {
    version: u32,
    reference_decode_policy: portia_runtime::TurnDecodePolicy,
    reference_acquisition: ReferenceAcquisition,
    executable: String,
    workers: BTreeSet<String>,
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    numerical_backend_sha256: BTreeSet<String>,
    // Worker assignments are diagnostic. The measured frontier cohort order is bound above.
    #[serde(skip)]
    pub(super) worker_slots: BTreeMap<usize, String>,
    checkpoint: InstalledSubstrate,
    #[serde(skip_serializing_if = "Option::is_none")]
    bank_sha256: Option<String>,
    effective_tokenizer_sha256: String,
    setup: String,
    pub(super) units: Vec<String>,
    pub(super) stable_producer: bool,
}

impl Source {
    pub(super) fn new<'a, W: CaptureWorker + 'a>(
        setup: &HarvestGeometrySetup,
        cfg: &OracleCaptureHarvestConfig,
        units: &[ProceduralHarvestWorkUnit],
        reference_acquisition: &ReferenceAcquisition,
        workers: impl IntoIterator<Item = (usize, &'a mut W)>,
    ) -> Result<Self> {
        anyhow::ensure!(cfg.reference_bank_sha256.as_deref().is_none_or(portia_core::provenance::is_valid_sha256_hex),
            "invalid sealed reference bank digest");
        let units = units
            .iter()
            .map(|u| digest(&(u.tree.as_ref(), &u.node_ids, &u.fold)))
            .collect::<Result<_>>()?;
        let checkpoint = match &setup.physical_acquisition {
            Some((installed, _)) => installed.clone(),
            None => InstalledSubstrate::read(&setup.checkpoint_dir)?,
        };
        let mut all_workers_identified = true;
        let mut numerical_backend_sha256 = BTreeSet::new();
        let mut worker_slots = BTreeMap::new();
        let mut producers = BTreeMap::<u32, String>::new();
        for (slot, lane) in workers {
            let pid = lane.worker_pid().context("capture worker lacks physical PID")?;
            let worker_sha = match producers.entry(pid) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.get().clone(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let provenance = lane.provenance();
                    if let Some(backend) = &provenance.numerical_backend_sha256 {
                        anyhow::ensure!(portia_core::provenance::is_valid_sha256_hex(backend),
                            "capture worker reported an invalid numerical backend digest");
                        numerical_backend_sha256.insert(backend.clone());
                    }
                    let command = lane.launch_command();
                    let portable = command.as_deref().map(|args|
                        super::worker::portable_source(args, &provenance, &setup.checkpoint_dir, &checkpoint.sha256)
                    ).transpose()?.flatten();
                    all_workers_identified &= portable.is_some() && provenance.numerical_backend_sha256.is_some();
                    let sha = match portable {
                        Some(sha) => sha,
                        None => digest(&(command, &provenance))?,
                    };
                    entry.insert(sha).clone()
                }
            };
            anyhow::ensure!(worker_slots.insert(slot, worker_sha).is_none(), "duplicate capture worker slot {slot}");
        }
        let workers: BTreeSet<_> = worker_slots.values().cloned().collect();
        // Every distinct physical process must report its numerical backend for reuse.
        // One identified producer can serve any scalar worker assignment or frontier lane.
        let stable_producer = all_workers_identified && workers.len() == 1;
        #[cfg(target_os = "linux")]
        let executable = PathBuf::from("/proc/self/exe");
        #[cfg(not(target_os = "linux"))]
        let executable = std::env::current_exe().context("identifying capture executable")?;
        let cartridge = match &cfg.cartridge {
            portia_core::CartridgeRequestSpec::UnpatchedBase => ("base", None),
            portia_core::CartridgeRequestSpec::AutoDefaultForModel => ("auto", None),
            portia_core::CartridgeRequestSpec::ExplicitFile(path) =>
                ("manifest", Some(hash_local_file_sha256(path)?.0)),
        };
        Ok(Self {
            version: 5,
            reference_acquisition: reference_acquisition.clone(),
            reference_decode_policy: super::super::harvester::reference_decode_policy(
                setup.wire_style, cfg.max_plan_tokens, cfg.max_thinking_tokens,
            ),
            effective_tokenizer_sha256: setup.tokenizer.sha256.clone(),
            executable: hash_local_file_sha256(&executable)?.0,
            stable_producer,
            workers,
            numerical_backend_sha256,
            worker_slots,
            checkpoint,
            bank_sha256: cfg.reference_bank_sha256.clone(),
            setup: digest(&(
                &setup.model_family,
                setup.wire_style,
                &setup.checkpoint_revision,
                setup.aux_layer,
                setup.resolved_layer,
                setup.expected_hidden_dim,
                setup.base_intermediate_size,
                cartridge,
                cfg.channel,
                cfg.seed,
                cfg.blind_schema,
                cfg.scale_band,
            ))?,
            units,
        })
    }

    pub(super) fn run_dir(&self, parts: &Path, identity: &str) -> Result<PathBuf> {
        if self.stable_producer {
            return Ok(parts.join(format!("run_{identity}")));
        }
        eprintln!("[oracle-capture] spooling this invocation separately because worker launches or numerical backends cannot be matched across trees");
        Ok(tempfile::Builder::new()
            .prefix("run_opaque_")
            .tempdir_in(parts)?
            .keep())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_binds_interior_shard_bytes_and_ignores_unrelated_outputs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let weights = dir.path().join("part.safetensors");
        std::fs::write(dir.path().join("config.json"), r#"{"intermediate_size":4}"#)?;
        std::fs::write(dir.path().join("tokenizer.json"), b"{}")?;
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layer":"part.safetensors"}}"#,
        )?;
        let mut bytes = vec![0; 512 * 1024];
        std::fs::write(&weights, &bytes)?;
        let before = checkpoint_files(dir.path())?;
        std::fs::write(dir.path().join("capture.json"), "{}")?;
        std::fs::write(
            dir.path().join("capture.activations.safetensors"),
            b"staged rows",
        )?;
        assert_eq!(checkpoint_files(dir.path())?, before);
        bytes[256 * 1024] = 1;
        std::fs::write(weights, &bytes)?;
        assert_ne!(checkpoint_files(dir.path())?, before);
        Ok(())
    }
}
