//! Bind recovery to the executable, worker, checkpoint and exact materialized work units.
use super::super::{
    procedural::ProceduralHarvestWorkUnit, HarvestGeometrySetup, OracleCaptureHarvestConfig,
};
use anyhow::{Context, Result};
use portia_runtime::{hash_local_file_sha256, StdioQwenWorkerClient};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

pub(super) fn digest(value: &impl Serialize) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

pub(in crate::nursery_cmd::oracle_capture) fn checkpoint_files(path: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    let mut names = safetensors_surgeon::discover_checkpoint_shards(path)?.shard_filenames;
    for name in [
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
        "generation_config.json",
        "chat_template.jinja",
        "portia_model_provenance.json",
    ] {
        if path.join(name).is_file() {
            names.insert(name.to_owned());
        }
    }
    for name in names {
        let hash = hash_local_file_sha256(&path.join(&name))?.0;
        files.insert(name, hash);
    }
    Ok(files)
}

fn python_sources(dir: &Path, files: &mut BTreeMap<PathBuf, String>) -> Result<()> {
    for item in std::fs::read_dir(dir)? {
        let item = item?;
        let path = item.path();
        if item.file_type()?.is_dir() && item.file_name() != "__pycache__" {
            python_sources(&path, files)?;
        } else if path.extension().is_some_and(|ext| ext == "py") {
            let hash = hash_local_file_sha256(&path)?.0;
            files.insert(path, hash);
        }
    }
    Ok(())
}

fn worker_source(worker: &StdioQwenWorkerClient) -> Result<String> {
    let invocation = worker.launch_command();
    let mut files = BTreeMap::new();
    if let Some(args) = invocation {
        let mut tokens = match args {
            [sh, flag, command] if sh == "sh" && flag == "-c" => {
                shlex::split(command).unwrap_or_default()
            }
            _ => args.to_vec(),
        };
        // A custom launcher can wrap the normal entry point. The same override as the
        // runtime launcher identifies that implementation for a resumable local run.
        if let Ok(script) = std::env::var("PORTIA_WORKER_SCRIPT") {
            tokens.push(script);
        }
        for (i, arg) in tokens.iter().enumerate() {
            let mut path = PathBuf::from(arg);
            if i == 0 && path.components().count() == 1 && !path.is_file() {
                if let Some(program) = std::env::var_os("PATH").and_then(|p| {
                    std::env::split_paths(&p)
                        .map(|dir| dir.join(&path))
                        .find(|p| p.is_file())
                }) {
                    path = program;
                }
            }
            if path.is_file() {
                if path
                    .file_name()
                    .is_some_and(|n| n == "portia_qwen_stdio_worker.py")
                {
                    let root = path.parent().context("worker entry point has no parent")?;
                    for package in ["qwen_worker", "worker_common"] {
                        python_sources(&root.join(package), &mut files)?;
                    }
                }
                let hash = hash_local_file_sha256(&path)?.0;
                files.insert(path, hash);
            }
        }
    }
    digest(&(invocation, files, &worker.provenance))
}

#[derive(Serialize)]
pub(super) struct Source {
    version: u32,
    executable: String,
    workers: BTreeSet<String>,
    // The job-to-worker schedule does not change the run digest.
    #[serde(skip)]
    pub(super) worker_slots: BTreeMap<usize, String>,
    checkpoint: BTreeMap<String, String>,
    effective_tokenizer_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) rollout: Option<(String, String)>,
    setup: String,
    pub(super) units: Vec<String>,
    stable_producer: bool,
}

impl Source {
    pub(super) fn new<'a>(
        setup: &HarvestGeometrySetup,
        cfg: &OracleCaptureHarvestConfig,
        units: &[ProceduralHarvestWorkUnit],
        workers: impl IntoIterator<Item = (usize, &'a StdioQwenWorkerClient)>,
    ) -> Result<Self> {
        let units = units
            .iter()
            .map(|u| digest(&(u.tree.as_ref(), &u.node_ids, &u.fold)))
            .collect::<Result<_>>()?;
        let mut known_invocations = true;
        let mut worker_slots = BTreeMap::new();
        for (slot, worker) in workers {
            known_invocations &= worker.launch_command().is_some();
            anyhow::ensure!(worker_slots.insert(slot, worker_source(worker)?).is_none(), "duplicate capture worker slot {slot}");
        }
        let workers: BTreeSet<_> = worker_slots.values().cloned().collect();
        // Queue scheduling does not bind a particular worker to a unit. Reuse across launches
        // requires a single identifiable producer for every physical tree.
        let stable_producer = known_invocations && workers.len() == 1;
        #[cfg(target_os = "linux")]
        let executable = PathBuf::from("/proc/self/exe");
        #[cfg(not(target_os = "linux"))]
        let executable = std::env::current_exe().context("identifying capture executable")?;
        Ok(Self {
            version: 2,
            effective_tokenizer_sha256: setup.tokenizer.sha256.clone(),
            rollout: cfg.rollout_report.as_ref().map(|(path, bank)| hash_local_file_sha256(path).map(|hash| (hash.0,bank.clone()))).transpose()?,
            executable: hash_local_file_sha256(&executable)?.0,
            stable_producer,
            workers,
            worker_slots,
            checkpoint: checkpoint_files(&setup.checkpoint_dir)?,
            setup: digest(&(
                &setup.model_family,
                setup.wire_style,
                &setup.checkpoint_revision,
                setup.aux_layer,
                setup.resolved_layer,
                setup.expected_hidden_dim,
                setup.base_intermediate_size,
                cfg.max_plan_tokens,
                cfg.widened_slots,
                &cfg.cartridge,
                cfg.channel,
                cfg.seed,
                (cfg.blind_schema, cfg.shrink_failures, cfg.scale_band),
                cfg.receiver_rails.as_ref().map(|path| hash_local_file_sha256(path).map(|hash|hash.0)).transpose()?,
            ))?,
            units,
        })
    }

    pub(super) fn run_dir(&self, parts: &Path, identity: &str) -> Result<PathBuf> {
        if self.stable_producer {
            return Ok(parts.join(format!("run_{identity}")));
        }
        eprintln!("[oracle-capture] spooling this invocation separately because worker launches cannot be matched across trees");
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
