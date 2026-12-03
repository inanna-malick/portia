//! Import checksummed physical rail receipts into the SQL capture that consumes them.
use anyhow::{ensure, Context, Result};
use portia_arch::wire::{deployment::InstalledSubstrate, RailConsumerWitness};
use portia_compiler::cartridge_compile::gpu_fit::{FitEvidence, TensorFile};
use portia_sql::recipes::{LoweredSqlCircuitPlan, SqlRailReceiver};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    path::{Component, Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    schema_version: String,
    receivers: BTreeMap<String, Binding>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    request: TensorFile,
    witness: TensorFile,
}

fn member(base: &Path, path: &Path) -> Result<PathBuf> {
    ensure!(
        path.components().all(|x| matches!(x, Component::Normal(_))),
        "absolute or parent rail registration path"
    );
    let path = base.join(path).canonicalize()?;
    ensure!(
        path.starts_with(base) && path.is_file(),
        "rail registration escaped its directory"
    );
    Ok(path)
}
fn read(base: &Path, file: &TensorFile) -> Result<(PathBuf, Vec<u8>)> {
    let path = member(base, &file.path)?;
    let raw = std::fs::read(&path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&raw)) == file.sha256,
        "rail registration changed: {}",
        file.path.display()
    );
    Ok((path, raw))
}

pub(in crate::nursery_cmd::oracle_capture) fn attach(
    path: &Path,
    checkpoint: &Path,
    plan: &mut LoweredSqlCircuitPlan,
    evidence: &mut FitEvidence,
    output: &Path,
) -> Result<()> {
    let path = path.canonicalize()?;
    let base = path.parent().context("rail registration has no parent")?;
    let spec: Registration = serde_json::from_slice(&std::fs::read(&path)?)?;
    ensure!(
        spec.schema_version == "portia-sql-receiver-rails-v1" && !spec.receivers.is_empty(),
        "empty or unsupported SQL rail registration"
    );
    let destination = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .canonicalize()?;
    let substrate = InstalledSubstrate::read(checkpoint)?;
    let duties = plan.native_measurement_duties();
    let allocated = plan.circuit.capture_plan()?;
    let mut motors = BTreeMap::new();
    for (name, binding) in spec.receivers {
        let leaf = duties
            .iter()
            .find(|l| l.scoped == name)
            .context("rail registration names an absent physical receiver")?;
        let receiver = leaf.rail_receiver.context("rail selection does not drive an authored clipboard or motor")?;
        let (w_path, raw) = read(base, &binding.witness)?;
        let w: RailConsumerWitness = serde_json::from_slice(&raw)?;
        let (_, raw) = read(base, &binding.request)?;
        let request: serde_json::Value = serde_json::from_slice(&raw)?;
        ensure!(request["schema_version"]=="portia-rail-capture-v1" && w.request_sha256==binding.request.sha256 &&
            request["producer"]==serde_json::to_value(&substrate)? && request["baseline"]==serde_json::to_value(&w.baseline)? && request["consumer_prefixes"]==serde_json::to_value(&w.consumer_prefixes)? &&
            request["frame"]==serde_json::to_value(&w.frame)? && request["producer_slot_lo"].as_u64()==Some(w.producer_slot_lo as u64) &&
            request["probe_count"].as_u64()==Some(w.probe_count as u64) && request["amplitude"].as_f64().is_some_and(|v|v as f32==w.amplitude),
            "rail request, checkpoint, frame or consumer prefixes differ from the signed observation");
        let layer = request["layer"]
            .as_u64()
            .context("rail request has no measured consumer layer")?;
        ensure!(
            allocated
                .candidates
                .iter()
                .find(|c| c.rule == name)
                .is_some_and(|c| c.sites.iter().any(|s| s.layer.get() as u64 == layer)),
            "rail consumer was measured outside the declared site band"
        );
        portia_compiler::export_safetensors::verify_installed_rail_producer(checkpoint, &w)?;
        let evidence_dir = w_path.parent().context("missing rail witness parent")?;
        let measured = portia_compiler::export_safetensors::receiver_rail_capture_layer(evidence_dir, &w)?;
        ensure!(measured.get() as u64 == layer,
            "rail tensor sidecar names a different physical consumer"
        );
        if receiver == SqlRailReceiver::Motor {
            ensure!(w.guard.admits(None), "motor requires an undisarmed rail guard");
            portia_compiler::export_safetensors::check_consumer_window(checkpoint, measured.get())?;
            ensure!(motors.insert(leaf.name.clone(), measured).is_none(), "ambiguous SQL motor occurrence");
        }
        let input = member(evidence_dir, Path::new(&w.capture_file))?;
        let target = destination.join(&w.capture_file);
        if target.exists() {
            ensure!(
                portia_runtime::hash_local_file_sha256(&target)?.0 == w.capture_sha256,
                "rail capture destination collision"
            );
        } else {
            let mut tmp = tempfile::NamedTempFile::new_in(&destination)?;
            std::io::copy(&mut File::open(input)?, &mut tmp)?;
            tmp.as_file().sync_all()?;
            ensure!(
                portia_runtime::hash_local_file_sha256(tmp.path())?.0 == w.capture_sha256,
                "source rail capture changed during copy"
            );
            if let Err(e) = tmp.persist_noclobber(&target) {
                ensure!(
                    e.error.kind() == std::io::ErrorKind::AlreadyExists
                        && portia_runtime::hash_local_file_sha256(&target)?.0 == w.capture_sha256,
                    "concurrent rail capture destination changed"
                );
            }
            File::open(&destination)?.sync_all()?;
        }
        ensure!(
            evidence.receiver_rails.insert(name, w).is_none(),
            "repeated SQL receiver rail"
        );
    }
    plan.record_motor_rails(motors)?;
    Ok(())
}
