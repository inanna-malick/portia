//! Authenticate a placement probe at its measured cursor and mounted predecessor.
use super::{ArchivedSource, ImportedObservations, IssuedForward, ObservationGeometry, address, digest, file_digest};
use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
use crate::lowering::{CaptureHistory, online::ObservedMount};
use crate::wire::placement::{
    PhysicalPlacementMeasurement, PlacementMeasurementSource, PlacementObservation, PlacementProbe,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::{collections::{BTreeMap, BTreeSet}, fs, io::Write, path::{Path, PathBuf}};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request<'a> {
    schema_version: String,
    #[serde(borrow)]
    forward: &'a RawValue,
    probe: PlacementProbe,
    history_indices: Vec<usize>,
    contrast: Option<Contrast>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Contrast { promote: u32, suppress: u32 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    schema_version: String,
    request_sha256: String,
    mount: ObservedMount,
    histories: Vec<CaptureHistory>,
    observation: PlacementObservation,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Transaction {
    geometry: ObservationGeometry,
    source: PlacementMeasurementSource,
    request: String,
    response: String,
    response_sha256: String,
}

impl Request<'_> {
    fn key(&self, geometry: &ObservationGeometry, source: &PlacementMeasurementSource) -> Result<String> {
        let physical = address(self.forward.get().as_bytes(), geometry)?;
        Ok(digest(&serde_json::to_vec(&(
            "portia.placement.observation.v1", source, physical, &self.probe,
            &self.history_indices, &self.contrast,
        ))?))
    }
}

impl Transaction {
    fn verified(&self) -> Result<(IssuedForward, PlacementObservation)> {
        self.source.validate().map_err(anyhow::Error::msg)?;
        let request: Request<'_> = serde_json::from_str(&self.request)?;
        let forward: IssuedForward = serde_json::from_str(request.forward.get())?;
        let response: Response = serde_json::from_str(&self.response)?;
        let obs = response.observation;
        ensure!(
            request.schema_version == "portia-stage-placement-probe-v1"
                && response.schema_version == "portia-stage-placement-result-v1"
                && response.request_sha256 == digest(self.request.as_bytes())
                && self.response_sha256 == digest(self.response.as_bytes())
                && obs.probe == request.probe
                && self.source.hook == portia_core::LayerHookPoint::ResidPost
                && self.source.checkpoint_revision == forward.checkpoint.revision
                && forward.pass == crate::lowering::StagePass::Predecessors
                && forward.mount.has_groups(&obs.probe.predecessor_groups)
                && forward.mount.executable_sha256() == obs.upstream_executable_sha256.as_deref()
                && forward.mount.observed(forward.installed_substrate_sha256.as_str(), &response.mount),
            "placement response belongs to a different physical request, checkpoint or precursor"
        );
        use EvidenceRole::{Negative, Positive};
        let roles = match (&obs.measurement, request.contrast) {
            (PhysicalPlacementMeasurement::Readability { .. }, None) => BTreeSet::from([Positive, Negative]),
            (PhysicalPlacementMeasurement::ActuatorTransmission { promote_token, suppress_token, .. }, Some(contrast))
                if (*promote_token, *suppress_token) == (contrast.promote, contrast.suppress) => BTreeSet::from([Positive]),
            _ => anyhow::bail!("placement response changed the registered signed contrast"),
        };
        let indices = &request.history_indices;
        ensure!(indices.len() == response.histories.len()
            && indices.iter().collect::<BTreeSet<_>>().len() == indices.len(), "incomplete or duplicate placement cursors");
        let banks = crate::lowering::staged::replay::installed_banks(forward.mount.manifest());
        let mut observed = BTreeMap::<_, BTreeSet<_>>::new();
        for (&index, history) in indices.iter().zip(&response.histories) {
            let registered = forward.histories.get(index).context("unregistered placement cursor")?;
            ensure!(registered.same_requested_cursor(history), "placement measurement used a different world or cursor");
            history.verify_effective_banks(&banks)?;
            observed.entry((history.fold, &history.world_id)).or_default().insert(history.role);
        }
        for (fold, worlds) in [(EvidenceFold::Fit, &self.source.fit_worlds), (EvidenceFold::Guard, &self.source.guard_worlds)] {
            ensure!(!worlds.is_empty(), "empty placement fold");
            for world in worlds {
                ensure!(observed.remove(&(fold, world)).as_ref() == Some(&roles), "placement world lacks its signed cursors");
            }
        }
        ensure!(observed.is_empty(), "placement measured unregistered worlds");
        obs.scores(&self.source).map_err(anyhow::Error::msg)?;
        Ok((forward, obs))
    }
}

pub(in crate::lowering::staged) fn member(probe: &PlacementProbe) -> Result<PathBuf> {
    Ok(Path::new("placement").join(format!("{}.json", digest(&serde_json::to_vec(probe)?))))
}

pub(in crate::lowering::staged) fn verify_member(
    raw: &[u8], expected: &PlacementObservation, source: &PlacementMeasurementSource,
    plan: &str, substrate: &str,
) -> Result<()> {
    let tx: Transaction = serde_json::from_slice(raw)?;
    let (forward, measured) = tx.verified()?;
    address(serde_json::from_str::<Request<'_>>(&tx.request)?.forward.get().as_bytes(), &tx.geometry)?;
    ensure!(&tx.source == source && &measured == expected && forward.plan_sha256.as_str() == plan
        && forward.installed_substrate_sha256.as_str() == substrate, "detached placement differs from the selected profile or capture");
    Ok(())
}

pub(super) fn import_key(path: &Path, expected_sha: &str, current: &ObservationGeometry) -> Result<String> {
    let raw = fs::read(path)?;
    ensure!(digest(&raw) == expected_sha, "detached placement transaction changed");
    let tx: Transaction = serde_json::from_slice(&raw)?;
    let geometry = ObservationGeometry { backend: current.backend.clone(), ..tx.geometry };
    serde_json::from_str::<Request<'_>>(&tx.request)?.key(&geometry, &tx.source)
}

fn persist(path: &Path, raw: &[u8]) -> Result<Option<Vec<u8>>> {
    let dir = path.parent().context("placement receipt needs a directory")?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(raw)?;
    match tmp.persist_noclobber(path) {
        Ok(_) => Ok(None),
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(Some(read_local(path)?)),
        Err(e) => Err(e.error.into()),
    }
}

fn read_local(path: &Path) -> Result<Vec<u8>> {
    let dir = path.parent().context("missing placement directory")?;
    let name = path.file_name().context("missing placement filename")?;
    Ok(fs::read(super::local_file(dir, Path::new(name))?)?)
}

fn directory(root: &Path) -> Result<PathBuf> {
    let dir = root.join("placement");
    fs::create_dir_all(&dir)?;
    let dir = dir.canonicalize()?;
    ensure!(dir.parent() == Some(root.canonicalize()?.as_path()), "placement directory escapes its store");
    Ok(dir)
}

/// Reuse the identical registered probe or run its single resident worker operation.
/// The original transaction stays with the final run for a detached refit.
pub fn acquire(
    cache: Option<&Path>, imported: &ImportedObservations, geometry: &ObservationGeometry,
    work: &Path, issued: &[u8], source: &PlacementMeasurementSource,
    forward: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<PlacementObservation> {
    let req: Request<'_> = serde_json::from_slice(issued)?;
    let issued_forward: IssuedForward = serde_json::from_str(req.forward.get())?;
    for (sha, path) in &issued_forward.deflation_bases {
        ensure!(file_digest(path)? == *sha, "current placement intervention basis changed");
    }
    let key = req.key(geometry, source)?;
    let entry = cache.map(directory).transpose()?.map(|dir| dir.join(format!("{key}.json")));
    let imported = imported.placements.get(&key);
    let cached = match &entry {
        Some(path) if imported.is_none() && path.try_exists()? => Some(read_local(path)?),
        _ => None,
    };
    let fresh = imported.is_none() && cached.is_none();
    let raw = if let Some(archived) = imported {
        let ArchivedSource::Placement(file) = &archived.source else { anyhow::bail!("expected a placement transaction"); };
        let raw = fs::read(file)?;
        ensure!(digest(&raw) == archived.receipt_sha256, "imported placement changed after opening its archive");
        raw
    } else if let Some(raw) = cached {
        raw
    } else {
        let response = forward()?;
        serde_json::to_vec(&Transaction {
            geometry: geometry.clone(), source: source.clone(), request: std::str::from_utf8(issued)?.into(),
            response_sha256: digest(&response), response: String::from_utf8(response)?,
        })?
    };
    let verify = |raw: &[u8], imported: bool| -> Result<PlacementObservation> {
        let tx: Transaction = serde_json::from_slice(raw)?;
        let stored = serde_json::from_str::<Request<'_>>(&tx.request)?;
        let normalized = if imported {
            ObservationGeometry { backend: geometry.backend.clone(), ..tx.geometry.clone() }
        } else { tx.geometry.clone() };
        ensure!(normalized == *geometry && stored.key(&normalized, &tx.source)? == key,
            "placement observation differs from its physical cache address");
        Ok(tx.verified()?.1)
    };
    let observed = verify(&raw, imported.is_some())?;
    directory(work)?;
    let mut destinations = vec![work.join(member(&req.probe)?)];
    destinations.extend(entry.filter(|_| fresh));
    for dest in destinations {
        if let Some(previous) = persist(&dest, &raw)? {
            ensure!(verify(&previous, imported.is_some())? == observed, "concurrent physical placement measurements disagree");
        }
    }
    Ok(observed)
}
