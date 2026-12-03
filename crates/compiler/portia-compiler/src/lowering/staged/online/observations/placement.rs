//! Authenticate a placement probe at its measured cursor and mounted predecessor.
use super::{ArchivedSource, ImportedObservations, IssuedForward, ObservationGeometry, StageBankArithmetic, arithmetic_address, verified_bases, digest, file_digest};
use crate::cartridge_compile::gpu_fit::{AcquisitionMount, EvidenceFold, EvidenceRole, FitCheckpoint};
use crate::lowering::{CaptureHistory, online::ObservedMount};
use crate::wire::placement::{
    OrganRole, PhysicalPlacementMeasurement, PlacementCohort, PlacementCohorts,
    PlacementMeasurementSource, PlacementObservation, PlacementProbe,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::{BTreeMap, BTreeSet}, fs, io::Write, path::{Path, PathBuf}};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema_version: String,
    forward: IssuedForward,
    probe: PlacementProbe,
    history_indices: Vec<usize>,
    contrast: Option<Contrast>,
    #[serde(default)]
    semantic_pairs: Vec<[usize; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Contrast { promote: u32, suppress: u32 }

/// Content registration for a single signed rule, shared by the issuer and detached verifier.
#[allow(clippy::too_many_arguments)]
pub fn register_cohort(
    rule: &str, role: OrganRole, contrast: Option<(u32, u32)>, checkpoint: &FitCheckpoint,
    installed: &str, hook: portia_core::LayerHookPoint,
    corpus: &BTreeMap<String, (EvidenceFold, BTreeSet<String>)>,
    semantic_pairs: &BTreeSet<[String; 2]>,
) -> Result<PlacementCohort> {
    let worlds_sha256 = digest(&serde_json::to_vec(corpus)?);
    let contrast = contrast.map(|(promote, suppress)| Contrast { promote, suppress });
    let registration_sha256 = if semantic_pairs.is_empty() {
        digest(&serde_json::to_vec(&(
            "portia.staged.placement.rule.v2", rule, role, contrast, checkpoint, installed, hook, &worlds_sha256,
        ))?)
    } else {
        digest(&serde_json::to_vec(&(
            "portia.staged.placement.paired-reader.v1", rule, checkpoint, installed,
            crate::lowering::online::StageForwardHook::ResidualAfterAttention, &worlds_sha256, semantic_pairs,
        ))?)
    };
    let worlds = |fold| corpus.iter().filter(|(_, (f, _))| *f == fold).map(|(world, _)| world.clone()).collect();
    let cohort = PlacementCohort { registration_sha256, worlds_sha256,
        fit_worlds: worlds(EvidenceFold::Fit), guard_worlds: worlds(EvidenceFold::Guard) };
    cohort.validate().map_err(anyhow::Error::msg)?;
    Ok(cohort)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    schema_version: String,
    request_sha256: String,
    #[serde(default)]
    bank_arithmetic: Option<StageBankArithmetic>,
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
    /// A later fit can issue a different envelope for the same physical probe. Keep both
    /// registrations so detached replay can verify the observation under either selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reissued: Option<Registration>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    source: PlacementMeasurementSource,
    request: String,
}

impl Request {
    fn key(&self, geometry: &ObservationGeometry, source: &PlacementMeasurementSource) -> Result<String> {
        use EvidenceRole::{Negative, Positive};
        let f = &self.forward;
        verified_bases(f, geometry)?;
        let cohort = source.cohort(&self.probe.rule).map_err(anyhow::Error::msg)?;
        cohort.validate().map_err(anyhow::Error::msg)?;
        ensure!(self.schema_version == "portia-stage-placement-probe-v1"
            && source.hook == portia_core::LayerHookPoint::ResidPost
            && source.checkpoint_revision == f.checkpoint.revision
            && f.pass == crate::lowering::StagePass::Predecessors && f.mount.has_groups(&self.probe.predecessor_groups),
            "placement issuance differs from its registered checkpoint, hook or predecessor");
        let roles = match (self.probe.role, &self.contrast) {
            (OrganRole::Readability, None) => BTreeSet::from([Positive, Negative]),
            (OrganRole::ActuatorTransmission, Some(c)) if c.promote != c.suppress => BTreeSet::from([Positive]),
            _ => anyhow::bail!("invalid signed contrast for the placement probe"),
        };
        let banks = crate::lowering::staged::replay::installed_banks(f.mount.manifest());
        let mut routes = BTreeMap::new();
        let mut observed = BTreeMap::<_, BTreeSet<_>>::new();
        let mut cursors = Vec::with_capacity(self.history_indices.len());
        let mut corpus = BTreeMap::<String, (_, BTreeSet<_>)>::new();
        for &i in &self.history_indices {
            let h = f.histories.get(i).context("unregistered placement cursor")?;
            // The cursor digest includes its original effective banks, tokens, fold, role,
            // world, pack and the complete intervention (including any deflation basis digest).
            let cursor = h.cursor_sha256()?;
            let (fold, entries) = corpus.entry(h.world_id.clone()).or_insert_with(|| (h.fold, BTreeSet::new()));
            ensure!(*fold == h.fold && entries.insert(cursor.clone()), "duplicate or conflicting placement cursor");
            cursors.push(cursor);
            observed.entry((h.fold, &h.world_id)).or_default().insert(h.role);
            for span in &h.spans {
                routes.insert(span.requested_bank, banks.get(&span.requested_bank).copied().unwrap_or(portia_core::CartridgeBank::Base));
            }
        }
        for (fold, worlds) in [(EvidenceFold::Fit, &cohort.fit_worlds), (EvidenceFold::Guard, &cohort.guard_worlds)] {
            for world in worlds {
                ensure!(observed.remove(&(fold, world)).as_ref() == Some(&roles), "placement world lacks its signed cursors");
            }
        }
        ensure!(observed.is_empty(), "placement measured unregistered worlds");
        let mut pairs = BTreeSet::new();
        let mut covered = BTreeSet::new();
        for &[p, n] in &self.semantic_pairs {
            let history = |i| self.history_indices.get(i).and_then(|&id| f.histories.get(id))
                .context("semantic placement pair outside registered cursor table");
            let (positive, negative) = (history(p)?, history(n)?);
            ensure!(self.probe.role == OrganRole::Readability
                && positive.role == Positive && negative.role == Negative
                && (&positive.world_id, &positive.pack, positive.fold) == (&negative.world_id, &negative.pack, negative.fold)
                && pairs.insert([positive.cursor_sha256()?, negative.cursor_sha256()?]),
                "invalid or duplicate semantic placement pair");
            covered.extend([p, n]);
        }
        ensure!(pairs.is_empty() || covered.len() == self.history_indices.len(),
            "semantic placement pairs do not cover all enrolled cursors");
        let physical_cohort = register_cohort(&self.probe.rule, self.probe.role,
            self.contrast.as_ref().map(|c| (c.promote, c.suppress)), &f.checkpoint,
            f.installed_substrate_sha256.as_str(), source.hook, &corpus, &pairs)?;
        if matches!(source.cohorts, PlacementCohorts::PerRule { .. }) {
            ensure!(physical_cohort == *cohort && cursors.windows(2).all(|w| w[0] < w[1]),
                "physical placement cursors differ from their signed rule registration");
        }
        let acquisition = match &f.acquisition {
            Some(mount) => mount.identity_sha256(),
            None => AcquisitionMount::stock(f.installed_substrate_sha256.as_str().into())?.identity_sha256(),
        };
        let mount = f.mount.identity(&f.installed_substrate_sha256);
        let arithmetic = StageBankArithmetic::for_effective_banks(routes.values().copied());
        let physical = digest(&serde_json::to_vec(&(
            "portia.placement.observation.v2", geometry, &f.checkpoint, &f.installed_substrate_sha256,
            mount.physical(), acquisition, source.hook, physical_cohort, &self.probe, &self.contrast, routes, cursors,
        ))?);
        arithmetic_address(physical, arithmetic)
    }

    fn verify_current_bases(&self) -> Result<()> {
        let mut seen = BTreeSet::new();
        for &i in &self.history_indices {
            let h = self.forward.histories.get(i).context("unregistered placement cursor")?;
            if let Some(crate::lowering::SiblingForward::Deflated(d)) = &h.intervention {
                if seen.insert(&d.basis_sha256) {
                    let path = self.forward.deflation_bases.get(&d.basis_sha256).context("unbound placement deflation basis")?;
                    ensure!(file_digest(path)? == d.basis_sha256, "current placement intervention basis changed");
                }
            }
        }
        Ok(())
    }
}

impl Transaction {
    fn registration(&self) -> (&str, &PlacementMeasurementSource) {
        self.reissued.as_ref().map(|r| (r.request.as_str(), &r.source)).unwrap_or((&self.request, &self.source))
    }

    fn verified(&self) -> Result<(Request, PlacementObservation, String)> {
        self.source.validate().map_err(anyhow::Error::msg)?;
        let issued: Request = serde_json::from_str(&self.request)?;
        let key = issued.key(&self.geometry, &self.source)?;
        let f = &issued.forward;
        let response: Response = serde_json::from_str(&self.response)?;
        let obs = response.observation;
        ensure!(response.schema_version == "portia-stage-placement-result-v1"
            && response.request_sha256 == digest(self.request.as_bytes())
            && self.response_sha256 == digest(self.response.as_bytes())
            && obs.probe == issued.probe
            && f.mount.executable_sha256() == obs.upstream_executable_sha256.as_deref()
            && f.mount.observed(f.installed_substrate_sha256.as_str(), &response.mount),
            "placement response belongs to a different physical request, checkpoint or precursor");
        match (&obs.measurement, &issued.contrast, issued.semantic_pairs.is_empty()) {
            (PhysicalPlacementMeasurement::Readability { .. }, None, true)
            | (PhysicalPlacementMeasurement::PairedReadability { .. }, None, false)
            | (PhysicalPlacementMeasurement::DegenerateReadability, None, _) => (),
            (PhysicalPlacementMeasurement::ActuatorTransmission { promote_token, suppress_token, .. }, Some(c), true)
                if (*promote_token, *suppress_token) == (c.promote, c.suppress) => (),
            _ => anyhow::bail!("placement response changed the registered signed contrast"),
        }
        ensure!(issued.history_indices.len() == response.histories.len(), "incomplete placement readback");
        let banks = crate::lowering::staged::replay::installed_banks(f.mount.manifest());
        for (&index, measured) in issued.history_indices.iter().zip(&response.histories) {
            ensure!(f.histories[index].same_requested_cursor(measured), "placement used a different world or cursor");
            measured.verify_effective_banks(&banks)?;
        }
        StageBankArithmetic::verify(
            StageBankArithmetic::for_effective_banks(response.histories.iter().flat_map(|h| h.spans.iter().map(|s| s.bank))),
            response.bank_arithmetic,
        )?;
        obs.scores(&self.source).map_err(anyhow::Error::msg)?;
        match &self.reissued {
            Some(binding) => {
                binding.source.validate().map_err(anyhow::Error::msg)?;
                let current: Request = serde_json::from_str(&binding.request)?;
                ensure!(current.key(&self.geometry, &binding.source)? == key, "reissued placement has different physical inputs");
                obs.scores(&binding.source).map_err(anyhow::Error::msg)?;
                Ok((current, obs, key))
            }
            None => Ok((issued, obs, key)),
        }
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
    let (issued, measured, _) = tx.verified()?;
    ensure!(tx.registration().1 == source && &measured == expected && issued.forward.plan_sha256.as_str() == plan
        && issued.forward.installed_substrate_sha256.as_str() == substrate, "detached placement differs from the selected profile or capture");
    Ok(())
}

pub(super) fn import_key(path: &Path, expected_sha: &str, current: &ObservationGeometry) -> Result<String> {
    let raw = fs::read(path)?;
    ensure!(digest(&raw) == expected_sha, "detached placement transaction changed");
    let tx: Transaction = serde_json::from_slice(&raw)?;
    tx.verified()?;
    let geometry = ObservationGeometry { backend: current.backend.clone(), ..tx.geometry };
    serde_json::from_str::<Request>(&tx.request)?.key(&geometry, &tx.source)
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
    let req: Request = serde_json::from_slice(issued)?;
    req.verify_current_bases()?;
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
            response_sha256: digest(&response), response: String::from_utf8(response)?, reissued: None,
        })?
    };
    let verify = |raw: &[u8], imported: bool| -> Result<(Transaction, PlacementObservation)> {
        let tx: Transaction = serde_json::from_slice(raw)?;
        let (stored, observed, producing_key) = tx.verified()?;
        let physical = if imported && tx.geometry.backend != geometry.backend {
            let local = ObservationGeometry { backend: geometry.backend.clone(), ..tx.geometry.clone() };
            stored.key(&local, tx.registration().1)?
        } else {
            producing_key
        };
        ensure!(physical == key, "placement observation differs from its physical cache address");
        observed.scores(source).map_err(anyhow::Error::msg)?;
        Ok((tx, observed))
    };
    let (mut tx, observed) = verify(&raw, imported.is_some())?;
    directory(work)?;
    if let Some(entry) = entry.filter(|_| fresh) {
        if let Some(previous) = persist(&entry, &raw)? {
            ensure!(verify(&previous, false)?.1 == observed, "concurrent physical placement measurements disagree");
        }
    }
    let current = std::str::from_utf8(issued)?;
    tx.reissued = (tx.request != current || &tx.source != source).then(|| Registration {
        source: source.clone(), request: current.into(),
    });
    let archived = serde_json::to_vec(&tx)?;
    if let Some(previous) = persist(&work.join(member(&req.probe)?), &archived)? {
        let (prior, measured) = verify(&previous, imported.is_some())?;
        ensure!(prior.registration().1 == source && observed == measured, "conflicting placement observation in this fit");
    }
    Ok(observed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{geometry, mixed_issue};
    use crate::wire::placement::MotorContrast;
    use serde_json::{Value, json};

    #[test]
    fn mixed_bank_placement_evidence_requires_the_witness_on_cache_import_and_frozen_replay() -> Result<()> {
        let g = geometry(&digest(b"config"), &digest(b"tokenizer"))?;
        let substrate = digest(b"weights");
        let (mut forward, mounted) = mixed_issue(&g, &substrate)?;
        let mut guard = forward["histories"][0].clone();
        guard["world_id"] = json!("b");
        guard["fold"] = json!("guard");
        forward["histories"].as_array_mut().unwrap().push(guard);
        let source = PlacementMeasurementSource {
            checkpoint_revision: "fixture".into(),
            hook: portia_core::LayerHookPoint::ResidPost,
            cohorts: PlacementCohorts::Shared(PlacementCohort {
                registration_sha256: digest(b"registration"), worlds_sha256: digest(b"worlds"),
                fit_worlds: vec!["a".into()], guard_worlds: vec!["b".into()],
            }),
        };
        let probe = PlacementProbe {
            rule: "motor".into(), site: portia_core::LayerIndex::new(0).into(),
            role: OrganRole::ActuatorTransmission, allocation_sha256: digest(b"probe allocation"),
            predecessor_groups: BTreeSet::from([0]),
        };
        let contrast = MotorContrast { stock_margin: 2., turn_margin: 3., sham_margin: 2. };
        let expected = PlacementObservation {
            probe,
            upstream_executable_sha256: mounted["executable_sha256"].as_str().map(str::to_owned),
            measurement: PhysicalPlacementMeasurement::ActuatorTransmission {
                readout_sha256: digest(b"axis"), motor_executable_sha256: digest(b"turn"),
                angle_rad: 4.0_f64.to_radians(), promote_token: 1, suppress_token: 2,
                worlds: BTreeMap::from([("a".into(), contrast.clone()), ("b".into(), contrast)]),
            },
        };
        let req = json!({
            "schema_version":"portia-stage-placement-probe-v1", "forward":forward, "probe":expected.probe,
            "history_indices":[0,1], "contrast":{"promote":1,"suppress":2},
        });
        let issued = serde_json::to_string(&req)?;
        let decoded: Request = serde_json::from_str(&issued)?;
        let key = decoded.key(&g, &source)?;
        let plan = decoded.forward.plan_sha256.as_str();
        let mut histories = forward["histories"].clone();
        for row in histories.as_array_mut().unwrap() {
            row["spans"][1]["bank"] = row["spans"][1]["requested_bank"].clone();
        }
        let mut response = json!({
            "schema_version":"portia-stage-placement-result-v1", "request_sha256":digest(issued.as_bytes()),
            "mount":mounted, "histories":histories, "observation":expected,
        });
        let transaction = |value: &Value| -> Result<Vec<u8>> {
            let response = serde_json::to_string(value)?;
            Ok(serde_json::to_vec(&Transaction {
                geometry: g.clone(), source: source.clone(), request: issued.clone(),
                response_sha256: digest(response.as_bytes()), response, reissued: None,
            })?)
        };
        let temp = tempfile::tempdir()?;
        let cache = temp.path().join("cache");
        fs::create_dir(&cache)?;
        let file = directory(&cache)?.join(format!("{key}.json"));
        let local = ObservationGeometry { backend: "fixture CPU B".into(), ..g.clone() };
        let local_key = decoded.key(&local, &source)?;
        let stale = transaction(&response)?;
        fs::write(&file, &stale)?;
        let rejection = "lacks the physical single-rounding witness";
        assert!(verify_member(&stale, &expected, &source, plan, &substrate).unwrap_err().to_string().contains(rejection));
        assert!(import_key(&file, &digest(&stale), &local).unwrap_err().to_string().contains(rejection));
        let no_imports = ImportedObservations::from_archive(&[], &g)?;
        assert!(acquire(Some(&cache), &no_imports, &g, temp.path(), issued.as_bytes(), &source,
            || unreachable!("cache hit should be verified before any remeasurement"),
        ).unwrap_err().to_string().contains(rejection));

        response["bank_arithmetic"] = json!(StageBankArithmetic::PhysicalSingleRoundingV1);
        let verified = transaction(&response)?;
        fs::write(&file, &verified)?;
        verify_member(&verified, &expected, &source, plan, &substrate)?;
        assert_eq!(import_key(&file, &digest(&verified), &local)?, local_key);
        Ok(())
    }
}
