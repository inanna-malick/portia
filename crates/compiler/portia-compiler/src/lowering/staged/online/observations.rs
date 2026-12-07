//! Cache uncalibrated physical forward results. A refit verifies the original worker
//! transaction and applies its own stage calibration, allocation, and release checks.
#[path = "observations/placement.rs"]
pub mod placement;
use super::margin::NativeContrast;
use super::mount::StageSha256;
use super::{
    CaptureHistory, FitCheckpoint, ForwardOperand, StageBankArithmetic, StageForwardRequest, StageForwardResponse,
    StageMount, StagePass, StagePlacement,
};
use crate::ir::PlanTopologyWitness;
use crate::wire::WireCartridgeManifestJson;
use anyhow::{Context, Result, ensure};
use portia_arch::wire::deployment::BankRoutingPlan;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationGeometry {
    pub topology: PlanTopologyWitness,
    pub hidden_size: usize,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    /// Device, numerical libraries and hardware selected for the physical forward.
    pub backend: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::lowering::staged) struct IssuedForward {
    pub(in crate::lowering::staged) schema_version: String,
    pub(in crate::lowering::staged) plan_sha256: StageSha256,
    pub(in crate::lowering::staged) allocation_sha256: StageSha256,
    pub(in crate::lowering::staged) stage_index: usize,
    pub(in crate::lowering::staged) checkpoint: FitCheckpoint,
    pub(in crate::lowering::staged) checkpoint_config_sha256: StageSha256,
    pub(in crate::lowering::staged) installed_substrate_sha256: StageSha256,
    pub(in crate::lowering::staged) pass: StagePass,
    #[serde(default)]
    pub(in crate::lowering::staged) acquisition: Option<super::AcquisitionMount>,
    pub(in crate::lowering::staged) mount: StageMount<WireCartridgeManifestJson>,
    pub(in crate::lowering::staged) placement: StagePlacement<BankRoutingPlan>,
    #[serde(default)]
    pub(in crate::lowering::staged) deflation_bases: BTreeMap<String, PathBuf>,
    pub(in crate::lowering::staged) histories: Vec<CaptureHistory>,
    pub(in crate::lowering::staged) inputs: Vec<ForwardOperand>,
    #[serde(default)]
    pub(in crate::lowering::staged) logit_contrasts: Vec<ContrastOperand>,
}

#[derive(Deserialize, Serialize)]
pub(in crate::lowering::staged) struct ContrastOperand {
    pub(in crate::lowering::staged) tensor: String,
    #[serde(flatten)]
    pub(in crate::lowering::staged) contrast: NativeContrast,
    pub(in crate::lowering::staged) history_indices: Vec<usize>,
}

pub(in crate::lowering::staged) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn arithmetic_address(physical: String, arithmetic: Option<StageBankArithmetic>) -> Result<String> {
    match arithmetic {
        Some(arithmetic) => Ok(digest(&serde_json::to_vec(&("portia.stage.bank_arithmetic.v1", arithmetic, physical))?)),
        None => Ok(physical),
    }
}

fn address(raw: &[u8], geometry: &ObservationGeometry) -> Result<String> {
    let req: IssuedForward = serde_json::from_slice(raw)?;
    let bases = verified_bases(&req, geometry)?;
    // The forward measures unscaled positive-minus-negative logits. The requested
    // floor belongs to the new fit and is reapplied to these same raw observations.
    let contrasts = req.logit_contrasts.iter().map(|op| {
        (&op.tensor, &op.contrast.promote, &op.contrast.suppress, &op.history_indices)
    }).collect::<Vec<_>>();
    let physical = digest(&serde_json::to_vec(&(
        "portia.stage.observation.v3", geometry, &req.checkpoint, &req.installed_substrate_sha256,
        req.mount.identity(&req.installed_substrate_sha256).physical(), req.pass, &req.placement,
        &req.histories, &req.inputs, contrasts, bases,
    ))?);
    let physical = match &req.acquisition {
        Some(acquisition) => digest(&serde_json::to_vec(&("portia.stage.acquisition.v1", physical, acquisition))?),
        None => physical,
    };
    arithmetic_address(physical, StageBankArithmetic::for_projection(&req.mount, &req.histories))
}

fn verified_bases<'a>(req: &'a IssuedForward, geometry: &ObservationGeometry) -> Result<BTreeSet<&'a String>> {
    ensure!(
        req.schema_version == "portia-stage-forward-v2"
            && geometry.hidden_size > 0
            && geometry.base_intermediate_size > 0
            && !geometry.backend.is_empty()
            && req.checkpoint.compatibility == geometry.topology.compatibility
            && req.checkpoint_config_sha256.as_str()
                == req.checkpoint.compatibility.checkpoint_config_sha256(),
        "stage observation geometry differs from the checkpoint"
    );
    req.mount.verify_realization()?;
    if let Some(manifest) = req.mount.manifest() {
        ensure!(
            Some(manifest.physical_executable_sha256()?.as_str()) == req.mount.executable_sha256(),
            "cached mount differs from its physical coefficients"
        );
    }
    req.placement.verify(&req.mount, &req.histories)?;
    let mut bases = BTreeSet::new();
    for history in &req.histories {
        if let Some(acquisition) = &req.acquisition {
            ensure!(acquisition.substrate_sha256() == req.installed_substrate_sha256.as_str(), "cached acquisition substrate changed");
            acquisition.verify_history(history)?;
        } else {
            history.verify_effective_banks(&BTreeSet::new())?;
        }
        if let Some(crate::lowering::SiblingForward::Deflated(replay)) = &history.intervention {
            bases.insert(&replay.basis_sha256);
        }
    }
    ensure!(
        req.deflation_bases.keys().eq(bases.iter().copied())
            && req.deflation_bases.values().all(|p| p.is_absolute()),
        "forward intervention bases differ from the registered histories"
    );
    Ok(bases)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationReceipt {
    geometry: ObservationGeometry,
    physical_sha256: String,
    request_sha256: String,
    response_sha256: String,
    tensor_sha256: String,
}

fn local_file(directory: &Path, name: &Path) -> Result<PathBuf> {
    let root = directory.canonicalize()?;
    let path = root.join(name).canonicalize()?;
    ensure!(
        path.parent() == Some(root.as_path()) && path.is_file(),
        "forward evidence must be a local sibling file"
    );
    Ok(path)
}

fn file_digest(path: &Path) -> Result<String> {
    let mut sha = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

fn issued_address(
    request: &StageForwardRequest<'_>,
    issued: &[u8],
    geometry: &ObservationGeometry,
) -> Result<String> {
    // Compare serialized wire numbers, including the shortest decimal form of f32 weights.
    let actual: serde_json::Value = serde_json::from_slice(issued)?;
    let expected: serde_json::Value = serde_json::from_slice(&serde_json::to_vec(request)?)?;
    ensure!(
        actual == expected,
        "issued forward bytes differ from the current request"
    );
    for (basis_sha, path) in &request.deflation_bases {
        ensure!(
            file_digest(path)? == *basis_sha,
            "current replay basis bytes changed"
        );
    }
    address(issued, geometry)
}

fn open_receipt(
    directory: &Path,
    issued_raw: &[u8],
) -> Result<(ObservationReceipt, StageForwardResponse)> {
    let read =
        |name: &str| fs::read(local_file(directory, Path::new(name))?).map_err(anyhow::Error::from);
    let receipt: ObservationReceipt = serde_json::from_slice(&read("observation.json")?)?;
    let original = read("observed-request.json")?;
    let response_raw = read("response.json")?;
    let response: StageForwardResponse = serde_json::from_slice(&response_raw)?;
    let source: IssuedForward = serde_json::from_slice(&original)?;
    StageBankArithmetic::verify(StageBankArithmetic::for_projection(&source.mount, &source.histories), response.bank_arithmetic)?;
    ensure!(
        digest(&original) == receipt.request_sha256
            && digest(&response_raw) == receipt.response_sha256
            && response.request_sha256 == receipt.request_sha256
            && response.sidecar.sha256 == receipt.tensor_sha256
            && response.schema_version == "portia-stage-forward-result-v2"
            && source
                .mount
                .observed(source.installed_substrate_sha256.as_str(), &response.mount)
            && source.histories.len() == response.histories.len()
            && source
                .histories
                .iter()
                .zip(&response.histories)
                .all(|(a, b)| a.same_requested_cursor(b))
            && address(&original, &receipt.geometry)? == receipt.physical_sha256
            && address(issued_raw, &receipt.geometry)? == receipt.physical_sha256,
        "cached forward differs from its physical observation receipt"
    );
    let banks = super::super::replay::installed_banks(source.mount.manifest());
    for history in &response.histories {
        history.verify_effective_banks(&banks)?;
    }
    Ok((receipt, response))
}

/// A copied run may have been issued by another fit. Reopen the worker's
/// original transaction and hash the actual tensor bytes at their new location.
pub fn observed_request_sha256(directory: &Path, issued_raw: &[u8]) -> Result<String> {
    if !directory.join("observation.json").try_exists()? {
        ensure!(
            !directory.join("observed-request.json").try_exists()?,
            "missing forward observation receipt"
        );
        return Ok(digest(issued_raw));
    }
    let (receipt, response) = open_receipt(directory, issued_raw)?;
    let tensor = local_file(directory, Path::new(tensor_name(&response.sidecar.path)?))?;
    ensure!(
        file_digest(&tensor)? == receipt.tensor_sha256,
        "cached forward tensor bytes changed"
    );
    Ok(receipt.request_sha256)
}

/// A fresh response carries the groups selected by its issuer. A refit may select
/// different logical consumers of the same address-bearing projected executable;
/// only the preserved, authenticated original response can speak for that read.
pub(in crate::lowering::staged) fn observed_mount_matches<
    M: std::borrow::Borrow<WireCartridgeManifestJson>,
>(
    directory: &Path,
    issued: &[u8],
    requested: &StageMount<M>,
    substrate: &str,
    response: &StageForwardResponse,
) -> Result<bool> {
    if !directory.join("observation.json").try_exists()? {
        return Ok(requested.observed(substrate, &response.mount));
    }
    let source = StageSha256::try_from(substrate.to_owned())?;
    if requested.identity(&source).physical() != response.mount.physical() {
        return Ok(false);
    }
    let (_, original) = open_receipt(directory, issued)?;
    Ok(original.mount == response.mount
        && original.histories == response.histories
        && original.bank_arithmetic == response.bank_arithmetic
        && original.sidecar == response.sidecar
        && original.request_sha256 == response.request_sha256
        && original.schema_version == response.schema_version)
}

fn tensor_name(path: &Path) -> Result<&std::ffi::OsStr> {
    let mut parts = path.components();
    let Some(Component::Normal(name)) = parts.next() else {
        anyhow::bail!("invalid forward tensor filename");
    };
    ensure!(
        parts.next().is_none() && path.extension().is_some_and(|e| e == "safetensors"),
        "forward tensor must be a local safetensors file"
    );
    Ok(name)
}

fn copy_observation(from: &Path, to: &Path, measured: &StageForwardResponse) -> Result<()> {
    let tensor = Path::new(tensor_name(&measured.sidecar.path)?);
    for name in [
        Path::new("observed-request.json"),
        Path::new("response.json"),
        tensor,
        Path::new("observation.json"),
    ] {
        let src = local_file(from, name)?;
        let mut dst = fs::File::create_new(to.join(name))?;
        std::io::copy(&mut fs::File::open(src)?, &mut dst)?;
    }
    Ok(())
}

fn verify_rows(
    request: &StageForwardRequest<'_>,
    response: &StageForwardResponse,
    sha: &str,
    directory: &Path,
    geometry: &ObservationGeometry,
) -> Result<()> {
    let (_, matrices) = request.verify_observation(response, sha, directory)?;
    ensure!(
        request.inputs.iter().all(|op| matrices[&op.tensor]
            .iter()
            .all(|r| r.len() == geometry.hidden_size)),
        "stage receiver width differs from the installed residual geometry"
    );
    Ok(())
}

fn receive(
    from: &Path,
    to: &Path,
    request: &StageForwardRequest<'_>,
    issued: &[u8],
    geometry: &ObservationGeometry,
    key: &str,
) -> Result<(StageForwardResponse, String)> {
    let response: StageForwardResponse =
        serde_json::from_slice(&fs::read(local_file(from, Path::new("response.json"))?)?)?;
    copy_observation(from, to, &response)?;
    let (receipt, measured) = open_receipt(to, issued)?;
    ensure!(
        &receipt.geometry == geometry && receipt.physical_sha256 == key,
        "physical cache entry has another address"
    );
    verify_rows(request, &measured, &receipt.request_sha256, to, geometry)?;
    Ok((measured, receipt.request_sha256))
}

/// Index only the directories authenticated by the explicitly supplied detached
/// archive. Acquisition preserves the original producer's geometry and readback.
pub struct ImportedObservations {
    current: ObservationGeometry,
    entries: BTreeMap<String, ImportedObservation>,
    placements: BTreeMap<String, ArchivedObservation>,
}

/// A stage directory and its immutable receipt identity from the detached package inventory.
#[derive(Clone, Debug)]
pub struct ArchivedObservation {
    source: ArchivedSource,
    receipt_sha256: String,
}

#[derive(Clone, Debug)]
enum ArchivedSource {
    Forward(PathBuf),
    Placement(PathBuf),
}

impl ArchivedObservation {
    pub(in crate::lowering::staged) fn new(directory: PathBuf, receipt_sha256: String) -> Self {
        Self {
            source: ArchivedSource::Forward(directory),
            receipt_sha256,
        }
    }

    pub(in crate::lowering::staged) fn placement(file: PathBuf, receipt_sha256: String) -> Self {
        Self { source: ArchivedSource::Placement(file), receipt_sha256 }
    }

    pub fn directory(&self) -> &Path {
        match &self.source {
            ArchivedSource::Forward(dir) => dir,
            ArchivedSource::Placement(file) => file.parent().expect("verified placement member"),
        }
    }
}

struct ImportedObservation {
    archive: ArchivedObservation,
    receipt: ObservationReceipt,
}

impl ImportedObservations {
    pub fn from_archive(
        sources: &[ArchivedObservation],
        current: &ObservationGeometry,
    ) -> Result<Self> {
        let mut entries = BTreeMap::<String, ImportedObservation>::new();
        let mut placements = BTreeMap::new();
        for source in sources {
            if let ArchivedSource::Placement(file) = &source.source {
                let key = placement::import_key(file, &source.receipt_sha256, current)?;
                ensure!(placements.insert(key, source.clone()).is_none(), "duplicate detached placement probe");
                continue;
            }
            let directory = source.directory();
            let original = fs::read(local_file(directory, Path::new("observed-request.json"))?)?;
            let raw = fs::read(local_file(directory, Path::new("observation.json"))?)?;
            ensure!(
                digest(&raw) == source.receipt_sha256,
                "observation differs from its detached package inventory"
            );
            // Verify the original worker response before letting any host-local
            // geometry participate in address derivation.
            let (receipt, _) = open_receipt(directory, &original)?;
            // Omit the host comparison only for explicit archive reuse. Actual dtype,
            // topology, substrate, mount, hooks, and rows must still match the current fit.
            let source_as_local = ObservationGeometry {
                backend: current.backend.clone(),
                ..receipt.geometry.clone()
            };
            let key = address(&original, &source_as_local)?;
            if let Some(previous) = entries.get(&key) {
                ensure!(
                    previous.receipt.tensor_sha256 == receipt.tensor_sha256,
                    "explicit archive contains disagreeing raw measurements for the same physical request"
                );
            } else {
                entries.insert(
                    key,
                    ImportedObservation {
                        archive: source.clone(),
                        receipt,
                    },
                );
            }
        }
        Ok(Self {
            current: current.clone(),
            entries,
            placements,
        })
    }

    pub fn observe(
        &self,
        directory: &Path,
        request: &StageForwardRequest<'_>,
        issued: &[u8],
    ) -> Result<Option<(StageForwardResponse, String)>> {
        if self.entries.is_empty() {
            return Ok(None);
        }
        let Some(entry) = self
            .entries
            .get(&issued_address(request, issued, &self.current)?)
        else {
            return Ok(None);
        };
        let result = receive(
            entry.archive.directory(),
            directory,
            request,
            issued,
            &entry.receipt.geometry,
            &entry.receipt.physical_sha256,
        )?;
        ensure!(
            file_digest(&local_file(directory, Path::new("observation.json"))?)?
                == entry.archive.receipt_sha256,
            "imported observation changed after the detached archive was opened"
        );
        Ok(Some(result))
    }
}

/// The caller has already resolved and verified intervention bases on the current
/// capture. A hit goes through the ordinary response verifier and historical fit binders.
pub fn acquire(
    cache: &Path,
    geometry: ObservationGeometry,
    directory: &Path,
    request: &StageForwardRequest<'_>,
    issued: &[u8],
    forward: impl FnOnce() -> Result<()>,
) -> Result<(StageForwardResponse, String)> {
    let key = issued_address(request, issued, &geometry)?;
    fs::create_dir_all(cache)?;
    let entry = cache.join(&key);
    if entry.try_exists()? {
        ensure!(
            entry.canonicalize()?.starts_with(cache.canonicalize()?),
            "physical cache entry escapes store"
        );
        return receive(&entry, directory, request, issued, &geometry, &key);
    }
    let (response, issued_sha) = measure(&geometry, &key, directory, request, issued, forward)?;
    let temp = tempfile::tempdir_in(cache)?;
    copy_observation(directory, temp.path(), &response)?;
    match fs::rename(temp.path(), &entry) {
        Ok(()) => (),
        Err(_) if entry.is_dir() => {
            let (winner, observed) = open_receipt(&entry, issued)?;
            ensure!(
                winner.geometry == geometry
                    && winner.physical_sha256 == key
                    && observed.histories == response.histories
                    && observed.mount.physical() == response.mount.physical()
                    && winner.tensor_sha256 == response.sidecar.sha256,
                "concurrent physical captures disagree at the same address"
            );
            let tensor = local_file(&entry, Path::new(tensor_name(&observed.sidecar.path)?))?;
            ensure!(
                file_digest(&tensor)? == winner.tensor_sha256,
                "concurrent observation tensor changed"
            );
        }
        Err(e) => return Err(e).context("publish complete physical observation"),
    }
    Ok((response, issued_sha))
}

/// Issue and archive a real worker measurement even when no mutable cache was requested.
pub fn acquire_uncached(
    geometry: &ObservationGeometry,
    directory: &Path,
    request: &StageForwardRequest<'_>,
    issued: &[u8],
    forward: impl FnOnce() -> Result<()>,
) -> Result<(StageForwardResponse, String)> {
    let key = issued_address(request, issued, geometry)?;
    measure(geometry, &key, directory, request, issued, forward)
}

fn measure(
    geometry: &ObservationGeometry,
    key: &str,
    directory: &Path,
    request: &StageForwardRequest<'_>,
    issued: &[u8],
    forward: impl FnOnce() -> Result<()>,
) -> Result<(StageForwardResponse, String)> {
    forward()?;
    let raw = fs::read(local_file(directory, Path::new("response.json"))?)?;
    let response: StageForwardResponse = serde_json::from_slice(&raw)?;
    let issued_sha = digest(issued);
    verify_rows(request, &response, &issued_sha, directory, geometry)?;
    tensor_name(&response.sidecar.path)?;
    let receipt = ObservationReceipt {
        geometry: geometry.clone(),
        physical_sha256: key.to_owned(),
        request_sha256: issued_sha.clone(),
        response_sha256: digest(&raw),
        tensor_sha256: response.sidecar.sha256.clone(),
    };
    fs::write(directory.join("observed-request.json"), issued)?;
    fs::write(
        directory.join("observation.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok((response, issued_sha))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use portia_core::{
        CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind, LayerIndex, QueryLayout,
        RmsNormWeightConvention,
    };
    use serde_json::{Value, json};

    pub(super) fn geometry(config: &str, tokenizer: &str) -> Result<ObservationGeometry> {
        Ok(ObservationGeometry {
            topology: PlanTopologyWitness {
                compatibility: CheckpointCompatibilityKey::new(
                    "Qwen/Qwen3-0.6B",
                    config,
                    tokenizer,
                    ComputeDtype::Bfloat16,
                    None,
                )?,
                rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
                query_layout: QueryLayout::Plain,
                layer_attention_kinds: vec![LayerAttentionKind::FullGqa; 2],
                tie_word_embeddings: true,
                passthrough_rotary_dim: 0,
            },
            hidden_size: 2,
            base_intermediate_size: 4,
            widened_slots: 2,
            backend: "fixture CPU A".into(),
        })
    }

    fn issued(geometry: &ObservationGeometry, source: &str) -> Value {
        json!({
            "schema_version":"portia-stage-forward-v2","plan_sha256":digest(b"plan"),"stage_index":0,
            "allocation_sha256":digest(b"allocation"), "installed_substrate_sha256":source,
            "checkpoint_config_sha256":geometry.topology.compatibility.checkpoint_config_sha256(),
            "checkpoint":{"revision":"fixture","compatibility":geometry.topology.compatibility},
            "mount":{"kind":"substrate"},"placement":{"kind":"permanent_static"},"pass":"predecessors",
            "histories":[{"world_id":"a","pack":"fixture","fold":"fit","role":"positive",
                "spans":[{"requested_bank":"Base","bank":"Base","token_ids":[4,7]}]}],
            "inputs":[{"tensor":"receiver.0","layer":0,"hook":"pre_mlp_normalized","history_indices":[0]}],
            "logit_contrasts":[{"tensor":"observed_margin.0","promote":[5],"suppress":[6],"history_indices":[0]}]
        })
    }

    fn shared_carrier() -> Result<(
        crate::ir::regalloc::RegisterAllocationPlan,
        WireCartridgeManifestJson,
        BankRoutingPlan,
    )> {
        use crate::ir::{HostSpan, Locus, Organ, regalloc::allocate_neural_registers};
        use crate::wire::{DarkReadoutClaim, OmegaDarkFrame};
        use portia_arch::{
            ir_id::ClipboardSlotId,
            wire::deployment::{BankProtocol, recurrent::ShutterRole},
        };
        use portia_core::{CartridgeBank, Mode};
        let bank = CartridgeBank::ModePayload(Mode::Read);
        let consumer = || {
            Locus::new()
                .drives(Organ::PhaseCarrier {
                    installed_slot: ClipboardSlotId::new_local(),
                    role: ShutterRole::WriteRead,
                    frame: OmegaDarkFrame {
                        claim: DarkReadoutClaim::CheckedLowLeakage,
                        rail: vec![0., 1.],
                        wires: vec![],
                    },
                    amplitude: 0.5,
                    probe_count: 1,
                })
                .mounted_on(HostSpan::dynamic_bank(bank))
        };
        let allocation = allocate_neural_registers(&consumer().and(consumer()), 2)?;
        let mut manifest = WireCartridgeManifestJson {
            base_intermediate_size: 4,
            widened_slots: 2,
            ..Default::default()
        };
        manifest.banks.entry(bank.into()).or_default().insert(
            LayerIndex::new(0),
            vec![serde_json::from_value(
                json!({"slot_lo":4,"slot_hi":6,"w_gate":[[1.,0.],[-1.,0.]],
                "w_up":[[1.,0.],[-1.,0.]],"w_down":[[0.,0.],[0.5,0.5]]}),
            )?],
        );
        let protocol = BankProtocol::QwenPostThinkDirect;
        let steered_banks = BTreeSet::from([bank]);
        let routing = BankRoutingPlan {
            protocol,
            declared_base_passthrough_banks: protocol
                .reachable_banks()
                .difference(&steered_banks)
                .copied()
                .collect(),
            steered_banks,
        };
        Ok((allocation, manifest, routing))
    }

    pub(super) fn mixed_issue(g: &ObservationGeometry, substrate: &str) -> Result<(Value, Value)> {
        let (allocation, manifest, routing) = shared_carrier()?;
        let bank = portia_core::CartridgeBank::ModePayload(portia_core::Mode::Read);
        let mount = StageMount::from_projection(&allocation, &BTreeSet::from([0]), Some(&manifest), |_| unreachable!())?;
        let installed = StageSha256::try_from(substrate.to_owned())?;
        let mut fixture = issued(g, substrate);
        fixture["mount"] = serde_json::to_value(&mount)?;
        fixture["placement"] = json!({"kind":"routed", "bank_routing_plan":routing});
        fixture["histories"][0]["spans"] = json!([
            {"requested_bank":"Base", "bank":"Base", "token_ids":[4]},
            {"requested_bank":bank, "bank":"Base", "token_ids":[7]}
        ]);
        Ok((fixture, serde_json::to_value(mount.identity(&installed))?))
    }

    #[test]
    fn mixed_bank_receiver_evidence_cannot_be_addressed_on_another_backend_without_its_proof() -> Result<()> {
        let g = geometry(&digest(b"config"), &digest(b"tokenizer"))?;
        let (fixture, mounted) = mixed_issue(&g, &digest(b"weights"))?;
        let issue = serde_json::to_vec(&fixture)?;
        let sha = digest(&issue);
        let key = address(&issue, &g)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        fs::write(path.join("observed-request.json"), &issue)?;
        let mut histories = fixture["histories"].clone();
        histories[0]["spans"][1]["bank"] = histories[0]["spans"][1]["requested_bank"].clone();
        let response = |arithmetic| json!({
            "schema_version":"portia-stage-forward-result-v2", "request_sha256":sha,
            "mount":mounted, "histories":histories, "bank_arithmetic":arithmetic,
            "sidecar":{"path":"rows.safetensors", "sha256":digest(b"sidecar")}
        });
        let write = |response: Value| -> Result<ArchivedObservation> {
            let raw = serde_json::to_vec(&response)?;
            fs::write(path.join("response.json"), &raw)?;
            // Even a file presented at the current address cannot claim old arithmetic.
            let receipt = serde_json::to_vec(&ObservationReceipt {
                geometry: g.clone(), physical_sha256: key.clone(), request_sha256: sha.clone(),
                response_sha256: digest(&raw), tensor_sha256: digest(b"sidecar"),
            })?;
            fs::write(path.join("observation.json"), &receipt)?;
            Ok(ArchivedObservation::new(path.to_owned(), digest(&receipt)))
        };
        let local = ObservationGeometry { backend: "fixture CPU B".into(), ..g.clone() };
        let mut stale = response(Value::Null);
        stale.as_object_mut().unwrap().remove("bank_arithmetic");
        let archived = write(stale)?;
        let rejection = "lacks the physical single-rounding witness";
        assert!(open_receipt(path, &issue).err().unwrap().to_string().contains(rejection));
        assert!(ImportedObservations::from_archive(&[archived], &local).err().unwrap().to_string().contains(rejection));

        let current = write(response(json!(StageBankArithmetic::PhysicalSingleRoundingV1)))?;
        assert!(open_receipt(path, &issue).is_ok());
        let imported = ImportedObservations::from_archive(&[current], &local)?;
        assert!(imported.entries.contains_key(&address(&issue, &local)?));
        Ok(())
    }

    #[test]
    fn observation_address_tracks_physical_dependencies_across_eight_refits() -> Result<()> {
        let g = geometry(&digest(b"config"), &digest(b"tokenizer"))?;
        let origin = issued(&g, &digest(b"weights"));
        let key = |record: &Value| address(&serde_json::to_vec(record)?, &g);
        let stock = key(&origin)?;
        for i in 0..8 {
            let mut fit = origin.clone();
            fit["allocation_sha256"] = json!(digest(format!("allocation {i}").as_bytes()));
            fit["plan_sha256"] = json!(digest(format!("program {i}").as_bytes()));
            fit["stage_index"] = json!(i + 3);
            fit["logit_contrasts"][0]["target_margin"] = json!(i as f64 / 2.);
            assert_eq!(key(&fit)?, stock);
        }
        for (path, different) in [
            ("/histories/0/fold", json!("guard")),
            ("/histories/0/role", json!("negative")),
            ("/histories/0/world_id", json!("b")),
            ("/histories/0/pack", json!("other")),
            ("/histories/0/spans/0/token_ids", json!([7, 4])),
            (
                "/histories/0/spans/0/requested_bank",
                json!("ThinkingStance"),
            ),
            ("/inputs/0/layer", json!(1)),
            ("/inputs/0/hook", json!("resid_pre")),
            ("/inputs/0/history_indices", json!([0, 0])),
            ("/logit_contrasts/0/promote", json!([8])),
            ("/pass", json!("deployed")),
            (
                "/installed_substrate_sha256",
                json!(digest(b"other weights")),
            ),
        ] {
            let mut changed = origin.clone();
            *changed.pointer_mut(path).unwrap() = different;
            assert_ne!(key(&changed)?, stock, "{path}");
        }
        let bytes = serde_json::to_vec(&origin)?;
        for changed in [
            ObservationGeometry {
                backend: "different kernel".into(),
                ..g.clone()
            },
            ObservationGeometry {
                hidden_size: 4,
                ..g.clone()
            },
            ObservationGeometry {
                widened_slots: 4,
                ..g.clone()
            },
            ObservationGeometry {
                base_intermediate_size: 8,
                ..g.clone()
            },
        ] {
            assert_ne!(address(&bytes, &changed)?, stock);
        }
        let mut projection = WireCartridgeManifestJson {
            base_intermediate_size: 4,
            widened_slots: 2,
            ..Default::default()
        };
        let mount = |manifest: &WireCartridgeManifestJson| -> Result<Value> {
            Ok(
                json!({"kind":"overlay","groups":[1],"realization":{"kind":"runtime"},
                "manifest":manifest,"executable_sha256":manifest.physical_executable_sha256()?}),
            )
        };
        let mut switched = origin.clone();
        projection.permanent_static.insert(
            LayerIndex::new(0),
            vec![serde_json::from_value(json!({
                "slot_lo":4,"slot_hi":5,"w_gate":[[1.,0.]],"w_up":[[1.,0.]],"w_down":[[1.],[0.]]
            }))?],
        );
        switched["mount"] = mount(&projection)?;
        let armed = key(&switched)?;
        assert_ne!(armed, stock);
        projection
            .permanent_static
            .get_mut(&LayerIndex::new(0))
            .unwrap()[0]
            .w_down[0][0] = 2.;
        switched["mount"] = mount(&projection)?;
        assert_ne!(key(&switched)?, armed);
        switched["mount"]["executable_sha256"] = json!(digest(b"forged"));
        assert!(key(&switched).is_err());

        let basis = digest(b"ordered basis");
        let mut deflated = origin.clone();
        deflated["histories"][0]["intervention"] = json!({"basis_sha256":basis,"prompt_tokens":1,
            "site":{"layer":0,"stem_lo":0,"stem_hi":1,"hook_point":"pre_mlp_normalized"},"preceding_siblings":1});
        deflated["deflation_bases"] = json!({(basis.clone()):"/old/verified.safetensors"});
        let lane = key(&deflated)?;
        assert_ne!(lane, stock);
        deflated["deflation_bases"][&basis] = json!("/relocated/basis.safetensors");
        assert_eq!(key(&deflated)?, lane);
        deflated["histories"][0]["intervention"]["preceding_siblings"] = json!(0);
        assert_ne!(key(&deflated)?, lane);
        deflated["deflation_bases"] = json!({});
        assert!(key(&deflated).is_err());
        Ok(())
    }

    #[test]
    fn relocated_shared_carrier_keeps_original_groups_and_checks_tensor_bytes() -> Result<()> {
        use super::super::{StageForwardHook, SubstrateMount};
        use safetensors::tensor::{Dtype, TensorView, serialize};
        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        fs::write(
            dir.join("config.json"),
            br#"{"model_type":"qwen3","hidden_size":2,"intermediate_size":4}"#,
        )?;
        fs::write(
            dir.join("tokenizer.json"),
            br#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
        )?;
        let row = [0u8; 8];
        let tensor = serialize(
            [("receiver.0", TensorView::new(Dtype::F32, vec![1, 2], &row)?)],
            None,
        )?;
        fs::write(dir.join("model.safetensors"), &tensor)?;
        let installed = SubstrateMount::read(dir)?;
        let g = geometry(
            &installed.installed().files["config.json"],
            &installed.installed().worker_tokenizer_sha256,
        )?;
        let checkpoint = FitCheckpoint {
            compatibility: g.topology.compatibility.clone(),
            revision: "fixture".into(),
        };
        let plan = digest(b"first fit");
        let second_plan = digest(b"new fit");
        let mut fixture = issued(&g, installed.sha256());
        let bank = portia_core::CartridgeBank::ModePayload(portia_core::Mode::Read);
        fixture["histories"][0]["spans"][0]["requested_bank"] = json!(bank);
        let (allocation, manifest, routing) = shared_carrier()?;
        let projection = |groups: &[usize]| {
            StageMount::from_projection(
                &allocation,
                &groups.iter().copied().collect(),
                Some(&manifest),
                |_| unreachable!(),
            )
        };
        let executable = manifest.physical_executable_sha256()?;
        let mut request = StageForwardRequest {
            acquisition: None,
            schema_version: "portia-stage-forward-v2",
            plan_sha256: &plan,
            stage_index: 0,
            checkpoint_config_sha256: checkpoint.compatibility.checkpoint_config_sha256(),
            checkpoint: &checkpoint,
            installed_substrate_sha256: &installed,
            allocation_sha256: allocation.physical_sha256()?,
            pass: StagePass::Predecessors,
            mount: projection(&[0])?,
            placement: StagePlacement::Routed {
                bank_routing_plan: &routing,
            },
            deflation_bases: BTreeMap::new(),
            layer_a_dense_deltas: Vec::new(),
            histories: serde_json::from_value(fixture["histories"].clone())?,
            inputs: vec![ForwardOperand {
                tensor: "receiver.0".into(),
                layer: LayerIndex::new(0),
                hook: StageForwardHook::PreMlpNormalized,
                history_indices: vec![0],
            }],
            logit_contrasts: vec![],
        };
        let issue = serde_json::to_vec_pretty(&request)?;
        let origin = dir.join("first");
        fs::create_dir(&origin)?;
        let (_, old_sha) = acquire_uncached(&g, &origin, &request, &issue, || {
            fs::write(origin.join("rows.safetensors"), &tensor)?;
            let mut consumed = request.histories.clone();
            consumed[0].spans[0].bank = bank;
            fs::write(
                origin.join("response.json"),
                serde_json::to_vec(&json!({
                    "schema_version":"portia-stage-forward-result-v2","request_sha256":digest(&issue),
                    "mount":{"kind":"overlay","installed_substrate_sha256":installed.sha256(),"groups":[0],"executable_sha256":executable},
                    "histories":consumed,"sidecar":{"path":"rows.safetensors","sha256":digest(&tensor)}
                }))?,
            )?;
            Ok(())
        })?;
        let archive = dir.join("moved");
        fs::rename(&origin, &archive)?;
        request.plan_sha256 = &second_plan;
        request.mount = projection(&[0, 1])?;
        let updated = serde_json::to_vec(&request)?;
        let local = ObservationGeometry {
            backend: "fixture CPU B".into(),
            ..g
        };
        let source = ArchivedObservation::new(
            archive.clone(),
            file_digest(&archive.join("observation.json"))?,
        );
        let wrong = ArchivedObservation::new(archive, digest(b"another producer receipt"));
        assert!(ImportedObservations::from_archive(&[wrong], &local).is_err());
        let imported = ImportedObservations::from_archive(&[source], &local)?;
        let destination = dir.join("second");
        fs::create_dir(&destination)?;
        let (mut response, original_sha) =
            imported.observe(&destination, &request, &updated)?.unwrap();
        assert_ne!(digest(&updated), old_sha);
        assert_eq!(original_sha, old_sha);
        assert_eq!(response.request_sha256, old_sha);
        assert_eq!(serde_json::to_value(&response.mount)?["groups"], json!([0]));
        // Replacing the origin groups with the current valid projection still falsifies the receipt.
        response.mount = serde_json::from_value(
            json!({"kind":"overlay","groups":[0,1],"executable_sha256":executable,
            "installed_substrate_sha256":installed.sha256()}),
        )?;
        assert!(
            request
                .verify_observation(&response, &old_sha, &destination)
                .is_err()
        );
        request.mount = projection(&[1])?;
        let other = dir.join("other_receiver");
        fs::create_dir(&other)?;
        let (_, same_origin) = imported
            .observe(&other, &request, &serde_json::to_vec(&request)?)?
            .unwrap();
        assert_eq!(same_origin, old_sha);
        assert_eq!(observed_request_sha256(&destination, &updated)?, old_sha);
        let old_receipt: ObservationReceipt =
            serde_json::from_slice(&fs::read(destination.join("observation.json"))?)?;
        assert_ne!(old_receipt.geometry.backend, local.backend);
        request.pass = StagePass::Deployed;
        assert!(
            imported
                .observe(&destination, &request, &serde_json::to_vec(&request)?)?
                .is_none()
        );
        fs::write(destination.join("rows.safetensors"), b"changed in transit")?;
        assert!(observed_request_sha256(&destination, &updated).is_err());
        fs::write(destination.join("rows.safetensors"), &tensor)?;
        fs::write(destination.join("observed-request.json"), &updated)?;
        assert!(observed_request_sha256(&destination, &updated).is_err());
        Ok(())
    }
}
