//! Replay the exact lowering and independently execute the emitted coefficients in BF16.
mod native;
mod headwind;
mod shutters;
mod routing;
use super::prepare::digest;
use super::{FitKernel, FitResponse, PreparedFit};
use crate::wire::fitting::{CompilationMode, CompilationReceipt, FitDisposition, NumericalFitTransaction};
use crate::wire::sealed::{
    seal_verified_manifest, synthesize_manifest_sham_c1_receipt, PublishedCartridge, RapidUnsealed,
    SealGuardEvidence, DEFAULT_SEAL_SHAM_SEED,
};
use crate::wire::{WireCartridgeHeader, WireCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, ensure, Context, Result};
use portia_core::{MountPolicy, WireBankKey};
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::{Component, Path, PathBuf},
};

pub fn write_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), value)?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}

pub(super) fn rows(
    archive: &SafeTensors<'_>,
    key: &str,
    s: usize,
    h: usize,
) -> Result<Vec<Vec<f32>>> {
    let v = archive
        .tensor(key)
        .with_context(|| format!("missing fitted tensor {key}"))?;
    ensure!(
        v.shape() == [s, h] && s > 0 && h > 0,
        "{key}: expected [{s},{h}], got {:?}",
        v.shape()
    );
    let flat: Vec<f32> = match v.dtype() {
        Dtype::F32 => v
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => v
            .data()
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        _ => bail!(
            "{key}: unsupported fitted coefficient dtype {:?}",
            v.dtype()
        ),
    };
    ensure!(
        flat.iter().all(|v| v.is_finite()),
        "{key}: nonfinite fitted coefficient"
    );
    Ok(flat.chunks_exact(h).map(<[_]>::to_vec).collect())
}

pub(super) fn slot_entry(
    base: usize,
    (lo, hi): (usize, usize),
    gate: Vec<Vec<f32>>,
    up: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
) -> Result<WireSlotEntryJson> {
    ensure!(
        hi > lo
            && down.len() == hi - lo
            && !down[0].is_empty()
            && down.iter().all(|r| r.len() == down[0].len()),
        "physical fit row shape differs from allocation"
    );
    let mut entry = WireSlotEntryJson {
        slot_lo: base.checked_add(lo).context("slot overflow")?,
        slot_hi: base.checked_add(hi).context("slot overflow")?,
        w_gate: gate,
        w_up: up,
        w_down: (0..down[0].len())
            .map(|i| down.iter().map(|r| r[i]).collect())
            .collect(),
        router_weights: None,
        router_biases: None,
        post_conv_calibrated: false,
        pass_scale: [1.; 3],
    };
    // The deployed register is BF16. Its signature, stage replay and audits must
    // all address exactly the coefficients that a stock prefill can install.
    for coefficient in entry.w_gate.iter_mut().chain(&mut entry.w_up).chain(&mut entry.w_down).flatten() {
        *coefficient = half::bf16::from_f32(*coefficient).to_f32();
    }
    entry.verify_dimensions(down[0].len())?;
    Ok(entry)
}

pub(super) fn mount_entry(
    manifest: &mut WireCartridgeManifestJson,
    mount: MountPolicy,
    layer: portia_core::LayerIndex,
    entry: WireSlotEntryJson,
) {
    let bank = match mount {
        MountPolicy::PermanentStatic => &mut manifest.permanent_static,
        MountPolicy::DynamicBank(b) => manifest.banks.entry(WireBankKey(b)).or_default(),
    };
    bank.entry(layer).or_default().push(entry);
}

impl PreparedFit {
    pub fn bind_native_origin(&mut self, origin:crate::wire::fitting::NativeOrigin)->Result<()> {
        let source=self.native_source.as_ref().context("overlay did not declare the native fit source")?;
        ensure!(source.capture.sha256==origin.compilation.capture_sha256 && source.source_substrate_sha256==origin.source_substrate_sha256
            && self.installed_substrate_sha256.as_ref()==Some(&origin.installed_substrate_sha256),
            "native origin does not match the source and installed substrate of this independently measured overlay");
        self.native_origin=Some(Box::new(origin));
        Ok(())
    }

    /// A publication or exported request cannot replace any artifact consumed to produce it.
    pub fn check_output(
        &self,
        output: &Path,
        installed: Option<&Path>,
        other: &[&Path],
    ) -> Result<()> {
        let target = if output.try_exists()? {
            output.canonicalize()?
        } else {
            output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
                .canonicalize()?.join(output.file_name().context("fit output needs a filename")?)
        };
        if let Some(directory) = installed {
            ensure!(
                !target.starts_with(directory.canonicalize()?),
                "output overwrites the installed checkpoint"
            );
        }
        let fragments = self.source_directory.join("stance-fragments");
        for sha in &self.stance_fragments {
            ensure!(portia_core::provenance::is_valid_sha256_hex(sha), "invalid stance fragment digest");
            ensure!(!target.starts_with(fragments.join(sha)), "output overwrites a registered stance fragment");
        }
        let mut protected = vec![self.source_path.clone(), self.request.capture.path.clone()];
        if let Some(original) = &self.native_source {
            let dir=self.source_path.parent().context("source capture needs a parent directory")?;
            ensure!(!target.starts_with(dir.join(&original.checkpoint).canonicalize()?), "output overwrites the native source checkpoint");
            protected.push(dir.join(&original.capture.path));
            protected.extend(original.placement_evidence.iter().map(|f|dir.join(&f.path)));
            if let Some(files)=&original.numerical { protected.extend([dir.join(&files.request.path),dir.join(&files.response.path)]); }
        }
        protected.extend(other.iter().map(|p| p.to_path_buf()));
        for file in [&self.request.supplemental, &self.request.operands, &self.request.recurrent_shutter_request]
            .into_iter()
            .flatten()
        {
            protected.push(file.path.clone());
        }
        for stage in self.stage_replay.iter().flat_map(|archive| &archive.stages) {
            for arm in std::iter::once(&stage.predecessor).chain(stage.deployed.as_ref()) {
                protected.push(self.stage_directory.join(&arm.sidecar.sidecar_rel_path));
            }
        }
        for carrier in self.phase_carriers.values() {
            let preview=self.source_directory.join(&carrier.measurement.preview_checkpoint);
            ensure!(!target.starts_with(preview.canonicalize()?), "output overwrites the physical phase preview");
            protected.push(self.source_directory.join(&carrier.measurement.rail.capture_file));
        }
        use std::os::unix::fs::MetadataExt;
        let destination_inode = target.metadata().ok().map(|m| (m.dev(), m.ino()));
        for path in protected {
            let source = path.canonicalize()?;
            let same_inode = if let Some(inode) = destination_inode {
                let m = source.metadata()?;
                inode == (m.dev(), m.ino())
            } else { false };
            ensure!(
                target != source && !same_inode,
                "output overwrites measured input {}",
                path.display()
            );
        }
        Ok(())
    }
}

/// Constructed together once all three input digests have been verified.
struct VerifiedNumericalFit {
    receipt: NumericalFitTransaction,
    measurements: FitMeasurements,
    request: PathBuf,
    response: PathBuf,
    coefficients: PathBuf,
}

impl VerifiedNumericalFit {
    fn inputs(&self) -> [&Path; 3] {
        [&self.request, &self.response, &self.coefficients]
    }
}

pub struct FittedCandidate {
    pub manifest: WireCartridgeManifestJson,
    pub measurements: BTreeMap<String, BTreeMap<String, f64>>,
    numerical: Option<VerifiedNumericalFit>,
    interference: Option<crate::lowering::StageInterferenceReport>,
    verified_sha256: String,
}

impl FittedCandidate {
    pub(super) fn transaction_digest(request:&super::FitRequest, manifest:&WireCartridgeManifestJson, numerical:Option<&crate::wire::fitting::NumericalFitTransaction>) -> Result<String> {
        use sha2::{Digest,Sha256};
        let mut hash=Sha256::new();
        hash.update(b"portia.recurrent.fitted-projection.v1\0");
        serde_json::to_writer(&mut hash,&(request,manifest,numerical))?;
        Ok(format!("{:x}",hash.finalize()))
    }
    pub(super) fn verify_source(&self,prepared:&PreparedFit)->Result<()> {
        let receipt = self.numerical.as_ref().map(|fit| &fit.receipt);
        ensure!(self.verified_sha256==Self::transaction_digest(&prepared.request,&self.manifest,receipt)?, "private stage candidate changed after its coefficient verification");
        Ok(())
    }
    pub fn numerical_files(&self)->Option<(&Path,&Path)> {
        self.numerical.as_ref().map(|fit| (fit.request.as_path(), fit.response.as_path()))
    }
}

pub fn realize_fitted_coefficients(
    prepared: &PreparedFit, files: Option<(&Path,&Path)>, installed: Option<&Path>,
    native: Option<&crate::cartridge_compile::category_v2::NativeRealization>,
) -> Result<FittedCandidate> {
    let restore_order = |manifest:&mut WireCartridgeManifestJson| -> Result<()> {
        if !prepared.partial {
            if let Some(archive) = &prepared.stage_replay {
                if let Some(frozen) = archive.frozen_candidate(&prepared.allocation, manifest)? {
                    *manifest = frozen;
                }
            }
        }
        Ok(())
    };
    let mut obligations=prepared.obligations.clone();
    let request=&prepared.request;
    ensure!(request.fit_knobs.sha256()? == request.fit_knobs_sha256
        && (request.fit_knobs.is_empty() || request.compilation_mode == CompilationMode::WindTunnelRapid),
        "fit controls differ from their Rapid transaction commitment");
    let identity=&request.checkpoint.compatibility;
    let mut manifest = if let Some(native)=native {
        native.verify_installed()?;
        ensure!(native.source_sha256==request.source_sha256 && native.fit_knobs_sha256==request.fit_knobs_sha256 &&
            native.realized_groups==prepared.native_groups && !prepared.native_groups.is_empty(),
            "native fit is for a different capture or allocation");
        native.manifest.clone()
    } else {
        ensure!(prepared.native_groups.is_empty(),"missing native coefficients for requested physical groups");
        WireCartridgeManifestJson::default()
    };
    manifest.header=Some(WireCartridgeHeader {
        model_family: identity.canonical_model_family().to_string(),
        checkpoint_revision: Some(request.checkpoint.revision.clone()),
        capture_sha256: Some(request.source_sha256.clone()),
    });
    manifest.checkpoint_compatibility=Some(identity.clone());
    manifest.base_intermediate_size=prepared.base_intermediate_size;
    manifest.widened_slots=prepared.widened_slots;
    manifest.placement_profile=prepared.placement_profile.clone();
    super::operations::phase::install(prepared,installed,&mut manifest)?;
    let Some((request_file,response_file))=files else {
        ensure!(request.stages.is_empty() && (native.is_some() || !prepared.phase_carriers.is_empty()),"missing numerical fit artifacts");
        restore_order(&mut manifest)?;
        let interference = headwind::certify(prepared, native, installed, &mut manifest, &obligations, &mut BTreeMap::new())?;
        manifest.seal_physical_executable()?;
        return Ok(FittedCandidate{interference,verified_sha256:FittedCandidate::transaction_digest(request,&manifest,None)?,manifest,measurements:BTreeMap::new(),numerical:None});
    };
    ensure!(!request.stages.is_empty(),"native-only realization does not consume numerical artifacts");
    let request_bytes = std::fs::read(request_file)?;
    let mut incoming: serde_json::Value = serde_json::from_slice(&request_bytes)?;
    if let Some(frozen) = &prepared.frozen_numerical {
        frozen.relocate(&mut incoming, &prepared.request)?;
    }
    ensure!(
        incoming == serde_json::to_value(&prepared.request)?,
        "archived fitter request differs from replayed native lowering"
    );
    let response_bytes = std::fs::read(response_file)?;
    let response: FitResponse = serde_json::from_slice(&response_bytes)?;
    ensure!(
        response.schema_version == "portia-circuit-fit-response-v1"
            && response.request_sha256 == digest(&request_bytes),
        "fitter response belongs to another request"
    );
    ensure!(
        response
            .coefficients
            .path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
            && !response.coefficients.path.as_os_str().is_empty(),
        "invalid relative coefficient archive path"
    );
    let coeff_path = response_file
        .parent()
        .unwrap_or(Path::new("."))
        .join(&response.coefficients.path);
    let coeff = std::fs::read(&coeff_path)?;
    let coeff_sha = digest(&coeff);
    ensure!(
        coeff_sha == response.coefficients.sha256,
        "coefficient archive digest mismatch"
    );
    let archive = SafeTensors::deserialize(&coeff)?;
    let expected_keys: BTreeSet<_> = request
        .stages
        .iter()
        .flat_map(|s| s.outputs.values().map(String::as_str))
        .collect();
    ensure!(
        archive.names().into_iter().collect::<BTreeSet<_>>() == expected_keys,
        "coefficient archive does not exactly match the requested keys"
    );
    let expected_stages: BTreeSet<_> = request.stages.iter().map(|s| &s.key).collect();
    ensure!(
        response.measurements.keys().collect::<BTreeSet<_>>() == expected_stages
            && response
                .measurements
                .values()
                .all(|m| !m.is_empty() && m.values().all(|v| v.is_finite())),
        "missing, extra or nonfinite per-stage measurements"
    );
    let numerical=crate::wire::fitting::NumericalFitTransaction {
        request_sha256:response.request_sha256.clone(),response_sha256:digest(&response_bytes),coefficients_sha256:coeff_sha,
    };
    ensure!(prepared.frozen_numerical.as_ref().is_none_or(|f| f.receipt == numerical),
        "frozen numerical transaction differs from the published fit");
    let mut measurements = BTreeMap::new();
    let mut verified_companions = BTreeSet::new();
    for (layer,entries) in &manifest.permanent_static {
        for entry in entries{verified_companions.insert((MountPolicy::PermanentStatic,*layer,entry.slot_lo,entry.slot_hi));}
    }
    for (bank,layers) in &manifest.banks {
        for (layer,entries) in layers {for entry in entries {verified_companions.insert((MountPolicy::DynamicBank(bank.0),*layer,entry.slot_lo,entry.slot_hi));}}
    }
    let wanted = prepared
        .measured_kernels
        .iter()
        .filter(|k|request.stages.iter().any(|s|s.key==k.key))
        .flat_map(|k| k.inputs.values())
        .collect::<BTreeSet<_>>();
    let orig = if wanted.is_empty() {
        BTreeMap::new()
    } else {
        super::operands::measured(request, &wanted)?
    };
    let physical = request.micro_probe.is_some()
        || request.vram_probe_sha256.is_some()
        || request
            .stages
            .iter()
            .any(|s| s.kernel.requires_checkpoint(&s.inputs));
    if physical {
        let dir = installed
            .context("checkpoint-dependent numerical fit requires the installed checkpoint")?;
        let installed = portia_arch::wire::deployment::InstalledSubstrate::read(dir)?;
        ensure!(
            request.installed_substrate_sha256.as_deref() == Some(&installed.sha256),
            "numerical fit checkpoint payload changed"
        );
        let key = portia_arch::model_identity::compute_snapshot_compatibility_key(
            dir,
            Some(identity.canonical_model_family()),
            identity.compute_dtype(),
            identity.git_tree_digest().map(str::to_owned),
        )?;
        ensure!(
            &key == identity,
            "physical numerical fit topology/checkpoint mismatch"
        );
    }
    for stage in &request.stages {
        match &stage.kernel {
            FitKernel::LaminarTransport { .. }
            | FitKernel::OvCotangentPullback { .. }
            | FitKernel::RanIntersectionSvd { .. } => {
                continue;
            }
            FitKernel::NopeRelationalBridge { .. } => {
                let op = prepared
                    .measured_kernels
                    .iter()
                    .find(|p| p.key == stage.key)
                    .context("relational kernel outside plan")?;
                super::relational::install(prepared, op, stage, &archive, &mut manifest)?;
                continue;
            }
            FitKernel::SemanticDarkControl { .. } => continue,
            FitKernel::FisherDiode { .. }
            | FitKernel::NullsafeDeficitPedal { .. }
            | FitKernel::SkewJudo2Slot { .. }
            | FitKernel::Heterodyne2Port { .. } => {
                let slots = stage
                    .kernel
                    .direct_slot_span()
                    .context("missing direct SwiGLU slot span")?;
                let (mount, lo, hi) = &prepared.allocated[&stage.key];
                ensure!(slots == hi - lo, "physical slot width differs from fit");
                let h = if let Some(ob) = prepared.obligations.get(&stage.key) {
                    ob.v_target.len()
                } else {
                    let gate_view = archive
                        .tensor(&stage.outputs["gate"])
                        .with_context(|| format!("missing fitted gate tensor for {}", stage.key))?;
                    ensure!(
                        gate_view.shape().len() == 2 && gate_view.shape()[1] > 0,
                        "{}: invalid fitted gate tensor shape {:?}",
                        stage.key,
                        gate_view.shape()
                    );
                    gate_view.shape()[1]
                };
                let mat = |n: &str| rows(&archive, &stage.outputs[n], slots, h);
                mount_entry(
                    &mut manifest,
                    mount.policy(),
                    stage.layer,
                    slot_entry(
                        prepared.base_intermediate_size,
                        (*lo, *hi),
                        mat("gate")?,
                        mat("up")?,
                        mat("down")?,
                    )?,
                );
            }
        }
    }
    if request.stages.iter().any(|s| matches!(s.kernel,FitKernel::SemanticDarkControl{..})) {
        super::operations::semantic::Publication {
            prepared,response:&numerical,operands:&orig,coefficients:&archive,
            installed:installed.context("semantic controls require the measured installed substrate")?,
        }.install(&mut manifest,&mut measurements)?;
    }
    restore_order(&mut manifest)?;
    for op in &prepared.measured_kernels {
        let Some(stage) = request.stages.iter().find(|s| s.key == op.key) else {
            continue;
        };
        if matches!(stage.kernel, FitKernel::LaminarTransport { .. }) {
            measurements.insert(
                op.key.clone(),
                super::transport::verify(op, stage, &orig, &archive, &mut obligations,prepared.partial)?,
            );
        }
        if let FitKernel::NopeRelationalBridge { .. } = stage.kernel {
            let audit = super::relational::verify(
                prepared,
                op,
                stage,
                &orig,
                &archive,
                &manifest,
                installed.context("missing numerical checkpoint")?,
            )?;
            for r in &op.receivers {
                let (mount, lo, hi) = &prepared.allocated[r.leaf()];
                verified_companions.insert((
                    mount.policy(),
                    stage.layer,
                    manifest.base_intermediate_size + lo,
                    manifest.base_intermediate_size + hi,
                ));
            }
            measurements.insert(op.key.clone(), audit);
        }
    }
    let interference = headwind::certify(prepared, native, installed, &mut manifest, &obligations, &mut measurements)?;
    for stage in &request.stages {
        if measurements.contains_key(&stage.key) { continue; }
        if let Some(ob)=obligations.get(&stage.key) {
            let results=super::operations::guard::fisher(prepared,stage,ob,&manifest)?;
            if !results.is_empty(){measurements.insert(stage.key.clone(),results);}
        }
    }
    if !obligations.is_empty() {
        let obligations = obligations.into_values().collect::<Vec<_>>();
        let fitted = crate::lowering::bisimulation::verify_with_companions(
            &manifest, &prepared.capture, &obligations, &verified_companions,
        ).map_err(|error| match super::operations::guard::indistinguishable_guard(prepared, &obligations) {
            Some(witness) => error.context(witness),
            None => error,
        })?;
        manifest.bisimulation_receipt=Some(join_observations(manifest.bisimulation_receipt.take(),fitted)?);
    }
    if prepared.partial && native.is_some_and(|n| n.headwind_sources().any(|a| matches!(a.target, crate::wire::HeadwindTarget::Conditional { .. }))) {
        manifest.bisimulation_receipt = None;
    }
    manifest.seal_physical_executable()?;
    let verified_sha256 = FittedCandidate::transaction_digest(request, &manifest, Some(&numerical))?;
    Ok(FittedCandidate {
        manifest,
        measurements,
        verified_sha256,
        interference,
        numerical: Some(VerifiedNumericalFit {
            receipt: numerical,
            measurements: response.measurements,
            request: request_file.to_owned(),
            response: response_file.to_owned(),
            coefficients: coeff_path,
        }),
    })
}

pub(in crate::cartridge_compile) fn join_observations(native:Option<crate::wire::WireBisimulationReceipt>,mut fitted:crate::wire::WireBisimulationReceipt) -> Result<crate::wire::WireBisimulationReceipt>{
    if let Some(n)=native {
        ensure!(n.bisimulation_holds()&&fitted.bisimulation_holds(),"cannot join failed physical group audits");
        fitted.total_leaves_verified+=n.total_leaves_verified;
        fitted.positive_rows_checked+=n.positive_rows_checked;
        fitted.negative_rows_checked+=n.negative_rows_checked;
        // Physical-only audits measure the turn or headwind effect, not a signed DC gate.
        use crate::wire::ResidualSource::PhysicalStanceAudit;
        if n.residual_source != PhysicalStanceAudit {
            if fitted.residual_source == PhysicalStanceAudit {
                fitted.residual_source = n.residual_source;
                fitted.min_positive_gate_pre_silu = n.min_positive_gate_pre_silu;
                fitted.max_negative_gate_pre_silu = n.max_negative_gate_pre_silu;
                fitted.min_positive_chordal_cosine = n.min_positive_chordal_cosine;
            } else {
                fitted.min_positive_gate_pre_silu = fitted.min_positive_gate_pre_silu.min(n.min_positive_gate_pre_silu);
                fitted.max_negative_gate_pre_silu = fitted.max_negative_gate_pre_silu.max(n.max_negative_gate_pre_silu);
                fitted.min_positive_chordal_cosine = fitted.min_positive_chordal_cosine.min(n.min_positive_chordal_cosine);
            }
        }
        fitted.max_negative_swiglu_leak_l2=fitted.max_negative_swiglu_leak_l2.max(n.max_negative_swiglu_leak_l2);
        fitted.leak_ceiling=fitted.leak_ceiling.min(n.leak_ceiling);
        fitted.post_bf16_forbidden_leak_tan=Option::into_iter(fitted.post_bf16_forbidden_leak_tan).chain(n.post_bf16_forbidden_leak_tan).reduce(f64::max);
        fitted.post_bf16_forbidden_leak_rad=Option::into_iter(fitted.post_bf16_forbidden_leak_rad).chain(n.post_bf16_forbidden_leak_rad).reduce(f64::max);
        fitted.mode_decode=crate::wire::ModeDecodeAudit::new(n.mode_decode.checked()+fitted.mode_decode.checked(),n.mode_decode.matches()+fitted.mode_decode.matches())?;
        fitted.headwind_audits.extend(n.headwind_audits); fitted.margin_assists.extend(n.margin_assists);
        fitted.epistemic_bridges.extend(n.epistemic_bridges);fitted.deltanet_controls.extend(n.deltanet_controls);fitted.reflex_clamps.extend(n.reflex_clamps);
    }
    Ok(fitted)
}

pub fn publish_fit(prepared:PreparedFit, files:Option<(&Path,&Path)>, installed:Option<&Path>, native:Option<&crate::cartridge_compile::category_v2::NativeRealization>, staged:Option<&crate::lowering::StageInterferenceReport>, output:&Path)->Result<WireCartridgeManifestJson>{
    Ok(publish_fit_for_outputs(prepared, files, installed, native, staged, output, None)?.0)
}

pub type FitMeasurements = BTreeMap<String, BTreeMap<String, f64>>;

pub(crate) fn build_release_seal_evidence(
    manifest: &WireCartridgeManifestJson,
) -> Result<SealGuardEvidence, crate::error::V2CompilerError> {
    let ceiling = manifest
        .bisimulation_receipt
        .as_ref()
        .map_or(crate::wire::DEFAULT_SWIGLU_LEAK_CEILING, |r| r.leak_ceiling);
    let mut worst_off_l2 = manifest
        .bisimulation_receipt
        .as_ref()
        .map_or(0.0, |r| r.max_negative_swiglu_leak_l2);
    let mut positive_margin = f64::INFINITY;
    let mut saw_positive_guard = false;

    if let Some(comp) = &manifest.compilation {
        for metrics in comp.measurements.values() {
            for key in [
                "guard_upper_off_l2",
                "guard_max_background_l2",
                "guard_uncommanded_upper_off_l2",
                "guard_uncommanded_max_background_l2",
                "guard_negative_bf16_max_write_l2",
                "guard_background_bf16_max_write_l2",
            ] {
                if let Some(&val) = metrics.get(key) {
                    worst_off_l2 = worst_off_l2.max(val);
                }
            }
            for key in [
                "guard_lower_signed_write",
                "guard_owned_lower_signed_write",
                "guard_min_margin",
                "guard_positive_bf16_min_gate",
                "guard_worst_guild_cosine",
            ] {
                if let Some(&val) = metrics.get(key) {
                    positive_margin = positive_margin.min(val);
                    saw_positive_guard = true;
                }
            }
        }
    }
    if let Some(bisim) = &manifest.bisimulation_receipt {
        for hw in &bisim.headwind_audits {
            if hw.epsilon_bg > 0.0 {
                worst_off_l2 = worst_off_l2.max((hw.max_background_l2 / hw.epsilon_bg) * ceiling);
            }
            positive_margin = positive_margin.min(hw.min_guard_differential_push);
            saw_positive_guard = true;
        }
        if !bisim.margin_assists.is_empty() {
            positive_margin = positive_margin.min(
                bisim
                    .margin_assists
                    .iter()
                    .map(|m| 0.021 - m.max_relative_release)
                    .fold(f64::INFINITY, f64::min),
            );
            saw_positive_guard = true;
        }
        if !saw_positive_guard && bisim.min_positive_gate_pre_silu > 0.0 {
            positive_margin = positive_margin.min(bisim.min_positive_gate_pre_silu);
            saw_positive_guard = true;
        }
    }
    if let Some(rel) = &manifest.bank_release {
        if let Some(shutters) = &rel.recurrent_shutters {
            for p in &shutters.probes {
                if p.driver.as_ref().is_some_and(|d| d.role.read()) {
                    positive_margin = positive_margin.min(f64::from(p.read_gain.get()));
                    saw_positive_guard = true;
                }
                if p.driver.as_ref().is_some_and(|d| d.role.write()) {
                    positive_margin = positive_margin.min(f64::from(p.write_gain.get()));
                    saw_positive_guard = true;
                }
            }
        }
    }
    let mmu_or_pin_only = manifest.widened_slots == 0
        && manifest.banks.is_empty()
        && manifest.permanent_static.is_empty()
        && manifest.native_slot_replacements.is_empty()
        && manifest.vocab_patches.is_empty();
    if !saw_positive_guard
        && mmu_or_pin_only
        && (!manifest.pin_intents.is_empty() || !manifest.recurrent_span_gates.is_empty())
    {
        positive_margin = 1.0;
        saw_positive_guard = true;
    }
    let active_minus_sham_guard_margin = if saw_positive_guard && positive_margin.is_finite() {
        positive_margin
    } else {
        0.0
    };
    let sham_c1_receipt = synthesize_manifest_sham_c1_receipt(manifest, DEFAULT_SEAL_SHAM_SEED)?;
    Ok(SealGuardEvidence::VerifiedTensorGuards {
        worst_world_bf16_off_l2: worst_off_l2,
        bf16_ceiling_l2: ceiling,
        sham_c1_receipt,
        active_minus_sham_guard_margin,
    })
}

/// Validate both publication destinations against the verified numerical transaction before publishing.
pub fn publish_fit_for_outputs(
    prepared: PreparedFit, files: Option<(&Path, &Path)>, installed: Option<&Path>,
    native: Option<&crate::cartridge_compile::category_v2::NativeRealization>,
    staged: Option<&crate::lowering::StageInterferenceReport>, output: &Path, scorecard: Option<&Path>,
) -> Result<(WireCartridgeManifestJson, FitMeasurements)> {
    let (published, metrics) =
        publish_fit_classified(prepared, files, installed, native, staged, output, scorecard)?;
    Ok((published.into_manifest(), metrics))
}

/// Validate, mint [`PublishedCartridge`] (`Sealed` on `ReleaseSealed` via worst-world `BF16` +
/// `sham_c1` guard verification, or `RapidUnsealed` on `WindTunnelRapid`), and publish to `output`.
pub fn publish_fit_classified(
    prepared: PreparedFit, files: Option<(&Path, &Path)>, installed: Option<&Path>,
    native: Option<&crate::cartridge_compile::category_v2::NativeRealization>,
    staged: Option<&crate::lowering::StageInterferenceReport>, output: &Path, scorecard: Option<&Path>,
) -> Result<(PublishedCartridge, FitMeasurements)> {
    ensure!(!prepared.partial,"cannot publish a partial executable");
    let FittedCandidate{mut manifest, measurements,mut numerical,interference,..}=realize_fitted_coefficients(&prepared,files,installed,native)?;
    let inputs = numerical.as_ref().map(VerifiedNumericalFit::inputs);
    for destination in std::iter::once(output).chain(scorecard) {
        prepared.check_output(destination, installed, inputs.as_ref().map_or(&[], |paths| paths.as_slice()))?;
    }
    if let Some(card) = scorecard {
        // Native controls and copied rail captures can be published next to the manifest.
        // Include fresh paths as well as existing files before any member is written.
        let reject_collision = |other: &Path| -> Result<()> {
            let card_path = native::destination(card)?;
            let other_path = native::destination(other)?;
            ensure!(card_path != other_path, "scorecard destination collides with {}", other.display());
            if card.try_exists()? && other.try_exists()? {
                use std::os::unix::fs::MetadataExt;
                let a = card.metadata()?;
                let b = other.metadata()?;
                ensure!((a.dev(), a.ino()) != (b.dev(), b.ino()), "scorecard destination aliases {}", other.display());
            }
            Ok(())
        };
        reject_collision(output)?;
        for control in native.into_iter().flat_map(|native| &native.controls) {
            reject_collision(&control.path)?;
            if let Some(path) = &control.superseded_path { reject_collision(path)?; }
        }
        for pin in &manifest.pin_intents {
            if let crate::wire::RailInitPolicy::FittedSemantic(fit) = &pin.rail_init {
                if let Some(rail) = &fit.rail {
                    reject_collision(&prepared.source_directory.join(&rail.capture_file))?;
                    reject_collision(&output.with_file_name(&rail.capture_file))?;
                }
            }
        }
    }
    let worker_measurements = if scorecard.is_some() {
        numerical.as_mut().map(|n| std::mem::take(&mut n.measurements)).unwrap_or_default()
    } else { FitMeasurements::new() };
    let request=&prepared.request;
    let identity=&request.checkpoint.compatibility;
    let executable_sha256 = manifest.physical_executable_sha256()?;
    let interference = if let Some(verified) = interference {
        Some(verified)
    } else {
        prepared.stage_replay
        .as_ref()
        .map(|archive| {
            archive.measure(
                &prepared.circuit,
                &prepared.allocation,
                &manifest,
                &prepared.stage_directory,
                &request.plan_sha256,
                identity.checkpoint_config_sha256(),
            )
        })
        .transpose()?
    };
    for (index, wire) in prepared.allocation.allocated_wires.iter().enumerate() {
        let Some(duty) = wire.wire.leaf_name.as_deref().and_then(super::PayloadCorrectionDuty::from_leaf_name) else { continue };
        if matches!(prepared.outcomes.get(&prepared.wire_stage_keys[index]), Some(FitDisposition::Fitted { .. })) {
            let proof = interference.as_ref().context("fitted payload correction needs deployed guard replay")?;
            ensure!(wire.span.mount == MountPolicy::DynamicBank(duty.bank()) && proof.stages.iter().any(|s|
                s.receiver_groups.contains(&wire.coalesce_group_id) && s.deployed_groups.contains(&wire.coalesce_group_id) &&
                s.payload_guard_margins.iter().any(|g| g.receiver == wire.label && g.passes())),
                "{}: missing deployed paired logit guard", wire.label);
        }
    }
    if let Some(observed) = staged {
        ensure!(interference.as_ref() == Some(observed),
            "published coefficients or archived interference differ from the frozen stage traversal");
    }
    if let Some(profile) = &manifest.placement_profile {
        for (wire, leaf) in prepared
            .allocation
            .allocated_wires
            .iter()
            .zip(&profile.leaves)
        {
            let group = &prepared.allocation.coalesced_groups[wire.coalesce_group_id];
            let upstream = interference
                .as_ref()
                .and_then(|proof| {
                    proof
                        .stages
                        .iter()
                        .find(|s| s.receiver_groups.contains(&group.group_id))
                })
                .and_then(|stage| stage.predecessor_executable_sha256.as_deref());
            profile
                .verify_upstream(&leaf.rule, upstream)
                .map_err(anyhow::Error::msg)?;
        }
    }
    ensure!(prepared.native_origin.is_some()==prepared.native_source.is_some(),"missing verified original native compilation for this marked overlay");
    let rapid_projection = prepared.rapid_bank_projection(&manifest, interference.as_ref())?;
    manifest.compilation = Some(CompilationReceipt {
        native_origin: prepared.native_origin,
        mode: request.compilation_mode,
        plan_sha256: request.plan_sha256.clone(),
        capture_sha256: request.source_sha256.clone(),
        rapid_selection: prepared.rapid_selection,
        fit_knobs_sha256: request.fit_knobs_sha256.clone(),
        numerical: numerical.map(|fit| fit.receipt),
        executable_sha256,
        interference,
        measurements,
        required_packs: prepared.required_packs,
        packs: prepared.packs,
        stages: prepared.outcomes,
    });
    match (prepared.routing, installed) {
        (Some(routing), Some(dir)) => request.bind_dynamic_release(&mut manifest, &routing, rapid_projection, dir, output)?,
        (Some(_), None) => bail!("dynamic bank release requires the installed checkpoint"),
        (None, _) => ensure!(
            manifest.banks.is_empty() && manifest.recurrent_span_gates.is_empty(),
            "dynamic fitted leaves require an exhaustive authenticated bank policy"
        ),
    }
    super::operations::phase::check_release(&prepared.allocation,&prepared.phase_carriers,&manifest)?;
    manifest.verify_compiled_circuit_integrity()?;
    let published = match request.compilation_mode {
        CompilationMode::ReleaseSealed => {
            let evidence = build_release_seal_evidence(&manifest)?;
            PublishedCartridge::ReleaseSealed(seal_verified_manifest(manifest, &evidence)?)
        }
        CompilationMode::WindTunnelRapid => {
            PublishedCartridge::WindTunnelRapid(RapidUnsealed::try_new(manifest)?)
        }
    };
    super::operations::semantic::publish_sidecars(published.as_manifest(), &prepared.source_directory, output)?;
    if let Some(native) = native {
        native.publish_verified(output, published.as_manifest())?;
    } else {
        write_json(output, &published)?;
    }
    Ok((published, worker_measurements))
}
