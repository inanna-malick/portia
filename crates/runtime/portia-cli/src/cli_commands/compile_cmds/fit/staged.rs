//! Execute physically staged fits in dependency order and archive each mounted readback.
mod relational;
use super::FitArgs;
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::{
    category_v2::CategoryV2CompileInputSpec,
    gpu_fit::{publish_fit, realize_fitted_coefficients, write_json, FittedCandidate, PreparedFit},
};
use portia_compiler::ir::CaptureStageSpec;
use portia_compiler::lowering::{
    online::{InstalledNativeStage, OnlineLayout, StageForwardRequest, StageForwardResponse},
    project_stage_manifest, ArchivedStage, ArchivedStagePass, CaptureRegistry,
    StageEvidenceArchive, StagePass, StageReplay,
};
use portia_compiler::wire::{fitting::CompilationMode, WireCartridgeManifestJson};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Command,
};

pub(super) fn layout(
    input: &Path,
    category: Option<&CategoryV2CompileInputSpec>,
    installed: Option<&Path>,
) -> Result<Option<OnlineLayout>> {
    if let Some(raw) =
        portia_compiler::cartridge_compile::category_v2::topic_fence::read_capture(input)?
    {
        let (plan, evidence) = raw.author(input)?;
        return Ok(OnlineLayout::for_plan(
            &plan,
            &evidence,
            &raw.checkpoint_revision,
            raw.base_intermediate_size,
            raw.widened_slots(),
            None,
        )?);
    }
    if let Some(spec) = category {
        let opts = &spec.options;
        if opts.fit_evidence.physical_histories.is_empty() {
            return Ok(None);
        }
        let plan = spec.plan.lowered();
        return Ok(OnlineLayout::for_plan(
            plan,
            &opts.fit_evidence,
            opts.checkpoint_revision
                .as_deref()
                .context("missing captured checkpoint revision")?,
            opts.base_intermediate_size
                .context("missing intermediate size")?,
            opts.placement_capacity(&plan.placement)?,
            opts.placement_measurements.as_ref(),
        )?);
    }
    let spec = portia_sql::recipes::read_sql_fit_capture(input, installed)?;
    if spec.fit_evidence.physical_histories.is_empty() {
        return Ok(None);
    }
    let raw = spec
        .lowered_circuit_plan
        .as_ref()
        .context("missing SQL lowered circuit")?;
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(raw.get())?;
    Ok(OnlineLayout::for_plan(
        plan.lowered(),
        &spec.fit_evidence,
        spec.checkpoint_revision
            .as_deref()
            .context("missing physical revision")?,
        spec.base_intermediate_size
            .context("missing intermediate size")?,
        spec.widened_slots.context("missing slot capacity")?,
        spec.placement_measurements.as_ref(),
    )?)
}

struct Run<'a> {
    input: &'a Path,
    category: Option<&'a CategoryV2CompileInputSpec>,
    args: &'a FitArgs,
    installed: &'a Path,
    work: &'a Path,
    layout: &'a OnlineLayout,
    original_stages: Vec<CaptureStageSpec>,
    stages: Vec<CaptureStageSpec>,
    substrate: String,
}
type FittedGroup = (PreparedFit, FittedCandidate);
struct Captured {
    replay: StageReplay,
    registry: CaptureRegistry,
}

impl Run<'_> {
    fn invoke(
        &self,
        request: &mut StageForwardRequest<'_>,
        directory: &Path,
        completed: &[FittedGroup],
    ) -> Result<(StageForwardResponse, String)> {
        request.deflation_bases = portia_compiler::lowering::DeflationBasis::resolve(
            self.input, &request.histories,
        )?;
        let _native_tmp;
        if let Some(projected) = request.manifest.filter(|m| !m.pin_intents.is_empty()) {
            _native_tmp = tempfile::tempdir_in(directory)?;
            let sources = completed.iter().map(|(p, c)| (p, c)).collect::<Vec<_>>();
            let path = portia_compiler::cartridge_compile::gpu_fit::materialize_pin_precursor(
                projected,
                &sources,
                self.installed,
                _native_tmp.path(),
            )?;
            let identity = portia_compiler::wire::deployment::InstalledSubstrate::read(&path)?;
            request.installed_native_checkpoint = Some(InstalledNativeStage {
                path,
                installed_substrate_sha256: identity.sha256,
                executable_sha256: projected.physical_executable_sha256()?,
            });
        }
        let req = directory.join("request.json");
        let rsp = directory.join("response.json");
        write_json(&req, request)?;
        let digest = format!("{:x}", Sha256::digest(std::fs::read(&req)?));
        let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
        let mut cmd = Command::new(python);
        let mut paths = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts")];
        if let Some(p) = std::env::var_os("PYTHONPATH") {
            paths.extend(std::env::split_paths(&p));
        }
        cmd.env("PYTHONPATH", std::env::join_paths(paths)?)
            .env("PORTIA_CLI_BIN", std::env::current_exe()?)
            .args(["-m", "mech_interp.circuit_gpu_fitter", "--stage-forward"])
            .arg(&req)
            .arg("--response")
            .arg(&rsp)
            .arg("--checkpoint")
            .arg(self.installed);
        if let Some(device) = self.args.fit_device {
            cmd.arg("--device").arg(device.worker_name());
        }
        ensure!(
            cmd.status()?.success(),
            "physical stage forward failed for {}",
            req.display()
        );
        let response: StageForwardResponse = serde_json::from_slice(&std::fs::read(rsp)?)?;
        Ok((response, digest))
    }

    fn forward(
        &self,
        stage: &CaptureStageSpec,
        pass: StagePass,
        groups: &BTreeSet<usize>,
        manifest: Option<&WireCartridgeManifestJson>,
        completed: &[FittedGroup],
        fixed_calibration: Option<&CaptureRegistry>,
    ) -> Result<Captured> {
        let name = match pass {
            StagePass::Predecessors => "predecessors",
            StagePass::Deployed => "deployed",
        };
        let directory = self
            .work
            .join(format!("stage-{}-{name}", stage.stage_index));
        std::fs::create_dir(&directory)?;
        let mut request = StageForwardRequest::new(
            &self.layout.plan_sha256,
            &self.layout.checkpoint,
            &self.substrate,
            &self.layout.allocation,
            stage,
            &self.original_stages[stage.stage_index],
            pass,
            groups,
            manifest,
            &self.layout.evidence,
            self.layout.bank_routing.as_ref(),
        )?;
        let (response, digest) = self.invoke(&mut request, &directory, completed)?;
        let (registry, replay) = request.accept(
            response,
            &digest,
            &directory,
            &self.stages,
            &self.layout.allocation,
            &mut |registry, histories| {
                if let Some(precursor)=fixed_calibration {registry.accept_calibration_operands(precursor.calibration_operands());}
                self.layout.evidence.bind_semantic_sensor_targets(&self.layout.program, &self.layout.allocation, stage, registry, histories, fixed_calibration.is_some())
                    .map_err(|e| portia_compiler::V2CompilerError::WireIntegrity(e.to_string()))?;
                portia_compiler::cartridge_compile::category_v2::bind_stage_calibration(
                    self.input,
                    self.category,
                    &self.layout.allocation,
                    stage,
                    registry,
                    self.installed,
                    &self.layout.evidence,
                )
                .map_err(|e| portia_compiler::V2CompilerError::WireIntegrity(e.to_string()))
            },
        )?;
        Ok(Captured { registry, replay })
    }

    fn prepare(
        &self,
        mode: CompilationMode,
        dir: &Path,
        archive: &StageEvidenceArchive,
        groups: Option<&BTreeSet<usize>>,
    ) -> Result<PreparedFit> {
        super::prepare_for_stage(
            self.input,
            mode,
            dir,
            self.category,
            Some((archive, self.work)),
            groups,
            Some(self.installed),
        )
    }

    fn fit_files(&self, prepared: &PreparedFit, dir: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
        if prepared.request.stages.is_empty() {
            return Ok(None);
        }
        let req = dir.join("fit-request.json");
        let rsp = dir.join("fit-response.json");
        write_json(&req, &prepared.request)?;
        super::run_numerical(&req, &rsp, self.args)?;
        Ok(Some((req, rsp)))
    }
}

fn files(p: &Option<(PathBuf, PathBuf)>) -> Option<(&Path, &Path)> {
    p.as_ref().map(|(a, b)| (a.as_path(), b.as_path()))
}

fn append_candidate(
    all: &mut WireCartridgeManifestJson,
    candidate: WireCartridgeManifestJson,
) -> Result<()> {
    ensure!(
        (all.base_intermediate_size, all.widened_slots)
            == (candidate.base_intermediate_size, candidate.widened_slots),
        "stage changed allocated width"
    );
    for (bank, layers) in candidate.banks {
        let dest = all.banks.entry(bank).or_default();
        for (layer, entries) in layers {
            dest.entry(layer).or_default().extend(entries)
        }
    }
    for (layer, entries) in candidate.permanent_static {
        all.permanent_static
            .entry(layer)
            .or_default()
            .extend(entries)
    }
    all.pin_intents.extend(candidate.pin_intents);
    all.native_slot_replacements
        .extend(candidate.native_slot_replacements);
    for (mode, grammar) in candidate.mode_grammars {
        if let Some(old) = all.mode_grammars.insert(mode, grammar.clone()) {
            ensure!(old == grammar, "stage changed an installed grammar")
        }
    }
    Ok(())
}

pub(super) fn run(
    input: &Path,
    mode: CompilationMode,
    workdir: &Path,
    category: Option<&CategoryV2CompileInputSpec>,
    args: &FitArgs,
    out: &Path,
    layout: OnlineLayout,
) -> Result<()> {
    let installed = args
        .installed_checkpoint
        .as_deref()
        .context("online physical capture requires --installed-checkpoint")?;
    let installed = installed.canonicalize()?;
    let substrate = portia_compiler::wire::deployment::InstalledSubstrate::read(&installed)?.sha256;
    ensure!(
        layout
            .evidence
            .installed_substrate_sha256
            .as_ref()
            .is_some_and(|expected| expected == &substrate),
        "installed checkpoint differs from capture"
    );
    let work = workdir.canonicalize()?;
    let missing = layout.evidence.uninhabited_groups(
        &layout.program,
        &layout.circuit,
        &layout.allocation,
        mode,
    )?;
    ensure!(
        mode == CompilationMode::WindTunnelRapid || missing.is_empty(),
        "release has uninhabited physical groups: {missing:?}"
    );
    let retained: BTreeSet<_> = (0..layout.allocation.coalesced_groups.len())
        .filter(|g| !missing.contains_key(g))
        .collect();
    let selection = (!missing.is_empty()).then_some(retained.clone());
    let run = Run {
        input,
        category,
        args,
        installed: &installed,
        work: &work,
        original_stages: layout.circuit.capture_plan()?.stages,
        stages: layout
            .circuit
            .capture_plan_for_groups(selection.as_ref())?
            .stages,
        substrate,
        layout: &layout,
    };
    ensure!(
        !run.stages.is_empty(),
        "no inhabited physical receiver groups: {missing:?}"
    );
    let mut archive = StageEvidenceArchive {
        retained_groups: selection,
        plan_sha256: layout.plan_sha256.clone(),
        checkpoint_config_sha256: layout
            .checkpoint
            .compatibility
            .checkpoint_config_sha256()
            .into(),
        allocation_sha256: layout.allocation.physical_sha256()?,
        histories: vec![],
        stages: vec![],
    };
    let mut candidate = WireCartridgeManifestJson {
        base_intermediate_size: layout.base_intermediate_size,
        widened_slots: layout.widened_slots,
        checkpoint_compatibility: Some(layout.checkpoint.compatibility.clone()),
        ..Default::default()
    };
    let mut completed = Vec::new();
    let mut references = BTreeMap::new();
    let by_index: BTreeMap<_, _> = run.stages.iter().map(|s| (s.stage_index, s)).collect();
    let by_groups: BTreeMap<_, _> = run
        .stages
        .iter()
        .map(|s| (&s.receiver_groups, s.stage_index))
        .collect();
    let batches = relational::batches(&layout, &run.stages, &retained)?;
    for batch in batches {
        let first = *batch.first().context("empty physical fit batch")?;
        let predecessors = &by_index[&first].predecessor_groups;
        let projected = project_stage_manifest(&candidate, &layout.allocation, predecessors)?;
        let mut groups = BTreeSet::new();
        for &index in &batch {
            let stage = by_index[&index];
            ensure!(
                stage.predecessor_groups == *predecessors,
                "joined fit has different physical ancestors"
            );
            let captured = run.forward(
                stage,
                StagePass::Predecessors,
                predecessors,
                projected.as_ref(),
                &completed,
                None,
            )?;
            let predecessor = ArchivedStagePass::record(
                stage,
                &layout.allocation,
                &captured.registry,
                &captured.replay,
                &mut archive.histories,
                &work,
            )?;
            archive.stages.push(ArchivedStage {
                receiver_groups: stage.receiver_groups.clone(),
                predecessor,
                deployed: None,
            });
            groups.extend(stage.receiver_groups.iter().copied());
            references.insert(index,(captured.replay,captured.registry.calibration_operands()));
        }
        archive
            .stages
            .sort_by_key(|s| by_groups[&s.receiver_groups]);
        relational::observe(&run, &batch, projected.as_ref(), &completed, &mut archive)?;
        let dir = work.join(format!("fit-{first}"));
        std::fs::create_dir(&dir)?;
        let prepared = run.prepare(
            CompilationMode::WindTunnelRapid,
            &dir,
            &archive,
            Some(&groups),
        )?;
        let numerics = run.fit_files(&prepared, &dir)?;
        let native = super::realize_native(input, &prepared, Some(&installed))?;
        let realized = realize_fitted_coefficients(
            &prepared,
            files(&numerics),
            Some(&installed),
            native.as_ref(),
        )?;
        let subset = project_stage_manifest(&realized.manifest, &layout.allocation, &groups)?
            .context("fitted stage produced empty projection")?;
        append_candidate(&mut candidate, subset)?;
        completed.push((prepared, realized));
    }
    for (ordinal, stage) in run.stages.iter().enumerate() {
        let groups = references[&stage.stage_index].0
            .visible_groups(stage, &layout.allocation)
            .intersection(&retained)
            .copied()
            .collect();
        if groups != stage.predecessor_groups {
            let projected = project_stage_manifest(&candidate, &layout.allocation, &groups)?;
            let measured = run.forward(
                stage,
                StagePass::Deployed,
                &groups,
                projected.as_ref(),
                &completed,
                Some(&references[&stage.stage_index].1),
            )?;
            archive.stages[ordinal].deployed = Some(ArchivedStagePass::record(
                stage,
                &layout.allocation,
                &measured.registry,
                &measured.replay,
                &mut archive.histories,
                &work,
            )?);
        }
    }
    archive.measure(
        &layout.circuit,
        &layout.allocation,
        &candidate,
        &work,
        &archive.plan_sha256,
        &archive.checkpoint_config_sha256,
    )?;
    write_json(&work.join("stage-evidence.json"), &archive)?;
    let final_dir = work.join("final");
    std::fs::create_dir(&final_dir)?;
    let prepared = run.prepare(mode, &final_dir, &archive, None)?;
    let numerical = run.fit_files(&prepared, &final_dir)?;
    let native = super::realize_native(input, &prepared, Some(&installed))?;
    // Rebuilt coefficients must be byte-identical to the installed fits, even for groups with no later reader.
    let expected = realize_fitted_coefficients(
        &prepared,
        files(&numerical),
        Some(&installed),
        native.as_ref(),
    )?;
    ensure!(
        expected.manifest.physical_executable_sha256()?
            == candidate.physical_executable_sha256()?,
        "final fit coefficients differ from the actual frozen interventions"
    );
    let manifest = publish_fit(
        args.bind_origin(prepared)?,
        files(&numerical),
        Some(&installed),
        native.as_ref(),
        out,
    )?;
    args.report(&manifest)
}
