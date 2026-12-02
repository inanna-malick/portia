//! Execute physically staged fits in dependency order and archive each mounted readback.
mod relational;
mod cache;
use super::FitArgs;
use portia_compiler::lowering::online::observations::{self, ImportedObservations, ObservationGeometry};
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::{
    category_v2::CategoryV2CompileInputSpec,
    gpu_fit::{publish_fit, realize_fitted_coefficients, write_json, FittedCandidate, PreparedFit},
};
use portia_compiler::ir::CaptureStageSpec;
use portia_compiler::lowering::{
    online::{OnlineLayout, StageForwardRequest, StageForwardResponse, StageMount, SubstrateMount},
    ArchivedStage, ArchivedStagePass, CaptureRegistry, StageCaptureRequest, StageDriver,
    StageEvidenceArchive, StageObservation, StagePass, StageTraversal,
};
use portia_compiler::wire::{fitting::CompilationMode, WireCartridgeManifestJson};
use std::{
    borrow::Cow,
    collections::BTreeSet,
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
    original_stages: &'a [CaptureStageSpec],
    stages: &'a [CaptureStageSpec],
    substrate: &'a SubstrateMount,
    geometry: ObservationGeometry,
    device: String,
    imported: ImportedObservations,
}
type FittedGroup = (PreparedFit, FittedCandidate);
impl Run<'_> {
    /// A native projection owns its temporary checkpoint until the worker has returned.
    fn mount<'m>(
        &self,
        groups: &BTreeSet<usize>,
        projected: Option<&'m WireCartridgeManifestJson>,
        directory: &Path,
        completed: &[FittedGroup],
    ) -> Result<(StageMount<&'m WireCartridgeManifestJson>, Option<tempfile::TempDir>)> {
        let mut installation = None;
        let mut install = |manifest: &WireCartridgeManifestJson| -> Result<PathBuf> {
            let tmp = tempfile::tempdir_in(directory)?;
            let sources = completed.iter().map(|(p, c)| (p, c)).collect::<Vec<_>>();
            let path = portia_compiler::cartridge_compile::gpu_fit::materialize_pin_precursor(
                manifest, &sources, self.installed, tmp.path(),
            )?;
            installation = Some(tmp);
            Ok(path)
        };
        let mount = StageMount::from_projection(&self.layout.allocation, groups, projected, |manifest| {
            install(manifest).map_err(|e| portia_compiler::V2CompilerError::WireIntegrity(e.to_string()))
        })?;
        Ok((mount, installation))
    }

    fn invoke(
        &self,
        request: &mut StageForwardRequest<'_>,
        directory: &Path,
    ) -> Result<(StageForwardResponse, String)> {
        request.deflation_bases = portia_compiler::lowering::DeflationBasis::resolve(self.input, &request.histories)?;
        let req = directory.join("request.json");
        let rsp = directory.join("response.json");
        write_json(&req, request)?;
        let issued = std::fs::read(&req)?;
        let forward = || self.launch(&req, &rsp);
        if let Some(hit) = self.imported.observe(directory, request, &issued)? {
            return Ok(hit);
        }
        if let Some(root) = &self.args.stage_observation_cache {
            return observations::acquire(root, self.geometry.clone(), directory, request, &issued, forward);
        }
        observations::acquire_uncached(&self.geometry, directory, request, &issued, forward)
    }

    fn launch(&self, req: &Path, rsp: &Path) -> Result<()> {
        let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
        let mut cmd = Command::new(python);
        let mut paths = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts")];
        if let Some(p) = std::env::var_os("PYTHONPATH") {
            paths.extend(std::env::split_paths(&p));
        }
        cmd.env("PYTHONPATH", std::env::join_paths(paths)?)
            .env("PORTIA_CLI_BIN", std::env::current_exe()?)
            .args(["-m", "mech_interp.circuit_gpu_fitter", "--stage-forward"])
            .arg(req)
            .arg("--response")
            .arg(rsp)
            .arg("--checkpoint")
            .arg(self.installed);
        cmd.arg("--device").arg(&self.device);
        ensure!(
            cmd.status()?.success(),
            "physical stage forward failed for {}",
            req.display()
        );
        Ok(())
    }

    fn forward(
        &self,
        stage: &CaptureStageSpec,
        pass: StagePass,
        groups: &BTreeSet<usize>,
        manifest: Option<&WireCartridgeManifestJson>,
        completed: &[FittedGroup],
        fixed_calibration: Option<&CaptureRegistry>,
    ) -> Result<StageObservation> {
        let name = match pass {
            StagePass::Predecessors => "predecessors",
            StagePass::Deployed => "deployed",
        };
        let directory = self
            .work
            .join(format!("stage-{}-{name}", stage.stage_index));
        std::fs::create_dir(&directory)?;
        let (mount, _installation) = self.mount(groups, manifest, &directory, completed)?;
        let mut request = StageForwardRequest::new(
            &self.layout.plan_sha256,
            &self.layout.checkpoint,
            self.substrate,
            &self.layout.allocation,
            stage,
            self.original_stages.iter().find(|s| s.stage_index == stage.stage_index).context("missing allocated stage ordinal")?,
            pass,
            mount,
            &self.layout.evidence,
            self.layout.bank_routing.as_ref().into(),
        )?;
        let (response, digest) = self.invoke(&mut request, &directory)?;
        let (registry, replay) = request.accept(
            response,
            &digest,
            &directory,
            self.stages,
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
        Ok(StageObservation { registry, replay })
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
            super::StageInputs {
                replay: Some(super::StageReplaySource {
                    archive,
                    directory: self.work,
                }),
                groups,
            },
            Some(self.installed),
            &self.args.resolved_knobs,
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

struct FileStageDriver<'a> {
    run: Run<'a>,
    completed: Vec<FittedGroup>,
    archive: StageEvidenceArchive,
}

impl StageDriver for FileStageDriver<'_> {
    type Error = anyhow::Error;

    fn capture(
        &mut self,
        request: &StageCaptureRequest<'_>,
        projection: Option<&WireCartridgeManifestJson>,
        calibration: Option<&CaptureRegistry>,
    ) -> Result<StageObservation> {
        self.run.forward(
            request.stage,
            request.pass,
            request.mounted_groups,
            projection,
            &self.completed,
            calibration,
        )
    }

    fn retain(
        &mut self,
        stage: &CaptureStageSpec,
        pass: StagePass,
        observation: StageObservation,
    ) -> Result<()> {
        let arm = ArchivedStagePass::record(
            stage,
            &self.run.layout.allocation,
            &observation.registry,
            &observation.replay,
            &mut self.archive.histories,
            self.run.work,
        )?;
        match pass {
            StagePass::Predecessors => {
                let ordinal = self
                    .run
                    .stages
                    .iter()
                    .position(|s| s.stage_index == stage.stage_index)
                    .context("unregistered physical stage")?;
                let captured_before = self.run.stages[..ordinal]
                    .iter()
                    .filter(|s| {
                        self.archive
                            .stages
                            .iter()
                            .any(|a| a.receiver_groups == s.receiver_groups)
                    })
                    .count();
                self.archive.stages.insert(
                    captured_before,
                    ArchivedStage {
                        receiver_groups: stage.receiver_groups.clone(),
                        predecessor: arm,
                        deployed: None,
                    },
                );
            }
            StagePass::Deployed => {
                let source = self
                    .archive
                    .stages
                    .iter_mut()
                    .find(|s| s.receiver_groups == stage.receiver_groups)
                    .context("deployed capture is missing its isolated reference")?;
                ensure!(
                    source.deployed.replace(arm).is_none(),
                    "duplicate deployed capture"
                );
            }
        }
        Ok(())
    }

    fn baseline(&self, stage: &CaptureStageSpec) -> Result<Cow<'_, CaptureRegistry>> {
        let layout = self.run.layout;
        let group = stage
            .receiver_groups
            .first()
            .context("empty captured receiver")?;
        let (observed, _, _) = self.archive.stage_observation(
            &layout.circuit,
            &layout.allocation,
            *group,
            StagePass::Predecessors,
            self.run.work,
            &layout.plan_sha256,
            layout.checkpoint.compatibility.checkpoint_config_sha256(),
        )?;
        Ok(Cow::Owned(observed.registry))
    }

    fn fit(
        &mut self,
        batch: &[usize],
        groups: &BTreeSet<usize>,
        precursor: Option<&WireCartridgeManifestJson>,
    ) -> Result<WireCartridgeManifestJson> {
        relational::observe(
            &self.run,
            batch,
            precursor,
            &self.completed,
            &mut self.archive,
        )?;
        let first = batch.first().context("empty numerical batch")?;
        let dir = self.run.work.join(format!("fit-{first}"));
        std::fs::create_dir(&dir)?;
        let prepared = self.run.prepare(
            CompilationMode::WindTunnelRapid,
            &dir,
            &self.archive,
            Some(groups),
        )?;
        let numerical = self.run.fit_files(&prepared, &dir)?;
        let native = super::realize_native(self.run.input, &prepared, Some(self.run.installed))?;
        let fitted = realize_fitted_coefficients(
            &prepared,
            files(&numerical),
            Some(self.run.installed),
            native.as_ref(),
        )?;
        let manifest = fitted.manifest.clone();
        self.archive.fit_batches.push(portia_compiler::lowering::FrozenFitBatch {
            receiver_groups: groups.clone(),
            executable_sha256: manifest.physical_executable_sha256()?,
        });
        self.completed.push((prepared, fitted));
        Ok(manifest)
    }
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
    let substrate = SubstrateMount::read(&installed)?;
    let work = workdir.canonicalize()?;
    let selection=portia_compiler::cartridge_compile::gpu_fit::FitSelection {
        enable: args.enable.iter().cloned().collect(),
        disable: args.disable.iter().cloned().collect(),
    };
    let sources = args.stage_archive.as_deref()
        .map(|path| StageEvidenceArchive::open_detached(path, &substrate).map(|(_,dirs)| dirs))
        .transpose()?.unwrap_or_default();
    let traversal = StageTraversal::for_online(&layout, mode, substrate, &selection)?;
    let (device,geometry) = cache::measure_geometry(args.fit_device, &layout, &installed)?;
    let imported = ImportedObservations::from_archive(&sources,&geometry)?;
    let run = Run {
        imported, geometry, device,
        input,
        category,
        args,
        installed: &installed,
        work: &work,
        original_stages: traversal.original_stages(),
        stages: traversal.stages(),
        substrate: traversal.resident().installed().context("file stage driver requires a verified resident checkpoint")?,
        layout: &layout,
    };
    let archive = StageEvidenceArchive {
        selection,
        fit_batches: Vec::new(),
        frozen_executable_sha256: None,
        retained_groups: traversal.sparse_selection().cloned(),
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
    let mut driver = FileStageDriver {
        run,
        completed: vec![],
        archive,
    };
    let (_, report) = traversal.execute(&mut driver)?;
    let FileStageDriver { run, mut archive, .. } = driver;
    archive.frozen_executable_sha256 = Some(report.executable_sha256.clone());
    write_json(&work.join("stage-evidence.json"), &archive)?;
    archive.write_detached(&work, &work.join("stage-evidence"), run.stages, run.substrate, input, mode, &args.resolved_knobs)?;
    let final_dir = work.join("final");
    std::fs::create_dir(&final_dir)?;
    let prepared = run.prepare(mode, &final_dir, &archive, None)?;
    let numerical = run.fit_files(&prepared, &final_dir)?;
    let native = super::realize_native(input, &prepared, Some(&installed))?;
    let manifest = publish_fit(
        args.bind_origin(prepared)?,
        files(&numerical),
        Some(&installed),
        native.as_ref(),
        Some(&report),
        out,
    )?;
    args.report(&manifest)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reproduce(
    input: &Path, mode: CompilationMode, output_dir: &Path, category: Option<&CategoryV2CompileInputSpec>,
    args: &FitArgs, out: &Path, layout: OnlineLayout, index: &Path,
) -> Result<()> {
    let installed = args.installed_checkpoint.as_deref().context("missing installed stage checkpoint")?;
    let substrate = SubstrateMount::read(installed)?;
    let (archive, original_knobs) = StageEvidenceArchive::open_frozen(index, &substrate, input, mode)?;
    let layout = layout.with_fit_knobs(&original_knobs)?;
    ensure!(archive.plan_sha256 == layout.plan_sha256 && archive.allocation_sha256 == layout.allocation.physical_sha256()?
        && archive.checkpoint_config_sha256 == layout.checkpoint.compatibility.checkpoint_config_sha256(),
        "frozen stage evidence does not belong to the supplied capture plan, allocation and checkpoint");
    let directory = index.parent().context("missing detached evidence directory")?;
    let prepared = super::prepare_for_stage(
        input,
        mode,
        output_dir,
        category,
        super::StageInputs {
            replay: Some(super::StageReplaySource {
                archive: &archive,
                directory,
            }),
            groups: None,
        },
        Some(installed),
        &original_knobs,
    )?;
    prepared.check_output(out, Some(installed), &[index])?;
    let numerical = if prepared.request.stages.is_empty() {
        None
    } else {
        let req = output_dir.join("fit-request.json");
        let rsp = output_dir.join("fit-response.json");
        write_json(&req, &prepared.request)?;
        super::run_numerical(&req, &rsp, args)?;
        Some((req, rsp))
    };
    let native = super::realize_native(input, &prepared, Some(installed))?;
    let manifest = publish_fit(args.bind_origin(prepared)?, files(&numerical), Some(installed), native.as_ref(), None, out)?;
    args.report(&manifest)
}
