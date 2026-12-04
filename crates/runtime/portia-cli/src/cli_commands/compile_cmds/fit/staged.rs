//! Execute physically staged fits in dependency order and archive each mounted readback.
mod relational;
mod cache;
mod worker;
mod placement;
mod placement_probe;
use worker::{Operation, StageWorker};
use super::{FitterBackend, FitArgs, FitCapture};
use portia_compiler::lowering::online::observations::{self, ImportedObservations, ObservationGeometry};
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::{
    category_v2::{bind_sql_stage_calibration, bind_stage_calibration},
    gpu_fit::{publish_fit_for_outputs, realize_fitted_coefficients, write_json, FitSelection, FittedCandidate, PreparedFit},
};
use portia_compiler::ir::CaptureStageSpec;
use portia_compiler::lowering::{
    online::{OnlineLayout, OnlinePlacement, StageForwardRequest, StageForwardResponse, StageMount, SubstrateMount},
    ArchivedStage, ArchivedStagePass, CaptureRegistry, StageCaptureRequest, StageDriver,
    FrozenStageFit, StageEvidenceArchive, StageObservation, StagePass, StageRefitEvidence, StageTraversal,
};
use portia_compiler::wire::{fitting::CompilationMode, placement::PlacementMeasurements, WireCartridgeManifestJson};
use std::{
    borrow::Cow,
    collections::BTreeSet,
    path::{Path, PathBuf},
};

pub(super) fn layout(
    input: &Path,
    capture: FitCapture<'_>,
    installed: Option<&Path>,
    mode: CompilationMode,
) -> Result<Option<OnlineLayout>> {
    if let FitCapture::Sql(sql) = capture {
        return Ok(sql.verified.online_layout()?);
    }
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
    if let Some(spec) = capture.category() {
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
    let (spec, plan) = portia_sql::recipes::read_sql_fit_capture(input, installed, mode)?;
    if spec.fit_evidence.physical_histories.is_empty() {
        return Ok(None);
    }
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
    capture: FitCapture<'a>,
    args: &'a FitArgs,
    installed: &'a Path,
    work: &'a Path,
    layout: &'a OnlineLayout,
    original_stages: &'a [CaptureStageSpec],
    stages: &'a [CaptureStageSpec],
    substrate: &'a SubstrateMount,
    geometry: &'a ObservationGeometry,
    imported: &'a ImportedObservations,
    selection: &'a FitSelection,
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
        worker: &mut StageWorker,
        request: &mut StageForwardRequest<'_>,
        directory: &Path,
    ) -> Result<(StageForwardResponse, String)> {
        request.deflation_bases = portia_compiler::lowering::DeflationBasis::resolve(self.input, &request.histories)?;
        let req = directory.join("request.json");
        let rsp = directory.join("response.json");
        write_json(&req, request)?;
        let issued = std::fs::read(&req)?;
        let forward = || worker.submit(Operation::StageForward, &req, &rsp, &issued);
        if let Some(hit) = self.imported.observe(directory, request, &issued)? {
            return Ok(hit);
        }
        if let Some(root) = &self.args.stage_observation_cache {
            return observations::acquire(root, self.geometry.clone(), directory, request, &issued, forward);
        }
        observations::acquire_uncached(self.geometry, directory, request, &issued, forward)
    }

    fn request<'a>(
        &'a self,
        stage: &CaptureStageSpec,
        pass: StagePass,
        mount: StageMount<&'a WireCartridgeManifestJson>,
    ) -> Result<StageForwardRequest<'a>> {
        let original = self.original_stages.iter().find(|s| s.stage_index == stage.stage_index)
            .context("missing allocated stage ordinal")?;
        Ok(StageForwardRequest::new(
            &self.layout.plan_sha256, &self.layout.checkpoint, self.substrate,
            &self.layout.allocation, stage, original, pass, mount, &self.layout.evidence,
            self.layout.bank_routing.as_ref().into(),
        )?)
    }

    fn forward(
        &self,
        worker: &mut StageWorker,
        capture: &StageCaptureRequest<'_>,
        manifest: Option<&WireCartridgeManifestJson>,
        completed: &[FittedGroup],
        fixed_calibration: Option<&CaptureRegistry>,
    ) -> Result<StageObservation> {
        let stage = capture.stage;
        let name = match capture.pass {
            StagePass::Predecessors => "predecessors",
            StagePass::Deployed => "deployed",
        };
        let directory = self
            .work
            .join(format!("stage-{}-{name}", stage.stage_index));
        std::fs::create_dir(&directory)?;
        let (mount, _installation) = self.mount(capture.mounted_groups, manifest, &directory, completed)?;
        let mut request = self.request(stage, capture.pass, mount)?;
        let (response, digest) = self.invoke(worker, &mut request, &directory)?;
        let (registry, replay) = request.accept(
            response,
            &digest,
            &directory,
            self.stages,
            &self.layout.allocation,
            &mut |registry, histories| {
                if let Some(precursor)=fixed_calibration {registry.accept_calibration_operands(precursor.calibration_operands());}
                let wire_error = |e: anyhow::Error| portia_compiler::V2CompilerError::WireIntegrity(e.to_string());
                let deployed = fixed_calibration.is_some();
                match self.capture {
                    FitCapture::Sql(sql) => {
                        sql.verified.bind_semantic_sensor_targets(self.layout, self.selection, stage, registry, histories, deployed)
                            .map_err(wire_error)?;
                        bind_sql_stage_calibration(sql.spec, &sql.verified, &self.layout.allocation, stage, registry, self.installed, &self.layout.evidence)
                            .map_err(wire_error)
                    }
                    FitCapture::Standalone(category) => {
                        self.layout.evidence.bind_semantic_sensor_targets(&self.layout.program, &self.layout.allocation, stage, registry, histories, deployed)
                            .map_err(wire_error)?;
                        bind_stage_calibration(self.input, category, &self.layout.allocation, stage, registry, self.installed, &self.layout.evidence)
                            .map_err(wire_error)
                    }
                }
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
            self.capture,
            super::StageInputs {
                replay: Some(super::StageReplaySource {
                    archive,
                    directory: self.work,
                    layout: Some(self.layout),
                }),
                groups,
            },
            Some(self.installed),
            &self.args.resolved_knobs,
        )
    }

    fn fit_files(&self, worker: &mut StageWorker, prepared: &PreparedFit, dir: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
        if prepared.request.stages.is_empty() {
            return Ok(None);
        }
        let req = dir.join("fit-request.json");
        let rsp = dir.join("fit-response.json");
        write_json(&req, &prepared.request)?;
        worker.submit(Operation::Fit, &req, &rsp, &std::fs::read(&req)?)?;
        Ok(Some((req, rsp)))
    }
}

fn files(p: &Option<(PathBuf, PathBuf)>) -> Option<(&Path, &Path)> {
    p.as_ref().map(|(a, b)| (a.as_path(), b.as_path()))
}

struct FileStageDriver<'a, 'worker> {
    run: Run<'a>,
    worker: &'worker mut StageWorker,
    completed: Vec<FittedGroup>,
    archive: StageEvidenceArchive,
}

impl StageDriver for FileStageDriver<'_, '_> {
    type Error = anyhow::Error;

    fn capture(
        &mut self,
        request: &StageCaptureRequest<'_>,
        projection: Option<&WireCartridgeManifestJson>,
        calibration: Option<&CaptureRegistry>,
    ) -> Result<StageObservation> {
        self.run.forward(
            self.worker,
            request,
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
            self.worker,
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
        let numerical = self.run.fit_files(self.worker, &prepared, &dir)?;
        let native = super::realize_native(self.run.input, self.run.capture, &prepared, Some(self.run.installed))?;
        let fitted = realize_fitted_coefficients(
            &prepared,
            files(&numerical),
            Some(self.run.installed),
            native.as_ref(),
        ).with_context(|| format!("verifying staged fit for physical receiver groups {groups:?}"))?;
        let manifest = fitted.manifest.clone();
        self.archive.fit_batches.push(portia_compiler::lowering::FrozenFitBatch {
            receiver_groups: groups.clone(),
            executable_sha256: manifest.physical_executable_sha256()?,
        });
        self.completed.push((prepared, fitted));
        Ok(manifest)
    }
}

struct Session<'a> {
    input: &'a Path,
    capture: FitCapture<'a>,
    args: &'a FitArgs,
    installed: &'a Path,
    substrate: SubstrateMount,
    selection: FitSelection,
    geometry: ObservationGeometry,
    imported: ImportedObservations,
}

impl Session<'_> {
    fn driver<'a, 'worker>(
        &'a self,
        layout: &'a OnlineLayout,
        traversal: &'a StageTraversal<'_>,
        work: &'a Path,
        worker: &'worker mut StageWorker,
    ) -> Result<FileStageDriver<'a, 'worker>> {
        let run = Run {
            input: self.input,
            capture: self.capture,
            args: self.args,
            installed: self.installed,
            work,
            layout,
            original_stages: traversal.original_stages(),
            stages: traversal.stages(),
            substrate: &self.substrate,
            geometry: &self.geometry,
            imported: &self.imported,
            selection: &self.selection,
        };
        let archive = StageEvidenceArchive {
            selection: self.selection.clone(),
            fit_batches: Vec::new(),
            frozen_executable_sha256: None,
            retained_groups: traversal.sparse_selection().cloned(),
            plan_sha256: layout.plan_sha256.clone(),
            checkpoint_config_sha256: layout.checkpoint.compatibility.checkpoint_config_sha256().into(),
            allocation_sha256: layout.allocation.physical_sha256()?,
            histories: vec![],
            stages: vec![],
        };
        Ok(FileStageDriver { worker, run, completed: vec![], archive })
    }
}

pub(super) fn run(
    input: &Path,
    mode: CompilationMode,
    workdir: &Path,
    capture: FitCapture<'_>,
    args: &FitArgs,
    out: &Path,
    layout: OnlineLayout,
) -> Result<()> {
    layout.require_sealed_dml_support(mode)?;
    let installed = args
        .installed_checkpoint
        .as_deref()
        .context("online physical capture requires --installed-checkpoint")?;
    let installed = installed.canonicalize()?;
    let substrate = SubstrateMount::read(&installed)?;
    let work = workdir.canonicalize()?;
    let selection = FitSelection {
        enable: args.enable.iter().cloned().collect(),
        disable: args.disable.iter().cloned().collect(),
    };
    let sources = if let Some(file) = &args.stage_archive {
        capture.verify_source(input)?;
        match StageEvidenceArchive::open_for_refit(file, &substrate, input, mode, &selection,
            args.fit_knobs.as_ref().map(|_| &args.resolved_knobs), args.scorecard_out_json.as_deref())? {
            StageRefitEvidence::Frozen(frozen) => {
                return reproduce(input, mode, &work, capture, args, out, layout,
                    &file.canonicalize()?, *frozen);
            }
            StageRefitEvidence::Observations(sources) => sources,
        }
    } else {
        Vec::new()
    };
    let backend = FitterBackend::discover()?;
    let (device,geometry) = cache::measure_geometry(&backend, args.fit_device, &layout, &installed)?;
    let imported = ImportedObservations::from_archive(&sources,&geometry)?;
    let session = Session { input, capture, args, installed: &installed, substrate, selection, geometry, imported };
    let layout = layout.with_rapid_selection(mode, &session.selection)?;
    let mut worker = StageWorker::new(&backend, &installed, &device)?;
    let (layout, acquired) = if let Some(pending) = layout.pending_placement(mode, &session.selection)? {
        let refits_precursors = !args.resolved_knobs.is_empty()
            && pending.candidates().probes.iter().any(|probe| !probe.predecessor_groups.is_empty());
        let has_readers = pending.candidates().probes.iter().any(|probe| {
            probe.role == portia_compiler::wire::placement::OrganRole::Readability
        });
        let supplied = pending.supplied_measurements()?.filter(|m| {
            !refits_precursors && (!has_readers || m.guarded_readability)
        });
        let supplied = match supplied {
            Some(m) if pending.first_unproven_supplied_probe(&m)?.is_none() => Some(m),
            _ => None,
        };
        if let Some(measured) = supplied {
            (pending.resolve(Some(&measured))?, false)
        } else {
            let measured = placement::acquire(&session, &mut worker, &layout, &pending, mode, &work)?;
            (pending.resolve(measured.as_ref())?, measured.is_some())
        }
    } else {
        (layout, false)
    };
    let layout = layout.with_fit_knobs(&args.resolved_knobs)?;
    let traversal = StageTraversal::for_online(&layout, mode, session.substrate.clone(), &session.selection)?;
    let mut driver = session.driver(&layout, &traversal, &work, &mut worker)?;
    let (_, report) = traversal.execute(&mut driver)?;
    let FileStageDriver { run, mut archive, worker: resident, .. } = driver;
    archive.frozen_executable_sha256 = Some(report.executable_sha256.clone());
    write_json(&work.join("stage-evidence.json"), &archive)?;
    let final_dir = work.join("final");
    std::fs::create_dir(&final_dir)?;
    let prepared = run.prepare(mode, &final_dir, &archive, None)?;
    let numerical = run.fit_files(resident, &prepared, &final_dir)?;
    worker.finish()?;
    capture.verify_source(input)?;
    let native = super::realize_native(input, capture, &prepared, Some(&installed))?;
    let groups = super::super::scorecard::groups(args, &prepared)?;
    let (manifest, metrics) = publish_fit_for_outputs(
        args.bind_origin(prepared)?,
        files(&numerical),
        Some(&installed),
        native.as_ref(),
        Some(&report),
        out, args.scorecard_out_json.as_deref(),
    )?;
    let placement = layout.placement_profile.as_ref();
    let final_fit = placement.and_then(|_| manifest.compilation.as_ref()?.numerical.as_ref());
    archive.write_detached(&work, &work.join("stage-evidence"), run.stages, run.substrate, input,
        mode, &args.resolved_knobs, placement.filter(|_| acquired), final_fit)?;
    args.report(&manifest, groups, metrics)
}

#[allow(clippy::too_many_arguments)]
fn reproduce(
    input: &Path, mode: CompilationMode, output_dir: &Path, capture: FitCapture<'_>,
    args: &FitArgs, out: &Path, layout: OnlineLayout, index: &Path,
    frozen: FrozenStageFit,
) -> Result<()> {
    let legacy = frozen.uses_original_sql_recipe();
    let category = capture.category();
    let original_schedule = category.is_none() && frozen.uses_original_sql_schedule();
    let installed = args.installed_checkpoint.as_deref().context("missing installed stage checkpoint")?;
    let original_sql = if legacy && category.is_none() { portia_sql::recipes::recorded_stance_for_replay(input)? } else { None };
    let layout = match &original_sql {
        Some(plan) => layout.recorded_for_replay(plan.lowered())?,
        None => layout,
    };
    let layout = if original_schedule { layout.original_sql_schedule()? } else { layout };
    let layout = if mode == CompilationMode::WindTunnelRapid { layout.with_frozen_rapid_semantics(&frozen) } else { layout };
    let FrozenStageFit { archive, knobs: original_knobs, placement: measurements, numerical: frozen_numerical, .. } = frozen;
    let measured_online = measurements.is_some();
    let layout = layout.with_rapid_selection(mode, &archive.selection)?;
    let full = if legacy && measurements.is_none() && frozen_numerical.is_none() {
        // Early v1 packages had no scoped placement or final numerical transaction. A
        // signed sparse source may fail full-profile verification and must take its own path.
        match layout.original_full_placement().ok().flatten() {
            Some(full) if full.clone().with_fit_knobs(&original_knobs)?.allocation.physical_sha256()? == archive.allocation_sha256 => Some(full),
            _ => None,
        }
    } else { None };
    let layout = if let Some(full) = full {
        full
    } else if let Some(pending) = layout.pending_placement(mode, &archive.selection)? {
        if let Some(measured) = &measurements {
            placement_probe::Registration::verify_frozen(&layout, pending.candidates(), &measured.source, measured.guarded_readability)?;
        }
        let measured = match measurements {
            Some(measured) => Some(measured),
            None => {
                let supplied = pending.supplied_measurements()?;
                if let Some(m) = &supplied {
                    if let Some(rule) = pending.first_unproven_supplied_probe(m)? {
                        anyhow::bail!("{rule}: supplied placement lacks a physical single-rounding witness; recapture this evidence");
                    }
                }
                supplied
            }
        };
        pending.resolve(measured.as_ref())?
    } else {
        ensure!(layout.placement_profile.as_ref().map(|p| &p.measurements) == measurements.as_ref()
            || measurements.is_none(), "archived placement differs from the source capture");
        layout
    };
    let layout = if original_schedule { layout.freeze_recorded_circuit()? } else { layout };
    let layout = layout.with_fit_knobs(&original_knobs)?;
    ensure!(archive.plan_sha256 == layout.plan_sha256 && archive.allocation_sha256 == layout.allocation.physical_sha256()?
        && archive.checkpoint_config_sha256 == layout.checkpoint.compatibility.checkpoint_config_sha256(),
        "frozen stage evidence does not belong to the supplied capture plan, allocation and checkpoint");
    let directory = index.parent().context("missing detached evidence directory")?;
    let mut prepared = super::prepare_for_stage(
        input,
        mode,
        output_dir,
        capture,
        super::StageInputs {
            replay: Some(super::StageReplaySource {
                archive: &archive,
                directory,
                layout: Some(&layout),
            }),
            groups: None,
        },
        Some(installed),
        &original_knobs,
    )?;
    prepared.check_output(out, Some(installed), &[index])?;
    let numerical = if let Some(frozen) = frozen_numerical {
        Some(frozen.bind(&mut prepared)?)
    } else if prepared.request.stages.is_empty() {
        None
    } else {
        ensure!(!measured_online, "frozen measured placement lacks its final numerical transaction");
        let req = output_dir.join("fit-request.json");
        let rsp = output_dir.join("fit-response.json");
        write_json(&req, &prepared.request)?;
        super::run_numerical(&req, &rsp, args)?;
        Some((req, rsp))
    };
    capture.verify_source(input)?;
    let native = super::realize_native(input, capture, &prepared, Some(installed))?;
    let groups = super::super::scorecard::groups(args, &prepared)?;
    let (manifest, metrics) = publish_fit_for_outputs(args.bind_origin(prepared)?, files(&numerical), Some(installed), native.as_ref(), None, out, args.scorecard_out_json.as_deref())?;
    args.report(&manifest, groups, metrics)
}
