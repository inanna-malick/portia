//! Rust owns both ends of the numerical request. Offline and synchronous callers use the same verifier.
pub(super) mod pin_projection;
mod staged;
mod native_source;
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::gpu_fit::{
    prepare_fit_at_with_knobs, FitKnobs, publish_fit, write_json, FitSource, PreparedFit,
};
use portia_compiler::wire::fitting::CompilationMode;
use std::collections::BTreeSet;
use portia_compiler::lowering::StageEvidenceArchive;
use portia_compiler::cartridge_compile::category_v2::NativeRealization;
use std::{
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Debug, Copy, Clone, clap::ValueEnum)]
pub enum FitMode {
    WindTunnelRapid,
    ReleaseSealed,
}
impl From<FitMode> for CompilationMode {
    fn from(mode: FitMode) -> Self {
        match mode {
            FitMode::WindTunnelRapid => Self::WindTunnelRapid,
            FitMode::ReleaseSealed => Self::ReleaseSealed,
        }
    }
}

#[derive(Debug, Copy, Clone, clap::ValueEnum)]
pub enum FitDevice {
    Cpu,
    Cuda,
}

impl FitDevice {
    const fn worker_name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Debug, Default, Clone)]
enum FitInvocation {
    #[default]
    Operator,
    RebuildingNativeSource,
    InstalledOverlay(Box<portia_compiler::wire::fitting::NativeOrigin>),
}

#[derive(Debug, Default, Clone, clap::Args)]
pub struct FitArgs {
    #[arg(skip)]
    invocation: FitInvocation,
    /// JSON fit-only physics overrides keyed by scoped receiver or numerical operation.
    #[arg(long, requires="compilation_mode")]
    pub fit_knobs: Option<PathBuf>,
    #[arg(skip)]
    resolved_knobs: FitKnobs,
    /// Fit inhabited stages on targeted captures, or enforce release evidence coverage.
    #[arg(long,value_enum,conflicts_with_all=["emit_circuit_plan","emit_placement_request"])]
    pub compilation_mode: Option<FitMode>,
    /// Write the native numerical request and its bound operands to --out-json.
    #[arg(long,conflicts_with_all=["fit_request","fit_response"])]
    pub emit_fit_request: bool,
    /// Exact request and response of an offline numerical fit.
    #[arg(long,requires="fit_response")]
    pub fit_request: Option<PathBuf>,
    #[arg(long,requires="fit_request")]
    pub fit_response: Option<PathBuf>,
    /// Installed checkpoint beneath a dynamic overlay, also used by checkpoint-dependent kernels.
    #[arg(long)]
    pub installed_checkpoint: Option<PathBuf>,
    /// Select a physical scoped leaf or bank and its required wire producers (Rapid).
    #[arg(long, requires_all=["installed_checkpoint","compilation_mode"],conflicts_with_all=["fit_request","fit_response","emit_fit_request"])]
    pub enable: Vec<String>,
    /// Omit a physical scoped leaf or bank (Rapid). A required producer cannot be disabled.
    #[arg(long, requires_all=["installed_checkpoint","compilation_mode"],conflicts_with_all=["fit_request","fit_response","emit_fit_request"])]
    pub disable: Vec<String>,
    /// Reuse hash-verified physical stage forwards across online fits.
    #[arg(long, requires_all=["installed_checkpoint","compilation_mode"], conflicts_with_all=["fit_request","fit_response","emit_fit_request"])]
    pub stage_observation_cache: Option<PathBuf>,
    /// Reopen a detached stage-evidence manifest. Fit overrides reuse matching original forwards.
    #[arg(long, requires_all=["installed_checkpoint","compilation_mode"], conflicts_with_all=["fit_request","fit_response","emit_fit_request"])]
    pub stage_archive: Option<PathBuf>,
    /// Device for the synchronous numerical fit.
    #[arg(long, value_enum)]
    pub fit_device: Option<FitDevice>,
}

impl FitArgs {
    fn bind_origin(&self,mut fit:PreparedFit)->Result<PreparedFit>{
        if let FitInvocation::InstalledOverlay(origin) = &self.invocation {
            fit.bind_native_origin((**origin).clone())?;
        }
        Ok(fit)
    }
    fn report(&self,manifest:&portia_compiler::wire::WireCartridgeManifestJson)->Result<()>{
        if !matches!(self.invocation, FitInvocation::RebuildingNativeSource) {
            println!("{}", serde_json::to_string(&manifest.compilation)?);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct StageReplaySource<'a> {
    archive: &'a StageEvidenceArchive,
    directory: &'a Path,
}

#[derive(Default)]
struct StageInputs<'a> {
    replay: Option<StageReplaySource<'a>>,
    groups: Option<&'a BTreeSet<usize>>,
}

fn prepare_for_stage(
    path: &Path,
    mode: CompilationMode,
    dir: &Path,
    category: Option<&CategoryV2CompileInputSpec>,
    stage: StageInputs<'_>,
    installed: Option<&Path>,
    knobs: &FitKnobs,
) -> Result<PreparedFit> {
    let StageInputs { replay, groups } = stage;
    if let Some(raw) =
        portia_compiler::cartridge_compile::category_v2::topic_fence::read_capture(path)?
    {
        let (plan, mut evidence) = raw.author(path)?;
        if let Some(source) = replay {
            evidence.stage_replay = Some(source.archive.clone());
        }
        return prepare_fit_at_with_knobs(
            &FitSource {
                input: path,
                plan: &plan,
                evidence: &evidence,
                checkpoint_revision: &raw.checkpoint_revision,
                base_intermediate_size: raw.base_intermediate_size,
                widened_slots: raw.widened_slots(),
                placement: None,
                obligations: &[],
                scoped_gates: Default::default(),
            },
            mode,
            dir,
            &BTreeSet::new(),
            groups,
            replay.map(|source| source.directory),
            knobs,
        );
    }
    if let Some(spec) = category {
        let plan = spec.plan.lowered();
        let options = &spec.options;
        let scoped_gates = spec.validate_scoped_siblings(path)?;
        let mut evidence = options.fit_evidence.clone();
        if let Some(source) = replay {
            evidence.stage_replay = Some(source.archive.clone());
        }
        let native_leaves = options
            .slot_obligations
            .iter()
            .filter(|ob| ob.physical_capture.is_some() || ob.contrastive_stance.is_some())
            .map(|ob| ob.obligation_id.clone())
            .collect();
        return prepare_fit_at_with_knobs(
            &FitSource {
                plan,
                input: path,
                evidence: &evidence,
                checkpoint_revision: options
                    .checkpoint_revision
                    .as_deref()
                    .context("missing capture checkpoint revision")?,
                base_intermediate_size: options
                    .base_intermediate_size
                    .context("missing measured intermediate width")?,
                widened_slots: options.placement_capacity(&plan.placement)?,
                placement: options.placement_measurements.as_ref(),
                scoped_gates,
                obligations: &[],
            },
            mode,
            dir,
            &native_leaves,
            groups,
            replay.map(|source| source.directory),
            knobs,
        );
    }
    let mut spec = portia_sql::recipes::read_sql_fit_capture(path, installed)?;
    if let Some(source) = replay {
        spec.fit_evidence.stage_replay = Some(source.archive.clone());
    }
    let raw = spec
        .lowered_circuit_plan
        .as_ref()
        .context("missing authored SQL plan")?;
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(raw.get())?;
    let native_leaves = spec
        .slot_obligations
        .iter()
        .filter(|ob| ob.physical_capture.is_some() || ob.contrastive_stance.is_some())
        .map(|ob| ob.obligation_id.clone())
        .collect();
    prepare_fit_at_with_knobs(
        &FitSource {
            plan: plan.lowered(),
            input: path,
            evidence: &spec.fit_evidence,
            checkpoint_revision: spec
                .checkpoint_revision
                .as_deref()
                .context("missing capture checkpoint revision")?,
            base_intermediate_size: spec
                .base_intermediate_size
                .context("missing measured intermediate width")?,
            widened_slots: spec
                .widened_slots
                .context("missing physical slot capacity")?,
            placement: spec.placement_measurements.as_ref(),
            scoped_gates: Default::default(),
            obligations: spec.obligations.as_deref().unwrap_or(&[]),
        },
        mode,
        dir,
        &native_leaves,
        groups,
        replay.map(|source| source.directory),
        knobs,
    )
}

fn read_fit_knobs(path: &Path, output: &Path, mode: FitMode) -> Result<FitKnobs> {
    ensure!(matches!(mode, FitMode::WindTunnelRapid), "--fit-knobs requires wind-tunnel-rapid");
    let source = path.canonicalize().with_context(|| format!("opening --fit-knobs {}", path.display()))?;
    ensure!(!output.exists() || source != output.canonicalize()?, "fit output overwrites --fit-knobs");
    let knobs: FitKnobs = serde_json::from_reader(std::fs::File::open(&source)?)
        .with_context(|| format!("reading --fit-knobs {}", source.display()))?;
    ensure!(!knobs.is_empty(), "empty --fit-knobs file");
    Ok(knobs)
}

fn realize_native(input:&Path,prepared:&PreparedFit,installed:Option<&Path>)->Result<Option<NativeRealization>> {
    if prepared.native_groups.is_empty() {return Ok(None);}
    let installed=installed.context("native physical groups require the installed checkpoint")?;
    let candidate=if portia_compiler::cartridge_compile::is_category_v2_compile_input(input)? {
        portia_compiler::cartridge_compile::category_v2::realize_native_groups(input,prepared,&prepared.native_groups,installed)?
    } else {portia_sql::recipes::realize_sql_native_groups(input,prepared,&prepared.native_groups,installed)?};
    Ok(Some(candidate))
}

pub(super) fn compile(input: &Path, out: &Path, args: &FitArgs, mode: FitMode, read_only: bool) -> Result<()> {
    let selected = !args.enable.is_empty() || !args.disable.is_empty();
    ensure!(!selected || CompilationMode::from(mode)==CompilationMode::WindTunnelRapid, "operator stage selection is Rapid-only");
    let parsed;
    let args = if let Some(path) = &args.fit_knobs {
        let knobs = read_fit_knobs(path, out, mode)?;
        parsed = FitArgs { resolved_knobs: knobs, ..args.clone() };
        &parsed
    } else { args };
    if read_only {
        let spec=portia_sql::recipes::read_sql_capture(input)?;
        ensure!(spec.obligations.as_ref().is_some_and(|obs| obs.iter().all(|ob| ob.expected_mode!=Some(portia_core::Mode::Write))), "read-only publication requires a captured SQL plan with write obligations excluded");
    }
    let dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if let Some(base)=&args.installed_checkpoint {native_source::protect(out,base)?;}
    if out.exists() {
        ensure!(
            input.canonicalize()? != out.canonicalize()?,
            "fit output overwrites the source capture"
        );
    }
    let category = if portia_compiler::cartridge_compile::is_category_v2_compile_input(input)? {
        let source = std::fs::read(input)?;
        let spec: CategoryV2CompileInputSpec = serde_json::from_slice(&source)?;
        if spec
            .plan
            .lowered()
            .fitting
            .as_ref()
            .is_some_and(|p| p.grammar_only.is_some())
        {
            ensure!(
                args.fit_knobs.is_none() && !args.emit_fit_request
                    && args.fit_request.is_none()
                    && args.fit_response.is_none()
                    && args.fit_device.is_none()
                    && args.stage_observation_cache.is_none() && args.stage_archive.is_none() && !selected,
                "grammar-only release has no numerical fit request, response or device"
            );
            let installed = args
                .installed_checkpoint
                .as_deref()
                .context("grammar-only release requires the installed checkpoint")?;
            let manifest = portia_compiler::cartridge_compile::gpu_fit::compile_grammar(
                &source,
                &spec,
                installed,
                mode.into(),
            )?;
            if out.exists() {
                let dest = out.canonicalize()?;
                let substrate = &manifest
                    .bank_release
                    .as_ref()
                    .context("missing installed grammar binding")?
                    .installed_substrate;
                for name in substrate.files.keys() {
                    ensure!(
                        installed.join(name).canonicalize()? != dest,
                        "grammar output overwrites its native checkpoint"
                    );
                }
            }
            std::fs::create_dir_all(dir)?;
            write_json(out, &manifest)?;
            args.report(&manifest)?;
            return Ok(());
        }
        Some(spec)
    } else {
        None
    };
    // Source proof is reconstructed before any fit can consume the installed recurrent host.
    let bound = native_source::install_for_overlay(input,out,category.as_ref(),args,mode)?;
    let args = bound.as_ref().unwrap_or(args);
    std::fs::create_dir_all(dir)?;
    if args.emit_fit_request {
        let prepared = prepare_for_stage(
            input,
            mode.into(),
            dir,
            category.as_ref(),
            StageInputs::default(),
            args.installed_checkpoint.as_deref(),
            &args.resolved_knobs,
        )?;
        prepared.check_output(out, args.installed_checkpoint.as_deref(), &[])?;
        ensure!(!prepared.request.stages.is_empty(), "native-only compilation does not issue a numerical request");
        return write_json(out, &prepared.request);
    }
    let saved;
    let (request, response, prepared) = match (&args.fit_request, &args.fit_response) {
        (Some(r), Some(s)) => (
            r.clone(),
            s.clone(),
            prepare_for_stage(
                input,
                mode.into(),
                r.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
                category.as_ref(),
                StageInputs::default(),
                args.installed_checkpoint.as_deref(),
                &args.resolved_knobs,
            )?,
        ),
        (Some(_), None) | (None, Some(_)) => anyhow::bail!("offline fitting requires both the archived request and response"),
        (None, None) => {
            // Retain request/response/tensors beside the executable for independent operator replay.
            let work = dir.join(format!(
                "{}.fit",
                out.file_name()
                    .context("output needs a filename")?
                    .to_string_lossy()
            ));
            std::fs::create_dir_all(&work)?;
            saved = tempfile::Builder::new()
                .prefix("run-")
                .tempdir_in(work)?
                .keep();
            if let Some(layout)=staged::layout(input,category.as_ref(),args.installed_checkpoint.as_deref())? {
                if let Some(file) = &args.stage_archive {
                    let file = file.canonicalize()?;
                    native_source::protect(out, file.parent().context("stage archive requires a parent directory")?)?;
                    if args.fit_knobs.is_none() && !selected {
                        return staged::reproduce(input, mode.into(), &saved, category.as_ref(), args, out, layout, &file);
                    }
                }
                return staged::run(input,mode.into(),&saved,category.as_ref(),args,out,layout.with_fit_knobs(&args.resolved_knobs)?);
            }
            ensure!(args.stage_archive.is_none(), "--stage-archive requires registered stage histories");
            ensure!(!selected,"--enable/--disable require registered online physical stage histories");
            ensure!(args.stage_observation_cache.is_none(), "--stage-observation-cache requires a capture with registered online stage histories");
            let req = saved.join("request.json");
            let rsp = saved.join("response.json");
            let prepared = prepare_for_stage(
                input,
                mode.into(),
                &saved,
                category.as_ref(),
                StageInputs::default(),
                args.installed_checkpoint.as_deref(),
                &args.resolved_knobs,
            )?;
            prepared.check_output(out, args.installed_checkpoint.as_deref(), &[])?;
            if prepared.request.stages.is_empty() {
                let native=realize_native(input,&prepared,args.installed_checkpoint.as_deref())?;
                let manifest=publish_fit(args.bind_origin(prepared)?,None,args.installed_checkpoint.as_deref(),native.as_ref(),None,out)?;
                args.report(&manifest)?;
                return Ok(());
            }
            write_json(&req, &prepared.request)?;
            run_numerical(&req,&rsp,args)?;
            (req, rsp, prepared)
        }
    };
    let native=realize_native(input,&prepared,args.installed_checkpoint.as_deref())?;
    let manifest=publish_fit(args.bind_origin(prepared)?,Some((&request,&response)),args.installed_checkpoint.as_deref(),native.as_ref(),None,out)?;
    args.report(&manifest)
}

fn run_numerical(req:&Path,rsp:&Path,args:&FitArgs)->Result<()> {
            let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
            let mut worker = Command::new(python);
            worker
                .args(["-m", "mech_interp.circuit_gpu_fitter", "--request"])
                .arg(req)
                .arg("--response")
                .arg(rsp);
            if let Some(p) = &args.installed_checkpoint {
                worker.arg("--checkpoint").arg(p);
            }
            if let Some(device) = args.fit_device {
                worker.arg("--device").arg(device.worker_name());
            }
            let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
            let mut path = vec![scripts];
            if let Some(previous) = std::env::var_os("PYTHONPATH") {
                path.extend(std::env::split_paths(&previous));
            }
            worker.env("PYTHONPATH", std::env::join_paths(path)?);
            ensure!(
                worker
                    .status()
                    .context("starting the numerical stage fitter")?
                    .success(),
                "numerical fit failed; archived request at {}",
                req.display()
            );
    Ok(())
}

#[cfg(test)]
mod knob_input_tests {
    use super::*;

    #[test]
    fn fit_knobs_require_distinct_input_and_rapid_mode() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("knobs.json");
        let output = dir.path().join("output.json");
        let rapid = FitMode::WindTunnelRapid;
        assert!(read_fit_knobs(&input, &output, rapid).is_err());
        std::fs::write(&input, r#"{"operations":{"pin":{"ridge":0.0001}}}"#)?;
        assert!(read_fit_knobs(&input, &output, rapid).is_ok());
        assert!(read_fit_knobs(&input, &input, rapid).is_err());
        assert!(read_fit_knobs(&input, &output, FitMode::ReleaseSealed).is_err());
        for raw in ["{}", r#"{"owners":{}}"#, r#"{"leaves":{"pin":{"ridge":1}}}"#] {
            std::fs::write(&input, raw)?;
            assert!(read_fit_knobs(&input, &output, rapid).is_err());
        }
        Ok(())
    }
}
