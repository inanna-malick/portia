//! Rust owns both ends of the numerical request. Offline and synchronous callers use the same verifier.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::gpu_fit::{
    prepare_fit, publish_fit, write_json, FitSource, PreparedFit,
};
use portia_compiler::wire::fitting::CompilationMode;
use std::collections::BTreeMap;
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

#[derive(Debug, Default, clap::Args)]
pub struct FitArgs {
    /// Fit inhabited stages on targeted captures, or enforce release evidence coverage.
    #[arg(long,value_enum,conflicts_with_all=["emit_circuit_plan","emit_placement_request"])]
    pub compilation_mode: Option<FitMode>,
    /// Write the native numerical request and its bound operands to --out-json.
    #[arg(long,requires="compilation_mode",conflicts_with_all=["fit_request","fit_response"])]
    pub emit_fit_request: bool,
    /// Exact request and response of an offline numerical fit.
    #[arg(long,requires_all=["fit_response","compilation_mode"])]
    pub fit_request: Option<PathBuf>,
    #[arg(long,requires_all=["fit_request","compilation_mode"])]
    pub fit_response: Option<PathBuf>,
    /// Installed checkpoint beneath a dynamic overlay, also used by checkpoint-dependent kernels.
    #[arg(long, requires = "compilation_mode")]
    pub installed_checkpoint: Option<PathBuf>,
    /// Device for the synchronous numerical fit.
    #[arg(long,value_parser=["cpu","cuda"],requires="compilation_mode")]
    pub fit_device: Option<String>,
}

fn prepare(
    path: &Path,
    mode: CompilationMode,
    dir: &Path,
    category: Option<&CategoryV2CompileInputSpec>,
) -> Result<PreparedFit> {
    if let Some(raw) =
        portia_compiler::cartridge_compile::category_v2::topic_fence::read_capture(path)?
    {
        let (plan, evidence) = raw.author(path)?;
        return prepare_fit(
            &FitSource {
                input: path,
                plan: &plan,
                evidence: &evidence,
                checkpoint_revision: &raw.checkpoint_revision,
                base_intermediate_size: raw.base_intermediate_size,
                widened_slots: raw.widened_slots(),
                placement: None,
                obligations: &[],
                scoped_hosts: Default::default(),
            },
            mode,
            dir,
        );
    }
    if let Some(spec) = category {
        let plan = spec.plan.lowered();
        let options = &spec.options;
        return prepare_fit(
            &FitSource {
                plan,
                input: path,
                evidence: &options.fit_evidence,
                checkpoint_revision: options
                    .checkpoint_revision
                    .as_deref()
                    .context("missing capture checkpoint revision")?,
                base_intermediate_size: options
                    .base_intermediate_size
                    .context("missing measured intermediate width")?,
                widened_slots: options.placement_capacity(&plan.placement)?,
                placement: options.placement_measurements.as_ref(),
                scoped_hosts: options
                    .slot_obligations
                    .iter()
                    .map(|ob| (ob.obligation_id.as_str(), ob.layer_idx))
                    .collect(),
                obligations: &[],
            },
            mode,
            dir,
        );
    }
    let spec = portia_sql::recipes::read_sql_capture(path)?;
    let raw = spec
        .lowered_circuit_plan
        .as_ref()
        .context("missing authored SQL plan")?;
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan = serde_json::from_str(raw.get())?;
    prepare_fit(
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
            scoped_hosts: BTreeMap::new(),
            obligations: spec.obligations.as_deref().unwrap_or(&[]),
        },
        mode,
        dir,
    )
}

pub(super) fn compile(input: &Path, out: &Path, args: &FitArgs, mode: FitMode) -> Result<()> {
    let dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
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
                !args.emit_fit_request
                    && args.fit_request.is_none()
                    && args.fit_response.is_none()
                    && args.fit_device.is_none(),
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
            write_json(out, &manifest)?;
            println!("{}", serde_json::to_string(&manifest.compilation)?);
            return Ok(());
        }
        Some(spec)
    } else {
        None
    };
    if args.emit_fit_request {
        let prepared = prepare(input, mode.into(), dir, category.as_ref())?;
        prepared.check_output(out, args.installed_checkpoint.as_deref(), &[])?;
        return write_json(out, &prepared.request);
    }
    let saved;
    let (request, response, prepared) = match (&args.fit_request, &args.fit_response) {
        (Some(r), Some(s)) => (
            r.clone(),
            s.clone(),
            prepare(
                input,
                mode.into(),
                r.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
                category.as_ref(),
            )?,
        ),
        _ => {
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
            let req = saved.join("request.json");
            let rsp = saved.join("response.json");
            let prepared = prepare(input, mode.into(), &saved, category.as_ref())?;
            prepared.check_output(out, args.installed_checkpoint.as_deref(), &[])?;
            write_json(&req, &prepared.request)?;
            let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
            let mut worker = Command::new(python);
            worker
                .args(["-m", "mech_interp.circuit_gpu_fitter", "--request"])
                .arg(&req)
                .arg("--response")
                .arg(&rsp);
            if let Some(p) = &args.installed_checkpoint {
                worker.arg("--checkpoint").arg(p);
            }
            if let Some(device) = &args.fit_device {
                worker.arg("--device").arg(device);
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
            (req, rsp, prepared)
        }
    };
    let manifest = publish_fit(
        prepared,
        &request,
        &response,
        args.installed_checkpoint.as_deref(),
        out,
    )?;
    println!("{}", serde_json::to_string(&manifest.compilation)?);
    Ok(())
}
