use super::stage_worker::ResidentInklingWorker;
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::FitterBackend;
use portia_compiler::inkling::{
    extract_inkling_skeleton, staged::*, HydratedInklingSkeleton, InklingCompilerError,
};
use portia_compiler::wire::deployment::{BankProtocol, BankRoutingPlan, InstalledSubstrate};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, clap::Args)]
pub struct CompileArgs {
    /// Captured Fit/Guard token-bank histories and visit-stage recipe.
    #[arg(long)]
    capture_json: PathBuf,
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,
    /// Matched sparse Inkling geometry. The default extracts it once from the installed checkpoint.
    #[arg(long)]
    skeleton_safetensors: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "release-sealed")]
    compilation_mode: Mode,
    #[arg(long)]
    enable: Vec<InklingTarget>,
    #[arg(long)]
    disable: Vec<InklingTarget>,
    #[arg(long)]
    fit_knobs: Option<PathBuf>,
    #[arg(long)]
    stage_observation_cache: Option<PathBuf>,
    /// Read or publish a relocatable, self-contained archive of verified forwards.
    #[arg(long)]
    stage_archive: Option<PathBuf>,
    #[arg(long,default_value="cpu", value_parser=["cpu","cuda"])]
    fit_device: String,
    #[arg(long)]
    out_json: PathBuf,
}
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum Mode {
    WindTunnelRapid,
    ReleaseSealed,
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Record {
    request: String,
    response: String,
    response_sha256: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GeometryBinding {
    installed: InstalledSubstrate,
    compatibility: portia_core::CheckpointCompatibilityKey,
    skeleton_sha256: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    geometry: GeometryBinding,
    forwards: BTreeMap<String, Record>,
}

fn backend_hash(dir: &Path) -> Result<String> {
    fn visit(root: &Path, dir: &Path, h: &mut Sha256) -> Result<()> {
        let mut entries = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let path = e.path();
            if e.file_type()?.is_dir() {
                if e.file_name() != "__pycache__" {
                    visit(root, &path, h)?
                }
            } else if path.extension().is_some_and(|s| s == "py") {
                h.update(path.strip_prefix(root)?.to_string_lossy().as_bytes());
                h.update([0]);
                h.update(Sha256::digest(fs::read(path)?));
            }
        }
        Ok(())
    }
    let mut hash = Sha256::new();
    for name in ["inkling_lab", "inkling_worker", "worker_common"] {
        visit(dir, &dir.join(name), &mut hash)?
    }
    hash.update(include_bytes!("../../../../../../uv.lock"));
    Ok(format!("{:x}", hash.finalize()))
}
struct Driver<'a> {
    checkpoint: Option<&'a Path>,
    device: &'a str,
    backend: String,
    temp: &'a Path,
    cache: Option<&'a Path>,
    archive: Option<Archive>,
    worker: Option<ResidentInklingWorker>,
    calls: usize,
    hits: usize,
}
impl Driver<'_> {
    fn observe(&mut self, req: &ForwardRequest<'_>) -> Result<ForwardResponse> {
        let issued = serde_json::to_string(req)?;
        let key = hash(&serde_json::to_vec(&(&self.backend, self.device, &issued))?);
        let cached = self.cache.map(|c| c.join(format!("{key}.json")));
        let record = if let Some(r) = self.archive.as_ref().and_then(|a| a.forwards.get(&key)) {
            self.hits += 1;
            r.clone()
        } else if let Some(p) = cached.as_ref().filter(|p| p.is_file()) {
            self.hits += 1;
            serde_json::from_slice(&fs::read(p)?)?
        } else {
            let input = self.temp.join("request.json");
            let output = self.temp.join("response.json");
            fs::write(&input, &issued)?;
            if output.exists() {
                fs::remove_file(&output)?
            }
            let worker = match self.worker {
                Some(ref mut w) => w,
                None => self.worker.insert(ResidentInklingWorker::new(
                    self.checkpoint
                        .context("offline archive has no matching physical forward")?,
                    self.device,
                )?),
            };
            worker.submit(&input, &output, issued.as_bytes())?;
            self.calls += 1;
            let response = fs::read_to_string(output)?;
            let record = Record {
                request: issued.clone(),
                response_sha256: hash(response.as_bytes()),
                response,
            };
            if let Some(p) = &cached {
                crate::write_json_bytes_atomic(p, &serde_json::to_vec(&record)?)?
            }
            record
        };
        ensure!(
            record.request == issued && hash(record.response.as_bytes()) == record.response_sha256,
            "stage observation identity differs at {key}"
        );
        let out = serde_json::from_str(&record.response)?;
        if let Some(a) = &mut self.archive {
            a.forwards.insert(key, record);
        }
        Ok(out)
    }
}
impl InklingStageDriver for Driver<'_> {
    fn forward(
        &mut self,
        request: &ForwardRequest<'_>,
    ) -> std::result::Result<ForwardResponse, InklingCompilerError> {
        self.observe(request)
            .map_err(|err| InklingCompilerError::InvalidSpec {
                context: "resident stage capture",
                reason: format!("{err:#}"),
            })
    }
}
pub(super) fn compile(args: CompileArgs) -> Result<()> {
    let parent = |p: &Path| {
        p.parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf()
    };
    let output_parent = parent(&args.out_json);
    fs::create_dir_all(&output_parent)?;
    let normalized = |p: &Path| -> Result<PathBuf> {
        if p.exists() {
            Ok(p.canonicalize()?)
        } else {
            Ok(parent(p)
                .canonicalize()?
                .join(p.file_name().context("expected output filename")?))
        }
    };
    let mut receipt_name = args.out_json.as_os_str().to_owned();
    receipt_name.push(".stages.json");
    let receipt_path = PathBuf::from(receipt_name);
    let mut names = std::collections::BTreeSet::new();
    for path in [
        Some(&args.out_json),
        Some(&receipt_path),
        Some(&args.capture_json),
        args.fit_knobs.as_ref(),
        args.stage_archive.as_ref(),
        args.skeleton_safetensors.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        ensure!(
            names.insert(normalized(path)?),
            "conflicting Inkling compilation input/output at {}",
            path.display()
        );
    }
    let read = |p: &Path| fs::read(p).with_context(|| format!("reading {}", p.display()));
    let capture: StageCapture = serde_json::from_slice(&read(&args.capture_json)?)?;
    capture.validate()?;
    let selection = match args.compilation_mode {
        Mode::WindTunnelRapid => StageSelection::WindTunnelRapid {
            enable: args.enable.into_iter().collect(),
            disable: args.disable.into_iter().collect(),
            knobs: args
                .fit_knobs
                .as_ref()
                .map(|p| Ok::<_, anyhow::Error>(serde_json::from_slice(&read(p)?)?))
                .transpose()?,
        },
        Mode::ReleaseSealed => {
            ensure!(
                args.enable.is_empty() && args.disable.is_empty() && args.fit_knobs.is_none(),
                "ReleaseSealed requires the complete recipe and fixed fit controls"
            );
            StageSelection::ReleaseSealed
        }
    };
    let temp = tempfile::tempdir()?;
    let dtype = if args.fit_device == "cpu" {
        portia_core::ComputeDtype::Float32
    } else {
        portia_core::ComputeDtype::Bfloat16
    };
    let archived: Option<Archive> = args
        .stage_archive
        .as_ref()
        .filter(|p| p.exists())
        .map(|p| Ok::<_, anyhow::Error>(serde_json::from_slice(&read(p)?)?))
        .transpose()?;
    let (geometry, skeleton_path) = match &args.checkpoint_dir {
        Some(dir) => {
            let installed = InstalledSubstrate::read(dir)?;
            ensure!(
                installed.sha256 == capture.checkpoint_sha256,
                "stage capture belongs to a different checkpoint"
            );
            let extracted = temp.path().join("geometry.safetensors");
            extract_inkling_skeleton(dir, &extracted)?;
            let geometry = GeometryBinding {
                installed,
                skeleton_sha256: super::sha256_file_hex(&extracted)?,
                compatibility: portia_compiler::model_identity::compute_snapshot_compatibility_key(
                    dir,
                    Some(super::INKLING_2_MINI_MODEL_ID),
                    dtype,
                    None,
                )?,
            };
            (
                geometry,
                args.skeleton_safetensors.clone().unwrap_or(extracted),
            )
        }
        None => {
            let source = archived
                .as_ref()
                .context("offline compilation requires an existing --stage-archive")?;
            let geometry = source.geometry.clone();
            geometry.installed.validate()?;
            geometry.compatibility.validate()?;
            ensure!(
                geometry.compatibility.compute_dtype() == dtype
                    && geometry.installed.sha256 == capture.checkpoint_sha256,
                "offline source differs from requested checkpoint or compute dtype"
            );
            (
                geometry,
                args.skeleton_safetensors
                    .clone()
                    .context("offline compilation requires --skeleton-safetensors")?,
            )
        }
    };
    ensure!(
        archived.as_ref().is_none_or(|a| a.geometry == geometry),
        "stage archive belongs to different physical geometry"
    );
    ensure!(
        super::sha256_file_hex(&skeleton_path)? == geometry.skeleton_sha256,
        "skeleton digest differs from authenticated checkpoint extraction"
    );
    let skel = HydratedInklingSkeleton::from_safetensors_path(&skeleton_path)?;
    if let Some(c) = &args.stage_observation_cache {
        fs::create_dir_all(c)?
    }
    let archive = archived.or_else(|| {
        args.stage_archive.as_ref().map(|_| Archive {
            geometry: geometry.clone(),
            forwards: BTreeMap::new(),
        })
    });
    let installed = geometry.installed;
    let backend = FitterBackend::discover_entry("inkling_lab/stage_worker.py")?;
    let mut driver = Driver {
        checkpoint: args.checkpoint_dir.as_deref(),
        device: &args.fit_device,
        backend: backend_hash(backend.scripts())?,
        temp: temp.path(),
        cache: args.stage_observation_cache.as_deref(),
        archive,
        worker: None,
        calls: 0,
        hits: 0,
    };
    let mut result = compile_staged(
        &capture,
        &selection,
        installed.base_intermediate_size,
        Some(&skel),
        &mut driver,
    )?;
    let model_loads = usize::from(driver.worker.is_some());
    if let Some(worker) = driver.worker.take() {
        worker.finish()?
    }
    result.manifest.checkpoint_compatibility = Some(geometry.compatibility);
    let steered_banks = result.manifest.banks.keys().map(|b| b.bank()).collect();
    let protocol = BankProtocol::InklingExo;
    let routing = BankRoutingPlan {
        protocol,
        declared_base_passthrough_banks: protocol
            .reachable_banks()
            .difference(&steered_banks)
            .copied()
            .collect(),
        steered_banks,
    };
    result
        .manifest
        .bind_dynamic_bank_release(&routing, installed, None, None)?;
    result.manifest.verify_schema_integrity()?;
    let bytes = serde_json::to_vec_pretty(&result.manifest)?;
    let digest = hash(&bytes);
    let receipt = serde_json::json!({"manifest_sha256":digest,"checkpoint_sha256":result.receipt.checkpoint_sha256,
        "selected":result.receipt.selected,"brake_prefits":result.receipt.brake_prefits,"stages":result.receipt.stages,"obligations":result.manifest.compilation.as_ref().context("missing staged compilation receipt")?.stages, "skeleton_loads":1,"model_loads":model_loads,
        "forward_requests":driver.calls,"reused_forwards":driver.hits});
    if let (Some(mut archive), Some(path)) = (driver.archive, args.stage_archive) {
        let directory = std::fs::File::open(parent(&path))?;
        directory.lock()?;
        if path.exists() {
            let current: Archive = serde_json::from_slice(&read(&path)?)?;
            ensure!(
                current.geometry == archive.geometry,
                "stage archive's physical source changed during compilation"
            );
            for (key, record) in current.forwards {
                archive.forwards.entry(key).or_insert(record);
            }
        }
        crate::write_json_bytes_atomic(&path, &serde_json::to_vec(&archive)?)?;
    }
    let publication = std::fs::File::open(output_parent)?;
    publication.lock()?;
    crate::write_json_bytes_atomic(&receipt_path, &serde_json::to_vec_pretty(&receipt)?)?;
    crate::write_json_bytes_atomic(&args.out_json, &bytes)?;
    println!("{}", serde_json::to_string(&receipt)?);
    Ok(())
}
