//! Identify the implementation, numerical environment and device used by a stage forward.
use super::*;
use portia_compiler::lowering::online::observations::ObservationGeometry;

pub(super) fn measure_geometry(
    device: Option<super::super::FitDevice>,
    layout: &OnlineLayout,
    checkpoint: &Path,
) -> Result<(String, ObservationGeometry)> {
    const DESCRIBE: &str = r#"
import hashlib, importlib.metadata, json, os, platform, sys, types
from pathlib import Path
import torch, transformers
from mech_interp.circuit_gpu_fitter import stage_forward

device = sys.argv[1] or ("cuda" if torch.cuda.is_available() else "cpu")
scripts = Path(sys.argv[2]).resolve(strict=True)
if not Path(stage_forward.__file__).resolve().is_relative_to(scripts):
    raise RuntimeError("stage-forward module did not resolve to the worker source")
# Hash the actual imported Portia modules by their package-relative names. Including
# the bootstrap and shared replay/mount helpers detects local source edits as well.
sources = {}
for module in tuple(sys.modules.values()):
    name = vars(module).get("__file__") if isinstance(module, types.ModuleType) else None
    if isinstance(name, str) and name.endswith(".py"):
        path = Path(name).resolve()
        if path.is_relative_to(scripts):
            sources[str(path.relative_to(scripts))] = hashlib.sha256(path.read_bytes()).hexdigest()
entry = scripts / "mech_interp/circuit_gpu_fitter/__main__.py"
sources[str(entry.relative_to(scripts))] = hashlib.sha256(entry.read_bytes()).hexdigest()
source = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
packages = {}
for package in ("torch", "transformers", "safetensors", "accelerate", "flash-attn",
                "flash-linear-attention", "causal-conv1d", "triton"):
    try:
        packages[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        pass
hardware = ({"name": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability()}
            if device == "cuda" else {"machine": platform.machine(), "isa": torch.backends.cpu.get_cpu_capability()})
print(json.dumps(dict(device=device, hardware=hardware, packages=packages, worker_sha256=source,
    python=platform.python_version(), torch_build=torch.__config__.show(), cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(), threads=torch.get_num_threads(),
    interop_threads=torch.get_num_interop_threads(), matmul=torch.get_float32_matmul_precision(),
    deterministic=torch.are_deterministic_algorithms_enabled(), mkldnn=torch.backends.mkldnn.enabled,
    sdp=[torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(),
         torch.backends.cuda.mem_efficient_sdp_enabled()], env={name: os.environ.get(name) for name in
         ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG",
          "ONEDNN_MAX_CPU_ISA", "MKL_CBWR")}), sort_keys=True))
"#;
    // Match the module search order of Run::launch. The cache must describe the
    // actual worker selected by PORTIA_PYTHON, including for an automatic device.
    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let mut paths = vec![scripts.clone()];
    if let Some(p) = std::env::var_os("PYTHONPATH") {
        paths.extend(std::env::split_paths(&p));
    }
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let output = Command::new(python)
        .env("PYTHONPATH", std::env::join_paths(paths)?)
        .args([
            "-c",
            DESCRIBE,
            device.map(|d| d.worker_name()).unwrap_or(""),
        ])
        .arg(scripts)
        .output()?;
    ensure!(
        output.status.success(),
        "stage backend identity failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let descriptor: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let device = descriptor["device"]
        .as_str()
        .context("no physical observation device")?
        .to_owned();
    let config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(checkpoint.join("config.json"))?)?;
    let hidden_size = usize::try_from(
        config.get("text_config").unwrap_or(&config)["hidden_size"]
            .as_u64()
            .context("missing physical residual width")?,
    )?;
    Ok((
        device,
        ObservationGeometry {
            topology: layout.topology.clone(),
            hidden_size,
            base_intermediate_size: layout.base_intermediate_size,
            widened_slots: layout.widened_slots,
            backend: serde_json::to_string(&descriptor)?,
        },
    ))
}
