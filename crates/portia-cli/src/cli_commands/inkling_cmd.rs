//! `portia-cli inkling` subcommands driving pure-Rust `Inkling-2-Mini` ISA verification,
//! zero-resize special-token `tokenizer.json` patching, two-tier `WireSiteCartridgeManifestJson`
//! compilation, zero-widening native MoE alcove surgery, `~60 MB` `inkling_skeleton.safetensors`
//! extraction & `< 0.2s` CPU surgery simulation, `10`-habitat Hippocratic preflight, and the
//! Two-Ticket `CaptureSpec ⋈ PatchEvalSpec` Lab execution bridge (`D1 & D2`).

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use portia_compiler::inkling::vocab_isa::verify_exo_isa_in_bounds_with_limit;
use portia_compiler::inkling::{
    build_inkling_alcove_patch_plan, collect_causal_downstream_queries,
    compile_inkling_full_stack_exo_manifest, extract_inkling_skeleton, project_orthogonal_two_pass,
    simulate_surgery_from_skeleton_path, verify_exo_isa_in_bounds, CorePassRegime, DiodeTargets,
    FullStackSiteDisposition, HydratedInklingSkeleton, HydratedLabStatesBundle,
    InklingCheckpointConfig, InklingFullStackExoRecipe, InklingFullStackSiteObligation,
    SkeletonExtractionReceipt, SkeletonSimulationReport, SkeletonSurgerySpec,
    DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, EMPIRICAL_OUTLIER_COORDS, INKLING_HIDDEN_SIZE,
    INKLING_MOE_INTERMEDIATE_SIZE,
};
use portia_compiler::model_identity::{resolve_default_worker_python, INKLING_2_MINI_MODEL_ID};
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::{WireSiteCartridgeManifestJson, WireVocabChannelPatchJson};
use portia_core::coords::{LayerIndex, LoopSiteCoord, VisitIndex};
use portia_core::exo::{
    CaptureSpecManifest, ExoChannel, ExoRoleEnvelope, HippocraticPreflightReport,
    ParquetSafetensorsBundlePaths, PatchEvalArmWeights, PatchEvalSpecManifest, PatchEvalTargetSpec,
    INKLING_UNPADDED_VOCAB_SIZE,
};
use portia_core::CartridgeBank;
use portia_runtime::HttpBlobClient;
use safetensors_surgeon::inkling::{
    patch_inkling_tokenizer_dir, AlcoveRouterBiasGate, InklingDormantAlcoveSpec,
    RewrittenSpecialTokens, SpecialTokenRewriteSpec,
};
use safetensors_surgeon::{apply_checkpoint_patch, OutputStrategy, PatchReceipt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// Sub-actions under `portia-cli inkling`.
#[derive(Debug, Clone, Subcommand)]
pub enum InklingSubcommand {
    /// Verify the `15`-token `Exo` Parent-Hub ISA (`12` cloned opcodes + native `Python` + `2` cloned roles `< 200_058`, skipping `200_054`).
    #[command(name = "verify-isa")]
    VerifyIsa {
        /// Optional override for the unpadded vocabulary bound (defaults to `200_058`).
        #[arg(long)]
        unpadded_limit: Option<u32>,
    },
    /// Rewrite `<|unused_...|>` special tokens in `tokenizer.json` and `tokenizer_config.json` with strict zero-resize and `200_054` guards.
    #[command(name = "patch-tokenizer")]
    PatchTokenizer {
        #[arg(long)]
        input_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
        /// Optional JSON array of `SpecialTokenRewriteSpec` entries; defaults to the canonical `14` rewritten `Exo` ISA special tokens.
        #[arg(long)]
        specs_json: Option<PathBuf>,
    },
    /// Furnish dormant native MoE alcoves (`L18..L23`) and Modula-projected `vocab_patches` in-place (`tensor_byte_delta == 0`).
    #[command(name = "patch-alcoves")]
    PatchAlcoves {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        spec_json: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        copy_unmodified_shards: bool,
        /// Also rewrite the `14` `Exo` ISA special tokens inside `<out_dir>/tokenizer.json` when present.
        #[arg(long, default_value_t = false)]
        patch_exo_tokenizer: bool,
    },
    /// Compile a two-tier `Inkling-2-Mini` `WireSiteCartridgeManifestJson` from a serialized `InklingFullStackManifestSpec` JSON file or a `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`).
    #[command(name = "compile-manifest")]
    CompileManifest {
        /// Serialized `InklingFullStackManifestSpec` JSON file (or a `lab-capture` bundle directory).
        #[arg(long)]
        spec_json: Option<PathBuf>,
        /// Optional `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`) to ingest directly into calibration obligations.
        #[arg(long)]
        bundle_dir: Option<PathBuf>,
        /// Optional `inkling_skeleton.safetensors` path used for `hidden_size` / `moe_intermediate_size` discovery and causal `BlockAttnRes` reader nullspace projection when compiling from a `lab-capture` bundle.
        #[arg(long)]
        skeleton_safetensors: Option<PathBuf>,
        /// Target sidecar bank wire key when compiling from a `lab-capture` bundle (defaults to `OrientTrunk`).
        #[arg(long, default_value = "OrientTrunk")]
        target_bank: String,
        /// Optional target `visit_step` (`10..47`) when compiling from a `lab-capture` bundle (defaults to `47` / `L23` when present).
        #[arg(long)]
        target_visit_step: Option<usize>,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Extract a compact `~60 MB` `inkling_skeleton.safetensors` shard (skipping `25 GB` 3D MoE `experts` tensors) in pure Rust.
    #[command(name = "extract-skeleton")]
    ExtractSkeleton {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long, visible_alias = "output")]
        out_safetensors: PathBuf,
    },
    /// Verify causal `BlockAttnRes` reader nullspace (`< 1e-12`), `ShortConv` cursor precompensation, and post-sigmoid `TopKRouter` competition margins offline against `inkling_skeleton.safetensors` (`< 0.2s` CPU).
    #[command(name = "simulate-skeleton")]
    SimulateSkeleton {
        #[arg(long, visible_alias = "skeleton")]
        skeleton_safetensors: PathBuf,
        #[arg(long, visible_alias = "spec")]
        spec_json: PathBuf,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        nullspace_tol: Option<f64>,
    },
    /// Run the `10`-habitat Hippocratic preflight (`KL_H <= 1e-3` nats + hard `0/113` `DeepSWE` repo-slug firewall) and emit `HippocraticPreflightReport` JSON.
    #[command(name = "hippocratic-preflight")]
    HippocraticPreflight {
        #[arg(long, required_unless_present = "worker_url")]
        checkpoint_dir: Option<PathBuf>,
        /// Optional resident HTTP worker URL (`http://host:18880`) executing `/lab/hippocratic` over `/blobs/{sha256}`.
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        patch_safetensors: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        is_delta: bool,
        #[arg(long)]
        cartridge_json: Option<PathBuf>,
        #[arg(long)]
        patched_checkpoint_dir: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long, default_value_t = DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS)]
        kl_budget_nats: f64,
        #[arg(long, default_value_t = 2)]
        prompts_per_habitat: usize,
        #[arg(long, default_value_t = 16)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.99)]
        effort: f64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Ticket 1 (`CaptureSpec`): run `0`-hook rollout & `5`-hinge `48`-visit forward harvest into `{anchors, expert_fires, attn_spans}.parquet ⋈ states.safetensors`.
    #[command(name = "lab-capture")]
    LabCapture {
        #[arg(long, required_unless_present = "worker_url")]
        checkpoint_dir: Option<PathBuf>,
        /// Optional resident HTTP worker URL (`http://host:18880`) executing `/lab/capture` and streaming `bundle_blobs` back via `/blobs/{sha256}`.
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long, visible_alias = "spec")]
        spec_json: PathBuf,
        #[arg(long)]
        cartridge_json: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value = "stock")]
        arm: String,
        #[arg(long, default_value = "capture_v2_3")]
        run_id: String,
    },
    /// Ticket 2 (`PatchEvalSpec`): evaluate `stock` vs `sham` vs `patch` arms via `0`-hook `InMemorySafetensorsOverlayGuard` (`max|W_restored - W_orig| == 0.0`).
    #[command(name = "lab-eval-patch")]
    LabEvalPatch {
        #[arg(long, required_unless_present = "worker_url")]
        checkpoint_dir: Option<PathBuf>,
        /// Optional resident HTTP worker URL (`http://host:18880`) executing `/lab/eval_patch` over `/blobs/{sha256}`.
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long, visible_alias = "spec")]
        spec_json: PathBuf,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long, default_value = "patch_eval_v2_3")]
        run_id: String,
    },
}

/// JSON specification consumed by `portia-cli inkling patch-alcoves --spec-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingAlcoveCliSpec {
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub expected_moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub alcoves: Vec<InklingDormantAlcoveSpec>,
    #[serde(default)]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default)]
    pub router_bias_gate: Option<AlcoveRouterBiasGate>,
}

/// Serializable site obligation entry inside [`InklingFullStackManifestSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingManifestObligationSpec {
    pub obligation_id: String,
    pub bank: CartridgeBank,
    pub site: LoopSiteCoord,
    pub disposition: FullStackSiteDisposition,
    #[serde(default)]
    pub diode: DiodeTargets,
    pub x_pos_rows: Vec<Vec<f64>>,
    pub x_neg_rows: Vec<Vec<f64>>,
    pub x_bg_rows: Vec<Vec<f64>>,
    #[serde(default)]
    pub x_pos_other_passes_rows: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub pos_group_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub pair_midpoints_rows: Option<Vec<Vec<f64>>>,
    pub readout_w_down: Vec<f64>,
    #[serde(default)]
    pub dynamic_outlier_k: Option<usize>,
    #[serde(default = "default_true")]
    pub post_conv_calibrated: bool,
}

const fn default_true() -> bool {
    true
}

fn default_inkling_model_id() -> String {
    INKLING_2_MINI_MODEL_ID.to_string()
}

const fn default_inkling_hidden_size() -> usize {
    INKLING_HIDDEN_SIZE
}

const fn default_inkling_moe_inter() -> usize {
    INKLING_MOE_INTERMEDIATE_SIZE
}

/// Serializable layer router entry (`router_weight` rows `[E, d]` + `router_bias` `[E]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingLayerRouterSpec {
    pub router_weight_rows: Vec<Vec<f64>>,
    pub router_bias: Vec<f64>,
}

/// JSON specification consumed by `portia-cli inkling compile-manifest --spec-json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InklingFullStackManifestSpec {
    #[serde(default = "default_inkling_model_id")]
    pub model_id: String,
    #[serde(default = "default_inkling_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_inkling_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub obligations: Vec<InklingManifestObligationSpec>,
    #[serde(default)]
    pub vocab_patches: Vec<WireVocabChannelPatchJson>,
    #[serde(default)]
    pub routers_by_layer: BTreeMap<usize, InklingLayerRouterSpec>,
}

/// Build the canonical `14` zero-resize `SpecialTokenRewriteSpec` entries for the `15`-token
/// `Exo` Parent-Hub ISA (`12` cloned `ExoChannel` opcodes + `2` cloned `ExoRoleEnvelope` tokens).
pub fn canonical_exo_isa_rewrite_specs() -> Result<Vec<SpecialTokenRewriteSpec>> {
    let report = verify_exo_isa_in_bounds()
        .context("Exo Parent-Hub ISA bounds verification failed")?;
    let mut specs = Vec::with_capacity(report.cloned_channels.len() + report.cloned_roles.len());
    for ch in ExoChannel::ALL {
        if let Some(expected_old) = ch.original_unused_str() {
            specs.push(SpecialTokenRewriteSpec {
                token_id: ch.token_id() as usize,
                expected_old_token: expected_old.to_string(),
                new_token: ch.token_str().to_string(),
            });
        }
    }
    for role in ExoRoleEnvelope::ALL {
        if let Some(expected_old) = role.original_unused_str() {
            specs.push(SpecialTokenRewriteSpec {
                token_id: role.token_id() as usize,
                expected_old_token: expected_old.to_string(),
                new_token: role.token_str().to_string(),
            });
        }
    }
    Ok(specs)
}

/// Execute `portia-cli inkling patch-alcoves` programmatically and return `(PatchReceipt, Option<RewrittenSpecialTokens>)`.
pub fn run_inkling_patch_alcoves(
    checkpoint_dir: &Path,
    spec_json: &Path,
    out_dir: &Path,
    copy_unmodified_shards: bool,
    patch_exo_tokenizer: bool,
) -> Result<(PatchReceipt, Option<RewrittenSpecialTokens>)> {
    verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let spec: InklingAlcoveCliSpec = serde_json::from_str(&raw_spec)
        .with_context(|| format!("invalid InklingAlcoveCliSpec JSON in {}", spec_json.display()))?;

    let hidden_size = match spec.hidden_size {
        Some(d) => d,
        None => InklingCheckpointConfig::from_checkpoint_dir(checkpoint_dir)
            .context("failed resolving hidden_size from checkpoint config.json")?
            .hidden_size,
    };

    let mut alcove_plan =
        build_inkling_alcove_patch_plan(hidden_size, spec.alcoves, &spec.vocab_patches)
            .context("build_inkling_alcove_patch_plan failed")?;
    alcove_plan.expected_moe_intermediate_size = spec.expected_moe_intermediate_size;
    if let Some(gate) = spec.router_bias_gate {
        alcove_plan.router_bias_gate = Some(gate);
    }
    alcove_plan.output_strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };

    let patch_plan = alcove_plan
        .into_patch_plan(checkpoint_dir)
        .context("InklingAlcovePatchPlan::into_patch_plan failed")?;
    let receipt = apply_checkpoint_patch(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed")?;

    let rewritten_toks = if patch_exo_tokenizer {
        let specs = canonical_exo_isa_rewrite_specs()?;
        Some(
            patch_inkling_tokenizer_dir(out_dir, out_dir, &specs)
                .context("patch_inkling_tokenizer_dir on exported checkpoint failed")?,
        )
    } else {
        None
    };

    Ok((receipt, rewritten_toks))
}

/// Default nullspace cosine tolerance for `f32`-serialized wire manifests / alcove specs (`~1.19e-7` `f32` rounding).
const DEFAULT_F32_WIRE_NULLSPACE_TOL: f64 = 1e-5;

/// Parse a `SkeletonSurgerySpec` JSON file (auto-adapting `InklingAlcoveCliSpec` or `WireSiteCartridgeManifestJson`).
pub fn parse_skeleton_surgery_spec_file(
    spec_json: &Path,
    nullspace_tol_override: Option<f64>,
) -> Result<SkeletonSurgerySpec> {
    let raw = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let root: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in {}", spec_json.display()))?;

    let f32_tol = nullspace_tol_override.unwrap_or(DEFAULT_F32_WIRE_NULLSPACE_TOL);
    let mut spec = if root.get("sites").is_some() {
        serde_json::from_value::<SkeletonSurgerySpec>(root)
            .with_context(|| format!("invalid SkeletonSurgerySpec in {}", spec_json.display()))?
    } else if root.get("alcoves").is_some() {
        let alcove_cli: InklingAlcoveCliSpec = serde_json::from_value(root)
            .with_context(|| format!("invalid InklingAlcoveCliSpec in {}", spec_json.display()))?;
        SkeletonSurgerySpec::from_dormant_alcoves(&alcove_cli.alcoves, f32_tol)
            .context("lowering InklingAlcoveCliSpec to SkeletonSurgerySpec failed")?
    } else if root.get("banks").is_some() {
        let manifest = WireSiteCartridgeManifestJson::from_json_str(&raw).with_context(|| {
            format!(
                "invalid WireSiteCartridgeManifestJson in {}",
                spec_json.display()
            )
        })?;
        SkeletonSurgerySpec::from_wire_site_manifest(&manifest, f32_tol)
            .context("lowering WireSiteCartridgeManifestJson to SkeletonSurgerySpec failed")?
    } else {
        bail!(
            "unrecognized surgery spec schema in {}: expected `sites`, `alcoves`, or `banks`",
            spec_json.display()
        );
    };

    if let Some(tol) = nullspace_tol_override {
        spec.nullspace_tol = tol;
    }
    Ok(spec)
}

/// Execute `portia-cli inkling extract-skeleton` programmatically.
pub fn run_inkling_extract_skeleton(
    checkpoint_dir: &Path,
    out_safetensors: &Path,
) -> Result<SkeletonExtractionReceipt> {
    extract_inkling_skeleton(checkpoint_dir, out_safetensors)
        .context("extract_inkling_skeleton failed")
}

/// Execute `portia-cli inkling simulate-skeleton` programmatically.
pub fn run_inkling_simulate_skeleton(
    skeleton_safetensors: &Path,
    spec_json: &Path,
    nullspace_tol_override: Option<f64>,
    out_json: Option<&Path>,
) -> Result<SkeletonSimulationReport> {
    let spec = parse_skeleton_surgery_spec_file(spec_json, nullspace_tol_override)?;
    let report = simulate_surgery_from_skeleton_path(skeleton_safetensors, &spec)
        .context("simulate_surgery_against_skeleton failed")?;
    if let Some(dst) = out_json {
        if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(dst, format!("{}\n", serde_json::to_string_pretty(&report)?))?;
    }
    Ok(report)
}

fn resolve_scripts_dir() -> Result<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(home) = std::env::var("PORTIA_HOME") {
        if !home.trim().is_empty() {
            candidates.push(PathBuf::from(home.trim()).join("scripts"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("scripts"));
        if let Some(p1) = cwd.parent() {
            candidates.push(p1.join("scripts"));
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join("scripts"));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().take(5) {
            candidates.push(anc.join("scripts"));
        }
    }
    if let Some(manifest_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        candidates.push(manifest_root.join("scripts"));
    }
    for cand in candidates {
        if cand.join("inkling_lab/__init__.py").is_file() {
            return Ok(cand);
        }
    }
    bail!("could not locate `scripts/inkling_lab/__init__.py` relative to workspace or PORTIA_HOME")
}

fn push_unique_ld(entries: &mut Vec<String>, cand: &str) {
    let trimmed = cand.trim();
    if !trimmed.is_empty() && !entries.iter().any(|e| e == trimmed) {
        entries.push(trimmed.to_owned());
    }
}

fn push_colon_env_ld(entries: &mut Vec<String>, var_name: &str) {
    if let Ok(val) = std::env::var(var_name) {
        for seg in val.split(':') {
            push_unique_ld(entries, seg);
        }
    }
}

fn build_python_ld_library_path(py_bin: &str) -> Option<String> {
    let mut entries: Vec<String> = Vec::new();
    push_colon_env_ld(&mut entries, "PORTIA_EXTRA_LD_LIBRARY_PATH");
    push_colon_env_ld(&mut entries, "NIX_LD_LIBRARY_PATH");

    for sys_dir in [
        "/run/opengl-driver/lib",
        "/run/opengl-driver-32/lib",
        "/run/current-system/sw/share/nix-ld/lib",
    ] {
        if Path::new(sys_dir).is_dir() {
            push_unique_ld(&mut entries, sys_dir);
        }
    }

    let raw_py = Path::new(py_bin);
    for candidate_py in [Some(raw_py.to_path_buf()), std::fs::canonicalize(raw_py).ok()]
        .into_iter()
        .flatten()
    {
        if let Some(prefix_dir) = candidate_py.parent().and_then(Path::parent) {
            let lib_dir = prefix_dir.join("lib");
            if lib_dir.is_dir() {
                push_unique_ld(&mut entries, &lib_dir.display().to_string());
            }
        }
    }

    push_colon_env_ld(&mut entries, "LD_LIBRARY_PATH");
    (!entries.is_empty()).then(|| entries.join(":"))
}

fn invoke_inkling_lab_python(args: &[String]) -> Result<String> {
    let scripts_dir = resolve_scripts_dir()?;
    let worker_anchor = scripts_dir.join("portia_inkling_stdio_worker.py");
    let py_bin = resolve_default_worker_python(Some(&worker_anchor));

    let py_path = match std::env::var("PYTHONPATH") {
        Ok(existing) if !existing.trim().is_empty() => {
            format!("{}:{existing}", scripts_dir.display())
        }
        _ => scripts_dir.display().to_string(),
    };

    let mut cmd = Command::new(&py_bin);
    cmd.arg("-m")
        .arg("inkling_lab")
        .args(args)
        .env("PYTHONPATH", py_path)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1");
    if let Some(ld_path) = build_python_ld_library_path(&py_bin) {
        cmd.env("LD_LIBRARY_PATH", ld_path);
    }

    let output = cmd
        .output()
        .with_context(|| format!("failed spawning `{py_bin} -m inkling_lab`"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    if !output.status.success() {
        bail!(
            "`python -m inkling_lab` exited with status {}:\nstdout:\n{}\nstderr:\n{}",
            output.status,
            stdout,
            stderr
        );
    }
    Ok(stdout)
}

#[derive(Debug, Clone, Deserialize)]
struct LabAnchorMetadataRow {
    anchor_id: usize,
    #[serde(default)]
    parent_anchor_id: Option<usize>,
    #[serde(default)]
    anchor_kind: String,
    #[serde(default)]
    h0_pass: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct LabBundleInspectResponse {
    ok: bool,
    anchors: Vec<LabAnchorMetadataRow>,
}

fn visit_step_to_site_and_disposition(
    visit_step: usize,
) -> Result<(LoopSiteCoord, FullStackSiteDisposition)> {
    if (42..48).contains(&visit_step) {
        let layer = 18 + (visit_step - 42);
        return Ok((
            LoopSiteCoord::new(LayerIndex::new(layer), VisitIndex::new(0)),
            FullStackSiteDisposition::Coda,
        ));
    }
    if (6..42).contains(&visit_step) {
        let rel = visit_step - 6;
        let pass = rel / 12;
        let layer = 6 + (rel % 12);
        if !(10..=17).contains(&layer) {
            bail!(
                "Core loop visit_step={visit_step} maps to layer {layer}; full-stack Core obligations require layers 10..=17 or Coda 18..=23"
            );
        }
        let regime = if pass == 2 {
            CorePassRegime::ReadoutP3
        } else {
            CorePassRegime::TelegraphP12
        };
        return Ok((
            LoopSiteCoord::new(LayerIndex::new(layer), VisitIndex::new(pass)),
            FullStackSiteDisposition::Core(regime),
        ));
    }
    bail!(
        "visit_step={visit_step} is outside compilable Tier-1/Tier-2 sites (Core L10..=17 steps 10..42 or Coda L18..=23 steps 42..48)"
    )
}

/// Ingest a `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`) directly into
/// an [`InklingFullStackManifestSpec`] (`0` JSON float ferry: `states.safetensors` is memory-mapped
/// in Rust while `anchors.parquet` scalar rows are validated via `inkling_lab inspect-anchors`).
pub fn load_calibration_rows_from_lab_bundle(
    bundle_dir: &Path,
    skeleton_safetensors: Option<&Path>,
    target_bank: &str,
    target_visit_step: Option<usize>,
) -> Result<InklingFullStackManifestSpec> {
    let paths = verify_bundle_files_exist(bundle_dir)?;
    let stdout = invoke_inkling_lab_python(&[
        "inspect-anchors".to_string(),
        "--bundle-dir".to_string(),
        bundle_dir.display().to_string(),
    ])?;
    let inspected: LabBundleInspectResponse = serde_json::from_str(&stdout)
        .context("invalid JSON emitted by `inkling_lab inspect-anchors`")?;
    if !inspected.ok || inspected.anchors.len() < 2 {
        bail!(
            "lab-capture bundle {} must contain at least 2 anchor rows for calibration (found {})",
            bundle_dir.display(),
            inspected.anchors.len()
        );
    }

    let states = HydratedLabStatesBundle::from_safetensors_path(&paths.states_safetensors)
        .with_context(|| format!("failed reading {}", paths.states_safetensors.display()))?;
    if states.n_anchors != inspected.anchors.len() {
        bail!(
            "bundle anchor count mismatch: states.safetensors has {}, anchors.parquet has {}",
            states.n_anchors,
            inspected.anchors.len()
        );
    }

    let chosen_visit = match target_visit_step {
        Some(vs) => {
            if states.visit_slot(vs).is_none() {
                bail!(
                    "requested --target-visit-step {vs} not present in bundle site_visits {:?}",
                    states.site_visits
                );
            }
            vs
        }
        None => [47usize, 46, 41]
            .into_iter()
            .find(|&cand| states.visit_slot(cand).is_some())
            .or_else(|| {
                states
                    .site_visits
                    .iter()
                    .rev()
                    .copied()
                    .find(|&vs| (10..48).contains(&vs) && ((10..=17).contains(&(6 + (vs.saturating_sub(6) % 12))) || vs >= 42))
            })
            .context("bundle `site_visits` contains no compilable Core (L10..=17) or Coda (L18..=23) visit steps")?,
    };
    let site_slot = states
        .visit_slot(chosen_visit)
        .expect("chosen_visit verified present");
    let (site, disposition) = visit_step_to_site_and_disposition(chosen_visit)?;

    let bank = CartridgeBank::from_wire_key(target_bank)
        .with_context(|| format!("unrecognized --target-bank wire key {target_bank:?}"))?;
    if matches!(bank, CartridgeBank::Base) {
        bail!("--target-bank cannot be `Base`; choose e.g. `OrientTrunk` or `ExoPayload:edit`");
    }

    let mut pos_ids: Vec<usize> = inspected
        .anchors
        .iter()
        .filter(|a| a.h0_pass == Some(true))
        .map(|a| a.anchor_id)
        .collect();
    let mut neg_ids: Vec<usize> = inspected
        .anchors
        .iter()
        .filter(|a| a.h0_pass == Some(false))
        .map(|a| a.anchor_id)
        .collect();
    let mut bg_ids: Vec<usize> = inspected
        .anchors
        .iter()
        .filter(|a| a.h0_pass.is_none())
        .map(|a| a.anchor_id)
        .collect();

    if pos_ids.is_empty() || neg_ids.is_empty() {
        let all_unlabeled = inspected.anchors.iter().all(|a| a.h0_pass.is_none());
        if all_unlabeled && matches!(bank, CartridgeBank::OrientTrunk) {
            pos_ids.clear();
            neg_ids.clear();
            for a in &inspected.anchors {
                if a.anchor_kind == "cot_end_handoff" {
                    pos_ids.push(a.anchor_id);
                } else {
                    neg_ids.push(a.anchor_id);
                }
            }
        }
        if pos_ids.is_empty() || neg_ids.is_empty() {
            bail!(
                "lab-capture bundle {} lacks positive/negative contrast (pos_anchors={}, neg_anchors={}); provide both h0_pass=true and h0_pass=false anchors",
                bundle_dir.display(),
                pos_ids.len(),
                neg_ids.len()
            );
        }
    }
    if bg_ids.is_empty() {
        bg_ids = neg_ids.clone();
    }

    let d = states.hidden_size;
    let x_pos_rows: Vec<Vec<f64>> = pos_ids
        .iter()
        .map(|&aid| Ok(states.mlp_in_row(aid, site_slot)?.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let x_neg_rows: Vec<Vec<f64>> = neg_ids
        .iter()
        .map(|&aid| Ok(states.mlp_in_row(aid, site_slot)?.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let x_bg_rows: Vec<Vec<f64>> = bg_ids
        .iter()
        .map(|&aid| Ok(states.mlp_in_row(aid, site_slot)?.to_vec()))
        .collect::<Result<Vec<_>>>()?;

    let parent_by_id: BTreeMap<usize, Option<usize>> = inspected
        .anchors
        .iter()
        .map(|a| (a.anchor_id, a.parent_anchor_id))
        .collect();
    let mut pair_midpoints_rows: Vec<Vec<f64>> = Vec::new();
    for &pid in &pos_ids {
        if let Some(Some(par)) = parent_by_id.get(&pid) {
            for &nid in &neg_ids {
                if parent_by_id.get(&nid).copied().flatten() == Some(*par) {
                    let pr = states.mlp_in_row(pid, site_slot)?;
                    let nr = states.mlp_in_row(nid, site_slot)?;
                    pair_midpoints_rows.push(
                        pr.iter()
                            .zip(nr.iter())
                            .map(|(a, b)| 0.5 * (a + b))
                            .collect(),
                    );
                }
            }
        }
    }

    let x_pos_other_passes_rows = if matches!(disposition, FullStackSiteDisposition::Core(_)) {
        let l_idx = site.layer.get();
        let cur_p = site.visit.get();
        let mut other_rows = Vec::new();
        for p_idx in 0..3 {
            if p_idx == cur_p {
                continue;
            }
            let other_vs = 6 + (l_idx - 6) + 12 * p_idx;
            if let Some(oslot) = states.visit_slot(other_vs) {
                for &aid in &pos_ids {
                    other_rows.push(states.mlp_in_row(aid, oslot)?.to_vec());
                }
            }
        }
        (!other_rows.is_empty()).then_some(other_rows)
    } else {
        None
    };

    let mut mean_pos = vec![0.0_f64; d];
    for &aid in &pos_ids {
        for (dst, &v) in mean_pos.iter_mut().zip(states.resid_post_row(aid, site_slot)?) {
            *dst += v / (pos_ids.len() as f64);
        }
    }
    let mut mean_neg = vec![0.0_f64; d];
    for &aid in &neg_ids {
        for (dst, &v) in mean_neg.iter_mut().zip(states.resid_post_row(aid, site_slot)?) {
            *dst += v / (neg_ids.len() as f64);
        }
    }
    let mut raw_w_down: Vec<f64> = mean_pos
        .iter()
        .zip(mean_neg.iter())
        .map(|(a, b)| a - b)
        .collect();
    if raw_w_down.iter().map(|v| v * v).sum::<f64>() <= 1e-20 {
        bail!(
            "lab-capture bundle {} has degenerate zero positive/negative residual contrast at visit_step={chosen_visit}",
            bundle_dir.display()
        );
    }

    let valid_outliers: Vec<usize> = EMPIRICAL_OUTLIER_COORDS
        .into_iter()
        .filter(|&c| c < d)
        .collect();

    let (moe_inter, model_id, projected_w_down) = if let Some(skel_p) = skeleton_safetensors {
        let skel = HydratedInklingSkeleton::from_safetensors_path(skel_p)
            .with_context(|| format!("failed loading skeleton {}", skel_p.display()))?;
        if skel.config.hidden_size != d {
            bail!(
                "skeleton hidden_size={} != bundle states hidden_size={d}",
                skel.config.hidden_size
            );
        }
        let causal_q = collect_causal_downstream_queries(&skel.reader_query_bank, site, false)
            .context("collect_causal_downstream_queries failed")?;
        let q_rows: Vec<Vec<f64>> = causal_q
            .as_ref()
            .map(|m| (0..m.nrows()).map(|r| m.row(r).to_vec()).collect())
            .unwrap_or_default();
        let proj = project_orthogonal_two_pass(&raw_w_down, &q_rows, &valid_outliers, 1e-12)
            .context("project_orthogonal_two_pass onto ker(causal_readers) failed")?;
        (
            skel.config.moe_intermediate_size,
            skel.config.model_id,
            proj,
        )
    } else {
        for &c in &valid_outliers {
            raw_w_down[c] = 0.0;
        }
        let fallback_inter = if d == INKLING_HIDDEN_SIZE {
            INKLING_MOE_INTERMEDIATE_SIZE
        } else {
            (d / 2).max(1)
        };
        (
            fallback_inter,
            INKLING_2_MINI_MODEL_ID.to_string(),
            raw_w_down,
        )
    };

    let norm = projected_w_down
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    if norm <= 1e-12 {
        bail!(
            "lab-capture bundle {} residual contrast vanished after causal-reader nullspace projection at visit_step={chosen_visit}",
            bundle_dir.display()
        );
    }
    // Gentle `1e-3` L2 step scale preserves Hippocratic background KL <= 1e-3 nats on `OrientTrunk`:
    let readout_w_down: Vec<f64> = projected_w_down.into_iter().map(|v| (v / norm) * 1e-3).collect();

    let diode = DiodeTargets::default();

    Ok(InklingFullStackManifestSpec {
        model_id,
        hidden_size: d,
        moe_intermediate_size: moe_inter,
        obligations: vec![InklingManifestObligationSpec {
            obligation_id: format!("lab_bundle_v{chosen_visit}"),
            bank,
            site,
            disposition,
            diode,
            x_pos_rows,
            x_neg_rows,
            x_bg_rows,
            x_pos_other_passes_rows,
            pos_group_ids: None,
            pair_midpoints_rows: (!pair_midpoints_rows.is_empty()).then_some(pair_midpoints_rows),
            readout_w_down,
            dynamic_outlier_k: None,
            post_conv_calibrated: true,
        }],
        vocab_patches: Vec::new(),
        routers_by_layer: BTreeMap::new(),
    })
}

pub fn verify_bundle_files_exist(bundle_dir: &Path) -> Result<ParquetSafetensorsBundlePaths> {
    let paths = ParquetSafetensorsBundlePaths::from_bundle_dir(bundle_dir);
    for p in [
        &paths.anchors_parquet,
        &paths.expert_fires_parquet,
        &paths.attn_spans_parquet,
        &paths.states_safetensors,
    ] {
        if !p.is_file() {
            bail!("expected bundle artifact missing after lab execution: {}", p.display());
        }
    }
    Ok(paths)
}

const DEFAULT_REMOTE_LAB_TIMEOUT: Duration = Duration::from_secs(1_800);

fn download_bundle_blobs_to_dir(
    blob_client: &HttpBlobClient,
    bundle_blobs: &serde_json::Value,
    target_out: &Path,
) -> Result<ParquetSafetensorsBundlePaths> {
    let obj = bundle_blobs
        .as_object()
        .context("expected `bundle_blobs` JSON object mapping bundle filenames to SHA-256 digests")?;
    std::fs::create_dir_all(target_out)
        .with_context(|| format!("failed creating bundle dir {}", target_out.display()))?;
    let paths = ParquetSafetensorsBundlePaths::from_bundle_dir(target_out);
    for (file_key, snake_key, dst_path) in [
        (
            ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
            "anchors_parquet",
            &paths.anchors_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
            "expert_fires_parquet",
            &paths.expert_fires_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
            "attn_spans_parquet",
            &paths.attn_spans_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::STATES_FILENAME,
            "states_safetensors",
            &paths.states_safetensors,
        ),
    ] {
        let sha = obj
            .get(file_key)
            .or_else(|| obj.get(snake_key))
            .and_then(serde_json::Value::as_str)
            .with_context(|| {
                format!(
                    "missing SHA-256 entry for `{file_key}` in `bundle_blobs`: {bundle_blobs}"
                )
            })?;
        blob_client
            .download_blob_to_path(sha, dst_path, true)
            .with_context(|| {
                format!(
                    "failed downloading `{file_key}` blob {sha} into {}",
                    dst_path.display()
                )
            })?;
    }
    verify_bundle_files_exist(target_out)
}

/// Run `portia-cli inkling hippocratic-preflight --worker-url <URL>` against `<origin>/lab/hippocratic`.
#[allow(clippy::too_many_arguments)]
pub fn run_remote_hippocratic_preflight(
    worker_url: &str,
    patch_safetensors: Option<&Path>,
    is_delta: bool,
    cartridge_json: Option<&Path>,
    out_json: Option<&Path>,
    kl_budget_nats: f64,
    prompts_per_habitat: usize,
    max_new_tokens: usize,
    effort: f64,
    seed: u64,
) -> Result<HippocraticPreflightReport> {
    let blob_client = HttpBlobClient::new(worker_url).context("invalid --worker-url")?;
    let mut payload = serde_json::json!({
        "is_delta": is_delta,
        "kl_budget_nats": kl_budget_nats,
        "prompts_per_habitat": prompts_per_habitat,
        "max_new_tokens": max_new_tokens,
        "effort": effort,
        "seed": seed,
    });
    if let Some(patch_p) = patch_safetensors {
        let sha = blob_client
            .ensure_blob_uploaded(patch_p)
            .with_context(|| format!("failed uploading --patch-safetensors {}", patch_p.display()))?;
        payload["patch_blob_sha256"] = serde_json::Value::String(sha.clone());
        payload["patch_safetensors_blob_sha256"] = serde_json::Value::String(sha);
    }
    if let Some(cart_p) = cartridge_json {
        let sha = blob_client
            .ensure_blob_uploaded(cart_p)
            .with_context(|| format!("failed uploading --cartridge-json {}", cart_p.display()))?;
        payload["cartridge_blob_sha256"] = serde_json::Value::String(sha.clone());
        payload["cartridge_json_blob_sha256"] = serde_json::Value::String(sha);
    }

    let resp_val = blob_client
        .post_lab_json("hippocratic", &payload, DEFAULT_REMOTE_LAB_TIMEOUT)
        .context("remote POST /lab/hippocratic failed")?;
    let report_val = resp_val.get("report").unwrap_or(&resp_val);
    let report: HippocraticPreflightReport = serde_json::from_value(report_val.clone())
        .context("invalid HippocraticPreflightReport JSON returned by /lab/hippocratic")?;

    if let Some(oj) = out_json {
        if let Some(parent) = oj.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(oj, format!("{}\n", serde_json::to_string_pretty(&report)?))?;
    }
    Ok(report)
}

/// Run `portia-cli inkling lab-capture --worker-url <URL>` against `<origin>/lab/capture` and
/// materialize all 4 `bundle_blobs` (`anchors.parquet`, `expert_fires.parquet`,
/// `attn_spans.parquet`, `states.safetensors`) locally into `target_out`.
pub fn run_remote_lab_capture(
    worker_url: &str,
    spec_json: &Path,
    cartridge_json: Option<&Path>,
    out_dir: Option<PathBuf>,
    arm: &str,
    run_id: &str,
) -> Result<(ParquetSafetensorsBundlePaths, serde_json::Value)> {
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let parsed_spec: CaptureSpecManifest = serde_json::from_str(&raw_spec)
        .with_context(|| format!("invalid CaptureSpecManifest JSON in {}", spec_json.display()))?;
    let mut spec_wire: serde_json::Value = serde_json::from_str(&raw_spec)?;
    let target_out = out_dir.unwrap_or_else(|| parsed_spec.out_dir.clone());

    let blob_client = HttpBlobClient::new(worker_url).context("invalid --worker-url")?;

    let embedded_cart_path = spec_wire
        .as_object()
        .and_then(|o| {
            o.get("cartridge_json")
                .or_else(|| o.get("cartridge_manifest_path"))
        })
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from);

    if let Some(obj) = spec_wire.as_object_mut() {
        obj.insert("out_dir".to_string(), serde_json::Value::String(String::new()));
        obj.remove("checkpoint_dir");
        obj.remove("cartridge_json");
        obj.remove("cartridge_manifest_path");
    }

    let mut payload = serde_json::json!({
        "spec": spec_wire,
        "arm": arm,
        "run_id": run_id,
    });
    if let Some(cart_p) = cartridge_json.or(embedded_cart_path.as_deref()) {
        let sha = blob_client
            .ensure_blob_uploaded(cart_p)
            .with_context(|| format!("failed uploading cartridge JSON {}", cart_p.display()))?;
        payload["cartridge_blob_sha256"] = serde_json::Value::String(sha.clone());
        payload["cartridge_json_blob_sha256"] = serde_json::Value::String(sha);
    }

    let resp_val = blob_client
        .post_lab_json("capture", &payload, DEFAULT_REMOTE_LAB_TIMEOUT)
        .context("remote POST /lab/capture failed")?;
    let bundle_blobs = resp_val
        .get("bundle_blobs")
        .context("remote /lab/capture response missing `bundle_blobs` object")?;
    let bundle_paths = download_bundle_blobs_to_dir(&blob_client, bundle_blobs, &target_out)?;
    Ok((bundle_paths, resp_val))
}

/// Run `portia-cli inkling lab-eval-patch --worker-url <URL>` against `<origin>/lab/eval_patch`,
/// uploading local arm `.safetensors` / cartridge JSON files to `/blobs/{sha256}` (`arm_blobs`)
/// and downloading `bundle_blobs` when `target_out` is requested.
pub fn run_remote_lab_eval_patch(
    worker_url: &str,
    spec_json: &Path,
    out_dir: Option<PathBuf>,
    run_id: &str,
) -> Result<serde_json::Value> {
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let parsed_spec: PatchEvalSpecManifest =
        serde_json::from_str(&raw_spec).with_context(|| {
            format!(
                "invalid PatchEvalSpecManifest JSON in {}",
                spec_json.display()
            )
        })?;
    if matches!(
        parsed_spec.tasks_or_prompts,
        PatchEvalTargetSpec::GymTasks { .. }
    ) {
        bail!(
            "standalone `portia-cli inkling lab-eval-patch` supports only `prompts` targets; run containerized `gym_tasks` evaluations via `portia-lab gym`"
        );
    }

    let target_out = out_dir.or_else(|| parsed_spec.out_dir.clone());
    let blob_client = HttpBlobClient::new(worker_url).context("invalid --worker-url")?;

    let mut arm_blobs: BTreeMap<String, String> = BTreeMap::new();
    for (arm_name, arm_spec) in &parsed_spec.arms {
        match &arm_spec.weights {
            PatchEvalArmWeights::UnpatchedStock => {}
            PatchEvalArmWeights::SafetensorsOverlay {
                safetensors_path, ..
            } => {
                let sha = blob_client
                    .ensure_blob_uploaded(safetensors_path)
                    .with_context(|| {
                        format!(
                            "failed uploading SafetensorsOverlay {} for arm {arm_name:?}",
                            safetensors_path.display()
                        )
                    })?;
                arm_blobs.insert(arm_name.clone(), sha);
            }
            PatchEvalArmWeights::CartridgeManifest { manifest_path } => {
                let sha = blob_client
                    .ensure_blob_uploaded(manifest_path)
                    .with_context(|| {
                        format!(
                            "failed uploading CartridgeManifest {} for arm {arm_name:?}",
                            manifest_path.display()
                        )
                    })?;
                arm_blobs.insert(arm_name.clone(), sha);
            }
        }
    }

    let mut spec_wire: serde_json::Value = serde_json::from_str(&raw_spec)?;
    if let Some(obj) = spec_wire.as_object_mut() {
        obj.remove("out_dir");
        obj.remove("checkpoint_dir");
        if let Some(arms_obj) = obj.get_mut("arms").and_then(serde_json::Value::as_object_mut) {
            for (arm_name, sha) in &arm_blobs {
                if let Some(w_obj) = arms_obj
                    .get_mut(arm_name)
                    .and_then(|a| a.get_mut("weights"))
                    .and_then(serde_json::Value::as_object_mut)
                {
                    w_obj.remove("safetensors_path");
                    w_obj.remove("manifest_path");
                    w_obj.insert("blob_sha256".to_string(), serde_json::Value::String(sha.clone()));
                    w_obj.insert(
                        "safetensors_blob_sha256".to_string(),
                        serde_json::Value::String(sha.clone()),
                    );
                    w_obj.insert(
                        "manifest_blob_sha256".to_string(),
                        serde_json::Value::String(sha.clone()),
                    );
                }
            }
        }
    }

    let payload = serde_json::json!({
        "spec": spec_wire,
        "arm_blobs": arm_blobs,
        "run_id": run_id,
        "emit_bundle_blobs": target_out.is_some(),
    });

    let mut resp_val = blob_client
        .post_lab_json("eval_patch", &payload, DEFAULT_REMOTE_LAB_TIMEOUT)
        .context("remote POST /lab/eval_patch failed")?;

    if let Some(ref td) = target_out {
        let bundle_blobs = resp_val
            .get("bundle_blobs")
            .context("remote /lab/eval_patch response missing `bundle_blobs` object")?;
        let bundle_paths = download_bundle_blobs_to_dir(&blob_client, bundle_blobs, td)?;
        if let Some(obj) = resp_val.as_object_mut() {
            obj.insert(
                "bundle_paths".to_string(),
                serde_json::to_value(&bundle_paths)?,
            );
        }
    }
    Ok(resp_val)
}

/// Dispatch `portia-cli inkling <sub-action>`.
pub fn inkling_subcommand(action: InklingSubcommand) -> Result<()> {
    match action {
        InklingSubcommand::VerifyIsa { unpadded_limit } => {
            let limit = unpadded_limit.unwrap_or(INKLING_UNPADDED_VOCAB_SIZE as u32);
            let report = verify_exo_isa_in_bounds_with_limit(limit)
                .context("verify_exo_isa_in_bounds failed")?;
            let rewritten_count = report.cloned_channels.len() + report.cloned_roles.len();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "unpadded_vocab_limit": limit,
                    "native_channel": report.native_channel,
                    "cloned_channels": report.cloned_channels,
                    "cloned_roles": report.cloned_roles,
                    "rewritten_token_count": rewritten_count,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::PatchTokenizer {
            input_dir,
            output_dir,
            specs_json,
        } => {
            let specs: Vec<SpecialTokenRewriteSpec> = match specs_json {
                Some(ref p) => {
                    let raw = std::fs::read_to_string(p)
                        .with_context(|| format!("failed reading {}", p.display()))?;
                    serde_json::from_str(&raw).with_context(|| {
                        format!("invalid SpecialTokenRewriteSpec JSON in {}", p.display())
                    })?
                }
                None => canonical_exo_isa_rewrite_specs()?,
            };
            let rewritten = patch_inkling_tokenizer_dir(&input_dir, &output_dir, &specs)
                .context("patch_inkling_tokenizer_dir failed")?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "output_dir": output_dir,
                    "rewritten_count": rewritten.len(),
                    "rewritten_tokens": rewritten,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::PatchAlcoves {
            checkpoint_dir,
            spec_json,
            out_dir,
            copy_unmodified_shards,
            patch_exo_tokenizer,
        } => {
            let (receipt, rewritten_toks) = run_inkling_patch_alcoves(
                &checkpoint_dir,
                &spec_json,
                &out_dir,
                copy_unmodified_shards,
                patch_exo_tokenizer,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_dir": out_dir,
                    "patch_receipt": receipt,
                    "rewritten_tokens": rewritten_toks,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::CompileManifest {
            spec_json,
            bundle_dir,
            skeleton_safetensors,
            target_bank,
            target_visit_step,
            out_json,
        } => {
            verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
            let spec: InklingFullStackManifestSpec = match (spec_json, bundle_dir) {
                (Some(_), Some(_)) => {
                    bail!("pass either `--spec-json <FILE_OR_BUNDLE_DIR>` or `--bundle-dir <DIR>`, not both")
                }
                (None, None) => {
                    bail!("`compile-manifest` requires `--spec-json <PATH>` or `--bundle-dir <DIR>`")
                }
                (None, Some(bdir)) => load_calibration_rows_from_lab_bundle(
                    &bdir,
                    skeleton_safetensors.as_deref(),
                    &target_bank,
                    target_visit_step,
                )?,
                (Some(s_path), None) if s_path.is_dir() => load_calibration_rows_from_lab_bundle(
                    &s_path,
                    skeleton_safetensors.as_deref(),
                    &target_bank,
                    target_visit_step,
                )?,
                (Some(s_path), None) => {
                    let raw = std::fs::read_to_string(&s_path)
                        .with_context(|| format!("failed reading {}", s_path.display()))?;
                    serde_json::from_str(&raw).with_context(|| {
                        format!(
                            "invalid InklingFullStackManifestSpec JSON in {}",
                            s_path.display()
                        )
                    })?
                }
            };

            let mut obligations = Vec::with_capacity(spec.obligations.len());
            for ob in spec.obligations {
                let x_pos = StateMatrix::from_rows("inkling_cli::x_pos", &ob.x_pos_rows)?;
                let x_neg = StateMatrix::from_rows("inkling_cli::x_neg", &ob.x_neg_rows)?;
                let x_bg = StateMatrix::from_rows("inkling_cli::x_bg", &ob.x_bg_rows)?;
                let x_pos_other_passes = match ob.x_pos_other_passes_rows {
                    Some(ref rows) => Some(StateMatrix::from_rows(
                        "inkling_cli::x_pos_other_passes",
                        rows,
                    )?),
                    None => None,
                };
                let pair_midpoints = match ob.pair_midpoints_rows {
                    Some(ref rows) => {
                        Some(StateMatrix::from_rows("inkling_cli::pair_midpoints", rows)?)
                    }
                    None => None,
                };
                obligations.push(InklingFullStackSiteObligation {
                    obligation_id: ob.obligation_id,
                    bank: ob.bank,
                    site: ob.site,
                    disposition: ob.disposition,
                    diode: ob.diode,
                    x_pos,
                    x_neg,
                    x_bg,
                    x_pos_other_passes,
                    pos_group_ids: ob.pos_group_ids,
                    pair_midpoints,
                    readout_w_down: ob.readout_w_down,
                    dynamic_outlier_k: ob.dynamic_outlier_k,
                    post_conv_calibrated: ob.post_conv_calibrated,
                });
            }

            let mut routers_map: BTreeMap<usize, (StateMatrix, Vec<f64>)> = BTreeMap::new();
            for (layer_idx, r_spec) in spec.routers_by_layer {
                let rw = StateMatrix::from_rows(
                    "inkling_cli::router_weight",
                    &r_spec.router_weight_rows,
                )?;
                routers_map.insert(layer_idx, (rw, r_spec.router_bias));
            }

            let mut recipe = InklingFullStackExoRecipe::new(
                spec.hidden_size,
                spec.moe_intermediate_size,
                obligations,
            );
            recipe.model_id = spec.model_id;

            let routers_ref = (!routers_map.is_empty()).then_some(&routers_map);
            let compiled =
                compile_inkling_full_stack_exo_manifest(&recipe, spec.vocab_patches, routers_ref)
                    .context("compile_inkling_full_stack_exo_manifest failed")?;

            if let Some(parent) = out_json.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let manifest_json = serde_json::to_string_pretty(&compiled.manifest)?;
            std::fs::write(&out_json, format!("{manifest_json}\n"))?;

            let bank_keys: Vec<String> = compiled
                .manifest
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "out_json": out_json,
                    "widened_slots": compiled.manifest.widened_slots,
                    "banks": bank_keys,
                    "vocab_patches_count": compiled.manifest.vocab_patches.len(),
                    "obligations_compiled": compiled.slot_bundles.len(),
                }))?
            );
            Ok(())
        }
        InklingSubcommand::ExtractSkeleton {
            checkpoint_dir,
            out_safetensors,
        } => {
            let receipt = run_inkling_extract_skeleton(&checkpoint_dir, &out_safetensors)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "receipt": receipt,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::SimulateSkeleton {
            skeleton_safetensors,
            spec_json,
            out_json,
            nullspace_tol,
        } => {
            let report = run_inkling_simulate_skeleton(
                &skeleton_safetensors,
                &spec_json,
                nullspace_tol,
                out_json.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                bail!(
                    "skeleton surgery simulation failed closed (max_causal_reader_abs_cos={:.3e}, max_outlier={:.3e})",
                    report.max_causal_reader_abs_cos,
                    report.max_outlier_coord_abs
                );
            }
            Ok(())
        }
        InklingSubcommand::HippocraticPreflight {
            checkpoint_dir,
            worker_url,
            patch_safetensors,
            is_delta,
            cartridge_json,
            patched_checkpoint_dir,
            out_json,
            kl_budget_nats,
            prompts_per_habitat,
            max_new_tokens,
            effort,
            seed,
        } => {
            let report = if let Some(url) = worker_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if patched_checkpoint_dir.is_some() {
                    bail!("`--patched-checkpoint-dir` cannot be combined with `--worker-url`; pass `--patch-safetensors` or `--cartridge-json` instead");
                }
                run_remote_hippocratic_preflight(
                    url,
                    patch_safetensors.as_deref(),
                    is_delta,
                    cartridge_json.as_deref(),
                    out_json.as_deref(),
                    kl_budget_nats,
                    prompts_per_habitat,
                    max_new_tokens,
                    effort,
                    seed,
                )?
            } else {
                let ckpt = checkpoint_dir.context(
                    "`hippocratic-preflight` requires either `--checkpoint-dir <DIR>` or `--worker-url <URL>`",
                )?;
                let mut py_args = vec![
                    "hippocratic".to_string(),
                    "--checkpoint-dir".to_string(),
                    ckpt.display().to_string(),
                    "--kl-budget-nats".to_string(),
                    kl_budget_nats.to_string(),
                    "--prompts-per-habitat".to_string(),
                    prompts_per_habitat.to_string(),
                    "--max-new-tokens".to_string(),
                    max_new_tokens.to_string(),
                    "--effort".to_string(),
                    effort.to_string(),
                    "--seed".to_string(),
                    seed.to_string(),
                ];
                if let Some(ref p) = patch_safetensors {
                    py_args.push("--patch-safetensors".to_string());
                    py_args.push(p.display().to_string());
                }
                if is_delta {
                    py_args.push("--is-delta".to_string());
                }
                if let Some(ref c) = cartridge_json {
                    py_args.push("--cartridge-json".to_string());
                    py_args.push(c.display().to_string());
                }
                if let Some(ref pcd) = patched_checkpoint_dir {
                    py_args.push("--patched-checkpoint-dir".to_string());
                    py_args.push(pcd.display().to_string());
                }
                if let Some(ref oj) = out_json {
                    py_args.push("--out-json".to_string());
                    py_args.push(oj.display().to_string());
                }

                let stdout = invoke_inkling_lab_python(&py_args)?;
                serde_json::from_str(&stdout)
                    .context("invalid HippocraticPreflightReport JSON emitted by inkling_lab")?
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                bail!(
                    "Hippocratic preflight failed closed (max_weighted_kl_nats={:.4e}, firewall_clean={})",
                    report.max_weighted_kl_nats,
                    report.deepswe_firewall_clean
                );
            }
            Ok(())
        }
        InklingSubcommand::LabCapture {
            checkpoint_dir,
            worker_url,
            spec_json,
            cartridge_json,
            out_dir,
            arm,
            run_id,
        } => {
            if let Some(url) = worker_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let (bundle_paths, worker_receipt) = run_remote_lab_capture(
                    url,
                    &spec_json,
                    cartridge_json.as_deref(),
                    out_dir,
                    &arm,
                    &run_id,
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "bundle_paths": bundle_paths,
                        "worker_receipt": worker_receipt,
                    }))?
                );
                return Ok(());
            }

            let ckpt = checkpoint_dir.context(
                "`lab-capture` requires either `--checkpoint-dir <DIR>` or `--worker-url <URL>`",
            )?;
            let raw_spec = std::fs::read_to_string(&spec_json)
                .with_context(|| format!("failed reading {}", spec_json.display()))?;
            let parsed_spec: CaptureSpecManifest = serde_json::from_str(&raw_spec)
                .with_context(|| format!("invalid CaptureSpecManifest JSON in {}", spec_json.display()))?;
            let target_out = out_dir.unwrap_or_else(|| parsed_spec.out_dir.clone());

            let py_args = vec![
                "capture".to_string(),
                "--checkpoint-dir".to_string(),
                ckpt.display().to_string(),
                "--spec".to_string(),
                spec_json.display().to_string(),
                "--out-dir".to_string(),
                target_out.display().to_string(),
                "--arm".to_string(),
                arm,
                "--run-id".to_string(),
                run_id,
            ];
            let stdout = invoke_inkling_lab_python(&py_args)?;
            let bundle_paths = verify_bundle_files_exist(&target_out)?;
            let py_json: serde_json::Value = serde_json::from_str(&stdout)
                .context("invalid JSON emitted by inkling_lab capture")?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "bundle_paths": bundle_paths,
                    "worker_receipt": py_json,
                }))?
            );
            Ok(())
        }
        InklingSubcommand::LabEvalPatch {
            checkpoint_dir,
            worker_url,
            spec_json,
            out_dir,
            run_id,
        } => {
            if let Some(url) = worker_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let remote_report = run_remote_lab_eval_patch(url, &spec_json, out_dir, &run_id)?;
                println!("{}", serde_json::to_string_pretty(&remote_report)?);
                return Ok(());
            }

            let ckpt = checkpoint_dir.context(
                "`lab-eval-patch` requires either `--checkpoint-dir <DIR>` or `--worker-url <URL>`",
            )?;
            let raw_spec = std::fs::read_to_string(&spec_json)
                .with_context(|| format!("failed reading {}", spec_json.display()))?;
            let parsed_spec: PatchEvalSpecManifest = serde_json::from_str(&raw_spec)
                .with_context(|| {
                    format!(
                        "invalid PatchEvalSpecManifest JSON in {}",
                        spec_json.display()
                    )
                })?;
            if matches!(
                parsed_spec.tasks_or_prompts,
                PatchEvalTargetSpec::GymTasks { .. }
            ) {
                bail!(
                    "standalone `portia-cli inkling lab-eval-patch` supports only `prompts` targets; run containerized `gym_tasks` evaluations via `portia-lab gym`"
                );
            }
            let target_out = out_dir.or_else(|| parsed_spec.out_dir.clone());

            let mut py_args = vec![
                "eval-patch".to_string(),
                "--checkpoint-dir".to_string(),
                ckpt.display().to_string(),
                "--spec".to_string(),
                spec_json.display().to_string(),
                "--run-id".to_string(),
                run_id,
            ];
            if let Some(ref td) = target_out {
                py_args.push("--out-dir".to_string());
                py_args.push(td.display().to_string());
            }
            let stdout = invoke_inkling_lab_python(&py_args)?;
            if let Some(ref td) = target_out {
                let _ = verify_bundle_files_exist(td)?;
            }
            let py_json: serde_json::Value =
                serde_json::from_str(&stdout).context("invalid JSON emitted by inkling_lab eval-patch")?;
            println!("{}", serde_json::to_string_pretty(&py_json)?);
            Ok(())
        }
    }
}
