//! `portia-cli inkling` subcommands driving pure-Rust `Inkling-2-Mini` ISA verification,
//! zero-resize special-token `tokenizer.json` patching, two-tier `WireSiteCartridgeManifestJson`
//! compilation, zero-widening native MoE alcove surgery, `~60 MB` `inkling_skeleton.safetensors`
//! extraction & `< 0.2s` CPU surgery simulation, `10`-habitat Hippocratic preflight, and the
//! Two-Ticket `CaptureSpec ⋈ PatchEvalSpec` Lab execution bridge (`D1 & D2`).

mod manifest;
pub use manifest::CompileManifestArgs;

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use portia_compiler::inkling::vocab_isa::verify_exo_isa_in_bounds_with_limit;
use portia_compiler::inkling::{
    build_inkling_alcove_patch_plan, canonical_exo_isa_tokenizer_rewrite_specs,
    compile_inkling_from_d1_bundle, compile_inkling_full_stack_exo_manifest,
    compile_quiet_alcoves_from_d1_bundle, evaluate_conformal_diode_repo_cv_with_midpoints,
    extract_inkling_skeleton, install_verified_d1_generation_from_staging, load_hydrated_d1_bundle,
    resolve_d1_bundle_read_paths, simulate_surgery_from_skeleton_path, validate_d1_bundle_dir,
    verify_exo_isa_in_bounds, AlcoveHabitatPolicy, CompiledD1AlcoveBundleOutput, CompiledD1BundleOutput,
    ConformalRepoCvReport, D1AnchorRecord, D1BundleCompileOptions, DiodeTargets, FullStackSiteDisposition,
    Gate1SlotDiagnostics, HydratedInklingSkeleton, HydratedLabStatesBundle, InklingCheckpointConfig,
    InklingFullStackExoRecipe, InklingFullStackSiteObligation, SkeletonExtractionReceipt,
    SkeletonSimulationReport, SkeletonSurgerySpec, DEFAULT_CONFORMAL_ALPHA,
    DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS, INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE,
};
use portia_compiler::model_identity::{resolve_default_worker_python, INKLING_2_MINI_MODEL_ID};
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::{WireSiteCartridgeManifestJson, WireVocabChannelPatchJson};
use portia_core::coords::{LayerMap, LoopSiteCoord, VisitStepIndex};
use portia_core::exo::{
    CaptureSpecManifest, D1ExperimentArm, HippocraticPreflightReport, ParquetSafetensorsBundlePaths,
    PatchEvalArmWeights, PatchEvalSpecManifest, PatchEvalTargetSpec, INKLING_UNPADDED_VOCAB_SIZE,
};
use portia_core::{CartridgeBank, NonBaseCartridgeBank, RecurrentLoopTopology};
use portia_runtime::HttpBlobClient;
use safetensors_surgeon::inkling::{
    patch_inkling_tokenizer_dir, AlcoveRouterBiasGate, InklingDormantAlcoveSpec, RewrittenSpecialTokens,
    SpecialTokenRewriteSpec,
};
use safetensors_surgeon::{apply_checkpoint_patch, OutputStrategy, PatchReceipt};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static CLI_STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

fn sha256_file_hex(path: &Path) -> Result<String> {
    use std::io::Read as _;
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("failed opening {} for SHA-256", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

fn write_json_bytes_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write as _;
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let seq = CLI_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("manifest.json");
    let tmp = dest.with_file_name(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

/// Parse `--target-visit-step` into a bounds-checked [`VisitStepIndex`] (`< 48` on `Inkling-2-Mini`).
pub fn parse_inkling_visit_step(raw: &str) -> std::result::Result<VisitStepIndex, String> {
    let step: usize = raw
        .trim()
        .parse()
        .map_err(|e| format!("invalid --target-visit-step {raw:?}: {e}"))?;
    let total = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps();
    if step >= total {
        return Err(format!(
            "--target-visit-step {step} out of range for Inkling-2-Mini (expected 0..{total})"
        ));
    }
    Ok(VisitStepIndex::new(step))
}

/// Mutually-exclusive compilation input source (`--spec-json <FILE>` vs `--bundle-dir <DIR>`),
/// eliminating ad-hoc `(Option<PathBuf>, Option<PathBuf>)` branching across `patch-alcoves` and
/// `compile-manifest` (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InklingCompileInputSource {
    SpecJson(PathBuf),
    D1BundleDir(PathBuf),
}

impl InklingCompileInputSource {
    pub fn try_from_cli_flags(
        command_name: &str,
        spec_json: Option<PathBuf>,
        bundle_dir: Option<PathBuf>,
        allow_dir_as_spec_json: bool,
    ) -> Result<Self> {
        match (spec_json, bundle_dir) {
            (Some(_), Some(_)) => bail!(
                "conflicting `{command_name}` inputs: pass either `--spec-json <FILE>` or `--bundle-dir <DIR>`, not both"
            ),
            (None, None) => bail!(
                "`{command_name}` requires either `--spec-json <FILE>` or `--bundle-dir <DIR>`"
            ),
            (None, Some(dir)) => Ok(Self::D1BundleDir(dir)),
            (Some(path), None) if allow_dir_as_spec_json && path.is_dir() => {
                Ok(Self::D1BundleDir(path))
            }
            (Some(path), None) => Ok(Self::SpecJson(path)),
        }
    }
}

/// Mutually-exclusive lab execution backend (`--worker-url <HTTP>` vs `--checkpoint-dir <DIR>`),
/// rejecting both-present and both-missing combinations at the CLI boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InklingLabBackend {
    ResidentWorkerHttp { url: String },
    LocalCheckpoint { dir: PathBuf },
}

impl InklingLabBackend {
    pub fn try_from_cli(checkpoint_dir: Option<PathBuf>, worker_url: Option<String>) -> Result<Self> {
        let clean_url = worker_url.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        match (checkpoint_dir, clean_url) {
            (Some(_), Some(_)) => bail!(
                "conflicting Inkling lab backend flags: pass either `--checkpoint-dir <DIR>` or `--worker-url <URL>`, not both"
            ),
            (None, None) => bail!(
                "missing Inkling lab backend: pass either `--checkpoint-dir <DIR>` or `--worker-url <URL>`"
            ),
            (None, Some(url)) => {
                if !(url.starts_with("http://") || url.starts_with("https://")) {
                    bail!("--worker-url must start with http:// or https://, got {url:?}");
                }
                Ok(Self::ResidentWorkerHttp { url })
            }
            (Some(dir), None) => Ok(Self::LocalCheckpoint { dir }),
        }
    }
}

/// Explicit outcome of optional `14`-token `Exo` ISA `tokenizer.json` surgery during alcove patching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "rewritten_tokens", rename_all = "snake_case")]
pub enum TokenizerPatchOutcome {
    Skipped,
    Rewritten(RewrittenSpecialTokens),
}

impl TokenizerPatchOutcome {
    #[must_use]
    pub const fn rewritten_tokens(&self) -> Option<&RewrittenSpecialTokens> {
        match self {
            Self::Skipped => None,
            Self::Rewritten(tokens) => Some(tokens),
        }
    }
}

/// Named receipt returned by [`run_inkling_patch_alcoves`] (eliminating `(PatchReceipt, Option<...>)` tuples).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlcovePatchReceipt {
    pub patch: PatchReceipt,
    pub tokenizer: TokenizerPatchOutcome,
}

/// Named receipt returned by [`run_inkling_patch_alcoves_from_d1_bundle`].
#[derive(Debug, Clone)]
pub struct D1AlcovePatchReceipt {
    pub patch: AlcovePatchReceipt,
    pub compiled: CompiledD1AlcoveBundleOutput,
}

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
    /// Furnish dormant native MoE alcoves (`UPSTREAM_QUIET_ALCOVES` `L18..L22` + optional `CW-2` `L23` geodesic copy-head anti-tilt) and Modula-projected `vocab_patches` in-place (`tensor_byte_delta == 0`).
    #[command(name = "patch-alcoves")]
    PatchAlcoves {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        /// Serialized `InklingAlcoveCliSpec` JSON file (mutually exclusive with `--bundle-dir`).
        #[arg(long, required_unless_present = "bundle_dir", conflicts_with = "bundle_dir")]
        spec_json: Option<PathBuf>,
        /// Optional `D1` `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`) to compile `UPSTREAM_QUIET_ALCOVES` directly without hand-solved float arrays.
        #[arg(long, required_unless_present = "spec_json")]
        bundle_dir: Option<PathBuf>,
        /// Optional `inkling_skeleton.safetensors` path (auto-extracted from `--checkpoint-dir` when omitted with `--bundle-dir`).
        #[arg(long)]
        skeleton_safetensors: Option<PathBuf>,
        /// Also compile `CW-2` `1.5°–3.1°` `SO(d)` geodesic copy-head anti-tilt across `L23.self_attn.{sink_proj, o_proj.gate_proj}` when compiling from `--bundle-dir`.
        #[arg(long, default_value_t = false)]
        l23_geodesic_antitilt: bool,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = false)]
        copy_unmodified_shards: bool,
        /// Also rewrite the `14` `Exo` ISA special tokens inside `<out_dir>/tokenizer.json` when present.
        #[arg(long, default_value_t = false)]
        patch_exo_tokenizer: bool,
    },
    /// Compile a two-tier `Inkling-2-Mini` `WireSiteCartridgeManifestJson` from a serialized `InklingFullStackManifestSpec` JSON file or a `D1` `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`).
    #[command(name = "compile-manifest")]
    CompileManifest(CompileManifestArgs),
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
        #[arg(long, required_unless_present = "worker_url", conflicts_with = "worker_url")]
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
        #[arg(long, required_unless_present = "worker_url", conflicts_with = "worker_url")]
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
        #[arg(long, default_value_t = D1ExperimentArm::Stock)]
        arm: D1ExperimentArm,
        #[arg(long, default_value = "capture_v2_3")]
        run_id: String,
    },
    /// Ticket 2 (`PatchEvalSpec`): evaluate `stock` vs `sham` vs `patch` arms via `0`-hook `InMemorySafetensorsOverlayGuard` (`max|W_restored - W_orig| == 0.0`).
    #[command(name = "lab-eval-patch")]
    LabEvalPatch {
        #[arg(long, required_unless_present = "worker_url", conflicts_with = "worker_url")]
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
    pub neg_group_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub bg_group_ids: Option<Vec<usize>>,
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
    #[serde(default, with = "portia_core::coords::keyed_by_layer")]
    pub routers_by_layer: LayerMap<InklingLayerRouterSpec>,
}

/// Build the canonical `14` zero-resize `SpecialTokenRewriteSpec` entries for the `15`-token
/// `Exo` Parent-Hub ISA (`12` cloned `ExoChannel` opcodes + `2` cloned `ExoRoleEnvelope` tokens).
pub fn canonical_exo_isa_rewrite_specs() -> Result<Vec<SpecialTokenRewriteSpec>> {
    canonical_exo_isa_tokenizer_rewrite_specs().map_err(Into::into)
}

/// Execute `portia-cli inkling patch-alcoves` programmatically and return [`AlcovePatchReceipt`].
pub fn run_inkling_patch_alcoves(
    checkpoint_dir: &Path,
    spec_json: &Path,
    out_dir: &Path,
    copy_unmodified_shards: bool,
    patch_exo_tokenizer: bool,
) -> Result<AlcovePatchReceipt> {
    verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
    let raw_spec = std::fs::read_to_string(spec_json)
        .with_context(|| format!("failed reading {}", spec_json.display()))?;
    let spec: InklingAlcoveCliSpec = serde_json::from_str(&raw_spec)
        .with_context(|| format!("invalid InklingAlcoveCliSpec JSON in {}", spec_json.display()))?;

    let hidden_size = match spec.hidden_size {
        Some(d) => d,
        None => {
            InklingCheckpointConfig::from_checkpoint_dir(checkpoint_dir)
                .context("failed resolving hidden_size from checkpoint config.json")?
                .hidden_size
        }
    };

    let mut alcove_plan = build_inkling_alcove_patch_plan(hidden_size, spec.alcoves, &spec.vocab_patches)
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
    let patch = apply_checkpoint_patch(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed")?;

    let tokenizer = if patch_exo_tokenizer {
        let specs = canonical_exo_isa_rewrite_specs()?;
        let rewritten = patch_inkling_tokenizer_dir(out_dir, out_dir, &specs)
            .context("patch_inkling_tokenizer_dir on exported checkpoint failed")?;
        TokenizerPatchOutcome::Rewritten(rewritten)
    } else {
        TokenizerPatchOutcome::Skipped
    };

    Ok(AlcovePatchReceipt { patch, tokenizer })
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
    let root: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("invalid JSON in {}", spec_json.display()))?;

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
        let manifest = WireSiteCartridgeManifestJson::from_json_str(&raw)
            .with_context(|| format!("invalid WireSiteCartridgeManifestJson in {}", spec_json.display()))?;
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
    extract_inkling_skeleton(checkpoint_dir, out_safetensors).context("extract_inkling_skeleton failed")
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

mod local_lab;
use local_lab::invoke_inkling_lab_python;
pub use local_lab::{
    build_local_lab_capture_py_args, run_inkling_compile_d1_bundle, run_inkling_patch_alcoves_from_d1_bundle,
    verify_bundle_files_exist,
};
mod remote_lab;
pub use remote_lab::{run_remote_hippocratic_preflight, run_remote_lab_capture, run_remote_lab_eval_patch};
mod dispatch;
pub use dispatch::inkling_subcommand;
