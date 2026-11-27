//! `portia-cli inkling` subcommands driving pure-Rust `Inkling-2-Mini` ISA verification,
//! zero-resize special-token `tokenizer.json` patching, two-tier `WireSiteCartridgeManifestJson`
//! compilation, zero-widening native MoE alcove surgery, `~60 MB` `inkling_skeleton.safetensors`
//! extraction & `< 0.2s` CPU surgery simulation, `10`-habitat Hippocratic preflight, and the
//! Two-Ticket `CaptureSpec ⋈ PatchEvalSpec` Lab execution bridge (`D1 & D2`).

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use portia_compiler::inkling::vocab_isa::verify_exo_isa_in_bounds_with_limit;
use portia_compiler::inkling::{
    build_inkling_alcove_patch_plan, canonical_exo_isa_tokenizer_rewrite_specs,
    compile_inkling_from_d1_bundle, compile_inkling_full_stack_exo_manifest,
    compile_quiet_alcoves_from_d1_bundle, evaluate_conformal_diode_repo_cv_with_midpoints,
    extract_inkling_skeleton, install_verified_d1_generation_from_staging, load_hydrated_d1_bundle,
    resolve_d1_bundle_read_paths, simulate_surgery_from_skeleton_path, validate_d1_bundle_dir,
    verify_exo_isa_in_bounds, AlcoveHabitatPolicy, CompiledD1AlcoveBundleOutput,
    CompiledD1BundleOutput, ConformalRepoCvReport, D1AnchorRecord, D1BundleCompileOptions,
    DiodeTargets, FullStackSiteDisposition, Gate1SlotDiagnostics, HydratedInklingSkeleton,
    HydratedLabStatesBundle, InklingCheckpointConfig, InklingFullStackExoRecipe,
    InklingFullStackSiteObligation, SkeletonExtractionReceipt, SkeletonSimulationReport,
    SkeletonSurgerySpec, DEFAULT_CONFORMAL_ALPHA, DEFAULT_HIPPOCRATIC_KL_H_BUDGET_NATS,
    INKLING_HIDDEN_SIZE, INKLING_MOE_INTERMEDIATE_SIZE,
};
use portia_compiler::model_identity::{resolve_default_worker_python, INKLING_2_MINI_MODEL_ID};
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::{WireSiteCartridgeManifestJson, WireVocabChannelPatchJson};
use portia_core::coords::{LayerMap, LoopSiteCoord, VisitStepIndex};
use portia_core::exo::{
    CaptureSpecManifest, D1ExperimentArm, HippocraticPreflightReport,
    ParquetSafetensorsBundlePaths, PatchEvalArmWeights, PatchEvalSpecManifest,
    PatchEvalTargetSpec, INKLING_UNPADDED_VOCAB_SIZE,
};
use portia_core::{CartridgeBank, NonBaseCartridgeBank, RecurrentLoopTopology};
use portia_runtime::HttpBlobClient;
use safetensors_surgeon::inkling::{
    patch_inkling_tokenizer_dir, AlcoveRouterBiasGate, InklingDormantAlcoveSpec,
    RewrittenSpecialTokens, SpecialTokenRewriteSpec,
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
    pub fn try_from_cli(
        checkpoint_dir: Option<PathBuf>,
        worker_url: Option<String>,
    ) -> Result<Self> {
        let clean_url = worker_url
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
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
    CompileManifest {
        /// Serialized `InklingFullStackManifestSpec` JSON file (or a `lab-capture` bundle directory; mutually exclusive with `--bundle-dir`).
        #[arg(long, required_unless_present = "bundle_dir", conflicts_with = "bundle_dir")]
        spec_json: Option<PathBuf>,
        /// Optional `lab-capture` bundle directory (`anchors.parquet` + `states.safetensors`) compiled directly via `compile_inkling_from_d1_bundle`.
        #[arg(long, required_unless_present = "spec_json")]
        bundle_dir: Option<PathBuf>,
        /// Optional `inkling_skeleton.safetensors` path used for `ShortConv`, causal `BlockAttnRes` reader nullspace, `TopKRouter` competition, and `15`-token `vocab_patches`.
        #[arg(long)]
        skeleton_safetensors: Option<PathBuf>,
        /// Target sidecar bank wire key when compiling from a `lab-capture` bundle (defaults to `OrientTrunk`; `Base` rejected at CLI door).
        #[arg(long, default_value = "OrientTrunk")]
        target_bank: NonBaseCartridgeBank,
        /// Optional target `visit_step` (`0..48`) when compiling from a `lab-capture` bundle (defaults to `47` / `L23` when present).
        #[arg(long, value_parser = parse_inkling_visit_step)]
        target_visit_step: Option<VisitStepIndex>,
        /// Skip compiling `15`-token `Exo` `vocab_patches` when compiling from a `D1` bundle.
        #[arg(long, default_value_t = false)]
        no_vocab_isa: bool,
        /// Also compile `ExoRole:*` stance obligations when multiple role stances appear in a `D1` bundle.
        #[arg(long, default_value_t = false)]
        compile_role_obligations: bool,
        /// Explicit smoke-only override permitting unverified/failed Gate-1 Leave-Repo-Out conformal checks (`M-2`).
        #[arg(long, default_value_t = false)]
        allow_unverified_gate1: bool,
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

/// Build the `python -m inkling_lab capture` CLI argv for local `--checkpoint-dir` execution,
/// forwarding `--cartridge-json <PATH>` whenever supplied.
#[must_use]
pub fn build_local_lab_capture_py_args(
    checkpoint_dir: &Path,
    spec_json: &Path,
    target_out: &Path,
    arm: D1ExperimentArm,
    run_id: &str,
    cartridge_json: Option<&Path>,
) -> Vec<String> {
    let mut py_args = vec![
        "capture".to_string(),
        "--checkpoint-dir".to_string(),
        checkpoint_dir.display().to_string(),
        "--spec".to_string(),
        spec_json.display().to_string(),
        "--out-dir".to_string(),
        target_out.display().to_string(),
        "--arm".to_string(),
        arm.as_str().to_string(),
        "--run-id".to_string(),
        run_id.to_string(),
    ];
    if let Some(cart_path) = cartridge_json {
        py_args.push("--cartridge-json".to_string());
        py_args.push(cart_path.display().to_string());
    }
    py_args
}

fn inspect_d1_bundle_and_mmap_states(
    bundle_dir: &Path,
) -> Result<(Vec<D1AnchorRecord>, HydratedLabStatesBundle, String)> {
    let report = validate_d1_bundle_dir(bundle_dir)
        .with_context(|| format!("failed validating D1 bundle {}", bundle_dir.display()))?;
    let mut comp_hasher = Sha256::new();
    if let Some(ref mf) = report.manifest {
        for (k, v) in &mf.files {
            comp_hasher.update(k.as_bytes());
            comp_hasher.update(b":");
            comp_hasher.update(v.as_bytes());
            comp_hasher.update(b"\n");
        }
    } else {
        for (name, p) in [
            (
                ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
                &report.paths.anchors_parquet,
            ),
            (
                ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
                &report.paths.attn_spans_parquet,
            ),
            (
                ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
                &report.paths.expert_fires_parquet,
            ),
            (
                ParquetSafetensorsBundlePaths::STATES_FILENAME,
                &report.paths.states_safetensors,
            ),
        ] {
            let sha = sha256_file_hex(p)?;
            comp_hasher.update(name.as_bytes());
            comp_hasher.update(b":");
            comp_hasher.update(sha.as_bytes());
            comp_hasher.update(b"\n");
        }
    }
    let capture_sha256 = hex::encode(comp_hasher.finalize());
    let (anchors, states) = load_hydrated_d1_bundle(bundle_dir)
        .with_context(|| format!("failed loading D1 bundle {}", bundle_dir.display()))?;
    if anchors.len() < 2 {
        bail!(
            "lab-capture bundle {} must contain at least 2 anchor rows for calibration (found {})",
            bundle_dir.display(),
            anchors.len()
        );
    }
    Ok((anchors, states, capture_sha256))
}

/// Compile a `D1` `lab-capture` bundle (`anchors.parquet` + `states.safetensors`) directly in pure Rust
/// via [`compile_inkling_from_d1_bundle`] (`0` `1e-3 * (mean_pos - mean_neg)` cutout, `0` JSON float ferry).
pub fn run_inkling_compile_d1_bundle(
    bundle_dir: &Path,
    skeleton_safetensors: Option<&Path>,
    target_bank: NonBaseCartridgeBank,
    target_visit_step: Option<VisitStepIndex>,
    compile_vocab_isa: bool,
    compile_role_obligations: bool,
    allow_unverified_gate1: bool,
) -> Result<CompiledD1BundleOutput> {
    let total_steps = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps();
    if let Some(step) = target_visit_step {
        if step.get() >= total_steps {
            bail!(
                "--target-visit-step {} out of range for Inkling-2-Mini (expected 0..{total_steps})",
                step.get()
            );
        }
    }
    let (anchors, states, capture_sha256) = inspect_d1_bundle_and_mmap_states(bundle_dir)?;
    let skeleton = match skeleton_safetensors {
        Some(skel_path) => Some(
            HydratedInklingSkeleton::from_safetensors_path(skel_path)
                .with_context(|| format!("failed loading skeleton {}", skel_path.display()))?,
        ),
        None => None,
    };
    let opts = D1BundleCompileOptions {
        target_bank: target_bank.as_cartridge_bank(),
        target_visit_step: target_visit_step.map(VisitStepIndex::get),
        compile_vocab_isa,
        compile_role_obligations,
        allow_unverified_gate1,
        capture_sha256: Some(capture_sha256),
        ..D1BundleCompileOptions::default()
    };
    compile_inkling_from_d1_bundle(&anchors, &states, skeleton.as_ref(), &opts)
        .with_context(|| format!("compile_inkling_from_d1_bundle failed on {}", bundle_dir.display()))
}

/// Compile zero-widening `UPSTREAM_QUIET_ALCOVES` (+ optional `CW-2` `L23` geodesic copy-head anti-tilt)
/// directly from a `D1` `lab-capture` bundle and stream-patch `checkpoint_dir -> out_dir` (`tensor_byte_delta == 0`).
pub fn run_inkling_patch_alcoves_from_d1_bundle(
    checkpoint_dir: &Path,
    bundle_dir: &Path,
    skeleton_safetensors: Option<&Path>,
    l23_geodesic_antitilt: bool,
    out_dir: &Path,
    copy_unmodified_shards: bool,
    patch_exo_tokenizer: bool,
) -> Result<D1AlcovePatchReceipt> {
    verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
    let (anchors, states, _capture_sha256) = inspect_d1_bundle_and_mmap_states(bundle_dir)?;

    let skeleton = if let Some(skel_path) = skeleton_safetensors {
        HydratedInklingSkeleton::from_safetensors_path(skel_path)
            .with_context(|| format!("failed loading skeleton {}", skel_path.display()))?
    } else {
        let tmp_path = std::env::temp_dir().join(format!(
            "portia_cli_alcove_skel_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let ext_res = extract_inkling_skeleton(checkpoint_dir, &tmp_path);
        let hyd_res = ext_res
            .and_then(|_| HydratedInklingSkeleton::from_safetensors_path(&tmp_path));
        let _ = std::fs::remove_file(&tmp_path);
        hyd_res.with_context(|| {
            format!(
                "failed auto-extracting skeleton from checkpoint {}",
                checkpoint_dir.display()
            )
        })?
    };

    let mut compiled = compile_quiet_alcoves_from_d1_bundle(
        &anchors,
        &states,
        &skeleton,
        None,
        l23_geodesic_antitilt,
        AlcoveHabitatPolicy::UpstreamQuietOnly,
    )
    .with_context(|| {
        format!(
            "compile_quiet_alcoves_from_d1_bundle failed on {}",
            bundle_dir.display()
        )
    })?;
    for audit in &compiled.layer_audits {
        if !audit.law7_passed {
            bail!(
                "Law-7 biorthogonal alcove audit failed closed on layer {} for {}",
                audit.layer_index.get(),
                bundle_dir.display()
            );
        }
    }
    compiled.plan.output_strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };

    let patch_plan = compiled
        .plan
        .clone()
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

    Ok(D1AlcovePatchReceipt {
        patch: AlcovePatchReceipt { patch, tokenizer },
        compiled,
    })
}

pub fn verify_bundle_files_exist(bundle_dir: &Path) -> Result<ParquetSafetensorsBundlePaths> {
    let paths = resolve_d1_bundle_read_paths(bundle_dir);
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

struct StagingCleanupGuard(PathBuf);

impl Drop for StagingCleanupGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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

    let seq = CLI_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_dir = target_out.join(format!(
        ".staging_download_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&staging_dir);
    std::fs::create_dir_all(&staging_dir)
        .with_context(|| format!("failed creating download staging dir {}", staging_dir.display()))?;
    let _cleanup = StagingCleanupGuard(staging_dir.clone());

    let staged_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&staging_dir);
    let mut expected_digests = BTreeMap::new();
    for (file_key, snake_key, dst_path) in [
        (
            ParquetSafetensorsBundlePaths::ANCHORS_FILENAME,
            "anchors_parquet",
            &staged_paths.anchors_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
            "expert_fires_parquet",
            &staged_paths.expert_fires_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME,
            "attn_spans_parquet",
            &staged_paths.attn_spans_parquet,
        ),
        (
            ParquetSafetensorsBundlePaths::STATES_FILENAME,
            "states_safetensors",
            &staged_paths.states_safetensors,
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
            .download_blob_to_path(sha, dst_path, false)
            .with_context(|| {
                format!(
                    "failed downloading `{file_key}` blob {sha} into {}",
                    dst_path.display()
                )
            })?;
        expected_digests.insert(file_key.to_string(), sha.trim().to_ascii_lowercase());
    }

    install_verified_d1_generation_from_staging(&staging_dir, target_out, Some(&expected_digests))
        .with_context(|| {
            format!(
                "failed installing verified D1 generation into {}",
                target_out.display()
            )
        })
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
    arm: D1ExperimentArm,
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
        "arm": arm.as_str(),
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
            bundle_dir,
            skeleton_safetensors,
            l23_geodesic_antitilt,
            out_dir,
            copy_unmodified_shards,
            patch_exo_tokenizer,
        } => {
            let input_source = InklingCompileInputSource::try_from_cli_flags(
                "patch-alcoves",
                spec_json,
                bundle_dir,
                false,
            )?;
            match input_source {
                InklingCompileInputSource::SpecJson(s_path) => {
                    let outcome = run_inkling_patch_alcoves(
                        &checkpoint_dir,
                        &s_path,
                        &out_dir,
                        copy_unmodified_shards,
                        patch_exo_tokenizer,
                    )?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "ok": true,
                            "out_dir": out_dir,
                            "patch_receipt": outcome.patch,
                            "rewritten_tokens": outcome.tokenizer.rewritten_tokens(),
                        }))?
                    );
                }
                InklingCompileInputSource::D1BundleDir(b_dir) => {
                    let outcome = run_inkling_patch_alcoves_from_d1_bundle(
                        &checkpoint_dir,
                        &b_dir,
                        skeleton_safetensors.as_deref(),
                        l23_geodesic_antitilt,
                        &out_dir,
                        copy_unmodified_shards,
                        patch_exo_tokenizer,
                    )?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "ok": true,
                            "out_dir": out_dir,
                            "patch_receipt": outcome.patch.patch,
                            "rewritten_tokens": outcome.patch.tokenizer.rewritten_tokens(),
                            "layer_audits": outcome.compiled.layer_audits,
                            "l23_antitilt_receipt": outcome.compiled.l23_antitilt_receipt,
                            "readout_certificate": outcome.compiled.readout_certificate,
                            "skeleton_simulation_passed": outcome.compiled.skeleton_simulation.passed,
                        }))?
                    );
                }
            }
            Ok(())
        }
        InklingSubcommand::CompileManifest {
            spec_json,
            bundle_dir,
            skeleton_safetensors,
            target_bank,
            target_visit_step,
            no_vocab_isa,
            compile_role_obligations,
            allow_unverified_gate1,
            out_json,
        } => {
            verify_exo_isa_in_bounds().context("Exo ISA bounds verification failed")?;
            let input_source = InklingCompileInputSource::try_from_cli_flags(
                "compile-manifest",
                spec_json,
                bundle_dir,
                true,
            )?;

            match input_source {
                InklingCompileInputSource::D1BundleDir(bdir) => {
                    let d1_out = run_inkling_compile_d1_bundle(
                        &bdir,
                        skeleton_safetensors.as_deref(),
                        target_bank,
                        target_visit_step,
                        !no_vocab_isa,
                        compile_role_obligations,
                        allow_unverified_gate1,
                    )?;
                    if !allow_unverified_gate1
                        && (!d1_out.gate1_certified
                            || d1_out.conformal_reports.is_empty()
                            || d1_out.conformal_failed_count > 0
                            || d1_out.conformal_passed_count < d1_out.slot_bundles.len()
                            || d1_out.deployed_slots_failed_count > 0)
                    {
                        bail!(
                            "Gate-1 certification failed closed on {} (conformal_passed={}, conformal_failed={}, deployed_slots_failed={}, obligations={}, readout_measured={}); pass --allow-unverified-gate1 only for smoke tests",
                            bdir.display(),
                            d1_out.conformal_passed_count,
                            d1_out.conformal_failed_count,
                            d1_out.deployed_slots_failed_count,
                            d1_out.slot_bundles.len(),
                            d1_out.readout_certificate.is_measured_final_reader()
                        );
                    }
                    let manifest_json = serde_json::to_string_pretty(&d1_out.manifest)?;
                    let manifest_bytes = format!("{manifest_json}\n").into_bytes();
                    let manifest_sha256 = hex::encode(Sha256::digest(&manifest_bytes));
                    write_json_bytes_atomic(&out_json, &manifest_bytes)?;
                    let capture_sha256 = d1_out
                        .manifest
                        .header
                        .as_ref()
                        .and_then(|h| h.capture_sha256.clone());
                    let emitted_slot_diagnostics: BTreeMap<String, Gate1SlotDiagnostics> = d1_out
                        .slot_bundles
                        .iter()
                        .map(|(k, b)| (k.clone(), b.diagnostics.clone()))
                        .collect();
                    let bank_keys: Vec<String> = d1_out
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
                            "manifest_sha256": manifest_sha256,
                            "certified_manifest_sha256": d1_out.gate1_certified.then_some(manifest_sha256),
                            "capture_sha256": capture_sha256,
                            "gate1_certified": d1_out.gate1_certified,
                            "readout_certificate": d1_out.readout_certificate,
                            "widened_slots": d1_out.manifest.widened_slots,
                            "banks": bank_keys,
                            "vocab_patches_count": d1_out.manifest.vocab_patches.len(),
                            "obligations_compiled": d1_out.slot_bundles.len(),
                            "k_div_pairs_distilled": d1_out.k_div_pairs_distilled,
                            "channel_separability": d1_out.channel_separability,
                            "vocab_isa_lgo_cv": d1_out.vocab_isa_lgo_cv,
                            "conformal_obligations_verified": d1_out.conformal_passed_count,
                            "conformal_passed_count": d1_out.conformal_passed_count,
                            "conformal_failed_count": d1_out.conformal_failed_count,
                            "deployed_slots_passed_count": d1_out.deployed_slots_passed_count,
                            "deployed_slots_failed_count": d1_out.deployed_slots_failed_count,
                            "emitted_slot_diagnostics": emitted_slot_diagnostics,
                            "conformal_reports": d1_out.conformal_reports,
                            "skeleton_simulation_passed": d1_out.skeleton_simulation.as_ref().map(|s| s.passed),
                        }))?
                    );
                    Ok(())
                }
                InklingCompileInputSource::SpecJson(s_path) => {
                    let raw = std::fs::read_to_string(&s_path)
                        .with_context(|| format!("failed reading {}", s_path.display()))?;
                    let spec_sha256 = hex::encode(Sha256::digest(raw.as_bytes()));
                    let spec: InklingFullStackManifestSpec =
                        serde_json::from_str(&raw).with_context(|| {
                            format!(
                                "invalid InklingFullStackManifestSpec JSON in {}",
                                s_path.display()
                            )
                        })?;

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
                            neg_group_ids: ob.neg_group_ids,
                            bg_group_ids: ob.bg_group_ids,
                            pair_midpoints,
                            readout_w_down: ob.readout_w_down,
                            dynamic_outlier_k: ob.dynamic_outlier_k,
                            post_conv_calibrated: ob.post_conv_calibrated,
                        });
                    }

                    let max_layers =
                        RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_physical_layers();
                    let mut routers_map: BTreeMap<usize, (StateMatrix, Vec<f64>)> = BTreeMap::new();
                    for (layer_idx, r_spec) in spec.routers_by_layer {
                        if layer_idx.get() >= max_layers {
                            bail!(
                                "routers_by_layer layer {} out of range 0..{max_layers}",
                                layer_idx.get()
                            );
                        }
                        let rw = StateMatrix::from_rows(
                            "inkling_cli::router_weight",
                            &r_spec.router_weight_rows,
                        )?;
                        routers_map.insert(layer_idx.get(), (rw, r_spec.router_bias));
                    }

                    let mut recipe = InklingFullStackExoRecipe::new(
                        spec.hidden_size,
                        spec.moe_intermediate_size,
                        obligations,
                    );
                    recipe.model_id = spec.model_id;
                    recipe.capture_sha256 = Some(spec_sha256.clone());
                    recipe.allow_unverified_gate1 = allow_unverified_gate1;

                    let routers_ref = (!routers_map.is_empty()).then_some(&routers_map);
                    let compiled = compile_inkling_full_stack_exo_manifest(
                        &recipe,
                        spec.vocab_patches,
                        routers_ref,
                    )
                    .with_context(|| {
                        if !allow_unverified_gate1 {
                            "compile_inkling_full_stack_exo_manifest failed Gate-1 / deployed-slot certification (pass --allow-unverified-gate1 only for smoke tests)"
                        } else {
                            "compile_inkling_full_stack_exo_manifest failed"
                        }
                    })?;

                    let mut conformal_reports: BTreeMap<String, ConformalRepoCvReport> =
                        BTreeMap::new();
                    for ob in &recipe.obligations {
                        if let (Some(ref p_repos), Some(ref n_repos), Some(ref b_repos)) =
                            (&ob.pos_group_ids, &ob.neg_group_ids, &ob.bg_group_ids)
                        {
                            let (xn_cv, n_repos_cv) = if let (Some(_), Some(ref x_other)) = (
                                ob.disposition.pass_filter(ob.site),
                                &ob.x_pos_other_passes,
                            ) {
                                if !p_repos.is_empty()
                                    && x_other.nrows().is_multiple_of(p_repos.len())
                                {
                                    let merged_xn = StateMatrix::vstack(
                                        "inkling_cli::xn_with_other_passes",
                                        &[&ob.x_neg, x_other],
                                    )?;
                                    let mut merged_nr = n_repos.clone();
                                    for _ in 0..(x_other.nrows() / p_repos.len()) {
                                        merged_nr.extend_from_slice(p_repos);
                                    }
                                    (merged_xn, merged_nr)
                                } else {
                                    (ob.x_neg.clone(), n_repos.clone())
                                }
                            } else {
                                (ob.x_neg.clone(), n_repos.clone())
                            };

                            let mut all_repos: Vec<usize> = p_repos
                                .iter()
                                .chain(n_repos_cv.iter())
                                .chain(b_repos.iter())
                                .copied()
                                .collect();
                            all_repos.sort_unstable();
                            all_repos.dedup();
                            let can_cv = all_repos.len() >= 2
                                && p_repos.len() == ob.x_pos.nrows()
                                && n_repos_cv.len() == xn_cv.nrows()
                                && b_repos.len() == ob.x_bg.nrows()
                                && all_repos.iter().all(|&r| {
                                    p_repos.iter().any(|&p| p != r)
                                        && n_repos_cv.iter().any(|&n| n != r)
                                        && b_repos.iter().any(|&b| b != r)
                                });
                            let bg_aliased = (0..ob.x_bg.nrows()).any(|bi| {
                                let bv = ob.x_bg.row(bi);
                                (0..ob.x_pos.nrows()).any(|pi| {
                                    ob.x_pos
                                        .row(pi)
                                        .iter()
                                        .zip(bv)
                                        .all(|(a, b)| (a - b).abs() <= 1e-9)
                                }) || (0..xn_cv.nrows()).any(|ni| {
                                    xn_cv
                                        .row(ni)
                                        .iter()
                                        .zip(bv)
                                        .all(|(a, b)| (a - b).abs() <= 1e-9)
                                })
                            });
                            if can_cv && !bg_aliased {
                                let pm_opt = ob
                                    .pair_midpoints
                                    .as_ref()
                                    .filter(|pm| pm.nrows() == p_repos.len() && p_repos == n_repos);
                                let pm_repos_opt = pm_opt.map(|_| p_repos.as_slice());
                                let rep = evaluate_conformal_diode_repo_cv_with_midpoints(
                                    &ob.x_pos,
                                    p_repos,
                                    &xn_cv,
                                    &n_repos_cv,
                                    &ob.x_bg,
                                    b_repos,
                                    pm_opt,
                                    pm_repos_opt,
                                    &ob.diode,
                                    DEFAULT_CONFORMAL_ALPHA,
                                )?;
                                conformal_reports.insert(ob.obligation_id.clone(), rep);
                            }
                        }
                    }

                    let conformal_passed_count = conformal_reports
                        .values()
                        .filter(|r| r.gate1_conformal_passed)
                        .count();
                    let conformal_failed_count = compiled
                        .slot_bundles
                        .len()
                        .saturating_sub(conformal_passed_count);
                    let deployed_slots_passed_count = compiled
                        .slot_bundles
                        .values()
                        .filter(|b| b.diagnostics.deployed_slot_passed && b.diagnostics.gate1_passed)
                        .count();
                    let deployed_slots_failed_count = compiled
                        .slot_bundles
                        .len()
                        .saturating_sub(deployed_slots_passed_count);

                    if !allow_unverified_gate1
                        && (conformal_reports.is_empty()
                            || conformal_failed_count > 0
                            || conformal_passed_count < compiled.slot_bundles.len()
                            || deployed_slots_failed_count > 0)
                    {
                        bail!(
                            "Gate-1 conformal & deployed-slot verification failed closed on {} (conformal_passed={}, conformal_failed={}, deployed_slots_failed={}, obligations={}); pass --allow-unverified-gate1 only for smoke tests",
                            s_path.display(),
                            conformal_passed_count,
                            conformal_failed_count,
                            deployed_slots_failed_count,
                            compiled.slot_bundles.len()
                        );
                    }

                    let manifest_json = serde_json::to_string_pretty(&compiled.manifest)?;
                    let manifest_bytes = format!("{manifest_json}\n").into_bytes();
                    let manifest_sha256 = hex::encode(Sha256::digest(&manifest_bytes));
                    write_json_bytes_atomic(&out_json, &manifest_bytes)?;

                    let gate1_certified = !allow_unverified_gate1
                        && conformal_failed_count == 0
                        && conformal_passed_count == compiled.slot_bundles.len()
                        && deployed_slots_failed_count == 0;
                    let emitted_slot_diagnostics: BTreeMap<String, Gate1SlotDiagnostics> = compiled
                        .slot_bundles
                        .iter()
                        .map(|(k, b)| (k.clone(), b.diagnostics.clone()))
                        .collect();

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
                            "manifest_sha256": manifest_sha256,
                            "certified_manifest_sha256": gate1_certified.then_some(manifest_sha256),
                            "capture_sha256": spec_sha256,
                            "gate1_certified": gate1_certified,
                            "widened_slots": compiled.manifest.widened_slots,
                            "banks": bank_keys,
                            "vocab_patches_count": compiled.manifest.vocab_patches.len(),
                            "obligations_compiled": compiled.slot_bundles.len(),
                            "conformal_obligations_verified": conformal_passed_count,
                            "conformal_passed_count": conformal_passed_count,
                            "conformal_failed_count": conformal_failed_count,
                            "deployed_slots_passed_count": deployed_slots_passed_count,
                            "deployed_slots_failed_count": deployed_slots_failed_count,
                            "emitted_slot_diagnostics": emitted_slot_diagnostics,
                            "conformal_reports": conformal_reports,
                        }))?
                    );
                    Ok(())
                }
            }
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
            let backend = InklingLabBackend::try_from_cli(checkpoint_dir, worker_url)?;
            let report = match backend {
                InklingLabBackend::ResidentWorkerHttp { url } => {
                    if patched_checkpoint_dir.is_some() {
                        bail!("`--patched-checkpoint-dir` cannot be combined with `--worker-url`; pass `--patch-safetensors` or `--cartridge-json` instead");
                    }
                    run_remote_hippocratic_preflight(
                        &url,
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
                }
                InklingLabBackend::LocalCheckpoint { dir: ckpt } => {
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
                }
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
        } => match InklingLabBackend::try_from_cli(checkpoint_dir, worker_url)? {
            InklingLabBackend::ResidentWorkerHttp { url } => {
                let (bundle_paths, worker_receipt) = run_remote_lab_capture(
                    &url,
                    &spec_json,
                    cartridge_json.as_deref(),
                    out_dir,
                    arm,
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
                Ok(())
            }
            InklingLabBackend::LocalCheckpoint { dir: ckpt } => {
                let raw_spec = std::fs::read_to_string(&spec_json)
                    .with_context(|| format!("failed reading {}", spec_json.display()))?;
                let parsed_spec: CaptureSpecManifest = serde_json::from_str(&raw_spec)
                    .with_context(|| {
                        format!(
                            "invalid CaptureSpecManifest JSON in {}",
                            spec_json.display()
                        )
                    })?;
                let target_out = out_dir.unwrap_or_else(|| parsed_spec.out_dir.clone());

                let py_args = build_local_lab_capture_py_args(
                    &ckpt,
                    &spec_json,
                    &target_out,
                    arm,
                    &run_id,
                    cartridge_json.as_deref(),
                );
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
        },
        InklingSubcommand::LabEvalPatch {
            checkpoint_dir,
            worker_url,
            spec_json,
            out_dir,
            run_id,
        } => match InklingLabBackend::try_from_cli(checkpoint_dir, worker_url)? {
            InklingLabBackend::ResidentWorkerHttp { url } => {
                let remote_report = run_remote_lab_eval_patch(&url, &spec_json, out_dir, &run_id)?;
                println!("{}", serde_json::to_string_pretty(&remote_report)?);
                Ok(())
            }
            InklingLabBackend::LocalCheckpoint { dir: ckpt } => {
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
                let py_json: serde_json::Value = serde_json::from_str(&stdout)
                    .context("invalid JSON emitted by inkling_lab eval-patch")?;
                println!("{}", serde_json::to_string_pretty(&py_json)?);
                Ok(())
            }
        },
    }
}
