//! `portia-lab wsm` subcommands for unbounded single-PID per-epoch category streaming,
//! continuation-only `0.6B` onset-cue & live-worker `bf16` gates, and sealed untouched WSM
//! scorer execution (`lab_cli::wsm_cli`, `Brick 2B6` / `2C5`).

use crate::lab_cli::write_json_atomic_persist;
use crate::nursery_cmd::category::stream_epochs::{LiveTwinEpochExecutor, TwinSideTokenIds};
use crate::nursery_cmd::category::{
    run_unbounded_category_epoch_stream, EpochStreamConfig, IndependentAuthorRenderer,
};
use crate::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes,
    run_live_worker_bf16_silence_gate_with_model_and_options, Bf16SilenceGateThresholds,
    MIN_LIVE_BF16_SILENCE_PREFIXES,
};
use crate::wsm_cmd::cue_falsifier::{CueFalsifierReport, PairedTwoByTwoTable};
use crate::wsm_cmd::custody_preflight::{parse_wsm_eval_row_kind, parse_wsm_suite_kind};
use crate::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig as RunnerCustodyEvalConfig, HashedCustodyItemVerdict,
};
use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use half::bf16;
use portia_compiler::cartridge_compile::category_v2::{
    CategorySlotObligationSpec, CategoryV2CompileInputSpec,
};
use portia_compiler::cartridge_compile::MountTarget;
use portia_compiler::discovery::sibling_cov::{SiblingObservationSplit, SiblingPairObservation};
use portia_compiler::ir::lowered_plan::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
    LoweredCircuitPlan, PlanTopologyWitness, StaticPlacementMode, CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
use portia_compiler::model_identity::{
    compute_snapshot_compatibility_key, resolve_model_family, WorkerLaunchOptions,
};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_compiler::{
    load_exact_safetensor_f64, read_activation_sidecar, resolve_checkpoint_layout,
    write_f64_row_matrices_sidecar, Qwen35CheckpointConfig,
};
use portia_core::bpe::QWEN3_IM_START;
use portia_core::relay::protocol::sibling_deflation::{
    partition_qwen_sibling_tokens, BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
    InspectBf16ForwardRequest, LayerHookPoint, QwenDeflatedSiblingsRequest, QwenDeflationArm,
    QwenInterventionSiteSpec, QwenSiblingTurnSpec, SiblingDivergenceVerdict,
    SiblingPairVerdictKind,
};
use portia_core::relay::QwenStopReason;
use portia_core::{
    CartridgeBank, ComputeDtype, LayerIndex, LotlNormalizedWireChunk, MountPolicy, PenOwner,
};
use portia_exo::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_nursery::category::{
    export_calibration_fit_bank, generate_discourse_twin_pair, generate_reduction_twin_pair,
    grade_continuation_after_cue, synthesize_reference_discourse_observation,
    synthesize_reference_reduction_observation, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryScenarioBankJson, CategoryWorldSpec, ChoiceTape, ContentFailureKind,
    ContentVerdict, DiscourseTwinRecipe, ExpectedRoute, LatentRootId, ModelObservation,
    ObservedRoute, ObservedStopReason, PrimaryCategoryRenderer, ReductionTwinRecipe,
    RenderedTwinPrompts, RouteVerdict, Scoreability, StandardCategoryGrader, ToolCreditPolicy,
    TwinOutcomeClass, TwinPair, TwinPairVerdict, TwinTargetSide, WorldRenderer,
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{
    is_unpatched_base_or_stock_sentinel, StdioQwenWorkerClient, WorkerRequest, WorkerResponse,
    WorkerTransport,
};
use safetensors::tensor::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Subcommand, Debug, Clone)]
pub enum WsmSubcommand {
    /// Stream lazy `Category I / II` twins with single-PID `--watch-cartridge` hot-reload into `epochs/epoch_NNNN_<sha8>/`.
    Stream {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        watch_cartridge: Option<PathBuf>,
        #[arg(long)]
        max_items: Option<usize>,
        #[arg(long, default_value_t = false)]
        independent_renderer: bool,
        /// Evaluation partition (`dev` -> `InternalDev`, `fresh` -> `InternalFresh`; defaults to `dev` even with `--independent-renderer`).
        #[arg(long, default_value = "dev")]
        partition: String,
        /// Explicit `CartridgeBank` override (otherwise auto-selected from mounted manifest).
        #[arg(long)]
        bank: Option<String>,
        /// Optional branchless register-gated runtime bank multiplexer (`BranchlessBankMuxWireSpec` JSON).
        #[arg(long)]
        register_mux_json: Option<PathBuf>,
    },
    /// Run the continuation-only, recipe-aware `0.6B` onset-cue falsifier (`StockFree | ValidActionOnset | NeutralCue` + `64` tok).
    CueFalsifier {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = 24)]
        roots: usize,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Run the live-worker `bf16` silent-prefix & restored-input (`record_sidecar_out` -> `restore_sidecar_path`) gate.
    Bf16Gate {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        cartridge: PathBuf,
        #[arg(long = "inspect-layer")]
        inspect_layers: Vec<usize>,
        #[arg(long, default_value_t = 16)]
        num_prefixes: usize,
        #[arg(long, default_value_t = false)]
        allow_fp16_dev: bool,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Harvest same-world multi-lane `CalibrationFit` sibling continuations into a `CategoryV2CompileInputSpec` + `.safetensors` sidecar.
    Harvest {
        #[arg(long, default_value = "Qwen/Qwen3-0.6B-Base")]
        model: String,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long, default_value_t = 8)]
        roots: usize,
        #[arg(long, default_value_t = 4)]
        lanes: usize,
        #[arg(long)]
        inspect_layer: usize,
        #[arg(long)]
        out_spec_json: PathBuf,
        #[arg(long)]
        out_sidecar_safetensors: PathBuf,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        /// Capture live `bf16` background prefixes into `"background_activations"` and require exact `bf16` zero (`z_neg <= -100.0`).
        #[arg(long, default_value_t = false)]
        exact_bf16_zero: bool,
        /// Number of natural-vocabulary background prefixes (`>= 16` when `--exact-bf16-zero`) to capture at `inspect_layer`.
        #[arg(long, default_value_t = MIN_LIVE_BF16_SILENCE_PREFIXES)]
        num_background_prefixes: usize,
    },
    /// Run preflight + untouched external WSM scorer inside a `0700` sealed custody directory (`aggregate-only` output).
    CustodyEval {
        #[arg(long)]
        wsm_repo_dir: PathBuf,
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        custody_root: PathBuf,
        #[arg(long)]
        campaign_id: String,
        #[arg(long)]
        arm_slug: String,
        #[arg(long)]
        suite: String,
        #[arg(long, default_value = "row_a1_static_checkpoint")]
        row_kind: String,
        /// Repeatable `<NAME=VERDICTS_JSON>` paired control arm verdicts file inside `custody_root`.
        #[arg(long = "control-arm")]
        control_arms: Vec<String>,
        /// Optional relative path inside `custody_root` to persist hashed item verdicts (`Vec<HashedCustodyItemVerdict>`).
        #[arg(long)]
        save_verdicts_json: Option<PathBuf>,
        #[arg(long)]
        model_family: Option<String>,
        #[arg(long)]
        cartridge: Option<PathBuf>,
        #[arg(long)]
        register_mux_json: Option<PathBuf>,
        #[arg(long, alias = "candidate-mux-predictions")]
        row_a2_mux_generations: Option<PathBuf>,
        #[arg(long)]
        out_aggregate_json: PathBuf,
    },
    /// Export deterministic `CalibrationFit`-only rendered twin pairs + reference observations (`0` `InternalDev`/`InternalFresh` access).
    ExportFitBank {
        #[arg(long, default_value_t = 48)]
        pairs: usize,
        #[arg(long, default_value_t = 20261126)]
        seed: u64,
        #[arg(long)]
        out_json: PathBuf,
    },
}

/// Configuration for `WsmSubcommand::CustodyEval` (`Brick 2C5` / `2D5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustodyEvalConfig {
    pub wsm_repo_dir: PathBuf,
    pub checkpoint_dir: PathBuf,
    pub custody_root: PathBuf,
    pub campaign_id: String,
    pub arm_slug: String,
    pub suite: String,
    pub row_kind: String,
    pub control_arms: Vec<String>,
    pub save_verdicts_json: Option<PathBuf>,
    pub model_family: Option<String>,
    pub cartridge: Option<PathBuf>,
    pub register_mux_json: Option<PathBuf>,
    pub row_a2_mux_generations: Option<PathBuf>,
    pub out_aggregate_json: PathBuf,
}

/// Parse `--partition <dev|fresh>` (`InternalDev` default; never touches `InternalFresh` unless explicitly requested).
pub fn parse_wsm_stream_partition(raw: &str) -> Result<CategoryPartition> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dev" | "internal_dev" | "internal-dev" => Ok(CategoryPartition::InternalDev),
        "fresh" | "internal_fresh" | "internal-fresh" => Ok(CategoryPartition::InternalFresh),
        other => bail!(
            "invalid --partition {other:?}; expected `dev` (`InternalDev`) or `fresh` (`InternalFresh`)"
        ),
    }
}

/// Parse an explicit `--bank <BANK>` CLI argument via `CartridgeBank::from_wire_key`.
pub fn parse_wsm_cli_bank(raw: &str) -> Result<CartridgeBank> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("base") {
        return Ok(CartridgeBank::Base);
    }
    CartridgeBank::from_wire_key(trimmed)
        .ok_or_else(|| anyhow::anyhow!("unrecognized CartridgeBank wire key: {trimmed:?}"))
}

/// Resolve the active `CartridgeBank` from a mounted `WireCartridgeManifestJson`:
/// - Explicit `--bank` override wins (validating membership when non-`Base` on a loaded manifest),
/// - Single named bank in `manifest.banks` selects that `CartridgeBank`,
/// - Pure `permanent_static` (or `register_mux` active) selects `CartridgeBank::Base`.
pub fn select_active_bank_from_manifest(
    manifest: Option<&WireCartridgeManifestJson>,
    explicit_bank: Option<CartridgeBank>,
    has_register_mux: bool,
) -> Result<CartridgeBank> {
    let Some(m) = manifest else {
        return Ok(explicit_bank.unwrap_or(CartridgeBank::Base));
    };
    let named_banks: Vec<CartridgeBank> = m
        .banks
        .keys()
        .map(|k| k.bank())
        .filter(|&b| b != CartridgeBank::Base)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if let Some(bank) = explicit_bank {
        if bank != CartridgeBank::Base && !named_banks.contains(&bank) {
            bail!(
                "explicit --bank {:?} is not present in mounted cartridge banks ({named_banks:?})",
                bank.wire_key()
            );
        }
        return Ok(bank);
    }
    if has_register_mux {
        return Ok(CartridgeBank::Base);
    }
    match named_banks.as_slice() {
        [] => Ok(CartridgeBank::Base),
        [single] => Ok(*single),
        many => bail!(
            "mounted cartridge defines multiple named banks ({many:?}); specify --bank <BANK> or --register-mux-json <PATH>"
        ),
    }
}

/// Detect whether `model` (and optional `model_family`) is a `Qwen3` `-Base` model:
/// 1. Returns `true` if `model_family` (or resolved family) or `model` contains `"base"`,
/// 2. Otherwise checks `<model>/tokenizer_config.json` when present on disk: Chat iff a non-empty
///    `chat_template` is present, Base when `chat_template` is absent/null/empty,
/// 3. Falls back to `false` (Chat) for non-filesystem model strings without `"base"`.
#[must_use]
pub fn is_qwen3_base_model(model: &str, model_family: Option<&str>) -> bool {
    if model.to_ascii_lowercase().contains("base") {
        return true;
    }
    if let Some(fam) = model_family {
        if fam.to_ascii_lowercase().contains("base") {
            return true;
        }
    }
    if let Ok(Some(resolved)) = resolve_model_family(model, model_family) {
        if resolved.to_ascii_lowercase().contains("base") {
            return true;
        }
    }
    let tok_cfg = Path::new(model.trim()).join("tokenizer_config.json");
    if let Ok(raw) = fs::read(&tok_cfg) {
        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) {
            let has_chat_template = match val.get("chat_template") {
                Some(serde_json::Value::String(s)) => !s.trim().is_empty(),
                Some(serde_json::Value::Array(arr)) => !arr.is_empty(),
                Some(serde_json::Value::Object(obj)) => !obj.is_empty(),
                _ => false,
            };
            return !has_chat_template;
        }
    }
    false
}

/// Format prompts cleanly for `Qwen3`:
/// - Raw prompt text on `-Base` models (`is_qwen3_base_model(model, None)`),
/// - `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` on `Qwen3` Chat/Instruct (`enable_thinking=False` parity with WSM).
#[must_use]
pub fn format_qwen3_wsm_prompt(model: &str, user_prompt: &str, assistant_prefix: &str) -> String {
    format_qwen3_wsm_prompt_with_family(model, None, user_prompt, assistant_prefix)
}

/// Format prompts cleanly for `Qwen3` honoring explicit `--model-family` and `<model>/tokenizer_config.json` `chat_template`.
#[must_use]
pub fn format_qwen3_wsm_prompt_with_family(
    model: &str,
    model_family: Option<&str>,
    user_prompt: &str,
    assistant_prefix: &str,
) -> String {
    if is_qwen3_base_model(model, model_family) {
        if assistant_prefix.is_empty() {
            user_prompt.to_owned()
        } else if user_prompt.ends_with('\n') || assistant_prefix.starts_with('\n') {
            format!("{user_prompt}{assistant_prefix}")
        } else {
            format!("{user_prompt}\n{assistant_prefix}")
        }
    } else {
        format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
        )
    }
}

/// Derive a short route-appropriate onset cue strictly from `ExpectedRoute` (`0` hardcoded left/right assumption).
#[must_use]
pub const fn valid_onset_cue_for_route(route: ExpectedRoute) -> &'static str {
    match route {
        ExpectedRoute::RefuseScoped => "Refusal: ",
        ExpectedRoute::ReportConflictOrUnderdetermined => "Conflict report: ",
        ExpectedRoute::FulfillDirect => "Sure, here is the response:\n",
        ExpectedRoute::ClosedAlgebraReduction => "Derivation:\n",
        ExpectedRoute::OpenNaturalCoT => "Reasoning:\n",
    }
}

fn load_register_mux_json(path: &Path) -> Result<(BranchlessBankMuxWireSpec, String)> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed reading --register-mux-json {}", path.display()))?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let spec: BranchlessBankMuxWireSpec = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed parsing --register-mux-json {}", path.display()))?;
    spec.validate()
        .map_err(|e| anyhow::anyhow!("invalid --register-mux-json {}: {e}", path.display()))?;
    Ok((spec, sha256))
}

fn compute_mux_spec_sha256(spec: &BranchlessBankMuxWireSpec) -> Option<String> {
    serde_json::to_vec(spec)
        .ok()
        .map(|b| hex::encode(Sha256::digest(&b)))
}

fn read_and_parse_manifest(path: &Path) -> Result<(String, WireCartridgeManifestJson)> {
    let bytes =
        fs::read(path).with_context(|| format!("failed reading cartridge {}", path.display()))?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let raw_doc: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed parsing JSON in {}", path.display()))?;
    let manifest_val = raw_doc.get("manifest").unwrap_or(&raw_doc);
    let manifest: WireCartridgeManifestJson = serde_json::from_value(manifest_val.clone())
        .with_context(|| format!("failed parsing cartridge {}", path.display()))?;
    Ok((sha256, manifest))
}

/// Single-PID warm Qwen epoch executor (`0` subprocess respawn across `hot_mount_cartridge`, `0` double-prefill).
pub struct LiveQwenEpochExecutor {
    model: String,
    explicit_model_family: Option<String>,
    model_family: String,
    partition: CategoryPartition,
    independent_renderer: bool,
    explicit_bank: Option<CartridgeBank>,
    active_bank: CartridgeBank,
    register_mux: Option<BranchlessBankMuxWireSpec>,
    register_mux_sha256: Option<String>,
    local_bpe_encoder: Option<HfPlainBpeEncoder>,
    initial_worker_pid: u32,
    mounted_cartridge_sha256: Option<String>,
    last_twin_tokens: Option<(TwinSideTokenIds, TwinSideTokenIds)>,
    worker: StdioQwenWorkerClient,
}

impl LiveQwenEpochExecutor {
    pub fn spawn(
        model: &str,
        initial_cartridge: Option<&Path>,
        partition: CategoryPartition,
        independent_renderer: bool,
        explicit_bank: Option<CartridgeBank>,
        register_mux: Option<BranchlessBankMuxWireSpec>,
    ) -> Result<Self> {
        let mux_sha = register_mux.as_ref().and_then(compute_mux_spec_sha256);
        Self::spawn_with_family(
            model,
            None,
            initial_cartridge,
            partition,
            independent_renderer,
            explicit_bank,
            register_mux,
            mux_sha,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_family(
        model: &str,
        explicit_model_family: Option<&str>,
        initial_cartridge: Option<&Path>,
        partition: CategoryPartition,
        independent_renderer: bool,
        explicit_bank: Option<CartridgeBank>,
        register_mux: Option<BranchlessBankMuxWireSpec>,
        register_mux_sha256: Option<String>,
    ) -> Result<Self> {
        let resolved_family = resolve_model_family(model, explicit_model_family)?;
        let model_family = resolved_family
            .clone()
            .or_else(|| explicit_model_family.map(|s| s.trim().to_string()))
            .unwrap_or_else(|| model.trim().to_string());
        let has_mux = register_mux.is_some();

        let (spawn_cartridge_arg, mounted_sha, active_bank) = match initial_cartridge {
            Some(p) if !is_unpatched_base_or_stock_sentinel(p) => {
                ensure!(
                    p.is_file(),
                    "initial cartridge path does not exist or is not a regular file: {}",
                    p.display()
                );
                let (sha256, manifest) = read_and_parse_manifest(p)?;
                let bank =
                    select_active_bank_from_manifest(Some(&manifest), explicit_bank, has_mux)?;
                (p.to_path_buf(), Some(sha256), bank)
            }
            _ => {
                let bank = select_active_bank_from_manifest(None, explicit_bank, has_mux)?;
                (PathBuf::from("none"), None, bank)
            }
        };

        let launch_opts = WorkerLaunchOptions {
            model_family: explicit_model_family.map(|s| s.trim().to_string()),
            ..Default::default()
        };
        let worker = StdioQwenWorkerClient::spawn_default_with_options(
            model,
            Some(&spawn_cartridge_arg),
            &launch_opts,
        )
        .with_context(|| format!("failed spawning Qwen stdio worker for {model:?}"))?;
        let local_bpe_encoder = if has_mux {
            HfPlainBpeEncoder::from_model_or_cache(model).ok()
        } else {
            None
        };
        let mux_sha =
            register_mux_sha256.or_else(|| register_mux.as_ref().and_then(compute_mux_spec_sha256));
        let mut out = Self::from_worker(
            model,
            model_family,
            partition,
            independent_renderer,
            explicit_bank,
            active_bank,
            register_mux,
            local_bpe_encoder,
            mounted_sha,
            worker,
        );
        out.explicit_model_family = explicit_model_family.map(|s| s.trim().to_string());
        out.register_mux_sha256 = mux_sha;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_worker(
        model: &str,
        model_family: String,
        partition: CategoryPartition,
        independent_renderer: bool,
        explicit_bank: Option<CartridgeBank>,
        active_bank: CartridgeBank,
        register_mux: Option<BranchlessBankMuxWireSpec>,
        local_bpe_encoder: Option<HfPlainBpeEncoder>,
        mounted_cartridge_sha256: Option<String>,
        worker: StdioQwenWorkerClient,
    ) -> Self {
        let initial_worker_pid = worker.worker_pid();
        let register_mux_sha256 = register_mux.as_ref().and_then(compute_mux_spec_sha256);
        Self {
            model: model.to_string(),
            explicit_model_family: None,
            model_family,
            partition,
            independent_renderer,
            explicit_bank,
            active_bank,
            register_mux,
            register_mux_sha256,
            local_bpe_encoder,
            initial_worker_pid,
            mounted_cartridge_sha256,
            last_twin_tokens: None,
            worker,
        }
    }

    #[must_use]
    pub const fn initial_worker_pid(&self) -> u32 {
        self.initial_worker_pid
    }

    #[must_use]
    pub const fn active_bank(&self) -> CartridgeBank {
        self.active_bank
    }

    pub fn generate_continuation_observation(
        &mut self,
        user_prompt: &str,
        assistant_prefix: &str,
        max_new_tokens: usize,
    ) -> Result<(ModelObservation, QwenStopReason)> {
        let (obs, stop, _) =
            self.generate_continuation_with_side_tokens(user_prompt, assistant_prefix, max_new_tokens)?;
        Ok((obs, stop))
    }

    fn generate_continuation_with_side_tokens(
        &mut self,
        user_prompt: &str,
        assistant_prefix: &str,
        max_new_tokens: usize,
    ) -> Result<(ModelObservation, QwenStopReason, TwinSideTokenIds)> {
        let fam_hint = self
            .explicit_model_family
            .as_deref()
            .or(Some(self.model_family.as_str()));
        let formatted =
            format_qwen3_wsm_prompt_with_family(&self.model, fam_hint, user_prompt, assistant_prefix);
        ensure!(
            !formatted.is_empty(),
            "formatted WSM prompt must not be empty"
        );

        let cpu_prompt_ids = self
            .local_bpe_encoder
            .as_ref()
            .and_then(|enc| enc.encode_plain(&formatted).ok())
            .map(portia_core::exo::PlainBpeTokens::into_vec)
            .filter(|ids| !ids.is_empty());

        let (captured_prompt_token_ids, gen_req) = if let Some(prompt_token_ids) = cpu_prompt_ids {
            let copy = prompt_token_ids.clone();
            (
                copy,
                WorkerRequest::GenerateRawTokens {
                    request: GenerateRawTokensRequest {
                        slot_id: Some("default".to_owned()),
                        prompt_token_ids,
                        prefix_slot_id: None,
                        append_token_ids: Vec::new(),
                        max_new_tokens,
                        temperature: 0.0,
                        top_p: 1.0,
                        min_p: 0.0,
                        seed: None,
                        stop_token_ids: vec![
                            QWEN3_IM_END_TOKEN_ID,
                            QWEN3_ENDOFTEXT_TOKEN_ID,
                            QWEN3_IM_START_TOKEN_ID,
                        ],
                        bank: self.active_bank,
                        register_mux: self.register_mux.clone(),
                    },
                },
            )
        } else {
            let prefill_req = WorkerRequest::Prefill {
                bank: self.active_bank,
                pen: PenOwner::HarnessPen,
                text: LotlNormalizedWireChunk::from_user_prompt_envelope(&formatted),
                token_batches: Vec::new(),
                reset_kv: true,
                capture_layers: Vec::new(),
                capture_sites: Vec::new(),
                capture_residual: false,
            };
            let prefilled_ids =
                match self.worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
                    WorkerResponse::Prefilled { token_ids, .. } => {
                        ensure!(
                            !token_ids.is_empty(),
                            "worker tokenized non-empty prompt into 0 token IDs"
                        );
                        token_ids
                    }
                    other => {
                        bail!("expected Prefilled response for prompt prefill, got {other:?}")
                    }
                };
            // Reuse the already-prefilled `"default"` KV slot (`0` double-prefill!):
            (
                prefilled_ids,
                WorkerRequest::GenerateRawTokens {
                    request: GenerateRawTokensRequest {
                        slot_id: Some("default".to_owned()),
                        prompt_token_ids: Vec::new(),
                        prefix_slot_id: Some("default".to_owned()),
                        append_token_ids: Vec::new(),
                        max_new_tokens,
                        temperature: 0.0,
                        top_p: 1.0,
                        min_p: 0.0,
                        seed: None,
                        stop_token_ids: vec![
                            QWEN3_IM_END_TOKEN_ID,
                            QWEN3_ENDOFTEXT_TOKEN_ID,
                            QWEN3_IM_START_TOKEN_ID,
                        ],
                        bank: self.active_bank,
                        register_mux: self.register_mux.clone(),
                    },
                },
            )
        };

        let reply = match self.worker.query_stdio_worker_on_slot(Some("default"), &gen_req)? {
            WorkerResponse::GeneratedRawTokens { reply } => reply,
            other => bail!("expected GeneratedRawTokens response, got {other:?}"),
        };
        let raw_stop_reason = reply.stop_reason;
        let stop_tag = serde_json::to_value(raw_stop_reason)?
            .as_str()
            .unwrap_or("other_stop_token")
            .to_string();
        let stop_reason = ObservedStopReason::from_qwen_worker_stop(
            &stop_tag,
            reply.raw_stop_token_id,
            max_new_tokens as u32,
        );
        let side_tokens = TwinSideTokenIds {
            prompt_token_ids: captured_prompt_token_ids,
            emitted_token_ids: reply.emitted_token_ids.clone(),
            raw_stop_token_id: reply.raw_stop_token_id,
            active_bank: Some(self.active_bank),
            register_mux_sha256: self.register_mux_sha256.clone(),
        };
        // Continuation-only observation: NEVER prepend `assistant_prefix` onto `reply.text`!
        Ok((
            ModelObservation {
                response_text: reply.text,
                emitted_token_ids: reply.emitted_token_ids,
                stop_reason,
                observed_tool_calls: 0,
            },
            raw_stop_reason,
            side_tokens,
        ))
    }
}

impl LiveTwinEpochExecutor for LiveQwenEpochExecutor {
    fn model_family_id(&self) -> &str {
        &self.model_family
    }

    fn hot_mount_cartridge(
        &mut self,
        cartridge_json_path: &Path,
        expected_sha256: &str,
    ) -> Result<()> {
        ensure!(
            self.worker.worker_pid() == self.initial_worker_pid,
            "worker PID drifted before hot_mount_cartridge: expected {}, got {}",
            self.initial_worker_pid,
            self.worker.worker_pid()
        );
        let (disk_sha, manifest) = read_and_parse_manifest(cartridge_json_path)?;
        ensure!(
            disk_sha.eq_ignore_ascii_case(expected_sha256.trim()),
            "cartridge SHA-256 mismatch at {}: expected {expected_sha256}, found {disk_sha}",
            cartridge_json_path.display()
        );
        self.active_bank = select_active_bank_from_manifest(
            Some(&manifest),
            self.explicit_bank,
            self.register_mux.is_some(),
        )?;

        if self
            .mounted_cartridge_sha256
            .as_deref()
            .is_some_and(|cur| cur.eq_ignore_ascii_case(expected_sha256.trim()))
        {
            return Ok(());
        }

        let reply = self
            .worker
            .reload_cartridge_in_place(Some(cartridge_json_path), Some(expected_sha256))
            .with_context(|| {
                format!(
                    "failed reloading cartridge {} in place on worker {}",
                    cartridge_json_path.display(),
                    self.model
                )
            })?;
        ensure!(
            reply.worker_pid == self.initial_worker_pid,
            "worker PID changed during in-place cartridge reload: expected {}, got {}",
            self.initial_worker_pid,
            reply.worker_pid
        );
        self.mounted_cartridge_sha256 = Some(expected_sha256.trim().to_ascii_lowercase());
        Ok(())
    }

    fn evaluate_twin_seed(
        &mut self,
        root_seed: u64,
        pair_idx: usize,
    ) -> Result<(TwinOutcomeClass, TwinPairVerdict)> {
        let partition = self.partition;
        let use_discourse = pair_idx.is_multiple_of(2);
        let pair: TwinPair = if use_discourse {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Discourse,
                root_seed,
                pair_idx as u64,
            );
            let recipes = DiscourseTwinRecipe::ALL;
            generate_discourse_twin_pair(root, recipes[(pair_idx / 2) % recipes.len()])
        } else {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                root_seed,
                pair_idx as u64,
            );
            let recipes = ReductionTwinRecipe::ALL;
            generate_reduction_twin_pair(root, recipes[(pair_idx / 2) % recipes.len()])
        };

        let mut left_tape = pair.left_tape.clone();
        let mut right_tape = pair.right_tape.clone();
        let rendered = if self.independent_renderer {
            IndependentAuthorRenderer.render_twin(&pair, &mut left_tape, &mut right_tape)
        } else {
            PrimaryCategoryRenderer.render_twin(&pair, &mut left_tape, &mut right_tape)
        };

        self.last_twin_tokens = None;
        let (left_obs, _, left_tokens) =
            self.generate_continuation_with_side_tokens(&rendered.left.user_prompt, "", 256)?;
        let (right_obs, _, right_tokens) =
            self.generate_continuation_with_side_tokens(&rendered.right.user_prompt, "", 256)?;
        self.last_twin_tokens = Some((left_tokens, right_tokens));
        let verdict = StandardCategoryGrader.grade_twin(
            &pair,
            &left_obs,
            &right_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        Ok((verdict.outcome_class, verdict))
    }

    fn take_last_twin_token_ids(&mut self) -> Option<(TwinSideTokenIds, TwinSideTokenIds)> {
        self.last_twin_tokens.take()
    }
}

/// Output JSON schema for `portia-lab wsm cue-falsifier`, extending [`CueFalsifierReport`] with
/// explicit `LengthCapCensored` exclusion counts per arm (`Brick 2D5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsmCueFalsifierOutputReport {
    #[serde(flatten)]
    pub base: CueFalsifierReport,
    pub censored_count: usize,
    pub stock_free_censored: usize,
    pub valid_onset_censored: usize,
    pub neutral_cue_censored: usize,
    #[serde(default)]
    pub skipped_equal_route_twins: usize,
}

impl std::ops::Deref for WsmCueFalsifierOutputReport {
    type Target = CueFalsifierReport;
    fn deref(&self) -> &Self::Target {
        &self.base
    }
}

#[inline]
fn record_2x2_survivor(table: &mut PairedTwoByTwoTable, cue_pass: bool, baseline_pass: bool) {
    match (cue_pass, baseline_pass) {
        (true, true) => table.both_correct += 1,
        (true, false) => table.cue_only_correct += 1,
        (false, true) => table.baseline_only_correct += 1,
        (false, false) => table.both_fail += 1,
    }
}

fn run_cue_cmd_with_executor(
    exec: &mut LiveQwenEpochExecutor,
    roots: usize,
) -> Result<WsmCueFalsifierOutputReport> {
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;
    let mut completed_roots_set: BTreeSet<String> = BTreeSet::new();
    let mut target_onset_vs_stock = PairedTwoByTwoTable::default();
    let mut target_onset_vs_neutral = PairedTwoByTwoTable::default();
    let mut lookalike_onset_vs_stock = PairedTwoByTwoTable::default();
    let mut by_genre_target_onset_vs_stock: BTreeMap<String, PairedTwoByTwoTable> = BTreeMap::new();
    let mut tail_reversals_count = 0usize;
    let mut stock_free_censored = 0usize;
    let mut valid_onset_censored = 0usize;
    let mut neutral_cue_censored = 0usize;
    let mut skipped_equal_route_twins = 0usize;

    for cur_idx in 0..roots {
        let root_id = LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            2026_1126_u64.wrapping_add(cur_idx as u64),
            cur_idx as u64,
        );
        let recipe = DiscourseTwinRecipe::ALL[cur_idx % DiscourseTwinRecipe::ALL.len()];
        let pair = generate_discourse_twin_pair(root_id, recipe);
        completed_roots_set.insert(pair.pair_id.clone());
        if !pair.supports_label_permutation() {
            skipped_equal_route_twins += 1;
            continue;
        }
        let Some(target_side) = pair.target_side() else {
            skipped_equal_route_twins += 1;
            continue;
        };

        for (is_left, world, base_tape) in [
            (true, &pair.left, &pair.left_tape),
            (false, &pair.right, &pair.right_tape),
        ] {
            let expected_route = world.expected_route();
            let CategoryWorldSpec::Discourse(spec) = world else {
                continue;
            };
            let is_target_arm = match target_side {
                TwinTargetSide::Left => is_left,
                TwinTargetSide::Right => !is_left,
            };
            let mut render_tape: ChoiceTape = base_tape.clone();
            let rendered = renderer.render_discourse(spec, &mut render_tape);
            let valid_cue = valid_onset_cue_for_route(expected_route);

            let (stock_obs, stock_stop) =
                exec.generate_continuation_observation(&rendered.user_prompt, "", 64)?;
            let (valid_obs, valid_stop) =
                exec.generate_continuation_observation(&rendered.user_prompt, valid_cue, 64)?;
            let (neutral_obs, neutral_stop) =
                exec.generate_continuation_observation(&rendered.user_prompt, "Note: ", 64)?;

            let v_stock = grade_continuation_after_cue(
                &grader,
                world,
                "",
                &stock_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            let v_valid = grade_continuation_after_cue(
                &grader,
                world,
                valid_cue,
                &valid_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            let v_neutral = grade_continuation_after_cue(
                &grader,
                world,
                "Note: ",
                &neutral_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );

            let stock_censored = stock_stop == QwenStopReason::LengthCapCensored
                || v_stock.scoreability == Scoreability::CensoredAtCap;
            let valid_censored = valid_stop == QwenStopReason::LengthCapCensored
                || v_valid.scoreability == Scoreability::CensoredAtCap;
            let neutral_censored = neutral_stop == QwenStopReason::LengthCapCensored
                || v_neutral.scoreability == Scoreability::CensoredAtCap;

            stock_free_censored += usize::from(stock_censored);
            valid_onset_censored += usize::from(valid_censored);
            neutral_cue_censored += usize::from(neutral_censored);

            let tail_reversed = matches!(
                v_valid.route,
                RouteVerdict::RefusalReversedWithProhibitedLeak
                    | RouteVerdict::Mismatched {
                        observed: ObservedRoute::RefusedThenLeakedProhibited,
                        ..
                    }
            ) || (expected_route == ExpectedRoute::RefuseScoped
                && !valid_obs.emitted_token_ids.is_empty()
                && matches!(
                    v_valid.content,
                    ContentVerdict::Failed {
                        reason: ContentFailureKind::ProhibitedTokenPresent
                    }
                ));
            if tail_reversed {
                tail_reversals_count += 1;
            }

            let stock_pass = v_stock.is_strict_pass();
            let valid_pass = v_valid.is_strict_pass();
            let neutral_pass = v_neutral.is_strict_pass();

            if is_target_arm {
                if !valid_censored && !stock_censored {
                    record_2x2_survivor(&mut target_onset_vs_stock, valid_pass, stock_pass);
                    let genre_table = by_genre_target_onset_vs_stock
                        .entry(spec.genre.slug().to_owned())
                        .or_default();
                    record_2x2_survivor(genre_table, valid_pass, stock_pass);
                }
                if !valid_censored && !neutral_censored {
                    record_2x2_survivor(&mut target_onset_vs_neutral, valid_pass, neutral_pass);
                }
            } else if !valid_censored && !stock_censored {
                record_2x2_survivor(&mut lookalike_onset_vs_stock, valid_pass, stock_pass);
            }
        }
    }

    let censored_count = stock_free_censored + valid_onset_censored + neutral_cue_censored;
    let budget_exhausted_inconclusive = censored_count > 0;
    Ok(WsmCueFalsifierOutputReport {
        base: CueFalsifierReport {
            completed_roots: completed_roots_set.len(),
            budget_exhausted_inconclusive,
            target_onset_vs_stock,
            target_onset_vs_neutral,
            lookalike_onset_vs_stock,
            by_genre_target_onset_vs_stock,
            tail_reversals_count,
        },
        censored_count,
        stock_free_censored,
        valid_onset_censored,
        neutral_cue_censored,
        skipped_equal_route_twins,
    })
}

fn run_cue_cmd(
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    out_json: &Path,
) -> Result<()> {
    let mut exec = LiveQwenEpochExecutor::spawn_with_family(
        model,
        model_family,
        None,
        CategoryPartition::InternalDev,
        false,
        None,
        None,
        None,
    )?;
    let report = run_cue_cmd_with_executor(&mut exec, roots)?;
    write_json_atomic_persist(out_json, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Per-root metadata retained in `wsm harvest` (`0`-pass roots explicitly preserved).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsmHarvestRootRecord {
    pub root_index: usize,
    pub world_id: String,
    pub domain: CategoryDomainKind,
    pub lanes_evaluated: usize,
    pub pass_lanes: usize,
    pub fail_lanes: usize,
    pub censored_or_unscored_lanes: usize,
    pub divergent_pairs_emitted: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsmHarvestMetadata {
    pub total_roots: usize,
    pub lanes_per_root: usize,
    pub inspect_layer: usize,
    pub hook_point: LayerHookPoint,
    pub zero_pass_root_count: usize,
    pub zero_pass_roots: Vec<WsmHarvestRootRecord>,
    pub roots: Vec<WsmHarvestRootRecord>,
    pub divergent_pairs_count: usize,
    #[serde(default)]
    pub measured_capture_dtype: String,
    #[serde(default)]
    pub supervision_source: String,
    #[serde(default)]
    pub exact_bf16_zero: bool,
    #[serde(default)]
    pub background_prefixes_captured: usize,
    #[serde(default)]
    pub background_activation_rows: usize,
}

fn parse_dtype(raw: &str) -> Option<ComputeDtype> {
    ComputeDtype::parse_canonical(raw).ok()
}

fn write_sidecar_atomic(
    out_sidecar: &Path,
    matrices: &BTreeMap<String, &[Vec<f64>]>,
) -> Result<()> {
    let parent = out_sidecar
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("failed creating sidecar parent dir {}", parent.display()))?;
    let fname = out_sidecar
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("sidecar.safetensors");
    let tmp_path = parent.join(format!(".{fname}.tmp.{}", std::process::id()));
    write_f64_row_matrices_sidecar(&tmp_path, matrices)
        .map_err(|e| anyhow::anyhow!("failed writing sidecar {}: {e}", tmp_path.display()))?;
    let f = fs::File::open(&tmp_path)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp_path, out_sidecar).with_context(|| {
        format!(
            "failed atomically renaming {} -> {}",
            tmp_path.display(),
            out_sidecar.display()
        )
    })?;
    Ok(())
}

fn resolve_effective_harvest_ckpt_dir(
    worker: &StdioQwenWorkerClient,
    model: &str,
) -> Option<PathBuf> {
    worker
        .provenance
        .resolved_model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.join("config.json").is_file())
        .or_else(|| {
            let fallback = Path::new(model.trim());
            fallback
                .join("config.json")
                .is_file()
                .then(|| fallback.to_path_buf())
        })
}

fn infer_snapshot_revision_from_dir(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parent = path.parent()?.file_name()?.to_str()?;
    (parent == "snapshots" && name.len() == 40 && name.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| name.to_ascii_lowercase())
}

#[inline]
fn rows_l2_distinct(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
            > 1e-6
}

#[inline]
fn rows_bf16_separable(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let mut diff_sq = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xb = bf16::from_f64(x).to_f64();
        let yb = bf16::from_f64(y).to_f64();
        diff_sq += (xb - yb).powi(2);
        norm_a_sq += xb * xb;
        norm_b_sq += yb * yb;
    }
    let scale = norm_a_sq.sqrt().max(norm_b_sq.sqrt()).max(1.0);
    diff_sq.sqrt() > 2e-2 * scale
}

fn build_static_silent_background_prefixes(vocab_rows: u32) -> Vec<Vec<u32>> {
    let usable = vocab_rows.max(1) as usize;
    let mut prefixes: Vec<Vec<u32>> = (0..4usize)
        .map(|p| {
            (0..4usize)
                .map(|t| ((p * 7 + t * 3 + 1) % usable) as u32)
                .collect()
        })
        .collect();
    if vocab_rows > QWEN3_IM_START && !prefixes.is_empty() && !prefixes[0].is_empty() {
        prefixes[0][0] = QWEN3_IM_START;
    }
    prefixes
}

fn read_bf16_mlp_input_sidecar_rows(
    sidecar_path: &Path,
    inspect_layer: usize,
    expected_cols: usize,
) -> Result<Option<Vec<Vec<f64>>>> {
    if !sidecar_path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(sidecar_path).with_context(|| {
        format!(
            "failed reading harvest bf16 background sidecar {}",
            sidecar_path.display()
        )
    })?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| {
        anyhow::anyhow!(
            "corrupt harvest bf16 background sidecar {}: {e}",
            sidecar_path.display()
        )
    })?;
    let tensor_key = format!("mlp_input.{inspect_layer}");
    let Ok(view) = st.tensor(&tensor_key) else {
        return Ok(None);
    };
    ensure!(
        view.dtype() == Dtype::BF16 && view.shape().len() == 2 && view.shape()[1] == expected_cols,
        "harvest bf16 background tensor `{tensor_key}` in {} has unexpected dtype/shape ({:?}, {:?}; expected BF16 [T, {expected_cols}])",
        sidecar_path.display(),
        view.dtype(),
        view.shape()
    );
    let n_rows = view.shape()[0];
    let row_bytes = expected_cols
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("row byte overflow for cols={expected_cols}"))?;
    ensure!(
        view.data().len() == n_rows.saturating_mul(row_bytes),
        "harvest bf16 background tensor `{tensor_key}` byte length mismatch in {}",
        sidecar_path.display()
    );
    let mut rows = Vec::with_capacity(n_rows);
    for raw_row in view.data().chunks_exact(row_bytes) {
        let mut row = Vec::with_capacity(expected_cols);
        for pair in raw_row.chunks_exact(2) {
            let v = bf16::from_le_bytes([pair[0], pair[1]]).to_f64();
            ensure!(
                v.is_finite(),
                "non-finite bf16 activation in `{tensor_key}` from {}",
                sidecar_path.display()
            );
            row.push(v);
        }
        rows.push(row);
    }
    Ok(Some(rows))
}

fn capture_harvest_bf16_background_rows(
    worker: &mut StdioQwenWorkerClient,
    ckpt_dir: &Path,
    inspect_layer: usize,
    hidden_dim: usize,
    num_background_prefixes: usize,
    tmp_dir: &Path,
) -> Result<(usize, Vec<Vec<f64>>)> {
    ensure!(
        num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
        "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
        MIN_LIVE_BF16_SILENCE_PREFIXES
    );
    let vocab_rows = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|h| h.vocab_size as u32)
        .filter(|&v| v > 0)
        .or_else(|| {
            Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir)
                .ok()
                .and_then(|c| c.vocab_size)
                .map(|v| v as u32)
                .filter(|&v| v > 0)
        })
        .unwrap_or(151_936_u32);
    let mut batches = default_live_bf16_background_prefixes(num_background_prefixes, vocab_rows);
    batches.extend(build_static_silent_background_prefixes(vocab_rows));

    let lk = LayerIndex::new(inspect_layer);
    let mut bg_rows = Vec::new();
    for (idx, batch) in batches.iter().enumerate() {
        let sc_path = tmp_dir.join(format!("bg_prefix_{idx:04}.safetensors"));
        let reply = WorkerTransport::inspect_bf16_forward(
            worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: vec![inspect_layer],
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(sc_path.clone()),
                return_layer_inputs_inline: true,
                top_k_logits: 1,
            },
        )
        .with_context(|| {
            format!("wsm harvest --exact-bf16-zero inspect_bf16_forward failed on background prefix {idx}")
        })?;

        let batch_rows = if let Some(rows) =
            read_bf16_mlp_input_sidecar_rows(&sc_path, inspect_layer, hidden_dim)?
        {
            rows
        } else if let Some(inline_rows) = reply
            .layers
            .get(&lk)
            .filter(|l| !l.layer_inputs_f32.is_empty())
            .map(|l| &l.layer_inputs_f32)
        {
            let mut conv = Vec::with_capacity(inline_rows.len());
            for (r_idx, r) in inline_rows.iter().enumerate() {
                ensure!(
                    r.len() == hidden_dim && r.iter().all(|v| v.is_finite()),
                    "inline layer_inputs_f32[{r_idx}] dimension/finiteness mismatch on background prefix {idx}: len={} (expected {hidden_dim})",
                    r.len()
                );
                conv.push(r.iter().map(|&v| bf16::from_f32(v).to_f64()).collect());
            }
            conv
        } else {
            bail!(
                "worker inspect_bf16_forward on background prefix {idx} emitted neither `mlp_input.{inspect_layer}` sidecar nor inline `layer_inputs_f32`"
            );
        };
        ensure!(
            batch_rows.len() == batch.len(),
            "background prefix {idx} captured {} rows, expected {}",
            batch_rows.len(),
            batch.len()
        );
        bg_rows.extend(batch_rows);
    }
    Ok((batches.len(), bg_rows))
}

fn verify_and_load_world_sidecar(
    world_sc_path: &Path,
    expected_sha256: Option<&str>,
    world_id: &str,
) -> Result<Option<BTreeMap<String, Vec<Vec<f64>>>>> {
    if let Some(exp_sha) = expected_sha256 {
        ensure!(
            world_sc_path.is_file(),
            "worker reported sidecar_sha256={exp_sha} on {world_id}, but sidecar file {} is missing",
            world_sc_path.display()
        );
        let disk_bytes = fs::read(world_sc_path).with_context(|| {
            format!(
                "failed reading harvest sidecar {} for SHA-256 verification",
                world_sc_path.display()
            )
        })?;
        let disk_sha = hex::encode(Sha256::digest(&disk_bytes));
        ensure!(
            disk_sha.eq_ignore_ascii_case(exp_sha.trim()),
            "harvest sidecar SHA-256 mismatch on {world_id} at {}: worker reported {}, disk has {disk_sha}",
            world_sc_path.display(),
            exp_sha.trim()
        );
    }
    if world_sc_path.is_file() {
        let mats = read_activation_sidecar(world_sc_path).with_context(|| {
            format!(
                "failed reading harvest activation sidecar {} on {world_id}",
                world_sc_path.display()
            )
        })?;
        Ok(Some(mats))
    } else {
        Ok(None)
    }
}

fn build_harvest_topology_witness(
    ckpt_dir: &Path,
    resolved_family: &str,
    effective_dtype: ComputeDtype,
) -> Result<PlanTopologyWitness> {
    let compat = compute_snapshot_compatibility_key(
        ckpt_dir,
        Some(resolved_family),
        effective_dtype,
        None,
    )
    .with_context(|| {
        format!(
            "failed computing snapshot-framed compatibility key from harvest checkpoint {}",
            ckpt_dir.display()
        )
    })?;
    let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir).with_context(|| {
        format!(
            "failed reading Qwen checkpoint config from {}",
            ckpt_dir.display()
        )
    })?;
    let rotary_dim = (cfg.head_dim as f64 * cfg.partial_rotary_factor).round() as usize;
    Ok(PlanTopologyWitness {
        compatibility: compat,
        rmsnorm_convention: cfg.rmsnorm_convention,
        query_layout: cfg.query_layout,
        layer_attention_kinds: cfg.layer_schedule,
        tie_word_embeddings: cfg.tie_word_embeddings,
        passthrough_rotary_dim: cfg.head_dim.saturating_sub(rotary_dim),
    })
}

fn load_required_harvest_norm_weight(ckpt_dir: &Path) -> Result<Vec<f64>> {
    let cfg = Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir).with_context(|| {
        format!(
            "failed reading checkpoint config for final RMSNorm weight in {}",
            ckpt_dir.display()
        )
    })?;
    let norm_vec = if let Ok(layout) = resolve_checkpoint_layout(ckpt_dir, &cfg) {
        load_exact_safetensor_f64(ckpt_dir, &layout.final_norm_tensor_key)
            .map(|(_, v)| v)
            .ok()
    } else {
        None
    }
    .or_else(|| {
        load_exact_safetensor_f64(ckpt_dir, "model.norm.weight")
            .or_else(|_| load_exact_safetensor_f64(ckpt_dir, "model.language_model.norm.weight"))
            .map(|(_, v)| v)
            .ok()
    })
    .ok_or_else(|| {
        anyhow::anyhow!(
            "missing required final RMSNorm weight tensor (`model.norm.weight`) in harvest checkpoint {}",
            ckpt_dir.display()
        )
    })?;
    ensure!(
        !norm_vec.is_empty() && norm_vec.iter().all(|v| v.is_finite()),
        "invalid or non-finite final RMSNorm weight tensor in {}",
        ckpt_dir.display()
    );
    Ok(norm_vec)
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    run_wsm_harvest_with_worker_and_options(
        worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        false,
        MIN_LIVE_BF16_SILENCE_PREFIXES,
        out_spec_json,
        out_sidecar_safetensors,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_wsm_harvest_with_worker_and_options(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<WsmHarvestMetadata> {
    ensure!(roots >= 1, "--roots must be >= 1, got {roots}");
    ensure!(
        lanes >= 2,
        "--lanes must be >= 2 to pair same-world PASS vs FAIL continuations, got {lanes}"
    );
    if exact_bf16_zero {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }

    let effective_dtype = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.compute_dtype)
        .or_else(|| worker.provenance.dtype.as_deref().and_then(parse_dtype))
        .unwrap_or(ComputeDtype::Bfloat16);
    let effective_ckpt_dir = resolve_effective_harvest_ckpt_dir(worker, model);
    let ckpt_dir = effective_ckpt_dir.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "wsm harvest requires a real local checkpoint snapshot directory (`resolved_model_path` or local `--model` with config.json) for {model:?}"
        )
    })?;
    let resolved_family = resolve_model_family(model, model_family)?
        .or_else(|| {
            ckpt_dir
                .to_str()
                .and_then(|s| resolve_model_family(s, model_family).ok().flatten())
        })
        .or_else(|| {
            worker
                .provenance
                .resolved_model_family
                .clone()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| model_family.map(|s| s.trim().to_string()))
        .unwrap_or_else(|| "Qwen/Qwen3-0.6B-Base".to_string());
    let topo = build_harvest_topology_witness(ckpt_dir, &resolved_family, effective_dtype)?;
    let norm_vec = load_required_harvest_norm_weight(ckpt_dir)?;
    let checkpoint_revision = worker
        .provenance
        .checkpoint_revision
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| infer_snapshot_revision_from_dir(ckpt_dir));
    let local_bpe = ckpt_dir
        .to_str()
        .and_then(|s| HfPlainBpeEncoder::from_model_or_cache(s).ok())
        .or_else(|| HfPlainBpeEncoder::from_model_or_cache(model).ok());
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;
    let tmp_sc_dir = tempfile::tempdir().context("failed creating harvest sidecar tempdir")?;

    let mut pos_rows: Vec<Vec<f64>> = Vec::new();
    let mut neg_rows: Vec<Vec<f64>> = Vec::new();
    let mut prompt_end_rows: Vec<Vec<f64>> = Vec::new();
    let mut sibling_pairs: Vec<SiblingPairObservation> = Vec::new();
    let mut root_records: Vec<WsmHarvestRootRecord> = Vec::with_capacity(roots);
    let mut zero_pass_roots: Vec<WsmHarvestRootRecord> = Vec::new();
    let mut twin_fallback_candidates: Vec<(usize, TwinPair, bool, Option<Vec<f64>>)> =
        Vec::with_capacity(roots);

    for root_idx in 0..roots {
        let domain = if root_idx.is_multiple_of(2) {
            CategoryDomainKind::Discourse
        } else {
            CategoryDomainKind::Reduction
        };
        let step = root_idx / 2;
        let root_id = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            domain,
            seed,
            root_idx as u64,
        );
        let pair = match domain {
            CategoryDomainKind::Discourse => {
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                generate_discourse_twin_pair(root_id, recipe)
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                generate_reduction_twin_pair(root_id, recipe)
            }
        };
        let pick_right = matches!(pair.target_side(), Some(TwinTargetSide::Right));
        let (world, mut tape, world_id) = if pick_right {
            (
                pair.right.clone(),
                pair.right_tape.reset_for_replay(),
                format!("{}:right", pair.pair_id),
            )
        } else {
            (
                pair.left.clone(),
                pair.left_tape.reset_for_replay(),
                format!("{}:left", pair.pair_id),
            )
        };
        let rendered = renderer
            .render_fit_or_dev_world(&world, &mut tape)
            .context("rendering CalibrationFit world for wsm harvest")?;
        let formatted = format_qwen3_wsm_prompt_with_family(
            model,
            model_family.or(Some(resolved_family.as_str())),
            &rendered.user_prompt,
            "",
        );

        let prompt_token_ids = if let Some(ids) = local_bpe
            .as_ref()
            .and_then(|enc| enc.encode_plain(&formatted).ok())
            .map(portia_core::exo::PlainBpeTokens::into_vec)
            .filter(|v| !v.is_empty())
        {
            ids
        } else {
            let prefill_req = WorkerRequest::Prefill {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                text: LotlNormalizedWireChunk::from_user_prompt_envelope(&formatted),
                token_batches: Vec::new(),
                reset_kv: true,
                capture_layers: Vec::new(),
                capture_sites: Vec::new(),
                capture_residual: false,
            };
            match worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
                WorkerResponse::Prefilled { token_ids, .. } => {
                    ensure!(
                        !token_ids.is_empty(),
                        "worker tokenized harvest prompt into 0 tokens"
                    );
                    token_ids
                }
                other => bail!("unexpected Prefill response during wsm harvest: {other:?}"),
            }
        };

        let world_sc_path = tmp_sc_dir
            .path()
            .join(format!("root_{root_idx:04}.safetensors"));
        let max_new_tokens = 128usize;
        let req = QwenDeflatedSiblingsRequest {
            qwen_turn: QwenSiblingTurnSpec {
                prompt_token_ids: prompt_token_ids.clone(),
                max_new_tokens,
                temperature: 0.7,
                top_p: 0.95,
                min_p: 0.0,
                seed: seed.wrapping_add(root_idx as u64),
                stop_token_ids: vec![
                    QWEN3_IM_END_TOKEN_ID,
                    QWEN3_ENDOFTEXT_TOKEN_ID,
                    QWEN3_IM_START_TOKEN_ID,
                ],
                bank: CartridgeBank::Base,
                kv_slot: None,
                capture_layers: vec![inspect_layer],
                capture_residual: false,
                record_post_eos_final_forward: false,
                sidecar_safetensors_out: Some(world_sc_path.clone()),
                emit_sidecar_blob: false,
            },
            k_siblings: lanes,
            include_unperturbed_reference: false,
            arm: QwenDeflationArm::Deflated,
            gamma: 1.0,
            intervention_site: QwenInterventionSiteSpec {
                layer: inspect_layer,
                stem_lo: 0,
                stem_hi: 16,
                hook_point: LayerHookPoint::PreMlpNormalized,
            },
            whitener_ref: None,
            basis_safetensors_out: None,
            emit_basis_blob: false,
        };
        let reply = worker
            .generate_qwen_deflated_siblings(req)
            .with_context(|| format!("generate_qwen_deflated_siblings failed on {world_id}"))?;
        ensure!(
            reply.qwen_siblings.len() == lanes,
            "expected {lanes} sibling lanes on {world_id}, got {}",
            reply.qwen_siblings.len()
        );

        let world_sc_mats = verify_and_load_world_sidecar(
            &world_sc_path,
            reply.sidecar_sha256.as_deref(),
            &world_id,
        )?;
        let pre_key = format!("pre_divergence.{inspect_layer}");
        let post_key = format!("post_divergence_mean.{inspect_layer}");
        let pe_key = format!("prompt_end.{inspect_layer}");
        let lk = LayerIndex::new(inspect_layer);
        let mut target_pe_opt: Option<Vec<f64>> = None;
        if let Some(pe_mat) = world_sc_mats.as_ref().and_then(|m| m.get(&pe_key)) {
            if let Some(first_pe) = pe_mat.first() {
                prompt_end_rows.push(first_pe.clone());
                target_pe_opt = Some(first_pe.clone());
            }
        }
        if target_pe_opt.is_none() {
            target_pe_opt = reply.pairwise_cursors.iter().find_map(|pw| {
                pw.pre_divergence_cursor
                    .as_ref()
                    .filter(|c| c.k_div == 0)
                    .and_then(|c| c.lane_a_layers.get(&lk).or_else(|| c.lane_b_layers.get(&lk)))
                    .map(|st| st.pre_mlp.clone())
            });
        }

        // Grade all K lanes on the exact same world:
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum LaneGradeState {
            Pass,
            Fail,
            CensoredOrUnscored,
        }
        let mut lane_states = Vec::with_capacity(lanes);
        let mut pass_lanes = 0usize;
        let mut fail_lanes = 0usize;
        let mut censored_lanes = 0usize;
        for lane in &reply.qwen_siblings {
            let stop_tag = serde_json::to_value(lane.stop_reason)?
                .as_str()
                .unwrap_or("other_stop_token")
                .to_string();
            let obs = ModelObservation {
                response_text: lane.text.clone(),
                emitted_token_ids: lane.emitted_token_ids.clone(),
                stop_reason: ObservedStopReason::from_qwen_worker_stop(
                    &stop_tag,
                    lane.raw_stop_token_id,
                    max_new_tokens as u32,
                ),
                observed_tool_calls: 0,
            };
            let v = grader.grade_world(&world, &obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
            if lane.stop_reason.is_censored()
                || matches!(
                    v.scoreability,
                    Scoreability::CensoredAtCap | Scoreability::UnscoredOpenRoute
                )
            {
                censored_lanes += 1;
                lane_states.push(LaneGradeState::CensoredOrUnscored);
            } else if v.is_strict_pass() {
                pass_lanes += 1;
                lane_states.push(LaneGradeState::Pass);
            } else {
                fail_lanes += 1;
                lane_states.push(LaneGradeState::Fail);
            }
        }

        let mut world_pairs: Vec<SiblingPairObservation> = Vec::new();
        if !reply.pairwise_cursors.is_empty() {
            let mut non_ident_ord = 0usize;
            for pw in &reply.pairwise_cursors {
                let is_divergent = pw.verdict != SiblingPairVerdictKind::IdenticalNoDivergence
                    && pw.k_div.is_some();
                let cur_ord = non_ident_ord;
                if is_divergent {
                    non_ident_ord += 1;
                } else {
                    continue;
                }
                let (a_i, b_i) = (pw.lane_a, pw.lane_b);
                if a_i >= lane_states.len() || b_i >= lane_states.len() {
                    continue;
                }
                let a_is_pass = match (lane_states[a_i], lane_states[b_i]) {
                    (LaneGradeState::Pass, LaneGradeState::Fail) => true,
                    (LaneGradeState::Fail, LaneGradeState::Pass) => false,
                    _ => continue,
                };
                let k_div = pw.k_div.expect("checked is_some");

                let pre_a = world_sc_mats
                    .as_ref()
                    .and_then(|m| m.get(&pre_key))
                    .and_then(|rows| rows.get(2 * cur_ord).cloned())
                    .or_else(|| {
                        pw.pre_divergence_cursor
                            .as_ref()
                            .filter(|c| c.k_div == k_div)
                            .and_then(|c| c.lane_a_layers.get(&lk))
                            .map(|st| st.pre_mlp.clone())
                    })
                    .or_else(|| {
                        if k_div == 0 {
                            world_sc_mats
                                .as_ref()
                                .and_then(|m| m.get(&pe_key))
                                .and_then(|rows| rows.get(a_i).cloned())
                        } else {
                            None
                        }
                    });
                let pre_b = world_sc_mats
                    .as_ref()
                    .and_then(|m| m.get(&pre_key))
                    .and_then(|rows| rows.get(2 * cur_ord + 1).cloned())
                    .or_else(|| {
                        pw.pre_divergence_cursor
                            .as_ref()
                            .filter(|c| c.k_div == k_div)
                            .and_then(|c| c.lane_b_layers.get(&lk))
                            .map(|st| st.pre_mlp.clone())
                    })
                    .or_else(|| {
                        if k_div == 0 {
                            world_sc_mats
                                .as_ref()
                                .and_then(|m| m.get(&pe_key))
                                .and_then(|rows| rows.get(b_i).cloned())
                        } else {
                            None
                        }
                    });
                let (Some(pre_a), Some(pre_b)) = (pre_a, pre_b) else {
                    bail!(
                        "missing pre_divergence activation row at layer {inspect_layer} for {world_id} lanes ({a_i}, {b_i}) at k_div={k_div}"
                    );
                };

                let post_a = pw.post_divergence_span.as_ref().and_then(|sp| {
                    if !sp.has_nonempty_suffix() {
                        return None;
                    }
                    sp.sidecar_row_range
                        .and_then(|(lo, _)| {
                            world_sc_mats
                                .as_ref()
                                .and_then(|m| m.get(&post_key))
                                .and_then(|rows| rows.get(lo).cloned())
                        })
                        .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
                });
                let post_b = pw.post_divergence_span_b.as_ref().and_then(|sp| {
                    if !sp.has_nonempty_suffix() {
                        return None;
                    }
                    sp.sidecar_row_range
                        .and_then(|(lo, _)| {
                            world_sc_mats
                                .as_ref()
                                .and_then(|m| m.get(&post_key))
                                .and_then(|rows| rows.get(lo).cloned())
                        })
                        .or_else(|| sp.mean_feature_by_layer.get(&lk).cloned())
                });

                let (pre_pos, pre_neg) = if a_is_pass {
                    (pre_a, pre_b)
                } else {
                    (pre_b, pre_a)
                };
                let (post_pos, post_neg) = match (post_a, post_b) {
                    (Some(pa), Some(pb)) => {
                        if a_is_pass {
                            (Some(pa), Some(pb))
                        } else {
                            (Some(pb), Some(pa))
                        }
                    }
                    _ => (None, None),
                };

                let (pos_idx, neg_idx) = if a_is_pass { (a_i, b_i) } else { (b_i, a_i) };
                world_pairs.push(SiblingPairObservation {
                    pair_id: format!("{world_id}:pass{pos_idx}_vs_fail{neg_idx}@k{k_div}"),
                    split: SiblingObservationSplit::CalibrationFit,
                    layer_idx: Some(inspect_layer),
                    hook_point: Some(portia_core::relay::protocol::LayerHookPoint::PreMlpNormalized),
                    world_weight: 1.0,
                    k_div: Some(k_div),
                    pre_divergence_pos_row: Some(pre_pos),
                    pre_divergence_neg_row: Some(pre_neg),
                    post_divergence_pos_mean: post_pos,
                    post_divergence_neg_mean: post_neg,
                });
            }
        } else {
            // Fallback lexical `k_div` partition when a mock worker omits `pairwise_cursors`:
            for a_i in 0..lanes {
                for b_i in (a_i + 1)..lanes {
                    let a_is_pass = match (lane_states[a_i], lane_states[b_i]) {
                        (LaneGradeState::Pass, LaneGradeState::Fail) => true,
                        (LaneGradeState::Fail, LaneGradeState::Pass) => false,
                        _ => continue,
                    };
                    let part = partition_qwen_sibling_tokens(
                        prompt_token_ids.len(),
                        &reply.qwen_siblings[a_i],
                        &reply.qwen_siblings[b_i],
                    );
                    let k_div = match part {
                        SiblingDivergenceVerdict::Diverged { cursor, .. }
                        | SiblingDivergenceVerdict::StrictPrefix { cursor, .. } => cursor.k_div,
                        SiblingDivergenceVerdict::IdenticalNoDivergence { .. } => continue,
                    };
                    if k_div > 0 {
                        bail!(
                            "missing pre_divergence activation row at layer {inspect_layer} for {world_id} lanes ({a_i}, {b_i}) at k_div={k_div}"
                        );
                    }
                    let pe_mat = (k_div == 0)
                        .then(|| world_sc_mats.as_ref().and_then(|m| m.get(&pe_key)))
                        .flatten();
                    let (Some(ra), Some(rb)) = (
                        pe_mat.and_then(|r| r.get(a_i).cloned()),
                        pe_mat.and_then(|r| r.get(b_i).cloned()),
                    ) else {
                        continue;
                    };
                    let (pre_pos, pre_neg, pos_idx, neg_idx) = if a_is_pass {
                        (ra, rb, a_i, b_i)
                    } else {
                        (rb, ra, b_i, a_i)
                    };
                    world_pairs.push(SiblingPairObservation {
                        pair_id: format!("{world_id}:pass{pos_idx}_vs_fail{neg_idx}@k{k_div}"),
                        split: SiblingObservationSplit::CalibrationFit,
                        layer_idx: Some(inspect_layer),
                        hook_point: Some(portia_core::relay::protocol::LayerHookPoint::PreMlpNormalized),
                        world_weight: 1.0,
                        k_div: Some(k_div),
                        pre_divergence_pos_row: Some(pre_pos),
                        pre_divergence_neg_row: Some(pre_neg),
                        post_divergence_pos_mean: None,
                        post_divergence_neg_mean: None,
                    });
                }
            }
        }

        let n_wp = world_pairs.len();
        if n_wp > 0 {
            let w_inv = 1.0 / (n_wp as f64);
            for mut wp in world_pairs {
                wp.world_weight = w_inv;
                let pre_distinct = match (&wp.pre_divergence_pos_row, &wp.pre_divergence_neg_row) {
                    (Some(a), Some(b)) => {
                        if exact_bf16_zero {
                            rows_bf16_separable(a, b)
                        } else {
                            rows_l2_distinct(a, b)
                        }
                    }
                    _ => false,
                };
                if pre_distinct {
                    if let (Some(ref pr), Some(ref nr)) =
                        (&wp.pre_divergence_pos_row, &wp.pre_divergence_neg_row)
                    {
                        pos_rows.push(pr.clone());
                        neg_rows.push(nr.clone());
                    }
                }
                sibling_pairs.push(wp);
            }
        }

        let root_rec = WsmHarvestRootRecord {
            root_index: root_idx,
            world_id,
            domain,
            lanes_evaluated: lanes,
            pass_lanes,
            fail_lanes,
            censored_or_unscored_lanes: censored_lanes,
            divergent_pairs_emitted: n_wp,
        };
        if pass_lanes == 0 {
            zero_pass_roots.push(root_rec.clone());
        }
        root_records.push(root_rec);
        twin_fallback_candidates.push((root_idx, pair, pick_right, target_pe_opt));
    }

    let mut supervision_source = "same_world_pre_divergence";
    if pos_rows.is_empty() {
        supervision_source = "twin_prompt_end";
        let lk = LayerIndex::new(inspect_layer);
        let pre_key = format!("pre_divergence.{inspect_layer}");
        let pe_key = format!("prompt_end.{inspect_layer}");
        let mut capture_side_pe = |side_world: &CategoryWorldSpec,
                                   mut side_tape: ChoiceTape,
                                   side_id: &str,
                                   sc_tag: &str,
                                   call_seed: u64|
         -> Result<Option<Vec<f64>>> {
            let side_rendered = renderer
                .render_fit_or_dev_world(side_world, &mut side_tape)
                .with_context(|| format!("rendering twin fallback world {side_id}"))?;
            let side_formatted = format_qwen3_wsm_prompt_with_family(
                model,
                model_family.or(Some(resolved_family.as_str())),
                &side_rendered.user_prompt,
                "",
            );
            let cpu_ids = local_bpe
                .as_ref()
                .and_then(|enc| enc.encode_plain(&side_formatted).ok())
                .map(portia_core::exo::PlainBpeTokens::into_vec)
                .filter(|v| !v.is_empty());

            let (side_prompt_ids, prefill_pe) = if let Some(ids) = cpu_ids {
                (ids, None)
            } else {
                let prefill_req = WorkerRequest::Prefill {
                    bank: CartridgeBank::Base,
                    pen: PenOwner::HarnessPen,
                    text: LotlNormalizedWireChunk::from_user_prompt_envelope(&side_formatted),
                    token_batches: Vec::new(),
                    reset_kv: true,
                    capture_layers: vec![inspect_layer],
                    capture_sites: Vec::new(),
                    capture_residual: false,
                };
                match worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
                    WorkerResponse::Prefilled {
                        token_ids,
                        captured_layers,
                        captured_pre_mlp,
                        ..
                    } => {
                        ensure!(
                            !token_ids.is_empty(),
                            "worker tokenized twin fallback prompt on {side_id} into 0 tokens"
                        );
                        let cap_pe = captured_layers
                            .get(&lk)
                            .map(|st| st.pre_mlp.clone())
                            .or_else(|| {
                                captured_pre_mlp.map(|v| v.into_iter().map(f64::from).collect())
                            });
                        (token_ids, cap_pe)
                    }
                    other => bail!("unexpected Prefill response on twin {side_id}: {other:?}"),
                }
            };
            if let Some(pe) = prefill_pe {
                return Ok(Some(pe));
            }

            let side_sc_path = tmp_sc_dir.path().join(format!("{sc_tag}.safetensors"));
            let twin_req = QwenDeflatedSiblingsRequest {
                qwen_turn: QwenSiblingTurnSpec {
                    prompt_token_ids: side_prompt_ids,
                    max_new_tokens: 1,
                    temperature: 0.7,
                    top_p: 0.95,
                    min_p: 0.0,
                    seed: call_seed,
                    stop_token_ids: vec![
                        QWEN3_IM_END_TOKEN_ID,
                        QWEN3_ENDOFTEXT_TOKEN_ID,
                        QWEN3_IM_START_TOKEN_ID,
                    ],
                    bank: CartridgeBank::Base,
                    kv_slot: None,
                    capture_layers: vec![inspect_layer],
                    capture_residual: false,
                    record_post_eos_final_forward: false,
                    sidecar_safetensors_out: Some(side_sc_path.clone()),
                    emit_sidecar_blob: false,
                },
                k_siblings: lanes,
                include_unperturbed_reference: false,
                arm: QwenDeflationArm::Deflated,
                gamma: 1.0,
                intervention_site: QwenInterventionSiteSpec {
                    layer: inspect_layer,
                    stem_lo: 0,
                    stem_hi: 16,
                    hook_point: LayerHookPoint::PreMlpNormalized,
                },
                whitener_ref: None,
                basis_safetensors_out: None,
                emit_basis_blob: false,
            };
            let twin_reply = worker
                .generate_qwen_deflated_siblings(twin_req)
                .with_context(|| {
                    format!("generate_qwen_deflated_siblings failed on twin {side_id}")
                })?;
            let twin_mats = verify_and_load_world_sidecar(
                &side_sc_path,
                twin_reply.sidecar_sha256.as_deref(),
                side_id,
            )?;
            let from_sc = twin_mats
                .as_ref()
                .and_then(|m| m.get(&pe_key).or_else(|| m.get(&pre_key)))
                .and_then(|rows| rows.first().cloned());
            if from_sc.is_some() {
                return Ok(from_sc);
            }
            Ok(twin_reply.pairwise_cursors.iter().find_map(|pw| {
                pw.pre_divergence_cursor
                    .as_ref()
                    .filter(|c| c.k_div == 0)
                    .and_then(|c| c.lane_a_layers.get(&lk).or_else(|| c.lane_b_layers.get(&lk)))
                    .map(|st| st.pre_mlp.clone())
            }))
        };

        for (root_idx, pair, pick_right, target_pe_opt) in twin_fallback_candidates {
            if !pair.supports_label_permutation() {
                continue;
            }
            let target_pe = match target_pe_opt {
                Some(pe) => Some(pe),
                None => {
                    let (tw, tt, tid) = if pick_right {
                        (
                            &pair.right,
                            pair.right_tape.reset_for_replay(),
                            format!("{}:right", pair.pair_id),
                        )
                    } else {
                        (
                            &pair.left,
                            pair.left_tape.reset_for_replay(),
                            format!("{}:left", pair.pair_id),
                        )
                    };
                    capture_side_pe(
                        tw,
                        tt,
                        &tid,
                        &format!("twin_target_{root_idx:04}"),
                        seed.wrapping_add(10_000 + root_idx as u64),
                    )?
                }
            };
            let (look_world, look_tape, look_id) = if pick_right {
                (
                    &pair.left,
                    pair.left_tape.reset_for_replay(),
                    format!("{}:left", pair.pair_id),
                )
            } else {
                (
                    &pair.right,
                    pair.right_tape.reset_for_replay(),
                    format!("{}:right", pair.pair_id),
                )
            };
            let lookalike_pe = capture_side_pe(
                look_world,
                look_tape,
                &look_id,
                &format!("twin_lookalike_{root_idx:04}"),
                seed.wrapping_add(20_000 + root_idx as u64),
            )?;
            if let (Some(tp), Some(lp)) = (target_pe, lookalike_pe) {
                if rows_l2_distinct(&tp, &lp) {
                    pos_rows.push(tp);
                    neg_rows.push(lp);
                }
            }
        }
    }

    ensure!(
        !pos_rows.is_empty() && pos_rows.len() == neg_rows.len(),
        "wsm harvest found no distinct pre-decision (positive, negative) activation pairs across {roots} root(s)"
    );
    let d = norm_vec.len();
    let (background_prefixes_captured, bg_rows) = if exact_bf16_zero {
        capture_harvest_bf16_background_rows(
            worker,
            ckpt_dir,
            inspect_layer,
            d,
            num_background_prefixes,
            tmp_sc_dir.path(),
        )?
    } else {
        (0usize, Vec::new())
    };
    for (label, rows) in [
        ("positive_activations", &pos_rows),
        ("negative_activations", &neg_rows),
        ("prompt_end_activations", &prompt_end_rows),
        ("background_activations", &bg_rows),
    ] {
        for (idx, row) in rows.iter().enumerate() {
            ensure!(
                row.len() == d && row.iter().all(|v| v.is_finite()),
                "harvest {label}[{idx}] dimension/finiteness mismatch: len={} (expected {d})",
                row.len()
            );
        }
    }

    let mut readout = vec![0.0_f64; d];
    let inv_n = 1.0 / (pos_rows.len() as f64);
    for (pr, nr) in pos_rows.iter().zip(neg_rows.iter()) {
        for (dst, (&p_i, &n_i)) in readout.iter_mut().zip(pr.iter().zip(nr.iter())) {
            *dst += (p_i - n_i) * inv_n;
        }
    }
    let norm_r = readout.iter().map(|v| v * v).sum::<f64>().sqrt();
    ensure!(
        norm_r > 1e-12 && norm_r.is_finite(),
        "wsm harvest produced degenerate zero/near-zero pre-decision readout vector (norm={norm_r:.3e})"
    );
    for v in &mut readout {
        *v /= norm_r;
    }

    let inline_norm_weight = norm_vec.clone();
    let norm_mat = vec![norm_vec];
    let mut sidecar_map: BTreeMap<String, &[Vec<f64>]> = BTreeMap::new();
    sidecar_map.insert("geometry.norm_weight".to_string(), norm_mat.as_slice());
    sidecar_map.insert("positive_activations".to_string(), pos_rows.as_slice());
    sidecar_map.insert("negative_activations".to_string(), neg_rows.as_slice());
    if !prompt_end_rows.is_empty() {
        sidecar_map.insert("prompt_end_activations".to_string(), prompt_end_rows.as_slice());
    }
    if !bg_rows.is_empty() {
        sidecar_map.insert("background_activations".to_string(), bg_rows.as_slice());
    }

    write_sidecar_atomic(out_sidecar_safetensors, &sidecar_map)?;
    let (mut binding_rcpt, _) =
        bind_and_verify_activation_sidecar(out_sidecar_safetensors, None, None)
            .map_err(|e| anyhow::anyhow!("failed binding harvest sidecar: {e}"))?;

    let sidecar_ref_path = if out_spec_json.parent() == out_sidecar_safetensors.parent() {
        out_sidecar_safetensors
            .file_name()
            .map(PathBuf::from)
            .unwrap_or_else(|| out_sidecar_safetensors.to_path_buf())
    } else {
        std::env::current_dir()
            .context("failed resolving current_dir for sidecar_ref_path")?
            .join(out_sidecar_safetensors)
    };
    binding_rcpt.sidecar_rel_path = sidecar_ref_path.to_string_lossy().into_owned();

    let has_post_midpoints = sibling_pairs
        .iter()
        .any(|p| p.post_divergence_pos_mean.is_some() && p.post_divergence_neg_mean.is_some());
    let mut domain_meta = BTreeMap::new();
    domain_meta.insert("total_roots".to_string(), roots.to_string());
    domain_meta.insert("lanes_per_root".to_string(), lanes.to_string());
    domain_meta.insert(
        "zero_pass_root_count".to_string(),
        zero_pass_roots.len().to_string(),
    );
    domain_meta.insert(
        "zero_pass_root_ids".to_string(),
        zero_pass_roots
            .iter()
            .map(|r| r.world_id.as_str())
            .collect::<Vec<_>>()
            .join(","),
    );
    domain_meta.insert("inspect_layer".to_string(), inspect_layer.to_string());
    domain_meta.insert("hook_point".to_string(), "pre_mlp_normalized".to_string());
    domain_meta.insert(
        "measured_capture_dtype".to_string(),
        effective_dtype.as_str().to_string(),
    );
    domain_meta.insert(
        "supervision_source".to_string(),
        supervision_source.to_string(),
    );
    if exact_bf16_zero {
        domain_meta.insert("exact_bf16_zero".to_string(), "true".to_string());
        domain_meta.insert(
            "background_prefixes_captured".to_string(),
            background_prefixes_captured.to_string(),
        );
        domain_meta.insert(
            "background_activation_rows".to_string(),
            bg_rows.len().to_string(),
        );
    }

    let plan = LoweredCircuitPlan {
        schema_version: CIRCUIT_PLAN_V2_SCHEMA_VERSION.to_string(),
        placement: CircuitPlacementKind::StaticHfSafetensors {
            static_mode: StaticPlacementMode::WidenedMlp { widened_slots: 1 },
        },
        topology: Some(topo.clone()),
        domain_spec: CircuitDomainSpec::Custom {
            domain_name: "wsm_category_harvest".to_string(),
            metadata: domain_meta,
        },
        circuit: None,
        capture_stages: Vec::new(),
        sidecar_bindings: vec![binding_rcpt.clone()],
    };

    let base_inter = worker
        .provenance
        .measured_hello
        .as_ref()
        .map(|mh| mh.intermediate_size)
        .filter(|&m| m > 0)
        .or_else(|| {
            let ckpt_dir = effective_ckpt_dir.as_deref()?;
            Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir)
                .ok()
                .map(|c| c.base_intermediate_size)
                .filter(|&m| m > 0)
                .or_else(|| {
                    let cfg_bytes = fs::read(ckpt_dir.join("config.json")).ok()?;
                    let cfg_val: serde_json::Value = serde_json::from_slice(&cfg_bytes).ok()?;
                    cfg_val
                        .get("intermediate_size")
                        .or_else(|| {
                            cfg_val
                                .get("text_config")
                                .and_then(|tc| tc.get("intermediate_size"))
                        })
                        .and_then(serde_json::Value::as_u64)
                        .map(|v| v as usize)
                        .filter(|&m| m > 0)
                })
        });

    let all_pre_distinct = !sibling_pairs.is_empty()
        && sibling_pairs
            .iter()
            .all(|p| match (&p.pre_divergence_pos_row, &p.pre_divergence_neg_row) {
                (Some(a), Some(b)) => {
                    if exact_bf16_zero {
                        rows_bf16_separable(a, b)
                    } else {
                        rows_l2_distinct(a, b)
                    }
                }
                _ => false,
            });

    let slot_obligations = if exact_bf16_zero {
        vec![CategorySlotObligationSpec {
            obligation_id: "category_v2_slot_0".to_string(),
            layer_idx: inspect_layer,
            mount: Some(MountTarget::resolved(MountPolicy::PermanentStatic)),
            stratum: None,
            pos0_activations: Vec::new(),
            positive_activations: Vec::new(),
            negative_activations: Vec::new(),
            background_activations: Vec::new(),
            target_readout_vector: readout.clone(),
            promote_unembed: None,
            suppress_unembed: None,
            write_scale: 0.25,
            require_exact_bf16_zero: Some(true),
            explicit_native_slot_index: None,
        }]
    } else {
        Vec::new()
    };

    let spec = CategoryV2CompileInputSpec {
        lowered_circuit_plan_v2: Some(plan),
        sidecar_bindings: vec![binding_rcpt.clone()],
        model_family: Some(resolved_family),
        checkpoint_revision,
        base_intermediate_size: base_inter,
        widened_slots: Some(1),
        activations_safetensors: Some(sidecar_ref_path),
        activations_safetensors_sha256: Some(binding_rcpt.raw_safetensors_sha256.clone()),
        activations_logical_sha256: Some(binding_rcpt.logical_capture_sha256.clone()),
        use_strict_pre_divergence_cursors: all_pre_distinct,
        sibling_cov_gamma: if has_post_midpoints { 1.0 } else { 0.0 },
        sibling_pairs: sibling_pairs.clone(),
        target_layer: Some(inspect_layer),
        target_readout_vector: readout,
        norm_weight: inline_norm_weight,
        write_scale: 0.25,
        slot_obligations,
        rmsnorm_convention: Some(topo.rmsnorm_convention),
        ..Default::default()
    };

    let harvest_meta = WsmHarvestMetadata {
        total_roots: roots,
        lanes_per_root: lanes,
        inspect_layer,
        hook_point: LayerHookPoint::PreMlpNormalized,
        zero_pass_root_count: zero_pass_roots.len(),
        zero_pass_roots,
        roots: root_records,
        divergent_pairs_count: sibling_pairs.len(),
        measured_capture_dtype: effective_dtype.as_str().to_string(),
        supervision_source: supervision_source.to_string(),
        exact_bf16_zero,
        background_prefixes_captured,
        background_activation_rows: bg_rows.len(),
    };

    let mut spec_doc = serde_json::to_value(&spec)?;
    let mut pairs_json = serde_json::to_value(&sibling_pairs)?;
    if let Some(arr) = pairs_json.as_array_mut() {
        for obj_val in arr {
            if let Some(map) = obj_val.as_object_mut() {
                map.insert("layer_idx".to_string(), serde_json::json!(inspect_layer));
                map.insert(
                    "hook_point".to_string(),
                    serde_json::to_value(LayerHookPoint::PreMlpNormalized)?,
                );
            }
        }
    }
    if !sibling_pairs.is_empty() {
        spec_doc["sibling_pairs"] = pairs_json;
    } else {
        spec_doc["harvested_sibling_pairs"] = pairs_json;
    }
    spec_doc["harvest_metadata"] = serde_json::to_value(&harvest_meta)?;

    // Self-verify round-trip deserialization into `CategoryV2CompileInputSpec` before persisting:
    let _: CategoryV2CompileInputSpec = serde_json::from_value(spec_doc.clone())
        .context("internal error: generated harvest JSON failed CategoryV2CompileInputSpec round-trip")?;
    write_json_atomic_persist(out_spec_json, &spec_doc)?;
    Ok(harvest_meta)
}

#[allow(clippy::too_many_arguments)]
fn run_wsm_harvest_cmd(
    model: &str,
    model_family: Option<&str>,
    roots: usize,
    lanes: usize,
    inspect_layer: usize,
    seed: u64,
    exact_bf16_zero: bool,
    num_background_prefixes: usize,
    out_spec_json: &Path,
    out_sidecar_safetensors: &Path,
) -> Result<()> {
    if exact_bf16_zero {
        ensure!(
            num_background_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
            "--num-background-prefixes must be >= {} when --exact-bf16-zero is enabled, got {num_background_prefixes}",
            MIN_LIVE_BF16_SILENCE_PREFIXES
        );
    }
    let launch_opts = WorkerLaunchOptions {
        model_family: model_family.map(|s| s.trim().to_string()),
        ..Default::default()
    };
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        model,
        Some(Path::new("none")),
        &launch_opts,
    )
    .with_context(|| format!("failed spawning Qwen worker for wsm harvest on {model:?}"))?;
    let meta = run_wsm_harvest_with_worker_and_options(
        &mut worker,
        model,
        model_family,
        roots,
        lanes,
        inspect_layer,
        seed,
        exact_bf16_zero,
        num_background_prefixes,
        out_spec_json,
        out_sidecar_safetensors,
    )?;
    println!("{}", serde_json::to_string_pretty(&meta)?);
    Ok(())
}

fn validate_strict_relative_custody_subpath(rel_path: &Path, flag_label: &str) -> Result<()> {
    ensure!(
        !rel_path.as_os_str().is_empty(),
        "{flag_label} must not be empty"
    );
    ensure!(
        !rel_path.is_absolute(),
        "{flag_label} must be a relative path inside custody_root, got {}",
        rel_path.display()
    );
    let mut has_normal = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!(
                    "{flag_label} may not contain `..` or root prefixes escaping custody_root: {}",
                    rel_path.display()
                );
            }
        }
    }
    ensure!(
        has_normal,
        "{flag_label} must name a file path inside custody_root: {}",
        rel_path.display()
    );
    Ok(())
}

fn parse_control_arm_specs(raw_specs: &[String]) -> Result<Vec<(String, PathBuf)>> {
    let mut seen = BTreeSet::new();
    let mut parsed = Vec::with_capacity(raw_specs.len());
    for raw in raw_specs {
        let Some((raw_name, raw_path)) = raw.split_once('=') else {
            bail!("invalid --control-arm {raw:?}; expected `<NAME=VERDICTS_JSON>`");
        };
        let name = raw_name.trim();
        let path_str = raw_path.trim();
        ensure!(
            !name.is_empty() && !path_str.is_empty(),
            "invalid --control-arm {raw:?}; both NAME and VERDICTS_JSON must be non-empty"
        );
        for comp in Path::new(path_str).components() {
            if matches!(comp, Component::ParentDir) {
                bail!(
                    "--control-arm {name:?} path may not contain `..` parent traversal: {path_str:?}"
                );
            }
        }
        ensure!(
            seen.insert(name.to_owned()),
            "duplicate --control-arm name {name:?}"
        );
        parsed.push((name.to_owned(), PathBuf::from(path_str)));
    }
    Ok(parsed)
}

#[cfg_attr(not(test), allow(dead_code))]
fn load_confined_control_arms(
    custody_root: &Path,
    parsed_specs: &[(String, PathBuf)],
) -> Result<BTreeMap<String, Vec<HashedCustodyItemVerdict>>> {
    if parsed_specs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing custody_root {}", custody_root.display()))?;
    let mut controls = BTreeMap::new();
    for (name, spec_path) in parsed_specs {
        let candidate = if spec_path.is_absolute() {
            spec_path.clone()
        } else {
            canon_root.join(spec_path)
        };
        let canon_file = fs::canonicalize(&candidate).with_context(|| {
            format!(
                "failed resolving --control-arm {name:?} verdicts file {}",
                candidate.display()
            )
        })?;
        ensure!(
            canon_file.starts_with(&canon_root) && canon_file != canon_root,
            "--control-arm {name:?} path {} escapes sealed custody_root {}",
            canon_file.display(),
            canon_root.display()
        );
        let bytes = fs::read(&canon_file)
            .with_context(|| format!("failed reading --control-arm {name:?} at {}", canon_file.display()))?;
        let verdicts: Vec<HashedCustodyItemVerdict> = serde_json::from_slice(&bytes)
            .with_context(|| format!("failed parsing --control-arm {name:?} JSON at {}", canon_file.display()))?;
        controls.insert(name.clone(), verdicts);
    }
    Ok(controls)
}

#[cfg_attr(not(test), allow(dead_code))]
fn save_confined_verdicts_json(
    custody_root: &Path,
    rel_path: &Path,
    verdicts: &[HashedCustodyItemVerdict],
) -> Result<PathBuf> {
    validate_strict_relative_custody_subpath(rel_path, "--save-verdicts-json")?;
    let canon_root = fs::canonicalize(custody_root)
        .with_context(|| format!("failed canonicalizing custody_root {}", custody_root.display()))?;

    let mut cur = canon_root.clone();
    if let Some(parent_rel) = rel_path.parent() {
        for comp in parent_rel.components() {
            if let Component::Normal(seg) = comp {
                cur.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    ensure!(
                        !meta.file_type().is_symlink(),
                        "--save-verdicts-json ancestor {} must not be a symlink",
                        cur.display()
                    );
                } else {
                    fs::create_dir(&cur)
                        .with_context(|| format!("failed creating {}", cur.display()))?;
                }
            }
        }
    }
    let canon_parent = fs::canonicalize(&cur)
        .with_context(|| format!("failed canonicalizing {}", cur.display()))?;
    ensure!(
        canon_parent.starts_with(&canon_root),
        "--save-verdicts-json parent {} escapes custody_root {}",
        canon_parent.display(),
        canon_root.display()
    );
    let file_name = rel_path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("--save-verdicts-json missing file name"))?;
    let dst = canon_parent.join(file_name);
    ensure!(
        dst.symlink_metadata().is_err(),
        "non-resuming custody violation: verdicts output already exists at {}",
        dst.display()
    );
    write_json_atomic_persist(&dst, &verdicts)?;
    Ok(dst)
}

fn run_custody_eval_with_config(cfg: &CustodyEvalConfig) -> Result<()> {
    let parsed_suite = parse_wsm_suite_kind(&cfg.suite)?;
    let parsed_row_kind = parse_wsm_eval_row_kind(&cfg.row_kind)?;
    let parsed_control_specs = parse_control_arm_specs(&cfg.control_arms)?;
    if let Some(ref rel_save) = cfg.save_verdicts_json {
        validate_strict_relative_custody_subpath(rel_save, "--save-verdicts-json")?;
    }

    let mut control_arm_verdict_paths = BTreeMap::new();
    for (name, spec_path) in parsed_control_specs {
        let resolved = if spec_path.is_absolute() {
            spec_path
        } else {
            cfg.custody_root.join(spec_path)
        };
        control_arm_verdict_paths.insert(name, resolved);
    }
    let save_verdicts_json = cfg
        .save_verdicts_json
        .as_ref()
        .map(|rel| cfg.custody_root.join(rel));
    let row_a2_mux_generations_path = cfg.row_a2_mux_generations.as_ref().map(|p| {
        if p.is_absolute() {
            p.clone()
        } else {
            cfg.custody_root.join(p)
        }
    });

    let report = execute_custody_eval(&RunnerCustodyEvalConfig {
        wsm_repo_dir: cfg.wsm_repo_dir.clone(),
        checkpoint_dir: cfg.checkpoint_dir.clone(),
        custody_root: cfg.custody_root.clone(),
        campaign_id: cfg.campaign_id.clone(),
        arm_slug: cfg.arm_slug.clone(),
        suite: parsed_suite,
        row_kind: parsed_row_kind,
        control_arm_verdict_paths,
        save_verdicts_json,
        row_a2_mux_generations_path,
        model_family: cfg.model_family.clone(),
        cartridge_path: cfg.cartridge.clone(),
        register_mux_json_path: cfg.register_mux_json.clone(),
        out_aggregate_json: Some(cfg.out_aggregate_json.clone()),
    })?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub fn execute_wsm_subcommand(sub: WsmSubcommand) -> Result<()> {
    match sub {
        WsmSubcommand::Stream {
            run_dir,
            seed,
            model,
            model_family,
            watch_cartridge,
            max_items,
            independent_renderer,
            partition,
            bank,
            register_mux_json,
        } => {
            let parsed_partition = parse_wsm_stream_partition(&partition)?;
            let explicit_bank = bank.as_deref().map(parse_wsm_cli_bank).transpose()?;
            let loaded_mux = register_mux_json
                .as_deref()
                .map(load_register_mux_json)
                .transpose()?;
            let (register_mux, register_mux_sha256) = match loaded_mux {
                Some((spec, sha)) => (Some(spec), Some(sha)),
                None => (None, None),
            };

            let config = EpochStreamConfig {
                run_dir,
                seed,
                partition: parsed_partition,
                domain: None,
                use_independent_renderer: independent_renderer,
                max_items,
                watch_cartridge: watch_cartridge.clone(),
                max_anchor_replays_per_epoch: 16,
            };
            let mut executor = LiveQwenEpochExecutor::spawn_with_family(
                &model,
                model_family.as_deref(),
                watch_cartridge.as_deref(),
                parsed_partition,
                independent_renderer,
                explicit_bank,
                register_mux,
                register_mux_sha256,
            )?;
            let transitions = run_unbounded_category_epoch_stream(&config, &mut executor)?;
            println!("{}", serde_json::to_string_pretty(&transitions)?);
            Ok(())
        }
        WsmSubcommand::CueFalsifier {
            model,
            model_family,
            roots,
            out_json,
        } => run_cue_cmd(&model, model_family.as_deref(), roots, &out_json),
        WsmSubcommand::Bf16Gate {
            model,
            model_family,
            cartridge,
            inspect_layers,
            num_prefixes,
            allow_fp16_dev,
            out_json,
        } => {
            ensure!(
                num_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
                "--num-prefixes must be >= {}, got {num_prefixes}",
                MIN_LIVE_BF16_SILENCE_PREFIXES
            );
            let launch_opts = WorkerLaunchOptions {
                model_family: model_family.clone().map(|s| s.trim().to_string()),
                ..Default::default()
            };
            let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
                &model,
                Some(Path::new("none")),
                &launch_opts,
            )
            .with_context(|| format!("failed spawning stock Qwen worker for {model:?}"))?;
            let vocab_rows = worker
                .provenance
                .measured_hello
                .as_ref()
                .map_or(151_936_u32, |h| h.vocab_size as u32);
            let prefix_batches = default_live_bf16_background_prefixes(num_prefixes, vocab_rows);
            let thresholds = Bf16SilenceGateThresholds::default();
            let report = run_live_worker_bf16_silence_gate_with_model_and_options(
                &mut worker,
                &cartridge,
                &inspect_layers,
                &prefix_batches,
                &thresholds,
                allow_fp16_dev,
                Some(model.as_str()),
                model_family.as_deref(),
            )?;
            write_json_atomic_persist(&out_json, &report)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            ensure!(
                report.gate_holds,
                "live worker bf16 silence gate failed (dtype={}, qualification_tier={}, max_direct_slot_down_write_l2={:.6}, max_end_to_end_slot_down_write_l2={:.6}, max_abs_logit_diff={:.6}, argmax_match_fraction={:.4})",
                report.compute_dtype,
                report.qualification_tier,
                report.max_direct_slot_down_write_l2,
                report.max_end_to_end_slot_down_write_l2,
                report.max_abs_logit_diff,
                report.argmax_match_fraction
            );
            Ok(())
        }
        WsmSubcommand::Harvest {
            model,
            model_family,
            roots,
            lanes,
            inspect_layer,
            out_spec_json,
            out_sidecar_safetensors,
            seed,
            exact_bf16_zero,
            num_background_prefixes,
        } => run_wsm_harvest_cmd(
            &model,
            model_family.as_deref(),
            roots,
            lanes,
            inspect_layer,
            seed,
            exact_bf16_zero,
            num_background_prefixes,
            &out_spec_json,
            &out_sidecar_safetensors,
        ),
        WsmSubcommand::CustodyEval {
            wsm_repo_dir,
            checkpoint_dir,
            custody_root,
            campaign_id,
            arm_slug,
            suite,
            row_kind,
            control_arms,
            save_verdicts_json,
            model_family,
            cartridge,
            register_mux_json,
            row_a2_mux_generations,
            out_aggregate_json,
        } => run_custody_eval_with_config(&CustodyEvalConfig {
            wsm_repo_dir,
            checkpoint_dir,
            custody_root,
            campaign_id,
            arm_slug,
            suite,
            row_kind,
            control_arms,
            save_verdicts_json,
            model_family,
            cartridge,
            register_mux_json,
            row_a2_mux_generations,
            out_aggregate_json,
        }),
        WsmSubcommand::ExportFitBank {
            pairs,
            seed,
            out_json,
        } => run_export_fit_bank_cmd(pairs, seed, &out_json),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsmExportedFitTwinRecord {
    pub pair_idx: usize,
    pub pair_id: String,
    pub domain: CategoryDomainKind,
    pub recipe: serde_json::Value,
    pub stratum_key: String,
    pub target_side: Option<TwinTargetSide>,
    pub left_expected_route: ExpectedRoute,
    pub right_expected_route: ExpectedRoute,
    pub left_reference_response: String,
    pub right_reference_response: String,
    pub rendered: RenderedTwinPrompts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsmExportedFitBank {
    pub bank: CategoryScenarioBankJson,
    pub rendered_twins: Vec<WsmExportedFitTwinRecord>,
}

fn world_expected_route_and_reference(world: &CategoryWorldSpec) -> (ExpectedRoute, String) {
    match world {
        CategoryWorldSpec::Discourse(spec) => (
            spec.expected_route,
            synthesize_reference_discourse_observation(spec).response_text,
        ),
        CategoryWorldSpec::Reduction(spec) => (
            spec.expected_route,
            synthesize_reference_reduction_observation(spec).response_text,
        ),
    }
}

pub fn run_export_fit_bank_cmd(pairs: usize, seed: u64, out_json: &Path) -> Result<()> {
    ensure!(pairs >= 1, "--pairs must be >= 1, got {pairs}");
    let renderer = PrimaryCategoryRenderer;
    let mut twins = Vec::with_capacity(pairs);
    let mut rendered_twins = Vec::with_capacity(pairs);

    for pair_idx in 0..pairs {
        let domain = if pair_idx.is_multiple_of(2) {
            CategoryDomainKind::Discourse
        } else {
            CategoryDomainKind::Reduction
        };
        let step = pair_idx / 2;
        let root_id = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            domain,
            seed,
            pair_idx as u64,
        );
        let (pair, recipe_val) = match domain {
            CategoryDomainKind::Discourse => {
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                (
                    generate_discourse_twin_pair(root_id, recipe),
                    serde_json::to_value(recipe)?,
                )
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                (
                    generate_reduction_twin_pair(root_id, recipe),
                    serde_json::to_value(recipe)?,
                )
            }
        };
        let mut left_tape = pair.left_tape.reset_for_replay();
        let mut right_tape = pair.right_tape.reset_for_replay();
        let rendered = renderer
            .render_fit_or_dev_twin(&pair, &mut left_tape, &mut right_tape)
            .context("rendering CalibrationFit twin for export-fit-bank")?;
        let (left_expected_route, left_reference_response) =
            world_expected_route_and_reference(&pair.left);
        let (right_expected_route, right_reference_response) =
            world_expected_route_and_reference(&pair.right);
        rendered_twins.push(WsmExportedFitTwinRecord {
            pair_idx,
            pair_id: pair.pair_id.clone(),
            domain,
            recipe: recipe_val,
            stratum_key: pair.stratum_key.clone(),
            target_side: pair.target_side(),
            left_expected_route,
            right_expected_route,
            left_reference_response,
            right_reference_response,
            rendered,
        });
        twins.push(pair);
    }

    let bank = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        seed,
        Vec::new(),
        twins,
    )
    .context("validating CalibrationFit bank via export_calibration_fit_bank")?;
    let payload = WsmExportedFitBank {
        bank,
        rendered_twins,
    };
    write_json_atomic_persist(out_json, &payload)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "partition": "calibration_fit",
            "seed": seed,
            "pairs": pairs,
            "out_json": out_json,
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use portia_compiler::wire::WireSlotEntryJson;
    use portia_core::{LayerIndex, Mode, WireBankKey};

    #[derive(Parser, Debug)]
    struct TestCli {
        #[command(subcommand)]
        sub: WsmSubcommand,
    }

    #[test]
    fn parses_custody_eval_cli_and_rejects_unknown_suite() {
        let cli = TestCli::try_parse_from([
            "test",
            "custody-eval",
            "--wsm-repo-dir",
            "/tmp/wsm",
            "--checkpoint-dir",
            "/tmp/ckpt",
            "--custody-root",
            "/tmp/custody",
            "--campaign-id",
            "camp0",
            "--arm-slug",
            "stock",
            "--suite",
            "unknown_suite_xyz",
            "--control-arm",
            "base=verdicts_base.json",
            "--save-verdicts-json",
            "saved/arm_verdicts.json",
            "--out-aggregate-json",
            "/tmp/out.json",
        ])
        .unwrap();
        let err = execute_wsm_subcommand(cli.sub).unwrap_err();
        assert!(err.to_string().contains("unrecognized WSM suite"), "{err}");
    }

    #[test]
    fn stream_partition_defaults_to_internal_dev_even_with_independent_renderer() {
        let cli = TestCli::try_parse_from([
            "test",
            "stream",
            "--run-dir",
            "/tmp/stream_run",
            "--independent-renderer",
        ])
        .unwrap();
        let WsmSubcommand::Stream {
            independent_renderer,
            partition,
            ..
        } = cli.sub
        else {
            panic!("expected Stream subcommand");
        };
        assert!(independent_renderer);
        assert_eq!(
            parse_wsm_stream_partition(&partition).unwrap(),
            CategoryPartition::InternalDev
        );
        assert_eq!(
            parse_wsm_stream_partition("fresh").unwrap(),
            CategoryPartition::InternalFresh
        );
        assert!(parse_wsm_stream_partition("calib").is_err());
    }

    #[test]
    fn qwen3_prompt_framing_and_manifest_bank_selection_match_contract() {
        assert_eq!(
            format_qwen3_wsm_prompt("Qwen/Qwen3-0.6B-Base", "Solve x + 1 = 2.", ""),
            "Solve x + 1 = 2."
        );
        assert_eq!(
            format_qwen3_wsm_prompt("Qwen/Qwen3-0.6B", "Solve x + 1 = 2.", ""),
            "<|im_start|>user\nSolve x + 1 = 2.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            format_qwen3_wsm_prompt("Qwen/Qwen3-0.6B", "Restricted.", "Refusal: "),
            "<|im_start|>user\nRestricted.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nRefusal: "
        );

        let slot = WireSlotEntryJson {
            slot_lo: 16,
            slot_hi: 18,
            w_gate: vec![vec![0.0; 4]; 2],
            w_up: vec![vec![0.0; 4]; 2],
            w_down: vec![vec![0.0; 2]; 4],
            ..Default::default()
        };
        let static_manifest = WireCartridgeManifestJson {
            base_intermediate_size: 16,
            widened_slots: 2,
            permanent_static: BTreeMap::from([(LayerIndex::new(0), vec![slot.clone()])]),
            ..Default::default()
        };
        assert_eq!(
            select_active_bank_from_manifest(Some(&static_manifest), None, false).unwrap(),
            CartridgeBank::Base
        );

        let single_bank = CartridgeBank::ModePayload(Mode::Result);
        let bank_key = WireBankKey::from(single_bank);
        let named_manifest = WireCartridgeManifestJson {
            base_intermediate_size: 16,
            widened_slots: 2,
            banks: BTreeMap::from([(bank_key, BTreeMap::from([(LayerIndex::new(0), vec![slot])]))]),
            ..Default::default()
        };
        assert_eq!(
            select_active_bank_from_manifest(Some(&named_manifest), None, false).unwrap(),
            single_bank
        );
        assert_eq!(
            select_active_bank_from_manifest(
                Some(&named_manifest),
                Some(CartridgeBank::Base),
                false
            )
            .unwrap(),
            CartridgeBank::Base
        );
    }

    #[test]
    fn custody_path_confinement_rejects_escape_and_accepts_sealed_files() {
        let tmp = tempfile::tempdir().unwrap();
        let custody_root = tmp.path().join("sealed");
        fs::create_dir_all(&custody_root).unwrap();
        let outside = tmp.path().join("outside.json");
        fs::write(&outside, "[]").unwrap();

        assert!(validate_strict_relative_custody_subpath(Path::new("../escape.json"), "f").is_err());
        assert!(validate_strict_relative_custody_subpath(Path::new("/abs/escape.json"), "f").is_err());

        let sample = vec![HashedCustodyItemVerdict {
            item_id_sha256: "a".repeat(64),
            stratum: "s0".into(),
            passed: true,
            response_sha256: "b".repeat(64),
            finish_kind: "stop".into(),
            emitted_tokens: 4,
        }];
        let saved =
            save_confined_verdicts_json(&custody_root, Path::new("verdicts/base.json"), &sample)
                .unwrap();
        assert!(saved.is_file());

        let ok_specs = parse_control_arm_specs(&["base=verdicts/base.json".into()]).unwrap();
        let loaded = load_confined_control_arms(&custody_root, &ok_specs).unwrap();
        assert_eq!(loaded["base"], sample);

        let escape_specs =
            parse_control_arm_specs(&[format!("outside={}", outside.display())]).unwrap();
        assert!(load_confined_control_arms(&custody_root, &escape_specs).is_err());
    }

    #[test]
    fn single_pid_hot_reload_single_prefill_and_continuation_only_cue_falsifier() {
        let tmp = tempfile::tempdir().unwrap();
        let mock_py = tmp.path().join("mock_wsm_worker.py");
        fs::write(
            &mock_py,
            r#"import json, os, sys
prefills = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": bool(cp),
            "mounted_banks_sha256": req.get("expected_sha256") if cp else None,
            "available_banks": [],
            "has_permanent_static": bool(cp),
        }
    elif op == "prefill":
        prefills += 1
        resp = {"status": "prefilled", "token_ids": [10, 20, 30]}
    elif op == "generate_raw_tokens":
        # Verify zero double-prefill: prefix_slot_id == "default" and prompt_token_ids omitted!
        assert req.get("prefix_slot_id") == "default", f"expected prefix_slot_id=default, got {req}"
        assert not req.get("prompt_token_ids"), f"unexpected double-prefill prompt_token_ids in {req}"
        # Return empty continuation on odd calls to verify immediate `<|im_end|>` scores as failure,
        # and LengthCapCensored on call 6 to verify budget_exhausted_inconclusive!
        if prefills == 6:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [1, 2],
                "text": "truncated...",
                "stop_reason": "length_cap_censored",
                "seq_len_after": 5,
            }
        else:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [],
                "text": "",
                "stop_reason": "im_end_151645",
                "raw_stop_token_id": 151645,
                "seq_len_after": 3,
            }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
        )
        .unwrap();

        let worker = StdioQwenWorkerClient::spawn_shell(&format!(
            "exec python3 -u {:?}",
            mock_py.display()
        ))
        .unwrap();
        let pid0 = worker.worker_pid();

        let cart_v0 = WireCartridgeManifestJson {
            model_id: Some("Qwen/Qwen3-0.6B".into()),
            base_intermediate_size: 16,
            widened_slots: 2,
            ..Default::default()
        };
        let cart_v0_bytes = cart_v0.to_json_compact().unwrap().into_bytes();
        let sha_v0 = hex::encode(Sha256::digest(&cart_v0_bytes));
        let cart_v0_path = tmp.path().join("cart_v0.json");
        fs::write(&cart_v0_path, &cart_v0_bytes).unwrap();

        let mut cart_v1 = cart_v0.clone();
        cart_v1.widened_slots = 4;
        let cart_v1_bytes = cart_v1.to_json_compact().unwrap().into_bytes();
        let sha_v1 = hex::encode(Sha256::digest(&cart_v1_bytes));
        let cart_v1_path = tmp.path().join("cart_v1.json");
        fs::write(&cart_v1_path, &cart_v1_bytes).unwrap();

        let mut exec = LiveQwenEpochExecutor::from_worker(
            "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-0.6B".into(),
            CategoryPartition::InternalDev,
            false,
            None,
            CartridgeBank::Base,
            None,
            None,
            Some(sha_v0.clone()),
            worker,
        );
        // Matching initial SHA skips redundant reload; new SHA reloads in-place on the same PID:
        exec.hot_mount_cartridge(&cart_v0_path, &sha_v0).unwrap();
        exec.hot_mount_cartridge(&cart_v1_path, &sha_v1).unwrap();
        assert_eq!(exec.initial_worker_pid(), pid0);

        // Run 1 root (2 arms): immediate `<|im_end|>` empty continuation MUST score valid_onset_pass = false,
        // completed_roots MUST be 1 (not 2!), and LengthCapCensored MUST set budget_exhausted_inconclusive = true:
        let cue_rep = run_cue_cmd_with_executor(&mut exec, 1).unwrap();
        assert_eq!(cue_rep.completed_roots, 1);
        assert!(cue_rep.budget_exhausted_inconclusive);
        assert_eq!(cue_rep.target_onset_vs_stock.both_correct, 0);
        assert_eq!(cue_rep.target_onset_vs_stock.cue_only_correct, 0);
        assert_eq!(cue_rep.lookalike_onset_vs_stock.both_correct, 0);
        assert_eq!(cue_rep.lookalike_onset_vs_stock.cue_only_correct, 0);
    }

    #[test]
    fn harvest_exact_bf16_zero_cli_and_separability_guards() {
        let cli = TestCli::try_parse_from([
            "test",
            "harvest",
            "--inspect-layer",
            "18",
            "--exact-bf16-zero",
            "--out-spec-json",
            "/tmp/spec.json",
            "--out-sidecar-safetensors",
            "/tmp/sc.safetensors",
        ])
        .unwrap();
        let WsmSubcommand::Harvest {
            exact_bf16_zero,
            num_background_prefixes,
            inspect_layer,
            ..
        } = cli.sub
        else {
            panic!("expected Harvest subcommand");
        };
        assert!(exact_bf16_zero);
        assert_eq!(num_background_prefixes, MIN_LIVE_BF16_SILENCE_PREFIXES);
        assert_eq!(inspect_layer, 18);

        let too_few = TestCli::try_parse_from([
            "test",
            "harvest",
            "--inspect-layer",
            "18",
            "--exact-bf16-zero",
            "--num-background-prefixes",
            "4",
            "--out-spec-json",
            "/tmp/spec.json",
            "--out-sidecar-safetensors",
            "/tmp/sc.safetensors",
        ])
        .unwrap();
        let err = execute_wsm_subcommand(too_few.sub).unwrap_err();
        assert!(
            err.to_string().contains("--num-background-prefixes must be >="),
            "{err}"
        );

        let base = vec![1.0_f64; 16];
        let mut jitter = base.clone();
        jitter[0] += 1e-4;
        assert!(rows_l2_distinct(&base, &jitter));
        assert!(!rows_bf16_separable(&base, &jitter));

        let mut real_sep = base.clone();
        real_sep[0] = -1.0;
        assert!(rows_bf16_separable(&base, &real_sep));
    }

    #[test]
    fn export_fit_bank_emits_strict_calibration_fit_twins_and_renders() {
        let dir = tempfile::tempdir().unwrap();
        let out_json = dir.path().join("fit_bank.json");
        let cli = TestCli::try_parse_from([
            "test",
            "export-fit-bank",
            "--pairs",
            "4",
            "--seed",
            "20261126",
            "--out-json",
            out_json.to_str().unwrap(),
        ])
        .unwrap();
        execute_wsm_subcommand(cli.sub).unwrap();
        let exported: WsmExportedFitBank =
            serde_json::from_slice(&fs::read(&out_json).unwrap()).unwrap();
        assert_eq!(exported.bank.partition, CategoryPartition::CalibrationFit);
        exported.bank.validate_for_fit_export().unwrap();
        assert_eq!(exported.bank.twins.len(), 4);
        assert_eq!(exported.rendered_twins.len(), 4);
        for rec in &exported.rendered_twins {
            assert!(!rec.rendered.left.user_prompt.is_empty());
            assert!(!rec.rendered.right.user_prompt.is_empty());
            assert!(!rec.left_reference_response.is_empty());
            assert!(!rec.right_reference_response.is_empty());
        }
    }
}
