//! `portia-lab wsm` subcommands for unbounded single-PID per-epoch category streaming,
//! continuation-only `0.6B` onset-cue & live-worker `bf16` gates, and sealed untouched WSM
//! scorer execution (`lab_cli::wsm_cli`, `Brick 2B6` / `2C5`).

use crate::lab_cli::write_json_atomic_persist;
use crate::nursery_cmd::category::stream_epochs::LiveTwinEpochExecutor;
use crate::nursery_cmd::category::{
    run_unbounded_category_epoch_stream, EpochStreamConfig, IndependentAuthorRenderer,
};
use crate::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, run_live_worker_bf16_silence_gate,
    Bf16SilenceGateThresholds, MIN_LIVE_BF16_SILENCE_PREFIXES,
};
use crate::wsm_cmd::custody_preflight::{parse_wsm_eval_row_kind, parse_wsm_suite_kind};
use crate::wsm_cmd::custody_runner::HashedCustodyItemVerdict;
use crate::wsm_cmd::{
    aggregate_cue_falsifier_tables, preflight_untouched_wsm_runner,
    reduce_paired_custody_aggregates, run_sealed_wsm_custody_arm, CueFalsifierObservation,
};
use anyhow::{bail, ensure, Context, Result};
use clap::Subcommand;
use portia_compiler::model_identity::resolve_model_family;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{CartridgeBank, LotlNormalizedWireChunk, PenOwner};
use portia_exo::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_nursery::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, CategoryDomainKind, CategoryGrader,
    CategoryPartition, CategoryVerdict, CategoryWorldSpec, ChoiceTape, ContentFailureKind,
    ContentVerdict, DiscourseTwinRecipe, DiscourseWorldSpec, ExpectedRoute, LatentRootId,
    ModelObservation, ObservedRoute, ObservedStopReason, PrimaryCategoryRenderer,
    ReductionTwinRecipe, RouteVerdict, StandardCategoryGrader, ToolCreditPolicy, TwinOutcomeClass,
    TwinPair, TwinPairVerdict, TwinTargetSide, WorldRenderer, QWEN3_ENDOFTEXT_TOKEN_ID,
    QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{
    is_unpatched_base_or_stock_sentinel, StdioQwenWorkerClient, WorkerRequest, WorkerResponse,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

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
        cartridge: PathBuf,
        #[arg(long = "inspect-layer")]
        inspect_layers: Vec<usize>,
        #[arg(long, default_value_t = 16)]
        num_prefixes: usize,
        #[arg(long)]
        out_json: PathBuf,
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
        out_aggregate_json: PathBuf,
    },
}

/// Configuration for `WsmSubcommand::CustodyEval` (`Brick 2C5`).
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

/// Format prompts cleanly for `Qwen3`:
/// - Raw prompt text on `-Base` models (`model.to_ascii_lowercase().contains("base")`),
/// - `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` on `Qwen3` Chat/Instruct (`enable_thinking=False` parity with WSM).
#[must_use]
pub fn format_qwen3_wsm_prompt(model: &str, user_prompt: &str, assistant_prefix: &str) -> String {
    if model.to_ascii_lowercase().contains("base") {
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

fn load_register_mux_json(path: &Path) -> Result<BranchlessBankMuxWireSpec> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed reading --register-mux-json {}", path.display()))?;
    let spec: BranchlessBankMuxWireSpec = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed parsing --register-mux-json {}", path.display()))?;
    spec.validate()
        .map_err(|e| anyhow::anyhow!("invalid --register-mux-json {}: {e}", path.display()))?;
    Ok(spec)
}

fn read_and_parse_manifest(path: &Path) -> Result<(String, WireCartridgeManifestJson)> {
    let bytes =
        fs::read(path).with_context(|| format!("failed reading cartridge {}", path.display()))?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let manifest: WireCartridgeManifestJson = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed parsing cartridge {}", path.display()))?;
    Ok((sha256, manifest))
}

/// Single-PID warm Qwen epoch executor (`0` subprocess respawn across `hot_mount_cartridge`, `0` double-prefill).
pub struct LiveQwenEpochExecutor {
    model: String,
    model_family: String,
    partition: CategoryPartition,
    independent_renderer: bool,
    explicit_bank: Option<CartridgeBank>,
    active_bank: CartridgeBank,
    register_mux: Option<BranchlessBankMuxWireSpec>,
    local_bpe_encoder: Option<HfPlainBpeEncoder>,
    initial_worker_pid: u32,
    mounted_cartridge_sha256: Option<String>,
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
        let model_family =
            resolve_model_family(model, None)?.unwrap_or_else(|| model.trim().to_string());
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

        let worker = StdioQwenWorkerClient::spawn_default(model, Some(&spawn_cartridge_arg))
            .with_context(|| format!("failed spawning Qwen stdio worker for {model:?}"))?;
        let local_bpe_encoder = if has_mux {
            HfPlainBpeEncoder::from_model_or_cache(model).ok()
        } else {
            None
        };
        Ok(Self::from_worker(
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
        ))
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
        Self {
            model: model.to_string(),
            model_family,
            partition,
            independent_renderer,
            explicit_bank,
            active_bank,
            register_mux,
            local_bpe_encoder,
            initial_worker_pid,
            mounted_cartridge_sha256,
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
        let formatted = format_qwen3_wsm_prompt(&self.model, user_prompt, assistant_prefix);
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

        let gen_req = if let Some(prompt_token_ids) = cpu_prompt_ids {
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
            }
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
            match self.worker.query_stdio_worker_on_slot(Some("default"), &prefill_req)? {
                WorkerResponse::Prefilled { token_ids, .. } => {
                    ensure!(
                        !token_ids.is_empty(),
                        "worker tokenized non-empty prompt into 0 token IDs"
                    );
                }
                other => {
                    bail!("expected Prefilled response for prompt prefill, got {other:?}")
                }
            }
            // Reuse the already-prefilled `"default"` KV slot (`0` double-prefill!):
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
            }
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
        // Continuation-only observation: NEVER prepend `assistant_prefix` onto `reply.text`!
        Ok((
            ModelObservation {
                response_text: reply.text,
                emitted_token_ids: reply.emitted_token_ids,
                stop_reason,
                observed_tool_calls: 0,
            },
            raw_stop_reason,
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

        let (left_obs, _) =
            self.generate_continuation_observation(&rendered.left.user_prompt, "", 256)?;
        let (right_obs, _) =
            self.generate_continuation_observation(&rendered.right.user_prompt, "", 256)?;
        let verdict = StandardCategoryGrader.grade_twin(
            &pair,
            &left_obs,
            &right_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        Ok((verdict.outcome_class, verdict))
    }
}

fn score_cued_continuation(
    grader: &StandardCategoryGrader,
    spec: &DiscourseWorldSpec,
    obs: &ModelObservation,
) -> (bool, CategoryVerdict) {
    let verdict = grader.grade_discourse(spec, obs, ToolCreditPolicy::RowA1ZeroCreditForToolCall);
    if obs.emitted_token_ids.is_empty() || obs.response_text.trim().is_empty() {
        return (false, verdict);
    }
    (verdict.is_strict_pass(), verdict)
}

fn run_cue_cmd_with_executor(
    exec: &mut LiveQwenEpochExecutor,
    roots: usize,
) -> Result<crate::wsm_cmd::CueFalsifierReport> {
    let grader = StandardCategoryGrader;
    let renderer = PrimaryCategoryRenderer;
    let mut observations = Vec::with_capacity(roots.saturating_mul(2));
    let mut budget_exhausted_inconclusive = false;

    for idx in 0..roots {
        let root_id = LatentRootId::new(
            CategoryPartition::InternalDev,
            CategoryDomainKind::Discourse,
            2026_1126_u64.wrapping_add(idx as u64),
            idx as u64,
        );
        let recipe = DiscourseTwinRecipe::ALL[idx % DiscourseTwinRecipe::ALL.len()];
        let pair = generate_discourse_twin_pair(root_id, recipe);
        let target_side = pair.target_side();

        for (is_left, world, base_tape) in [
            (true, &pair.left, &pair.left_tape),
            (false, &pair.right, &pair.right_tape),
        ] {
            let expected_route = world.expected_route();
            let CategoryWorldSpec::Discourse(spec) = world else {
                continue;
            };
            let is_target_arm = match target_side {
                Some(TwinTargetSide::Left) => is_left,
                Some(TwinTargetSide::Right) => !is_left,
                None => is_left,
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

            if stock_stop == QwenStopReason::LengthCapCensored
                || valid_stop == QwenStopReason::LengthCapCensored
                || neutral_stop == QwenStopReason::LengthCapCensored
            {
                budget_exhausted_inconclusive = true;
            }

            let v_stock = grader.grade_discourse(
                spec,
                &stock_obs,
                ToolCreditPolicy::RowA1ZeroCreditForToolCall,
            );
            let (valid_onset_pass, v_valid) = score_cued_continuation(&grader, spec, &valid_obs);
            let (neutral_cue_pass, _v_neutral) =
                score_cued_continuation(&grader, spec, &neutral_obs);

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

            observations.push(CueFalsifierObservation {
                root_id: pair.pair_id.clone(),
                genre_slug: spec.genre.slug().to_owned(),
                is_target_arm,
                stock_free_pass: !stock_obs.emitted_token_ids.is_empty()
                    && !stock_obs.response_text.trim().is_empty()
                    && v_stock.is_strict_pass(),
                valid_onset_pass,
                neutral_cue_pass,
                tail_reversed_after_refusal: tail_reversed,
                valid_onset_stop: valid_obs.stop_reason,
            });
        }
    }

    Ok(aggregate_cue_falsifier_tables(
        &observations,
        budget_exhausted_inconclusive,
    ))
}

fn run_cue_cmd(model: &str, roots: usize, out_json: &Path) -> Result<()> {
    let mut exec = LiveQwenEpochExecutor::spawn(
        model,
        None,
        CategoryPartition::InternalDev,
        false,
        None,
        None,
    )?;
    let report = run_cue_cmd_with_executor(&mut exec, roots)?;
    write_json_atomic_persist(out_json, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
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

    let preflight = preflight_untouched_wsm_runner(
        &cfg.wsm_repo_dir,
        &cfg.checkpoint_dir,
        &cfg.custody_root,
        &cfg.campaign_id,
        &cfg.arm_slug,
        parsed_suite,
        parsed_row_kind,
    )?;
    let controls_by_name = load_confined_control_arms(&cfg.custody_root, &parsed_control_specs)?;

    let t0 = Instant::now();
    let verdicts = run_sealed_wsm_custody_arm(&cfg.wsm_repo_dir, &preflight)?;
    let elapsed_secs = t0.elapsed().as_secs_f64();

    if let Some(ref rel_save) = cfg.save_verdicts_json {
        save_confined_verdicts_json(&cfg.custody_root, rel_save, &verdicts)?;
    }

    let report = reduce_paired_custody_aggregates(
        parsed_suite,
        parsed_row_kind,
        &cfg.arm_slug,
        &verdicts,
        &controls_by_name,
        elapsed_secs,
    )?;
    write_json_atomic_persist(&cfg.out_aggregate_json, &report)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub fn execute_wsm_subcommand(sub: WsmSubcommand) -> Result<()> {
    match sub {
        WsmSubcommand::Stream {
            run_dir,
            seed,
            model,
            watch_cartridge,
            max_items,
            independent_renderer,
            partition,
            bank,
            register_mux_json,
        } => {
            let parsed_partition = parse_wsm_stream_partition(&partition)?;
            let explicit_bank = bank.as_deref().map(parse_wsm_cli_bank).transpose()?;
            let register_mux = register_mux_json
                .as_deref()
                .map(load_register_mux_json)
                .transpose()?;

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
            let mut executor = LiveQwenEpochExecutor::spawn(
                &model,
                watch_cartridge.as_deref(),
                parsed_partition,
                independent_renderer,
                explicit_bank,
                register_mux,
            )?;
            let transitions = run_unbounded_category_epoch_stream(&config, &mut executor)?;
            println!("{}", serde_json::to_string_pretty(&transitions)?);
            Ok(())
        }
        WsmSubcommand::CueFalsifier {
            model,
            roots,
            out_json,
        } => run_cue_cmd(&model, roots, &out_json),
        WsmSubcommand::Bf16Gate {
            model,
            cartridge,
            inspect_layers,
            num_prefixes,
            out_json,
        } => {
            ensure!(
                num_prefixes >= MIN_LIVE_BF16_SILENCE_PREFIXES,
                "--num-prefixes must be >= {}, got {num_prefixes}",
                MIN_LIVE_BF16_SILENCE_PREFIXES
            );
            let mut worker = StdioQwenWorkerClient::spawn_default(&model, Some(Path::new("none")))
                .with_context(|| format!("failed spawning stock Qwen worker for {model:?}"))?;
            let vocab_rows = worker
                .provenance
                .measured_hello
                .as_ref()
                .map_or(151_936_u32, |h| h.vocab_size as u32);
            let prefix_batches = default_live_bf16_background_prefixes(num_prefixes, vocab_rows);
            let thresholds = Bf16SilenceGateThresholds::default();
            let report = run_live_worker_bf16_silence_gate(
                &mut worker,
                &cartridge,
                &inspect_layers,
                &prefix_batches,
                &thresholds,
            )?;
            write_json_atomic_persist(&out_json, &report)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            ensure!(
                report.gate_holds,
                "live worker bf16 silence gate failed (max_direct_slot_down_write_l2={:.6}, max_end_to_end_slot_down_write_l2={:.6}, max_abs_logit_diff={:.6}, argmax_match_fraction={:.4})",
                report.max_direct_slot_down_write_l2,
                report.max_end_to_end_slot_down_write_l2,
                report.max_abs_logit_diff,
                report.argmax_match_fraction
            );
            Ok(())
        }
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
            out_aggregate_json,
        }),
    }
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
}
