//! Single-PID warm Qwen epoch executor (`LiveQwenEpochExecutor`) and manifest / `register_mux`
//! loader helpers (`0` subprocess respawn across `hot_mount_cartridge`, `0` double-prefill).

use super::{format_qwen3_wsm_prompt_with_family, select_active_bank_from_manifest};
use crate::category::stream_epochs::{LiveTwinEpochExecutor, TwinSideTokenIds, WsmWorldSource};
use crate::category::IndependentAuthorRenderer;
use anyhow::{bail, ensure, Context, Result};
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{CartridgeBank, NormalizedWireChunk, PenOwner};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder, PlainBpeEncoder};
use portia_worlds_extra::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair,
    generate_word_shell_twin_in_profile, CategoryDomainKind, CategoryGrader, CategoryPartition,
    DiscourseTwinRecipe, LatentRootId, ModelObservation, ObservedStopReason,
    PrimaryCategoryRenderer, ReductionTwinRecipe, StandardCategoryGrader, ToolCreditPolicy,
    TwinOutcomeClass, TwinPair, TwinPairVerdict, WordShellMagnitudeProfile, WorldRenderer,
    QWEN3_ENDOFTEXT_TOKEN_ID, QWEN3_IM_END_TOKEN_ID, QWEN3_IM_START_TOKEN_ID,
};
use portia_runtime::{
    is_unpatched_base_or_stock_sentinel, StdioQwenWorkerClient, WorkerRequest, WorkerResponse,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

pub(super) fn load_register_mux_json(path: &Path) -> Result<(BranchlessBankMuxWireSpec, String)> {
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
    world_source: WsmWorldSource,
    magnitude_band: WordShellMagnitudeProfile,
    independent_renderer: bool,
    explicit_bank: Option<CartridgeBank>,
    active_bank: CartridgeBank,
    register_mux: Option<BranchlessBankMuxWireSpec>,
    register_mux_sha256: Option<String>,
    tensor_vm_bundle_dir: Option<PathBuf>,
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
        ensure!(
            partition != CategoryPartition::InternalFresh || independent_renderer,
            "InternalFresh holdout requires independent_renderer = true on LiveQwenEpochExecutor"
        );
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
        let independent_renderer =
            independent_renderer || partition == CategoryPartition::InternalFresh;
        Self {
            model: model.to_string(),
            explicit_model_family: None,
            model_family,
            partition,
            world_source: WsmWorldSource::Category,
            magnitude_band: WordShellMagnitudeProfile::Mixed,
            independent_renderer,
            explicit_bank,
            active_bank,
            register_mux,
            register_mux_sha256,
            tensor_vm_bundle_dir: None,
            local_bpe_encoder,
            initial_worker_pid,
            mounted_cartridge_sha256,
            last_twin_tokens: None,
            worker,
        }
    }

    /// Configure the procedural world source (`Category` vs `LunaWordShells`) and magnitude profile,
    /// failing closed if `LunaWordShells` is requested on `InternalFresh` or with `independent_renderer`.
    pub fn with_world_source(
        mut self,
        world_source: WsmWorldSource,
        magnitude_band: WordShellMagnitudeProfile,
    ) -> Result<Self> {
        if world_source == WsmWorldSource::LunaWordShells {
            ensure!(
                self.partition != CategoryPartition::InternalFresh,
                "--world-source luna-word-shells is forbidden on InternalFresh holdout executor"
            );
            ensure!(
                !self.independent_renderer,
                "--world-source luna-word-shells cannot be combined with --independent-renderer"
            );
        }
        self.world_source = world_source;
        self.magnitude_band = magnitude_band;
        Ok(self)
    }

    /// Mount an optional compiled `TorchTensorVm` bundle directory (`manifest.json` + `tables.safetensors`)
    /// for `Row A2` deterministic decode-time evaluation.
    pub fn with_tensor_vm_bundle_dir(mut self, bundle_dir: Option<PathBuf>) -> Result<Self> {
        if let Some(ref dir) = bundle_dir {
            ensure!(
                dir.is_dir(),
                "--tensor-vm-bundle-dir does not exist or is not a directory: {}",
                dir.display()
            );
            ensure!(
                dir.join("manifest.json").is_file() && dir.join("tables.safetensors").is_file(),
                "--tensor-vm-bundle-dir {} must contain manifest.json and tables.safetensors",
                dir.display()
            );
            let canon = fs::canonicalize(dir)
                .with_context(|| format!("failed canonicalizing {}", dir.display()))?;
            self.tensor_vm_bundle_dir = Some(canon);
        } else {
            self.tensor_vm_bundle_dir = None;
        }
        Ok(self)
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
                        tensor_vm_bundle_dir: self.tensor_vm_bundle_dir.clone(),
                    },
                },
            )
        } else {
            let prefill_req = WorkerRequest::Prefill {
                bank: self.active_bank,
                pen: PenOwner::HarnessPen,
                text: NormalizedWireChunk::from_user_prompt_envelope(&formatted),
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
                        tensor_vm_bundle_dir: self.tensor_vm_bundle_dir.clone(),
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
            self.partition != CategoryPartition::InternalFresh,
            "hot_mount_cartridge multi-epoch reload is forbidden on InternalFresh holdout executor"
        );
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
        let (pair, rendered) = if self.world_source == WsmWorldSource::LunaWordShells {
            let root = LatentRootId::new(
                partition,
                CategoryDomainKind::Reduction,
                root_seed,
                pair_idx as u64,
            );
            let word_pair = generate_word_shell_twin_in_profile(root, pair_idx, self.magnitude_band)
                .context("generating Luna WordShellTwinPair in LiveQwenEpochExecutor")?;
            let rendered = word_pair.rendered_prompts();
            (word_pair.to_category_twin_pair(), rendered)
        } else {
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
            let use_independent =
                self.independent_renderer || partition == CategoryPartition::InternalFresh;
            let rendered = if use_independent {
                IndependentAuthorRenderer.render_twin(&pair, &mut left_tape, &mut right_tape)
            } else {
                PrimaryCategoryRenderer.render_twin(&pair, &mut left_tape, &mut right_tape)
            };
            (pair, rendered)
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
