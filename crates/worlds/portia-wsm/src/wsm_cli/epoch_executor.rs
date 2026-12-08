//! Single-PID warm Qwen epoch executor (`LiveQwenEpochExecutor`) and manifest / `register_mux`
//! loader helpers (`0` subprocess respawn across `hot_mount_cartridge`, `0` double-prefill).

use super::{prompt::CheckpointChatTemplateStyle, select_active_bank_from_manifest, StreamRenderer};
use crate::category::stream_epochs::{
    LiveTwinEpochExecutor, StreamTwin, TwinEvaluation, TwinSideTokenIds,
};
use anyhow::{ensure, Context, Result};
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_arch::bpe_encoder::{resolve_tokenizer_json_for_model, HfPlainBpeEncoder};
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
};
use portia_core::relay::GenerationStopReason;
use portia_core::{
    CartridgeBank, CartridgeRequestSpec, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
    WorkerEndpointSpec,
};
use portia_runtime::{
    connect_qwen_worker_endpoint, resolve_and_inspect_worker_cartridge, PhysicalQwenWorker,
    RuntimeProvenance, SharedStdioWorkerHandle, StdioQwenWorkerClient, WorkerTransport,
};
use portia_worlds_extra::category::{
    CategoryGrader, CategoryPartition, GenerationTokenBudget, ModelObservation,
    StandardCategoryGrader, ToolCreditPolicy,
};
use sha2::{Digest, Sha256};
use portia_arch::model_identity::{EffectiveTokenizer, ResolvedStopProfile, RoleBoundaryRequirement};
use std::fs;
use std::path::{Path, PathBuf};

fn resolve_tokenizer_from_provenance(
    provenance: &RuntimeProvenance,
    effective: Option<Vec<u8>>,
    model: &str,
    use_plain_bpe: bool,
    roles: RoleBoundaryRequirement,
) -> Result<(ResolvedStopProfile, Option<HfPlainBpeEncoder>)> {
    let snapshot = provenance
        .resolved_model_path
        .as_deref()
        .map(Path::new)
        .and_then(|p| {
            let path = p.join("tokenizer.json");
            path.is_file().then_some(path)
        })
        .or_else(|| resolve_tokenizer_json_for_model(model));
    let hello = provenance.measured_hello.as_ref();
    let snapshot = snapshot
        .as_deref()
        .and_then(Path::parent)
        .filter(|dir| match hello {
            Some(hello) => {
                portia_arch::model_identity::compute_raw_config_and_tokenizer_digests(dir)
                    .is_ok_and(|(cfg, tok)| {
                        cfg == hello.config_sha256 && tok == hello.tokenizer_sha256
                    })
            }
            None => {
                effective.is_none()
                    || provenance.resolved_model_path.as_deref().map(Path::new) == Some(*dir)
            }
        });
    ensure!(
        snapshot.is_some() || effective.is_some(),
        "WSM requires the loaded tokenizer or a matching checkpoint snapshot"
    );
    let tokenizer = match effective {
        Some(bytes) => EffectiveTokenizer::from_worker(&bytes)?,
        None => EffectiveTokenizer::read(snapshot.context("missing matching tokenizer")?)?,
    };
    let stops = ResolvedStopProfile::resolve(
        &tokenizer,
        snapshot,
        hello,
        provenance.resolved_model_family.as_ref(),
        roles,
    )?;
    let local = use_plain_bpe.then(|| tokenizer.encoder()).transpose()?;
    Ok((stops, local))
}

/// An advertised effective backend is authoritative even if the checkpoint on
/// disk has different token IDs. Older workers may expose their local snapshot.
pub(crate) fn worker_tokenizer(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    use_plain_bpe: bool,
    roles: RoleBoundaryRequirement,
) -> Result<(ResolvedStopProfile, Option<HfPlainBpeEncoder>)> {
    let effective = worker
        .provenance
        .effective_tokenizer_sha256
        .is_some()
        .then(|| worker.effective_tokenizer_json())
        .transpose()?;
    resolve_tokenizer_from_provenance(&worker.provenance, effective, model, use_plain_bpe, roles)
}

pub(crate) fn physical_worker_tokenizer(
    worker: &PhysicalQwenWorker,
    model: &str,
    use_plain_bpe: bool,
    roles: RoleBoundaryRequirement,
) -> Result<(ResolvedStopProfile, Option<HfPlainBpeEncoder>)> {
    let prov = worker.provenance();
    let effective = prov
        .effective_tokenizer_sha256
        .is_some()
        .then(|| worker.effective_tokenizer_json())
        .transpose()?;
    resolve_tokenizer_from_provenance(&prov, effective, model, use_plain_bpe, roles)
}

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
    stop_tokens: ResolvedStopProfile,
    prompt_style: CheckpointChatTemplateStyle,
    model_family: String,
    partition: CategoryPartition,
    explicit_bank: Option<CartridgeBank>,
    active_bank: CartridgeBank,
    register_mux: Option<BranchlessBankMuxWireSpec>,
    register_mux_sha256: Option<String>,
    tensor_vm_bundle_dir: Option<PathBuf>,
    local_bpe_encoder: Option<HfPlainBpeEncoder>,
    initial_worker_pid: u32,
    mounted_cartridge_sha256: Option<String>,
    launch_options: WorkerLaunchOptions,
    worker: SharedStdioWorkerHandle,
}

impl Drop for LiveQwenEpochExecutor {
    fn drop(&mut self) {
        self.worker.close_slot();
    }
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
            if independent_renderer { StreamRenderer::CategoryIndependent } else { StreamRenderer::CategoryPrimary },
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
        renderer: StreamRenderer,
        explicit_bank: Option<CartridgeBank>,
        register_mux: Option<BranchlessBankMuxWireSpec>,
        register_mux_sha256: Option<String>,
    ) -> Result<Self> {
        Self::spawn_with_endpoint(
            model,
            explicit_model_family,
            initial_cartridge,
            partition,
            renderer,
            explicit_bank,
            register_mux,
            register_mux_sha256,
            &WorkerEndpointSpec::ManagedLocalStdio,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_endpoint(
        model: &str,
        explicit_model_family: Option<&str>,
        initial_cartridge: Option<&Path>,
        partition: CategoryPartition,
        renderer: StreamRenderer,
        explicit_bank: Option<CartridgeBank>,
        register_mux: Option<BranchlessBankMuxWireSpec>,
        register_mux_sha256: Option<String>,
        worker_endpoint: &WorkerEndpointSpec,
    ) -> Result<Self> {
        ensure!(
            partition != CategoryPartition::InternalFresh || renderer != StreamRenderer::CategoryPrimary,
            "InternalFresh requires a holdout renderer"
        );
        let resolved_family = resolve_model_family(model, explicit_model_family)?;
        let model_family = resolved_family
            .map(String::from)
            .or_else(|| explicit_model_family.map(|s| s.trim().to_string()))
            .unwrap_or_else(|| model.trim().to_string());
        let has_mux = register_mux.is_some();

        let (cartridge, mounted_sha, active_bank) = match initial_cartridge {
            Some(p) => {
                ensure!(
                    p.is_file(),
                    "initial cartridge path does not exist or is not a regular file: {}",
                    p.display()
                );
                let (sha256, manifest) = read_and_parse_manifest(p)?;
                let bank =
                    select_active_bank_from_manifest(Some(&manifest), explicit_bank, has_mux)?;
                (CartridgeRequestSpec::ExplicitFile(p.to_owned()), Some(sha256), bank)
            }
            None => {
                let bank = select_active_bank_from_manifest(None, explicit_bank, has_mux)?;
                (CartridgeRequestSpec::UnpatchedBase, None, bank)
            }
        };

        let launch_opts = WorkerLaunchOptions {
            model_family: explicit_model_family.map(|s| s.trim().to_string()),
            ..Default::default()
        };
        let resolved = resolve_and_inspect_worker_cartridge(model, &cartridge, &launch_opts)?;
        let physical = connect_qwen_worker_endpoint(model, &resolved, worker_endpoint, &launch_opts)
            .with_context(|| format!("failed connecting Qwen worker for {model:?}"))?;
        let prov = physical.provenance();
        ensure!(
            prov.cartridge_sha256 == mounted_sha && prov.cartridge_mounted == mounted_sha.is_some(),
            "worker mount differs from the cartridge selected for the stream"
        );
        let (stop_tokens, local_bpe_encoder) = physical_worker_tokenizer(
            &physical,
            model,
            has_mux,
            RoleBoundaryRequirement::GradeDecoded,
        )?;
        let handle = if physical.is_http() {
            SharedStdioWorkerHandle::qwen_job(physical, 0)
        } else {
            SharedStdioWorkerHandle::new(physical, "default")
        };
        let mux_sha =
            register_mux_sha256.or_else(|| register_mux.as_ref().and_then(compute_mux_spec_sha256));
        let mut out = Self::from_shared_worker(
            model,
            stop_tokens,
            model_family,
            partition,
            explicit_bank,
            active_bank,
            register_mux,
            local_bpe_encoder,
            mounted_sha,
            launch_opts,
            handle,
        )?;
        out.register_mux_sha256 = mux_sha;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_worker(
        model: &str,
        stop_tokens: ResolvedStopProfile,
        model_family: String,
        partition: CategoryPartition,
        explicit_bank: Option<CartridgeBank>,
        active_bank: CartridgeBank,
        register_mux: Option<BranchlessBankMuxWireSpec>,
        local_bpe_encoder: Option<HfPlainBpeEncoder>,
        mounted_cartridge_sha256: Option<String>,
        worker: StdioQwenWorkerClient,
    ) -> Result<Self> {
        let handle = SharedStdioWorkerHandle::new(PhysicalQwenWorker::from(worker), "default");
        Self::from_shared_worker(
            model,
            stop_tokens,
            model_family,
            partition,
            explicit_bank,
            active_bank,
            register_mux,
            local_bpe_encoder,
            mounted_cartridge_sha256,
            WorkerLaunchOptions::default(),
            handle,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_shared_worker(
        model: &str,
        stop_tokens: ResolvedStopProfile,
        model_family: String,
        partition: CategoryPartition,
        explicit_bank: Option<CartridgeBank>,
        active_bank: CartridgeBank,
        register_mux: Option<BranchlessBankMuxWireSpec>,
        local_bpe_encoder: Option<HfPlainBpeEncoder>,
        mounted_cartridge_sha256: Option<String>,
        launch_options: WorkerLaunchOptions,
        worker: SharedStdioWorkerHandle,
    ) -> Result<Self> {
        let prov = worker.provenance();
        let measured_family = prov
            .measured_hello
            .as_ref()
            .map(|h| h.canonical_model_family.as_str());
        let prompt_style = CheckpointChatTemplateStyle::from_profile(
            &stop_tokens,
            measured_family.or(Some(&model_family)),
        )?;
        let initial_worker_pid = worker.worker_pid().unwrap_or(0);
        let register_mux_sha256 = register_mux.as_ref().and_then(compute_mux_spec_sha256);
        Ok(Self {
            model: model.to_string(),
            stop_tokens,
            prompt_style,
            model_family,
            partition,
            explicit_bank,
            active_bank,
            register_mux,
            register_mux_sha256,
            tensor_vm_bundle_dir: None,
            local_bpe_encoder,
            initial_worker_pid,
            mounted_cartridge_sha256,
            launch_options,
            worker,
        })
    }

    /// Mount an optional compiled `TorchTensorVm` bundle directory (`manifest.json` + `tables.safetensors`)
    /// for `Row A2` deterministic decode-time evaluation.
    pub fn with_tensor_vm_bundle_dir(mut self, bundle_dir: Option<PathBuf>) -> Result<Self> {
        if let Some(ref dir) = bundle_dir {
            ensure!(
                !self.worker.physical().is_http(),
                "--tensor-vm-bundle-dir requires a local stdio worker"
            );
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
    ) -> Result<(ModelObservation, GenerationStopReason)> {
        let (obs, stop, _) =
            self.generate_continuation_with_side_tokens(user_prompt, assistant_prefix, max_new_tokens)?;
        Ok((obs, stop))
    }

    fn generate_continuation_with_side_tokens(
        &mut self,
        user_prompt: &str,
        assistant_prefix: &str,
        max_new_tokens: usize,
    ) -> Result<(ModelObservation, GenerationStopReason, TwinSideTokenIds)> {
        let formatted = self.prompt_style.render_prompt(user_prompt, assistant_prefix)?;
        ensure!(
            !formatted.is_empty(),
            "formatted WSM prompt must not be empty"
        );

        let cpu_prompt_ids = self
            .local_bpe_encoder
            .as_ref()
            .and_then(|enc| enc.encode_checkpoint_wire(&formatted).ok())
            .filter(|ids| !ids.is_empty());

        let (captured_prompt_token_ids, gen_req) = if let Some(prompt_token_ids) = cpu_prompt_ids {
            let copy = prompt_token_ids.clone();
            (
                copy,
                GenerateRawTokensRequest {
                    phase: None,
                    slot_id: Some("default".to_owned()),
                    prompt_token_ids,
                    prefix_slot_id: None,
                    append_token_ids: Vec::new(),
                    max_new_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    min_p: 0.0,
                    seed: None,
                    stop_token_ids: self.stop_tokens.stop_ids(true),
                    bank: self.active_bank,
                    register_mux: self.register_mux.clone(),
                    kv_persistence: Default::default(),
                    tensor_vm_bundle_dir: self.tensor_vm_bundle_dir.clone(),
                },
            )
        } else {
            let prefilled = self.worker.prefill_untraced(
                self.active_bank,
                PenOwner::HarnessPen,
                NormalizedWireChunk::from_user_prompt_envelope(&formatted),
                KvPrefillDisposition::ResetSessionKv,
            )?;
            ensure!(
                !prefilled.token_ids.is_empty(),
                "worker tokenized non-empty prompt into 0 token IDs"
            );
            (
                prefilled.token_ids,
                GenerateRawTokensRequest {
                    phase: None,
                    slot_id: Some("default".to_owned()),
                    prompt_token_ids: Vec::new(),
                    prefix_slot_id: Some("default".to_owned()),
                    append_token_ids: Vec::new(),
                    max_new_tokens,
                    temperature: 0.0,
                    top_p: 1.0,
                    min_p: 0.0,
                    seed: None,
                    stop_token_ids: self.stop_tokens.stop_ids(true),
                    bank: self.active_bank,
                    register_mux: self.register_mux.clone(),
                    kv_persistence: Default::default(),
                    tensor_vm_bundle_dir: self.tensor_vm_bundle_dir.clone(),
                },
            )
        };

        let reply = self.worker.generate_raw_tokens(gen_req)?;
        let raw_stop_reason = reply.stop_reason;
        let side_tokens = TwinSideTokenIds {
            prompt_token_ids: captured_prompt_token_ids,
            emitted_token_ids: reply.emitted_token_ids.clone(),
            raw_stop_token_id: reply.stop_reason.token_id(),
            active_bank: Some(self.active_bank),
            register_mux_sha256: self.register_mux_sha256.clone(),
        };
        // Continuation-only observation: NEVER prepend `assistant_prefix` onto `reply.text`!
        Ok((
            ModelObservation::from_generation(
                &self.stop_tokens,
                reply.text,
                reply.emitted_token_ids,
                raw_stop_reason,
                GenerationTokenBudget(max_new_tokens),
            ),
            raw_stop_reason,
            side_tokens,
        ))
    }
}

impl LiveTwinEpochExecutor for LiveQwenEpochExecutor {
    fn mounted_cartridge_sha256(&self) -> Option<&str> { self.mounted_cartridge_sha256.as_deref() }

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
        let current_pid = self.worker.worker_pid().unwrap_or(0);
        ensure!(
            current_pid == self.initial_worker_pid,
            "worker PID drifted before hot_mount_cartridge: expected {}, got {}",
            self.initial_worker_pid,
            current_pid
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

        let reloaded_pid = self
            .worker
            .physical()
            .reload_cartridge_in_place(
                &self.model,
                Some(cartridge_json_path),
                Some(expected_sha256),
                &self.launch_options,
            )
            .with_context(|| {
                format!(
                    "failed reloading cartridge {} in place on worker {}",
                    cartridge_json_path.display(),
                    self.model
                )
            })?
            .unwrap_or(0);
        ensure!(
            reloaded_pid == self.initial_worker_pid,
            "worker PID changed during in-place cartridge reload: expected {}, got {}",
            self.initial_worker_pid,
            reloaded_pid
        );
        self.mounted_cartridge_sha256 = Some(expected_sha256.trim().to_ascii_lowercase());
        Ok(())
    }

    fn evaluate_twin(&mut self, twin: &StreamTwin) -> Result<TwinEvaluation> {
        ensure!(
            twin.pair.root_id.partition == self.partition,
            "canonical twin does not belong to the executor partition"
        );
        let rendered = &twin.rendered;
        let (left_obs, _, left_tokens) =
            self.generate_continuation_with_side_tokens(&rendered.left.user_prompt, "", 256)?;
        let (right_obs, _, right_tokens) =
            self.generate_continuation_with_side_tokens(&rendered.right.user_prompt, "", 256)?;
        let verdict = StandardCategoryGrader.grade_twin(
            &twin.pair,
            &left_obs,
            &right_obs,
            ToolCreditPolicy::RowA1ZeroCreditForToolCall,
        );
        Ok(TwinEvaluation {
            verdict,
            tokens: Some((left_tokens, right_tokens)),
        })
    }
}
