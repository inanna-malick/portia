//! Single-PID warm Qwen epoch executor (`LiveQwenEpochExecutor`) and manifest / `register_mux`
//! loader helpers (`0` subprocess respawn across `hot_mount_cartridge`, `0` double-prefill).

use super::{format_qwen3_wsm_prompt_with_family, select_active_bank_from_manifest};
use crate::category::stream_epochs::{
    LiveTwinEpochExecutor, StreamTwin, TwinEvaluation, TwinSideTokenIds,
};
use anyhow::{bail, ensure, Context, Result};
use portia_compiler::model_identity::{resolve_model_family, WorkerLaunchOptions};
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_arch::bpe_encoder::{resolve_tokenizer_json_for_model, HfPlainBpeEncoder, PlainBpeEncoder};
use portia_core::relay::protocol::sibling_deflation::{
    BranchlessBankMuxWireSpec, GenerateRawTokensRequest,
};
use portia_core::relay::QwenStopReason;
use portia_core::{CartridgeBank, NormalizedWireChunk, PenOwner};
use portia_runtime::{
    is_unpatched_base_or_stock_sentinel, StdioQwenWorkerClient, WorkerRequest, WorkerResponse,
};
use portia_worlds_extra::category::{
    CategoryGrader, CategoryPartition, ChatMlStopTokens, GenerationTokenBudget, ModelObservation,
    StandardCategoryGrader, ToolCreditPolicy,
};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoleBoundaryRequirement {
    StopTokensOnly,
    GradeDecoded,
    StopOnRoleToken,
}

/// An advertised effective backend is authoritative even if the checkpoint on
/// disk has different token IDs. Older workers may expose their local snapshot.
pub(crate) fn worker_tokenizer(
    worker: &mut StdioQwenWorkerClient,
    model: &str,
    use_plain_bpe: bool,
    roles: RoleBoundaryRequirement,
) -> Result<(ChatMlStopTokens, Option<HfPlainBpeEncoder>)> {
    let snapshot = worker
        .provenance
        .resolved_model_path
        .as_deref()
        .map(Path::new)
        .and_then(|p| {
            let path = p.join("tokenizer.json");
            path.is_file().then_some(path)
        })
        .or_else(|| resolve_tokenizer_json_for_model(model));
    let effective = worker
        .provenance
        .effective_tokenizer_sha256
        .is_some()
        .then(|| worker.effective_tokenizer_json())
        .transpose()?;
    let snapshot =
        snapshot
            .as_deref()
            .and_then(Path::parent)
            .filter(|dir| match worker.measured_hello() {
                Some(hello) => {
                    portia_arch::model_identity::compute_raw_config_and_tokenizer_digests(dir)
                        .is_ok_and(|(cfg, tok)| {
                            cfg == hello.config_sha256 && tok == hello.tokenizer_sha256
                        })
                }
                None => {
                    effective.is_none()
                        || worker
                            .provenance
                            .resolved_model_path
                            .as_deref()
                            .map(Path::new)
                            == Some(*dir)
                }
            });
    ensure!(
        snapshot.is_some() || effective.is_some(),
        "WSM requires the loaded tokenizer or a matching checkpoint snapshot"
    );
    let stops = checkpoint_stop_tokens(
        snapshot,
        effective.as_deref(),
        worker.measured_hello(),
        roles,
    )?;
    ensure!(
        !stops.stop_ids(false).is_empty(),
        "checkpoint tokenizer and worker metadata declare no termination token"
    );
    if roles != RoleBoundaryRequirement::StopTokensOnly
        && stops.im_start.is_empty()
        && stops.text_role_markers.is_empty()
    {
        // A remote tokenizer export contains no chat template. Require affirmative
        // checkpoint evidence before treating EOS as a fully checked clean stop.
        let family = worker
            .measured_hello()
            .and_then(|hello| {
                portia_core::ModelFamily::parse_flexible(&hello.canonical_model_family).ok()
            })
            .or_else(|| worker.provenance.resolved_model_family.clone());
        let base = |family: portia_core::ModelFamily| match family {
            portia_core::ModelFamily::Qwen3 { variant, .. }
            | portia_core::ModelFamily::Qwen3_5 { variant, .. } => {
                variant == portia_core::QwenTuningVariant::Base
            }
            portia_core::ModelFamily::CustomRepo(id) => {
                id.as_str().eq_ignore_ascii_case("tiiuae/Falcon3-3B-Base")
            }
            portia_core::ModelFamily::Inkling2Mini => false,
        };
        let cfg = optional_json(snapshot, "tokenizer_config.json")?;
        let source_family = optional_json(snapshot, "config.json")?["_name_or_path"]
            .as_str()
            .and_then(|s| portia_core::ModelFamily::parse_flexible(s).ok());
        let no_template = cfg.is_object()
            && (cfg["chat_template"].is_null()
                || cfg["chat_template"]
                    .as_str()
                    .is_some_and(|s| s.trim().is_empty()));
        ensure!(no_template && family.or(source_family).is_some_and(base),
            "role-boundary evidence unavailable for {model}; supply a matching checkpoint and its chat template or attested Base profile");
    }
    // The plain encoder splits high special tokens. Wider workers must encode
    // their own prompt. Smaller ones may use the same authenticated backend locally.
    let limit = portia_core::INKLING_NATURAL_VOCAB_LIMIT;
    let local = if use_plain_bpe
        && worker
            .measured_hello()
            .is_none_or(|h| h.vocab_size <= limit as usize)
        && stops.stop_ids(true).iter().all(|id| *id < limit)
    {
        match effective {
            Some(bytes) => HfPlainBpeEncoder::from_json_bytes(&bytes).ok(),
            None => snapshot.and_then(|dir| HfPlainBpeEncoder::from_file(dir).ok()),
        }
    } else {
        None
    };
    Ok((stops, local))
}

fn optional_json(directory: Option<&Path>, name: &str) -> Result<serde_json::Value> {
    let Some(path) = directory.map(|d| d.join(name)) else {
        return Ok(serde_json::Value::Null);
    };
    match fs::read(&path) {
        Ok(raw) => {
            serde_json::from_slice(&raw).with_context(|| format!("reading {}", path.display()))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(serde_json::Value::Null),
        Err(err) => Err(err).with_context(|| format!("reading {}", path.display())),
    }
}

pub(crate) fn checkpoint_stop_tokens(
    directory: Option<&Path>,
    effective: Option<&[u8]>,
    hello: Option<&portia_core::MeasuredWorkerHello>,
    roles: RoleBoundaryRequirement,
) -> Result<ChatMlStopTokens> {
    use serde_json::Value;
    let tokenizer = match effective {
        Some(raw) => serde_json::from_slice(raw).context("invalid effective worker tokenizer")?,
        None => optional_json(directory, "tokenizer.json")?,
    };
    let cfg = optional_json(directory, "tokenizer_config.json")?;
    let special = optional_json(directory, "special_tokens_map.json")?;
    let generation = optional_json(directory, "generation_config.json")?;
    let config = optional_json(directory, "config.json")?;
    let model_config = config
        .get("text_config")
        .filter(|v| v.is_object())
        .unwrap_or(&config);
    let vocab_size = hello
        .map(|h| h.vocab_size as u64)
        .or_else(|| model_config["vocab_size"].as_u64());
    let bounded = |id: u64| -> Result<u32> {
        ensure!(
            vocab_size.is_none_or(|size| id < size),
            "stop token {id} outside checkpoint vocabulary"
        );
        u32::try_from(id).context("token ID outside u32")
    };
    let token_text = |value: &Value| {
        value
            .as_str()
            .or_else(|| value["content"].as_str())
            .map(str::to_owned)
    };
    let configured = |key: &str| {
        cfg.get(key)
            .and_then(&token_text)
            .or_else(|| special.get(key).and_then(&token_text))
    };
    let eos_piece = configured("eos_token");
    let mut added = std::collections::BTreeMap::new();
    let mut by_id = std::collections::BTreeMap::new();
    let mut record = |id: u64, entry: &Value| -> Result<()> {
        let piece = entry["content"]
            .as_str()
            .context("added tokenizer entry lacks content")?;
        let flags = (id, entry["special"].as_bool().unwrap_or(false));
        if let Some(prior) = by_id.insert(id, piece.to_owned()) {
            ensure!(prior == piece, "conflicting tokenizer pieces at ID {id}");
        }
        if let Some((prior, _)) = added.insert(piece.to_owned(), flags) {
            ensure!(prior == id, "conflicting tokenizer IDs for {piece:?}");
        }
        Ok(())
    };
    for token in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        record(
            token["id"]
                .as_u64()
                .context("added tokenizer entry lacks an ID")?,
            token,
        )?;
    }
    if effective.is_none() {
        // HF may store its added vocabulary only in the sibling decoder.
        for (id, token) in cfg["added_tokens_decoder"]
            .as_object()
            .into_iter()
            .flatten()
        {
            record(id.parse().context("invalid tokenizer decoder ID")?, token)?;
        }
    }
    // A decoder or backend must never reassign an ordinary model ID to a role.
    let vocab = &tokenizer["model"]["vocab"];
    let check_piece = |id: u64, piece: &str| -> Result<()> {
        ensure!(
            by_id.get(&id).is_none_or(|added| added == piece),
            "added token at ID {id} conflicts with base vocabulary piece {piece:?}"
        );
        Ok(())
    };
    if let Some(map) = vocab.as_object() {
        for (piece, value) in map {
            if let Some(id) = value.as_u64() {
                check_piece(id, piece)?;
            }
        }
    } else if let Some(entries) = vocab.as_array() {
        for (id, entry) in entries.iter().enumerate() {
            if let Some(piece) = entry.get(0).and_then(Value::as_str) {
                check_piece(id as u64, piece)?;
            }
        }
    }
    let mut out = ChatMlStopTokens::default();
    let lookup = |piece: &str, declared: bool| -> Result<Option<u32>> {
        let vocab = &tokenizer["model"]["vocab"];
        let backend = vocab.get(piece).and_then(Value::as_u64).or_else(|| {
            vocab
                .as_array()?
                .iter()
                .position(|item| item.get(0).and_then(Value::as_str) == Some(piece))
                .map(|i| i as u64)
        });
        let entry = added.get(piece);
        if let (Some(&(id, _)), Some(other)) = (entry, backend) {
            ensure!(
                id == other,
                "added tokenizer entry conflicts with base vocabulary for {piece:?}"
            );
        }
        let id = match entry {
            Some(&(id, special)) if declared || special => Some(id),
            _ if declared => backend,
            _ => None,
        };
        id.map(bounded).transpose()
    };
    let add = |ids: &mut Vec<u32>, id: u64| -> Result<()> {
        let id = bounded(id)?;
        if !ids.contains(&id) {
            ids.push(id);
        }
        Ok(())
    };
    for &id in hello.into_iter().flat_map(|h| &h.eos_token_ids) {
        add(&mut out.endoftext, id.into())?;
    }
    // Model config is the fallback when neither a measured EOS nor a generation
    // override exists. In particular a padded embedding width cannot identify EOS.
    let eos = if out.endoftext.is_empty() {
        generation
            .get("eos_token_id")
            .filter(|v| !v.is_null())
            .or_else(|| model_config.get("eos_token_id").filter(|v| !v.is_null()))
    } else {
        None
    };
    if let Some(value) = eos {
        for n in value
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(std::slice::from_ref(value))
        {
            add(
                &mut out.endoftext,
                n.as_u64().context("invalid checkpoint eos_token_id")?,
            )?;
        }
    }
    if let Some(piece) = &eos_piece {
        if let Some(id) = lookup(piece, true)? {
            add(&mut out.endoftext, id.into())?;
        }
    }
    const ROLE_OPENERS: &[&str] = &[
        "<|im_start|>",
        "<|user|>",
        "<|assistant|>",
        "<|system|>",
        "<|tool|>",
        "<|start_header_id|>",
    ];
    for (ids, names) in [
        (&mut out.endoftext, &["<|endoftext|>"][..]),
        (
            &mut out.im_end,
            &["<|im_end|>", "<|end|>", "<|eot_id|>"][..],
        ),
        (&mut out.im_start, ROLE_OPENERS),
    ] {
        for &name in names {
            let declared = [&cfg, &special].into_iter().any(|doc| {
                doc["additional_special_tokens"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|v| token_text(v).as_deref() == Some(name))
            });
            if let Some(id) = lookup(name, declared)? {
                add(ids, id.into())?;
            }
        }
    }
    // Falcon templates also use role delimiters that consist of ordinary BPE
    // pieces. Match the complete decoded marker; none of its pieces is a stop.
    for &name in ROLE_OPENERS {
        let atomic = lookup(name, true)?.is_some_and(|id| out.im_start.contains(&id));
        if atomic
            || cfg["chat_template"]
                .as_str()
                .is_some_and(|template| template.contains(name))
        {
            ensure!(roles != RoleBoundaryRequirement::StopOnRoleToken || atomic,
                "atomic early stop unsupported for split role delimiter {name:?} in this custody suite");
            out.text_role_markers.push(name.to_owned());
        }
    }
    out.tool_call_open = lookup("<tool_call>", true)?.or(lookup("<|tool_call|>", false)?);
    out.tool_call_close = lookup("</tool_call>", true)?.or(lookup("<|/tool_call|>", false)?);
    Ok(out)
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
    stop_tokens: ChatMlStopTokens,
    explicit_model_family: Option<String>,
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
            .map(String::from)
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
            Some(_) | None => {
                let bank = select_active_bank_from_manifest(None, explicit_bank, has_mux)?;
                (PathBuf::from("none"), None, bank)
            }
        };

        let launch_opts = WorkerLaunchOptions {
            model_family: explicit_model_family.map(|s| s.trim().to_string()),
            ..Default::default()
        };
        let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
            model,
            Some(&spawn_cartridge_arg),
            &launch_opts,
        )
        .with_context(|| format!("failed spawning Qwen stdio worker for {model:?}"))?;
        let (stop_tokens, local_bpe_encoder) = worker_tokenizer(
            &mut worker,
            model,
            has_mux,
            RoleBoundaryRequirement::GradeDecoded,
        )?;
        let mux_sha =
            register_mux_sha256.or_else(|| register_mux.as_ref().and_then(compute_mux_spec_sha256));
        let mut out = Self::from_worker(
            model,
            stop_tokens,
            model_family,
            partition,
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
        stop_tokens: ChatMlStopTokens,
        model_family: String,
        partition: CategoryPartition,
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
            stop_tokens,
            explicit_model_family: None,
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
            worker,
        }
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
        let side_tokens = TwinSideTokenIds {
            prompt_token_ids: captured_prompt_token_ids,
            emitted_token_ids: reply.emitted_token_ids.clone(),
            raw_stop_token_id: reply.raw_stop_token_id,
            active_bank: Some(self.active_bank),
            register_mux_sha256: self.register_mux_sha256.clone(),
        };
        // Continuation-only observation: NEVER prepend `assistant_prefix` onto `reply.text`!
        Ok((
            self.stop_tokens.observe(
                reply.text,
                reply.emitted_token_ids,
                raw_stop_reason,
                reply.raw_stop_token_id,
                GenerationTokenBudget(max_new_tokens),
            ),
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
