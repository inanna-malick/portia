//! Live non-Nix `DeepSWE` Docker end-to-end verification gate (`Flense Station F1`):
//! - Verifies dereferenced static-`musl` `/opt/exo/bin/{portia-exo-guest, jj, rg, fd}` (`0` symlinks,
//!   `0` `PT_INTERP` dynamic linker headers),
//! - Mounts `-v <bundle>:/opt/exo/bin:ro` into local non-Nix `DeepSWE` container image
//!   `httpx-multipart-response-parsing__qmqxofx__verifier__trial-main:latest` without touching any
//!   `Blind-83` holdout tests or solutions,
//! - Executes a full multi-turn `run_single_gym_task_with_worker` episode exercising:
//!   * Container `ENV PATH` preservation (`/usr/local/bin/python3`, `/usr/local/bin/pytest`,
//!     `/opt/exo/bin/jj`, `0` `/nix/store` leak),
//!   * `Read -> Python -> Edit -> Commit (@scaffold) -> Fork (SpecTester ⋈ Implementer via generate_span_batch) -> Edit -> Bash -> Commit -> Respond -> OctoMerge -> Bash -> Commit -> Fold (splice_kv_slot) -> Respond`,
//!   * `job0_{actor}` KV-slot isolation + `drop_kv_slot` cleanup,
//!   * Self-contained `vcs_replay.jj.tar.gz` extraction (`restore_jj_replay_archive`),
//!   * Non-empty `model.patch` export + container leak check (`container_removed == true`),
//!   * `D1` `anchors.parquet + states.safetensors` bundle alignment (`0..N`) + `portia-lab trace {status, tree}` (`<= 200` tokens),
//!   * Separate airgapped verifier container (`run_separate_verifier_container`, `reward == 1.0`).

use half::bf16;
use portia_core::exo::{
    Collar4SpliceWireSpec, ExoChannel, ExoForkKind, ExoSpliceReceipt, KvSlotId,
    ParquetSafetensorsBundlePaths, ReplaySuffixSpan, SnapshotId, TmlReasoningEffort,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoRoleStance, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
};
use portia_exo::scheduler::estimate_charter_tokens;
use portia_exo::{
    BashRequest, BytePlusOneBpeEncoder, CommitRequest, EditRequest, ForkBootMode, ForkRequest,
    LineSpanSpec, NonEmptyVec, OwnedPathSet, ReadRequest, RespondRequest, SingleFileEdit,
    SubtaskSpec, WorkspaceRelPath, WorktreePosture,
};
use portia_exo_lab::lab_cli::trace_cli::{
    render_trace_subcommand, TraceSubcommand, MAX_TRACE_CLI_TOKENS,
};
use portia_exo_lab::{
    ensure_cached_verifier_image, preflight_gym_containers, restore_jj_replay_archive,
    run_single_gym_task_with_worker, stage_static_exo_bins_dir, verify_exo_static_bins_dir,
    verify_static_elf_binary, DeepSweTaskSpec, GymRunConfig, GymSuiteFilter, GymTraceDeck,
    GymVerifierVerdict, REQUIRED_EXO_STATIC_BINS,
};
use portia_runtime::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, PrefillOutcome, ReplayedSnapshotOutcome, Result as RuntimeResult,
    SampledTokenOutcome, SplicedKvSlotOutcome, WorkerTransport,
};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

const NON_NIX_DEEPSWE_IMAGE: &str =
    "httpx-multipart-response-parsing__qmqxofx__verifier__trial-main:latest";
const CAPTURE_SITES_COUNT: usize = 4;
const CAPTURE_HIDDEN_DIM: usize = 8;

#[derive(Debug, Clone)]
struct ScriptedDockerTurn {
    channel: ExoChannel,
    payload: String,
    thinking_md: String,
}

impl ScriptedDockerTurn {
    fn json<T: serde::Serialize>(channel: ExoChannel, req: &T) -> Self {
        Self {
            channel,
            payload: serde_json::to_string(req).expect("serialize tool request"),
            thinking_md: format!("## Plan\nExecute `{channel}` cleanly inside `/app`."),
        }
    }

    fn text(channel: ExoChannel, raw: impl Into<String>) -> Self {
        Self {
            channel,
            payload: raw.into(),
            thinking_md: format!("## Plan\nExecute `{channel}` cleanly inside `/app`."),
        }
    }
}

#[derive(Debug, Default)]
struct DeterministicDockerE2eWorker {
    active_slot: String,
    slot_prefills: BTreeMap<String, Vec<String>>,
    scripts_by_slot: BTreeMap<String, VecDeque<ScriptedDockerTurn>>,
    cloned_with_role_slots: Vec<(String, String, Option<CartridgeBank>)>,
    batched_calls: Vec<Vec<String>>,
    spliced_slots: Vec<(String, Collar4SpliceWireSpec)>,
    dropped_slots: Vec<String>,
    next_anchor_id: i64,
    mlp_in_bf16_bytes: Vec<u8>,
    resid_post_bf16_bytes: Vec<u8>,
}

impl DeterministicDockerE2eWorker {
    fn new() -> Self {
        Self {
            active_slot: "default".to_string(),
            ..Self::default()
        }
    }

    fn push_turn(&mut self, kv_slot: &str, turn: ScriptedDockerTurn) {
        self.scripts_by_slot
            .entry(kv_slot.to_string())
            .or_default()
            .push_back(turn);
    }

    fn append_anchor_row_to_safetensors(&mut self, st_path: &Path) -> RuntimeResult<i64> {
        let anchor_id = self.next_anchor_id;
        self.next_anchor_id += 1;

        let elems_per_row = CAPTURE_SITES_COUNT * CAPTURE_HIDDEN_DIM;
        for idx in 0..elems_per_row {
            let m_val = bf16::from_f32((anchor_id as f32) + (idx as f32) * 0.125);
            let r_val = bf16::from_f32((anchor_id as f32) * 2.0 + (idx as f32) * 0.25);
            self.mlp_in_bf16_bytes
                .extend_from_slice(&m_val.to_le_bytes());
            self.resid_post_bf16_bytes
                .extend_from_slice(&r_val.to_le_bytes());
        }

        let rows = usize::try_from(self.next_anchor_id).unwrap_or(0);
        let site_visits_i16: [i16; CAPTURE_SITES_COUNT] = [12, 24, 41, 47];
        let mut site_bytes = Vec::with_capacity(CAPTURE_SITES_COUNT * 2);
        for v in site_visits_i16 {
            site_bytes.extend_from_slice(&v.to_le_bytes());
        }

        if let Some(parent) = st_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }

        let mlp_view = TensorView::new(
            Dtype::BF16,
            vec![rows, CAPTURE_SITES_COUNT, CAPTURE_HIDDEN_DIM],
            &self.mlp_in_bf16_bytes,
        )
        .map_err(|e| std::io::Error::other(format!("mlp_in TensorView failed: {e}")))?;
        let resid_view = TensorView::new(
            Dtype::BF16,
            vec![rows, CAPTURE_SITES_COUNT, CAPTURE_HIDDEN_DIM],
            &self.resid_post_bf16_bytes,
        )
        .map_err(|e| std::io::Error::other(format!("resid_post TensorView failed: {e}")))?;
        let visits_view =
            TensorView::new(Dtype::I16, vec![CAPTURE_SITES_COUNT], &site_bytes)
                .map_err(|e| std::io::Error::other(format!("site_visits TensorView failed: {e}")))?;

        let tensors = [
            ("mlp_in", mlp_view),
            ("resid_post", resid_view),
            ("site_visits", visits_view),
        ];
        safetensors::serialize_to_file(tensors, None, st_path)
            .map_err(|e| std::io::Error::other(format!("serialize states.safetensors failed: {e}")))?;
        Ok(anchor_id)
    }
}

fn plain_ascii_tokens(text: &str) -> Vec<u32> {
    let v: Vec<u32> = text.bytes().map(|b| u32::from(b) + 1).collect();
    if v.is_empty() {
        vec![33]
    } else {
        v
    }
}

impl WorkerTransport for DeterministicDockerE2eWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> RuntimeResult<()> {
        self.slot_prefills.remove(&self.active_slot);
        Ok(())
    }

    fn reset_task_state(&mut self) -> RuntimeResult<()> {
        Ok(())
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.active_slot = kv_slot.to_string();
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> RuntimeResult<bool> {
        let hist = self
            .slot_prefills
            .get(src_slot)
            .cloned()
            .unwrap_or_default();
        self.slot_prefills.insert(dst_slot.to_string(), hist);
        Ok(true)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> RuntimeResult<ClonedKvSlotOutcome> {
        let existed = self.clone_kv_slot(src_slot, dst_slot)?;
        let seq_len: usize = reprefill_spans.iter().map(|s| s.token_ids.len()).sum();
        self.cloned_with_role_slots.push((
            src_slot.to_string(),
            dst_slot.to_string(),
            dst_role_bank,
        ));
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: src_slot.to_string(),
            dst_kv_slot: dst_slot.to_string(),
            existed,
            reprefilled: dst_role_bank.is_some() && !reprefill_spans.is_empty(),
            seq_len,
            prefix_sha256: None,
        })
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> RuntimeResult<bool> {
        self.dropped_slots.push(kv_slot.to_string());
        Ok(self.slot_prefills.remove(kv_slot).is_some())
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> RuntimeResult<InactiveSlotsPagedOutcome> {
        let paged_to_cpu_slots: Vec<KvSlotId> = self
            .slot_prefills
            .keys()
            .map(|s| KvSlotId::new(s.clone()))
            .filter(|k| !active_kv_slots.contains(k))
            .collect();
        Ok(InactiveSlotsPagedOutcome {
            paged_to_cpu_slots,
            resident_gpu_slots: active_kv_slots,
        })
    }

    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<PrefillOutcome> {
        if kv_disposition.should_reset_kv() {
            self.slot_prefills.remove(&self.active_slot);
        }
        let tokens = plain_ascii_tokens(chunk.as_str());
        self.slot_prefills
            .entry(self.active_slot.clone())
            .or_default()
            .push(chunk.into_inner());
        Ok(PrefillOutcome {
            token_ids: tokens,
            ..PrefillOutcome::default()
        })
    }

    fn sample_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<portia_core::GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> RuntimeResult<SampledTokenOutcome> {
        panic!("InklingExoIsaProtocol uses 1-RTT generate_span")
    }

    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _token_id: u32,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<ConsumeTokenOutcome> {
        panic!("InklingExoIsaProtocol uses 1-RTT generate_span")
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<GeneratedSpanOutcome> {
        let slot = spec
            .kv_slot
            .as_ref()
            .map_or_else(|| self.active_slot.clone(), |s| s.as_str().to_string());
        let scripted = self
            .scripts_by_slot
            .get_mut(&slot)
            .and_then(VecDeque::pop_front)
            .unwrap_or_else(|| panic!("no scripted turn remaining for slot `{slot}`"));

        assert!(
            spec.branches.iter().any(|b| b.channel == scripted.channel),
            "scripted channel `{}` is NOT open in branches {:?} for slot `{slot}`",
            scripted.channel,
            spec.branches.iter().map(|b| b.channel).collect::<Vec<_>>()
        );

        let visit41_anchor_id = match spec.states_safetensors_out.as_deref() {
            Some(st_path) if !spec.capture_anchor_kinds.is_empty() => {
                Some(self.append_anchor_row_to_safetensors(st_path)?)
            }
            _ => None,
        };

        let think_tokens = plain_ascii_tokens(&scripted.thinking_md);
        let mut payload_tokens = plain_ascii_tokens(&scripted.payload);
        payload_tokens.push(TOK_END_MESSAGE);

        let spans = vec![
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: spec.role_stance_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(spec.role_stance_bank),
                consumer_bank: spec.role_stance_bank,
                text: scripted.thinking_md.clone(),
                token_ids: think_tokens,
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: spec.orient_bank,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(spec.orient_bank),
                consumer_bank: CartridgeBank::ExoPayload(scripted.channel),
                text: scripted.channel.token_str().to_string(),
                token_ids: vec![scripted.channel.token_id()],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ExoPayload(scripted.channel)),
                consumer_bank: CartridgeBank::Base,
                text: format!("{}<|end_message|>", scripted.payload),
                token_ids: payload_tokens,
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            },
        ];

        let seq_len_after: usize = spans.iter().map(|s| s.token_ids.len()).sum();
        Ok(ExoIsaTurnOutput {
            thinking_budget_forced: false,
            channel: scripted.channel,
            pre_plan_channel: None,
            orient_thinking_md: scripted.thinking_md,
            plan_section_md: None,
            raw_payload: scripted.payload,
            injected_hud: None,
            thinking_truncated: false,
            payload_truncated: false,
            spans,
            seq_len_after,
            captured_sites: BTreeMap::new(),
            l23_clause_attn_mass: vec![0.42, 0.31],
            v41_whitened_max_lag4_cos: Some(0.24),
            visit41_anchor_id,
            states_blob_sha256: None,
            opcode_logits_13: std::collections::BTreeMap::new(),
            effective_seed: spec.sampling.seed,
            ..ExoIsaTurnOutput::default()
        })
    }

    fn generate_span_batch(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> RuntimeResult<Vec<GeneratedSpanOutcome>> {
        let slots: Vec<String> = specs
            .iter()
            .map(|s| {
                s.kv_slot
                    .as_ref()
                    .expect("batched sibling spec must carry explicit kv_slot")
                    .as_str()
                    .to_string()
            })
            .collect();
        self.batched_calls.push(slots);
        let mut outs = Vec::with_capacity(specs.len());
        for spec in specs {
            outs.push(self.generate_span(spec, capture)?);
        }
        Ok(outs)
    }

    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> RuntimeResult<Vec<portia_runtime::stdio_client::SpanBatchMemberOutcome>> {
        let outs = self.generate_span_batch(specs.clone(), capture)?;
        Ok(specs
            .into_iter()
            .zip(outs)
            .map(|(spec, outcome)| {
                portia_runtime::stdio_client::SpanBatchMemberOutcome::Committed {
                    slot_id: spec
                        .kv_slot
                        .map_or_else(|| self.active_slot.clone(), |s| s.as_str().to_string()),
                    output: Box::new(outcome),
                }
            })
            .collect())
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        let replayed: usize = suffix_spans.iter().map(|s| s.token_ids.len()).sum();
        Ok(ReplayedSnapshotOutcome {
            snapshot_id,
            prefix_unchanged_tokens,
            replayed_suffix_tokens: replayed,
            seq_len_after: prefix_unchanged_tokens + replayed,
        })
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        _save_post_splice_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<SplicedKvSlotOutcome> {
        let rep_tokens: usize = replacement_spans.iter().map(|s| s.token_ids.len()).sum();
        self.spliced_slots.push((self.active_slot.clone(), splice));
        let seq_len_after = splice
            .prefix_unchanged_tokens
            .saturating_sub(splice.collar_tokens)
            + rep_tokens;
        Ok(SplicedKvSlotOutcome {
            receipt: ExoSpliceReceipt {
                regime: splice.regime,
                prefix_unchanged_tokens: splice.prefix_unchanged_tokens,
                old_suffix_start_token: splice.old_suffix_start_token,
                new_suffix_start_token: splice.new_suffix_start_token,
                collar_recompute_tokens: splice.collar_tokens,
                tokens_saved: 48,
            },
            seq_len_after,
        })
    }
}

fn owned_prefixes(paths: &[&str]) -> OwnedPathSet {
    let set: BTreeSet<WorkspaceRelPath> = paths
        .iter()
        .map(|p| WorkspaceRelPath::new(*p).expect("valid rel path"))
        .collect();
    OwnedPathSet::Prefixes(set)
}

fn docker_and_non_nix_image_available() -> bool {
    let info_ok = Command::new("docker")
        .arg("info")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !info_ok {
        return false;
    }
    Command::new("docker")
        .args(["image", "inspect", NON_NIX_DEEPSWE_IMAGE])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn ensure_staged_static_musl_bundle(dest_bundle: &Path) -> PathBuf {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors().nth(3)
        .expect("workspace root");
    let target_root = std::env::var("CARGO_TARGET_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| ws_root.join("target"));
    let prebuilt_bundle = target_root.join("exo-static-bins");
    let musl_guest = target_root.join("x86_64-unknown-linux-musl/release/portia-exo-guest");

    if prebuilt_bundle.is_dir() && verify_exo_static_bins_dir(&prebuilt_bundle).is_ok() {
        return stage_static_exo_bins_dir(
            &prebuilt_bundle,
            &prebuilt_bundle.join("portia-exo-guest"),
            dest_bundle,
        )
        .expect("re-stage dereferenced static-musl bundle");
    }

    if let Ok(tools_dir) = std::env::var("EXO_STATIC_TOOLS_DIR") {
        let tools_path = PathBuf::from(tools_dir.trim());
        if tools_path.is_dir() && musl_guest.is_file() {
            return stage_static_exo_bins_dir(&tools_path, &musl_guest, dest_bundle)
                .expect("stage from EXO_STATIC_TOOLS_DIR + musl portia-exo-guest");
        }
    }

    // Build static-musl `portia-exo-guest` via `nix/static-bins.nix` when invoked on a clean target dir.
    let static_nix = ws_root.join("nix/static-bins.nix");
    let build_status = Command::new("nix-shell")
        .arg(&static_nix)
        .arg("--run")
        .arg(format!(
            "CARGO_BUILD_JOBS=2 cargo build --release --target x86_64-unknown-linux-musl -p portia-sandbox --bin portia-exo-guest && mkdir -p {:?} && cp -fL \"$EXO_STATIC_TOOLS_DIR/jj\" \"$EXO_STATIC_TOOLS_DIR/rg\" \"$EXO_STATIC_TOOLS_DIR/fd\" \"${{CARGO_TARGET_DIR:-target}}/x86_64-unknown-linux-musl/release/portia-exo-guest\" {:?}/ && chmod 0755 {:?}/*",
            dest_bundle, dest_bundle, dest_bundle
        ))
        .current_dir(ws_root)
        .status()
        .expect("invoke nix-shell nix/static-bins.nix");
    assert!(
        build_status.success(),
        "nix-shell nix/static-bins.nix static-musl build failed"
    );
    verify_exo_static_bins_dir(dest_bundle).expect("verify freshly built static-musl bundle");
    dest_bundle.to_path_buf()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_non_nix_deepswe_docker_e2e_full_trajectory_and_verifier_gate() {
    if !docker_and_non_nix_image_available() {
        assert!(
            std::env::var("PORTIA_REQUIRE_LIVE_DOCKER_E2E").as_deref() != Ok("1"),
            "PORTIA_REQUIRE_LIVE_DOCKER_E2E=1 set, but docker daemon or {NON_NIX_DEEPSWE_IMAGE} is unavailable"
        );
        eprintln!(
            "Skipping live_non_nix_deepswe_docker_e2e_full_trajectory_and_verifier_gate: docker daemon or {NON_NIX_DEEPSWE_IMAGE} unavailable"
        );
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let staged_bins = ensure_staged_static_musl_bundle(&tmp.path().join("exo-static-bins"));

    // 1. Assert `0` symlinks and `0` `PT_INTERP` headers across `{portia-exo-guest, jj, rg, fd}`:
    verify_exo_static_bins_dir(&staged_bins)
        .expect("staged /opt/exo/bin bundle must pass pure-Rust static ELF check");
    for bin_name in REQUIRED_EXO_STATIC_BINS {
        let p = staged_bins.join(bin_name);
        let meta = std::fs::symlink_metadata(&p).expect("symlink_metadata");
        assert!(
            !meta.file_type().is_symlink(),
            "{bin_name} must be a dereferenced regular file, never a symlink"
        );
        verify_static_elf_binary(&p).expect("0 PT_INTERP static ELF");
    }

    // 2. Build & preflight a synthetic non-Nix verifier image under `<deepswe_root>/tasks/<task_id>/tests` (`0` Blind-83 holdout access!):
    let task_id = "e2e-non-nix-httpx-probe";
    let deepswe_root = tmp.path().join("synthetic_deepswe_root");
    let verifier_tests_dir = deepswe_root.join("tasks").join(task_id).join("tests");
    std::fs::create_dir_all(&verifier_tests_dir).expect("mkdir synthetic_verifier_tests");
    std::fs::write(
        verifier_tests_dir.join("test.sh"),
        concat!(
            "#!/bin/bash\n",
            "set -euo pipefail\n",
            "mkdir -p /logs/verifier\n",
            "cd /app\n",
            "test ! -d /nix/store\n",
            "which python3\n",
            "which pytest\n",
            "git apply /logs/artifacts/model.patch\n",
            "pytest -q tests/test_exo_non_nix_probe.py\n",
            "echo '{\"reward\": 1}' > /logs/verifier/reward.json\n",
        ),
    )
    .expect("write synthetic verifier test.sh");

    let verifier_image =
        ensure_cached_verifier_image(task_id, NON_NIX_DEEPSWE_IMAGE, &verifier_tests_dir)
            .await
            .expect("build cached non-Nix verifier image");

    // 3. Script a full multi-actor trajectory under `kv_slot_prefix = Some("job0")`:
    let mut worker = DeterministicDockerE2eWorker::new();

    // Root Turn 0: `Read` real `httpx/__init__.py` inside `/app` via static-musl `portia-exo-guest`.
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Read,
            &ReadRequest {
                spans: NonEmptyVec::singleton(LineSpanSpec {
                    path: WorkspaceRelPath::new("httpx/__init__.py").expect("path"),
                    lo: Some(1),
                    hi: Some(25),
                }),
            },
        ),
    );

    // Root Turn 1: `Python` verifying non-Nix container `ENV PATH` preservation (`/usr/local/bin/python3`,
    // `/usr/local/bin/pytest`, `/opt/exo/bin/jj`, `import httpx, pytest`, `0` `/nix/store` leak!).
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::text(
            ExoChannel::Python,
            concat!(
                "import os, shutil, sys, httpx, pytest\n",
                "env_path = os.environ.get('PATH', '')\n",
                "assert '/opt/exo/bin' in env_path, f'missing /opt/exo/bin in {env_path}'\n",
                "assert '/usr/local/bin' in env_path, f'missing container /usr/local/bin in {env_path}'\n",
                "assert '/nix/store' not in env_path, f'host NixOS PATH leaked into container: {env_path}'\n",
                "assert not os.path.exists('/nix/store'), 'container must not have /nix/store'\n",
                "assert sys.executable.startswith('/usr/local/bin/python'), f'unexpected python: {sys.executable}'\n",
                "assert shutil.which('pytest') == '/usr/local/bin/pytest', f'unexpected pytest: {shutil.which(\"pytest\")}'\n",
                "assert shutil.which('jj') == '/opt/exo/bin/jj', f'unexpected jj: {shutil.which(\"jj\")}'\n",
                "print('NON_NIX_CONTAINER_ENV_OK', sys.executable, shutil.which('pytest'))\n",
            ),
        ),
    );

    // Root Turn 2: `Edit` creating `@scaffold` module `httpx/_exo_non_nix_probe.py`.
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::from_head_tail(SingleFileEdit {
                    path: WorkspaceRelPath::new("httpx/_exo_non_nix_probe.py").expect("path"),
                    old: String::new(),
                    new: concat!(
                        "def parse_boundary_params(header_value: str) -> dict[str, str]:\n",
                        "    \"\"\"Parse semicolon-delimited key=value parameters after media type.\"\"\"\n",
                        "    raise NotImplementedError\n",
                    )
                    .to_string(),
                    replace_all: false,
                }, [SingleFileEdit {
                    path: WorkspaceRelPath::new("tests/test_exo_probe_contract.py").expect("path"),
                    old: String::new(),
                    new: concat!(
                        "from inspect import signature\n",
                        "from httpx._exo_non_nix_probe import parse_boundary_params\n\n",
                        "def test_signature():\n",
                        "    assert list(signature(parse_boundary_params).parameters) == ['header_value']\n\n",
                        "def test_single_boundary():\n",
                        "    assert parse_boundary_params('multipart/form-data; boundary=xyz') == {'boundary': 'xyz'}\n",
                    ).to_string(),
                    replace_all: false,
                }]),
            },
        ),
    );

    // Root Turn 3: `Commit` sealing `@scaffold` (`DirtyUnverified -> VerifiedDiff`, unsealing `Fork`).
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@scaffold parse_boundary_params contract".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "pytest".into(),
                    ["-q".into(), "tests/test_exo_probe_contract.py::test_signature".into()],
                ),
            },
        ),
    );

    // Root Turn 4: `Fork` (`SpecTester` ⋈ `Implementer`, stepped concurrently via `generate_span_batch`!).
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::from_head_tail(
                    SubtaskSpec {
                        name: "tests/probe".to_string(),
                        role_stance: ExoRoleStance::SpecTester,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["tests"]),
                        contract: "Write tests/test_exo_non_nix_probe.py verifying parse_boundary_params."
                            .to_string(),
                        effort: None,
                    },
                    [SubtaskSpec {
                        name: "impl/probe".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["httpx/_exo_non_nix_probe.py"]),
                        contract: "Implement parse_boundary_params in httpx/_exo_non_nix_probe.py."
                            .to_string(),
                        effort: None,
                    }],
                ),
            },
        ),
    );

    // `SpecTester` (`job0_tests+probe`): `Edit -> Bash -> Commit -> Respond`.
    worker.push_turn(
        "job0_tests+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("tests/test_exo_non_nix_probe.py").expect("path"),
                    old: String::new(),
                    new: concat!(
                        "from httpx._exo_non_nix_probe import parse_boundary_params\n\n",
                        "def test_callable_contract() -> None:\n",
                        "    from inspect import signature\n",
                        "    assert list(signature(parse_boundary_params).parameters) == ['header_value']\n\n",
                        "def test_empty_and_plain_media_type() -> None:\n",
                        "    assert parse_boundary_params('') == {}\n",
                        "    assert parse_boundary_params('multipart/form-data') == {}\n\n",
                        "def test_quoted_and_trimmed_parameters() -> None:\n",
                        "    got = parse_boundary_params('multipart/form-data; boundary=\"abc-123\"; charset = utf-8 ')\n",
                        "    assert got == {'boundary': 'abc-123', 'charset': 'utf-8'}\n",
                    )
                    .to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "job0_tests+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "python3 -m py_compile tests/test_exo_non_nix_probe.py".to_string(),
                timeout_ms: Some(15_000),
            },
        ),
    );
    worker.push_turn(
        "job0_tests+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@spec unit tests for parse_boundary_params".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "pytest".into(),
                    ["-q".into(), "tests/test_exo_non_nix_probe.py::test_callable_contract".into()],
                ),
            },
        ),
    );
    worker.push_turn(
        "job0_tests+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "added unit tests in tests/test_exo_non_nix_probe.py".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("tests/test_exo_non_nix_probe.py").expect("path"),
                ],
            },
        ),
    );

    // `Implementer` (`job0_impl+probe`): `Edit -> Bash -> Commit -> Respond`.
    worker.push_turn(
        "job0_impl+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("httpx/_exo_non_nix_probe.py").expect("path"),
                    old: "    raise NotImplementedError".to_string(),
                    new: concat!(
                        "    parts = [seg.strip() for seg in header_value.split(';')[1:] if seg.strip()]\n",
                        "    out: dict[str, str] = {}\n",
                        "    for part in parts:\n",
                        "        if '=' not in part:\n",
                        "            continue\n",
                        "        k, v = part.split('=', 1)\n",
                        "        k_clean = k.strip().lower()\n",
                        "        v_clean = v.strip()\n",
                        "        if len(v_clean) >= 2 and v_clean[0] == '\"' and v_clean[-1] == '\"':\n",
                        "            v_clean = v_clean[1:-1]\n",
                        "        if k_clean:\n",
                        "            out[k_clean] = v_clean\n",
                        "    return out",
                    )
                    .to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "job0_impl+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "python3 -c \"from httpx._exo_non_nix_probe import parse_boundary_params; assert parse_boundary_params('multipart/form-data; boundary=xyz') == {'boundary': 'xyz'}\"".to_string(),
                timeout_ms: Some(15_000),
            },
        ),
    );
    worker.push_turn(
        "job0_impl+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@impl parse_boundary_params implementation".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "pytest".into(),
                    ["-q".into(), "tests/test_exo_probe_contract.py::test_single_boundary".into()],
                ),
            },
        ),
    );
    worker.push_turn(
        "job0_impl+probe",
        ScriptedDockerTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "implemented parse_boundary_params in httpx/_exo_non_nix_probe.py"
                    .to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("httpx/_exo_non_nix_probe.py").expect("path"),
                ],
            },
        ),
    );

    // Post-`OctoMerge` on `job0_root` (`IntegrationUnverified` -> `Bash` `pytest` -> `Commit` -> `Fold` -> `Respond`):
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "pytest -q tests/test_exo_non_nix_probe.py".to_string(),
                timeout_ms: Some(30_000),
            },
        ),
    );
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@integrated verified parse_boundary_params".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "pytest".to_string(),
                    [
                        "-q".to_string(),
                        "tests/test_exo_non_nix_probe.py".to_string(),
                    ],
                ),
            },
        ),
    );
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::text(
            ExoChannel::Fold,
            "ctx.keep_goal().h2(\"Verified\", \"OctoMerge + pytest green in non-Nix container\").keep_last_turns(2).build()",
        ),
    );
    worker.push_turn(
        "job0_root",
        ScriptedDockerTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "implemented and verified parse_boundary_params in non-Nix DeepSWE container"
                    .to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("httpx/_exo_non_nix_probe.py").expect("path"),
                    WorkspaceRelPath::new("tests/test_exo_non_nix_probe.py").expect("path"),
                ],
            },
        ),
    );

    let bundle_dir = tmp.path().join("d1_bundle");
    let turns_jsonl = bundle_dir.join("turns_stream.jsonl");
    let sqlite_db = bundle_dir.join("trace.sqlite");
    let artifacts_root = tmp.path().join("artifacts");

    let cfg = GymRunConfig {
        deepswe_tasks_dir: Some(deepswe_root.clone()),
        suite: GymSuiteFilter::SingleTask(task_id.to_string()),
        model: "thinkingmachines/Inkling-2-Mini".to_string(),
        effort: TmlReasoningEffort::XHigh099,
        max_turns: 32,
        jobs: 1,
        capture_bundle_dir: Some(bundle_dir.clone()),
        turns_stream_jsonl: Some(turns_jsonl.clone()),
        sqlite_trace_db: Some(sqlite_db.clone()),
        ..GymRunConfig::default()
    };

    let task_spec = DeepSweTaskSpec {
        task_id: task_id.to_string(),
        task_image: NON_NIX_DEEPSWE_IMAGE.to_string(),
        verifier_image: Some(verifier_image),
        workdir: "/app".to_string(),
        base_git_rev: Some("b5addb6".to_string()),
        instruction_markdown: "Implement `parse_boundary_params(header_value: str) -> dict[str, str]` in `httpx/_exo_non_nix_probe.py` and unit tests in `tests/test_exo_non_nix_probe.py`.".to_string(),
        agent_timeout_secs: 180,
        verifier_timeout_secs: 180,
        cpus: 2,
        memory_mb: 4096,
    };

    preflight_gym_containers(std::slice::from_ref(&task_spec), Some(&deepswe_root))
        .await
        .expect("Episode-0 preflight must resolve <deepswe_root>/tasks/<task_id>/tests");
    preflight_gym_containers(
        std::slice::from_ref(&task_spec),
        Some(&deepswe_root.join("tasks")),
    )
    .await
    .expect("Episode-0 preflight must also resolve <deepswe_root>/tasks");

    let trace_deck = GymTraceDeck::open(Some(&turns_jsonl), Some(&sqlite_db))
        .await
        .expect("open GymTraceDeck");

    let packet = run_single_gym_task_with_worker(
        &mut worker,
        task_spec,
        &cfg,
        Arc::new(BytePlusOneBpeEncoder),
        None,
        Some(&staged_bins),
        &artifacts_root,
        Some(&trace_deck),
        Some("job0".to_string()),
    )
    .await
    .expect("live non-Nix DeepSWE Docker E2E episode must succeed");

    // 4. Verify episode posture, turn count (`9` root + `4` SpecTester + `4` Implementer = `17`),
    //    concurrent `generate_span_batch` (`batch_size == 2`), `Fold` KV splice, and `drop_kv_slot`:
    assert_eq!(packet.turns_executed, 17);
    assert_eq!(
        packet.final_epistemic_state.posture,
        WorktreePosture::VerifiedDiff
    );
    assert!(
        packet.actor_turn_records.iter().all(|r| r.outcome_ok),
        "every turn across root, SpecTester, and Implementer must succeed cleanly: {:?}",
        packet.actor_turn_records
    );
    assert!(
        worker.batched_calls.iter().any(|slots| slots.len() == 2
            && slots.contains(&"job0_tests+probe".to_string())
            && slots.contains(&"job0_impl+probe".to_string())),
        "siblings must step concurrently via generate_span_batch with job0_ slot prefixes: {:?}",
        worker.batched_calls
    );
    assert!(
        !worker.spliced_slots.is_empty(),
        "Fold turn must execute Collar4 splice_kv_slot on job0_root"
    );
    assert!(
        worker.dropped_slots.contains(&"job0_root".to_string())
            && worker.dropped_slots.contains(&"job0_tests+probe".to_string())
            && worker.dropped_slots.contains(&"job0_impl+probe".to_string()),
        "all episode KV slots must be dropped cleanly: {:?}",
        worker.dropped_slots
    );

    // 5. Verify `model.patch`, container removal (`0` leaked task containers), and separate verifier (`reward == 1.0`):
    assert!(packet.patch_receipt.patch_bytes > 0, "model.patch must be non-empty");
    assert!(packet.patch_receipt.container_removed, "task container must be removed");
    let patch_text =
        std::fs::read_to_string(&packet.patch_receipt.patch_path).expect("read model.patch");
    assert!(patch_text.contains("httpx/_exo_non_nix_probe.py"));
    assert!(patch_text.contains("tests/test_exo_non_nix_probe.py"));

    let ps_out = Command::new("docker")
        .args([
            "ps",
            "-a",
            "--filter",
            &format!("name={}", packet.patch_receipt.container_id),
            "--format",
            "{{.Names}}",
        ])
        .output()
        .expect("docker ps -a");
    assert!(
        String::from_utf8_lossy(&ps_out.stdout).trim().is_empty(),
        "task container must not remain in docker ps -a"
    );

    let vr = packet
        .verifier_receipt
        .as_ref()
        .expect("separate verifier receipt must be present");
    assert_eq!(vr.verdict, GymVerifierVerdict::Passed);
    assert!((vr.reward - 1.0).abs() < 1e-9);

    // 6. Verify self-contained `vcs_replay.jj.tar.gz` offline extraction (`restore_jj_replay_archive`):
    let archive_path = packet
        .patch_receipt
        .jj_replay_archive_path
        .as_ref()
        .expect("vcs_replay.jj.tar.gz must be archived before container teardown");
    assert!(archive_path.is_file());
    let offline_restore_dir = tmp.path().join("offline_jj_restore");
    restore_jj_replay_archive(archive_path, &offline_restore_dir)
        .expect("restore_jj_replay_archive offline");
    let jj_log = Command::new(staged_bins.join("jj"))
        .args(["log", "--no-graph", "-T", "description ++ \"\\n\""])
        .current_dir(&offline_restore_dir)
        .env("JJ_USER", "Exo")
        .env("JJ_EMAIL", "exo@portia.local")
        .output()
        .expect("offline jj log");
    assert!(jj_log.status.success(), "offline jj log failed");
    let log_text = String::from_utf8_lossy(&jj_log.stdout);
    assert!(
        log_text.contains("@scaffold") && log_text.contains("@integrated"),
        "restored jj archive must preserve episode DAG commits: {log_text}"
    );

    // 7. Verify `D1` `anchors.parquet ⋈ states.safetensors` bundle alignment (`0..17`) and `portia-lab trace`:
    let bundle_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&bundle_dir);
    assert!(bundle_paths.anchors_parquet.is_file(), "anchors.parquet must exist");
    assert!(
        bundle_paths.states_safetensors.is_file(),
        "states.safetensors must exist"
    );
    let st_raw = std::fs::read(&bundle_paths.states_safetensors).expect("read states.safetensors");
    let st = SafeTensors::deserialize(&st_raw).expect("deserialize states.safetensors");
    let mlp_t = st.tensor("mlp_in").expect("mlp_in tensor");
    let resid_t = st.tensor("resid_post").expect("resid_post tensor");
    assert_eq!(mlp_t.dtype(), Dtype::BF16);
    assert_eq!(
        mlp_t.shape(),
        &[17, CAPTURE_SITES_COUNT, CAPTURE_HIDDEN_DIM]
    );
    assert_eq!(
        resid_t.shape(),
        &[17, CAPTURE_SITES_COUNT, CAPTURE_HIDDEN_DIM]
    );

    let status_md = render_trace_subcommand(&TraceSubcommand::Status {
        bundle_dir: Some(bundle_dir.clone()),
        sqlite_db: None,
        jsonl: None,
    })
    .expect("trace status on D1 bundle");
    assert!(
        estimate_charter_tokens(&status_md) <= MAX_TRACE_CLI_TOKENS,
        "trace status exceeded 200-token cap:\n{status_md}"
    );
    assert!(status_md.contains("100.0"), "trace status must report 100% pass:\n{status_md}");

    let tree_md = render_trace_subcommand(&TraceSubcommand::Tree {
        task: task_id.to_string(),
        bundle_dir: Some(bundle_dir),
        sqlite_db: Some(sqlite_db),
        jsonl: None,
    })
    .expect("trace tree on D1 bundle");
    assert!(
        estimate_charter_tokens(&tree_md) <= MAX_TRACE_CLI_TOKENS,
        "trace tree exceeded 200-token cap:\n{tree_md}"
    );
    assert!(
        tree_md.contains("root") && tree_md.contains("tests/probe") && tree_md.contains("impl/probe"),
        "trace tree must include root + forked actors:\n{tree_md}"
    );

    println!(
        "LIVE_NON_NIX_DEEPSWE_E2E_PASS: image={} turns={} patch_bytes={} reward={} archive={}",
        NON_NIX_DEEPSWE_IMAGE,
        packet.turns_executed,
        packet.patch_receipt.patch_bytes,
        vr.reward,
        archive_path.display()
    );
}
