//! Station `U3` integration & `proptest` suite for `portia-lab gym`:
//! - Stratified repo-disjoint `Dev-30 ⊥ Blind-83` vault + `5`-fold leave-repo-out CV (`0` repo leaks)
//!   and `--unseal-blind-83` cliff guard (`GymManifestError::BlindVaultSealed`),
//! - verbatim task instructions on the Exo user wire,
//! - `run_actor_scheduler_gym_episode` streaming `(actor_id, turn_id, channel, bank_spans, jj_op_id, rng_seed)`
//!   to `turns_stream.jsonl` + `sqlx` SQLite (`exo_episodes`, `exo_turns`),
//! - `bisect_jj_milestones` (`O(log_2 M)` `jj op restore` milestone bisector),
//! - 1-RTT `GenerateDeflatedSiblings` (`mine_visit41_siblings_at_turn`) `.safetensors`
//!   basis persistence, `k_div = first_diff(Pass, Fail)`, `FirstUnforcedLocus`, & `MissingVisit41Capture`.

use portia_compiler_inkling::{EMPIRICAL_OUTLIER_COORDS, INKLING_HIDDEN_SIZE};
use portia_core::coords::CapturedLayerState;
use portia_core::exo::{
    ExoChannel, ReplaySuffixSpan, SnapshotId, TmlReasoningEffort, TOK_CONTENT_THINKING,
    TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{
    ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, ExoIsaTurnOutput, ExoIsaTurnRequestSpec,
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, CoalgebraDomainEnv, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
};
use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
use portia_exo::scheduler::ActorTurnStreamRecord;
use portia_exo::{
    flatten_token_tape, ActorId, BashRequest, BytePlusOneBpeEncoder, CommitRequest, EditRequest,
    ExoEpisodeState, ExoEpistemicState, ExoRoleStance, ExoToolCall, ExoToolOutcome, LineSpanSpec,
    NonEmptyVec, ReadRequest, RespondRequest, SingleFileEdit, TurnId, WorkspaceLease,
    WorkspaceRelPath, WorktreePosture,
};
use portia_exo_lab::{
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    bisect_jj_milestones, build_deflation_wire_spec_safetensors, canonical_deepswe_113_vault,
    compute_k_div_first_diff, extract_jj_milestones_from_turns, extract_repo_slug,
    is_verified_nonempty_diff_sibling_outcome, mine_visit41_siblings_at_turn, SiblingDiscovery, SiblingMiningRequest,
    partition_tasks_leave_repo_out, persist_deflation_basis_safetensors,
    read_deflation_basis_safetensors, resolve_plain_bpe_encoder_for_model,
    restore_jj_replay_archive, run_actor_scheduler_gym_episode,
    visit41_site_coord, DeepSweTaskManifest, DeepSweTaskSpec, ExoEpisodeRow, GymEpisodeFinalizer,
    GymError, GymManifestError, GymRunConfig, GymSuiteFilter, GymTraceDeck, Visit41WhiteningSpec,
    all_deepswe_113_task_ids, canary_5_task_ids, DEEPSWE_MANIFEST_SCHEMA_VERSION,
    JJ_REPLAY_ARCHIVE_FILENAME, LEAVE_REPO_OUT_FOLD_COUNT,
};
use portia_runtime::{
    CaptureRequest, ConsumeTokenOutcome, GeneratedSpanOutcome, PrefillOutcome,
    ReplayedSnapshotOutcome, Result as RuntimeResult, SampledTokenOutcome, WorkerFatalError,
    WorkerTransport,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

fn unittest_commit(message: &str, test: &str) -> CommitRequest {
    CommitRequest {
        message: message.into(),
        verify_cmd: NonEmptyVec::from_head_tail("python3".into(), ["-m".into(), "unittest".into(), test.into()]),
    }
}

fn init_local_git_repo(root: &Path, files: &[(&str, &str)]) {
    std::fs::create_dir_all(root).expect("mkdir");
    for (rel, body) in files {
        let full = root.join(rel);
        if let Some(p) = full.parent() {
            std::fs::create_dir_all(p).expect("mkdir parent");
        }
        std::fs::write(full, body.as_bytes()).expect("write seed");
    }
    for args in [
        &["init", "-q"][..],
        &["add", "."][..],
        &["commit", "-q", "-m", "base"][..],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .env("GIT_AUTHOR_NAME", "Exo")
            .env("GIT_AUTHOR_EMAIL", "exo@local")
            .env("GIT_COMMITTER_NAME", "Exo")
            .env("GIT_COMMITTER_EMAIL", "exo@local")
            .output()
            .expect("git");
        assert!(out.status.success(), "git {args:?} failed");
    }
}

fn ascii_bpe(s: &str) -> Vec<u32> {
    let v: Vec<u32> = s.bytes().map(|b| u32::from(b) + 1).collect();
    if v.is_empty() {
        vec![33]
    } else {
        v
    }
}

fn build_mock_turn_output(
    spec: &ExoIsaTurnRequestSpec,
    channel: ExoChannel,
    thinking_md: String,
    raw_payload: String,
    v41_vec: &[f32],
    anchor_id: Option<i64>,
) -> ExoIsaTurnOutput {
    let think_toks = ascii_bpe(&thinking_md);
    let mut payload_toks = ascii_bpe(&raw_payload);
    payload_toks.push(TOK_END_MESSAGE);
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
            text: thinking_md.clone(),
            token_ids: think_toks,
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
            consumer_bank: CartridgeBank::ExoPayload(channel),
            text: channel.token_str().to_string(),
            token_ids: vec![channel.token_id()],
        },
        PenSpanRecord {
            thinking_budget_forced: false,
            step_index: 4,
            phase: RelayPhase::PayloadBody,
            pen: PenOwner::PayloadPen,
            producer_bank: Some(CartridgeBank::ExoPayload(channel)),
            consumer_bank: CartridgeBank::Base,
            text: format!("{raw_payload}<|end_message|>"),
            token_ids: payload_toks,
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
    let mut captured_sites = BTreeMap::new();
    if !v41_vec.is_empty() {
        let v64: Vec<f64> = v41_vec.iter().map(|&x| f64::from(x)).collect();
        captured_sites.insert(
            visit41_site_coord(),
            CapturedLayerState {
                pre_mlp: v64.clone(),
                residual: Some(v64),
            },
        );
    }
    let seq_len_after = spans.iter().map(|s| s.token_ids.len()).sum();
    ExoIsaTurnOutput {
        thinking_budget_forced: false,
        channel,
        pre_plan_channel: None,
        orient_thinking_md: thinking_md,
        plan_section_md: None,
        raw_payload,
        injected_hud: None,
        thinking_truncated: false,
        payload_truncated: false,
        spans,
        seq_len_after,
        captured_sites,
        l23_clause_attn_mass: Vec::new(),
        v41_whitened_max_lag4_cos: anchor_id.map(|_| 0.08),
        visit41_anchor_id: anchor_id,
        states_blob_sha256: None,
        opcode_logits_13: std::collections::BTreeMap::new(),
        effective_seed: spec.sampling.seed,
        ..ExoIsaTurnOutput::default()
    }
}

/// Shared mock worker supporting both multi-turn `ActorScheduler` episodes and 1-RTT
/// `GenerateDeflatedSiblings` (plus optional `UnknownOp` fallback for `MissingVisit41Capture` tests).
#[derive(Debug, Default)]
struct GymMockWorker {
    prefills: Vec<String>,
    accept_batch_prefill: bool,
    batch_prefill_tokens: usize,
    reset_session_calls: usize,
    turns: VecDeque<(ExoChannel, String, String, Vec<f32>)>,
    replayed_snapshots: Vec<(SnapshotId, usize)>,
    replayed_shas: Vec<Option<String>>,
    fail_replay_from_snapshot: bool,
    deflated_requests: Vec<ExoDeflatedSiblingsRequest>,
    generate_span_calls: usize,
    abort_on_thinking_budget: bool,
    planned_deflated_siblings: Vec<(ExoChannel, String, String)>,
    basis_rows_to_write: Vec<Vec<f32>>,
    reported_basis_rank: usize,
    force_unknown_deflated_op: bool,
    stream_d1_states: bool,
}

impl GymMockWorker {
    fn queue_turn(
        &mut self,
        channel: ExoChannel,
        thinking_md: impl Into<String>,
        payload: impl Into<String>,
        visit41_vec: Vec<f32>,
    ) {
        self.turns
            .push_back((channel, thinking_md.into(), payload.into(), visit41_vec));
    }
}

impl WorkerTransport for GymMockWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }
    fn reset_session(&mut self) -> RuntimeResult<()> {
        self.reset_session_calls += 1;
        Ok(())
    }
    fn prefill_token_batches(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        batches: &[Vec<u32>],
        _kv_disposition: KvPrefillDisposition,
    ) -> RuntimeResult<()> {
        if !self.accept_batch_prefill {
            return Err(WorkerFatalError::UnsupportedTokenBatchReplay.into());
        }
        self.batch_prefill_tokens += batches.iter().map(Vec::len).sum::<usize>();
        Ok(())
    }
    fn reset_task_state(&mut self) -> RuntimeResult<()> {
        Ok(())
    }
    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: NormalizedWireChunk,
        _kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<PrefillOutcome> {
        let toks = ascii_bpe(chunk.as_str());
        self.prefills.push(chunk.into_inner());
        Ok(PrefillOutcome {
            token_ids: toks,
            ..PrefillOutcome::default()
        })
    }
    fn sample_token(
        &mut self,
        _b: CartridgeBank,
        _p: PenOwner,
        _ph: RelayPhase,
        _a: Option<Vec<u32>>,
        _g: Option<portia_core::GrammarCartridgeSpec>,
        _sampling: Option<portia_runtime::ThinkingSampling>,
    ) -> RuntimeResult<SampledTokenOutcome> {
        panic!("unused")
    }
    fn consume_token(
        &mut self,
        _b: CartridgeBank,
        _p: PenOwner,
        _t: u32,
        _c: &CaptureRequest,
    ) -> RuntimeResult<ConsumeTokenOutcome> {
        panic!("unused")
    }
    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<GeneratedSpanOutcome> {
        self.generate_span_calls += 1;
        if self.abort_on_thinking_budget {
            assert_eq!(spec.thinking_budget_policy, portia_core::ThinkingBudgetPolicy::AbortOnBudget);
            return Err(portia_runtime::RuntimeError::ThinkingBudgetAborted {
                phase: portia_core::exo::ExoThinkingPhase::ThinkingBody,
                budget: spec.max_orient_thinking_tokens, slot_id: None,
            });
        }
        let (channel, thinking_md, raw_payload, v41_vec) =
            self.turns.pop_front().expect("queued turn");
        let streamed_aid = if self.stream_d1_states {
            if let Some(ref st_path) = spec.states_safetensors_out {
                use portia_compiler_inkling::d1_bundle::states_io::{
                    write_states_safetensors_atomic, D1StatesTensors,
                };
                let d = v41_vec.len().max(1);
                let next_states = if st_path.is_file()
                    && std::fs::metadata(st_path).is_ok_and(|m| m.len() > 0)
                {
                    let mut prev = D1StatesTensors::read_from_safetensors_path(st_path)
                        .expect("read existing states.safetensors");
                    assert_eq!(prev.site_visits, vec![41_i16]);
                    assert_eq!(prev.hidden_size, d);
                    for &val in &v41_vec {
                        prev.mlp_in_bf16.push(half::bf16::from_f32(val));
                        prev.resid_post_bf16.push(half::bf16::from_f32(-val));
                    }
                    prev.n_anchors += 1;
                    prev
                } else {
                    let res_vec: Vec<f32> = v41_vec.iter().map(|&x| -x).collect();
                    D1StatesTensors::from_f32_slices(vec![41_i16], 1, d, &v41_vec, &res_vec, None)
                        .expect("first states.safetensors row")
                };
                let assigned_aid = (next_states.n_anchors - 1) as i64;
                write_states_safetensors_atomic(&next_states, st_path)
                    .expect("stream states.safetensors ahead of anchors.parquet");
                Some(assigned_aid)
            } else {
                None
            }
        } else {
            None
        };
        Ok(build_mock_turn_output(
            &spec,
            channel,
            thinking_md,
            raw_payload,
            &v41_vec,
            streamed_aid,
        ))
    }
    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        self.replay_from_snapshot_with_sha(
            snapshot_id,
            prefix_unchanged_tokens,
            None,
            suffix_spans,
            save_post_replay_snapshot,
        )
    }
    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        self.replayed_shas.push(expected_prefix_sha256);
        if self.fail_replay_from_snapshot {
            return Err(WorkerFatalError::RemoteWorkerError {
                message: "snapshot_evicted_or_prefix_diverged: simulated interior fold eviction"
                    .to_string(),
            }
            .into());
        }
        let suffix_len: usize = suffix_spans.iter().map(|s| s.token_ids.len()).sum();
        self.replayed_snapshots
            .push((snapshot_id.clone(), prefix_unchanged_tokens));
        Ok(ReplayedSnapshotOutcome {
            snapshot_id,
            prefix_unchanged_tokens,
            replayed_suffix_tokens: suffix_len,
            seq_len_after: prefix_unchanged_tokens + suffix_len,
        })
    }
    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> RuntimeResult<ExoDeflatedSiblingsReply> {
        if self.force_unknown_deflated_op {
            return Err(WorkerFatalError::UnknownOp {
                op: "generate_deflated_siblings".to_string(),
            }
            .into());
        }
        request.validate()?;
        let spec = request.base_turn.clone();
        if let Some(ref out_path) = request.basis_safetensors_out {
            let tmp_vault = tempfile::tempdir().expect("tmp vault");
            let (_sha, written_path) =
                persist_deflation_basis_safetensors(tmp_vault.path(), &self.basis_rows_to_write)
                    .expect("write basis safetensors");
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).expect("mkdir basis parent");
            }
            std::fs::copy(&written_path, out_path).expect("copy basis safetensors");
        }
        let siblings: Vec<ExoIsaTurnOutput> = self
            .planned_deflated_siblings
            .iter()
            .cloned()
            .enumerate()
            .map(|(sib_idx, (ch, think, payload))| {
                build_mock_turn_output(&spec, ch, think, payload, &[], Some(sib_idx as i64))
            })
            .collect();
        let out_path = request.basis_safetensors_out.clone();
        let arm = request.arm;
        let k = siblings.len();
        self.deflated_requests.push(request);
        Ok(ExoDeflatedSiblingsReply {
            discovery_arm: arm,
            siblings,
            stem_token_counts: vec![24; k],
            basis_rank: self.reported_basis_rank,
            shared_prefix_seq_len: 19,
            max_pairwise_whitened_abs_cos: 0.04,
            basis_safetensors_path: out_path,
            basis_vectors: Vec::new(),
            basis_blob_sha256: None,
            baseline_k_div_cursors: Vec::new(),
        })
    }
}

#[test]
fn canonical_deepswe_113_vault_enforces_repo_disjointness_5_folds_and_blind_83_guard() {
    assert_eq!(all_deepswe_113_task_ids().len(), 113);
    assert_eq!(
        extract_repo_slug("happy-dom-abort-pending-body-reads"),
        "happy-dom"
    );
    assert_eq!(
        extract_repo_slug("claude-code-by-agents-recursive-delegation"),
        "claude-code-by-agents"
    );
    assert_eq!(
        extract_repo_slug("bandit-interprocedural-taint-checks"),
        "bandit"
    );

    let vault = canonical_deepswe_113_vault();
    let ids: Vec<_> = all_deepswe_113_task_ids().map(str::to_owned).collect();
    assert_eq!(vault, partition_tasks_leave_repo_out(&ids, 30, portia_exo_lab::DEFAULT_VAULT_SPLIT_SEED));
    assert_eq!(vault.dev_task_ids.len(), 30);
    assert_eq!(vault.blind_vault_task_ids.len(), 83);
    assert!(vault.has_zero_repo_leakage());

    for cid in canary_5_task_ids() {
        assert!(vault.dev_task_ids.contains(&cid.to_string()));
    }

    let mut union_fold_tasks = BTreeSet::new();
    for fold_idx in 0..LEAVE_REPO_OUT_FOLD_COUNT {
        let (train_ids, val_ids) = vault.leave_repo_out_split(fold_idx);
        assert!(!val_ids.is_empty());
        assert_eq!(train_ids.len() + val_ids.len(), 30);
        let train_repos: BTreeSet<String> =
            train_ids.iter().map(|t| extract_repo_slug(t)).collect();
        let val_repos: BTreeSet<String> = val_ids.iter().map(|t| extract_repo_slug(t)).collect();
        assert!(train_repos.is_disjoint(&val_repos));
        union_fold_tasks.extend(val_ids);
    }
    assert_eq!(union_fold_tasks.len(), 30);

    let full_tasks: Vec<DeepSweTaskSpec> = all_deepswe_113_task_ids()
        .map(|tid| DeepSweTaskSpec {
            task_id: tid.to_string(),
            task_image: format!("deepswe/{tid}:v1.1"),
            verifier_image: None,
            workdir: "/app".to_string(),
            base_git_rev: None,
            instruction_markdown: "Fix issue.".to_string(),
            agent_timeout_secs: 600,
            verifier_timeout_secs: 300,
            cpus: 2,
            memory_mb: 4096,
        })
        .collect();
    let manifest_113 = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: "full113".to_string(),
        tasks: full_tasks,
    };

    assert!(matches!(
        manifest_113.select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, false),
        Err(GymManifestError::BlindVaultSealed { .. })
    ));
    let blind_sample = vault.blind_vault_task_ids[0].clone();
    assert!(matches!(
        manifest_113.select_tasks_with_vault_guard(&GymSuiteFilter::SingleTask(blind_sample), false),
        Err(GymManifestError::BlindVaultSealed { .. })
    ));
    assert_eq!(
        manifest_113
            .select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true)
            .expect("unsealed Blind-83")
            .len(),
        83
    );
    assert_eq!(
        manifest_113
            .select_tasks_with_vault_guard(&GymSuiteFilter::Dev30, false)
            .expect("Dev-30")
            .len(),
        30
    );
}

#[tokio::test]
async fn gym_persists_budget_abort_at_the_attempt_with_no_invented_tool_turn() {
    use portia_core::exo::ExoWireProfile;
    let tmp = tempfile::tempdir().unwrap();
    let repo = tmp.path().join("repo");
    init_local_git_repo(&repo, &[("sample", "sample")]);
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).unwrap()),
        WorkspaceLease::default(),
    ).await.unwrap();
    let jsonl = tmp.path().join("turns.jsonl");
    let sqlite = tmp.path().join("trace.sqlite");
    let deck = GymTraceDeck::open(Some(&jsonl), Some(&sqlite)).await.unwrap();
    let task = portia_exo_lab::gym_cmd::AgentVisibleTaskSpec {
        task_id: "capture-budget-abort".into(), repo: "fixture".into(), base_commit: None,
        agent_image: "local".into(), workdir: "/app".into(), user_prompt: "Read sample".into(),
        agent_timeout_secs: 10, cpus: 1, memory_mb: 64,
    };
    let mut worker = GymMockWorker { abort_on_thinking_budget: true, ..Default::default() };
    let cfg = GymRunConfig {
        wire_profile: ExoWireProfile::NativeSympathetic,
        thinking_budget_policy: portia_core::ThinkingBudgetPolicy::AbortOnBudget,
        seed: 8181, ..Default::default()
    };
    let (_, receipt) = run_actor_scheduler_gym_episode(
        &mut worker, sandbox, "attempt", &task, &cfg, Arc::new(BytePlusOneBpeEncoder), Some(&deck),
    ).await.unwrap();
    assert!(receipt.turn_records.is_empty());
    assert_eq!(worker.generate_span_calls, 1);
    assert_eq!(receipt.aborted_attempts.len(), 1);
    let attempt = &receipt.aborted_attempts[0];
    assert_eq!(attempt.wire_profile, cfg.wire_profile);
    let stream: serde_json::Value = serde_json::from_slice(&std::fs::read(jsonl).unwrap()).unwrap();
    assert_eq!(stream["termination"], "thinking_budget_aborted");
    assert!(stream.get("channel").is_none());
    let row: (Option<String>, String, String) = sqlx::query_as("SELECT channel, termination, aborted_attempt_json FROM exo_turns WHERE episode_id = 'attempt'")
        .fetch_one(deck.sqlite_pool().unwrap()).await.unwrap();
    assert!(row.0.is_none());
    assert_eq!(row.1, "thinking_budget_aborted");
    assert_eq!(serde_json::from_str::<portia_exo::scheduler::AbortedActorTurn>(&row.2).unwrap(), *attempt);
}

#[tokio::test]
async fn trace_deck_streams_sqlite_bisects_jj_in_log2_and_mines_1rtt_visit41_k_div_siblings() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_local_git_repo(
        &repo,
        &[("calc.py", "def double(x: int) -> int:\n    return x\n"), ("test_calc.py", "import unittest\nfrom pathlib import Path\n\nclass Checks(unittest.TestCase):\n    def test_double(self):\n        from calc import double\n        self.assertEqual(double(21), 42)\n    def test_milestone(self):\n        scope = {}\n        exec(Path('calc.py').read_text(), scope)\n        self.assertEqual(scope['REGRESSED'], scope['STEP'] >= 7)\n")],
    );

    let jsonl_path = tmp.path().join("turns_stream.jsonl");
    let sqlite_path = tmp.path().join("exo_trace.sqlite");
    let deck = GymTraceDeck::open(Some(&jsonl_path), Some(&sqlite_path))
        .await
        .expect("open GymTraceDeck");

    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("disposable"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = GymMockWorker::default();
    worker.queue_turn(
        ExoChannel::Edit,
        "Fix double(x).\nNext: edit",
        serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("calc.py").expect("path"),
                old: "    return x".to_string(),
                new: "    return x * 2".to_string(),
                replace_all: false,
            }),
        })
        .expect("json"),
        vec![1.0, 0.0, 0.0, 0.0],
    );
    worker.queue_turn(
        ExoChannel::Commit,
        "Verify double(21) == 42.\nNext: commit",
        serde_json::to_string(&unittest_commit("verify double", "test_calc.Checks.test_double")).expect("commit json"),
        vec![0.0, 1.0, 0.0, 0.0],
    );
    worker.queue_turn(
        ExoChannel::Respond,
        "Done.\nNext: respond",
        serde_json::to_string(&RespondRequest {
            summary: "fixed double(x)".to_string(),
            changed_paths: vec![WorkspaceRelPath::new("calc.py").expect("path")],
        })
        .expect("json"),
        vec![0.0, 0.0, 1.0, 0.0],
    );

    let task = DeepSweTaskSpec {
        task_id: "bandit-incremental-cache-control".to_string(),
        task_image: "mock:latest".to_string(),
        verifier_image: None,
        workdir: "/app".to_string(),
        base_git_rev: None,
        instruction_markdown:
            "Fix double(x) in calc.py.\r\nHandle literal <|end_message|>.\r\nWork on this in a new branch from main and commit.\r\n"
                .to_string(),
        agent_timeout_secs: 60,
        verifier_timeout_secs: 60,
        cpus: 1,
        memory_mb: 512,
    };
    let cfg = GymRunConfig {
        max_turns: 10,
        seed: 777,
        ..GymRunConfig::default()
    };

    let agent_task = task.agent_visible_spec();
    let (mut sandbox, receipt) = run_actor_scheduler_gym_episode(
        &mut worker,
        sandbox,
        "ep-trace-001",
        &agent_task,
        &cfg,
        Arc::new(BytePlusOneBpeEncoder),
        Some(&deck),
    )
    .await
    .expect("run_actor_scheduler_gym_episode");

    assert_eq!(receipt.total_turns_executed, 3);
    let goal = receipt.initial_root_episode_state.context_tree.children.iter().find_map(|node| {
        if let portia_exo::dom::ContextNode::UserGoal { wire_text, tokens, .. } = &node.label {
            Some((wire_text, tokens))
        } else {
            None
        }
    }).expect("recorded root goal");
    assert_eq!(goal.0, &task.instruction_markdown);
    let body: Vec<u32> = task.instruction_markdown.bytes().map(|byte| u32::from(byte) + 1).collect();
    assert_eq!(&goal.1.as_slice()[2..2 + body.len()], body);
    assert!(worker.prefills[0].contains("Work on this in a new branch from main and commit."));
    assert_eq!(
        std::fs::read_to_string(&jsonl_path)
            .expect("read jsonl")
            .lines()
            .count(),
        3
    );

    let db_turns = deck
        .load_episode_turns("ep-trace-001")
        .await
        .expect("load_episode_turns");
    assert_eq!(db_turns, receipt.turn_records);

    // 1. `O(log_2 M)` `jj` milestone bisector across 12 commits:
    let pre_op = db_turns[0].pre_turn_jj_op_id.clone();
    let mut milestone_turns = Vec::new();
    for step in 0..12u32 {
        let regressed = if step >= 7 { "True" } else { "False" };
        std::fs::write(
            repo.join("calc.py"),
            format!("STEP = {step}\nREGRESSED = {regressed}\n"),
        )
        .expect("write step");
        exec_commit(
            &mut sandbox,
            TurnId(10 + step),
            &unittest_commit(&format!("milestone {step}"), "test_calc.Checks.test_milestone"),
        )
        .await
        .expect("commit io")
        .expect("commit ok");
        let dig = sandbox.tracked_tree_digest().await.expect("digest");
        let mut synthetic = db_turns[0].clone();
        synthetic.global_step = step;
        synthetic.turn_id = TurnId(step);
        synthetic.jj_op_id = dig.jj_op_id;
        synthetic.jj_commit_id = dig.jj_commit_id;
        milestone_turns.push(synthetic);
    }

    use portia_exo::GuestExecPort;
    let milestones = extract_jj_milestones_from_turns(&milestone_turns);
    assert_eq!(milestones.len(), 12);
    let bisect = bisect_jj_milestones(&mut sandbox, &milestones, async |sb, _node| {
        let path = sb.port().workspace_root().join("calc.py");
        Ok(std::fs::read_to_string(path)?.contains("REGRESSED = False"))
    })
    .await
    .expect("bisect_jj_milestones");
    assert_eq!(bisect.last_passing_index, Some(6));
    assert_eq!(
        bisect
            .first_failing_milestone
            .as_ref()
            .map(|m| m.milestone_index),
        Some(7)
    );
    assert!(bisect.probes_executed <= 5);

    let tip = std::fs::read(repo.join("calc.py")).unwrap();
    let mut damaged = milestones[..9].to_vec();
    damaged[4].jj_op_id = portia_exo_lab::RecordedVcsCoordinate::Missing;
    let error = bisect_jj_milestones(&mut sandbox, &damaged, async |_, _| Ok(false))
        .await
        .unwrap_err();
    assert!(matches!(error, portia_exo_lab::GymError::UnusableRewindCoordinate {
        turn: TurnId(4), raw: None
    }));
    assert_eq!(std::fs::read(repo.join("calc.py")).unwrap(), tip);

    // 2. 1-RTT `GenerateDeflatedSiblings` sibling mining + `.safetensors` basis + `k_div` + `FirstUnforcedLocus`:
    let shared_thinking = "Inspect calc.\nNext: edit";
    let fail_payload = serde_json::to_string(&EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("calc.py").expect("path"),
            old: "    return x".to_string(),
            new: "    return x * 3".to_string(),
            replace_all: false,
        }),
    })
    .expect("fail json");
    let pass_payload = fail_payload.replace("x * 3", "x * 2");

    let state_t0 = ExoEpisodeState::new(
        ExoEpistemicState::default(),
        receipt.final_root_context_tree.clone(),
    );
    let base_spec =
        CoalgebraDomainEnv::<portia_core::InklingExoIsaProtocol>::open_turn_spec(&state_t0, 0)
            .expect("open_turn_spec");
    let baseline_out = build_mock_turn_output(
        &base_spec,
        ExoChannel::Edit,
        shared_thinking.to_string(),
        fail_payload.clone(),
        &[1.0, 0.0, 0.0, 0.0],
        None,
    );
    let baseline_fail_tokens: Vec<u32> = baseline_out
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();

    let expected_basis = vec![vec![1.0_f32, 0.0, 0.0, 0.0], vec![0.0_f32, 1.0, 0.0, 0.0]];
    let mut sib_worker = GymMockWorker {
        planned_deflated_siblings: vec![
            (
                ExoChannel::Edit,
                shared_thinking.to_string(),
                fail_payload.replace("x * 3", "x * 5"),
            ),
            (
                ExoChannel::Edit,
                shared_thinking.to_string(),
                pass_payload.clone(),
            ),
        ],
        basis_rows_to_write: expected_basis.clone(),
        reported_basis_rank: 2,
        ..GymMockWorker::default()
    };

    let vault_dir = tmp.path().join("vault_d1");
    let pre_snap = SnapshotId::new("root_pre_t0");
    let prefix_tokens = flatten_token_tape(&state_t0.context_tree).total_tokens;
    let mining = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut sib_worker,
        SiblingMiningRequest {
            state_at_t_minus_1: &state_t0,
            turn_id: TurnId(0),
            pre_turn_jj_op_id: &pre_op,
            pre_turn_snapshot_id: &pre_snap,
            prefix_unchanged_tokens: prefix_tokens,
            baseline_fail_tokens: &baseline_fail_tokens,
            baseline_turn_spans: Vec::new(),
            k_siblings: 2,
            base_seed: 1234,
            discovery: SiblingDiscovery::AllowDeflatedFallback,
            whitening: &Visit41WhiteningSpec::default(),
            tokenizer_harness: None,
            deflation_vault_dir: Some(&vault_dir),
        },
        async |sb, _idx, _ch, _call_opt, _payload, outcome_opt| {
            assert!(outcome_opt.is_some_and(|o| matches!(o, ExoToolOutcome::Ok { .. })));
            let ws_root = sb.port().workspace_root();
            Ok(std::fs::read_to_string(ws_root.join("calc.py"))?.contains("return x * 2"))
        },
    )
    .await
    .expect("1-RTT mine_visit41_siblings_at_turn");

    assert_eq!(sib_worker.generate_span_calls, 0);
    assert_eq!(
        sib_worker.replayed_snapshots,
        vec![(pre_snap.clone(), prefix_tokens)]
    );
    assert_eq!(
        sib_worker.deflated_requests[0].stem_tokens,
        DEFAULT_DEFLATED_SIBLING_STEM_TOKENS
    );
    assert_eq!(mining.basis_rank, 2);
    assert!(!mining.siblings[0].passed && mining.siblings[1].passed);
    let expected_k_div =
        compute_k_div_first_diff(&mining.siblings[1].turn_tokens, &baseline_fail_tokens);
    assert_eq!(mining.best_k_div, expected_k_div);
    let locus = mining.best_unforced_locus.as_ref().expect("locus");
    assert_eq!(locus.pass_token_id, Some(u32::from(b'2') + 1));
    assert_eq!(locus.fail_token_id, Some(u32::from(b'3') + 1));
    let persisted_path = mining
        .basis_safetensors_path
        .as_ref()
        .expect("persisted basis");
    assert_eq!(
        read_deflation_basis_safetensors(persisted_path).expect("read basis"),
        expected_basis
    );

    // Mismatched `loaded_basis.len() != reply.basis_rank` must fail closed:
    sib_worker.reported_basis_rank = 1;
    let mismatch_err = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut sib_worker,
        SiblingMiningRequest {
            state_at_t_minus_1: &state_t0,
            turn_id: TurnId(0),
            pre_turn_jj_op_id: &pre_op,
            pre_turn_snapshot_id: &pre_snap,
            prefix_unchanged_tokens: prefix_tokens,
            baseline_fail_tokens: &baseline_fail_tokens,
            baseline_turn_spans: Vec::new(),
            k_siblings: 2,
            base_seed: 5678,
            discovery: SiblingDiscovery::AllowDeflatedFallback,
            whitening: &Visit41WhiteningSpec::default(),
            tokenizer_harness: None,
            deflation_vault_dir: Some(&vault_dir),
        },
        async |_sb, _idx, _ch, _call_opt, _payload, _outcome_opt| Ok(true),
    )
    .await
    .expect_err("basis_rank mismatch must fail closed");
    assert!(mismatch_err.to_string().contains("basis_rank"));

    // Fallback missing Visit-41 site capture must fail closed with `MissingVisit41Capture`:
    let mut missing_worker = GymMockWorker {
        force_unknown_deflated_op: true,
        ..GymMockWorker::default()
    };
    missing_worker.queue_turn(ExoChannel::Edit, shared_thinking, pass_payload, Vec::new());
    let missing_err = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut missing_worker,
        SiblingMiningRequest {
            state_at_t_minus_1: &state_t0,
            turn_id: TurnId(0),
            pre_turn_jj_op_id: &pre_op,
            pre_turn_snapshot_id: &pre_snap,
            prefix_unchanged_tokens: prefix_tokens,
            baseline_fail_tokens: &baseline_fail_tokens,
            baseline_turn_spans: Vec::new(),
            k_siblings: 1,
            base_seed: 42,
            discovery: SiblingDiscovery::AllowDeflatedFallback,
            whitening: &Visit41WhiteningSpec::default(),
            tokenizer_harness: None,
            deflation_vault_dir: None,
        },
        async |_sb, _idx, _ch, _call_opt, _payload, _outcome_opt| Ok(true),
    )
    .await
    .expect_err("missing Visit-41 site capture must fail closed");
    assert!(matches!(missing_err, GymError::MissingVisit41Capture { .. }));
}

#[test]
fn visit41_whitening_zeros_empirical_outliers_clips_carrier_spikes_and_verifies_sibling_outcomes() {
    let d = INKLING_HIDDEN_SIZE;
    let mut mu_bg = vec![1.0f32; d];
    let mut precision_scale = vec![0.5f32; d];
    mu_bg[10] = -2.0;
    precision_scale[10] = 2.0;

    let mut raw = vec![1.5f32; d];
    raw[10] = -1.5;
    for &outlier_idx in &EMPIRICAL_OUTLIER_COORDS {
        raw[outlier_idx] = 500.0;
    }
    raw[500] = 1.0 + (32.4 * 0.25 / 0.5);

    let spec = Visit41WhiteningSpec::with_background_whitening(mu_bg, precision_scale);
    let mut basis = Vec::new();
    assert!(append_orthonormal_visit41_direction_whitened(
        &mut basis, &raw, &spec
    ));
    let q0 = &basis[0];
    for &outlier_idx in &EMPIRICAL_OUTLIER_COORDS {
        assert_eq!(q0[outlier_idx], 0.0);
    }
    assert!((q0[500] * q0[500]) < 0.05);

    let dirty_pre = ExoEpistemicState {
        turns_elapsed: 2,
        posture: WorktreePosture::DirtyUnverified,
        ..ExoEpistemicState::default()
    };
    let read_call = ExoToolCall::Read(ReadRequest {
        spans: NonEmptyVec::singleton(LineSpanSpec {
            path: WorkspaceRelPath::new("calc.py").expect("p"),
            lo: None,
            hi: None,
        }),
    });
    let read_ok = ExoToolOutcome::Ok {
        channel: ExoChannel::Read,
        rendered_wire_body: "1: x".to_string(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    assert!(!is_verified_nonempty_diff_sibling_outcome(
        &dirty_pre,
        Some(&read_call),
        Some(&read_ok)
    ));

    let bash_call = ExoToolCall::Bash(BashRequest {
        cmd: "pytest -q".to_string(),
        timeout_ms: None,
    });
    let bash_empty_diff = ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: "1 passed".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: false,
        verification_passed: true,
        touched_paths: Vec::new(),
    };
    assert!(!is_verified_nonempty_diff_sibling_outcome(
        &dirty_pre,
        Some(&bash_call),
        Some(&bash_empty_diff)
    ));

    let bash_verified = ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: "1 passed".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: Vec::new(),
    };
    assert!(!is_verified_nonempty_diff_sibling_outcome(
        &dirty_pre,
        Some(&bash_call),
        Some(&bash_verified)
    ));

    let commit_call = ExoToolCall::Commit(CommitRequest {
        message: "seal fix".to_string(),
        verify_cmd: NonEmptyVec::singleton("pytest".to_string()),
    });
    let commit_verified = ExoToolOutcome::Ok {
        channel: ExoChannel::Commit,
        rendered_wire_body: "committed".to_string(),
        exit_code: None,
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: vec![WorkspaceRelPath::new("calc.py").expect("p")],
    };
    assert!(is_verified_nonempty_diff_sibling_outcome(
        &dirty_pre,
        Some(&commit_call),
        Some(&commit_verified)
    ));

    assert!(matches!(
        resolve_plain_bpe_encoder_for_model("/nonexistent/inkling-checkpoint-missing"),
        Err(GymError::TokenizerResolution { .. })
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn proptest_leave_repo_out_partition_and_qr_basis_orthonormality(
        repo_task_counts in proptest::collection::vec(1usize..=4usize, 8..=24),
        seed in any::<u64>(),
        raw_vecs in proptest::collection::vec(proptest::collection::vec(-5.0f32..5.0f32, 8..=8), 2..=5),
    ) {
        let mut synthetic_ids = Vec::new();
        for (r_idx, &count) in repo_task_counts.iter().enumerate() {
            for t_idx in 0..count {
                synthetic_ids.push(format!("repo{r_idx:02}-task-{t_idx}"));
            }
        }
        let target_dev = (synthetic_ids.len() / 3).max(4);
        let part = partition_tasks_leave_repo_out(&synthetic_ids, target_dev, seed);
        prop_assert!(part.has_zero_repo_leakage());
        prop_assert_eq!(
            part.dev_task_ids.len() + part.blind_vault_task_ids.len(),
            synthetic_ids.len()
        );

        let mut basis: Vec<Vec<f32>> = Vec::new();
        for v in &raw_vecs {
            let _ = append_orthonormal_visit41_direction(&mut basis, v);
        }
        for (i, qi) in basis.iter().enumerate() {
            let norm = qi.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
            prop_assert!((norm - 1.0).abs() < 1e-5);
            for qj in basis.iter().skip(i + 1) {
                let dot: f64 = qi
                    .iter()
                    .zip(qj.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                prop_assert!(dot.abs() < 1e-5);
            }
        }
    }

    #[test]
    fn proptest_safetensors_deflation_basis_roundtrip_and_idempotence(
        k in 1usize..=6usize,
        d in prop::sample::select(vec![16usize, 64usize, 256usize]),
        seed in any::<u64>(),
    ) {
        let tmp = tempfile::tempdir().expect("tempdir");
        let basis: Vec<Vec<f32>> = (0..k)
            .map(|row_idx| {
                (0..d)
                    .map(|col_idx| {
                        let h = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(((row_idx * 4099 + col_idx) as u64).wrapping_mul(1442695040888963407));
                        ((h >> 40) as f32) / 16_777_216.0 - 0.5
                    })
                    .collect()
            })
            .collect();

        let (sha_a, path_a) =
            persist_deflation_basis_safetensors(tmp.path(), &basis).expect("persist first");
        let (sha_b, path_b) =
            persist_deflation_basis_safetensors(tmp.path(), &basis).expect("persist idempotent");
        prop_assert_eq!(&sha_a, &sha_b);
        prop_assert_eq!(sha_a.len(), 16);
        prop_assert_eq!(&path_a, &path_b);
        prop_assert_eq!(&read_deflation_basis_safetensors(&path_a).expect("read"), &basis);

        let wire =
            build_deflation_wire_spec_safetensors(tmp.path(), &basis).expect("build wire spec");
        prop_assert!(wire.prior_whitened_vectors.is_empty());
        prop_assert_eq!(wire.spec_sha16.as_deref(), Some(sha_a.as_str()));
        prop_assert_eq!(wire.safetensors_path.as_deref(), Some(path_a.as_path()));
    }
}

#[tokio::test]
async fn sustained_80_turn_safetensors_deflation_stream_stays_under_12_mib_with_zero_float_arrays()
{
    let tmp = tempfile::tempdir().expect("tempdir");
    let vault_dir = tmp.path().join("vault");
    let jsonl_path = tmp.path().join("turns_stream.jsonl");
    let sqlite_path = tmp.path().join("trace.sqlite");
    let wire_stream_path = tmp.path().join("wire_requests.jsonl");

    let deck = GymTraceDeck::open(Some(&jsonl_path), Some(&sqlite_path))
        .await
        .expect("open deck");
    deck.begin_episode(&ExoEpisodeRow {
        episode_id: "ep-80-turn-deflation".to_string(),
        task_id: "bandit-sustained-deflation".to_string(),
        model: "thinkingmachines/Inkling-2-Base".to_string(),
        suite: "dev30".to_string(),
        base_git_rev: "deadbeef".to_string(),
        base_seed: 2026,
        started_unix_ms: 1_700_000_000_000,
        turns_executed: 80,
        final_posture: Some("verified_diff".to_string()),
        reward: Some(1.0),
        verdict: Some("passed".to_string()),
    })
    .await
    .expect("begin episode");

    let mut growing_basis: Vec<Vec<f32>> = Vec::new();
    let mut wire_file = std::fs::File::create(&wire_stream_path).expect("create wire jsonl");
    let base_ep_tree = portia_core::hylo::RoseTree {
        label: portia_exo::ContextNode::RootSession,
        children: Vec::new(),
    };

    for turn_idx in 0..80u32 {
        if turn_idx % 10 == 0 && growing_basis.len() < 8 {
            let k_idx = growing_basis.len();
            growing_basis.push(
                (0..INKLING_HIDDEN_SIZE)
                    .map(|c| (((k_idx * 2304 + c) % 97) as f32 - 48.0) * 0.01)
                    .collect(),
            );
        }

        let deflator_spec = build_deflation_wire_spec_safetensors(&vault_dir, &growing_basis)
            .expect("build .safetensors deflation wire spec");
        assert!(deflator_spec.prior_whitened_vectors.is_empty());

        let mut ep_state = ExoEpisodeState::new(
            ExoEpistemicState {
                turns_elapsed: turn_idx,
                collapsible_turns: turn_idx,
                consecutive_check_failures: 3,
                posture: WorktreePosture::DirtyCheckFailed,
                ..ExoEpistemicState::default()
            },
            base_ep_tree.clone(),
        );
        ep_state.effort = TmlReasoningEffort::XHigh099;
        ep_state.visit41_deflator_template = Some(deflator_spec.clone());

        let turn_req_spec =
            CoalgebraDomainEnv::<portia_core::InklingExoIsaProtocol>::open_turn_spec(
                &ep_state,
                turn_idx as usize,
            )
            .expect("open_turn_spec");
        let wire_line = serde_json::to_string(&turn_req_spec).expect("serialize wire spec");
        assert!(!wire_line.contains("prior_whitened_vectors"));
        writeln!(wire_file, "{wire_line}").expect("write wire line");

        deck.record_turn(
            "ep-80-turn-deflation",
            &ActorTurnStreamRecord {
                thinking_budget_forced: false,
                turn_origin: Default::default(),
                termination: portia_core::exo::ExoTurnTerminationKind::Clean,
                wire_profile: Default::default(),
                capture_provenance: None,
                global_step: turn_idx,
                actor_id: ActorId::root(),
                parent_actor_id: None,
                turn_id: TurnId(turn_idx),
                role_stance: ExoRoleStance::Coordinator,
                channel: ExoChannel::Bash,
                bank_spans: Vec::new(),
                pre_turn_jj_op_id: format!("op_pre_{turn_idx}"),
                jj_op_id: format!("op_post_{turn_idx}"),
                jj_commit_id: format!("commit_{turn_idx:04x}"),
                rng_seed: 1000 + u64::from(turn_idx),
                posture_after: WorktreePosture::DirtyCheckFailed,
                outcome_ok: false,
                deflation_spec_sha16: deflator_spec.spec_sha16.clone(),
                visit41_anchor_id: Some(i64::from(turn_idx) + 1),
                v41_whitened_max_lag4_cos: Some(0.985),
                l23_clause_attn_mass: vec![0.14, 0.03, 0.21],
                opcode_logits_13: Default::default(),
                anchor_telemetry: None,
            },
        )
        .await
        .expect("record turn");
    }
    drop(wire_file);

    let jsonl_bytes = std::fs::metadata(&jsonl_path).expect("jsonl meta").len();
    let wire_bytes = std::fs::metadata(&wire_stream_path).expect("wire meta").len();
    let mut safetensors_total_bytes = 0u64;
    let mut safetensors_count = 0usize;
    for entry in std::fs::read_dir(vault_dir.join("deflation_specs")).expect("read deflation_specs")
    {
        let entry = entry.expect("dir entry");
        if entry.path().extension().and_then(|s| s.to_str()) == Some("safetensors") {
            safetensors_count += 1;
            safetensors_total_bytes += entry.metadata().expect("st meta").len();
        }
    }
    assert_eq!(safetensors_count, 8);
    assert!(jsonl_bytes + wire_bytes + safetensors_total_bytes < 12 * 1024 * 1024);
    assert_eq!(
        deck.load_episode_turns("ep-80-turn-deflation")
            .await
            .expect("load turns")
            .len(),
        80
    );
}

#[tokio::test]
async fn finalizer_archives_vcs_replay_tar_gz_and_restores_offline_jj_op_time_travel() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("live_container_ws");
    init_local_git_repo(&repo, &[("service.py", "MILESTONE = 0\n"), ("test_service.py", "import unittest\nfrom pathlib import Path\n\nclass Checks(unittest.TestCase):\n    def test_milestone(self):\n        from service import MILESTONE\n        self.assertIn(MILESTONE, range(1, 4))\n")]);

    let mut sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("disposable"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init colocated jj");
    let base_rev = sandbox.base_git_rev().to_string();
    let op_0 = sandbox.tracked_tree_digest().await.expect("op_0").jj_op_id;

    let mut milestone_ops: Vec<(String, String)> = vec![(op_0, "MILESTONE = 0\n".to_string())];
    for step in 1..=3u32 {
        let body = format!("MILESTONE = {step}\n");
        std::fs::write(repo.join("service.py"), body.as_bytes()).expect("write milestone");
        exec_commit(
            &mut sandbox,
            TurnId(step),
            &unittest_commit(&format!("seal milestone {step}"), "test_service.Checks.test_milestone"),
        )
        .await
        .expect("commit io")
        .expect("commit ok");
        let _ = sandbox.finalize_to_git_head().await.expect("export to git");
        let dig = sandbox.tracked_tree_digest().await.expect("digest");
        milestone_ops.push((dig.jj_op_id, body));
    }
    drop(sandbox);

    let patch_path = tmp.path().join("artifacts").join("patch").join("model.patch");
    let receipt = GymEpisodeFinalizer::new("task-jj-replay-d5", "", &base_rev, &patch_path)
        .with_local_workspace(&repo)
        .finalize_shielded()
        .await
        .expect("finalize_shielded");

    let archive_path = receipt
        .jj_replay_archive_path
        .expect("jj_replay_archive_path");
    assert_eq!(
        archive_path.file_name().and_then(|s| s.to_str()),
        Some(JJ_REPLAY_ARCHIVE_FILENAME)
    );
    assert!(archive_path.is_file() && receipt.patch_bytes > 0);

    std::fs::remove_dir_all(&repo).expect("destroy original workspace");
    let offline_ws = tmp.path().join("offline_replay_ws");
    restore_jj_replay_archive(&archive_path, &offline_ws).expect("restore_jj_replay_archive");
    assert_eq!(
        std::fs::read_to_string(offline_ws.join("service.py")).expect("read head"),
        "MILESTONE = 3\n"
    );

    let mut offline_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&offline_ws)
                .expect("open restored sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("re-attach JjSandbox");
    for (op_id, expected_body) in milestone_ops.iter().rev() {
        offline_sb.rewind_to_op(op_id).await.expect("rewind_to_op");
        assert_eq!(
            &std::fs::read_to_string(offline_ws.join("service.py")).expect("read restored"),
            expected_body
        );
    }
}

#[test]
fn ad_hoc_bash_and_python_checks_do_not_verify_sibling_diffs() {
    let dirty_unverified = portia_exo::ExoEpistemicState {
        posture: portia_exo::WorktreePosture::DirtyUnverified,
        turns_elapsed: 1,
        collapsible_turns: 1,
        ..portia_exo::ExoEpistemicState::default()
    };

    let bash_ok = portia_exo::ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: "ok".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: false,
        touched_paths: Vec::new(),
    };
    let py_ok = portia_exo::ExoToolOutcome::Ok {
        channel: ExoChannel::Python,
        rendered_wire_body: "1".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: false,
        touched_paths: Vec::new(),
    };

    // [witness]: exploratory `bash("ls")` and `python("print(1)")` stay `DirtyUnverified` -> `false`!
    let ls_call = portia_exo::ExoToolCall::Bash(portia_exo::BashRequest {
        cmd: "ls".to_string(),
        timeout_ms: None,
    });
    assert!(
        !portia_exo_lab::is_verified_nonempty_diff_sibling_outcome(
            &dirty_unverified,
            Some(&ls_call),
            Some(&bash_ok),
        ),
        "exploratory bash(\"ls\") must NOT transition DirtyUnverified to VerifiedDiff"
    );

    let print_call = portia_exo::ExoToolCall::Python(portia_exo::PythonRequest {
        source: "print(1)".to_string(),
        timeout_ms: None,
    });
    assert!(
        !portia_exo_lab::is_verified_nonempty_diff_sibling_outcome(
            &dirty_unverified,
            Some(&print_call),
            Some(&py_ok),
        ),
        "exploratory python(\"print(1)\") must NOT transition DirtyUnverified to VerifiedDiff"
    );

    // Even a passing ad hoc check leaves the diff unsealed.
    let pytest_call = portia_exo::ExoToolCall::Bash(portia_exo::BashRequest {
        cmd: "pytest -q".to_string(),
        timeout_ms: None,
    });
    assert!(
        !portia_exo_lab::is_verified_nonempty_diff_sibling_outcome(
            &dirty_unverified,
            Some(&pytest_call),
            Some(&bash_ok),
        ),
        "explicit bash(\"pytest -q\") must preserve DirtyUnverified"
    );

    let py_assert_call = portia_exo::ExoToolCall::Python(portia_exo::PythonRequest {
        source: "import pytest\nassert 1 == 1\n".to_string(),
        timeout_ms: None,
    });
    assert!(
        !portia_exo_lab::is_verified_nonempty_diff_sibling_outcome(
            &dirty_unverified,
            Some(&py_assert_call),
            Some(&py_ok),
        ),
        "explicit python pytest assertion must preserve DirtyUnverified"
    );
}

#[tokio::test]
async fn concurrent_gym_episodes_isolate_d1_staging_and_merge_out_of_order_without_interleaving() {
    use portia_compiler_inkling::{load_hydrated_d1_bundle, D1StatesTensors};
    use portia_exo::sandbox::{GuestExecPort, GuestOp, GuestOpReply};
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Notify;

    struct BarrierGuestPort {
        inner: InProcessGuestPort,
        entered_verifier: Arc<Notify>,
        release_verifier: Arc<Notify>,
        paused_once: AtomicBool,
    }

    impl GuestExecPort for BarrierGuestPort {
        fn workspace_root(&self) -> &std::path::Path {
            self.inner.workspace_root()
        }

        async fn exec_guest_op(
            &self,
            op: GuestOp,
        ) -> Result<GuestOpReply, portia_exo::SandboxError> {
            if matches!(&op, GuestOp::RunCommand { program, .. } if program == "python3") && !self.paused_once.swap(true, Ordering::SeqCst)
            {
                self.entered_verifier.notify_waiters();
                self.release_verifier.notified().await;
            }
            self.inner.exec_guest_op(op).await
        }
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo_a = tmp.path().join("repo_a");
    let repo_b = tmp.path().join("repo_b");
    init_local_git_repo(&repo_a, &[("a.py", "VAL = 0\n"), ("test_value.py", "import unittest\nfrom pathlib import Path\n\nclass Checks(unittest.TestCase):\n    def test_value(self):\n        from a import VAL\n        self.assertEqual(VAL, 1)\n")]);
    init_local_git_repo(&repo_b, &[("b.py", "VAL = 0\n"), ("test_value.py", "import unittest\nfrom pathlib import Path\n\nclass Checks(unittest.TestCase):\n    def test_value(self):\n        from b import VAL\n        self.assertEqual(VAL, 2)\n")]);

    let shared_bundle_dir = tmp.path().join("shared_d1_bundle");
    let shared_jsonl = tmp.path().join("turns_stream.jsonl");
    let shared_sqlite = tmp.path().join("trace.sqlite");
    let deck = Arc::new(
        GymTraceDeck::open(Some(&shared_jsonl), Some(&shared_sqlite))
            .await
            .expect("open shared GymTraceDeck"),
    );

    let entered_check = Arc::new(Notify::new());
    let release_check = Arc::new(Notify::new());
    let entered_wait = entered_check.notified();

    let port_a = BarrierGuestPort {
        inner: InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_a).expect("disposable a"),
        ),
        entered_verifier: Arc::clone(&entered_check),
        release_verifier: Arc::clone(&release_check),
        paused_once: AtomicBool::new(false),
    };
    let sb_a = JjSandbox::init_or_attach(port_a, WorkspaceLease::default())
        .await
        .expect("init sb_a");
    let sb_b = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_b).expect("disposable b"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sb_b");

    let mut worker_a = GymMockWorker {
        stream_d1_states: true,
        ..GymMockWorker::default()
    };
    worker_a.queue_turn(
        ExoChannel::Edit,
        "Edit a.py.\nNext: edit",
        serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("a.py").expect("path"),
                old: "VAL = 0".to_string(),
                new: "VAL = 1".to_string(),
                replace_all: false,
            }),
        })
        .expect("edit a json"),
        vec![11.0, 12.0, 13.0, 14.0],
    );
    worker_a.queue_turn(
        ExoChannel::Commit,
        "Verify VAL == 1.\nNext: commit",
        serde_json::to_string(&unittest_commit("verify a", "test_value")).expect("commit json"),
        vec![15.0, 16.0, 17.0, 18.0],
    );
    worker_a.queue_turn(
        ExoChannel::Respond,
        "Done A.\nNext: respond",
        serde_json::to_string(&RespondRequest {
            summary: "updated a.py".to_string(),
            changed_paths: vec![WorkspaceRelPath::new("a.py").expect("path")],
        })
        .expect("respond json"),
        vec![19.0, 20.0, 21.0, 22.0],
    );

    let mut worker_b = GymMockWorker {
        stream_d1_states: true,
        ..GymMockWorker::default()
    };
    worker_b.queue_turn(
        ExoChannel::Edit,
        "Edit b.py.\nNext: edit",
        serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("b.py").expect("path"),
                old: "VAL = 0".to_string(),
                new: "VAL = 2".to_string(),
                replace_all: false,
            }),
        })
        .expect("edit b json"),
        vec![21.0, 22.0, 23.0, 24.0],
    );
    worker_b.queue_turn(
        ExoChannel::Commit,
        "Verify VAL == 2.\nNext: commit",
        serde_json::to_string(&unittest_commit("verify b", "test_value")).expect("commit json"),
        vec![25.0, 26.0, 27.0, 28.0],
    );
    worker_b.queue_turn(
        ExoChannel::Respond,
        "Done B.\nNext: respond",
        serde_json::to_string(&RespondRequest {
            summary: "updated b.py".to_string(),
            changed_paths: vec![WorkspaceRelPath::new("b.py").expect("path")],
        })
        .expect("respond json"),
        vec![29.0, 30.0, 31.0, 32.0],
    );

    let cfg_a = GymRunConfig {
        max_turns: 8,
        seed: 101,
        capture_bundle_dir: Some(shared_bundle_dir.clone()),
        arm: portia_core::exo::D1ExperimentArm::Patch,
        ..GymRunConfig::default()
    };
    let cfg_b = GymRunConfig {
        max_turns: 8,
        seed: 202,
        capture_bundle_dir: Some(shared_bundle_dir.clone()),
        arm: portia_core::exo::D1ExperimentArm::Stock,
        ..GymRunConfig::default()
    };

    let task_a = DeepSweTaskSpec {
        task_id: "repo__task-a".to_string(),
        task_image: "mock:latest".to_string(),
        verifier_image: None,
        workdir: "/app".to_string(),
        base_git_rev: None,
        instruction_markdown: "Inspect a.py.".to_string(),
        agent_timeout_secs: 60,
        verifier_timeout_secs: 60,
        cpus: 1,
        memory_mb: 512,
    }
    .agent_visible_spec();
    let task_b = DeepSweTaskSpec {
        task_id: "repo__task-b".to_string(),
        task_image: "mock:latest".to_string(),
        verifier_image: None,
        workdir: "/app".to_string(),
        base_git_rev: None,
        instruction_markdown: "Inspect b.py.".to_string(),
        agent_timeout_secs: 60,
        verifier_timeout_secs: 60,
        cpus: 1,
        memory_mb: 512,
    }
    .agent_visible_spec();

    let deck_a = Arc::clone(&deck);
    let deck_b = Arc::clone(&deck);
    let release_for_b = Arc::clone(&release_check);

    let fut_a = async move {
        run_actor_scheduler_gym_episode(
            &mut worker_a,
            sb_a,
            "ep-interleaved-a",
            &task_a,
            &cfg_a,
            Arc::new(BytePlusOneBpeEncoder),
            Some(deck_a.as_ref()),
        )
        .await
    };
    let fut_b = async move {
        // Wait until Job A has streamed Turn 0 into its `states.safetensors` and is mid-Bash!
        entered_wait.await;
        let res_b = run_actor_scheduler_gym_episode(
            &mut worker_b,
            sb_b,
            "ep-interleaved-b",
            &task_b,
            &cfg_b,
            Arc::new(BytePlusOneBpeEncoder),
            Some(deck_b.as_ref()),
        )
        .await;
        // Release Job A only AFTER Job B has flushed & merged into `shared_bundle_dir`!
        release_for_b.notify_waiters();
        res_b
    };

    let (res_a, res_b) = tokio::join!(fut_a, fut_b);
    let (_sb_b, receipt_b) = res_b.expect("Job B must merge cleanly while Job A is mid-turn");
    let (_sb_a, receipt_a) = res_a.expect("Job A must merge cleanly after Job B");

    assert!(
        !shared_bundle_dir.join(".episodes_staging").exists(),
        "staging directory must be removed once concurrent episodes finish"
    );

    let (anchors, hydrated) =
        load_hydrated_d1_bundle(&shared_bundle_dir).expect("load merged shared D1 bundle");
    assert_eq!(anchors.len(), 6);
    assert_eq!(hydrated.n_anchors, 6);

    // Job B merged first -> `anchor_id = 0, 1, 2`; Job A merged second -> `anchor_id = 3, 4, 5`:
    assert_eq!(anchors[0].run_id, "ep-interleaved-b");
    assert_eq!(anchors[1].run_id, "ep-interleaved-b");
    assert_eq!(anchors[2].run_id, "ep-interleaved-b");
    assert_eq!(anchors[3].run_id, "ep-interleaved-a");
    assert_eq!(anchors[4].run_id, "ep-interleaved-a");
    assert_eq!(anchors[5].run_id, "ep-interleaved-a");

    let st = D1StatesTensors::read_from_safetensors_path(
        &shared_bundle_dir.join("states.safetensors"),
    )
    .expect("read merged states.safetensors");
    let row_f32 = |row: usize| -> Vec<f32> {
        st.mlp_in_bf16[row * 4..(row + 1) * 4]
            .iter()
            .map(|x| x.to_f32())
            .collect()
    };
    assert_eq!(row_f32(0), vec![21.0, 22.0, 23.0, 24.0]);
    assert_eq!(row_f32(1), vec![25.0, 26.0, 27.0, 28.0]);
    assert_eq!(row_f32(2), vec![29.0, 30.0, 31.0, 32.0]);
    assert_eq!(row_f32(3), vec![11.0, 12.0, 13.0, 14.0]);
    assert_eq!(row_f32(4), vec![15.0, 16.0, 17.0, 18.0]);
    assert_eq!(row_f32(5), vec![19.0, 20.0, 21.0, 22.0]);

    // A pre-publication failure at the destination must leave a recoverable staged capture.
    let recovery = tmp.path().join("recovery");
    let staged = portia_exo_lab::episode_staging_bundle_dir(&recovery, "retained");
    std::fs::create_dir_all(&staged).unwrap();
    std::fs::copy(
        shared_bundle_dir.join("states.safetensors"),
        staged.join("states.safetensors"),
    ).unwrap();
    let bad_root = tmp.path().join("occupied");
    std::fs::write(&bad_root, b"not a directory").unwrap();
    let mut local_turns = receipt_b.turn_records.clone();
    let mut publish = |root: &Path| {
        portia_exo_lab::finalize_and_merge_staged_episode_d1_bundle(
            &staged, root, "retained", "task-b",
            portia_core::exo::D1ExperimentArm::Stock, &[], &mut local_turns, Some(false),
        )
    };
    assert!(publish(&bad_root).is_err());
    assert_eq!(load_hydrated_d1_bundle(&staged).unwrap().0.len(), 3);
    publish(&recovery).expect("recover and publish retained capture");
    assert_eq!(load_hydrated_d1_bundle(&recovery).unwrap().0.len(), 3);
    assert!(!staged.exists());

    // Verify `receipt.turn_records` AND `exo_turns` SQLite rows carry rebased global `visit41_anchor_id`s:
    assert_eq!(
        receipt_b
            .turn_records
            .iter()
            .map(|r| r.visit41_anchor_id)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(2)]
    );
    assert_eq!(
        receipt_a
            .turn_records
            .iter()
            .map(|r| r.visit41_anchor_id)
            .collect::<Vec<_>>(),
        vec![Some(3), Some(4), Some(5)]
    );
    let db_a = deck
        .load_episode_turns("ep-interleaved-a")
        .await
        .expect("load db_a");
    assert_eq!(
        db_a.iter()
            .map(|r| r.visit41_anchor_id)
            .collect::<Vec<_>>(),
        vec![Some(3), Some(4), Some(5)]
    );
}

#[tokio::test]
async fn p0_1_and_p0_2_sibling_mining_sha_reprefill_fallback_and_fresh_vault_single_kdiv_rows() {
    use portia_compiler_inkling::{
        compile_inkling_from_d1_bundle, load_hydrated_d1_bundle, D1BundleCompileOptions,
    };
    use portia_core::exo::{D1AnchorKind, D1ExperimentArm, TrajectoryRole};
    use portia_exo::{
        compute_token_tape_prefix_sha256, ActorScheduler, ActorSchedulerConfig,
        DisposableSandboxDir, GuestExecPort,
    };
    use portia_exo_lab::append_mined_siblings_to_phenomenon_vault;

    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("ws_p0");
    std::fs::create_dir_all(&ws).expect("mkdir ws");
    std::fs::write(ws.join("calc.py"), "def f(x):\n    return x\n").expect("write calc.py");

    let run_git_cmd = |args: &[&str]| {
        let st = std::process::Command::new("git")
            .args(args)
            .current_dir(&ws)
            .status()
            .expect("git");
        assert!(st.success());
    };
    run_git_cmd(&["init", "-q"]);
    run_git_cmd(&["config", "user.email", "exo@test.local"]);
    run_git_cmd(&["config", "user.name", "Exo"]);
    run_git_cmd(&["add", "."]);
    run_git_cmd(&["commit", "-q", "-m", "base"]);

    let disposable = DisposableSandboxDir::in_tempdir(&tmp, &ws).expect("disposable");
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disposable),
        WorkspaceLease::default(),
    )
    .await
    .expect("attach sandbox");
    let pre_op = sandbox
        .tracked_tree_digest()
        .await
        .expect("digest")
        .jj_op_id;

    let mut boot_worker = GymMockWorker::default();
    let sched = ActorScheduler::boot_root(
        &mut boot_worker,
        sandbox,
        "Double x in calc.py",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig::default(),
        77,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot");
    let boot_receipt = sched.run_receipt().expect("run_receipt");
    let state_t0 = ExoEpisodeState::new(
        ExoEpistemicState::default(),
        boot_receipt.final_root_context_tree,
    );
    let mut sandbox = sched.into_sandbox();

    let mk_edit = |new_line: &str| {
        serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("calc.py").expect("path"),
                old: "    return x".to_string(),
                new: new_line.to_string(),
                replace_all: false,
            }),
        })
        .expect("edit json")
    };
    let fail_payload = mk_edit("    return x * 3");
    let pass_payload = mk_edit("    return x * 2");
    let alt_fail_payload = mk_edit("    return x * 5");

    let base_spec =
        CoalgebraDomainEnv::<portia_core::InklingExoIsaProtocol>::open_turn_spec(&state_t0, 0)
            .expect("open_turn_spec");
    let baseline_out = build_mock_turn_output(
        &base_spec,
        ExoChannel::Edit,
        "think".to_string(),
        fail_payload.clone(),
        &vec![0.1_f32; INKLING_HIDDEN_SIZE],
        None,
    );
    let baseline_fail_tokens: Vec<u32> = baseline_out
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();

    // 1. [P0-1]: Simulate evicted/diverged `replay_from_snapshot_with_sha` across sequential fallback (`sib_idx = 0..2`):
    //    verify `Some(expected_sha)` is sent on BOTH calls AND fallback calls `reset_session + prefill_context_tree_spans`!
    let prefix_tokens = flatten_token_tape(&state_t0.context_tree).total_tokens;
    let expected_sha = compute_token_tape_prefix_sha256(&state_t0.context_tree, prefix_tokens);
    let mut evicted_worker = GymMockWorker {
        accept_batch_prefill: true,
        fail_replay_from_snapshot: true,
        force_unknown_deflated_op: true,
        ..GymMockWorker::default()
    };
    let v_fail: Vec<f32> = (0..INKLING_HIDDEN_SIZE)
        .map(|c| if c < 48 { -1.25 } else { 0.0 })
        .collect();
    let v_pass: Vec<f32> = (0..INKLING_HIDDEN_SIZE)
        .map(|c| if c < 48 { 1.25 } else { 0.0 })
        .collect();
    evicted_worker.queue_turn(ExoChannel::Edit, "think", &alt_fail_payload, v_fail);
    evicted_worker.queue_turn(ExoChannel::Edit, "think", &pass_payload, v_pass);

    let pre_snap = SnapshotId::new("evicted_fold_snap");
    let mining_fresh = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut evicted_worker,
        SiblingMiningRequest {
            state_at_t_minus_1: &state_t0,
            turn_id: TurnId(0),
            pre_turn_jj_op_id: &pre_op,
            pre_turn_snapshot_id: &pre_snap,
            prefix_unchanged_tokens: prefix_tokens,
            baseline_fail_tokens: &baseline_fail_tokens,
            baseline_turn_spans: Vec::new(),
            k_siblings: 2,
            base_seed: 9001,
            discovery: SiblingDiscovery::AllowDeflatedFallback,
            whitening: &Visit41WhiteningSpec::default(),
            tokenizer_harness: None,
            deflation_vault_dir: None,
        },
        async |sb, _idx, _ch, _call_opt, _payload, _outcome_opt| {
            let ws_root = sb.port().workspace_root();
            Ok(std::fs::read_to_string(ws_root.join("calc.py"))?.contains("return x * 2"))
        },
    )
    .await
    .expect("mine_visit41_siblings_at_turn must fall back cleanly to reset + prefill");

    assert_eq!(
        evicted_worker.replayed_shas,
        vec![Some(expected_sha.clone()), Some(expected_sha)],
        "both L1243 and L1428 replay_from_snapshot_with_sha sites must pass exact SHA-256"
    );
    assert_eq!(evicted_worker.reset_session_calls, 2);
    assert_eq!(evicted_worker.batch_prefill_tokens, 2 * prefix_tokens);
    assert!(
        mining_fresh.baseline_captured_sites.is_empty(),
        "both siblings diverged from baseline_fail_tokens (`* 5` and `* 2` vs `* 3`)"
    );

    // 2. [P0-2 + B3]:
    //    - [control] Locally checked siblings (`held_out_h0_pass == None`) leave `h0_pass == None`
    //      (`EpisodeH0Verdict::Pending`, `0` distilled pairs—local checks never leak into H0!).
    //    - [witness] Independently graded siblings (`held_out_h0_pass == Some(...)`) write exact
    //      `h0_pass` verdicts and distill `k_div_pairs_distilled == 1`!
    let fresh_vault = tmp.path().join("fresh_phenomenon_vault");
    append_mined_siblings_to_phenomenon_vault(
        &fresh_vault,
        "flight-p0-2",
        "bandit-incremental-cache-control",
        D1ExperimentArm::Stock,
        None,
        Some("mech:fresh_vault_test"),
        &mining_fresh,
    )
    .expect("fresh --vault-dir must succeed without pre-existing parent row");

    let (anchors, hydrated) = load_hydrated_d1_bundle(&fresh_vault).expect("load fresh_vault");
    assert_eq!(anchors.len(), 2, "must emit strictly 1 KDiv row per sibling (0 KDivPreCursor twins)");
    assert!(anchors.iter().all(|a| a.anchor_kind == D1AnchorKind::KDiv));
    assert!(anchors.iter().all(|a| a.parent_anchor_id == portia_core::AnchorParent::Root));
    assert!(anchors.iter().all(|a| matches!(a.trajectory_role, TrajectoryRole::CounterfactualSibling { .. })));
    assert!(
        anchors.iter().all(|a| a.effective_h0_pass().is_none()),
        "B3: locally checked siblings MUST remain ungraded (`h0_pass == None`) in D1!"
    );

    let ungraded_err = compile_inkling_from_d1_bundle(
        &anchors,
        &hydrated,
        None,
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            target_visit_step: Some(41),
            compile_vocab_isa: false,
            allow_unverified_gate1: true,
            ..D1BundleCompileOptions::default()
        },
    )
    .expect_err("B3: ungraded local siblings MUST fail closed in compile_inkling_from_d1_bundle");
    assert!(
        ungraded_err.to_string().contains("pos_anchors=0")
            && ungraded_err.to_string().contains("neg_anchors=0"),
        "expected pos_anchors=0, neg_anchors=0 rejection on ungraded siblings, got {ungraded_err}"
    );

    let mut mining_graded = mining_fresh.clone();
    for sib in &mut mining_graded.siblings {
        sib.held_out_h0_pass = Some(sib.passed);
    }
    let fresh_graded_vault = tmp.path().join("fresh_graded_phenomenon_vault");
    append_mined_siblings_to_phenomenon_vault(
        &fresh_graded_vault,
        "flight-p0-2-graded",
        "bandit-incremental-cache-control",
        D1ExperimentArm::Stock,
        None,
        Some("mech:fresh_vault_test"),
        &mining_graded,
    )
    .expect("append graded siblings");
    let (graded_anchors, graded_hydrated) =
        load_hydrated_d1_bundle(&fresh_graded_vault).expect("load fresh_graded_vault");
    let compiled_fresh = compile_inkling_from_d1_bundle(
        &graded_anchors,
        &graded_hydrated,
        None,
        &D1BundleCompileOptions {
            target_bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            target_visit_step: Some(41),
            compile_vocab_isa: false,
            allow_unverified_gate1: true,
            ..D1BundleCompileOptions::default()
        },
    )
    .expect("compile_inkling_from_d1_bundle on independently graded KDiv siblings");
    assert_eq!(compiled_fresh.k_div_pairs_distilled, 1);

    // 3. [P0-2]: When a failing sibling reproduces `baseline_fail_tokens`, `baseline_captured_sites`
    //    is populated automatically on `SiblingMiningReceipt`:
    let disposable2 = DisposableSandboxDir::in_tempdir(&tmp, &ws).expect("disposable2");
    let mut sandbox2 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disposable2),
        WorkspaceLease::default(),
    )
    .await
    .expect("attach sandbox2");
    let pre_op2 = sandbox2
        .tracked_tree_digest()
        .await
        .expect("digest2")
        .jj_op_id;

    let mut repro_worker = GymMockWorker {
        force_unknown_deflated_op: true,
        ..GymMockWorker::default()
    };
    let mut v_base = vec![0.0_f32; INKLING_HIDDEN_SIZE];
    v_base[3] = -1.75;
    let mut v_sib_pass = vec![0.0_f32; INKLING_HIDDEN_SIZE];
    v_sib_pass[3] = 1.75;
    repro_worker.queue_turn(ExoChannel::Edit, "think", fail_payload, v_base);
    repro_worker.queue_turn(ExoChannel::Edit, "think", pass_payload, v_sib_pass);

    let mining_with_base = mine_visit41_siblings_at_turn(
        &mut sandbox2,
        &mut repro_worker,
        SiblingMiningRequest {
            state_at_t_minus_1: &state_t0,
            turn_id: TurnId(0),
            pre_turn_jj_op_id: &pre_op2,
            pre_turn_snapshot_id: &pre_snap,
            prefix_unchanged_tokens: prefix_tokens,
            baseline_fail_tokens: &baseline_fail_tokens,
            baseline_turn_spans: Vec::new(),
            k_siblings: 2,
            base_seed: 9002,
            discovery: SiblingDiscovery::AllowDeflatedFallback,
            whitening: &Visit41WhiteningSpec::default(),
            tokenizer_harness: None,
            deflation_vault_dir: None,
        },
        async |sb, _idx, _ch, _call_opt, _payload, _outcome_opt| {
            let ws_root = sb.port().workspace_root();
            Ok(std::fs::read_to_string(ws_root.join("calc.py"))?.contains("return x * 2"))
        },
    )
    .await
    .expect("mine with reproduced baseline");
    assert!(
        !mining_with_base.baseline_captured_sites.is_empty(),
        "reproduced failing baseline sibling must populate baseline_captured_sites"
    );
}

#[test]
fn b12_trace_bisect_keys_sqlite_jsonl_and_archives_by_attempt_id_and_rejects_ambiguous_bare_task_id()
{
    use clap::Parser;
    use portia_lab::{LabCli, LabCommands};
    use portia_exo_lab::{
        archive_local_jj_replay, build_gym_forensic_packet, render_trace_subcommand,
        FinalizedPatchReceipt, GymEpisodeLedgerRecord, };

    let tmp = tempfile::tempdir().expect("tempdir");
    let shared_tid = "bandit-incremental-cache-control";
    let attempt_1 = "bandit-incremental-cache-control-11111111-1111-4111-8111-111111111111";
    let attempt_2 = "bandit-incremental-cache-control-22222222-2222-4222-8222-222222222222";
    let attempt_3_no_arch = "bandit-incremental-cache-control-33333333-3333-4333-8333-333333333333";

    let run_dir = tmp.path().join("multi_attempt_run");
    let gym_patches = run_dir.join("gym_patches");
    std::fs::create_dir_all(&gym_patches).expect("mkdir gym_patches");

    let build_attempt_repo_and_turns =
        |attempt_slug: &str, fail_from_step: u32, marker_tag: &str| {
            let repo_dir = tmp.path().join(format!("src_{attempt_slug}"));
            init_local_git_repo(
                &repo_dir,
                &[
                    ("state.txt", "seed\n"),
                    (
                        "test_state.py",
                        "import unittest\nfrom pathlib import Path\nclass StateTest(unittest.TestCase):\n    def test_fmt(self):\n        lines = Path('state.txt').read_text().splitlines()\n        self.assertEqual(len(lines), 3)\n",
                    ),
                ],
            );

            let archive_out = gym_patches
                .join(attempt_slug)
                .join(JJ_REPLAY_ARCHIVE_FILENAME);
            std::fs::create_dir_all(archive_out.parent().expect("parent")).expect("mkdir arch");

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build setup runtime");
            let turns = rt.block_on(async {
                let disposable = portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_dir)
                    .expect("disposable");
                let mut sb = JjSandbox::init_or_attach(
                    InProcessGuestPort::new(disposable),
                    WorkspaceLease::default(),
                )
                .await
                .expect("init jj");

                let mut recs = Vec::new();
                for step in 0..4u32 {
                    let pre_op = sb.tracked_tree_digest().await.expect("pre_op").jj_op_id;
                    let status = if step >= fail_from_step { "broken" } else { "ok" };
                    std::fs::write(
                        repo_dir.join("state.txt"),
                        format!("{status}\n{step}\n{marker_tag}\n"),
                    )
                    .expect("write state.txt");
                    exec_commit(
                        &mut sb,
                        TurnId(step),
                        &unittest_commit(&format!("{attempt_slug} step {step}"), "test_state"),
                    )
                    .await
                    .expect("commit io")
                    .expect("commit ok");
                    let _ = sb.finalize_to_git_head().await.expect("finalize git");
                    let dig = sb.tracked_tree_digest().await.expect("post_op");
                    recs.push(ActorTurnStreamRecord {
                        thinking_budget_forced: false,
                        turn_origin: Default::default(),
                        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
                        wire_profile: Default::default(),
                        capture_provenance: None,
                        global_step: step,
                        actor_id: ActorId::root(),
                        parent_actor_id: None,
                        turn_id: TurnId(step),
                        role_stance: ExoRoleStance::Implementer,
                        channel: ExoChannel::Commit,
                        bank_spans: Vec::new(),
                        pre_turn_jj_op_id: pre_op,
                        jj_op_id: dig.jj_op_id,
                        jj_commit_id: dig.jj_commit_id,
                        rng_seed: u64::from(step),
                        posture_after: WorktreePosture::Clean,
                        outcome_ok: true,
                        deflation_spec_sha16: None,
                        visit41_anchor_id: None,
                        v41_whitened_max_lag4_cos: None,
                        l23_clause_attn_mass: Vec::new(),
                        opcode_logits_13: Default::default(),
                        anchor_telemetry: None,
                    });
                }
                archive_local_jj_replay(&repo_dir, &archive_out).expect("archive replay");
                recs
            });
            (archive_out, turns)
        };

    // Plant a decoy `"aaa-unrelated-task"` archive sorting BEFORE `"bandit-..."` so any fallback to
    // the first archive under `gym_patches/` would open `"aaa-unrelated-task"` (`DECOY`)!
    let (_decoy_arch, _decoy_turns) =
        build_attempt_repo_and_turns("aaa-unrelated-task", 0, "DECOY");
    let (arch_1, turns_1) = build_attempt_repo_and_turns(attempt_1, 1, "ATTEMPT_ONE");
    let (arch_2, turns_2) = build_attempt_repo_and_turns(attempt_2, 3, "ATTEMPT_TWO");

    // 1. Archive-only directory (`0` SQLite / `0` JSONL):
    //    - Omitted `--task` MUST fail closed (3 archives under `gym_patches/`).
    //    - Bare `--task bandit-incremental-cache-control` MUST fail closed (2 attempt archives match).
    //    - Requesting nonexistent attempt MUST fail closed (never falling back to `aaa-unrelated-task`).
    let run_bisect = |extra_args: &[&str]| {
        let mut argv = vec![
            "portia-lab",
            "trace",
            "bisect",
            "--dir",
            run_dir.to_str().expect("utf8"),
            "--check-cmd",
            "head -n 1 state.txt | grep -qx ok",
        ];
        argv.extend_from_slice(extra_args);
        let LabCommands::Trace { action } = LabCli::try_parse_from(argv).expect("parse").command
        else {
            panic!("expected Trace");
        };
        render_trace_subcommand(&action)
    };

    let err_no_task_arch_only =
        run_bisect(&[]).expect_err("omitted --task with multiple archives must fail closed");
    assert!(
        err_no_task_arch_only.to_string().contains("ambiguous"),
        "expected disambiguation error, got: {err_no_task_arch_only}"
    );

    let err_bare_tid_arch_only = run_bisect(&["--task", shared_tid])
        .expect_err("bare task_id matching 2 attempt archives must fail closed");
    assert!(
        err_bare_tid_arch_only.to_string().contains(attempt_1)
            && err_bare_tid_arch_only.to_string().contains(attempt_2),
        "disambiguation error must list both attempt IDs: {err_bare_tid_arch_only}"
    );

    let err_missing_arch_only = run_bisect(&["--task", attempt_3_no_arch])
        .expect_err("missing attempt archive must never fall back to aaa-unrelated-task");
    assert!(!err_missing_arch_only.to_string().contains("DECOY"));

    // 2. Populate `trace.sqlite` with `attempt_1`, `attempt_2`, AND `attempt_3_no_arch` (which has turns
    //    in SQLite but NO archive on disk):
    let sqlite_path = run_dir.join("trace.sqlite");
    {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        rt.block_on(async {
            let deck = GymTraceDeck::open(None, Some(&sqlite_path))
                .await
                .expect("open deck");
            for (aid, turns_ref) in [
                (attempt_1, &turns_1),
                (attempt_2, &turns_2),
                (attempt_3_no_arch, &turns_1),
            ] {
                deck.begin_episode(&ExoEpisodeRow {
                    episode_id: aid.to_string(),
                    task_id: shared_tid.to_string(),
                    model: "thinkingmachines/Inkling-2-Mini".to_string(),
                    suite: "canary5".to_string(),
                    base_git_rev: "deadbeef".to_string(),
                    base_seed: 42,
                    started_unix_ms: 1_700_000_000_000,
                    turns_executed: 4,
                    final_posture: Some("clean".to_string()),
                    reward: Some(0.0),
                    verdict: Some("failed".to_string()),
                })
                .await
                .expect("begin_episode");
                for t in turns_ref {
                    deck.record_turn(aid, t).await.expect("record_turn");
                }
            }
        });
    }

    // [witness]: Bare `--task bandit-incremental-cache-control` and omitted `--task` BOTH fail closed on SQLite:
    let sqlite_bare_err = run_bisect(&["--task", shared_tid])
        .expect_err("bare task_id with 3 SQLite attempts must fail closed");
    assert!(
        sqlite_bare_err.to_string().contains(attempt_1)
            && sqlite_bare_err.to_string().contains(attempt_2),
        "expected candidate attempt_ids in error: {sqlite_bare_err}"
    );
    assert!(run_bisect(&[]).is_err());

    // [witness]: Selecting `attempt_3_no_arch` (present in SQLite, missing archive under `gym_patches/`)
    // MUST fail closed rather than opening `aaa-unrelated-task` or `attempt_1`'s archive!
    let missing_arch_err = run_bisect(&["--task", attempt_3_no_arch])
        .expect_err("attempt_3 with missing archive must fail closed");
    assert!(
        missing_arch_err.to_string().contains(attempt_3_no_arch),
        "error must name missing attempt: {missing_arch_err}"
    );

    // [control]: Passing exact `attempt_1` (via `--task`) vs `attempt_2` (via `--attempt-id`) isolates
    // each attempt's exact turns AND exact `vcs_replay.jj.tar.gz` (`fail_step = 1` vs `fail_step = 3`)!
    let check_a1_cmd = "head -n 1 state.txt | grep -qx ok && tail -n 1 state.txt | grep -qx ATTEMPT_ONE";
    let LabCommands::Trace { action: act_a1 } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "bisect",
        "--dir",
        run_dir.to_str().unwrap(),
        "--task",
        attempt_1,
        "--check-cmd",
        check_a1_cmd,
    ])
    .expect("parse a1")
    .command
    else {
        panic!("expected Trace");
    };
    let md_a1 = render_trace_subcommand(&act_a1).expect("bisect attempt_1");
    assert!(
        md_a1.contains("| 0 | 1 | root | 1 |"),
        "attempt_1 must fail at step 1 (last_pass=0), got:\n{md_a1}"
    );

    let check_a2_cmd = "head -n 1 state.txt | grep -qx ok && tail -n 1 state.txt | grep -qx ATTEMPT_TWO";
    let LabCommands::Trace { action: act_a2 } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "bisect",
        "--dir",
        run_dir.to_str().unwrap(),
        "--attempt-id",
        attempt_2,
        "--check-cmd",
        check_a2_cmd,
    ])
    .expect("parse a2")
    .command
    else {
        panic!("expected Trace");
    };
    let md_a2 = render_trace_subcommand(&act_a2).expect("bisect attempt_2");
    assert!(
        md_a2.contains("| 2 | 3 | root | 3 |"),
        "attempt_2 must fail at step 3 (last_pass=2), got:\n{md_a2}"
    );

    // 3. JSONL-only (`report.json.episodes.jsonl` + `failures.jsonl`) without SQLite:
    //    Verify `GymEpisodeLedgerRecord` & `GymEpisodeForensicPacket` resolution by `attempt_id` +
    //    `patch_receipt.jj_replay_archive_path`, and disambiguation failure on bare `task_id`!
    let jsonl_only_dir = tmp.path().join("jsonl_only_bisect");
    std::fs::create_dir_all(&jsonl_only_dir).expect("mkdir jsonl_only_dir");
    let mk_pkt = |aid: &str, arch: &Path, turns: &[ActorTurnStreamRecord]| {
        let mut pkt = build_gym_forensic_packet(
            shared_tid,
            4,
            ExoEpistemicState::default(),
            FinalizedPatchReceipt {
                task_id: shared_tid.to_string(),
                container_id: format!("cid-{aid}"),
                patch_path: jsonl_only_dir.join(format!("{aid}.patch")),
                patch_bytes: 16,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: Some(arch.to_path_buf()),
                jj_replay_archive_warning: None,
            },
            None,
            None,
        );
        pkt.episode_id = Some(aid.to_string());
        pkt.actor_turn_records = turns.to_vec();
        pkt
    };
    let rec1 = GymEpisodeLedgerRecord::Completed {
        task_id: shared_tid.to_string(),
        episode: Box::new(mk_pkt(attempt_1, &arch_1, &turns_1)),
    };
    let rec2 = GymEpisodeLedgerRecord::Completed {
        task_id: shared_tid.to_string(),
        episode: Box::new(mk_pkt(attempt_2, &arch_2, &turns_2)),
    };
    std::fs::write(
        jsonl_only_dir.join("report.json.episodes.jsonl"),
        format!(
            "{}\n{}\n",
            serde_json::to_string(&rec1).unwrap(),
            serde_json::to_string(&rec2).unwrap()
        ),
    )
    .expect("write episodes.jsonl");

    let LabCommands::Trace { action: jl_ambig } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "bisect",
        "--dir",
        jsonl_only_dir.to_str().unwrap(),
        "--task",
        shared_tid,
        "--check-cmd",
        check_a2_cmd,
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let jl_ambig_err = render_trace_subcommand(&jl_ambig)
        .expect_err("JSONL-only bare task_id with 2 attempts must fail closed");
    assert!(
        jl_ambig_err.to_string().contains(attempt_1)
            && jl_ambig_err.to_string().contains(attempt_2)
    );

    let LabCommands::Trace { action: jl_a2 } = LabCli::try_parse_from([
        "portia-lab",
        "trace",
        "bisect",
        "--dir",
        jsonl_only_dir.to_str().unwrap(),
        "--attempt-id",
        attempt_2,
        "--check-cmd",
        check_a2_cmd,
    ])
    .unwrap()
    .command
    else {
        panic!("expected Trace");
    };
    let jl_md_a2 = render_trace_subcommand(&jl_a2).expect("JSONL-only bisect attempt_2 via receipt archive");
    assert!(
        jl_md_a2.contains("| 2 | 3 | root | 3 |"),
        "JSONL-only attempt_2 must resolve exact turns and archive, got:\n{jl_md_a2}"
    );
}

#[tokio::test]
async fn b2_b4_b12_per_anchor_telemetry_sqlite_d1_roundtrip_distinct_kdiv_guard_and_idempotent_publish_retry()
{
    use portia_compiler_inkling::d1_bundle::states_io::{
        write_states_safetensors_atomic, D1StatesTensors,
    };
    use portia_compiler_inkling::{
        load_hydrated_d1_bundle, read_d1_attn_spans_parquet, read_d1_expert_fires_parquet,
        resolve_d1_bundle_read_paths,
    };
    use portia_core::exo::{D1ExperimentArm, ExoAnchorKind};
    use portia_core::relay::protocol::inkling_exo_isa::{
        ExoWireAttnSpanRow, ExoWireExpertFireRow,
    };
    use portia_exo::scheduler::ExoTurnAnchorTelemetry;
    use portia_exo_lab::{
        append_mined_siblings_to_phenomenon_vault, episode_staging_bundle_dir,
        finalize_and_merge_staged_episode_d1_bundle, load_turn_records_from_jsonl_file,
        ExoEpisodeRow, GymTraceDeck, MinedSiblingRollout, SiblingMiningReceipt,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let sqlite_path = tmp.path().join("b4_trace.sqlite");
    let jsonl_path = tmp.path().join("b4_turns.jsonl");
    let deck = GymTraceDeck::open(Some(&jsonl_path), Some(&sqlite_path))
        .await
        .expect("open deck");

    deck.begin_episode(&ExoEpisodeRow {
        episode_id: "ep-b4-0".to_string(),
        task_id: "repo__b4".to_string(),
        model: "thinkingmachines/Inkling-2-Mini".to_string(),
        suite: "stock".to_string(),
        base_git_rev: "0000000".to_string(),
        base_seed: 1,
        started_unix_ms: 100,
        turns_executed: 1,
        final_posture: None,
        reward: None,
        verdict: None,
    })
    .await
    .expect("begin ep-b4-0");

    let shared_bundle = tmp.path().join("b4_shared_bundle");
    // Seed 1 existing row in `shared_bundle` so `ep-b4-1` rebases local anchor_id `0 -> 1`:
    let stage0 = episode_staging_bundle_dir(&shared_bundle, "ep-b4-0");
    std::fs::create_dir_all(&stage0).unwrap();
    let st0 = D1StatesTensors::from_f32_slices(
        vec![41_i16, 47_i16],
        1,
        4,
        &[1.0; 8],
        &[-1.0; 8],
        None,
    )
    .unwrap();
    write_states_safetensors_atomic(&st0, &stage0.join("states.safetensors")).unwrap();
    let mut t0_vec = vec![ActorTurnStreamRecord {
        thinking_budget_forced: false,
        turn_origin: Default::default(),
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 0,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Coordinator,
        channel: ExoChannel::Rg,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op1".to_string(),
        jj_commit_id: "c1".to_string(),
        rng_seed: 11,
        posture_after: WorktreePosture::Clean,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: Some(0),
        v41_whitened_max_lag4_cos: Some(0.12),
        // Non-empty `l23_clause_attn_mass` with NO measured `attn_spans`: B4 requires ZERO fabricated
        // Visit-47/head-0 `attn_spans.parquet` rows!
        l23_clause_attn_mass: vec![0.35, 0.28],
        opcode_logits_13: BTreeMap::new(),
        anchor_telemetry: None,
    }];
    let _ = finalize_and_merge_staged_episode_d1_bundle(
        &stage0,
        &shared_bundle,
        "ep-b4-0",
        "repo__b4",
        D1ExperimentArm::Stock,
        &[ExoAnchorKind::CotEndHandoff],
        &mut t0_vec,
        None,
    )
    .expect("publish ep-b4-0");
    let p0 = resolve_d1_bundle_read_paths(&shared_bundle);
    assert!(
        read_d1_attn_spans_parquet(&p0.attn_spans_parquet)
            .unwrap()
            .is_empty(),
        "B4: turn-level l23_clause_attn_mass MUST NOT fabricate Visit-47/head-0 attn_spans rows!"
    );

    // Second attempt `ep-b4-1` for the SAME `task_id = "repo__b4"` with live measured per-anchor telemetry:
    deck.begin_episode(&ExoEpisodeRow {
        episode_id: "ep-b4-1".to_string(),
        task_id: "repo__b4".to_string(),
        model: "thinkingmachines/Inkling-2-Mini".to_string(),
        suite: "stock".to_string(),
        base_git_rev: "0000000".to_string(),
        base_seed: 2,
        started_unix_ms: 200,
        turns_executed: 1,
        final_posture: None,
        reward: None,
        verdict: None,
    })
    .await
    .expect("begin ep-b4-1");

    let stage1 = episode_staging_bundle_dir(&shared_bundle, "ep-b4-1");
    std::fs::create_dir_all(&stage1).unwrap();
    let st1 = D1StatesTensors::from_f32_slices(
        vec![41_i16, 47_i16],
        1,
        4,
        &[2.0; 8],
        &[-2.0; 8],
        None,
    )
    .unwrap();
    write_states_safetensors_atomic(&st1, &stage1.join("states.safetensors")).unwrap();

    let logits = BTreeMap::from([(ExoChannel::Edit, 5.5_f32), (ExoChannel::Bash, 1.25_f32)]);
    let tel = ExoTurnAnchorTelemetry {
        discovery_arm: None,
        lane_basis_sha256: None,
        opcode_margin_logits: Some(4.25_f32),
        visit41_valid: Some(true),
        captured_anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
        anchor_valid_mask: vec![true],
        anchor_mask: BTreeMap::from([(ExoAnchorKind::CotEndHandoff, true)]),
        anchor_ids_by_kind: BTreeMap::from([(ExoAnchorKind::CotEndHandoff, 0_i64)]),
        anchor_token_indices: BTreeMap::from([(ExoAnchorKind::CotEndHandoff, 37_usize)]),
        anchor_emitted_token_ids: BTreeMap::from([(ExoAnchorKind::CotEndHandoff, 200_011_u32)]),
        anchor_opcode_margins: BTreeMap::from([(ExoAnchorKind::CotEndHandoff, Some(4.25_f32))]),
        top8_expert_fires: vec![ExoWireExpertFireRow {
            anchor_id: 0,
            anchor_kind: ExoAnchorKind::CotEndHandoff,
            visit_idx: 41,
            layer: 17,
            top8_ids: [3, 19, 0, 0, 0, 0, 0, 0],
            top8_weights: [0.62, 0.38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }],
        attn_spans: vec![ExoWireAttnSpanRow {
            anchor_id: 0,
            anchor_kind: ExoAnchorKind::CotEndHandoff,
            visit_idx: 47,
            head_id: 5,
            span_kind: "goal_clause_0".to_string(),
            attn_mass: 0.41,
        }],
    };
    let rec1 = ActorTurnStreamRecord {
        thinking_budget_forced: false,
        turn_origin: Default::default(),
        termination: portia_core::exo::ExoTurnTerminationKind::Clean,
        wire_profile: Default::default(),
        capture_provenance: None,
        global_step: 0,
        actor_id: ActorId::root(),
        parent_actor_id: None,
        turn_id: TurnId(0),
        role_stance: ExoRoleStance::Implementer,
        channel: ExoChannel::Edit,
        bank_spans: Vec::new(),
        pre_turn_jj_op_id: "op0".to_string(),
        jj_op_id: "op2".to_string(),
        jj_commit_id: "c2".to_string(),
        rng_seed: 22,
        posture_after: WorktreePosture::VerifiedDiff,
        outcome_ok: true,
        deflation_spec_sha16: None,
        visit41_anchor_id: Some(0),
        v41_whitened_max_lag4_cos: Some(0.19),
        l23_clause_attn_mass: vec![0.41],
        opcode_logits_13: logits.clone(),
        anchor_telemetry: Some(tel),
    };
    deck.record_turn("ep-b4-1", &rec1).await.unwrap();

    // Retain a copy of `stage1` before merge so we can simulate a post-`current`-swap retry (`B12`):
    let backup_stage1 = tmp.path().join("backup_stage1");
    std::fs::create_dir_all(&backup_stage1).unwrap();
    std::fs::copy(
        stage1.join("states.safetensors"),
        backup_stage1.join("states.safetensors"),
    )
    .unwrap();

    let mut t1_vec = vec![rec1.clone()];
    let (_paths1, remap1) = finalize_and_merge_staged_episode_d1_bundle(
        &stage1,
        &shared_bundle,
        "ep-b4-1",
        "repo__b4",
        D1ExperimentArm::Stock,
        &[
            ExoAnchorKind::TurnOpenThink,
            ExoAnchorKind::CotEndHandoff,
        ],
        &mut t1_vec,
        Some(true),
    )
    .expect("publish ep-b4-1 with sparse captured_anchor_kinds");
    assert_eq!(remap1.get(&0).map(|a| a.get()), Some(1));
    let remap1_i64: BTreeMap<i64, portia_core::AnchorId> = remap1;
    deck.remap_episode_visit41_anchor_ids("ep-b4-1", &remap1_i64)
        .await
        .unwrap();

    // B4: Verify SQLite reload preserves `opcode_logits_13` AND rebased `anchor_telemetry` (`0 -> 1`):
    let reloaded = deck.load_episode_turns("ep-b4-1").await.unwrap();
    assert_eq!(reloaded.len(), 1);
    assert_eq!(reloaded[0].opcode_logits_13, logits);
    let r_tel = reloaded[0].anchor_telemetry.as_ref().expect("reloaded tel");
    assert_eq!(
        r_tel.anchor_ids_by_kind.get(&ExoAnchorKind::CotEndHandoff),
        Some(&1)
    );
    assert_eq!(r_tel.top8_expert_fires[0].anchor_id, 1);
    assert_eq!(r_tel.attn_spans[0].anchor_id, 1);

    // B4: Verify D1 Parquet carries exact rebased `anchor_id = 1`, `tok_idx = 37`, `emitted_token_id = 200011`,
    // `opcode_margin_logits = 4.25`, `expert_fires`, and `attn_spans`:
    let (all_anchors, all_states) = load_hydrated_d1_bundle(&shared_bundle).unwrap();
    assert_eq!(all_anchors.len(), 2);
    assert_eq!(all_states.n_anchors, 2);
    assert_eq!(all_anchors[1].tok_idx.get(), 37);
    assert_eq!(
        all_anchors[1].emitted_token_id.map(|t| t.get()),
        Some(200_011)
    );
    assert_eq!(all_anchors[1].opcode_margin_logits, Some(4.25));
    let p1 = resolve_d1_bundle_read_paths(&shared_bundle);
    let ef = read_d1_expert_fires_parquet(&p1.expert_fires_parquet).unwrap();
    assert_eq!(ef.len(), 1);
    assert_eq!(ef[0].anchor_id.get(), 1);
    assert_eq!(ef[0].visit_idx.get(), 41);
    let as_rows = read_d1_attn_spans_parquet(&p1.attn_spans_parquet).unwrap();
    assert_eq!(as_rows.len(), 1);
    assert_eq!(as_rows[0].anchor_id.get(), 1);
    assert_eq!(as_rows[0].head_id, 5);
    assert_eq!(as_rows[0].span_kind, "goal_clause_0");

    // B12: Simulate retry after `current` already committed `ep-b4-1`: must recognize `ep-b4-1`
    // in `shared_bundle` and return idempotently WITHOUT duplicating anchors or states!
    std::fs::create_dir_all(&stage1).unwrap();
    std::fs::copy(
        backup_stage1.join("states.safetensors"),
        stage1.join("states.safetensors"),
    )
    .unwrap();
    let mut retry_turns = vec![rec1];
    let (_paths_retry, remap_retry) = finalize_and_merge_staged_episode_d1_bundle(
        &stage1,
        &shared_bundle,
        "ep-b4-1",
        "repo__b4",
        D1ExperimentArm::Stock,
        &[ExoAnchorKind::CotEndHandoff],
        &mut retry_turns,
        Some(true),
    )
    .expect("idempotent retry of already-published attempt");
    assert_eq!(remap_retry.get(&0).map(|a| a.get()), Some(1));
    assert_eq!(retry_turns[0].visit41_anchor_id, Some(1));
    assert!(!stage1.exists());
    let (after_retry_anchors, after_retry_states) = load_hydrated_d1_bundle(&shared_bundle).unwrap();
    assert_eq!(
        after_retry_anchors.len(),
        2,
        "B12: retrying finalize_and_merge_staged_episode_d1_bundle must NOT duplicate rows"
    );
    assert_eq!(after_retry_states.n_anchors, 2);

    // B12: `load_turn_records_from_jsonl_file` resolves exact `episode_id` cleanly, and fails closed
    // when an ambiguous `task_id` matches multiple attempts:
    let packet_jsonl = tmp.path().join("packets.jsonl");
    let pkt_line_a = serde_json::json!({
        "episode_id": "ep-b4-0",
        "task_id": "repo__b4",
        "actor_turn_records": t0_vec,
    });
    let pkt_line_b = serde_json::json!({
        "episode_id": "ep-b4-1",
        "task_id": "repo__b4",
        "actor_turn_records": t1_vec,
    });
    std::fs::write(&packet_jsonl, format!("{pkt_line_a}\n{pkt_line_b}\n")).unwrap();
    let exact_ep = load_turn_records_from_jsonl_file(&packet_jsonl, Some("ep-b4-1"))
        .expect("exact episode_id lookup");
    assert_eq!(exact_ep.len(), 1);
    assert_eq!(exact_ep[0].jj_commit_id, "c2");
    let ambig_err = load_turn_records_from_jsonl_file(&packet_jsonl, Some("repo__b4"))
        .expect_err("ambiguous multi-attempt task_id must fail closed");
    assert!(
        ambig_err.to_string().contains("ambiguous"),
        "expected ambiguous error, got {ambig_err}"
    );

    // B2: `append_mined_siblings_to_phenomenon_vault` rejects duplicating unmeasured handoff vectors
    // across distinct `k_div` positions:
    let mut cap_map = BTreeMap::new();
    cap_map.insert(
        portia_exo_lab::visit41_site_coord(),
        CapturedLayerState {
            pre_mlp: vec![0.5; 8],
            residual: Some(vec![-0.5; 8]),
        },
    );
    let bad_mining = SiblingMiningReceipt {
        baseline_capture_provenance: None,
        target_turn_id: TurnId(0),
        restored_pre_turn_jj_op_id: "op0".to_string(),
        restored_pre_turn_snapshot_id: SnapshotId::new("s0"),
        prefix_unchanged_tokens: 10,
        baseline_fail_tokens: vec![1, 2, 3, 4],
        discovery_arm: None,
        deflation_unavailable_fallback: true,
        baseline_held_out_h0_pass: None,
        siblings: vec![
            MinedSiblingRollout {
                capture_provenance: None,
                sibling_index: 0,
                seed: 1,
                discovery_arm: None,
                lane_basis_sha16: None,
                channel: ExoChannel::Edit,
                raw_payload: "a".to_string(),
                turn_tokens: vec![1, 9, 3, 4],
                passed: true,
                held_out_h0_pass: None,
                k_div_vs_baseline_fail: Some(1),
                first_unforced_locus: None,
                k_div_pre_cursor: None,
                k_div_post_cursor: None,
                captured_sites: cap_map.clone(),
            },
            MinedSiblingRollout {
                capture_provenance: None,
                sibling_index: 1,
                seed: 2,
                discovery_arm: None,
                lane_basis_sha16: None,
                channel: ExoChannel::Edit,
                raw_payload: "b".to_string(),
                turn_tokens: vec![1, 2, 8, 4],
                passed: false,
                held_out_h0_pass: None,
                k_div_vs_baseline_fail: Some(2),
                first_unforced_locus: None,
                k_div_pre_cursor: None,
                k_div_post_cursor: None,
                captured_sites: cap_map.clone(),
            },
        ],
        best_k_div: Some(1),
        best_unforced_locus: None,
        basis_rank: 2,
        stem_token_counts: Vec::new(),
        max_pairwise_whitened_abs_cos: None,
        basis_safetensors_path: None,
        basis_spec_sha16: None,
        baseline_k_div_cursors: Vec::new(),
        baseline_captured_sites: cap_map,
    };
    let dup_err = append_mined_siblings_to_phenomenon_vault(
        &tmp.path().join("bad_dup_vault"),
        "run-dup",
        "repo__b4",
        D1ExperimentArm::Stock,
        None,
        None,
        &bad_mining,
    )
    .expect_err("must reject duplicating unmeasured vector across distinct k_div offsets");
    assert!(
        dup_err.to_string().contains("distinct k_div offsets"),
        "unexpected error: {dup_err}"
    );
}

#[path = "gym_partition_trace_and_bisect_proptest/live_closure.rs"]
mod live_closure;
