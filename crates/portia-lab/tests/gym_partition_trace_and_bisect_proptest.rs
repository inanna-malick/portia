//! Station `U3` integration & `proptest` suite for `portia-lab gym`:
//! - Stratified repo-disjoint `Dev-30 ⊥ Blind-83` vault + `5`-fold leave-repo-out CV (`0` repo leaks)
//!   and `--unseal-blind-83` cliff guard (`GymManifestError::BlindVaultSealed`),
//! - `rewrite_prompt_git_to_jj` stripping trailing `DeepSWE` Git branch boilerplate idempotently,
//! - `run_actor_scheduler_gym_episode` streaming `(actor_id, turn_id, channel, bank_spans, jj_op_id, rng_seed)`
//!   to `turns_stream.jsonl` + `sqlx` SQLite (`exo_episodes`, `exo_turns`),
//! - `bisect_jj_milestones` (`O(log_2 M)` `jj op restore` milestone bisector),
//! - `mine_visit41_siblings_at_turn` (`t - 1` `Visit-41` QR-deflated sibling rollouts + exact
//!   `k_div = first_diff(Pass, Fail)`).

use portia_compiler::inkling::{EMPIRICAL_OUTLIER_COORDS, INKLING_HIDDEN_SIZE};
use portia_core::coords::CapturedLayerState;
use portia_core::exo::{
    ExoChannel, ReplaySuffixSpan, SnapshotId, TOK_CONTENT_THINKING, TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner};
use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
use portia_exo::{
    flatten_token_tape, BashRequest, BytePlusOneBpeEncoder, CommitRequest, EditRequest,
    ExoEpisodeState, ExoEpistemicState, ExoToolCall, ExoToolOutcome, LineSpanSpec, NonEmptyVec,
    ReadRequest, RespondRequest, SingleFileEdit, TurnId, WorkspaceLease, WorkspaceRelPath,
    WorktreePosture,
};
use portia_lab::{
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    bisect_jj_milestones, canonical_deepswe_113_vault, compute_k_div_first_diff,
    extract_jj_milestones_from_turns, extract_repo_slug, is_verified_nonempty_diff_sibling_outcome,
    mine_visit41_siblings_at_turn, partition_tasks_leave_repo_out,
    resolve_plain_bpe_encoder_for_model, rewrite_prompt_git_to_jj, run_actor_scheduler_gym_episode,
    visit41_site_coord, DeepSweTaskManifest, DeepSweTaskSpec, GymError, GymManifestError,
    GymRunConfig, GymSuiteFilter, GymTraceDeck, Visit41WhiteningSpec, ALL_DEEPSWE_113_TASK_IDS,
    CANARY_5_TASK_IDS, DEEPSWE_MANIFEST_SCHEMA_VERSION, EXO_JJ_WORKSPACE_GUIDANCE,
    LEAVE_REPO_OUT_FOLD_COUNT,
};
use portia_runtime::{
    CaptureRequest, ConsumeTokenOutcome, GeneratedSpanOutcome, PrefillOutcome,
    ReplayedSnapshotOutcome, Result as RuntimeResult, SampledTokenOutcome, WorkerTransport,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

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

#[derive(Debug, Default)]
struct GymMockWorker {
    prefills: Vec<String>,
    turns: VecDeque<(ExoChannel, String, String, Vec<f32>)>,
    observed_visit41_ranks: Vec<usize>,
    replayed_snapshots: Vec<(SnapshotId, usize)>,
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

fn ascii_bpe(s: &str) -> Vec<u32> {
    let v: Vec<u32> = s.bytes().map(|b| u32::from(b) + 1).collect();
    if v.is_empty() {
        vec![33]
    } else {
        v
    }
}

impl WorkerTransport for GymMockWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> RuntimeResult<()> {
        Ok(())
    }

    fn reset_task_state(&mut self) -> RuntimeResult<()> {
        Ok(())
    }

    fn prefill(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        chunk: LotlNormalizedWireChunk,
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
        _bank: CartridgeBank,
        _pen: PenOwner,
        _phase: RelayPhase,
        _allowed_token_ids: Option<Vec<u32>>,
        _grammar_spec: Option<portia_core::GrammarCartridgeSpec>,
    ) -> RuntimeResult<SampledTokenOutcome> {
        panic!("unused")
    }

    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _token_id: u32,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<ConsumeTokenOutcome> {
        panic!("unused")
    }

    fn generate_span(
        &mut self,
        spec: ExoIsaTurnRequestSpec,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<GeneratedSpanOutcome> {
        let rank = spec
            .visit41_deflator
            .as_ref()
            .map_or(0, |d| d.prior_whitened_vectors.len());
        self.observed_visit41_ranks.push(rank);

        // Verify any supplied Visit-41 basis vectors are unit-norm and mutually orthogonal!
        if let Some(def) = &spec.visit41_deflator {
            for (i, qi) in def.prior_whitened_vectors.iter().enumerate() {
                let norm: f64 = qi.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
                assert!((norm - 1.0).abs() < 1e-4, "non-unit QR vector norm={norm}");
                for qj in def.prior_whitened_vectors.iter().skip(i + 1) {
                    let dot: f64 = qi
                        .iter()
                        .zip(qj.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    assert!(dot.abs() < 1e-4, "non-orthogonal QR vectors dot={dot}");
                }
            }
        }

        let (channel, thinking_md, raw_payload, v41_vec) =
            self.turns.pop_front().expect("queued turn");
        let think_toks = ascii_bpe(&thinking_md);
        let mut payload_toks = ascii_bpe(&raw_payload);
        payload_toks.push(TOK_END_MESSAGE);

        let spans = vec![
            PenSpanRecord {
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: spec.role_stance_bank,
                text: "<|message_model|><|content_thinking|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            },
            PenSpanRecord {
                step_index: 1,
                phase: RelayPhase::ThinkingBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(spec.role_stance_bank),
                consumer_bank: spec.role_stance_bank,
                text: thinking_md.clone(),
                token_ids: think_toks,
            },
            PenSpanRecord {
                step_index: 2,
                phase: RelayPhase::PostThinkingPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: spec.orient_bank,
                text: "<|end_message|><|message_model|>".to_string(),
                token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            },
            PenSpanRecord {
                step_index: 3,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(spec.orient_bank),
                consumer_bank: CartridgeBank::ExoPayload(channel),
                text: channel.token_str().to_string(),
                token_ids: vec![channel.token_id()],
            },
            PenSpanRecord {
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ExoPayload(channel)),
                consumer_bank: CartridgeBank::Base,
                text: format!("{raw_payload}<|end_message|>"),
                token_ids: payload_toks,
            },
            PenSpanRecord {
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
        Ok(ExoIsaTurnOutput {
            channel,
            orient_thinking_md: thinking_md,
            plan_section_md: None,
            raw_payload,
            injected_hud: None,
            thinking_truncated: false,
            spans,
            seq_len_after,
            captured_sites,
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
        })
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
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
}

#[test]
fn canonical_deepswe_113_vault_enforces_repo_disjointness_5_folds_and_blind_83_guard() {
    assert_eq!(ALL_DEEPSWE_113_TASK_IDS.len(), 113);
    assert_eq!(extract_repo_slug("happy-dom-abort-pending-body-reads"), "happy-dom");
    assert_eq!(
        extract_repo_slug("claude-code-by-agents-recursive-delegation"),
        "claude-code-by-agents"
    );
    assert_eq!(extract_repo_slug("bandit-interprocedural-taint-checks"), "bandit");

    let vault = canonical_deepswe_113_vault();
    assert_eq!(vault.dev_task_ids.len(), 30);
    assert_eq!(vault.blind_vault_task_ids.len(), 83);
    assert!(
        vault.has_zero_repo_leakage(),
        "Dev-30 ⊥ Blind-83 and all 5 leave-repo-out folds MUST have zero shared repos!"
    );

    // Every Canary-5 task lives in Dev-30, and all 3 `bandit-*` tasks stay together in one repo group!
    for cid in CANARY_5_TASK_IDS {
        assert!(
            vault.dev_task_ids.contains(&cid.to_string()),
            "Canary-5 task `{cid}` missing from Dev-30"
        );
    }

    // Verify 5-fold leave-repo-out train/val disjointness across every fold 0..5.
    let mut union_fold_tasks = BTreeSet::new();
    for fold_idx in 0..LEAVE_REPO_OUT_FOLD_COUNT {
        let (train_ids, val_ids) = vault.leave_repo_out_split(fold_idx);
        assert!(!val_ids.is_empty());
        assert_eq!(train_ids.len() + val_ids.len(), 30);
        let train_repos: BTreeSet<String> = train_ids.iter().map(|t| extract_repo_slug(t)).collect();
        let val_repos: BTreeSet<String> = val_ids.iter().map(|t| extract_repo_slug(t)).collect();
        assert!(
            train_repos.is_disjoint(&val_repos),
            "fold {fold_idx} leaked repos between train and val!"
        );
        union_fold_tasks.extend(val_ids);
    }
    assert_eq!(union_fold_tasks.len(), 30);

    // Verify `--unseal-blind-83` cliff guard on `DeepSweTaskManifest::select_tasks_with_vault_guard`!
    let full_tasks: Vec<DeepSweTaskSpec> = ALL_DEEPSWE_113_TASK_IDS
        .iter()
        .map(|tid| DeepSweTaskSpec {
            task_id: (*tid).to_string(),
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
        manifest_113.select_tasks_with_vault_guard(&GymSuiteFilter::SingleTask(blind_sample.clone()), false),
        Err(GymManifestError::BlindVaultSealed { .. })
    ));

    let unsealed_blind = manifest_113
        .select_tasks_with_vault_guard(&GymSuiteFilter::Blind83, true)
        .expect("unsealed Blind-83");
    assert_eq!(unsealed_blind.len(), 83);
    let dev_selected = manifest_113
        .select_tasks_with_vault_guard(&GymSuiteFilter::Dev30, false)
        .expect("Dev-30 needs no unseal");
    assert_eq!(dev_selected.len(), 30);
}

#[test]
fn rewrite_prompt_strips_trailing_git_branch_boilerplate_and_is_idempotent() {
    let raw = concat!(
        "# Fix `parse_header`\n\n",
        "Ensure `git` commit hashes inside payloads like:\n",
        "```bash\n",
        "git checkout -b example_inside_code_block\n",
        "```\n",
        "are parsed without panic.\n\n",
        "Note:\n",
        "Work on this in a new branch from main and commit your changes when finished.\n"
    );

    let rewritten = rewrite_prompt_git_to_jj(raw);
    assert!(
        !rewritten.contains("Work on this in a new branch from main"),
        "trailing DeepSWE Git branch boilerplate must be stripped: {rewritten}"
    );
    assert!(
        rewritten.contains("git checkout -b example_inside_code_block"),
        "code blocks inside problem specification must remain 100% intact"
    );
    assert!(rewritten.contains(EXO_JJ_WORKSPACE_GUIDANCE));
    assert_eq!(rewrite_prompt_git_to_jj(&rewritten), rewritten);
}

#[tokio::test]
async fn trace_deck_streams_sqlite_bisects_jj_in_log2_and_mines_visit41_k_div_siblings() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_local_git_repo(
        &repo,
        &[("calc.py", "def double(x: int) -> int:\n    return x\n")],
    );

    let jsonl_path = tmp.path().join("turns_stream.jsonl");
    let sqlite_path = tmp.path().join("exo_trace.sqlite");
    let deck = GymTraceDeck::open(Some(&jsonl_path), Some(&sqlite_path))
        .await
        .expect("open GymTraceDeck");

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init jj");

    let mut worker = GymMockWorker::default();
    // Turn 0: Edit `calc.py`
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
    // Turn 1: Verify via `Python`
    worker.queue_turn(
        ExoChannel::Python,
        "Verify double(21) == 42.\nNext: python",
        "from calc import double\nassert double(21) == 42\n",
        vec![0.0, 1.0, 0.0, 0.0],
    );
    // Turn 2: `Respond`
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
            "Fix double(x) in calc.py.\n\nWork on this in a new branch from main and commit.\n"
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

    let (mut sandbox, receipt) = run_actor_scheduler_gym_episode(
        &mut worker,
        sandbox,
        "ep-trace-001",
        &task,
        &cfg,
        Arc::new(BytePlusOneBpeEncoder),
        Some(&deck),
    )
    .await
    .expect("run_actor_scheduler_gym_episode");

    assert_eq!(receipt.total_turns_executed, 3);
    assert!(receipt.last_turn_pre_state.is_some());
    assert!(!receipt.last_turn_tokens.is_empty());
    assert!(
        worker.prefills[0].contains(EXO_JJ_WORKSPACE_GUIDANCE)
            && !worker.prefills[0].contains("new branch from main"),
        "Byte-0 prompt must use rewrite_prompt_git_to_jj"
    );

    // 1. Verify `turns_stream.jsonl` + SQLite `exo_turns` roundtrip exact records!
    let jsonl_lines: Vec<_> = std::fs::read_to_string(&jsonl_path)
        .expect("read jsonl")
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(jsonl_lines.len(), 3);

    let db_turns = deck
        .load_episode_turns("ep-trace-001")
        .await
        .expect("load_episode_turns");
    assert_eq!(db_turns, receipt.turn_records);
    assert_eq!(db_turns[0].channel, ExoChannel::Edit);
    assert_eq!(db_turns[1].channel, ExoChannel::Python);
    assert_eq!(db_turns[2].channel, ExoChannel::Respond);
    assert!(!db_turns[0].bank_spans.is_empty());

    // 2. Build a 12-milestone `jj` DAG where milestone #7 introduces a regression (`REGRESSED = True`)
    // and verify `bisect_jj_milestones` pinpoints #7 in `<= 5` probes (`O(log_2 M)`)!
    let mut milestone_turns = Vec::new();
    for step in 0..12u32 {
        let regressed = step >= 7;
        let content = format!("STEP = {step}\nREGRESSED = {regressed}\n");
        std::fs::write(repo.join("calc.py"), content.as_bytes()).expect("write step");
        exec_commit(
            &mut sandbox,
            TurnId(10 + step),
            &CommitRequest {
                message: format!("milestone {step}"),
                verify_cmd: NonEmptyVec::singleton("true".to_string()),
            },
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

    let milestones = extract_jj_milestones_from_turns(&milestone_turns);
    assert_eq!(milestones.len(), 12);
    let bisect = bisect_jj_milestones(&mut sandbox, &milestones, |_node, ws_root| {
        let path = ws_root.join("calc.py");
        async move {
            let txt = std::fs::read_to_string(path)?;
            Ok(txt.contains("REGRESSED = false"))
        }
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
    assert!(
        bisect.probes_executed <= 5,
        "O(log_2 12) bisector should take <= 5 probes, took {}",
        bisect.probes_executed
    );

    // 3. Verify `--mine-siblings` (`mine_visit41_siblings_at_turn`) rewinds to `t - 1` (`pre_turn_jj_op_id`),
    // builds an orthonormal `Visit-41` QR basis across `K = 3` siblings, and computes exact `k_div = first_diff(Pass, Fail)`!
    let pre_op = db_turns[0].pre_turn_jj_op_id.clone();

    // Baseline failing turn tokens: identical shared thinking prefix `"Inspect calc.\nNext: edit"`,
    // diverging inside payload (`"return x * 3"` vs passing sibling `"return x * 2"`).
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
    let pass_payload = serde_json::to_string(&EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("calc.py").expect("path"),
            old: "    return x".to_string(),
            new: "    return x * 2".to_string(),
            replace_all: false,
        }),
    })
    .expect("pass json");

    // Queue baseline + 3 Visit-41 siblings on `worker`:
    let mut sib_worker = GymMockWorker::default();
    sib_worker.queue_turn(
        ExoChannel::Edit,
        shared_thinking,
        fail_payload.clone(),
        vec![2.0, 0.0, 0.0, 0.0],
    );
    let state_t0 = ExoEpisodeState::new(
        ExoEpistemicState::default(),
        receipt.final_root_context_tree.clone(),
    );
    let baseline_spec = portia_core::CoalgebraDomainEnv::<portia_core::InklingExoIsaProtocol>::open_turn_spec(
        &state_t0,
        0,
    )
    .expect("spec");
    let baseline_out = sib_worker
        .generate_span(baseline_spec, &CaptureRequest::none())
        .expect("baseline span");
    let baseline_fail_tokens: Vec<u32> = baseline_out
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();

    // Sibling 0: still fails (`x * 4`), vector `[3.0, 1.0, 0.0, 0.0]`
    // Sibling 1: PASSES (`x * 2`), vector `[1.0, 2.0, 1.0, 0.0]` -> diverges inside payload after shared prefix!
    // Sibling 2: fails (`x - 1`), vector `[0.0, 1.0, 3.0, 2.0]`
    let sib0_payload = fail_payload.replace("x * 3", "x * 4");
    let sib2_payload = fail_payload.replace("x * 3", "x - 1");
    sib_worker.queue_turn(
        ExoChannel::Edit,
        shared_thinking,
        sib0_payload,
        vec![3.0, 1.0, 0.0, 0.0],
    );
    sib_worker.queue_turn(
        ExoChannel::Edit,
        shared_thinking,
        pass_payload.clone(),
        vec![1.0, 2.0, 1.0, 0.0],
    );
    sib_worker.queue_turn(
        ExoChannel::Edit,
        shared_thinking,
        sib2_payload,
        vec![0.0, 1.0, 3.0, 2.0],
    );
    sib_worker.observed_visit41_ranks.clear();

    let pre_snap = SnapshotId::new("root_pre_t0");
    let prefix_tokens = flatten_token_tape(&state_t0.context_tree).total_tokens;

    let mining = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut sib_worker,
        &state_t0,
        TurnId(0),
        &pre_op,
        &pre_snap,
        prefix_tokens,
        &baseline_fail_tokens,
        3,
        42,
        |_idx, _ch, _payload, outcome_opt, ws_root| async move {
            assert!(outcome_opt.is_some_and(|o| matches!(o, portia_exo::ExoToolOutcome::Ok { .. })));
            let body = std::fs::read_to_string(ws_root.join("calc.py"))?;
            Ok(body.contains("return x * 2"))
        },
    )
    .await
    .expect("mine_visit41_siblings_at_turn");

    assert_eq!(sib_worker.observed_visit41_ranks, vec![0, 1, 2]);
    assert_eq!(
        sib_worker.replayed_snapshots,
        vec![
            (pre_snap.clone(), prefix_tokens),
            (pre_snap.clone(), prefix_tokens),
            (pre_snap.clone(), prefix_tokens),
        ],
        "worker.replay_from_snapshot MUST reset to exact t - 1 KV snapshot before every sibling!"
    );
    assert_eq!(mining.basis_rank, 3);
    assert!(!mining.siblings[0].passed);
    assert!(mining.siblings[1].passed);
    assert!(!mining.siblings[2].passed);

    let expected_k_div =
        compute_k_div_first_diff(&mining.siblings[1].turn_tokens, &baseline_fail_tokens);
    assert!(expected_k_div.is_some_and(|k| k > 10));
    assert_eq!(mining.best_k_div, expected_k_div);
    let locus = mining
        .best_unforced_locus
        .as_ref()
        .expect("passing sibling must record FirstUnforcedLocus");
    assert_eq!(Some(locus.raw_divergence_index), expected_k_div);
    assert_eq!(Some(locus.locus_index), expected_k_div);
    assert_eq!(locus.pass_token_id, Some(u32::from(b'2') + 1));
    assert_eq!(locus.fail_token_id, Some(u32::from(b'3') + 1));

    // 4. Missing or empty Visit-41 capture MUST fail closed with `GymError::MissingVisit41Capture` (`0` fake hash shims!):
    let mut missing_worker = GymMockWorker::default();
    missing_worker.queue_turn(ExoChannel::Edit, shared_thinking, pass_payload, Vec::new());
    let missing_err = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut missing_worker,
        &state_t0,
        TurnId(0),
        &pre_op,
        &pre_snap,
        prefix_tokens,
        &baseline_fail_tokens,
        1,
        42,
        |_idx, _ch, _payload, _outcome_opt, _ws_root| async move { Ok(true) },
    )
    .await
    .expect_err("missing Visit-41 site capture must fail closed");
    assert!(
        matches!(missing_err, GymError::MissingVisit41Capture { .. }),
        "expected MissingVisit41Capture, got {missing_err:?}"
    );
}

#[test]
fn visit41_whitening_zeros_empirical_outliers_clips_carrier_spikes_and_verifies_sibling_outcomes() {
    // 1. Verify `EMPIRICAL_OUTLIER_COORDS` (`dim = 2304 > 2230`), `(mu_bg, precision_scale)`, and
    //    `+32.4` RMS carrier spike clipping on `append_orthonormal_visit41_direction_whitened`!
    let d = INKLING_HIDDEN_SIZE;
    let mut mu_bg = vec![1.0f32; d];
    let mut precision_scale = vec![0.5f32; d];
    mu_bg[10] = -2.0;
    precision_scale[10] = 2.0;

    let mut raw = vec![1.5f32; d]; // centered = +0.5, scaled = +0.25 -> bulk_rms ~= 0.25
    raw[10] = -1.5; // centered = +0.5, scaled = +1.0
    for &outlier_idx in &EMPIRICAL_OUTLIER_COORDS {
        raw[outlier_idx] = 500.0; // must be strictly zeroed!
    }
    raw[500] = 1.0 + (32.4 * 0.25 / 0.5); // +32.4 * bulk_rms spike on non-empirical coordinate!

    let spec = Visit41WhiteningSpec::with_background_whitening(mu_bg, precision_scale);
    let mut basis = Vec::new();
    assert!(append_orthonormal_visit41_direction_whitened(
        &mut basis, &raw, &spec
    ));
    let q0 = &basis[0];
    assert_eq!(q0.len(), d);
    for &outlier_idx in &EMPIRICAL_OUTLIER_COORDS {
        assert_eq!(
            q0[outlier_idx], 0.0,
            "empirical outlier coord {outlier_idx} must be identically 0.0 in Visit-41 basis"
        );
    }
    // Carrier spike at coord 500 was clipped to `6.0 * bulk_rms`, so `(q0[500])^2 < 0.05` (never dominating `Q_k`)!
    assert!(
        (q0[500] * q0[500]) < 0.05,
        "clipped carrier coordinate must not dominate unit basis vector: q0[500]={}",
        q0[500]
    );

    // 2. Verify `is_verified_nonempty_diff_sibling_outcome` strictly rejects `Read` / `Edit` / empty diff!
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
    assert!(
        !is_verified_nonempty_diff_sibling_outcome(&dirty_pre, Some(&read_call), Some(&read_ok)),
        "plain Read must NEVER pass sibling grading even on non-empty diff!"
    );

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
    assert!(
        !is_verified_nonempty_diff_sibling_outcome(
            &dirty_pre,
            Some(&bash_call),
            Some(&bash_empty_diff)
        ),
        "Bash check on empty diff must NOT pass sibling grading!"
    );

    let bash_verified = ExoToolOutcome::Ok {
        channel: ExoChannel::Bash,
        rendered_wire_body: "1 passed".to_string(),
        exit_code: Some(0),
        tracked_tree_mutated: false,
        tracked_diff_nonempty_vs_base: true,
        verification_passed: true,
        touched_paths: Vec::new(),
    };
    assert!(is_verified_nonempty_diff_sibling_outcome(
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

    // 3. `resolve_plain_bpe_encoder_for_model` fails closed on missing tokenizer.json!
    let err = resolve_plain_bpe_encoder_for_model("/nonexistent/inkling-checkpoint-missing")
        .expect_err("missing tokenizer.json must fail closed");
    assert!(matches!(err, GymError::TokenizerResolution { .. }));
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
        use portia_lab::{
            build_deflation_wire_spec_safetensors, persist_deflation_basis_safetensors,
            read_deflation_basis_safetensors,
        };

        let tmp = tempfile::tempdir().expect("tempdir");
        let mut basis = Vec::with_capacity(k);
        for row_idx in 0..k {
            let mut row = Vec::with_capacity(d);
            for col_idx in 0..d {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(((row_idx * 4099 + col_idx) as u64).wrapping_mul(1442695040888963407));
                let val = ((h >> 40) as f32) / 16_777_216.0 - 0.5;
                row.push(val);
            }
            basis.push(row);
        }

        let (sha_a, path_a) =
            persist_deflation_basis_safetensors(tmp.path(), &basis).expect("persist first");
        let (sha_b, path_b) =
            persist_deflation_basis_safetensors(tmp.path(), &basis).expect("persist idempotent");
        prop_assert_eq!(&sha_a, &sha_b);
        prop_assert_eq!(sha_a.len(), 16);
        prop_assert_eq!(&path_a, &path_b);

        let loaded = read_deflation_basis_safetensors(&path_a).expect("read back basis");
        prop_assert_eq!(&loaded, &basis);

        let wire =
            build_deflation_wire_spec_safetensors(tmp.path(), &basis).expect("build wire spec");
        prop_assert!(wire.prior_whitened_vectors.is_empty());
        prop_assert_eq!(wire.spec_sha16.as_deref(), Some(sha_a.as_str()));
        prop_assert_eq!(wire.safetensors_path.as_deref(), Some(path_a.as_path()));
        prop_assert_eq!(wire.gamma, 1.0);
        prop_assert_eq!(wire.max_rut_lag, 4);
        prop_assert_eq!(wire.rut_cosine_threshold, Some(0.98));
    }
}

#[tokio::test]
async fn sustained_80_turn_safetensors_deflation_stream_stays_under_12_mib_with_zero_float_arrays()
{
    use portia_core::exo::TmlReasoningEffort;
    use portia_core::CoalgebraDomainEnv;
    use portia_exo::scheduler::ActorTurnStreamRecord;
    use portia_exo::{ActorId, ExoRoleStance};
    use portia_lab::{
        build_deflation_wire_spec_safetensors, read_deflation_basis_safetensors, ExoEpisodeRow,
        JJ_REPLAY_ARCHIVE_FILENAME,
    };
    use std::io::Write;

    let _ = JJ_REPLAY_ARCHIVE_FILENAME;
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

    // Pre-generate up to `k = 8` `[k, 2304]` `Visit-41` directions (`INKLING_HIDDEN_SIZE == 2304`).
    let mut growing_basis: Vec<Vec<f32>> = Vec::new();
    let mut wire_file = std::fs::File::create(&wire_stream_path).expect("create wire jsonl");

    let base_ep_tree = portia_core::hylo::RoseTree {
        label: portia_exo::ContextNode::RootSession,
        children: Vec::new(),
    };

    for turn_idx in 0..80u32 {
        // Grow deflation basis every 10 turns up to rank `k = 8` (`[8, 2304]`), exercising both
        // new `.safetensors` writes and idempotent content-addressed cache hits across 80 turns!
        if turn_idx % 10 == 0 && growing_basis.len() < 8 {
            let k_idx = growing_basis.len();
            let row: Vec<f32> = (0..INKLING_HIDDEN_SIZE)
                .map(|c| (((k_idx * 2304 + c) % 97) as f32 - 48.0) * 0.01)
                .collect();
            growing_basis.push(row);
        }

        let deflator_spec = build_deflation_wire_spec_safetensors(&vault_dir, &growing_basis)
            .expect("build .safetensors deflation wire spec");
        assert!(
            deflator_spec.prior_whitened_vectors.is_empty(),
            "prior_whitened_vectors MUST be empty on the wire"
        );
        let st_path = deflator_spec
            .safetensors_path
            .as_ref()
            .expect("safetensors_path set");
        let roundtrip = read_deflation_basis_safetensors(st_path).expect("read .safetensors");
        assert_eq!(roundtrip.len(), growing_basis.len());
        assert_eq!(roundtrip[0].len(), INKLING_HIDDEN_SIZE);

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
        assert!(
            !wire_line.contains("prior_whitened_vectors"),
            "serialized wire spec must omit empty prior_whitened_vectors (`0` float-2304 arrays)!"
        );
        writeln!(wire_file, "{wire_line}").expect("write wire line");

        let rec = ActorTurnStreamRecord {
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
        };
        deck.record_turn("ep-80-turn-deflation", &rec)
            .await
            .expect("record turn");
    }
    drop(wire_file);

    let jsonl_bytes = std::fs::metadata(&jsonl_path).expect("jsonl meta").len();
    let wire_bytes = std::fs::metadata(&wire_stream_path)
        .expect("wire meta")
        .len();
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
    assert_eq!(
        safetensors_count, 8,
        "8 distinct basis ranks across 80 turns must deduplicate to exactly 8 .safetensors files"
    );

    let combined_bytes = jsonl_bytes + wire_bytes + safetensors_total_bytes;
    let max_budget_bytes: u64 = 12 * 1024 * 1024; // 12 MiB
    assert!(
        combined_bytes < max_budget_bytes,
        "80-turn sustained deflation stream ({combined_bytes} bytes: jsonl={jsonl_bytes}, wire={wire_bytes}, safetensors={safetensors_total_bytes}) exceeded 12 MiB budget!"
    );

    let jsonl_text = std::fs::read_to_string(&jsonl_path).expect("read jsonl");
    assert!(!jsonl_text.contains("prior_whitened_vectors"));

    let loaded_turns = deck
        .load_episode_turns("ep-80-turn-deflation")
        .await
        .expect("load 80 turns from sqlite");
    assert_eq!(loaded_turns.len(), 80);
    assert!(loaded_turns[79].deflation_spec_sha16.is_some());
    assert_eq!(loaded_turns[79].visit41_anchor_id, Some(80));
    assert_eq!(loaded_turns[79].l23_clause_attn_mass, vec![0.14, 0.03, 0.21]);
}

#[tokio::test]
async fn finalizer_archives_vcs_replay_tar_gz_and_restores_offline_jj_op_time_travel() {
    use portia_lab::{
        restore_jj_replay_archive, GymEpisodeFinalizer, JJ_REPLAY_ARCHIVE_FILENAME,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("live_container_ws");
    init_local_git_repo(&repo, &[("service.py", "MILESTONE = 0\n")]);

    let mut sandbox =
        JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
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
            &CommitRequest {
                message: format!("seal milestone {step}"),
                verify_cmd: NonEmptyVec::singleton("true".to_string()),
            },
        )
        .await
        .expect("commit io")
        .expect("commit ok");
        let _ = sandbox
            .finalize_to_git_head()
            .await
            .expect("export to git head");
        let dig = sandbox.tracked_tree_digest().await.expect("digest");
        milestone_ops.push((dig.jj_op_id, body));
    }
    drop(sandbox);

    // Finalize episode into `artifacts/patch/model.patch` + `vcs_replay.jj.tar.gz`, then tear down
    // (`remove_dir_all`) the original workspace completely to simulate Docker container removal!
    let patch_dir = tmp.path().join("artifacts").join("patch");
    let patch_path = patch_dir.join("model.patch");
    let receipt = GymEpisodeFinalizer::new("task-jj-replay-d5", "", &base_rev, &patch_path)
        .with_local_workspace(&repo)
        .finalize_shielded()
        .await
        .expect("finalize_shielded");

    let archive_path = receipt
        .jj_replay_archive_path
        .expect("FinalizedPatchReceipt must record jj_replay_archive_path");
    assert_eq!(
        archive_path.file_name().and_then(|s| s.to_str()),
        Some(JJ_REPLAY_ARCHIVE_FILENAME)
    );
    assert!(archive_path.is_file());
    assert!(receipt.patch_bytes > 0);

    // Destroy original workspace (`container teardown`)!
    std::fs::remove_dir_all(&repo).expect("destroy original workspace");
    assert!(!repo.exists());

    // Restore `vcs_replay.jj.tar.gz` into a brand-new offline directory and time-travel across
    // `op_3 -> op_1 -> op_2 -> op_0` via `jj op restore`!
    let offline_ws = tmp.path().join("offline_replay_ws");
    restore_jj_replay_archive(&archive_path, &offline_ws).expect("restore_jj_replay_archive");
    assert_eq!(
        std::fs::read_to_string(offline_ws.join("service.py")).expect("read head"),
        "MILESTONE = 3\n"
    );

    let mut offline_sb =
        JjSandbox::init_or_attach(InProcessGuestPort::new(&offline_ws), WorkspaceLease::default())
            .await
            .expect("re-attach JjSandbox to restored offline archive");
    for (op_id, expected_body) in milestone_ops.iter().rev() {
        offline_sb
            .rewind_to_op(op_id)
            .await
            .expect("offline jj op restore must succeed without container");
        let actual =
            std::fs::read_to_string(offline_ws.join("service.py")).expect("read restored file");
        assert_eq!(&actual, expected_body, "mismatch after restoring op {op_id}");
    }
}

#[tokio::test]
async fn mine_visit41_siblings_one_rtt_generate_deflated_siblings_persists_safetensors_basis_and_grades_k_div()
{
    use portia_core::relay::protocol::{
        ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
    };
    use portia_core::CoalgebraDomainEnv;
    use portia_lab::{
        mine_visit41_siblings_at_turn_with_vault, persist_deflation_basis_safetensors,
        read_deflation_basis_safetensors,
    };

    #[derive(Debug, Default)]
    struct OneRttDeflatedWorker {
        replayed_snapshots: Vec<(SnapshotId, usize)>,
        deflated_requests: Vec<ExoDeflatedSiblingsRequest>,
        generate_span_calls: usize,
        planned_siblings: Vec<(ExoChannel, String, String)>,
        basis_rows_to_write: Vec<Vec<f32>>,
        reported_basis_rank: usize,
    }

    impl WorkerTransport for OneRttDeflatedWorker {
        fn bank_resolution_policy(&self) -> BankResolutionPolicy {
            BankResolutionPolicy::AllRequestedMounted
        }
        fn reset_session(&mut self) -> RuntimeResult<()> {
            Ok(())
        }
        fn reset_task_state(&mut self) -> RuntimeResult<()> {
            Ok(())
        }
        fn prefill(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            chunk: LotlNormalizedWireChunk,
            _kv_disposition: KvPrefillDisposition,
            _capture: &CaptureRequest,
        ) -> RuntimeResult<PrefillOutcome> {
            Ok(PrefillOutcome {
                token_ids: ascii_bpe(chunk.as_str()),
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
        ) -> RuntimeResult<SampledTokenOutcome> {
            panic!("unused")
        }
        fn consume_token(
            &mut self,
            _bank: CartridgeBank,
            _pen: PenOwner,
            _token_id: u32,
            _capture: &CaptureRequest,
        ) -> RuntimeResult<ConsumeTokenOutcome> {
            panic!("unused")
        }
        fn generate_span(
            &mut self,
            _spec: ExoIsaTurnRequestSpec,
            _capture: &CaptureRequest,
        ) -> RuntimeResult<GeneratedSpanOutcome> {
            self.generate_span_calls += 1;
            panic!("1-RTT GenerateDeflatedSiblings path must not fall back to sequential generate_span")
        }
        fn replay_from_snapshot(
            &mut self,
            snapshot_id: SnapshotId,
            prefix_unchanged_tokens: usize,
            suffix_spans: Vec<ReplaySuffixSpan>,
            _save_post_replay_snapshot: Option<SnapshotId>,
        ) -> RuntimeResult<ReplayedSnapshotOutcome> {
            assert!(
                suffix_spans.is_empty(),
                "1-RTT sibling root restore must replay empty suffix_spans"
            );
            self.replayed_snapshots
                .push((snapshot_id.clone(), prefix_unchanged_tokens));
            Ok(ReplayedSnapshotOutcome {
                snapshot_id,
                prefix_unchanged_tokens,
                replayed_suffix_tokens: 0,
                seq_len_after: prefix_unchanged_tokens,
            })
        }
        fn generate_deflated_siblings(
            &mut self,
            request: ExoDeflatedSiblingsRequest,
        ) -> RuntimeResult<ExoDeflatedSiblingsReply> {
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

            let mut siblings = Vec::with_capacity(self.planned_siblings.len());
            for (sib_idx, (channel, thinking_md, raw_payload)) in
                self.planned_siblings.iter().cloned().enumerate()
            {
                let think_toks = ascii_bpe(&thinking_md);
                let mut payload_toks = ascii_bpe(&raw_payload);
                payload_toks.push(TOK_END_MESSAGE);
                let spans = vec![
                    PenSpanRecord {
                        step_index: 0,
                        phase: RelayPhase::TurnOpenPrefill,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: spec.role_stance_bank,
                        text: "<|message_model|><|content_thinking|>".to_string(),
                        token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
                    },
                    PenSpanRecord {
                        step_index: 1,
                        phase: RelayPhase::ThinkingBody,
                        pen: PenOwner::PayloadPen,
                        producer_bank: Some(spec.role_stance_bank),
                        consumer_bank: spec.role_stance_bank,
                        text: thinking_md.clone(),
                        token_ids: think_toks,
                    },
                    PenSpanRecord {
                        step_index: 2,
                        phase: RelayPhase::PostThinkingPrefill,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: spec.orient_bank,
                        text: "<|end_message|><|message_model|>".to_string(),
                        token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
                    },
                    PenSpanRecord {
                        step_index: 3,
                        phase: RelayPhase::ModeLabel,
                        pen: PenOwner::RouterPen,
                        producer_bank: Some(spec.orient_bank),
                        consumer_bank: CartridgeBank::ExoPayload(channel),
                        text: channel.token_str().to_string(),
                        token_ids: vec![channel.token_id()],
                    },
                    PenSpanRecord {
                        step_index: 4,
                        phase: RelayPhase::PayloadBody,
                        pen: PenOwner::PayloadPen,
                        producer_bank: Some(CartridgeBank::ExoPayload(channel)),
                        consumer_bank: CartridgeBank::Base,
                        text: format!("{raw_payload}<|end_message|>"),
                        token_ids: payload_toks,
                    },
                    PenSpanRecord {
                        step_index: 5,
                        phase: RelayPhase::TurnComplete,
                        pen: PenOwner::HarnessPen,
                        producer_bank: None,
                        consumer_bank: CartridgeBank::Base,
                        text: "<|model_end_sampling|>".to_string(),
                        token_ids: vec![TOK_MODEL_END_SAMPLING],
                    },
                ];
                let seq_len_after = spans.iter().map(|s| s.token_ids.len()).sum();
                siblings.push(ExoIsaTurnOutput {
                    channel,
                    orient_thinking_md: thinking_md,
                    plan_section_md: None,
                    raw_payload,
                    injected_hud: None,
                    thinking_truncated: false,
                    spans,
                    seq_len_after,
                    captured_sites: BTreeMap::new(),
                    l23_clause_attn_mass: Vec::new(),
                    v41_whitened_max_lag4_cos: Some(0.08),
                    visit41_anchor_id: Some(sib_idx as i64),
                    states_blob_sha256: None,
                });
            }

            let out_path = request.basis_safetensors_out.clone();
            let k = siblings.len();
            self.deflated_requests.push(request);
            Ok(ExoDeflatedSiblingsReply {
                siblings,
                stem_token_counts: vec![24; k],
                basis_rank: self.reported_basis_rank,
                shared_prefix_seq_len: 19,
                max_pairwise_whitened_abs_cos: 0.04,
                basis_safetensors_path: out_path,
                basis_vectors: Vec::new(),
                basis_blob_sha256: None,
            })
        }
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo_1rtt");
    init_local_git_repo(&repo, &[("calc.py", "def double(x):\n    return x\n")]);
    let mut sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init JjSandbox");
    let pre_op = sandbox.tracked_tree_digest().await.expect("digest").jj_op_id;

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
    let pass_payload = serde_json::to_string(&EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("calc.py").expect("path"),
            old: "    return x".to_string(),
            new: "    return x * 2".to_string(),
            replace_all: false,
        }),
    })
    .expect("pass json");

    let mut seed_worker = GymMockWorker::default();
    seed_worker.queue_turn(
        ExoChannel::Edit,
        shared_thinking,
        fail_payload.clone(),
        vec![1.0, 0.0, 0.0, 0.0],
    );
    let state_t0 = ExoEpisodeState::new(
        ExoEpistemicState::default(),
        portia_core::hylo::RoseTree {
            label: portia_exo::ContextNode::RootSession,
            children: Vec::new(),
        },
    );
    let base_spec =
        CoalgebraDomainEnv::<portia_core::InklingExoIsaProtocol>::open_turn_spec(&state_t0, 0)
            .expect("open_turn_spec");
    let baseline_out = seed_worker
        .generate_span(base_spec, &CaptureRequest::none())
        .expect("baseline span");
    let baseline_fail_tokens: Vec<u32> = baseline_out
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();

    let expected_basis = vec![vec![1.0_f32, 0.0, 0.0, 0.0], vec![0.0_f32, 1.0, 0.0, 0.0]];
    let mut one_rtt_worker = OneRttDeflatedWorker {
        replayed_snapshots: Vec::new(),
        deflated_requests: Vec::new(),
        generate_span_calls: 0,
        planned_siblings: vec![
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
    };

    let vault_dir = tmp.path().join("vault_d1");
    let pre_snap = SnapshotId::new("snap_1rtt_t0");
    let receipt = mine_visit41_siblings_at_turn_with_vault(
        &mut sandbox,
        &mut one_rtt_worker,
        &state_t0,
        TurnId(0),
        &pre_op,
        &pre_snap,
        19,
        &baseline_fail_tokens,
        2,
        1234,
        &Visit41WhiteningSpec::default(),
        None,
        Some(&vault_dir),
        |_idx, _ch, _call_opt, _payload, outcome_opt, ws_root| async move {
            assert!(outcome_opt.is_some_and(|o| matches!(o, ExoToolOutcome::Ok { .. })));
            let body = std::fs::read_to_string(ws_root.join("calc.py"))?;
            Ok(body.contains("return x * 2"))
        },
    )
    .await
    .expect("1-RTT mine_visit41_siblings_at_turn_with_vault");

    assert_eq!(one_rtt_worker.generate_span_calls, 0);
    assert_eq!(
        one_rtt_worker.replayed_snapshots,
        vec![(pre_snap.clone(), 19)],
        "1-RTT path must restore root KV snapshot exactly ONCE before generate_deflated_siblings"
    );
    assert_eq!(one_rtt_worker.deflated_requests.len(), 1);
    assert_eq!(
        one_rtt_worker.deflated_requests[0].stem_tokens,
        DEFAULT_DEFLATED_SIBLING_STEM_TOKENS
    );
    assert_eq!(one_rtt_worker.deflated_requests[0].seed_base, Some(1234));
    assert_eq!(receipt.basis_rank, 2);
    assert_eq!(receipt.stem_token_counts, vec![24, 24]);
    assert!(!receipt.siblings[0].passed);
    assert!(receipt.siblings[1].passed);
    let expected_k_div =
        compute_k_div_first_diff(&receipt.siblings[1].turn_tokens, &baseline_fail_tokens);
    assert_eq!(receipt.best_k_div, expected_k_div);
    assert!(receipt.best_unforced_locus.is_some());
    let persisted_path = receipt
        .basis_safetensors_path
        .as_ref()
        .expect("persisted basis_safetensors_path");
    assert!(persisted_path.is_file());
    assert!(receipt.basis_spec_sha16.is_some());
    let loaded_rows =
        read_deflation_basis_safetensors(persisted_path).expect("read persisted safetensors");
    assert_eq!(loaded_rows, expected_basis);

    // Mismatched `loaded_basis.len() != reply.basis_rank` must fail closed (never silently fall back):
    one_rtt_worker.reported_basis_rank = 1;
    let mismatch_err = mine_visit41_siblings_at_turn_with_vault(
        &mut sandbox,
        &mut one_rtt_worker,
        &state_t0,
        TurnId(0),
        &pre_op,
        &pre_snap,
        19,
        &baseline_fail_tokens,
        2,
        5678,
        &Visit41WhiteningSpec::default(),
        None,
        Some(&vault_dir),
        |_idx, _ch, _call_opt, _payload, _outcome_opt, _ws_root| async move { Ok(true) },
    )
    .await
    .expect_err("basis row count mismatch must fail closed");
    assert!(
        mismatch_err.to_string().contains("basis_rank"),
        "unexpected error: {mismatch_err}"
    );
}
