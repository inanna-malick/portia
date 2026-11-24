//! Station `U3` integration & `proptest` suite for `portia-lab gym`:
//! - Stratified repo-disjoint `Dev-30 ⊥ Blind-83` vault + `5`-fold leave-repo-out CV (`0` repo leaks)
//!   and `--unseal-blind-83` cliff guard (`GymManifestError::BlindVaultSealed`),
//! - `rewrite_prompt_git_to_jj` stripping trailing `DeepSWE` Git branch boilerplate idempotently,
//! - `run_actor_scheduler_gym_episode` streaming `(actor_id, turn_id, channel, bank_spans, jj_op_id, rng_seed)`
//!   to `turns_stream.jsonl` + `sqlx` SQLite (`exo_episodes`, `exo_turns`),
//! - `bisect_jj_milestones` (`O(log_2 M)` `jj op restore` milestone bisector),
//! - `mine_visit41_siblings_at_turn` (`t - 1` `Visit-41` QR-deflated sibling rollouts + exact
//!   `k_div = first_diff(Pass, Fail)`).

use portia_core::coords::CapturedLayerState;
use portia_core::exo::{
    ExoChannel, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner};
use portia_exo::sandbox::{exec_commit, InProcessGuestPort, JjSandbox};
use portia_exo::{
    CommitRequest, EditRequest, ExoEpisodeState, ExoEpistemicState, NonEmptyVec, RespondRequest,
    SingleFileEdit, TurnId, WorkspaceLease, WorkspaceRelPath,
};
use portia_lab::{
    append_orthonormal_visit41_direction, bisect_jj_milestones, canonical_deepswe_113_vault,
    compute_k_div_first_diff, extract_jj_milestones_from_turns, extract_repo_slug,
    mine_visit41_siblings_at_turn, partition_tasks_leave_repo_out, rewrite_prompt_git_to_jj,
    run_actor_scheduler_gym_episode, visit41_site_coord, DeepSweTaskManifest, DeepSweTaskSpec,
    GymManifestError, GymRunConfig, GymSuiteFilter, GymTraceDeck, ALL_DEEPSWE_113_TASK_IDS,
    CANARY_5_TASK_IDS, DEEPSWE_MANIFEST_SCHEMA_VERSION, EXO_JJ_WORKSPACE_GUIDANCE,
    LEAVE_REPO_OUT_FOLD_COUNT,
};
use portia_runtime::{
    CaptureRequest, ConsumeTokenOutcome, GeneratedSpanOutcome, PrefillOutcome,
    Result as RuntimeResult, SampledTokenOutcome, WorkerTransport,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::process::Command;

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
        Some(&deck),
    )
    .await
    .expect("run_actor_scheduler_gym_episode");

    assert_eq!(receipt.total_turns_executed, 3);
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

    let mining = mine_visit41_siblings_at_turn(
        &mut sandbox,
        &mut sib_worker,
        &state_t0,
        TurnId(0),
        &pre_op,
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
    assert_eq!(mining.basis_rank, 3);
    assert!(!mining.siblings[0].passed);
    assert!(mining.siblings[1].passed);
    assert!(!mining.siblings[2].passed);

    let expected_k_div =
        compute_k_div_first_diff(&mining.siblings[1].turn_tokens, &baseline_fail_tokens);
    assert!(expected_k_div.is_some_and(|k| k > 10));
    assert_eq!(mining.best_k_div, expected_k_div);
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
}
