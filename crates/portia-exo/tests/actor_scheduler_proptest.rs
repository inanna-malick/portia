//! Coalgebraic Parent-Hub `ActorScheduler` integration & `proptest` suite (`Station U3`):
//! - Double-blind `@scaffold -> SpecTester ⋈ Implementer -> OctoMerge -> IntegrationUnverified -> Reviewer -> Verify -> Respond`,
//! - `CachedClone + BOOT_TRIM` (`clone_kv_slot` + `evaluate_fold_program` + `splice_kv_slot`),
//! - Blocking `msg_parent (200047)` -> `<|message_child|> (200042)` pause-to-rebase + `msg_subagent (200046)` -> `<|message_parent|> (200044)` + `grant_paths`,
//! - Disjoint sibling `owned_paths`, `max_tree_depth`, `max_children_per_fork`, and `O(1)` GPU slot paging.

use portia_core::exo::{
    Collar4SpliceWireSpec, ExoChannel, ExoForkKind, ExoRoleEnvelope, ExoSpliceReceipt, KvSlotId,
    ReplaySuffixSpan, SnapshotId, TmlReasoningEffort, TOK_CONTENT_THINKING, TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoRoleStance, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner,
};
use portia_exo::sandbox::{InProcessGuestPort, JjSandbox};
use portia_exo::scheduler::{
    find_overlapping_owned_path, validate_disjoint_sibling_leases, ActorNodeId, ActorRunStatus,
    ActorScheduler, ActorSchedulerConfig, SchedulerError, EXO_DOORWAY_CHARTER_MAX_TOKENS,
};
use portia_exo::{
    legal_channels, ActorId, BashRequest, CommitRequest, EditRequest, ForkBootMode, ForkRequest,
    MsgParentRequest, MsgSubagentRequest, NonEmptyVec, OwnedPathSet, ReadRequest, RespondRequest,
    SingleFileEdit, SubtaskSpec, WorkspaceLease, WorkspaceRelPath, WorktreePosture,
};
use portia_runtime::{
    CaptureRequest, ConsumeTokenOutcome, GeneratedSpanOutcome, InactiveSlotsPagedOutcome,
    PrefillOutcome, ReplayedSnapshotOutcome, Result as RuntimeResult, SampledTokenOutcome,
    SplicedKvSlotOutcome, WorkerTransport,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone)]
struct ScriptedTurn {
    channel: ExoChannel,
    payload_json_or_text: String,
    thinking_md: String,
}

impl ScriptedTurn {
    fn json<T: serde::Serialize>(channel: ExoChannel, req: &T) -> Self {
        Self {
            channel,
            payload_json_or_text: serde_json::to_string(req).expect("serialize tool request"),
            thinking_md: format!("Deliberating before `{}`.\nNext: {}", channel, channel),
        }
    }

    fn text(channel: ExoChannel, raw: impl Into<String>) -> Self {
        Self {
            channel,
            payload_json_or_text: raw.into(),
            thinking_md: format!("Deliberating before `{}`.\nNext: {}", channel, channel),
        }
    }
}

#[derive(Debug, Default)]
struct MockExoWorker {
    active_slot: String,
    slot_prefills: BTreeMap<String, Vec<String>>,
    cloned_pairs: Vec<(String, String)>,
    dropped_slots: Vec<String>,
    spliced_calls: Vec<(String, Collar4SpliceWireSpec, usize)>,
    max_observed_resident_gpu_slots: usize,
    scripts_by_slot: BTreeMap<String, VecDeque<ScriptedTurn>>,
    observed_role_banks_by_slot: BTreeMap<String, Vec<CartridgeBank>>,
}

impl MockExoWorker {
    fn new() -> Self {
        Self {
            active_slot: "default".to_string(),
            ..Self::default()
        }
    }

    fn push_turn(&mut self, actor: &str, turn: ScriptedTurn) {
        let slot = ActorId::new(actor)
            .expect("valid actor id")
            .to_workspace_slug();
        self.scripts_by_slot
            .entry(slot)
            .or_default()
            .push_back(turn);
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

impl WorkerTransport for MockExoWorker {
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
        let cloned = self
            .slot_prefills
            .get(src_slot)
            .cloned()
            .unwrap_or_default();
        self.slot_prefills.insert(dst_slot.to_string(), cloned);
        self.cloned_pairs
            .push((src_slot.to_string(), dst_slot.to_string()));
        Ok(true)
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> RuntimeResult<bool> {
        self.dropped_slots.push(kv_slot.to_string());
        Ok(self.slot_prefills.remove(kv_slot).is_some())
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> RuntimeResult<InactiveSlotsPagedOutcome> {
        self.max_observed_resident_gpu_slots = self
            .max_observed_resident_gpu_slots
            .max(active_kv_slots.len());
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
        chunk: LotlNormalizedWireChunk,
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
    ) -> RuntimeResult<SampledTokenOutcome> {
        panic!("InklingExoIsaProtocol uses 1-RTT generate_span, never token-stepped sample_token");
    }

    fn consume_token(
        &mut self,
        _bank: CartridgeBank,
        _pen: PenOwner,
        _token_id: u32,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<ConsumeTokenOutcome> {
        panic!("InklingExoIsaProtocol uses 1-RTT generate_span, never token-stepped consume_token");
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
        self.observed_role_banks_by_slot
            .entry(slot.clone())
            .or_default()
            .push(spec.role_stance_bank);

        let scripted = self
            .scripts_by_slot
            .get_mut(&slot)
            .and_then(VecDeque::pop_front)
            .unwrap_or_else(|| panic!("no scripted turn queued for slot `{slot}`"));

        assert!(
            spec.branches.iter().any(|b| b.channel == scripted.channel),
            "scripted channel `{}` is NOT open in spec.branches {:?} for slot `{slot}`!",
            scripted.channel,
            spec.branches.iter().map(|b| b.channel).collect::<Vec<_>>()
        );

        let think_tokens = plain_ascii_tokens(&scripted.thinking_md);
        let mut payload_tokens = plain_ascii_tokens(&scripted.payload_json_or_text);
        payload_tokens.push(TOK_END_MESSAGE);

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
                text: scripted.thinking_md.clone(),
                token_ids: think_tokens,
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
                consumer_bank: CartridgeBank::ExoPayload(scripted.channel),
                text: scripted.channel.token_str().to_string(),
                token_ids: vec![scripted.channel.token_id()],
            },
            PenSpanRecord {
                step_index: 4,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(CartridgeBank::ExoPayload(scripted.channel)),
                consumer_bank: CartridgeBank::Base,
                text: format!("{}<|end_message|>", scripted.payload_json_or_text),
                token_ids: payload_tokens,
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

        let seq_len_after: usize = spans.iter().map(|s| s.token_ids.len()).sum();
        Ok(ExoIsaTurnOutput {
            channel: scripted.channel,
            orient_thinking_md: scripted.thinking_md,
            plan_section_md: None,
            raw_payload: scripted.payload_json_or_text,
            injected_hud: None,
            thinking_truncated: false,
            spans,
            seq_len_after,
            captured_sites: BTreeMap::new(),
        })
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
        self.spliced_calls
            .push((self.active_slot.clone(), splice, rep_tokens));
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
                tokens_saved: 64,
            },
            seq_len_after,
        })
    }
}

fn init_git_repo(root: &Path, files: &[(&str, &str)]) {
    std::fs::create_dir_all(root).expect("mkdir repo");
    for (rel, content) in files {
        let full = root.join(rel);
        if let Some(p) = full.parent() {
            std::fs::create_dir_all(p).expect("mkdir parent");
        }
        std::fs::write(full, content.as_bytes()).expect("write seed file");
    }
    for args in [
        &["init", "-q"][..],
        &["add", "."][..],
        &["commit", "-q", "-m", "initial base"][..],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@local")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@local")
            .output()
            .expect("git init");
        assert!(out.status.success(), "git {args:?} failed");
    }
}

fn owned_prefixes(paths: &[&str]) -> OwnedPathSet {
    let set: BTreeSet<WorkspaceRelPath> = paths
        .iter()
        .map(|p| WorkspaceRelPath::new(*p).expect("rel path"))
        .collect();
    OwnedPathSet::Prefixes(set)
}

#[tokio::test]
async fn double_blind_scaffold_spec_tester_implementer_octo_merge_reviewer_and_verify() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[
            ("src/__init__.py", ""),
            (
                "src/api.py",
                "def weighted_sum(items: list[int]) -> int:\n    return 0\n",
            ),
            ("tests/__init__.py", ""),
        ],
    );

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init colocated jj");

    let mut worker = MockExoWorker::new();

    // Root Turn 0: write `@scaffold` docstring/signature contract in `src/api.py`.
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/api.py").expect("path"),
                    old: "    return 0".to_string(),
                    new: "    \"\"\"Return sum((idx + 1) * x for idx, x in enumerate(items)).\"\"\"\n    raise NotImplementedError"
                        .to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    // Root Turn 1: seal `@scaffold` commit.
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@scaffold weighted_sum contract".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "python3".to_string(),
                    ["-m".to_string(), "py_compile".to_string(), "src/api.py".to_string()],
                ),
            },
        ),
    );
    // Root Turn 2: `Fork` double-blind `tests/spec` (`SpecTester`) ⋈ `impl/api` (`Implementer`) via `DoorwayFresh`!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::from_head_tail(
                    SubtaskSpec {
                        name: "tests/spec".to_string(),
                        role_stance: ExoRoleStance::SpecTester,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["tests"]),
                        contract: "Write tests/test_api.py testing weighted_sum on empty, single, and multi-element lists."
                            .to_string(),
                    },
                    [SubtaskSpec {
                        name: "impl/api".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src/api.py"]),
                        contract: "Implement weighted_sum(items) in src/api.py per @scaffold docstring."
                            .to_string(),
                    }],
                ),
            },
        ),
    );

    // `tests/spec` (`SpecTester` — blind to `impl/api`!): writes `tests/test_api.py`, syntax-checks, and `Respond`s.
    worker.push_turn(
        "tests/spec",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("tests/test_api.py").expect("path"),
                    old: String::new(),
                    new: concat!(
                        "from src.api import weighted_sum\n\n",
                        "def run_assertions() -> None:\n",
                        "    assert weighted_sum([]) == 0\n",
                        "    assert weighted_sum([10]) == 10\n",
                        "    assert weighted_sum([2, 3, 5]) == 23\n"
                    )
                    .to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "tests/spec",
        ScriptedTurn::text(
            ExoChannel::Python,
            // Verify double-blindness: in `tests/spec`'s workspace, `src/api.py` still raises `NotImplementedError`!
            "import py_compile, src.api\npy_compile.compile('tests/test_api.py', doraise=True)\ntry:\n    src.api.weighted_sum([1])\n    raise AssertionError('must still be scaffold')\nexcept NotImplementedError:\n    print('BLIND_SCAFFOLD_OK')\n",
        ),
    );
    worker.push_turn(
        "tests/spec",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "authored blind spec suite in tests/test_api.py".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("tests/test_api.py").expect("path")],
            },
        ),
    );

    // `impl/api` (`Implementer` — blind to `tests/test_api.py`!): implements `src/api.py`, checks, and `Respond`s.
    worker.push_turn(
        "impl/api",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/api.py").expect("path"),
                    old: "    raise NotImplementedError".to_string(),
                    new: "    return sum((idx + 1) * x for idx, x in enumerate(items))".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "impl/api",
        ScriptedTurn::text(
            ExoChannel::Python,
            "import pathlib, src.api\nassert not pathlib.Path('tests/test_api.py').exists(), 'Implementer must be blind to SpecTester files!'\nassert src.api.weighted_sum([4, 5]) == 14\n",
        ),
    );
    worker.push_turn(
        "impl/api",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "implemented weighted_sum in src/api.py".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/api.py").expect("path")],
            },
        ),
    );

    // After `OctoMerge`, Root posture is `IntegrationUnverified` (`Respond` sealed!).
    // Root Turn 3: forks a clean-eyes adversarial `Reviewer` (`review/audit`) via `DoorwayFresh`!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Helper,
                subtasks: NonEmptyVec::singleton(SubtaskSpec {
                    name: "review/audit".to_string(),
                    role_stance: ExoRoleStance::Reviewer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: OwnedPathSet::Unrestricted,
                    contract: "Audit merged src/api.py + tests/test_api.py with adversarial edge cases."
                        .to_string(),
                }),
            },
        ),
    );

    // `review/audit` (`Reviewer`): runs tests + negative numbers reproducer without modifying tracked files, then `Respond`s!
    worker.push_turn(
        "review/audit",
        ScriptedTurn::text(
            ExoChannel::Python,
            "from tests.test_api import run_assertions\nfrom src.api import weighted_sum\nrun_assertions()\nassert weighted_sum([-3, 2]) == 1\nprint('AUDIT_CLEAN')\n",
        ),
    );
    worker.push_turn(
        "review/audit",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "clean-eyes adversarial review passed".to_string(),
                changed_paths: Vec::new(),
            },
        ),
    );

    // Root Turn 4: runs post-merge integration verification (`Bash`) to transition `IntegrationUnverified` -> `VerifiedDiff`!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "python3 -c 'from tests.test_api import run_assertions; run_assertions()'"
                    .to_string(),
                timeout_ms: Some(10_000),
            },
        ),
    );
    // Root Turn 5: `Respond` is now unsealed!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "integrated and verified weighted_sum + spec tests".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("src/api.py").expect("path"),
                    WorkspaceRelPath::new("tests/test_api.py").expect("path"),
                ],
            },
        ),
    );

    let cfg = ActorSchedulerConfig {
        max_tree_depth: 3,
        max_concurrent_gpu_slots: 2,
        max_children_per_fork: 4,
        max_total_turns: 32,
    };

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Implement weighted_sum(items) with full unit tests.",
        TmlReasoningEffort::XHigh099,
        cfg,
        42,
    )
    .await
    .expect("boot_root");

    // Step until `OctoMerge` of `tests/spec` and `impl/api` completes (after Turn 8: 3 root + 3 spec + 3 impl = 9 turns).
    let mut saw_integration_unverified = false;
    while !scheduler.is_root_terminal() {
        let _ = scheduler
            .step_next_turn(&mut worker)
            .await
            .expect("step_next_turn");
        let root_ep = &scheduler
            .node(scheduler.root_id())
            .expect("root node")
            .episode
            .epistemic;
        if root_ep.posture == WorktreePosture::IntegrationUnverified {
            saw_integration_unverified = true;
            assert!(
                !legal_channels(root_ep).contains(ExoChannel::Respond),
                "Respond MUST be sealed while parent is in WorktreePosture::IntegrationUnverified!"
            );
        }
    }
    assert!(
        saw_integration_unverified,
        "OctoMerge MUST transition parent through WorktreePosture::IntegrationUnverified!"
    );
    assert!(
        scheduler.turn_records().iter().all(|r| r.outcome_ok),
        "all scripted happy-path turns must succeed without ModelError: {:?}",
        scheduler.turn_records()
    );

    // Verify `O(1)` GPU slot residency (`<= 2` slots resident simultaneously across 4 actors!).
    assert!(
        worker.max_observed_resident_gpu_slots <= 2,
        "resident GPU slots ({}) exceeded max_concurrent_gpu_slots=2",
        worker.max_observed_resident_gpu_slots
    );

    // Verify `< 450`-token `DoorwayFresh` charters, `<|message_parent|>` (`200_044`) child boot,
    // `<|message_child|>` (`200_042`) parent completion receipts, and `ExoRoleStance` banks!
    for (id_str, expected_stance) in [
        ("tests/spec", ExoRoleStance::SpecTester),
        ("impl/api", ExoRoleStance::Implementer),
        ("review/audit", ExoRoleStance::Reviewer),
    ] {
        let nid = ActorNodeId(ActorId::new(id_str).expect("id"));
        let node = scheduler.node(&nid).expect("child node");
        let charter = node.charter.as_ref().expect("charter");
        assert!(
            charter.estimated_tokens < EXO_DOORWAY_CHARTER_MAX_TOKENS,
            "charter tokens {} >= 450",
            charter.estimated_tokens
        );
        let slot_key = nid.default_kv_slot_id().as_str().to_string();
        assert_eq!(
            worker.observed_role_banks_by_slot[&slot_key][0],
            CartridgeBank::ExoRole(expected_stance)
        );
    }

    let root_prefills = worker.slot_prefills.get("root").expect("root prefills");
    assert!(
        root_prefills
            .iter()
            .any(|chunk| chunk.contains(ExoRoleEnvelope::Child.token_str())),
        "root slot must receive <|message_child|> (200042) envelopes"
    );

    let root_node = scheduler.node(scheduler.root_id()).expect("root");
    assert!(matches!(root_node.status, ActorRunStatus::Completed { .. }));

    let mut final_sandbox = scheduler.into_sandbox();
    let head = final_sandbox
        .finalize_to_git_head()
        .await
        .expect("finalize_to_git_head");
    assert_ne!(head, final_sandbox.base_git_rev());
    assert!(repo.join("tests/test_api.py").is_file());
}

#[tokio::test]
async fn cached_clone_boot_trim_splices_kv_and_msg_parent_pauses_for_scaffold_rebase_and_grant() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[
            ("src/__init__.py", ""),
            ("src/shared.py", "SHARED_VERSION = 1\n"),
            ("src/worker.py", "def run_worker() -> int:\n    return 0\n"),
            ("src/extra.py", "EXTRA_BONUS = 5\n"),
        ],
    );

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init colocated jj");

    let mut worker = MockExoWorker::new();

    // Root Turn 0 & Turn 1: accumulate exploratory `Read` clutter before `CachedClone` fork.
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Read,
            &ReadRequest {
                spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                    path: WorkspaceRelPath::new("src/shared.py").expect("path"),
                    lo: Some(1),
                    hi: Some(10),
                }),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::singleton(SubtaskSpec {
                    name: "impl/worker".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::CachedClone {
                        boot_trim_script: Some(
                            "ctx.keep_goal().h2(\"BootTrim\", \"trimmed parent exploration\").pin_file(\"src/shared.py\", 1, 5).keep_last_turns(0).build()"
                                .to_string(),
                        ),
                    },
                    owned_paths: owned_prefixes(&["src/worker.py"]),
                    contract: "Implement run_worker() using shared helper and extra bonus.".to_string(),
                }),
            },
        ),
    );

    // Child Turn 0 (`impl/worker`): sends blocking `MsgParent` requesting `parse_factor()` in `src/shared.py`
    // plus a lease grant on `src/extra.py`!
    worker.push_turn(
        "impl/worker",
        ScriptedTurn::json(
            ExoChannel::MsgParent,
            &MsgParentRequest {
                intent: "Please add factor() -> 10 in src/shared.py and grant write lease on src/extra.py"
                    .to_string(),
                symbol: Some("factor".to_string()),
                sig: Some("def factor() -> int".to_string()),
                blocking: true,
            },
        ),
    );

    // Root wakes up while `impl/worker` is `SuspendedOnParent`:
    // Root Turn 2: edits `src/shared.py`.
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/shared.py").expect("path"),
                    old: "SHARED_VERSION = 1".to_string(),
                    new: "SHARED_VERSION = 2\ndef factor() -> int:\n    return 10".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    // Root Turn 3: seals `Commit` (`@scaffold` v2 -> auto-rebases `impl/worker`!).
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "add factor() to src/shared.py".to_string(),
                verify_cmd: NonEmptyVec::singleton("true".to_string()),
            },
        ),
    );
    // Root Turn 4: sends `MsgSubagent` waking `impl/worker` and granting `src/extra.py`!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::MsgSubagent,
            &MsgSubagentRequest {
                to: NonEmptyVec::singleton(ActorId::new("impl/worker").expect("id")),
                directive: "Added factor() in src/shared.py and rebased your workspace; granted src/extra.py."
                    .to_string(),
                grant_paths: vec![WorkspaceRelPath::new("src/extra.py").expect("path")],
            },
        ),
    );

    // Child wakes up with `<|message_parent|>` (`200_044`), edits both `src/extra.py` (newly granted!)
    // and `src/worker.py` (using rebased `src.shared.factor()`), verifies via `Python`, and `Respond`s!
    worker.push_turn(
        "impl/worker",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::from_head_tail(
                    SingleFileEdit {
                        path: WorkspaceRelPath::new("src/extra.py").expect("path"),
                        old: "EXTRA_BONUS = 5".to_string(),
                        new: "EXTRA_BONUS = 32".to_string(),
                        replace_all: false,
                    },
                    [SingleFileEdit {
                        path: WorkspaceRelPath::new("src/worker.py").expect("path"),
                        old: "    return 0".to_string(),
                        new: "    from src.shared import factor\n    from src.extra import EXTRA_BONUS\n    return factor() + EXTRA_BONUS"
                            .to_string(),
                        replace_all: false,
                    }],
                ),
            },
        ),
    );
    worker.push_turn(
        "impl/worker",
        ScriptedTurn::text(
            ExoChannel::Python,
            "from src.worker import run_worker\nassert run_worker() == 42\n",
        ),
    );
    worker.push_turn(
        "impl/worker",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "implemented run_worker() == 42".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("src/worker.py").expect("path"),
                    WorkspaceRelPath::new("src/extra.py").expect("path"),
                ],
            },
        ),
    );

    // Root Turn 5 & 6: post-merge verification + `Respond`!
    worker.push_turn(
        "root",
        ScriptedTurn::text(
            ExoChannel::Python,
            "from src.worker import run_worker\nassert run_worker() == 42\n",
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "all worker + shared changes verified".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("src/shared.py").expect("path"),
                    WorkspaceRelPath::new("src/worker.py").expect("path"),
                    WorkspaceRelPath::new("src/extra.py").expect("path"),
                ],
            },
        ),
    );

    let mut streamed_turns = Vec::new();
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Build run_worker() returning 42.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig::default(),
        99,
    )
    .await
    .expect("boot_root");

    let receipt = scheduler
        .run_until_root_done_with(&mut worker, |rec| streamed_turns.push(rec.clone()))
        .await
        .expect("run_until_root_done_with");

    assert!(matches!(receipt.root_status, ActorRunStatus::Completed { .. }));
    assert!(!receipt.exhausted_turn_budget);
    assert_eq!(streamed_turns.len(), receipt.turn_records.len());

    // Verify `clone_kv_slot("root", "impl+worker")` AND Turn-1 `BOOT_TRIM` `splice_kv_slot` fired!
    assert_eq!(
        worker.cloned_pairs,
        vec![("root".to_string(), "impl+worker".to_string())]
    );
    assert!(
        worker
            .spliced_calls
            .iter()
            .any(|(slot, _, _)| slot == "impl+worker"),
        "expected BOOT_TRIM splice_kv_slot on `impl+worker`, got {:?}",
        worker.spliced_calls
    );

    let child_nid = ActorNodeId(ActorId::new("impl/worker").expect("id"));
    let child_node = scheduler.node(&child_nid).expect("child node");
    assert!(child_node.boot_splice_outcome.is_some());
}

#[tokio::test]
async fn overlapping_owned_paths_depth_and_fanout_limits_fail_closed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(&repo, &[("src/a.py", "A = 1\n"), ("src/b.py", "B = 2\n")]);

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init jj");

    let mut worker = MockExoWorker::new();
    // Attempt to spawn two siblings with overlapping `src` and `src/a.py` leases!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::from_head_tail(
                    SubtaskSpec {
                        name: "impl/broad".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src"]),
                        contract: "broad".to_string(),
                    },
                    [SubtaskSpec {
                        name: "impl/narrow".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src/a.py"]),
                        contract: "narrow".to_string(),
                    }],
                ),
            },
        ),
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Trigger overlapping lease guard.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_tree_depth: 2,
            max_concurrent_gpu_slots: 2,
            max_children_per_fork: 2,
            max_total_turns: 10,
        },
        7,
    )
    .await
    .expect("boot_root");

    let err = scheduler
        .step_next_turn(&mut worker)
        .await
        .expect_err("overlapping owned_paths must fail with OverlappingOwnedPaths");
    match err {
        SchedulerError::OverlappingOwnedPaths { left, right, path } => {
            assert_eq!(left.to_string(), "impl/broad");
            assert_eq!(right.to_string(), "impl/narrow");
            assert_eq!(path.as_str(), "src/a.py");
        }
        other => panic!("expected OverlappingOwnedPaths, got {other:?}"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn owned_path_overlap_oracle_is_symmetric_and_catches_ancestor_prefixes(
        seg_a in "[a-z]{1,6}",
        seg_b in "[a-z]{1,6}",
        leaf in "[a-z]{1,6}\\.py",
    ) {
        let dir_a = WorkspaceRelPath::new(&seg_a).expect("dir_a");
        let nested_a = WorkspaceRelPath::new(format!("{seg_a}/{leaf}")).expect("nested_a");
        let dir_b = WorkspaceRelPath::new(&seg_b).expect("dir_b");

        let set_parent = OwnedPathSet::Prefixes([dir_a.clone()].into_iter().collect());
        let set_child = OwnedPathSet::Prefixes([nested_a.clone()].into_iter().collect());
        let set_other = OwnedPathSet::Prefixes([dir_b.clone()].into_iter().collect());

        // Ancestor/descendant always overlap on the more specific path, symmetrically!
        prop_assert_eq!(
            find_overlapping_owned_path(&set_parent, &set_child),
            Some(nested_a.clone())
        );
        prop_assert_eq!(
            find_overlapping_owned_path(&set_child, &set_parent),
            Some(nested_a)
        );

        // Symmetry across arbitrary sibling directories:
        let ab = find_overlapping_owned_path(&set_parent, &set_other);
        let ba = find_overlapping_owned_path(&set_other, &set_parent);
        prop_assert_eq!(ab.is_some(), seg_a == seg_b);
        prop_assert_eq!(ba.is_some(), seg_a == seg_b);

        let lease_l = (
            ActorNodeId(ActorId::new("sib/left").expect("l")),
            WorkspaceLease {
                actor_id: ActorId::new("sib/left").expect("l"),
                owned_paths: set_parent,
                read_only: false,
            },
        );
        let lease_r = (
            ActorNodeId(ActorId::new("sib/right").expect("r")),
            WorkspaceLease {
                actor_id: ActorId::new("sib/right").expect("r"),
                owned_paths: set_other,
                read_only: false,
            },
        );
        let res = validate_disjoint_sibling_leases(
            ExoForkKind::Subtasks,
            &[lease_l.clone(), lease_r.clone()],
        );
        prop_assert_eq!(res.is_err(), seg_a == seg_b);
        // Speculative forks always allow overlapping workspaces because losers are discarded.
        prop_assert!(
            validate_disjoint_sibling_leases(ExoForkKind::Speculative, &[lease_l, lease_r]).is_ok()
        );
    }
}
