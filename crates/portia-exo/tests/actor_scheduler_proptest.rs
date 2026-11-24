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
    ActorScheduler, ActorSchedulerConfig, ActorTurnOutcome, SchedulerError,
    EXO_DOORWAY_CHARTER_MAX_TOKENS,
};
use portia_exo::{
    compute_collar4_splice_plan, flatten_token_tape, legal_channels,
    resolve_tokenizer_json_in_cache_root, ActorId, BashRequest, BytePlusOneBpeEncoder,
    CommitRequest, EditRequest, ForkBootMode, ForkRequest, HfPlainBpeEncoder,
    MsgParentRequest, MsgSubagentRequest, NonEmptyVec, OwnedPathSet, PlainBpeEncoder, ReadRequest,
    RespondRequest, SingleFileEdit, SubtaskSpec, WorkspaceLease, WorkspaceRelPath, WorktreePosture,
};
use portia_runtime::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, PrefillOutcome, ReplayedSnapshotOutcome, Result as RuntimeResult,
    SampledTokenOutcome, SplicedKvSlotOutcome, WorkerTransport,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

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
    cloned_with_role_calls:
        Vec<(String, String, Option<CartridgeBank>, Vec<ReplaySuffixSpan>)>,
    batched_span_slots: Vec<Vec<String>>,
    dropped_slots: Vec<String>,
    spliced_calls: Vec<(String, Collar4SpliceWireSpec, usize)>,
    max_observed_resident_gpu_slots: usize,
    scripts_by_slot: BTreeMap<String, VecDeque<ScriptedTurn>>,
    observed_role_banks_by_slot: BTreeMap<String, Vec<CartridgeBank>>,
    observed_fold_huds_by_slot: BTreeMap<String, Vec<String>>,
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

    fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> RuntimeResult<ClonedKvSlotOutcome> {
        let existed = self.clone_kv_slot(src_slot, dst_slot)?;
        let seq_len: usize = reprefill_spans.iter().map(|s| s.token_ids.len()).sum();
        let reprefilled = dst_role_bank.is_some() && !reprefill_spans.is_empty();
        self.cloned_with_role_calls.push((
            src_slot.to_string(),
            dst_slot.to_string(),
            dst_role_bank,
            reprefill_spans,
        ));
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: src_slot.to_string(),
            dst_kv_slot: dst_slot.to_string(),
            existed,
            reprefilled,
            seq_len,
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
        if let Some(fold_hud) = spec
            .branches
            .iter()
            .find(|b| b.channel == ExoChannel::Fold)
            .and_then(|b| b.prefill_hud_text.clone())
        {
            self.observed_fold_huds_by_slot
                .entry(slot.clone())
                .or_default()
                .push(fold_hud);
        }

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
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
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
                    .expect("batched sibling spec MUST carry explicit spec.kv_slot")
                    .as_str()
                    .to_string()
            })
            .collect();
        self.batched_span_slots.push(slots);
        let mut outs = Vec::with_capacity(specs.len());
        for spec in specs {
            outs.push(self.generate_span(spec, capture)?);
        }
        Ok(outs)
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
        ..ActorSchedulerConfig::default()
    };

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Implement weighted_sum(items) with full unit tests.",
        TmlReasoningEffort::XHigh099,
        cfg,
        42,
        Arc::new(BytePlusOneBpeEncoder),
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
        Arc::new(BytePlusOneBpeEncoder),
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

    // 1. Direct `validate_disjoint_sibling_leases` rejects overlapping sibling prefixes fail-closed:
    let direct_err = validate_disjoint_sibling_leases(
        ExoForkKind::Subtasks,
        &[
            (
                ActorNodeId(ActorId::new("impl/broad").expect("id")),
                WorkspaceLease {
                    actor_id: ActorId::new("impl/broad").expect("id"),
                    owned_paths: owned_prefixes(&["src"]),
                    read_only: false,
                },
            ),
            (
                ActorNodeId(ActorId::new("impl/narrow").expect("id")),
                WorkspaceLease {
                    actor_id: ActorId::new("impl/narrow").expect("id"),
                    owned_paths: owned_prefixes(&["src/a.py"]),
                    read_only: false,
                },
            ),
        ],
    )
    .expect_err("overlapping owned_paths must fail validate_disjoint_sibling_leases");
    match direct_err {
        SchedulerError::OverlappingOwnedPaths { left, right, path } => {
            assert_eq!(left.to_string(), "impl/broad");
            assert_eq!(right.to_string(), "impl/narrow");
            assert_eq!(path.as_str(), "src/a.py");
        }
        other => panic!("expected OverlappingOwnedPaths, got {other:?}"),
    }

    // 2. Inside `ActorScheduler`, recoverable `Fork` errors (`OverlappingOwnedPaths`, `MaxForkFanoutExceeded`,
    //    `DuplicateActor`, `MaxTreeDepthExceeded`) return `ExoToolOutcome::ModelError` (`outcome_ok == false`)
    //    without aborting the episode so `root` can fix its `Fork` args and complete on subsequent turns!
    let mut worker = MockExoWorker::new();
    // Turn 0: overlapping `src` vs `src/a.py` -> recoverable `<|content_tool_error|>`.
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
    // Turn 1: fanout 3 > max_children_per_fork (2) -> recoverable `<|content_tool_error|>`.
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::from_head_tail(
                    SubtaskSpec {
                        name: "s1".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src/a.py"]),
                        contract: "s1".to_string(),
                    },
                    [
                        SubtaskSpec {
                            name: "s2".to_string(),
                            role_stance: ExoRoleStance::Implementer,
                            boot_mode: ForkBootMode::DoorwayFresh,
                            owned_paths: owned_prefixes(&["src/b.py"]),
                            contract: "s2".to_string(),
                        },
                        SubtaskSpec {
                            name: "s3".to_string(),
                            role_stance: ExoRoleStance::Implementer,
                            boot_mode: ForkBootMode::DoorwayFresh,
                            owned_paths: owned_prefixes(&["docs"]),
                            contract: "s3".to_string(),
                        },
                    ],
                ),
            },
        ),
    );
    // Turn 2: corrected disjoint `Fork` (`src/a.py` ⋈ `src/b.py`) succeeds!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::from_head_tail(
                    SubtaskSpec {
                        name: "impl/a".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src/a.py"]),
                        contract: "set A = 10".to_string(),
                    },
                    [SubtaskSpec {
                        name: "impl/b".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src/b.py"]),
                        contract: "keep B = 2 unchanged".to_string(),
                    }],
                ),
            },
        ),
    );
    worker.push_turn(
        "impl/a",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/a.py").expect("p"),
                    old: "A = 1".to_string(),
                    new: "A = 10".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "impl/a",
        ScriptedTurn::text(ExoChannel::Python, "import py_compile; py_compile.compile('src/a.py', doraise=True)\n"),
    );
    worker.push_turn(
        "impl/a",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "updated src/a.py".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/a.py").expect("p")],
            },
        ),
    );
    // Zero-diff subagent (`impl/b`): runs `Read` finding `B = 2` already satisfies contract and `Respond`s at `Clean`!
    worker.push_turn(
        "impl/b",
        ScriptedTurn::json(
            ExoChannel::Read,
            &ReadRequest {
                spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                    path: WorkspaceRelPath::new("src/b.py").expect("p"),
                    lo: Some(1),
                    hi: Some(5),
                }),
            },
        ),
    );
    worker.push_turn(
        "impl/b",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "verified src/b.py already has B = 2".to_string(),
                changed_paths: Vec::new(),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::text(ExoChannel::Python, "import py_compile; py_compile.compile('src/a.py', doraise=True)\n"),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "completed after recovering from overlapping and oversized fork calls".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/a.py").expect("p")],
            },
        ),
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Trigger overlapping lease guard and recover.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_tree_depth: 2,
            max_concurrent_gpu_slots: 2,
            max_children_per_fork: 2,
            max_total_turns: 16,
            ..ActorSchedulerConfig::default()
        },
        7,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let first_step = scheduler
        .step_next_turn(&mut worker)
        .await
        .expect("overlapping Fork must return recoverable ModelError, not abort episode")
        .expect("turn 0 outcome");
    assert!(matches!(first_step, ActorTurnOutcome::Continued { .. }));
    assert!(!scheduler.turn_records()[0].outcome_ok);
    assert_eq!(
        scheduler.node(scheduler.root_id()).expect("root").status,
        ActorRunStatus::Runnable
    );

    let second_step = scheduler
        .step_next_turn(&mut worker)
        .await
        .expect("fanout-exceeded Fork must return recoverable ModelError")
        .expect("turn 1 outcome");
    assert!(matches!(second_step, ActorTurnOutcome::Continued { .. }));
    assert!(!scheduler.turn_records()[1].outcome_ok);

    let receipt = scheduler
        .run_until_root_done(&mut worker)
        .await
        .expect("episode must recover and finish cleanly");
    assert!(matches!(receipt.root_status, ActorRunStatus::Completed { .. }));
    let root_prefills = worker.slot_prefills.get("root").expect("root prefills");
    assert!(
        root_prefills
            .iter()
            .any(|c| c.contains("<|content_tool_error|>") && c.contains("impl/broad") && c.contains("src/a.py")),
        "overlapping Fork error must name conflicting actors and path on wire: {root_prefills:?}"
    );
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

fn build_miniature_byte_level_bpe_tokenizer_json() -> String {
    use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
    use tokenizers::models::bpe::{Vocab, BPE};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer;
    use tokenizers::{AddedToken, Tokenizer};

    let mut vocab = Vocab::default();
    let mut alphabet: Vec<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    for (idx, ch) in alphabet.iter().enumerate() {
        vocab.insert(ch.to_string(), idx as u32);
    }

    let mut next_id = vocab.len() as u32;
    let mut merges: Vec<(String, String)> = Vec::new();
    let mut add_word_merges = |word: &str| {
        let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if chars.len() < 2 {
            return;
        }
        let mut cur = chars[0].clone();
        for step in &chars[1..] {
            let merged = format!("{cur}{step}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged.clone(), next_id);
                next_id += 1;
                merges.push((cur, step.clone()));
            }
            cur = merged;
        }
    };

    for word in [
        "tool",
        "_declare",
        "exo",
        "_kernel",
        "Thinking",
        "effort",
        "level",
        "return",
        "function",
        "Context",
        "folded",
        "summary",
    ] {
        add_word_merges(word);
    }

    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .expect("build miniature BPE");
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(false, true, false)));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, false, true)));
    tok.add_special_tokens(&[AddedToken::from("<|end_message|>", true)]);

    let raw = tok.to_string(false).expect("serialize tokenizer.json");
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("parse tokenizer json");
    if let Some(arr) = val
        .get_mut("added_tokens")
        .and_then(serde_json::Value::as_array_mut)
    {
        for item in arr {
            if item.get("content").and_then(serde_json::Value::as_str) == Some("<|end_message|>") {
                item["id"] = serde_json::json!(200_010u32);
            }
        }
    }
    serde_json::to_string_pretty(&val).expect("pretty tokenizer json")
}

/// Tokenize `tml_v0` framed wire text mirroring Python `tokenize_tml_v0_wire_text` (`scripts/inkling_worker/engine.py`).
fn tokenize_tml_v0_wire_like_python_worker(wire: &str, enc: &HfPlainBpeEncoder) -> Vec<u32> {
    use portia_core::exo::{
        TOK_CONTENT_TEXT, TOK_CONTENT_TOOL_ERROR, TOK_CONTENT_XML, TOK_END_MESSAGE,
        TOK_MESSAGE_SYSTEM, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
    };

    let role_openers: &[(&str, u32)] = &[
        ("<|message_system|>", TOK_MESSAGE_SYSTEM),
        ("<|message_user|>", TOK_MESSAGE_USER),
        ("<|message_tool|>", TOK_MESSAGE_TOOL),
        (ExoRoleEnvelope::Parent.token_str(), ExoRoleEnvelope::Parent.token_id()),
        (ExoRoleEnvelope::Child.token_str(), ExoRoleEnvelope::Child.token_id()),
    ];
    let content_openers: &[(&str, u32)] = &[
        ("<|content_xml|>", TOK_CONTENT_XML),
        ("<|content_text|>", TOK_CONTENT_TEXT),
        ("<|content_tool_error|>", TOK_CONTENT_TOOL_ERROR),
    ];
    let end_tag = "<|end_message|>";

    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < wire.len() {
        let rest = &wire[pos..];
        let (role_str, role_tok) = role_openers
            .iter()
            .copied()
            .find(|(tag, _)| rest.starts_with(tag))
            .unwrap_or_else(|| panic!("expected role opener at offset {pos}: {:?}", &rest[..rest.len().min(40)]));
        pos += role_str.len();
        let after_role = &wire[pos..];
        let (c_rel, c_str, c_tok) = content_openers
            .iter()
            .filter_map(|&(ctag, cid)| after_role.find(ctag).map(|idx| (idx, ctag, cid)))
            .min_by_key(|(idx, _, _)| *idx)
            .expect("content opener");
        let hdr = &after_role[..c_rel];
        out.push(role_tok);
        out.extend_from_slice(enc.encode_plain(hdr).expect("hdr bpe").as_slice());
        out.push(c_tok);
        pos += c_rel + c_str.len();

        let after_c = &wire[pos..];
        let end_rel = after_c.find(end_tag).expect("end_message tag");
        let body = &after_c[..end_rel];
        out.extend_from_slice(enc.encode_plain(body).expect("body bpe").as_slice());
        out.push(TOK_END_MESSAGE);
        pos += end_rel + end_tag.len();
    }
    out
}

struct RealBpeShadowWorker {
    enc: Arc<HfPlainBpeEncoder>,
    kv_tokens: Vec<u32>,
    turns: VecDeque<ScriptedTurn>,
    observed_splices: Vec<Collar4SpliceWireSpec>,
}

impl WorkerTransport for RealBpeShadowWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> RuntimeResult<()> {
        self.kv_tokens.clear();
        Ok(())
    }

    fn reset_task_state(&mut self) -> RuntimeResult<()> {
        Ok(())
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> RuntimeResult<InactiveSlotsPagedOutcome> {
        Ok(InactiveSlotsPagedOutcome {
            paged_to_cpu_slots: Vec::new(),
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
            self.kv_tokens.clear();
        }
        let toks = tokenize_tml_v0_wire_like_python_worker(chunk.as_str(), &self.enc);
        self.kv_tokens.extend_from_slice(&toks);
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
        let scripted = self.turns.pop_front().expect("queued turn");
        let think_toks = self
            .enc
            .encode_plain(&scripted.thinking_md)
            .expect("think bpe")
            .into_vec();
        let mut payload_toks = self
            .enc
            .encode_plain(&scripted.payload_json_or_text)
            .expect("payload bpe")
            .into_vec();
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
                text: scripted.thinking_md.clone(),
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
                token_ids: payload_toks,
            },
            PenSpanRecord {
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: "<|content_model_end_sampling|>".to_string(),
                token_ids: vec![TOK_MODEL_END_SAMPLING],
            },
        ];

        for s in &spans {
            self.kv_tokens.extend_from_slice(&s.token_ids);
        }
        let seq_len_after = self.kv_tokens.len();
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
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
            visit41_anchor_id: None,
            states_blob_sha256: None,
        })
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        _save_post_splice_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<SplicedKvSlotOutcome> {
        let old_len = self.kv_tokens.len();
        let recompute_from = splice
            .prefix_unchanged_tokens
            .saturating_sub(splice.collar_tokens);
        assert!(
            recompute_from <= old_len,
            "splice recompute_from={recompute_from} exceeded worker kv_tokens.len()={old_len}"
        );
        self.kv_tokens.truncate(recompute_from);
        for span in &replacement_spans {
            self.kv_tokens.extend_from_slice(&span.token_ids);
        }
        let seq_len_after = self.kv_tokens.len();
        self.observed_splices.push(splice);
        Ok(SplicedKvSlotOutcome {
            receipt: ExoSpliceReceipt {
                regime: splice.regime,
                prefix_unchanged_tokens: splice.prefix_unchanged_tokens,
                old_suffix_start_token: splice.old_suffix_start_token,
                new_suffix_start_token: splice.new_suffix_start_token,
                collar_recompute_tokens: splice.collar_tokens,
                tokens_saved: old_len.saturating_sub(seq_len_after),
            },
            seq_len_after,
        })
    }
}

#[tokio::test]
async fn hf_plain_bpe_encoder_maintains_exact_worker_kv_and_collar4_splice_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache_root = tmp.path().join("hf_hub");
    let snap_dir = cache_root
        .join("models--thinkingmachines--Inkling-2-Mini")
        .join("snapshots")
        .join("rev01");
    let refs_dir = cache_root
        .join("models--thinkingmachines--Inkling-2-Mini")
        .join("refs");
    std::fs::create_dir_all(&snap_dir).expect("mkdir snap");
    std::fs::create_dir_all(&refs_dir).expect("mkdir refs");

    let tok_json = build_miniature_byte_level_bpe_tokenizer_json();
    std::fs::write(snap_dir.join("tokenizer.json"), tok_json.as_bytes()).expect("write tok");
    std::fs::write(refs_dir.join("main"), "rev01\n").expect("write ref");

    let resolved =
        resolve_tokenizer_json_in_cache_root(&cache_root, "thinkingmachines/Inkling-2-Mini")
            .expect("resolve tokenizer.json in HF cache");
    assert_eq!(resolved, snap_dir.join("tokenizer.json"));

    let hf_enc = Arc::new(HfPlainBpeEncoder::from_file(&resolved).expect("load HfPlainBpeEncoder"));

    // 1. Multi-byte merged words MUST compress below `BytePlusOneBpeEncoder` byte count!
    let sample = "Thinking effort level tool_declare exo_kernel return function";
    let bpe_ids = hf_enc.encode_plain(sample).expect("encode_plain");
    let byte_ids = BytePlusOneBpeEncoder.encode_plain(sample).expect("byte+1");
    assert!(
        bpe_ids.len() < byte_ids.len(),
        "real BPE merges must yield fewer tokens ({}) than raw UTF-8 byte count ({})",
        bpe_ids.len(),
        byte_ids.len()
    );

    // 2. Special `<|end_message|>` (`200_010`) in raw text splits into natural `< 199_998` subwords!
    let split_special = hf_enc
        .encode_plain("alpha <|end_message|> omega")
        .expect("split special token");
    assert!(!split_special.is_empty());

    // 3. Drive `ActorScheduler` (`Byte0System` + `UserGoal` -> `Read` -> `Edit` -> `Fold` with
    //    `keep_last_turns(1)`) and verify exact token-tape identity after every step!
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[(
            "src/lib.py",
            "def compute():\n    return 1\n",
        )],
    );
    let sandbox =
        JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
            .await
            .expect("init jj");

    let mut worker = RealBpeShadowWorker {
        enc: Arc::clone(&hf_enc),
        kv_tokens: Vec::new(),
        turns: VecDeque::new(),
        observed_splices: Vec::new(),
    };
    worker.turns.push_back(ScriptedTurn::json(
        ExoChannel::Read,
        &ReadRequest {
            spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                path: WorkspaceRelPath::new("src/lib.py").expect("path"),
                lo: Some(1),
                hi: Some(2),
            }),
        },
    ));
    worker.turns.push_back(ScriptedTurn::json(
        ExoChannel::Edit,
        &EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/lib.py").expect("path"),
                old: "return 1".to_string(),
                new: "return 42".to_string(),
                replace_all: false,
            }),
        },
    ));
    worker.turns.push_back(ScriptedTurn::text(
        ExoChannel::Fold,
        "ctx.keep_goal().h2(\"Summary\", \"Context folded function summary\").pin_file(\"src/lib.py\", 1, 2).keep_last_turns(1).build()",
    ));

    let dyn_enc: Arc<dyn PlainBpeEncoder> = hf_enc.clone();
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Update compute function return value.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_total_turns: 3,
            ..ActorSchedulerConfig::default()
        },
        123,
        dyn_enc,
    )
    .await
    .expect("boot_root with HfPlainBpeEncoder");

    // Immediately after boot_root, ContextTree flattened tokens MUST equal worker KV tokens!
    let boot_tree = &scheduler
        .node(scheduler.root_id())
        .expect("root")
        .episode
        .context_tree;
    let boot_flat: Vec<u32> = flatten_token_tape(boot_tree)
        .spans
        .into_iter()
        .flat_map(|s| s.token_ids)
        .collect();
    assert_eq!(
        boot_flat, worker.kv_tokens,
        "Byte-0 ContextTree BPE tokens must match worker Prefill token-for-token!"
    );

    // Step Turn 0 (`Read`), Turn 1 (`Edit`), and Turn 2 (`Fold` + `Collar4SplicePlan`):
    for step_idx in 0..3 {
        let before_tree = scheduler
            .node(scheduler.root_id())
            .expect("root")
            .episode
            .context_tree
            .clone();
        scheduler
            .step_next_turn(&mut worker)
            .await
            .expect("step_next_turn");
        let after_tree = &scheduler
            .node(scheduler.root_id())
            .expect("root")
            .episode
            .context_tree;
        let dom_tokens: Vec<u32> = flatten_token_tape(after_tree)
            .spans
            .into_iter()
            .flat_map(|s| s.token_ids)
            .collect();
        assert_eq!(
            dom_tokens, worker.kv_tokens,
            "DOM BPE token tape drifted from live worker KV tape at step {step_idx}"
        );
        if step_idx == 2 {
            let plan = compute_collar4_splice_plan(&before_tree, after_tree);
            assert_eq!(worker.observed_splices, vec![plan.wire_spec]);
            assert_eq!(plan.wire_spec.prefix_unchanged_tokens, boot_flat.len());
            assert_eq!(
                plan.wire_spec.regime,
                portia_core::exo::ExoSpliceRegime::InteriorCollaredSplice
            );
            assert_eq!(plan.wire_spec.collar_tokens, 4);
        }
    }
    assert!(
        scheduler.turn_records().iter().all(|r| r.outcome_ok),
        "all 3 turns including Fold must succeed cleanly"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(
        std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
    ))]

    #[test]
    fn proptest_hf_plain_bpe_encoder_splice_plan_and_dom_parity(
        goal_suffix in "[a-z ]{4,24}",
        h2_body in "[a-z ]{4,24}",
        keep_tail in any::<bool>(),
    ) {
        let tok_json = build_miniature_byte_level_bpe_tokenizer_json();
        let hf_enc = HfPlainBpeEncoder::from_json_bytes(tok_json.as_bytes()).expect("hf_enc");

        let goal = format!("Implement function return {goal_suffix}");
        let summary = format!("Context folded summary {h2_body}");

        let sys_toks = portia_core::exo::FramedWireTokens::frame_system_xml(
            &hf_enc.encode_plain("tool_declare").expect("bpe"),
            &hf_enc.encode_plain("tools").expect("bpe"),
        );
        let goal_toks = portia_core::exo::FramedWireTokens::frame_role_text(
            ExoRoleEnvelope::User,
            &hf_enc.encode_plain(&goal).expect("bpe"),
        );
        let act_toks = portia_core::exo::FramedWireTokens::frame_exo_channel_invoke(
            true,
            ExoChannel::Read,
            &hf_enc.encode_plain("{\"spans\":[{\"path\":\"a.py\"}]}").expect("bpe"),
        )
        .seal_end_sampling();
        let obs_toks = portia_core::exo::FramedWireTokens::frame_named_tool_obs(
            &hf_enc.encode_plain("read").expect("bpe"),
            &hf_enc.encode_plain("return function").expect("bpe"),
        );

        let before_tree = portia_core::hylo::RoseTree {
            label: portia_exo::ContextNode::RootSession,
            children: vec![
                portia_core::hylo::RoseTree {
                    label: portia_exo::ContextNode::Byte0System {
                        wire_text: "tools".to_string(),
                        tokens: sys_toks.clone(),
                        bank: CartridgeBank::Base,
                    },
                    children: Vec::new(),
                },
                portia_core::hylo::RoseTree {
                    label: portia_exo::ContextNode::UserGoal {
                        wire_text: goal.clone(),
                        tokens: goal_toks.clone(),
                        bank: CartridgeBank::Base,
                        post_goal_snapshot: Some(SnapshotId::new("pre_t0")),
                    },
                    children: Vec::new(),
                },
                portia_core::hylo::RoseTree {
                    label: portia_exo::ContextNode::TurnRecord(Box::new(portia_exo::TurnRecordNode {
                        turn_id: portia_exo::TurnId(0),
                        pre_turn_snapshot: Some(SnapshotId::new("pre_t0")),
                        post_turn_snapshot: Some(SnapshotId::new("post_t0")),
                        retained_thinking_md: None,
                        raw_payload: String::new(),
                        call: portia_exo::ExoToolCall::Read(ReadRequest {
                            spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                                path: WorkspaceRelPath::new("a.py").expect("p"),
                                lo: None,
                                hi: None,
                            }),
                        }),
                        action_wire_text: String::new(),
                        action_tokens: act_toks.clone(),
                        action_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                        action_pen: PenOwner::PayloadPen,
                        outcome: portia_exo::ExoToolOutcome::Ok {
                            channel: ExoChannel::Read,
                            rendered_wire_body: "return function".to_string(),
                            exit_code: None,
                            tracked_tree_mutated: false,
                            tracked_diff_nonempty_vs_base: false,
                            verification_passed: false,
                            touched_paths: Vec::new(),
                        },
                        obs_wire_text: "return function".to_string(),
                        obs_tokens: obs_toks.clone(),
                        obs_bank: CartridgeBank::PrefillSegment(portia_core::PrefillSegmentKind::ToolObs),
                    })),
                    children: Vec::new(),
                },
            ],
        };

        let keep_n = usize::from(keep_tail);
        let prog = portia_exo::parse_fold_program(&format!(
            "ctx.keep_goal().h2(\"S\", \"{summary}\").keep_last_turns({keep_n}).build()"
        ))
        .expect("parse fold");
        let after_tree = portia_exo::evaluate_fold_program(
            &before_tree,
            &prog,
            |_| unreachable!(),
            |txt| hf_enc.encode_plain(txt),
        )
        .expect("eval fold");

        let plan = compute_collar4_splice_plan(&before_tree, &after_tree);
        prop_assert_eq!(
            plan.wire_spec.prefix_unchanged_tokens,
            sys_toks.len() + goal_toks.len()
        );
        let recompute_from = plan
            .wire_spec
            .prefix_unchanged_tokens
            .saturating_sub(plan.wire_spec.collar_tokens);
        let before_all: Vec<u32> = flatten_token_tape(&before_tree)
            .spans
            .into_iter()
            .flat_map(|s| s.token_ids)
            .collect();
        let after_all: Vec<u32> = flatten_token_tape(&after_tree)
            .spans
            .into_iter()
            .flat_map(|s| s.token_ids)
            .collect();
        let mut spliced = before_all[..recompute_from].to_vec();
        for s in &plan.replacement_spans {
            spliced.extend_from_slice(&s.token_ids);
        }
        prop_assert_eq!(spliced, after_all);
    }

    #[test]
    fn proptest_clause_token_spans_and_cross_role_reprefill_token_conservation(
        clauses in proptest::collection::vec("[a-zA-Z0-9_ ]{6,28}", 2..=6),
        prefix_offset in 0usize..256usize,
        parent_role in prop::sample::select(ExoRoleStance::ALL.to_vec()),
        child_role in prop::sample::select(ExoRoleStance::ALL.to_vec()),
    ) {
        use portia_exo::{build_cross_role_reprefill_spans, extract_clause_token_spans};

        let mut goal = String::from("# Specification\n\n");
        for (idx, c) in clauses.iter().enumerate() {
            goal.push_str(&format!("{}. {}\n", idx + 1, c.trim()));
        }
        goal.push_str("\n```python\ndef example():\n    return 1\n```\n");

        let enc = BytePlusOneBpeEncoder;
        let full_bpe = enc.encode_plain(&goal).expect("encode goal");
        let total_goal_tokens = full_bpe.len();
        let spans = extract_clause_token_spans(prefix_offset, &goal, &enc);

        prop_assert!(
            spans.len() >= clauses.len(),
            "expected at least {} clause spans for {:?}, got {:?}",
            clauses.len(),
            goal,
            spans
        );
        let mut prev_hi = prefix_offset;
        for &(lo, hi) in &spans {
            prop_assert!(lo < hi);
            prop_assert!(lo >= prev_hi);
            prop_assert!(hi <= prefix_offset + total_goal_tokens);
            prev_hi = hi;
        }

        // Build a parent `ContextTree` containing a retained-thinking `TurnRecord` (`!thinking_stripped`)
        // and an explicit `ExoRole(parent_role)` node, then verify `build_cross_role_reprefill_spans`
        // preserves exact flattened token-ID sequence while replacing all `ExoRole(_)` banks with `ExoRole(child_role)`!
        let sys_toks = portia_core::exo::FramedWireTokens::frame_system_xml(
            &enc.encode_plain("sys").expect("bpe"),
            &enc.encode_plain("tools").expect("bpe"),
        );
        let goal_toks = portia_core::exo::FramedWireTokens::frame_role_text(
            ExoRoleEnvelope::User,
            &full_bpe,
        );
        let mut cot_and_invoke: Vec<u32> = vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING];
        cot_and_invoke.extend(enc.encode_plain("reasoning trace").expect("bpe").into_vec());
        cot_and_invoke.push(TOK_END_MESSAGE);
        let invoke = portia_core::exo::FramedWireTokens::frame_exo_channel_invoke(
            false,
            ExoChannel::Read,
            &enc.encode_plain("{\"spans\":[{\"path\":\"a.py\"}]}").expect("bpe"),
        )
        .seal_end_sampling();
        cot_and_invoke.extend_from_slice(invoke.as_slice());
        let act_toks =
            portia_core::exo::FramedWireTokens::try_from_validated(cot_and_invoke)
                .expect("valid framed turn action");
        let obs_toks = portia_core::exo::FramedWireTokens::frame_named_tool_obs(
            &enc.encode_plain("read").expect("bpe"),
            &enc.encode_plain("1: x").expect("bpe"),
        );

        let parent_tree = portia_core::hylo::RoseTree {
            label: portia_exo::ContextNode::RootSession,
            children: vec![
                portia_core::hylo::RoseTree {
                    label: portia_exo::ContextNode::Byte0System {
                        wire_text: "tools".to_string(),
                        tokens: sys_toks,
                        bank: CartridgeBank::ExoRole(parent_role),
                    },
                    children: Vec::new(),
                },
                portia_core::hylo::RoseTree {
                    label: portia_exo::ContextNode::UserGoal {
                        wire_text: goal,
                        tokens: goal_toks,
                        bank: CartridgeBank::Base,
                        post_goal_snapshot: Some(SnapshotId::new("g0")),
                    },
                    children: Vec::new(),
                },
                portia_core::hylo::RoseTree {
                    label: portia_exo::ContextNode::TurnRecord(Box::new(portia_exo::TurnRecordNode {
                        turn_id: portia_exo::TurnId(0),
                        pre_turn_snapshot: Some(SnapshotId::new("g0")),
                        post_turn_snapshot: Some(SnapshotId::new("t0")),
                        retained_thinking_md: Some("reasoning trace".to_string()),
                        raw_payload: "{\"spans\":[{\"path\":\"a.py\"}]}".to_string(),
                        call: portia_exo::ExoToolCall::Read(ReadRequest {
                            spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                                path: WorkspaceRelPath::new("a.py").expect("p"),
                                lo: None,
                                hi: None,
                            }),
                        }),
                        action_wire_text: String::new(),
                        action_tokens: act_toks,
                        action_bank: CartridgeBank::ExoPayload(ExoChannel::Read),
                        action_pen: PenOwner::PayloadPen,
                        outcome: portia_exo::ExoToolOutcome::Ok {
                            channel: ExoChannel::Read,
                            rendered_wire_body: "1: x".to_string(),
                            exit_code: None,
                            tracked_tree_mutated: false,
                            tracked_diff_nonempty_vs_base: false,
                            verification_passed: false,
                            touched_paths: Vec::new(),
                        },
                        obs_wire_text: "1: x".to_string(),
                        obs_tokens: obs_toks,
                        obs_bank: CartridgeBank::Base,
                    })),
                    children: Vec::new(),
                },
            ],
        };

        let expected_tokens: Vec<u32> = flatten_token_tape(&parent_tree)
            .spans
            .into_iter()
            .flat_map(|s| s.token_ids)
            .collect();
        let reprefill = build_cross_role_reprefill_spans(&parent_tree, child_role);
        let actual_tokens: Vec<u32> = reprefill
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();
        prop_assert_eq!(actual_tokens, expected_tokens);

        let role_span_count = reprefill
            .iter()
            .filter(|s| s.bank == CartridgeBank::ExoRole(child_role))
            .count();
        prop_assert!(
            role_span_count >= 2,
            "both Byte0 ExoRole span and Turn 0 CoT prefix must carry ExoRole(child_role)"
        );
        if parent_role != child_role {
            prop_assert!(
                !reprefill
                    .iter()
                    .any(|s| s.bank == CartridgeBank::ExoRole(parent_role)),
                "zero leftover ExoRole(parent_role) spans allowed on cross-role CachedClone!"
            );
        }
    }
}

#[tokio::test]
async fn cross_role_cached_clone_batched_siblings_clause_spans_and_dirty_fold_hud_end_to_end() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[
            ("src/__init__.py", ""),
            ("src/core.py", "def triple(x: int) -> int:\n    return 0\n"),
            ("tests/__init__.py", ""),
            ("docs/notes.md", "# Notes\n"),
        ],
    );

    let sandbox =
        JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
            .await
            .expect("init colocated jj");

    let mut worker = MockExoWorker::new();

    // Root Turn 0: `Edit` `docs/notes.md` (dirty path #1).
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("docs/notes.md").expect("path"),
                    old: "# Notes".to_string(),
                    new: "# Notes\nContract initialized.".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    // Root Turn 1: `Fold` (`keep_last_turns(0)`) while `docs/notes.md` is uncommitted (`D6`)!
    worker.push_turn(
        "root",
        ScriptedTurn::text(
            ExoChannel::Fold,
            "ctx.keep_goal().h2(\"Setup\", \"notes updated\").keep_last_turns(0).build()",
        ),
    );
    // Root Turn 2: `Commit` seals `docs/notes.md` (`D6` clears dirty HUD; posture -> VerifiedDiff; Fork requires clean or sealed? Wait: Fork requires !posture.is_dirty(), and VerifiedDiff is !is_dirty()!).
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@scaffold notes".to_string(),
                verify_cmd: NonEmptyVec::singleton("true".to_string()),
            },
        ),
    );
    // Root Turn 3: `Read` `src/core.py` so TurnRecord has live `<|content_thinking|>` before `CachedClone`!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Read,
            &ReadRequest {
                spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                    path: WorkspaceRelPath::new("src/core.py").expect("path"),
                    lo: Some(1),
                    hi: Some(5),
                }),
            },
        ),
    );
    // Root Turn 4: `Fork` 3 runnable leaf siblings simultaneously (`tests/spec` DoorwayFresh SpecTester,
    // `impl/core` cross-role CachedClone Implementer, `coord/aux` same-role CachedClone Coordinator)!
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
                        contract: "1. Test triple(0) == 0.\n2. Test triple(7) == 21.".to_string(),
                    },
                    [
                        SubtaskSpec {
                            name: "impl/core".to_string(),
                            role_stance: ExoRoleStance::Implementer,
                            boot_mode: ForkBootMode::CachedClone {
                                boot_trim_script: None,
                            },
                            owned_paths: owned_prefixes(&["src/core.py"]),
                            contract: "Implement triple(x) -> x * 3 in src/core.py.".to_string(),
                        },
                        SubtaskSpec {
                            name: "coord/aux".to_string(),
                            role_stance: ExoRoleStance::Coordinator,
                            boot_mode: ForkBootMode::CachedClone {
                                boot_trim_script: None,
                            },
                            owned_paths: owned_prefixes(&["docs"]),
                            contract: "Append release note to docs/notes.md.".to_string(),
                        },
                    ],
                ),
            },
        ),
    );

    // All 3 siblings run 3 waves in lockstep (`Edit` -> `Python` -> `Respond`), exercising
    // `step_runnable_siblings_batched` (`worker.generate_span_batch`) on all 3 waves!
    worker.push_turn(
        "tests/spec",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("tests/test_core.py").expect("path"),
                    old: String::new(),
                    new: "from src.core import triple\ndef check():\n    assert triple(0) == 0\n    assert triple(7) == 21\n"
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
            "import py_compile; py_compile.compile('tests/test_core.py', doraise=True)\n",
        ),
    );
    worker.push_turn(
        "tests/spec",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "added tests/test_core.py".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("tests/test_core.py").expect("path")],
            },
        ),
    );

    worker.push_turn(
        "impl/core",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/core.py").expect("path"),
                    old: "    return 0".to_string(),
                    new: "    return x * 3".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "impl/core",
        ScriptedTurn::text(
            ExoChannel::Python,
            "from src.core import triple; assert triple(4) == 12\n",
        ),
    );
    worker.push_turn(
        "impl/core",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "implemented triple(x)".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/core.py").expect("path")],
            },
        ),
    );

    worker.push_turn(
        "coord/aux",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("docs/notes.md").expect("path"),
                    old: "Contract initialized.".to_string(),
                    new: "Contract initialized.\nTriple ready.".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "coord/aux",
        ScriptedTurn::text(
            ExoChannel::Python,
            "assert 'Triple ready.' in open('docs/notes.md').read()\n",
        ),
    );
    worker.push_turn(
        "coord/aux",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "updated docs/notes.md".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("docs/notes.md").expect("path")],
            },
        ),
    );

    // Root post-OctoMerge verification + `Respond`!
    worker.push_turn(
        "root",
        ScriptedTurn::text(
            ExoChannel::Python,
            "from tests.test_core import check; check()\nassert 'Triple ready.' in open('docs/notes.md').read()\n",
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "verified triple + tests + docs".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("src/core.py").expect("path"),
                    WorkspaceRelPath::new("tests/test_core.py").expect("path"),
                    WorkspaceRelPath::new("docs/notes.md").expect("path"),
                ],
            },
        ),
    );

    let multi_clause_goal = concat!(
        "# Triple Module Specification\n\n",
        "1. Implement `triple(x: int) -> int` in `src/core.py`.\n",
        "2. Add unit assertions in `tests/test_core.py`.\n",
        "3. Document completion in `docs/notes.md`.\n"
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        multi_clause_goal,
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_tree_depth: 3,
            max_concurrent_gpu_slots: 3,
            max_children_per_fork: 4,
            max_total_turns: 40,
            ..ActorSchedulerConfig::default()
        },
        2026,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let root_clause_spans = scheduler
        .node(scheduler.root_id())
        .expect("root")
        .episode
        .clause_token_spans
        .clone();
    assert!(
        root_clause_spans.len() >= 3,
        "root clause_token_spans must segment numbered specification clauses: {:?}",
        root_clause_spans
    );

    let receipt = scheduler
        .run_until_root_done(&mut worker)
        .await
        .expect("run_until_root_done");
    assert!(matches!(receipt.root_status, ActorRunStatus::Completed { .. }));
    assert!(
        receipt.turn_records.iter().all(|r| r.outcome_ok),
        "all turns must succeed: {:?}",
        receipt.turn_records
    );

    // Verify `D6`: Root Fold HUD on Turn 1 (`before Commit`) surfaced `dirty@<rev>=[docs/notes.md]`,
    // and after `Commit` (Turn 3 `Read`) `dirty@` was cleared!
    let root_huds = worker
        .observed_fold_huds_by_slot
        .get("root")
        .expect("observed Fold HUDs on root");
    assert!(
        root_huds[0].contains("dirty@") && root_huds[0].contains("[docs/notes.md]"),
        "expected dirty@<rev>=[docs/notes.md] in pre-Commit Fold HUD, got {:?}",
        root_huds[0]
    );
    assert!(
        root_huds.iter().skip(1).any(|h| !h.contains("dirty@")),
        "expected dirty@ to clear after Commit in subsequent Fold HUDs: {:?}",
        root_huds
    );

    // Verify `D3`: Cross-role `CachedClone` (`impl/core`: Coordinator -> Implementer) called
    // `clone_kv_slot_with_role` with `Some(ExoRole(Implementer))` and non-empty `reprefill_spans`,
    // while same-role `CachedClone` (`coord/aux`: Coordinator -> Coordinator) used plain `clone_kv_slot`!
    assert_eq!(
        worker.cloned_with_role_calls.len(),
        1,
        "only cross-role CachedClone (`impl/core`) should call clone_kv_slot_with_role, got {:?}",
        worker.cloned_with_role_calls
    );
    let (src_slot, dst_slot, dst_role, reprefill_spans) = &worker.cloned_with_role_calls[0];
    assert_eq!(src_slot, "root");
    assert_eq!(dst_slot, "impl+core");
    assert_eq!(
        *dst_role,
        Some(CartridgeBank::ExoRole(ExoRoleStance::Implementer))
    );
    assert!(!reprefill_spans.is_empty());
    assert!(
        reprefill_spans
            .iter()
            .any(|s| s.bank == CartridgeBank::ExoRole(ExoRoleStance::Implementer)),
        "reprefill_spans must substitute ExoRole(Implementer) on retained CoT spans"
    );
    assert!(
        !reprefill_spans
            .iter()
            .any(|s| s.bank == CartridgeBank::ExoRole(ExoRoleStance::Coordinator)),
        "reprefill_spans must leave zero ExoRole(Coordinator) spans"
    );
    assert!(
        worker
            .cloned_pairs
            .contains(&("root".to_string(), "coord+aux".to_string())),
        "same-role CachedClone (`coord/aux`) must call plain clone_kv_slot"
    );

    // Verify `D4`: All 3 sibling waves executed via 1 batched `generate_span_batch` call of width 3!
    let expected_batch = vec![
        "tests+spec".to_string(),
        "impl+core".to_string(),
        "coord+aux".to_string(),
    ];
    assert_eq!(
        worker.batched_span_slots,
        vec![
            expected_batch.clone(),
            expected_batch.clone(),
            expected_batch,
        ],
        "expected 3 batched sibling GPU passes across SpecTester ⋈ Implementer ⋈ Coordinator"
    );
    assert!(worker.max_observed_resident_gpu_slots <= 3);

    // Verify `D5`: `CachedClone` children propagated `root.clause_token_spans`, while `DoorwayFresh`
    // (`tests/spec`) computed fresh `clause_token_spans` over its `DoorwayCharter`!
    let impl_node = scheduler
        .node(&ActorNodeId(ActorId::new("impl/core").expect("id")))
        .expect("impl/core");
    let aux_node = scheduler
        .node(&ActorNodeId(ActorId::new("coord/aux").expect("id")))
        .expect("coord/aux");
    let spec_node = scheduler
        .node(&ActorNodeId(ActorId::new("tests/spec").expect("id")))
        .expect("tests/spec");
    assert_eq!(impl_node.episode.clause_token_spans, root_clause_spans);
    assert_eq!(aux_node.episode.clause_token_spans, root_clause_spans);
    assert!(
        spec_node.episode.clause_token_spans.len() >= 2,
        "DoorwayFresh child must extract clause_token_spans over its DoorwayCharter: {:?}",
        spec_node.episode.clause_token_spans
    );
    assert_ne!(spec_node.episode.clause_token_spans, root_clause_spans);
}

#[tokio::test]
async fn reviewer_dirty_check_failure_respond_nonblocking_supervisor_priority_and_cache_excludes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[
            ("src/a.py", "VAL = 1\n"),
            ("src/b.py", "HELPER = 0\n"),
            ("docs/notes.md", "# notes\n"),
        ],
    );

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init jj");

    let mut worker = MockExoWorker::new();

    // 1. Root Turn 0: mutating `Bash` triggers explicit `posture=dirty_unverified` footer note!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "python3 -c \"open('src/a.py', 'w').write('VAL = 2\\n')\"".to_string(),
                timeout_ms: Some(10_000),
            },
        ),
    );
    // Root Turn 1: seal `@scaffold` commit (`VAL = 2` is non-empty vs `base_git_rev`).
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@scaffold set VAL = 2".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "python3".to_string(),
                    ["-m".to_string(), "py_compile".to_string(), "src/a.py".to_string()],
                ),
            },
        ),
    );
    // Root Turn 2: fork 0-write-lease `Reviewer` (`audit/rev`): runs failing check -> `DirtyCheckFailed` -> `Respond`!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Helper,
                subtasks: NonEmptyVec::singleton(SubtaskSpec {
                    name: "audit/rev".to_string(),
                    role_stance: ExoRoleStance::Reviewer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: OwnedPathSet::Unrestricted,
                    contract: "Run strict audit expecting VAL == 42.".to_string(),
                }),
            },
        ),
    );
    worker.push_turn(
        "audit/rev",
        ScriptedTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "python3 -c \"import src.a, sys; sys.exit(0 if src.a.VAL == 42 else 1)\""
                    .to_string(),
                timeout_ms: Some(10_000),
            },
        ),
    );
    worker.push_turn(
        "audit/rev",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "audit caught regression: src.a.VAL is 2 instead of 42".to_string(),
                changed_paths: Vec::new(),
            },
        ),
    );

    // 2. Root Turn 3 (after `audit/rev` responds, root is in `IntegrationUnverified`): fork depth-1
    //    `coord` (`src`) alongside `docs/leaf` (`docs`) to verify `msg_parent(blocking=false)`
    //    supervisor priority, relative `MsgSubagent` (`"worker"` -> `"coord/worker"`), and
    //    `.hypothesis/` / `*.egg-info/` / `.tox/` / `.nox/` / `htmlcov/` cache excludes!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::from_head_tail(
                    SubtaskSpec {
                        name: "coord".to_string(),
                        role_stance: ExoRoleStance::Coordinator,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["src"]),
                        contract: "Coordinate VAL = 42 and HELPER = 7 under src/.".to_string(),
                    },
                    [SubtaskSpec {
                        name: "docs/leaf".to_string(),
                        role_stance: ExoRoleStance::Implementer,
                        boot_mode: ForkBootMode::DoorwayFresh,
                        owned_paths: owned_prefixes(&["docs"]),
                        contract: "Verify docs/notes.md.".to_string(),
                    }],
                ),
            },
        ),
    );

    // `coord` spawns depth-2 `coord/worker` (`owned_paths = ["src/a.py"]`).
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::singleton(SubtaskSpec {
                    name: "worker".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_prefixes(&["src/a.py"]),
                    contract: "Set VAL = 35 + HELPER in src/a.py.".to_string(),
                }),
            },
        ),
    );

    // `docs/leaf`: runs `Read` and `Respond`s cleanly at `Clean`.
    worker.push_turn(
        "docs/leaf",
        ScriptedTurn::json(
            ExoChannel::Read,
            &ReadRequest {
                spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                    path: WorkspaceRelPath::new("docs/notes.md").expect("p"),
                    lo: Some(1),
                    hi: Some(5),
                }),
            },
        ),
    );
    worker.push_turn(
        "docs/leaf",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "docs/notes.md verified".to_string(),
                changed_paths: Vec::new(),
            },
        ),
    );

    // `coord/worker` Turn 0: sends `msg_parent(blocking=false)`!
    // Without Priority-1 supervisor protection, `coord/worker` (depth 2) would preempt `coord` (depth 1)
    // after `coord`'s first `Read` turn! Here `coord` MUST run all 4 turns (`Read -> Edit -> Commit -> MsgSubagent("worker")`)
    // BEFORE `coord/worker` runs its Turn 1!
    worker.push_turn(
        "coord/worker",
        ScriptedTurn::json(
            ExoChannel::MsgParent,
            &MsgParentRequest {
                intent: "Please set HELPER = 7 in src/b.py so VAL = 35 + HELPER == 42.".to_string(),
                symbol: Some("HELPER".to_string()),
                sig: Some("int".to_string()),
                blocking: false,
            },
        ),
    );

    // `coord` 4-turn uninterrupted sequence (`Read -> Edit -> Commit -> MsgSubagent` with relative `"worker"`!):
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::Read,
            &ReadRequest {
                spans: NonEmptyVec::singleton(portia_exo::LineSpanSpec {
                    path: WorkspaceRelPath::new("src/b.py").expect("p"),
                    lo: Some(1),
                    hi: Some(5),
                }),
            },
        ),
    );
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/b.py").expect("p"),
                    old: "HELPER = 0".to_string(),
                    new: "HELPER = 7".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "@scaffold set HELPER = 7".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "python3".to_string(),
                    ["-m".to_string(), "py_compile".to_string(), "src/b.py".to_string()],
                ),
            },
        ),
    );
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::MsgSubagent,
            &MsgSubagentRequest {
                // Relative child name `"worker"` under depth-1 `"coord"` MUST resolve to `"coord/worker"`!
                to: NonEmptyVec::singleton(ActorId::new("worker").expect("rel id")),
                directive: "HELPER = 7 is committed and rebased into your workspace.".to_string(),
                grant_paths: Vec::new(),
            },
        ),
    );

    // Now `coord/worker` runs Turn 1..3: `Edit` `src/a.py`, `Bash` creating `.hypothesis/`, `*.egg-info/`,
    // `.tox/`, `.nox/`, `htmlcov/` caches (MUST NOT fail `OutsideWorkspaceLease` even though `coord/worker`
    // only owns `src/a.py`!) + asserting `HELPER == 7` from `coord`'s rebased commit, then `Respond`!
    worker.push_turn(
        "coord/worker",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/a.py").expect("p"),
                    old: "VAL = 2".to_string(),
                    new: "from src.b import HELPER\nVAL = 35 + HELPER".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "coord/worker",
        ScriptedTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: concat!(
                    "mkdir -p .hypothesis/examples demo.egg-info .tox/py3 .nox/test htmlcov && ",
                    "echo h > .hypothesis/examples/1 && echo e > demo.egg-info/PKG-INFO && ",
                    "echo t > .tox/py3/log && echo n > .nox/test/log && echo c > htmlcov/index.html && ",
                    "PYTHONPATH=. python3 -c \"import src.a; assert src.a.VAL == 42\""
                )
                .to_string(),
                timeout_ms: Some(15_000),
            },
        ),
    );
    worker.push_turn(
        "coord/worker",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "implemented VAL = 35 + HELPER == 42".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/a.py").expect("p")],
            },
        ),
    );

    // `coord` post-merge check + `Respond`:
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "PYTHONPATH=. python3 -c \"import src.a; assert src.a.VAL == 42\"".to_string(),
                timeout_ms: Some(10_000),
            },
        ),
    );
    worker.push_turn(
        "coord",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "coord verified VAL == 42".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("src/a.py").expect("p"),
                    WorkspaceRelPath::new("src/b.py").expect("p"),
                ],
            },
        ),
    );

    // `root` post-merge check + `Respond`:
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Bash,
            &BashRequest {
                cmd: "PYTHONPATH=. python3 -c \"import src.a; assert src.a.VAL == 42\"".to_string(),
                timeout_ms: Some(10_000),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "all checks green".to_string(),
                changed_paths: vec![
                    WorkspaceRelPath::new("src/a.py").expect("p"),
                    WorkspaceRelPath::new("src/b.py").expect("p"),
                ],
            },
        ),
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Ensure src.a.VAL == 42.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_tree_depth: 3,
            max_concurrent_gpu_slots: 2,
            max_children_per_fork: 4,
            max_total_turns: 40,
            ..ActorSchedulerConfig::default()
        },
        123,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let receipt = scheduler
        .run_until_root_done(&mut worker)
        .await
        .expect("full Pass-2 supervision episode must succeed");
    assert!(matches!(receipt.root_status, ActorRunStatus::Completed { .. }));

    // Verify mutating `Bash` posture footer appeared on `root` Turn 0:
    let root_prefills = worker.slot_prefills.get("root").expect("root prefills");
    assert!(
        root_prefills
            .iter()
            .any(|c| c.contains("posture=dirty_unverified; run a non-mutating check")),
        "mutating Bash turn must emit explicit dirty_unverified footer note: {root_prefills:?}"
    );

    // Verify 0-write-lease `Reviewer` (`audit/rev`) sealed `Edit` and responded cleanly from `DirtyCheckFailed`:
    let rev_nid = ActorNodeId(ActorId::new("audit/rev").expect("id"));
    let rev_node = scheduler.node(&rev_nid).expect("audit/rev node");
    assert!(!rev_node.episode.epistemic.has_writable_paths);
    assert!(!legal_channels(&rev_node.episode.epistemic).contains(ExoChannel::Edit));
    let rev_turns: Vec<_> = receipt
        .turn_records
        .iter()
        .filter(|r| r.actor_id.as_str() == "audit/rev")
        .collect();
    assert_eq!(rev_turns.len(), 2);
    assert_eq!(rev_turns[0].posture_after, WorktreePosture::DirtyCheckFailed);
    assert_eq!(rev_turns[1].channel, ExoChannel::Respond);
    assert!(rev_turns[1].outcome_ok);
}

#[tokio::test]
async fn octo_merge_conflict_and_invalid_msg_subagent_recover_without_crashing_episode() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(&repo, &[("src/shared.py", "X = 0\n")]);

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
        .await
        .expect("init jj");

    let mut worker = MockExoWorker::new();

    // Root forks `impl/child` owning `src/shared.py`.
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::singleton(SubtaskSpec {
                    name: "impl/child".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_prefixes(&["src/shared.py"]),
                    contract: "Set X = 20 in src/shared.py.".to_string(),
                }),
            },
        ),
    );

    // `impl/child` edits `src/shared.py` to `X = 20`, commits, and sends `msg_parent(blocking=false)`!
    worker.push_turn(
        "impl/child",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/shared.py").expect("p"),
                    old: "X = 0".to_string(),
                    new: "X = 20".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "impl/child",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "child sets X = 20".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "python3".to_string(),
                    ["-m".to_string(), "py_compile".to_string(), "src/shared.py".to_string()],
                ),
            },
        ),
    );
    worker.push_turn(
        "impl/child",
        ScriptedTurn::json(
            ExoChannel::MsgParent,
            &MsgParentRequest {
                intent: "Ready to finish X = 20.".to_string(),
                symbol: None,
                sig: None,
                blocking: false,
            },
        ),
    );

    // `root` wakes up:
    // 1) Calls `MsgSubagent` with bogus target `"missing/child"` -> recoverable `ModelError` (does NOT crash!),
    // 2) Conflictingly edits `src/shared.py` to `X = 10` and `Commit`s (triggers recoverable rebase-conflict rewind!),
    // 3) Calls valid `MsgSubagent` to `"impl/child"` so child finishes!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::MsgSubagent,
            &MsgSubagentRequest {
                to: NonEmptyVec::singleton(ActorId::new("missing/child").expect("id")),
                directive: "wrong target".to_string(),
                grant_paths: Vec::new(),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/shared.py").expect("p"),
                    old: "X = 0".to_string(),
                    new: "X = 10".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "parent conflictingly sets X = 10".to_string(),
                verify_cmd: NonEmptyVec::from_head_tail(
                    "python3".to_string(),
                    ["-m".to_string(), "py_compile".to_string(), "src/shared.py".to_string()],
                ),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::MsgSubagent,
            &MsgSubagentRequest {
                to: NonEmptyVec::singleton(ActorId::new("impl/child").expect("id")),
                directive: "proceed".to_string(),
                grant_paths: Vec::new(),
            },
        ),
    );

    // `impl/child` submits `Respond` -> `octo_merge_children` detects conflict on `src/shared.py`,
    // rewinds `root` cleanly to `X = 10`, delivers `child_merge_conflict` naming `impl/child` commit SHA,
    // and wakes `root` in `IntegrationUnverified` WITHOUT crashing the episode!
    worker.push_turn(
        "impl/child",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "set X = 20".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/shared.py").expect("p")],
            },
        ),
    );

    // `root` resolves `src/shared.py` to `X = 30`, verifies via `Python`, and `Respond`s!
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &EditRequest {
                edits: NonEmptyVec::singleton(SingleFileEdit {
                    path: WorkspaceRelPath::new("src/shared.py").expect("p"),
                    old: "X = 10".to_string(),
                    new: "X = 30".to_string(),
                    replace_all: false,
                }),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::text(
            ExoChannel::Python,
            "import src.shared\nassert src.shared.X == 30\n",
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Respond,
            &RespondRequest {
                summary: "resolved merge conflict to X = 30".to_string(),
                changed_paths: vec![WorkspaceRelPath::new("src/shared.py").expect("p")],
            },
        ),
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Resolve shared.py cleanly.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig::default(),
        77,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let receipt = scheduler
        .run_until_root_done(&mut worker)
        .await
        .expect("octo-merge conflict and invalid msg_subagent must recover without crashing");
    assert!(matches!(receipt.root_status, ActorRunStatus::Completed { .. }));

    let root_prefills = worker.slot_prefills.get("root").expect("root prefills");
    assert!(
        root_prefills
            .iter()
            .any(|c| c.contains("<|content_tool_error|>") && c.contains("missing/child")),
        "invalid MsgSubagent target must surface <|content_tool_error|>: {root_prefills:?}"
    );
    assert!(
        root_prefills
            .iter()
            .any(|c| c.contains("child_merge_conflict") && c.contains("src/shared.py") && c.contains("impl/child=")),
        "octo-merge conflict must deliver child_merge_conflict with unmerged SHA and path: {root_prefills:?}"
    );
}


