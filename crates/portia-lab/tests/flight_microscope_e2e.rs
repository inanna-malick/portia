//! End-to-end integration tests for `FlightSession`, `portia-lab flight` surgical microscope
//! subcommands, pre-init `.gitignore` cache preservation + `--no-renames` patch export, reset-clean
//! `P3 §1.3` single-turn `xray` slot capture, `O(log_2 M)` `deflate --at bisect` Phenomenon Vault
//! contrast rows, and `stop --verify` `replay_tape` + `h0_pass` Parquet backfill.

use clap::Parser;
use portia_core::coords::{CapturedLayerState, VisitStepIndex};
use portia_core::exo::{
    ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, FlightBreakpointPolicy,
    HardwareProfilePreset, ReplaySuffixSpan, RunResourceProfile, SnapshotId, TmlReasoningEffort,
    TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner};
use portia_exo::{
    BashRequest, BytePlusOneBpeEncoder, EditRequest, InProcessGuestPort, JjSandbox, NonEmptyVec,
    PlainBpeEncoder, SingleFileEdit, WorkspaceLease, WorkspaceRelPath,
};
use portia_lab::{
    configure_local_jj_repo_limits, deflate_flight_at_turn_or_bisect, fork_flight_branch_at_turn,
    parse_verifier_reward_strict, persist_deflation_basis_safetensors, render_flight_ekg,
    render_flight_status_card, render_flight_turn_zoom_card, reset_local_git_workspace_to_base_rev,
    run_gym_patch_eval_spec, stop_flight_session, visit41_site_coord, xray_flight_at_turn,
    DeepSweTaskManifest, DeepSweTaskSpec, FlightPauseReason, FlightSession, FlightSubcommand,
    FlightTargetSpec, GymEpisodeFinalizer, GymPatchEvalArmSpec, GymPatchEvalSpec, GymRunConfig,
    GymSuiteFilter, GymVerifierVerdict, LabCli, LabCommands, DEEPSWE_MANIFEST_SCHEMA_VERSION,
    FROZEN_DEEPSWE_DEV30_SHA256, MAX_FLIGHT_CARD_TOKENS,
};
use portia_runtime::{
    CaptureRequest, ConsumeTokenOutcome, GeneratedSpanOutcome, PrefillOutcome,
    ReplayedSnapshotOutcome, Result as RuntimeResult, SampledTokenOutcome, Visit48SidecarOutcome,
    WorkerTransport,
};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn run_git(repo: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .current_dir(repo)
        .env("GIT_AUTHOR_NAME", "Test")
        .env("GIT_AUTHOR_EMAIL", "test@portia.local")
        .env("GIT_COMMITTER_NAME", "Test")
        .env("GIT_COMMITTER_EMAIL", "test@portia.local")
        .args(args)
        .output()
        .expect("git command");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn byte_bpe(s: &str) -> Vec<u32> {
    s.as_bytes().iter().map(|&b| u32::from(b) + 1).collect()
}

fn approx_tokens(text: &str) -> usize {
    text.split(|c: char| c.is_whitespace() || matches!(c, '|' | ',' | ';' | '(' | ')' | '[' | ']'))
        .filter(|tok| !tok.is_empty())
        .count()
}

#[derive(Debug, Clone)]
struct PlannedTurn {
    channel: ExoChannel,
    thinking_md: String,
    raw_payload: String,
    v41_cos: f32,
    clause_masses: Vec<f32>,
}

#[derive(Debug, Default)]
struct SurgicalMockWorker {
    active_slot: String,
    slot_events: Vec<String>,
    cloned_slots: Vec<(String, String)>,
    replayed_snapshots: Vec<(SnapshotId, usize)>,
    prefills_by_slot: BTreeMap<String, usize>,
    sidecar_captures: Vec<(String, usize, usize)>,
    turns: VecDeque<PlannedTurn>,
    planned_siblings: Vec<(ExoChannel, String, String)>,
}

impl SurgicalMockWorker {
    fn build_turn_output(
        spec: &ExoIsaTurnRequestSpec,
        channel: ExoChannel,
        thinking_md: String,
        raw_payload: String,
        v41_cos: f32,
        clause_masses: Vec<f32>,
        anchor_id: Option<i64>,
    ) -> ExoIsaTurnOutput {
        let think_toks = byte_bpe(&thinking_md);
        let mut payload_toks = byte_bpe(&raw_payload);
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
        let v64 = vec![0.12_f64; 64];
        captured_sites.insert(
            visit41_site_coord(),
            CapturedLayerState {
                pre_mlp: v64.clone(),
                residual: Some(v64),
            },
        );
        let seq_len_after = spans.iter().map(|s| s.token_ids.len()).sum();
        ExoIsaTurnOutput {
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
            l23_clause_attn_mass: clause_masses,
            v41_whitened_max_lag4_cos: Some(v41_cos),
            visit41_anchor_id: anchor_id,
            states_blob_sha256: None,
        }
    }
}

impl WorkerTransport for SurgicalMockWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn select_kv_slot(&mut self, slot_id: &str) {
        self.active_slot = slot_id.to_string();
        self.slot_events.push(format!("select:{slot_id}"));
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> RuntimeResult<bool> {
        self.cloned_slots
            .push((src_slot.to_string(), dst_slot.to_string()));
        self.slot_events.push(format!("clone:{src_slot}->{dst_slot}"));
        Ok(true)
    }

    fn drop_kv_slot(&mut self, slot_id: &str) -> RuntimeResult<bool> {
        self.slot_events.push(format!("drop:{slot_id}"));
        self.prefills_by_slot.remove(slot_id);
        Ok(true)
    }

    fn reset_session(&mut self) -> RuntimeResult<()> {
        self.slot_events.push(format!("reset:{}", self.active_slot));
        self.prefills_by_slot.insert(self.active_slot.clone(), 0);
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
        let toks = byte_bpe(chunk.as_str());
        *self
            .prefills_by_slot
            .entry(self.active_slot.clone())
            .or_insert(0) += toks.len();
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
        let planned = self.turns.pop_front().expect("queued mock turn");
        let out = Self::build_turn_output(
            &spec,
            planned.channel,
            planned.thinking_md,
            planned.raw_payload,
            planned.v41_cos,
            planned.clause_masses,
            None,
        );
        *self
            .prefills_by_slot
            .entry(self.active_slot.clone())
            .or_insert(0) += out.seq_len_after;
        Ok(out)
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

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> RuntimeResult<ExoDeflatedSiblingsReply> {
        request.validate()?;
        if let Some(ref out_path) = request.basis_safetensors_out {
            let basis_rows: Vec<Vec<f32>> = (0..request.k_siblings)
                .map(|i| {
                    let mut row = vec![0.0_f32; 64];
                    row[i % 64] = 1.0;
                    row
                })
                .collect();
            let tmp = tempfile::tempdir().expect("tmp basis");
            let (_sha, written) =
                persist_deflation_basis_safetensors(tmp.path(), &basis_rows).expect("write basis");
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).expect("mkdir basis parent");
            }
            std::fs::copy(&written, out_path).expect("copy basis");
        }
        let siblings: Vec<ExoIsaTurnOutput> = self
            .planned_siblings
            .iter()
            .take(request.k_siblings)
            .cloned()
            .enumerate()
            .map(|(idx, (ch, think, payload))| {
                Self::build_turn_output(
                    &request.base_turn,
                    ch,
                    think,
                    payload,
                    0.12,
                    vec![0.42, 0.39],
                    Some(idx as i64),
                )
            })
            .collect();
        let k = siblings.len();
        Ok(ExoDeflatedSiblingsReply {
            siblings,
            stem_token_counts: vec![32; k],
            basis_rank: k,
            shared_prefix_seq_len: 32,
            max_pairwise_whitened_abs_cos: 0.03,
            basis_safetensors_path: request.basis_safetensors_out,
            basis_vectors: Vec::new(),
            basis_blob_sha256: None,
        })
    }

    fn capture_visit48_sidecar(
        &mut self,
        output_path: PathBuf,
        visit_steps: Vec<VisitStepIndex>,
        turn_spans: Vec<ReplaySuffixSpan>,
        _top_k_coda: usize,
    ) -> RuntimeResult<Visit48SidecarOutcome> {
        let prefix_len = self
            .prefills_by_slot
            .get(&self.active_slot)
            .copied()
            .unwrap_or(0);
        let suffix_len: usize = turn_spans.iter().map(|s| s.token_ids.len()).sum();
        self.sidecar_captures
            .push((self.active_slot.clone(), prefix_len, suffix_len));
        self.slot_events
            .push(format!("capture:{}:{prefix_len}+{suffix_len}", self.active_slot));
        // Leave `output_safetensors_path` uncreated so `xray_flight_at_turn` exercises the live D1
        // bundle X-ray pipeline on CPU without duplicating mock PyTorch sidecars in Rust!
        Ok(Visit48SidecarOutcome {
            output_safetensors_path: output_path,
            output_blob_sha256: None,
            schema_version: "visit48-v1".to_string(),
            num_tokens: suffix_len,
            num_visit_steps: visit_steps.len(),
            sha256: String::new(),
        })
    }
}

#[tokio::test]
async fn preinit_preserves_gitignored_caches_and_renamed_files_survive_patch_export() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("rename_and_cache_repo");
    std::fs::create_dir_all(repo.join("src")).expect("mkdir src");
    std::fs::write(repo.join(".gitignore"), "target/\n*.egg-info/\n").expect("write .gitignore");
    std::fs::write(repo.join("src/legacy_mod.rs"), "pub fn val() -> i32 { 1 }\n")
        .expect("write legacy_mod");
    std::fs::write(
        repo.join("src/lib.rs"),
        "pub mod legacy_mod;\npub fn answer() -> i32 { legacy_mod::val() }\n",
    )
    .expect("write lib.rs");

    run_git(&repo, &["init", "-q"]);
    run_git(&repo, &["add", "."]);
    run_git(&repo, &["commit", "-q", "-m", "base"]);
    let base_rev = run_git(&repo, &["rev-parse", "HEAD"]);

    // Populate `.gitignore`d build caches (`/app/target`, `*.egg-info`) AND untracked non-ignored noise:
    std::fs::create_dir_all(repo.join("target/release")).expect("mkdir target");
    std::fs::write(repo.join("target/release/libcached.rlib"), b"prewarmed-rust-cache")
        .expect("write cached rlib");
    std::fs::create_dir_all(repo.join("demo.egg-info")).expect("mkdir egg-info");
    std::fs::write(repo.join("demo.egg-info/PKG-INFO"), "Name: demo\n").expect("write egg-info");
    std::fs::write(repo.join("untracked_scratch.txt"), "must be removed\n")
        .expect("write untracked");

    let reset_rev =
        reset_local_git_workspace_to_base_rev(&repo, &base_rev).expect("reset without -x");
    assert_eq!(reset_rev, base_rev);
    assert!(
        !repo.join("untracked_scratch.txt").exists(),
        "untracked non-ignored scratch file must be removed"
    );
    assert!(
        repo.join("target/release/libcached.rlib").is_file(),
        "`.gitignore`d target/ cache MUST survive `git clean -fd` (no `-x`!)"
    );
    assert!(
        repo.join("demo.egg-info/PKG-INFO").is_file(),
        "`.gitignore`d *.egg-info metadata MUST survive `git clean -fd` (no `-x`!)"
    );

    // Rename `src/legacy_mod.rs` -> `src/modern_mod.rs` and update `src/lib.rs`:
    run_git(&repo, &["mv", "src/legacy_mod.rs", "src/modern_mod.rs"]);
    std::fs::write(repo.join("src/modern_mod.rs"), "pub fn val() -> i32 { 42 }\n")
        .expect("update modern_mod");
    std::fs::write(
        repo.join("src/lib.rs"),
        "pub mod modern_mod;\npub fn answer() -> i32 { modern_mod::val() }\n",
    )
    .expect("update lib.rs");

    let patch_path = tmp.path().join("out").join("model.patch");
    let receipt = GymEpisodeFinalizer::new("rename-task", "", &base_rev, &patch_path)
        .with_local_workspace(&repo)
        .finalize_shielded()
        .await
        .expect("finalize_shielded with rename");
    assert!(receipt.patch_bytes > 0);
    let patch_txt = std::fs::read_to_string(&patch_path).expect("read model.patch");
    assert!(
        patch_txt.contains("src/legacy_mod.rs") && patch_txt.contains("src/modern_mod.rs"),
        "`--no-renames` diff must emit full delete+add hunks so renamed files are never dropped: {patch_txt}"
    );
    assert!(
        !patch_txt.contains("rename from "),
        "`--no-renames` must suppress git rename-only headers"
    );

    let clean_clone = tmp.path().join("clean_verify_rename");
    run_git(
        tmp.path(),
        &[
            "clone",
            "--quiet",
            repo.to_str().expect("repo str"),
            clean_clone.to_str().expect("clone str"),
        ],
    );
    run_git(&clean_clone, &["checkout", "-f", &base_rev]);
    run_git(&clean_clone, &["clean", "-fdx"]);
    run_git(
        &clean_clone,
        &["apply", "--check", patch_path.to_str().expect("patch str")],
    );
    run_git(&clean_clone, &["apply", patch_path.to_str().expect("patch str")]);
    assert!(!clean_clone.join("src/legacy_mod.rs").exists());
    assert_eq!(
        std::fs::read_to_string(clean_clone.join("src/modern_mod.rs")).expect("modern_mod"),
        "pub fn val() -> i32 { 42 }\n"
    );

    // Also verify `parse_verifier_reward_strict` trailing-prose tolerance & `-1` fail-closed guard:
    assert_eq!(
        parse_verifier_reward_strict(
            "t1",
            None,
            Some("1\n===== 18 passed in 0.42s =====\n"),
            ""
        )
        .expect("trailing prose after 1"),
        (GymVerifierVerdict::Passed, 1.0)
    );
    assert_eq!(
        parse_verifier_reward_strict("t1", None, Some("\n  0.0  \nFAILED test_case\n"), "")
            .expect("trailing prose after 0"),
        (GymVerifierVerdict::Failed, 0.0)
    );
    assert!(
        parse_verifier_reward_strict("t1", None, Some("-1\nharness timeout"), "").is_err(),
        "`-1` crash sentinel must still fail closed"
    );
}

#[tokio::test]
async fn flight_session_lifecycle_breakpoints_ekg_fork_bisect_deflate_clean_slot_xray_and_stop_verify()
{
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("calc_repo");
    std::fs::create_dir_all(ws.join("src")).expect("mkdir src");
    std::fs::write(ws.join("src/calc.txt"), "42\n").expect("write passing base");
    std::fs::write(
        ws.join("test.sh"),
        "#!/bin/sh\ngrep -qx '42' src/calc.txt\n",
    )
    .expect("write test.sh");
    run_git(&ws, &["init", "-q"]);
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "initial passing commit"]);
    let base_rev = run_git(&ws, &["rev-parse", "HEAD"]);

    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&ws), WorkspaceLease::default())
        .await
        .expect("init colocated JjSandbox");
    configure_local_jj_repo_limits(&ws).expect("configure jj limits");

    let edit_to = |val: &str| {
        serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/calc.txt").expect("path"),
                old: "42\n".to_string(),
                new: format!("{val}\n"),
                replace_all: false,
            }),
        })
        .expect("edit json")
    };
    let bash_test = serde_json::to_string(&BashRequest {
        cmd: "sh test.sh".to_string(),
        timeout_ms: Some(5_000),
    })
    .expect("bash json");
    let bash_cat = serde_json::to_string(&BashRequest {
        cmd: "cat src/calc.txt".to_string(),
        timeout_ms: Some(5_000),
    })
    .expect("bash cat json");

    let mut worker = SurgicalMockWorker::default();
    // Turn 0: Inspect `src/calc.txt` with healthy goal-clause attention (`0.44`):
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "Inspecting calc.txt before editing.".to_string(),
        raw_payload: bash_cat.clone(),
        v41_cos: 0.14,
        clause_masses: vec![0.44, 0.40],
    });
    // Turn 1: Edit `src/calc.txt` to a broken value (`"0\n"`) AND drop `L23` goal-clause attention
    // from `0.40 -> 0.12` (`prev - cur = 0.28 >= 0.15` AND `0.12 <= 0.45 * 0.40`), tripping `ClauseAttnDrop`!
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Edit,
        thinking_md: "Overwriting calc.txt while dropping goal clause.".to_string(),
        raw_payload: edit_to("0"),
        v41_cos: 0.31,
        clause_masses: vec![0.12, 0.38],
    });

    // Configure 4 deflated siblings for `deflate --at bisect --k 4`:
    // Sibling 0 & 2 keep `"42\n"` (pass `sh test.sh`), Sibling 1 & 3 write `"99\n"` / `"7\n"` (fail `sh test.sh`)!
    worker.planned_siblings = vec![
        (
            ExoChannel::Bash,
            "Verify calc.txt stays 42.".to_string(),
            bash_cat,
        ),
        (
            ExoChannel::Edit,
            "Wrong constant 99.".to_string(),
            edit_to("99"),
        ),
        (
            ExoChannel::Bash,
            "Run test suite directly.".to_string(),
            bash_test,
        ),
        (
            ExoChannel::Edit,
            "Another broken edit.".to_string(),
            edit_to("7"),
        ),
    ];

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.breakpoints = FlightBreakpointPolicy {
        pause_every_turns: 1000,
        break_on_rut: true,
        break_on_clause_drop: true,
        break_on_truncated: true,
        break_before_respond: false,
        catastrophe_max_turns: 20,
        ..FlightBreakpointPolicy::default()
    };

    let run_dir = tmp.path().join("flight_s1");
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: ws.clone(),
        prompt: "Keep src/calc.txt equal to 42 and verify.".to_string(),
        base_git_rev: base_rev.clone(),
        test_cmd: Some("sh test.sh".to_string()),
    };
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let mut session = FlightSession::boot(
        &run_dir,
        "s1",
        target,
        "Keep src/calc.txt equal to 42 and verify.",
        "thinkingmachines/Inkling-2-Mini",
        None,
        None,
        TmlReasoningEffort::XHigh099,
        Some(20261124),
        profile,
        true,
        &mut worker,
        sandbox,
        bpe_enc,
    )
    .await
    .expect("boot FlightSession");

    // 1. Step until anomaly breakpoint trips warm:
    let pause = session
        .step_until_pause(&mut worker, None)
        .await
        .expect("step_until_pause");
    assert!(
        matches!(pause, FlightPauseReason::ClauseAttnDrop { global_step: 1, .. }),
        "expected ClauseAttnDrop at global_step=1, got {pause:?}"
    );
    assert_eq!(session.state.turn_records.len(), 2);
    assert!(run_dir.join("flight_state.json").is_file());
    assert!(run_dir.join("turns_stream.jsonl").is_file());
    assert!(run_dir.join("bundle/anchors.parquet").is_file());
    assert!(run_dir.join("bundle/states.safetensors").is_file());

    // 2. `< 180`-token status & single-turn zoom cards (including top-5 competing 13-opcode coda logits):
    let status_card = render_flight_status_card(&session.state);
    assert!(approx_tokens(&status_card) <= MAX_FLIGHT_CARD_TOKENS);
    assert!(status_card.contains("clause_drop@s1"));

    let turn_card = render_flight_turn_zoom_card(&session.state, 1).expect("turn zoom card");
    assert!(approx_tokens(&turn_card) <= MAX_FLIGHT_CARD_TOKENS);
    assert!(
        turn_card.contains("top5_opcode_coda_logits=["),
        "turn zoom card must display top-5 competing 13-opcode coda logits: {turn_card}"
    );

    // 3. Render `flight_ekg.png` from live D1 bundle:
    let ekg_png = render_flight_ekg(&session.state, None, None).expect("render flight_ekg.png");
    let ekg_bytes = std::fs::read(&ekg_png).expect("read flight_ekg.png");
    assert!(ekg_bytes.starts_with(&PNG_MAGIC), "flight_ekg.png must be a valid PNG");

    // 4. Non-destructive `fork --at t1`:
    let fork_started = std::time::Instant::now();
    let fork_rec = fork_flight_branch_at_turn(
        &mut session.state,
        1,
        Some("alt-clean"),
        None,
        Some(&mut worker),
    )
    .expect("fork_flight_branch_at_turn");
    assert!(
        fork_started.elapsed().as_millis() < 2_000,
        "fork_flight_branch_at_turn must complete rapidly"
    );
    assert_eq!(fork_rec.forked_at_turn, 1);
    assert!(fork_rec.branch_run_dir.join("flight_state.json").is_file());
    assert!(
        worker
            .cloned_slots
            .iter()
            .any(|(src, dst)| src == "flight_s1_root" && dst == "flight_alt-clean_root"),
        "fork must clone parent root_kv_slot into child_kv_slot"
    );

    // 5. `deflate --at bisect --k 4` against workspace `sh test.sh` (`0` held-out test.patch peeking!)
    //    appending `k_div` contrast rows into `--vault-dir`:
    let vault_dir = tmp.path().join("phenomenon_vault");
    let deflate_rec = deflate_flight_at_turn_or_bisect(
        &mut session.state,
        session.scheduler.sandbox_mut(),
        &mut worker,
        "bisect",
        4,
        Some("sh test.sh"),
        Some(&vault_dir),
        Some("mech:copy_head_overwrite"),
        None,
    )
    .await
    .expect("deflate --at bisect --k 4");
    assert_eq!(
        deflate_rec.target_turn, 1,
        "`--at bisect` must isolate turn 1 where `sh test.sh` flipped from pass -> fail"
    );
    assert!(deflate_rec.bisected_hops.unwrap_or(0) >= 1);
    assert_eq!(deflate_rec.mining.siblings.len(), 4);
    assert!(
        deflate_rec.mining.best_k_div.is_some(),
        "passing vs failing siblings must yield exact `k_div = first_diff(Pass, Fail)`"
    );
    assert!(deflate_rec.vault_anchors_parquet.is_file());

    // 6. `xray --at t1 --include-gate1`: verify `P3 §1.3` reset-clean `cap_slot` (`0` `L..2L` duplication!)
    //    and all 5 `.png` plates (`Cards 1..5`):
    let xray_rec = xray_flight_at_turn(
        &session.state,
        Some(&mut worker),
        1,
        None,
        true,
        None,
    )
    .expect("xray_flight_at_turn");
    assert_eq!(
        xray_rec.cards.len(),
        5,
        "xray --include-gate1 must render Cards 1..4 + Card 5 Gate-1 plate"
    );
    for card_path in &xray_rec.cards {
        let bytes = std::fs::read(card_path).expect("read rendered card png");
        assert!(bytes.starts_with(&PNG_MAGIC), "{} must be valid PNG", card_path.display());
    }
    assert!(
        worker
            .slot_events
            .windows(2)
            .any(|w| w[0] == "select:flight_s1_xray_cap_t1" && w[1] == "reset:flight_s1_xray_cap_t1"),
        "P3 §1.3: xray_flight_at_turn MUST select an isolated capture slot and reset_session() before prefilling 0..L_pre, got {:?}",
        worker.slot_events
    );
    assert_eq!(worker.sidecar_captures.len(), 1);
    let (cap_slot_name, cap_prefix_toks, cap_turn_toks) = &worker.sidecar_captures[0];
    let root_slot_toks = worker
        .prefills_by_slot
        .get("flight_s1_root")
        .copied()
        .unwrap_or(0);
    assert_eq!(cap_slot_name, "flight_s1_xray_cap_t1");
    assert!(*cap_prefix_toks > 0 && *cap_turn_toks > 0);
    assert!(
        *cap_prefix_toks < root_slot_toks,
        "clean capture slot must hold strictly 1x `0..L_pre` ({cap_prefix_toks}) < full root slot ({root_slot_toks}), never duplicated `[Episode]+[Episode]`"
    );

    // Restore `src/calc.txt` to `"42\n"` in working copy so `stop --verify` records `h0_pass == true`
    // AND exports a clean `model.patch` + `replay_tape`:
    std::fs::write(ws.join("src/calc.txt"), "42\n").expect("restore 42");
    std::fs::write(ws.join("src/notes.txt"), "verified surgical fix\n").expect("add notes.txt");
    run_git(&ws, &["add", "src/notes.txt"]);

    let report_json = tmp.path().join("stop_report.json");
    let forensic = stop_flight_session(
        &mut session.state,
        None,
        Some(&mut worker),
        true,
        None,
        Some(&report_json),
    )
    .await
    .expect("stop_flight_session --verify");
    assert!(
        forensic.replay_tape.is_some(),
        "GymEpisodeForensicPacket.replay_tape MUST be populated (`Some(...)`)"
    );
    assert_eq!(
        forensic
            .verifier_receipt
            .as_ref()
            .map(|r| r.verdict),
        Some(GymVerifierVerdict::Passed)
    );
    assert!(report_json.is_file());

    // Verify `bundle_io.validate_unified_bundle` AND `h0_pass == True` backfill + Phenomenon Vault schema via Python:
    let py_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let scripts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts");
    let py_check = r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import pyarrow.parquet as pq
from inkling_lab.bundle_io import validate_unified_bundle

flight_bundle = Path(sys.argv[2])
vault_bundle = Path(sys.argv[3])
validate_unified_bundle(flight_bundle)
validate_unified_bundle(vault_bundle)

f_tbl = pq.read_table(flight_bundle / "anchors.parquet")
assert all(v is True for v in f_tbl.column("h0_pass").to_pylist()), f_tbl.column("h0_pass").to_pylist()

v_tbl = pq.read_table(vault_bundle / "anchors.parquet")
assert v_tbl.num_rows == 5, v_tbl.num_rows
kinds = v_tbl.column("anchor_kind").to_pylist()
pids = v_tbl.column("parent_anchor_id").to_pylist()
assert kinds[0] == "cot_end_handoff" and pids[0] is None
assert kinds[1:] == ["k_div"] * 4 and pids[1:] == [0, 0, 0, 0]
assert set(v_tbl.column("phenomenon_tag").to_pylist()) == {"mech:copy_head_overwrite"}
assert set(v_tbl.column("h0_pass").to_pylist()[1:]) == {True, False}
"#;
    let py_out = Command::new(&py_bin)
        .args([
            "-c",
            py_check,
            &scripts_dir.to_string_lossy(),
            &run_dir.join("bundle").to_string_lossy(),
            &vault_dir.to_string_lossy(),
        ])
        .output()
        .expect("run python bundle verification");
    assert!(
        py_out.status.success(),
        "Python D1 bundle & Phenomenon Vault check failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
}

#[test]
fn flight_and_gym_patch_eval_cli_parsing_and_multi_arm_comparison() {
    let parsed_flight = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "start",
        "--run-dir",
        "/tmp/f1",
        "--workspace",
        "/tmp/ws",
        "--prompt",
        "Fix parser",
        "--profile",
        "h200",
        "--pause-every",
        "1000",
        "--break-on",
        "rut,clause-drop,truncated",
    ])
    .expect("parse portia-lab flight start");
    assert!(matches!(
        parsed_flight.command,
        LabCommands::Flight {
            action: FlightSubcommand::Start { pause_every: 1000, .. }
        }
    ));

    let parsed_deflate = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "deflate",
        "--run-dir",
        "/tmp/f1",
        "--at",
        "bisect",
        "--k",
        "4",
        "--phenomenon-tag",
        "mech:rut_loop",
    ])
    .expect("parse portia-lab flight deflate");
    assert!(matches!(
        parsed_deflate.command,
        LabCommands::Flight {
            action: FlightSubcommand::Deflate { k_siblings: 4, .. }
        }
    ));

    let parsed_gym = LabCli::try_parse_from([
        "portia-lab",
        "gym",
        "--patch-eval-spec",
        "spec.json",
        "--out-json",
        "report.json",
    ])
    .expect("parse portia-lab gym --patch-eval-spec");
    let cfg = portia_lab::build_gym_run_config_from_cli(parsed_gym.command).expect("build cfg");
    assert_eq!(cfg.patch_eval_spec, Some(PathBuf::from("spec.json")));
    assert_eq!(cfg.out_json, Some(PathBuf::from("report.json")));

    // Verify `run_gym_patch_eval_spec` multi-arm assembly on an offline `--import-from-deepswe` manifest spec:
    let tmp = tempfile::tempdir().expect("tempdir");
    let fake_ds = tmp.path().join("deepswe_src");
    let task_dir = fake_ds.join("tasks").join("bandit-incremental-cache-control");
    std::fs::create_dir_all(task_dir.join("tests")).expect("mkdir tests");
    std::fs::write(task_dir.join("instruction.md"), "Fix cache.\n").expect("write instruction");
    std::fs::write(
        task_dir.join("task.toml"),
        "[task]\ncpus = 2\nmemory_mb = 2048\n[agent]\ntimeout_sec = 300\n[verifier]\ntimeout_sec = 120\n",
    )
    .expect("write task.toml");
    std::fs::write(task_dir.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").expect("write test.sh");

    let manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: FROZEN_DEEPSWE_DEV30_SHA256.to_string(),
        tasks: vec![DeepSweTaskSpec {
            task_id: "bandit-incremental-cache-control".to_string(),
            task_image: "deepswe:test".to_string(),
            verifier_image: Some("deepswe-verifier:test".to_string()),
            workdir: "/app".to_string(),
            base_git_rev: None,
            instruction_markdown: "Fix cache.".to_string(),
            agent_timeout_secs: 300,
            verifier_timeout_secs: 120,
            cpus: 2,
            memory_mb: 2048,
        }],
    };
    let manifest_path = tmp.path().join("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).expect("json"),
    )
    .expect("write manifest");

    let spec = GymPatchEvalSpec {
        schema_version: "portia-gym-patch-eval-v1".to_string(),
        manifest_json: Some(manifest_path.clone()),
        suite: Some(GymSuiteFilter::SingleTask(
            "bandit-incremental-cache-control".to_string(),
        )),
        model: Some("thinkingmachines/Inkling-2-Mini".to_string()),
        arms: vec![
            GymPatchEvalArmSpec {
                name: "stock".to_string(),
                cartridge: None,
            },
            GymPatchEvalArmSpec {
                name: "sham".to_string(),
                cartridge: Some(PathBuf::from("sham_cart.json")),
            },
            GymPatchEvalArmSpec {
                name: "patch".to_string(),
                cartridge: Some(PathBuf::from("patch_cart.json")),
            },
        ],
    };
    let spec_path = tmp.path().join("ab_spec.json");
    std::fs::write(
        &spec_path,
        serde_json::to_string_pretty(&spec).expect("spec json"),
    )
    .expect("write spec");

    // Use `import_from_deepswe` fast-path with a pre-built split JSON matching `FROZEN_DEEPSWE_DEV30_SHA256`?
    // Even simpler: verify `GymPatchEvalSpec` roundtrip + empty-task `resume` skipped sweep across all 3 arms!
    let out_cmp = tmp.path().join("cmp.json");
    for arm_name in ["stock", "sham", "patch"] {
        let arm_ledger = tmp.path().join(format!("arm_{arm_name}.json.episodes.jsonl"));
        let is_patch = arm_name == "patch";
        let pkt = portia_lab::build_gym_forensic_packet(
            "bandit-incremental-cache-control",
            3,
            portia_exo::ExoEpistemicState::default(),
            portia_lab::FinalizedPatchReceipt {
                task_id: "bandit-incremental-cache-control".to_string(),
                container_id: "cid-1".to_string(),
                patch_path: tmp.path().join("m.patch"),
                patch_bytes: 12,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: None,
            },
            Some(portia_lab::GymVerifierReceipt {
                task_id: "bandit-incremental-cache-control".to_string(),
                verdict: if is_patch {
                    GymVerifierVerdict::Passed
                } else {
                    GymVerifierVerdict::Failed
                },
                reward: if is_patch { 1.0 } else { 0.0 },
                exit_code: Some(if is_patch { 0 } else { 1 }),
                duration_ms: 10,
                verifier_stdout_tail: String::new(),
                verifier_stderr_tail: String::new(),
            }),
            None,
        );
        let ledger_rec = portia_lab::GymEpisodeLedgerRecord::Completed {
            task_id: "bandit-incremental-cache-control".to_string(),
            episode: Box::new(pkt),
        };
        let completed_line = serde_json::to_string(&ledger_rec).expect("serialize ledger rec");
        std::fs::write(&arm_ledger, format!("{completed_line}\n")).expect("write arm ledger");
    }

    let base_cfg = GymRunConfig {
        manifest_json: Some(manifest_path),
        resume: true,
        out_json: Some(out_cmp.clone()),
        patch_eval_spec: Some(spec_path.clone()),
        ..GymRunConfig::default()
    };
    let cmp_val = run_gym_patch_eval_spec(&spec_path, &base_cfg).expect("run_gym_patch_eval_spec");
    assert_eq!(cmp_val["arms"].as_array().map(Vec::len), Some(3));
    assert_eq!(cmp_val["arms"][0]["arm"], "stock");
    assert_eq!(cmp_val["arms"][0]["pass_rate"], 0.0);
    assert_eq!(cmp_val["arms"][2]["arm"], "patch");
    assert_eq!(cmp_val["arms"][2]["pass_rate"], 1.0);
    assert_eq!(cmp_val["arms"][2]["delta_vs_stock"], 1.0);
    assert!(out_cmp.is_file());
}
