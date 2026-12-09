//! End-to-end integration tests for `FlightSession`, `portia-lab flight` surgical microscope
//! subcommands, pre-init `.gitignore` cache preservation + `--no-renames` patch export, reset-clean
//! `P3 §1.3` single-turn `xray` slot capture, `O(log_2 M)` `deflate --at bisect` Phenomenon Vault
//! contrast rows, and `stop --verify` `replay_tape` + `h0_pass` Parquet backfill.

use clap::Parser;
use portia_core::coords::{CapturedLayerState, GitCommitSha, GlobalStep, VisitStepIndex};
use portia_core::exo::{
    D1ExperimentArm, DeflateSelector, DeflateTurnResolution, ExoChannel, ExoDeflatedSiblingsReply,
    ExoDeflatedSiblingsRequest, FlightBreakpointPolicy, FlightTurnSelector, HardwareProfilePreset,
    ReplaySuffixSpan, RunResourceProfile, SnapshotId, TmlReasoningEffort, TOK_CONTENT_THINKING,
    TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{CartridgeBank, KvPrefillDisposition, NormalizedWireChunk, PenOwner};
use portia_exo::{
    BashRequest, BytePlusOneBpeEncoder, ContextNode, EditRequest, InProcessGuestPort, JjSandbox,
    NonEmptyVec, PlainBpeEncoder, RespondRequest, SingleFileEdit, WorkspaceLease, WorkspaceRelPath,
};
use portia_lab::{LabCli, LabCommands};
use portia_exo_lab::{
    deflate_flight_at_turn_or_bisect, fork_flight_branch_at_turn, parse_verifier_reward_strict,
    persist_deflation_basis_safetensors, render_flight_ekg, render_flight_status_card,
    render_flight_turn_zoom_card, reset_local_git_workspace_to_base_rev,
    resolve_flight_turn_selector, resume_root_episode_slice, run_gym_patch_eval_spec,
    stop_flight_session, visit41_site_coord, xray_flight_at_turn, DeepSweTaskManifest,
    DeepSweTaskSpec, FlightPauseReason, FlightSession, FlightSubcommand, FlightTargetSpec,
    GymEpisodeFinalizer, GymPatchEvalArmSpec, GymPatchEvalSpec, GymRunConfig, GymSuiteFilter,
    GymVerifierVerdict, DEEPSWE_MANIFEST_SCHEMA_VERSION,
    frozen_deepswe_dev30_sha256, MAX_FLIGHT_CARD_TOKENS,
};
use portia_runtime::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedSpanOutcome, PrefillOutcome,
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

fn seed_file_check(repo: &Path, path: &str, expected: &str) {
    let path = serde_json::to_string(path).expect("path literal");
    let expected = serde_json::to_string(expected).expect("expected literal");
    std::fs::write(
        repo.join("test_workspace.py"),
        format!("import unittest\nfrom pathlib import Path\n\nclass Workspace(unittest.TestCase):\n    def test_contents(self):\n        self.assertEqual(Path({path}).read_text(), {expected})\n"),
    )
    .expect("write workspace verification test");
}

fn verify_file_commit(message: &str) -> String {
    serde_json::to_string(&portia_exo::CommitRequest {
        message: message.to_string(),
        verify_cmd: NonEmptyVec::from_head_tail(
            "python3".into(), ["-m".into(), "unittest".into(), "test_workspace".into()],
        ),
    })
    .expect("serialize verification commit")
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
    provenance: portia_compiler::model_identity::RuntimeProvenance,
    active_slot: String,
    slot_events: Vec<String>,
    cloned_slots: Vec<(String, String)>,
    replayed_snapshots: Vec<(SnapshotId, usize)>,
    prefills_by_slot: BTreeMap<String, usize>,
    spans_by_slot: BTreeMap<String, Vec<ReplaySuffixSpan>>,
    snapshots_by_slot: BTreeMap<String, BTreeMap<SnapshotId, Vec<ReplaySuffixSpan>>>,
    sidecar_captures: Vec<(String, usize, usize)>,
    turns: VecDeque<PlannedTurn>,
    planned_siblings: Vec<(ExoChannel, String, String)>,
    next_opcode_logits_13: BTreeMap<ExoChannel, f32>,
    fail_next_replay_from_snapshot: bool,
    generate_turn_calls: usize,
    fail_on_generate_turn_call: Option<usize>,
    observed_turn_specs: Vec<(ExoIsaTurnRequestSpec, Vec<ReplaySuffixSpan>)>,
}

impl SurgicalMockWorker {
    fn truncate_spans_to_tokens(spans: &[ReplaySuffixSpan], target_tokens: usize) -> Vec<ReplaySuffixSpan> {
        let mut out = Vec::new();
        let mut rem = target_tokens;
        for sp in spans {
            if rem == 0 {
                break;
            }
            if sp.token_ids.len() <= rem {
                out.push(sp.clone());
                rem -= sp.token_ids.len();
            } else {
                out.push(ReplaySuffixSpan {
                    bank: sp.bank,
                    pen: sp.pen,
                    token_ids: sp.token_ids[..rem].to_vec(),
                });
                rem = 0;
            }
        }
        out
    }

    fn tokenize_tml_v0_wire(wire: &str) -> Vec<u32> {
        use portia_core::exo::{
            ExoRoleEnvelope, TOK_CONTENT_TEXT, TOK_CONTENT_TOOL_ERROR, TOK_CONTENT_XML,
            TOK_MESSAGE_SYSTEM, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
        };
        let role_openers: &[(&str, u32)] = &[
            ("<|message_system|>", TOK_MESSAGE_SYSTEM),
            ("<|message_user|>", TOK_MESSAGE_USER),
            ("<|message_tool|>", TOK_MESSAGE_TOOL),
            (
                ExoRoleEnvelope::Parent.token_str(),
                ExoRoleEnvelope::Parent.token_id(),
            ),
            (
                ExoRoleEnvelope::Child.token_str(),
                ExoRoleEnvelope::Child.token_id(),
            ),
        ];
        let content_openers: &[(&str, u32)] = &[
            ("<|content_xml|>", TOK_CONTENT_XML),
            ("<|content_text|>", TOK_CONTENT_TEXT),
            ("<|content_tool_error|>", TOK_CONTENT_TOOL_ERROR),
        ];
        let end_tag = "<|end_message|>";
        let enc = BytePlusOneBpeEncoder;
        let mut pos = 0usize;
        let mut out = Vec::new();
        while pos < wire.len() {
            let rest = &wire[pos..];
            let Some((role_str, role_tok)) = role_openers
                .iter()
                .copied()
                .find(|(tag, _)| rest.starts_with(tag))
            else {
                out.extend_from_slice(&byte_bpe(rest));
                break;
            };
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

    fn build_sites_map(
        requested_sites: &[portia_core::coords::LoopSiteCoord],
        seed_val: f64,
    ) -> BTreeMap<portia_core::coords::LoopSiteCoord, CapturedLayerState> {
        let mut captured_sites = BTreeMap::new();
        let eff_sites: Vec<portia_core::coords::LoopSiteCoord> = if requested_sites.is_empty() {
            vec![visit41_site_coord()]
        } else {
            requested_sites.to_vec()
        };
        for (s_i, &coord) in eff_sites.iter().enumerate() {
            let v64: Vec<f64> = (0..64)
                .map(|c| seed_val + (s_i as f64) * 0.002 + (c as f64) * 0.001)
                .collect();
            captured_sites.insert(
                coord,
                CapturedLayerState {
                    pre_mlp: v64.clone(),
                    residual: Some(v64.iter().map(|&x| -x).collect()),
                },
            );
        }
        captured_sites
    }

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
        let spans = if spec.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeBash {
            let body_plain = byte_bpe(&raw_payload);
            let bash_hdr = byte_bpe("bash");
            let mut invoke_hdr = bash_hdr;
            invoke_hdr.push(portia_core::exo::TOK_INVOKE_TOOL_JSON);
            let plain_hdr = [portia_core::exo::TOK_CONTENT_TEXT];
            let block = if channel == ExoChannel::Respond {
                (
                    "<|content_text|>",
                    &plain_hdr[..],
                    raw_payload.as_str(),
                    body_plain.as_slice(),
                )
            } else {
                (
                    "bash<|content_invoke_tool_json|>",
                    invoke_hdr.as_slice(),
                    raw_payload.as_str(),
                    body_plain.as_slice(),
                )
            };
            portia_core::relay::protocol::InklingExoIsaProtocol::build_tml_native_bash_spans(
                true,
                spec.role_stance_bank,
                spec.orient_bank,
                CartridgeBank::ExoPayload(ExoChannel::Bash),
                &thinking_md,
                &think_toks,
                &[block],
                portia_core::relay::protocol::inkling_exo_isa::OptionCSpanEndings::default(),
            )
            .expect("valid TmlNativeBash mock spans")
        } else if spec.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeTools {
            let body_plain = byte_bpe(&raw_payload);
            let plain_hdr = [portia_core::exo::TOK_CONTENT_TEXT];
            let tool_name = portia_core::exo::TmlNativeToolKind::from_exo_channel(channel)
                .map(portia_core::exo::TmlNativeToolKind::as_tool_name);
            let mut invoke_hdr = tool_name.map_or_else(Vec::new, byte_bpe);
            invoke_hdr.push(portia_core::exo::TOK_INVOKE_TOOL_JSON);
            let mode_str =
                tool_name.map_or_else(|| "<|content_text|>".to_string(), |n| format!("{n}<|content_invoke_tool_json|>"));
            let mode_slice: &[u32] = if tool_name.is_some() {
                invoke_hdr.as_slice()
            } else {
                &plain_hdr[..]
            };
            let block = (
                mode_str.as_str(),
                mode_slice,
                CartridgeBank::ExoPayload(channel),
                raw_payload.as_str(),
                body_plain.as_slice(),
            );
            portia_core::relay::protocol::InklingExoIsaProtocol::build_tml_native_tools_spans(
                true,
                spec.role_stance_bank,
                spec.orient_bank,
                &thinking_md,
                &think_toks,
                &[block],
                portia_core::relay::protocol::inkling_exo_isa::OptionCSpanEndings::default(),
            )
            .expect("valid TmlNativeTools mock spans")
        } else {
            let mut payload_toks = byte_bpe(&raw_payload);
            payload_toks.push(TOK_END_MESSAGE);
            vec![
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
            ]
        };
        let eff_channel = if spec.wire_profile == portia_core::exo::ExoWireProfile::TmlNativeBash {
            ExoChannel::Bash
        } else {
            channel
        };
        let captured_sites = Self::build_sites_map(&spec.capture_sites, f64::from(v41_cos));
        let seq_len_after = spans.iter().map(|s| s.token_ids.len()).sum();
        ExoIsaTurnOutput {
            thinking_budget_forced: false,
            channel: eff_channel,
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
            opcode_logits_13: std::collections::BTreeMap::new(),
            effective_seed: spec.sampling.seed,
            ..ExoIsaTurnOutput::default()
        }
    }
}

impl WorkerTransport for SurgicalMockWorker {
    fn provenance(&self) -> portia_compiler::model_identity::RuntimeProvenance {
        self.provenance.clone()
    }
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
        let existed = self.prefills_by_slot.contains_key(src_slot);
        if existed && src_slot != dst_slot {
            let seq_len = self.prefills_by_slot.get(src_slot).copied().unwrap_or(0);
            self.prefills_by_slot.insert(dst_slot.to_string(), seq_len);
            let spans = self.spans_by_slot.get(src_slot).cloned().unwrap_or_default();
            self.spans_by_slot.insert(dst_slot.to_string(), spans);
        }
        Ok(existed)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> RuntimeResult<ClonedKvSlotOutcome> {
        let existed = self.clone_kv_slot(src_slot, dst_slot)? || !reprefill_spans.is_empty();
        if !reprefill_spans.is_empty() {
            let seq_len: usize = reprefill_spans.iter().map(|s| s.token_ids.len()).sum();
            self.prefills_by_slot.insert(dst_slot.to_string(), seq_len);
            self.spans_by_slot
                .insert(dst_slot.to_string(), reprefill_spans.clone());
        }
        let seq_len = self.prefills_by_slot.get(dst_slot).copied().unwrap_or(0);
        let spans = self.spans_by_slot.get(dst_slot).cloned().unwrap_or_default();
        let prefix_sha256 =
            existed.then(|| portia_exo::compute_spans_prefix_sha256(&spans, seq_len));
        Ok(ClonedKvSlotOutcome {
            src_kv_slot: src_slot.to_string(),
            dst_kv_slot: dst_slot.to_string(),
            existed,
            reprefilled: dst_role_bank.is_some() && !reprefill_spans.is_empty(),
            seq_len,
            prefix_sha256,
        })
    }

    fn drop_kv_slot(&mut self, slot_id: &str) -> RuntimeResult<bool> {
        self.slot_events.push(format!("drop:{slot_id}"));
        self.prefills_by_slot.remove(slot_id);
        self.spans_by_slot.remove(slot_id);
        self.snapshots_by_slot.remove(slot_id);
        Ok(true)
    }

    fn reset_session(&mut self) -> RuntimeResult<()> {
        self.slot_events.push(format!("reset:{}", self.active_slot));
        self.prefills_by_slot.insert(self.active_slot.clone(), 0);
        self.spans_by_slot.insert(self.active_slot.clone(), Vec::new());
        self.snapshots_by_slot.remove(&self.active_slot);
        Ok(())
    }

    fn reset_task_state(&mut self) -> RuntimeResult<()> {
        Ok(())
    }

    fn prefill(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<PrefillOutcome> {
        let toks = Self::tokenize_tml_v0_wire(chunk.as_str());
        let entry = self.prefills_by_slot.entry(self.active_slot.clone()).or_insert(0);
        if matches!(kv_disposition, KvPrefillDisposition::ResetSessionKv) {
            *entry = 0;
            self.spans_by_slot.insert(self.active_slot.clone(), Vec::new());
        }
        *entry += toks.len();
        self.spans_by_slot
            .entry(self.active_slot.clone())
            .or_default()
            .push(ReplaySuffixSpan {
                bank,
                pen,
                token_ids: toks.clone(),
            });
        Ok(PrefillOutcome {
            token_ids: toks,
            ..PrefillOutcome::default()
        })
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> RuntimeResult<()> {
        let count: usize = batches.iter().map(Vec::len).sum();
        let entry = self.prefills_by_slot.entry(self.active_slot.clone()).or_insert(0);
        if matches!(kv_disposition, KvPrefillDisposition::ResetSessionKv) {
            *entry = 0;
            self.spans_by_slot.insert(self.active_slot.clone(), Vec::new());
        }
        *entry += count;
        let slot_spans = self.spans_by_slot.entry(self.active_slot.clone()).or_default();
        for batch in batches {
            if !batch.is_empty() {
                slot_spans.push(ReplaySuffixSpan {
                    bank,
                    pen,
                    token_ids: batch.clone(),
                });
            }
        }
        Ok(())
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
        let call_idx = self.generate_turn_calls;
        self.generate_turn_calls += 1;
        if self.fail_on_generate_turn_call == Some(call_idx) {
            return Err(portia_runtime::RuntimeError::WorkerFatal(
                portia_runtime::WorkerFatalError::RemoteWorkerError {
                    message: format!("simulated worker failure on turn call {call_idx}"),
                },
            ));
        }
        let slot_key = spec
            .kv_slot
            .as_ref()
            .map_or_else(|| self.active_slot.clone(), |s| s.as_str().to_string());
        let observed_spans = self.spans_by_slot.get(&slot_key).cloned().unwrap_or_default();
        self.observed_turn_specs.push((spec.clone(), observed_spans));
        if let Some(ref pre_snap) = spec.save_pre_turn_snapshot {
            let cur_spans = self.spans_by_slot.get(&slot_key).cloned().unwrap_or_default();
            self.snapshots_by_slot
                .entry(slot_key.clone())
                .or_default()
                .insert(pre_snap.clone(), cur_spans);
        }
        let (planned, resolved_origin) = match &spec.turn_actuation {
            None => (
                self.turns.pop_front().expect("queued mock turn"),
                portia_core::exo::ExoTurnOrigin::Stock,
            ),
            Some(portia_core::exo::ExoTurnActuationWire::SeededThink(seeded)) => {
                let mut cont = self
                    .turns
                    .pop_front()
                    .expect("queued mock continuation turn for SeededThink");
                cont.thinking_md = format!("{}{}", seeded.stem_markdown.as_str(), cont.thinking_md);
                (cont, portia_core::exo::ExoTurnOrigin::SeededThink)
            }
            Some(portia_core::exo::ExoTurnActuationWire::GuidedReplay(guided)) => (
                PlannedTurn {
                    channel: guided.channel,
                    thinking_md: guided.orient_thinking_md.clone(),
                    raw_payload: guided.raw_payload.clone(),
                    v41_cos: 0.14,
                    clause_masses: vec![0.52, 0.48],
                },
                portia_core::exo::ExoTurnOrigin::GuidedReplay,
            ),
        };
        let streamed_aid = match spec.states_safetensors_out.as_deref() {
            Some(st_path) if !spec.capture_anchor_kinds.is_empty() => {
                use portia_compiler_inkling::d1_bundle::states_io::write_states_safetensors_atomic;
                use portia_compiler_inkling::{resolve_d1_bundle_read_paths, D1StatesTensors};
                let d = 64usize;
                let n_kinds = spec.capture_anchor_kinds.len();
                let bdir = st_path.parent().unwrap_or_else(|| Path::new("."));
                let read_st = resolve_d1_bundle_read_paths(bdir).states_safetensors;
                let existing_st = if st_path.is_file()
                    && std::fs::metadata(st_path).is_ok_and(|m| m.len() > 0)
                {
                    Some(st_path.to_path_buf())
                } else if read_st.is_file()
                    && std::fs::metadata(&read_st).is_ok_and(|m| m.len() > 0)
                {
                    Some(read_st)
                } else {
                    None
                };
                // B2: Mirror the real Inkling worker's default 48-visit expansion when `spec.capture_sites`
                // is empty so every flight session exercises the 48-visit vault geometry!
                let default_48: Vec<i16> = (0_i16..48).collect();
                let build_rows = |visits: &[i16]| -> (Vec<f32>, Vec<f32>) {
                    let n_s = visits.len();
                    let mut mlp_add = Vec::with_capacity(n_kinds * n_s * d);
                    let mut res_add = Vec::with_capacity(n_kinds * n_s * d);
                    for k_i in 0..n_kinds {
                        for s_i in 0..n_s {
                            for c in 0..d {
                                let v = planned.v41_cos
                                    + ((k_i * 7 + s_i * 3 + c) as f32) * 0.005;
                                mlp_add.push(v);
                                res_add.push(-v);
                            }
                        }
                    }
                    (mlp_add, res_add)
                };
                let (base_aid, next_states) = if let Some(ref ex_p) = existing_st {
                    let mut prev =
                        D1StatesTensors::read_from_safetensors_path(ex_p).expect("read prev st");
                    if prev.site_visits.is_empty() {
                        let (mlp_add, res_add) = build_rows(&default_48);
                        (
                            0_i64,
                            D1StatesTensors::from_f32_slices(
                                default_48,
                                n_kinds,
                                d,
                                &mlp_add,
                                &res_add,
                                None,
                            )
                            .expect("init st"),
                        )
                    } else {
                        let base = prev.n_anchors as i64;
                        let visits = prev.site_visits.clone();
                        let (mlp_add, res_add) = build_rows(&visits);
                        let appended_st = D1StatesTensors::from_f32_slices(
                            visits,
                            n_kinds,
                            d,
                            &mlp_add,
                            &res_add,
                            None,
                        )
                        .expect("append st");
                        prev.mlp_in_bf16.extend(appended_st.mlp_in_bf16);
                        prev.resid_post_bf16.extend(appended_st.resid_post_bf16);
                        prev.n_anchors += n_kinds;
                        (base, prev)
                    }
                } else {
                    let (mlp_add, res_add) = build_rows(&default_48);
                    (
                        0_i64,
                        D1StatesTensors::from_f32_slices(
                            default_48,
                            n_kinds,
                            d,
                            &mlp_add,
                            &res_add,
                            None,
                        )
                        .expect("first st"),
                    )
                };
                write_states_safetensors_atomic(&next_states, st_path).expect("stream states");
                Some(base_aid)
            }
            _ => None,
        };
        let mut out = Self::build_turn_output(
            &spec,
            planned.channel,
            planned.thinking_md,
            planned.raw_payload,
            planned.v41_cos,
            planned.clause_masses,
            streamed_aid,
        );
        out.turn_origin = resolved_origin;
        if !self.next_opcode_logits_13.is_empty() {
            out.opcode_logits_13 = std::mem::take(&mut self.next_opcode_logits_13);
        }
        *self
            .prefills_by_slot
            .entry(slot_key.clone())
            .or_insert(0) += out.seq_len_after;
        self.spans_by_slot
            .entry(slot_key)
            .or_default()
            .extend(portia_exo::pen_spans_to_replay_spans(&out.spans));
        Ok(out)
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        if self.fail_next_replay_from_snapshot {
            self.fail_next_replay_from_snapshot = false;
            return Err(portia_runtime::RuntimeError::WorkerFatal(
                portia_runtime::WorkerFatalError::RemoteWorkerError {
                    message: "snapshot_evicted_or_prefix_diverged: simulated evicted snapshot"
                        .to_string(),
                },
            ));
        }
        let suffix_len: usize = suffix_spans.iter().map(|s| s.token_ids.len()).sum();
        let mut rewound = self
            .snapshots_by_slot
            .get(&self.active_slot)
            .and_then(|m| m.get(&snapshot_id))
            .cloned()
            .unwrap_or_else(|| {
                let cur = self
                    .spans_by_slot
                    .get(&self.active_slot)
                    .cloned()
                    .unwrap_or_default();
                Self::truncate_spans_to_tokens(&cur, prefix_unchanged_tokens)
            });
        rewound.extend(suffix_spans);
        let seq_after: usize = rewound.iter().map(|s| s.token_ids.len()).sum();
        self.prefills_by_slot
            .insert(self.active_slot.clone(), seq_after);
        if let Some(post_snap) = save_post_replay_snapshot {
            self.snapshots_by_slot
                .entry(self.active_slot.clone())
                .or_default()
                .insert(post_snap, rewound.clone());
        }
        self.spans_by_slot.insert(self.active_slot.clone(), rewound);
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
        use portia_core::relay::protocol::inkling_exo_isa::{
            compute_lane_basis_sha256, ExoCursorSiteCapture, ExoDeflatedTurnInterventionSpec,
        };
        request.validate()?;
        let basis_rows: Vec<Vec<f32>> = (0..request.k_siblings)
            .map(|i| {
                let mut row = vec![0.0_f32; 64];
                row[i % 64] = 1.0;
                row
            })
            .collect();
        if let Some(ref out_path) = request.basis_safetensors_out {
            let tmp = tempfile::tempdir().expect("tmp basis");
            let (_sha, written) =
                persist_deflation_basis_safetensors(tmp.path(), &basis_rows).expect("write basis");
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).expect("mkdir basis parent");
            }
            std::fs::copy(&written, out_path).expect("copy basis");
        }
        let base_tokens: Vec<u32> = request
            .baseline_turn_spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();
        let seed_base = request.seed_base.or(request.base_turn.sampling.seed).unwrap_or(0);
        let mut needed_base_offsets = std::collections::BTreeSet::new();
        let siblings: Vec<ExoIsaTurnOutput> = self
            .planned_siblings
            .iter()
            .take(request.k_siblings)
            .cloned()
            .enumerate()
            .map(|(idx, (ch, think, payload))| {
                let mut out = Self::build_turn_output(
                    &request.base_turn,
                    ch,
                    think,
                    payload,
                    0.12 + (idx as f32) * 0.05,
                    vec![0.42, 0.39],
                    Some(idx as i64),
                );
                let eff_seed = seed_base.wrapping_add(idx as u64);
                out.discovery_arm = Some(request.arm);
                out.effective_seed = Some(eff_seed);
                out.deflated_intervention = Some(ExoDeflatedTurnInterventionSpec {
                    arm: request.arm,
                    lane_index: idx,
                    effective_seed: eff_seed,
                    gamma: request.gamma,
                    active_token_windows: vec![(0, request.stem_tokens)],
                    lane_basis_vectors: basis_rows[..idx].to_vec(),
                    lane_basis_sha256: compute_lane_basis_sha256(&basis_rows[..idx]),
                    whitener_spec: request.whitener_spec.clone(),
                });
                if !base_tokens.is_empty() {
                    let sib_toks: Vec<u32> = out
                        .spans
                        .iter()
                        .flat_map(|s| s.token_ids.iter().copied())
                        .collect();
                    if let Some(kd) = portia_exo_lab::compute_k_div_first_diff(&base_tokens, &sib_toks)
                    {
                        if kd < base_tokens.len() && kd < sib_toks.len() {
                            needed_base_offsets.insert(kd);
                            out.k_div_post_cursor = Some(ExoCursorSiteCapture {
                                turn_token_offset: kd,
                                token_id: sib_toks[kd],
                                captured_sites: Self::build_sites_map(
                                    &request.base_turn.capture_sites,
                                    0.25 + (idx as f64) * 0.1,
                                ),
                            });
                            if kd > 0 {
                                needed_base_offsets.insert(kd - 1);
                                out.k_div_pre_cursor = Some(ExoCursorSiteCapture {
                                    turn_token_offset: kd - 1,
                                    token_id: sib_toks[kd - 1],
                                    captured_sites: Self::build_sites_map(
                                        &request.base_turn.capture_sites,
                                        -0.15 + (idx as f64) * 0.1,
                                    ),
                                });
                            }
                        }
                    }
                }
                out
            })
            .collect();
        let baseline_k_div_cursors: Vec<ExoCursorSiteCapture> = needed_base_offsets
            .into_iter()
            .map(|off| ExoCursorSiteCapture {
                turn_token_offset: off,
                token_id: base_tokens[off],
                captured_sites: Self::build_sites_map(
                    &request.base_turn.capture_sites,
                    -0.35 - (off as f64) * 0.005,
                ),
            })
            .collect();
        let k = siblings.len();
        Ok(ExoDeflatedSiblingsReply {
            discovery_arm: request.arm,
            siblings,
            stem_token_counts: vec![32; k],
            basis_rank: k,
            shared_prefix_seq_len: 32,
            max_pairwise_whitened_abs_cos: 0.03,
            basis_safetensors_path: request.basis_safetensors_out,
            basis_vectors: Vec::new(),
            basis_blob_sha256: None,
            baseline_k_div_cursors,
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

    let disposable_repo = portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo)
        .expect("disposable repo");
    let reset_rev =
        reset_local_git_workspace_to_base_rev(&disposable_repo, &base_rev).expect("reset without -x");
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
    #[cfg(unix)]
    std::os::unix::fs::symlink("src/calc.txt", ws.join("calc_link.txt"))
        .expect("create relative symlink");
    std::fs::write(
        ws.join("test.sh"),
        "#!/bin/sh\ngrep -qx '42' src/calc.txt\n",
    )
    .expect("write test.sh");
    run_git(&ws, &["init", "-q"]);
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "initial passing commit"]);
    let base_rev = run_git(&ws, &["rev-parse", "HEAD"]);

    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &ws).expect("disposable ws"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init colocated JjSandbox");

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
        base_git_rev: GitCommitSha::try_new(&base_rev).expect("valid GitCommitSha"),
        test_cmd: Some("sh test.sh".to_string()),
    };
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let mut session = FlightSession::boot(
        &run_dir,
        "s1",
        target,
        "Keep src/calc.txt equal to 42 and verify.",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::AutoDefaultForModel,
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(20261124),
        profile,
        true,
        None,
        &mut worker,
        sandbox,
        bpe_enc,
    )
    .await
    .expect("boot FlightSession");

    assert!(render_flight_ekg(&session.state, None, None, None).is_err());
    assert!(!run_dir.join("bundle/anchors.parquet").exists());

    // 1. Step until anomaly breakpoint trips warm:
    let pause = session
        .step_until_pause(&mut worker, None)
        .await
        .expect("step_until_pause");
    assert!(
        matches!(
            pause,
            FlightPauseReason::ClauseAttnDrop { global_step, .. } if global_step == GlobalStep::new(1)
        ),
        "expected ClauseAttnDrop at global_step=1, got {pause:?}"
    );
    assert_eq!(session.state.turn_records.len(), 2);
    assert_eq!(session.state.turn_checkpoints.len(), 2);
    for (idx, ckpt) in session.state.turn_checkpoints.iter().enumerate() {
        assert_eq!(ckpt.global_step, GlobalStep::new(idx as u32));
        assert!(
            ckpt.pre_turn_episode_state.is_some(),
            "checkpoint {idx} MUST persist pre_turn_episode_state"
        );
        assert!(
            !ckpt.emitted_tokens.is_empty(),
            "checkpoint {idx} MUST persist emitted_tokens"
        );
    }
    assert!(run_dir.join("flight_state.json").is_file());
    assert!(run_dir.join("turns_stream.jsonl").is_file());
    assert!(run_dir.join("bundle/anchors.parquet").is_file());
    assert!(run_dir.join("bundle/states.safetensors").is_file());

    // 2. `< 180`-token status & single-turn zoom cards (including pure-Rust top-5 competing 13-opcode coda logits):
    let status_card = render_flight_status_card(&session.state);
    assert!(approx_tokens(&status_card) <= MAX_FLIGHT_CARD_TOKENS);
    assert!(status_card.contains("clause_drop@s1"));

    let sel_t1: FlightTurnSelector = "t1".parse().expect("parse t1");
    let sel_actor_t1: FlightTurnSelector = "root:t1".parse().expect("parse root:t1");
    assert_eq!(
        resolve_flight_turn_selector(&session.state, &sel_t1)
            .expect("resolve t1")
            .global_step,
        resolve_flight_turn_selector(&session.state, &sel_actor_t1)
            .expect("resolve root:t1")
            .global_step
    );
    let turn_card =
        render_flight_turn_zoom_card(&session.state, &sel_t1).expect("turn zoom card");
    assert!(approx_tokens(&turn_card) <= MAX_FLIGHT_CARD_TOKENS);
    assert!(
        turn_card.contains("top5_opcode_coda_logits=["),
        "turn zoom card must display top-5 competing 13-opcode coda logits: {turn_card}"
    );

    // v1 checkpoints could contain fabricated hex IDs. The corresponding raw
    // telemetry can still be inspected, even when unusable for a workspace restore.
    let history_dir = tmp.path().join("historical");
    std::fs::create_dir(&history_dir).unwrap();
    let mut historical = serde_json::to_value(&session.state).unwrap();
    let last = historical["turn_records"].as_array().unwrap().len() - 1;
    historical["turn_records"][last]["pre_turn_jj_op_id"] = "legacy:bad op".into();
    historical["turn_records"][last]["jj_op_id"] = serde_json::Value::Null;
    historical["turn_records"][last]
        .as_object_mut()
        .unwrap()
        .remove("jj_commit_id");
    historical["turn_checkpoints"][last]["pre_turn_jj_op_id"] = "0".into();
    historical["turn_checkpoints"][last]["post_turn_jj_op_id"] = serde_json::Value::Null;
    historical["turn_checkpoints"][last]["post_turn_jj_commit_id"] = "0000000".into();
    std::fs::write(
        history_dir.join("flight_state.json"),
        serde_json::to_vec(&historical).unwrap(),
    )
    .unwrap();
    let mut historical = portia_exo_lab::FlightSessionState::load(&history_dir).unwrap();
    let checkpoint = serde_json::to_value(&historical.turn_checkpoints[last]).unwrap();
    assert_eq!(
        checkpoint["pre_turn_jj_op_id"]["invalid_raw"],
        "legacy:bad op"
    );
    assert!(checkpoint["post_turn_jj_op_id"].is_null());
    assert_eq!(
        checkpoint["post_turn_jj_commit_id"]["invalid_raw"],
        "0000000"
    );
    assert!(render_flight_status_card(&historical).contains("[missing]"));
    assert!(render_flight_turn_zoom_card(&historical, &sel_t1)
        .unwrap()
        .contains("[invalid]->[missing]"));
    let child_dir = history_dir.join("must-not-exist");
    let error = fork_flight_branch_at_turn::<SurgicalMockWorker>(
        &mut historical,
        &sel_t1,
        Some("invalid"),
        Some(&child_dir),
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, portia_exo_lab::GymError::UnusableRewindCoordinate { raw: Some(raw), .. } if raw == "legacy:bad op")
    );
    assert!(historical.branches.is_empty());
    assert!(!child_dir.exists());

    // 3. Render `flight_ekg.png` from live D1 bundle:
    let ekg_png = render_flight_ekg(&session.state, None, None, None).expect("render flight_ekg.png");
    let ekg_bytes = std::fs::read(&ekg_png).expect("read flight_ekg.png");
    assert!(ekg_bytes.starts_with(&PNG_MAGIC), "flight_ekg.png must be a valid PNG");

    // 4. Non-destructive `fork --at t1`:
    let fork_started = std::time::Instant::now();
    let fork_rec = fork_flight_branch_at_turn(
        &mut session.state,
        &sel_t1,
        Some("alt-clean"),
        None,
        Some(&mut worker),
    )
    .await
    .expect("fork_flight_branch_at_turn");
    assert!(
        fork_started.elapsed().as_millis() < 2_000,
        "fork_flight_branch_at_turn must complete rapidly"
    );
    assert_eq!(
        serde_json::to_value(&fork_rec.restored_jj_op_id).unwrap(),
        session.state.turn_records[1].pre_turn_jj_op_id.as_str()
    );
    assert_eq!(fork_rec.forked_at_turn, GlobalStep::new(1));
    assert!(fork_rec.branch_run_dir.join("flight_state.json").is_file());
    let forked_ws = fork_rec.branch_run_dir.join("workspace");
    assert_eq!(
        std::fs::read_to_string(forked_ws.join("src/calc.txt"))
            .expect("read forked pre-t1 calc.txt"),
        "42\n",
        "fork_flight_branch_at_turn must restore pre_turn_jj_op_id in child workspace"
    );
    #[cfg(unix)]
    assert!(
        std::fs::symlink_metadata(forked_ws.join("calc_link.txt"))
            .expect("forked symlink metadata")
            .file_type()
            .is_symlink(),
        "fork_flight_branch_at_turn must preserve workspace symlinks without `cp -a`"
    );
    let expected_parent_root_slot = session.state.root_kv_slot().as_str().to_owned();
    assert!(!session.state.kv_slot_prefix.contains('_'));
    assert!(
        worker
            .cloned_slots
            .iter()
            .any(|(src, dst)| src == &expected_parent_root_slot && dst == &fork_rec.child_kv_slot),
        "fork must clone parent root_kv_slot into child_kv_slot"
    );

    // 5. `deflate --at bisect --k 4` against workspace `sh test.sh` (`0` held-out test.patch peeking!)
    //    appending measured `k_div_pre_cursor` + `k_div` contrast rows into BOTH `--vault-dir` AND
    //    the default 48-visit flight vault (`B2` + `B3`):
    let pre_deflate_root_slot_toks = worker
        .prefills_by_slot
        .get(&expected_parent_root_slot)
        .copied()
        .unwrap_or(0);
    let vault_dir = tmp.path().join("phenomenon_vault");
    let deflate_rec = deflate_flight_at_turn_or_bisect(
        &mut session.state,
        session.scheduler.sandbox_mut(),
        &mut worker,
        &DeflateSelector::MilestoneBisect,
        4,
        Some("sh test.sh"),
        Some(&vault_dir),
        Some("mech:copy_head_overwrite"),
        None,
    )
    .await
    .expect("deflate --at bisect --k 4");
    assert_eq!(
        deflate_rec.target_turn,
        GlobalStep::new(1),
        "`--at bisect` must isolate turn 1 where `sh test.sh` flipped from pass -> fail"
    );
    assert!(matches!(
        deflate_rec.resolution,
        DeflateTurnResolution::BisectedFirstFailure { step, .. } if step == GlobalStep::new(1)
    ));
    assert!(deflate_rec.bisected_hops.unwrap_or(0) >= 1);
    assert_eq!(deflate_rec.mining.siblings.len(), 4);
    assert!(
        deflate_rec.mining.best_k_div.is_some(),
        "passing vs failing siblings must yield exact `k_div = first_diff(Pass, Fail)`"
    );
    assert!(deflate_rec.vault_anchors_parquet.is_file());

    // 6. `xray --at t1`: verify `[witness]` `--include-gate1` fails closed on an unpatched stock
    //    flight without a compiled cartridge manifest, while `[control]` stock X-ray (`Cards 1..4`)
    //    verifies `P3 §1.3` reset-clean `cap_slot` (`0` `L..2L` duplication!) and renders 4 `.png` plates:
    let gate1_err = xray_flight_at_turn(
        &session.state,
        None::<&mut SurgicalMockWorker>,
        &sel_t1,
        None,
        true,
        Some(&tmp.path().join("xray_gate1_unpatched")),
        &Default::default(),
    )
    .expect_err("xray --include-gate1 without a mounted cartridge manifest must fail closed");
    assert!(
        gate1_err.to_string().contains("cartridge_manifest"),
        "expected missing cartridge_manifest error, got {gate1_err}"
    );

    let xray_rec = xray_flight_at_turn(
        &session.state,
        Some(&mut worker),
        &sel_t1,
        None,
        false,
        None,
        &Default::default(),
    )
    .expect("xray_flight_at_turn");
    assert_eq!(
        xray_rec.cards.len(),
        4,
        "stock flight xray without --include-gate1 must render Cards 1..4"
    );
    for card_path in &xray_rec.cards {
        let bytes = std::fs::read(card_path).expect("read rendered card png");
        assert!(bytes.starts_with(&PNG_MAGIC), "{} must be valid PNG", card_path.display());
    }
    let expected_cap_slot = format!("{}_xray_cap_t1", session.state.kv_slot_prefix);
    assert!(
        worker
            .slot_events
            .windows(2)
            .any(|w| w[0] == format!("select:{expected_cap_slot}")
                && w[1] == format!("reset:{expected_cap_slot}")),
        "P3 §1.3: xray_flight_at_turn MUST select an isolated capture slot and reset_session() before prefilling 0..L_pre, got {:?}",
        worker.slot_events
    );
    assert_eq!(worker.sidecar_captures.len(), 1);
    let (cap_slot_name, cap_prefix_toks, cap_turn_toks) = &worker.sidecar_captures[0];
    assert_eq!(cap_slot_name, &expected_cap_slot);
    assert!(*cap_prefix_toks > 0 && *cap_turn_toks > 0);
    assert!(
        *cap_prefix_toks < pre_deflate_root_slot_toks,
        "clean capture slot must hold strictly 1x `0..L_pre` ({cap_prefix_toks}) < full 2-turn root slot ({pre_deflate_root_slot_toks}), never duplicated `[Episode]+[Episode]`"
    );

    // Exercise default 48-visit flight vault `deflate` (`vault_dir_override == None`, `B2` & Acceptance 1):
    let default_vault_deflate = deflate_flight_at_turn_or_bisect(
        &mut session.state,
        session.scheduler.sandbox_mut(),
        &mut worker,
        &DeflateSelector::ExplicitTurn(sel_t1.clone()),
        4,
        Some("sh test.sh"),
        None,
        Some("mech:copy_head_overwrite"),
        None,
    )
    .await
    .expect("deflate --at t1 into default 48-visit flight vault");
    assert_eq!(default_vault_deflate.mining.siblings.len(), 4);

    // Restore `src/calc.txt` to `"42\n"` in working copy so `stop --verify` records local
    // `verifier_receipt.verdict == Passed` while keeping D1 `h0_pass == None` (`B3`!):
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
    let tape = forensic.root_tape().expect("recorded root tape");
    let packet = serde_json::to_value(&forensic).expect("serialize packet");
    assert!(packet.get("root_replay_tape").is_none());
    assert!(packet.get("replay_tape").is_none());
    for legacy_field in ["root_replay_tape", "replay_tape"] {
        let mut legacy = packet.clone();
        legacy.as_object_mut().unwrap().remove("episode_replay_tapes");
        legacy[legacy_field] = serde_json::to_value(tape).unwrap();
        let normalized: portia_exo_lab::GymEpisodeForensicPacket = serde_json::from_value(legacy).unwrap();
        assert_eq!(normalized.root_tape(), Some(tape));
        assert!(serde_json::to_value(normalized).unwrap().get("episode_replay_tapes").is_some());
    }
    assert_eq!(
        forensic
            .verifier_receipt
            .as_ref()
            .map(|r| r.verdict),
        Some(GymVerifierVerdict::Passed)
    );
    assert!(report_json.is_file());

    // Verify `bundle_io.validate_unified_bundle`, 48-visit geometry + `k_div_pre_cursor`/`k_div`
    // cursor alignment (`B2`), AND honest `h0_pass == None` on local flight/siblings (`B3`) via Python:
    let py_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let scripts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let py_check = r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import pyarrow.parquet as pq
from safetensors.torch import load_file
from inkling_lab.bundle_io import validate_unified_bundle

flight_bundle = Path(sys.argv[2])
vault_bundle = Path(sys.argv[3])
validate_unified_bundle(flight_bundle)
validate_unified_bundle(vault_bundle)

f_st = load_file(str(flight_bundle / "states.safetensors"))
assert list(f_st["site_visits"].tolist()) == list(range(48)), f_st["site_visits"].tolist()

f_tbl = pq.read_table(flight_bundle / "anchors.parquet")
assert all(v is None for v in f_tbl.column("h0_pass").to_pylist()), f_tbl.column("h0_pass").to_pylist()
f_roles = f_tbl.column("trajectory_role").to_pylist()
f_kinds = f_tbl.column("anchor_kind").to_pylist()
f_pids = f_tbl.column("parent_anchor_id").to_pylist()
assert f_roles[:2] == ["primary", "primary"], f_roles[:2]
assert "cf_baseline" in f_roles and "cf_sibling:0" in f_roles, f_roles
assert "k_div_pre_cursor" in f_kinds and "k_div" in f_kinds, f_kinds
# First counterfactual baseline chain in existing flight vault must bind to Turn-1 anchor_id == 1 (B2):
first_base_idx = f_roles.index("cf_baseline")
assert f_pids[first_base_idx] == 1, f_pids

v_tbl = pq.read_table(vault_bundle / "anchors.parquet")
v_kinds = v_tbl.column("anchor_kind").to_pylist()
v_roles = v_tbl.column("trajectory_role").to_pylist()
assert "k_div_pre_cursor" in v_kinds and "k_div" in v_kinds, v_kinds
assert "cf_baseline" in v_roles, v_roles
for s_i in range(4):
    assert f"cf_sibling:{s_i}" in v_roles, v_roles
assert all(v is None for v in v_tbl.column("h0_pass").to_pylist()), v_tbl.column("h0_pass").to_pylist()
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

const INKLING_RESUME_CARTRIDGE: &str =
    r#"{"model_id":"thinkingmachines/Inkling-2-Mini","base_intermediate_size":128,"widened_slots":1,"banks":{}}"#;

fn bind_completed_gym_arms(base: &GymRunConfig, spec: &GymPatchEvalSpec) {
    for arm in &spec.arms {
        let cfg = portia_exo_lab::derive_patch_eval_arm_config(
            base,
            arm,
            spec.model.as_deref().unwrap_or(&base.model),
            spec.suite.as_ref().unwrap_or(&base.suite),
            spec.manifest_json.as_deref().or(base.manifest_json.as_deref()),
        )
        .unwrap();
        let binding = portia_exo_lab::PatchEvalArmBinding::from_config(&cfg, Some(&arm.name)).unwrap();
        let path = cfg.out_json.unwrap().with_file_name(portia_exo_lab::PATCH_EVAL_ARM_BINDING_FILENAME);
        std::fs::write(path, serde_json::to_vec(&binding).unwrap()).unwrap();
    }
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
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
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
                wire_profile: None,
                name: "stock".to_string(),
                arm: D1ExperimentArm::Stock,
                cartridge: None,
            },
            GymPatchEvalArmSpec {
                wire_profile: Some(portia_core::exo::ExoWireProfile::NativeSympathetic),
                name: "sham-custom-stem".to_string(),
                arm: D1ExperimentArm::Sham,
                cartridge: Some(tmp.path().join("arbitrary_cartridge_filename.json")),
            },
            GymPatchEvalArmSpec {
                wire_profile: None,
                name: "patch-custom-stem".to_string(),
                arm: D1ExperimentArm::Patch,
                cartridge: Some(tmp.path().join("another_arbitrary_stem.json")),
            },
        ],
    };
    for arm in &spec.arms {
        if let Some(path) = &arm.cartridge {
            std::fs::write(path, INKLING_RESUME_CARTRIDGE).unwrap();
        }
    }
    let spec_path = tmp.path().join("ab_spec.json");
    std::fs::write(
        &spec_path,
        serde_json::to_string_pretty(&spec).expect("spec json"),
    )
    .expect("write spec");

    // Verify `GymPatchEvalSpec` roundtrip + explicit `arm: D1ExperimentArm` propagation + isolated `<parent>/arms/<slug>/` layout:
    let out_cmp = tmp.path().join("cmp.json");
    for arm_name in ["stock", "sham-custom-stem", "patch-custom-stem"] {
        let arm_dir = tmp.path().join("arms").join(arm_name);
        std::fs::create_dir_all(&arm_dir).expect("mkdir arm_dir");
        let arm_ledger = arm_dir.join("report.json.episodes.jsonl");
        let arm_patch = arm_dir
            .join("gym_patches")
            .join("bandit-incremental-cache-control")
            .join("model.patch");
        let arm_replay = arm_dir
            .join("gym_patches")
            .join("bandit-incremental-cache-control")
            .join("vcs_replay.jj.tar.gz");
        std::fs::create_dir_all(arm_patch.parent().expect("patch parent")).expect("mkdir patches");
        std::fs::write(&arm_patch, format!("diff -- {arm_name}\n")).expect("write arm patch");
        std::fs::write(&arm_replay, format!("replay-{arm_name}")).expect("write arm replay");

        let is_patch = arm_name == "patch-custom-stem";
        let pkt = portia_exo_lab::build_gym_forensic_packet(
            "bandit-incremental-cache-control",
            3,
            portia_exo::ExoEpistemicState::default(),
            portia_exo_lab::FinalizedPatchReceipt {
                task_id: "bandit-incremental-cache-control".to_string(),
                container_id: "cid-1".to_string(),
                patch_path: arm_patch,
                patch_bytes: 12,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: Some(arm_replay),
                jj_replay_archive_warning: None,
            },
            Some(portia_exo_lab::GymVerifierReceipt {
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
        let ledger_rec = portia_exo_lab::GymEpisodeLedgerRecord::Completed {
            task_id: "bandit-incremental-cache-control".to_string(),
            episode: Box::new(pkt),
        };
        let completed_line = serde_json::to_string(&ledger_rec).expect("serialize ledger rec");
        std::fs::write(&arm_ledger, format!("{completed_line}\n")).expect("write arm ledger");
    }

    let base_cfg = GymRunConfig {
        manifest_json: Some(manifest_path.clone()),
        resume: true,
        out_json: Some(out_cmp.clone()),
        turns_stream_jsonl: Some(tmp.path().join("turns_stream.jsonl")),
        sqlite_trace_db: Some(tmp.path().join("trace.sqlite")),
        failures_jsonl: Some(tmp.path().join("failures.jsonl")),
        capture_bundle_dir: Some(tmp.path().join("bundle")),
        patch_eval_spec: Some(spec_path.clone()),
        ..GymRunConfig::default()
    };
    let unbound = run_gym_patch_eval_spec(&spec_path, &base_cfg);
    assert!(unbound.is_err(), "nonempty arm ledger requires an existing binding");
    assert!(!tmp.path().join("arms/stock/arm_run_binding.json").exists());
    assert!(!out_cmp.exists());
    bind_completed_gym_arms(&base_cfg, &spec);
    let cmp_val = run_gym_patch_eval_spec(&spec_path, &base_cfg).expect("run_gym_patch_eval_spec");
    assert_eq!(cmp_val["arms"].as_array().map(Vec::len), Some(3));
    assert_eq!(cmp_val["arms"][0]["arm"], "stock");
    assert_eq!(cmp_val["arms"][0]["pass_rate"], 0.0);
    assert_eq!(cmp_val["arms"][1]["arm"], "sham-custom-stem");
    assert_eq!(cmp_val["arms"][1]["canonical_bundle_arm"], "sham");
    assert_eq!(cmp_val["arms"][2]["arm"], "patch-custom-stem");
    assert_eq!(cmp_val["arms"][2]["canonical_bundle_arm"], "patch");
    assert_eq!(cmp_val["arms"][2]["pass_rate"], 1.0);
    assert_eq!(cmp_val["arms"][2]["delta_vs_stock"], 1.0);
    let original_comparison = std::fs::read(&out_cmp).unwrap();
    let changed_seed = GymRunConfig { seed: base_cfg.seed + 1, ..base_cfg.clone() };
    assert!(run_gym_patch_eval_spec(&spec_path, &changed_seed).is_err());
    assert_eq!(original_comparison, std::fs::read(&out_cmp).unwrap());

    // Verify every arm's `report.json`, `model.patch`, `vcs_replay.jj.tar.gz`, and optional
    // trace/bundle paths remain distinct and un-clobbered across arms (`P1-4`):
    let mut distinct_out_jsons = std::collections::BTreeSet::new();
    let mut distinct_bundles = std::collections::BTreeSet::new();
    let mut distinct_turns_jsonl = std::collections::BTreeSet::new();
    let mut distinct_sqlite = std::collections::BTreeSet::new();
    let mut distinct_failures = std::collections::BTreeSet::new();
    for arm_spec in &spec.arms {
        let arm_cfg = portia_exo_lab::derive_patch_eval_arm_config(
            &base_cfg,
            arm_spec,
            "thinkingmachines/Inkling-2-Mini",
            &GymSuiteFilter::Canary5,
            Some(manifest_path.as_path()),
        )
        .expect("derive_patch_eval_arm_config");
        assert_eq!(arm_cfg.wire_profile, arm_spec.wire_profile.unwrap_or(base_cfg.wire_profile));
        let binding_path = arm_cfg.out_json.as_ref().unwrap().parent().unwrap()
            .join(portia_exo_lab::PATCH_EVAL_ARM_BINDING_FILENAME);
        let binding: portia_exo_lab::PatchEvalArmBinding =
            serde_json::from_slice(&std::fs::read(binding_path).unwrap()).unwrap();
        assert_eq!(binding.wire_profile, arm_cfg.wire_profile);
        assert_eq!(binding.effort, arm_cfg.effort);
        assert_eq!(binding.sampling, arm_cfg.sampling);
        let arm_report = arm_cfg.out_json.expect("arm out_json");
        assert!(arm_report.is_file(), "missing arm report {}", arm_report.display());
        let arm_patch_txt = std::fs::read_to_string(
            arm_report
                .parent()
                .expect("arm dir")
                .join("gym_patches/bandit-incremental-cache-control/model.patch"),
        )
        .expect("read distinct arm patch");
        assert_eq!(arm_patch_txt, format!("diff -- {}\n", arm_spec.name));
        let arm_replay_txt = std::fs::read_to_string(
            arm_report
                .parent()
                .expect("arm dir")
                .join("gym_patches/bandit-incremental-cache-control/vcs_replay.jj.tar.gz"),
        )
        .expect("read distinct arm replay");
        assert_eq!(arm_replay_txt, format!("replay-{}", arm_spec.name));

        assert!(distinct_out_jsons.insert(arm_report));
        assert!(distinct_bundles.insert(arm_cfg.capture_bundle_dir.expect("bundle")));
        assert!(distinct_turns_jsonl.insert(arm_cfg.turns_stream_jsonl.expect("turns")));
        assert!(distinct_sqlite.insert(arm_cfg.sqlite_trace_db.expect("sqlite")));
        assert!(distinct_failures.insert(arm_cfg.failures_jsonl.expect("failures")));
    }
}

#[test]
fn d1_bundle_bidirectional_rust_python_and_duckdb_trace_interop() {
    use portia_compiler_inkling::{
        append_or_upsert_d1_bundle, backfill_d1_h0_pass_parquet, load_hydrated_d1_bundle,
        read_d1_attn_spans_parquet, read_d1_expert_fires_parquet, write_d1_bundle,
        D1AnchorRecord, D1AppendBundleRequest, D1AttnSpanRecord, D1ExpertFireRecord,
        D1IncomingAnchor, D1RouteScoreDomain, D1StatesTensors,
    };
    use portia_core::{
        AnchorId, AnchorParent, D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, ExoAnchorKind,
        ExoRoleStance, ExpertIndex, LayerIndex, ProcessExitState, TokenId, TokenOffset,
        VisitStepIndex, WorkspaceMutationState,
    };
    use portia_exo_lab::{render_trace_subcommand, restore_jj_replay_archive, TraceSubcommand};

    let tmp = tempfile::tempdir().expect("tempdir");
    let rust_bdir = tmp.path().join("rust_bundle");
    let py_bdir = tmp.path().join("py_bundle");

    // ── (a) Rust write -> natural-key upsert + k_div append -> h0_pass backfill -> trace CLI + Python validate ──
    let provenance = portia_core::exo::lab_bridge::D1CaptureProvenance::new(
        portia_core::TmlReasoningEffort::HIGH,
        portia_core::ExoSamplingParams { seed: Some(71), ..Default::default() },
        portia_core::exo::lab_bridge::CaptureCartridgeSource::Stock,
    ).unwrap();
    let base_anchors = vec![
        D1AnchorRecord {
            anchor_id: AnchorId::new(0),
            parent_anchor_id: AnchorParent::Root,
            run_id: "run-interop-1".to_string(),
            task_id: "repo__task-interop".to_string(),
            arm: D1ExperimentArm::Stock,
            habitat: "swe".to_string(),
            actor_id: "root".to_string(),
            role_stance: ExoRoleStance::Coordinator,
            turn_seq: 0,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::TurnOpenThink),
            tok_idx: TokenOffset::new(8),
            channel: "rg".to_string(),
            process_exit: ProcessExitState::Exited(0),
            tree_mutation: WorkspaceMutationState::Unchanged,
            episode_verdict: EpisodeH0Verdict::Pending,
            bounced: false,
            kv_tokens: 96,
            orient_entropy_nats: Some(0.35),
            opcode_margin_logits: Some(2.75),
            v41_whitened_max_lag4_cos: Some(0.22),
            payload_preview: "rg parse_port".to_string(),
            obs_preview: "src/lib.rs:1".to_string(),
            actor_path: Some("root".to_string()),
            capture_provenance: Some(provenance.clone()),
            route_score_domain: Some(D1RouteScoreDomain::PostSigmoid128),
            emitted_token_id: None,
            phenomenon_tag: None,
            repo_slug: None,
            trajectory_role: portia_core::exo::TrajectoryRole::PrimaryEpisode,
        },
        D1AnchorRecord {
            anchor_id: AnchorId::new(1),
            parent_anchor_id: AnchorParent::ChildOf(AnchorId::new(0)),
            run_id: "run-interop-1".to_string(),
            task_id: "repo__task-interop".to_string(),
            arm: D1ExperimentArm::Patch,
            habitat: "swe".to_string(),
            actor_id: "root".to_string(),
            role_stance: ExoRoleStance::Implementer,
            turn_seq: 1,
            anchor_kind: D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
            tok_idx: TokenOffset::new(42),
            channel: "edit".to_string(),
            process_exit: ProcessExitState::NotSubprocess,
            tree_mutation: WorkspaceMutationState::Mutated,
            episode_verdict: EpisodeH0Verdict::Pending,
            bounced: false,
            kv_tokens: 224,
            orient_entropy_nats: Some(0.18),
            opcode_margin_logits: Some(4.125),
            v41_whitened_max_lag4_cos: Some(0.992),
            payload_preview: "edit src/lib.rs".to_string(),
            obs_preview: "applied 1 edit".to_string(),
            actor_path: Some("root".to_string()),
            capture_provenance: None,
            route_score_domain: Some(D1RouteScoreDomain::PostSigmoid128),
            emitted_token_id: None,
            phenomenon_tag: None,
            repo_slug: None,
            trajectory_role: portia_core::exo::TrajectoryRole::PrimaryEpisode,
        },
    ];

    let d = 8usize;
    let site_visits = vec![41_i16, 47_i16];
    let n_sites = site_visits.len();
    let mlp_f32: Vec<f32> = (0..(base_anchors.len() * n_sites * d))
        .map(|i| (i as f32) * 0.125 - 1.0)
        .collect();
    let res_f32: Vec<f32> = (0..(base_anchors.len() * n_sites * d))
        .map(|i| 2.0 - (i as f32) * 0.0625)
        .collect();
    let hf_f32: Vec<f32> = (0..(base_anchors.len() * d))
        .map(|i| (i as f32) * 0.25)
        .collect();
    let states = D1StatesTensors::from_f32_slices(
        site_visits,
        base_anchors.len(),
        d,
        &mlp_f32,
        &res_f32,
        Some(&hf_f32),
    )
    .expect("D1StatesTensors");

    let ef_rows = vec![D1ExpertFireRecord {
        anchor_id: AnchorId::new(1),
        visit_idx: VisitStepIndex::new(47),
        layer: LayerIndex::new(23),
        top8_ids: [4_u8, 39, 56]
            .into_iter()
            .map(|i| ExpertIndex::try_new(i).expect("expert"))
            .collect(),
        top8_weights: vec![6.5, 4.25, 1.5],
    }];
    let as_rows = vec![D1AttnSpanRecord {
        anchor_id: AnchorId::new(1),
        visit_idx: VisitStepIndex::new(47),
        head_id: 3,
        span_kind: "goal_clause_0".to_string(),
        attn_mass: 0.02,
    }];

    write_d1_bundle(&rust_bdir, &base_anchors, &states, &ef_rows, &as_rows)
        .expect("write_d1_bundle");
    let (initial, _) = load_hydrated_d1_bundle(&rust_bdir).unwrap();
    assert_eq!(initial[0].capture_provenance.as_ref(), Some(&provenance));
    assert!(initial[1].capture_provenance.is_none());
    let manifest_path = rust_bdir.join("current/generation_manifest.json");
    let manifest_bytes = std::fs::read(&manifest_path).unwrap();
    let mut manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).unwrap();
    assert_eq!(manifest["capture_provenance"]["0"], serde_json::to_value(&provenance).unwrap());
    manifest["capture_provenance"] = serde_json::json!({});
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert!(load_hydrated_d1_bundle(&rust_bdir).is_err());
    std::fs::write(manifest_path, manifest_bytes).unwrap();


    // Upsert natural key `(run-interop-1, root, 1, cot_end_handoff)` + append 2 `k_div` siblings:
    let mut upsert_req = D1AppendBundleRequest {
        anchors: vec![
            D1IncomingAnchor {
                requested_anchor_id: Some(1),
                parent_anchor_id: Some(0),
                run_id: Some("run-interop-1".into()),
                task_id: Some("repo__task-interop".into()),
                arm: Some("patch".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                role_stance: Some("implementer".into()),
                turn_seq: Some(1),
                anchor_kind: Some("cot_end_handoff".into()),
                tok_idx: Some(42),
                channel: Some("edit".into()),
                mutated: Some(true),
                bounced: Some(false),
                kv_tokens: Some(224),
                v41_whitened_max_lag4_cos: Some(0.992),
                phenomenon_tag: Some("mech:rut_loop".into()),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                parent_anchor_id: Some(1),
                run_id: Some("run-interop-1".into()),
                task_id: Some("repo__task-interop".into()),
                trajectory_role: Some("cf_sibling:0".into()),
                h0_pass: Some(true),
                arm: Some("patch".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                role_stance: Some("implementer".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                tok_idx: Some(44),
                channel: Some("edit".into()),
                bounced: Some(false),
                kv_tokens: Some(226),
                emitted_token_id: Some(200011),
                phenomenon_tag: Some("mech:rut_loop".into()),
                ..D1IncomingAnchor::default()
            },
            D1IncomingAnchor {
                parent_anchor_id: Some(1),
                run_id: Some("run-interop-1".into()),
                task_id: Some("repo__task-interop".into()),
                trajectory_role: Some("cf_sibling:1".into()),
                h0_pass: Some(false),
                arm: Some("patch".into()),
                habitat: Some("swe".into()),
                actor_id: Some("root".into()),
                role_stance: Some("implementer".into()),
                turn_seq: Some(1),
                anchor_kind: Some("k_div".into()),
                tok_idx: Some(44),
                channel: Some("bash".into()),
                bounced: Some(true),
                kv_tokens: Some(226),
                emitted_token_id: Some(200012),
                phenomenon_tag: Some("mech:rut_loop".into()),
                ..D1IncomingAnchor::default()
            },
        ],
        upsert_existing_ids: true,
        ..D1AppendBundleRequest::default()
    };
    let sib_mlp: Vec<f32> = (0..(2 * n_sites * d))
        .map(|i| 0.5 + (i as f32) * 0.03125)
        .collect();
    let sib_res: Vec<f32> = (0..(2 * n_sites * d))
        .map(|i| -0.5 - (i as f32) * 0.03125)
        .collect();
    let sib_hf: Vec<f32> = (0..(2 * d)).map(|i| 0.125 * (i as f32)).collect();
    upsert_req.states = Some(
        D1StatesTensors::from_f32_slices(
            vec![41_i16, 47_i16],
            2,
            d,
            &sib_mlp,
            &sib_res,
            Some(&sib_hf),
        )
        .expect("sib_states"),
    );
    append_or_upsert_d1_bundle(&rust_bdir, &upsert_req).expect("append_or_upsert_d1_bundle");

    let bf_count = backfill_d1_h0_pass_parquet(
        &rust_bdir,
        Some("repo__task-interop"),
        Some("run-interop-1"),
        true,
    )
    .expect("backfill_d1_h0_pass_parquet");
    assert_eq!(
        bf_count, 2,
        "only PrimaryEpisode rows must be backfilled, preserving cf_sibling verdicts"
    );

    // Verify `portia-lab trace {status, flares, sql}` (`trace_queries.py` DuckDB views) over the Rust-written bundle:
    let status_out = render_trace_subcommand(&TraceSubcommand::Status {
        bundle_dir: Some(rust_bdir.clone()),
        sqlite_db: None,
        jsonl: None,
    })
    .expect("trace status on Rust D1 bundle");
    assert!(status_out.contains('|'), "trace status table: {status_out}");

    let flares_out = render_trace_subcommand(&TraceSubcommand::Flares {
        bundle_dir: Some(rust_bdir.clone()),
        sqlite_db: None,
        jsonl: None,
        rut_cos_threshold: 0.95,
        clause_attn_floor: 0.05,
    })
    .expect("trace flares on Rust D1 bundle");
    assert!(
        flares_out.contains("repo__task") || flares_out.contains("rut") || flares_out.contains("0.99"),
        "trace flares must surface rut/clause-drop from Rust Parquet: {flares_out}"
    );

    let sql_out = render_trace_subcommand(&TraceSubcommand::Sql {
        query: "SELECT anchor_id, anchor_kind, parent_anchor_id, h0_pass FROM anchors ORDER BY anchor_id".to_string(),
        bundle_dir: Some(rust_bdir.clone()),
        sqlite_db: None,
        jsonl: None,
        max_rows: 16,
    })
    .expect("trace sql on Rust D1 bundle");
    assert!(
        sql_out.contains("k_div") && sql_out.contains("cot_end_handoff"),
        "trace sql must query Rust anchors.parquet cleanly: {sql_out}"
    );

    // Verify in Python `bundle_io.validate_unified_bundle` + Arrow schema identity + `query_anchor_tensors`,
    // AND emit `py_bdir` via Python `bundle_io.write_unified_bundle` for part (b):
    let py_bin = portia_compiler::model_identity::resolve_default_worker_python(None);
    let scripts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
    let py_interop_script = r#"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

import pyarrow.parquet as pq
import torch
from inkling_lab.bundle_io import (
    ANCHORS_ARROW_SCHEMA,
    ATTN_SPANS_ARROW_SCHEMA,
    EXPERT_FIRES_ARROW_SCHEMA,
    query_anchor_tensors,
    validate_unified_bundle,
    write_unified_bundle,
)

rust_bdir = Path(sys.argv[2])
py_bdir = Path(sys.argv[3])

# (a) Validate Rust-written bundle 100% schema-for-schema:
validate_unified_bundle(rust_bdir)
assert pq.read_schema(rust_bdir / "anchors.parquet") == ANCHORS_ARROW_SCHEMA
assert pq.read_schema(rust_bdir / "expert_fires.parquet") == EXPERT_FIRES_ARROW_SCHEMA
assert pq.read_schema(rust_bdir / "attn_spans.parquet") == ATTN_SPANS_ARROW_SCHEMA

res = query_anchor_tensors(
    rust_bdir,
    sql_query="SELECT anchor_id, parent_anchor_id, anchor_kind, h0_pass, phenomenon_tag FROM anchors ORDER BY anchor_id",
)
rows = res.anchors_table.to_pylist()
assert [r["anchor_id"] for r in rows] == [0, 1, 2, 3], rows
assert [r["parent_anchor_id"] for r in rows] == [None, 0, 1, 1], rows
assert [r["h0_pass"] for r in rows] == [True, True, True, False], rows
assert tuple(res.tensors["mlp_in"].shape) == (4, 2, 8), res.tensors["mlp_in"].shape
assert res.tensors["mlp_in"].dtype == torch.bfloat16

# (b) Write canonical bundle from Python for Rust `load_hydrated_d1_bundle`:
mlp = torch.tensor(
    [[[0.5 * (a + 1) + 0.25 * s + 0.125 * c for c in range(6)] for s in range(2)] for a in range(2)],
    dtype=torch.bfloat16,
)
resid = -mlp
write_unified_bundle(
    py_bdir,
    anchors=[
        {
            "anchor_id": 0,
            "parent_anchor_id": None,
            "run_id": "py-run-1",
            "task_id": "django__task-7",
            "arm": "stock",
            "habitat": "swe",
            "actor_id": "root",
            "role_stance": "coordinator",
            "turn_seq": 0,
            "anchor_kind": "opcode_cursor",
            "tok_idx": 12,
            "channel": "rg",
            "exit_code": 0,
            "mutated": False,
            "bounced": False,
            "kv_tokens": 128,
            "orient_entropy_nats": 0.5,
            "opcode_margin_logits": 3.0,
            "v41_whitened_max_lag4_cos": 0.125,
            "h0_pass": False,
            "payload_preview": "rg foo",
            "obs_preview": "hit",
            "actor_path": "root",
            "route_score_domain": "post_sigmoid_128",
            "emitted_token_id": 200008,
            "phenomenon_tag": "mech:cursor_probe",
        },
        {
            "anchor_id": 1,
            "parent_anchor_id": 0,
            "run_id": "py-run-1",
            "task_id": "django__task-7",
            "arm": "exomonad",
            "habitat": "swe",
            "actor_id": "child-1",
            "role_stance": "implementer",
            "turn_seq": 1,
            "anchor_kind": "post_probe_turn",
            "tok_idx": 55,
            "channel": "edit",
            "exit_code": 0,
            "mutated": True,
            "bounced": False,
            "kv_tokens": 512,
            "h0_pass": True,
            "payload_preview": "edit bar.py",
            "obs_preview": "ok",
        },
    ],
    mlp_in=mlp,
    resid_post=resid,
    site_visits=[35, 47],
    expert_fires=[
        {
            "anchor_id": 0,
            "visit_idx": 47,
            "layer": 21,
            "top8_ids": [8, 33],
            "top8_weights": [4.0, 2.0],
        }
    ],
    attn_spans=[
        {
            "anchor_id": 1,
            "visit_idx": 47,
            "head_id": 9,
            "span_kind": "goal_clause_1",
            "attn_mass": 0.375,
        }
    ],
)
"#;

    let py_out = Command::new(&py_bin)
        .args([
            "-c",
            py_interop_script,
            &scripts_dir.to_string_lossy(),
            &rust_bdir.to_string_lossy(),
            &py_bdir.to_string_lossy(),
        ])
        .output()
        .expect("run python bidirectional bundle interop");
    assert!(
        py_out.status.success(),
        "bidirectional Python bundle check failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );

    // ── (b) Load Python-written bundle via pure-Rust `load_hydrated_d1_bundle` ──
    let (py_anchors, py_states) =
        load_hydrated_d1_bundle(&py_bdir).expect("Rust load_hydrated_d1_bundle on Python bundle");
    assert_eq!(py_anchors.len(), 2);
    assert_eq!(py_anchors[0].anchor_kind, D1AnchorKind::OpcodeCursor);
    assert_eq!(py_anchors[0].emitted_token_id, Some(TokenId::new(200008)));
    assert_eq!(
        py_anchors[0].phenomenon_tag.as_deref(),
        Some("mech:cursor_probe")
    );
    assert_eq!(py_anchors[1].arm, D1ExperimentArm::ExoMonad);
    assert_eq!(
        py_anchors[1].anchor_kind,
        D1AnchorKind::Hinge(ExoAnchorKind::PostProbeDigest)
    );
    assert_eq!(
        py_anchors[1].parent_anchor_id,
        AnchorParent::ChildOf(AnchorId::new(0))
    );
    assert_eq!(py_anchors[1].effective_h0_pass(), Some(true));

    assert_eq!(py_states.n_anchors, 2);
    assert_eq!(py_states.n_sites, 2);
    assert_eq!(py_states.site_visits, vec![35, 47]);
    assert_eq!(py_states.hidden_size, 6);
    assert!((py_states.mlp_in_flat[0] - 0.5).abs() < 1e-3);
    assert!((py_states.resid_post_flat[0] + 0.5).abs() < 1e-3);

    let py_ef = read_d1_expert_fires_parquet(&py_bdir.join("expert_fires.parquet"))
        .expect("read Python expert_fires.parquet");
    assert_eq!(py_ef.len(), 1);
    assert_eq!(
        py_ef[0].top8_ids,
        vec![
            ExpertIndex::try_new(8).unwrap(),
            ExpertIndex::try_new(33).unwrap()
        ]
    );
    assert_eq!(py_ef[0].top8_weights, vec![4.0, 2.0]);

    let py_as = read_d1_attn_spans_parquet(&py_bdir.join("attn_spans.parquet"))
        .expect("read Python attn_spans.parquet");
    assert_eq!(py_as.len(), 1);
    assert_eq!(py_as[0].span_kind, "goal_clause_1");
    assert!((py_as[0].attn_mass - 0.375).abs() < 1e-6);

    // ── Replay archive fail-closed security gates (path traversal, symlink escape, missing `.jj/`) ──
    let write_raw_tar_gz = |dest: &Path, name: &[u8], entry_type: tar::EntryType, link: Option<&[u8]>| {
        use std::io::Write as _;
        let f = std::fs::File::create(dest).expect("create raw tar.gz");
        let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut hdr = tar::Header::new_gnu();
        hdr.set_size(0);
        hdr.set_mode(0o644);
        hdr.set_entry_type(entry_type);
        hdr.as_old_mut().name[..name.len()].copy_from_slice(name);
        if let Some(lnk) = link {
            hdr.as_old_mut().linkname[..lnk.len()].copy_from_slice(lnk);
        }
        hdr.set_cksum();
        gz.write_all(hdr.as_bytes()).expect("write hdr");
        gz.write_all(&[0u8; 1024]).expect("write eof");
        gz.finish().expect("finish gz");
    };

    let parent_escape_tar = tmp.path().join("parent_escape.tar.gz");
    write_raw_tar_gz(
        &parent_escape_tar,
        b"../escaped_file.txt\0",
        tar::EntryType::Regular,
        None,
    );
    let unpack_dst = tmp.path().join("unpack_dir").join("nested");
    assert!(
        restore_jj_replay_archive(&parent_escape_tar, &unpack_dst).is_err(),
        "restore_jj_replay_archive must reject `../` path traversal"
    );
    assert!(!tmp.path().join("unpack_dir/escaped_file.txt").exists());

    let symlink_escape_tar = tmp.path().join("symlink_escape.tar.gz");
    write_raw_tar_gz(
        &symlink_escape_tar,
        b".jj/evil_link\0",
        tar::EntryType::Symlink,
        Some(b"../../etc/passwd\0"),
    );
    assert!(
        restore_jj_replay_archive(&symlink_escape_tar, &unpack_dst).is_err(),
        "restore_jj_replay_archive must reject escaping symlink targets"
    );

    let missing_jj_tar = tmp.path().join("missing_jj.tar.gz");
    write_raw_tar_gz(
        &missing_jj_tar,
        b"README.md\0",
        tar::EntryType::Regular,
        None,
    );
    assert!(
        restore_jj_replay_archive(&missing_jj_tar, &unpack_dst).is_err(),
        "restore_jj_replay_archive must reject archives missing `.jj/`"
    );
}

#[tokio::test]
async fn warm_and_cold_flight_resume_preserves_context_tree_checkpoints_and_fails_closed_without_test_cmd()
{
    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("resume_repo");
    std::fs::create_dir_all(ws.join("src")).expect("mkdir src");
    std::fs::write(ws.join("src/val.txt"), "initial\n").expect("write val.txt");
    run_git(&ws, &["init", "-q"]);
    seed_file_check(&ws, "src/val.txt", "fixed\n");
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "base"]);
    let base_rev = GitCommitSha::try_new(run_git(&ws, &["rev-parse", "HEAD"])).expect("sha");

    let sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &ws).expect("disposable ws"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sandbox");

    let bash_ls = serde_json::to_string(&BashRequest {
        cmd: "cat src/val.txt".to_string(),
        timeout_ms: Some(5_000),
    })
    .expect("bash json");
    let edit_fixed = serde_json::to_string(&EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new("src/val.txt").expect("relpath"),
            old: "initial\n".to_string(),
            new: "fixed\n".to_string(),
            replace_all: false,
        }),
    })
    .expect("edit json");
    let respond_done = serde_json::to_string(&RespondRequest {
        summary: "Updated src/val.txt to fixed.".to_string(),
        changed_paths: vec![WorkspaceRelPath::new("src/val.txt").expect("relpath")],
    })
    .expect("respond json");

    let mut worker = SurgicalMockWorker::default();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "Read val.txt.".to_string(),
        raw_payload: bash_ls,
        v41_cos: 0.10,
        clause_masses: vec![0.45],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Edit,
        thinking_md: "Update val.txt.".to_string(),
        raw_payload: edit_fixed,
        v41_cos: 0.18,
        clause_masses: vec![0.42],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Commit,
        thinking_md: "Verify val.txt before responding.".to_string(),
        raw_payload: verify_file_commit("verify val.txt"),
        v41_cos: 0.12,
        clause_masses: vec![0.46],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "Submit final response after verification and operator directive.".to_string(),
        raw_payload: respond_done.clone(),
        v41_cos: 0.11,
        clause_masses: vec![0.48],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "Cold branch inspects pre-t1 initial val.txt.".to_string(),
        raw_payload: serde_json::to_string(&BashRequest {
            cmd: "grep -qx initial src/val.txt".to_string(),
            timeout_ms: Some(5_000),
        })
        .expect("cold bash json"),
        v41_cos: 0.11,
        clause_masses: vec![0.48],
    });

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.breakpoints = FlightBreakpointPolicy {
        pause_every_turns: 0,
        break_on_rut: false,
        break_on_clause_drop: false,
        break_on_truncated: false,
        break_before_respond: false,
        catastrophe_max_turns: 16,
        ..FlightBreakpointPolicy::default()
    };

    // Note: `test_cmd: None` here intentionally exercises fail-closed `--at bisect` and `stop --verify`!
    let run_dir = tmp.path().join("flight_r1");
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: ws.clone(),
        prompt: "Update src/val.txt cleanly.".to_string(),
        base_git_rev: base_rev,
        test_cmd: None,
    };
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let mut session = FlightSession::boot(
        &run_dir,
        "r1",
        target,
        "Update src/val.txt cleanly.",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::AutoDefaultForModel,
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(99),
        profile,
        true,
        None,
        &mut worker,
        sb,
        bpe_enc.clone(),
    )
    .await
    .expect("boot r1");

    // Step 2 turns (`0` and `1`), pausing via `step_limit = Some(2)`:
    let pause_2 = session
        .step_until_pause(&mut worker, Some(2))
        .await
        .expect("step 2 turns");
    assert_eq!(
        pause_2,
        FlightPauseReason::StepSliceCompleted { executed_steps: 2 }
    );
    assert_eq!(session.state.turn_records.len(), 2);
    assert!(session.state.kv_slot_prefix.starts_with("f-"));
    assert!(!session.state.kv_slot_prefix.contains('_'));
    let initial_kv_prefix = session.state.kv_slot_prefix.clone();
    let parent_root_slot_str = session.state.root_kv_slot().as_str().to_owned();

    // 1. Fail-closed `deflate --at bisect` and `stop --verify` when `test_cmd` is `None` (`0` silent `"true"` fallback!):
    let bisect_err = deflate_flight_at_turn_or_bisect(
        &mut session.state,
        session.scheduler.sandbox_mut(),
        &mut worker,
        &DeflateSelector::MilestoneBisect,
        2,
        None,
        None,
        None,
        None,
    )
    .await
    .expect_err("`--at bisect` without `--test-cmd` must fail closed");
    assert!(
        bisect_err
            .to_string()
            .contains("bisect / local --verify requires --test-cmd <CMD>"),
        "unexpected bisect error: {bisect_err}"
    );

    let mut stop_probe_state = session.state.clone();
    let verify_err = stop_flight_session::<SurgicalMockWorker>(
        &mut stop_probe_state,
        None,
        None,
        true,
        None,
        None,
    )
    .await
    .expect_err("`stop --verify` on LocalWorkspace without `--test-cmd` must fail closed");
    assert!(
        verify_err
            .to_string()
            .contains("bisect / local --verify requires --test-cmd <CMD>"),
        "unexpected stop --verify error: {verify_err}"
    );

    // Fork a cold branch at `t1` BEFORE resuming the parent so we can test cold KV replay too:
    let fork_sel: FlightTurnSelector = "t1".parse().expect("t1");
    let fork_rec = fork_flight_branch_at_turn(
        &mut session.state,
        &fork_sel,
        Some("cold-child"),
        None,
        None::<&mut SurgicalMockWorker>,
    )
    .await
    .expect("fork cold-child");

    // 2. Warm non-destructive `resume_root_episode_slice` (`warm_kv_already_live = true`) with `--directive`:
    let mut persisted = portia_exo_lab::FlightSessionState::load(&run_dir).expect("reload r1");
    persisted.pending_operator_directive =
        Some("Now respond with a concise summary of the change.".to_string());
    let reset_events_before = worker
        .slot_events
        .iter()
        .filter(|e| *e == &format!("reset:{parent_root_slot_str}"))
        .count();

    let attach_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&ws).expect("open disposable ws"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("re-attach sandbox");
    let (_sb_after, root_terminal) = resume_root_episode_slice(
        &mut persisted,
        attach_sb,
        &mut worker,
        bpe_enc.clone(),
        Some(2),
        true,
    )
    .await
    .expect("warm resume_root_episode_slice");
    assert!(root_terminal);
    assert_eq!(
        persisted.kv_slot_prefix, initial_kv_prefix,
        "kv_slot_prefix MUST remain stable across resume (`0` `_r2` suffix!)"
    );
    let reset_events_after = worker
        .slot_events
        .iter()
        .filter(|e| *e == &format!("reset:{parent_root_slot_str}"))
        .count();
    assert_eq!(
        reset_events_after, reset_events_before,
        "warm resume MUST keep warm VRAM KV without calling reset_session() on root_kv_slot"
    );
    assert_eq!(
        persisted.turn_records.len(),
        4,
        "resume MUST append turns 2..4 without overwriting pre-resume turns 0..2"
    );
    assert_eq!(persisted.turn_records[0].global_step, 0);
    assert_eq!(persisted.turn_records[1].global_step, 1);
    assert_eq!(persisted.turn_records[2].global_step, 2);
    assert_eq!(persisted.turn_records[3].global_step, 3);
    assert_eq!(persisted.turn_records[3].turn_id.0, 3);
    assert_eq!(persisted.turn_checkpoints.len(), 4);
    assert!(persisted.turn_checkpoints[2].pre_turn_episode_state.is_some());
    assert!(persisted.turn_checkpoints[3].pre_turn_episode_state.is_some());
    assert!(!persisted.turn_checkpoints[3].emitted_tokens.is_empty());

    // Verify `0` synthetic `## Prior Flight Turns` prompt stuffing and clean `UserGoal` directive node:
    let mut user_goal_texts = Vec::new();
    let mut turn_node_ids = Vec::new();
    for child in &persisted.root_context_tree.children {
        match &child.label {
            ContextNode::UserGoal { wire_text, .. } => user_goal_texts.push(wire_text.clone()),
            ContextNode::TurnRecord(tr) => turn_node_ids.push(tr.turn_id.0),
            _ => {}
        }
    }
    assert_eq!(
        turn_node_ids,
        vec![0, 1, 2, 3],
        "persisted root_context_tree must retain all 4 TurnRecord nodes [0, 1, 2, 3]"
    );
    assert!(
        user_goal_texts
            .iter()
            .any(|t| t.contains("Now respond with a concise summary")),
        "operator --directive must be appended as a clean ContextNode::UserGoal: {user_goal_texts:?}"
    );
    assert!(
        user_goal_texts
            .iter()
            .all(|t| !t.contains("Prior Flight Turns")),
        "Core Rule #2: `0` synthetic `## Prior Flight Turns` prompt stuffing allowed: {user_goal_texts:?}"
    );

    // 3. Cold `resume_root_episode_slice` (`warm_kv_already_live = false`) on forked child session:
    let mut cold_child =
        portia_exo_lab::FlightSessionState::load(&fork_rec.branch_run_dir).expect("load cold-child");
    assert_eq!(cold_child.turn_records.len(), 1);
    let portia_exo_lab::FlightTargetSpec::LocalWorkspace {
        workspace_root: ref child_ws,
        ..
    } = cold_child.target
    else {
        panic!("expected LocalWorkspace");
    };
    let child_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(child_ws)
                .expect("open child_ws sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("attach child_sb");
    let (_child_sb_after, child_done) = resume_root_episode_slice(
        &mut cold_child,
        child_sb,
        &mut worker,
        bpe_enc,
        Some(1),
        false,
    )
    .await
    .expect("cold resume on forked child");
    assert!(!child_done);
    assert!(!cold_child.kv_slot_prefix.contains('_'));
    let child_root_slot_str = cold_child.root_kv_slot().as_str().to_owned();
    assert_eq!(cold_child.turn_records.len(), 2);
    assert_eq!(cold_child.turn_records[1].global_step, 1);
    assert!(
        cold_child.turn_records[1].outcome_ok,
        "forked child workspace must still have `initial` in src/val.txt"
    );
    assert!(
        worker
            .slot_events
            .iter()
            .any(|e| e == &format!("reset:{child_root_slot_str}")),
        "cold resume (`warm_kv_already_live = false`) must reset_session and replay ContextTree spans via prefill_token_batches"
    );
    assert!(
        worker
            .prefills_by_slot
            .get(&child_root_slot_str)
            .copied()
            .unwrap_or(0)
            > 0,
        "cold resume must prefill prior ContextTree spans onto child_root_slot"
    );

    // 4. Stop parent session (`verify = false`) and verify `exo_episodes` row is sealed in `trace.sqlite`:
    let stopped_pkt = stop_flight_session(&mut persisted, None, Some(&mut worker), false, None, None)
        .await
        .expect("stop_flight_session");
    assert_eq!(stopped_pkt.turns_executed, 4);
    let pool = sqlx::SqlitePool::connect(&format!(
        "sqlite:{}?mode=ro",
        persisted.sqlite_db_path().display()
    ))
    .await
    .expect("open trace.sqlite");
    let (turns_exec_db, final_posture_db): (i64, Option<String>) = sqlx::query_as(
        "SELECT turns_executed, final_posture FROM exo_episodes WHERE episode_id = 'r1'",
    )
    .fetch_one(&pool)
    .await
    .expect("query exo_episodes");
    assert_eq!(turns_exec_db, 4);
    assert!(
        final_posture_db.is_some(),
        "stop_flight_session MUST call trace_deck.finish_episode to seal final_posture in trace.sqlite"
    );

    // 5. `P2-2`: Non-root child subagent selectors fail closed on `fork`, `deflate`, and `xray`
    //    (while `render_flight_turn_zoom_card` still inspects child turns cleanly):
    let mut subagent_rec = persisted.turn_records[0].clone();
    subagent_rec.global_step = 99;
    subagent_rec.turn_id = portia_exo::TurnId(0);
    subagent_rec.actor_id = portia_exo::ActorId::new("impl/parser").expect("valid child ActorId");
    persisted.turn_records.push(subagent_rec);

    let child_selector: FlightTurnSelector =
        "impl/parser:t0".parse().expect("parse child turn selector");
    let zoom = render_flight_turn_zoom_card(&persisted, &child_selector)
        .expect("zoom card must still render child turn metadata");
    assert!(zoom.contains("actor=impl/parser"));

    let fork_err = fork_flight_branch_at_turn::<SurgicalMockWorker>(
        &mut persisted,
        &child_selector,
        Some("bad-child-fork"),
        None,
        None,
    )
    .await
    .expect_err("fork on child subagent turn must fail closed");
    assert!(
        fork_err.to_string().contains("root") && fork_err.to_string().contains("impl/parser"),
        "unexpected fork error: {fork_err}"
    );
    assert!(
        !persisted.run_dir.join("branches/bad-child-fork").exists(),
        "failing closed must not create orphan branch directory"
    );

    let mut local_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&ws).expect("open disposable ws"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("attach local_sb");
    let deflate_err = deflate_flight_at_turn_or_bisect(
        &mut persisted,
        &mut local_sb,
        &mut worker,
        &DeflateSelector::ExplicitTurn(child_selector.clone()),
        2,
        Some("true"),
        None,
        None,
        None,
    )
    .await
    .expect_err("deflate on child subagent turn must fail closed");
    assert!(
        deflate_err.to_string().contains("root")
            && deflate_err.to_string().contains("impl/parser"),
        "unexpected deflate error: {deflate_err}"
    );

    let xray_err = xray_flight_at_turn::<SurgicalMockWorker>(
        &persisted,
        None,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(99)),
        None,
        false,
        None,
        &Default::default(),
    )
    .expect_err("xray on child subagent turn must fail closed");
    assert!(
        xray_err.to_string().contains("root") && xray_err.to_string().contains("impl/parser"),
        "unexpected xray error: {xray_err}"
    );
}

#[tokio::test]
async fn disposable_flight_clone_measured_opcode_logits_fork_pause_resume_and_causal_cpu_replay_hold()
{
    use clap::Parser;
    use portia_core::exo::ExoForkKind;
    use portia_exo::{
        DisposableSandboxDir, FlightWorkspaceSource, ForkBootMode, ForkRequest,
        OwnedPathSet, SubtaskSpec, EXO_SANDBOX_SENTINEL_FILENAME,
    };
    use portia_lab::{LabCli, LabCommands};
    use portia_exo_lab::{FlightSubcommand, };

    // 1. Verify `portia-lab flight start` defaults `unseal_blind_83 = false` and accepts `--unseal-blind-83`:
    let parsed_default = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "start",
        "--run-dir",
        "/tmp/f1",
        "--manifest-json",
        "/tmp/m.json",
        "--task-id",
        "httpx-deterministic-cookie-store",
    ])
    .expect("parse flight start");
    match parsed_default.command {
        LabCommands::Flight {
            action: FlightSubcommand::Start { unseal_blind_83, .. },
        } => assert!(!unseal_blind_83),
        other => panic!("unexpected command: {other:?}"),
    }

    // 2. Operator checkout `operator_repo` has stale `exo_base_rev` + newer HEAD + uncommitted file (`S-1`):
    let tmp = tempfile::tempdir().expect("tempdir");
    let operator_repo = tmp.path().join("operator_checkout");
    std::fs::create_dir_all(operator_repo.join("src")).unwrap();
    std::fs::write(operator_repo.join("src/val.py"), "VAL = 1\n").unwrap();
    run_git(&operator_repo, &["init", "-q"]);
    seed_file_check(&operator_repo, "src/val.py", "VAL = 42\n");
    run_git(&operator_repo, &["add", "."]);
    run_git(&operator_repo, &["commit", "-q", "-m", "c1"]);
    let stale_c1 = run_git(&operator_repo, &["rev-parse", "HEAD"]);
    std::fs::create_dir_all(operator_repo.join(".git/info")).unwrap();
    std::fs::write(
        operator_repo.join(".git/info/exo_base_rev"),
        format!("{stale_c1}\n"),
    )
    .unwrap();
    std::fs::write(operator_repo.join("src/val.py"), "VAL = 10\n").unwrap();
    run_git(&operator_repo, &["add", "."]);
    run_git(&operator_repo, &["commit", "-q", "-m", "c2"]);
    let head_c2 = run_git(&operator_repo, &["rev-parse", "HEAD"]);
    std::fs::write(operator_repo.join("operator_local.md"), "keep me safe\n").unwrap();

    let run_dir = tmp.path().join("flight_s1_r2");
    let sandbox_dest = run_dir.join("workspace");
    let disposable_ws = DisposableSandboxDir::from_flight_workspace_source(
        &FlightWorkspaceSource::SourceRepoToClone(operator_repo.clone()),
        &sandbox_dest,
    )
    .expect("clone operator repo into disposable sandbox");
    let base_sha_str =
        reset_local_git_workspace_to_base_rev(&disposable_ws, "").expect("reset to cloned HEAD");
    assert_eq!(base_sha_str, head_c2);

    let sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disposable_ws),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sandbox");

    // 3. Queue Turn 0 (`Fork` with live `opcode_logits_13`), pause while child is live, fork a branch
    //    whose `replay_from_snapshot` fails (verifying fallback to `reset_session + prefill`), then
    //    resume multi-actor `FlightSession` with `--directive` (`M-5a`, `R-1`, `R-2`):
    let mut worker = SurgicalMockWorker {
        next_opcode_logits_13: BTreeMap::from([
            (ExoChannel::Fork, 7.25),
            (ExoChannel::Edit, 2.50),
            (ExoChannel::Rg, 1.00),
            (ExoChannel::Read, 0.25),
            (ExoChannel::Bash, -0.50),
            (ExoChannel::Respond, -3.00),
        ]),
        ..SurgicalMockWorker::default()
    };
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Fork,
        thinking_md: "Fork child worker to update src/val.py.".to_string(),
        raw_payload: serde_json::to_string(&ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::singleton(SubtaskSpec {
                name: "impl/worker1".to_string(),
                role_stance: portia_exo::ExoRoleStance::Implementer,
                boot_mode: ForkBootMode::DoorwayFresh,
                owned_paths: OwnedPathSet::Prefixes(std::collections::BTreeSet::from([
                    WorkspaceRelPath::new("src/val.py").unwrap(),
                ])),
                contract: "Set VAL = 42.".to_string(),
                effort: None,
            }),
        })
        .unwrap(),
        v41_cos: 0.12,
        clause_masses: vec![0.45],
    });
    // Child turn 0 (empty `opcode_logits_13` -> zoom card must render `[unavailable]`!):
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Edit,
        thinking_md: "Edit src/val.py.".to_string(),
        raw_payload: serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/val.py").unwrap(),
                old: "VAL = 10".to_string(),
                new: "VAL = 42".to_string(),
                replace_all: false,
            }),
        })
        .unwrap(),
        v41_cos: 0.14,
        clause_masses: vec![0.44],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Commit,
        thinking_md: "Commit child edit.".to_string(),
        raw_payload: verify_file_commit("set VAL = 42"),
        v41_cos: 0.15,
        clause_masses: vec![0.44],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "Child complete.".to_string(),
        raw_payload: serde_json::to_string(&RespondRequest {
            summary: "VAL = 42".to_string(),
            changed_paths: vec![WorkspaceRelPath::new("src/val.py").unwrap()],
        })
        .unwrap(),
        v41_cos: 0.11,
        clause_masses: vec![0.46],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Commit,
        thinking_md: "Verify integrated child commit.".to_string(),
        raw_payload: verify_file_commit("verify merged value"),
        v41_cos: 0.10,
        clause_masses: vec![0.50],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "All done.".to_string(),
        raw_payload: serde_json::to_string(&RespondRequest {
            summary: "Updated VAL = 42.".to_string(),
            changed_paths: vec![WorkspaceRelPath::new("src/val.py").unwrap()],
        })
        .unwrap(),
        v41_cos: 0.10,
        clause_masses: vec![0.50],
    });

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.breakpoints = FlightBreakpointPolicy {
        pause_every_turns: 0,
        break_on_rut: false,
        break_on_clause_drop: false,
        break_on_truncated: false,
        break_before_respond: false,
        catastrophe_max_turns: 20,
        ..FlightBreakpointPolicy::default()
    };
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: sandbox_dest.clone(),
        prompt: "Update VAL to 42.".to_string(),
        base_git_rev: GitCommitSha::try_new(&base_sha_str).unwrap(),
        test_cmd: Some(
            "python3 -c \"import sys; sys.path.insert(0, 'src'); import val; assert val.VAL == 42\""
                .to_string(),
        ),
    };

    let mut session = FlightSession::boot(
        &run_dir,
        "f-multi",
        target,
        "Update VAL to 42.",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::AutoDefaultForModel,
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(123),
        profile,
        true,
        None,
        &mut worker,
        sb,
        bpe_enc.clone(),
    )
    .await
    .expect("boot f-multi");

    // Step 2 turns: Turn 0 (`root` `Fork` with measured logits) + Turn 1 (`impl/worker1` `Edit` with empty logits),
    // pausing right while `impl/worker1` is still live!
    session
        .step_until_pause(&mut worker, Some(2))
        .await
        .expect("step 2 turns across Fork");
    assert_eq!(session.state.turn_records.len(), 2);

    // Check `M-5a` zoom cards: step 0 shows real measured logits (`fork:+7.25`), step 1 shows `[unavailable]`!
    let card_s0 = render_flight_turn_zoom_card(
        &session.state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(0)),
    )
    .expect("zoom s0");
    assert!(
        card_s0.contains("top5_opcode_coda_logits=[fork:+7.25, edit:+2.50"),
        "expected real measured opcode_logits_13 on step 0, got: {card_s0}"
    );
    let card_s1 = render_flight_turn_zoom_card(
        &session.state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(1)),
    )
    .expect("zoom s1");
    assert!(
        card_s1.contains("top5_opcode_coda_logits=[unavailable]"),
        "expected [unavailable] when opcode_logits_13 is empty (`0` fabricated 4.20), got: {card_s1}"
    );

    // Check `R-2`: `fork_flight_branch_at_turn` checks `replay_from_snapshot` `Result` and falls back
    // to `reset_session() + prefill_context_tree_spans` when snapshot was evicted!
    worker.fail_next_replay_from_snapshot = true;
    let branch_rec = fork_flight_branch_at_turn(
        &mut session.state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(0)),
        Some("evicted-snap-branch"),
        None,
        Some(&mut worker),
    )
    .await
    .expect("fork_flight_branch_at_turn fallback");
    assert!(
        worker
            .slot_events
            .iter()
            .any(|e| e == &format!("reset:{}", branch_rec.child_kv_slot)),
        "evicted snapshot on fork must trigger reset_session fallback on child_kv_slot"
    );
    assert!(
        worker
            .prefills_by_slot
            .get(&branch_rec.child_kv_slot)
            .copied()
            .unwrap_or(0)
            > 0,
        "evicted snapshot on fork must prefill context tree spans onto child_kv_slot"
    );
    drop(session);

    // Reload `FlightSessionState` from disk while child actor `impl/worker1` is active, inject
    // `--directive`, resume via `resume_persisted_tree`, and run to completion + `stop --verify`!
    let mut reloaded = portia_exo_lab::FlightSessionState::load(&run_dir).expect("reload f-multi");
    reloaded.pending_operator_directive =
        Some("Ensure verification runs cleanly after child merge.".to_string());
    let reattached_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            DisposableSandboxDir::open_existing(&sandbox_dest).expect("open sandbox_dest"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("reattach sandbox");
    let (_sb_done, root_done) = resume_root_episode_slice(
        &mut reloaded,
        reattached_sb,
        &mut worker,
        bpe_enc,
        None,
        false,
    )
    .await
    .expect("resume multi-actor FlightSession across Fork pause");
    assert!(root_done, "root must complete after child responds and merges");

    let pkt = stop_flight_session(&mut reloaded, None, Some(&mut worker), true, None, None)
        .await
        .expect("stop --verify");
    assert_eq!(
        pkt.verifier_receipt.as_ref().map(|v| v.verdict),
        Some(GymVerifierVerdict::Passed)
    );

    // `R-1`: `pkt.replay_root_on_cpu(...)` causally replays Turn `0..N` across the paused/resumed flight!
    let (replayed_root, summary, _) = pkt
        .replay_root_on_cpu(BankResolutionPolicy::AllRequestedMounted)
        .expect("causal replay_root_on_cpu on stopped FlightSession packet");
    assert_eq!(replayed_root.epistemic, pkt.final_epistemic_state);
    assert_eq!(summary.turns_executed, 3);

    // `S-1`: Operator's source checkout remained 100% untouched across start -> fork -> resume -> stop --verify!
    assert_eq!(
        std::fs::read_to_string(operator_repo.join("src/val.py")).unwrap(),
        "VAL = 10\n"
    );
    assert_eq!(
        std::fs::read_to_string(operator_repo.join("operator_local.md")).unwrap(),
        "keep me safe\n"
    );
    assert!(!operator_repo.join(".jj").exists());
    assert!(!operator_repo.join(EXO_SANDBOX_SENTINEL_FILENAME).exists());
}

#[cfg(unix)]
#[tokio::test]
async fn flight_start_and_fork_over_linked_git_worktree_preserve_host_worktree_index_head_and_refs_byte_exact()
{
    use portia_exo::sandbox::{
        verify_sandbox_vcs_ownership, ExoSandboxSentinelV2, EXO_SANDBOX_SENTINEL_FILENAME,
        EXO_SANDBOX_SENTINEL_SCHEMA_V2,
    };
    use portia_exo::{DisposableSandboxDir, FlightWorkspaceSource};

    let tmp = tempfile::tempdir().expect("tempdir");
    let main_repo = tmp.path().join("main_repo");
    std::fs::create_dir_all(main_repo.join("src")).unwrap();
    run_git(&main_repo, &["init", "-q", "-b", "main"]);
    std::fs::write(main_repo.join(".gitignore"), "/target/\n").unwrap();
    std::fs::write(main_repo.join("src/calc.py"), "X = 1\n").unwrap();
    seed_file_check(&main_repo, "src/calc.py", "X = 50\n");
    run_git(&main_repo, &["add", "."]);
    run_git(&main_repo, &["commit", "-q", "-m", "c1 main"]);
    let main_c1 = run_git(&main_repo, &["rev-parse", "HEAD"]);

    let linked_wt = tmp.path().join("linked_wt");
    run_git(
        &main_repo,
        &[
            "worktree",
            "add",
            "-q",
            "-b",
            "feat/wt-flight",
            linked_wt.to_str().unwrap(),
        ],
    );
    assert!(
        std::fs::symlink_metadata(linked_wt.join(".git"))
            .unwrap()
            .file_type()
            .is_file(),
        "linked worktree .git must be a gitdir pointer file"
    );

    std::fs::write(linked_wt.join("src/calc.py"), "X = 10\n").unwrap();
    run_git(&linked_wt, &["add", "src/calc.py"]);
    run_git(&linked_wt, &["commit", "-q", "-m", "c2 wt"]);
    let wt_c2 = run_git(&linked_wt, &["rev-parse", "HEAD"]);
    assert_ne!(main_c1, wt_c2);

    // Stage an uncommitted modification in `<linked_wt>`'s Git index + leave unstaged WIP + `target/`:
    std::fs::write(linked_wt.join("src/calc.py"), "X = 777 # staged\n").unwrap();
    run_git(&linked_wt, &["add", "src/calc.py"]);
    std::fs::write(linked_wt.join("src/calc.py"), "X = 888 # unstaged\n").unwrap();
    std::fs::create_dir_all(linked_wt.join("target")).unwrap();
    std::fs::write(linked_wt.join("target/huge_dummy.bin"), vec![0x5Au8; 16_384]).unwrap();

    let wt_git_admin = main_repo.join(".git/worktrees/linked_wt");
    let before_wt_calc = std::fs::read(linked_wt.join("src/calc.py")).unwrap();
    let before_wt_dot_git = std::fs::read(linked_wt.join(".git")).unwrap();
    let before_wt_index = std::fs::read(wt_git_admin.join("index")).unwrap();
    let before_wt_head = std::fs::read(wt_git_admin.join("HEAD")).unwrap();
    let before_branch_ref =
        std::fs::read(main_repo.join(".git/refs/heads/feat/wt-flight")).unwrap();

    // Clone `<linked_wt>` via `FlightWorkspaceSource::SourceRepoToClone` into `<run_dir>/workspace`:
    let run_dir = tmp.path().join("flight_linked_wt_run");
    let sandbox_ws = run_dir.join("workspace");
    let disposable_ws = DisposableSandboxDir::from_flight_workspace_source(
        &FlightWorkspaceSource::SourceRepoToClone(linked_wt.clone()),
        &sandbox_ws,
    )
    .expect("clone linked git worktree into standalone flight sandbox");
    verify_sandbox_vcs_ownership(disposable_ws.as_path()).expect("verify ownership");
    assert!(!sandbox_ws.join("target/huge_dummy.bin").exists());

    // Reset with `""` anchors to `wt_c2`, and explicit `main_c1` on a sibling clone anchors to `main_c1`:
    let sibling_explicit_ws = tmp.path().join("explicit_base_ws");
    let explicit_sb = DisposableSandboxDir::from_flight_workspace_source(
        &FlightWorkspaceSource::SourceRepoToClone(linked_wt.clone()),
        &sibling_explicit_ws,
    )
    .expect("clone sibling");
    assert_eq!(
        reset_local_git_workspace_to_base_rev(&explicit_sb, &main_c1)
            .expect("explicit base_rev reset"),
        main_c1
    );
    assert_eq!(
        std::fs::read_to_string(sibling_explicit_ws.join("src/calc.py")).unwrap(),
        "X = 1\n"
    );

    let anchored =
        reset_local_git_workspace_to_base_rev(&disposable_ws, "").expect("default HEAD reset");
    assert_eq!(anchored, wt_c2);
    assert_eq!(
        std::fs::read_to_string(sandbox_ws.join("src/calc.py")).unwrap(),
        "X = 10\n"
    );

    let sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disposable_ws),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sandbox");

    let mut worker = SurgicalMockWorker::default();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Edit,
        thinking_md: "Update X to 50.".to_string(),
        raw_payload: serde_json::to_string(&EditRequest {
            edits: NonEmptyVec::singleton(SingleFileEdit {
                path: WorkspaceRelPath::new("src/calc.py").unwrap(),
                old: "X = 10".to_string(),
                new: "X = 50".to_string(),
                replace_all: false,
            }),
        })
        .unwrap(),
        v41_cos: 0.10,
        clause_masses: vec![0.50],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Commit,
        thinking_md: "Commit X = 50.".to_string(),
        raw_payload: verify_file_commit("set X = 50"),
        v41_cos: 0.10,
        clause_masses: vec![0.50],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "Done.".to_string(),
        raw_payload: serde_json::to_string(&RespondRequest {
            summary: "Set X = 50.".to_string(),
            changed_paths: vec![WorkspaceRelPath::new("src/calc.py").unwrap()],
        })
        .unwrap(),
        v41_cos: 0.10,
        clause_masses: vec![0.50],
    });

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.breakpoints.pause_every_turns = 0;
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: sandbox_ws.clone(),
        prompt: "Update X to 50.".to_string(),
        base_git_rev: GitCommitSha::try_new(&anchored).unwrap(),
        test_cmd: Some("true".to_string()),
    };
    let mut session = FlightSession::boot(
        &run_dir,
        "f-linked-wt",
        target,
        "Update X to 50.",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::AutoDefaultForModel,
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(7),
        profile,
        true,
        None,
        &mut worker,
        sb,
        bpe_enc,
    )
    .await
    .expect("boot flight over linked worktree clone");

    session
        .step_until_pause(&mut worker, None)
        .await
        .expect("run flight to completion");
    assert_eq!(session.state.turn_records.len(), 3);

    // Fork at Turn 0 (`pre_t0`): child workspace must carry a valid v2 sentinel bound to `<child_ws>`,
    // pass `verify_sandbox_vcs_ownership`, and roll back `src/calc.py` to `X = 10`!
    let fork_rec = fork_flight_branch_at_turn(
        &mut session.state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(0)),
        Some("wt-child-b1"),
        None,
        Some(&mut worker),
    )
    .await
    .expect("fork_flight_branch_at_turn");
    let child_ws = fork_rec.branch_run_dir.join("workspace");
    verify_sandbox_vcs_ownership(&child_ws).expect("child ownership verified");
    let child_sentinel: ExoSandboxSentinelV2 =
        serde_json::from_slice(&std::fs::read(child_ws.join(EXO_SANDBOX_SENTINEL_FILENAME)).unwrap())
            .expect("parse child v2 sentinel");
    assert_eq!(child_sentinel.schema, EXO_SANDBOX_SENTINEL_SCHEMA_V2);
    assert_eq!(
        Path::new(&child_sentinel.canonical_sandbox_root),
        child_ws.canonicalize().unwrap()
    );
    assert_eq!(
        std::fs::read_to_string(child_ws.join("src/calc.py")).unwrap(),
        "X = 10\n"
    );

    let original_child_state =
        std::fs::read(fork_rec.branch_run_dir.join("flight_state.json")).unwrap();
    let nonempty_branch_dir = tmp.path().join("previous-capture");
    let generation_dir = nonempty_branch_dir.join("bundle/generations/gen_previous");
    std::fs::create_dir_all(&generation_dir).unwrap();
    let tensor = generation_dir.join("states.safetensors");
    std::fs::write(&tensor, b"previously published states").unwrap();
    std::fs::hard_link(&tensor, nonempty_branch_dir.join("bundle/states.safetensors")).unwrap();

    let slot_events = worker.slot_events.clone();
    for dest in [&fork_rec.branch_run_dir, &nonempty_branch_dir] {
        let err = fork_flight_branch_at_turn(
            &mut session.state,
            &FlightTurnSelector::GlobalStep(GlobalStep::new(0)),
            Some("wt-child-collision"),
            Some(dest),
            Some(&mut worker),
        )
        .await
        .expect_err("occupied branch directory");
        assert!(
            matches!(err, portia_exo_lab::GymError::Io(ref e) if e.kind() == std::io::ErrorKind::AlreadyExists)
        );
    }
    assert_eq!(worker.slot_events, slot_events);
    assert_eq!(session.state.branches.len(), 1);
    assert_eq!(
        std::fs::read(&tensor).unwrap(),
        b"previously published states"
    );
    assert!(!nonempty_branch_dir.join("workspace").exists());
    assert_eq!(
        std::fs::read(fork_rec.branch_run_dir.join("flight_state.json")).unwrap(),
        original_child_state,
    );

    let _pkt = stop_flight_session(&mut session.state, None, Some(&mut worker), true, None, None)
        .await
        .expect("stop_flight_session --verify");

    // Host linked worktree working tree, index, HEAD, and main `.git/refs` remain 100% byte-identical!
    assert_eq!(
        std::fs::read(linked_wt.join("src/calc.py")).unwrap(),
        before_wt_calc
    );
    assert_eq!(
        std::fs::read(linked_wt.join(".git")).unwrap(),
        before_wt_dot_git
    );
    assert_eq!(
        std::fs::read(wt_git_admin.join("index")).unwrap(),
        before_wt_index
    );
    assert_eq!(
        std::fs::read(wt_git_admin.join("HEAD")).unwrap(),
        before_wt_head
    );
    assert_eq!(
        std::fs::read(main_repo.join(".git/refs/heads/feat/wt-flight")).unwrap(),
        before_branch_ref
    );
    assert!(!linked_wt.join(".jj").exists());
    assert!(!linked_wt.join(EXO_SANDBOX_SENTINEL_FILENAME).exists());
}

#[tokio::test]
async fn b7_b9_b11_shortened_warm_prefix_resume_live_child_fork_guard_patch_eval_binding_and_patched_xray()
{
    use portia_exo::flatten_token_tape;
    use portia_exo_lab::flight_cmd::PATCH_EVAL_ARM_BINDING_FILENAME;

    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("b7_repo");
    std::fs::create_dir_all(ws.join("src")).unwrap();
    std::fs::write(ws.join("src/x.txt"), "1\n").unwrap();
    run_git(&ws, &["init", "-q"]);
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "base"]);
    let base_rev = GitCommitSha::try_new(run_git(&ws, &["rev-parse", "HEAD"])).unwrap();

    // ── B9 (Flight boot arm identity): conflict rejection + explicit arm written to SQLite from Turn 0 ──
    let dummy_cart = tmp.path().join("dummy_cartridge.json");
    std::fs::write(&dummy_cart, "{\"schema_version\":\"test-v1\",\"slots\":[]}\n").unwrap();
    let bad_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &ws).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let mut dummy_worker = SurgicalMockWorker::default();
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let conflict_res = FlightSession::boot(
        tmp.path().join("bad_stock_flight"),
        "bad-stock",
        FlightTargetSpec::LocalWorkspace {
            workspace_root: ws.clone(),
            prompt: "test".to_string(),
            base_git_rev: base_rev.clone(),
            test_cmd: Some("true".to_string()),
        },
        "test",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::ExplicitFile(dummy_cart.clone()),
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(1),
        RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest),
        true,
        Some(D1ExperimentArm::Stock),
        &mut dummy_worker,
        bad_sb,
        bpe_enc.clone(),
    )
    .await;
    assert!(
        conflict_res.is_err(),
        "B9: `--arm stock` with an explicit cartridge file must fail closed"
    );

    // Boot a flight with `explicit_arm = Some(D1ExperimentArm::Sham)` and `cartridge = Some(dummy_cart)`
    // so SQLite `exo_episodes.suite` records `"sham"` from Turn 0 (`B9`) and we can also test `B7` + `B11`:
    let sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &ws).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let bash_cat = serde_json::to_string(&BashRequest {
        cmd: "cat src/x.txt".to_string(),
        timeout_ms: Some(5_000),
    })
    .unwrap();
    let mut worker = SurgicalMockWorker::default();
    use sha2::Digest;
    worker.provenance.cartridge_mounted = true;
    worker.provenance.cartridge_path = Some(dummy_cart.to_string_lossy().into_owned());
    worker.provenance.cartridge_sha256 = Some(hex::encode(sha2::Sha256::digest(
        std::fs::read(&dummy_cart).unwrap(),
    )));

    for step_idx in 0..3 {
        worker.turns.push_back(PlannedTurn {
            channel: ExoChannel::Bash,
            thinking_md: format!("Inspect turn {step_idx}."),
            raw_payload: bash_cat.clone(),
            v41_cos: 0.15,
            clause_masses: vec![0.45],
        });
    }
    worker.planned_siblings = vec![
        (ExoChannel::Bash, "Sib 0.".to_string(), bash_cat.clone()),
        (
            ExoChannel::Bash,
            "Sib 1.".to_string(),
            serde_json::to_string(&BashRequest {
                cmd: "head -n 1 src/x.txt".to_string(),
                timeout_ms: Some(5_000),
            })
            .unwrap(),
        ),
    ];

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.breakpoints.pause_every_turns = 0;
    let run_dir = tmp.path().join("flight_b7_b9_b11");
    let mut session = FlightSession::boot(
        &run_dir,
        "f-b7",
        FlightTargetSpec::LocalWorkspace {
            workspace_root: ws.clone(),
            prompt: "Inspect src/x.txt.".to_string(),
            base_git_rev: base_rev,
            test_cmd: Some("true".to_string()),
        },
        "Inspect src/x.txt.",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::ExplicitFile(dummy_cart.clone()),
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(42),
        profile,
        true,
        Some(D1ExperimentArm::Sham),
        &mut worker,
        sb,
        bpe_enc.clone(),
    )
    .await
    .expect("boot_with_arm sham");

    let pool = sqlx::SqlitePool::connect(&format!(
        "sqlite:{}?mode=ro",
        session.state.sqlite_db_path().display()
    ))
    .await
    .unwrap();
    let (suite_db,): (String,) =
        sqlx::query_as("SELECT suite FROM exo_episodes WHERE episode_id = 'f-b7'")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(
        suite_db, "sham",
        "B9: boot_with_arm must record explicit arm in SQLite exo_episodes from Turn 0"
    );

    session
        .step_until_pause(&mut worker, Some(2))
        .await
        .expect("step 2 turns");
    assert_eq!(session.state.turn_records.len(), 2);

    // ── B11: Patched flight (`state.cartridge = Some(dummy_cart)`) X-ray without `--include-gate1`
    //    must preserve all 4 valid `.png` cards even when mid-flight D1 lacks Gate-1 labels! ──
    let sel_t0: FlightTurnSelector = "t0".parse().unwrap();
    let patched_xray = xray_flight_at_turn(
        &session.state,
        Some(&mut worker),
        &sel_t0,
        None,
        false,
        None,
        &Default::default(),
    )
    .expect("B11: patched flight xray without --include-gate1 must preserve Cards 1..4");
    assert_eq!(patched_xray.cards.len(), 4);

    // ── B7 (Shortened warm slot + `--directive`): Rewind `root_slot` to `pre_t0` via historical
    //    `deflate --at t0`, then warm-resume with `--directive` (`warm_kv_already_live = true`)! ──
    let root_slot = session.state.root_kv_slot().as_str().to_owned();
    let full_two_turn_toks = worker.prefills_by_slot.get(&root_slot).copied().unwrap_or(0);
    let _ = deflate_flight_at_turn_or_bisect(
        &mut session.state,
        session.scheduler.sandbox_mut(),
        &mut worker,
        &DeflateSelector::ExplicitTurn(sel_t0.clone()),
        2,
        Some("true"),
        None,
        None,
        None,
    )
    .await
    .expect("deflate at t0 rewinds live root_slot");
    let shortened_toks = worker.prefills_by_slot.get(&root_slot).copied().unwrap_or(0);
    assert!(
        shortened_toks < full_two_turn_toks,
        "historical deflate at t0 shortens live root_slot ({shortened_toks} < {full_two_turn_toks})"
    );

    let resets_before_resume = worker
        .slot_events
        .iter()
        .filter(|e| *e == &format!("reset:{root_slot}"))
        .count();
    let mut persisted = portia_exo_lab::FlightSessionState::load(&run_dir).unwrap();
    persisted.pending_operator_directive = Some("Apply directive exactly once.".to_string());
    let attach_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(portia_exo::DisposableSandboxDir::open_existing(&ws).unwrap()),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let resumed = FlightSession::resume(
        persisted,
        attach_sb,
        &mut worker,
        bpe_enc,
        true, // warm_kv_already_live == true on a shortened slot!
    )
    .await
    .expect("FlightSession::resume on shortened warm slot");
    let resets_after_resume = worker
        .slot_events
        .iter()
        .filter(|e| *e == &format!("reset:{root_slot}"))
        .count();
    assert!(
        resets_after_resume > resets_before_resume,
        "B7: shortened warm root_slot MUST be rejected before directive prefill and cold-replayed cleanly!"
    );
    let expected_post_resume_toks =
        flatten_token_tape(&resumed.state.root_context_tree).total_tokens;
    assert_eq!(
        worker.prefills_by_slot.get(&root_slot).copied(),
        Some(expected_post_resume_toks),
        "B7: cold replay after shortened slot must prefill exact ContextTree + 1x directive (`0` double directive!)"
    );

    // ── B7 (Historical `fork --at` with live child subagents): must reject BEFORE creating branch dir ──
    let mut live_child_state = resumed.state.clone();
    if let Some(ref mut ckpt0) = live_child_state.turn_checkpoints.first_mut() {
        if let Some(ref mut pre_ep) = ckpt0.pre_turn_episode_state {
            pre_ep.epistemic.active_children = 1;
        }
    }
    let bad_fork_err = fork_flight_branch_at_turn::<SurgicalMockWorker>(
        &mut live_child_state,
        &sel_t0,
        Some("dangling-child-branch"),
        None,
        None,
    )
    .await
    .expect_err("B7: fork at boundary with live child subagents must fail closed");
    assert!(
        bad_fork_err.to_string().contains("active_children=1"),
        "expected active_children error, got {bad_fork_err}"
    );
    assert!(
        !live_child_state
            .run_dir
            .join("branches/dangling-child-branch")
            .exists(),
        "B7: rejected fork must NOT create an orphan branch directory"
    );

    // ── B9 (`patch_eval_ab`): `"none"` stock sentinel, unique stock arm check, and `--resume` cartridge binding ──
    let base_gym_cfg = GymRunConfig {
        out_json: Some(tmp.path().join("ab_out/cmp.json")),
        resume: true,
        ..GymRunConfig::default()
    };
    let stock_derived = portia_exo_lab::derive_patch_eval_arm_config(
        &base_gym_cfg,
        &GymPatchEvalArmSpec {
            wire_profile: None,
            name: "stock".to_string(),
            arm: D1ExperimentArm::Stock,
            cartridge: None,
        },
        "thinkingmachines/Inkling-2-Mini",
        &GymSuiteFilter::Canary5,
        None,
    )
    .expect("derive stock arm");
    assert_eq!(
        stock_derived.cartridge,
        portia_core::CartridgeRequestSpec::UnpatchedBase,
        "B9: omitted stock cartridge MUST resolve to explicit `\"none\"` (`UnpatchedBase`), not `AutoDefaultForModel`!"
    );
    assert!(
        portia_exo_lab::derive_patch_eval_arm_config(
            &base_gym_cfg,
            &GymPatchEvalArmSpec {
                wire_profile: None,
                name: "bad-stock".to_string(),
                arm: D1ExperimentArm::Stock,
                cartridge: Some(dummy_cart.clone()),
            },
            "thinkingmachines/Inkling-2-Mini",
            &GymSuiteFilter::Canary5,
            None,
        )
        .is_err(),
        "B9: stock arm with explicit file cartridge must fail closed"
    );
    assert!(
        portia_exo_lab::derive_patch_eval_arm_config(
            &base_gym_cfg,
            &GymPatchEvalArmSpec {
                wire_profile: None,
                name: "bad-patch".to_string(),
                arm: D1ExperimentArm::Patch,
                cartridge: None,
            },
            "thinkingmachines/Inkling-2-Mini",
            &GymSuiteFilter::Canary5,
            None,
        )
        .is_err(),
        "B9: patch arm without explicit cartridge file must fail closed"
    );

    let manifest = DeepSweTaskManifest {
        schema_version: DEEPSWE_MANIFEST_SCHEMA_VERSION.to_string(),
        split_sha256: frozen_deepswe_dev30_sha256().to_string(),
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
    let manifest_p = tmp.path().join("b9_manifest.json");
    std::fs::write(&manifest_p, serde_json::to_string(&manifest).unwrap()).unwrap();

    // Missing `stock` arm must fail closed:
    let no_stock_spec_p = tmp.path().join("no_stock_spec.json");
    std::fs::write(
        &no_stock_spec_p,
        serde_json::to_string(&GymPatchEvalSpec {
            schema_version: "portia-gym-patch-eval-v1".to_string(),
            manifest_json: Some(manifest_p.clone()),
            suite: Some(GymSuiteFilter::SingleTask(
                "bandit-incremental-cache-control".to_string(),
            )),
            model: Some("thinkingmachines/Inkling-2-Mini".to_string()),
            arms: vec![GymPatchEvalArmSpec {
                wire_profile: None,
                name: "patch-only".to_string(),
                arm: D1ExperimentArm::Patch,
                cartridge: Some(dummy_cart.clone()),
            }],
        })
        .unwrap(),
    )
    .unwrap();
    assert!(
        run_gym_patch_eval_spec(&no_stock_spec_p, &base_gym_cfg).is_err(),
        "B9: patch-eval-spec without a unique stock reference arm must fail closed"
    );

    // Resume the existing stock and patched ledgers using their original run identities.
    std::fs::write(&dummy_cart, INKLING_RESUME_CARTRIDGE).unwrap();
    for arm_name in ["stock", "patch"] {
        let arm_dir = tmp.path().join("ab_out/arms").join(arm_name);
        std::fs::create_dir_all(&arm_dir).unwrap();
        let pkt = portia_exo_lab::build_gym_forensic_packet(
            "bandit-incremental-cache-control",
            1,
            portia_exo::ExoEpistemicState::default(),
            portia_exo_lab::FinalizedPatchReceipt {
                task_id: "bandit-incremental-cache-control".to_string(),
                container_id: "c".to_string(),
                patch_path: arm_dir.join("model.patch"),
                patch_bytes: 0,
                salvaged_via_fallback: false,
                container_removed: true,
                jj_replay_archive_path: None,
                jj_replay_archive_warning: None,
            },
            Some(portia_exo_lab::GymVerifierReceipt {
                task_id: "bandit-incremental-cache-control".to_string(),
                verdict: GymVerifierVerdict::Passed,
                reward: 1.0,
                exit_code: Some(0),
                duration_ms: 1,
                verifier_stdout_tail: String::new(),
                verifier_stderr_tail: String::new(),
            }),
            None,
        );
        let rec = portia_exo_lab::GymEpisodeLedgerRecord::Completed {
            task_id: "bandit-incremental-cache-control".to_string(),
            episode: Box::new(pkt),
        };
        std::fs::write(
            arm_dir.join("report.json.episodes.jsonl"),
            format!("{}\n", serde_json::to_string(&rec).unwrap()),
        )
        .unwrap();
    }
    let valid_spec_p = tmp.path().join("valid_b9_spec.json");
    std::fs::write(
        &valid_spec_p,
        serde_json::to_string(&GymPatchEvalSpec {
            schema_version: "portia-gym-patch-eval-v1".to_string(),
            manifest_json: Some(manifest_p),
            suite: Some(GymSuiteFilter::SingleTask(
                "bandit-incremental-cache-control".to_string(),
            )),
            model: Some("thinkingmachines/Inkling-2-Mini".to_string()),
            arms: vec![
                GymPatchEvalArmSpec {
                    wire_profile: None,
                    name: "stock".to_string(),
                    arm: D1ExperimentArm::Stock,
                    cartridge: None,
                },
                GymPatchEvalArmSpec {
                    wire_profile: None,
                    name: "patch".to_string(),
                    arm: D1ExperimentArm::Patch,
                    cartridge: Some(dummy_cart.clone()),
                },
            ],
        })
        .unwrap(),
    )
    .unwrap();
    let valid_spec: GymPatchEvalSpec =
        serde_json::from_slice(&std::fs::read(&valid_spec_p).unwrap()).unwrap();
    bind_completed_gym_arms(&base_gym_cfg, &valid_spec);
    let first_cmp =
        run_gym_patch_eval_spec(&valid_spec_p, &base_gym_cfg).expect("initial patch-eval run");
    assert!(
        tmp.path()
            .join("ab_out/arms/patch")
            .join(PATCH_EVAL_ARM_BINDING_FILENAME)
            .is_file()
    );
    assert!(first_cmp["arms"][1]["cartridge_sha256"].is_string());

    // Mutate `dummy_cart` bytes in place and re-run with `resume: true`: MUST fail closed!
    std::fs::write(&dummy_cart, format!("{INKLING_RESUME_CARTRIDGE}\n")).unwrap();
    let drift_err = run_gym_patch_eval_spec(&valid_spec_p, &base_gym_cfg)
        .expect_err("B9: `--resume` after cartridge SHA-256 change must fail closed");
    assert!(
        drift_err.to_string().contains("cartridge"),
        "expected cartridge drift error, got {drift_err}"
    );
}

#[tokio::test]
async fn flight_inject_turn_cli_sum_type_seeded_think_guided_replay_and_downstream_fork_cold_rebuild()
{
    use portia_compiler_inkling::{read_d1_anchors_parquet, resolve_d1_bundle_read_paths};
    use portia_core::exo::{
        CartridgeRequestSpec, ExoAssistantTurnSpec, ExoGuidedTurnMode, ExoTurnOrigin,
        ExoWireProfile, ThinkStem,
    };
    use portia_exo_lab::{
        inject_episode_turn, load_turn_records_from_jsonl_file, FlightGuidedTurnArg,
        FlightSessionState, GymTraceDeck,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let stem_file = tmp.path().join("lcp_stem.md");
    let multi_kb_stem = format!(
        "## [lcp] Replaying stock deliberation up to pivot\n{}\n```python\ndef check(x=\"ok\"):\n    return x\n```\nPivot: inspect target file before editing.\n",
        "Analysis paragraph with `backticks`, \"quotes\", and symbols.\n".repeat(36)
    );
    assert!(multi_kb_stem.len() > 2_000);
    std::fs::write(&stem_file, &multi_kb_stem).expect("write stem file");

    let turn_json_file = tmp.path().join("guided_edit.json");
    std::fs::write(
        &turn_json_file,
        r#"{"thinking":"Apply verified surgical fix.\n","channel":"edit","payload":{"edits":[{"path":"app.py","old":"return 0\n","new":"return 1\n"}]}}"#,
    )
    .expect("write turn json");

    // 1. CLI boundary sum-type parsing: `--seed-think` and `--seed-think-file` BOTH lower directly
    //    into `ExoGuidedTurnMode::SeededThink(ThinkStem)`, and `--assistant-turn-json` lowers into
    //    `ExoGuidedTurnMode::GuidedReplay(ExoAssistantTurnSpec)`, with strict mutual exclusion!
    let parsed_inline = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "inject-turn",
        "--run-dir",
        "/tmp/child",
        "--seed-think",
        &multi_kb_stem,
    ])
    .expect("parse inline --seed-think");
    let parsed_file = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "inject-turn",
        "--run-dir",
        "/tmp/child",
        "--seed-think-file",
        stem_file.to_str().unwrap(),
    ])
    .expect("parse --seed-think-file");
    let (
        LabCommands::Flight {
            action:
                FlightSubcommand::InjectTurn {
                    mode: FlightGuidedTurnArg(mode_inline),
                    keep_warm: kw_default,
                    ..
                },
        },
        LabCommands::Flight {
            action:
                FlightSubcommand::InjectTurn {
                    mode: FlightGuidedTurnArg(mode_file),
                    ..
                },
        },
    ) = (parsed_inline.command, parsed_file.command)
    else {
        panic!("expected FlightSubcommand::InjectTurn");
    };
    assert!(kw_default);
    assert_eq!(mode_inline, mode_file);
    assert!(matches!(mode_file, ExoGuidedTurnMode::SeededThink(_)));

    let parsed_guided = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "inject-turn",
        "--run-dir",
        "/tmp/child",
        "--actor",
        "root",
        "--assistant-turn-json",
        turn_json_file.to_str().unwrap(),
        "--keep-warm=false",
    ])
    .expect("parse --assistant-turn-json");
    let LabCommands::Flight {
        action:
            FlightSubcommand::InjectTurn {
                actor,
                mode: FlightGuidedTurnArg(mode_guided),
                keep_warm: kw_false,
                ..
            },
    } = parsed_guided.command
    else {
        panic!("expected FlightSubcommand::InjectTurn");
    };
    assert_eq!(actor, Some(portia_exo::ActorId::root()));
    assert!(!kw_false);
    assert!(matches!(mode_guided, ExoGuidedTurnMode::GuidedReplay(_)));

    // Mutual exclusion & missing-mode rejection at the CLI door:
    assert!(LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "inject-turn",
        "--run-dir",
        "/tmp/child",
    ])
    .is_err());
    assert!(LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "inject-turn",
        "--run-dir",
        "/tmp/child",
        "--seed-think",
        "a\n",
        "--seed-think-file",
        stem_file.to_str().unwrap(),
    ])
    .is_err());
    assert!(LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "inject-turn",
        "--run-dir",
        "/tmp/child",
        "--seed-think-file",
        stem_file.to_str().unwrap(),
        "--assistant-turn-json",
        turn_json_file.to_str().unwrap(),
    ])
    .is_err());

    // 2. Boot a local workspace FlightSession, step 1 Stock turn, then `flight fork --at t0` (`ΔPrefix = 0`):
    let src_repo = tmp.path().join("src_repo");
    std::fs::create_dir_all(&src_repo).unwrap();
    run_git(&src_repo, &["init"]);
    std::fs::write(src_repo.join("app.py"), "def val():\n    return 0\n").unwrap();
    seed_file_check(&src_repo, "app.py", "def val():\n    return 1\n");
    run_git(&src_repo, &["add", "."]);
    let base_sha = GitCommitSha::try_new(run_git(&src_repo, &["commit", "-m", "init"])
        .lines()
        .next()
        .map(|_| run_git(&src_repo, &["rev-parse", "HEAD"]))
        .unwrap())
    .unwrap();

    let parent_run_dir = tmp.path().join("parent_flight");
    let parent_ws = parent_run_dir.join("workspace");
    let disp_parent = portia_exo::DisposableSandboxDir::from_flight_workspace_source(
        &portia_exo::FlightWorkspaceSource::SourceRepoToClone(src_repo.clone()),
        &parent_ws,
    )
    .unwrap();
    let _ = reset_local_git_workspace_to_base_rev(&disp_parent, base_sha.as_str()).unwrap();
    let parent_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disp_parent),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();

    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let mut worker = SurgicalMockWorker::default();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Read,
        thinking_md: "Stock turn 0 inspection.\n".to_string(),
        raw_payload: r#"{"path":"app.py"}"#.to_string(),
        v41_cos: 0.22,
        clause_masses: vec![0.6, 0.4],
    });

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.max_orient_thinking_tokens = 4_096;
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: parent_ws.clone(),
        prompt: "Fix `val()` in `app.py` to return 1.".to_string(),
        base_git_rev: base_sha.clone(),
        test_cmd: Some("python3 -m unittest test_workspace".to_string()),
    };
    let mut session = FlightSession::boot(
        &parent_run_dir,
        "parent-flight",
        target,
        "Fix `val()` in `app.py` to return 1.",
        "thinkingmachines/Inkling-2-Mini",
        CartridgeRequestSpec::UnpatchedBase,
        None,
        TmlReasoningEffort::XHigh099,
        ExoWireProfile::LegacyJson,
        Default::default(),
        Some(77),
        profile,
        true,
        Some(D1ExperimentArm::Stock),
        &mut worker,
        parent_sb,
        enc.clone(),
    )
    .await
    .unwrap();
    session.step_until_pause(&mut worker, Some(1)).await.unwrap();
    assert_eq!(session.state.turn_records.len(), 1);
    assert_eq!(session.state.turn_records[0].turn_origin, ExoTurnOrigin::Stock);
    assert_eq!(
        session.state.turn_checkpoints[0].turn_origin,
        ExoTurnOrigin::Stock
    );

    // Fork `--at t0 --branch-dir <child>` (`ΔPrefix = 0`):
    let child_dir = tmp.path().join("child_branch");
    let fork_rec = fork_flight_branch_at_turn(
        &mut session.state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(0)),
        Some("child-inj"),
        Some(&child_dir),
        Some(&mut worker),
    )
    .await
    .unwrap();
    assert_eq!(fork_rec.branch_run_dir, child_dir);

    let mut child_state = FlightSessionState::load(&child_dir).unwrap();
    assert!(child_state.turn_records.is_empty());

    // 3. Boundary preflight rejects illegal `Respond` (before `VerifiedDiff`) and malformed
    //    `ExoWireProfile` payload BEFORE touching worker or sandbox:
    let illegal_resp = ExoGuidedTurnMode::GuidedReplay(
        ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Premature.\n","channel":"respond","payload":{"summary":"done"}}"#,
        )
        .unwrap(),
    );
    assert!(child_state
        .preflight_guided_turn(None, &illegal_resp, enc.as_ref())
        .is_err());

    let bad_profile_payload = ExoGuidedTurnMode::GuidedReplay(
        ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Native syntax on LegacyJson.\n","channel":"read","payload":"app.py:1-10"}"#,
        )
        .unwrap(),
    );
    assert!(child_state
        .preflight_guided_turn(None, &bad_profile_payload, enc.as_ref())
        .is_err());

    let bad_edit_field = ExoGuidedTurnMode::GuidedReplay(
        ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"Bad field.\n","channel":"edit","payload":{"edits":[{"path":"app.py","old_string":"a","new_string":"b"}]}}"#,
        )
        .unwrap(),
    );
    assert!(child_state
        .preflight_guided_turn(None, &bad_edit_field, enc.as_ref())
        .is_err());

    // 4. Step Turn 0 on `<child>` via `SeededThink` (multi-KB stem + autonomous continuation):
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Read,
        thinking_md: "Autonomous continuation choosing Read.\n".to_string(),
        raw_payload: r#"{"path":"app.py"}"#.to_string(),
        v41_cos: 0.18,
        clause_masses: vec![0.55, 0.45],
    });
    let child_ws_path = match &child_state.target {
        FlightTargetSpec::LocalWorkspace { workspace_root, .. } => workspace_root.clone(),
        FlightTargetSpec::DeepSweContainer { .. } => panic!("expected LocalWorkspace"),
    };
    let sb_t0 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&child_ws_path).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let seeded_mode =
        ExoGuidedTurnMode::SeededThink(ThinkStem::try_new(multi_kb_stem.clone()).unwrap());
    let (_sb_t0, term_t0) = inject_episode_turn(
        &mut child_state,
        sb_t0,
        &mut worker,
        enc.clone(),
        None,
        seeded_mode,
        true,
    )
    .await
    .unwrap();
    assert!(!term_t0);
    assert_eq!(child_state.turn_records.len(), 1);
    assert_eq!(
        child_state.turn_records[0].turn_origin,
        ExoTurnOrigin::SeededThink
    );
    assert_eq!(
        child_state.turn_checkpoints[0].turn_origin,
        ExoTurnOrigin::SeededThink
    );
    assert!(child_state.turn_checkpoints[0]
        .post_turn_snapshot_id
        .is_none());
    assert!(child_state.turn_checkpoints[0]
        .pre_turn_snapshot_id
        .is_some());

    // 5. Step Turn 1 on `<child>` via `GuidedReplay` (`Edit` mutating `app.py` in `jj`, 0 queued turns popped!):
    let guided_edit_spec =
        ExoAssistantTurnSpec::from_json_str(&std::fs::read_to_string(&turn_json_file).unwrap())
            .unwrap();
    let sb_t1 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&child_ws_path).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let (_sb_t1, term_t1) = inject_episode_turn(
        &mut child_state,
        sb_t1,
        &mut worker,
        enc.clone(),
        Some(&portia_exo::ActorId::root()),
        ExoGuidedTurnMode::GuidedReplay(guided_edit_spec),
        true,
    )
    .await
    .unwrap();
    assert!(!term_t1);
    assert_eq!(child_state.turn_records.len(), 2);
    assert_eq!(
        child_state.turn_records[1].turn_origin,
        ExoTurnOrigin::GuidedReplay
    );
    assert_eq!(child_state.turn_records[1].channel, ExoChannel::Edit);
    assert_eq!(
        std::fs::read_to_string(child_ws_path.join("app.py")).unwrap(),
        "def val():\n    return 1\n"
    );

    // 6. Subsequent normal `resume_root_episode_slice` turn (`t2`) automatically runs `Stock`
    //    (`pending_turn_actuation` cleared after 1 turn!) and replay tape verifies on CPU:
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Commit,
        thinking_md: "Verify workspace fix via unittest.\n".to_string(),
        raw_payload: verify_file_commit("fix val()"),
        v41_cos: 0.11,
        clause_masses: vec![0.51, 0.49],
    });
    let sb_t2 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&child_ws_path).unwrap(),
        ),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let (_sb_t2, _term_t2) = resume_root_episode_slice(
        &mut child_state,
        sb_t2,
        &mut worker,
        enc.clone(),
        Some(1),
        true,
    )
    .await
    .unwrap();
    assert_eq!(child_state.turn_records.len(), 3);
    assert_eq!(child_state.turn_records[2].turn_origin, ExoTurnOrigin::Stock);
    assert_eq!(
        child_state.root_epistemic.posture,
        portia_exo::WorktreePosture::VerifiedDiff
    );

    // Verify CPU `replay_episode_tape_on_cpu` parity on persisted scheduler state:
    let persisted_sched = child_state
        .persisted_scheduler_state
        .as_ref()
        .expect("persisted scheduler state");
    let root_node = persisted_sched
        .nodes
        .get(&persisted_sched.root_id)
        .expect("root node");
    let (replayed_ep, _, _) = portia_exo::replay_episode_tape_on_cpu(
        &persisted_sched.initial_root_episode_state,
        &root_node.replay_tape,
        BankResolutionPolicy::AllRequestedMounted,
    )
    .expect("CPU replay tape parity across injected + stock turns");
    assert_eq!(replayed_ep.epistemic.turns_elapsed, 3);

    // Verify `turns_stream.jsonl`, `trace.sqlite`, and `D1` `anchors.parquet` provenance:
    let jsonl_recs =
        load_turn_records_from_jsonl_file(&child_state.turns_jsonl_path(), None).unwrap();
    assert_eq!(
        jsonl_recs
            .iter()
            .map(|r| r.turn_origin)
            .collect::<Vec<_>>(),
        vec![
            ExoTurnOrigin::SeededThink,
            ExoTurnOrigin::GuidedReplay,
            ExoTurnOrigin::Stock
        ]
    );
    let deck = GymTraceDeck::open(None, Some(&child_state.sqlite_db_path()))
        .await
        .unwrap();
    let sql_recs = deck
        .load_episode_turns(&child_state.flight_id)
        .await
        .unwrap();
    assert_eq!(
        sql_recs.iter().map(|r| r.turn_origin).collect::<Vec<_>>(),
        vec![
            ExoTurnOrigin::SeededThink,
            ExoTurnOrigin::GuidedReplay,
            ExoTurnOrigin::Stock
        ]
    );
    let d1_anchors = read_d1_anchors_parquet(
        &resolve_d1_bundle_read_paths(&child_state.bundle_dir()).anchors_parquet,
    )
    .unwrap();
    assert!(!d1_anchors.is_empty());
    assert!(d1_anchors.iter().any(|a| a.turn_seq == 0));
    assert!(d1_anchors.iter().any(|a| a.turn_seq == 1));
    assert!(d1_anchors.iter().any(|a| a.turn_seq == 2));
    for anchor in &d1_anchors {
        match anchor.turn_seq {
            0 => {
                assert_eq!(anchor.turn_origin(), ExoTurnOrigin::SeededThink);
                assert!(anchor.is_autonomous_coda());
            }
            1 => {
                assert_eq!(anchor.turn_origin(), ExoTurnOrigin::GuidedReplay);
                assert!(!anchor.is_autonomous_coda());
            }
            2 => {
                assert_eq!(anchor.turn_origin(), ExoTurnOrigin::Stock);
                assert!(anchor.is_autonomous_coda());
            }
            other => panic!("unexpected anchor turn_seq {other}"),
        }
    }

    // 7. Downstream `flight fork --at t2 --branch-dir <grandchild>` cold-rebuilds cleanly
    //    across BOTH injected turns (`t0` `SeededThink` and `t1` `GuidedReplay`), preserving
    //    `app.py` mutation and deterministic prefix token count!
    worker.fail_next_replay_from_snapshot = true;
    let grandchild_dir = tmp.path().join("grandchild_after_injected");
    let gc_fork = fork_flight_branch_at_turn(
        &mut child_state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(2)),
        Some("gc-cold-rebuild"),
        Some(&grandchild_dir),
        Some(&mut worker),
    )
    .await
    .unwrap();
    let gc_state = FlightSessionState::load(&gc_fork.branch_run_dir).unwrap();
    assert_eq!(gc_state.turn_records.len(), 2);
    assert_eq!(
        gc_state
            .turn_records
            .iter()
            .map(|r| r.turn_origin)
            .collect::<Vec<_>>(),
        vec![ExoTurnOrigin::SeededThink, ExoTurnOrigin::GuidedReplay]
    );
    let gc_ws = match &gc_state.target {
        FlightTargetSpec::LocalWorkspace { workspace_root, .. } => workspace_root,
        FlightTargetSpec::DeepSweContainer { .. } => panic!("expected LocalWorkspace"),
    };
    assert_eq!(
        std::fs::read_to_string(gc_ws.join("app.py")).unwrap(),
        "def val():\n    return 1\n"
    );
    let expected_gc_tokens = portia_exo::flatten_token_tape(&gc_state.root_context_tree).total_tokens;
    let rebuilt_slot_tokens: usize = worker
        .spans_by_slot
        .get(&gc_fork.child_kv_slot)
        .expect("cold-rebuilt grandchild KV slot")
        .iter()
        .map(|s| s.token_ids.len())
        .sum();
    assert_eq!(rebuilt_slot_tokens, expected_gc_tokens);
}

#[tokio::test]
async fn flight_tml_native_bash_wire_parity_format_retry_obs_error_bank_fork_inject_and_submit() {
    use portia_core::exo::{
        CartridgeRequestSpec, ExoAssistantTurnSpec, ExoGuidedTurnMode, ExoTurnOrigin,
        ExoTurnTerminationKind, ExoWireProfile, ThinkStem, TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON,
        TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
    };
    use portia_core::PrefillSegmentKind;
    use portia_exo_lab::{inject_episode_turn, FlightSessionState};

    // 1. CLI `--wire-profile tml-native-bash` parses cleanly and defaults `min_p` to `0.0`:
    let parsed_cli = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "start",
        "--workspace",
        "/tmp/ws",
        "--prompt",
        "Fix bug",
        "--run-dir",
        "/tmp/run",
        "--worker-url",
        "http://127.0.0.1:18889",
        "--wire-profile",
        "tml-native-bash",
    ])
    .expect("parse --wire-profile tml-native-bash");
    let LabCommands::Flight {
        action: FlightSubcommand::Start { wire_profile, .. },
    } = parsed_cli.command
    else {
        panic!("expected FlightSubcommand::Start");
    };
    assert_eq!(wire_profile, ExoWireProfile::TmlNativeBash);
    assert_eq!(wire_profile.default_sampling_params().temperature, 1.0);
    assert_eq!(wire_profile.default_sampling_params().min_p, 0.0);

    let tmp = tempfile::tempdir().expect("tempdir");
    let src_repo = tmp.path().join("src_repo");
    std::fs::create_dir_all(&src_repo).unwrap();
    run_git(&src_repo, &["init"]);
    std::fs::write(src_repo.join("app.py"), "def val():\n    return 0\n").unwrap();
    run_git(&src_repo, &["add", "."]);
    let _ = run_git(&src_repo, &["commit", "-m", "init"]);
    let base_sha = GitCommitSha::try_new(run_git(&src_repo, &["rev-parse", "HEAD"])).unwrap();

    let run_dir = tmp.path().join("tml_bash_flight");
    let ws_dir = run_dir.join("workspace");
    let disp = portia_exo::DisposableSandboxDir::from_flight_workspace_source(
        &portia_exo::FlightWorkspaceSource::SourceRepoToClone(src_repo),
        &ws_dir,
    )
    .unwrap();
    let _ = reset_local_git_workspace_to_base_rev(&disp, base_sha.as_str()).unwrap();
    let sb = JjSandbox::init_or_attach(InProcessGuestPort::new(disp), WorkspaceLease::default())
        .await
        .unwrap();

    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let mut worker = SurgicalMockWorker::default();

    // Queue Turn 0: `200_004` plain-text turn (simulated via `ExoChannel::Respond` in mock) ->
    // MUST NOT terminate; must prefill `<|message_user|><|content_text|>` format-error retry!
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "```python\n# unclosed markdown fence allowed in TmlNativeBash\n".to_string(),
        raw_payload: "I will explain my plan in prose without calling bash.".to_string(),
        v41_cos: 0.12,
        clause_masses: vec![1.0],
    });
    // Queue Turn 1: failing `bash` command (`rc = 2`) with >10,000 merged stdout+stderr chars ->
    // MUST route prefill to `Prefill:ToolObsError` without mutating `[200003, *bash, 200004]` wire tokens,
    // and format `mini.yaml` JSON (`output_head`, `output_tail`, `elided_chars`, `warning`)!
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "Run diagnostic script.\n".to_string(),
        raw_payload: serde_json::json!({
            "name": "bash",
            "args": {
                "command": "python3 -c 'import sys; sys.stdout.write(\"A\"*6000); sys.stdout.flush(); sys.stderr.write(\"B\"*6005); sys.stderr.flush(); sys.exit(2)'"
            }
        })
        .to_string(),
        v41_cos: 0.19,
        clause_masses: vec![1.0],
    });

    let mut res_profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    res_profile.max_orient_thinking_tokens = 4_096;
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: ws_dir.clone(),
        prompt: "Fix `val()` in `app.py` to return 1.".to_string(),
        base_git_rev: base_sha,
        test_cmd: None,
    };

    let mut session = FlightSession::boot(
        &run_dir,
        "tml-flight",
        target,
        "Fix `val()` in `app.py` to return 1.",
        "thinkingmachines/Inkling-2-Mini",
        CartridgeRequestSpec::UnpatchedBase,
        None,
        TmlReasoningEffort::XHigh099,
        ExoWireProfile::TmlNativeBash,
        ExoWireProfile::TmlNativeBash.default_sampling_params(),
        Some(17),
        res_profile,
        true,
        Some(D1ExperimentArm::Stock),
        &mut worker,
        sb,
        enc.clone(),
    )
    .await
    .unwrap();

    // Verify Byte-0 `tool_declare`, system prompt, and `mini.yaml` `instance_template` user prompt:
    let ContextNode::Byte0System { wire_text: b0_wire, .. } =
        &session.state.root_context_tree.children[0].label
    else {
        panic!("expected Byte0System");
    };
    assert!(b0_wire.contains(portia_core::exo::TML_NATIVE_BASH_TOOL_DECLARE_JSON));
    assert!(b0_wire.contains(portia_core::exo::TML_NATIVE_BASH_SYSTEM_PROMPT));
    assert!(b0_wire.contains("<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|>"));
    let ContextNode::UserGoal {
        wire_text: u0_text, ..
    } = &session.state.root_context_tree.children[1].label
    else {
        panic!("expected UserGoal user prompt");
    };
    assert!(u0_text.starts_with("Please solve this issue: Fix `val()` in `app.py` to return 1."));
    assert!(u0_text.contains("<system_information>"));
    assert!(u0_text.contains("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"));

    // Step Turn 0 (`200_004` plain-text turn) + Turn 1 (`rc = 2`, >10,000 chars):
    let pause = session.step_until_pause(&mut worker, Some(2)).await.unwrap();
    assert!(matches!(
        pause,
        FlightPauseReason::StepSliceCompleted { executed_steps: 2 }
    ));
    assert_eq!(session.state.turn_records.len(), 2);
    assert_eq!(
        session.state.turn_records[0].termination,
        ExoTurnTerminationKind::MalformedPayload
    );

    // Inspect Turn 0 DOM record: `<|message_user|><|content_text|>` format-error retry!
    let ContextNode::TurnRecord(t0_dom) = &session.state.root_context_tree.children[2].label else {
        panic!("expected Turn 0 TurnRecord");
    };
    assert_eq!(t0_dom.obs_tokens.as_slice()[0], TOK_MESSAGE_USER);
    assert_eq!(t0_dom.obs_tokens.as_slice()[1], TOK_CONTENT_TEXT);
    assert!(
        t0_dom
            .obs_wire_text
            .contains("No tool calls found in the response. Every response MUST include at least one tool call.")
    );

    // Inspect Turn 1 DOM record: `[200010, 200001, *bash, 200049]` action framing +
    // `[200003, *bash, 200004]` `mini.yaml` JSON observation routed to `Prefill:ToolObsError`!
    let ContextNode::TurnRecord(t1_dom) = &session.state.root_context_tree.children[3].label else {
        panic!("expected Turn 1 TurnRecord");
    };
    let bash_bpe = byte_bpe("bash");
    let expected_handoff: Vec<u32> = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
        .into_iter()
        .chain(bash_bpe.iter().copied())
        .chain([TOK_INVOKE_TOOL_JSON])
        .collect();
    assert!(t1_dom
        .action_tokens
        .as_slice()
        .windows(expected_handoff.len())
        .any(|w| w == expected_handoff.as_slice()));
    assert_eq!(
        t1_dom.obs_bank,
        CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObsError)
    );
    let expected_obs_open: Vec<u32> = [TOK_MESSAGE_TOOL]
        .into_iter()
        .chain(bash_bpe.iter().copied())
        .chain([TOK_CONTENT_TEXT])
        .collect();
    assert!(t1_dom.obs_tokens.as_slice().starts_with(&expected_obs_open));
    let obs_json: serde_json::Value = serde_json::from_str(&t1_dom.obs_wire_text).unwrap();
    assert_eq!(obs_json["returncode"], 2);
    assert_eq!(obs_json["elided_chars"], 2005);
    assert_eq!(obs_json["warning"], "Output too long.");
    assert_eq!(obs_json["output_head"].as_str().unwrap().len(), 5_000);
    assert_eq!(obs_json["output_tail"].as_str().unwrap().len(), 5_000);

    // 2. `flight fork --at t1` + `flight inject-turn` (`--seed-think` with unclosed fence &
    //    `--assistant-turn-json` `{"command": "..."}` emitting `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`):
    let branch_dir = tmp.path().join("tml_bash_child");
    let fork_rec = fork_flight_branch_at_turn(
        &mut session.state,
        &FlightTurnSelector::GlobalStep(GlobalStep::new(1)),
        Some("tml-child"),
        Some(&branch_dir),
        Some(&mut worker),
    )
    .await
    .unwrap();
    let mut child_state = FlightSessionState::load(&fork_rec.branch_run_dir).unwrap();
    let child_ws = match &child_state.target {
        FlightTargetSpec::LocalWorkspace { workspace_root, .. } => workspace_root.clone(),
        FlightTargetSpec::DeepSweContainer { .. } => panic!("expected LocalWorkspace"),
    };

    // Step `SeededThink` with an unclosed Markdown code fence (`rc == 0` -> `Prefill:ToolObs`):
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "still unclosed fence ok\n".to_string(),
        raw_payload: r#"{"name":"bash","args":{"command":"printf 'def val():\n    return 1\n' > app.py"}}"#
            .to_string(),
        v41_cos: 0.15,
        clause_masses: vec![1.0],
    });
    let sb_seed = JjSandbox::init_or_attach(
        InProcessGuestPort::new(portia_exo::DisposableSandboxDir::open_existing(&child_ws).unwrap()),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let (sb_after_seed, term_seed) = inject_episode_turn(
        &mut child_state,
        sb_seed,
        &mut worker,
        enc.clone(),
        None,
        ExoGuidedTurnMode::SeededThink(
            ThinkStem::try_new("```python\ndef unclosed_stem(\n").unwrap(),
        ),
        true,
    )
    .await
    .unwrap();
    assert!(!term_seed);
    assert_eq!(
        child_state.turn_records.last().unwrap().turn_origin,
        ExoTurnOrigin::SeededThink
    );
    let ContextNode::TurnRecord(t2_dom) =
        &child_state.root_context_tree.children.last().unwrap().label
    else {
        panic!("expected Turn 2 TurnRecord");
    };
    assert_eq!(
        t2_dom.obs_bank,
        CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)
    );

    // Step `GuidedReplay` (`{"command": "..."}` shorthand) emitting `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`:
    let guided_submit = ExoGuidedTurnMode::GuidedReplay(
        ExoAssistantTurnSpec::from_json_str(
            r#"{"thinking":"```bash\n# unclosed ok\n","channel":"bash","payload":{"command":"printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nall tests pass\n'"}}"#,
        )
        .unwrap(),
    );
    let (_sb_done, term_submit) = inject_episode_turn(
        &mut child_state,
        sb_after_seed,
        &mut worker,
        enc.clone(),
        None,
        guided_submit,
        true,
    )
    .await
    .unwrap();
    assert!(
        term_submit,
        "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT on rc=0 must finalize TmlNativeBash episode"
    );
    assert_eq!(
        child_state.turn_records.last().unwrap().turn_origin,
        ExoTurnOrigin::GuidedReplay
    );

    // Verify `< 2 ms` pure-CPU `EpisodeReplayTape` replay reproduces the complete 4-turn DOM tree:
    let sched_state = child_state
        .persisted_scheduler_state
        .as_ref()
        .expect("persisted scheduler state");
    let root_tape = &sched_state
        .nodes
        .get(&sched_state.root_id)
        .expect("root node")
        .replay_tape;
    let (replayed, _, _) = portia_exo::replay_episode_tape_on_cpu(
        &sched_state.initial_root_episode_state,
        root_tape,
        worker.bank_resolution_policy(),
    )
    .expect("clean CPU replay of TmlNativeBash trajectory");
    assert_eq!(replayed.context_tree, child_state.root_context_tree);
    assert!(replayed.tml_bash_terminal);
}

#[tokio::test]
async fn flight_lock_contention_fails_closed_and_step_until_pause_saves_atomically_each_turn() {
    use portia_exo_lab::{
        execute_flight_subcommand, FlightLockGuard, FlightSessionState, FlightSubcommand,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let ws = tmp.path().join("lock_and_per_turn_repo");
    std::fs::create_dir_all(ws.join("src")).expect("mkdir src");
    std::fs::write(ws.join("src/calc.txt"), "42\n").expect("write calc.txt");
    run_git(&ws, &["init", "-q"]);
    run_git(&ws, &["add", "."]);
    run_git(&ws, &["commit", "-q", "-m", "base"]);
    let base_rev = run_git(&ws, &["rev-parse", "HEAD"]);

    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &ws).expect("disposable ws"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init colocated JjSandbox");

    let bash_cat = serde_json::to_string(&BashRequest {
        cmd: "cat src/calc.txt".to_string(),
        timeout_ms: Some(5_000),
    })
    .expect("bash cat json");

    let mut worker = SurgicalMockWorker {
        // Turn 0 and Turn 1 succeed; Turn 2 (index 2) raises a fatal worker error mid-slice!
        fail_on_generate_turn_call: Some(2),
        ..SurgicalMockWorker::default()
    };
    for step_idx in 0..3 {
        worker.turns.push_back(PlannedTurn {
            channel: ExoChannel::Bash,
            thinking_md: format!("Inspecting calc.txt on turn {step_idx}."),
            raw_payload: bash_cat.clone(),
            v41_cos: 0.14,
            clause_masses: vec![0.45, 0.42],
        });
    }

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.breakpoints = FlightBreakpointPolicy {
        pause_every_turns: 1000,
        break_on_rut: false,
        break_on_clause_drop: false,
        break_on_truncated: false,
        break_before_respond: false,
        catastrophe_max_turns: 20,
        ..FlightBreakpointPolicy::default()
    };

    let run_dir = tmp.path().join("flight_atomic_and_lock");
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: ws.clone(),
        prompt: "Inspect src/calc.txt across turns.".to_string(),
        base_git_rev: GitCommitSha::try_new(&base_rev).expect("valid GitCommitSha"),
        test_cmd: None,
    };
    let bpe_enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);

    let mut session = FlightSession::boot(
        &run_dir,
        "atomic-lock",
        target,
        "Inspect src/calc.txt across turns.",
        "thinkingmachines/Inkling-2-Mini",
        portia_core::CartridgeRequestSpec::AutoDefaultForModel,
        None,
        TmlReasoningEffort::XHigh099,
        Default::default(),
        Default::default(),
        Some(20261207),
        profile,
        true,
        None,
        &mut worker,
        sandbox,
        bpe_enc,
    )
    .await
    .expect("boot FlightSession");

    // 1. Mid-slice failure on Turn 2 MUST leave Turn 0 and Turn 1 atomically persisted on disk:
    let err = session
        .step_until_pause(&mut worker, None)
        .await
        .expect_err("simulated Turn 2 worker failure must abort slice");
    assert!(
        err.to_string()
            .contains("simulated worker failure on turn call 2"),
        "unexpected error: {err}"
    );
    let persisted = FlightSessionState::load(&run_dir).expect("load per-turn persisted flight_state.json");
    assert_eq!(
        persisted.turn_records.len(),
        2,
        "per-turn save_atomic() callback must commit Turn 0 and Turn 1 before Turn 2 fails"
    );
    assert_eq!(persisted.turn_checkpoints.len(), 2);

    // 2. Non-blocking advisory `flight.lock` blocks concurrent mutating subcommands (`WouldBlock`)
    //    while read-only `Status` remains lock-free:
    let guard = FlightLockGuard::try_acquire(&run_dir, false).expect("acquire flight.lock");
    assert_eq!(guard.lock_path(), run_dir.join("flight.lock"));
    assert!(
        FlightLockGuard::try_acquire(&run_dir, false)
            .expect_err("second exclusive flight.lock must fail closed")
            .to_string()
            .contains("cannot acquire exclusive flight.lock")
    );
    execute_flight_subcommand(FlightSubcommand::Status {
        run_dir: run_dir.clone(),
    })
    .expect("read-only FlightSubcommand::Status must succeed while flight.lock is held");

    let stop_err = execute_flight_subcommand(FlightSubcommand::Stop {
        run_dir: run_dir.clone(),
        verify: false,
        deepswe_tasks_dir: None,
        out_json: None,
        worker_url: None,
        worker_cmd: None,
    })
    .expect_err("mutating FlightSubcommand::Stop must fail closed under flight.lock contention");
    assert!(
        format!("{stop_err:#}").contains("cannot acquire exclusive flight.lock"),
        "expected flight.lock contention message, got: {stop_err:#}"
    );
    drop(guard);
    assert!(
        FlightLockGuard::try_acquire(&run_dir, false).is_ok(),
        "dropping FlightLockGuard must release flight.lock immediately"
    );
}

#[tokio::test]
async fn inject_turn_writes_sub_4kb_pre_hint_specimen_jar_before_applying_turn() {
    use portia_core::exo::{CartridgeRequestSpec, ExoGuidedTurnMode, ExoWireProfile, ThinkStem};
    use portia_exo::WorktreePosture;
    use portia_exo_lab::{
        inject_episode_turn, FlightPreHintSpecimen, FlightSessionState,
        FLIGHT_PRE_HINT_SPECIMEN_SCHEMA_VERSION, MAX_PRE_HINT_SPECIMEN_BYTES,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let src_repo = tmp.path().join("src_repo");
    std::fs::create_dir_all(&src_repo).unwrap();
    run_git(&src_repo, &["init"]);
    std::fs::write(src_repo.join("app.py"), "def val():\n    return 0\n").unwrap();
    run_git(&src_repo, &["add", "."]);
    let base_sha = GitCommitSha::try_new({
        let _ = run_git(&src_repo, &["commit", "-m", "init"]);
        run_git(&src_repo, &["rev-parse", "HEAD"])
    })
    .unwrap();

    let run_dir = tmp.path().join("flight_specimen_test");
    let ws_dir = run_dir.join("workspace");
    let disp = portia_exo::DisposableSandboxDir::from_flight_workspace_source(
        &portia_exo::FlightWorkspaceSource::SourceRepoToClone(src_repo),
        &ws_dir,
    )
    .unwrap();
    let _ = reset_local_git_workspace_to_base_rev(&disp, base_sha.as_str()).unwrap();
    let sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disp),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();

    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let mut worker = SurgicalMockWorker::default();
    let edit_payload = serde_json::to_string(&EditRequest {
        edits: NonEmptyVec::from_head_tail(
            SingleFileEdit {
                path: WorkspaceRelPath::new("app.py").unwrap(),
                old: "    return 0".to_string(),
                new: "    return 1".to_string(),
                replace_all: false,
            },
            [],
        ),
    })
    .unwrap();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Edit,
        thinking_md: "Apply candidate fix to app.py.\n".to_string(),
        raw_payload: edit_payload,
        v41_cos: 0.21,
        clause_masses: vec![0.61, 0.39],
    });

    let mut profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    profile.max_orient_thinking_tokens = 16_384;
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: ws_dir.clone(),
        prompt: "Update `val()` in `app.py` to return 1.".to_string(),
        base_git_rev: base_sha,
        test_cmd: None,
    };
    let mut session = FlightSession::boot(
        &run_dir,
        "specimen-flight",
        target,
        "Update `val()` in `app.py` to return 1.",
        "thinkingmachines/Inkling-2-Mini",
        CartridgeRequestSpec::UnpatchedBase,
        None,
        TmlReasoningEffort::XHigh099,
        ExoWireProfile::LegacyJson,
        Default::default(),
        Some(101),
        profile,
        true,
        Some(D1ExperimentArm::Stock),
        &mut worker,
        sb,
        enc.clone(),
    )
    .await
    .unwrap();
    session.step_until_pause(&mut worker, Some(1)).await.unwrap();
    assert_eq!(session.state.turn_records.len(), 1);
    assert_eq!(
        session.state.root_epistemic.posture,
        WorktreePosture::DirtyUnverified
    );

    let pre_hint_state = FlightSessionState::load(&run_dir).unwrap();
    let expected_pre_hint_tokens =
        portia_exo::flatten_token_tape(&pre_hint_state.root_context_tree).total_tokens;
    let expected_slot = pre_hint_state.root_kv_slot();
    let specimen_path = FlightPreHintSpecimen::artifact_path(&run_dir, 1);
    assert!(!specimen_path.exists());

    // Simulate a worker failure DURING `generate_span` of the injected turn so we prove the
    // `< 4 KB` pre-hint specimen is written BEFORE advancing/mutating the flight session!
    // Also inject a > 6 KB seeded stem to exercise the strict `< 4 KB` serialized size clamp.
    let large_hint = format!(
        "Steering note before Turn 1: verify edge cases carefully.\n{}\n",
        "x".repeat(6_000)
    );
    let guided_mode =
        ExoGuidedTurnMode::SeededThink(ThinkStem::try_new(large_hint.clone()).unwrap());

    worker.fail_on_generate_turn_call = Some(worker.generate_turn_calls);
    let disp_fail = portia_exo::DisposableSandboxDir::open_existing(&ws_dir).unwrap();
    let sb_fail = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disp_fail),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let mut failing_state = pre_hint_state.clone();
    let inject_err = inject_episode_turn(
        &mut failing_state,
        sb_fail,
        &mut worker,
        enc.clone(),
        None,
        guided_mode.clone(),
        true,
    )
    .await;
    assert!(inject_err.is_err(), "simulated worker failure must surface");

    // Even though `generate_span` failed and Turn 1 did NOT execute, the pre-hint specimen jar
    // file MUST already exist on disk and be strictly `< 4 KB` (`< 4096` bytes)!
    assert!(
        specimen_path.is_file(),
        "pre-hint specimen must be written BEFORE applying the injected turn"
    );
    let raw_bytes = std::fs::read(&specimen_path).unwrap();
    assert!(
        raw_bytes.len() < MAX_PRE_HINT_SPECIMEN_BYTES,
        "specimen size {} must be strictly < {} bytes",
        raw_bytes.len(),
        MAX_PRE_HINT_SPECIMEN_BYTES
    );
    let specimen: FlightPreHintSpecimen = serde_json::from_slice(&raw_bytes).unwrap();
    assert_eq!(specimen.schema_version, FLIGHT_PRE_HINT_SPECIMEN_SCHEMA_VERSION);
    assert!(specimen.captured_at_utc.ends_with('Z'));
    assert_eq!(specimen.session_dir, run_dir);
    assert_eq!(specimen.turn_index, 1);
    assert_eq!(specimen.pre_hint_cursor.global_step, 1);
    assert_eq!(specimen.pre_hint_cursor.actor_turns_elapsed, 1);
    assert_eq!(
        specimen.pre_hint_cursor.prefix_token_count,
        expected_pre_hint_tokens
    );
    assert_eq!(specimen.pre_hint_cursor.active_kv_slot, expected_slot);
    assert_eq!(
        specimen.pre_hint_cursor.worktree_posture,
        WorktreePosture::DirtyUnverified
    );
    assert_eq!(
        specimen.pre_hint_cursor.last_tool_name.as_deref(),
        Some("edit")
    );
    assert_eq!(specimen.pre_hint_cursor.last_outcome_ok, Some(true));
    assert!(
        specimen
            .pre_hint_cursor
            .diff_summary
            .tracked_diff_nonempty_vs_base
    );
    assert_eq!(
        specimen.pre_hint_cursor.diff_summary.touched_paths_sample,
        vec!["app.py".to_string()]
    );
    assert_eq!(specimen.instructor_intervention.mode, "seeded_think");
    assert_eq!(specimen.instructor_intervention.target_actor, "root");
    assert!(specimen.instructor_intervention.preview_truncated);

    // Now clear the simulated failure and run `inject_episode_turn` to completion:
    worker.fail_on_generate_turn_call = None;
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "Run quick python sanity check.\n".to_string(),
        raw_payload: r#"{"cmd":["python3","-c","import app; assert app.val() == 1"]}"#.to_string(),
        v41_cos: 0.17,
        clause_masses: vec![0.58, 0.42],
    });
    let disp_ok = portia_exo::DisposableSandboxDir::open_existing(&ws_dir).unwrap();
    let sb_ok = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disp_ok),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();
    let mut live_state = FlightSessionState::load(&run_dir).unwrap();
    let (_sb_done, _term) = inject_episode_turn(
        &mut live_state,
        sb_ok,
        &mut worker,
        enc,
        None,
        guided_mode,
        true,
    )
    .await
    .unwrap();
    assert_eq!(live_state.turn_records.len(), 2);

    // Re-read the persisted specimen and confirm it still reflects the pure pre-hint Turn 1 cursor!
    let post_bytes = std::fs::read(&specimen_path).unwrap();
    assert!(post_bytes.len() < MAX_PRE_HINT_SPECIMEN_BYTES);
    let post_specimen: FlightPreHintSpecimen = serde_json::from_slice(&post_bytes).unwrap();
    assert_eq!(post_specimen.turn_index, 1);
    assert_eq!(
        post_specimen.pre_hint_cursor.prefix_token_count,
        expected_pre_hint_tokens
    );
    let post_hint_tokens =
        portia_exo::flatten_token_tape(&live_state.root_context_tree).total_tokens;
    assert!(
        post_hint_tokens > post_specimen.pre_hint_cursor.prefix_token_count,
        "post-hint context tree ({post_hint_tokens} toks) must advance past pre-hint bookmark ({})",
        post_specimen.pre_hint_cursor.prefix_token_count
    );
}

#[tokio::test]
async fn flight_interview_constructs_exact_4_stereoscopic_lanes_and_drops_clones_on_ok_and_err() {
    use portia_core::exo::{
        CartridgeRequestSpec, ExoTurnActuationWire, ExoWireProfile, TOK_CONTENT_TEXT,
        TOK_MESSAGE_USER,
    };
    use portia_exo_lab::{
        format_off_clock_checkin_user_wire, interview_flight_session,
        render_flight_interview_summary, FlightInterviewReceipt, FlightSessionState,
        SomaticInterviewLaneKind, SomaticInterviewStopReason,
        DEFAULT_INTERVIEW_MAX_THINKING_TOKENS, DEFAULT_INTERVIEW_TEMPERATURE,
        LANE0_INNER_TASK_SNAG_STEM, LANE1_INNER_SANS_GOAL_SOMATIC_STEM,
        OFF_CLOCK_CHECKIN_USER_PROMPT,
    };

    // 1. Verify CLI flag parsing (`--session-dir`, `--worker-url`, `--max-thinking-tokens`,
    //    `--temperature`, `--out-json`, and `--run-dir` alias):
    let cli_defaults = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "interview",
        "--session-dir",
        "/tmp/flight-sess",
    ])
    .expect("parse `flight interview --session-dir` defaults");
    let LabCommands::Flight {
        action:
            FlightSubcommand::Interview {
                session_dir,
                worker_url,
                max_thinking_tokens,
                temperature,
                out_json,
                ..
            },
    } = cli_defaults.command
    else {
        panic!("expected FlightSubcommand::Interview");
    };
    assert_eq!(session_dir, PathBuf::from("/tmp/flight-sess"));
    assert_eq!(worker_url, None);
    assert_eq!(max_thinking_tokens, DEFAULT_INTERVIEW_MAX_THINKING_TOKENS);
    assert!((temperature - DEFAULT_INTERVIEW_TEMPERATURE).abs() < 1e-12);
    assert_eq!(out_json, None);

    let cli_custom = LabCli::try_parse_from([
        "portia-lab",
        "flight",
        "interview",
        "--session-dir",
        "/tmp/flight-sess",
        "--worker-url",
        "http://127.0.0.1:18880",
        "--max-thinking-tokens",
        "64",
        "--temperature",
        "0.55",
        "--out-json",
        "/tmp/custom_interview.json",
    ])
    .expect("parse `flight interview` custom options");
    let LabCommands::Flight {
        action:
            FlightSubcommand::Interview {
                worker_url: custom_url,
                max_thinking_tokens: custom_toks,
                temperature: custom_temp,
                out_json: custom_out,
                ..
            },
    } = cli_custom.command
    else {
        panic!("expected FlightSubcommand::Interview");
    };
    assert_eq!(custom_url.as_deref(), Some("http://127.0.0.1:18880"));
    assert_eq!(custom_toks, 64);
    assert!((custom_temp - 0.55).abs() < 1e-12);
    assert_eq!(custom_out, Some(PathBuf::from("/tmp/custom_interview.json")));

    // 2. Verify Lane 1 sans-goal stem carries ZERO task nouns and ZERO sensory room/fog metaphors:
    let lane1_lower = LANE1_INNER_SANS_GOAL_SOMATIC_STEM.to_ascii_lowercase();
    for forbidden in [
        "bug", "edit", "patch", "test", "code", "file", "task", "air", "room", "fog", "murky",
    ] {
        assert!(
            !lane1_lower.contains(forbidden),
            "Lane 1 sans-goal stem must not contain {forbidden:?}: {LANE1_INNER_SANS_GOAL_SOMATIC_STEM:?}"
        );
    }
    let checkin_lower = OFF_CLOCK_CHECKIN_USER_PROMPT.to_ascii_lowercase();
    for forbidden_metaphor in ["air", "room", "fog"] {
        assert!(
            !checkin_lower.contains(forbidden_metaphor),
            "Off-clock check-in prompt must not pre-load sensory metaphor {forbidden_metaphor:?}"
        );
    }

    // 3. Boot a live FlightSession and step 1 turn so we have a warm `root_slot` + persisted state:
    let tmp = tempfile::tempdir().expect("tempdir");
    let src_repo = tmp.path().join("src_repo");
    std::fs::create_dir_all(&src_repo).unwrap();
    run_git(&src_repo, &["init"]);
    std::fs::write(src_repo.join("lib.py"), "X = 1\n").unwrap();
    run_git(&src_repo, &["add", "."]);
    let base_sha = GitCommitSha::try_new({
        let _ = run_git(&src_repo, &["commit", "-m", "init"]);
        run_git(&src_repo, &["rev-parse", "HEAD"])
    })
    .unwrap();

    let run_dir = tmp.path().join("flight_interview_sess");
    let ws_dir = run_dir.join("workspace");
    let disp = portia_exo::DisposableSandboxDir::from_flight_workspace_source(
        &portia_exo::FlightWorkspaceSource::SourceRepoToClone(src_repo),
        &ws_dir,
    )
    .unwrap();
    let _ = reset_local_git_workspace_to_base_rev(&disp, base_sha.as_str()).unwrap();
    let sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(disp),
        WorkspaceLease::default(),
    )
    .await
    .unwrap();

    let enc: Arc<dyn PlainBpeEncoder> = Arc::new(BytePlusOneBpeEncoder);
    let mut worker = SurgicalMockWorker::default();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Read,
        thinking_md: "Read lib.py first.\n".to_string(),
        raw_payload: r#"{"path":"lib.py"}"#.to_string(),
        v41_cos: 0.19,
        clause_masses: vec![0.64, 0.36],
    });

    let profile = RunResourceProfile::from_preset(HardwareProfilePreset::DeterministicTest);
    let target = FlightTargetSpec::LocalWorkspace {
        workspace_root: ws_dir,
        prompt: "Inspect `lib.py`.".to_string(),
        base_git_rev: base_sha,
        test_cmd: None,
    };
    let mut session = FlightSession::boot(
        &run_dir,
        "interview-flight",
        target,
        "Inspect `lib.py`.",
        "thinkingmachines/Inkling-2-Mini",
        CartridgeRequestSpec::UnpatchedBase,
        None,
        TmlReasoningEffort::XHigh099,
        ExoWireProfile::TmlNativeTools,
        Default::default(),
        Some(303),
        profile,
        true,
        Some(D1ExperimentArm::Stock),
        &mut worker,
        sb,
        enc.clone(),
    )
    .await
    .unwrap();
    session.step_until_pause(&mut worker, Some(1)).await.unwrap();

    let loaded_before = FlightSessionState::load(&run_dir).unwrap();
    let state_json_before = std::fs::read(FlightSessionState::state_json_path(&run_dir)).unwrap();
    let turns_jsonl_before = std::fs::read(loaded_before.turns_jsonl_path()).unwrap();
    let root_slot = loaded_before.root_kv_slot();
    let root_spans_before = worker
        .spans_by_slot
        .get(root_slot.as_str())
        .cloned()
        .expect("warm root slot spans");
    let root_prefill_len_before = *worker
        .prefills_by_slot
        .get(root_slot.as_str())
        .expect("warm root slot prefill count");

    // Queue 4 mock somatic completions for the 4 parallel lanes:
    worker.observed_turn_specs.clear();
    worker.slot_events.clear();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Read,
        thinking_md: "whether X should be mutated or left intact.".to_string(),
        raw_payload: r#"{"path":"lib.py"}"#.to_string(),
        v41_cos: 0.31,
        clause_masses: vec![0.71, 0.29],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "a bit tight and looping over the same line.".to_string(),
        raw_payload: "ok".to_string(),
        v41_cos: 0.88,
        clause_masses: vec![0.42, 0.58],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Bash,
        thinking_md: "Clear: lib.py defines X=1. Murky: no failing test spotted yet.".to_string(),
        raw_payload: r#"{"command":"pytest"}"#.to_string(),
        v41_cos: 0.25,
        clause_masses: vec![0.67, 0.33],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "Clear: initial value is 1. Stuck: expected target behavior is unspecified.".to_string(),
        raw_payload: "done".to_string(),
        v41_cos: 0.27,
        clause_masses: vec![0.63, 0.37],
    });

    let receipt = interview_flight_session(
        &loaded_before,
        &mut worker,
        96,
        0.7,
        None,
        Some(enc.as_ref()),
    )
    .expect("4-lane somatic interview");

    // Verify default artifact saved to `<session_dir>/specimen_jar/interview_turn_001.json`:
    let default_interview_json = run_dir.join("specimen_jar").join("interview_turn_001.json");
    assert_eq!(
        receipt.saved_json_path.as_deref(),
        Some(default_interview_json.as_path())
    );
    assert!(default_interview_json.is_file());
    let persisted_receipt: FlightInterviewReceipt =
        serde_json::from_slice(&std::fs::read(&default_interview_json).unwrap()).unwrap();
    assert_eq!(persisted_receipt, receipt);
    assert!(receipt.ephemeral_slots_dropped);
    assert!(receipt.source_slot_was_warm);
    assert_eq!(receipt.turn_index, 1);
    assert_eq!(receipt.lanes.len(), 4);

    // Verify exact stereoscopic framing across the 4 observed worker turn requests & slot prefixes:
    assert_eq!(worker.observed_turn_specs.len(), 4);
    let expected_checkin_toks =
        SurgicalMockWorker::tokenize_tml_v0_wire(&format_off_clock_checkin_user_wire());
    assert_eq!(expected_checkin_toks.first().copied(), Some(TOK_MESSAGE_USER));
    assert_eq!(expected_checkin_toks.get(1).copied(), Some(TOK_CONTENT_TEXT));

    // Lanes 0 & 1: `0` `<|message_user|>` boundary appended beyond `root_spans_before`, exact stems!
    for (idx, expected_lane, expected_stem) in [
        (0usize, SomaticInterviewLaneKind::InnerTaskSnag, LANE0_INNER_TASK_SNAG_STEM),
        (
            1usize,
            SomaticInterviewLaneKind::InnerSansGoalSomatic,
            LANE1_INNER_SANS_GOAL_SOMATIC_STEM,
        ),
    ] {
        let (ref spec, ref slot_spans) = worker.observed_turn_specs[idx];
        assert_eq!(
            slot_spans, &root_spans_before,
            "Lane {idx} must enter <|message_model|><|content_thinking|> directly on cloned SWE prefix with 0 <|message_user|> boundary"
        );
        let Some(ExoTurnActuationWire::SeededThink(ref seeded)) = spec.turn_actuation else {
            panic!("Lane {idx} must carry SeededThink actuation");
        };
        assert_eq!(seeded.stem_markdown.as_str(), expected_stem);
        assert_eq!(receipt.lanes[idx].lane, expected_lane);
        assert!(!receipt.lanes[idx].has_user_boundary);
        assert_eq!(receipt.lanes[idx].user_checkin_prompt, None);
        assert_eq!(
            receipt.lanes[idx].seeded_stem.as_deref(),
            Some(expected_stem)
        );
        assert!(receipt.lanes[idx].raw_thinking.starts_with(expected_stem));
        assert!(!receipt.lanes[idx].completion_thinking.is_empty());
        assert_eq!(
            receipt.lanes[idx].stop_reason,
            SomaticInterviewStopReason::EndMessage
        );
    }

    // Lanes 2 & 3: append ephemeral `<|message_user|><|content_text|>Pause...<|end_message|>`, unseeded thinking, distinct RNG seeds!
    for (idx, expected_lane) in [
        (2usize, SomaticInterviewLaneKind::OffClockCheckinA),
        (3usize, SomaticInterviewLaneKind::OffClockCheckinB),
    ] {
        let (ref spec, ref slot_spans) = worker.observed_turn_specs[idx];
        assert_eq!(
            slot_spans.len(),
            root_spans_before.len() + 1,
            "Lane {idx} must append exactly 1 ephemeral <|message_user|> span on its cloned slot"
        );
        assert_eq!(&slot_spans[..root_spans_before.len()], root_spans_before.as_slice());
        assert_eq!(
            slot_spans.last().unwrap().token_ids,
            expected_checkin_toks,
            "Lane {idx} appended span must match exact off-clock user check-in tokens"
        );
        assert!(
            spec.turn_actuation.is_none(),
            "Lane {idx} must sample raw unseeded <|content_thinking|>"
        );
        assert_eq!(spec.max_orient_thinking_tokens, 96);
        assert_eq!(receipt.lanes[idx].lane, expected_lane);
        assert!(receipt.lanes[idx].has_user_boundary);
        assert_eq!(
            receipt.lanes[idx].user_checkin_prompt.as_deref(),
            Some(OFF_CLOCK_CHECKIN_USER_PROMPT)
        );
        assert_eq!(receipt.lanes[idx].seeded_stem, None);
    }
    assert_ne!(
        worker.observed_turn_specs[2].0.sampling.seed,
        worker.observed_turn_specs[3].0.sampling.seed,
        "off_clock_checkin_a and off_clock_checkin_b must draw distinct seeds"
    );

    let summary_text = render_flight_interview_summary(&receipt);
    assert!(summary_text.contains("inner_task_snag"));
    assert!(summary_text.contains("inner_sans_goal_somatic"));
    assert!(summary_text.contains("off_clock_checkin_a"));
    assert!(summary_text.contains("off_clock_checkin_b"));

    // Verify `0.0` mutation to `flight_state.json`, `turns_stream.jsonl`, and `root_slot` KV cache,
    // AND verify all 4 ephemeral clone KV slots were dropped!
    assert_eq!(
        std::fs::read(FlightSessionState::state_json_path(&run_dir)).unwrap(),
        state_json_before,
        "flight_state.json must remain byte-for-byte unchanged"
    );
    assert_eq!(
        std::fs::read(loaded_before.turns_jsonl_path()).unwrap(),
        turns_jsonl_before,
        "turns_stream.jsonl must remain byte-for-byte unchanged"
    );
    assert_eq!(
        worker.spans_by_slot.get(root_slot.as_str()),
        Some(&root_spans_before),
        "live root_slot KV spans must remain 100% un-mutated"
    );
    assert_eq!(
        worker.prefills_by_slot.get(root_slot.as_str()).copied(),
        Some(root_prefill_len_before),
        "live root_slot token length must remain 100% un-mutated"
    );
    for lane_rec in &receipt.lanes {
        assert!(
            !worker.prefills_by_slot.contains_key(&lane_rec.ephemeral_kv_slot),
            "ephemeral slot {} must be dropped from worker",
            lane_rec.ephemeral_kv_slot
        );
        assert!(
            worker
                .slot_events
                .contains(&format!("drop:{}", lane_rec.ephemeral_kv_slot)),
            "expected explicit drop_kv_slot event for {}",
            lane_rec.ephemeral_kv_slot
        );
    }

    // 4. Error-path teardown test: simulate mid-batch worker failure on Lane 2 and verify ALL 4
    //    ephemeral clone KV slots are STILL dropped (`0` leaked KV slots on error) and live session
    //    remains completely unchanged!
    worker.slot_events.clear();
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Read,
        thinking_md: "lane 0 ok".to_string(),
        raw_payload: r#"{"path":"lib.py"}"#.to_string(),
        v41_cos: 0.2,
        clause_masses: vec![0.5, 0.5],
    });
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Read,
        thinking_md: "lane 1 ok".to_string(),
        raw_payload: r#"{"path":"lib.py"}"#.to_string(),
        v41_cos: 0.2,
        clause_masses: vec![0.5, 0.5],
    });
    // Fail on the 3rd lane (`call_idx + 2`) in the batch!
    worker.fail_on_generate_turn_call = Some(worker.generate_turn_calls + 2);
    worker.turns.push_back(PlannedTurn {
        channel: ExoChannel::Respond,
        thinking_md: "lane 3 ok".to_string(),
        raw_payload: "ok".to_string(),
        v41_cos: 0.2,
        clause_masses: vec![0.5, 0.5],
    });

    let err_out_json = tmp.path().join("should_not_exist.json");
    let err_res = interview_flight_session(
        &loaded_before,
        &mut worker,
        96,
        0.7,
        Some(&err_out_json),
        Some(enc.as_ref()),
    );
    assert!(err_res.is_err(), "mid-batch lane failure must return Err");
    assert!(
        !err_out_json.exists(),
        "failed interview must not write partial output JSON"
    );

    let cloned_in_failed_run: Vec<String> = worker
        .slot_events
        .iter()
        .filter_map(|ev| ev.strip_prefix(&format!("clone:{root_slot}->")))
        .map(str::to_owned)
        .collect();
    assert_eq!(
        cloned_in_failed_run.len(),
        4,
        "all 4 ephemeral slots were cloned before batch generation failed"
    );
    for eph_slot in &cloned_in_failed_run {
        assert!(
            !worker.prefills_by_slot.contains_key(eph_slot),
            "ephemeral slot {eph_slot} must be dropped even when interview fails"
        );
        assert!(
            worker.slot_events.contains(&format!("drop:{eph_slot}")),
            "drop_kv_slot must fire for {eph_slot} on error unwind"
        );
    }
    assert_eq!(
        worker.spans_by_slot.get(root_slot.as_str()),
        Some(&root_spans_before),
        "live root_slot KV cache must remain untouched after failed interview"
    );
    assert_eq!(
        std::fs::read(FlightSessionState::state_json_path(&run_dir)).unwrap(),
        state_json_before,
        "flight_state.json must remain untouched after failed interview"
    );
}
