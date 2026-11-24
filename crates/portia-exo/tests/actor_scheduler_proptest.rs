//! Coalgebraic Parent-Hub `ActorScheduler` integration & stateful `proptest` suite (`Station U3`):
//! - `ExactPythonModelShadowWorker` mirroring Python `engine.py` / `step_batcher.py` token-for-token
//!   with strict `SnapshotId` `seq_len == prefix_unchanged_tokens` assertions across `Rewind`, `Fold`,
//!   `CachedClone`, and `Fork(Speculative)` `generate_deflated_siblings`,
//! - Double-blind `@scaffold -> SpecTester ⋈ Implementer -> OctoMerge -> Reviewer -> Verify -> Respond`,
//! - `PayloadTruncated` recovery, `SoftHighWater -> HardFoldRequired -> Fold -> Normal` context pressure,
//!   `SuspendedOnParent` `Fork` seal + woken supervisor budget auto-resume, `Escalate` subtree cancel,
//!   and `kv_slot_prefix` non-eviction.

use portia_core::exo::{
    Collar4SpliceWireSpec, ExoChannel, ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest,
    ExoForkKind, ExoRoleEnvelope, ExoSpliceReceipt, KvSlotId, ReplaySuffixSpan, SnapshotId,
    TmlReasoningEffort, Visit41DeflationWireSpec, TOK_CONTENT_TEXT, TOK_CONTENT_THINKING,
    TOK_CONTENT_TOOL_ERROR, TOK_CONTENT_XML, TOK_END_MESSAGE, TOK_MESSAGE_MODEL,
    TOK_MESSAGE_SYSTEM, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol,
};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoRoleStance, KvPrefillDisposition, LotlNormalizedWireChunk, PenOwner,
};
use portia_exo::sandbox::{InProcessGuestPort, JjSandbox};
use portia_exo::scheduler::{
    find_overlapping_owned_path, validate_disjoint_sibling_leases, ActorNodeId, ActorRunStatus,
    ActorScheduler, ActorSchedulerConfig, EXO_DOORWAY_CHARTER_MAX_TOKENS,
};
use portia_exo::{
    build_cross_role_reprefill_spans, extract_clause_token_spans, flatten_token_tape,
    legal_channels, resolve_tokenizer_json_in_cache_root, ActorId, BashRequest,
    BytePlusOneBpeEncoder, CommitRequest, ContextPressure, EditRequest, EscalateRequest,
    ForkBootMode, ForkRequest, HfPlainBpeEncoder, LineSpanSpec, MsgParentRequest,
    MsgSubagentRequest, NonEmptyVec, OwnedPathSet, PlainBpeEncoder, ReadRequest, RespondRequest,
    RewindRequest, SingleFileEdit, SubtaskSpec, TurnId, WorkspaceLease, WorkspaceRelPath,
    WorktreePosture,
};
use portia_runtime::{
    CaptureRequest, ClonedKvSlotOutcome, ConsumeTokenOutcome, GeneratedSpanOutcome,
    InactiveSlotsPagedOutcome, PrefillOutcome, ReplayedSnapshotOutcome, Result as RuntimeResult,
    SampledTokenOutcome, SplicedKvSlotOutcome, WorkerTransport,
};
use proptest::prelude::*;
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

#[derive(Debug, Clone)]
struct ScriptedTurn {
    channel: ExoChannel,
    payload_json_or_text: String,
    thinking_md: String,
    payload_truncated: bool,
}

impl ScriptedTurn {
    fn json<T: serde::Serialize>(channel: ExoChannel, req: &T) -> Self {
        Self {
            channel,
            payload_json_or_text: serde_json::to_string(req).expect("serialize tool request"),
            thinking_md: format!("Deliberating before `{channel}`.\nNext: {channel}"),
            payload_truncated: false,
        }
    }

    fn text(channel: ExoChannel, raw: impl Into<String>) -> Self {
        Self {
            channel,
            payload_json_or_text: raw.into(),
            thinking_md: format!("Deliberating before `{channel}`.\nNext: {channel}"),
            payload_truncated: false,
        }
    }

    fn truncated(channel: ExoChannel, partial: impl Into<String>) -> Self {
        Self {
            channel,
            payload_json_or_text: partial.into(),
            thinking_md: format!("Deliberating before `{channel}`.\nNext: {channel}"),
            payload_truncated: true,
        }
    }
}

/// Tokenize `tml_v0` framed wire text mirroring Python `tokenize_tml_v0_wire_text` (`engine.py`).
fn tokenize_tml_v0_wire(wire: &str, enc: &dyn PlainBpeEncoder) -> Vec<u32> {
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

    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < wire.len() {
        let rest = &wire[pos..];
        let (role_str, role_tok) = role_openers
            .iter()
            .copied()
            .find(|(tag, _)| rest.starts_with(tag))
            .unwrap_or_else(|| {
                panic!(
                    "expected role opener at offset {pos}: {:?}",
                    &rest[..rest.len().min(48)]
                )
            });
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

#[derive(Debug, Clone, Default)]
struct ShadowSlotState {
    tokens: Vec<u32>,
    snapshots: BTreeMap<SnapshotId, Vec<u32>>,
    prefill_chunks: Vec<String>,
}

/// Exact stateful shadow of Python `InklingEngine` (`engine.py` + `step_batcher.py`) enforcing
/// strict `SnapshotId` existence and `seq_len == prefix_unchanged_tokens` on every `Rewind`,
/// `Fold`, `CachedClone`, and `Speculative` deflated sibling turn.
struct ExactPythonModelShadowWorker {
    enc: Arc<dyn PlainBpeEncoder>,
    active_slot: String,
    slots: BTreeMap<String, ShadowSlotState>,
    scripts_by_slot: BTreeMap<String, VecDeque<ScriptedTurn>>,
    cloned_pairs: Vec<(String, String)>,
    cloned_with_role_calls: Vec<(String, String, Option<CartridgeBank>, Vec<ReplaySuffixSpan>)>,
    batched_span_slots: Vec<Vec<String>>,
    deflated_requests: Vec<(String, usize, Option<Visit41DeflationWireSpec>)>,
    observed_deflators_by_slot: BTreeMap<String, Vec<Option<Visit41DeflationWireSpec>>>,
    observed_role_banks_by_slot: BTreeMap<String, Vec<CartridgeBank>>,
    observed_fold_huds_by_slot: BTreeMap<String, Vec<String>>,
    observed_splices: Vec<(String, Collar4SpliceWireSpec)>,
    dropped_slots: Vec<String>,
    page_call_count: usize,
    max_observed_resident_gpu_slots: usize,
    support_deflated_siblings: bool,
}

impl ExactPythonModelShadowWorker {
    fn new(enc: Arc<dyn PlainBpeEncoder>) -> Self {
        Self {
            enc,
            active_slot: "default".to_string(),
            slots: BTreeMap::new(),
            scripts_by_slot: BTreeMap::new(),
            cloned_pairs: Vec::new(),
            cloned_with_role_calls: Vec::new(),
            batched_span_slots: Vec::new(),
            deflated_requests: Vec::new(),
            observed_deflators_by_slot: BTreeMap::new(),
            observed_role_banks_by_slot: BTreeMap::new(),
            observed_fold_huds_by_slot: BTreeMap::new(),
            observed_splices: Vec::new(),
            dropped_slots: Vec::new(),
            page_call_count: 0,
            max_observed_resident_gpu_slots: 0,
            support_deflated_siblings: true,
        }
    }

    fn new_byte_bpe() -> Self {
        Self::new(Arc::new(BytePlusOneBpeEncoder))
    }

    fn push_turn(&mut self, actor_or_slot: &str, turn: ScriptedTurn) {
        let key = ActorId::new(actor_or_slot)
            .map(|a| a.to_workspace_slug())
            .unwrap_or_else(|_| actor_or_slot.to_string());
        self.scripts_by_slot.entry(key).or_default().push_back(turn);
    }

    fn push_json<T: serde::Serialize>(&mut self, actor: &str, channel: ExoChannel, req: &T) {
        self.push_turn(actor, ScriptedTurn::json(channel, req));
    }

    fn push_text(&mut self, actor: &str, channel: ExoChannel, raw: impl Into<String>) {
        self.push_turn(actor, ScriptedTurn::text(channel, raw));
    }

    fn slot_tokens(&self, slot: &str) -> &[u32] {
        self.slots
            .get(slot)
            .map_or(&[], |s| s.tokens.as_slice())
    }

    fn prefills(&self, slot: &str) -> &[String] {
        self.slots
            .get(slot)
            .map_or(&[], |s| s.prefill_chunks.as_slice())
    }

    fn synthesize_turn_output(
        &self,
        spec: &ExoIsaTurnRequestSpec,
        scripted: ScriptedTurn,
        base_seq_len: usize,
    ) -> (ExoIsaTurnOutput, Vec<u32>) {
        assert!(
            spec.branches.iter().any(|b| b.channel == scripted.channel),
            "scripted channel `{}` is NOT open in spec.branches {:?} (slot={:?})",
            scripted.channel,
            spec.branches.iter().map(|b| b.channel).collect::<Vec<_>>(),
            spec.kv_slot
        );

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
        if payload_toks.is_empty() {
            payload_toks.push(33);
        }
        let turn_complete_toks = if scripted.payload_truncated {
            vec![TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
        } else {
            payload_toks.push(TOK_END_MESSAGE);
            vec![TOK_MODEL_END_SAMPLING]
        };
        let payload_text = if scripted.payload_truncated {
            scripted.payload_json_or_text.clone()
        } else {
            format!("{}<|end_message|>", scripted.payload_json_or_text)
        };
        let complete_text = if scripted.payload_truncated {
            "<|end_message|><|content_model_end_sampling|>".to_string()
        } else {
            "<|content_model_end_sampling|>".to_string()
        };

        let raw_spans = vec![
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
                consumer_bank: if scripted.payload_truncated {
                    CartridgeBank::ExoPayload(scripted.channel)
                } else {
                    CartridgeBank::Base
                },
                text: payload_text,
                token_ids: payload_toks,
            },
            PenSpanRecord {
                step_index: 5,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: complete_text,
                token_ids: turn_complete_toks,
            },
        ];

        let effective_spans = if spec.strip_completed_thinking_from_kv {
            InklingExoIsaProtocol::strip_completed_thinking_spans(&raw_spans, spec.orient_bank)
        } else {
            raw_spans
        };
        let appended: Vec<u32> = effective_spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();
        let seq_len_after = base_seq_len + appended.len();
        (
            ExoIsaTurnOutput {
                channel: scripted.channel,
                pre_plan_channel: None,
                orient_thinking_md: scripted.thinking_md,
                plan_section_md: None,
                raw_payload: scripted.payload_json_or_text,
                injected_hud: None,
                thinking_truncated: false,
                payload_truncated: scripted.payload_truncated,
                spans: effective_spans,
                seq_len_after,
                captured_sites: BTreeMap::new(),
                l23_clause_attn_mass: Vec::new(),
                v41_whitened_max_lag4_cos: None,
                visit41_anchor_id: None,
                states_blob_sha256: None,
            },
            appended,
        )
    }
}

impl WorkerTransport for ExactPythonModelShadowWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        BankResolutionPolicy::AllRequestedMounted
    }

    fn reset_session(&mut self) -> RuntimeResult<()> {
        self.slots.remove(&self.active_slot);
        Ok(())
    }

    fn reset_task_state(&mut self) -> RuntimeResult<()> {
        Ok(())
    }

    fn select_kv_slot(&mut self, kv_slot: &str) {
        self.active_slot = kv_slot.to_string();
    }

    fn clone_kv_slot(&mut self, src_slot: &str, dst_slot: &str) -> RuntimeResult<bool> {
        let cloned = self.slots.get(src_slot).cloned().unwrap_or_default();
        let existed = self.slots.contains_key(src_slot);
        self.slots.insert(dst_slot.to_string(), cloned);
        self.cloned_pairs
            .push((src_slot.to_string(), dst_slot.to_string()));
        Ok(existed)
    }

    fn clone_kv_slot_with_role(
        &mut self,
        src_slot: &str,
        dst_slot: &str,
        dst_role_bank: Option<CartridgeBank>,
        reprefill_spans: Vec<ReplaySuffixSpan>,
    ) -> RuntimeResult<ClonedKvSlotOutcome> {
        let existed = self.slots.contains_key(src_slot) || !reprefill_spans.is_empty();
        let tokens: Vec<u32> = reprefill_spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();
        let seq_len = tokens.len();
        self.slots.insert(
            dst_slot.to_string(),
            ShadowSlotState {
                tokens,
                snapshots: BTreeMap::new(),
                prefill_chunks: Vec::new(),
            },
        );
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
            reprefilled: dst_role_bank.is_some() && seq_len > 0,
            seq_len,
        })
    }

    fn drop_kv_slot(&mut self, kv_slot: &str) -> RuntimeResult<bool> {
        self.dropped_slots.push(kv_slot.to_string());
        Ok(self.slots.remove(kv_slot).is_some())
    }

    fn page_inactive_slots(
        &mut self,
        active_kv_slots: Vec<KvSlotId>,
    ) -> RuntimeResult<InactiveSlotsPagedOutcome> {
        self.page_call_count += 1;
        self.max_observed_resident_gpu_slots = self
            .max_observed_resident_gpu_slots
            .max(active_kv_slots.len());
        let paged_to_cpu_slots: Vec<KvSlotId> = self
            .slots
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
            self.slots.remove(&self.active_slot);
        }
        let toks = tokenize_tml_v0_wire(chunk.as_str(), self.enc.as_ref());
        let slot = self.slots.entry(self.active_slot.clone()).or_default();
        slot.tokens.extend_from_slice(&toks);
        slot.prefill_chunks.push(chunk.into_inner());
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
        assert!(
            spec.save_post_turn_snapshot.is_none(),
            "save_post_turn_snapshot must be None so live Rewind never hits pre-obs seq_len mismatch"
        );
        let slot_key = spec
            .kv_slot
            .as_ref()
            .map_or_else(|| self.active_slot.clone(), |s| s.as_str().to_string());
        self.observed_role_banks_by_slot
            .entry(slot_key.clone())
            .or_default()
            .push(spec.role_stance_bank);
        self.observed_deflators_by_slot
            .entry(slot_key.clone())
            .or_default()
            .push(spec.visit41_deflator.clone());
        if let Some(fold_hud) = spec
            .branches
            .iter()
            .find(|b| b.channel == ExoChannel::Fold)
            .and_then(|b| b.prefill_hud_text.clone())
        {
            self.observed_fold_huds_by_slot
                .entry(slot_key.clone())
                .or_default()
                .push(fold_hud);
        }

        let scripted = self
            .scripts_by_slot
            .get_mut(&slot_key)
            .and_then(VecDeque::pop_front)
            .unwrap_or_else(|| panic!("no scripted turn queued for slot `{slot_key}`"));

        let base_len = self.slot_tokens(&slot_key).len();
        if let Some(ref pre_snap) = spec.save_pre_turn_snapshot {
            let slot = self.slots.entry(slot_key.clone()).or_default();
            let cur = slot.tokens.clone();
            slot.snapshots.insert(pre_snap.clone(), cur);
        }

        let (out, appended) = self.synthesize_turn_output(&spec, scripted, base_len);
        self.slots
            .entry(slot_key)
            .or_default()
            .tokens
            .extend_from_slice(&appended);
        Ok(out)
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
        specs
            .into_iter()
            .map(|spec| self.generate_span(spec, capture))
            .collect()
    }

    fn generate_deflated_siblings(
        &mut self,
        request: ExoDeflatedSiblingsRequest,
    ) -> RuntimeResult<ExoDeflatedSiblingsReply> {
        request.validate()?;
        if !self.support_deflated_siblings {
            return Err(portia_runtime::WorkerFatalError::UnknownOp {
                op: "generate_deflated_siblings".to_string(),
            }
            .into());
        }
        let base_slot = request
            .base_turn
            .kv_slot
            .as_ref()
            .map_or_else(|| self.active_slot.clone(), |s| s.as_str().to_string());
        let shared_prefix_seq_len = self.slot_tokens(&base_slot).len();
        self.deflated_requests.push((
            base_slot.clone(),
            request.k_siblings,
            request.whitener_spec.clone(),
        ));

        // Pop each sibling's Turn-0 script in slot order without mutating `self.slots` (mirroring
        // Python's ephemeral `SharedPrefixRadixBranchCache`!).
        let prefix = base_slot
            .rsplit_once('+')
            .map(|(p, _)| format!("{p}+"))
            .unwrap_or_default();
        let mut sib_slots: Vec<String> = self
            .slots
            .keys()
            .filter(|k| {
                if prefix.is_empty() {
                    !self.scripts_by_slot.get(*k).is_none_or(VecDeque::is_empty)
                } else {
                    k.starts_with(&prefix)
                        && !self.scripts_by_slot.get(*k).is_none_or(VecDeque::is_empty)
                }
            })
            .cloned()
            .collect();
        if sib_slots.len() != request.k_siblings {
            sib_slots = self
                .scripts_by_slot
                .iter()
                .filter(|(_, q)| !q.is_empty())
                .map(|(k, _)| k.clone())
                .take(request.k_siblings)
                .collect();
        }
        assert_eq!(sib_slots.len(), request.k_siblings);

        let mut siblings = Vec::with_capacity(request.k_siblings);
        let mut basis_vectors = Vec::with_capacity(request.k_siblings);
        for (idx, s_slot) in sib_slots.iter().enumerate() {
            assert_eq!(
                self.slot_tokens(s_slot),
                self.slot_tokens(&base_slot),
                "Speculative sibling `{s_slot}` prefix diverged from `{base_slot}`!"
            );
            let scripted = self
                .scripts_by_slot
                .get_mut(s_slot)
                .and_then(VecDeque::pop_front)
                .unwrap_or_else(|| panic!("missing Turn-0 speculative script for `{s_slot}`"));
            let (out, _) =
                self.synthesize_turn_output(&request.base_turn, scripted, shared_prefix_seq_len);
            siblings.push(out);
            let mut row = vec![0.0_f32; 8];
            row[idx % 8] = 1.0;
            basis_vectors.push(row);
        }

        Ok(ExoDeflatedSiblingsReply {
            siblings,
            stem_token_counts: vec![16; request.k_siblings],
            basis_rank: request.k_siblings,
            shared_prefix_seq_len,
            max_pairwise_whitened_abs_cos: 0.0,
            basis_safetensors_path: None,
            basis_vectors,
            basis_blob_sha256: None,
        })
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        let slot = self.slots.get_mut(&self.active_slot).unwrap_or_else(|| {
            panic!("ReplayFromSnapshot on unknown slot `{}`", self.active_slot)
        });
        let saved = slot
            .snapshots
            .get(&snapshot_id)
            .unwrap_or_else(|| {
                panic!(
                    "ReplayFromSnapshot missing snapshot `{snapshot_id}` on slot `{}` (known: {:?})",
                    self.active_slot,
                    slot.snapshots.keys().collect::<Vec<_>>()
                )
            })
            .clone();
        assert_eq!(
            saved.len(),
            prefix_unchanged_tokens,
            "ReplayFromSnapshot prefix_unchanged_tokens ({prefix_unchanged_tokens}) != snapshot `{snapshot_id}` seq_len ({}) on slot `{}`",
            saved.len(),
            self.active_slot
        );
        slot.tokens = saved;
        let mut replayed = 0usize;
        for sp in &suffix_spans {
            replayed += sp.token_ids.len();
            slot.tokens.extend_from_slice(&sp.token_ids);
        }
        let seq_len_after = slot.tokens.len();
        if let Some(post_snap) = save_post_replay_snapshot {
            let cur = slot.tokens.clone();
            slot.snapshots.insert(post_snap, cur);
        }
        Ok(ReplayedSnapshotOutcome {
            snapshot_id,
            prefix_unchanged_tokens,
            replayed_suffix_tokens: replayed,
            seq_len_after,
        })
    }

    fn splice_kv_slot(
        &mut self,
        splice: Collar4SpliceWireSpec,
        replacement_spans: Vec<ReplaySuffixSpan>,
        save_post_splice_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<SplicedKvSlotOutcome> {
        let slot = self.slots.entry(self.active_slot.clone()).or_default();
        let old_len = slot.tokens.len();
        assert!(
            splice.prefix_unchanged_tokens <= old_len,
            "splice prefix_unchanged_tokens ({}) > slot `{}` seq_len ({old_len})",
            splice.prefix_unchanged_tokens,
            self.active_slot
        );
        assert!(
            splice.old_suffix_start_token <= old_len,
            "splice old_suffix_start_token ({}) > slot `{}` seq_len ({old_len})",
            splice.old_suffix_start_token,
            self.active_slot
        );
        let recompute_from = splice
            .prefix_unchanged_tokens
            .saturating_sub(splice.collar_tokens);
        slot.tokens.truncate(recompute_from);
        for span in &replacement_spans {
            slot.tokens.extend_from_slice(&span.token_ids);
        }
        let seq_len_after = slot.tokens.len();
        if let Some(post_snap) = save_post_splice_snapshot {
            let cur = slot.tokens.clone();
            slot.snapshots.insert(post_snap, cur);
        }
        self.observed_splices
            .push((self.active_slot.clone(), splice));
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

/// Assert that every live actor's `ContextTree` flattened token tape matches its worker KV slot
/// token-for-token!
fn assert_live_slots_match_dom<P: portia_exo::sandbox::GuestExecPort>(
    scheduler: &ActorScheduler<P>,
    worker: &ExactPythonModelShadowWorker,
) {
    for (actor_id, node) in scheduler.nodes() {
        if !matches!(
            node.status,
            ActorRunStatus::Runnable
                | ActorRunStatus::WaitingForChildren
                | ActorRunStatus::SuspendedOnParent
        ) {
            continue;
        }
        let dom_tokens: Vec<u32> = flatten_token_tape(&node.episode.context_tree)
            .spans
            .into_iter()
            .flat_map(|s| s.token_ids)
            .collect();
        let kv_tokens = worker.slot_tokens(node.kv_slot.as_str());
        assert_eq!(
            dom_tokens,
            kv_tokens,
            "DOM token tape ({} toks) != worker KV slot `{}` ({} toks) for actor `{actor_id}`",
            dom_tokens.len(),
            node.kv_slot,
            kv_tokens.len()
        );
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
    OwnedPathSet::Prefixes(
        paths
            .iter()
            .map(|p| WorkspaceRelPath::new(*p).expect("rel path"))
            .collect(),
    )
}

fn single_edit(path: &str, old: &str, new: &str) -> EditRequest {
    EditRequest {
        edits: NonEmptyVec::singleton(SingleFileEdit {
            path: WorkspaceRelPath::new(path).expect("path"),
            old: old.to_string(),
            new: new.to_string(),
            replace_all: false,
        }),
    }
}

fn read_span(path: &str, lo: usize, hi: usize) -> ReadRequest {
    ReadRequest {
        spans: NonEmptyVec::singleton(LineSpanSpec {
            path: WorkspaceRelPath::new(path).expect("path"),
            lo: Some(lo),
            hi: Some(hi),
        }),
    }
}

fn respond_ok(summary: &str, paths: &[&str]) -> RespondRequest {
    RespondRequest {
        summary: summary.to_string(),
        changed_paths: paths
            .iter()
            .map(|p| WorkspaceRelPath::new(*p).expect("path"))
            .collect(),
    }
}

fn subtask(
    name: &str,
    role_stance: ExoRoleStance,
    boot_mode: ForkBootMode,
    owned_paths: OwnedPathSet,
    contract: &str,
) -> SubtaskSpec {
    SubtaskSpec {
        name: name.to_string(),
        role_stance,
        boot_mode,
        owned_paths,
        contract: contract.to_string(),
    }
}

fn commit_true(msg: &str) -> CommitRequest {
    CommitRequest {
        message: msg.to_string(),
        verify_cmd: NonEmptyVec::singleton("true".to_string()),
    }
}

fn msg_parent_req(intent: &str, blocking: bool) -> MsgParentRequest {
    MsgParentRequest {
        intent: intent.to_string(),
        symbol: None,
        sig: None,
        blocking,
    }
}

#[tokio::test]
async fn double_blind_octo_merge_reviewer_dirty_check_fail_and_kv_slot_prefix_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[
            ("src/__init__.py", ""),
            ("src/api.py", "def weighted_sum(items: list[int]) -> int:\n    return 0\n"),
            ("tests/__init__.py", ""),
        ],
    );
    let sandbox =
        JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
            .await
            .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Edit,
        &single_edit(
            "src/api.py",
            "    return 0",
            "    \"\"\"Return sum((i + 1) * x for i, x in enumerate(items)).\"\"\"\n    raise NotImplementedError",
        ),
    );
    worker.push_json(
        "root",
        ExoChannel::Commit,
        &CommitRequest {
            message: "@scaffold contract".to_string(),
            verify_cmd: NonEmptyVec::from_head_tail(
                "python3".to_string(),
                ["-m".into(), "py_compile".into(), "src/api.py".into()],
            ),
        },
    );
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                subtask("tests/spec", ExoRoleStance::SpecTester, ForkBootMode::DoorwayFresh, owned_prefixes(&["tests"]), "Write tests/test_api.py for weighted_sum."),
                [subtask("impl/api", ExoRoleStance::Implementer, ForkBootMode::DoorwayFresh, owned_prefixes(&["src/api.py"]), "Implement weighted_sum in src/api.py.")],
            ),
        },
    );

    worker.push_json(
        "tests/spec",
        ExoChannel::Edit,
        &single_edit(
            "tests/test_api.py",
            "",
            "from src.api import weighted_sum\ndef run_assertions():\n    assert weighted_sum([]) == 0\n    assert weighted_sum([2, 3, 5]) == 23\n",
        ),
    );
    worker.push_text(
        "tests/spec",
        ExoChannel::Python,
        "import py_compile, src.api\npy_compile.compile('tests/test_api.py', doraise=True)\ntry:\n    src.api.weighted_sum([1])\n    raise AssertionError('not blind')\nexcept NotImplementedError:\n    pass\n",
    );
    worker.push_json("tests/spec", ExoChannel::Respond, &respond_ok("spec ready", &["tests/test_api.py"]));

    // Intentionally leave off-by-one (`i * x`) so `Reviewer` catches it via `DirtyCheckFailed`!
    worker.push_json("impl/api", ExoChannel::Edit, &single_edit("src/api.py", "    raise NotImplementedError", "    return sum(i * x for i, x in enumerate(items))"));
    worker.push_text("impl/api", ExoChannel::Python, "import pathlib, src.api\nassert not pathlib.Path('tests/test_api.py').exists()\nassert src.api.weighted_sum([0, 5]) == 5\n");
    worker.push_json("impl/api", ExoChannel::Respond, &respond_ok("impl v1", &["src/api.py"]));

    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Helper,
            subtasks: NonEmptyVec::singleton(subtask("review/audit", ExoRoleStance::Reviewer, ForkBootMode::DoorwayFresh, OwnedPathSet::Unrestricted, "Run merged tests and report failures.")),
        },
    );
    let run_merged_cmd = BashRequest {
        cmd: "PYTHONPATH=. python3 -c 'from tests.test_api import run_assertions; run_assertions()'".to_string(),
        timeout_ms: Some(10_000),
    };
    worker.push_json("review/audit", ExoChannel::Bash, &run_merged_cmd);
    worker.push_json("review/audit", ExoChannel::Respond, &respond_ok("caught off-by-one", &[]));

    worker.push_json("root", ExoChannel::Edit, &single_edit("src/api.py", "    return sum(i * x for i, x in enumerate(items))", "    return sum((i + 1) * x for i, x in enumerate(items))"));
    worker.push_json("root", ExoChannel::Bash, &run_merged_cmd);
    worker.push_json("root", ExoChannel::Respond, &respond_ok("fixed and verified", &["src/api.py", "tests/test_api.py"]));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Implement weighted_sum(items) with tests.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_tree_depth: 3,
            max_concurrent_gpu_slots: 2,
            max_children_per_fork: 4,
            max_total_turns: 32,
            ..ActorSchedulerConfig::default()
        },
        42,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let mut saw_integration_unverified = false;
    while !scheduler.is_root_terminal() {
        assert_live_slots_match_dom(&scheduler, &worker);
        scheduler.step_next_turn(&mut worker).await.expect("step");
        let root_ep = &scheduler.node(scheduler.root_id()).unwrap().episode.epistemic;
        if root_ep.posture == WorktreePosture::IntegrationUnverified {
            saw_integration_unverified = true;
            assert!(!legal_channels(root_ep).contains(ExoChannel::Respond));
        }
    }
    assert!(saw_integration_unverified);
    assert!(worker.max_observed_resident_gpu_slots <= 2);
    assert!(worker.page_call_count > 0);

    let rev_node = scheduler.node(&ActorNodeId(ActorId::new("review/audit").unwrap())).unwrap();
    assert!(!rev_node.episode.epistemic.has_writable_paths);
    assert!(!legal_channels(&rev_node.episode.epistemic).contains(ExoChannel::Edit));
    assert!(rev_node.charter.as_ref().unwrap().estimated_tokens < EXO_DOORWAY_CHARTER_MAX_TOKENS);
    assert_eq!(worker.observed_role_banks_by_slot["review+audit"][0], CartridgeBank::ExoRole(ExoRoleStance::Reviewer));
    assert!(worker.prefills("root").iter().any(|c| c.contains(ExoRoleEnvelope::Child.token_str())));

    let mut final_sb = scheduler.into_sandbox();
    let head = final_sb.finalize_to_git_head().await.expect("finalize");
    assert_ne!(head, final_sb.base_git_rev());

    // Verify `kv_slot_prefix: Some("ep42")` NEVER calls global `page_inactive_slots`!
    let repo2 = tmp.path().join("repo_prefixed");
    init_git_repo(&repo2, &[("a.py", "X = 1\n")]);
    let sb2 = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo2), WorkspaceLease::default()).await.expect("sb2");
    let mut prefixed_worker = ExactPythonModelShadowWorker::new_byte_bpe();
    let _prefixed_sched = ActorScheduler::boot_root(
        &mut prefixed_worker,
        sb2,
        "No-op.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig { kv_slot_prefix: Some("ep42".to_string()), ..ActorSchedulerConfig::default() },
        1,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot prefixed");
    assert_eq!(prefixed_worker.page_call_count, 0);
}

#[tokio::test]
async fn cached_clone_boot_trim_d3_d4_d5_d6_and_blocking_msg_parent_budget_auto_resume() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(
        &repo,
        &[
            ("src/__init__.py", ""),
            ("src/core.py", "def triple(x: int) -> int:\n    return 0\n"),
            ("src/extra.py", "BONUS = 0\n"),
            ("tests/__init__.py", ""),
            ("docs/notes.md", "# Notes\n"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default()).await.expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json("root", ExoChannel::Edit, &single_edit("docs/notes.md", "# Notes", "# Notes\nInit."));
    worker.push_text("root", ExoChannel::Fold, "ctx.keep_goal().h2(\"Setup\", \"notes initialized\").keep_last_turns(0).build()");
    worker.push_json("root", ExoChannel::Commit, &commit_true("@scaffold notes"));
    worker.push_json("root", ExoChannel::Read, &read_span("src/core.py", 1, 5));
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                subtask("tests/spec", ExoRoleStance::SpecTester, ForkBootMode::DoorwayFresh, owned_prefixes(&["tests"]), "1. Test triple(0) == 0.\n2. Test triple(7) == 21."),
                [
                    subtask("impl/core", ExoRoleStance::Implementer, ForkBootMode::CachedClone { boot_trim_script: Some("ctx.keep_goal().h2(\"Trim\", \"pruned\").keep_last_turns(0).build()".to_string()) }, owned_prefixes(&["src/core.py"]), "Implement triple(x) + BONUS."),
                    subtask("coord/aux", ExoRoleStance::Coordinator, ForkBootMode::CachedClone { boot_trim_script: None }, owned_prefixes(&["docs"]), "Update docs/notes.md."),
                ],
            ),
        },
    );

    worker.push_json("tests/spec", ExoChannel::Edit, &single_edit("tests/test_core.py", "", "from src.core import triple\ndef check():\n    assert triple(7) == 23\n"));
    worker.push_json("impl/core", ExoChannel::MsgParent, &msg_parent_req("Grant src/extra.py please.", true));
    worker.push_json("coord/aux", ExoChannel::Edit, &single_edit("docs/notes.md", "Init.", "Init.\nReady."));

    worker.push_json(
        "root",
        ExoChannel::MsgSubagent,
        &MsgSubagentRequest {
            to: NonEmptyVec::singleton(ActorId::new("impl/core").unwrap()),
            directive: "Granted src/extra.py.".to_string(),
            grant_paths: vec![WorkspaceRelPath::new("src/extra.py").unwrap()],
        },
    );

    worker.push_text("tests/spec", ExoChannel::Python, "import py_compile; py_compile.compile('tests/test_core.py', doraise=True)\n");
    worker.push_json("tests/spec", ExoChannel::Respond, &respond_ok("spec done", &["tests/test_core.py"]));

    worker.push_json(
        "impl/core",
        ExoChannel::Edit,
        &EditRequest {
            edits: NonEmptyVec::from_head_tail(
                SingleFileEdit { path: WorkspaceRelPath::new("src/extra.py").unwrap(), old: "BONUS = 0".into(), new: "BONUS = 2".into(), replace_all: false },
                [SingleFileEdit { path: WorkspaceRelPath::new("src/core.py").unwrap(), old: "    return 0".into(), new: "    from src.extra import BONUS\n    return x * 3 + BONUS".into(), replace_all: false }],
            ),
        },
    );
    worker.push_text("impl/core", ExoChannel::Python, "from src.core import triple; assert triple(7) == 23\n");
    worker.push_json("impl/core", ExoChannel::Respond, &respond_ok("impl done", &["src/core.py", "src/extra.py"]));

    // Woken supervisor auto-resume when parent burns all 6 awake turns without `MsgSubagent`:
    worker.push_json("coord/aux", ExoChannel::MsgParent, &msg_parent_req("Blocking ping.", true));
    for _ in 0..6 {
        worker.push_json("root", ExoChannel::Read, &read_span("docs/notes.md", 1, 5));
    }
    worker.push_text("coord/aux", ExoChannel::Python, "assert 'Ready.' in open('docs/notes.md').read()\n");
    worker.push_json("coord/aux", ExoChannel::Respond, &respond_ok("docs done", &["docs/notes.md"]));

    worker.push_text("root", ExoChannel::Python, "from tests.test_core import check; check()\n");
    worker.push_json("root", ExoChannel::Respond, &respond_ok("all merged", &["src/core.py", "src/extra.py", "tests/test_core.py", "docs/notes.md"]));

    let goal = "# Spec\n\n1. Implement `triple`.\n2. Add `tests/test_core.py`.\n3. Update `docs/notes.md`.\n";
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        goal,
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig { max_tree_depth: 3, max_concurrent_gpu_slots: 3, max_children_per_fork: 4, max_total_turns: 48, ..ActorSchedulerConfig::default() },
        2026,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let root_clauses = scheduler.node(scheduler.root_id()).unwrap().episode.clause_token_spans.clone();
    assert!(root_clauses.len() >= 3);

    let mut saw_fork_sealed_while_suspended = false;
    while !scheduler.is_root_terminal() {
        assert_live_slots_match_dom(&scheduler, &worker);
        let root_ep = &scheduler.node(scheduler.root_id()).unwrap().episode.epistemic;
        if root_ep.has_suspended_children {
            saw_fork_sealed_while_suspended = true;
            assert!(!legal_channels(root_ep).contains(ExoChannel::Fork));
        }
        let batched = scheduler.step_runnable_siblings_batched(&mut worker).await.expect("batched");
        if batched.is_empty() {
            scheduler.step_next_turn(&mut worker).await.expect("step");
        }
    }
    assert!(saw_fork_sealed_while_suspended);
    assert!(matches!(scheduler.run_receipt().unwrap().root_status, ActorRunStatus::Completed { .. }));

    let root_huds = &worker.observed_fold_huds_by_slot["root"];
    assert!(root_huds[0].contains("dirty@") && root_huds[0].contains("[docs/notes.md]"));
    assert!(root_huds.iter().skip(1).any(|h| !h.contains("dirty@")));

    assert_eq!(worker.cloned_with_role_calls.len(), 1);
    assert_eq!(worker.cloned_with_role_calls[0].1, "impl+core");
    assert!(worker.cloned_pairs.contains(&("root".to_string(), "coord+aux".to_string())));
    assert!(!worker.batched_span_slots.is_empty());
    let impl_node = scheduler.node(&ActorNodeId(ActorId::new("impl/core").unwrap())).unwrap();
    assert!(impl_node.boot_splice_outcome.is_some());
    assert_eq!(impl_node.episode.clause_token_spans, root_clauses);
}

#[tokio::test]
async fn speculative_fork_deflated_siblings_safetensors_vault_and_escalate_cascade_cancel() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    let vault_dir = tmp.path().join("vault");
    init_git_repo(&repo, &[("src/sol.py", "ANS = 0\n")]);
    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default()).await.expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Speculative,
            subtasks: NonEmptyVec::from_head_tail(
                subtask("cand/a", ExoRoleStance::Implementer, ForkBootMode::DoorwayFresh, OwnedPathSet::Unrestricted, "Try A."),
                [
                    subtask("cand/b", ExoRoleStance::Implementer, ForkBootMode::DoorwayFresh, OwnedPathSet::Unrestricted, "Try B."),
                    subtask("cand/c", ExoRoleStance::Implementer, ForkBootMode::DoorwayFresh, OwnedPathSet::Unrestricted, "Try C."),
                ],
            ),
        },
    );

    for cand in ["cand/a", "cand/b", "cand/c"] {
        worker.push_json(cand, ExoChannel::Edit, &single_edit("src/sol.py", "ANS = 0", "ANS = 42"));
    }
    worker.push_text("cand/a", ExoChannel::Python, "import src.sol; assert src.sol.ANS == 42\n");
    worker.push_json("cand/b", ExoChannel::Read, &read_span("src/sol.py", 1, 5));
    worker.push_json("cand/c", ExoChannel::Read, &read_span("src/sol.py", 1, 5));
    worker.push_json("cand/a", ExoChannel::Respond, &respond_ok("cand/a won", &["src/sol.py"]));
    worker.push_json("cand/b", ExoChannel::Read, &read_span("src/sol.py", 1, 5));
    worker.push_json("cand/c", ExoChannel::Read, &read_span("src/sol.py", 1, 5));

    worker.push_text("root", ExoChannel::Python, "import src.sol; assert src.sol.ANS == 42\n");
    worker.push_json("root", ExoChannel::Fork, &ForkRequest { kind: ExoForkKind::Helper, subtasks: NonEmptyVec::singleton(subtask("sub/coord", ExoRoleStance::Coordinator, ForkBootMode::DoorwayFresh, owned_prefixes(&["docs"]), "Docs.")) });
    worker.push_json("sub/coord", ExoChannel::Fork, &ForkRequest { kind: ExoForkKind::Helper, subtasks: NonEmptyVec::singleton(subtask("leaf", ExoRoleStance::Implementer, ForkBootMode::DoorwayFresh, owned_prefixes(&["docs"]), "Leaf.")) });
    worker.push_json("sub/coord/leaf", ExoChannel::MsgParent, &msg_parent_req("Blocked.", true));
    worker.push_json("sub/coord", ExoChannel::Escalate, &EscalateRequest { blocker: "contradictory docs spec".into(), options: NonEmptyVec::singleton("skip docs".into()) });
    worker.push_json("root", ExoChannel::Respond, &respond_ok("speculative winner integrated", &["src/sol.py"]));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Solve src/sol.py.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig { max_tree_depth: 3, max_concurrent_gpu_slots: 3, max_children_per_fork: 4, max_total_turns: 32, ..ActorSchedulerConfig::default() },
        7,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root")
    .with_deflation_vault_dir(&vault_dir);

    while !scheduler.is_root_terminal() {
        assert_live_slots_match_dom(&scheduler, &worker);
        let batched = scheduler.step_runnable_siblings_batched(&mut worker).await.expect("batched");
        if batched.is_empty() {
            scheduler.step_next_turn(&mut worker).await.expect("step");
        }
    }

    assert_eq!(worker.deflated_requests.len(), 1);
    assert_eq!(worker.deflated_requests[0].1, 3);
    let cand_a_def = worker.observed_deflators_by_slot["cand+a"][0].as_ref().expect("Turn-1 deflator");
    assert!(cand_a_def.prior_whitened_vectors.is_empty());
    assert!(cand_a_def.safetensors_path.as_ref().is_some_and(|p| p.is_file()));
    assert!(cand_a_def.spec_sha16.is_some());

    for cancelled_actor in ["cand/b", "cand/c", "sub/coord/leaf"] {
        assert_eq!(scheduler.node(&ActorNodeId(ActorId::new(cancelled_actor).unwrap())).unwrap().status, ActorRunStatus::Cancelled);
    }
}

#[tokio::test]
async fn live_rewind_payload_truncated_context_pressure_and_octo_merge_conflict_recovery() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    let notes_blob = "note line for pressure\n".repeat(300);
    init_git_repo(
        &repo,
        &[
            ("src/shared.py", "X = 0\n"),
            ("src/child.py", "Y = 1\n"),
            ("docs/notes.md", &notes_blob),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default()).await.expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_turn("root", ScriptedTurn::truncated(ExoChannel::Edit, "{\"edits\":[{\"path\":\"src/shared.py\""));
    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 0", "X = 10"));
    worker.push_json("root", ExoChannel::Commit, &commit_true("checkpoint t2"));
    worker.push_json("root", ExoChannel::Read, &read_span("docs/notes.md", 1, 300));
    worker.push_text("root", ExoChannel::Fold, "ctx.keep_goal().h2(\"Compacted\", \"sealed t2\").keep_last_turns(0).build()");
    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 10", "X = 999"));
    worker.push_json("root", ExoChannel::Rewind, &RewindRequest { to_turn: TurnId(2), lesson: "discard X = 999 spike".into() });
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::singleton(subtask("impl/ch", ExoRoleStance::Implementer, ForkBootMode::CachedClone { boot_trim_script: None }, owned_prefixes(&["src/shared.py", "src/child.py"]), "Update shared + child.")),
        },
    );
    worker.push_json("impl/ch", ExoChannel::Edit, &single_edit("src/shared.py", "X = 10", "X = 20"));
    worker.push_json("impl/ch", ExoChannel::Commit, &commit_true("child t1"));
    worker.push_json("impl/ch", ExoChannel::Edit, &single_edit("src/child.py", "Y = 1", "Y = 888"));
    worker.push_json("impl/ch", ExoChannel::Rewind, &RewindRequest { to_turn: TurnId(1), lesson: "revert child.py".into() });
    worker.push_json("impl/ch", ExoChannel::MsgParent, &msg_parent_req("Ping parent.", false));

    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 10", "X = 30"));
    worker.push_json("root", ExoChannel::Commit, &commit_true("parent X = 30"));
    worker.push_json("root", ExoChannel::MsgSubagent, &MsgSubagentRequest { to: NonEmptyVec::singleton(ActorId::new("impl/ch").unwrap()), directive: "finish".into(), grant_paths: Vec::new() });
    worker.push_json("impl/ch", ExoChannel::Respond, &respond_ok("child X = 20", &["src/shared.py"]));

    worker.push_text("root", ExoChannel::Fold, "ctx.keep_goal().h2(\"Merge\", \"resolving conflict\").keep_last_turns(0).build()");
    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 30", "X = 50"));
    worker.push_text("root", ExoChannel::Python, "import src.shared; assert src.shared.X == 50\n");
    worker.push_json("root", ExoChannel::Respond, &respond_ok("resolved X = 50", &["src/shared.py"]));

    let soft_threshold =
        portia_exo::EXO_TOOL_DECLARE_JSON.len() + portia_core::exo::DEFAULT_EXO_KERNEL_CARD.len() + 200;
    let hard_threshold = soft_threshold + 4_000;
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Update shared.py cleanly.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_total_turns: 32,
            soft_fold_context_tokens: soft_threshold,
            hard_fold_context_tokens: hard_threshold,
            ..ActorSchedulerConfig::default()
        },
        77,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let mut saw_hard_fold = false;
    while !scheduler.is_root_terminal() {
        assert_live_slots_match_dom(&scheduler, &worker);
        let root_ep = &scheduler.node(scheduler.root_id()).unwrap().episode.epistemic;
        if root_ep.context_pressure == ContextPressure::HardFoldRequired {
            saw_hard_fold = true;
            assert!(!legal_channels(root_ep).contains(ExoChannel::Edit));
            assert!(legal_channels(root_ep).contains(ExoChannel::Fold));
        }
        scheduler.step_next_turn(&mut worker).await.expect("step");
    }
    assert!(saw_hard_fold, "expected HardFoldRequired context pressure trigger");
    let root_prefills = worker.prefills("root");
    assert!(root_prefills
        .iter()
        .any(|c| c.contains("<|content_tool_error|>") && c.contains("truncated")));
    assert!(root_prefills
        .iter()
        .any(|c| c.contains("context_pressure=")));
    assert!(root_prefills
        .iter()
        .any(|c| c.contains("child_merge_conflict")));
    assert_eq!(
        std::fs::read_to_string(repo.join("src/child.py")).unwrap(),
        "Y = 1\n"
    );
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
    for word in [
        "tool", "_declare", "exo", "_kernel", "Thinking", "effort", "level", "return", "function",
        "Context", "folded", "summary",
    ] {
        let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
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
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .expect("bpe");
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevelPreTokenizer::new(false, true, false)));
    tok.with_decoder(Some(ByteLevelDecoder::new(false, false, true)));
    tok.add_special_tokens(&[AddedToken::from("<|end_message|>", true)]);
    let raw = tok.to_string(false).expect("tok json");
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("parse");
    if let Some(arr) = val["added_tokens"].as_array_mut() {
        for item in arr {
            if item["content"].as_str() == Some("<|end_message|>") {
                item["id"] = serde_json::json!(200_010u32);
            }
        }
    }
    serde_json::to_string_pretty(&val).expect("pretty")
}

#[tokio::test]
async fn hf_plain_bpe_encoder_maintains_exact_worker_kv_fold_and_rewind_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache_root = tmp.path().join("hf_hub");
    let snap_dir = cache_root
        .join("models--thinkingmachines--Inkling-2-Mini")
        .join("snapshots")
        .join("rev01");
    let refs_dir = cache_root
        .join("models--thinkingmachines--Inkling-2-Mini")
        .join("refs");
    std::fs::create_dir_all(&snap_dir).unwrap();
    std::fs::create_dir_all(&refs_dir).unwrap();
    std::fs::write(
        snap_dir.join("tokenizer.json"),
        build_miniature_byte_level_bpe_tokenizer_json(),
    )
    .unwrap();
    std::fs::write(refs_dir.join("main"), "rev01\n").unwrap();

    let resolved =
        resolve_tokenizer_json_in_cache_root(&cache_root, "thinkingmachines/Inkling-2-Mini")
            .expect("resolve");
    let hf_enc = Arc::new(HfPlainBpeEncoder::from_file(&resolved).expect("hf_enc"));
    assert!(
        hf_enc
            .encode_plain("Thinking effort level return function")
            .unwrap()
            .len()
            < BytePlusOneBpeEncoder
                .encode_plain("Thinking effort level return function")
                .unwrap()
                .len()
    );

    let repo = tmp.path().join("repo");
    init_git_repo(&repo, &[("src/lib.py", "def compute():\n    return 1\n")]);
    let sandbox =
        JjSandbox::init_or_attach(InProcessGuestPort::new(&repo), WorkspaceLease::default())
            .await
            .expect("init jj");

    let dyn_enc: Arc<dyn PlainBpeEncoder> = hf_enc;
    let mut worker = ExactPythonModelShadowWorker::new(Arc::clone(&dyn_enc));
    worker.push_turn(
        "root",
        ScriptedTurn::json(ExoChannel::Read, &read_span("src/lib.py", 1, 2)),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &single_edit("src/lib.py", "return 1", "return 42"),
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::text(
            ExoChannel::Fold,
            "ctx.keep_goal().h2(\"Summary\", \"Context folded function summary\").pin_file(\"src/lib.py\", 1, 2).keep_last_turns(1).build()",
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Commit,
            &CommitRequest {
                message: "seal 42".to_string(),
                verify_cmd: NonEmptyVec::singleton("true".to_string()),
            },
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Edit,
            &single_edit("src/lib.py", "return 42", "return 99"),
        ),
    );
    worker.push_turn(
        "root",
        ScriptedTurn::json(
            ExoChannel::Rewind,
            &RewindRequest {
                to_turn: TurnId(3),
                lesson: "keep 42".to_string(),
            },
        ),
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Update compute function return value.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_total_turns: 6,
            ..ActorSchedulerConfig::default()
        },
        123,
        dyn_enc,
    )
    .await
    .expect("boot_root");

    for _ in 0..6 {
        assert_live_slots_match_dom(&scheduler, &worker);
        scheduler.step_next_turn(&mut worker).await.expect("step");
    }
    assert_live_slots_match_dom(&scheduler, &worker);
    assert!(
        scheduler.turn_records().iter().all(|r| r.outcome_ok),
        "unexpected non-ok turn in hf_plain_bpe_encoder: {:?}",
        scheduler.turn_records()
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("src/lib.py")).unwrap(),
        "def compute():\n    return 42\n"
    );
}

#[derive(Debug, Clone)]
enum SchedPropOp {
    ReadA,
    EditA(u16),
    TruncatedEdit,
    CommitA,
    FoldKeep(usize),
    RewindToLastCommit,
}

fn arb_sched_prop_op() -> impl Strategy<Value = SchedPropOp> {
    prop_oneof![
        2 => Just(SchedPropOp::ReadA),
        3 => (1u16..999u16).prop_map(SchedPropOp::EditA),
        1 => Just(SchedPropOp::TruncatedEdit),
        3 => Just(SchedPropOp::CommitA),
        2 => (0usize..=2usize).prop_map(SchedPropOp::FoldKeep),
        2 => Just(SchedPropOp::RewindToLastCommit),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16),
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn prop_stateful_scheduler_kv_dom_and_snapshot_seq_len_exact_across_random_trajectories(
        ops in proptest::collection::vec(arb_sched_prop_op(), 3..=9)
    ) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        rt.block_on(async {
            let tmp = tempfile::tempdir().expect("tempdir");
            let repo = tmp.path().join("repo");
            init_git_repo(&repo, &[("src/a.py", "VAL = 0\n")]);
            let sandbox = JjSandbox::init_or_attach(
                InProcessGuestPort::new(&repo),
                WorkspaceLease::default(),
            )
            .await
            .expect("init jj");

            let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
            let mut scheduler = ActorScheduler::boot_root(
                &mut worker,
                sandbox,
                "Maintain exact KV == DOM across random Fold, Commit, Rewind, and Truncated turns.",
                TmlReasoningEffort::XHigh099,
                ActorSchedulerConfig {
                    max_total_turns: 32,
                    ..ActorSchedulerConfig::default()
                },
                55,
                Arc::new(BytePlusOneBpeEncoder),
            )
            .await
            .expect("boot_root");

            let mut cur_val: u16 = 0;
            let mut sealed_history: Vec<(TurnId, u16)> = Vec::new();

            for op in ops {
                assert_live_slots_match_dom(&scheduler, &worker);
                let ep = scheduler
                    .node(scheduler.root_id())
                    .unwrap()
                    .episode
                    .epistemic
                    .clone();
                let legal = legal_channels(&ep);
                let turn_idx = TurnId(ep.turns_elapsed);

                match op {
                    SchedPropOp::ReadA if legal.contains(ExoChannel::Read) => {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::json(ExoChannel::Read, &read_span("src/a.py", 1, 5)),
                        );
                        scheduler.step_next_turn(&mut worker).await.expect("Read");
                    }
                    SchedPropOp::EditA(next_v)
                        if legal.contains(ExoChannel::Edit) && next_v != cur_val =>
                    {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::json(
                                ExoChannel::Edit,
                                &single_edit(
                                    "src/a.py",
                                    &format!("VAL = {cur_val}"),
                                    &format!("VAL = {next_v}"),
                                ),
                            ),
                        );
                        scheduler.step_next_turn(&mut worker).await.expect("Edit");
                        cur_val = next_v;
                    }
                    SchedPropOp::TruncatedEdit if legal.contains(ExoChannel::Edit) => {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::truncated(ExoChannel::Edit, "{\"edits\":["),
                        );
                        scheduler
                            .step_next_turn(&mut worker)
                            .await
                            .expect("TruncatedEdit");
                    }
                    SchedPropOp::CommitA if legal.contains(ExoChannel::Commit) => {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::json(
                                ExoChannel::Commit,
                                &CommitRequest {
                                    message: format!("seal {turn_idx}"),
                                    verify_cmd: NonEmptyVec::singleton("true".to_string()),
                                },
                            ),
                        );
                        scheduler.step_next_turn(&mut worker).await.expect("Commit");
                        sealed_history.push((turn_idx, cur_val));
                    }
                    SchedPropOp::FoldKeep(k) if legal.contains(ExoChannel::Fold) => {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::text(
                                ExoChannel::Fold,
                                format!(
                                    "ctx.keep_goal().h2(\"S\", \"v={cur_val}\").keep_last_turns({k}).build()"
                                ),
                            ),
                        );
                        scheduler.step_next_turn(&mut worker).await.expect("Fold");
                    }
                    SchedPropOp::RewindToLastCommit
                        if legal.contains(ExoChannel::Rewind) && !sealed_history.is_empty() =>
                    {
                        let (target_tid, target_val) = *sealed_history.last().unwrap();
                        worker.push_turn(
                            "root",
                            ScriptedTurn::json(
                                ExoChannel::Rewind,
                                &RewindRequest {
                                    to_turn: target_tid,
                                    lesson: "rollback".to_string(),
                                },
                            ),
                        );
                        scheduler.step_next_turn(&mut worker).await.expect("Rewind");
                        cur_val = target_val;
                    }
                    _ => {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::json(ExoChannel::Read, &read_span("src/a.py", 1, 5)),
                        );
                        scheduler.step_next_turn(&mut worker).await.expect("FallbackRead");
                    }
                }
                assert_live_slots_match_dom(&scheduler, &worker);
            }
        });
    }

    #[test]
    fn owned_path_overlap_and_cross_role_reprefill_invariants_hold(
        seg_a in "[a-z]{1,6}",
        seg_b in "[a-z]{1,6}",
        leaf in "[a-z]{1,6}\\.py",
        parent_role in prop::sample::select(ExoRoleStance::ALL.to_vec()),
        child_role in prop::sample::select(ExoRoleStance::ALL.to_vec()),
    ) {
        let dir_a = WorkspaceRelPath::new(&seg_a).unwrap();
        let nested_a = WorkspaceRelPath::new(format!("{seg_a}/{leaf}")).unwrap();
        let dir_b = WorkspaceRelPath::new(&seg_b).unwrap();

        let set_parent = OwnedPathSet::Prefixes([dir_a].into_iter().collect());
        let set_child = OwnedPathSet::Prefixes([nested_a.clone()].into_iter().collect());
        let set_other = OwnedPathSet::Prefixes([dir_b].into_iter().collect());

        prop_assert_eq!(find_overlapping_owned_path(&set_parent, &set_child), Some(nested_a.clone()));
        prop_assert_eq!(find_overlapping_owned_path(&set_child, &set_parent), Some(nested_a));
        prop_assert_eq!(find_overlapping_owned_path(&set_parent, &set_other).is_some(), seg_a == seg_b);

        let lease_l = (
            ActorNodeId(ActorId::new("sib/left").unwrap()),
            WorkspaceLease {
                actor_id: ActorId::new("sib/left").unwrap(),
                owned_paths: set_parent,
                read_only: false,
            },
        );
        let lease_r = (
            ActorNodeId(ActorId::new("sib/right").unwrap()),
            WorkspaceLease {
                actor_id: ActorId::new("sib/right").unwrap(),
                owned_paths: set_other,
                read_only: false,
            },
        );
        prop_assert_eq!(
            validate_disjoint_sibling_leases(ExoForkKind::Subtasks, &[lease_l.clone(), lease_r.clone()]).is_err(),
            seg_a == seg_b
        );
        prop_assert!(validate_disjoint_sibling_leases(ExoForkKind::Speculative, &[lease_l, lease_r]).is_ok());

        let enc = BytePlusOneBpeEncoder;
        let goal = "# Spec\n\n1. First clause.\n2. Second clause.\n";
        let spans = extract_clause_token_spans(10, goal, &enc);
        prop_assert!(spans.len() >= 2);

        let sys_toks = portia_core::exo::FramedWireTokens::frame_system_xml(
            &enc.encode_plain("sys").unwrap(),
            &enc.encode_plain("tools").unwrap(),
        );
        let parent_tree = portia_core::hylo::RoseTree {
            label: portia_exo::ContextNode::RootSession,
            children: vec![portia_core::hylo::RoseTree {
                label: portia_exo::ContextNode::Byte0System {
                    wire_text: "tools".to_string(),
                    tokens: sys_toks,
                    bank: CartridgeBank::ExoRole(parent_role),
                },
                children: Vec::new(),
            }],
        };
        let reprefill = build_cross_role_reprefill_spans(&parent_tree, child_role);
        if parent_role != child_role {
            prop_assert!(!reprefill
                .iter()
                .any(|s| s.bank == CartridgeBank::ExoRole(parent_role)));
        }
    }
}
