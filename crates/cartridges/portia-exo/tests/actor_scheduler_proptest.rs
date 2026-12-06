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
use portia_core::relay::protocol::{ExoIsaTurnOutput, ExoIsaTurnRequestSpec};
use portia_core::relay::{BankResolutionPolicy, PenSpanRecord, RelayPhase};
use portia_core::{
    CartridgeBank, ExoRoleStance, KvPrefillDisposition, NormalizedWireChunk, PenOwner,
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
    l23_clause_attn_mass: Vec<f32>,
    v41_whitened_max_lag4_cos: Option<f32>,
}

impl ScriptedTurn {
    fn json<T: serde::Serialize>(channel: ExoChannel, req: &T) -> Self {
        Self {
            channel,
            payload_json_or_text: serde_json::to_string(req).expect("serialize tool request"),
            thinking_md: format!("Deliberating before `{channel}`.\nNext: {channel}"),
            payload_truncated: false,
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
        }
    }

    fn text(channel: ExoChannel, raw: impl Into<String>) -> Self {
        Self {
            channel,
            payload_json_or_text: raw.into(),
            thinking_md: format!("Deliberating before `{channel}`.\nNext: {channel}"),
            payload_truncated: false,
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
        }
    }

    fn truncated(channel: ExoChannel, partial: impl Into<String>) -> Self {
        Self {
            channel,
            payload_json_or_text: partial.into(),
            thinking_md: format!("Deliberating before `{channel}`.\nNext: {channel}"),
            payload_truncated: true,
            l23_clause_attn_mass: Vec::new(),
            v41_whitened_max_lag4_cos: None,
        }
    }

    fn with_telemetry(mut self, l23: Vec<f32>, v41_cos: Option<f32>) -> Self {
        self.l23_clause_attn_mass = l23;
        self.v41_whitened_max_lag4_cos = v41_cos;
        self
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

fn truncate_replay_spans_in_place(spans: &mut Vec<ReplaySuffixSpan>, max_tokens: usize) {
    let mut rem = max_tokens;
    let mut kept = Vec::with_capacity(spans.len());
    for sp in spans.drain(..) {
        if rem == 0 {
            break;
        }
        if sp.token_ids.len() <= rem {
            rem -= sp.token_ids.len();
            kept.push(sp);
        } else {
            kept.push(ReplaySuffixSpan {
                bank: sp.bank,
                pen: sp.pen,
                token_ids: sp.token_ids[..rem].to_vec(),
            });
            rem = 0;
        }
    }
    *spans = kept;
}

#[derive(Debug, Clone, Default)]
struct ShadowSlotState {
    tokens: Vec<u32>,
    spans: Vec<ReplaySuffixSpan>,
    snapshots: BTreeMap<SnapshotId, (Vec<u32>, Vec<ReplaySuffixSpan>)>,
    prefill_chunks: Vec<String>,
}

/// Exact stateful shadow of Python `InklingEngine` (`engine.py` + `step_batcher.py`) enforcing
/// strict `SnapshotId` existence, `seq_len == prefix_unchanged_tokens`, and bit-for-bit resolved
/// `expected_prefix_sha256` parity on every `Rewind`, `Fold`, `CachedClone`, and `Speculative`
/// deflated sibling turn.
struct ExactPythonModelShadowWorker {
    enc: Arc<dyn PlainBpeEncoder>,
    bank_policy: BankResolutionPolicy,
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
    commit_deflated_target_slots: bool,
    replayed_deflated_turns: Vec<(
        String,
        portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec,
    )>,
    fail_batch_slots: BTreeMap<String, String>,
}

impl ExactPythonModelShadowWorker {
    fn new(enc: Arc<dyn PlainBpeEncoder>) -> Self {
        Self {
            enc,
            bank_policy: BankResolutionPolicy::AllRequestedMounted,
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
            commit_deflated_target_slots: true,
            replayed_deflated_turns: Vec::new(),
            fail_batch_slots: BTreeMap::new(),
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

        let no_thinking = !spec.effort.opens_thinking_envelope();
        if no_thinking {
            assert_eq!(
                spec.max_orient_thinking_tokens, 0,
                "effort == 0 must set max_orient_thinking_tokens == 0"
            );
        }
        let role_bank = self.bank_policy.resolve(spec.role_stance_bank);
        let orient_bank = self.bank_policy.resolve(spec.orient_bank);
        let payload_bank = self
            .bank_policy
            .resolve(CartridgeBank::ExoPayload(scripted.channel));

        let mut spans = if no_thinking {
            vec![PenSpanRecord {
                thinking_budget_forced: false,
                step_index: 0,
                phase: RelayPhase::TurnOpenPrefill,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: orient_bank,
                text: "<|message_model|>".to_string(),
                token_ids: vec![TOK_MESSAGE_MODEL],
            }]
        } else {
            vec![
                PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: 0,
                    phase: RelayPhase::TurnOpenPrefill,
                    pen: PenOwner::HarnessPen,
                    producer_bank: None,
                    consumer_bank: role_bank,
                    text: "<|message_model|><|content_thinking|>".to_string(),
                    token_ids: vec![TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
                },
                PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: 1,
                    phase: RelayPhase::ThinkingBody,
                    pen: PenOwner::PayloadPen,
                    producer_bank: Some(role_bank),
                    consumer_bank: role_bank,
                    text: scripted.thinking_md.clone(),
                    token_ids: think_toks,
                },
                PenSpanRecord {
                    thinking_budget_forced: false,
                    step_index: 2,
                    phase: RelayPhase::PostThinkingPrefill,
                    pen: PenOwner::HarnessPen,
                    producer_bank: None,
                    consumer_bank: orient_bank,
                    text: "<|end_message|><|message_model|>".to_string(),
                    token_ids: vec![TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
                },
            ]
        };
        let mode_index = spans.len();
        spans.extend([
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: mode_index,
                phase: RelayPhase::ModeLabel,
                pen: PenOwner::RouterPen,
                producer_bank: Some(orient_bank),
                consumer_bank: payload_bank,
                text: scripted.channel.token_str().to_string(),
                token_ids: vec![scripted.channel.token_id()],
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: mode_index + 1,
                phase: RelayPhase::PayloadBody,
                pen: PenOwner::PayloadPen,
                producer_bank: Some(payload_bank),
                consumer_bank: if scripted.payload_truncated {
                    payload_bank
                } else {
                    CartridgeBank::Base
                },
                text: payload_text,
                token_ids: payload_toks,
            },
            PenSpanRecord {
                thinking_budget_forced: false,
                step_index: mode_index + 2,
                phase: RelayPhase::TurnComplete,
                pen: PenOwner::HarnessPen,
                producer_bank: None,
                consumer_bank: CartridgeBank::Base,
                text: complete_text,
                token_ids: turn_complete_toks,
            },
        ]);

        let appended: Vec<u32> = spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();
        let seq_len_after = base_seq_len + appended.len();
        (
            ExoIsaTurnOutput {
                channel: scripted.channel,
                pre_plan_channel: None,
                orient_thinking_md: if no_thinking {
                    String::new()
                } else {
                    scripted.thinking_md
                },
                plan_section_md: None,
                raw_payload: scripted.payload_json_or_text,
                injected_hud: None,
                thinking_truncated: false,
                payload_truncated: scripted.payload_truncated,
                spans,
                seq_len_after,
                captured_sites: BTreeMap::new(),
                l23_clause_attn_mass: scripted.l23_clause_attn_mass,
                v41_whitened_max_lag4_cos: scripted.v41_whitened_max_lag4_cos,
                visit41_anchor_id: None,
                states_blob_sha256: None,
                opcode_logits_13: std::collections::BTreeMap::new(),
                ..ExoIsaTurnOutput::default()
            },
            appended,
        )
    }
}

impl WorkerTransport for ExactPythonModelShadowWorker {
    fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        self.bank_policy.clone()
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
        if src_slot == dst_slot && reprefill_spans.is_empty() && dst_role_bank.is_none() {
            let existed = self.slots.contains_key(src_slot);
            let seq_len = self.slots.get(src_slot).map_or(0, |s| s.tokens.len());
            let prefix_sha256 = existed.then(|| {
                let spans = self.slots.get(src_slot).map_or(&[][..], |s| s.spans.as_slice());
                portia_exo::compute_resolved_spans_prefix_sha256(spans, &self.bank_policy, seq_len)
            });
            return Ok(ClonedKvSlotOutcome {
                src_kv_slot: src_slot.to_string(),
                dst_kv_slot: dst_slot.to_string(),
                existed,
                reprefilled: false,
                seq_len,
                prefix_sha256,
            });
        }
        let existed = self.slots.contains_key(src_slot) || !reprefill_spans.is_empty();
        let (tokens, spans): (Vec<u32>, Vec<ReplaySuffixSpan>) = if !reprefill_spans.is_empty() {
            let toks = reprefill_spans
                .iter()
                .flat_map(|s| s.token_ids.iter().copied())
                .collect();
            (toks, reprefill_spans.clone())
        } else {
            self.slots
                .get(src_slot)
                .map(|s| (s.tokens.clone(), s.spans.clone()))
                .unwrap_or_default()
        };
        let seq_len = tokens.len();
        let prefix_sha256 = existed.then(|| {
            portia_exo::compute_resolved_spans_prefix_sha256(&spans, &self.bank_policy, seq_len)
        });
        self.slots.insert(
            dst_slot.to_string(),
            ShadowSlotState {
                tokens,
                spans,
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
            prefix_sha256,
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
        bank: CartridgeBank,
        pen: PenOwner,
        chunk: NormalizedWireChunk,
        kv_disposition: KvPrefillDisposition,
        _capture: &CaptureRequest,
    ) -> RuntimeResult<PrefillOutcome> {
        if kv_disposition.should_reset_kv() {
            self.slots.remove(&self.active_slot);
        }
        let toks = tokenize_tml_v0_wire(chunk.as_str(), self.enc.as_ref());
        let slot = self.slots.entry(self.active_slot.clone()).or_default();
        slot.tokens.extend_from_slice(&toks);
        slot.spans.push(ReplaySuffixSpan {
            bank,
            pen,
            token_ids: toks.clone(),
        });
        slot.prefill_chunks.push(chunk.into_inner());
        Ok(PrefillOutcome {
            token_ids: toks,
            ..PrefillOutcome::default()
        })
    }

    fn prefill_token_batches(
        &mut self,
        bank: CartridgeBank,
        pen: PenOwner,
        token_batches: &[Vec<u32>],
        kv_disposition: KvPrefillDisposition,
    ) -> RuntimeResult<()> {
        if kv_disposition.should_reset_kv() {
            self.slots.remove(&self.active_slot);
        }
        let slot = self.slots.entry(self.active_slot.clone()).or_default();
        for batch in token_batches {
            slot.tokens.extend_from_slice(batch);
            slot.spans.push(ReplaySuffixSpan {
                bank,
                pen,
                token_ids: batch.clone(),
            });
            let mut diag = String::new();
            let mut raw_bytes = Vec::new();
            let flush_bytes = |raw: &mut Vec<u8>, out: &mut String| {
                if !raw.is_empty() {
                    out.push_str(&String::from_utf8_lossy(raw));
                    raw.clear();
                }
            };
            for &tid in batch {
                let special = match tid {
                    TOK_MESSAGE_SYSTEM => Some("<|message_system|>"),
                    TOK_MESSAGE_USER => Some("<|message_user|>"),
                    TOK_MESSAGE_TOOL => Some("<|message_tool|>"),
                    TOK_CONTENT_XML => Some("<|content_xml|>"),
                    TOK_CONTENT_TEXT => Some("<|content_text|>"),
                    TOK_CONTENT_TOOL_ERROR => Some("<|content_tool_error|>"),
                    TOK_END_MESSAGE => Some("<|end_message|>"),
                    x if x == ExoRoleEnvelope::Parent.token_id() => {
                        Some(ExoRoleEnvelope::Parent.token_str())
                    }
                    x if x == ExoRoleEnvelope::Child.token_id() => {
                        Some(ExoRoleEnvelope::Child.token_str())
                    }
                    _ => None,
                };
                if let Some(tag) = special {
                    flush_bytes(&mut raw_bytes, &mut diag);
                    diag.push_str(tag);
                } else if (1..=256).contains(&tid) {
                    raw_bytes.push((tid - 1) as u8);
                }
            }
            flush_bytes(&mut raw_bytes, &mut diag);
            slot.prefill_chunks.push(diag);
        }
        Ok(())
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
            let cur = (slot.tokens.clone(), slot.spans.clone());
            slot.snapshots.insert(pre_snap.clone(), cur);
        }

        let (out, appended) = self.synthesize_turn_output(&spec, scripted, base_len);
        let slot_entry = self.slots.entry(slot_key).or_default();
        slot_entry.tokens.extend_from_slice(&appended);
        slot_entry
            .spans
            .extend(portia_exo::pen_spans_to_replay_spans(&out.spans));
        Ok(out)
    }

    fn generate_span_batch_settled(
        &mut self,
        specs: Vec<ExoIsaTurnRequestSpec>,
        capture: &CaptureRequest,
    ) -> RuntimeResult<Vec<portia_runtime::stdio_client::SpanBatchMemberOutcome>> {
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
            .map(|spec| {
                let slot_id = spec
                    .kv_slot
                    .as_ref()
                    .expect("batched sibling spec MUST carry explicit spec.kv_slot")
                    .as_str()
                    .to_string();
                if let Some(err_msg) = self.fail_batch_slots.remove(&slot_id) {
                    return Ok(portia_runtime::stdio_client::SpanBatchMemberOutcome::Failed {
                        slot_id,
                        error: err_msg,
                    });
                }
                let out = self.generate_span(spec, capture)?;
                Ok(portia_runtime::stdio_client::SpanBatchMemberOutcome::Committed {
                    slot_id,
                    output: Box::new(out),
                })
            })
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

        let mut sib_slots: Vec<String> = if !request.target_kv_slots.is_empty() {
            request
                .target_kv_slots
                .iter()
                .map(|s| s.as_str().to_string())
                .collect()
        } else {
            let prefix = base_slot
                .rsplit_once('+')
                .map(|(p, _)| format!("{p}+"))
                .unwrap_or_default();
            self.slots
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
                .collect()
        };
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

        let seed_base = request.seed_base.unwrap_or(0);
        let base_prefix_tokens = self.slot_tokens(&base_slot).to_vec();
        let mut siblings = Vec::with_capacity(request.k_siblings);
        let mut basis_vectors = Vec::with_capacity(request.k_siblings);
        for (idx, s_slot) in sib_slots.iter().enumerate() {
            assert_eq!(
                self.slot_tokens(s_slot),
                base_prefix_tokens.as_slice(),
                "Speculative sibling `{s_slot}` prefix diverged from `{base_slot}`!"
            );
            let scripted = self
                .scripts_by_slot
                .get_mut(s_slot)
                .and_then(VecDeque::pop_front)
                .unwrap_or_else(|| panic!("missing Turn-0 speculative script for `{s_slot}`"));
            let (mut out, appended) =
                self.synthesize_turn_output(&request.base_turn, scripted, shared_prefix_seq_len);
            let lane_basis = basis_vectors.clone();
            let lane_sha =
                portia_core::relay::protocol::inkling_exo_isa::compute_lane_basis_sha256(&lane_basis);
            let eff_seed = seed_base.wrapping_add(idx as u64);
            out.effective_seed = Some(eff_seed);
            out.discovery_arm = Some(request.arm);
            out.deflated_intervention = Some(
                portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec {
                    arm: request.arm,
                    lane_index: idx,
                    effective_seed: eff_seed,
                    gamma: request.gamma,
                    active_token_windows: vec![(2, 6)],
                    lane_basis_vectors: lane_basis,
                    lane_basis_sha256: lane_sha,
                    whitener_spec: request.whitener_spec.clone(),
                },
            );
            if self.commit_deflated_target_slots && !request.target_kv_slots.is_empty() {
                let target_slot = &request.target_kv_slots[idx];
                let slot_entry = self.slots.entry(target_slot.as_str().to_string()).or_default();
                let pre_snap = SnapshotId::new(format!("{target_slot}_pre_t0"));
                let cur_prefix = (slot_entry.tokens.clone(), slot_entry.spans.clone());
                slot_entry.snapshots.insert(pre_snap, cur_prefix);
                slot_entry.tokens.extend_from_slice(&appended);
                slot_entry
                    .spans
                    .extend(portia_exo::pen_spans_to_replay_spans(&out.spans));
                out.committed_kv_slot = Some(target_slot.clone());
            } else {
                for target_slot in &request.target_kv_slots {
                    let slot_entry = self.slots.entry(target_slot.as_str().to_string()).or_default();
                    let pre_snap = SnapshotId::new(format!("{target_slot}_pre_t0"));
                    let cur_prefix = (slot_entry.tokens.clone(), slot_entry.spans.clone());
                    slot_entry.snapshots.insert(pre_snap, cur_prefix);
                }
            }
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
            discovery_arm: request.arm,
            basis_safetensors_path: None,
            basis_vectors,
            basis_blob_sha256: None,
            baseline_k_div_cursors: Vec::new(),
        })
    }

    fn replay_deflated_turn(
        &mut self,
        spans: Vec<ReplaySuffixSpan>,
        intervention: portia_core::relay::protocol::inkling_exo_isa::ExoDeflatedTurnInterventionSpec,
        save_post_turn_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<portia_runtime::stdio_client::ReplayedDeflatedTurnOutcome> {
        intervention.validate("shadow.replay_deflated_turn")?;
        self.replayed_deflated_turns
            .push((self.active_slot.clone(), intervention));
        let slot = self.slots.entry(self.active_slot.clone()).or_default();
        for sp in &spans {
            slot.tokens.extend_from_slice(&sp.token_ids);
            slot.spans.push(sp.clone());
        }
        if let Some(post_snap) = save_post_turn_snapshot {
            let cur = (slot.tokens.clone(), slot.spans.clone());
            slot.snapshots.insert(post_snap, cur);
        }
        Ok(portia_runtime::stdio_client::ReplayedDeflatedTurnOutcome {
            seq_len_after: slot.tokens.len(),
        })
    }

    fn replay_from_snapshot(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        _suffix_spans: Vec<ReplaySuffixSpan>,
        _save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        panic!(
            "unverified replay_from_snapshot({snapshot_id:?}, prefix={prefix_unchanged_tokens}) called without expected_prefix_sha256 (P0-1)"
        );
    }

    fn replay_from_snapshot_with_sha(
        &mut self,
        snapshot_id: SnapshotId,
        prefix_unchanged_tokens: usize,
        expected_prefix_sha256: Option<String>,
        suffix_spans: Vec<ReplaySuffixSpan>,
        save_post_replay_snapshot: Option<SnapshotId>,
    ) -> RuntimeResult<ReplayedSnapshotOutcome> {
        let sha = expected_prefix_sha256.unwrap_or_else(|| {
            panic!(
                "ActorScheduler MUST pass Some(expected_prefix_sha256) on ReplayFromSnapshot `{snapshot_id}` (slot `{}`)",
                self.active_slot
            )
        });
        assert_eq!(
            sha.len(),
            64,
            "expected_prefix_sha256 must be 64-char hex, got {sha:?}"
        );
        assert!(
            sha.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "expected_prefix_sha256 must be lowercase ASCII hex, got {sha:?}"
        );
        let bank_policy = self.bank_policy.clone();
        let slot = self.slots.get_mut(&self.active_slot).unwrap_or_else(|| {
            panic!("ReplayFromSnapshot on unknown slot `{}`", self.active_slot)
        });
        let (saved_tokens, saved_spans) = slot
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
            saved_tokens.len(),
            prefix_unchanged_tokens,
            "ReplayFromSnapshot prefix_unchanged_tokens ({prefix_unchanged_tokens}) != snapshot `{snapshot_id}` seq_len ({}) on slot `{}`",
            saved_tokens.len(),
            self.active_slot
        );
        let actual_resolved_sha = portia_exo::compute_resolved_spans_prefix_sha256(
            &saved_spans,
            &bank_policy,
            prefix_unchanged_tokens,
        );
        assert_eq!(
            sha, actual_resolved_sha,
            "snapshot_prefix_sha256_mismatch on `{snapshot_id}` (slot `{}` prefix[0:{prefix_unchanged_tokens}]): actual={actual_resolved_sha} != expected={sha}",
            self.active_slot
        );
        slot.tokens = saved_tokens;
        slot.spans = saved_spans;
        truncate_replay_spans_in_place(&mut slot.spans, prefix_unchanged_tokens);
        let mut replayed = 0usize;
        for sp in &suffix_spans {
            replayed += sp.token_ids.len();
            slot.tokens.extend_from_slice(&sp.token_ids);
            slot.spans.push(sp.clone());
        }
        let seq_len_after = slot.tokens.len();
        if let Some(post_snap) = save_post_replay_snapshot {
            let cur = (slot.tokens.clone(), slot.spans.clone());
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
        truncate_replay_spans_in_place(&mut slot.spans, recompute_from);
        for span in &replacement_spans {
            slot.tokens.extend_from_slice(&span.token_ids);
            slot.spans.push(span.clone());
        }
        let seq_len_after = slot.tokens.len();
        if let Some(post_snap) = save_post_splice_snapshot {
            let cur = (slot.tokens.clone(), slot.spans.clone());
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
        let parent_effort = scheduler.node(&ActorNodeId::root()).unwrap().episode.effort;
        assert_eq!(
            node.episode.effort, parent_effort,
            "fork inherited the root effort"
        );
        let frame =
            portia_exo::ExoEpisodeState::frame_effort_system_tokens(parent_effort, |body| {
                worker.enc.encode_plain(body)
            })
            .unwrap();
        // Fold can legitimately emit other system text messages. Count the framed effort body.
        let mut headers = kv_tokens
            .windows(frame.len())
            .enumerate()
            .filter_map(|(index, window)| (window == frame.as_slice()).then_some(index));
        let index = headers
            .next()
            .expect("Byte-0 contains a thinking-effort frame");
        assert!(
            headers.next().is_none(),
            "effort frame duplicated for {actor_id}"
        );
        assert!(
            kv_tokens[index..].starts_with(frame.as_slice()),
            "effort value changed"
        );
        let first_non_system = kv_tokens
            .iter()
            .position(|&tid| {
                [
                    TOK_MESSAGE_USER,
                    TOK_MESSAGE_MODEL,
                    TOK_MESSAGE_TOOL,
                    ExoRoleEnvelope::Parent.token_id(),
                    ExoRoleEnvelope::Child.token_id(),
                ]
                .contains(&tid)
            })
            .unwrap_or(kv_tokens.len());
        assert!(
            index + frame.len() <= first_non_system,
            "effort frame follows first non-system message"
        );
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
    init_git_repo_with_checks(root, files, &[]);
}

fn init_git_repo_with_checks(root: &Path, files: &[(&str, &str)], checks: &[(&str, &str)]) {
    std::fs::create_dir_all(root).expect("mkdir repo");
    let mut suite = String::from(
        r#"import ast
import unittest
from pathlib import Path

class Checks(unittest.TestCase):
    def test_source_syntax(self):
        sources = sorted(Path("src").rglob("*.py"))
        self.assertTrue(sources)
        for path in sources:
            ast.parse(path.read_text(), filename=str(path))

"#,
    );
    for (name, body) in checks {
        suite.push_str(&format!("    def test_{name}(self):\n"));
        for line in body.lines() {
            suite.push_str(&format!("        {line}\n"));
        }
    }
    std::fs::write(root.join("test_workspace.py"), suite).expect("write verification tests");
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
        effort: None,
    }
}

fn commit_check(msg: &str, check: &str) -> CommitRequest {
    CommitRequest {
        message: msg.to_string(),
        verify_cmd: NonEmptyVec::from_head_tail(
            "python3".to_string(),
            ["-m".into(), "unittest".into(), format!("test_workspace.Checks.test_{check}")],
        ),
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
    init_git_repo_with_checks(
        &repo,
        &[
            ("src/__init__.py", ""),
            ("src/api.py", "def weighted_sum(items: list[int]) -> int:\n    return 0\n"),
            ("tests/__init__.py", ""),
        ],
        &[
            ("integrated", "from tests.test_api import run_assertions; run_assertions()"),
            ("impl_is_blind", "import pathlib, src.api\nassert not pathlib.Path('tests/test_api.py').exists()\nassert src.api.weighted_sum([0, 5]) == 5"),
            ("spec_is_blind", "import py_compile, src.api\npy_compile.compile('tests/test_api.py', doraise=True)\ntry:\n    src.api.weighted_sum([1])\n    raise AssertionError('not blind')\nexcept NotImplementedError:\n    pass"),
        ],
    );
    let sandbox =
        JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
            ),
            WorkspaceLease::default(),
        )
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
        &commit_check("@scaffold contract", "source_syntax"),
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
    worker.push_json("tests/spec", ExoChannel::Commit, &commit_check("spec_is_blind", "spec_is_blind"));
    worker.push_json("tests/spec", ExoChannel::Respond, &respond_ok("spec ready", &["tests/test_api.py"]));

    // The reviewer sees a failing merged test for the off-by-one implementation.
    worker.push_json("impl/api", ExoChannel::Edit, &single_edit("src/api.py", "    raise NotImplementedError", "    return sum(i * x for i, x in enumerate(items))"));
    worker.push_json("impl/api", ExoChannel::Commit, &commit_check("impl_is_blind", "impl_is_blind"));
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
    worker.push_json("root", ExoChannel::Commit, &commit_check("verify merge", "integrated"));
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

    // Verify `kv_slot_prefix: Some("ep42")` DOES run `page_inactive_slots` on its prefixed slots in `gym`!
    let repo2 = tmp.path().join("repo_prefixed");
    init_git_repo(&repo2, &[("a.py", "X = 1\n")]);
    let sb2 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo2).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("sb2");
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
    assert!(prefixed_worker.page_call_count > 0);
}

#[tokio::test]
async fn cached_clone_boot_trim_d3_d4_d5_d6_and_blocking_msg_parent_budget_auto_resume() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo_with_checks(
        &repo,
        &[
            ("src/__init__.py", ""),
            ("src/core.py", "def triple(x: int) -> int:\n    return 0\n"),
            ("src/extra.py", "BONUS = 0\n"),
            ("tests/__init__.py", ""),
            ("docs/notes.md", "# Notes\n"),
        ],
        &[
            ("integrated", "from tests.test_core import check; check()"),
            ("docs_ready", "assert 'Ready.' in open('docs/notes.md').read()"),
            ("implementation", "from src.core import triple; assert triple(7) == 23"),
            ("spec_syntax", "import py_compile; py_compile.compile('tests/test_core.py', doraise=True)"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json("root", ExoChannel::Edit, &single_edit("docs/notes.md", "# Notes", "# Notes\nInit."));
    worker.push_text("root", ExoChannel::Fold, "ctx.keep_goal().h2(\"Setup\", \"notes initialized\").keep_last_turns(0).build()");
    worker.push_json("root", ExoChannel::Commit, &commit_check("@scaffold notes", "source_syntax"));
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

    worker.push_json("tests/spec", ExoChannel::Commit, &commit_check("spec_syntax", "spec_syntax"));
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
    worker.push_json("impl/core", ExoChannel::Commit, &commit_check("implementation", "implementation"));
    worker.push_json("impl/core", ExoChannel::Respond, &respond_ok("impl done", &["src/core.py", "src/extra.py"]));

    // Woken supervisor auto-resume when parent burns all `supervisor_awake_turn_budget` (6) turns without `MsgSubagent`:
    worker.push_json("coord/aux", ExoChannel::MsgParent, &msg_parent_req("Blocking ping.", true));
    for hi in 1..=6 {
        worker.push_json("root", ExoChannel::Read, &read_span("docs/notes.md", 1, hi));
    }
    worker.push_json("coord/aux", ExoChannel::Commit, &commit_check("docs_ready", "docs_ready"));
    worker.push_json("coord/aux", ExoChannel::Respond, &respond_ok("docs done", &["docs/notes.md"]));

    worker.push_json("root", ExoChannel::Commit, &commit_check("integrated", "integrated"));
    worker.push_json("root", ExoChannel::Respond, &respond_ok("all merged", &["src/core.py", "src/extra.py", "tests/test_core.py", "docs/notes.md"]));

    let goal = "# Spec\n\n1. Implement `triple`.\n2. Add `tests/test_core.py`.\n3. Update `docs/notes.md`.\n";
    let mut custom_cfg = ActorSchedulerConfig {
        max_tree_depth: 3,
        max_concurrent_gpu_slots: 3,
        max_children_per_fork: 4,
        max_total_turns: 48,
        ..ActorSchedulerConfig::default()
    };
    custom_cfg.resource_profile.supervisor_awake_turn_budget = 6;
    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        goal,
        TmlReasoningEffort::HIGH,
        custom_cfg,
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
    init_git_repo_with_checks(&repo, &[("src/sol.py", "ANS = 0\n")],
        &[
            ("solution", "import src.sol; assert src.sol.ANS == 42"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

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
    worker.push_json("cand/a", ExoChannel::Commit, &commit_check("solution", "solution"));
    worker.push_json("cand/b", ExoChannel::Read, &read_span("src/sol.py", 1, 5));
    worker.push_json("cand/c", ExoChannel::Read, &read_span("src/sol.py", 1, 5));
    worker.push_json("cand/a", ExoChannel::Respond, &respond_ok("cand/a won", &["src/sol.py"]));
    worker.push_json("cand/b", ExoChannel::Read, &read_span("src/sol.py", 1, 5));
    worker.push_json("cand/c", ExoChannel::Read, &read_span("src/sol.py", 1, 5));

    worker.push_json("root", ExoChannel::Commit, &commit_check("solution", "solution"));
    worker.push_json("root", ExoChannel::Fork, &ForkRequest { kind: ExoForkKind::Helper, subtasks: NonEmptyVec::singleton(subtask("sub/coord", ExoRoleStance::Coordinator, ForkBootMode::DoorwayFresh, owned_prefixes(&["docs"]), "Docs.")) });
    worker.push_json("sub/coord", ExoChannel::Fork, &ForkRequest { kind: ExoForkKind::Helper, subtasks: NonEmptyVec::singleton(subtask("leaf", ExoRoleStance::Implementer, ForkBootMode::DoorwayFresh, owned_prefixes(&["docs"]), "Leaf.")) });
    worker.push_json("sub/coord/leaf", ExoChannel::MsgParent, &msg_parent_req("Blocked.", true));
    worker.push_json("sub/coord", ExoChannel::Escalate, &EscalateRequest { blocker: "contradictory docs spec".into(), options: NonEmptyVec::singleton("skip docs".into()) });
    worker.push_json("root", ExoChannel::Respond, &respond_ok("speculative winner integrated", &["src/sol.py"]));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Solve src/sol.py.",
        TmlReasoningEffort::HIGH,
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
    init_git_repo_with_checks(
        &repo,
        &[
            ("src/shared.py", "X = 0\n"),
            ("src/child.py", "Y = 1\n"),
            ("docs/notes.md", &notes_blob),
        ],
        &[
            ("solution", "import src.shared; assert src.shared.X == 50"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    let partial_edit = r#"{"edits":[{"path":"src/shared.py""#;
    worker.push_turn("root", ScriptedTurn::truncated(ExoChannel::Edit, partial_edit));
    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 0", "X = 10"));
    worker.push_json("root", ExoChannel::Commit, &commit_check("checkpoint t2", "source_syntax"));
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
    worker.push_json("impl/ch", ExoChannel::Commit, &commit_check("child t1", "source_syntax"));
    worker.push_json("impl/ch", ExoChannel::Edit, &single_edit("src/child.py", "Y = 1", "Y = 888"));
    worker.push_json("impl/ch", ExoChannel::Rewind, &RewindRequest { to_turn: TurnId(1), lesson: "revert child.py".into() });
    worker.push_json("impl/ch", ExoChannel::MsgParent, &msg_parent_req("Ping parent.", false));

    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 10", "X = 30"));
    worker.push_json("root", ExoChannel::Commit, &commit_check("parent X = 30", "source_syntax"));
    worker.push_json("root", ExoChannel::MsgSubagent, &MsgSubagentRequest { to: NonEmptyVec::singleton(ActorId::new("impl/ch").unwrap()), directive: "finish".into(), grant_paths: Vec::new() });
    worker.push_json("impl/ch", ExoChannel::Respond, &respond_ok("child X = 20", &["src/shared.py"]));

    worker.push_text("root", ExoChannel::Fold, "ctx.keep_goal().h2(\"Merge\", \"resolving conflict\").keep_last_turns(0).build()");
    worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 30", "X = 50"));
    worker.push_json("root", ExoChannel::Commit, &commit_check("solution", "solution"));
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

    scheduler.step_next_turn(&mut worker).await.expect("truncated edit");
    let root_tree = &scheduler.node(scheduler.root_id()).unwrap().episode.context_tree;
    let portia_exo::ContextNode::TurnRecord(record) =
        &root_tree.children.last().expect("first tool observation").label
    else {
        panic!("expected a turn for the truncated edit");
    };
    assert_eq!(record.raw_payload, partial_edit);
    assert!(record.call.is_none());
    assert!(matches!(
        &record.outcome,
        portia_exo::ExoToolOutcome::ModelError {
            channel: ExoChannel::Edit,
            error: portia_exo::ModelVisibleToolError::PayloadTruncated { .. },
        }
    ));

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
    tok.to_string(false).expect("tok json")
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
    assert!(hf_enc.encode_plain("<|end_message|>").unwrap().len() > 1);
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
        JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
            ),
            WorkspaceLease::default(),
        )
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
            &commit_check("seal 42", "source_syntax"),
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
        effort_milli in 0_u16..1000,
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
                InProcessGuestPort::new(
                portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
            ),
                WorkspaceLease::default(),
            )
            .await
            .expect("init jj");

            let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
            let mut scheduler = ActorScheduler::boot_root(
                &mut worker,
                sandbox,
                "Maintain exact KV == DOM across random Fold, Commit, Rewind, and Truncated turns.",
                TmlReasoningEffort::from_milli(effort_milli).unwrap(),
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
                    SchedPropOp::CommitA if legal.contains(ExoChannel::Commit) && cur_val != 0 => {
                        worker.push_turn(
                            "root",
                            ScriptedTurn::json(
                                ExoChannel::Commit,
                                &commit_check(&format!("seal {turn_idx}"), "source_syntax"),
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

#[tokio::test]
async fn organ_welds_plate24b_explicit_verify_reviewer_fork_replay_tape_breakpoints_and_unstranded_escalate() {
    use portia_exo::{CheckpointPauseReason, FlightBreakpointPolicy, RunResourceProfile};

    // Part A: Single-actor root run verifying:
    //   1. `effort == 0` -> `max_orient_thinking_tokens == 0`,
    //   2. `Plate 24B` empty pre-delimiter `[t{turn} op={ch} kv={seq_len}]\n` on BOTH `Ok` and `ModelError`,
    //   3. Trivial `Commit { verify_cmd: ["true"] }` rejected with `ModelError`,
    //   4. Exploratory `Bash("ls")` & `Python("{'a': 1}")` do NOT flip `DirtyUnverified -> VerifiedDiff`,
    //      and a failed exploratory command preserves a successfully sealed Commit,
    //   5. `Exo` executes the 3rd identical `Read` at unchanged `mutation_epoch`,
    //   6. `L23` `l23_clause_attn_mass` drop surfaces `neglected_clauses=[c1]` in `Fold` HUD, and
    //      `v41_whitened_max_lag4_cos = Some(0.92)` arms `Visit-41` deflator on the next turn,
    //   7. `FlightBreakpointPolicy::break_before_respond` pauses warm before `Respond` and resumes cleanly,
    //   8. `receipt.replay_root_on_cpu(...)` replays the full multi-turn episode in `< 20 ms` (`0` GPU / `0` container I/O)!
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo_a = tmp.path().join("repo_a");
    init_git_repo_with_checks(&repo_a, &[("src/calc.py", "def add(a: int, b: int) -> int:\n    return 0\n")],
        &[
            ("add", "from src.calc import add\nself.assertEqual(add(2, 3), 5)"),
        ],
    );
    let sb_a = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_a).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
        .await
        .expect("init sb_a");

    let mut worker_a = ExactPythonModelShadowWorker::new_byte_bpe();
    // t0, t1, t2: three identical reads succeed in the same epoch.
    worker_a.push_turn(
        "root",
        ScriptedTurn::json(ExoChannel::Read, &read_span("src/calc.py", 1, 2))
            .with_telemetry(vec![0.5, 0.5], Some(0.10)),
    );
    worker_a.push_turn(
        "root",
        ScriptedTurn::json(ExoChannel::Read, &read_span("src/calc.py", 1, 2))
            .with_telemetry(vec![0.88, 0.12], Some(0.92)),
    );
    worker_a.push_turn(
        "root",
        ScriptedTurn::json(ExoChannel::Read, &read_span("src/calc.py", 1, 2)),
    );
    // t3: Edit `src/calc.py` (`DirtyUnverified`)
    worker_a.push_json(
        "root",
        ExoChannel::Edit,
        &single_edit("src/calc.py", "    return 0", "    return a + b"),
    );
    // t4: Trivial `Commit { verify_cmd: ["true"] }` -> rejected (`ModelError`)
    worker_a.push_json(
        "root",
        ExoChannel::Commit,
        &CommitRequest {
            message: "trivial true must fail".to_string(),
            verify_cmd: NonEmptyVec::singleton("true".to_string()),
        },
    );
    // t5: Exploratory `Bash("ls src")` -> must NOT flip `DirtyCheckFailed`/`DirtyUnverified` -> `VerifiedDiff`!
    worker_a.push_json(
        "root",
        ExoChannel::Bash,
        &BashRequest {
            cmd: "ls src".to_string(),
            timeout_ms: Some(5_000),
        },
    );
    // t6: Exploratory `Python("{'probe': 1}")` -> still NOT `VerifiedDiff`!
    worker_a.push_text("root", ExoChannel::Python, "{'probe': 1}\n");
    // t7: `Fold` pruning prior turns (`D-01` receipt retained + `L23` `neglected_clauses=[c1]` observed!)
    worker_a.push_text(
        "root",
        ExoChannel::Fold,
        "ctx.keep_goal().section(\"Summary\", \"patched add\").keep_last_turns(1).build()",
    );
    // t8: Commit a passing unittest for add(2, 3) -> flips to `VerifiedDiff`
    //     and triggers `FlightBreakpointPolicy::break_before_respond` warm pause!
    worker_a.push_json("root", ExoChannel::Commit, &commit_check("add", "add"));
    // t9 (after warm resume): Failing exploratory `Bash("grep -q NONEXISTENT_XYZ src/calc.py")` -> exit 1,
    //     must NOT demote `VerifiedDiff -> DirtyCheckFailed`!
    worker_a.push_json(
        "root",
        ExoChannel::Bash,
        &BashRequest {
            cmd: "grep -q NONEXISTENT_XYZ src/calc.py".to_string(),
            timeout_ms: Some(5_000),
        },
    );
    // t10: `Respond` succeeds cleanly because `VerifiedDiff` was preserved!
    worker_a.push_json("root", ExoChannel::Respond, &respond_ok("add implemented", &["src/calc.py"]));

    let profile = RunResourceProfile {
        breakpoints: FlightBreakpointPolicy {
            pause_every_turns: 0,
            catastrophe_max_turns: 100,
            break_on_rut: false,
            rut_v41_cos_threshold: 0.85,
            break_on_clause_drop: false,
            break_on_truncated: false,
            break_before_respond: true,
            keep_warm_on_pause: true,
        },
        ..RunResourceProfile::default()
    };
    let cfg_a = ActorSchedulerConfig {
        max_total_turns: 32,
        ..ActorSchedulerConfig::from_resource_profile(profile)
    };

    let mut sched_a = ActorScheduler::boot_root(
        &mut worker_a,
        sb_a,
        "# Goal\n\n1. Implement `add(a, b)`.\n2. Keep clean signature.\n",
        TmlReasoningEffort::NONE,
        cfg_a,
        99,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot sched_a");

    // Run until `BeforeRespond` warm pause fires right after t8 (`assert add(2, 3) == 5`):
    let paused_receipt = sched_a
        .run_until_root_done(&mut worker_a)
        .await
        .expect("run to BeforeRespond pause");
    assert_eq!(
        paused_receipt.paused_at_checkpoint,
        Some(CheckpointPauseReason::BeforeRespond {
            actor: ActorNodeId::root()
        })
    );
    assert!(!paused_receipt.exhausted_turn_budget);
    // Verify exploratory t5 & t6 kept posture non-verified (`DirtyCheckFailed` after t4 failed commit):
    assert_eq!(paused_receipt.turn_records[5].posture_after, WorktreePosture::DirtyCheckFailed);
    assert_eq!(paused_receipt.turn_records[6].posture_after, WorktreePosture::DirtyCheckFailed);
    assert_eq!(paused_receipt.turn_records[8].posture_after, WorktreePosture::VerifiedDiff);

    // Resume from warm pause to completion (t9 failing grep preserves `VerifiedDiff` -> t10 `Respond`):
    let final_receipt_a = sched_a
        .run_until_root_done(&mut worker_a)
        .await
        .expect("resume after BeforeRespond pause");
    assert!(final_receipt_a.paused_at_checkpoint.is_none());
    assert!(matches!(
        final_receipt_a.root_status,
        ActorRunStatus::Completed { .. }
    ));
    assert_eq!(final_receipt_a.turn_records[9].posture_after, WorktreePosture::VerifiedDiff);

    // Verify Plate 24B wire headers (`<|message_tool|>read<|content_text|>[t0 op=read kv=...]\n` and
    // `<|message_tool|>commit<|content_tool_error|>[t4 op=commit kv=...]\n`, naming the tool channel):
    let root_prefills = worker_a.prefills("root");
    assert!(
        root_prefills
            .iter()
            .any(|p| p.starts_with("<|message_tool|>read<|content_text|>[t0 op=read kv=")),
        "missing Plate 24B Ok wire header in: {root_prefills:?}"
    );
    assert!(final_receipt_a.turn_records[..3].iter().all(|turn| turn.outcome_ok));
    assert!(
        root_prefills
            .iter()
            .any(|p| p.starts_with("<|message_tool|>commit<|content_tool_error|>[t4 op=commit kv=")
                && p.contains("trivial no-op verify_cmd")),
        "missing trivial Commit verify_cmd rejection in: {root_prefills:?}"
    );

    // Verify `L23` `neglected_clauses=[c1]` in Fold HUD AND `Visit-41` lag-4 cosine arming on t2:
    let fold_huds = &worker_a.observed_fold_huds_by_slot["root"];
    assert!(
        fold_huds.iter().any(|h| h.contains("neglected_clauses=[c1]")),
        "expected L23 neglected_clauses=[c1] in Fold HUDs: {fold_huds:?}"
    );
    assert!(
        worker_a.observed_deflators_by_slot["root"][2].is_some(),
        "v41_whitened_max_lag4_cos=0.92 (>= 0.85) on t1 must arm Visit-41 deflator on t2!"
    );

    // Part A2: `< 20 ms` offline CPU `EpisodeReplayTape` verification on a clean multi-turn root episode!
    let repo_tape = tmp.path().join("repo_tape");
    init_git_repo_with_checks(&repo_tape, &[("src/m.py", "V = 1\n")],
        &[
            ("value", "from src.m import V\nself.assertEqual(V, 9)"),
        ],
    );
    let sb_tape = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_tape).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
            .await
            .expect("sb_tape");
    let mut worker_tape = ExactPythonModelShadowWorker::new_byte_bpe();
    worker_tape.push_json("root", ExoChannel::Edit, &single_edit("src/m.py", "V = 1", "V = 9"));
    worker_tape.push_text(
        "root",
        ExoChannel::Fold,
        "ctx.keep_goal().section(\"S\", \"V=9\").keep_last_turns(0).build()",
    );
    worker_tape.push_json("root", ExoChannel::Commit, &commit_check("value", "value"));
    worker_tape.push_json("root", ExoChannel::Respond, &respond_ok("done V=9", &["src/m.py"]));

    let mut sched_tape = ActorScheduler::boot_root(
        &mut worker_tape,
        sb_tape,
        "Set V = 9.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig::default(),
        11,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot sched_tape");
    let tape_receipt = sched_tape
        .run_until_root_done(&mut worker_tape)
        .await
        .expect("run sched_tape");
    let cpu_t0 = std::time::Instant::now();
    let (replayed_env, summary, _spans) = tape_receipt
        .replay_root_on_cpu(BankResolutionPolicy::AllRequestedMounted)
        .expect("offline CPU replay from EpisodeReplayTape must succeed");
    let cpu_elapsed = cpu_t0.elapsed();
    assert!(
        cpu_elapsed < std::time::Duration::from_millis(25),
        "CPU EpisodeReplayTape replay took {cpu_elapsed:?}"
    );
    assert_eq!(summary.turns_executed, 4);
    assert_eq!(replayed_env.epistemic, tape_receipt.final_root_epistemic);

    // Part B: Multi-actor supervision verifying:
    //   1. Dirty-parent writable `Implementer` fork rejected with `SupervisionRejected`, while
    //      0-owned-path `Reviewer` fork while `VerifiedDiff` preserves `VerifiedDiff` (`0` clobber to `IntegrationUnverified`!),
    //   2. Oversized `@scaffold` diff spills to `.exo_spill/scaffold.diff` (`readable via Read`),
    //   3. Sibling `Escalate` does NOT strand `completed_unmerged_children` (`Child A` merged cleanly when `Child B` escalates!).
    let repo_b = tmp.path().join("repo_b");
    init_git_repo_with_checks(
        &repo_b,
        &[
            ("src/a.py", "A = 0\n"),
            ("src/b.py", "B = 0\n"),
            ("src/big.py", "BIG = 0\n"),
        ],
        &[
            ("merged", "from src.a import A\nself.assertEqual(A, 7)"),
        ],
    );
    let sb_b = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_b).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
        .await
        .expect("sb_b");
    let mut worker_b = ExactPythonModelShadowWorker::new_byte_bpe();

    let huge_doc = format!("BIG = 1\n# {}\n", "scaffold_line_padding ".repeat(80));
    worker_b.push_json("root", ExoChannel::Edit, &single_edit("src/big.py", "BIG = 0\n", &huge_doc));
    // Attempt writable `Implementer` fork while `DirtyUnverified` -> rejected with `SupervisionRejected`!
    worker_b.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::singleton(subtask(
                "impl/rejected",
                ExoRoleStance::Implementer,
                ForkBootMode::DoorwayFresh,
                owned_prefixes(&["src/a.py"]),
                "Must be rejected while dirty.",
            )),
        },
    );
    // Seal `@scaffold` via `Commit` (`VerifiedDiff`):
    worker_b.push_json("root", ExoChannel::Commit, &commit_check("seal big scaffold", "source_syntax"));
    // Fork 2 siblings (`impl/a` completes, `impl/b` escalates) under tight `doorway_charter_max_tokens = 180`
    // so `@scaffold` diff spills to `.exo_spill/scaffold.diff`:
    worker_b.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                subtask(
                    "impl/a",
                    ExoRoleStance::Implementer,
                    ForkBootMode::DoorwayFresh,
                    owned_prefixes(&["src/a.py"]),
                    "Read spilled diff and set A = 7.",
                ),
                [subtask(
                    "impl/b",
                    ExoRoleStance::Implementer,
                    ForkBootMode::DoorwayFresh,
                    owned_prefixes(&["src/b.py"]),
                    "Escalate blocker.",
                )],
            ),
        },
    );
    worker_b.push_json("impl/a", ExoChannel::Read, &read_span(".exo_spill/scaffold.diff", 1, 5));
    worker_b.push_json("impl/a", ExoChannel::Edit, &single_edit("src/a.py", "A = 0", "A = 7"));
    worker_b.push_json("impl/a", ExoChannel::Commit, &commit_check("merged", "merged"));
    worker_b.push_json("impl/a", ExoChannel::Respond, &respond_ok("A = 7 ready", &["src/a.py"]));

    // Give `impl/b` 3 exploratory turns so `impl/a` finishes first into `completed_unmerged_children`,
    // and then `impl/b` escalates on turn 3 (proving `handle_child_escalation` merges `impl/a`!).
    worker_b.push_json("impl/b", ExoChannel::Read, &read_span("src/b.py", 1, 1));
    worker_b.push_json("impl/b", ExoChannel::Read, &read_span("src/b.py", 1, 2));
    worker_b.push_json(
        "impl/b",
        ExoChannel::Bash,
        &BashRequest {
            cmd: "ls src".to_string(),
            timeout_ms: Some(5_000),
        },
    );
    worker_b.push_json(
        "impl/b",
        ExoChannel::Escalate,
        &EscalateRequest {
            blocker: "missing spec for B".to_string(),
            options: NonEmptyVec::singleton("keep B = 0".to_string()),
        },
    );

    // Root verifies merged `A == 7` -> enters `VerifiedDiff`, then spawns 0-edit `Reviewer`:
    worker_b.push_json("root", ExoChannel::Commit, &commit_check("merged", "merged"));
    worker_b.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Helper,
            subtasks: NonEmptyVec::singleton(subtask(
                "review/zero_edit",
                ExoRoleStance::Reviewer,
                ForkBootMode::DoorwayFresh,
                OwnedPathSet::Unrestricted,
                "Audit A == 7 with zero edits.",
            )),
        },
    );
    worker_b.push_json("review/zero_edit", ExoChannel::Read, &read_span("src/a.py", 1, 5));
    worker_b.push_json("review/zero_edit", ExoChannel::Respond, &respond_ok("LGTM", &[]));

    // Because 0-edit `Reviewer` preserved `root` `VerifiedDiff` (`0` clobber to `IntegrationUnverified`),
    // `root` can IMMEDIATELY `Respond` on the very next turn without re-running tests!
    worker_b.push_json(
        "root",
        ExoChannel::Respond,
        &respond_ok("merged A=7 and reviewed cleanly", &["src/a.py", "src/big.py"]),
    );

    let mut cfg_b = ActorSchedulerConfig {
        max_concurrent_gpu_slots: 4,
        max_sibling_batch_size: 2,
        max_total_turns: 32,
        ..ActorSchedulerConfig::default()
    };
    cfg_b.resource_profile.doorway_charter_max_tokens = 180;

    let mut sched_b = ActorScheduler::boot_root(
        &mut worker_b,
        sb_b,
        "Update src/a.py and review.",
        TmlReasoningEffort::XHigh099,
        cfg_b,
        314,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot sched_b");

    let receipt_b = sched_b
        .run_until_root_done(&mut worker_b)
        .await
        .expect("run sched_b");
    assert!(matches!(
        receipt_b.root_status,
        ActorRunStatus::Completed { .. }
    ));
    assert_eq!(
        std::fs::read_to_string(repo_b.join("src/a.py")).unwrap(),
        "A = 7\n",
        "completed sibling impl/a MUST be octo-merged into root even when impl/b escalated!"
    );
    let impl_a_node = sched_b
        .node(&ActorNodeId(ActorId::new("impl/a").unwrap()))
        .unwrap();
    assert!(
        impl_a_node
            .charter
            .as_ref()
            .unwrap()
            .wire_body
            .contains(".exo_spill/scaffold.diff"),
        "oversized @scaffold diff must spill to .exo_spill/scaffold.diff"
    );
}

#[tokio::test]
async fn resume_persisted_root_preserves_context_tree_monotonic_turn_id_and_warm_vs_cold_kv() {
    let dir = tempfile::tempdir().expect("tempdir");
    init_git_repo_with_checks(dir.path(), &[("src/val.py", "VAL = 1\n")],
        &[
            ("val", "import src.val; assert src.val.VAL == 3"),
        ],
    );

    let sb_initial = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::from_tempdir(&dir).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sb");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Edit,
        &single_edit("src/val.py", "VAL = 1", "VAL = 2"),
    );
    worker.push_json("root", ExoChannel::Commit, &commit_check("set VAL = 2", "source_syntax"));

    let mut pause_cfg = ActorSchedulerConfig {
        max_total_turns: 16,
        ..ActorSchedulerConfig::default()
    };
    pause_cfg.resource_profile.breakpoints.pause_every_turns = 2;

    let mut sched1 = ActorScheduler::boot_root(
        &mut worker,
        sb_initial,
        "Update VAL to 3 after checkpointing VAL = 2.",
        TmlReasoningEffort::XHigh099,
        pause_cfg.clone(),
        777,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let r1 = sched1.run_until_root_done(&mut worker).await.expect("run 2 turns");
    assert_eq!(r1.total_turns_executed, 2);
    assert!(matches!(
        r1.paused_at_checkpoint,
        Some(portia_exo::CheckpointPauseReason::Periodic { turns_executed: 2 })
    ));

    let persisted_root = sched1
        .node(&ActorNodeId::root())
        .expect("root node")
        .episode
        .clone();
    let saved_checkpoints = sched1.sandbox().checkpoints().clone();
    assert_eq!(saved_checkpoints.len(), 1);
    let sb_after_pause = sched1.into_sandbox();
    let warm_tokens_before = worker.slots.get("root").expect("warm root slot").tokens.clone();

    // 1. Warm resume (`warm_kv_already_live == true`) with an appended operator directive tail node:
    //    preserves existing `ContextTree` `TurnRecord`s (`t0`, `t1`), monotonic next `TurnId(2)` &
    //    `global_step == 2`, and prefills ONLY the appended tail without wiping warm KV!
    let mut warm_state = persisted_root.clone();
    let directive_body = "[operator directive]\nSet VAL = 3 and verify.";
    let directive_hdr_bpe = BytePlusOneBpeEncoder.encode_plain("operator_directive").unwrap();
    let directive_body_bpe = BytePlusOneBpeEncoder.encode_plain(directive_body).unwrap();
    let directive_tokens = portia_exo::FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::Parent,
        &directive_hdr_bpe,
        &directive_body_bpe,
    );
    warm_state.context_tree.children.push(portia_core::hylo::RoseTree {
        label: portia_exo::ContextNode::FoldedSection {
            title: "operator_directive".to_string(),
            markdown_body: directive_body.to_string(),
            wire_text: directive_body.to_string(),
            tokens: directive_tokens.clone(),
            post_node_snapshot: None,
        },
        children: Vec::new(),
    });

    worker.push_json(
        "root",
        ExoChannel::Edit,
        &single_edit("src/val.py", "VAL = 2", "VAL = 3"),
    );

    let mut resume_cfg_warm = pause_cfg.clone();
    resume_cfg_warm.resource_profile.breakpoints.pause_every_turns = 1;

    let mut sched_warm = ActorScheduler::resume_persisted_root(
        &mut worker,
        sb_after_pause,
        warm_state,
        r1.total_turns_executed,
        resume_cfg_warm,
        777,
        Arc::new(BytePlusOneBpeEncoder),
        true,
    )
    .await
    .expect("warm resume_persisted_root");

    let warm_slot_after_boot = worker.slots.get("root").expect("warm slot retained");
    assert_eq!(
        warm_slot_after_boot.tokens.len(),
        warm_tokens_before.len() + directive_tokens.len(),
        "warm resume must retain existing KV prefix and prefill only newly appended tail tokens"
    );
    assert_eq!(
        &warm_slot_after_boot.tokens[..warm_tokens_before.len()],
        warm_tokens_before.as_slice()
    );

    let r2 = sched_warm
        .run_until_root_done(&mut worker)
        .await
        .expect("step t2 on warm resume");
    assert_eq!(r2.total_turns_executed, 3);
    assert_eq!(r2.turn_records.len(), 1);
    assert_eq!(r2.turn_records[0].global_step, 2);
    assert_eq!(r2.turn_records[0].turn_id, TurnId(2));

    let cold_persisted_state = sched_warm
        .node(&ActorNodeId::root())
        .expect("root node after t2")
        .episode
        .clone();
    let expected_cold_tape = flatten_token_tape(&cold_persisted_state.context_tree);

    // 2. Cold resume (`warm_kv_already_live == false`) on a brand-new `ExactPythonModelShadowWorker`
    //    + freshly attached `JjSandbox` with `restore_checkpoints`: replays `flatten_token_tape`
    //    via `prefill_token_batches`, keeps `Rewind` to `t1` legal via restored checkpoints,
    //    and continues cleanly from `TurnId(3)` (`global_step == 3`)!
    let mut fresh_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::from_tempdir(&dir).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("re-attach sb");
    fresh_sb.restore_checkpoints(saved_checkpoints);

    let mut cold_worker = ExactPythonModelShadowWorker::new_byte_bpe();
    cold_worker.push_json("root", ExoChannel::Commit, &commit_check("val", "val"));
    cold_worker.push_json(
        "root",
        ExoChannel::Respond,
        &respond_ok("updated VAL to 3", &["src/val.py"]),
    );

    let mut finish_cfg = ActorSchedulerConfig {
        max_total_turns: 16,
        ..ActorSchedulerConfig::default()
    };
    finish_cfg.resource_profile.breakpoints.pause_every_turns = 0;

    let mut sched_cold = ActorScheduler::resume_persisted_root(
        &mut cold_worker,
        fresh_sb,
        cold_persisted_state,
        r2.total_turns_executed,
        finish_cfg,
        777,
        Arc::new(BytePlusOneBpeEncoder),
        false,
    )
    .await
    .expect("cold resume_persisted_root");

    assert_eq!(
        sched_cold
            .node(&ActorNodeId::root())
            .unwrap()
            .episode
            .epistemic
            .sealed_checkpoints_available,
        1,
        "restore_checkpoints must keep sealed checkpoints available across cold resume"
    );
    let replayed_slot = cold_worker.slots.get("root").expect("replayed root slot");
    assert_eq!(replayed_slot.tokens.len(), expected_cold_tape.total_tokens);

    let r3 = sched_cold
        .run_until_root_done(&mut cold_worker)
        .await
        .expect("finish episode after cold resume");
    assert!(matches!(r3.root_status, ActorRunStatus::Completed { .. }));
    assert_eq!(r3.total_turns_executed, 5);
    assert_eq!(r3.turn_records.len(), 2);
    assert_eq!(r3.turn_records[0].global_step, 3);
    assert_eq!(r3.turn_records[0].turn_id, TurnId(3));
    assert_eq!(r3.turn_records[1].global_step, 4);
    assert_eq!(r3.turn_records[1].turn_id, TurnId(4));
    assert_eq!(
        portia_exo::scheduler::count_turn_records_in_tree(&r3.final_root_context_tree),
        5
    );
}

#[tokio::test]
async fn lease_attenuation_enforces_subset_across_fork_kinds_and_msg_subagent_grants_and_prefix_sha256_matches_wire()
{
    use portia_exo::{compute_token_tape_prefix_sha256, flatten_token_tape, MsgSubagentRequest};
    use sha2::{Digest, Sha256};

    let owned_set = |paths: &[&str]| -> OwnedPathSet {
        OwnedPathSet::Prefixes(
            paths
                .iter()
                .map(|p| WorkspaceRelPath::new(*p).unwrap())
                .collect(),
        )
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("attenuation_repo");
    init_git_repo_with_checks(
        &repo,
        &[
            ("src/sub/mod.py", "SUB = 1\n"),
            ("src/other/mod.py", "OTHER = 1\n"),
        ],
        &[
            ("submodule", "from src.sub.mod import SUB\nself.assertEqual(SUB, 2)"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    // 1. Root forks `impl/sub` restricted to `src/sub` + a `Reviewer` `rev/audit` (`0` owned paths):
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                SubtaskSpec {
                    name: "impl/sub".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_set(&["src/sub"]),
                    contract: "Work inside src/sub only.".to_string(),
                    effort: None,
                },
                [SubtaskSpec {
                    name: "rev/audit".to_string(),
                    role_stance: ExoRoleStance::Reviewer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_set(&[]),
                    contract: "Audit read-only.".to_string(),
                    effort: None,
                }],
            ),
        },
    );

    // 2. Child `impl/sub` attempts `Fork` (`Subtasks`, `Helper`, AND `Speculative`) escaping `src/sub` -> all 3 rejected!
    for bad_kind in [
        ExoForkKind::Subtasks,
        ExoForkKind::Helper,
        ExoForkKind::Speculative,
    ] {
        worker.push_json(
            "impl+sub",
            ExoChannel::Fork,
            &ForkRequest {
                kind: bad_kind,
                subtasks: NonEmptyVec::singleton(SubtaskSpec {
                    name: "impl/escape".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_set(&["src/other"]),
                    contract: "Attempt out-of-lease fork.".to_string(),
                    effort: None,
                }),
            },
        );
    }
    // `rev/audit` (`ReadOnly` `Reviewer`, for which `legal_channels` already masks out `Fork` at the
    // grammar layer, and `AttenuatedChildLease::for_fork_subtask` also rejects `read_only` parents directly)
    // asks parent a blocking question so `root` wakes and tests `MsgSubagent.grant_paths` rejection:
    assert!(
        portia_exo::scheduler::AttenuatedChildLease::for_fork_subtask(
            &ActorNodeId(ActorId::new("rev/audit").unwrap()),
            &WorkspaceLease {
                actor_id: ActorId::new("rev/audit").unwrap(),
                owned_paths: owned_set(&[]),
                read_only: true,
            },
            WorktreePosture::Clean,
            &ActorNodeId(ActorId::new("rev/escape").unwrap()),
            ExoRoleStance::Implementer,
            &owned_set(&["src/sub"]),
        )
        .is_err(),
        "AttenuatedChildLease::for_fork_subtask must reject read_only parent leases"
    );
    worker.push_json(
        "rev+audit",
        ExoChannel::MsgParent,
        &portia_exo::MsgParentRequest {
            intent: "Can I edit?".to_string(),
            symbol: None,
            sig: None,
            blocking: true,
        },
    );
    worker.push_json(
        "impl+sub",
        ExoChannel::Edit,
        &single_edit("src/sub/mod.py", "SUB = 1", "SUB = 2"),
    );
    worker.push_json("impl+sub", ExoChannel::Commit, &commit_check("set SUB=2", "source_syntax"));
    worker.push_json(
        "impl+sub",
        ExoChannel::Respond,
        &respond_ok("stayed inside lease", &["src/sub/mod.py"]),
    );

    // 3. Root wakes on `rev/audit`'s blocking `MsgParent` and tries `MsgSubagent` granting writable paths to `Reviewer` -> rejected!
    worker.push_json(
        "root",
        ExoChannel::MsgSubagent,
        &MsgSubagentRequest {
            to: NonEmptyVec::singleton(ActorId::new("rev/audit").unwrap()),
            directive: "Try illegal Reviewer grant.".to_string(),
            grant_paths: vec![WorkspaceRelPath::new("src/other").unwrap()],
        },
    );
    // Root sends valid `MsgSubagent` without `grant_paths` to `rev/audit`, `rev/audit` responds, then root finishes:
    worker.push_json(
        "root",
        ExoChannel::MsgSubagent,
        &MsgSubagentRequest {
            to: NonEmptyVec::singleton(ActorId::new("rev/audit").unwrap()),
            directive: "Proceed read-only.".to_string(),
            grant_paths: Vec::new(),
        },
    );
    assert!(
        portia_exo::scheduler::AttenuatedChildLease::for_subagent_grant(
            &ActorNodeId::root(),
            &WorkspaceLease::default(),
            WorktreePosture::DirtyUnverified,
            &ActorNodeId(ActorId::new("impl/sub").unwrap()),
            ExoRoleStance::Implementer,
            &WorkspaceLease {
                actor_id: ActorId::new("impl/sub").unwrap(),
                owned_paths: owned_set(&["src/sub"]),
                read_only: false,
            },
            &[WorkspaceRelPath::new("src/other").unwrap()],
        )
        .is_err(),
        "AttenuatedChildLease::for_subagent_grant must reject dirty parent postures"
    );
    worker.push_json(
        "rev+audit",
        ExoChannel::Respond,
        &respond_ok("audit complete", &[]),
    );
    worker.push_json("root", ExoChannel::Commit, &commit_check("submodule", "submodule"));
    worker.push_json("root", ExoChannel::Respond, &respond_ok("done", &[]));

    let mut sched = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Verify monotonic WorkspaceLease attenuation and prefix SHA-256 framing.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_total_turns: 24,
            ..ActorSchedulerConfig::default()
        },
        4242,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    // Check `compute_token_tape_prefix_sha256` exact `<bank.wire_key()>\t<tid>\n` framing (`R-2`):
    let root_tree = &sched.node(&ActorNodeId::root()).unwrap().episode.context_tree;
    assert_eq!(
        compute_token_tape_prefix_sha256(root_tree, 0),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let flat = flatten_token_tape(root_tree);
    let mut manual_hasher = Sha256::new();
    let mut seen = 0usize;
    for sp in &flat.spans {
        let key = sp.bank.wire_key();
        for &tid in &sp.token_ids {
            if seen >= 7 {
                break;
            }
            manual_hasher.update(format!("{key}\t{tid}\n").as_bytes());
            seen += 1;
        }
    }
    assert_eq!(
        compute_token_tape_prefix_sha256(root_tree, 7),
        hex::encode(manual_hasher.finalize())
    );

    let receipt = sched
        .run_until_root_done(&mut worker)
        .await
        .expect("run_until_root_done");
    assert!(matches!(receipt.root_status, ActorRunStatus::Completed { .. }));

    let failed_forks: Vec<_> = receipt
        .turn_records
        .iter()
        .filter(|r| r.channel == ExoChannel::Fork && !r.outcome_ok)
        .collect();
    assert_eq!(
        failed_forks.len(),
        3,
        "all 3 out-of-lease Fork kinds (Subtasks, Helper, Speculative) on impl/sub must fail closed"
    );
    let failed_grants: Vec<_> = receipt
        .turn_records
        .iter()
        .filter(|r| r.channel == ExoChannel::MsgSubagent && !r.outcome_ok)
        .collect();
    assert_eq!(
        failed_grants.len(),
        1,
        "grant_paths toward ExoRoleStance::Reviewer must fail closed"
    );
}

#[tokio::test]
async fn persisted_scheduler_tree_resumes_cleanly_across_fork_pause_with_live_children() {
    let owned_set = |paths: &[&str]| -> OwnedPathSet {
        OwnedPathSet::Prefixes(
            paths
                .iter()
                .map(|p| WorkspaceRelPath::new(*p).unwrap())
                .collect(),
        )
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("fork_resume_repo");
    init_git_repo_with_checks(
        &repo,
        &[("src/a.py", "A = 0\n"), ("src/b.py", "B = 0\n")],
        &[
            ("merged", "assert open('src/a.py').read() == 'A = 1\\n'\nassert open('src/b.py').read() == 'B = 2\\n'"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                SubtaskSpec {
                    name: "impl/wa".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_set(&["src/a.py"]),
                    contract: "Set A = 1.".to_string(),
                    effort: None,
                },
                [SubtaskSpec {
                    name: "impl/wb".to_string(),
                    role_stance: ExoRoleStance::Implementer,
                    boot_mode: ForkBootMode::DoorwayFresh,
                    owned_paths: owned_set(&["src/b.py"]),
                    contract: "Set B = 2.".to_string(),
                    effort: None,
                }],
            ),
        },
    );

    let cfg = ActorSchedulerConfig {
        max_total_turns: 16,
        ..ActorSchedulerConfig::default()
    };
    let mut sched_before = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Update A and B via forked subagents across a persisted pause.",
        TmlReasoningEffort::XHigh099,
        cfg.clone(),
        909,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    // Step Turn 0 (`Fork`): `root` now has 2 live children (`impl/wa`, `impl/wb`)!
    sched_before
        .step_next_turn(&mut worker)
        .await
        .expect("step fork turn");
    assert_eq!(
        sched_before
            .node(&ActorNodeId::root())
            .unwrap()
            .episode
            .epistemic
            .active_children,
        2
    );

    // Serialize `PersistedSchedulerState` to JSON and rehydrate onto a fresh cold worker + fresh `JjSandbox`:
    let persisted_json =
        serde_json::to_string(&sched_before.export_persisted_state()).expect("serialize tree");
    drop(sched_before);
    let restored_tree: portia_exo::PersistedSchedulerState =
        serde_json::from_str(&persisted_json).expect("deserialize tree");

    let fresh_sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&repo).expect("open sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("re-attach sandbox");

    let mut cold_worker = ExactPythonModelShadowWorker::new_byte_bpe();
    cold_worker.push_json(
        "impl+wa",
        ExoChannel::Edit,
        &single_edit("src/a.py", "A = 0", "A = 1"),
    );
    cold_worker.push_json("impl+wa", ExoChannel::Commit, &commit_check("set A=1", "source_syntax"));
    cold_worker.push_json(
        "impl+wa",
        ExoChannel::Respond,
        &respond_ok("A=1", &["src/a.py"]),
    );
    cold_worker.push_json(
        "impl+wb",
        ExoChannel::Edit,
        &single_edit("src/b.py", "B = 0", "B = 2"),
    );
    cold_worker.push_json("impl+wb", ExoChannel::Commit, &commit_check("set B=2", "source_syntax"));
    cold_worker.push_json(
        "impl+wb",
        ExoChannel::Respond,
        &respond_ok("B=2", &["src/b.py"]),
    );
    cold_worker.push_json("root", ExoChannel::Commit, &commit_check("merged", "merged"));
    cold_worker.push_json(
        "root",
        ExoChannel::Respond,
        &respond_ok("merged A and B", &["src/a.py", "src/b.py"]),
    );

    let mut sched_resumed = ActorScheduler::resume_persisted_tree(
        &mut cold_worker,
        fresh_sandbox,
        restored_tree,
        cfg,
        909,
        Arc::new(BytePlusOneBpeEncoder),
        false,
    )
    .await
    .expect("resume_persisted_tree with live children");

    let final_receipt = sched_resumed
        .run_until_root_done(&mut cold_worker)
        .await
        .expect("complete resumed multi-actor tree");
    assert!(matches!(
        final_receipt.root_status,
        ActorRunStatus::Completed { .. }
    ));
    assert_eq!(
        std::fs::read_to_string(repo.join("src/a.py")).unwrap(),
        "A = 1\n"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("src/b.py")).unwrap(),
        "B = 2\n"
    );

    // Verify causal root CPU replay across the entire paused+resumed Fork -> OctoMerge -> Respond episode (`R-1`):
    let (replayed_state, summary, _) = final_receipt
        .replay_root_on_cpu(portia_core::relay::BankResolutionPolicy::AllRequestedMounted)
        .expect("replay_root_on_cpu");
    assert_eq!(replayed_state.epistemic, final_receipt.final_root_epistemic);
    assert_eq!(summary.turns_executed, 3);
}

#[tokio::test]
async fn b1_b6_b7_b8_deflated_lane_provenance_cold_replay_partial_batch_prefix_hash_and_speculative_scoping()
{
    let owned_set = |paths: &[&str]| -> OwnedPathSet {
        OwnedPathSet::Prefixes(
            paths
                .iter()
                .map(|p| WorkspaceRelPath::new(*p).unwrap())
                .collect(),
        )
    };

    // ── Part 1 (B1 + B8): Fail-closed UnknownOp, per-lane basis/seed provenance, `!committed_kv_slot`
    //    + cold `resume_persisted_tree` `replay_deflated_turn`, writable Speculative `Respond` gate,
    //    and `fork_batch_id`-scoped cancellation preserving concurrent `Subtasks` unmerged work! ──
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("b1_b8_repo");
    init_git_repo_with_checks(
        &repo,
        &[("src/sol.py", "ANS = 0\n"), ("docs/notes.md", "NOTE = 0\n")],
        &[("solution", "import src.sol; assert src.sol.ANS == 42")],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.commit_deflated_target_slots = false;

    // Root spawns a `Subtasks` child (`impl/notes` on `docs/notes.md`) AND a `Speculative` group
    // (`cand/a`, `cand/b`, `cand/c` on `src/sol.py`)!
    // First fork `Subtasks` (`impl/notes` + `impl/helper` so we also test `MsgSubagent` grant disjointness):
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::singleton(subtask(
                "impl/notes",
                ExoRoleStance::Implementer,
                ForkBootMode::DoorwayFresh,
                owned_set(&["docs/notes.md"]),
                "Update docs/notes.md.",
            )),
        },
    );
    worker.push_json(
        "impl/notes",
        ExoChannel::MsgParent,
        &msg_parent_req("Wake root so root can fork speculative group too.", false),
    );
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Speculative,
            subtasks: NonEmptyVec::from_head_tail(
                subtask(
                    "cand/a",
                    ExoRoleStance::Implementer,
                    ForkBootMode::DoorwayFresh,
                    owned_set(&["src/sol.py"]),
                    "Try sol.",
                ),
                [
                    subtask(
                        "cand/b",
                        ExoRoleStance::Implementer,
                        ForkBootMode::DoorwayFresh,
                        owned_set(&["src/sol.py"]),
                        "Try sol.",
                    ),
                    subtask(
                        "cand/c",
                        ExoRoleStance::Implementer,
                        ForkBootMode::DoorwayFresh,
                        owned_set(&["src/sol.py"]),
                        "Try sol.",
                    ),
                ],
            ),
        },
    );

    let cfg = ActorSchedulerConfig {
        max_tree_depth: 3,
        max_concurrent_gpu_slots: 5,
        max_children_per_fork: 4,
        max_sibling_batch_size: 3,
        max_total_turns: 32,
        ..ActorSchedulerConfig::default()
    };
    let mut sched = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Solve src/sol.py and update docs/notes.md.",
        TmlReasoningEffort::XHigh099,
        cfg.clone(),
        500,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    // Step root Fork(`impl/notes`), `impl/notes` MsgParent(non-blocking), and root Fork(`Speculative`):
    sched.step_next_turn(&mut worker).await.expect("root fork subtasks");
    sched.step_next_turn(&mut worker).await.expect("impl/notes msg_parent");
    sched.step_next_turn(&mut worker).await.expect("root fork speculative");

    // B8: Before editing/committing, writable Speculative child `cand/a` is `Clean` -> `Respond` MUST be sealed!
    let cand_a_ep = &sched
        .node(&ActorNodeId(ActorId::new("cand/a").unwrap()))
        .unwrap()
        .episode
        .epistemic;
    assert_eq!(cand_a_ep.posture, WorktreePosture::Clean);
    assert!(
        !legal_channels(cand_a_ep).contains(ExoChannel::Respond),
        "writable Speculative child must NOT allow Respond before VerifiedDiff (B8)"
    );

    // Have `impl/notes` edit, commit, and finish into `completed_unmerged_children` BEFORE `cand/a` wins:
    worker.push_json(
        "impl/notes",
        ExoChannel::Edit,
        &single_edit("docs/notes.md", "NOTE = 0", "NOTE = 9"),
    );
    worker.push_json(
        "impl/notes",
        ExoChannel::Commit,
        &commit_check("notes", "source_syntax"),
    );
    worker.push_json(
        "impl/notes",
        ExoChannel::Respond,
        &respond_ok("notes ready", &["docs/notes.md"]),
    );

    // B1: Verify `support_deflated_siblings = false` fails closed instead of silently falling back!
    for cand in ["cand/a", "cand/b", "cand/c"] {
        worker.push_json(
            cand,
            ExoChannel::Edit,
            &single_edit("src/sol.py", "ANS = 0", "ANS = 42"),
        );
    }
    worker.support_deflated_siblings = false;
    let unsup_err = sched
        .step_runnable_siblings_batched(&mut worker)
        .await
        .expect_err("unsupported generate_deflated_siblings must fail closed (B1)");
    assert!(
        unsup_err.to_string().contains("generate_deflated_siblings"),
        "unexpected error: {unsup_err}"
    );
    worker.support_deflated_siblings = true;

    // Now run the 3 speculative siblings batched with `commit_deflated_target_slots = false`:
    let spec_t0 = sched
        .step_runnable_siblings_batched(&mut worker)
        .await
        .expect("speculative batched turn 0");
    assert_eq!(spec_t0.len(), 3);
    assert_eq!(
        worker.replayed_deflated_turns.len(),
        3,
        "scheduler must invoke replay_deflated_turn when committed_kv_slot is absent (B1)"
    );
    assert_eq!(worker.replayed_deflated_turns[0].1.lane_basis_vectors.len(), 0);
    assert_eq!(worker.replayed_deflated_turns[1].1.lane_basis_vectors.len(), 1);
    assert_eq!(worker.replayed_deflated_turns[2].1.lane_basis_vectors.len(), 2);

    // Verify per-lane `rng_seed` and `deflation_spec_sha16` on `turn_records`:
    let cand_t0_recs: Vec<_> = sched
        .turn_records()
        .iter()
        .filter(|r| r.actor_id.as_str().starts_with("cand/"))
        .collect();
    assert_eq!(cand_t0_recs.len(), 3);
    assert_eq!(cand_t0_recs[0].deflation_spec_sha16, None);
    assert!(cand_t0_recs[1].deflation_spec_sha16.is_some());
    assert!(cand_t0_recs[2].deflation_spec_sha16.is_some());
    assert_ne!(
        cand_t0_recs[1].deflation_spec_sha16,
        cand_t0_recs[2].deflation_spec_sha16,
        "lane 1 and lane 2 must record distinct per-lane basis digests, not the pooled digest (B1)"
    );
    assert_eq!(
        cand_t0_recs[1].rng_seed,
        cand_t0_recs[0].rng_seed.wrapping_add(1)
    );
    assert_eq!(
        cand_t0_recs[2].rng_seed,
        cand_t0_recs[0].rng_seed.wrapping_add(2)
    );

    // Step `impl/notes` to completion so it sits in `root.completed_unmerged_children`:
    while sched
        .node(&ActorNodeId(ActorId::new("impl/notes").unwrap()))
        .unwrap()
        .status
        == ActorRunStatus::Runnable
    {
        sched.step_next_turn(&mut worker).await.expect("step impl/notes");
    }

    // Export persisted scheduler tree and cold-resume on a brand-new worker (`warm_kv_already_live = false`):
    // `cold_replay_context_tree_on_selected_slot` MUST invoke `replay_deflated_turn` for all 3 speculative children!
    let saved_tree = sched.export_persisted_state();
    drop(sched);
    let fresh_sb = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::open_existing(&repo).expect("open sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("reattach sb");
    let mut cold_worker = ExactPythonModelShadowWorker::new_byte_bpe();
    cold_worker.push_json("cand/a", ExoChannel::Commit, &commit_check("solution", "solution"));
    cold_worker.push_json("cand/b", ExoChannel::Read, &read_span("src/sol.py", 1, 1));
    cold_worker.push_json("cand/c", ExoChannel::Read, &read_span("src/sol.py", 1, 1));
    cold_worker.push_json(
        "cand/a",
        ExoChannel::Respond,
        &respond_ok("cand/a verified winner", &["src/sol.py"]),
    );
    cold_worker.push_json("cand/b", ExoChannel::Read, &read_span("src/sol.py", 1, 1));
    cold_worker.push_json("cand/c", ExoChannel::Read, &read_span("src/sol.py", 1, 1));
    cold_worker.push_json("root", ExoChannel::Commit, &commit_check("solution", "solution"));
    cold_worker.push_json(
        "root",
        ExoChannel::Respond,
        &respond_ok("both sol and notes merged", &["src/sol.py", "docs/notes.md"]),
    );

    let mut resumed_sched = ActorScheduler::resume_persisted_tree(
        &mut cold_worker,
        fresh_sb,
        saved_tree,
        cfg.clone(),
        500,
        Arc::new(BytePlusOneBpeEncoder),
        false,
    )
    .await
    .expect("cold resume_persisted_tree");
    assert_eq!(
        cold_worker.replayed_deflated_turns.len(),
        3,
        "cold replay of persisted tree must replay deflated turns with exact intervention (B1)"
    );

    let final_rec = resumed_sched
        .run_until_root_done(&mut cold_worker)
        .await
        .expect("finish resumed episode");
    assert!(matches!(
        final_rec.root_status,
        ActorRunStatus::Completed { .. }
    ));
    assert_eq!(
        std::fs::read_to_string(repo.join("src/sol.py")).unwrap(),
        "ANS = 42\n"
    );
    assert_eq!(
        std::fs::read_to_string(repo.join("docs/notes.md")).unwrap(),
        "NOTE = 9\n",
        "Speculative winner cand/a MUST NOT wipe completed_unmerged_children from independent Subtasks (B8)!"
    );

    // ── Part 2 (B6): Partial batch failure applies committed lane before returning failed lane error ──
    let repo_b6 = tmp.path().join("b6_repo");
    init_git_repo(&repo_b6, &[("src/a.py", "A = 0\n"), ("src/b.py", "B = 0\n")]);
    let sb_b6 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_b6).expect("sb_b6"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sb_b6");
    let mut worker_b6 = ExactPythonModelShadowWorker::new_byte_bpe();
    worker_b6.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                subtask(
                    "sub/a",
                    ExoRoleStance::Implementer,
                    ForkBootMode::DoorwayFresh,
                    owned_set(&["src/a.py"]),
                    "Set A = 5.",
                ),
                [subtask(
                    "sub/b",
                    ExoRoleStance::Implementer,
                    ForkBootMode::DoorwayFresh,
                    owned_set(&["src/b.py"]),
                    "Set B = 6.",
                )],
            ),
        },
    );
    worker_b6.push_json(
        "sub/a",
        ExoChannel::Edit,
        &single_edit("src/a.py", "A = 0", "A = 5"),
    );
    worker_b6
        .fail_batch_slots
        .insert("sub+b".to_string(), "simulated lane OOM".to_string());

    let mut sched_b6 = ActorScheduler::boot_root(
        &mut worker_b6,
        sb_b6,
        "Test partial batch settlement.",
        TmlReasoningEffort::XHigh099,
        cfg.clone(),
        606,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot sched_b6");
    sched_b6.step_next_turn(&mut worker_b6).await.expect("fork sub/a + sub/b");
    let partial_err = sched_b6
        .step_runnable_siblings_batched(&mut worker_b6)
        .await
        .expect_err("partial batch failure must return error for failed lane");
    assert!(partial_err.to_string().contains("sub+b"));
    assert_eq!(
        sched_b6.turn_records().len(),
        2,
        "committed sibling sub/a MUST be applied before returning partial batch error (B6)"
    );

    // ── Part 3 (B7): Warm slot prefix_sha256 mismatch falls back to cold replay; corrupted spans rejected ──
    let mut persisted_b6 = sched_b6
        .node(&ActorNodeId(ActorId::new("sub/a").unwrap()))
        .unwrap()
        .episode
        .clone();
    let expected_sub_a_len = flatten_token_tape(&persisted_b6.context_tree).total_tokens;
    // Corrupt the cached token in `worker_b6` for `"root"` while keeping `seq_len <= total_tokens`:
    let repo_b7 = tmp.path().join("b7_repo");
    init_git_repo(&repo_b7, &[("src/a.py", "A = 5\n")]);
    let sb_b7 = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_b7).expect("sb_b7"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sb_b7");
    worker_b6.slots.insert(
        "root".to_string(),
        ShadowSlotState {
            tokens: vec![999; 4],
            spans: vec![ReplaySuffixSpan {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                token_ids: vec![999; 4],
            }],
            snapshots: BTreeMap::new(),
            prefill_chunks: Vec::new(),
        },
    );
    persisted_b6.epistemic.actor_role = portia_exo::ExoActorRole::RootSupervisor;
    persisted_b6.epistemic.child_fork_kind = None;
    let _sched_b7 = ActorScheduler::resume_persisted_root(
        &mut worker_b6,
        sb_b7,
        persisted_b6.clone(),
        1,
        ActorSchedulerConfig::default(),
        707,
        Arc::new(BytePlusOneBpeEncoder),
        true,
    )
    .await
    .expect("mismatched warm prefix_sha256 must fall back cleanly to cold replay (B7)");
    assert_eq!(
        worker_b6.slot_tokens("root").len(),
        expected_sub_a_len,
        "shortened/corrupted warm slot must be cold-replayed to full expected length (B7)"
    );

    // Corrupt `action_spans` so it disagrees with `action_tokens` -> must reject fail-closed:
    let mut bad_state = persisted_b6;
    for child in &mut bad_state.context_tree.children {
        if let portia_exo::ContextNode::TurnRecord(ref mut rec) = child.label {
            rec.action_spans.clear();
            rec.action_spans.push(ReplaySuffixSpan {
                bank: CartridgeBank::Base,
                pen: PenOwner::HarnessPen,
                token_ids: vec![1, 2, 3],
            });
        }
    }
    let repo_b7_bad = tmp.path().join("b7_bad_repo");
    init_git_repo(&repo_b7_bad, &[("src/a.py", "A = 5\n")]);
    let sb_b7_bad = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo_b7_bad).expect("sb_b7_bad"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init sb_b7_bad");
    let span_err = match ActorScheduler::resume_persisted_root(
        &mut worker_b6,
        sb_b7_bad,
        bad_state,
        1,
        ActorSchedulerConfig::default(),
        707,
        Arc::new(BytePlusOneBpeEncoder),
        false,
    )
    .await
    {
        Ok(_) => panic!("corrupted action_spans != action_tokens must fail closed"),
        Err(e) => e,
    };
    assert!(
        span_err.to_string().contains("action_spans"),
        "expected action_spans error, got: {span_err}"
    );
}

#[tokio::test]
async fn fold_rewind_and_cached_clone_verify_resolved_bank_prefix_sha256_for_stock_and_partial_cartridges() {
    let edit_wire_key = CartridgeBank::ExoPayload(ExoChannel::Edit).wire_key();
    let policies = [
        (
            "stock_base_only",
            BankResolutionPolicy::from_manifest_wire_keys([] as [&str; 0]),
        ),
        (
            "partial_edit_only",
            BankResolutionPolicy::from_manifest_wire_keys([edit_wire_key]),
        ),
    ];

    for (label, policy) in policies {
        let tmp = tempfile::tempdir().expect("tempdir");
        let repo = tmp.path().join("repo");
        let notes_blob = "note line for pressure\n".repeat(300);
        init_git_repo_with_checks(
            &repo,
            &[
                ("src/shared.py", "X = 0\n"),
                ("src/child.py", "Y = 1\n"),
                ("docs/notes.md", &notes_blob),
            ],
            &[("solution", "import src.shared; assert src.shared.X == 42")],
        );
        let sandbox = JjSandbox::init_or_attach(
            InProcessGuestPort::new(
                portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
            ),
            WorkspaceLease::default(),
        )
        .await
        .expect("init jj");

        let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
        worker.bank_policy = policy.clone();

        worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 0", "X = 10"));
        worker.push_json("root", ExoChannel::Commit, &commit_check("checkpoint t1", "source_syntax"));
        worker.push_json("root", ExoChannel::Read, &read_span("docs/notes.md", 1, 300));
        worker.push_text(
            "root",
            ExoChannel::Fold,
            "ctx.keep_goal().h2(\"Compacted\", \"sealed t1\").keep_last_turns(0).build()",
        );
        worker.push_json("root", ExoChannel::Edit, &single_edit("src/shared.py", "X = 10", "X = 999"));
        worker.push_json(
            "root",
            ExoChannel::Rewind,
            &RewindRequest {
                to_turn: TurnId(1),
                lesson: "discard X = 999 spike".into(),
            },
        );
        // Same-role `Coordinator` CachedClone exercises `boot/slots.rs:323` `DirectSameRole` replay!
        worker.push_json(
            "root",
            ExoChannel::Fork,
            &ForkRequest {
                kind: ExoForkKind::Subtasks,
                subtasks: NonEmptyVec::singleton(subtask(
                    "coord/ch",
                    ExoRoleStance::Coordinator,
                    ForkBootMode::CachedClone {
                        boot_trim_script: None,
                    },
                    owned_prefixes(&["src/shared.py"]),
                    "Set X = 42.",
                )),
            },
        );
        worker.push_json("coord/ch", ExoChannel::Edit, &single_edit("src/shared.py", "X = 10", "X = 42"));
        worker.push_json("coord/ch", ExoChannel::Commit, &commit_check("child X=42", "source_syntax"));
        worker.push_json("coord/ch", ExoChannel::Respond, &respond_ok("X = 42", &["src/shared.py"]));
        worker.push_json("root", ExoChannel::Commit, &commit_check("solution", "solution"));
        worker.push_json("root", ExoChannel::Respond, &respond_ok("done", &["src/shared.py"]));

        let soft_threshold = portia_exo::EXO_TOOL_DECLARE_JSON.len()
            + portia_core::exo::DEFAULT_EXO_KERNEL_CARD.len()
            + 200;
        let mut scheduler = ActorScheduler::boot_root(
            &mut worker,
            sandbox,
            "Set X = 42 cleanly.",
            TmlReasoningEffort::XHigh099,
            ActorSchedulerConfig {
                max_total_turns: 24,
                soft_fold_context_tokens: soft_threshold,
                hard_fold_context_tokens: soft_threshold + 4_000,
                ..ActorSchedulerConfig::default()
            },
            91,
            Arc::new(BytePlusOneBpeEncoder),
        )
        .await
        .expect("boot_root");

        // Step 3 turns (`Edit`, `Commit`, `Read`) and verify unresolved != resolved SHA-256 before `Fold`:
        for _ in 0..3 {
            scheduler.step_next_turn(&mut worker).await.expect("pre-fold turn");
        }
        let pre_fold_tree = &scheduler.node(scheduler.root_id()).unwrap().episode.context_tree;
        let pre_fold_toks = flatten_token_tape(pre_fold_tree).total_tokens;
        let raw_sha = portia_exo::compute_token_tape_prefix_sha256(pre_fold_tree, pre_fold_toks);
        let resolved_sha = portia_exo::compute_resolved_token_tape_prefix_sha256(
            pre_fold_tree,
            &policy,
            pre_fold_toks,
        );
        assert_ne!(
            raw_sha, resolved_sha,
            "[{label}] unresolved SHA-256 must differ from resolved SHA-256 once ExoRole/ExoPayload spans exist"
        );

        let receipt = scheduler
            .run_until_root_done(&mut worker)
            .await
            .unwrap_or_else(|e| panic!("[{label}] Fold + Rewind + CachedClone must succeed: {e}"));
        assert!(
            matches!(
                receipt.root_status,
                portia_exo::scheduler::ActorRunStatus::Completed { .. }
            ),
            "[{label}] expected Completed root status, got {:?}",
            receipt.root_status
        );
        assert_live_slots_match_dom(&scheduler, &worker);
    }
}

// ---------------------------------------------------------------------------------------------
// Brick H2: homogeneous hylo lifecycle (`Unfold` / `Solo` / `Merge`) and scheduler
// `DoorwayFresh` per-child `effort` tailoring.
// ---------------------------------------------------------------------------------------------

/// `DoorwayFresh` children mount the subtask-tailored `effort` (`0.20` vs `0.95`), and an omitted
/// `effort` inherits `parent.effort`.
#[tokio::test]
async fn doorway_fresh_child_effort_is_tailored_and_none_inherits_parent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(&repo, &[("src/a.py", "A = 0\n"), ("src/b.py", "B = 0\n")]);
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let parent_effort = TmlReasoningEffort::from_milli(950).expect("0.95");
    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Subtasks,
            subtasks: NonEmptyVec::from_head_tail(
                SubtaskSpec {
                    effort: Some(TmlReasoningEffort::LOW),
                    ..subtask(
                        "eff/low",
                        ExoRoleStance::Implementer,
                        ForkBootMode::DoorwayFresh,
                        owned_prefixes(&["src/a.py"]),
                        "Low-effort leaf on src/a.py.",
                    )
                },
                [subtask(
                    "eff/inherit",
                    ExoRoleStance::Implementer,
                    ForkBootMode::DoorwayFresh,
                    owned_prefixes(&["src/b.py"]),
                    "Inherits parent effort on src/b.py.",
                )],
            ),
        },
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Tailor per-child effort.",
        parent_effort,
        ActorSchedulerConfig {
            max_children_per_fork: 4,
            max_total_turns: 16,
            ..ActorSchedulerConfig::default()
        },
        7,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    scheduler.step_next_turn(&mut worker).await.expect("fork step");

    let low_id = ActorNodeId(ActorId::new("eff/low").expect("actor"));
    let inherit_id = ActorNodeId(ActorId::new("eff/inherit").expect("actor"));
    assert_eq!(
        scheduler.node(&low_id).expect("eff/low node").episode.effort,
        TmlReasoningEffort::LOW
    );
    assert_eq!(
        scheduler.node(&inherit_id).expect("eff/inherit node").episode.effort,
        parent_effort
    );
    assert!(
        worker
            .prefills("eff+low")
            .iter()
            .any(|c| c.contains("Thinking effort level: 0.2")),
        "DoorwayFresh child must prefill its tailored 0.2 effort"
    );
    assert!(
        worker
            .prefills("eff+inherit")
            .iter()
            .any(|c| c.contains("Thinking effort level: 0.95")),
        "omitted effort must inherit parent 0.95"
    );
}

/// `cached_clone` + explicit `effort` is rejected as a recoverable `ModelError` with zero leaked
/// child KV slots.
#[tokio::test]
async fn cached_clone_effort_override_is_recoverable_with_zero_leaked_kv_slots() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo(&repo, &[("src/a.py", "A = 0\n")]);
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Helper,
            subtasks: NonEmptyVec::singleton(SubtaskSpec {
                effort: Some(TmlReasoningEffort::LOW),
                ..subtask(
                    "impl/clone",
                    ExoRoleStance::Implementer,
                    ForkBootMode::CachedClone { boot_trim_script: None },
                    owned_prefixes(&[]),
                    "Must be rejected: cached_clone cannot retune effort.",
                )
            }),
        },
    );

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Reject cached_clone effort override.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_total_turns: 8,
            ..ActorSchedulerConfig::default()
        },
        11,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    scheduler
        .step_next_turn(&mut worker)
        .await
        .expect("rejected fork must surface as a recoverable model error, not a fatal scheduler error");

    let clone_id = ActorNodeId(ActorId::new("impl/clone").expect("actor"));
    assert!(
        scheduler.node(&clone_id).is_none(),
        "rejected cached_clone subtask must not be spawned"
    );
    assert_eq!(
        scheduler.nodes().len(),
        1,
        "only the root node may exist after a rejected fork"
    );
    assert!(
        worker.prefills("impl+clone").is_empty(),
        "no child KV slot may be created/prefilled for a rejected fork"
    );
    assert!(
        worker.cloned_pairs.is_empty(),
        "rejected cached_clone must perform zero KV clone operations"
    );

    let root_tree = &scheduler.node(scheduler.root_id()).expect("root").episode.context_tree;
    let portia_exo::ContextNode::TurnRecord(record) =
        &root_tree.children.last().expect("fork turn record").label
    else {
        panic!("expected a turn record for the rejected fork");
    };
    // The scripted turn reaches the scheduler as wire JSON, so `decode_subtask_strict` rejects the
    // `cached_clone` + `effort` combination at the wire boundary (`ParseOnceAtDoor`) as a
    // `CachedCloneEffortOverride`; direct struct-API callers surface `SupervisionRejected` instead.
    assert!(
        matches!(
            &record.outcome,
            portia_exo::ExoToolOutcome::ModelError {
                channel: ExoChannel::Fork,
                error: portia_exo::ModelVisibleToolError::CachedCloneEffortOverride {
                    subtask,
                    ..
                },
            } if subtask == "impl/clone"
        ) || matches!(
            &record.outcome,
            portia_exo::ExoToolOutcome::ModelError {
                channel: ExoChannel::Fork,
                error: portia_exo::ModelVisibleToolError::SupervisionRejected { detail, .. },
            } if detail.contains("cannot override thinking effort")
        ),
        "expected recoverable `CachedCloneEffortOverride`/`SupervisionRejected` mentioning the effort \
         override, got {:?}",
        record.outcome
    );
}

/// Homogeneous `Unfold -> Solo -> Merge` phase transitions plus a zero-write-lease helper that
/// receives `grant_paths`, executes its edit, and is `OctoMerge`d back into the parent.
#[tokio::test]
async fn homogeneous_hylo_unfold_solo_merge_with_zero_write_lease_grant_paths() {
    use portia_core::ExoHyloPhase;

    let tmp = tempfile::tempdir().expect("tempdir");
    let repo = tmp.path().join("repo");
    init_git_repo_with_checks(
        &repo,
        &[("src/__init__.py", ""), ("src/a.py", "A = 0\n")],
        &[
            ("helper_ok", "from src.a import A\nassert A == 7"),
            ("integrated", "from src.a import A\nassert A == 7"),
        ],
    );
    let sandbox = JjSandbox::init_or_attach(
        InProcessGuestPort::new(
            portia_exo::DisposableSandboxDir::in_tempdir(&tmp, &repo).expect("sandbox"),
        ),
        WorkspaceLease::default(),
    )
    .await
    .expect("init jj");

    let mut worker = ExactPythonModelShadowWorker::new_byte_bpe();
    worker.push_json(
        "root",
        ExoChannel::Fork,
        &ForkRequest {
            kind: ExoForkKind::Helper,
            subtasks: NonEmptyVec::singleton(subtask(
                "helper",
                ExoRoleStance::Implementer,
                ForkBootMode::DoorwayFresh,
                owned_prefixes(&[]),
                "Ask for `src` write access, then set A = 7 in src/a.py.",
            )),
        },
    );
    worker.push_json(
        "root",
        ExoChannel::MsgSubagent,
        &MsgSubagentRequest {
            to: NonEmptyVec::singleton(ActorId::new("helper").expect("actor")),
            directive: "Granted `src`; set A = 7 and commit.".to_string(),
            grant_paths: vec![WorkspaceRelPath::new("src").expect("path")],
        },
    );
    worker.push_json("root", ExoChannel::Commit, &commit_check("verify merged helper", "integrated"));
    worker.push_json("root", ExoChannel::Respond, &respond_ok("helper edit merged", &["src/a.py"]));

    worker.push_json("helper", ExoChannel::Read, &read_span("src/a.py", 1, 2));
    worker.push_json("helper", ExoChannel::MsgParent, &msg_parent_req("need write access to `src`", true));
    worker.push_json("helper", ExoChannel::Edit, &single_edit("src/a.py", "A = 0", "A = 7"));
    worker.push_json("helper", ExoChannel::Commit, &commit_check("set A = 7", "helper_ok"));
    worker.push_json("helper", ExoChannel::Respond, &respond_ok("A = 7", &["src/a.py"]));

    let mut scheduler = ActorScheduler::boot_root(
        &mut worker,
        sandbox,
        "Grant the zero-write helper and merge its edit.",
        TmlReasoningEffort::XHigh099,
        ActorSchedulerConfig {
            max_tree_depth: 3,
            max_concurrent_gpu_slots: 3,
            max_children_per_fork: 2,
            max_total_turns: 24,
            ..ActorSchedulerConfig::default()
        },
        23,
        Arc::new(BytePlusOneBpeEncoder),
    )
    .await
    .expect("boot_root");

    let root_id = scheduler.root_id().clone();
    let helper_id = ActorNodeId(ActorId::new("helper").expect("actor"));
    assert_eq!(
        scheduler.node(&root_id).expect("root").episode.epistemic.hylo_phase(),
        ExoHyloPhase::Unfold
    );
    assert!(scheduler
        .node(&root_id)
        .expect("root")
        .lease
        .has_writable_paths());

    let mut saw_grant = false;
    let mut saw_merge = false;
    let mut saw_unfold_with_children = false;
    while !scheduler.is_root_terminal() {
        let root_epistemic = &scheduler.node(&root_id).expect("root").episode.epistemic;
        let phase = root_epistemic.hylo_phase();
        if phase == ExoHyloPhase::Merge {
            saw_merge = true;
        }
        if phase == ExoHyloPhase::Unfold
            && (root_epistemic.active_children > 0 || root_epistemic.has_suspended_children)
        {
            saw_unfold_with_children = true;
        }
        if let Some(helper_node) = scheduler.node(&helper_id) {
            if helper_node.lease.has_writable_paths()
                && helper_node.episode.epistemic.has_writable_paths
            {
                saw_grant = true;
            }
        }
        scheduler.step_next_turn(&mut worker).await.expect("step");
    }

    assert!(saw_unfold_with_children, "root must be `Unfold` while children are live");
    assert!(saw_grant, "zero-write-lease helper must receive `grant_paths`");
    assert!(saw_merge, "parent must enter `Merge` after the child is integrated");
    assert_eq!(
        scheduler.node(&root_id).expect("root").episode.epistemic.hylo_phase(),
        ExoHyloPhase::Solo,
        "terminal root is a leaf `Solo` executor after merge"
    );

    let mut final_sb = scheduler.into_sandbox();
    let head = final_sb.finalize_to_git_head().await.expect("finalize");
    assert_ne!(head, final_sb.base_git_rev());
}
