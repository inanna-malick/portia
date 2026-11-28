use super::*;

/// Construct initial root [`ExoEpisodeState`] and prefill Byte-0 `EXO_TOOL_DECLARE_XML` +
/// `DEFAULT_EXO_KERNEL_CARD` + `effort` + `<|message_user|>` goal onto `root_slot`.
pub fn boot_root_actor_slot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    root_slot: &KvSlotId,
    goal_markdown: &str,
    effort: TmlReasoningEffort,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ExoEpisodeState, SchedulerError> {
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_internal(bpe_encoder, "tool_declare")?,
        &encode_plain_internal(bpe_encoder, EXO_TOOL_DECLARE_XML)?,
    )
    .concat_framed(&FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, "exo_kernel")?,
        &encode_plain_internal(bpe_encoder, DEFAULT_EXO_KERNEL_CARD)?,
    ))
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, &ExoEpisodeState::effort_system_body(effort))?,
    ));
    let goal_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::User,
        &encode_plain_internal(bpe_encoder, goal_markdown)?,
    );
    let boot_tokens = sys_tokens.clone().concat_framed(&goal_tokens);

    let goal_body_offset = sys_tokens.len() + 2;
    let context_tree = RoseTree {
        label: ContextNode::RootSession,
        children: vec![
            RoseTree {
                label: ContextNode::Byte0System {
                    wire_text: sys_wire,
                    tokens: sys_tokens,
                    bank: CartridgeBank::Base,
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: goal_markdown.to_owned(),
                    tokens: goal_tokens,
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: None,
                },
                children: Vec::new(),
            },
        ],
    };

    let epistemic = ExoEpistemicState {
        access_mode,
        actor_role: ExoActorRole::RootSupervisor,
        role_stance,
        ..ExoEpistemicState::default()
    };
    let mut state = ExoEpisodeState::new(epistemic, context_tree);
    state.effort = effort;
    state.clause_token_spans = extract_clause_token_spans(goal_body_offset, goal_markdown, bpe_encoder);

    // Only the text-only mock fallback needs escaped delimiters. The production
    // worker receives the verbatim goal as sealed natural-vocabulary tokens.
    let fallback_goal = goal_markdown.replace("<|", "<\u{200b}|");
    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         <|message_user|><|content_text|>{fallback_goal}<|end_message|>"
    );
    worker.select_kv_slot(root_slot.as_str());
    prefill_framed_tokens_or_fallback(
        worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &boot_tokens,
        initial_wire,
        KvPrefillDisposition::ResetSessionKv,
    )?;

    Ok(state)
}

/// Boot a `DoorwayFresh` child actor from clean Byte-0 `EXO_TOOL_DECLARE_XML` + `effort = 0.99` +
/// `<|message_parent|>` (`200_044`) `Charter`.
pub fn boot_doorway_fresh_child<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    child_slot: &KvSlotId,
    charter: &DoorwayCharter,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    initial_posture: WorktreePosture,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ExoEpisodeState, SchedulerError> {
    let effort = TmlReasoningEffort::XHigh099;
    let effort_wire = ExoEpisodeState::format_effort_system_wire(effort);
    let sys_wire = format!("{EXO_TOOL_DECLARE_XML}\n{DEFAULT_EXO_KERNEL_CARD}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_internal(bpe_encoder, "tool_declare")?,
        &encode_plain_internal(bpe_encoder, EXO_TOOL_DECLARE_XML)?,
    )
    .concat_framed(&FramedWireTokens::frame_exo_role_obs(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, "exo_kernel")?,
        &encode_plain_internal(bpe_encoder, DEFAULT_EXO_KERNEL_CARD)?,
    ))
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, &ExoEpisodeState::effort_system_body(effort))?,
    ));

    let charter_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::Parent,
        &encode_plain_internal(bpe_encoder, &charter.wire_body)?,
    );
    let boot_tokens = sys_tokens.clone().concat_framed(&charter_tokens);
    let charter_body_offset = sys_tokens.len() + 2;
    let context_tree = RoseTree {
        label: ContextNode::RootSession,
        children: vec![
            RoseTree {
                label: ContextNode::Byte0System {
                    wire_text: sys_wire,
                    tokens: sys_tokens,
                    bank: CartridgeBank::Base,
                },
                children: Vec::new(),
            },
            RoseTree {
                label: ContextNode::UserGoal {
                    wire_text: charter.wire_body.clone(),
                    tokens: charter_tokens,
                    bank: CartridgeBank::Base,
                    post_goal_snapshot: None,
                },
                children: Vec::new(),
            },
        ],
    };

    let epistemic = ExoEpistemicState {
        access_mode,
        actor_role: ExoActorRole::Subagent,
        role_stance,
        posture: initial_posture,
        ..ExoEpistemicState::default()
    };
    let mut state = ExoEpisodeState::new(epistemic, context_tree);
    state.effort = effort;
    state.clause_token_spans =
        extract_clause_token_spans(charter_body_offset, &charter.wire_body, bpe_encoder);

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let initial_wire = format!(
        "<|message_system|>tool_declare<|content_xml|>{EXO_TOOL_DECLARE_XML}<|end_message|>\
         <|message_system|>exo_kernel<|content_text|>{DEFAULT_EXO_KERNEL_CARD}<|end_message|>\
         {effort_wire}\
         {parent_tok}<|content_text|>{}<|end_message|>",
        charter.wire_body
    );

    worker.select_kv_slot(child_slot.as_str());
    prefill_framed_tokens_or_fallback(
        worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &boot_tokens,
        initial_wire,
        KvPrefillDisposition::ResetSessionKv,
    )?;

    Ok(state)
}

/// Resolve file-pin spans inside the active actor's workspace for `evaluate_fold_program`.
pub async fn resolve_fold_pin_cache<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    statements: &[FoldStmt],
) -> Result<Vec<(LineSpanSpec, Result<FileSpanExcerpt, ModelVisibleToolError>)>, HarnessInternalError> {
    let mut requested = Vec::new();
    for stmt in statements {
        match stmt {
            FoldStmt::RetentionChain { steps } => {
                for step in steps {
                    if let FoldExpr::PinFile { path, lo, hi } = step {
                        requested.push(LineSpanSpec {
                            path: path.clone(),
                            lo: Some(*lo),
                            hi: Some(*hi),
                        });
                    }
                }
            }
            FoldStmt::SliceReadExcerpt { path, lo, hi, .. } => {
                requested.push(LineSpanSpec {
                    path: path.clone(),
                    lo: Some(*lo),
                    hi: Some(*hi),
                });
            }
            FoldStmt::DeleteTurns { .. } => {}
        }
    }

    let mut pin_cache = Vec::with_capacity(requested.len());
    for spec in requested {
        let reply = sandbox
            .exec_active_guest_op(GuestOp::Read(ReadRequest {
                spans: NonEmptyVec::singleton(spec.clone()),
            }))
            .await?;
        match reply {
            GuestOpReply::ReadDone { excerpts, .. } => {
                if let Some(first) = excerpts.into_iter().next() {
                    pin_cache.push((spec, Ok(first)));
                }
            }
            GuestOpReply::ModelError(err) => {
                pin_cache.push((spec, Err(err.into())));
            }
            GuestOpReply::OsError {
                op,
                errno,
                path,
                message,
            } => {
                return Err(HarnessInternalError::GuestOs {
                    op,
                    errno,
                    path,
                    message,
                });
            }
            GuestOpReply::Handshaken { .. }
            | GuestOpReply::EchoFrame { .. }
            | GuestOpReply::RgDone { .. }
            | GuestOpReply::EditDone { .. }
            | GuestOpReply::PythonDone(_)
            | GuestOpReply::CommandDone(_)
            | GuestOpReply::Vcs(_)
            | GuestOpReply::Cancelled { .. }
            | GuestOpReply::ShuttingDown => {}
        }
    }
    Ok(pin_cache)
}

/// Explicit KV-cache lineage produced when booting a `CachedClone` child actor (`|Type| == |ValidStates|`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClonedKvLineage {
    DirectSameRole { replayed_snapshot: Option<SnapshotId> },
    CrossRoleReprefilled(ExoRoleStance),
    BootTrimSpliced(SplicedKvSlotOutcome),
}

impl ClonedKvLineage {
    #[inline]
    #[must_use]
    pub const fn boot_splice_outcome(&self) -> Option<&SplicedKvSlotOutcome> {
        match self {
            Self::BootTrimSpliced(outcome) => Some(outcome),
            Self::DirectSameRole { .. } | Self::CrossRoleReprefilled(_) => None,
        }
    }
}

/// Typed outcome returned by [`boot_cached_clone_child`] (replacing `(ExoEpisodeState, Option<SplicedKvSlotOutcome>)`).
#[derive(Debug, Clone)]
pub struct ChildCloneBootOutcome {
    pub state: ExoEpisodeState,
    pub lineage: ClonedKvLineage,
}

/// Boot a `CachedClone` child actor via `worker.clone_kv_slot` / cross-role
/// `worker.clone_kv_slot_with_role` (`D3`) + `<|message_parent|>` charter injection +
/// `parent.episode.clause_token_spans` propagation (`D5`) + optional Turn-1 `BOOT_TRIM` `fold` +
/// `SpliceKvSlot`.
#[allow(clippy::too_many_arguments)]
pub async fn boot_cached_clone_child<W, P>(
    worker: &mut W,
    sandbox: &mut JjSandbox<P>,
    parent_slot: &KvSlotId,
    parent_role_stance: ExoRoleStance,
    parent_clause_token_spans: &[(usize, usize)],
    parent_pre_fork_snapshot: Option<&SnapshotId>,
    child_id: &ActorNodeId,
    child_slot: &KvSlotId,
    parent_tree: &ContextTree,
    charter: &DoorwayCharter,
    boot_trim_script: Option<&str>,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    initial_posture: WorktreePosture,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ChildCloneBootOutcome, SchedulerError>
where
    W: WorkerTransport + ?Sized,
    P: GuestExecPort,
{
    let mut lineage = if role_stance != parent_role_stance {
        let reprefill_spans = build_cross_role_reprefill_spans(parent_tree, role_stance);
        worker.clone_kv_slot_with_role(
            parent_slot.as_str(),
            child_slot.as_str(),
            Some(CartridgeBank::ExoRole(role_stance)),
            reprefill_spans,
        )?;
        worker.select_kv_slot(child_slot.as_str());
        ClonedKvLineage::CrossRoleReprefilled(role_stance)
    } else {
        worker.clone_kv_slot(parent_slot.as_str(), child_slot.as_str())?;
        worker.select_kv_slot(child_slot.as_str());
        if let Some(snap) = parent_pre_fork_snapshot {
            let prefix_len = flatten_token_tape(parent_tree).total_tokens;
            let bank_policy = worker.bank_resolution_policy();
            let expected_sha =
                crate::dom::snapshot_cursor::compute_resolved_token_tape_prefix_sha256(
                    parent_tree,
                    &bank_policy,
                    prefix_len,
                );
            worker.replay_from_snapshot_with_sha(
                snap.clone(),
                prefix_len,
                Some(expected_sha),
                Vec::new(),
                None,
            )?;
        }
        ClonedKvLineage::DirectSameRole {
            replayed_snapshot: parent_pre_fork_snapshot.cloned(),
        }
    };

    let charter_tokens = FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::Parent,
        &encode_plain_internal(bpe_encoder, &charter.wire_body)?,
    );
    let mut cloned_tree = parent_tree.clone();
    crate::dom::snapshot_cursor::clear_all_tree_snapshots(&mut cloned_tree);
    if role_stance != parent_role_stance {
        crate::dom::snapshot_cursor::retag_tree_role_stance(&mut cloned_tree, role_stance);
    }
    cloned_tree.children.push(RoseTree {
        label: ContextNode::UserGoal {
            wire_text: charter.wire_body.clone(),
            tokens: charter_tokens.clone(),
            bank: CartridgeBank::Base,
            post_goal_snapshot: None,
        },
        children: Vec::new(),
    });

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let charter_wire = format!("{parent_tok}<|content_text|>{}<|end_message|>", charter.wire_body);
    prefill_framed_tokens_or_fallback(
        worker,
        CartridgeBank::Base,
        PenOwner::HarnessPen,
        &charter_tokens,
        charter_wire,
        KvPrefillDisposition::AppendIntraTurnKv,
    )?;

    if let Some(script) = boot_trim_script {
        let prog =
            parse_fold_program(script).map_err(|err| HarnessInternalError::InvalidStateTransition {
                detail: format!("invalid CachedClone boot_trim_script for `{child_id}`: {err}"),
            })?;
        sandbox.select_actor(child_id.actor_id())?;
        let pin_cache = resolve_fold_pin_cache(sandbox, &prog.statements).await?;
        let mut trimmed_tree = evaluate_fold_program(
            &cloned_tree,
            &prog,
            |spec| {
                pin_cache
                    .iter()
                    .find(|(s, _)| s == spec)
                    .map(|(_, res)| res.clone())
                    .unwrap_or_else(|| {
                        Err(ModelVisibleToolError::PathNotFound {
                            path: spec.path.to_string(),
                        })
                    })
            },
            |txt| bpe_encoder.encode_plain(txt),
        )
        .map_err(|err| HarnessInternalError::InvalidStateTransition {
            detail: format!("failed evaluating boot_trim_script for `{child_id}`: {err}"),
        })?;

        let splice_plan = compute_collar4_splice_plan(&cloned_tree, &trimmed_tree);
        worker.select_kv_slot(child_slot.as_str());
        let boot_snap = SnapshotId::new(format!("{child_slot}_boot_trim"));
        let spliced = worker.splice_kv_slot(
            splice_plan.wire_spec,
            splice_plan.replacement_spans,
            Some(boot_snap.clone()),
        )?;
        crate::dom::snapshot_cursor::stamp_tail_post_replay_snapshot(&mut trimmed_tree, boot_snap);
        cloned_tree = trimmed_tree;
        lineage = ClonedKvLineage::BootTrimSpliced(spliced);
    }

    let collapsible_turns = count_turn_records_in_tree(&cloned_tree);
    let epistemic = ExoEpistemicState {
        access_mode,
        actor_role: ExoActorRole::Subagent,
        role_stance,
        posture: initial_posture,
        collapsible_turns,
        ..ExoEpistemicState::default()
    };
    let mut state = ExoEpisodeState::new(epistemic, cloned_tree);
    state.effort = TmlReasoningEffort::XHigh099;
    state.clause_token_spans = parent_clause_token_spans.to_vec();

    Ok(ChildCloneBootOutcome { state, lineage })
}
