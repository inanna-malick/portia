use super::*;

fn frame_byte0_system(
    effort: TmlReasoningEffort,
    legend: &str,
    wire_profile: ExoWireProfile,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<(String, FramedWireTokens, String), HarnessInternalError> {
    let effort_wire = effort.system_wire();
    let kernel_card = crate::automaton::exo_isa_wire::render_kernel_card_for_profile(wire_profile);
    let sys_wire = format!("{legend}\n{kernel_card}\n{effort_wire}");
    let sys_tokens = FramedWireTokens::frame_system_xml(
        &encode_plain_internal(bpe_encoder, "tool_declare")?,
        &encode_plain_internal(bpe_encoder, legend)?,
    )
    .concat_framed(&FramedWireTokens::frame_role_text(
        ExoRoleEnvelope::System,
        &encode_plain_internal(bpe_encoder, kernel_card)?,
    ))
    .concat_framed(&ExoEpisodeState::frame_effort_system_tokens(effort, |body| {
        encode_plain_internal(bpe_encoder, body)
    })?);
    let fallback_legend = legend.replace("<|", "<\u{200b}|");
    let fallback_card = kernel_card.replace("<|", "<\u{200b}|");
    let fallback = format!(
        "<|message_system|>tool_declare<|content_xml|>{fallback_legend}<|end_message|>\
         <|message_system|><|content_text|>{fallback_card}<|end_message|>\
         {effort_wire}"
    );
    Ok((sys_wire, sys_tokens, fallback))
}

/// Prefill the Byte-0 declaration, kernel card, effort and root goal onto `root_slot`.
#[allow(clippy::too_many_arguments)]
pub fn boot_root_actor_slot<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    root_slot: &KvSlotId,
    goal_markdown: &str,
    effort: TmlReasoningEffort,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    legend: &str,
    wire_profile: ExoWireProfile,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ExoEpisodeState, SchedulerError> {
    let (sys_wire, sys_tokens, fallback_system) =
        frame_byte0_system(effort, legend, wire_profile, bpe_encoder)?;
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
    state.wire_profile = wire_profile;
    state.sampling = wire_profile.default_sampling_params();
    state.clause_token_spans = extract_clause_token_spans(goal_body_offset, goal_markdown, bpe_encoder);

    // Only the text-only mock fallback needs escaped delimiters. The production
    // worker receives the verbatim goal as sealed natural-vocabulary tokens.
    let fallback_goal = goal_markdown.replace("<|", "<\u{200b}|");
    let initial_wire = format!(
        "{fallback_system}<|message_user|><|content_text|>{fallback_goal}<|end_message|>"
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

/// Boot a `DoorwayFresh` child actor from the same Byte-0 declaration + parental effort +
/// `<|message_parent|>` (`200_044`) `Charter`.
#[allow(clippy::too_many_arguments)]
pub fn boot_doorway_fresh_child<W: WorkerTransport + ?Sized>(
    worker: &mut W,
    child_slot: &KvSlotId,
    charter: &DoorwayCharter,
    effort: TmlReasoningEffort,
    role_stance: ExoRoleStance,
    access_mode: SessionAccessMode,
    initial_posture: WorktreePosture,
    legend: &str,
    wire_profile: ExoWireProfile,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<ExoEpisodeState, SchedulerError> {
    let (sys_wire, sys_tokens, fallback_system) =
        frame_byte0_system(effort, legend, wire_profile, bpe_encoder)?;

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
    state.wire_profile = wire_profile;
    state.sampling = wire_profile.default_sampling_params();
    state.clause_token_spans =
        extract_clause_token_spans(charter_body_offset, &charter.wire_body, bpe_encoder);

    let parent_tok = ExoRoleEnvelope::Parent.token_str();
    let initial_wire = format!(
        "{fallback_system}{parent_tok}<|content_text|>{}<|end_message|>",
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
        let excerpt = read_pin_excerpt(sandbox, &spec).await?;
        pin_cache.push((spec, excerpt));
    }
    Ok(pin_cache)
}

pub(in crate::scheduler) async fn read_pin_excerpt<P: GuestExecPort>(
    sandbox: &JjSandbox<P>,
    span: &LineSpanSpec,
) -> Result<Result<FileSpanExcerpt, ModelVisibleToolError>, HarnessInternalError> {
    let reply = sandbox.exec_active_guest_op(GuestOp::Read(ReadRequest {
        spans: NonEmptyVec::singleton(span.clone()),
    })).await?;
    match reply {
        GuestOpReply::ReadDone { excerpts, .. } => Ok(excerpts.into_iter().next().ok_or_else(|| {
            ModelVisibleToolError::ToolExecutionIo {
                op: "read".into(), path: Some(span.path.to_string()), errno: None,
                detail: "Read returned no excerpt for the requested span".into(),
            }
        })),
        GuestOpReply::ModelError(err) => Ok(Err(err.into())),
        GuestOpReply::OsError { op, errno, path, message } => {
            Err(HarnessInternalError::GuestOs { op, errno, path, message })
        }
        GuestOpReply::Handshaken { .. } | GuestOpReply::EchoFrame { .. } | GuestOpReply::RgDone { .. }
        | GuestOpReply::EditDone { .. } | GuestOpReply::PythonDone(_) | GuestOpReply::CommandDone(_)
        | GuestOpReply::Vcs(_) | GuestOpReply::Cancelled { .. } | GuestOpReply::ShuttingDown => {
            Err(HarnessInternalError::GuestWireFrame { detail: "unexpected guest reply for pin Read".into() })
        }
    }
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
    parent_effort: TmlReasoningEffort,
    parent_clause_token_spans: &[(usize, usize)],
    parent_pre_fork_snapshot: Option<&SnapshotId>,
    child_id: &ActorNodeId,
    child_slot: &KvSlotId,
    parent_tree: &ContextTree,
    charter: &DoorwayCharter,
    boot_trim: Option<&FoldProgram>,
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
    fn inherit_pins(tree: &mut ContextTree) {
        if let ContextNode::PinnedFileExcerpt { owner, .. } = &mut tree.label {
            *owner = Some(crate::dom::PinOwner::Ancestor);
        }
        tree.children.iter_mut().for_each(inherit_pins);
    }
    inherit_pins(&mut cloned_tree);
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

    if let Some(prog) = boot_trim {
        sandbox.select_actor(child_id.actor_id())?;
        let pin_cache = resolve_fold_pin_cache(sandbox, &prog.statements).await?;
        let mut trimmed_tree = evaluate_fold_program(
            &cloned_tree,
            prog,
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
    state.effort = parent_effort;
    state.clause_token_spans = parent_clause_token_spans.to_vec();

    Ok(ChildCloneBootOutcome { state, lineage })
}
