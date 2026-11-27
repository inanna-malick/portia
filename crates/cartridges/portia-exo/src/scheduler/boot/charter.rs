use super::*;

fn format_owned_paths_summary(owned: &OwnedPathSet, read_only: bool) -> String {
    if read_only {
        return "READ_ONLY".to_string();
    }
    match owned {
        OwnedPathSet::Unrestricted => "UNRESTRICTED (.)".to_string(),
        OwnedPathSet::Prefixes(set) => {
            if set.is_empty() {
                "NONE (verification-only, 0 file writes)".to_string()
            } else {
                set.iter()
                    .map(WorkspaceRelPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        }
    }
}

/// Subagent `Charter` injected via `<|message_parent|>` (`200_044`), bounded strictly under
/// `doorway_charter_max_tokens` (`4,096` exact BPE tokens on H200).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DoorwayCharter {
    pub wire_body: String,
    pub estimated_tokens: usize,
}

/// Exact-BPE subagent charter paired with optional oversized `@scaffold` diff body spilled to
/// `.exo_spill/scaffold.diff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltSubagentCharter {
    pub charter: DoorwayCharter,
    pub spilled_scaffold_diff: Option<String>,
}

/// Build a subagent `Charter` under `subtask.role_stance` and filtered `@scaffold` diff.
#[must_use]
pub fn build_subagent_charter(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    read_only: bool,
    filtered_scaffold_diff: &str,
) -> DoorwayCharter {
    build_subagent_charter_for_fork(
        parent_id,
        child_id,
        subtask,
        ExoForkKind::Subtasks,
        read_only,
        filtered_scaffold_diff,
    )
}

/// Build a subagent `Charter`, keeping `ExoForkKind::Speculative` candidate headers uniform
/// across siblings so `GenerateDeflatedSiblings` shares a bit-identical `<|message_parent|>` KV prefix.
#[must_use]
pub fn build_subagent_charter_for_fork(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    fork_kind: ExoForkKind,
    read_only: bool,
    filtered_scaffold_diff: &str,
) -> DoorwayCharter {
    build_subagent_charter_inner(
        parent_id,
        child_id,
        subtask,
        fork_kind,
        read_only,
        filtered_scaffold_diff,
        EXO_DOORWAY_CHARTER_MAX_TOKENS,
        None,
    )
    .charter
}

/// Build an exact-BPE-bounded subagent `Charter` (`< max_tokens` via `bpe_encoder`), spilling
/// oversized `@scaffold` diffs to `.exo_spill/scaffold.diff` (`RunResourceProfile`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_subagent_charter_with_bpe(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    fork_kind: ExoForkKind,
    read_only: bool,
    filtered_scaffold_diff: &str,
    max_tokens: usize,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> BuiltSubagentCharter {
    build_subagent_charter_inner(
        parent_id,
        child_id,
        subtask,
        fork_kind,
        read_only,
        filtered_scaffold_diff,
        max_tokens,
        Some(bpe_encoder),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_subagent_charter_inner(
    parent_id: &ActorNodeId,
    child_id: &ActorNodeId,
    subtask: &SubtaskSpec,
    fork_kind: ExoForkKind,
    read_only: bool,
    filtered_scaffold_diff: &str,
    max_tokens: usize,
    bpe_encoder: Option<&dyn PlainBpeEncoder>,
) -> BuiltSubagentCharter {
    let stance_directive = match subtask.role_stance {
        ExoRoleStance::SpecTester => {
            "Stance: SpecTester (blind to sibling implementation; author executable tests against @scaffold)."
        }
        ExoRoleStance::Implementer => {
            "Stance: Implementer (blind to sibling tests; implement @scaffold contract within owned_paths)."
        }
        ExoRoleStance::Reviewer => {
            "Stance: Reviewer (clean-eyes adversarial audit; run reproducers/checks against candidate diff)."
        }
        ExoRoleStance::Coordinator => {
            "Stance: Coordinator (decompose interfaces, supervise children, and verify integration)."
        }
    };

    let target_desc = if fork_kind == ExoForkKind::Speculative {
        "speculative candidate".to_string()
    } else {
        format!("subagent `{child_id}` ({})", subtask.name)
    };
    let header = format!(
        "Charter from supervisor `{parent_id}` -> {target_desc}:\n\
         {stance_directive}\n\
         Owned paths: {}\n\
         Contract: {}",
        format_owned_paths_summary(&subtask.owned_paths, read_only),
        subtask.contract.trim()
    );

    let budget = max_tokens.max(32).saturating_sub(8);
    let trimmed_diff = filtered_scaffold_diff.trim();
    if trimmed_diff.is_empty() {
        let (wire_body, estimated_tokens) = truncate_to_exact_bpe_budget(&header, budget, bpe_encoder);
        return BuiltSubagentCharter {
            charter: DoorwayCharter {
                wire_body,
                estimated_tokens,
            },
            spilled_scaffold_diff: None,
        };
    }

    let raw_full = format!("{header}\n@scaffold diff:\n{trimmed_diff}");
    let full_safe = normalize_exo_wire_body(&raw_full);
    let full_toks = exact_bpe_len(&full_safe, bpe_encoder);
    if full_toks < budget {
        return BuiltSubagentCharter {
            charter: DoorwayCharter {
                wire_body: full_safe,
                estimated_tokens: full_toks,
            },
            spilled_scaffold_diff: None,
        };
    }

    let diff_lines = trimmed_diff.lines().count();
    let spill_pointer = format!(
        "\n[full @scaffold diff ({diff_lines} lines) spilled to .exo_spill/scaffold.diff -- inspect via `read`]"
    );
    let pointer_toks = exact_bpe_len(&spill_pointer, bpe_encoder).saturating_add(4);
    let prefix_budget = budget.saturating_sub(pointer_toks).max(16);
    let (truncated_prefix, _) = truncate_to_exact_bpe_budget(&raw_full, prefix_budget, bpe_encoder);
    let combined = normalize_exo_wire_body(&format!("{truncated_prefix}{spill_pointer}"));
    let (wire_body, estimated_tokens) = truncate_to_exact_bpe_budget(&combined, budget, bpe_encoder);

    BuiltSubagentCharter {
        charter: DoorwayCharter {
            wire_body,
            estimated_tokens,
        },
        spilled_scaffold_diff: Some(filtered_scaffold_diff.to_string()),
    }
}
