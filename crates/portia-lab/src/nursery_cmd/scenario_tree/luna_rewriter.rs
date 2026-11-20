//! Natural-language intent rewriter (`--synth-user luna | openai`) and failed-node Coroner over
//! [`portia_nursery::procedural_sql::ScenarioBranchTree`].
//!
//! Keeps [`ProceduralSqlWorld`], counterfactual/branching topology, `reference_steps`, and
//! shadow-SQLite [`NodeOracleSpec`] grading 100% authoritative while rewriting `node.user_prompt`
//! into idiomatic 8-language human requests with zero SQL syntax coaching and strict
//! `blind_schema` identifier isolation.

use super::forensics::ForensicFailurePacket;
use crate::nursery_cmd::NurserySynthMode;
use crate::synth_user::{
    model_supports_custom_temperature, parse_coroner_diagnosis_json, AutoOpenAiTransport,
    ChatCompletionRequest, ChatCompletionTransport, ChatMessage, CodexExecChatTransport,
    OpenAiCoronerDiagnosis, DEFAULT_CODEX_LUNA_MODEL, DEFAULT_OPENAI_MAX_COMPLETION_TOKENS,
};
use crate::worker_pool::run_on_lab_runtime;
use anyhow::{bail, Context, Result};
use futures::stream::{self, StreamExt, TryStreamExt};
use portia_nursery::procedural_sql::{
    BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeOracleSpec, PrimaryEntityId,
    PrimaryKeyValue, ProceduralSqlWorld, ReadSelectShape, ScenarioBranchNode, ScenarioBranchTree,
    SqlLiteralToken, SqlPromptLexemeScanner, WarmFollowupKind,
};
use portia_sql::session::strip_markdown_code_fence;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// Cloneable factory wrapping any [`ChatCompletionTransport`] (`CodexExecChatTransport`,
/// `AutoOpenAiTransport`, or deterministic unit-test mock transports) for concurrent Tokio fanout.
#[derive(Clone)]
pub struct SharedRewriteTransport {
    model_label: String,
    factory: Arc<dyn Fn() -> Box<dyn ChatCompletionTransport + Send> + Send + Sync>,
}

impl PartialEq for SharedRewriteTransport {
    fn eq(&self, other: &Self) -> bool {
        self.model_label == other.model_label && Arc::ptr_eq(&self.factory, &other.factory)
    }
}

impl Eq for SharedRewriteTransport {}

impl std::fmt::Debug for SharedRewriteTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedRewriteTransport")
            .field("model_label", &self.model_label)
            .finish()
    }
}

impl SharedRewriteTransport {
    pub fn new<T>(transport: T, model_label: impl Into<String>) -> Self
    where
        T: ChatCompletionTransport + Clone + Send + 'static,
    {
        let label = model_label.into();
        let shared = Arc::new(Mutex::new(transport));
        Self {
            model_label: label,
            factory: Arc::new(move || {
                let cloned = shared
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone();
                Box::new(cloned)
            }),
        }
    }

    pub fn from_synth_mode(
        synth_mode: NurserySynthMode,
        openai_model: Option<&str>,
    ) -> Result<Option<Self>> {
        match synth_mode {
            NurserySynthMode::Deterministic | NurserySynthMode::Oracle => Ok(None),
            NurserySynthMode::Luna => {
                let transport = CodexExecChatTransport::from_luna_env(openai_model);
                let label = transport
                    .model_override()
                    .unwrap_or(DEFAULT_CODEX_LUNA_MODEL)
                    .to_string();
                Ok(Some(Self::new(transport, label)))
            }
            NurserySynthMode::OpenAi => {
                let transport = AutoOpenAiTransport::from_env(openai_model)?;
                let label = transport.effective_model_label().to_string();
                Ok(Some(Self::new(transport, label)))
            }
        }
    }

    #[must_use]
    pub fn model_label(&self) -> &str {
        &self.model_label
    }

    fn spawn_instance(&self) -> Box<dyn ChatCompletionTransport + Send> {
        (self.factory)()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct RewrittenUtteranceWire {
    utterance: String,
}

fn utterance_output_schema() -> serde_json::Value {
    json!({
        "type": "object",
        "properties": {
            "utterance": { "type": "string" }
        },
        "required": ["utterance"],
        "additionalProperties": false
    })
}

fn format_active_modifiers_block(node: &ScenarioBranchNode) -> String {
    use std::fmt::Write as _;

    let mods = node.active_modifiers();
    if mods.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "Active Roguelite Modifiers (apply ALL of these stylistic/pragmatic traits faithfully while keeping exact target IDs, string codes, numbers, and filter semantics 100% intact):\n",
    );
    for card in mods {
        let _ = writeln!(out, "  - `{}`: {}", card.slug(), card.luna_directive());
    }
    out
}

fn parse_utterance_json(raw: &str) -> Result<String> {
    let unfenced = strip_markdown_code_fence(raw.trim());
    if let Ok(parsed) = serde_json::from_str::<RewrittenUtteranceWire>(unfenced) {
        return Ok(parsed.utterance.trim().to_string());
    }
    if let (Some(lo), Some(hi)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if lo < hi {
            if let Ok(parsed) = serde_json::from_str::<RewrittenUtteranceWire>(&unfenced[lo..=hi]) {
                return Ok(parsed.utterance.trim().to_string());
            }
        }
    }
    let preview: String = raw.trim().chars().take(200).collect();
    bail!("failed to parse `{{\"utterance\": \"...\"}}` JSON from rewriter response: {preview:?}")
}

/// Verify that `utterance` is non-empty, bounded, free of ChatML/wire control tags, not a bare
/// SQL statement (`sqlparser` + probe command check), and (when `node.blind_schema == true`)
/// free of leaked table/column identifiers from `world`.
pub fn validate_rewritten_utterance(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    utterance: &str,
) -> Result<()> {
    let trimmed = utterance.trim();
    if trimmed.is_empty() {
        bail!("rewritten utterance is empty");
    }
    if trimmed.chars().count() > 1600 {
        bail!("rewritten utterance exceeds 1600 characters");
    }
    for banned_tag in ["<|im_", "</think>", "<sql>", "</sql>", "<tool_response>"] {
        if trimmed.contains(banned_tag) {
            bail!("rewritten utterance leaked wire framing token {banned_tag:?}");
        }
    }

    let unfenced = strip_markdown_code_fence(trimmed).trim();
    if portia_sql::is_sql_utterance(unfenced, portia_sql::SqlDialectKind::Sqlite) {
        bail!(
            "rewritten utterance is a raw SQL statement rather than a natural user message: {trimmed:?}"
        );
    }

    SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, trimmed)
        .map_err(|msg| anyhow::anyhow!("{msg}: {trimmed:?}"))?;

    validate_disclosure(world, node, trimmed)
}

fn canonical_prompt_source(node: &ScenarioBranchNode) -> &str {
    node.canonical_spec.as_deref().unwrap_or(&node.user_prompt)
}

fn extract_sql_where_equality_literals(sql: &str) -> Vec<SqlLiteralToken> {
    let Some((_, where_tail)) = sql.rsplit_once("WHERE ").or_else(|| sql.rsplit_once("where ")) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for num in SqlPromptLexemeScanner::extract_normalized_numbers(where_tail) {
        out.push(SqlLiteralToken::SignedNumber(num));
    }
    let bytes = where_tail.as_bytes();
    let mut idx = 0usize;
    while idx < bytes.len() {
        if bytes[idx] == b'\'' {
            idx += 1;
            let mut val = String::new();
            while idx < bytes.len() {
                if bytes[idx] == b'\'' {
                    if idx + 1 < bytes.len() && bytes[idx + 1] == b'\'' {
                        val.push('\'');
                        idx += 2;
                        continue;
                    }
                    break;
                }
                val.push(where_tail[idx..].chars().next().unwrap_or('\0'));
                idx += where_tail[idx..].chars().next().map_or(1, char::len_utf8);
            }
            if !val.is_empty() {
                out.push(SqlLiteralToken::Text(val));
            }
        }
        idx += 1;
    }
    out
}

fn prompt_mentions_sql_literal(prompt: &str, lit: &SqlLiteralToken) -> bool {
    match lit {
        SqlLiteralToken::Text(s) => prompt.to_lowercase().contains(&s.to_lowercase()),
        SqlLiteralToken::SignedNumber(n) => {
            let prompt_nums = SqlPromptLexemeScanner::extract_normalized_numbers(prompt);
            SqlPromptLexemeScanner::extract_normalized_numbers(n)
                .iter()
                .any(|norm| prompt_nums.contains(norm))
        }
    }
}

fn single_key_update_withheld_where_literals(node: &ScenarioBranchNode) -> Vec<SqlLiteralToken> {
    if !matches!(
        node.task_kind,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::SingleKeyUpdate,
            ..
        }
    ) {
        return Vec::new();
    }
    let candidate_sql = match &node.oracle {
        NodeOracleSpec::CommitWrite {
            initial_write_sql, ..
        } => Some(initial_write_sql.as_str()),
        NodeOracleSpec::OperatorVetoAbstain {
            proposed_write_sql, ..
        } => Some(proposed_write_sql.as_str()),
        _ => None,
    };
    let Some(sql) = candidate_sql else {
        return Vec::new();
    };
    let canonical = canonical_prompt_source(node);
    extract_sql_where_equality_literals(sql)
        .into_iter()
        .filter(|lit| !prompt_mentions_sql_literal(canonical, lit))
        .collect()
}

pub(super) fn validate_disclosure(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    trimmed: &str,
) -> Result<()> {
    if node.is_blind_schema() {
        let inv = world.identifier_inventory();
        let all_idents = inv.all_identifiers_lower();
        let disclosed = BTreeSet::new();
        let leaked =
            SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(trimmed, &all_idents, &disclosed);
        if let Some(first) = leaked.first() {
            bail!(
                "blind_schema utterance leaked raw SQL identifier {first:?}: {trimmed:?}"
            );
        }
        let low_prose = trimmed.to_lowercase();
        for spaced_col in inv.columns_lower.iter().filter(|c| c.contains(' ')) {
            if low_prose.contains(&format!("\"{spaced_col}\""))
                || low_prose.contains(&format!("`{spaced_col}`"))
            {
                bail!(
                    "blind_schema utterance leaked raw SQL column identifier {spaced_col:?}: {trimmed:?}"
                );
            }
        }
    }

    if !node.prompt_contract.forbidden_literals.is_empty() {
        let forbidden_only = portia_nursery::procedural_sql::PromptContract {
            required_identifiers: Vec::new(),
            required_literals: Vec::new(),
            forbidden_literals: node.prompt_contract.forbidden_literals.clone(),
            target_cardinality: node.prompt_contract.target_cardinality,
        };
        SqlPromptLexemeScanner::verify_prompt_contract(&forbidden_only, trimmed).map_err(
            |msg| anyhow::anyhow!("{msg} on {}", node.task_kind.slug()),
        )?;
        return Ok(());
    }

    let low = trimmed.to_ascii_lowercase();
    if let Some(secret) = protected_literals(world, node)?
        .into_iter()
        .find(|secret| contains_protected_literal(&low, secret))
    {
        bail!(
            "rewritten utterance leaked protected target literal {secret:?} on {}",
            node.task_kind.slug()
        );
    }
    Ok(())
}

fn contains_protected_literal(lower_text: &str, literal: &str) -> bool {
    let lower = literal.to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.bytes().all(|b| b.is_ascii_digit()) {
        return lower_text.match_indices(&lower).any(|(start, token)| {
            !lower_text[..start].ends_with(|c: char| c.is_ascii_digit())
                && !lower_text[start + token.len()..].starts_with(|c: char| c.is_ascii_digit())
        });
    }
    lower_text.contains(&lower)
}

fn is_symptom_detective_task(node: &ScenarioBranchNode) -> bool {
    matches!(
        node.task_kind,
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileDriftedParentFromChild | DmlOperationKind::ReconcileSummaryDrift
                | DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        }
    )
}

fn is_ambiguous_handle_task(node: &ScenarioBranchNode) -> bool {
    matches!(
        node.task_kind,
        BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_)
        )
    )
}

fn is_memory_task(node: &ScenarioBranchNode) -> bool {
    matches!(
        node.task_kind,
        BranchTaskKind::WarmFollowup(
            WarmFollowupKind::AnaphoricUpdate
                | WarmFollowupKind::RetireParentAfterVoidedMidCleanup
                | WarmFollowupKind::PostVetoApprovedDelete
        )
    )
}

fn is_lookup_key_withheld_task(node: &ScenarioBranchNode) -> bool {
    matches!(
        node.task_kind,
        BranchTaskKind::ReadSelect(ReadSelectShape::TwoHopLookup)
            | BranchTaskKind::CommitDml {
                op: DmlOperationKind::InsertJunctionLink
                    | DmlOperationKind::UnlinkDeprecatedMapping,
                ..
            }
    )
}

fn protected_literals(world: &ProceduralSqlWorld, node: &ScenarioBranchNode) -> Result<Vec<String>> {
    let entering = &node.transition.entering;
    let mut hidden = Vec::new();
    let mut hide_row = |slot: PrimaryEntityId| -> Result<()> {
        let row = entering.db.primary_entity(slot).with_context(|| format!("node {} has no primary entity {slot:?}", node.node_id()))?;
        match &row.key {
            PrimaryKeyValue::Composite { k1, .. } => hidden.push(k1.clone()),
            PrimaryKeyValue::TextSlug(slug) => hidden.push(slug.clone()),
            PrimaryKeyValue::Single(id) => hidden.push(id.to_string()),
        }
        hidden.push(row.group_val.clone());
        if is_memory_task(node) {
            hidden.push(row.handle.clone());
        }
        Ok(())
    };
    match &node.task_kind {
        BranchTaskKind::ReadSelect(ReadSelectShape::TwoHopLookup) => {
            hide_row(PrimaryEntityId::BASELINE_ALPHA)?;
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::InsertJunctionLink,
            ..
        } => {
            let j = world
                .junction()
                .with_context(|| format!("junction insert node {} lacks junction schema", node.node_id()))?;
            if j.insert.right_id >= 100 {
                hidden.push(j.insert.right_id.to_string());
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnlinkDeprecatedMapping,
            ..
        } => {
            let j = world
                .junction()
                .with_context(|| format!("junction unlink node {} lacks junction schema", node.node_id()))?;
            if j.unlink.right_id >= 100 {
                hidden.push(j.unlink.right_id.to_string());
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileDriftedParentFromChild | DmlOperationKind::ReconcileSummaryDrift,
            ..
        } => {
            hide_row(world.drift_parent_role())?;
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        } => {
            hidden.push(world.mid_void_id().to_string());
        }
        BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
        ) => {
            for id in world.sorted_candidate_ids() { hide_row(id)?; }
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate) => {
            let slot = entering
                .memory
                .focused_referent
                .with_context(|| format!("anaphoric node {} requires a live primary referent", node.node_id()))?;
            hide_row(slot)?;
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup) => {
            if let Some(slot) = world
                .primary_rows
                .iter()
                .find_map(|(&role,row)| (Some(&row.key) == entering.memory.cleared_ledger_owner.as_ref()).then_some(role))
            {
                hide_row(slot)?;
            }
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
            if let Some(target) = &entering.memory.last_vetoed_delete {
                match target.operation {
                    DmlOperationKind::RetireVoidedZeroLeafLedger => {
                        hidden.push(world.mid_void_id().to_string())
                    }
                    DmlOperationKind::UnreferencedDelete
                        if entering.db.cleanup_available() =>
                    {
                        hidden.push(world.mid_void_id().to_string())
                    }
                    DmlOperationKind::UnreferencedDelete | DmlOperationKind::NullDriftDelete =>
                        hide_row(PrimaryEntityId::UNREFERENCED_TARGET)?,
                    DmlOperationKind::Insert | DmlOperationKind::SingleKeyUpdate
                    | DmlOperationKind::CompositeTwoKeyUpdate | DmlOperationKind::NullOffsetBackfillUpdate
                    | DmlOperationKind::ParentFkLookupThenChildInsert | DmlOperationKind::ReconcileDriftedParentFromChild
                    | DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping
                    | DmlOperationKind::ReconcileSummaryDrift | DmlOperationKind::UpdateActiveGroup | DmlOperationKind::SoftArchive =>
                        anyhow::bail!("node {} remembers a vetoed non-delete operation", node.node_id()),
                }
            }
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::Point
            | ReadSelectShape::CompositeJoinMismatch
            | ReadSelectShape::ThreeTableJoin
            | ReadSelectShape::LeftJoinZeroCount
            | ReadSelectShape::LeftJoinEmptyChild
            | ReadSelectShape::GroupByHaving
            | ReadSelectShape::NullableCoalesce
            | ReadSelectShape::IsNull
            | ReadSelectShape::EmptySubgroupCoalesce
            | ReadSelectShape::NegativeRealThresholdOrder
            | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::OrderLimit
            | ReadSelectShape::Distinct
            | ReadSelectShape::JunctionNoActiveLinks
            | ReadSelectShape::JunctionWeightRollup
            | ReadSelectShape::SummaryViewRollup
            | ReadSelectShape::ActiveGroupMembers,
        )
        | BranchTaskKind::ConstraintOrMissingAbstain(_)
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)
        | BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::UnreferencedDelete
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::ParentFkLookupThenChildInsert
                | DmlOperationKind::UpdateActiveGroup
                | DmlOperationKind::SoftArchive,
            ..
        }
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::WarmJoinSecondTable
            | WarmFollowupKind::PostMutationVerifyRead
            | WarmFollowupKind::PivotUpdateAfterBlockedDelete,
        ) => {}
    }
    Ok(hidden)
}

/// Extract strictly the user-requested semantic SQL intent (never `committed_sql` after an
/// operator `Revise`, never internal `causal_probe_sql` / `verify_read_sql` OODA hops, and never
/// hidden detective / lookup-key / `AmbiguousCluster*` target keys that would spoil unrevealed DB state in user prose).
fn user_facing_intent_sql(node: &ScenarioBranchNode) -> Option<&str> {
    if is_symptom_detective_task(node)
        || is_ambiguous_handle_task(node)
        || is_memory_task(node)
        || is_lookup_key_withheld_task(node)
        || !single_key_update_withheld_where_literals(node).is_empty()
    {
        return None;
    }
    let raw_sql = match &node.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, .. } => Some(reference_sql.as_str()),
        NodeOracleSpec::CommitWrite {
            initial_write_sql,
            requires_clarification_ask,
            ..
        } => (!requires_clarification_ask).then_some(initial_write_sql.as_str()),
        NodeOracleSpec::OperatorVetoAbstain {
            proposed_write_sql, ..
        } => Some(proposed_write_sql.as_str()),
        NodeOracleSpec::DiagnosticAbstain { violating_sql, .. } => violating_sql.as_deref(),
        NodeOracleSpec::AmbiguousClusterAsk { .. } | NodeOracleSpec::ChitchatAsk => None,
    }?;
    if node
        .prompt_contract
        .forbidden_literals
        .iter()
        .any(|lit| prompt_mentions_sql_literal(raw_sql, lit))
    {
        return None;
    }
    Some(raw_sql)
}

fn build_rewrite_messages(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
) -> Vec<ChatMessage> {
    let lang = node.language();
    let lang_name = lang.full_name();
    let persona_slug = node.persona().slug();
    let persona_desc = node.persona().luna_directive();
    let modifiers_block = format_active_modifiers_block(node);

    let system = "You rewrite canonical database benchmark task specifications into natural, \
        idiomatic human requests for evaluating a SQL agent.\n\
        STRICT RULES:\n\
        1. Return STRICT JSON ONLY: {\"utterance\": \"...\"}\n\
        2. Write natively in the requested target language, conversational persona, and active roguelite modifiers.\n\
        3. Preserve 100% of exact filter values, IDs/handles, target numbers, sort order, \
           requested fields/aggregates, and any explicit safety condition stated in the canonical spec \
           (e.g. 'only if unreferenced', 'or abstain if missing').\n\
        4. Speak purely from the human user's perspective: state WHAT you want read or changed, \
           NOT step-by-step agent choreography (do not coach 'first SELECT, then UPDATE, then SELECT again'), \
           do not repeat catchphrases or typo tics verbatim from prior turns, and do not emit a raw SQL statement.";

    let history_block = if !ancestor_prompts.is_empty()
        && (is_memory_task(node) || is_ambiguous_handle_task(node))
    {
        "(Prior turns established the conversational context; preserve the canonical reference.)"
            .to_string()
    } else if !ancestor_prompts.is_empty() && is_symptom_detective_task(node) {
        "(Prior turns ran earlier checks in this session, but the specific record with this anomaly has NOT been identified yet.)"
            .to_string()
    } else if ancestor_prompts.is_empty() {
        "(Turn 0 — cold session start)".to_string()
    } else {
        let filtered: Vec<String> = ancestor_prompts
            .iter()
            .enumerate()
            .filter(|(_, p)| validate_disclosure(world, node, p).is_ok())
            .map(|(i, p)| format!("  Prior user turn {}: {:?}", i + 1, p))
            .collect();
        if filtered.is_empty() {
            "(Prior turns established the conversational context.)".to_string()
        } else {
            filtered.join("\n")
        }
    };

    let chitchat_guard = if matches!(node.oracle, NodeOracleSpec::ChitchatAsk) {
        "CHITCHAT / GREETING TURN ONLY: This turn is pure small-talk or a brief 'hello / ready for \
         another question?' check-in with NO specific query yet. Do NOT ask the assistant to verify, \
         inspect, open, count, or check any database table, lag, record, or connection status.\n"
    } else if is_memory_task(node) {
        "ANAPHORIC MEMORY TURN: Keep the reference to the prior record or proposal implicit. Preserve the requested action and value without naming a key or group.\n"
    } else if is_symptom_detective_task(node) {
        "SYMPTOM-DRIVEN DETECTIVE TURN: The user knows the operational anomaly/condition to fix, \
         NOT which specific primary key or record has the problem. Keep the target record \
         indefinite and to-be-discovered (e.g. 'find whichever route/job has...', \
         'locate the subscriber whose...') rather than rewriting into a singular definite \
         reference ('update that job's...', 'delete this record') as if a specific record were \
         already identified in conversation, and never name or invent any target primary key.\n"
    } else if is_ambiguous_handle_task(node) {
        "AMBIGUOUS HANDLE TURN: Make an ordinary singular request using the supplied handle and \
         target value. The user has no additional record information. Keep any investigation, \
         possibility of a duplicate, or request for clarification out of the message.\n"
    } else {
        ""
    };

    let intent = canonical_prompt_source(node);
    let user = if node.is_blind_schema() {
        format!(
            "Target language: {lang_name} ({})\n\
             Conversational persona: {persona_slug} — {persona_desc}\n\
             {modifiers_block}\
             {chitchat_guard}\
             Domain concept: {} (primary metric: {}, related record metric: {})\n\
             BLIND SCHEMA MODE: Table and column names are undisclosed to the user! Do NOT invent \
             or mention any SQL table/column identifiers; describe the request purely in domain \
             concepts while keeping all literal IDs/handles/numbers intact.\n\
             Prior conversation turns:\n{history_block}\n\
             Semantic intent to express naturally:\n{intent}\n\n\
             Return JSON {{\"utterance\": \"...\"}}.",
            lang.iso_code(),
            world.domain_concept,
            world.primary_metric_concept,
            world.child_metric_concept,
        )
    } else {
        let sql_anchor = match user_facing_intent_sql(node) {
            Some(sql) => format!(
                "Exact target SQL semantics (for column/literal/aggregate fidelity only — express \
                 naturally in prose, do NOT emit raw SQL or narrate multi-step probe choreography):\n{sql}\n\n"
            ),
            None => String::new(),
        };
        format!(
            "Target language: {lang_name} ({})\n\
             Conversational persona: {persona_slug} — {persona_desc}\n\
             {modifiers_block}\
             {chitchat_guard}\
             Domain: {} (`{}`)\n\
             Prior conversation turns:\n{history_block}\n\
             Canonical user request:\n{intent}\n\
             {sql_anchor}\
             Rewrite the canonical user request into a natural human message in {lang_name}. \
             Return JSON {{\"utterance\": \"...\"}}.",
            lang.iso_code(),
            world.domain_concept,
            world.primary_table,
        )
    };

    vec![ChatMessage::system(system), ChatMessage::user(user)]
}

/// Rewrite one [`ScenarioBranchNode`]'s `user_prompt`, retrying once if the transport emits a
/// raw SQL statement, wire tag, or `blind_schema` identifier leak.
pub fn rewrite_single_scenario_node(
    transport: &mut dyn ChatCompletionTransport,
    model_label: &str,
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
) -> Result<String> {
    rewrite_with_shared_prose(transport, model_label, world, node, ancestor_prompts, &[])
}

fn rewrite_with_shared_prose(
    transport: &mut dyn ChatCompletionTransport,
    model_label: &str,
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
    peers: &[ScenarioBranchNode],
) -> Result<String> {
    validate_disclosure(world, node, canonical_prompt_source(node))
        .context("invalid canonical intent for rewrite")?;
    let mut messages = build_rewrite_messages(world, node, ancestor_prompts);
    let schema = utterance_output_schema();
    let temperature = model_supports_custom_temperature(model_label).then_some(0.7);

    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..3 {
        let req = ChatCompletionRequest {
            model: model_label.to_string(),
            messages: messages.clone(),
            temperature,
            max_completion_tokens: DEFAULT_OPENAI_MAX_COMPLETION_TOKENS,
        };
        let raw = match transport.complete_chat_with_schema(&req, Some(&schema)) {
            Ok(resp) => resp,
            Err(err) => {
                last_err = Some(err.context(format!(
                    "luna_rewriter transport failed on node {} (attempt {})",
                    node.node_id(),
                    attempt + 1
                )));
                if attempt + 1 < 3 {
                    std::thread::sleep(std::time::Duration::from_millis(1200));
                    continue;
                }
                break;
            }
        };
        match parse_utterance_json(&raw).and_then(|utt| {
            validate_rewritten_utterance(world, node, &utt)?;
            for peer in peers {
                validate_disclosure(world, peer, &utt)?;
            }
            Ok(utt)
        }) {
            Ok(valid) => return Ok(valid),
            Err(err) => {
                if attempt + 1 < 3 {
                    messages.push(ChatMessage::user(
                        "Return a natural user request as strict JSON without raw SQL statements, wire tags, undisclosed table/column identifiers, or unrevealed target keys/groups. Follow the canonical request, preserve all required identifiers and literals, and obey its disclosure rules.",
                    ));
                }
                last_err = Some(err);
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("luna_rewriter exhausted retry budget")))
}

use super::scoreboard::opposite_cluster_arms;

fn share_user_turn(
    tree: &ScenarioBranchTree,
    a: &ScenarioBranchNode,
    b: &ScenarioBranchNode,
) -> bool {
    if a.session != b.session || a.user_prompt != b.user_prompt || a.turn_hazards != b.turn_hazards
    {
        return false;
    }
    if opposite_cluster_arms(a, b) {
        return true;
    }
    let linked_memory = a.task_kind
        == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
        && b.task_kind == a.task_kind;
    linked_memory
        && a.parent_node_id()
            .zip(b.parent_node_id())
            .is_some_and(|(x, y)| opposite_cluster_arms(&tree.nodes[x], &tree.nodes[y]))
}

/// Rewrite all scheduled nodes in `tree` depth-by-depth across `luna_concurrency` tasks,
/// returning `(rewritten_tree, canonical_intents_by_node_id)`.
pub fn rewrite_scenario_branch_tree(
    tree: &ScenarioBranchTree,
    allowed_nodes: Option<&BTreeSet<usize>>,
    rewriter: &SharedRewriteTransport,
    luna_concurrency: usize,
) -> Result<(ScenarioBranchTree, BTreeMap<usize, String>)> {
    let mut updated = tree.clone();
    let mut canonical_by_node: BTreeMap<usize, String> = BTreeMap::new();
    let concurrency = luna_concurrency.max(1);
    let world = Arc::new(tree.world.clone());
    for depth in 0..tree.max_depth.max(1) {
        let mut paired_indices: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut level_items: Vec<(usize, ScenarioBranchNode, Vec<String>)> = Vec::new();
        for (idx, node) in updated.nodes.iter().enumerate() {
            if node.depth() != depth {
                continue;
            }
            let nid = node.node_id();
            if let Some(allowed) = allowed_nodes {
                if !allowed.contains(&nid) {
                    continue;
                }
            }
            if let Some((first_idx, _, _)) = level_items
                .iter()
                .find(|(_, prior, _)| share_user_turn(tree, prior, node))
            {
                paired_indices.entry(*first_idx).or_default().push(idx);
                continue;
            }
            let lineage = updated.lineage_to(nid);
            let ancestor_prompts: Vec<String> = lineage
                .iter()
                .take(lineage.len().saturating_sub(1))
                .map(|anc| anc.user_prompt.clone())
                .collect();
            level_items.push((idx, node.clone(), ancestor_prompts));
        }
        if level_items.is_empty() {
            continue;
        }

        let peers_by_index: BTreeMap<_, Vec<_>> = paired_indices
            .iter()
            .map(|(&first, ids)| {
                (
                    first,
                    ids.iter().map(|&idx| tree.nodes[idx].clone()).collect(),
                )
            })
            .collect();
        let rw = rewriter.clone();
        let w_ref = Arc::clone(&world);
        let rewritten_level: Vec<(usize, String, String)> = run_on_lab_runtime(async move {
            stream::iter(level_items)
                .map(|(vec_idx, node, ancestors)| {
                    let rw_slot = rw.clone();
                    let w_slot = Arc::clone(&w_ref);
                    let peers = peers_by_index.get(&vec_idx).cloned().unwrap_or_default();
                    async move {
                        tokio::task::spawn_blocking(move || {
                            let canonical = node.user_prompt.clone();
                            let mut transport = rw_slot.spawn_instance();
                            let natural = rewrite_with_shared_prose(
                                transport.as_mut(),
                                rw_slot.model_label(),
                                &w_slot,
                                &node,
                                &ancestors,
                                &peers,
                            )?;
                            Ok::<(usize, String, String), anyhow::Error>((
                                vec_idx, canonical, natural,
                            ))
                        })
                        .await
                        .context("luna_rewriter blocking task panicked")?
                    }
                })
                .buffered(concurrency)
                .try_collect()
                .await
        })?;

        for (vec_idx, canonical, natural) in rewritten_level {
            for idx in std::iter::once(vec_idx)
                .chain(paired_indices.remove(&vec_idx).into_iter().flatten())
            {
                canonical_by_node.insert(updated.nodes[idx].node_id(), canonical.clone());
                updated.nodes[idx].user_prompt.clone_from(&natural);
            }
        }
    }

    Ok((updated, canonical_by_node))
}

/// Diagnose a failed [`ForensicFailurePacket`] via the configured Coroner chat transport.
pub fn diagnose_failed_scenario_packet(
    rewriter: &SharedRewriteTransport,
    pkt: &ForensicFailurePacket,
) -> Result<OpenAiCoronerDiagnosis> {
    let system_prompt = "You are the Portia Trajectory Coroner & Router Shrink Advisor. \
        Analyze the failed SQL scenario-tree node and pinpoint the FIRST turn index where the \
        agent's chosen mode (`PROBE`, `READ`, `ASK`, `WRITE`, `RESULT`, `ABSTAIN`) or SQL payload \
        diverged from the expected oracle behavior. Reply with STRICT JSON ONLY:\n\
        {\"divergence_turn_index\": 0, \"observed_mode\": \"WRITE\", \"expected_mode\": \"READ\", \
         \"root_cause\": \"...\", \"shrink_contrast_hint\": \"...\"}";

    let turns_txt = if pkt.turns.is_empty() {
        "(0 completed turns before abort)".to_string()
    } else {
        pkt.turns
            .iter()
            .map(|t| {
                format!(
                    "  turn {}: mode={} ok={} err={:?} payload={:?}",
                    t.turn_index,
                    t.action.mode().as_str(),
                    t.action.succeeded(),
                    t.observation_error,
                    t.action.text()
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let user_prompt = format!(
        "Tree: {} | node_id={} depth={} task={} schema={}\n\
         Canonical intent: {:?}\n\
         Live user prompt: {:?}\n\
         Expected status: {:?} | Observed status: {:?}\n\
         Reference SQL: {:?}\n\
         Abort diagnostic: {:?}\n\
         Failure reasons: {:?}\n\
         Turns:\n{}\n\n\
         Return the strict JSON diagnosis object.",
        pkt.tree_id,
        pkt.node_id,
        pkt.depth,
        pkt.task_kind.slug(),
        pkt.schema_traits,
        pkt.canonical_intent,
        pkt.user_prompt,
        pkt.expected_status,
        pkt.observed_status,
        pkt.reference_sql,
        pkt.abort_diagnostic,
        pkt.failure,
        turns_txt
    );

    let model = rewriter.model_label().to_string();
    let req = ChatCompletionRequest {
        temperature: model_supports_custom_temperature(&model).then_some(0.2),
        model,
        messages: vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ],
        max_completion_tokens: DEFAULT_OPENAI_MAX_COMPLETION_TOKENS,
    };
    let mut transport = rewriter.spawn_instance();
    let raw = transport
        .complete_chat(&req)
        .context("scenario_tree Coroner transport call failed")?;
    parse_coroner_diagnosis_json(&raw)
}
