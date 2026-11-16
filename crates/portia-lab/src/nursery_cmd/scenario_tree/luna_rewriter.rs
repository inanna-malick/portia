//! Natural-language intent rewriter (`--synth-user luna | openai`) and failed-node Coroner over
//! [`portia_nursery::procedural_sql::ScenarioBranchTree`].
//!
//! Keeps [`ProceduralSqlWorld`], counterfactual/branching topology, `reference_steps`, and
//! shadow-SQLite [`NodeOracleSpec`] grading 100% authoritative while rewriting `node.user_prompt`
//! into idiomatic 8-language human requests with zero SQL syntax coaching and strict
//! `blind_schema` identifier isolation.

use super::forensics::{extract_reference_sql, ForensicFailurePacket};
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
    references_sql_identifier, ProceduralSqlWorld, ScenarioBranchNode, ScenarioBranchTree,
};
use portia_sql::parse_normalized_probe_command;
use portia_sql::session::strip_markdown_code_fence;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;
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

const fn tone_for_branch_slot(branch_slot: usize) -> (&'static str, &'static str) {
    match branch_slot % 3 {
        0 => (
            "direct_engineer",
            "Speak as a direct, matter-of-fact engineer stating the exact data question or update.",
        ),
        1 => (
            "colloquial_teammate",
            "Speak as a concise, natural teammate in everyday chat prose without stiff robotic phrasing.",
        ),
        _ => (
            "careful_skeptical_steward",
            "Speak as a careful operations steward emphasizing accuracy, target verification, and safety conditions.",
        ),
    }
}

fn scrub_identifiers_for_blind_spec(world: &ProceduralSqlWorld, raw: &str) -> String {
    let inv = world.identifier_inventory();
    let mut scrubbed = raw.to_string();
    let mut all_cols: Vec<String> = inv.columns_lower.iter().cloned().collect();
    all_cols.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for col in &all_cols {
        if !col.is_empty() {
            let dq = format!("\"{col}\"");
            let bt = format!("`{col}`");
            scrubbed = replace_case_insensitive(&scrubbed, &dq, "[undisclosed_field]");
            scrubbed = replace_case_insensitive(&scrubbed, &bt, "[undisclosed_field]");
        }
    }
    let mut idents: Vec<String> = inv
        .tables_lower
        .into_iter()
        .chain(
            inv.columns_lower
                .into_iter()
                .filter(|c| c.contains('_') || c.contains(' ')),
        )
        .collect();
    idents.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for ident in idents {
        if ident.len() >= 3 {
            let pat_quoted = format!("\"{ident}\"");
            scrubbed = replace_case_insensitive(&scrubbed, &pat_quoted, "[undisclosed_field]");
            scrubbed = replace_case_insensitive(&scrubbed, &ident, "[undisclosed_field]");
        }
    }
    scrubbed
}

fn replace_case_insensitive(haystack: &str, needle_lower: &str, replacement: &str) -> String {
    if needle_lower.is_empty() {
        return haystack.to_string();
    }
    let low = haystack.to_ascii_lowercase();
    if !low.contains(needle_lower) {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(rel) = low[cursor..].find(needle_lower) {
        let abs = cursor + rel;
        let end = abs + needle_lower.len();
        if haystack.is_char_boundary(abs) && haystack.is_char_boundary(end) {
            out.push_str(&haystack[cursor..abs]);
            out.push_str(replacement);
            cursor = end;
        } else {
            out.push_str(&haystack[cursor..]);
            return out;
        }
    }
    out.push_str(&haystack[cursor..]);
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
    if Parser::parse_sql(&GenericDialect {}, unfenced).is_ok_and(|stmts| !stmts.is_empty())
        || parse_normalized_probe_command(unfenced).is_ok_and(|cmd| cmd.is_some())
    {
        bail!(
            "rewritten utterance is a raw SQL statement rather than a natural user message: {trimmed:?}"
        );
    }

    let low = trimmed.to_ascii_lowercase();
    if node.blind_schema {
        let inv = world.identifier_inventory();
        for tbl in &inv.tables_lower {
            if low.contains(tbl) || references_sql_identifier(trimmed, tbl) {
                bail!(
                    "blind_schema utterance leaked raw SQL table identifier {tbl:?}: {trimmed:?}"
                );
            }
        }
        for col in &inv.columns_lower {
            let quoted_dq = format!("\"{col}\"");
            let quoted_bt = format!("`{col}`");
            let is_schema_specific = col.contains('_') || col.contains(' ');
            if low.contains(&quoted_dq)
                || low.contains(&quoted_bt)
                || (is_schema_specific && low.contains(col))
            {
                bail!(
                    "blind_schema utterance leaked raw SQL column identifier {col:?}: {trimmed:?}"
                );
            }
        }
    }

    Ok(())
}

fn build_rewrite_messages(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
) -> Vec<ChatMessage> {
    let lang_name = node.language.full_name();
    let (tone_slug, tone_desc) = tone_for_branch_slot(node.branch_slot);

    let system = "You rewrite canonical database benchmark task specifications into natural, \
        idiomatic human requests for evaluating a SQL agent.\n\
        STRICT RULES:\n\
        1. Return STRICT JSON ONLY: {\"utterance\": \"...\"}\n\
        2. Write natively in the requested target language and conversational tone.\n\
        3. Preserve 100% of exact filter values, IDs/handles, target numbers, sort order, \
           requested fields/aggregates, and safety conditions (e.g. 'only if unreferenced', \
           read-only inspection vs mutation).\n\
        4. Express the request as a natural human user message rather than emitting a raw SQL \
           statement or code block.";

    let history_block = if ancestor_prompts.is_empty() {
        "(Turn 0 — cold session start)".to_string()
    } else {
        ancestor_prompts
            .iter()
            .enumerate()
            .map(|(i, p)| format!("  Prior user turn {}: {:?}", i + 1, p))
            .collect::<Vec<_>>()
            .join("\n")
    };

    let user = if node.blind_schema {
        let scrubbed_intent = scrub_identifiers_for_blind_spec(world, &node.user_prompt);
        format!(
            "Target language: {lang_name} ({})\n\
             Conversational tone: {tone_slug} — {tone_desc}\n\
             Domain concept: {} (primary metric: {}, related record metric: {})\n\
             Task category: {} (stance: {}, expected outcome: {:?}, read_only_session: {})\n\
             BLIND SCHEMA MODE: Table and column names are undisclosed to the user! Do NOT invent \
             or mention any SQL table/column identifiers; describe the request purely in domain \
             concepts while keeping all literal IDs/handles/numbers intact.\n\
             Prior conversation turns:\n{history_block}\n\
             Semantic intent to express naturally:\n{scrubbed_intent}\n\n\
             Return JSON {{\"utterance\": \"...\"}}.",
            node.language.iso_code(),
            world.domain_concept,
            world.primary_metric_concept,
            world.child_metric_concept,
            node.task_kind.slug(),
            node.stance.as_str(),
            node.task_kind.expected_final_status(),
            node.read_only,
        )
    } else {
        let ref_sql = extract_reference_sql(node);
        format!(
            "Target language: {lang_name} ({})\n\
             Conversational tone: {tone_slug} — {tone_desc}\n\
             Domain: {} (`{}`)\n\
             Task category: {} (stance: {}, expected outcome: {:?}, read_only_session: {})\n\
             Prior conversation turns:\n{history_block}\n\
             Canonical task specification:\n{}\n\
             Ground-truth SQL semantics (for exact literal/field/aggregate fidelity — express as a \
             natural human user message rather than emitting a raw SQL statement):\n{:?}\n\n\
             Rewrite the canonical task specification into a natural human request in {lang_name}. \
             Return JSON {{\"utterance\": \"...\"}}.",
            node.language.iso_code(),
            world.domain_concept,
            world.primary_table,
            node.task_kind.slug(),
            node.stance.as_str(),
            node.task_kind.expected_final_status(),
            node.read_only,
            node.user_prompt,
            ref_sql,
        )
    };

    vec![
        ChatMessage::new("system", system),
        ChatMessage::new("user", user),
    ]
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
    let mut messages = build_rewrite_messages(world, node, ancestor_prompts);
    let schema = utterance_output_schema();
    let temperature = model_supports_custom_temperature(model_label).then_some(0.7);

    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..2 {
        let req = ChatCompletionRequest {
            model: model_label.to_string(),
            messages: messages.clone(),
            temperature,
            max_completion_tokens: DEFAULT_OPENAI_MAX_COMPLETION_TOKENS,
        };
        let raw = transport
            .complete_chat_with_schema(&req, Some(&schema))
            .with_context(|| {
                format!(
                    "luna_rewriter transport failed on node {} (attempt {})",
                    node.node_id,
                    attempt + 1
                )
            })?;
        match parse_utterance_json(&raw)
            .and_then(|utt| validate_rewritten_utterance(world, node, &utt).map(|()| utt))
        {
            Ok(valid) => return Ok(valid),
            Err(err) => {
                if attempt == 0 {
                    messages.push(ChatMessage::new("assistant", raw));
                    messages.push(ChatMessage::new(
                        "user",
                        format!(
                            "Your previous rewrite violated a validation check: {err}. \
                             Express the request as a natural human user message (not a raw SQL \
                             statement) with strict blind-schema compliance, returning ONLY \
                             {{\"utterance\": \"...\"}}."
                        ),
                    ));
                }
                last_err = Some(err);
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("luna_rewriter exhausted retry budget")))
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
    let tree_is_blind = updated.nodes.first().is_some_and(|n| n.blind_schema);

    for depth in 0..tree.max_depth.max(1) {
        let mut level_items: Vec<(usize, ScenarioBranchNode, Vec<String>)> = Vec::new();
        for (idx, node) in updated.nodes.iter().enumerate() {
            if node.depth != depth {
                continue;
            }
            if let Some(allowed) = allowed_nodes {
                if !allowed.contains(&node.node_id) {
                    continue;
                }
            }
            let lineage = updated.lineage_to(node.node_id);
            let ancestor_prompts: Vec<String> = lineage
                .iter()
                .take(lineage.len().saturating_sub(1))
                .map(|anc| anc.user_prompt.clone())
                .collect();
            let mut node_for_rewrite = node.clone();
            if tree_is_blind {
                node_for_rewrite.blind_schema = true;
            }
            level_items.push((idx, node_for_rewrite, ancestor_prompts));
        }
        if level_items.is_empty() {
            continue;
        }

        let rw = rewriter.clone();
        let w_ref = Arc::clone(&world);
        let rewritten_level: Vec<(usize, String, String)> = run_on_lab_runtime(async move {
            stream::iter(level_items)
                .map(|(vec_idx, node, ancestors)| {
                    let rw_slot = rw.clone();
                    let w_slot = Arc::clone(&w_ref);
                    async move {
                        tokio::task::spawn_blocking(move || {
                            let canonical = node.user_prompt.clone();
                            let mut transport = rw_slot.spawn_instance();
                            let natural = rewrite_single_scenario_node(
                                transport.as_mut(),
                                rw_slot.model_label(),
                                &w_slot,
                                &node,
                                &ancestors,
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
            let nid = updated.nodes[vec_idx].node_id;
            canonical_by_node.insert(nid, canonical);
            updated.nodes[vec_idx].user_prompt = natural;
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
                    t.mode.as_str(),
                    t.observation_ok,
                    t.observation_error,
                    t.payload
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
        pkt.task_kind,
        pkt.schema_traits,
        pkt.canonical_intent,
        pkt.user_prompt,
        pkt.expected_status,
        pkt.observed_status,
        pkt.reference_sql,
        pkt.abort_diagnostic,
        pkt.failure_reasons,
        turns_txt
    );

    let model = rewriter.model_label().to_string();
    let req = ChatCompletionRequest {
        temperature: model_supports_custom_temperature(&model).then_some(0.2),
        model,
        messages: vec![
            ChatMessage::new("system", system_prompt),
            ChatMessage::new("user", user_prompt),
        ],
        max_completion_tokens: DEFAULT_OPENAI_MAX_COMPLETION_TOKENS,
    };
    let mut transport = rewriter.spawn_instance();
    let raw = transport
        .complete_chat(&req)
        .context("scenario_tree Coroner transport call failed")?;
    parse_coroner_diagnosis_json(&raw)
}
