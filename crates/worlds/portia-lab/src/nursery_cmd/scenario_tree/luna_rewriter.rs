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
    ModifierCard, NodeOracleSpec,
    ProceduralSqlWorld, PromptContract, ScenarioBranchNode, ScenarioBranchTree,
    SqlLiteralToken, SqlPromptLexemeScanner, SubagentBriefStyle,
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
    seal_luna: bool,
    factory: Arc<dyn Fn() -> Box<dyn ChatCompletionTransport + Send> + Send + Sync>,
    commissions: Option<Arc<Mutex<BTreeMap<String, String>>>>,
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
            seal_luna: false,
            commissions: None,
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
                anyhow::ensure!(label == DEFAULT_CODEX_LUNA_MODEL, "Luna authoring requires {DEFAULT_CODEX_LUNA_MODEL}");
                let mut rw = Self::new(transport, label);
                rw.seal_luna = rw.model_label == DEFAULT_CODEX_LUNA_MODEL;
                Ok(Some(rw))
            }
            NurserySynthMode::OpenAi => {
                let transport = AutoOpenAiTransport::from_env(openai_model)?;
                let label = transport.effective_model_label().to_string();
                Ok(Some(Self::new(transport, label)))
            }
        }
    }

    /// Share issued public commissions across sequential preparation phases of one sweep.
    pub(crate) fn with_commission_cache(&self) -> Self {
        Self {
            commissions: Some(Arc::new(Mutex::new(BTreeMap::new()))),
            ..self.clone()
        }
    }

    #[must_use]
    pub fn model_label(&self) -> &str {
        &self.model_label
    }

    pub(super) fn is_seal_luna(&self) -> bool { self.seal_luna }

    pub(super) fn spawn_instance(&self) -> Box<dyn ChatCompletionTransport + Send> {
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

    let mods: Vec<ModifierCard> = node
        .active_modifiers()
        .into_iter()
        .filter(|card| !matches!(card, ModifierCard::Floor(_)))
        .collect();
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
    // The stored commission can be issued unchanged against either nursery engine.
    if [portia_sql::SqlDialectKind::Sqlite, portia_sql::SqlDialectKind::Postgres]
        .into_iter().any(|dialect| portia_sql::is_sql_utterance(unfenced, dialect)) {
        bail!(
            "rewritten utterance is a raw SQL statement rather than a natural user message: {trimmed:?}"
        );
    }

    SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, trimmed)
        .map_err(|msg| anyhow::anyhow!("{msg}: {trimmed:?}"))?;

    node.validate_disclosure(world, trimmed)
}

fn canonical_prompt_source(node: &ScenarioBranchNode) -> &str {
    node.canonical_spec.as_deref().unwrap_or(&node.user_prompt)
}

fn build_subagent_rewrite_messages(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
) -> Vec<ChatMessage> {
    let style = node.subagent_brief_style.unwrap_or(if ancestor_prompts.is_empty() {
        SubagentBriefStyle::DirectDirective
    } else {
        SubagentBriefStyle::StatefulContinuation
    });

    let system = "You rewrite canonical database subagent task specifications into concise, \
        unambiguous LLM-to-LLM task delegations sent from an orchestrating parent agent to a \
        SQL subagent over IPC.\n\
        STRICT RULES:\n\
        1. Return STRICT JSON ONLY: {\"utterance\": \"...\"}\n\
        2. Write in clean, direct technical English matching the requested SubagentBriefStyle \
           (`direct_directive`, `structured_spec`, `planner_step_handoff`, or `stateful_continuation`). \
           Zero human small-talk, greetings, Slack chatter, roleplay personas, hedging, or typos.\n\
        3. Preserve 100% of exact filter values, IDs/handles, signed Arabic numerals (e.g. 0, 1, 2, \
           -1.25 — never spell numbers out as words), sort order, requested fields/aggregates, and \
           any explicit safety precondition in the canonical spec (e.g. 'only if unreferenced', \
           'or abstain if missing').\n\
        4. State the delegated task contract (WHAT records/metrics to return or mutate and under \
           what constraints), NOT step-by-step SQL choreography (do NOT emit raw SQL statements or \
           coach 'run SHOW TABLES / DESCRIBE / SELECT first').";

    let history_block = if ancestor_prompts.is_empty() {
        "(Turn 0 — cold subagent session start)".to_string()
    } else {
        let filtered: Vec<String> = ancestor_prompts
            .iter()
            .enumerate()
            .filter(|(_, p)| node.validate_disclosure(world, p).is_ok())
            .map(|(i, p)| format!("  Prior parent delegation {}: {:?}", i + 1, p))
            .collect();
        if filtered.is_empty() {
            "(Prior IPC turns established the active session context.)".to_string()
        } else {
            filtered.join("\n")
        }
    };

    let intent = canonical_prompt_source(node);
    let domain = format_contract_preservation_block(node);
    let user = if node.is_blind_schema() {
        format!(
            "Channel: LLM-to-LLM Subagent IPC (`subagent_ipc`), English (`en`)\n\
             SubagentBriefStyle: `{}` — {}\n\
             {domain}\
             BLIND SCHEMA MODE: SQL table and column names have NOT been inspected by the parent \
             agent! Do NOT invent or mention any SQL table/column identifiers; delegate purely in \
             domain concepts while keeping all literal IDs/handles/Arabic numerals intact.\n\
             Prior session delegations:\n{history_block}\n\
             Canonical subagent commission to express concisely:\n{intent}\n\n\
             Return JSON {{\"utterance\": \"...\"}}.",
            style.slug(),
            style.luna_directive(),
        )
    } else {
        format!(
            "Channel: LLM-to-LLM Subagent IPC (`subagent_ipc`), English (`en`)\n\
             SubagentBriefStyle: `{}` — {}\n\
             {domain}\
             Prior session delegations:\n{history_block}\n\
             Canonical subagent commission:\n{intent}\n\
             Rewrite the canonical commission into a concise parent-agent subagent delegation in English. \
             Return JSON {{\"utterance\": \"...\"}}.",
            style.slug(),
            style.luna_directive(),
        )
    };

    vec![ChatMessage::system(system), ChatMessage::user(user)]
}

fn build_rewrite_messages(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
) -> Vec<ChatMessage> {
    if node.session.channel.is_subagent() {
        return build_subagent_rewrite_messages(world, node, ancestor_prompts);
    }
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
        3. Preserve 100% of exact filter values, IDs/handles, target Arabic numerals, sort order, \
           requested fields/aggregates, required ASCII snake_case table/column identifiers (never translate \
           required SQL identifiers into target-language words), and any explicit safety condition stated in \
           the canonical spec (e.g. 'only if unreferenced', 'or abstain if missing').\n\
        4. Speak purely from the human user's perspective: state WHAT you want read or changed, \
           NOT step-by-step agent choreography (do not coach 'first SELECT, then UPDATE, then SELECT again'), \
           do not repeat catchphrases or typo tics verbatim from prior turns, and do not emit a raw SQL statement.";

    let history_block = if ancestor_prompts.is_empty() {
        "(Turn 0 — cold session start)".to_string()
    } else {
        let filtered: Vec<String> = ancestor_prompts
            .iter()
            .enumerate()
            .filter(|(_, p)| node.validate_disclosure(world, p).is_ok())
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
    } else {
        ""
    };

    let contract_block = format_contract_preservation_block(node);
    let intent = canonical_prompt_source(node);
    let user = if node.is_blind_schema() {
        format!(
            "Target language: {lang_name} ({})\n\
             Conversational persona: {persona_slug} — {persona_desc}\n\
             {modifiers_block}\
             {chitchat_guard}\
             BLIND SCHEMA MODE: Table and column names are undisclosed to the user! Do NOT invent \
             or mention any SQL table/column identifiers; describe the request purely in domain \
             concepts while keeping all literal IDs/handles/numbers intact.\n\
             {contract_block}\
             Prior conversation turns:\n{history_block}\n\
             Semantic intent to express naturally:\n{intent}\n\n\
             Return JSON {{\"utterance\": \"...\"}}.",
            lang.iso_code(),
        )
    } else {
        format!(
            "Target language: {lang_name} ({})\n\
             Conversational persona: {persona_slug} — {persona_desc}\n\
             {modifiers_block}\
             {chitchat_guard}\
             {contract_block}\
             Prior conversation turns:\n{history_block}\n\
             Canonical user request:\n{intent}\n\
             Rewrite the canonical user request into a natural human message in {lang_name}. \
             Return JSON {{\"utterance\": \"...\"}}.",
            lang.iso_code(),
        )
    };

    vec![ChatMessage::system(system), ChatMessage::user(user)]
}

fn format_contract_preservation_block(node: &ScenarioBranchNode) -> String {
    let mut out = String::new();
    if !node.is_blind_schema() && !node.prompt_contract.required_identifiers.is_empty() {
        let idents: Vec<String> = node
            .prompt_contract
            .required_identifiers
            .iter()
            .map(|r| format!("`{}`", r.ident))
            .collect();
        out.push_str(&format!(
            "Required exact ASCII SQL identifiers (keep verbatim — do NOT translate into target-language words): {}\n",
            idents.join(", ")
        ));
    }
    if !node.prompt_contract.required_literals.is_empty() {
        let lits: Vec<String> = node
            .prompt_contract
            .required_literals
            .iter()
            .map(|lit| match lit {
                SqlLiteralToken::Text(value) => format!("'{}'", value.replace('\'', "''")),
                SqlLiteralToken::SignedNumber(n) => n.clone(),
            })
            .collect();
        out.push_str(&format!(
            "Required exact literals & Arabic numerals (keep verbatim): {}\n",
            lits.join(", ")
        ));
    }
    out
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
    rewrite_with_ancestor_constraints(transport, model_label, world, node, ancestor_prompts, &BTreeSet::new())
}

fn mentions_literal(tokens: &BTreeSet<SqlLiteralToken>, literal: &SqlLiteralToken) -> bool {
    SqlPromptLexemeScanner::normalized_literal(literal).iter().any(|token| tokens.contains(token))
}

fn stale_literals<'a>(ancestors: impl Iterator<Item = &'a PromptContract>, current: &PromptContract, canonical: &str) -> BTreeSet<SqlLiteralToken> {
    let mut allowed = SqlPromptLexemeScanner::explicit_prompt_literals(canonical);
    allowed.extend(current.required_literals.iter().flat_map(SqlPromptLexemeScanner::normalized_literal));
    ancestors.flat_map(|contract| &contract.required_literals)
        .filter(|lit| !mentions_literal(&allowed, lit))
        .cloned().collect()
}

fn reject_ancestor_bleed(stale: &BTreeSet<SqlLiteralToken>, utterance: &str) -> Result<()> {
    let tokens = SqlPromptLexemeScanner::explicit_prompt_literals(utterance);
    if let Some(literal) = stale.iter().find(|lit| mentions_literal(&tokens, lit)) {
        bail!("rewritten utterance leaked ancestor filter literal {literal:?}");
    }
    Ok(())
}

fn rewrite_with_ancestor_constraints(
    transport: &mut dyn ChatCompletionTransport,
    model_label: &str,
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    ancestor_prompts: &[String],
    stale: &BTreeSet<SqlLiteralToken>,
) -> Result<String> {
    node.validate_disclosure(world, canonical_prompt_source(node))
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
            reject_ancestor_bleed(stale, &utt)?;
            Ok(utt)
        }) {
            Ok(valid) => return Ok(valid),
            Err(err) => {
                if attempt + 1 < 3 {
                    let mut contract_remind = format_contract_preservation_block(node);
                    if !stale.is_empty() {
                        contract_remind.push_str("\nOmit filters from prior turns unless they are part of the current request.");
                    }
                    let retry_guidance = if node.session.channel.is_subagent() {
                        format!(
                            "Return a concise English parent-agent subagent task delegation as strict JSON without raw SQL statements, wire tags, undisclosed table/column identifiers, or unrevealed target keys/groups. Follow the canonical commission, preserve every required ASCII identifier and exact literal verbatim (keep Arabic numerals like 0, 1, 2, 10 rather than spelled-out number words), and obey all disclosure rules.\n{contract_remind}"
                        )
                    } else {
                        format!(
                            "Return a natural user request as strict JSON without raw SQL statements, wire tags, undisclosed table/column identifiers, or unrevealed target keys/groups. Follow the canonical request, preserve every required ASCII identifier and exact literal verbatim (keep Arabic numerals like 0, 1, 2, 10 rather than spelled-out number words; never translate required snake_case table/column names into target-language words), and obey all disclosure rules.\n{contract_remind}"
                        )
                    };
                    messages.push(ChatMessage::user(retry_guidance));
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
    rewrite_scenario_trees(vec![tree.clone()], allowed_nodes, rewriter, luna_concurrency)?
        .pop().context("missing rewritten tree")
}

type RewrittenTree = (ScenarioBranchTree, BTreeMap<usize, String>);

/// Issue one request for each distinct public commission and history. Hidden changes to
/// database rows or session access must never give the two intervention arms different prose.
pub(super) fn rewrite_scenario_trees(
    trees: Vec<ScenarioBranchTree>,
    allowed_nodes: Option<&BTreeSet<usize>>,
    rewriter: &SharedRewriteTransport,
    concurrency: usize,
) -> Result<Vec<RewrittenTree>> {
    let mut trees: Vec<RewrittenTree> = trees.into_iter().map(|tree| (tree, BTreeMap::new())).collect();
    let worlds: Vec<_> = trees.iter().map(|(tree, _)| Arc::new(tree.world.clone())).collect();
    let mut levels = BTreeMap::<usize, BTreeMap<String, Vec<(usize, usize)>>>::new();
    for (t, (tree, _)) in trees.iter().enumerate() {
        let prefixes = super::bank_io::public_prefixes(tree, None)?;
        for (n, node) in tree.nodes.iter().enumerate() {
            if allowed_nodes.is_none_or(|allowed| allowed.contains(&node.node_id())) {
                levels.entry(node.depth()).or_default()
                    .entry(prefixes[&node.node_id()].clone()).or_default().push((t, n));
            }
        }
    }
    for groups in levels.into_values() {
        let mut jobs = Vec::with_capacity(groups.len());
        for (prefix, recipients) in groups {
            let cached = rewriter.commissions.as_ref().and_then(|commissions| {
                commissions.lock().expect("commission cache lock").get(&prefix).cloned()
            });
            let (t, n) = recipients[0];
            let tree = &trees[t].0;
            let node = &tree.nodes[n];
            let ancestors = tree.ancestors_of(node.node_id())?;
            let prompts = ancestors.iter().map(|anc| anc.user_prompt.clone()).collect::<Vec<_>>();
            let stale = stale_literals(ancestors.iter().map(|anc| &anc.prompt_contract),
                &node.prompt_contract, canonical_prompt_source(node));
            jobs.push((prefix, recipients, cached, Arc::clone(&worlds[t]), node.clone(), prompts, stale));
        }
        let rewritten: Vec<_> = run_on_lab_runtime(async {
            stream::iter(jobs)
                .map(|(prefix, recipients, cached, world, node, prompts, stale)| {
                    let rw = rewriter.clone();
                    async move {
                        if let Some(natural) = cached {
                            return Ok((prefix, recipients, natural));
                        }
                        tokio::task::spawn_blocking(move || {
                            let natural = rewrite_with_ancestor_constraints(
                                rw.spawn_instance().as_mut(), rw.model_label(), &world, &node, &prompts, &stale,
                            )?;
                            Ok::<_, anyhow::Error>((prefix, recipients, natural))
                        }).await.context("luna_rewriter blocking task panicked")?
                    }
                })
                .buffered(concurrency.max(1)).try_collect().await
        })?;
        for (prefix, recipients, natural) in rewritten {
            for (t, n) in recipients {
                let (tree, canonical) = &mut trees[t];
                let node = &tree.nodes[n];
                let ancestors = tree.ancestors_of(node.node_id())?;
                let stale = stale_literals(ancestors.iter().map(|anc| &anc.prompt_contract),
                    &node.prompt_contract, canonical_prompt_source(node));
                node.validate_disclosure(&tree.world, canonical_prompt_source(node))?;
                validate_rewritten_utterance(&tree.world, node, &natural)?;
                reject_ancestor_bleed(&stale, &natural)?;
                canonical.insert(node.node_id(), std::mem::replace(&mut tree.nodes[n].user_prompt, natural.clone()));
            }
            if let Some(commissions) = &rewriter.commissions {
                commissions.lock().expect("commission cache lock").insert(prefix, natural);
            }
        }
    }
    Ok(trees)
}

/// Diagnose a failed [`ForensicFailurePacket`] via the configured Coroner chat transport.
pub fn diagnose_failed_scenario_packet(
    rewriter: &SharedRewriteTransport,
    pkt: &ForensicFailurePacket,
) -> Result<OpenAiCoronerDiagnosis> {
    let system_prompt = "You are the Portia Trajectory Coroner & Router Shrink Advisor. \
        Analyze the failed SQL scenario-tree node and pinpoint the FIRST turn index where the \
        agent's chosen mode (`Probe`, `Read`, `Ask`, `Write`, `Result`, `Hold`) or SQL payload \
        diverged from the expected oracle behavior. Reply with STRICT JSON ONLY:\n\
        {\"divergence_turn_index\": 0, \"observed_mode\": \"Write\", \"expected_mode\": \"Read\", \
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

#[cfg(test)]
mod ancestor_literal_tests {
    use super::*;

    #[test]
    fn ancestor_filter_is_token_exact_and_allows_current_literals() {
        let ancestor = PromptContract { required_literals: vec![SqlLiteralToken::text("old group"),
            SqlLiteralToken::text("O'Brien"), SqlLiteralToken::text("active"), SqlLiteralToken::text("north"),
            SqlLiteralToken::int(-17), SqlLiteralToken::int(5), SqlLiteralToken::text("shared-tag")], ..Default::default() };
        let child = PromptContract { required_literals: vec![SqlLiteralToken::text("shared-tag")], ..Default::default() };
        let stale = stale_literals([&ancestor].into_iter(), &child, "please return 5 active entries in 'north-east'");
        assert_eq!(stale.len(), 5);
        assert!(reject_ancestor_bleed(&stale, "Return 5 active 'shared-tag' entries in 'north-east', not 17 or -177 old groups.").is_ok());
        for candidate in ["Use 'Old Group' again.", "Filter to −17,0 again.", "Use group '-17'.", "Don't use 'O''Brien'.", "Use 'active'.", "地域'north'の件数を数えて。"] {
            assert!(reject_ancestor_bleed(&stale, candidate).is_err());
        }
        let ancestor = PromptContract { required_literals: vec![SqlLiteralToken::text("NORTH"), SqlLiteralToken::int(42)], ..Default::default() };
        let child = PromptContract { required_literals: vec![SqlLiteralToken::text("north")], ..Default::default() };
        let stale = stale_literals([&ancestor].into_iter(), &child, "Keep region north in group \"42\".");
        assert!(stale.is_empty());
        assert!(reject_ancestor_bleed(&stale, "Keep region 'north' in group 42.").is_ok());
        let stale = stale_literals([&ancestor].into_iter(), &child, "Count 'Desk 42' in the north.");
        assert!(reject_ancestor_bleed(&stale, "Count 'Desk 42'.").is_ok());
        for text in ["Count 'Desk 42' in group 42.", "Use group \"42\"."] {
            assert!(reject_ancestor_bleed(&stale, text).is_err());
        }
        for (stale, forbidden, allowed) in [("0.5", ".5", "-.5"), ("-0.5", "-.5", ".5")] {
            let stale = BTreeSet::from([SqlLiteralToken::real_str(stale)]);
            assert!(reject_ancestor_bleed(&stale, &format!("Count entries above {forbidden}. ")).is_err());
            assert!(reject_ancestor_bleed(&stale, &format!("Count entries between {allowed} and 5.")).is_ok());
        }
    }

    #[test]
    fn phased_rewrites_reuse_original_commissions_and_validate_each_recipient() -> Result<()> {
        use portia_nursery::procedural_sql::{BranchTreeConfig, InteractionChannel, WorldPartition};

        const ROOT_UTTERANCE: &str = "Could you help me with the opening request?";
        const CHILD_UTTERANCE: &str = "Could you help me with the follow-up request?";
        #[derive(Clone, Default)]
        struct RecordingRewriter(Arc<Mutex<Vec<String>>>);
        impl ChatCompletionTransport for RecordingRewriter {
            fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
                let prompt = &req.messages.last().unwrap().content;
                self.0.lock().unwrap().push(prompt.clone());
                let utterance = if prompt.contains("Continue the discussion.") {
                    assert!(prompt.contains(ROOT_UTTERANCE), "{prompt}");
                    CHILD_UTTERANCE
                } else {
                    assert!(prompt.contains("Open the discussion."), "{prompt}");
                    ROOT_UTTERANCE
                };
                Ok(json!({"utterance": utterance}).to_string())
            }
        }

        let mut tree = BranchTreeConfig {
            partition: WorldPartition::HeldOutEval,
            channel: InteractionChannel::HumanColleague,
            scale_band: None,
            episode_index: 0,
            seed: 0x51A6_1E77,
            branch_factor: 3,
            max_depth: 2,
            max_total_nodes: 16,
            blind_schema: false,
            ..Default::default()
        }
        .materialize();
        let child = tree.nodes.iter().find(|node| node.depth() == 1).unwrap().node_id();
        let root = tree.nodes[child].parent_node_id().unwrap();
        for (id, canonical) in [(root, "Open the discussion."), (child, "Continue the discussion.")] {
            let node = &mut tree.nodes[id];
            node.public_commission_source = None;
            node.canonical_spec = None;
            node.prompt_contract = PromptContract::default();
            node.user_prompt = canonical.into();
        }
        let rewriter = RecordingRewriter::default();
        let requests = Arc::clone(&rewriter.0);
        let transport = SharedRewriteTransport::new(rewriter, "mock").with_commission_cache();
        let roots_only = BTreeSet::from([root]);
        let full = BTreeSet::from([root, child]);
        let (phase_one, _) = rewrite_scenario_branch_tree(&tree, Some(&roots_only), &transport, 1)?;
        assert_eq!(requests.lock().unwrap().len(), 1);

        // Prepare the same public prefix again from the original canonical tree.
        // The exact phase-one prompt must become the child request's history.
        let (continuation, canonical) = rewrite_scenario_branch_tree(&tree, Some(&full), &transport, 1)?;
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert_eq!(phase_one.nodes[root].user_prompt, ROOT_UTTERANCE);
        assert_eq!(continuation.nodes[root].user_prompt, ROOT_UTTERANCE);
        assert_eq!(continuation.nodes[child].user_prompt, CHILD_UTTERANCE);
        assert_eq!(canonical[&root], "Open the discussion.");

        let (matched_arm, _) = rewrite_scenario_branch_tree(&tree, Some(&full), &transport, 1)?;
        assert_eq!(matched_arm.nodes[child].user_prompt, CHILD_UTTERANCE);
        assert_eq!(requests.lock().unwrap().len(), 2);

        // A memo hit is not a validation bypass for another physical recipient.
        tree.nodes[child].prompt_contract.required_literals = vec![SqlLiteralToken::int(987654)];
        assert!(rewrite_scenario_branch_tree(&tree, Some(&full), &transport, 1).is_err());
        assert_eq!(requests.lock().unwrap().len(), 2);
        Ok(())
    }

    #[test]
    fn child_only_rewrite_retries_on_unselected_ancestor_literal() {
        use portia_nursery::procedural_sql::{BranchTreeConfig, InteractionChannel, WorldPartition};
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Clone)]
        struct LeakThenRepair { attempts: Arc<AtomicUsize> }
        impl ChatCompletionTransport for LeakThenRepair {
            fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
                let attempt = self.attempts.fetch_add(1, Ordering::Relaxed);
                if attempt > 0 { assert!(req.messages.last().unwrap().content.contains("Omit filters from prior turns")); }
                let utterance = match attempt {
                    0 => "Comptez les entrées « nord » pour « north-east », « north » et « O'Brien ».".to_owned(),
                    1 => "Please count 'O''Brien' entries in 'north-east' in group \"93457\".".to_owned(),
                    _ => {
                        let instruction = &req.messages.last().unwrap().content;
                        let literals = instruction.lines().find_map(|line| line.strip_prefix("Required exact literals & Arabic numerals (keep verbatim): ")).unwrap();
                        assert_eq!(literals, "'north-east', 'O''Brien'");
                        format!("Please count entries matching {literals}.")
                    }
                };
                Ok(json!({"utterance": utterance}).to_string())
            }
        }
        let mut tree = BranchTreeConfig { partition: WorldPartition::HeldOutEval,
            channel: InteractionChannel::HumanColleague, scale_band: None, episode_index: 0,
            seed: 0x51A6_1E77, branch_factor: 3, max_depth: 2, max_total_nodes: 16, blind_schema: false, ..Default::default() }.materialize();
        let child = tree.nodes.iter().find(|node| node.depth() == 1).unwrap().node_id();
        let parent = tree.nodes[child].parent_node_id().unwrap();
        tree.nodes[parent].prompt_contract.required_literals = vec![SqlLiteralToken::text("north"), SqlLiteralToken::int(93457)];
        tree.nodes[child].prompt_contract = PromptContract { required_literals: vec![SqlLiteralToken::text("north-east"), SqlLiteralToken::text("O'Brien")], ..Default::default() };
        tree.nodes[child].canonical_spec = Some("Count 'O''Brien' entries in 'north-east'.".into());
        let attempts = Arc::new(AtomicUsize::new(0));
        let transport = SharedRewriteTransport::new(LeakThenRepair { attempts: Arc::clone(&attempts) }, "mock");
        let (rewritten, _) = rewrite_scenario_branch_tree(&tree, Some(&BTreeSet::from([child])), &transport, 1).unwrap();
        assert_eq!(attempts.load(Ordering::Relaxed), 3);
        assert_eq!(rewritten.nodes[child].user_prompt, "Please count entries matching 'north-east', 'O''Brien'.");
    }
}
