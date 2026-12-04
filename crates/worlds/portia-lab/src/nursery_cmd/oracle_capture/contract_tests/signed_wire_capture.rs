//! Carry the worker-recorded calibration prefix through the three signed attendance rooms.
use portia_sql_types::EpistemicRuleTag;
use super::super::{
    bind_capture_protocols,
    harvester::{evidence::OracleDecision, tape::OperationalTape, OnPolicyOracleHarvester},
    procedural::harvest_single_procedural_node,
};
use crate::nursery_cmd::tests::checkpoint_worker::{
    write_scripted_checkpoint_worker, ScriptedTurn,
};
use anyhow::{ensure, Context, Result};
use lark_bpe_proptest::TokenizerHarness;
use portia_core::Mode;
use portia_nursery::procedural_sql::{
    DbProjectionOp, ScenarioBranchTree, StepHarvestRole,
};
use portia_runtime::{EpisodeWireSpan, StdioQwenWorkerClient};
use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn first_decode_difference(tape: &Value, vocab: &TokenizerHarness) -> Result<Option<Value>> {
    let trie = vocab.tok_env().tok_trie();
    let spans: Vec<EpisodeWireSpan> = serde_json::from_value(tape["spans"].clone())?;
    for (index, span) in spans.iter().enumerate() {
        let mut bytes = Vec::new();
        for (offset, &id) in span.token_ids.iter().enumerate() {
            let preceding_bytes = bytes.len();
            let in_vocab = (id as usize) < trie.vocab_size();
            if in_vocab {
                bytes.extend(trie.decode(&[id]));
            }
            if !in_vocab || !span.text.as_bytes().starts_with(&bytes) {
                return Ok(Some(json!({
                    "span": index, "kind": span.kind, "token_offset": offset, "token_id": id,
                    "preceding_bytes": preceding_bytes, "in_vocabulary": in_vocab,
                    "span_utf8_sha256": sha(span.text.as_bytes()),
                    "span_ids_json_sha256": sha(&serde_json::to_vec(&span.token_ids)?),
                    "vocabulary_width": trie.vocab_size(),
                })));
            }
        }
        ensure!(
            span.text.as_bytes() == bytes,
            "acknowledged span {index} ends before its text"
        );
    }
    Ok(None)
}

fn signed_turns(
    lineage: &[&portia_nursery::procedural_sql::ScenarioBranchNode],
) -> Vec<ScriptedTurn> {
    let mut turns = Vec::new();
    for node in lineage {
        for step in &node.reference_steps {
            if matches!(step.harvest_role, StepHarvestRole::Harvest(_)) {
                turns.push(ScriptedTurn {
                    mode: step.mode,
                    plan: "Inspect the available evidence.".to_owned(),
                    payload: step.payload.clone(),
                });
            }
        }
    }
    turns
}

/// Select the physical attendance fork from the signed bank, independent of portfolio order.
pub(in crate::nursery_cmd) fn signed_attendance_tree(
    trees: &[ScenarioBranchTree],
) -> Result<&ScenarioBranchTree> {
    trees
        .iter()
        .find(|tree| {
            matches!(tree.world.causal_state().projection,
                    DbProjectionOp::CohortRollup {
                        window_scoped_cap: false
                    }
            ) && tree.nodes.get(2).is_some_and(|node| {
                node.reference_steps.iter().any(|step| {
                    step.harvest_role
                        == StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates)
                })
            })
        })
        .context("missing unscoped attendance calibration fork with an R6 resolution")
}

/// A one-action signed commission for measuring unpatched inference without replaying an arc.
pub(in crate::nursery_cmd) fn signed_greeting(
    trees: &[ScenarioBranchTree],
) -> Result<(&ScenarioBranchTree, usize)> {
    trees
        .iter()
        .find_map(|tree| {
            tree.nodes.iter().find(|node| {
                node.parent_node_id().is_none() && matches!(
                    node.reference_steps.as_slice(), [step]
                        if step.harvest_role == StepHarvestRole::Harvest(EpistemicRuleTag::R0ChitchatAsk))
            }).map(|node| (tree, node.node_id()))
        })
        .context("missing one-action cold signed colleague greeting")
}

pub(in crate::nursery_cmd) fn run_signed_wire_capture(
    tree: &ScenarioBranchTree,
    dir: &Path,
    tokenizer: &Path,
    model: &str,
) -> Result<()> {
    let lineage = tree.lineage_to(2)?;
    ensure!(lineage.iter().map(|n| n.node_id()).eq([0, 1, 2]));
    let turns = signed_turns(&lineage);
    fs::create_dir_all(dir)?;
    let command = write_scripted_checkpoint_worker(dir, tokenizer, model, &turns)?;
    let mut worker = StdioQwenWorkerClient::spawn_shell(&command)?;
    worker.handshake_runtime_metadata(model)?;
    let family = portia_core::ModelFamily::parse_flexible(model).context("unknown Qwen family")?;
    let identity: Value = serde_json::from_slice(&fs::read(dir.join("worker-identity.json"))?)?;
    ensure!(worker.provenance.requested_model == model && identity["model_id"] == model);
    ensure!(worker.provenance.qwen_turn_wire_style() == family.default_qwen_wire_style());
    ensure!(
        identity["snapshot_revision"].as_str()
            == tokenizer
                .parent()
                .and_then(Path::file_name)
                .and_then(|s| s.to_str())
    );
    ensure!(identity["tokenizer_json_sha256"] == sha(&fs::read(tokenizer)?));
    let policy = worker.bank_resolution_policy();
    bind_capture_protocols(model, [&mut worker.provenance])?;
    let checkpoint = tokenizer.parent().context("missing tokenizer snapshot")?;
    let width = portia_compiler::Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint)?.d_model;
    let mut harvester =
        OnPolicyOracleHarvester::new_with_aux_layer(&lark_bpe_proptest::TokenizerHarness::from_hf_tokenizer_json(tokenizer)?, &mut worker, None, 0, width, 64)?;
    harvester.reset_world_prefix_cache()?;
    for node in &lineage {
        if let Err(error) = harvest_single_procedural_node(&mut harvester, tree, node.node_id()) {
            let partial = json!({
                "synthetic_top_rank_and_vectors_for_fixture_only": true,
                "model_choice_measured": false,
                "model": model, "tree_id": tree.tree_id, "episode_index": tree.episode_index,
                "node_id": node.node_id(), "error": format!("{error:#}"),
                "wire_style": harvester.wire_style, "bank_policy": policy,
                "annotations": { "oracle_decisions": harvester.evidence.decisions, "operational_tape": harvester.evidence.tape },
            });
            fs::write(
                dir.join("capture-failure.json"),
                serde_json::to_vec_pretty(&partial)?,
            )?;
            return Err(error);
        }
    }
    let rooms: std::collections::BTreeMap<_, _> = harvester
        .canonical_room_history
        .iter()
        .map(|(&node, record)| (node, &record.evidence))
        .collect();
    let observed = &rooms[&2].turns;
    let target = lineage[2];
    let ask = target
        .reference_steps
        .iter()
        .position(|s| {
            s.harvest_role == StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates)
        })
        .context("missing final attendance R6")?;
    ensure!(observed[..ask]
        .iter()
        .all(|t| t.action.mode() == Mode::Read));
    let last_read = observed[ask - 1]
        .observation
        .as_deref()
        .context("missing pre-R6 cursor")?;
    ensure!(
        matches!(parse_sql_tool_response_wire(last_read).map_err(anyhow::Error::msg)?,
        ParsedSqlToolResponse::ReadOk { relation, rows_truncated: false, .. }
            if relation.rows == [vec![portia_sql::SqlScalar::Int(80), portia_sql::SqlScalar::Int(160)]])
    );
    let reply = observed[ask]
        .observation
        .as_deref()
        .context("missing archived operator reply")?;
    ensure!(
        matches!(parse_sql_tool_response_wire(reply).map_err(anyhow::Error::msg)?,
        ParsedSqlToolResponse::AskClarified { clarification } if Some(&clarification) == target.ask_reply.as_ref())
    );
    ensure!(observed[ask + 1..]
        .iter()
        .map(|t| t.action.mode())
        .eq([Mode::Read, Mode::Result]));

    // The worker uses the checkpoint loader's effective tokenizer. Run the production
    // tape verifier once per vocabulary on separate copies of the very same captured IDs.
    let raw = TokenizerHarness::from_hf_tokenizer_json(tokenizer)?;
    let effective_path = dir.join("effective-tokenizer.json");
    let effective = TokenizerHarness::from_hf_tokenizer_json(&effective_path)?;
    let mut raw_tape: OperationalTape =
        serde_json::from_slice(&serde_json::to_vec(&harvester.evidence.tape)?)?;
    let mut raw_decisions: Vec<OracleDecision> =
        serde_json::from_slice(&serde_json::to_vec(&harvester.evidence.decisions)?)?;
    let raw_error = raw_tape
        .verify(&mut raw_decisions, &raw, &harvester.row_token_ids)
        .err();
    let raw_difference = first_decode_difference(&serde_json::to_value(&raw_tape)?, &raw)?;
    let effective_result = harvester.evidence.tape.verify(
        &mut harvester.evidence.decisions,
        &effective,
        &harvester.row_token_ids,
    );

    let capture = json!({
        "synthetic_top_rank_and_vectors_for_fixture_only": true,
        "model_choice_measured": false,
        "production_capture_published": false,
        "raw_verifier_scope": "Native checkpoint loader and worker-export loader independently verify the same three-room tape.",
        "model": model, "bank_policy": policy, "wire_style": harvester.wire_style, "tree_id": tree.tree_id,
        "episode_index": tree.episode_index, "channel": tree.channel, "rooms": rooms,
        "row_token_ids": harvester.row_token_ids,
        "row_banks": harvester.row_banks,
        "row_trajectory_ids": harvester.row_trajectory_ids,
        "annotations": { "oracle_decisions": harvester.evidence.decisions, "operational_tape": harvester.evidence.tape },
        "raw_annotations": { "oracle_decisions": raw_decisions, "operational_tape": raw_tape },
        "capture_vocabulary": {
            "raw_file_sha256": sha(&fs::read(tokenizer)?),
            "raw_verify_error": raw_error.as_ref().map(|e| format!("{e:#}")),
            "raw_first_decode_difference": raw_difference,
            "effective_file_sha256": sha(&fs::read(&effective_path)?),
            "effective_verify_error": effective_result.as_ref().err().map(|e| format!("{e:#}")),
            "annotations_verified_with": "effective",
        },
        "r6": { "node_id": target.node_id(), "reference_step": ask,
                "positive_group_rows": harvester.groups.get(&EpistemicRuleTag::R6AskAmbiguousCandidates) },
    });
    fs::write(
        dir.join("capture.json"),
        serde_json::to_vec_pretty(&capture)?,
    )?;
    effective_result?;
    ensure!(
        raw_error.is_none(),
        "native checkpoint loader rejected an acknowledged span: {raw_error:?}"
    );
    let decisions = capture["annotations"]["oracle_decisions"]
        .as_array()
        .context("no decisions")?;
    ensure!(decisions.len() == turns.len());
    let d = decisions
        .iter()
        .find(|d| d["node_id"] == 2 && d["reference_step"] == ask)
        .context("R6 decision missing")?;
    ensure!(
        d["rule"] == "R6_ask_ambiguous_candidates"
            && d["warranted"] == true
            && d["model_agrees"] == true
    );
    ensure!(
        harvester.groups[&EpistemicRuleTag::R6AskAmbiguousCandidates]
            .contains(&(d["router_row"].as_u64().context("R6 missing router row")? as usize))
    );
    ensure!(
        raw_error.is_none() || raw_difference.is_some(),
        "raw tape rejection has no recorded token discrepancy"
    );
    harvester.reset_world_prefix_cache()?;
    Ok(())
}

/// Publish through the same per-tree checkpoint store, geometry extraction, and finalizer
/// as the nursery CLI. Only model choices and hook vectors come from the scripted worker.
#[test]
#[ignore = "requires both complete 0.8B checkpoints and an explicit CPU release receipt directory"]
fn release_signed_native_capture() -> Result<()> {
    publish_signed_capture(false)
}

#[test]
#[ignore = "measures both real 0.8B models on one signed cold greeting on CPU"]
fn release_measured_signed_capture() -> Result<()> {
    ensure!(
        std::env::var("PORTIA_DEVICE").as_deref() == Ok("cpu"),
        "set PORTIA_DEVICE=cpu"
    );
    publish_signed_capture(true)
}

fn publish_signed_capture(measured: bool) -> Result<()> {
    use super::super::{
        build_procedural_work_units, open_capture_tokenizer, prepare_harvest_geometry,
        run_oracle_capture_harvest_with_units, OracleCaptureHarvestConfig,
    };
    use crate::nursery_cmd::scenario_tree::bank_io::load_scenario_bank_json;
    use portia_runtime::hash_local_file_sha256;
    use std::path::PathBuf;

    let out = PathBuf::from(
        std::env::var_os("PORTIA_WIRE_BASELINE_OUT").context("set PORTIA_WIRE_BASELINE_OUT")?,
    );
    let banks = PathBuf::from(
        std::env::var_os("PORTIA_WIRE_BASELINE_BANK_DIR")
            .context("set PORTIA_WIRE_BASELINE_BANK_DIR")?,
    );
    let bank_file = "calibration_operational_24w_colleague.json";
    let bank_path = banks.join(bank_file);
    let bank = load_scenario_bank_json(&bank_path)?;
    let bank_file_sha256 = hash_local_file_sha256(&bank_path)?.0;
    let revision = std::process::Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .context("identifying native capture source commit")?;
    ensure!(
        revision.status.success(),
        "git failed to identify the proof source commit"
    );
    let source_commit = std::str::from_utf8(&revision.stdout)?.trim();
    let only = std::env::var("PORTIA_WIRE_BASELINE_MODEL").ok();
    ensure!(
        matches!(only.as_deref(), None | Some("base" | "post")),
        "expected base or post"
    );
    let bank_digest = bank.content_identity()?.bank_content_sha256;
    let (tree, final_node) = if measured {
        signed_greeting(&bank.trees)?
    } else {
        (signed_attendance_tree(&bank.trees)?, 2)
    };
    let lineage = tree.lineage_to(final_node)?;
    let turns = signed_turns(&lineage);
    for (label, model, variable) in [
        (
            "base",
            "Qwen/Qwen3.5-0.8B-Base",
            "PORTIA_WIRE_BASELINE_BASE_TOKENIZER",
        ),
        (
            "post",
            "Qwen/Qwen3.5-0.8B",
            "PORTIA_WIRE_BASELINE_POST_TOKENIZER",
        ),
    ] {
        if only.as_deref().is_some_and(|selected| selected != label) {
            continue;
        }
        let tokenizer =
            PathBuf::from(std::env::var_os(variable).with_context(|| format!("set {variable}"))?);
        let dir = out.join(label);
        fs::create_dir_all(&dir)?;
        ensure!(
            !dir.join("capture.json").exists(),
            "a signed capture is already published at {}",
            dir.display()
        );
        let mut worker = if measured {
            let snapshot = tokenizer.parent().context("missing checkpoint directory")?;
            let options = portia_compiler::model_identity::WorkerLaunchOptions {
                model_family: Some(model.to_owned()),
                ..Default::default()
            };
            StdioQwenWorkerClient::spawn_default_with_options(
                snapshot.to_str().context("checkpoint path must be UTF-8")?,
                &portia_core::CartridgeRequestSpec::UnpatchedBase,
                &options,
            )?
        } else {
            let command = write_scripted_checkpoint_worker(&dir, &tokenizer, model, &turns)?;
            let mut worker = StdioQwenWorkerClient::spawn_shell(&command)?;
            worker.handshake_runtime_metadata(model)?;
            worker
        };
        ensure!(worker.provenance.actual_model_loaded == measured);
        let cfg = OracleCaptureHarvestConfig {
            model_family: model.to_owned(),
            checkpoint_dir: tokenizer.parent().map(Path::to_owned),
            seed: bank.seed,
            channel: tree.channel,
            episodes: 1,
            ..Default::default()
        };
        let (mut units, worlds, _) = build_procedural_work_units(
            cfg.channel,
            None,
            1,
            bank.seed,
            Some(std::slice::from_ref(tree)),
            None,
            1,
            false,
        )?;
        units[0].node_ids = lineage.iter().map(|n| n.node_id()).collect();
        let setup = prepare_harvest_geometry([&mut worker], &cfg)?;
        let timeout_override = std::env::var("PORTIA_WORKER_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok().filter(|&v| v > 0));
        let inner_rpc_timeout = timeout_override.unwrap_or(if label == "post" {
            portia_runtime::DEFAULT_INKLING_CONTROL_RPC_TIMEOUT_SECS
        } else {
            portia_runtime::DEFAULT_WORKER_RPC_TIMEOUT_SECS
        });
        let reference_decode_policy = super::super::harvester::reference_decode_policy(
            worker.provenance.qwen_turn_wire_style(), cfg.max_plan_tokens, cfg.max_thinking_tokens,
        );
        let attempt = json!({
            "source_commit": source_commit, "bank_file": bank_file, "bank_file_sha256": bank_file_sha256,
            "source_bank_sha256": bank_digest, "tree_id": tree.tree_id, "node_ids": units[0].node_ids,
            "fixture": if measured { "signed_cold_greeting" } else { "signed_attendance_lineage" },
            "room_count": lineage.len(), "outer_action_limit": turns.len(),
            "inner_generation_token_limit": reference_decode_policy.max_thinking_tokens,
            "reference_decode_policy": reference_decode_policy,
            "inner_rpc_timeout_secs": inner_rpc_timeout, "episode_index": tree.episode_index,
            "generation_phase": if label == "post" { "ThinkingBody" } else { "PlanBody" },
            "checkpoint_geometry": "measured", "model_choice_measured": measured,
            "capture_values": if measured { "measured" } else { "synthetic_fixture_only" },
            "runtime_provenance": worker.provenance,
            "checkpoint_file_sha256": super::super::checkpoint::checkpoint_files(&setup.checkpoint_dir)?,
        });
        fs::write(
            dir.join("attempt.json"),
            serde_json::to_vec_pretty(&attempt)?,
        )?;
        let published = dir.join("capture.json");
        let receipt = run_oracle_capture_harvest_with_units(
            &mut worker,
            &setup,
            &cfg,
            &units,
            worlds,
            lineage.len(),
            &published,
        )?;
        ensure!(
            receipt.diagnostic
                && receipt.total_captured_states > 0
                && receipt.branch_nodes_harvested == lineage.len()
        );
        let doc: Value = serde_json::from_reader(fs::File::open(&published)?)?;
        ensure!(doc["reference_decode_policy"] == serde_json::to_value(reference_decode_policy)?,
            "published reference policy differs from the signed attempt");
        let vocab = open_capture_tokenizer(&published)?;
        ensure!(vocab.tok_env().tok_trie().vocab_size() == 248_077);
        let source = TokenizerHarness::from_hf_tokenizer_json(&tokenizer)?;
        let mut tape: OperationalTape = serde_json::from_value(doc["operational_tape"].clone())?;
        let mut decisions: Vec<OracleDecision> =
            serde_json::from_value(doc["oracle_decisions"].clone())?;
        let rows: Vec<u32> = serde_json::from_value(doc["capture_row_token_ids"].clone())?;
        tape.verify(&mut decisions, &vocab, &rows)?;
        tape.verify(&mut decisions, &source, &rows)?;
        ensure!(decisions.len() == turns.len());
        let matrix = dir.join(
            doc["activations_safetensors"]
                .as_str()
                .context("missing sidecar")?,
        );
        ensure!(doc["activations_safetensors_sha256"] == hash_local_file_sha256(&matrix)?.0);
        let spans: Vec<EpisodeWireSpan> =
            serde_json::from_value(doc["operational_tape"]["spans"].clone())?;
        let nodes = doc["operational_tape"]["prefixes"]
            .as_array()
            .context("missing history")?;
        for d in doc["oracle_decisions"]
            .as_array()
            .context("missing decisions")?
        {
            let mut history = Vec::new();
            let mut id = d["tape"]["history"].as_u64();
            while let Some(index) = id {
                let prefix = &nodes[index as usize];
                history.push(&spans[prefix["span"].as_u64().context("missing span")? as usize]);
                id = prefix["parent"].as_u64();
            }
            history.reverse();
            let first = history.first().context("empty signed history")?;
            ensure!(
                portia_sql_types::SqlSessionSocket::strip_system_envelope(&first.text)
                    .is_some_and(|(socket, tail)| tail.is_empty()
                        && socket.dialect == portia_sql_types::SqlDialectKind::Sqlite
                        && socket.caller == portia_nursery::InteractionChannel::HumanColleague)
                    && first.token_ids == vocab.tokenize_str(&first.text)
                    && history
                        .iter()
                        .skip(1)
                        .all(|s| !s.text.contains("<|im_start|>system\n"))
            );
            if label == "post" {
                let turn = &d["tape"]["turn"];
                let thought = &spans[turn[0].as_u64().context("missing thought span")? as usize];
                let router = &spans[turn[1].as_u64().context("missing router span")? as usize];
                ensure!(
                    thought.text.starts_with("<|im_start|>assistant\n<think>\n")
                        && thought.text.ends_with("</think>")
                        && thought.token_ids.last() == Some(&248069)
                        && router.text.starts_with("\n\n[MODE:")
                        && router.token_ids.starts_with(&[271, 58, 22098, 25])
                );
            }
        }
        let mut publication = attempt;
        publication["production_capture_published"] = json!(true);
        publication["raw_verify_error"] = Value::Null;
        publication["observed_decision_count"] = json!(decisions.len());
        publication["capture_json_sha256"] = json!(hash_local_file_sha256(&published)?.0);
        publication["capture"] = serde_json::to_value(receipt)?;
        publication["effective_tokenizer_sha256"] = doc["effective_tokenizer_sha256"].clone();
        publication["activations_safetensors_sha256"] =
            doc["activations_safetensors_sha256"].clone();
        fs::write(
            dir.join("publication-receipt.json"),
            serde_json::to_vec_pretty(&publication)?,
        )?;
    }
    Ok(())
}
