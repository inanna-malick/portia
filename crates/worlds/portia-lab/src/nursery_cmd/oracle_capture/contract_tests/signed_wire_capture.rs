//! Carry the worker-recorded calibration prefix through the three signed attendance rooms.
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
use portia_core::{EpistemicRuleTag, Mode};
use portia_nursery::procedural_sql::{PublicRoomEvidence, ScenarioBranchTree, StepHarvestRole};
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

pub(in crate::nursery_cmd) fn run_signed_wire_capture(
    tree: &ScenarioBranchTree,
    dir: &Path,
    tokenizer: &Path,
    model: &str,
) -> Result<()> {
    ensure!(tree.episode_index == 42, "expected calibration episode 42");
    let lineage = tree.lineage_to(2)?;
    ensure!(lineage.iter().map(|n| n.node_id()).eq([0, 1, 2]));
    let mut turns = Vec::new();
    for node in &lineage {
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
    let mut harvester = OnPolicyOracleHarvester::new_with_aux_layer(&mut worker, None, 0, 1, 64);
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
    let PublicRoomEvidence::Room {
        turns: observed, ..
    } = rooms[&2]
    else {
        anyhow::bail!("attendance room has no paired action/reply evidence")
    };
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
        "raw_verifier_scope": "Default harvest finalizer OperationalTape::verify on the raw checkpoint tokenizer.json, applied here to the three-room fixture.",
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
