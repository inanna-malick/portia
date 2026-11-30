//! Exercise both entry points to a real SQLite dispatch observation with the checkpoint BPE.
use super::fixture::write_checkpoint_tokenized_worker;
use crate::nursery_cmd::oracle_capture::run_oracle_capture_harvest_with_factory;
use crate::nursery_cmd::OracleCaptureHarvestConfig;
use lark_bpe_proptest::TokenizerHarness;
use portia_compiler::cartridge_compile::{
    compile_cartridge_with_plan_validator, CompileSessionMutability, TargetReadoutPolicy,
};
use portia_core::{ObservationWireChunk, RouteTag};
use portia_nursery::{
    procedural_sql::{
        tree::{calibration_observation_pair, try_operational_tree}, OperationalDisturbances,
        ProceduralSqlWorld, ScenarioBranchTree, StepHarvestRole,
    },
    InteractionChannel,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, StdioQwenWorkerClient};
use serde_json::Value;
use std::{collections::BTreeSet, fs, num::NonZeroU16, path::Path};

fn assert_receipted_fork(tokenizer: &TokenizerHarness, fork: &Value, arms: &Value) {
    let tapes: [Vec<EpisodeWireSpan>; 2] = std::array::from_fn(|arm| {
        serde_json::from_value(arms[arm]["history_spans"].clone()).unwrap()
    });
    let span = fork["first_differing_span"].as_u64().unwrap() as usize;
    assert_eq!(tapes[0].len(), span + 1);
    assert_eq!(tapes[1].len(), span + 1);
    let trie = tokenizer.tok_env().tok_trie();
    let mut offset = 0;
    for (index, (left, right)) in tapes[0].iter().zip(&tapes[1]).enumerate() {
        assert_eq!(left.resolved_bank, right.resolved_bank);
        assert_eq!(left.requested_bank, right.requested_bank);
        assert_eq!(left.producer_bank, right.producer_bank);
        assert_eq!(left.pen, right.pen);
        for wire in [left, right] {
            assert!(!wire.token_ids.is_empty());
            assert_eq!(trie.decode(&wire.token_ids), wire.text.as_bytes());
        }
        if index < span {
            assert_eq!(left.text, right.text);
            assert_eq!(left.token_ids, right.token_ids);
            offset += left.token_ids.len();
        }
    }
    let [left, right] = tapes.each_ref().map(|tape| &tape[span]);
    for observation in [left, right] {
        assert!(matches!(
            observation.kind,
            EpisodeSpanKind::ToolObservation {
                route: RouteTag::ToDatabase,
                ..
            }
        ));
    }
    assert_ne!(
        ObservationWireChunk::extract_tool_response_body(&left.text).unwrap(),
        ObservationWireChunk::extract_tool_response_body(&right.text).unwrap(),
    );
    let first = left
        .token_ids
        .iter()
        .zip(&right.token_ids)
        .position(|(a, b)| a != b)
        .unwrap();
    assert_eq!(fork["token_in_span"], first);
    assert_eq!(fork["first_differing_token"], offset + first);
    assert_ne!(arms[0]["warrant"], arms[1]["warrant"]);
    assert_eq!(arms[0]["sql"], arms[1]["sql"]);
    let target: String = tapes[0][span - 4..span]
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert!(target.contains(arms[0]["sql"].as_str().unwrap()));
}

fn assert_capture(
    checkpoint_tokenizer: &TokenizerHarness,
    path: &Path,
    trees: &[ScenarioBranchTree; 2],
) {
    let capture: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(capture["status"], "diagnostic_activations");
    let sidecar = path
        .parent()
        .unwrap()
        .join(capture["activations_safetensors"].as_str().unwrap());
    let matrices = portia_compiler::read_activation_sidecar(&sidecar).unwrap();
    assert_eq!(capture["capture_scope"]["independent_worlds"], 1);
    assert!(capture["capture_scope"]["reasons"].as_array().unwrap().iter().any(|s|
        s.as_str().unwrap().contains("SchemaDisclosure")));
    let pairs = &capture["sibling_pairs"];
    assert_eq!(pairs["family_coverage"]["dispatch_observed_miss"]["verified"], 2);
    assert_eq!(pairs["family_coverage"]["schema_disclosure"]["verified"], 0);
    let records = pairs["records"].as_array().unwrap();
    assert_eq!(
        records.len(),
        2,
        "attempted {}, unmatched {}",
        pairs["attempted_pairs"],
        pairs["unmatched_families"]
    );
    assert_eq!(pairs["world_ids"].as_array().unwrap().len(), records.len());
    assert_eq!(
        pairs["router_rows"].as_array().unwrap().len(),
        records.len()
    );
    let labels = capture["oracle_decisions"].as_array().unwrap();
    let mut entries = BTreeSet::new();
    for (index, pair) in records.iter().enumerate() {
        let arms = &pair["original_arms"];
        assert_receipted_fork(checkpoint_tokenizer, pair, arms);
        assert_ne!(pair["trajectories"][0], pair["trajectories"][1]);
        let entry = arms[0]["entry"].as_str().unwrap();
        entries.insert(entry);
        assert_eq!(arms[0]["entry"], arms[1]["entry"]);
        assert_ne!(arms[0]["episode_index"], arms[1]["episode_index"]);
        assert_eq!(arms[0]["node_id"], if entry == "warm" { 1 } else { 3 });
        let shrunk = &pair["shrunk"];
        assert_receipted_fork(checkpoint_tokenizer, &shrunk["fork"], &shrunk["arms"]);
        assert_eq!(
            shrunk["arms"][0]["state"]["operational_rows"],
            shrunk["arms"][1]["state"]["operational_rows"]
        );
        assert!(
            shrunk["arms"][0]["state"]["operational_rows"]
                .as_u64()
                .unwrap()
                < shrunk["original_operational_rows"].as_u64().unwrap()
        );
        eprintln!(
            "dispatch {}, {entry}, reference SQL step {}, first different token {}, physical rows {} -> [{}, {}]",
            shrunk["channel"], arms[0]["target_sql_step"], pair["first_differing_token"],
            shrunk["original_physical_rows"], shrunk["arms"][0]["physical_rows"], shrunk["arms"][1]["physical_rows"]
        );
        let mut agreements = BTreeSet::new();
        for (arm, sign) in ["pos", "neg"].into_iter().enumerate() {
            let row = pairs["router_rows"][index][arm].as_u64().unwrap() as usize;
            let decision = labels
                .iter()
                .find(|label| label["router_row"] == row)
                .unwrap();
            let world = &pairs["world_ids"][index];
            assert_eq!(decision["world_id"], *world);
            assert_eq!(shrunk["world_id"], *world);
            assert_eq!(shrunk["episode_indices"][arm], arms[arm]["episode_index"]);
            assert_eq!(arms[arm]["world_id"], *world);
            let tree = trees
                .iter()
                .find(|t| arms[arm]["episode_index"] == t.episode_index)
                .unwrap();
            let original_count = tree.world.operational_physical_rows().unwrap();
            let minimized = ProceduralSqlWorld::try_from_causal(
                tree.world.partition(),
                tree.world.seed(),
                serde_json::from_value(shrunk["arms"][arm]["state"].clone()).unwrap(),
            )
            .unwrap();
            let smaller_count = minimized.operational_physical_rows().unwrap();
            assert_eq!(shrunk["original_physical_rows"][arm], original_count);
            assert_eq!(shrunk["arms"][arm]["physical_rows"], smaller_count);
            assert!(smaller_count < original_count);
            let reduced = &shrunk["arms"][arm];
            assert!(minimized.causal_state().unwrap().disturbances.is_empty());
            assert_eq!(shrunk["original_sizes"][arm]["physical_rows"], original_count);
            for (axis, metric) in [
                ("nullable_facet", "nullable_columns"),
                ("linked_history", "foreign_keys"),
            ] {
                assert_eq!(shrunk["original_disturbances"][axis], true);
                let restored = reduced["restorations"][axis][metric].as_u64().unwrap();
                assert!(restored > reduced[metric].as_u64().unwrap());
            }
            assert!(reduced["restorations"]["row_budget"]["physical_rows"].as_u64().unwrap()
                > smaller_count as u64);
            if entry == "cold" {
                eprintln!("dispatch {}, {entry}, arm {arm}, original {}, reduced rows={} nullable={} foreign_keys={}, restorations {}",
                    shrunk["channel"], shrunk["original_sizes"][arm],
                    reduced["physical_rows"], reduced["nullable_columns"], reduced["foreign_keys"], reduced["restorations"]);
            }
            let prompts: String = tree
                .lineage_to(arms[arm]["node_id"].as_u64().unwrap() as usize)
                .unwrap()
                .iter()
                .map(|node| portia_runtime::format_user_prompt_envelope(&node.user_prompt))
                .collect();
            for recording in [&arms[arm], &shrunk["arms"][arm]] {
                let tape: Vec<EpisodeWireSpan> =
                    serde_json::from_value(recording["history_spans"].clone()).unwrap();
                let displayed: String = tape
                    .iter()
                    .filter(|span| matches!(span.kind, EpisodeSpanKind::UserPromptSegment { .. }))
                    .map(|span| span.text.as_str())
                    .collect();
                assert_eq!(displayed, prompts);
            }
            assert_eq!(capture["row_trajectory_ids"][row], *world);
            assert_eq!(decision["entry"], entry);
            assert_eq!(decision["trajectory_id"], pair["trajectories"][arm]);
            assert_eq!(decision["trajectory_id"], arms[arm]["trajectory_id"]);
            assert_eq!(decision["rule"], arms[arm]["rule"]);
            assert_eq!(decision["warranted"], true);
            assert_eq!(decision["raw_top_token_ids"][0], 18104);
            let agrees = decision["model_agrees"].as_bool().unwrap();
            assert_eq!(agrees, arms[arm]["warrant"][0] == "Read");
            assert_eq!(shrunk["arms"][arm]["original_failure_reproduced"], !agrees);
            agreements.insert(agrees);
            let lanes = &matrices[&format!("sibling_pairs.post_{sign}_mean.22")];
            assert_eq!(lanes.len(), records.len());
            assert_eq!(lanes[index], matrices["activations.22"][row]);
        }
        assert_eq!(agreements, BTreeSet::from([false, true]));
    }
    assert_eq!(entries, BTreeSet::from(["cold", "warm"]));
    let err = compile_cartridge_with_plan_validator(
        path,
        CompileSessionMutability::ReadWrite,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &path.with_extension("cartridge.json"),
        portia_sql::recipes::validate_sql_plan,
    )
    .expect_err("a targeted dispatch capture cannot compile as a complete production cartridge");
    assert!(
        err.to_string()
            .contains("targeted diagnostic capture lacks"),
        "{err}"
    );
}

#[test]
fn operational_capture_verifies_warm_and_cold_dispatch_forks_through_checkpoint_bpe() {
    let Some(snapshot) = portia_compiler::find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") else {
        eprintln!(
            "Skipping dispatch checkpoint BPE replay because the tokenizer is unavailable offline."
        );
        return;
    };
    let tokenizer_path = snapshot.join("tokenizer.json");
    if !tokenizer_path.is_file() {
        eprintln!(
            "Skipping dispatch checkpoint BPE replay because {} is missing.",
            tokenizer_path.display()
        );
        return;
    }
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&tokenizer_path).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let checkpoint = temp.path().join("checkpoint");
    let worker = write_checkpoint_tokenized_worker(
        &checkpoint,
        &tokenizer_path,
        tokenizer.tok_env().tok_trie().vocab_size(),
    );
    let seed = 5851;
    for (channel, slug) in [
        (InteractionChannel::HumanColleague, "human"),
        (InteractionChannel::SubagentIpc, "ipc"),
    ] {
        let mut trees =
            calibration_observation_pair(channel, seed, 0, NonZeroU16::new(150).unwrap()).unwrap();
        // A persisted rewrite changes the displayed utterance while the canonical intent
        // and teacher actions still describe the seed. Use a distinct surface for each entry.
        for tree in &mut trees {
            // Select both independent disturbances explicitly so this test remains stable
            // as the ordinary training portfolio changes its sampled mix.
            let mut state = *tree.world.causal_state().unwrap();
            state.disturbances = OperationalDisturbances { nullable_facet: true, linked_history: true, ..Default::default() };
            let world = ProceduralSqlWorld::try_from_causal(tree.world.partition(), seed, state).unwrap();
            *tree = try_operational_tree(world, channel, tree.episode_index).unwrap();
            tree.nodes.retain(|node| node.scenario.as_ref().is_some_and(|s| s.calibration_exercise.is_none()));
            tree.validate_topology().unwrap();
            for node in &mut tree.nodes {
                let preface = match node.node_id() {
                    0 => "Before I finish my handover",
                    1 => "Following up on that roster",
                    3 => "I just took over the desk",
                    _ => "One more thing",
                };
                node.user_prompt = format!("{preface}. {}", node.user_prompt);
            }
        }
        let mut previous = None;
        for jobs in [1, 2] {
            let dir = temp.path().join(slug).join(jobs.to_string());
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("capture.json");
            let config = OracleCaptureHarvestConfig {
                episodes: trees.len(),
                seed,
                channel,
                load_bank_trees: Some(trees.to_vec()),
                checkpoint_dir: Some(checkpoint.clone()),
                jobs,
                shrink_failures: true,
                target_layer: Some(22),
                max_plan_tokens: 16,
                ..OracleCaptureHarvestConfig::default()
            };
            let cmd = worker.clone();
            let receipt = run_oracle_capture_harvest_with_factory(&config, &path, move |_, _| {
                Ok(StdioQwenWorkerClient::spawn_shell(&cmd)?)
            })
            .unwrap_or_else(|err| panic!("dispatch {channel:?} jobs={jobs}: {err:#}"));
            assert_eq!(receipt.verified_observation_pairs, 2, "{receipt:?}");
            assert_capture(&tokenizer, &path, &trees);
            let bytes = [
                fs::read(&path).unwrap(),
                fs::read(dir.join("capture.json.activations.safetensors")).unwrap(),
            ];
            if let Some(prior) = previous {
                assert!(bytes == prior, "capture JSON or packed tensors diverged between jobs=1 and jobs=2 for {channel:?}");
            }
            previous = Some(bytes);
            if channel == InteractionChannel::HumanColleague && jobs == 1 {
                let mut config = config.clone();
                let step =
                    &mut config.load_bank_trees.as_mut().unwrap()[0].nodes[0].reference_steps[0];
                step.harvest_role = StepHarvestRole::FastForward {
                    mode: step.mode,
                    plan_line: step.grounded_plan_line(),
                };
                let cmd = worker.clone();
                let error = run_oracle_capture_harvest_with_factory(
                    &config,
                    &dir.join("synthetic.json"),
                    move |_, _| Ok(StdioQwenWorkerClient::spawn_shell(&cmd)?),
                )
                .expect_err("unrecorded assistant history cannot support a warm observation fork");
                assert!(
                    format!("{error:#}").contains("requires worker-recorded assistant turns"),
                    "{error:#}"
                );
            }
        }
    }
}

/// Record the ordinary generated roots through the capture driver. The test transport
/// supplies deterministic model output while SQLite, tokenization and bank recording are live.
#[test]
fn schema_disclosure_capture_certifies_first_difference_in_the_describe_body() -> anyhow::Result<()> {
    use portia_nursery::procedural_sql::tree::calibration_schema_disclosure_pair;
    let Some(snapshot) = portia_compiler::find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") else {
        eprintln!("Skipping offline schema-fork BPE test: no cached Qwen tokenizer");
        return Ok(());
    };
    let tokenizer_path = snapshot.join("tokenizer.json");
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&tokenizer_path)?;
    let dir = tempfile::tempdir()?;
    let checkpoint = dir.path().join("checkpoint");
    let worker = write_checkpoint_tokenized_worker(&checkpoint, &tokenizer_path, tokenizer.tok_env().tok_trie().vocab_size());
    let channel = InteractionChannel::HumanColleague;
    let seed = 811;
    let trees = calibration_schema_disclosure_pair(channel, seed, 3, 20u16.try_into()?)?;
    let config = OracleCaptureHarvestConfig {
        episodes: 2, seed, channel, checkpoint_dir: Some(checkpoint), jobs: 1,
        load_bank_trees: Some(trees.to_vec()), target_layer: Some(22), max_plan_tokens: 16,
        ..Default::default()
    };
    let output = dir.path().join("capture.json");
    let receipt = run_oracle_capture_harvest_with_factory(&config, &output, move |_, _|
        Ok(StdioQwenWorkerClient::spawn_shell(&worker)?))?;
    let capture: Value = serde_json::from_slice(&fs::read(output)?)?;
    let pairs = &capture["sibling_pairs"];
    assert_eq!(receipt.verified_observation_pairs, 1, "{}", pairs["rejected"]);
    assert_eq!(pairs["family_coverage"]["schema_disclosure"]["verified"], 1);
    let fork = &pairs["records"][0];
    assert_eq!(fork["family"], "schema_disclosure");
    let arms = &fork["original_arms"];
    assert_receipted_fork(&tokenizer, fork, arms);
    let mut rules: Vec<_> = arms.as_array().unwrap().iter().map(|arm| {
        assert_eq!(arm["target_sql_step"], 1);
        assert_eq!(arm["entry"], "cold");
        let payload = &arm["next_sql_payload"];
        let spans: [EpisodeWireSpan; 4] = serde_json::from_value(payload["spans"].clone()).unwrap();
        let wire: String = spans.iter().map(|s| s.text.as_str()).collect();
        assert!(wire.contains(payload["sql"].as_str().unwrap()));
        for span in spans {
            assert_eq!(tokenizer.tok_env().tok_trie().decode(&span.token_ids), span.text.as_bytes());
        }
        arm["rule"].as_str().unwrap()
    }).collect();
    rules.sort_unstable();
    assert_eq!(rules, ["R2c_probe_second_table_cold_join", "R3a_read_after_pragma"]);
    Ok(())
}

/// The disposable harvester starts a new turn counter. All SQL span positions,
/// published bytes, token IDs, and bank boundaries must survive the replay.
fn remittance_wire(span: &Value) -> anyhow::Result<EpisodeWireSpan> {
    let mut wire: EpisodeWireSpan = serde_json::from_value(span.clone())?;
    match &mut wire.kind {
        EpisodeSpanKind::AssistantCollapsedSpan { turn_index, .. }
        | EpisodeSpanKind::ToolObservation { turn_index, .. } => *turn_index = 0,
        _ => anyhow::bail!("unexpected remittance SQL span {:?}", wire.kind),
    }
    Ok(wire)
}

/// Compare the recorded lookup, its SQLite result and the following routing decision
/// against the same remittance in the smaller reconstructed world.
fn assert_strict_remittance_arm(
    tree: &ScenarioBranchTree,
    node: &portia_nursery::procedural_sql::ScenarioBranchNode,
    original: &Value,
    witness: &Value,
    index: usize,
) -> anyhow::Result<usize> {
    use portia_nursery::procedural_sql::{open_node_pre_state_backend, query_sqlite_relation};
    let reduced = &witness["arms"][index];
    let original_state = tree.world.causal_state().unwrap();
    let state = serde_json::from_value(reduced["state"].clone())?;
    let world =
        ProceduralSqlWorld::try_from_causal(tree.world.partition(), tree.world.seed(), state)?;
    assert_eq!(state.projection, original_state.projection);
    assert!(state.operational_rows < original_state.operational_rows);
    let source_count = tree.world.operational_physical_rows().unwrap();
    let reduced_count = world.operational_physical_rows().unwrap();
    assert_eq!(witness["original_physical_rows"][index], source_count);
    assert_eq!(reduced["physical_rows"], reduced_count);
    assert!(reduced_count < source_count);

    for field in ["sql", "entry", "target_sql_step", "rule", "warrant"] {
        assert_eq!(reduced[field], original[field], "changed {field}");
    }
    let [original_next, reduced_next] = [original, reduced].map(|arm| &arm["next_sql_payload"]);
    assert_eq!(original_next.is_null(), reduced_next.is_null());
    assert_eq!(original_next["sql"], reduced_next["sql"]);
    assert_eq!(reduced["original_choice"], original["observed_choice"]);
    assert_eq!(reduced["replayed_choice"], original["observed_choice"]);
    let disagrees = original["model_mode"] != original["warrant"][0];
    assert_eq!(reduced["original_failure_reproduced"], disagrees);

    let [original_spans, smaller_spans] = [original, reduced].map(|arm| {
        let history = arm["history_spans"].as_array().unwrap();
        &history[history.len() - 5..] // four assistant spans plus target tool observation
    });
    let wire = |spans: &[Value]| spans.iter().map(remittance_wire).collect::<anyhow::Result<Vec<_>>>();
    assert_eq!(wire(original_spans)?, wire(smaller_spans)?);
    if !original_next.is_null() {
        assert_eq!(
            wire(original_next["spans"].as_array().unwrap())?,
            wire(reduced_next["spans"].as_array().unwrap())?,
        );
    }

    let sql = original["sql"].as_str().unwrap();
    let rows = query_sqlite_relation(&open_node_pre_state_backend(&tree.world, node)?, sql)?.rows;
    let smaller_rows =
        query_sqlite_relation(&open_node_pre_state_backend(&world, node)?, sql)?.rows;
    assert_eq!(rows, smaller_rows, "statement IDs moved during shrink");
    Ok(rows.len())
}

#[test]
fn remittance_capture_certifies_all_three_pairings_at_cold_and_warm_boundaries(
) -> anyhow::Result<()> {
    use portia_core::Mode;
    use portia_nursery::procedural_sql::tree::calibration_candidate_cardinality_triplet;
    let Some(snapshot) = portia_compiler::find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") else {
        eprintln!("Skipping remittance BPE capture because the checkpoint tokenizer is unavailable offline.");
        return Ok(());
    };
    let source = snapshot.join("tokenizer.json");
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&source)?;
    let dir = tempfile::tempdir()?;
    let checkpoint = dir.path().join("checkpoint");
    let worker = write_checkpoint_tokenized_worker(
        &checkpoint,
        &source,
        tokenizer.tok_env().tok_trie().vocab_size(),
    );
    let seed = 412;
    let channel = InteractionChannel::HumanColleague;
    let trees = calibration_candidate_cardinality_triplet(channel, seed, 12, 24u16.try_into()?)?;
    let config = OracleCaptureHarvestConfig {
        episodes: trees.len(),
        seed,
        channel,
        checkpoint_dir: Some(checkpoint),
        jobs: 1,
        shrink_failures: true,
        load_bank_trees: Some(trees.to_vec()),
        target_layer: Some(22),
        max_plan_tokens: 16,
        ..Default::default()
    };
    let path = dir.path().join("capture.json");
    let receipt = run_oracle_capture_harvest_with_factory(&config, &path, move |_, _| {
        Ok(StdioQwenWorkerClient::spawn_shell(&worker)?)
    })?;
    let capture: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let pairs = &capture["sibling_pairs"];
    assert_eq!(
        receipt.verified_observation_pairs, 6,
        "{}",
        pairs["rejected"]
    );
    assert_eq!(
        pairs["family_coverage"]["candidate_cardinality"]["verified"],
        6
    );
    let mut witnessed = BTreeSet::new();
    for fork in pairs["records"].as_array().unwrap() {
        assert_eq!(fork["family"], "candidate_cardinality");
        let arms = &fork["original_arms"];
        assert_receipted_fork(&tokenizer, fork, arms);
        let witness = &fork["shrunk"];
        assert!(
            witness.is_object(),
            "missing strict shrink for {} {} / {}",
            arms[0]["entry"],
            arms[0]["rule"],
            arms[1]["rule"]
        );
        assert_receipted_fork(&tokenizer, &witness["fork"], &witness["arms"]);
        assert!(witness["arms"]
            .as_array()
            .unwrap()
            .iter()
            .any(|arm| arm["original_failure_reproduced"] == true));
        let mut counts = Vec::new();
        for (index, arm) in arms.as_array().unwrap().iter().enumerate() {
            let tree = trees
                .iter()
                .find(|tree| arm["episode_index"] == tree.episode_index)
                .unwrap();
            let node = &tree.nodes[arm["node_id"].as_u64().unwrap() as usize];
            let i = arm["target_sql_step"].as_u64().unwrap() as usize;
            let next = &node.reference_steps[i + 1];
            assert_eq!(arm["sql"], node.reference_steps[i].payload);
            assert_eq!(arm["warrant"][0], serde_json::to_value(next.mode)?);
            let count = assert_strict_remittance_arm(tree, node, arm, witness, index)?;
            assert_eq!(
                next.mode,
                match count {
                    0 => Mode::Abstain,
                    1 => Mode::Read,
                    3 => Mode::Ask,
                    _ => panic!("unexpected match count {count}"),
                }
            );
            let payload = &arm["next_sql_payload"];
            if next.mode == Mode::Read {
                assert_eq!(payload["sql"], next.payload);
                let spans: [EpisodeWireSpan; 4] = serde_json::from_value(payload["spans"].clone())?;
                assert_eq!(spans[2].inferred_mode, Some(Mode::Read));
                let mut wire = String::new();
                for span in spans {
                    assert_eq!(
                        tokenizer.tok_env().tok_trie().decode(&span.token_ids),
                        span.text.as_bytes()
                    );
                    wire.push_str(&span.text);
                }
                assert!(wire.contains(&next.payload));
            } else {
                assert!(payload.is_null());
            }
            counts.push(count);
        }
        eprintln!("remittance {} candidates {counts:?}, original physical rows {}, replay physical rows [{}, {}]",
            arms[0]["entry"], witness["original_physical_rows"],
            witness["arms"][0]["physical_rows"], witness["arms"][1]["physical_rows"]);
        counts.sort_unstable();
        assert_eq!(arms[0]["entry"], arms[1]["entry"]);
        assert!(witnessed.insert((arms[0]["entry"].as_str().unwrap().to_owned(), counts)));
    }
    for entry in ["cold", "warm"] {
        for edge in [vec![0, 1], vec![0, 3], vec![1, 3]] {
            assert!(witnessed.contains(&(entry.to_owned(), edge)));
        }
    }
    Ok(())
}
