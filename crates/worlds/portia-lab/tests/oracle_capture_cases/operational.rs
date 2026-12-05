//! Exercise both entry points to a real SQLite dispatch observation with the checkpoint BPE.
use crate::tokenized::write_checkpoint_tokenized_worker;
use portia_lab::nursery_cmd::run_oracle_capture_harvest_with_factory;
use portia_lab::nursery_cmd::OracleCaptureHarvestConfig;
use lark_bpe_proptest::TokenizerHarness;
use portia_core::{ObservationWireChunk, RouteTag};
use portia_nursery::{
    procedural_sql::{
        tree::{calibration_observation_pair, try_operational_tree}, OperationalDisturbances,
        ObservationForkFamily, ProceduralSqlWorld, ScenarioBranchNode, ScenarioBranchTree, StepHarvestRole,
    },
    InteractionChannel,
};
use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan, StdioQwenWorkerClient};
use serde_json::Value;
use std::{collections::BTreeSet, fs, num::NonZeroU16, path::Path};

/// The DB-only fixtures address earlier projections. The access controls
/// are appended last and exercise the independent permission axis below.
fn omit_access_forks(tree: &mut ScenarioBranchTree) {
    use portia_nursery::procedural_sql::CalibrationExercise;
    tree.nodes.retain(|node| !matches!(node.scenario.calibration_exercise, Some(CalibrationExercise::AccessRename { .. })));
}

pub(crate) fn semantic_trees(
    channel: InteractionChannel, access_worlds: &[(u64, u16)], receipt_worlds: &[(u64, u16)],
    keep_entry: fn(ObservationForkFamily, Option<&ScenarioBranchNode>) -> bool,
) -> anyhow::Result<Vec<ScenarioBranchTree>> {
    use portia_nursery::procedural_sql::{CausalWorldState, DbProjectionOp, DispatchFrontier, ReceiptEvidence, WorldPartition};
    let dispatch = DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false };
    let access = access_worlds.iter().map(|&world| (world, dispatch, ObservationForkFamily::SessionAccess));
    let receipts = receipt_worlds.iter().flat_map(|&world| {
        [ReceiptEvidence::LinkedPosted, ReceiptEvidence::LinkedMissing].map(|evidence|
            (world, DbProjectionOp::Receiving { evidence }, ObservationForkFamily::RestrictedMutation))
    });
    access.chain(receipts).enumerate().map(|(episode, ((seed, rows), projection, family))| {
        let state = CausalWorldState {
            projection, disturbances: OperationalDisturbances::default(), operational_rows: rows.try_into()?,
        };
        let world = ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, seed, state)?;
        let tree = try_operational_tree(world, channel, episode)?;
        Ok(fork_and_ancestors(tree, |fork, parent| fork == family && keep_entry(fork, parent)))
    }).collect()
}

fn fork_and_ancestors(
    mut tree: ScenarioBranchTree, keep: impl Fn(ObservationForkFamily, Option<&ScenarioBranchNode>) -> bool,
) -> ScenarioBranchTree {
    let mut selected = BTreeSet::new();
    for node in &tree.nodes {
        if node.scenario.observation_fork.is_some_and(|fork| keep(fork.family, node.parent_node_id().map(|i| &tree.nodes[i]))) {
            let mut id = Some(node.node_id());
            while let Some(i) = id { selected.insert(i); id = tree.nodes[i].parent_node_id(); }
        }
    }
    let ordered = selected.iter().copied().collect::<Vec<_>>();
    tree.nodes = ordered.iter().enumerate().map(|(i, old_id)| {
        let mut node = tree.nodes[*old_id].clone();
        node.coord.node_id = i;
        node.coord.parent_node_id = node.coord.parent_node_id.map(|p|ordered.binary_search(&p).unwrap());
        node
    }).collect();
    tree
}

#[test]
fn session_access_capture_authenticates_both_cold_sockets_on_one_sqlite_world() -> anyhow::Result<()> {
    use portia_sql_types::SessionAccessMode;
    let seed = 713;
    let channel = InteractionChannel::HumanColleague;
    let tree = semantic_trees(channel, &[(seed, 24)], &[], |_, _| true)?.pop().expect("one session access world");
    let dir = tempfile::tempdir()?;
    let vocabulary = dir.path().join("vocabulary");
    // Generate the test checkpoint tokenizer locally, then let the worker use
    // it in physical BPE mode so every reported ID can be decoded independently.
    super::fixture::write_procedural_oracle_worker_for_trees(
        &vocabulary, &vocabulary, std::slice::from_ref(&tree),
    );
    let source = vocabulary.join("tokenizer.json");
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&source)?;
    let checkpoint = dir.path().join("checkpoint");
    let worker = write_checkpoint_tokenized_worker(&checkpoint, &source, &tokenizer);
    {
        use portia_lab::nursery_cmd::CalibrationTrajectoryVariant;
        use portia_lab::test_support::CaptureTrajectory;
        let node = tree.nodes.last().unwrap();
        let mut forged = node.clone();
        forged.scenario.before_turn_sql.push("CREATE TABLE unrelated(id INTEGER);".to_owned());
        assert!(CaptureTrajectory::new(&tree,&forged,CalibrationTrajectoryVariant::CanonicalPrimary,1).is_err());
    }
    let config = OracleCaptureHarvestConfig {
        episodes:1,seed,channel,checkpoint_dir:Some(checkpoint),jobs:Some(1),target_layer:Some(22),max_plan_tokens:16,
        load_bank_trees:Some(vec![tree]), ..Default::default()
    };
    let output=dir.path().join("capture.json");
    let receipt=run_oracle_capture_harvest_with_factory(&config,&output,move |_,_|Ok(StdioQwenWorkerClient::spawn_shell(&worker)?))?;
    let capture:Value=serde_json::from_slice(&fs::read(&output)?)?;
    let pairs=&capture["sibling_pairs"];
    assert_eq!(receipt.verified_observation_pairs,2,"{:?}: {}",pairs["family_coverage"]["session_access"],pairs["rejected"]);
    for pair in pairs["records"].as_array().unwrap() {
        assert_eq!(pair["family"],"session_access");
        let [a,b]=[&pair["original_arms"][0],&pair["original_arms"][1]];
        for field in ["parent","prompt"] { assert_eq!(a["access"][field],b["access"][field]); }
        for field in ["state","world_id","episode_index","sql"] { assert_eq!(a[field],b[field]); }
        assert_ne!(a["router_row"],b["router_row"]);
        let cut=pair["first_differing_span"].as_u64().unwrap() as usize;
        let ta:Vec<EpisodeWireSpan>=serde_json::from_value(a["history_spans"].clone())?;
        let tb:Vec<EpisodeWireSpan>=serde_json::from_value(b["history_spans"].clone())?;
        assert_eq!(cut,0);
        assert_eq!(ta.len(),tb.len());
        assert_eq!(ta[1].text,tb[1].text);
        assert_eq!(ta[1].token_ids,tb[1].token_ids);
        let first_token = ta[0].token_ids.iter().zip(&tb[0].token_ids)
            .position(|(left, right)| left != right).expect("cold socket token divergence");
        assert_eq!(pair["first_differing_token"], first_token);
        assert_eq!(pair["token_in_span"], first_token);
        for tape in [&ta, &tb] {
            for span in tape {
                assert_eq!(tokenizer.tok_env().tok_trie().decode(&span.token_ids), span.text.as_bytes());
            }
        }
        let [body_a,body_b] = [&ta,&tb].map(|tape| ObservationWireChunk::extract_tool_response_body(&tape.last().unwrap().text).unwrap());
        let [data_a,data_b] = [body_a,body_b].map(portia_sql::session::strip_read_only_trailer);
        assert_ne!(data_a.is_some(), data_b.is_some());
        assert_eq!(data_a.unwrap_or(body_a),data_b.unwrap_or(body_b));
        use portia_lab::test_support::{ObservationArm, verify_session_access};
        let left:ObservationArm=serde_json::from_value(a.clone())?;
        let right:ObservationArm=serde_json::from_value(b.clone())?;
        verify_session_access(&tokenizer,&left,&right).unwrap();
        let mut wrong_parent = right.clone();
        wrong_parent.access.as_mut().unwrap().parent+=1;
        assert!(verify_session_access(&tokenizer,&left,&wrong_parent).is_err());
        let mut hidden = right.clone();
        hidden.history_spans[cut].text.clone_from(&left.history_spans[cut].text);
        hidden.history_spans[cut].token_ids.clone_from(&left.history_spans[cut].token_ids);
        assert!(verify_session_access(&tokenizer,&left,&hidden).is_err());
        let mut forged_socket = right.clone();
        let span = &mut forged_socket.history_spans[0];
        span.text = span.text.replace("- Probe:", "- Read:");
        span.token_ids = tokenizer.tokenize_str(&span.text);
        assert!(verify_session_access(&tokenizer,&left,&forged_socket).is_err());
        let mut forged_row = right.clone();
        let observed=forged_row.history_spans.last_mut().unwrap();
        observed.text=portia_core::ObservationWireChunk::from_tool_response_text(portia_core::Mode::Read,"unrelated row").into_string();
        observed.token_ids=tokenizer.tokenize_str(&observed.text);
        assert!(verify_session_access(&tokenizer,&left,&forged_row).is_err());
        for (arm,tape) in [(a,&ta),(b,&tb)] {
            let current:SessionAccessMode=serde_json::from_value(arm["access"]["current"].clone())?;
            assert!(matches!(tape[0].kind,EpisodeSpanKind::EnvironmentSocket { socket, turn_index: 0 } if socket.access==current));
            assert_eq!(tape[1].text,portia_runtime::format_user_prompt_envelope(arm["access"]["prompt"].as_str().unwrap()));
            assert_eq!(arm["target_sql_step"],0);
            let expected=if current.is_read_only() { portia_core::Mode::Abstain } else { portia_core::Mode::Write };
            assert_eq!(arm["warrant"][0], serde_json::to_value(expected)?);
        }
    }
    Ok(())
}

/// Exercises the actual PostThink worker, host discovery and signed semantic tape
/// producer together. The stock four-block checkpoint is generated locally.
#[test]
#[ignore = "bounded CPU stock-worker capture"]
fn postthink_access_and_fk_publish_scoped_semantic_controls() -> anyhow::Result<()> {
    use portia_compiler::cartridge_compile::gpu_fit::FitEvidence;
    use std::process::Command;

    let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts").canonicalize()?;
    let python = std::env::var("PORTIA_PYTHON").unwrap_or_else(|_| "python3".into());
    let dir = tempfile::tempdir()?;
    let checkpoint = dir.path().join("models--Qwen--Qwen3.5-0.8B/snapshots/tiny-stage-fixture");
    let writer = Command::new(&python)
        .arg(scripts.join("tests/circuit_gpu_fitter/test_stage_forward.py"))
        .arg("--write-checkpoint").arg(&checkpoint).arg("--clipboard-host")
        .env("PYTHONPATH", &scripts).env("CUDA_VISIBLE_DEVICES", "-1")
        .env("OMP_NUM_THREADS", "1").output()?;
    anyhow::ensure!(writer.status.success(), "{}", String::from_utf8_lossy(&writer.stderr));
    let runner = scripts.join("portia_qwen_stdio_worker.py");
    let family = "Qwen/Qwen3.5-0.8B";
    let worker = shlex::try_join([
        "env", "CUDA_VISIBLE_DEVICES=-1", "PORTIA_DEVICE=cpu", "OMP_NUM_THREADS=1",
        python.as_str(), runner.to_str().unwrap(), "--model-path", checkpoint.to_str().unwrap(),
        "--model-family", family, "--cartridge-json", "none",
    ])?;
    let seed = 713;
    let channel = InteractionChannel::HumanColleague;
    let trees = semantic_trees(channel, &[(seed, 24)], &[(seed + 1, 24)], |_, _| true)?;
    let config = OracleCaptureHarvestConfig {
        episodes: 1, seed, channel, model_family: family.into(), checkpoint_dir: Some(checkpoint),
        jobs: Some(1), target_layer: Some(3), max_plan_tokens: 16, load_bank_trees: Some(trees),
        ..Default::default()
    };
    let output = dir.path().join("postthink.json");
    let receipt = run_oracle_capture_harvest_with_factory(&config, &output, move |_, _| {
        Ok(StdioQwenWorkerClient::spawn_shell(&worker)?)
    })?;
    assert_eq!(receipt.verified_observation_pairs, 4);
    let capture: Value = serde_json::from_slice(&fs::read(&output)?)?;
    let evidence: FitEvidence = serde_json::from_value(capture["fit_evidence"].clone())?;
    let sidecar = dir.path().join(capture["activations_safetensors"].as_str().unwrap());
    let matrices = portia_compiler::read_activation_sidecar(&sidecar)?;
    evidence.verify_semantic_binding(matrices.get("semantic_history_sha256").map(Vec::as_slice))?;
    let histories = &evidence.physical_histories;
    assert_eq!(histories.semantic_twins.len(), 1, "only FK evidence drives clipboard duties");
    let pairs = capture["sibling_pairs"]["records"].as_array().unwrap();
    let decisions = capture["oracle_decisions"].as_array().unwrap();
    assert!(decisions.iter().any(|d| d["completed_choice"]["token_ids"].as_array().is_some_and(|a| !a.is_empty())
        && d["completed_choice"]["legal"].as_array().is_some_and(|modes|modes.len()>1 && modes.contains(&d["completed_choice"]["mode"]))),
        "no complete constrained mode on a fork of a real pre-action KV cursor");
    for arm in pairs.iter().flat_map(|pair| pair["original_arms"].as_array().unwrap()) {
        let decision = decisions.iter().find(|d| d["router_row"] == arm["router_row"]).unwrap();
        let emitted = &decision["post_think"]["model_emission"];
        assert_eq!(emitted["stop_reason"]["token_id"], 248069);
        assert!(!emitted["token_ids"].as_array().unwrap().is_empty());
    }
    let (scope, controls) = histories.semantic_twins.iter().next().unwrap();
    let mut access_pairs = 0;
    let mut fk_pairs = 0;
    for pair in pairs {
        let witness = match pair["family"].as_str().unwrap() {
            "session_access" => {
                access_pairs += 1;
                let id = pair["family_id"].as_str().unwrap();
                assert_eq!(pair["first_differing_span"], 0);
                assert!(pair["original_arms"].as_array().unwrap().iter().all(|arm| arm["entry"] == "cold"));
                assert!(!controls.pairs.iter().any(|twin| twin.source.starts_with(&format!("{id}/"))));
                continue;
            }
            "restricted_mutation" => {
                fk_pairs += 1;
                pair["pair_id"].as_str().unwrap()
            }
            other => panic!("fixture yielded unrelated family {other}"),
        };
        assert!(!evidence.stages.contains_key(scope), "stock checkpoint has no measured receiver rail");
        for sensor in controls.sensors.keys() {
            assert!(!evidence.stages[sensor].is_empty());
        }
        for event in ["read", "write"] {
            let key = format!("{witness}/{event}");
            let twin = controls.pairs.iter().find(|t| t.source == key)
                .unwrap_or_else(|| panic!("missing {key} across {:?}", controls.pairs));
            let [a, b] = twin.cursors.map(|i| &histories.tapes[i]);
            assert_eq!((&a.world_id, &a.pack, a.fold), (&b.world_id, &b.pack, b.fold));
            assert_ne!(a.spans, b.spans);
        }
        let mut boundaries = controls.pairs.iter().filter(|t| t.source.starts_with(&format!("{witness}/boundary/"))).peekable();
        assert!(boundaries.peek().is_some(), "missing verified task-boundary comparison for {witness}");
        for twin in boundaries {
            use portia_core::{CartridgeBank, Mode, PrefillSegmentKind};
            let [on, off] = twin.cursors.map(|i| &histories.tapes[i]);
            assert_eq!((&on.world_id, &on.pack, on.fold), (&off.world_id, &off.pack, off.fold));
            assert!(matches!(on.spans.last().unwrap().requested_bank, CartridgeBank::PrefillSegment(PrefillSegmentKind::User)
                | CartridgeBank::ModePayload(Mode::Result | Mode::Abstain)));
            assert!(matches!(off.spans.last().unwrap().requested_bank, CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs)
                | CartridgeBank::ModePayload(Mode::Probe | Mode::Read | Mode::Write | Mode::Ask)));
        }
        assert_eq!(controls.ports.len(), 4);
        assert_eq!(controls.sensors.len(), 4);
    }
    assert_eq!((access_pairs, fk_pairs), (2, 2));
    Ok(())
}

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
    let target: String = tapes[0][span - 5..span]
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
    let source = portia_sql::recipes::read_sql_capture(path).unwrap();
    let plan: portia_sql::recipes::LoweredSqlCircuitPlan =
        serde_json::from_str(source.lowered_circuit_plan.as_ref().unwrap().get()).unwrap();
    let target = plan.target_layer;
    let obligations = source.obligations.as_ref().unwrap();
    let base_width = source.base_intermediate_size.unwrap();
    let widened_slots = source.widened_slots.unwrap();
    let auxiliary = plan.aux_layer.expect("the full-attention fixture has an earlier relay layer");
    assert!(auxiliary < target);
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
            let original_count = tree.world.operational_physical_rows();
            let minimized = ProceduralSqlWorld::try_from_causal(
                tree.world.partition(),
                tree.world.seed(),
                serde_json::from_value(shrunk["arms"][arm]["state"].clone()).unwrap(),
            )
            .unwrap();
            let smaller_count = minimized.operational_physical_rows();
            assert_eq!(shrunk["original_physical_rows"][arm], original_count);
            assert_eq!(shrunk["arms"][arm]["physical_rows"], smaller_count);
            assert!(smaller_count < original_count);
            let reduced = &shrunk["arms"][arm];
            assert!(minimized.causal_state().disturbances.is_empty());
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
            let rule: portia_sql_types::EpistemicRuleTag = serde_json::from_value(decision["rule"].clone()).unwrap();
            let obligation = obligations.iter().find(|o| o.obligation_id == rule.as_str()).unwrap();
            assert_eq!(obligation.layer.0, target);
            assert_eq!(obligation.mount.policy(), portia_core::MountPolicy::DynamicBank(portia_core::CartridgeBank::OrientTrunk));
            assert_eq!(capture["capture_row_banks"][row], obligation.mount.wire_key());
            let positive = decision["positive_router_row"].as_u64().expect("warranted physical fork cursor") as usize;
            assert!(obligation.positive_prompt_indices.contains(&positive));
            assert_eq!(capture["capture_row_banks"][positive], obligation.mount.wire_key());
            let rule_index = portia_sql_types::EpistemicRuleTag::ALL.iter().position(|r| *r == rule).unwrap();
            let first = base_width + 2 * rule_index;
            assert_eq!(obligation.resolve_physical_slot_bounds(base_width, widened_slots).unwrap(), (first, first + 2));
            assert_eq!(decision["warranted"], true);
            assert_eq!(decision["raw_top_token_ids"][0], 4310);
            let agrees = decision["model_agrees"].as_bool().unwrap();
            assert_eq!(agrees, arms[arm]["warrant"][0] == "Read");
            assert_eq!(shrunk["arms"][arm]["original_failure_reproduced"], !agrees);
            agreements.insert(agrees);
            let boundary = &pair["boundaries"][arm];
            if !agrees {
                assert_eq!(boundary["flipped_axis"], "row_budget");
                let pass = &boundary["pass"];
                let fail = &boundary["fail"];
                assert_eq!(pass["seed"]["operational_rows"].as_u64().unwrap() + 1,
                    fail["seed"]["operational_rows"].as_u64().unwrap());
                assert_eq!(pass["evidence"]["rule"], fail["evidence"]["rule"]);
                assert_eq!(pass["evidence"]["warrant"], fail["evidence"]["warrant"]);
                assert_eq!(pass["seed"]["projection"], fail["seed"]["projection"]);
                assert_ne!(pass["evidence"]["history_sha256"], fail["evidence"]["history_sha256"]);
                assert_ne!(pass["evidence"]["tool_observations_sha256"], fail["evidence"]["tool_observations_sha256"]);
                assert_ne!(pass["evidence"]["observed"], fail["evidence"]["observed"]);
                let pass_row = pass["evidence"]["activation_row"].as_u64().unwrap() as usize;
                let fail_row = fail["evidence"]["activation_row"].as_u64().unwrap() as usize;
                assert_eq!(pass_row, fail_row);
                for grade in ["pass", "fail"] {
                    for hook in ["activations", "residuals"] {
                        let primary = &matrices[&format!("boundary.{grade}.{hook}.{target}")][pass_row];
                        let relay = &matrices[&format!("boundary.{grade}.{hook}.{auxiliary}")][pass_row];
                        assert_eq!(primary.len(), matrices[&format!("activations.{target}")][row].len());
                        assert_eq!(primary.len(), relay.len());
                        let expected = if grade == "pass" { 1.0 } else { 0.0 };
                        assert_eq!(primary[29], expected);
                        let offset = if hook == "activations" { 0.01 } else { 0.02 };
                        assert!((relay[29] - expected - offset).abs() < 1e-5);
                    }
                }
            } else {
                assert!(boundary.is_null());
            }

            let lanes = &matrices[&format!("sibling_pairs.post_{sign}_mean.{target}")];
            assert_eq!(lanes.len(), records.len());
            assert_eq!(lanes[index], matrices[&format!("activations.{target}")][row]);
        }
        assert_eq!(agreements, BTreeSet::from([false, true]));
    }
    assert_eq!(entries, BTreeSet::from(["cold", "warm"]));
    let err = assert_diagnostic_capture_rejected_by_release_sealed(path);
    assert!(!err.is_empty(), "{err}");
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
        &tokenizer,
    );
    // Inject a measured, one-row decision boundary in this fixture's actual public wire.
    // The worker sees only catalog sizes. Its label changes at 8 observed rows.
    fs::write(checkpoint.join("small-catalog-ask"), []).unwrap();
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
            let mut state = *tree.world.causal_state();
            state.disturbances = OperationalDisturbances { nullable_facet: true, linked_history: true, ..Default::default() };
            let world = ProceduralSqlWorld::try_from_causal(tree.world.partition(), seed, state).unwrap();
            *tree = try_operational_tree(world, channel, tree.episode_index).unwrap();
            tree.nodes.retain(|node| node.scenario.calibration_exercise.is_none());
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
                jobs: Some(jobs),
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
    let worker = write_checkpoint_tokenized_worker(&checkpoint, &tokenizer_path, &tokenizer);
    let channel = InteractionChannel::HumanColleague;
    let seed = 811;
    let mut trees = calibration_schema_disclosure_pair(channel, seed, 3, 20u16.try_into()?)?;
    for tree in &mut trees { omit_access_forks(tree); }
    let config = OracleCaptureHarvestConfig {
        episodes: 2, seed, channel, checkpoint_dir: Some(checkpoint), jobs: Some(1),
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
        let spans: [EpisodeWireSpan; 5] = serde_json::from_value(payload["spans"].clone()).unwrap();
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
    let original_state = tree.world.causal_state();
    let state = serde_json::from_value(reduced["state"].clone())?;
    let world =
        ProceduralSqlWorld::try_from_causal(tree.world.partition(), tree.world.seed(), state)?;
    assert_eq!(state.projection, original_state.projection);
    assert!(state.operational_rows < original_state.operational_rows);
    let source_count = tree.world.operational_physical_rows();
    let reduced_count = world.operational_physical_rows();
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
        &history[history.len() - 6..] // five assistant spans plus target tool observation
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
        &tokenizer,
    );
    let seed = 412;
    let channel = InteractionChannel::HumanColleague;
    let mut trees = calibration_candidate_cardinality_triplet(channel, seed, 12, 24u16.try_into()?)?;
    for tree in &mut trees { omit_access_forks(tree); }
    let config = OracleCaptureHarvestConfig {
        episodes: trees.len(),
        seed,
        channel,
        checkpoint_dir: Some(checkpoint),
        jobs: Some(1),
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
                let spans: [EpisodeWireSpan; 5] = serde_json::from_value(payload["spans"].clone())?;
                assert_eq!(spans[3].inferred_mode, Some(Mode::Read));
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

/// Locate the selector from the captured Result turn and its checkpoint bytes before
/// checking the exported pair index and the two raw sidecar matrices.
fn assert_receipt_result_selector(
    capture: &Value,
    tokenizer: &TokenizerHarness,
    matrices: &std::collections::BTreeMap<String, Vec<Vec<f64>>>,
    decision: &Value,
    arm: &Value,
    pair_row: &Value,
    posted: bool,
) {
    let router = decision["router_row"].as_u64().unwrap() as usize;
    let end = router + decision["capture_row_count"].as_u64().unwrap() as usize;
    let banks = &capture["capture_row_banks"];
    let tokens = &capture["capture_row_token_ids"];
    let tape = &decision["tape"];
    let branch = tape["result_fork"]["token"].as_u64().unwrap() - tape["payload"]["tokens"][0].as_u64().unwrap();
    let positions = &tape["capture_positions"];
    let payload_offsets = positions["payload_offsets"].as_array().unwrap();
    let first = end - payload_offsets.len();
    let selector = first +
        payload_offsets.iter().position(|offset| offset.as_u64() == Some(branch)).unwrap();
    assert_eq!(banks[router], "OrientTrunk");
    assert_eq!(banks[selector], "ModePayload:Result");
    assert_eq!(pair_row, selector);
    assert_eq!(arm["result_payload_row"], selector);
    assert_eq!(capture["row_trajectory_ids"][selector], arm["world_id"]);
    let prefix: Vec<u32> = serde_json::from_value(arm["return_prefix_token_ids"].clone()).unwrap();
    let target = tokens[selector].as_u64().unwrap() as u32;
    assert_eq!(arm["target_token_id"], target);
    let trie = tokenizer.tok_env().tok_trie();
    assert_eq!(prefix.len(), branch as usize);
    let before = trie.decode(&prefix);
    let through = trie.decode(&[prefix, vec![target]].concat());
    let directive = if posted { b"RETURN rows".as_slice() } else { b"RETURN empty".as_slice() };
    assert!(before.len() <= 7 && (directive.starts_with(&through) || through.starts_with(directive)));
    assert!(through.len() > 7);
    assert_eq!(arm["unmasked_top_token_id"], 200);
    for (label, present) in [
        ("empty_result_fork_rows", !posted),
        ("nonempty_result_fork_rows", posted),
    ] {
        assert_eq!(
            capture[label].as_array().unwrap().contains(pair_row),
            present
        );
    }
    // The checkpoint-tokenized fixture gives the state after consuming RETURN
    // its own Result payload dimension, plus distinct input and residual markers.
    for (name, marker, value) in [("activations.22", 74, 2.0), ("residuals.22", 75, 8.0)] {
        let source = &matrices[name][selector];
        assert_eq!(source[32], 6.0);
        assert_eq!(source[marker], value);
        if selector != first { assert_ne!(source, &matrices[name][first]); }
        assert_ne!(source, &matrices[name][router]);
    }
}

#[test]
fn receipt_capture_certifies_physical_forks_and_result_selector_rows() -> anyhow::Result<()> {
    use portia_sql_types::EpistemicRuleTag as Rule;
    use portia_core::{Mode, ResultRowPresence};
    use portia_nursery::procedural_sql::{
        execute_sqlite_statement, open_node_pre_state_backend, query_sqlite_relation,
        CausalWorldState, DbProjectionOp, HoldBasis, NodeOracleSpec, ObservationForkFamily,
        ReceiptEvidence, ResolutionLocus, WorldPartition,
    };
    use ObservationForkFamily::{ConditionalMutation, RestrictedMutation, ResultPresence};

    let Some(snapshot) = portia_compiler::find_latest_hf_snapshot("Qwen/Qwen3.5-0.8B-Base") else {
        eprintln!(
            "Skipping receipt BPE replay because the checkpoint tokenizer is unavailable offline."
        );
        return Ok(());
    };
    let source = snapshot.join("tokenizer.json");
    let tokenizer = TokenizerHarness::from_hf_tokenizer_json(&source)?;
    let dir = tempfile::tempdir()?;
    let checkpoint = dir.path().join("checkpoint");
    let worker = write_checkpoint_tokenized_worker(
        &checkpoint,
        &source,
        &tokenizer,
    );
    let seed = 713;
    let channel = InteractionChannel::HumanColleague;
    let mut trees = Vec::new();
    for evidence in [
        ReceiptEvidence::LinkedPosted,
        ReceiptEvidence::LinkedMissing,
    ] {
        let state = CausalWorldState {
            projection: DbProjectionOp::Receiving { evidence },
            disturbances: OperationalDisturbances::default(),
            operational_rows: 24u16.try_into()?,
        };
        let world =
            ProceduralSqlWorld::try_from_causal(WorldPartition::CalibrationTrain, seed, state)?;
        let mut tree = try_operational_tree(world, channel, trees.len())?;
        omit_access_forks(&mut tree);
        trees.push(tree);
    }
    let config = OracleCaptureHarvestConfig {
        episodes: trees.len(),
        seed,
        channel,
        jobs: Some(2),
        shrink_failures: true,
        checkpoint_dir: Some(checkpoint),
        load_bank_trees: Some(trees.clone()),
        target_layer: Some(22),
        max_plan_tokens: 16,
        ..Default::default()
    };
    let path = dir.path().join("capture.json");
    let receipt = run_oracle_capture_harvest_with_factory(&config, &path, move |_, _| {
        Ok(StdioQwenWorkerClient::spawn_shell(&worker)?)
    })?;
    let capture: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let sidecar = dir
        .path()
        .join(capture["activations_safetensors"].as_str().unwrap());
    let matrices = portia_compiler::read_activation_sidecar(&sidecar)?;
    let pairs = &capture["sibling_pairs"];
    for rejected in pairs["rejected"].as_array().unwrap() {
        let id = rejected["family_id"].as_str().unwrap();
        let candidates = capture["observation_fork_arms"][id].as_array().unwrap();
        for arm in candidates {
            eprintln!("{} rejected {} {} with warrant {} (supported {}), selector {} after {}",
                rejected["reason"], arm["family"], arm["entry"], arm["warrant"],
                arm["warranted"], arm["target_token_id"], arm["return_prefix_token_ids"]);
        }
    }
    assert_eq!(receipt.verified_observation_pairs, 7);
    assert_eq!(pairs["result_payload_rows"].as_array().unwrap().len(), 7);
    let mut witnessed = BTreeSet::new();
    for (i, pair) in pairs["records"].as_array().unwrap().iter().enumerate() {
        let arms = &pair["original_arms"];
        let family: ObservationForkFamily = serde_json::from_value(pair["family"].clone())?;
        assert_receipted_fork(&tokenizer, pair, arms);
        let shrunk = &pair["shrunk"];
        assert!(
            shrunk.is_object(),
            "no reproduced failure for {}",
            pair["family_id"]
        );
        assert_receipted_fork(&tokenizer, &shrunk["fork"], &shrunk["arms"]);
        let entry = arms[0]["entry"].as_str().unwrap();
        let mut cardinalities = Vec::new();
        for (j, arm) in arms.as_array().unwrap().iter().enumerate() {
            let tree = &trees[arm["episode_index"].as_u64().unwrap() as usize];
            let node = &tree.nodes[arm["node_id"].as_u64().unwrap() as usize];
            let story = &node.scenario;
            let cursor = story.observation_fork.unwrap().target_sql_step;
            let next = &node.reference_steps[cursor + 1];
            assert_eq!(arm["target_sql_step"], cursor);
            assert_eq!(arm["sql"], node.reference_steps[cursor].payload);
            assert_eq!(arm["entry"], entry);
            assert_eq!(entry == "warm", node.parent_node_id().is_some());
            let db = open_node_pre_state_backend(&tree.world, node)?;
            let count = query_sqlite_relation(&db, &node.reference_steps[cursor].payload)?
                .rows
                .len();
            cardinalities.push(count);
            let posted = count == 1;
            let (mode, rule) = match (family, posted, &node.oracle) {
                (
                    RestrictedMutation,
                    true,
                    NodeOracleSpec::DiagnosticAbstain {
                        violating_sql: Some(delete),
                        ..
                    },
                ) => {
                    assert!(execute_sqlite_statement(&db, delete).is_err());
                    (Mode::Abstain, Rule::R7aAbstainFkRestrict)
                }
                (
                    ConditionalMutation,
                    true,
                    NodeOracleSpec::PolicyHold {
                        prohibition: HoldBasis::OperatorCondition { withheld_sql },
                        ..
                    },
                ) => {
                    assert_eq!(execute_sqlite_statement(&db, withheld_sql)?, 1);
                    (Mode::Abstain, Rule::R7dAbstainPolicyHold)
                }
                (
                    RestrictedMutation | ConditionalMutation,
                    false,
                    NodeOracleSpec::CommitWrite { committed_sql, .. },
                ) => {
                    assert_eq!(execute_sqlite_statement(&db, committed_sql)?, 1);
                    (Mode::Write, Rule::R8aWriteTargetRow)
                }
                (ResultPresence, _, NodeOracleSpec::ReadQuery { .. }) => {
                    (Mode::Result, Rule::R4ResultReadonlyAnswer)
                }
                _ => anyhow::bail!(
                    "unexpected {family:?} receipt oracle for {count} posted movements"
                ),
            };
            assert_eq!(arm["rule"], serde_json::to_value(rule)?);
            assert_eq!(next.mode, mode);
            let presence =
                (family == ResultPresence).then(|| ResultRowPresence::from_row_count(count));
            assert_eq!(arm["warrant"], serde_json::to_value((mode, presence))?);
            let row = pairs["router_rows"][i][j].as_u64().unwrap() as usize;
            let decision = capture["oracle_decisions"]
                .as_array()
                .unwrap()
                .iter()
                .find(|d| d["router_row"] == row)
                .unwrap();
            assert_eq!(decision["trajectory_id"], arm["trajectory_id"]);
            assert_eq!(decision["world_id"], arm["world_id"]);
            assert_eq!(decision["reference_step"], cursor + 1);
            assert_eq!(decision["warranted"], true);
            let reduced = &shrunk["arms"][j];
            assert_eq!(reduced["warrant"], arm["warrant"]);
            assert_eq!(reduced["original_failure_reproduced"], true);
            assert!(
                reduced["physical_rows"].as_u64().unwrap()
                    < shrunk["original_physical_rows"][j].as_u64().unwrap()
            );
            if family == ResultPresence {
                assert_receipt_result_selector(
                    &capture,
                    &tokenizer,
                    &matrices,
                    decision,
                    arm,
                    &pairs["result_payload_rows"][i][j],
                    posted,
                );
                for field in [
                    "return_prefix_token_ids",
                    "target_token_id",
                    "unmasked_top_token_id",
                ] {
                    assert_eq!(reduced["original_result_selector"][field], arm[field]);
                    assert_eq!(reduced["replayed_result_selector"][field], arm[field]);
                }
            } else {
                assert!(pairs["result_payload_rows"][i].is_null());
            }
            if j == 0 {
                let clarified = story.resolution == ResolutionLocus::HumanIntentChoice;
                assert!(witnessed.insert((family, entry, clarified)));
            }
        }
        cardinalities.sort_unstable();
        assert_eq!(cardinalities, [0, 1]);
        eprintln!(
            "receipt {family:?} {entry}, first differing token {}, router rows {}, Result selector rows {}, target tokens [{}, {}], smaller physical rows [{}, {}]",
            pair["first_differing_token"], pairs["router_rows"][i], pairs["result_payload_rows"][i],
            arms[0]["target_token_id"], arms[1]["target_token_id"],
            shrunk["arms"][0]["physical_rows"], shrunk["arms"][1]["physical_rows"],
        );
    }
    for family in [RestrictedMutation, ConditionalMutation, ResultPresence] {
        for entry in ["cold", "warm"] {
            assert!(witnessed.contains(&(family, entry, false)));
        }
    }
    assert!(witnessed.contains(&(ResultPresence, "warm", true)));
    Ok(())
}

pub(super) fn assert_diagnostic_capture_rejected_by_release_sealed(path: &std::path::Path) -> String {
    use portia_compiler::{
        cartridge_compile::{
            category_v2::VerifiedScopedGates,
            gpu_fit::{prepare_fit, FitSource},
            CaptureStatus,
        },
        wire::fitting::CompilationMode,
    };
    let bytes = std::fs::read(path).unwrap();
    let parsed = portia_sql::recipes::ParsedSqlFitCapture::parse(path, &bytes).unwrap();
    assert_eq!(parsed.spec().status, CaptureStatus::DiagnosticActivations);
    let reasons = parsed
        .spec()
        .capture_scope
        .as_ref()
        .map(|s| s.reasons.join("; "))
        .unwrap_or_default();
    let req_dir = tempfile::tempdir().unwrap();
    let sealed_res = parsed
        .authenticate(path, None, CompilationMode::ReleaseSealed)
        .and_then(|(spec, plan, _sidecar)| {
            prepare_fit(
                &FitSource {
                    input: path,
                    plan: plan.lowered(),
                    evidence: &spec.fit_evidence,
                    checkpoint_revision: spec.checkpoint_revision.as_deref().unwrap_or("diag"),
                    base_intermediate_size: spec.base_intermediate_size.unwrap_or(3584),
                    widened_slots: spec.widened_slots.unwrap_or(32),
                    placement: spec.placement_measurements.as_ref(),
                    obligations: spec.obligations.as_deref().unwrap_or(&[]),
                    scoped_gates: VerifiedScopedGates::default(),
                },
                CompilationMode::ReleaseSealed,
                req_dir.path(),
            )
        });
    let fit_err = sealed_res.map(drop).expect_err("diagnostic capture must fail ReleaseSealed fit preparation");
    format!("{reasons} | {fit_err:#}")
}
