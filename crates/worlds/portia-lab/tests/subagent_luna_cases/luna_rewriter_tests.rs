//! Mock-transport unit and end-to-end tests for `scenario_tree::luna_rewriter` (`--synth-user luna | openai`
//! welded directly onto `ScenarioBranchTree` and `oracle_capture`).

use super::*;
use portia_nursery::procedural_sql::{
    prompts::{apply_operational_prompt_overlay, OperationalPromptFlavor},
    ActorChannelCard, BranchTreeConfig, FloorRelic, InteractionChannel, PersonaCard,
    ScenarioLanguage, WorldPartition,
};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

/// Deterministic `Send + !Sync` (`std::cell::Cell<usize>`) mock transport proving
/// `SharedRewriteTransport::new` accepts any `ChatCompletionTransport + Clone + Send + 'static`.
#[derive(Clone)]
struct MultilingualRewriteMock {
    local_turn: std::cell::Cell<usize>,
    seen_prompts: Arc<Mutex<Vec<String>>>,
}

impl MultilingualRewriteMock {
    fn new() -> (Self, Arc<Mutex<Vec<String>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                local_turn: std::cell::Cell::new(0),
                seen_prompts: Arc::clone(&log),
            },
            log,
        )
    }
}

fn extract_intent_from_rewrite_request(request: &ChatCompletionRequest) -> String {
    let base_user = request
        .messages
        .get(1)
        .or_else(|| request.messages.last())
        .map(|m| m.content.as_str())
        .unwrap_or_default();
    if let Some((_, rest)) = base_user.split_once("Semantic intent to express naturally:\n") {
        return rest
            .split("\n\nReturn JSON")
            .next()
            .unwrap_or(rest)
            .trim()
            .to_string();
    }
    if let Some((_, rest)) = base_user.split_once("Canonical user request:\n") {
        return rest
            .split("\nExact target SQL semantics")
            .next()
            .unwrap_or(rest)
            .split("\nRewrite the canonical user request")
            .next()
            .unwrap_or(rest)
            .trim()
            .to_string();
    }
    String::new()
}

impl ChatCompletionTransport for MultilingualRewriteMock {
    fn complete_chat(&mut self, request: &ChatCompletionRequest) -> Result<String> {
        self.local_turn.set(self.local_turn.get() + 1);
        let user_msg = request
            .messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default();
        self.seen_prompts.lock().unwrap().push(user_msg.clone());

        if user_msg.contains("Return the strict JSON diagnosis object.") {
            let (_, example) = request.messages[0]
                .content
                .split_once("Reply with STRICT JSON ONLY:\n")
                .expect("scenario-tree Coroner prompt must include a JSON example");
            return Ok(example.to_owned());
        }

        let intent = extract_intent_from_rewrite_request(request);
        let base_prompt = request
            .messages
            .get(1)
            .map(|m| m.content.as_str())
            .unwrap_or(&user_msg);
        let prefix = if base_prompt.contains("(zh)") {
            "请帮我处理以下请求并核对结果："
        } else if base_prompt.contains("(es)") {
            "Por favor ayúdame con esta solicitud y confirma el resultado:"
        } else if base_prompt.contains("(ja)") {
            "次のリクエストを確認して結果を教えてください："
        } else if base_prompt.contains("(ru)") {
            "Пожалуйста, выполните этот запрос и сообщите точный результат:"
        } else if base_prompt.contains("(de)") {
            "Bitte bearbeiten Sie diese Anfrage und bestaetigen Sie das Ergebnis:"
        } else if base_prompt.contains("(fr)") {
            "Peux-tu traiter cette demande et confirmer le resultat ?"
        } else if base_prompt.contains("(id)") {
            "Tolong bantu proses permintaan berikut dan konfirmasi hasilnya:"
        } else {
            // Deliberately includes normal English SQL-adjacent words ("select", "describe", "delete from", "is null")
            // to prove zero brittle substring blacklisting while preserving `PromptContract`.
            "Could you please select the matching items, describe the current state where any value is null, and confirm before we delete from a staging queue —"
        };
        let utterance = if intent.is_empty() {
            prefix.to_string()
        } else {
            format!("{prefix} {intent}")
        };
        Ok(serde_json::json!({ "utterance": utterance }).to_string())
    }
}

#[test]
fn fresh_capture_and_published_bank_share_one_render_per_public_prefix() -> Result<()> {
    use portia_lab::test_support::build_procedural_work_units;
    use portia_nursery::procedural_sql::{calibration_corpus_for_channel, ObservationForkFamily};
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct VaryingRewrite(Arc<AtomicUsize>);
    impl ChatCompletionTransport for VaryingRewrite {
        fn complete_chat(&mut self, request: &ChatCompletionRequest) -> Result<String> {
            let nth = self.0.fetch_add(1, Ordering::SeqCst);
            let punctuation = format!("{nth:b}").replace('0', "!").replace('1', "?");
            let intent = extract_intent_from_rewrite_request(request);
            Ok(serde_json::json!({ "utterance": format!("{intent} {punctuation}") }).to_string())
        }
    }

    let seed = DEFAULT_ORACLE_CAPTURE_SEED;
    let channel = InteractionChannel::HumanColleague;
    let original = calibration_corpus_for_channel(
        channel,
        None,
        4,
        seed,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    );
    for publish in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let rw = SharedRewriteTransport::new(VaryingRewrite(Arc::clone(&calls)), "mock");
        let rendered = if publish {
            let mut bank = build_calibration_scenario_bank_for_channel(
                channel,
                None,
                4,
                seed,
                Some(&rw),
                4,
                false,
                portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
            )?;
            let signed: NurseryScenarioBankJson = serde_json::from_value(serde_json::to_value(&bank)?)?;
            let (units, _, _) = build_procedural_work_units(
                channel,
                None,
                4,
                seed,
                Some(&signed.trees),
                None,
                4,
                false,
                portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
            )?;
            assert!(build_procedural_work_units(
                channel,
                None,
                4,
                seed,
                Some(&signed.trees),
                Some(&rw),
                4,
                false,
                portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
            )
            .is_err());
            let divergent = bank.trees.iter_mut().flat_map(|tree| &mut tree.nodes)
                .find(|node| node.scenario.observation_fork.is_some_and(|fork| fork.family == ObservationForkFamily::SessionAccess))
                .expect("access fork");
            divergent.user_prompt.push('!');
            assert!(bank.content_identity().unwrap_err().to_string().contains("different stored utterances"));
            units
        } else {
            build_procedural_work_units(
                channel,
                None,
                4,
                seed,
                None,
                Some(&rw),
                4,
                false,
                portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
            )?
            .0
        };
        let mut issued = BTreeMap::new();
        let mut repeated_families = BTreeSet::new();
        assert_eq!(original.len(), rendered.len());
        for (source, unit) in original.iter().zip(&rendered) {
            assert_eq!(source.tree_id, unit.tree.tree_id);
            for (node, rendered_node) in source.nodes.iter().zip(&unit.tree.nodes) {
                let prefix: Vec<_> = source.lineage_to(node.node_id())?.into_iter()
                    .map(|anc| (anc.language(), anc.user_prompt.as_str())).collect();
                if let Some(previous) = issued.insert(prefix, &rendered_node.user_prompt) {
                    assert_eq!(previous, &rendered_node.user_prompt);
                    if let Some(fork) = node.scenario.observation_fork {
                        repeated_families.insert(fork.family);
                    }
                }
            }
        }
        assert!(repeated_families.contains(&ObservationForkFamily::SessionAccess));
        assert!(repeated_families.contains(&ObservationForkFamily::RestrictedMutation));
        assert_eq!(calls.load(Ordering::SeqCst), issued.len());
    }
    Ok(())
}

#[test]
fn luna_rewriter_rewrites_all_eight_languages_concurrently_without_english_word_false_positives() {
    let (mock, seen_prompts) = MultilingualRewriteMock::new();
    let rewriter = SharedRewriteTransport::new(mock, "gpt-5.3-codex-spark");

    let mut seen_langs = BTreeSet::new();
    let mut seen_personas = BTreeSet::new();
    let mut saw_modifier_header = false;
    let channel = InteractionChannel::HumanColleague;
    let [mut base_tree, _] = portia_nursery::procedural_sql::tree::calibration_observation_pair(
        channel,
        0x51A6_1E77,
        0,
        150.try_into().unwrap(),
    )
    .unwrap();
    // Both cold roots are independently rewritable in the same depth wave.
    base_tree.nodes.retain(|node| {
        node.scenario.calibration_exercise.is_none()
    });
    assert_eq!(base_tree.children_of(None).len(), 2);
    for (language, persona) in ScenarioLanguage::ALL.into_iter().zip(PersonaCard::ALL) {
        apply_operational_prompt_overlay(
            &mut base_tree,
            channel,
            language,
            OperationalPromptFlavor::Plain,
        )
        .unwrap();
        for node in &mut base_tree.nodes {
            node.session.actor.persona = persona;
            node.session.actor.actor_traits = vec![ActorChannelCard::PoliteCasual];
            assert_eq!(node.language(), language);
        }
        let (rewritten, canonical_map) =
            rewrite_scenario_branch_tree(&base_tree, None, &rewriter, 4)
                .expect("concurrent 8-language tree rewrite must succeed");
        assert_eq!(rewritten.nodes.len(), base_tree.nodes.len());
        assert_eq!(canonical_map.len(), base_tree.nodes.len());
        for (orig, upd) in base_tree.nodes.iter().zip(&rewritten.nodes) {
            assert_eq!(canonical_map.get(&orig.node_id()), Some(&orig.user_prompt));
            assert_ne!(upd.user_prompt, orig.user_prompt);
            validate_rewritten_utterance(&rewritten.world, upd, &upd.user_prompt)
                .expect("rewritten utterance must pass H=0 validation");
        }
    }

    let logged = seen_prompts.lock().unwrap();
    for prompt in logged.iter() {
        let language = ScenarioLanguage::ALL.into_iter().find(|lang| {
            prompt.starts_with(&format!("Target language: {} ({})\n", lang.full_name(), lang.iso_code()))
        }).expect("rewrite request names its target language");
        seen_langs.insert(language);
        for card in PersonaCard::ALL {
            if prompt.contains(card.slug()) && prompt.contains(card.luna_directive()) {
                seen_personas.insert(card.slug());
            }
        }
        for relic in FloorRelic::ALL {
            assert!(
                !prompt.contains(relic.slug()) && !prompt.contains(relic.luna_directive()),
                "FloorRelic {:?} leaked into luna_rewriter prompt: {prompt}",
                relic
            );
        }
        if prompt.contains("Active Roguelite Modifiers") {
            saw_modifier_header = true;
        }
    }
    drop(logged);
    assert_eq!(seen_langs, ScenarioLanguage::ALL.into_iter().collect());
    assert_eq!(
        seen_personas,
        PersonaCard::ALL
            .map(|card| card.slug())
            .into_iter()
            .collect()
    );
    assert!(
        saw_modifier_header,
        "ModifierCard directives must be formatted into Active Roguelite Modifiers block"
    );

    // Verify `CellPhone2Of3Misspelled` and `PastedSlackThread` style utterances pass `validate_rewritten_utterance`:
    let mod_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        scale_band: None,
        episode_index: 2,
        seed: 0xDEAD_BEEF,
        branch_factor: 1,
        max_depth: 1,
        max_total_nodes: 1,
        blind_schema: false,
        ..Default::default()
    }.materialize();
    let mut mod_node = mod_tree.nodes[0].clone();
    mod_node.session.actor.actor_traits = vec![
        ActorChannelCard::CellPhone2Of3Misspelled,
        ActorChannelCard::PastedSlackThread,
    ];
    mod_node.prompt_contract = portia_nursery::procedural_sql::PromptContract {
        required_identifiers: Vec::new(),
        required_literals: vec![portia_nursery::procedural_sql::SqlLiteralToken::int(104)],
        forbidden_literals: Vec::new(),
        target_cardinality: portia_nursery::procedural_sql::TargetCardinality::SingleRow,
    };
    validate_rewritten_utterance(
        &mod_tree.world,
        &mod_node,
        "[14:02] @alex: yo cn u plz chck recrd 104 nd lmk thr curnt vlue?\n[14:03] @sam: yeha plz luk up id 104 thx",
    )
    .expect("misspelled Slack snippet with exact IDs must pass H=0 utterance validation");

    // Verify all 4 `FloorRelic` cards are stripped from `format_active_modifiers_block` both alone
    // and alongside `ActorChannelCard`s (zero schema-floor spoilers in `seen_prompts`!):
    let mut floor_only_node = mod_tree.nodes[0].clone();
    floor_only_node.floor_relics = FloorRelic::ALL.to_vec();
    floor_only_node.session.actor.actor_traits.clear();
    floor_only_node.turn_hazards.clear();
    let (mut floor_mock, floor_seen) = MultilingualRewriteMock::new();
    rewrite_single_scenario_node(&mut floor_mock, "mock", &mod_tree.world, &floor_only_node, &[])
        .expect("floor-only node rewrite must succeed");

    let mut floor_plus_actor_node = floor_only_node;
    floor_plus_actor_node.session.actor.actor_traits = vec![ActorChannelCard::PoliteCasual];
    rewrite_single_scenario_node(
        &mut floor_mock,
        "mock",
        &mod_tree.world,
        &floor_plus_actor_node,
        &[],
    )
    .expect("floor + actor node rewrite must succeed");

    let floor_prompts = floor_seen.lock().unwrap();
    assert_eq!(floor_prompts.len(), 2);
    assert!(
        !floor_prompts[0].contains("Active Roguelite Modifiers"),
        "floor-only node must omit Active Roguelite Modifiers header: {}",
        floor_prompts[0]
    );
    assert!(
        floor_prompts[1].contains("Active Roguelite Modifiers")
            && floor_prompts[1].contains(ActorChannelCard::PoliteCasual.slug()),
        "actor trait must remain in Active Roguelite Modifiers block: {}",
        floor_prompts[1]
    );
    for prompt in floor_prompts.iter() {
        for relic in FloorRelic::ALL {
            assert!(
                !prompt.contains(relic.slug()) && !prompt.contains(relic.luna_directive()),
                "FloorRelic {:?} leaked into seen_prompts: {prompt}",
                relic
            );
        }
    }
}

#[test]
fn luna_rewriter_rejects_bare_sql_via_sqlparser_and_recovers_on_retry() {
    #[derive(Clone)]
    struct BareSqlThenNaturalMock {
        calls: Arc<Mutex<usize>>,
    }

    impl ChatCompletionTransport for BareSqlThenNaturalMock {
        fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
            let mut count = self.calls.lock().unwrap();
            *count += 1;
            if *count == 1 {
                Ok("{\"utterance\": \"SELECT id, status FROM records WHERE id = 42;\"}".to_string())
            } else {
                let retry_prompt = &req.messages.last().unwrap().content;
                assert!(
                    retry_prompt.contains("raw SQL statement"),
                    "retry feedback must explain bare-SQL violation: {retry_prompt:?}"
                );
                let intent = extract_intent_from_rewrite_request(req);
                Ok(serde_json::json!({
                    "utterance": format!("Please look up the requested record and tell me its current status — {intent}")
                })
                .to_string())
            }
        }
    }

    let base_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        scale_band: None,
        episode_index: 0,
        seed: 0xBA5E_5010,
        branch_factor: 1,
        max_depth: 1,
        max_total_nodes: 1,
        blind_schema: false,
        ..Default::default()
    }.materialize();
    let root = &base_tree.nodes[0];

    // Bare SQL queries and probe commands are rejected by H=0 AST checks, while natural
    // punctuation-free English imperatives beginning with "show ..." pass cleanly:
    assert!(validate_rewritten_utterance(&base_tree.world, root, "SHOW TABLES;").is_err());
    assert!(validate_rewritten_utterance(&base_tree.world, root, "DESCRIBE items;").is_err());
    validate_rewritten_utterance(
        &base_tree.world,
        root,
        &format!("show each cache control band once in ascending order — {}", root.user_prompt),
    )
    .expect("natural English sentence starting with 'show' must not trip ShowVariable false positive");
    assert!(validate_rewritten_utterance(
        &base_tree.world,
        root,
        "```sql\nSELECT * FROM items;\n```"
    )
    .is_err());

    let calls = Arc::new(Mutex::new(0usize));
    let mut mock = BareSqlThenNaturalMock {
        calls: Arc::clone(&calls),
    };
    let rewritten =
        rewrite_single_scenario_node(&mut mock, "gpt-5.3-codex-spark", &base_tree.world, root, &[])
            .expect("second attempt with natural prose must succeed");
    assert_eq!(*calls.lock().unwrap(), 2);
    assert!(rewritten.starts_with("Please look up the requested record and tell me its current status — "));
}

#[test]
fn luna_rewriter_enforces_strict_blind_schema_zero_identifier_leakage() {
    let blind_tree = BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        scale_band: None,
        episode_index: 1,
        seed: 0xB11D_5C4E,
        branch_factor: 2,
        max_depth: 2,
        max_total_nodes: 4,
        blind_schema: true,
        ..Default::default()
    }.materialize();
    let primary_tbl = blind_tree.world.all_table_names()[0].clone();
    let inv = blind_tree.world.identifier_inventory();

    // 1. Prompt sent to `luna` in `blind_schema` mode must NOT expose raw table or schema-specific column names:
    let (clean_mock, seen_prompts) = MultilingualRewriteMock::new();
    let clean_rw = SharedRewriteTransport::new(clean_mock, "gpt-5.3-codex-spark");
    let (_rewritten_tree, _) = rewrite_scenario_branch_tree(&blind_tree, None, &clean_rw, 2)
        .expect("clean blind_schema rewrite must succeed");
    for sent in seen_prompts.lock().unwrap().iter() {
        let leaks = portia_nursery::procedural_sql::SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
            sent, &inv.all_identifiers_lower(), &BTreeSet::new(),
        );
        assert!(leaks.is_empty(), "{leaks:?} in {sent}");
    }

    // 2. Rogue transport that leaks `primary_table` across both attempts is strictly rejected:
    #[derive(Clone)]
    struct LeakingMock {
        leaked_table: String,
    }
    impl ChatCompletionTransport for LeakingMock {
        fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
            let intent = extract_intent_from_rewrite_request(req);
            Ok(serde_json::json!({
                "utterance": format!("Please check the records stored inside {} right now — {intent}", self.leaked_table)
            })
            .to_string())
        }
    }

    let mut rogue = LeakingMock {
        leaked_table: primary_tbl.clone(),
    };
    let err = rewrite_single_scenario_node(
        &mut rogue,
        "gpt-5.3-codex-spark",
        &blind_tree.world,
        &blind_tree.nodes[0],
        &[],
    )
    .expect_err("rogue blind_schema table leak must fail after retry");
    assert!(
        err.to_string().contains("blind_schema utterance leaked"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn procedural_tree_sweep_and_oracle_capture_integrate_luna_rewriter_and_coroner() {
    let (mock_pass, _) = MultilingualRewriteMock::new();
    let rw_pass = SharedRewriteTransport::new(mock_pass, "gpt-5.3-codex-spark");

    // 1. `--self-check` with `luna` rewriter verifies shadow-SQLite oracle grading stays 100% intact:
    let pass_report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        seed: 0x77EE_101A,
        episodes: 1,
        branch_factor: 2,
        max_depth: 2,
        jobs: Some(2),
        self_check: true,
        rewriter: Some(rw_pass.clone()),
        luna_concurrency: 2,
        ..ProceduralTreeRunConfig::default()
    })
    .expect("luna-rewritten self-check sweep must succeed");
    assert_eq!(
        pass_report.rewriter_model.as_deref(),
        Some("gpt-5.3-codex-spark")
    );
    assert_eq!(pass_report.overall.passed, pass_report.overall.nodes);
    assert!(pass_report
        .episodes[0]
        .nodes
        .iter()
        .all(|n| n.canonical_intent.is_some()));

    // 2. Failing live worker with `rewriter` + `run_coroner: true` + `failures_jsonl`:
    let mock_worker = tempfile::NamedTempFile::new().expect("mock worker");
    std::fs::write(
        mock_worker.path(),
        r#"import json, sys
closing_label = False
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {"status": "runtime_metadata", "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}, "available_banks": []}
    elif op in ("reset_session", "prefill", "prefill_untraced", "begin_task"):
        if op == "reset_session": closing_label = False
        resp = {"status": "prefilled", "token_ids": [tid for batch in req["token_batches"] for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>", "token_ids": [248069]}
    elif op == "sample_token":
        phase = str(req.get("phase", "")).lower()
        if phase in ("modelabel", "mode_label"):
            token_id, piece = (60, "]") if closing_label else (22041, " Hold")
            closing_label = not closing_label
            resp = {"status": "sampled_token", "token_id": token_id, "token_piece": piece, "token_ids": [token_id]}
        elif phase in ("planbody", "plan_body"):
            resp = {"status": "sampled_token", "token_id": 198, "token_piece": "Stop immediately.\n", "token_ids": [1202, 198]}
        else:
            resp = {"status": "sampled_token", "token_id": 151668, "token_piece": "Cannot run right now.\n</to_user>", "token_ids": [2203, 2204]}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();
    let failures_jsonl = tempfile::NamedTempFile::new().expect("failures jsonl");
    let (mock_fail, _) = MultilingualRewriteMock::new();
    let fail_report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
        cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        worker_endpoint: portia_core::WorkerEndpointSpec::CustomShellStdio(format!("python3 -u {:?}", mock_worker.path())),
        seed: 0x77EE_FA11,
        episodes: 1,
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: Some(1),
        self_check: false,
        structural_only: true,
        rewriter: Some(SharedRewriteTransport::new(mock_fail, "gpt-5.3-codex-spark")),
        luna_concurrency: 2,
        run_coroner: true,
        failures_jsonl: Some(failures_jsonl.path().to_path_buf()),
        ..ProceduralTreeRunConfig::default()
    })
    .expect("failing sweep with coroner must return report");
    assert_eq!(fail_report.retained_failures.len(), 1);
    assert_eq!(fail_report.coroner_diagnoses.len(), 1);
    let diagnosis = &fail_report.coroner_diagnoses[0];
    assert_eq!(diagnosis.observed_mode, portia_core::Mode::Write);
    assert_eq!(diagnosis.expected_mode, portia_core::Mode::Read);
    let pkt = &fail_report.retained_failures[0];
    assert!(pkt.canonical_intent.is_some());
    assert!(pkt.coroner_diagnosis.is_some());
    assert!(pkt.replay_command.contains("--synth-user luna"));

    let jsonl_raw = std::fs::read_to_string(failures_jsonl.path()).unwrap();
    let parsed_pkt: ForensicFailurePacket =
        serde_json::from_str(jsonl_raw.lines().next().unwrap()).unwrap();
    assert_eq!(&parsed_pkt, pkt);

    // 3. `oracle_capture::procedural::build_procedural_work_units` rewrites CalibrationTrain prompts
    //    and groups 1 entire `ScenarioBranchTree` per `ProceduralHarvestWorkUnit`:
    let (units, eps, nodes) =
        portia_lab::test_support::build_procedural_work_units(
            portia_nursery::InteractionChannel::HumanColleague,
            None,
            1,
            DEFAULT_ORACLE_CAPTURE_SEED,
            None,
            Some(&rw_pass),
            2,
            false,
            portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        )
        .expect("oracle_capture procedural work units with luna rewriter");
    assert_eq!(eps, 1);
    use portia_nursery::procedural_sql::{DbProjectionOp::Dispatch, DispatchFrontier};
    let projections: Vec<_> = units.iter().map(|unit| unit.tree.world.operational().state.projection).collect();
    assert_eq!(projections, [
        Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false },
        Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: true },
        Dispatch { frontier: DispatchFrontier::ShiftComplete, observed_miss: false },
    ]);
    assert!(units.iter().all(|unit| unit.tree.world.seed() == units[0].tree.world.seed()));
    assert_eq!(units.iter().map(|unit| &unit.tree.tree_id).collect::<BTreeSet<_>>().len(), units.len());
    assert_eq!(
        nodes,
        units
            .iter()
            .map(|unit| unit.tree.nodes.len())
            .sum::<usize>()
    );
    for unit in units {
        assert!(unit.tree.nodes.iter().all(|node| node.scenario.arc == unit.tree.world.operational().story_arc()));
        assert_eq!(
            unit.node_ids,
            (0..unit.tree.nodes.len()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn loaded_blind_bank_allows_prompt_only_rewrites() -> anyhow::Result<()> {
    use portia_lab::test_support::BankSchemaRequest;
    use portia_lab::nursery_cmd::scenario_tree::build_eval_scenario_bank;
    let (mock, requests) = MultilingualRewriteMock::new();
    let rw = SharedRewriteTransport::new(mock, "mock");
    let bank = build_eval_scenario_bank(None, None, 1, None, 431, 3, 2, 8, true, None, 1, None)?;
    let tree = &bank.trees[0];
    let selected = BTreeSet::from([0]);
    let (mut rendered, canonical) = portia_lab::test_support::prepare_bank_tree(
        &bank,
        tree.clone(), Some(&selected), BankSchemaRequest::RequireBlind, Some(&rw), 1, None,
    )?;
    assert!(!requests.lock().unwrap().is_empty());
    assert_ne!(rendered.nodes[0].user_prompt, tree.nodes[0].user_prompt);
    assert_eq!(canonical[&0], tree.nodes[0].user_prompt);
    rendered.nodes[0].user_prompt.clone_from(&tree.nodes[0].user_prompt);
    assert_eq!(&rendered, tree);
    Ok(())
}

#[test]
fn bank_bound_sweeps_preserve_named_rooms_and_independent_playtests_can_derive_blind_rooms() {
    use portia_lab::test_support::BankSchemaRequest;
    use portia_lab::nursery_cmd::scenario_tree::{build_eval_scenario_bank, NurseryScenarioBankJson};
    use portia_nursery::procedural_sql::NurseryDialect;
    let (mock, requests) = MultilingualRewriteMock::new();
    let rw = SharedRewriteTransport::new(mock, "mock");
    let mut bank =
        build_eval_scenario_bank(None, None, 1, None, 431, 3, 2, 8, false, Some(&rw), 1, None)
            .unwrap();
    // Emulate a stored named operational commission and its cached rewrite.
    let tree = &mut bank.trees[0];
    let physical = tree.world.all_table_names()[0].clone();
    let canonicals = bank
        .canonical_intents_by_tree
        .get_mut(&tree.tree_id)
        .unwrap();
    for node in &mut tree.nodes {
        node.session.actor.schema_visibility =
            portia_nursery::procedural_sql::SchemaVisibility::NamedIdentifiers;
        node.prompt_contract.required_identifiers.push(
            portia_nursery::procedural_sql::RequiredIdent::verbatim(&physical),
        );
        let named = format!(
            "{} Inspect `{}`.",
            node.canonical_spec.as_ref().unwrap(),
            physical
        );
        node.canonical_spec = Some(named.clone());
        canonicals.insert(node.node_id(), named);
        node.user_prompt.push_str(&format!(" Use `{physical}`."));
    }
    let bank: NurseryScenarioBankJson =
        serde_json::from_slice(&serde_json::to_vec(&bank).unwrap()).unwrap();
    requests.lock().unwrap().clear();
    let tree = bank.trees[0].clone();
    let stored = bank.canonical_intents_by_tree[&tree.tree_id].clone();
    let (replayed, canonical) = portia_lab::test_support::prepare_bank_tree(&bank, tree.clone(), None, BankSchemaRequest::Recorded, Some(&rw), 1, None)
        .unwrap();
    assert_eq!(replayed, tree);
    assert_eq!(canonical, stored);
    assert!(requests.lock().unwrap().is_empty());
    for dialect in [NurseryDialect::Sqlite, NurseryDialect::Postgres] {
        let error = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            dialect,
            loaded_bank: Some(bank.clone()),
            only_node: Some(0),
            blind_schema: true,
            self_check: true,
            rewriter: Some(rw.clone()),
            ..ProceduralTreeRunConfig::default()
        }).unwrap_err().to_string();
        assert!(error.contains("Bank-bound runs require the stored schema visibility"), "{error}");
        assert!(requests.lock().unwrap().is_empty());
    }
    let error = portia_lab::test_support::prepare_bank_tree(&bank, tree.clone(), None, BankSchemaRequest::DeriveBlindPlaytest, None, 1, None).unwrap_err().to_string();
    assert!(error.contains(&format!("tree_id={} node_id=0", tree.tree_id)));
    assert!(error.contains("--act three-act --seed 431 --blind-schema"));
    assert!(error.contains("--bank-only --save-bank-json \"$(mktemp -d)/blind-bank.json\""));
    let (blind, canonical) = portia_lab::test_support::prepare_bank_tree(&bank, tree, None, BankSchemaRequest::DeriveBlindPlaytest, Some(&rw), 1, None)
        .unwrap();
    assert!(blind.nodes.iter().all(|n| n.is_blind_schema()));
    assert!(!requests.lock().unwrap().is_empty());
    let inventory = blind.world.identifier_inventory();
    for text in canonical.values().chain(requests.lock().unwrap().iter()) {
        assert!(
            inventory
                .tables_lower
                .iter()
                .all(|ident| !text.to_ascii_lowercase().contains(ident)),
            "{text}"
        );
    }
    assert_ne!(canonical, stored);
}

#[test]
fn blind_act_and_calibration_roots_withhold_identifiers_before_luna() {
    use portia_lab::nursery_cmd::{build_act_trees_for_filter, NurseryActFilter};
    use portia_nursery::procedural_sql::{calibration_corpus, SchemaVisibility};
    let mut trees = build_act_trees_for_filter(NurseryActFilter::ThreeAct, 41, true);
    assert_eq!(trees.iter().map(|t| t.nodes.len()).sum::<usize>(), 216);
    trees.extend(calibration_corpus(
        None,
        4,
        42,
        Some(SchemaVisibility::BlindDomainConcepts),
    ));
    let bank_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
    for name in [
        "eval_standard_216n.json",
        "eval_standard_subagent_216n.json",
        "eval_multilingual_colleague_216n.json",
        "calibration_operational_24w_colleague.json",
        "calibration_operational_24w_subagent.json",
    ] {
        trees.extend(portia_lab::load_scenario_bank_json(&bank_dir.join(name)).unwrap().trees);
    }
    for tree in trees {
        let inventory = tree.world.identifier_inventory().all_identifiers_lower();
        for node in &tree.nodes {
            assert!(node.is_blind_schema());
            if let Some(parent) = node.parent_node_id() {
                // A calibration child may narrow SQLite access while preserving the caller and its visibility.
                let prior = &tree.nodes[parent].session;
                assert_eq!(node.session.actor, prior.actor);
                assert_eq!(node.session.channel, prior.channel);
            }
            let wire = portia_runtime::format_user_prompt_envelope(&node.user_prompt);
            let leaks = portia_nursery::procedural_sql::SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                &wire, &inventory, &BTreeSet::new(),
            );
            assert!(
                leaks.is_empty(),
                "{} room {} leaked {leaks:?}",
                tree.tree_id,
                node.node_id()
            );
        }
    }
}

#[test]
fn rejected_canary_avoids_deferred_rewrites_and_retains_failures_when_coroner_errors() -> Result<()>
{
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Clone)]
    struct RejectDeferred {
        inner: MultilingualRewriteMock,
        allowed: Arc<BTreeSet<String>>,
        serve_deferred: Arc<AtomicBool>,
        calls: Arc<Mutex<Vec<String>>>,
        diagnoses: Arc<AtomicUsize>,
    }
    impl ChatCompletionTransport for RejectDeferred {
        fn complete_chat(&mut self, request: &ChatCompletionRequest) -> Result<String> {
            if request
                .messages
                .last()
                .unwrap()
                .content
                .contains("Return the strict JSON diagnosis object.")
            {
                self.diagnoses.fetch_add(1, Ordering::SeqCst);
                anyhow::bail!("coroner unavailable");
            }
            let intent = extract_intent_from_rewrite_request(request);
            self.calls.lock().unwrap().push(intent.clone());
            anyhow::ensure!(
                self.allowed.contains(&intent) || self.serve_deferred.load(Ordering::SeqCst),
                "deferred rewrite service unavailable"
            );
            self.inner.complete_chat(request)
        }
    }
    let mut bank = build_eval_scenario_bank(
        Some(NurseryActFilter::Development),
        None,
        4,
        None,
        DEFAULT_NURSERY_TREE_SEED,
        1,
        1,
        12,
        false,
        None,
        1,
        None,
    )?;
    let plan = select_stratified_canary_slice(&bank.trees)?;
    let mut allowed = BTreeSet::new();
    let mut all_intents = BTreeSet::new();
    for tree in &mut bank.trees {
        for (_, target) in plan
            .targets
            .keys()
            .filter(|(ep, _)| *ep == tree.episode_index)
        {
            for room in tree.lineage_to(*target)? {
                allowed.insert(
                    room.canonical_spec
                        .as_ref()
                        .unwrap_or(&room.user_prompt)
                        .clone(),
                );
            }
        }
        for room in &mut tree.nodes {
            all_intents.insert(
                room.canonical_spec
                    .as_ref()
                    .unwrap_or(&room.user_prompt)
                    .clone(),
            );
            if room
                .reference_steps
                .iter()
                .any(|step| step.mode == Mode::Ask)
            {
                room.reference_steps.last_mut().unwrap().payload =
                    "RETURN empty\nSummary: No matching rows.".into();
            }
        }
    }
    assert!(all_intents.len() > allowed.len());
    let allowed = Arc::new(allowed);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let diagnoses = Arc::new(AtomicUsize::new(0));
    let serve_deferred = Arc::new(AtomicBool::new(false));
    let mock = RejectDeferred {
        inner: MultilingualRewriteMock::new().0,
        allowed: Arc::clone(&allowed),
        serve_deferred: Arc::clone(&serve_deferred),
        calls: Arc::clone(&calls),
        diagnoses: Arc::clone(&diagnoses),
    };
    let failures = tempfile::NamedTempFile::new()?;
    let config = ProceduralTreeRunConfig {
        loaded_bank: Some(bank),
        self_check: true,
        jobs: Some(3),
        run_coroner: true,
        rewriter: Some(SharedRewriteTransport::new(mock, "mock")),
        failures_jsonl: Some(failures.path().into()),
        canary_gate_mode: CanaryGateMode::BeforeFullSweep(Default::default()),
        ..Default::default()
    };
    let report = run_procedural_nursery_tree_sweep(&config)?;
    let decision = report.canary_gate.unwrap();
    assert!(!decision.passed);
    assert_eq!((decision.scored_rooms, decision.passed_rooms), (6, 4));
    assert!(diagnoses.load(Ordering::SeqCst) > 0);
    assert!(report.coroner_diagnoses.is_empty());
    assert_eq!(report.retained_failures.len(), 2);
    assert_eq!(std::fs::read_to_string(failures.path())?.lines().count(), 2);
    assert_eq!(
        &calls
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        allowed.as_ref()
    );
    serve_deferred.store(true, Ordering::SeqCst);
    calls.lock().unwrap().clear();
    let relaxed = ProceduralTreeRunConfig {
        run_coroner: false,
        canary_gate_mode: CanaryGateMode::BeforeFullSweep(CanaryThresholds {
            min_passed_rooms: 4,
            ..Default::default()
        }),
        ..config
    };
    let resumed = run_procedural_nursery_tree_sweep(&relaxed)?;
    assert!(resumed.canary_gate.unwrap().passed);
    assert_eq!(resumed.overall.nodes, 12);
    assert!(resumed
        .episodes
        .iter()
        .flat_map(|episode| &episode.nodes)
        .all(|node| node.canonical_intent.is_some()));
    assert_eq!(
        calls
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        all_intents
    );
    Ok(())
}
