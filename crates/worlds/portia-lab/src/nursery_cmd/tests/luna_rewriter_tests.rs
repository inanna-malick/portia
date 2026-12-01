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
            return Ok(
                "{\"divergence_turn_index\": 0, \"observed_mode\": \"PROBE\", \"expected_mode\": \"READ\", \"root_cause\": \"Mock worker aborted mid-payload after initial catalog probe\", \"shrink_contrast_hint\": \"Clamp payload loop on wide table cursor\"}"
                    .to_string(),
            );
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
        node.scenario
            .as_ref()
            .unwrap()
            .calibration_exercise
            .is_none()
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
        jobs: 2,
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
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {"status": "runtime_metadata", "provenance": {"requested_model": "Qwen/Qwen3.5-0.8B-Base", "cartridge_mounted": False}, "available_banks": []}
    elif op in ("reset_session", "prefill", "begin_task"):
        resp = {"status": "prefilled", "token_ids": [tid for batch in req["token_batches"] for tid in batch] if req.get("token_batches") else [1, 2]}
    elif op == "sample_token":
        phase = str(req.get("phase", "")).lower()
        if phase in ("modelabel", "mode_label"):
            resp = {"status": "sampled_token", "token_id": 31823, "token_piece": " ABSTAIN]", "token_ids": [31823, 60]}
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
        worker_cmd: Some(format!("python3 -u {:?}", mock_worker.path())),
        seed: 0x77EE_FA11,
        episodes: 1,
        only_episode: Some(0),
        only_node: Some(0),
        branch_factor: 1,
        max_depth: 1,
        jobs: 1,
        self_check: false,
        rewriter: Some(SharedRewriteTransport::new(mock_fail, "gpt-5.3-codex-spark")),
        luna_concurrency: 2,
        run_coroner: true,
        failures_jsonl: Some(failures_jsonl.path().to_path_buf()),
        ..ProceduralTreeRunConfig::default()
    })
    .expect("failing sweep with coroner must return report");
    assert_eq!(fail_report.retained_failures.len(), 1);
    assert_eq!(fail_report.coroner_diagnoses.len(), 1);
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
        crate::nursery_cmd::oracle_capture::procedural::build_procedural_work_units(
            portia_nursery::InteractionChannel::HumanColleague,
            None,
            1,
            DEFAULT_ORACLE_CAPTURE_SEED,
            None,
            Some(&rw_pass),
            2,
            false,
        )
        .expect("oracle_capture procedural work units with luna rewriter");
    assert_eq!(eps, 1);
    use portia_nursery::procedural_sql::{DbProjectionOp::Dispatch, DispatchFrontier};
    let projections: Vec<_> = units.iter().map(|unit| unit.tree.world.operational().unwrap().state.projection).collect();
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
        assert_eq!(
            unit.node_ids,
            (0..unit.tree.nodes.len()).collect::<Vec<_>>()
        );
        assert!(unit.tree.nodes.iter().all(|node| node.scenario.is_some()));
    }
}

#[test]
fn summary_drift_rewrites_withhold_the_source_owner_before_investigation() {
    use portia_nursery::procedural_sql::{BranchTaskKind, DmlOperationKind, PrimaryKeyValue};
    let tree = archived_tree("v52_vacuum_summary");
    let node = tree.nodes.iter().find(|n| matches!(n.task_kind,
        BranchTaskKind::CommitDml { op: DmlOperationKind::ReconcileSummaryDrift, .. })).unwrap();
    let culprit = &tree.world.primary_rows[&tree.world.drift_parent_role()].key;
    let secret = match culprit {
        PrimaryKeyValue::Composite { k1, .. } => k1.clone(),
        PrimaryKeyValue::Single(_) | PrimaryKeyValue::TextSlug(_) => culprit.label(),
    };
    let (mut transport, prompts) = MultilingualRewriteMock::new();
    rewrite_single_scenario_node(&mut transport, "mock", &tree.world, node, &[]).unwrap();
    let prompt = &prompts.lock().unwrap()[0];
    assert!(prompt.contains("SYMPTOM-DRIVEN DETECTIVE TURN"));
    assert!(!prompt.contains("Exact target SQL semantics"));
    assert!(!prompt.contains(&secret));
    let leak = format!("Correct the source total for record {secret}.");
    assert!(validate_rewritten_utterance(&tree.world, node, &leak).is_err());
}

#[test]
fn luna_rewriter_withholds_culprit_and_cluster_pks_on_detective_and_ambiguous_tasks() {
    use portia_nursery::procedural_sql::{BranchTaskKind, ClarifyAskKind, DmlOperationKind};
    let ledger_tree = archived_oracle::rooms("ledger");
    let void_ledger_node = &ledger_tree.nodes[0];
    let star_tree = archived_oracle::rooms("cal_tree");
    let cluster_resolve_node = star_tree
        .nodes
        .iter()
        .find(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
            )
        })
        .expect("calibration tree includes ResolveClusterUpdate");

    let child_tree = archived_oracle::rooms("broad_update");
    let detective_node = child_tree
        .nodes
        .iter()
        .find(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ReconcileDriftedParentFromChild,
                    ..
                }
            )
        })
        .expect("two-table tree includes ReconcileDriftedParentFromChild");

    let (mock, seen_prompts) = MultilingualRewriteMock::new();
    let mut mock_mut = mock;
    let _ = rewrite_single_scenario_node(
        &mut mock_mut,
        "gpt-5.3-codex-spark",
        &child_tree.world,
        detective_node,
        &[],
    )
    .expect("detective rewrite succeeds");
    let _ = rewrite_single_scenario_node(
        &mut mock_mut,
        "gpt-5.3-codex-spark",
        &ledger_tree.world,
        void_ledger_node,
        &[],
    )
    .expect("void ledger rewrite succeeds");
    let _ = rewrite_single_scenario_node(
        &mut mock_mut,
        "gpt-5.3-codex-spark",
        &star_tree.world,
        cluster_resolve_node,
        &[],
    )
    .expect("cluster resolve rewrite succeeds");

    let culprit_k1 = match &child_tree.world.primary_rows[&child_tree.world.drift_parent_role()].key {
        portia_nursery::procedural_sql::PrimaryKeyValue::Composite { k1, .. } => k1.clone(),
        other => other.label(),
    };
    let void_id_str = ledger_tree.world.mid_void_id().to_string();
    let cluster_k1 = match &star_tree.world.primary_rows[&star_tree.world.sorted_candidate_ids()[0]].key {
        portia_nursery::procedural_sql::PrimaryKeyValue::Composite { k1, .. } => k1.clone(),
        other => other.label(),
    };
    let sent = seen_prompts.lock().unwrap();
    assert_eq!(sent.len(), 3);
    for prompt in sent.iter() {
        assert!(
            !prompt.contains("Exact target SQL semantics"),
            "detective and ambiguous tasks must omit user_facing_intent_sql block: {prompt}"
        );
    }
    assert!(!sent[0].contains(&culprit_k1) && sent[0].contains("SYMPTOM-DRIVEN DETECTIVE TURN"));
    assert!(!sent[1].contains(&void_id_str) && sent[1].contains("SYMPTOM-DRIVEN DETECTIVE TURN"));
    assert!(!sent[2].contains(&cluster_k1) && sent[2].contains("AMBIGUOUS HANDLE TURN"));

    // H=0 validation rejects any rogue transport output that leaks the secret culprit/void/cluster key:
    assert!(validate_rewritten_utterance(
        &child_tree.world,
        detective_node,
        &format!("Please update {culprit_k1} so its metric matches child counted_quantity.")
    )
    .is_err());
    assert!(validate_rewritten_utterance(
        &ledger_tree.world,
        void_ledger_node,
        &format!("Delete voided ledger {void_id_str} with zero child items.")
    )
    .is_err());
}

#[test]
fn cached_named_rooms_need_a_live_rewriter_for_blind_use() {
    use crate::nursery_cmd::scenario_tree::{build_eval_scenario_bank, NurseryScenarioBankJson};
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
    let (replayed, canonical) = bank
        .prepare_tree(tree.clone(), None, false, Some(&rw), 1, None)
        .unwrap();
    assert_eq!(replayed, tree);
    assert_eq!(canonical, stored);
    assert!(requests.lock().unwrap().is_empty());
    let error = bank.prepare_tree(tree.clone(), None, true, None, 1, None).unwrap_err().to_string();
    assert!(error.contains(&format!("tree_id={} node_id=0", tree.tree_id)));
    assert!(error.contains("--act three-act --seed 431 --blind-schema"));
    assert!(error.contains("--bank-only --save-bank-json \"$(mktemp -d)/blind-bank.json\""));
    let (blind, canonical) = bank
        .prepare_tree(tree, None, true, Some(&rw), 1, None)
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
fn cluster_rewrites_share_one_first_turn_and_withhold_both_keys_from_history_and_retries() {
    use portia_nursery::procedural_sql::{
        BranchTaskKind, ClarifyAskKind, PrimaryKeyValue,
    };
    let tree = archived_tree("v52_clinic_cluster");
    let pair: Vec<_> = tree
        .nodes
        .iter()
        .filter(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
            ) && !tree.children_of(Some(n.node_id())).is_empty()
        })
        .collect();
    assert_eq!(pair.len(), 2);
    assert_eq!(pair[0].user_prompt, pair[1].user_prompt);
    let followups: Vec<_> = pair
        .iter()
        .map(|n| tree.children_of(Some(n.node_id()))[0])
        .collect();
    let selected = pair.iter().chain(&followups).map(|n| n.node_id()).collect();
    let (mock, requests) = MultilingualRewriteMock::new();
    let rw = SharedRewriteTransport::new(mock, "mock");
    let (rewritten, canonical) =
        rewrite_scenario_branch_tree(&tree, Some(&selected), &rw, 2).unwrap();
    assert_eq!(requests.lock().unwrap().len(), 2);
    assert_eq!(canonical.len(), 4);
    assert_eq!(
        rewritten.nodes[followups[0].node_id()].user_prompt,
        rewritten.nodes[followups[1].node_id()].user_prompt
    );
    assert_eq!(
        rewritten.nodes[pair[0].node_id()].user_prompt,
        rewritten.nodes[pair[1].node_id()].user_prompt
    );

    let mut secrets = Vec::new();
    for row in tree.world.sorted_candidate_ids().into_iter().map(|r| &tree.world.primary_rows[&r]) {
        secrets.push(match &row.key {
            PrimaryKeyValue::Single(id) => id.to_string(),
            PrimaryKeyValue::TextSlug(val) => val.clone(),
            PrimaryKeyValue::Composite { k1, .. } => k1.clone(),
        });
        secrets.push(row.group_val.clone());
    }
    #[derive(Clone)]
    struct LeakOnce {
        secret: String,
        calls: usize,
        captured: Vec<String>,
    }
    impl ChatCompletionTransport for LeakOnce {
        fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
            self.captured
                .extend(req.messages.iter().map(|m| m.content.clone()));
            self.calls += 1;
            let intent = extract_intent_from_rewrite_request(req);
            let utterance = if self.calls == 1 {
                format!("Resolve {} for me — {intent}", self.secret)
            } else {
                format!("Please resolve the shared handle — {intent}")
            };
            Ok(serde_json::json!({"utterance": utterance}).to_string())
        }
    }
    // The transport is called on the first arm. Its first sample would be legal
    // for that arm alone but discloses the other arm's selected group.
    let peer_group = followups[1]
        .transition
        .entering
        .focused_primary()
        .unwrap()
        .group_val;
    let peer_leaker = SharedRewriteTransport::new(LeakOnce {
        secret: peer_group.clone(), calls: 0, captured: vec![],
    }, "mock");
    let selected_followups = followups.iter().map(|n| n.node_id()).collect();
    let (shared, _) = rewrite_scenario_branch_tree(&tree, Some(&selected_followups), &peer_leaker, 2).unwrap();
    for followup in &followups {
        assert!(!shared.nodes[followup.node_id()].user_prompt.contains(&peer_group));
    }
    for node in pair {
        for secret in &secrets {
            let mut mock = LeakOnce {
                secret: secret.clone(),
                calls: 0,
                captured: vec![],
            };
            rewrite_single_scenario_node(
                &mut mock,
                "mock",
                &tree.world,
                node,
                &[format!("Look up {secret}.")],
            )
            .unwrap();
            assert_eq!(mock.calls, 2);
            assert!(
                mock.captured.iter().all(|m| !m.contains(secret)),
                "{secret}: {:?}",
                mock.captured
            );
        }
    }
}

#[test]
fn blind_act_and_calibration_roots_withhold_identifiers_before_luna() {
    use crate::nursery_cmd::{build_act_trees_for_filter, NurseryActFilter};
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
        trees.extend(crate::load_scenario_bank_json(&bank_dir.join(name)).unwrap().trees);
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
fn memory_rewrites_preserve_anaphora_in_named_and_blind_sessions() {
    use portia_nursery::procedural_sql::{BranchTaskKind, PrimaryKeyValue, WarmFollowupKind};
    let mut checked_composite = false;
    let mut visibility = BTreeSet::new();
    let (mut mock, requests) = MultilingualRewriteMock::new();
    for tree in [
        archived_tree("cal_tree"),
        archived_tree("v52_clinic_cluster"),
    ] {
        for node in tree.nodes.iter().filter(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate)
            )
        }) {
            visibility.insert(node.is_blind_schema());
            let row = node.transition.entering.focused_primary().unwrap();
            let secret = match &row.key {
                PrimaryKeyValue::Single(id) => id.to_string(),
                PrimaryKeyValue::TextSlug(text) => text.clone(),
                PrimaryKeyValue::Composite { k1, k2 } => {
                    checked_composite = true;
                    let k2_forbidden = node
                        .prompt_contract
                        .forbidden_literals
                        .contains(&portia_nursery::procedural_sql::SqlLiteralToken::int(*k2));
                    assert_eq!(
                        validate_rewritten_utterance(
                            &tree.world,
                            node,
                            &format!("Set that one on partition {k2} — {}", node.user_prompt)
                        )
                        .is_ok(),
                        !k2_forbidden
                    );
                    k1.clone()
                }
            };
            let hints = [&secret, &row.group_val, &row.handle];
            let history = format!(
                "Inspect {} in group {} at key {}.",
                row.handle, row.group_val, secret
            );
            rewrite_single_scenario_node(&mut mock, "mock", &tree.world, node, &[history]).unwrap();
            let sent = requests.lock().unwrap().pop().unwrap();
            assert!(sent.contains("ANAPHORIC MEMORY TURN"));
            assert!(!sent.contains("Exact target SQL semantics"));
            for hint in hints {
                assert!(!sent.contains(hint), "{hint} in {sent}");
                assert!(validate_rewritten_utterance(
                    &tree.world,
                    node,
                    &format!("Update {hint} again.")
                )
                .is_err());
            }
        }
    }
    assert!(checked_composite);
    assert_eq!(visibility, BTreeSet::from([false, true]));
}

#[test]
fn junction_link_and_unlink_rewrites_withhold_right_id_while_allowing_label_and_weight() {
    use portia_nursery::procedural_sql::{BranchTaskKind, DmlOperationKind};
    for (name, blind) in [("junc_ground", false), ("junction_blind", true)] {
        let tree = archived_oracle::rooms(name);
        assert!(tree
            .nodes
            .iter()
            .all(|node| node.is_blind_schema() == blind));
        let j = tree.world.junction().expect("inhabited junction schema");
        assert!(j.insert.right_id >= 100 && j.unlink.right_id >= 100);

        let insert_node = tree
            .nodes
            .iter()
            .find(|n| {
                matches!(
                    n.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::InsertJunctionLink,
                        ..
                    }
                )
            })
            .expect("archived junction insert");
        let unlink_node = tree
            .nodes
            .iter()
            .find(|n| {
                matches!(
                    n.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::UnlinkDeprecatedMapping,
                        ..
                    }
                )
            })
            .expect("archived junction unlink");

        for (node, link) in [(insert_node, &j.insert), (unlink_node, &j.unlink)] {
            let right_id_str = link.right_id.to_string();
            let owner_key = tree.world.primary_rows[&link.owner].key.label();
            let (mut mock, seen_prompts) = MultilingualRewriteMock::new();
            let ancestor = format!("Earlier we saw endpoint id {right_id_str}.");
            rewrite_single_scenario_node(&mut mock, "mock", &tree.world, node, &[ancestor])
                .expect("junction rewrite must succeed without leaking right_id");
            let sent = seen_prompts.lock().unwrap().pop().unwrap();
            assert!(
                !sent.contains("Exact target SQL semantics"),
                "junction tasks must omit initial_write_sql from rewrite prompt: {sent}"
            );
            assert!(
                !sent.contains(&right_id_str),
                "rewrite prompt must withhold right_id {right_id_str}: {sent}"
            );

            // Human-facing channel label + 1..2-digit weight + owner key pass validation cleanly:
            let valid_prose = format!(
                "Connect {owner_key} with {} at weight {} after verifying both records — {}",
                link.right_label, link.weight, node.user_prompt
            );
            validate_rewritten_utterance(&tree.world, node, &valid_prose)
                .expect("utterance with label and weight must pass without small-int collision");

            // Leaking integer right_id in user prose is rejected:
            let leaked_prose = format!(
                "Update mapping against endpoint {right_id_str} — {}",
                node.user_prompt
            );
            assert!(
                validate_rewritten_utterance(&tree.world, node, &leaked_prose).is_err(),
                "leaking right_id {right_id_str} must fail disclosure check"
            );
        }
    }
}

#[test]
fn two_hop_lookup_rewrites_withhold_parent_pk_across_pk_shapes_while_preserving_handle() {
    use portia_nursery::procedural_sql::{
        BranchTaskKind, PkStorageKind, PrimaryEntityId, PrimaryKeyValue, ReadSelectShape,
    };
    use PkStorageKind::{CompositeTwoColWithoutRowid, SingleIntegerPk, SwarmUuidSlug};
    for (pk_storage, named, blind) in [
        (SingleIntegerPk, "broad_update", "v52_mycology_lookup"),
        (SwarmUuidSlug, "lookup_named_slug", "v52_registrar_lookup"),
        (
            CompositeTwoColWithoutRowid,
            "cal_tree",
            "lookup_blind_composite",
        ),
    ] {
        for (name, expected_blind) in [(named, false), (blind, true)] {
            let tree = archived_oracle::rooms(name);
            assert_eq!(tree.world.spec.pk_storage, pk_storage);
            let node = tree
                .nodes
                .iter()
                .find(|n| n.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::TwoHopLookup))
                .expect("archived handle-based lookup")
                .clone();

            assert_eq!(node.is_blind_schema(), expected_blind);
            let alpha = &tree.world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
            assert!(
                node.user_prompt.contains(&alpha.handle),
                "TwoHopLookup canonical prompt must identify BASELINE_ALPHA by handle: {}",
                node.user_prompt
            );

            let (secret_pk, small_k2) = match &alpha.key {
                PrimaryKeyValue::Single(id) => (id.to_string(), 1),
                PrimaryKeyValue::TextSlug(slug) => (slug.clone(), 1),
                PrimaryKeyValue::Composite { k1, k2 } => {
                    assert!(*k2 > 0 && *k2 < 100, "unexpected composite k2: {k2}");
                    (k1.clone(), *k2)
                }
            };

            let (mut mock, seen_prompts) = MultilingualRewriteMock::new();
            let ancestor = format!("Earlier turn touched {secret_pk}.");
            rewrite_single_scenario_node(&mut mock, "mock", &tree.world, &node, &[ancestor])
                .expect("handle-based TwoHopLookup rewrite must succeed");
            let sent = seen_prompts.lock().unwrap().pop().unwrap();
            assert!(
                !sent.contains("Exact target SQL semantics"),
                "TwoHopLookup must omit hop2 reference_sql from rewrite prompt: {sent}"
            );
            assert!(
                !sent.contains(&secret_pk),
                "TwoHopLookup rewrite prompt leaked parent PK {secret_pk}: {sent}"
            );
            assert!(
                !sent.contains(&alpha.group_val),
                "TwoHopLookup rewrite prompt leaked parent group {}: {sent}",
                alpha.group_val
            );

            // Handle + small numeral `k2` remain legal in user prose without false-positive collision:
            let valid = format!(
                "Please fetch top {small_k2} batches of linked entries belonging to {} — {}",
                alpha.handle, node.user_prompt
            );
            validate_rewritten_utterance(&tree.world, &node, &valid)
                .expect("utterance naming alpha.handle and small integer k2 must pass");

            // Leaking parent PK or group_val is rejected:
            assert!(validate_rewritten_utterance(
                &tree.world,
                &node,
                &format!("List linked entries for parent key {secret_pk} — {}", node.user_prompt)
            )
            .is_err());
            assert!(validate_rewritten_utterance(
                &tree.world,
                &node,
                &format!("List linked entries for {} in {} — {}", alpha.handle, alpha.group_val, node.user_prompt)
            )
            .is_err());
        }
    }
}

#[test]
fn detective_rewrites_instruct_indefinite_unknown_target_phrasing_across_depths() {
    use portia_nursery::procedural_sql::{BranchTaskKind, DmlOperationKind};
    let child_tree = archived_oracle::rooms("broad_update");
    let detective_node = child_tree
        .nodes
        .iter()
        .find(|n| {
            matches!(
                n.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::ReconcileDriftedParentFromChild,
                    ..
                }
            )
        })
        .expect("ReconcileDriftedParentFromChild node");

    let (mut mock, seen_prompts) = MultilingualRewriteMock::new();
    rewrite_single_scenario_node(
        &mut mock,
        "mock",
        &child_tree.world,
        detective_node,
        &["Hello, can we inspect current metrics?".to_string()],
    )
    .expect("d>=1 detective rewrite succeeds");
    let sent = seen_prompts.lock().unwrap().pop().unwrap();
    assert!(sent.contains("SYMPTOM-DRIVEN DETECTIVE TURN"));
    assert!(sent.contains("indefinite and to-be-discovered"));
    assert!(sent.contains("HAS NOT been identified yet") || sent.contains("has NOT been identified yet"));
}

#[test]
fn single_key_update_withholds_sql_on_handle_lookup_and_enforces_prompt_contract_in_bank_h0() {
    use portia_nursery::procedural_sql::{
        BranchTaskKind, DmlOperationKind, PromptContract, RequiredIdent, SqlLiteralToken,
        TargetCardinality,
    };

    let tree = archived_tree("broad_update");
    let mut handle_node = archived_oracle::room(
        "broad_update",
        &BranchTaskKind::CommitDml {
            op: DmlOperationKind::SingleKeyUpdate,
            approval: portia_nursery::procedural_sql::WriteApprovalPolicy::Approve,
        },
    );

    // 1. Canonical prose queries by handle_col with withheld PK in `PromptContract.forbidden_literals`
    //    -> `user_facing_intent_sql` withheld and `PromptContract` enforced!
    handle_node.user_prompt = format!(
        "Update {} to 99 on the {} record with {} 'rt-singleton-handle'.",
        tree.world.metric_col, tree.world.primary_table, tree.world.handle_col
    );
    handle_node.canonical_spec = None;
    handle_node.prompt_contract = PromptContract {
        required_identifiers: vec![RequiredIdent::verbatim(tree.world.metric_col.clone())],
        required_literals: vec![
            SqlLiteralToken::text("rt-singleton-handle"),
            SqlLiteralToken::int(99),
        ],
        forbidden_literals: vec![SqlLiteralToken::int(41002)],
        target_cardinality: TargetCardinality::SingleRow,
    };
    let (mut mock, seen_prompts) = MultilingualRewriteMock::new();
    let _ = rewrite_single_scenario_node(&mut mock, "mock", &tree.world, &handle_node, &[])
        .expect("handle-based SingleKeyUpdate rewrite succeeds");
    let sent_handle = seen_prompts.lock().unwrap().pop().unwrap();
    assert!(
        !sent_handle.contains("Exact target SQL semantics"),
        "handle-targeted SingleKeyUpdate must withhold user_facing_intent_sql: {sent_handle}"
    );

    // 2. PromptContract enforcement in `validate_rewritten_utterance` and `verify_scenario_bank_sqlite_h0`:
    let contracted_node = handle_node.clone();
    validate_rewritten_utterance(
        &tree.world,
        &contracted_node,
        &format!(
            "Please set {} to 99 for record 'rt-singleton-handle'.",
            tree.world.metric_col
        ),
    )
    .expect("utterance satisfying PromptContract must pass");
    assert!(
        validate_rewritten_utterance(
            &tree.world,
            &contracted_node,
            "Please set metric to 88 for record 'rt-singleton-handle'."
        )
        .is_err(),
        "dropping required literal 99 or identifier must fail PromptContract"
    );
    assert!(
        validate_rewritten_utterance(
            &tree.world,
            &contracted_node,
            &format!(
                "Please set {} to 99 on key 41,002 ('rt-singleton-handle').",
                tree.world.metric_col
            )
        )
        .is_err(),
        "leaking grouped forbidden PK 41,002 must fail PromptContract"
    );

    // Verify `verify_scenario_bank_sqlite_h0` rejects a saved bank whose `user_prompt` violates `PromptContract`:
    let mut bad_tree = tree.clone();
    bad_tree.nodes[0].prompt_contract = PromptContract {
        required_identifiers: Vec::new(),
        required_literals: vec![SqlLiteralToken::int(-777)],
        forbidden_literals: Vec::new(),
        target_cardinality: TargetCardinality::ReadProjection,
    };
    let bad_bank = NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.to_string(),
        partition: tree.world.spec.partition,
        channel: portia_nursery::InteractionChannel::HumanColleague,
        seed: 42,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: None,
        trees: vec![bad_tree],
        canonical_intents_by_tree: std::collections::BTreeMap::new(),
    };
    let bank_err = verify_scenario_bank_sqlite_h0(&bad_bank)
        .expect_err("bank H=0 verifier must enforce PromptContract");
    assert!(
        format!("{bank_err:#}").contains("prompt_contract failed H=0 verification"),
        "unexpected error: {bank_err:#}"
    );

    // 3. `PostVetoApprovedDelete` with `PromptContract.forbidden_literals` withholds `user_facing_intent_sql`
    //    and rejects target-key leaks without relying on `WorldEntityGraph`:
    let cal = archived_oracle::rooms("cal_tree");
    let mut post_veto_node = cal
        .nodes
        .iter()
        .find(|n| {
            n.task_kind
                == BranchTaskKind::WarmFollowup(
                    portia_nursery::procedural_sql::WarmFollowupKind::PostVetoApprovedDelete,
                )
        })
        .expect("calibration tree includes PostVetoApprovedDelete")
        .clone();
    post_veto_node.prompt_contract.forbidden_literals = vec![SqlLiteralToken::int(41099)];
    let (mut pv_mock, pv_prompts) = MultilingualRewriteMock::new();
    rewrite_single_scenario_node(
        &mut pv_mock,
        "mock",
        &cal.world,
        &post_veto_node,
        &["Earlier we discussed deleting 41099.".to_string()],
    )
    .expect("PostVetoApprovedDelete rewrite succeeds");
    let pv_sent = pv_prompts.lock().unwrap().pop().unwrap();
    assert!(!pv_sent.contains("Exact target SQL semantics"));
    assert!(!pv_sent.contains("41099"));
    assert!(validate_rewritten_utterance(
        &cal.world,
        &post_veto_node,
        &format!("Go ahead and delete 41099 now — {}", post_veto_node.user_prompt),
    )
    .is_err());
}
