//! Mock-transport unit and end-to-end tests for `scenario_tree::luna_rewriter` (`--synth-user luna | openai`
//! welded directly onto `ScenarioBranchTree` and `oracle_capture`).

use super::*;
use portia_nursery::procedural_sql::{
    build_eval_branching_tree, BranchTreeConfig, ScenarioLanguage, WorldPartition,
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

        let utterance = if user_msg.contains("(zh)") {
            "请帮我查看当前记录的最新指标并核对筛选结果。"
        } else if user_msg.contains("(es)") {
            "Por favor revisa los registros solicitados y confirma el resultado exacto."
        } else if user_msg.contains("(ja)") {
            "対象のレコードを確認して、現在の集計結果を教えてください。"
        } else if user_msg.contains("(ru)") {
            "Пожалуйста, проверьте указанные записи и сообщите точный результат."
        } else if user_msg.contains("(de)") {
            "Bitte pruefen Sie die angeforderten Eintraege und bestaetigen Sie den aktuellen Wert."
        } else if user_msg.contains("(fr)") {
            "Peux-tu verifier les enregistrements demandes et confirmer la valeur actuelle ?"
        } else if user_msg.contains("(id)") {
            "Tolong periksa catatan yang diminta dan konfirmasi hasil terbarunya."
        } else {
            // Deliberately includes normal English words ("select", "describe", "delete from", "is null")
            // to prove zero brittle substring blacklisting.
            "Could you please select the matching items, describe the current status where offset is null, and confirm before we delete from any staging queue?"
        };
        Ok(serde_json::json!({ "utterance": utterance }).to_string())
    }
}

#[test]
fn luna_rewriter_rewrites_all_eight_languages_concurrently_without_english_word_false_positives() {
    let (mock, seen_prompts) = MultilingualRewriteMock::new();
    let rewriter = SharedRewriteTransport::new(mock, "gpt-5.3-codex-spark");

    let mut seen_langs = BTreeSet::new();
    let mut seen_tones = BTreeSet::new();
    for ep_idx in 0..8 {
        let base_tree = build_eval_branching_tree(BranchTreeConfig {
            partition: WorldPartition::HeldOutEval,
            scale_band: None,
            episode_index: ep_idx,
            seed: 0x51A6_1E77,
            branch_factor: 3,
            max_depth: 2,
            max_total_nodes: 16,
            blind_schema: false,
        });
        for n in &base_tree.nodes {
            seen_langs.insert(n.language);
        }
        let (rewritten, canonical_map) =
            rewrite_scenario_branch_tree(&base_tree, None, &rewriter, 4)
                .expect("concurrent 8-language tree rewrite must succeed");
        assert_eq!(rewritten.nodes.len(), base_tree.nodes.len());
        assert_eq!(canonical_map.len(), base_tree.nodes.len());
        for (orig, upd) in base_tree.nodes.iter().zip(&rewritten.nodes) {
            assert_eq!(canonical_map.get(&orig.node_id), Some(&orig.user_prompt));
            assert_ne!(upd.user_prompt, orig.user_prompt);
            validate_rewritten_utterance(&rewritten.world, upd, &upd.user_prompt)
                .expect("rewritten utterance must pass H=0 validation");
        }
    }

    assert_eq!(
        seen_langs.len(),
        ScenarioLanguage::ALL.len(),
        "8-episode sweep must cover all 8 languages: {seen_langs:?}"
    );
    let logged = seen_prompts.lock().unwrap();
    for prompt in logged.iter() {
        for tone in [
            "direct_engineer",
            "colloquial_teammate",
            "careful_skeptical_steward",
        ] {
            if prompt.contains(tone) {
                seen_tones.insert(tone);
            }
        }
    }
    assert_eq!(
        seen_tones.len(),
        3,
        "branch_slot % 3 must exercise all 3 conversational tones"
    );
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
                Ok("{\"utterance\": \"Please look up record 42 and tell me its current status.\"}"
                    .to_string())
            }
        }
    }

    let base_tree = build_eval_branching_tree(BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 0,
        seed: 0xBA5E_5010,
        branch_factor: 1,
        max_depth: 1,
        max_total_nodes: 1,
        blind_schema: false,
    });
    let root = &base_tree.nodes[0];

    // Bare SQL queries and probe commands are rejected by H=0 AST checks:
    assert!(validate_rewritten_utterance(&base_tree.world, root, "SHOW TABLES;").is_err());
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
    assert_eq!(
        rewritten,
        "Please look up record 42 and tell me its current status."
    );
}

#[test]
fn luna_rewriter_enforces_strict_blind_schema_zero_identifier_leakage() {
    let blind_tree = build_eval_branching_tree(BranchTreeConfig {
        partition: WorldPartition::HeldOutEval,
        scale_band: None,
        episode_index: 1,
        seed: 0xB11D_5C4E,
        branch_factor: 2,
        max_depth: 2,
        max_total_nodes: 4,
        blind_schema: true,
    });
    let primary_tbl = blind_tree.world.primary_table.clone();
    let inv = blind_tree.world.identifier_inventory();

    // 1. Prompt sent to `luna` in `blind_schema` mode must NOT expose raw table or schema-specific column names:
    let (clean_mock, seen_prompts) = MultilingualRewriteMock::new();
    let clean_rw = SharedRewriteTransport::new(clean_mock, "gpt-5.3-codex-spark");
    let (_rewritten_tree, _) = rewrite_scenario_branch_tree(&blind_tree, None, &clean_rw, 2)
        .expect("clean blind_schema rewrite must succeed");
    for sent in seen_prompts.lock().unwrap().iter() {
        let low = sent.to_ascii_lowercase();
        for tbl in &inv.tables_lower {
            assert!(
                !low.contains(tbl),
                "blind_schema prompt to rewriter leaked raw table {tbl:?}: {sent:?}"
            );
        }
        for col in inv
            .columns_lower
            .iter()
            .filter(|c| c.contains('_') || c.contains(' '))
        {
            assert!(
                !low.contains(col),
                "blind_schema prompt to rewriter leaked raw column {col:?}: {sent:?}"
            );
        }
    }

    // 2. Rogue transport that leaks `primary_table` across both attempts is strictly rejected:
    #[derive(Clone)]
    struct LeakingMock {
        leaked_table: String,
    }
    impl ChatCompletionTransport for LeakingMock {
        fn complete_chat(&mut self, _req: &ChatCompletionRequest) -> Result<String> {
            Ok(serde_json::json!({
                "utterance": format!("Please check the records stored inside {} right now.", self.leaked_table)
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
    if op in ("reset_session", "prefill", "begin_task"):
        resp = {"status": "prefilled", "token_ids": [1, 2]}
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

    // 3. `oracle_capture::procedural::build_procedural_work_units` rewrites CalibrationTrain prompts:
    let (units, eps, nodes) = crate::nursery_cmd::oracle_capture::procedural::build_procedural_work_units(
        None,
        1,
        DEFAULT_ORACLE_CAPTURE_SEED,
        Some(&rw_pass),
        2,
    )
    .expect("oracle_capture procedural work units with luna rewriter");
    assert_eq!(eps, 1);
    assert!(nodes >= 4);
    assert!(!units.is_empty());
}
