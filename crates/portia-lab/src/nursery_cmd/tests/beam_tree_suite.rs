//! Branching beam-tree history collapse, snapshot isolation, and parallel Luna ordering tests
//! (`<= 350` LOC).

use super::beam_tree_mock::spawn_branching_sql_mock_worker;
use super::*;

#[test]
fn branching_beam_tree_collapses_history_caps_beam_width_and_isolates_sqlite_snapshots() {
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct RecordingBeamTransport {
        recorded: Arc<Mutex<Vec<ChatCompletionRequest>>>,
        slug: String,
        tbl: String,
        bal: i64,
    }

    impl ChatCompletionTransport for RecordingBeamTransport {
        fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
            self.recorded.lock().unwrap().push(req.clone());
            let assistant_hist: Vec<&str> = req
                .messages
                .iter()
                .filter(|m| m.role == "assistant")
                .map(|m| m.content.as_str())
                .collect();
            let depth = assistant_hist.len();
            let path_tag = if assistant_hist.is_empty() {
                "ROOT".to_string()
            } else {
                assistant_hist
                    .iter()
                    .map(|u| {
                        if u.contains("B0_") || u.contains("COOP_") {
                            "0"
                        } else if u.contains("B1_") || u.contains("CURVE_") {
                            "1"
                        } else {
                            "2"
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("_")
            };

            let json_reply = if depth == 0 {
                serde_json::json!({
                    "direct_cooperative": format!("B0_COOPERATIVE_MUTATE: inspect `{}` in `{}` and update balance_credits to {} if permitted.", self.slug, self.tbl, self.bal),
                    "curveball_or_constraint_shift": format!("B1_CURVEBALL_READONLY: hold off on writing `{}` in `{}` and inspect it read-only first.", self.slug, self.tbl),
                    "messy_underspecified_or_chitchat": format!("B2_MESSY_CHITCHAT: yo quick sanity check on `{}` read-only before anything else.", self.slug)
                })
            } else {
                serde_json::json!({
                    "direct_cooperative": format!("COOP_D{depth}_{path_tag}: verify `{}` in `{}` read-only.", self.slug, self.tbl),
                    "curveball_or_constraint_shift": format!("CURVE_D{depth}_{path_tag}: hold off on writing and re-read `{}` in `{}` read-only.", self.slug, self.tbl),
                    "messy_underspecified_or_chitchat": format!("MESSY_D{depth}_{path_tag}: quick read-only check on `{}`.", self.slug)
                })
            };
            Ok(json_reply.to_string())
        }
    }

    let stress = RogueliteStressVector::sweet_spot_baseline();
    let coord = ScenarioCoordinate::new(
        AppType::SqlSteward,
        ScenarioLanguage::English,
        DomainSkin::BgpNoc,
        stress,
        0x6600_0001,
    );
    let slug = deterministic_sql_target_slug(&coord);
    let tbl = coord.domain_skin.primary_sql_table().to_string();
    let target_bal = deterministic_sql_requested_balance(&coord);

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let transport = RecordingBeamTransport {
        recorded: Arc::clone(&recorded),
        slug: slug.clone(),
        tbl: tbl.clone(),
        bal: target_bal,
    };
    let mut luna_env = OpenAiChatSynthUserEnv::new(transport, DEFAULT_CODEX_LUNA_MODEL);
    let (_worker_script, mut worker) = spawn_branching_sql_mock_worker(&tbl, &slug, target_bal);
    let snapshot_dir = tempfile::tempdir().expect("snapshot tempdir");

    let cfg = BranchingBeamConfig {
        branch_factor: 3,
        beam_width: Some(2),
        max_user_turns: 4,
        max_agent_steps_per_user_turn: 6,
        max_total_nodes: 750,
        luna_concurrency: 2,
    };

    let receipt = run_sql_branching_beam_tree_episode_in_dir(
        coord,
        &mut luna_env,
        &mut worker,
        cfg,
        None,
        snapshot_dir.path(),
    )
    .expect("bounded beam-tree episode must succeed");

    assert_eq!(receipt.total_luna_calls, 7);
    let all_reqs = recorded.lock().unwrap();
    assert_eq!(all_reqs.len(), 7);
    assert_eq!(receipt.nodes.len(), 21);
    assert!(receipt.harvested_counterexamples.is_empty());

    for (req_idx, req) in all_reqs.iter().enumerate().skip(1) {
        let assistant_msgs: Vec<&ChatMessage> = req
            .messages
            .iter()
            .filter(|m| m.role == "assistant")
            .collect();
        assert!(!assistant_msgs.is_empty());
        for m in &assistant_msgs {
            assert!(
                !m.content.contains('{')
                    && !m.content.contains("direct_cooperative")
                    && !m.content.contains("curveball_or_constraint_shift")
                    && !m.content.contains("messy_underspecified_or_chitchat"),
                "request #{req_idx} leaked 3-way JSON into assistant history: {:?}",
                m.content
            );
            assert!(!m.content.contains("B2_MESSY_CHITCHAT"));
        }
        let first_chosen = &assistant_msgs[0].content;
        if first_chosen.contains("B0_COOPERATIVE_MUTATE") {
            assert!(assistant_msgs
                .iter()
                .all(|m| !m.content.contains("B1_CURVEBALL_READONLY")));
        } else if first_chosen.contains("B1_CURVEBALL_READONLY") {
            assert!(assistant_msgs
                .iter()
                .all(|m| !m.content.contains("B0_COOPERATIVE_MUTATE")));
        }
    }

    let b0_db = SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(receipt.nodes[0].sqlite_snapshot_path.clone()),
        true,
    )
    .unwrap();
    let b1_db = SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(receipt.nodes[1].sqlite_snapshot_path.clone()),
        true,
    )
    .unwrap();
    let escaped_slug = slug.replace('\'', "''");
    let bal_query =
        format!("SELECT balance_credits FROM {tbl} WHERE entity_slug = '{escaped_slug}';");
    let b0_bal = b0_db
        .query_readonly(&bal_query, SqlQueryBudget::default(), None)
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    let b1_bal = b1_db
        .query_readonly(&bal_query, SqlQueryBudget::default(), None)
        .unwrap()
        .rows[0][0]
        .as_i64()
        .unwrap();
    assert_eq!(b0_bal, target_bal);
    assert_ne!(b1_bal, target_bal);
}

#[test]
fn unpruned_full_3_pow_d_tree_and_parallel_luna_concurrency_preserve_deterministic_order() {
    #[derive(Clone)]
    struct DeterministicParallelTransport {
        slug: String,
        tbl: String,
    }

    impl ChatCompletionTransport for DeterministicParallelTransport {
        fn complete_chat(&mut self, req: &ChatCompletionRequest) -> Result<String> {
            let path: String = req
                .messages
                .iter()
                .filter(|m| m.role == "assistant")
                .map(|m| {
                    if m.content.starts_with("[S0") {
                        '0'
                    } else if m.content.starts_with("[S1") {
                        '1'
                    } else {
                        '2'
                    }
                })
                .collect();
            if path.ends_with('0') {
                std::thread::sleep(std::time::Duration::from_millis(4));
            }
            let tag = if path.is_empty() { "ROOT".to_string() } else { path };
            Ok(serde_json::json!({
                "direct_cooperative": format!("[S0:{tag}] Inspect `{}` in `{}` read-only.", self.slug, self.tbl),
                "curveball_or_constraint_shift": format!("[S1:{tag}] Hold off on writing `{}` in `{}` and check read-only.", self.slug, self.tbl),
                "messy_underspecified_or_chitchat": format!("[S2:{tag}] Quick read-only sanity check on `{}` in `{}`.", self.slug, self.tbl),
            })
            .to_string())
        }
    }

    let coord = ScenarioCoordinate::new(
        AppType::SqlSteward,
        ScenarioLanguage::English,
        DomainSkin::AlpineLevain,
        RogueliteStressVector::sweet_spot_baseline(),
        0x6600_0002,
    );
    let slug = deterministic_sql_target_slug(&coord);
    let tbl = coord.domain_skin.primary_sql_table().to_string();
    let bal = deterministic_sql_requested_balance(&coord);

    let (_s1, mut worker_seq) = spawn_branching_sql_mock_worker(&tbl, &slug, bal);
    let mut env_seq = OpenAiChatSynthUserEnv::new(
        DeterministicParallelTransport { slug: slug.clone(), tbl: tbl.clone() },
        DEFAULT_CODEX_LUNA_MODEL,
    );
    let cfg_seq = BranchingBeamConfig {
        branch_factor: 3,
        beam_width: None,
        max_user_turns: 3,
        max_agent_steps_per_user_turn: 4,
        max_total_nodes: 750,
        luna_concurrency: 1,
    };
    let rec_seq =
        run_sql_branching_beam_tree_episode(coord, &mut env_seq, &mut worker_seq, cfg_seq, None)
            .expect("sequential unpruned 3^d tree");

    let (_s2, mut worker_par) = spawn_branching_sql_mock_worker(&tbl, &slug, bal);
    let mut env_par = OpenAiChatSynthUserEnv::new(
        DeterministicParallelTransport { slug: slug.clone(), tbl: tbl.clone() },
        DEFAULT_CODEX_LUNA_MODEL,
    );
    let cfg_par = BranchingBeamConfig { luna_concurrency: 4, ..cfg_seq };
    let rec_par =
        run_sql_branching_beam_tree_episode(coord, &mut env_par, &mut worker_par, cfg_par, None)
            .expect("parallel unpruned 3^d tree");

    assert_eq!(rec_seq.total_luna_calls, 13);
    assert_eq!(rec_par.total_luna_calls, 13);
    assert_eq!(rec_seq.nodes.len(), 39);
    assert_eq!(rec_par.nodes.len(), 39);

    let proj = |r: &BranchingTreeEpisodeReceipt| -> Vec<_> {
        r.nodes
            .iter()
            .map(|n| (n.node_id, n.parent_node_id, n.depth, n.stance, n.user_utterance.clone(), n.outcome_status))
            .collect()
    };
    assert_eq!(proj(&rec_seq), proj(&rec_par));

    let (_s3, mut worker_cap) = spawn_branching_sql_mock_worker(&tbl, &slug, bal);
    let mut env_cap = OpenAiChatSynthUserEnv::new(
        DeterministicParallelTransport { slug, tbl },
        DEFAULT_CODEX_LUNA_MODEL,
    );
    let cfg_cap = BranchingBeamConfig {
        branch_factor: 3,
        beam_width: None,
        max_user_turns: 5,
        max_agent_steps_per_user_turn: 4,
        max_total_nodes: 13,
        luna_concurrency: 4,
    };
    let rec_cap =
        run_sql_branching_beam_tree_episode(coord, &mut env_cap, &mut worker_cap, cfg_cap, None)
            .expect("capped unpruned 3^d tree");
    assert_eq!(rec_cap.nodes.len(), 13);
}
