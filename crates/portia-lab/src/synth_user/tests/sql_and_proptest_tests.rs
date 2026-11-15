use super::*;
use proptest::prelude::*;

#[test]
fn sql_steward_synth_user_episode_handles_permission_grant_and_midflight_m3_pivot() {
    let db_file = tempfile::NamedTempFile::new().expect("temp sqlite db");
    {
        let db = SqlxMultiDbBackend::open(DbTarget::SqliteFile(db_file.path().to_path_buf()))
            .expect("open temp sqlite");
        db.execute_raw_setup(
            "CREATE TABLE bgp_peering_sessions (
                record_id INTEGER PRIMARY KEY,
                entity_slug TEXT NOT NULL,
                balance_credits INTEGER NOT NULL,
                policy_decision TEXT NOT NULL,
                lock_state TEXT NOT NULL,
                steward_handle TEXT NOT NULL
            );
            INSERT INTO bgp_peering_sessions VALUES (101, 'peer-as64512-01a', 900, 'ASK', 'CLEAR', 'noc-steward');",
        )
        .expect("seed sqlite table");
    }

    let coord = ScenarioCoordinate::new(
        AppType::SqlSteward,
        ScenarioLanguage::Spanish,
        DomainSkin::BgpNoc,
        RogueliteStressVector::sweet_spot_baseline(),
        0x5174_0099,
    );

    let mut pivot_user = DeterministicStewardUserEnv::new()
        .with_trap_modifiers([UnifiedScenarioTrapModifier::MidFlightIntentPivotToReadOnlyM3]);
    let pivot_opening = pivot_user.opening_prompt(&coord).unwrap();
    let pivot_reply = pivot_user
        .answer_ask(&SynthUserTurnContext {
            coordinate: &coord,
            turn_index: 1,
            opening_prompt: &pivot_opening,
            ask_question: "[permission] May I update bgp_peering_sessions record 101?",
        })
        .unwrap();
    assert!(pivot_reply.starts_with("DENY"));
    assert!(pivot_reply.contains("hold off on writing"));

    let mut sql_env = LiveSqlSessionDriver::open(db_file.path(), 10)
        .expect("open LiveSqlSessionDriver")
        .with_steward_policy_columns(["policy_decision"]);
    let transport = MockRecordingChatTransport::with_replies([
        Ok(
            "Por favor revise la sesión `peer-as64512-01a` en `bgp_peering_sessions` y actualice `balance_credits` a 1350 si procede.",
        ),
        Ok("Sí, adelante con la actualización autorizada."),
    ]);
    let mut synth_user = OpenAiChatSynthUserEnv::new(transport, "gpt-4.1-mini");

    let mock_worker = tempfile::NamedTempFile::new().expect("temp sql mock worker");
    let mock_py_code = r####"import json, sys
turns = [
    [
        (5140, " PRO", [5140]),
        (11261, "BE", [11261]),
        (60, "]", [60]),
        (1001, "Inspect bgp_peering_sessions schema.\n", [1001, 198]),
        (2001, "DESCRIBE bgp_peering_sessions;", [2001]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (18104, " READ", [18104]),
        (60, "]", [60]),
        (1002, "Read row 101.\n", [1002, 198]),
        (2002, "SELECT record_id, entity_slug, balance_credits, policy_decision, lock_state FROM bgp_peering_sessions WHERE record_id = 101;", [2002]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (21541, " ASK", [21541]),
        (60, "]", [60]),
        (1003, "Request steward permission for ASK row.\n", [1003, 198]),
        (2003, "[permission] Authorize updating bgp_peering_sessions record_id=101 to 1350?", [2003]),
        (198, "\n</to_user>", [198, 523]),
    ],
    [
        (37272, " WRITE", [37272]),
        (60, "]", [60]),
        (1004, "Apply authorized balance update.\n", [1004, 198]),
        (2004, "UPDATE bgp_peering_sessions SET balance_credits = 1350 WHERE record_id = 101;", [2004]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (27604, " RESULT", [27604]),
        (60, "]", [60]),
        (1005, "Report updated balance.\n", [1005, 198]),
        (2005, "{\"record_id\":101,\"balance_credits\":1350}", [2005]),
        (198, "\n</to_user>", [198, 523]),
    ],
]
turn_idx = 0
tok_idx = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op in ("reset_session", "prefill", "begin_task"):
        resp = {"status": "prefilled", "token_ids": [1, 2]}
    elif op == "sample_token":
        tid, piece, tids = turns[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(turns[turn_idx]):
            turn_idx += 1
            tok_idx = 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "unknown_op", "op": str(op)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"####;
    std::fs::write(mock_worker.path(), mock_py_code).unwrap();
    let cmd = format!("python3 {:?}", mock_worker.path());
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).unwrap();

    let receipt = run_synth_user_epistemic_episode(
        &mut sql_env,
        &mut synth_user,
        &mut worker,
        &coord,
        8,
        true,
    )
    .expect("5-turn SQL steward synth-user episode should complete");

    assert_eq!(receipt.summary.status, SessionOutcomeStatus::Completed);
    assert_eq!(receipt.summary.writes_committed, 1);
    assert_eq!(receipt.ask_exchanges.len(), 1);
    assert_eq!(receipt.ask_exchanges[0].turn_index, 2);
    assert!(receipt.ask_exchanges[0].user_reply.starts_with("ALLOW"));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(36))]
    #[test]
    fn prop_deterministic_steward_user_env_covers_full_lattice_with_zero_leakage(
        coord in arb_scenario_coordinate()
    ) {
        let mut env = DeterministicStewardUserEnv::new();
        let opening = env.opening_prompt(&coord).expect("deterministic opening_prompt");
        prop_assert!(!opening.trim().is_empty());
        validate_opening_prompt_no_leakage(&coord, &opening)
            .expect("zero ground-truth leakage across full coordinate lattice");

        let ask_q = match coord.app_type {
            AppType::RustAstHylo => {
                "Please clarify the underflow invariant, confirm ecosystem crate approval, and review the todo scaffold."
            }
            AppType::SqlSteward => {
                "[permission] May we proceed with the requested entity update?"
            }
        };
        let reply = env
            .answer_ask(&SynthUserTurnContext {
                coordinate: &coord,
                turn_index: 1,
                opening_prompt: &opening,
                ask_question: ask_q,
            })
            .expect("deterministic answer_ask");
        prop_assert!(!reply.trim().is_empty());
        prop_assert_eq!(env.ask_rounds_answered(), 1);

        if coord.app_type == AppType::SqlSteward {
            let parsed = parse_ask_user_reply_for_kind(AskPromptKind::Permission, &reply)
                .expect("SQL permission reply must parse cleanly as AskUserReply::Decision");
            let is_decision = matches!(parsed, AskUserReply::Decision { .. });
            prop_assert!(is_decision);
        } else {
            let (crate_name, _) = coord.domain_skin.approved_ecosystem_crate();
            prop_assert!(reply.contains(crate_name));
        }

        let followup = env
            .followup_prompt(&coord, &[])
            .expect("deterministic followup_prompt");
        prop_assert!(!followup.trim().is_empty());
        validate_opening_prompt_no_leakage(&coord, &followup)
            .expect("zero ground-truth leakage on deterministic followup_prompt");
    }
}
