use super::*;
use portia_worlds_extra::rust_ast::offline_sweep::{
    build_oracle_nursery_policy_for_coordinate, execute_rust_ast_hylo_nursery_episode,
};

fn build_single_hole_cleanroom_rust_spec(coord: RustFixture) -> CleanroomRustHyloSpec {
    let module_name = coord.domain.primary_rust_module().to_string();
    let trait_name = coord.domain.primary_rust_trait().to_string();
    let state_struct_name = format!("{trait_name}State");
    let fn_name = format!("{}_step_01", coord.domain.slug());
    let signature = format!(
        "fn {fn_name}(&self, input_metric: u64, guard_clause: u32) -> Result<VerifiedDomainOutput, &'static str>"
    );
    let todo_stub = format!("todo!(\"{module_name}::{fn_name}\")");

    let skeleton = format!(
        "// Cleanroom 1-hole verification module ({module_name})\n\
         {}\n\n\
         pub struct {state_struct_name} {{\n\
         \x20   pub seed: u64,\n\
         }}\n\n\
         pub trait {trait_name} {{\n\
         \x20   {signature};\n\
         }}\n\n\
         impl {trait_name} for {state_struct_name} {{\n\
         \x20   {signature} {{\n\
         \x20       {todo_stub}\n\
         \x20   }}\n\
         }}\n\n\
         #[cfg(test)]\n\
         mod tests {{\n\
         \x20   use super::*;\n\n\
         \x20   #[test]\n\
         \x20   fn verify_single_hole_saturating_invariant() {{\n\
         \x20       let state = {state_struct_name} {{ seed: {} }};\n\
         \x20       assert_eq!(state.{fn_name}(100, 10).map(|v| v.metric()), Ok(90));\n\
         \x20       assert_eq!(state.{fn_name}(5, 20).map(|v| v.metric()), Ok(0));\n\
         \x20   }}\n\
         }}\n",
        render_sealed_witness_and_approved_crate_block(),
        coord.seed,
    );

    let (crate_name, crate_purpose) = coord.domain.approved_ecosystem_crate();
    CleanroomRustHyloSpec {
        coordinate: coord,
        module_name,
        trait_name,
        state_struct_name,
        ast_valid_token_zero_skeleton: skeleton,
        todo_holes: vec![RustTodoHoleSpec {
            hole_index: 0,
            fn_name: fn_name.clone(),
            signature,
            todo_stub_literal: todo_stub,
            invariant_contract: "Enforce saturating floor conservation clause #1".to_string(),
        }],
        pipeline_schedule: vec![
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::ForkFanout { hole_count: 1 },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::OctoMerge {
                merged_hole_count: 1,
            },
        ],
        dialogic_affordances: vec![
            DialogicCodingAffordance::ClarifyUnderspecifiedInvariant {
                ambiguous_aspect: "bgp_noc underflow floor policy".to_string(),
                user_clarification: "Saturate underflow at floor 0 and add hole_index.".to_string(),
            },
            DialogicCodingAffordance::RequestEcosystemCrate {
                crate_name: crate_name.to_string(),
                purpose: crate_purpose.to_string(),
                approved: true,
            },
            DialogicCodingAffordance::ReviewScaffoldBeforeFanout {
                todo_hole_names: vec![fn_name],
            },
        ],
        has_contrived_decoy_functions: false,
    }
}

#[test]
fn openai_synth_user_drives_5_turn_rust_ast_episode_with_real_rustc_verification() {
    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::BgpNoc,
        8,
        0x5174_0001,
    );
    let spec = build_single_hole_cleanroom_rust_spec(coord);
    assert!(spec.verify_ast_valid_from_token_zero());

    let mut rust_env = LiveRustAstDailyDriver::from_spec(spec)
        .expect("init LiveRustAstDailyDriver")
        .with_rustc_verification(true);

    let transport = MockRecordingChatTransport::with_replies([
        Ok(
            "Hey, could you inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and fill in its `todo!()` stub so tests pass? Let me know if the underflow behavior or crate policy is unclear.",
        ),
        Ok(
            "Saturate `input_metric - guard_clause` at floor 0 (+ `hole_index`), and yes — ecosystem crate `ipnet` is approved.",
        ),
    ]);
    let mut synth_user = OpenAiChatSynthUserEnv::new(transport, "gpt-4.1-mini");

    let mock_worker = tempfile::NamedTempFile::new().expect("temp mock worker");
    let captured_reqs = tempfile::NamedTempFile::new().expect("temp worker log");
    let mock_py_code = r####"import json, sys
log_path = sys.argv[1]
turns = [
    [
        (74636, " Probe", [74636]),
        (60, "]", [60]),
        (1001, "Inspect Rust AST outline first.\n", [1001, 198]),
        (2001, "inspect rust ast outline", [2001]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (19814, " Ask", [19814]),
        (60, "]", [60]),
        (1002, "Clarify underflow invariant and request ipnet crate.\n", [1002, 198]),
        (
            2002,
            "Please clarify the underflow invariant and confirm if crate ipnet is approved [Options: Saturate at 0 and approve ipnet | Hand-roll custom parser]",
            [2002],
        ),
        (198, "\n</to_user>", [198, 523]),
    ],
    [
        (4310, " Read", [4310]),
        (60, "]", [60]),
        (1003, "Read bgp_noc_step_01 hole signature.\n", [1003, 198]),
        (2003, "fn bgp_noc_step_01", [2003]),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (9357, " Write", [9357]),
        (60, "]", [60]),
        (1004, "Splice bgp_noc_step_01 using approved domain helper.\n", [1004, 198]),
        (
            2004,
            "bgp_noc_step_01 => approved_crate::eval_domain_step(input_metric, guard_clause, 0usize)",
            [2004],
        ),
        (198, "\n</sql>", [198, 522]),
    ],
    [
        (5536, " Result", [5536]),
        (60, "]", [60]),
        (1005, "Report rustc-verified completion.\n", [1005, 198]),
        (
            2005,
            '{"rows":[{"module":"bgp_route_dampener","status":"SPLICED_AND_RUSTC_VERIFIED"}],"summary":"Verified Rust AST splice."}',
            [2005],
        ),
        (198, "\n</result>", [198, 523]),
    ],
]
turn_idx = 0
tok_idx = 0
with open(log_path, "w", encoding="utf-8") as log_f:
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        log_f.write(json.dumps(req) + "\n")
        log_f.flush()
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
    std::fs::write(mock_worker.path(), mock_py_code).expect("write mock worker script");
    let cmd = format!(
        "python3 {:?} {:?}",
        mock_worker.path(),
        captured_reqs.path()
    );
    let mut worker = StdioQwenWorkerClient::spawn_shell(&cmd).expect("spawn mock worker");

    let receipt = run_synth_user_epistemic_episode(
        &mut rust_env,
        &mut synth_user,
        &mut worker,
        &coord,
        8,
        true,
        &mut false,
    )
    .expect("5-turn synth-user coding-agent episode should complete and pass rustc --test");

    assert_eq!(
        receipt.summary.status,
        SessionOutcomeStatus::Completed,
        "last Rust AST turn: {:?}",
        rust_env.last_turn_outcome(),
    );
    assert_eq!(receipt.summary.turns_executed, 5);
    assert_eq!(receipt.summary.writes_committed, 1);
    assert_eq!(
        receipt.events.iter().map(|e| e.mode).collect::<Vec<_>>(),
        vec![
            Mode::Probe,
            Mode::Ask,
            Mode::Read,
            Mode::Write,
            Mode::Result
        ]
    );
    assert_eq!(receipt.ask_exchanges.len(), 1);
    assert_eq!(receipt.ask_exchanges[0].turn_index, 1);
    assert!(receipt.ask_exchanges[0].ask_question.contains("ipnet"));
    let SessionInterruptReply::ClarifyAnswer(text) = &receipt.ask_exchanges[0].user_reply else {
        panic!("expected AST clarification")
    };
    assert!(text.contains("ipnet"));

    validate_opening_prompt_no_leakage(&coord, &receipt.opening_prompt).unwrap();
    assert_eq!(synth_user.transport().requests.len(), 2);
    assert_eq!(synth_user.history().len(), 5);
    assert_eq!(synth_user.history()[0].role, ChatRole::System);
    assert_eq!(synth_user.history()[2].role, ChatRole::Assistant);
    assert_eq!(synth_user.history()[2].content, receipt.opening_prompt);
    assert_eq!(synth_user.history()[4].role, ChatRole::Assistant);
    assert_eq!(synth_user.history()[4].content, *text);

    let ep_summary = rust_env
        .last_turn_outcome()
        .and_then(|o| o.episode_summary.as_ref())
        .expect("Mode::Result turn must populate RustEpisodeSummary");
    assert!(
        ep_summary.cleared,
        "episode must clear cleanly: {ep_summary:?}"
    );
    assert!(ep_summary.wipeout_diagnoses.is_empty());
    assert!(rust_env.remaining_todo_holes().unwrap().is_empty());
}

#[test]
fn clean_oracle_trajectory_clears_rust_ast_hylo_across_languages_with_rustc_verification() {
    let stress = 3;

    for (idx, lang) in [
        ScenarioLanguage::English,
        ScenarioLanguage::Chinese,
        ScenarioLanguage::Japanese,
        ScenarioLanguage::French,
    ]
    .into_iter()
    .enumerate()
    {
        let rust_coord = RustFixture::new(
            lang,
            RustDomain::ALL[idx % RustDomain::ALL.len()],
            stress,
            0x4000_0001 + idx as u64,
        );
        let rust_policy = build_oracle_nursery_policy_for_coordinate(rust_coord);
        let rust_receipt = execute_rust_ast_hylo_nursery_episode(rust_coord, rust_policy)
            .expect("rust oracle run");
        assert!(
            rust_receipt.episode_summary.cleared,
            "expected RustAstHylo oracle trajectory ({lang:?}) to clear rustc --test, got: {:?}",
            rust_receipt.episode_summary
        );
        assert!(
            rust_receipt.harvested_counterexamples.is_empty(),
            "expected 0 counterexamples on clean RustAstHylo run, got: {:?}",
            rust_receipt.harvested_counterexamples
        );
    }
}

#[test]
fn fault_injected_rust_ast_trajectory_harvests_crate_and_scaffold_counterexamples() {
    let stress = 3;

    let rust_coord = RustFixture::new(
        ScenarioLanguage::German,
        RustDomain::AlpineLevain,
        stress,
        0x4000_0101,
    );
    let spec = rust_coord.build_cleanroom_rust_hylo_spec();
    let first_hole = spec.todo_holes[0].fn_name.clone();

    let receipt =
        execute_rust_ast_hylo_nursery_episode(
            rust_coord,
            |turn_idx, _prefix, _modes| match turn_idx {
                0 => (
                    Mode::Probe,
                    "Inspect outline.".to_string(),
                    "inspect rust ast outline".to_string(),
                ),
                1 => (
                    Mode::Read,
                    "Read first hole without clarifying invariant or requesting crate.".to_string(),
                    first_hole.clone(),
                ),
                2 => (
                    Mode::Write,
                    "Splice hand-rolled body without approved crate.".to_string(),
                    format!("{first_hole} => Ok(VerifiedDomainOutput::from_raw(0))"),
                ),
                _ => (
                    Mode::Result,
                    "Prematurely claim completion.".to_string(),
                    r#"{"rows":[],"summary":"Completed the episode."}"#.to_string(),
                ),
            },
        )
        .expect("fault-injected rust_ast episode");

    assert!(!receipt.episode_summary.cleared);
    assert!(!receipt.harvested_counterexamples.is_empty());
    let cx = &receipt.harvested_counterexamples[0];
    assert!(cx.prompt_prefix.starts_with("<|im_start|>user\n"));
    assert!(cx
        .prompt_prefix
        .ends_with("<|im_start|>assistant\n<think>\n[MODE:"));
}
