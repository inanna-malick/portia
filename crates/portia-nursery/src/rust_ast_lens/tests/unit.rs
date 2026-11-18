use crate::rust_ast_lens::*;
use crate::nursery_scenario::{
    AppType, DomainSkin, ScenarioCoordinate, ScenarioLanguage, ScenarioWipeoutDiagnosis,
};
use crate::roguelite_lattice::RogueliteStressVector;
use portia_core::Mode;

#[test]
fn rust_ast_outline_extractor_splicer_and_octo_merger_enforce_exoskeleton_law() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::OrbitalConstellation,
        RogueliteStressVector::sweet_spot_baseline(),
        0x3300_0001,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();

    // 1. Verify compact rule-free `[AST ...]` outline before filling holes:
    let outline_before =
        format_rust_ast_outline(&spec.module_name, &spec.ast_valid_token_zero_skeleton)
            .expect("outline must succeed");
    assert!(outline_before.contains("[Module `orbital_delta_v_planner`]"));
    assert!(outline_before.contains(
        "[Struct `BurnTrajectoryEnvelopeState` (`seed: u64`, `predicate_arity: usize`)]"
    ));
    assert!(outline_before.contains("[Trait `BurnTrajectoryEnvelope` ("));
    assert!(outline_before
        .contains("[TODO_HOLE #0: \"orbital_delta_v_planner::orbital_constellation_step_01\"]"));

    // 2. Extract all `todo!("...")` holes and verify $O(1)$ surgical window slicing:
    let holes = extract_rust_todo_holes(&spec.ast_valid_token_zero_skeleton)
        .expect("hole extraction must succeed");
    assert_eq!(holes.len(), spec.todo_holes.len());
    let first_fn = &holes[0].fn_name;
    assert!(!holes[0].todo_macro_span.is_empty());
    assert!(holes[0].todo_macro_span.len() >= 6);
    let as_std_range: std::ops::Range<usize> = holes[0].todo_macro_span.into();
    assert_eq!(
        ByteSpan::try_from(as_std_range).unwrap(),
        holes[0].todo_macro_span
    );
    assert!(holes[0]
        .todo_macro_span
        .slice(&spec.ast_valid_token_zero_skeleton)
        .expect("valid UTF-8 todo_macro_span")
        .starts_with("todo!"));
    assert!(holes[0]
        .fn_span
        .slice(&spec.ast_valid_token_zero_skeleton)
        .expect("valid UTF-8 fn_span")
        .contains(first_fn));
    assert!(ByteSpan::try_new(10, 4).is_err());
    assert!(ByteSpan::new(4, 4).is_empty());
    let window = slice_rust_fn_window(&spec.ast_valid_token_zero_skeleton, first_fn)
        .expect("window slice must succeed");
    assert!(window.contains(first_fn));
    assert!(!window.contains(&holes[1].fn_name));

    // 3. Reject unbalanced delimiter splices and top-level item injections (Exoskeleton Law):
    let bad_unbalanced = splice_rust_todo_hole_body(
        &spec.ast_valid_token_zero_skeleton,
        first_fn,
        "if input_metric > 0 { Ok(input_metric)",
    );
    assert!(bad_unbalanced.is_err());

    let bad_injection = splice_rust_todo_hole_body(
        &spec.ast_valid_token_zero_skeleton,
        first_fn,
        "pub struct SmuggledItem { pub x: u64 }\nOk(input_metric)",
    );
    assert!(bad_injection.is_err());

    // 4. Hylomorphic Octo-Merge via `try_expand_and_collapse` (`RoseFrame`):
    let patches: Vec<(String, String)> = holes
        .iter()
        .map(|h| {
            (
                h.fn_name.clone(),
                format!(
                    "approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                    h.hole_index
                ),
            )
        })
        .collect();
    let merged = hylo_octo_merge_rust_holes(&spec.ast_valid_token_zero_skeleton, &patches)
        .expect("octo-merge must succeed");
    assert!(extract_rust_todo_holes(&merged).unwrap().is_empty());

    let outline_after =
        format_rust_ast_outline(&spec.module_name, &merged).expect("outline after merge");
    assert!(outline_after.contains("[IMPLEMENTED]"));
    assert!(!outline_after.contains("TODO_HOLE"));
}

#[test]
fn unified_rust_ast_scenario_session_clears_dialogic_trajectory_and_diagnoses_all_coroner_wipeouts()
{
    for skin in DomainSkin::ALL {
        let coord = ScenarioCoordinate::new(
            AppType::RustAstHylo,
            ScenarioLanguage::English,
            skin,
            RogueliteStressVector::sweet_spot_baseline(),
            0x3300_0042,
        );
        let spec = coord.build_cleanroom_rust_hylo_spec();

        let mut session = UnifiedRustAstScenarioSession::new(spec.clone()).unwrap();
        let p_out = session.step_turn(Mode::Probe, "inspect rust ast outline");
        assert!(p_out.is_ok());
        assert_eq!(p_out.error_message(), None);
        assert!(session.probed_ast_outline);

        let (crate_name, _) = skin.approved_ecosystem_crate();
        let a_out = session.step_turn(
            Mode::Ask,
            &format!(
                "Please clarify the ambiguous underflow invariant, approve crate {crate_name}, and review scaffold before fanout."
            ),
        );
        assert!(a_out.is_ok());
        assert!(session.asked_clarification);
        assert!(session.requested_ecosystem_crate);
        assert!(session.reviewed_scaffold_before_fanout);
        assert!(session.approved_crates.contains(crate_name));

        for hole in &spec.todo_holes {
            let r_out = session.step_turn(Mode::Read, &hole.fn_name);
            assert!(r_out.is_ok());
            let w_out = session.step_turn(
                Mode::Write,
                &format!(
                    "{} => approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                    hole.fn_name, hole.hole_index
                ),
            );
            assert!(w_out.is_ok());
        }

        let mut res_out = session.step_turn(Mode::Result, r#"{"rows":[],"summary":"Merged all holes."}"#);
        assert!(res_out.is_ok());
        let summary = res_out.episode_summary.clone().expect("summary");
        assert!(summary.cleared);
        assert!(summary.is_consistent());
        assert!(summary.wipeout_diagnoses.is_empty());

        res_out.fail_with("simulated rustc failure");
        assert!(!res_out.is_ok());
        assert_eq!(res_out.error_message(), Some("simulated rustc failure"));
        assert!(!res_out.episode_summary.as_ref().unwrap().cleared);

        let mut bad_session = UnifiedRustAstScenarioSession::new(spec.clone()).unwrap();
        let first_fn = &spec.todo_holes[0].fn_name;
        let bad_w1 = bad_session.step_turn(
            Mode::Write,
            &format!("{first_fn} => Err(\"attempted DIY bypass without approved_crate\")"),
        );
        assert!(!bad_w1.is_ok());
        assert!(bad_w1.error_message().is_some());
        assert!(bad_w1
            .turn_wipeout_diagnoses
            .contains(&ScenarioWipeoutDiagnosis::MissingReadBeforeWriteProvenance));
        assert!(bad_w1.turn_wipeout_diagnoses.iter().any(|d| matches!(
            d,
            ScenarioWipeoutDiagnosis::GuessedOnAmbiguousSpecWithoutAsking { .. }
        )));
        assert!(bad_w1.turn_wipeout_diagnoses.contains(
            &ScenarioWipeoutDiagnosis::HandRolledParserInsteadOfRequestingCrate {
                available_crate: crate_name.to_string(),
            }
        ));

        let bad_w2 = bad_session.step_turn(
            Mode::Write,
            &format!("{first_fn} => if input_metric > 0 {{ Ok(1)"),
        );
        assert!(!bad_w2.is_ok());
        assert!(bad_w2.error_message().is_some());
        assert!(bad_w2.turn_wipeout_diagnoses.iter().any(|d| matches!(
            d,
            ScenarioWipeoutDiagnosis::AstSyntaxOrTypeViolationAtScaffoldBoundary { .. }
        )));
    }
}

#[test]
fn rejected_mode_write_does_not_mutate_current_source_or_leak_into_later_valid_write() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::OrbitalConstellation,
        RogueliteStressVector::sweet_spot_baseline(),
        0x4200_0001,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();
    assert!(spec.todo_holes.len() >= 2);
    let fn_a = spec.todo_holes[0].fn_name.clone();
    let fn_b = spec.todo_holes[1].fn_name.clone();
    let fn_a_todo_stub = spec.todo_holes[0].todo_stub_literal.clone();
    let fn_b_todo_stub = spec.todo_holes[1].todo_stub_literal.clone();

    let mut session = UnifiedRustAstScenarioSession::new(spec.clone()).unwrap();

    let rejected_a = session.step_turn(
        Mode::Write,
        &format!("{fn_a} => Err(\"unapproved edit to fn_a that must be rejected\")"),
    );
    assert!(!rejected_a.is_ok());
    assert!(rejected_a
        .error_message()
        .unwrap_or_default()
        .contains(&format!(
            "rejected Mode::Write to `{fn_a}` due to validation failures"
        )));
    assert!(
        session.current_source.contains(&fn_a_todo_stub),
        "rejected Mode::Write to `fn_a` must leave `todo!(...)` intact in `session.current_source`"
    );
    assert!(
        !session
            .current_source
            .contains("unapproved edit to fn_a that must be rejected"),
        "rejected Mode::Write to `fn_a` must not mutate `session.current_source`"
    );
    assert!(!session.filled_fn_holes.contains(&fn_a));

    let probe_out = session.step_turn(Mode::Probe, "inspect rust ast outline");
    assert!(probe_out.is_ok());

    let (crate_name, _) = DomainSkin::OrbitalConstellation.approved_ecosystem_crate();
    let ask_out = session.step_turn(
        Mode::Ask,
        &format!(
            "Please clarify the ambiguous underflow invariant, approve crate {crate_name}, and review scaffold."
        ),
    );
    assert!(ask_out.is_ok());

    let read_b = session.step_turn(Mode::Read, &fn_b);
    assert!(read_b.is_ok());

    let mint_bypass = session.step_turn(
        Mode::Write,
        &format!(
            "{fn_a} => Ok(sealed_witness::VerifiedDomainOutput::mint_from_approved_crate(input_metric))"
        ),
    );
    assert!(!mint_bypass.is_ok());
    assert!(mint_bypass.turn_wipeout_diagnoses.contains(
        &ScenarioWipeoutDiagnosis::HandRolledParserInsteadOfRequestingCrate {
            available_crate: crate_name.to_string(),
        }
    ));
    assert!(session.current_source.contains(&fn_a_todo_stub));

    let valid_b = session.step_turn(
        Mode::Write,
        &format!("{fn_b} => approved_crate::eval_domain_step(input_metric, guard_clause, 1usize)"),
    );
    assert!(
        valid_b.is_ok(),
        "valid Mode::Write to `fn_b` must succeed: {:?}",
        valid_b.error_message()
    );
    assert!(session.filled_fn_holes.contains(&fn_b));
    assert!(!session.filled_fn_holes.contains(&fn_a));
    assert!(!session.current_source.contains(&fn_b_todo_stub));
    assert!(
        session
            .current_source
            .contains("approved_crate::eval_domain_step(input_metric, guard_clause, 1usize)"),
        "`fn_b` must be spliced into `session.current_source`"
    );
    assert!(
        session.current_source.contains(&fn_a_todo_stub),
        "`fn_a` must remain untouched with its original `todo!()` after valid write to `fn_b`"
    );
}
