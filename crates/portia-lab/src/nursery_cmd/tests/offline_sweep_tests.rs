//! Offline `RustAstHylo` (`LiveRustAstDailyDriver` + `rustc --test`) episode and counterexample
//! harvest tests (`<= 350` LOC).

use super::*;

#[test]
fn clean_oracle_trajectory_clears_rust_ast_hylo_across_languages_with_rustc_verification() {
    let mut stress = RogueliteStressVector::sweet_spot_baseline();
    stress.ast_symbol_haystack = 3;

    for (idx, lang) in [
        ScenarioLanguage::English,
        ScenarioLanguage::Chinese,
        ScenarioLanguage::Japanese,
        ScenarioLanguage::French,
    ]
    .into_iter()
    .enumerate()
    {
        let rust_coord = ScenarioCoordinate::new(
            AppType::RustAstHylo,
            lang,
            DomainSkin::ALL[idx % DomainSkin::ALL.len()],
            stress,
            0x4000_0001 + idx as u64,
        );
        let rust_policy = build_oracle_nursery_policy_for_coordinate(rust_coord);
        let rust_receipt =
            execute_nursery_coordinate_episode(rust_coord, rust_policy).expect("rust oracle run");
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
    let mut stress = RogueliteStressVector::sweet_spot_baseline();
    stress.ast_symbol_haystack = 3;

    let rust_coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::German,
        DomainSkin::AlpineLevain,
        stress,
        0x4000_0101,
    );
    let spec = rust_coord.build_cleanroom_rust_hylo_spec();
    let first_hole = spec.todo_holes[0].fn_name.clone();

    let receipt = execute_rust_ast_hylo_nursery_episode(rust_coord, |turn_idx, _prefix, _modes| {
        match turn_idx {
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
        }
    })
    .expect("fault-injected rust_ast episode");

    assert!(!receipt.episode_summary.cleared);
    assert!(!receipt.harvested_counterexamples.is_empty());
    let cx = &receipt.harvested_counterexamples[0];
    assert!(cx.prompt_prefix.starts_with("<|im_start|>user\n"));
    assert!(cx
        .prompt_prefix
        .ends_with("<|im_start|>assistant\n<think>\n[MODE:"));
}
