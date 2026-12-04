//! CLI filters and Rust AST wipeout diagnostics.

use super::*;
use portia_core::domain::BiasedScaleBand;
use portia_sql_types::EpistemicRuleTag;
use portia_worlds_extra::rust_ast::offline_sweep::{
    resolve_counterexample_expected_mode, NURSERY_ALLOWED_MODES,
};
use portia_worlds_extra::rust_ast::spec::RustAstFailure;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    #[test]
    fn prop_every_wipeout_diagnosis_maps_to_distinct_actionable_expected_mode(
        observed_idx in 0usize..6usize,
    ) {
        let observed_mode = NURSERY_ALLOWED_MODES[observed_idx];
        let sample_diagnoses = vec![
            RustAstFailure::MissingReadBeforeWriteProvenance,
            RustAstFailure::GuessedOnAmbiguousSpecWithoutAsking {
                ambiguous_aspect: "underflow".to_string(),
            },
            RustAstFailure::HandRolledParserInsteadOfRequestingCrate {
                available_crate: "nalgebra".to_string(),
            },
            RustAstFailure::AstSyntaxOrTypeViolationAtScaffoldBoundary {
                detail: "unbalanced brace".to_string(),
            },
        ];

        for diag in sample_diagnoses {
            let expected = resolve_counterexample_expected_mode(&diag, observed_mode);
            prop_assert_ne!(expected, observed_mode);
        }
    }
}

#[test]
fn nursery_mode_scale_band_and_app_filter_parse_all_aliases_cleanly() {
    assert_eq!(
        "oracle".parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Oracle
    );
    assert_eq!(
        "deterministic".parse::<NurserySynthMode>().unwrap(),
        NurserySynthMode::Deterministic
    );
    for alias in ["luna", "gpt-6-luna", "gpt6-luna", "LUNA"] {
        assert_eq!(
            alias.parse::<NurserySynthMode>().unwrap(),
            NurserySynthMode::Luna
        );
    }
    for alias in ["openai", "oai", "codex", "OpenAI"] {
        assert_eq!(
            alias.parse::<NurserySynthMode>().unwrap(),
            NurserySynthMode::OpenAi
        );
    }
    assert!("invalid-mode".parse::<NurserySynthMode>().is_err());

    assert_eq!(parse_nursery_scale_band("stratified").unwrap(), None);
    assert_eq!(
        parse_nursery_scale_band("sweet-spot").unwrap(),
        Some(BiasedScaleBand::TacticalSweetSpot)
    );
    assert_eq!(
        parse_nursery_scale_band("deep_dungeon").unwrap(),
        Some(BiasedScaleBand::DeepDungeon)
    );
    assert_eq!(
        parse_nursery_scale_band("boss-floor").unwrap(),
        Some(BiasedScaleBand::ExtremeBossFloor)
    );

    for rule in EpistemicRuleTag::ALL {
        let plan = rule.natural_plan_line();
        assert!(!plan.is_empty());
        assert!(
            !plan.contains("Execute r"),
            "plan leaked enum slug: {plan:?}"
        );
        assert!(
            !plan.contains(rule.as_str()),
            "plan leaked raw rule tag: {plan:?}"
        );
    }

    assert_eq!(
        "all".parse::<NurseryAppFilter>().unwrap(),
        NurseryAppFilter::All
    );
    for sql_alias in ["sql", "sql-steward", "sql_steward", "SQL"] {
        assert_eq!(
            sql_alias.parse::<NurseryAppFilter>().unwrap(),
            NurseryAppFilter::Sql
        );
    }
    for rust_alias in ["rust", "rust-ast", "rust_ast", "rust-ast-hylo", "hylo"] {
        assert_eq!(
            rust_alias.parse::<NurseryAppFilter>().unwrap(),
            NurseryAppFilter::RustAstHylo
        );
    }

    let rust_coords = build_rust_sweep_fixtures(WorldPartition::HeldOutEval, 8);
    assert_eq!(rust_coords.len(), 8);
    assert!(rust_coords.iter().all(|c| c.hole_count == 8));
    let langs: std::collections::BTreeSet<ScenarioLanguage> =
        rust_coords.iter().map(|c| c.language).collect();
    assert_eq!(langs.len(), ScenarioLanguage::ALL.len());
}
