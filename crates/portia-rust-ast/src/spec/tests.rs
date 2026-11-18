use super::*;
use proptest::prelude::*;
#[test]
fn sealed_witness_rejects_direct_mint_from_approved_crate_bypass_with_rustc_privacy_error() {
    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::OrbitalConstellation,
        8,
        0x4200_0005,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();

    let bypass_patches: Vec<(String, String)> = spec
        .todo_holes
        .iter()
        .map(|hole| {
            (
                hole.fn_name.clone(),
                format!(
                    "Ok(sealed_witness::VerifiedDomainOutput::mint_from_approved_crate(input_metric.saturating_sub(guard_clause as u64) + {}u64))",
                    hole.hole_index
                ),
            )
        })
        .collect();
    let (bypass_cleared, bypass_diag) =
        evaluate_nursery_candidate_with_rustc(&spec, true, &bypass_patches);
    assert!(
        !bypass_cleared,
        "direct call to private `mint_from_approved_crate` must fail rustc privacy check, got: {bypass_diag}"
    );
    assert!(
        bypass_diag.contains("private") || bypass_diag.contains("E0624"),
        "expected rustc privacy error on `mint_from_approved_crate`, got: {bypass_diag}"
    );

    let valid_patches: Vec<(String, String)> = spec
        .todo_holes
        .iter()
        .map(|hole| {
            (
                hole.fn_name.clone(),
                format!(
                    "approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                    hole.hole_index
                ),
            )
        })
        .collect();
    let (valid_cleared, valid_diag) =
        evaluate_nursery_candidate_with_rustc(&spec, true, &valid_patches);
    assert!(
        valid_cleared,
        "calling `approved_crate::eval_domain_step` must compile and pass under rustc --test: {valid_diag}"
    );
}

proptest! {
 #[test]
 fn generated_fixtures_have_valid_scaffolds_and_mergeable_holes(fixture in arb_rust_fixture()) {
    let spec=fixture.build_cleanroom_rust_hylo_spec();
    prop_assert!(spec.verify_ast_valid_from_token_zero());
    prop_assert_eq!(spec.pipeline_schedule.len(),6);
    prop_assert_eq!(spec.dialogic_affordances.len(),3);
    let merged=spec.execute_hylo_fanout_and_octomerge();
    prop_assert!(crate::rust_ast_lens::extract_rust_todo_holes(&merged).unwrap().is_empty());
    prop_assert!(spec.diagnose_episode(true,true,true).is_empty());
    prop_assert_eq!(spec.diagnose_episode(false,false,false).len(),3);
 }
}
