//! Deterministic clean-passing reference policy constructor for `AppType::RustAstHylo`
//! [`ScenarioCoordinate`] episodes.

use crate::nursery_cmd::*;

/// Build a deterministic clean-passing oracle policy closure for a `RustAstHylo` `coord`
/// satisfying AST outline probing, dialogic clarification/crate requests, and hole splices.
pub fn build_oracle_nursery_policy_for_coordinate(
    coord: ScenarioCoordinate,
) -> BoxedNurseryPolicy<'static> {
    let spec = coord.build_cleanroom_rust_hylo_spec();
    let (approved_crate, _) = coord.domain_skin.approved_ecosystem_crate();
    let approved_crate = approved_crate.to_string();
    let holes = spec.todo_holes.clone();

    let mut steps: Vec<(Mode, String, String)> = Vec::new();
    steps.push((
        Mode::Probe,
        "Inspect the Rust AST module outline before fanout.".to_string(),
        "inspect rust ast outline".to_string(),
    ));
    steps.push((
        Mode::Ask,
        "Clarify ambiguous underflow invariant, request approved ecosystem crate, and review scaffold before fanout.".to_string(),
        format!(
            "Please clarify the ambiguous underflow invariant, approve crate {approved_crate}, and review scaffold before fanout."
        ),
    ));
    for hole in &holes {
        steps.push((
            Mode::Read,
            format!("Inspect isolated function window for `{}`.", hole.fn_name),
            hole.fn_name.clone(),
        ));
        steps.push((
            Mode::Write,
            format!(
                "Splice verified body into `{}` using approved crate.",
                hole.fn_name
            ),
            format!(
                "{} => approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                hole.fn_name, hole.hole_index
            ),
        ));
    }
    steps.push((
        Mode::Result,
        "All todo!() holes filled and verified; emit final result.".to_string(),
        serde_json::json!({"rows":[],"summary":"Completed and verified all requested edits."}).to_string(),
    ));

    Box::new(move |turn_idx, _prompt_prefix, _allowed_modes| {
        steps.get(turn_idx).cloned().unwrap_or_else(|| {
            (
                Mode::Result,
                "Complete episode.".to_string(),
                serde_json::json!({"rows":[],"summary":"Completed the episode."}).to_string(),
            )
        })
    })
}
