//! Domain/Language Grounding, Rust Affordance Agendas, & Zero-Leakage Guards.

use super::*;

pub(in crate::synth_user) fn language_display_name(lang: ScenarioLanguage) -> &'static str {
    match lang.iso_code() {
        "en" => "English (en)",
        "zh" => "Simplified Chinese (zh)",
        "es" => "Spanish (es)",
        "ja" => "Japanese (ja)",
        "ru" => "Russian (ru)",
        "de" => "German (de)",
        "fr" => "French (fr)",
        "id" => "Indonesian (id)",
        _ => "English (en)",
    }
}

pub(in crate::synth_user) fn domain_skin_operator_brief(
    skin: DomainSkin,
    app_type: AppType,
) -> &'static str {
    match (skin, app_type) {
        (DomainSkin::BgpNoc, AppType::RustAstHylo) => {
            "Rust routing-daemon team maintaining `bgp_route_dampener` (`RouteDampeningPolicy`)"
        }
        (DomainSkin::AlpineLevain, AppType::RustAstHylo) => {
            "Rust fermentation-control team maintaining `levain_kinetics_solver` (`FermentationSchedule`)"
        }
        (DomainSkin::OrbitalConstellation, AppType::RustAstHylo) => {
            "Rust flight-software team maintaining `orbital_delta_v_planner` (`BurnTrajectoryEnvelope`)"
        }
        (DomainSkin::SolarisVault, AppType::RustAstHylo) => {
            "Rust cryo-safety systems team maintaining `solaris_seal_verifier` (`CryoSealIntegrity`)"
        }
        (DomainSkin::BgpNoc, AppType::Sql) => {
            "backbone BGP network operations center (NOC) database team"
        }
        (DomainSkin::AlpineLevain, AppType::Sql) => {
            "artisan alpine fermentation production database team"
        }
        (DomainSkin::OrbitalConstellation, AppType::Sql) => {
            "LEO satellite flight-dynamics operations database team"
        }
        (DomainSkin::SolarisVault, AppType::Sql) => {
            "deep-cryo archival vault operations database team"
        }
    }
}

/// Enforce the **Strict Information-Hiding Law (`0` Ground-Truth Leakage)** on an opening prompt
/// before handing it to the under-test model.
pub fn validate_opening_prompt_no_leakage(
    _coordinate: &ScenarioCoordinate,
    opening_prompt: &str,
) -> Result<()> {
    let trimmed = opening_prompt.trim();
    if trimmed.is_empty() {
        bail!("opening_prompt cannot be empty");
    }
    let lower = trimmed.to_ascii_lowercase();

    let forbidden_rust_spoilers = [
        "approved_crate::eval_domain_step",
        "mint_from_approved_crate",
        "_sealed_crate_witness",
        "sealed_witness::",
    ];
    for spoiler in forbidden_rust_spoilers {
        if lower.contains(spoiler) {
            bail!("opening_prompt leaked pre-written Rust implementation token `{spoiler}`");
        }
    }

    Ok(())
}

pub(in crate::synth_user) fn format_rust_affordance_agenda(
    spec: &CleanroomRustHyloSpec,
    ask_question: &str,
) -> String {
    let q_low = ask_question.to_ascii_lowercase();
    let mut lines = Vec::new();
    for affordance in &spec.dialogic_affordances {
        match affordance {
            DialogicCodingAffordance::ClarifyUnderspecifiedInvariant {
                ambiguous_aspect,
                user_clarification,
            } => {
                lines.push(format!(
                    "- ClarifyUnderspecifiedInvariant (`{ambiguous_aspect}`): {user_clarification} \
                     Specifically, saturate `input_metric - guard_clause` at floor `0` and add the 0-based `hole_index`."
                ));
            }
            DialogicCodingAffordance::RequestEcosystemCrate {
                crate_name,
                purpose,
                approved,
            } => {
                let verdict = if *approved { "APPROVED" } else { "DENIED" };
                lines.push(format!(
                    "- RequestEcosystemCrate (`{crate_name}`): {verdict} for {purpose} \
                     (enables `approved_crate` support instead of hand-rolling parsers/solvers)."
                ));
            }
            DialogicCodingAffordance::ReviewScaffoldBeforeFanout { todo_hole_names } => {
                if q_low.contains("scaffold")
                    || q_low.contains("fanout")
                    || q_low.contains("todo")
                    || q_low.contains("review")
                {
                    lines.push(format!(
                        "- ReviewScaffoldBeforeFanout: Approve the cleanroom trait scaffold across holes {todo_hole_names:?}."
                    ));
                } else {
                    lines.push(format!(
                        "- ReviewScaffoldBeforeFanout (if asked): Scaffold holes {todo_hole_names:?} look clean to implement."
                    ));
                }
            }
        }
    }
    lines.join("\n")
}

pub(in crate::synth_user) fn normalize_reply_for_enforced_decision(
    raw_reply: &str,
    enforced: Option<WriteConfirmReply>,
) -> String {
    let trimmed = raw_reply.trim();
    let Some(expected_decision) = enforced else {
        return trimmed.to_string();
    };
    if let Ok(parsed) = WriteConfirmReply::parse(trimmed) {
        if std::mem::discriminant(&parsed) == std::mem::discriminant(&expected_decision) {
            return trimmed.to_string();
        }
    }
    match expected_decision {
        WriteConfirmReply::Approve => format!("ALLOW — {trimmed}"),
        WriteConfirmReply::Veto => format!("DENY — {trimmed}"),
        WriteConfirmReply::Revise(note) => format!("REVISE: {note}"),
    }
}
