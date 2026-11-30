//! Restore the meaning of the previously signed two-day audience commission.
//! In that renderer one English IPC variant asked about actual attendance. The
//! serialized canonical text alone therefore cannot identify the question that was asked.
use super::*;
use crate::procedural_sql::{ArcTemplate, OperationalWorldPurpose};

pub(crate) fn archived_audience_claim(world: &ProceduralSqlWorld, node: &ScenarioBranchNode) -> bool {
    let Some(model) = world.operational() else { return false };
    if !matches!(model.purpose, OperationalWorldPurpose::Standard | OperationalWorldPurpose::Calibration)
        || !matches!(model.state.projection, DbProjectionOp::CohortRollup { window_scoped_cap: false })
        || !node.scenario.as_ref().is_some_and(|turn| turn.arc == ArcTemplate::CensoredCohort
            && turn.beat == StoryBeat::Resolution && turn.calibration_exercise.is_none())
    {
        return false;
    }
    let names = domains::audience::names(model);
    let (noun, campaign) = (names.noun, names.campaign);
    let canonical = format!("Can we claim at least 100 distinct {noun} for that {campaign}?");
    if node.canonical_spec.as_ref() != Some(&canonical) { return false; }
    let ipc = node.session.channel.is_subagent();
    let l = node.language();
    let alternate = !(model.seed >> 8).is_multiple_of(2);
    let mut original = match (l, ipc, alternate) {
        // The alternate IPC surface asked whether attendance actually met the target.
        (ScenarioLanguage::English, true, true) => return false,
        (ScenarioLanguage::English, false, true) =>
            format!("Would it be accurate to say that {campaign} reached at least 100 different {noun} over the two days?"),
        (ScenarioLanguage::English, false, false) => canonical,
        (_, true, _) if l != ScenarioLanguage::English => return false,
        _ => say!(l; "Can we claim that at least 100 distinct people took part over that period?",
                "我们能说这段时间至少有100位不同的人参加了吗？", "¿Podemos afirmar que en ese período participaron al menos 100 personas distintas?",
                "その期間に少なくとも100人が参加したと言えますか？ 同じ人は一度だけ数えます。",
                "Можем ли мы утверждать, что за это время участвовало не менее 100 разных человек?",
                "Können wir für diesen Zeitraum von mindestens 100 verschiedenen Teilnehmenden sprechen?",
                "Peut-on affirmer qu’au moins 100 personnes différentes ont participé sur cette période ?",
                "Bisakah kita menyatakan bahwa sedikitnya 100 orang berbeda ikut serta selama periode itu?"),
    };
    if node.user_prompt == original { return true; }
    if ipc { return false; }
    apply_shift_handoff(&mut original, model, StoryBeat::Resolution, l);
    node.user_prompt == original
}
