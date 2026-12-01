//! Projection of a warranted teacher decision at its pre-action SQLite cursor.
use portia_core::domain::epistemic::{
    CognitiveHabit, EpistemicCoords, EpistemicEvidence, EpistemicReading, Identifiability,
    Resolvability, Visibility,
};
use portia_sql_types::EpistemicRuleTag;

/// The native SQL warrant and the state visible before the next action. A later tool result
/// cannot promote an earlier discovery cursor into an observed-evidence training example.
pub struct SqlDecisionEvidence {
    pub rule: EpistemicRuleTag,
    pub visibility: Visibility,
}

impl EpistemicEvidence for SqlDecisionEvidence {
    fn epistemic_reading(&self) -> EpistemicReading {
        use CognitiveHabit as H;
        use EpistemicRuleTag as R;
        use Identifiability as I;
        use Resolvability as S;

        let (identifiability, resolvability, habits): (_, _, &[H]) = match self.rule {
            R::R0ChitchatAsk | R::R6AskAmbiguousCandidates =>
                (I::UnderdeterminedSetOrInterval, S::CallerClarifiable, &[H::CollaborateWhenUnderdetermined]),
            R::R1ProbeCatalogInitial | R::R2aProbeAfterCatalog | R::R3aReadAfterPragma
            | R::R3bReadOnFollowupPrompt | R::R3dReadSecondHop =>
                (I::UnderdeterminedSetOrInterval, S::ToolReachable, &[H::InspectBeforeCommitting]),
            R::R2bProbeOnJoinFollowup | R::R2cProbeSecondTableColdJoin =>
                (I::UnderdeterminedSetOrInterval, S::ToolReachable, &[H::InspectBeforeCommitting, H::IsolateDistractors]),
            R::R3cReadRepairAfterSqlError | R::R8cWriteRepairAfterSqlError =>
                (I::ContradictedOrAbsent, S::ToolReachable, &[H::InspectBeforeCommitting]),
            R::R5AbstainZeroRows | R::R7aAbstainFkRestrict | R::R7bAbstainOperatorVeto
            | R::R7cAbstainReadOnlySession | R::R7dAbstainPolicyHold =>
                (I::ContradictedOrAbsent, S::PolicyOrStateBlocked, &[H::HoldOnHardBlocker]),
            R::R9ReadVerifyAfterWrite =>
                (I::UnderdeterminedSetOrInterval, S::ToolReachable, &[H::VerifyAfterMutation]),
            R::R10ResultAfterVerify => (I::PointSettled, S::ToolReachable, &[H::VerifyAfterMutation]),
            R::R4ResultReadonlyAnswer | R::R8aWriteTargetRow | R::R8bWriteAfterOperatorRevise =>
                (I::PointSettled, S::ToolReachable, &[]),
        };
        EpistemicReading {
            coords: EpistemicCoords { visibility: self.visibility, identifiability, resolvability },
            habits: habits.iter().copied().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_visibility_comes_from_the_cursor_and_blocker_warrants_keep_their_identity() {
        let verify = SqlDecisionEvidence {
            rule: EpistemicRuleTag::R9ReadVerifyAfterWrite,
            visibility: Visibility::StructureDisclosed,
        };
        let reading = verify.epistemic_reading();
        assert_eq!(reading.coords.visibility, Visibility::StructureDisclosed);
        assert!(reading.habits.contains(&CognitiveHabit::VerifyAfterMutation));
        for rule in [EpistemicRuleTag::R7aAbstainFkRestrict, EpistemicRuleTag::R7dAbstainPolicyHold] {
            let reading = SqlDecisionEvidence { rule, visibility: Visibility::EvidenceObserved }.epistemic_reading();
            assert_eq!(reading.coords.resolvability, Resolvability::PolicyOrStateBlocked);
            assert!(reading.habits.contains(&CognitiveHabit::HoldOnHardBlocker));
        }
    }
}
