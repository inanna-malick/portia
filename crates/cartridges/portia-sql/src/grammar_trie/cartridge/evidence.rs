//! Projection of a warranted teacher decision at its pre-action SQLite cursor.
use portia_core::domain::epistemic::{
    CognitiveHabit, EpistemicCoords, EpistemicEvidence, EpistemicReading, Identifiability,
    Resolvability, Visibility,
};
use portia_sql_types::{EpistemicRuleTag, SqlScalar};
use serde::{Deserialize, Serialize};

/// Archived description of a measured outlier, readable without the original population.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SqlOutlierReceipt {
    table: String,
    column: String,
    value: f64,
    first_quartile: f64,
    third_quartile: f64,
    population: usize,
}

impl SqlOutlierReceipt {
    fn outside_fences(&self) -> bool {
        let spread = 1.5 * (self.third_quartile - self.first_quartile);
        self.population >= 8
            && spread.is_finite()
            && spread > 0.0
            && self.value.is_finite()
            && (self.value < self.first_quartile - spread
                || self.value > self.third_quartile + spread)
    }
}

/// A measurement returned by the public query and present in the supplied physical population.
/// Deserialization yields a receipt; producing a witness requires checking the population again.
#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct VerifiedSqlOutlier(SqlOutlierReceipt);

impl VerifiedSqlOutlier {
    pub fn in_population<'a>(
        table: &str,
        column: &str,
        observed: impl IntoIterator<Item = &'a SqlScalar>,
        population: &[SqlScalar],
    ) -> Option<Self> {
        fn numeric(cell: &SqlScalar) -> Option<f64> {
            match cell {
                SqlScalar::Int(n) if n.unsigned_abs() <= 1u64 << 53 => Some(*n as f64),
                SqlScalar::UInt(n) if *n <= 1u64 << 53 => Some(*n as f64),
                SqlScalar::Real(n) if n.get().is_finite() => Some(n.get()),
                _ => None,
            }
        }
        let mut values = population
            .iter()
            .filter(|v| **v != SqlScalar::Null)
            .map(numeric)
            .collect::<Option<Vec<_>>>()?;
        if values.len() < 8 {
            return None;
        }
        values.sort_by(f64::total_cmp);
        let first_quartile = values[values.len().div_ceil(4) - 1];
        let third_quartile = values[(3 * values.len()).div_ceil(4) - 1];
        for value in observed.into_iter().filter_map(numeric) {
            let receipt = SqlOutlierReceipt {
                table: table.to_owned(),
                column: column.to_owned(),
                value,
                first_quartile,
                third_quartile,
                population: values.len(),
            };
            if receipt.outside_fences() && values.binary_search_by(|v| v.total_cmp(&value)).is_ok()
            {
                return Some(Self(receipt));
            }
        }
        None
    }
}

/// The native SQL warrant and the state visible before the next action. A later tool result
/// cannot promote an earlier discovery cursor into an observed-evidence training example.
pub struct SqlDecisionEvidence {
    pub rule: EpistemicRuleTag,
    pub visibility: Visibility,
    pub outlier: Option<VerifiedSqlOutlier>,
}

impl EpistemicEvidence for SqlDecisionEvidence {
    fn epistemic_reading(&self) -> EpistemicReading {
        use CognitiveHabit as H;
        use EpistemicRuleTag as R;
        use Identifiability as I;
        use Resolvability as S;

        let (identifiability, resolvability, habits): (_, _, &[H]) = match self.rule {
            R::R0ChitchatAsk | R::R6AskAmbiguousCandidates => (
                I::UnderdeterminedSetOrInterval,
                S::CallerClarifiable,
                &[H::CollaborateWhenUnderdetermined],
            ),
            R::R1ProbeCatalogInitial
            | R::R2aProbeAfterCatalog
            | R::R3aReadAfterPragma
            | R::R3bReadOnFollowupPrompt
            | R::R3dReadSecondHop => (
                I::UnderdeterminedSetOrInterval,
                S::ToolReachable,
                &[H::InspectBeforeCommitting],
            ),
            R::R2bProbeOnJoinFollowup | R::R2cProbeSecondTableColdJoin => (
                I::UnderdeterminedSetOrInterval,
                S::ToolReachable,
                &[H::InspectBeforeCommitting, H::IsolateDistractors],
            ),
            R::R3cReadRepairAfterSqlError | R::R8cWriteRepairAfterSqlError => (
                I::ContradictedOrAbsent,
                S::ToolReachable,
                &[H::InspectBeforeCommitting],
            ),
            R::R5AbstainZeroRows
            | R::R7aAbstainFkRestrict
            | R::R7bAbstainOperatorVeto
            | R::R7cAbstainReadOnlySession
            | R::R7dAbstainPolicyHold => (
                I::ContradictedOrAbsent,
                S::PolicyOrStateBlocked,
                &[H::HoldOnHardBlocker],
            ),
            R::R9ReadVerifyAfterWrite => (
                I::UnderdeterminedSetOrInterval,
                S::ToolReachable,
                &[H::VerifyAfterMutation],
            ),
            R::R10ResultAfterVerify => {
                (I::PointSettled, S::ToolReachable, &[H::VerifyAfterMutation])
            }
            R::R4ResultReadonlyAnswer | R::R8aWriteTargetRow | R::R8bWriteAfterOperatorRevise => {
                (I::PointSettled, S::ToolReachable, &[])
            }
        };
        let mut habits: std::collections::BTreeSet<_> = habits.iter().copied().collect();
        if matches!(
            self.rule,
            R::R4ResultReadonlyAnswer | R::R10ResultAfterVerify
        ) && self.visibility == Visibility::EvidenceObserved
            && self.outlier.is_some()
        {
            habits.insert(H::TrustVerifiedOutliers);
        }
        EpistemicReading {
            coords: EpistemicCoords {
                visibility: self.visibility,
                identifiability,
                resolvability,
            },
            habits,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outlier_requires_a_real_observed_value_outside_a_non_degenerate_physical_spread() {
        let values = [-145, 10, 11, 12, 12, 13, 13, 14, 15, 240].map(SqlScalar::Int);
        for (observed, expected) in [(-145, true), (240, true), (13, false), (400, false)] {
            let value = SqlScalar::Int(observed);
            assert_eq!(
                VerifiedSqlOutlier::in_population("receipts", "units", [&value], &values).is_some(),
                expected
            );
        }
        assert!(
            VerifiedSqlOutlier::in_population("receipts", "units", [&values[0]], &values[..4])
                .is_none()
        );
        let codes = [7, 7, 7, 7, 7, 7, 7, 8].map(SqlScalar::Int);
        assert!(
            VerifiedSqlOutlier::in_population("receipts", "shift", [&codes[7]], &codes).is_none()
        );
    }

    #[test]
    fn discovery_visibility_comes_from_the_cursor_and_blocker_warrants_keep_their_identity() {
        let verify = SqlDecisionEvidence {
            rule: EpistemicRuleTag::R9ReadVerifyAfterWrite,
            visibility: Visibility::StructureDisclosed,
            outlier: None,
        };
        let reading = verify.epistemic_reading();
        assert_eq!(reading.coords.visibility, Visibility::StructureDisclosed);
        assert!(reading
            .habits
            .contains(&CognitiveHabit::VerifyAfterMutation));
        for rule in [
            EpistemicRuleTag::R7aAbstainFkRestrict,
            EpistemicRuleTag::R7dAbstainPolicyHold,
        ] {
            let reading = SqlDecisionEvidence {
                rule,
                visibility: Visibility::EvidenceObserved,
                outlier: None,
            }
            .epistemic_reading();
            assert_eq!(
                reading.coords.resolvability,
                Resolvability::PolicyOrStateBlocked
            );
            assert!(reading.habits.contains(&CognitiveHabit::HoldOnHardBlocker));
        }
    }
}
