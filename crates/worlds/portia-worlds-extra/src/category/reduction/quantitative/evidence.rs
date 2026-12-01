use super::{dag, ComputationDag, QuantitativeError, QuantitativeSeed};
use crate::category::{Certificate, QuantityUnit, RationalValue, SemanticValue};
use serde::{Deserialize, Serialize};

/// Native witness retained alongside the common epistemic coordinates on mined endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantitativeEvidence {
    pub seed: QuantitativeSeed,
    pub first_balance: i64,
    pub exact_result: RationalValue,
    pub result_unit: QuantityUnit,
    pub distractor_identifier: Option<i64>,
}

impl QuantitativeSeed {
    pub fn evidence(&self) -> Result<QuantitativeEvidence, QuantitativeError> {
        self.to_tape()?;
        let (n, identifier) = self.operands();
        let world = dag::build(self, &n, identifier);
        let Certificate::Unique {
            value: SemanticValue::Rational { value, unit, .. },
        } = world.certificate
        else {
            return Err(QuantitativeError::Invalid(
                "expected an exact quantitative certificate",
            ));
        };
        let first_balance = if self.debit_first {
            n.opening
                - match self.dag {
                    ComputationDag::TwoBranchDifference => n.debit * n.outbound_count,
                    _ => n.debit,
                }
        } else {
            n.opening
                + match self.dag {
                    ComputationDag::TwoBranchDifference | ComputationDag::EqualLot => {
                        n.credit * n.inbound_count
                    }
                    ComputationDag::RateScaling => n.credit * n.inbound_count / 100,
                    _ => n.credit,
                }
        };
        Ok(QuantitativeEvidence {
            seed: self.clone(),
            first_balance,
            exact_result: value,
            result_unit: unit,
            distractor_identifier: identifier,
        })
    }
}

impl portia_core::domain::epistemic::EpistemicEvidence for QuantitativeEvidence {
    fn epistemic_reading(&self) -> portia_core::domain::epistemic::EpistemicReading {
        use portia_core::domain::epistemic::{
            CognitiveHabit, EpistemicCoords, EpistemicReading, Identifiability, Resolvability,
            Visibility,
        };
        let mut habits =
            std::collections::BTreeSet::from([CognitiveHabit::InspectBeforeCommitting]);
        if self.distractor_identifier.is_some() {
            habits.insert(CognitiveHabit::IsolateDistractors);
        }
        if self.seed.extreme || self.first_balance < 0 || self.exact_result.num < 0 {
            habits.insert(CognitiveHabit::TrustVerifiedOutliers);
        }
        EpistemicReading {
            coords: EpistemicCoords {
                visibility: Visibility::EvidenceObserved,
                identifiability: Identifiability::PointSettled,
                resolvability: Resolvability::ToolReachable,
            },
            habits,
        }
    }
}
