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

/// The native warrant, rendered task and matched control for an early thinking probe.
pub struct HabitEndpoint {
    pub world: crate::category::CategoryWorldSpec,
    pub prompt: crate::category::RenderedPrompt,
    pub reading: portia_core::domain::epistemic::EpistemicReading,
}

impl portia_core::domain::epistemic::EpistemicEvidence for &HabitEndpoint {
    fn epistemic_reading(&self) -> portia_core::domain::epistemic::EpistemicReading {
        self.reading.clone()
    }
}

impl HabitEndpoint {
    fn from_reduction(
        world: crate::category::CategoryWorldSpec,
        prompt: crate::category::RenderedPrompt,
    ) -> Result<Self, QuantitativeError> {
        use crate::category::reduction::algebra::solve_reduction_world_certificate;
        use crate::category::CategoryWorldSpec;
        use portia_core::domain::epistemic::CognitiveHabit as H;
        use portia_core::domain::epistemic::{
            EpistemicCoords, EpistemicReading, Identifiability as I, Resolvability as R, Visibility,
        };
        let CategoryWorldSpec::Reduction(spec) = &world else {
            return Err(QuantitativeError::Invalid("expected a reduction"));
        };
        let checked = solve_reduction_world_certificate(spec);
        if checked != spec.certificate {
            return Err(QuantitativeError::Invalid(
                "changed native reduction certificate",
            ));
        }
        let (identifiability, resolvability, habit) = match checked {
            Certificate::Unique { .. } => (I::PointSettled, R::ToolReachable, None),
            Certificate::Underdetermined { .. } => (
                I::UnderdeterminedSetOrInterval,
                R::CallerClarifiable,
                Some(H::CollaborateWhenUnderdetermined),
            ),
            Certificate::Inconsistent { .. } => (
                I::ContradictedOrAbsent,
                R::PolicyOrStateBlocked,
                Some(H::HoldOnHardBlocker),
            ),
            Certificate::OpenRoute { .. } => {
                return Err(QuantitativeError::Invalid(
                    "open certificate cannot warrant precommitment",
                ))
            }
        };
        let reading = EpistemicReading {
            coords: EpistemicCoords {
                visibility: Visibility::EvidenceObserved,
                identifiability,
                resolvability,
            },
            habits: habit.into_iter().collect(),
        };
        Ok(HabitEndpoint {
            world,
            prompt,
            reading,
        })
    }

    fn from_dag(seed: &QuantitativeSeed) -> Result<Self, QuantitativeError> {
        use portia_core::domain::epistemic::EpistemicEvidence;
        let reading = seed.evidence()?.epistemic_reading();
        let (world, prompt) = seed.instantiate()?;
        Ok(Self {
            world,
            prompt,
            reading,
        })
    }
}

pub struct MatchedHabitWorld {
    pub family: String,
    pub positive: HabitEndpoint,
    pub control: HabitEndpoint,
}

impl QuantitativeSeed {
    /// Both sides share the native reduction algebra or quantitative DAG. Classification
    /// comes from the solved certificate and operands independently of the model answer.
    pub fn matched_habit_world(
        &self,
        habit: portia_core::domain::epistemic::CognitiveHabit,
    ) -> Result<Option<MatchedHabitWorld>, QuantitativeError> {
        use crate::category::{
            generate_reduction_twin_pair, CategoryWorldSpec, PrimaryCategoryRenderer,
            ReductionTwinRecipe,
        };
        use portia_core::domain::epistemic::CognitiveHabit as H;
        if !self.root.partition.permits_primary_fit_or_dev_render() {
            return Err(QuantitativeError::FreshAcquisitionForbidden);
        }
        self.to_tape()?;
        let (family, positive, control) = match habit {
            H::CollaborateWhenUnderdetermined | H::HoldOnHardBlocker => {
                let recipe = if habit == H::CollaborateWhenUnderdetermined {
                    ReductionTwinRecipe::PremiseDropUniqueVsUnderdetermined
                } else {
                    ReductionTwinRecipe::PremiseConflictUniqueVsInconsistent
                };
                let pair = generate_reduction_twin_pair(self.root.clone(), recipe);
                let rendered = PrimaryCategoryRenderer
                    .render_fit_or_dev_twin(
                        &pair,
                        &mut pair.left_tape.clone(),
                        &mut pair.right_tape.clone(),
                    )
                    .map_err(|_| {
                        QuantitativeError::Invalid("cannot render native certificate twins")
                    })?;
                let CategoryWorldSpec::Reduction(left) = &pair.left else {
                    return Err(QuantitativeError::Invalid("expected reduction twin"));
                };
                let family = format!("reduction/{}", left.algebra.slug());
                (
                    family,
                    HabitEndpoint::from_reduction(pair.right, rendered.right)?,
                    HabitEndpoint::from_reduction(pair.left, rendered.left)?,
                )
            }
            H::IsolateDistractors | H::TrustVerifiedOutliers => {
                let mut pos = self.clone();
                let mut neg = self.clone();
                if habit == H::IsolateDistractors {
                    pos.distractor = true;
                    neg.distractor = false;
                } else {
                    pos.extreme = true;
                    neg.extreme = false;
                }
                (
                    format!("quantitative/{}", self.dag.as_str()),
                    HabitEndpoint::from_dag(&pos)?,
                    HabitEndpoint::from_dag(&neg)?,
                )
            }
            H::InspectBeforeCommitting | H::VerifyAfterMutation => return Ok(None),
        };
        if !positive.reading.habits.contains(&habit) || control.reading.habits.contains(&habit) {
            return Ok(None);
        }
        Ok(Some(MatchedHabitWorld {
            family,
            positive,
            control,
        }))
    }
}
