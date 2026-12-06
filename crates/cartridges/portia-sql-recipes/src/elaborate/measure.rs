//! Harvest selectors owned by the same SQL declaration as their physical leaves.
use super::*;
use portia_arch::ir_id::ClipboardSlotId;
use portia_core::domain::epistemic::{CognitiveHabit, ThinkingSubcone};
use portia_core::MountPolicy;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipboardPulse {
    Latch,
    Discharge,
    Read,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SqlMeasurementDuty {
    Decision {
        rule: EpistemicRuleTag,
    },
    ColdUninspectedHeadwind,
    ProseRepeatHeadwind { mode: Mode },
    PrecommitmentHabit { habit: CognitiveHabit },
    ThinkingSubconeSensor {
        subcone: ThinkingSubcone,
    },
    ThinkingSubconeHandoff {
        subcone: ThinkingSubcone,
    },
    ThinkingSubconeHandsOffGuard {
        subcone: ThinkingSubcone,
    },
    RunawayThought,
    CompletedThought,
    EmitThoughtClose {
        token: TokenId,
    },
    Clipboard {
        slot: ClipboardSlotId,
        pulse: ClipboardPulse,
    },
    TaskBoundaryDischarge,
    PersistentClipboard,
    SchemaIdentifierKey,
    SelectIdentifierQuery,
    VerifiedPlanStamp,
    ToolSchemaProvenance,
    ToolBoundaryStamp,
    ReadSchemaProvenance,
    ToolObservationBoundary,
    GqaHabitRelease,
    ModePlanParrotCloak { mode: Mode },
}

impl SqlMeasurementDuty {
    /// Non-intervened (`0.0` target rotation) guard duty for Sub-cone B (`FreshEvidenceHandsOff`).
    pub const FRESH_EVIDENCE_HANDS_OFF: Self = Self::ThinkingSubconeHandsOffGuard {
        subcone: ThinkingSubcone::FreshEvidenceHandsOff,
    };

    #[must_use]
    pub const fn thinking_subcone(&self) -> Option<ThinkingSubcone> {
        match self {
            Self::ThinkingSubconeSensor { subcone }
            | Self::ThinkingSubconeHandoff { subcone }
            | Self::ThinkingSubconeHandsOffGuard { subcone } => Some(*subcone),
            Self::Decision { .. }
            | Self::ColdUninspectedHeadwind
            | Self::ProseRepeatHeadwind { .. }
            | Self::PrecommitmentHabit { .. }
            | Self::RunawayThought
            | Self::CompletedThought
            | Self::EmitThoughtClose { .. }
            | Self::Clipboard { .. }
            | Self::TaskBoundaryDischarge
            | Self::PersistentClipboard
            | Self::SchemaIdentifierKey
            | Self::SelectIdentifierQuery
            | Self::VerifiedPlanStamp
            | Self::ToolSchemaProvenance
            | Self::ToolBoundaryStamp
            | Self::ReadSchemaProvenance
            | Self::ToolObservationBoundary
            | Self::GqaHabitRelease
            | Self::ModePlanParrotCloak { .. } => None,
        }
    }

    #[must_use]
    pub const fn is_hands_off_guard(&self) -> bool {
        matches!(self, Self::ThinkingSubconeHandsOffGuard { .. })
    }

    /// Target geodesic microturn amplitude (`0.0` for Sub-cone B hands-off guard folds).
    #[must_use]
    pub const fn target_rotation_rad(&self) -> Option<f64> {
        match self {
            Self::ThinkingSubconeHandsOffGuard { .. } => Some(0.0),
            Self::ThinkingSubconeSensor { .. }
            | Self::ThinkingSubconeHandoff { .. }
            | Self::PrecommitmentHabit { .. } => Some(SQL_ORIENT_MICROTURN_RAD),
            Self::Decision { .. }
            | Self::ColdUninspectedHeadwind
            | Self::ProseRepeatHeadwind { .. }
            | Self::RunawayThought
            | Self::CompletedThought
            | Self::EmitThoughtClose { .. }
            | Self::Clipboard { .. }
            | Self::TaskBoundaryDischarge
            | Self::PersistentClipboard
            | Self::SchemaIdentifierKey
            | Self::SelectIdentifierQuery
            | Self::VerifiedPlanStamp
            | Self::ToolSchemaProvenance
            | Self::ToolBoundaryStamp
            | Self::ReadSchemaProvenance
            | Self::ToolObservationBoundary
            | Self::GqaHabitRelease
            | Self::ModePlanParrotCloak { .. } => None,
        }
    }
}

/// Checkpoint-independent leaf identity for joining SQL receipts to the allocated circuit.
pub struct SqlMeasurementLeaf {
    pub scoped: String,
    pub name: String,
    pub mount: MountPolicy,
    pub rail_receiver: Option<SqlRailReceiver>,
    pub duty: Option<SqlMeasurementDuty>,
    /// Source of the deferred W_U direction for the reader or a fractionated motor.
    pub decision_readout: Option<EpistemicRuleTag>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SqlRailReceiver {
    Motor,
    Clipboard,
}

impl SqlRecipe {
    /// Non-intervened Sub-cone B (`ThinkingSubcone::FreshEvidenceHandsOff`) guard duty descriptor
    /// (`0.0` target rotation; harvested as background/guard rows against `ThinkingStance` fits so
    /// `BoundedSocSlack <= 0.25` rejects perturbations to first-pass evidence reasoning).
    #[must_use]
    pub fn thinking_subcone_hands_off_guard(&self) -> Option<SqlMeasurementLeaf> {
        self.stance.as_ref()?.thinking_close?;
        let name = ThinkingSubcone::FreshEvidenceHandsOff.as_str();
        Some(SqlMeasurementLeaf {
            scoped: format!(
                "portia_sql_{:?}/{}/{name}",
                self.scale_tier,
                SqlStanceRecipe::THINKING_CHOREOGRAPHY_SCOPE,
            ),
            name: name.to_owned(),
            mount: MountPolicy::DynamicBank(CartridgeBank::ThinkingStance),
            rail_receiver: None,
            duty: Some(SqlMeasurementDuty::FRESH_EVIDENCE_HANDS_OFF),
            decision_readout: None,
        })
    }

    /// Exact allocated names, before or after placement. Each row must retain its
    /// physical prompt, bank, cursor, world and calibration fold independently.
    pub fn native_measurement_duties(&self) -> Vec<SqlMeasurementLeaf> {
        use SqlMeasurementDuty as D;
        let mut declared: BTreeMap<String, D> = BTreeMap::from([
            (
                "rule_evidence_reader".into(),
                D::Decision {
                    rule: Rule::R8aWriteTargetRow,
                },
            ),
            ("release_runaway_thought".into(), D::RunawayThought),
            ("recognize_completed_thought".into(), D::CompletedThought),
            ("task_boundary_discharge".into(), D::TaskBoundaryDischarge),
            ("obligation_clipboard".into(), D::PersistentClipboard),
            ("schema_identifier_key".into(), D::SchemaIdentifierKey),
            ("select_identifier_query".into(), D::SelectIdentifierQuery),
            ("stamp_think_verification".into(), D::VerifiedPlanStamp),
            (
                "stamp_toolobs_schema_provenance".into(),
                D::ToolSchemaProvenance,
            ),
            (
                "stamp_toolobs_boundary_inhibition".into(),
                D::ToolBoundaryStamp,
            ),
            (
                "read_full_select_schema_epistemic_bus".into(),
                D::ReadSchemaProvenance,
            ),
            (
                "toolobs_deltanet_decay_scrub".into(),
                D::ToolObservationBoundary,
            ),
            ("gqa_habit_eyelid_unblend".into(), D::GqaHabitRelease),
        ]);
        for mode in Mode::ALL {
            declared.insert(
                format!(
                    "plan_{}_gqa_parrot_unblend",
                    mode.typed_name().to_ascii_lowercase()
                ),
                D::ModePlanParrotCloak { mode },
            );
        }
        for mode in [Mode::Ask, Mode::Abstain, Mode::Result] {
            declared.insert(format!("payload_{}_repeat_headwind", mode.typed_name().to_ascii_lowercase()), D::ProseRepeatHeadwind { mode });
        }
        for &rule in EpistemicRuleTag::ALL.iter() {
            declared.insert(rule.as_str().into(), D::Decision { rule });
            declared.insert(format!("ribbon_{rule}"), D::Decision { rule });
            if let Some(schedule) = self.orient_router.margin_assists.get(&rule) {
                for step in 0..schedule.turns {
                    declared.insert(format!("{rule}/turn_{step}"), D::Decision { rule });
                }
            }
        }
        if let Some(stance) = &self.stance {
            if let Some(token) = stance.thinking_close {
                declared.insert("cold_uninspected_headwind".into(), D::ColdUninspectedHeadwind);
                for (habit, name) in CognitiveHabit::PRECOMMITMENT {
                    declared.insert(name.into(), D::PrecommitmentHabit { habit });
                }
                declared.insert(
                    SqlStanceRecipe::INSPECT_BEFORE_COMMITTING_LEAF.into(),
                    D::PrecommitmentHabit {
                        habit: CognitiveHabit::InspectBeforeCommitting,
                    },
                );
                for (subcone, _) in ThinkingSubcone::ALL {
                    match subcone {
                        ThinkingSubcone::UninspectedSpeculationToScout => {
                            declared.insert(
                                SqlStanceRecipe::UNINSPECTED_SPECULATION_SENSOR_LEAF.into(),
                                D::ThinkingSubconeSensor { subcone },
                            );
                            declared.insert(
                                subcone.as_str().into(),
                                D::ThinkingSubconeHandoff { subcone },
                            );
                        }
                        ThinkingSubcone::FreshEvidenceHandsOff => {
                            // Registered via `thinking_subcone_hands_off_guard` (`0.0` target write);
                            // never allocated as an active `Circuit::Wire` emitter.
                            debug_assert!(!subcone.requires_active_steering());
                        }
                        ThinkingSubcone::PostSettlementCircularHandoff => {
                            declared.insert(
                                SqlStanceRecipe::POST_SETTLEMENT_CIRCULAR_SENSOR_LEAF.into(),
                                D::ThinkingSubconeSensor { subcone },
                            );
                            declared.insert(
                                subcone.as_str().into(),
                                D::ThinkingSubconeHandoff { subcone },
                            );
                        }
                    }
                }
                for turn in 0..stance.motor.turns {
                    declared.insert(
                        format!("emit_think_close/turn_{turn}"),
                        D::EmitThoughtClose { token },
                    );
                }
            }
            if let Some(slot) = stance.clipboard.as_ref().and_then(|card| card.slots.first()) {
                for (name, pulse) in [
                    ("latch", ClipboardPulse::Latch),
                    ("discharge", ClipboardPulse::Discharge),
                    ("read", ClipboardPulse::Read),
                ] {
                    declared.insert(
                        format!("fk_restrict_{name}"),
                        D::Clipboard {
                            slot: slot.id,
                            pulse,
                        },
                    );
                }
            }
        }
        let mut duties = Vec::new();
        fn collect(
            c: &Circuit,
            path: &str,
            mount: MountPolicy,
            declared: &BTreeMap<String, D>,
            duties: &mut Vec<SqlMeasurementLeaf>,
        ) {
            match c {
                Circuit::Wire(w) => {
                    if let Some(name) = w.leaf_name() {
                        use portia_compiler::ir::{OrganRole, StagePlacement};
                        let rail_receiver = match (w.organ(), w.requested_placement()) {
                            (Organ::MarginAssist { .. }, _)
                            | (
                                Organ::ResidualRotation { .. },
                                StagePlacement::ProfileGuided {
                                    role: OrganRole::ActuatorTransmission,
                                    ..
                                },
                            ) => Some(SqlRailReceiver::Motor),
                            (Organ::PinIntent { .. }, _) => Some(SqlRailReceiver::Clipboard),
                            _ => None,
                        };
                        let decision_readout = match declared.get(name) {
                            Some(D::Decision { rule }) if rail_receiver == Some(SqlRailReceiver::Motor)
                                || matches!((w.organ(), w.requested_placement()), (Organ::ResidualRotation { .. }, StagePlacement::ProfileGuided { role: OrganRole::Readability, .. })) => Some(*rule),
                            _ => None,
                        };
                        duties.push(SqlMeasurementLeaf {
                            decision_readout,
                            scoped: format!("{path}{name}"),
                            name: name.to_owned(),
                            mount,
                            rail_receiver,
                            duty: declared.get(name).cloned(),
                        });
                    }
                }
                Circuit::Mounted { span, inner } => {
                    collect(inner, path, span.mount, declared, duties)
                }
                Circuit::Scoped { segment, inner } => {
                    collect(inner, &format!("{path}{segment}/"), mount, declared, duties)
                }
                Circuit::Parallel(a, b)
                | Circuit::Seq(a, b)
                | Circuit::Inhibit { high: a, low: b } => {
                    collect(a, path, mount, declared, duties);
                    collect(b, path, mount, declared, duties);
                }
            }
        }
        collect(
            &self.circuit,
            "",
            MountPolicy::PermanentStatic,
            &declared,
            &mut duties,
        );
        duties
    }
}
