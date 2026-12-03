//! Harvest selectors owned by the same SQL declaration as their physical leaves.
use super::*;
use portia_arch::ir_id::ClipboardSlotId;
use portia_core::MountPolicy;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipboardPulse {
    Latch,
    Discharge,
    Read,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlObligation {
    ReadOnly,
    ForeignKeyRestrict,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SqlMeasurementDuty {
    Decision {
        rule: EpistemicRuleTag,
    },
    ColdUninspectedHeadwind,
    WarmPriorThoughtHeadwind,
    ProseRepeatHeadwind { mode: Mode },
    PrecommitmentHabit { habit: portia_core::domain::epistemic::CognitiveHabit },
    RunawayThought,
    CompletedThought,
    EmitThoughtClose {
        token: TokenId,
    },
    Clipboard {
        slot: ClipboardSlotId,
        obligation: SqlObligation,
        pulse: ClipboardPulse,
    },
    TaskBoundaryDischarge,
    PersistentClipboard,
    SchemaIdentifierKey,
    SelectIdentifierQuery,
    VerifiedPlanStamp,
    ToolSchemaProvenance,
    ReadSchemaProvenance,
    ToolObservationBoundary,
    GqaHabitRelease,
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
                "read_full_select_schema_epistemic_bus".into(),
                D::ReadSchemaProvenance,
            ),
            (
                "toolobs_deltanet_decay_scrub".into(),
                D::ToolObservationBoundary,
            ),
            ("gqa_habit_eyelid_unblend".into(), D::GqaHabitRelease),
        ]);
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
                declared.insert("warm_prior_thought_headwind".into(), D::WarmPriorThoughtHeadwind);
                for (habit, name) in portia_core::domain::epistemic::CognitiveHabit::PRECOMMITMENT {
                    declared.insert(name.into(), D::PrecommitmentHabit { habit });
                }
                for turn in 0..stance.motor.turns {
                    declared.insert(
                        format!("emit_think_close/turn_{turn}"),
                        D::EmitThoughtClose { token },
                    );
                }
            }
            if let Some(card) = &stance.clipboard {
                for (slot, (stem, obligation)) in card.slots.iter().zip([
                    ("read_only", SqlObligation::ReadOnly),
                    ("fk_restrict", SqlObligation::ForeignKeyRestrict),
                ]) {
                    for (name, pulse) in [
                        ("latch", ClipboardPulse::Latch),
                        ("discharge", ClipboardPulse::Discharge),
                        ("read", ClipboardPulse::Read),
                    ] {
                        declared.insert(
                            format!("{stem}_{name}"),
                            D::Clipboard {
                                slot: slot.id,
                                obligation,
                                pulse,
                            },
                        );
                    }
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
                            (Organ::MarginAssist { .. } | Organ::ResidualRotation { .. }, StagePlacement::ProfileGuided { role: OrganRole::ActuatorTransmission, .. }) => Some(SqlRailReceiver::Motor),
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
