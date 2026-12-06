//! Checkpoint-bounded SQL posture, obligation memory and proportional turn-close assistance.
use super::*;
use portia_arch::ir_id::LocusId;
use portia_arch::wire::{PinIntentSlot, PinIntentSpec, PinReadout, PulseDriver, RailInitPolicy};
use portia_compiler::ir::{OrganRole, StageBand, StagePlacement};
use portia_core::domain::epistemic::{CognitiveHabit, ThinkingSubcone};
use portia_core::{LayerAttentionKind, MountPolicy, RecurrentLoopTopology, VisitStepIndex};

/// One physical design for SQL decision and thought spans. Every target direction
/// and semantic control is obtained from the signed capture for its locus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlStanceRecipe {
    pub sensor_band: StageBand,
    pub brake_layer: LayerIndex,
    pub motor: MarginAssistPlan,
    /// Physical pre-MLP rail layer for each proportional motor occurrence.
    #[serde(default)]
    pub(in crate::recipes) motor_rails: BTreeMap<String, LayerIndex>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_close: Option<TokenId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipboard: Option<PinIntentSpec>,
}

fn invalid(reason: impl Into<String>) -> V2CompilerError {
    V2CompilerError::InvalidConfig {
        context: "SQL sympathetic recipe",
        reason: reason.into(),
    }
}

fn locus_id(ordinal: u64) -> LocusId {
    LocusId::sql_recipe(NonZeroU64::new(ordinal).expect("one-based SQL stance ordinal"))
}

fn locus(ordinal: u64) -> Locus {
    Locus::deterministic_wire(locus_id(ordinal).symbol())
}

fn atomic(tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<TokenId, V2CompilerError> {
    let row = tokenizer.token_to_id(text).ok_or_else(|| {
        invalid(format!(
            "effective tokenizer lacks the atomic {text:?} control"
        ))
    })?;
    let encoded = tokenizer
        .encode(text, false)
        .map_err(|e| invalid(e.to_string()))?;
    if encoded.get_ids() != [row] {
        return Err(invalid(format!(
            "effective tokenizer splits the {text:?} control"
        )));
    }
    Ok(TokenId::new(row))
}

const TASK_BOUNDARY: u64 = 10_020;
const FK_RESTRICT: u64 = 10_010;
const THINKING: u64 = 10_100;
const ROUTER: u64 = 10_200;

fn fk_restrict_slot() -> PinIntentSlot {
    let id = FK_RESTRICT;
    let sensor = |i| PulseDriver::SemanticTwinDiode { locus: locus_id(i) };
    use portia_arch::wire::deployment::recurrent::ShutterRole;
    let mut phase_roles = BTreeMap::from([
        (CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs), ShutterRole::WriteOnly),
        (CartridgeBank::OrientTrunk, ShutterRole::ReadOnly),
        (
            CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
            ShutterRole::ClearOnly,
        ),
    ]);
    // The last terminal payload cursor precedes detaching its mounted bank.
    // Nonterminal tool/assistant turns retain the task memory.
    phase_roles.extend(
        [Mode::Result, Mode::Abstain]
            .map(|mode| (CartridgeBank::ModePayload(mode), ShutterRole::ClearOnly)),
    );
    PinIntentSlot {
        phase_roles,
        id: portia_arch::ir_id::ClipboardSlotId::sql_recipe(NonZeroU64::new(id).unwrap()),
        latch: sensor(id),
        discharge: sensor(id + 1),
        read: sensor(id + 2),
        readout: PinReadout::CapturedLocus {
            locus: locus_id(id + 2),
        },
    }
}

impl SqlStanceRecipe {
    pub const THINKING_CHOREOGRAPHY_SCOPE: &'static str = "thinking_choreography";
    pub const INSPECT_BEFORE_COMMITTING_LEAF: &'static str = "inspect_before_committing";
    pub const UNINSPECTED_SPECULATION_SENSOR_LEAF: &'static str =
        "uninspected_speculation_sensor";
    pub const POST_SETTLEMENT_CIRCULAR_SENSOR_LEAF: &'static str =
        "post_settlement_circular_sensor";

    pub(super) fn from_checkpoint(
        topology: &portia_compiler::ir::PlanTopologyWitness,
        target: usize,
        aux: Option<usize>,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<Option<Self>, V2CompilerError> {
        // Four ordered hosts are required for a release, sensor and two actuators.
        // Smaller checkpoint geometries can still execute the ordinary router.
        if target < 3 {
            return Ok(None);
        }
        let t = RecurrentLoopTopology::feed_forward(topology.layer_attention_kinds.len());
        let band = |first, last| {
            StageBand::new(t, VisitStepIndex::new(first), VisitStepIndex::new(last))
                .map_err(invalid)
        };
        let first_motor = (target.saturating_sub(2))
            .max(2)
            .max(aux.map_or(0, |v| v + 1));
        if target.saturating_sub(first_motor) < 1 {
            return Err(invalid(
                "the requested auxiliary host leaves fewer than two downstream motor sites",
            ));
        }
        let motor = MarginAssistPlan {
            turns: 2,
            angle_rad: SQL_ORIENT_MICROTURN_RAD,
            band: band(first_motor, target)?,
        };
        // The signed R experiment determines the reader site from available physical
        // predecessors of the first actuator. A late DeltaNet host preserves this observation.
        let clipboard_layer = (2..=target)
            .rev()
            .find(|&l| topology.layer_attention_kinds[l] == LayerAttentionKind::GatedDeltaNet);
        let last_reader = (first_motor - 1).min(clipboard_layer.map_or(usize::MAX, |l| l - 1));
        let brake = if last_reader >= 6 {
            let (second_gqa, _) = topology.layer_attention_kinds[..=last_reader]
                .iter()
                .enumerate()
                .filter(|(_, kind)| **kind == LayerAttentionKind::FullGqa)
                .nth(1)
                .ok_or_else(|| invalid(format!(
                    "Post stance needs two Full-GQA blocks before its brake, but reader layer {last_reader} has fewer than two upstream blocks; choose a later router target"
                )))?;
            (last_reader - 4).max(second_gqa + 1)
        } else {
            0
        };
        if brake >= last_reader {
            return Err(invalid("the second full GQA block leaves no downstream stance sensor site"));
        }
        let clipboard = clipboard_layer.map(|layer| PinIntentSpec {
            layer: LayerIndex::new(layer),
            rail_init: RailInitPolicy::Token0SwiGlu,
            span_close: PulseDriver::SemanticTwinDiode {
                locus: locus_id(TASK_BOUNDARY),
            },
            slots: vec![fk_restrict_slot()],
        });
        let recipe = Self {
            sensor_band: band(brake + 1, last_reader)?.at_sensor(locus_id(ROUTER)),
            motor,
            motor_rails: BTreeMap::new(),
            brake_layer: LayerIndex::new(brake),
            thinking_close: Some(atomic(tokenizer, "</think>")?),
            clipboard,
        };
        Ok(Some(recipe))
    }

    pub(in crate::recipes) fn verify_tokens(
        &self,
        tokenizer: &tokenizers::Tokenizer,
    ) -> Result<(), V2CompilerError> {
        if let Some(close) = self.thinking_close {
            if atomic(tokenizer, "</think>")? != close {
                return Err(invalid(
                    "thinking exit differs from the checkpoint </think> row",
                ));
            }
        }
        if let Some(card) = &self.clipboard {
            for rows in card.ports().filter_map(PulseDriver::token_rows) {
                for (text, &row) in rows {
                    if atomic(tokenizer, text)?.get() != row {
                        return Err(invalid(
                            "clipboard control differs from the effective tokenizer",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn validate(&self, target: usize) -> Result<(), V2CompilerError> {
        self.motor.validate().map_err(invalid)?;
        let sensor = &self.sensor_band;
        if sensor.sensor_anchor != Some(locus_id(ROUTER))
            || self.thinking_close.is_none()
            || sensor.topology != self.motor.band.topology
            || self.motor.angle_rad != SQL_ORIENT_MICROTURN_RAD
            || self.brake_layer.get() >= *sensor.steps().start()
            || sensor.steps().end() >= self.motor.band.steps().start()
            || *self.motor.band.steps().end() > target
        {
            return Err(invalid("stance read/release/actuator order or turn-close contract disagrees with the SQL checkpoint"));
        }
        if let Some(card) = &self.clipboard {
            card.validate(card.physical_width().unwrap_or(0))?;
            if card.layer.get() <= *sensor.steps().end()
                || card.rail_init != RailInitPolicy::Token0SwiGlu
                || card.slots != [fk_restrict_slot()]
                || card.span_close
                    != (PulseDriver::SemanticTwinDiode {
                        locus: locus_id(TASK_BOUNDARY),
                    })
            {
                return Err(invalid(
                    "SQL clipboard needs a later DeltaNet host and the measured homogeneous rail",
                ));
            }
        }
        Ok(())
    }

    fn reader(&self, id: u64, name: &str) -> Circuit {
        let organ = Organ::ResidualRotation {
            layer: self.brake_layer,
            target_dir: Vec::new(),
            angle: ChordalAngleRad::new(SQL_ORIENT_MICROTURN_RAD),
        };
        Circuit::wire(
            WireLeaf::new(locus(id).into(), organ)
                .with_name(name)
                .with_placement(StagePlacement::ProfileGuided {
                    role: OrganRole::Readability,
                    constraint: self.sensor_band,
                }),
        )
    }

    pub(super) fn decision_reader(&self) -> Circuit {
        self.reader(ROUTER, "rule_evidence_reader")
    }

    pub(super) fn decision_span(&self) -> HostSpan {
        let mut span = HostSpan::orient_trunk();
        span.fit_history_banks.insert(CartridgeBank::OrientTrunk);
        if self.thinking_close.is_some() {
            span.fit_history_banks.insert(CartridgeBank::ThinkingStance);
        }
        span
    }

    fn handoff_leaf(
        &self,
        id: u64,
        name: &str,
        pivot: LayerIndex,
    ) -> Result<Circuit, V2CompilerError> {
        let angle = ChordalAngleRad::new(SQL_ORIENT_MICROTURN_RAD);
        let organ = if let Some(&rail_layer) = self.motor_rails.get(name) {
            if !self.motor.band.steps().contains(&rail_layer.get()) {
                return Err(invalid(format!(
                    "registered thinking subcone motor {name} layer {} lies outside {}..={}",
                    rail_layer.get(),
                    self.motor.band.steps().start(),
                    self.motor.band.steps().end()
                )));
            }
            Organ::MarginAssist {
                layer: rail_layer,
                target_dir: Vec::new(),
                angle,
            }
        } else {
            Organ::ResidualRotation {
                layer: pivot,
                target_dir: Vec::new(),
                angle,
            }
        };
        Ok(locus(id).drives(organ).named(name))
    }

    pub(super) fn thinking(&self) -> Result<Option<Circuit>, V2CompilerError> {
        let Some(_close) = self.thinking_close else {
            return Ok(None);
        };
        let brake = |id, name| Circuit::wire(
            WireLeaf::new(
                locus(id).into(),
                Organ::DampHeadwind {
                    layer: self.brake_layer,
                    passed_twin: locus(id + 1),
                    wrong_minus_right: Vec::new(),
                    max_channels: 8,
                    epsilon_bg: 0.02,
                },
            )
            .with_name(name),
        );
        let reader = self.reader(THINKING + 2, "recognize_completed_thought");
        use portia_compiler::cartridge_compile::input_specs::margin_assist::{microturn_chain, MicroturnActuation};
        let actuation = MicroturnActuation::Registered(&self.motor_rails);
        let handoff = microturn_chain(
            self.motor,
            portia_arch::ir_id::ConsecutiveGroupId::sql_recipe(NonZeroU64::new(THINKING).unwrap()),
            locus(THINKING + 3),
            "emit_think_close",
            actuation,
        )?;
        let exit = Circuit::stance("thinking_exit")
            .release(brake(THINKING, "release_runaway_thought"))
            .read(reader)
            .handoff(handoff)?;
        let mut entry = vec![
            brake(THINKING + 10, "cold_uninspected_headwind"),
        ];
        // A whitening fragment is tied to a particular layer. Author the first
        // shared fit at the same checkpoint pivot as the quantitative recorder.
        let pivot = LayerIndex::new(*self.motor.band.steps().end());
        for (i, (_, name)) in CognitiveHabit::PRECOMMITMENT.iter().enumerate() {
            entry.push(locus(THINKING + 20 + i as u64).drives(Organ::ResidualRotation {
                layer: pivot, target_dir: Vec::new(), angle: ChordalAngleRad::new(SQL_ORIENT_MICROTURN_RAD),
            }).named(*name));
        }
        entry.push(
            locus(THINKING + 20 + CognitiveHabit::PRECOMMITMENT.len() as u64)
                .drives(Organ::ResidualRotation {
                    layer: pivot,
                    target_dir: Vec::new(),
                    angle: ChordalAngleRad::new(SQL_ORIENT_MICROTURN_RAD),
                })
                .named(Self::INSPECT_BEFORE_COMMITTING_LEAF),
        );
        let precommitment = Circuit::all(entry).scoped("thinking_entry");

        let mut subcone_branches = Vec::new();
        for (subcone, _) in ThinkingSubcone::ALL {
            match subcone {
                ThinkingSubcone::UninspectedSpeculationToScout => {
                    debug_assert!(subcone.requires_active_steering());
                    let sensor =
                        self.reader(THINKING + 30, Self::UNINSPECTED_SPECULATION_SENSOR_LEAF);
                    let scout_handoff =
                        self.handoff_leaf(THINKING + 31, subcone.as_str(), pivot)?;
                    subcone_branches.push(sensor >> scout_handoff);
                }
                ThinkingSubcone::FreshEvidenceHandsOff => {
                    // Sub-cone B (`0.0` target rotation) intentionally allocates zero physical
                    // write slots; `measure.rs` registers its hands-off guard duty so SOCP
                    // background bounds reject any Sub-cone A/C fit that perturbs first-pass
                    // reasoning over fresh `<tool_response>` evidence.
                    debug_assert!(!subcone.requires_active_steering());
                }
                ThinkingSubcone::PostSettlementCircularHandoff => {
                    debug_assert!(subcone.requires_active_steering());
                    let sensor =
                        self.reader(THINKING + 40, Self::POST_SETTLEMENT_CIRCULAR_SENSOR_LEAF);
                    let circular_handoff =
                        self.handoff_leaf(THINKING + 41, subcone.as_str(), pivot)?;
                    subcone_branches.push(sensor >> circular_handoff);
                }
            }
        }
        let choreography =
            Circuit::try_all(subcone_branches)?.scoped(Self::THINKING_CHOREOGRAPHY_SCOPE);

        Ok(Some(
            (precommitment & choreography & exit).mounted_on(HostSpan::new(
                MountPolicy::DynamicBank(CartridgeBank::ThinkingStance),
            )),
        ))
    }

    pub(super) fn memory(&self) -> Option<Circuit> {
        let card = self.clipboard.as_ref()?;
        // The terminal payload and the next operator turn discharge the obligation.
        // Tool use keeps the same task and may update individual slots at observation.
        let mut sensors = vec![self.reader(TASK_BOUNDARY, "task_boundary_discharge")];
        for (offset, command) in ["latch", "discharge", "read"].into_iter().enumerate() {
            let span = if offset == 2 {
                self.decision_span()
            } else {
                HostSpan::prefill_segment(PrefillSegmentKind::ToolObs)
            };
            sensors.push(
                self.reader(FK_RESTRICT + offset as u64, &format!("fk_restrict_{command}"))
                    .mounted_on(span),
            );
        }
        let card = Circuit::wire(
            WireLeaf::new(
                locus(ROUTER + 1).into(),
                Organ::PinIntent {
                    clipboard: card.clone(),
                },
            )
            .with_name("obligation_clipboard"),
        );
        Some((Circuit::all(sensors) >> card).scoped("sql_obligation_memory"))
    }
}
