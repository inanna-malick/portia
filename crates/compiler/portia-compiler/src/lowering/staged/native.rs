//! Native receiver operands in an allocated clipboard. The role determines the physical HF hook.
use portia_arch::ir_id::{ClipboardSlotId, LocusId};
use portia_arch::wire::{PinIntentSpec, PinReadout, PulseDriver};
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinCapturePort {
    SpanClose,
    Latch(ClipboardSlotId),
    Discharge(ClipboardSlotId),
    Read(ClipboardSlotId),
    Readout(ClipboardSlotId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinReceiver {
    pub group: usize,
    pub port: PinCapturePort,
    pub locus: LocusId,
    pub layer: LayerIndex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinCaptureHook {
    RecurrentInputAfterLayerNorm,
    ResidualAfterAttention,
}

impl PinReceiver {
    pub fn hook(self) -> PinCaptureHook {
        match self.port {
            PinCapturePort::Readout(_) => PinCaptureHook::ResidualAfterAttention,
            PinCapturePort::SpanClose
            | PinCapturePort::Latch(_)
            | PinCapturePort::Discharge(_)
            | PinCapturePort::Read(_) => PinCaptureHook::RecurrentInputAfterLayerNorm,
        }
    }
    pub(super) fn declarations(group: usize, pin: &PinIntentSpec) -> Vec<Self> {
        let at = |port, locus| Self {
            group,
            port,
            locus,
            layer: pin.layer,
        };
        let semantic = |port, driver: &PulseDriver| match driver {
            PulseDriver::SemanticTwinDiode { locus } => Some(at(port, *locus)),
            PulseDriver::Layer0Lexical { .. } => None,
        };
        let mut out: Vec<Self> = semantic(PinCapturePort::SpanClose, &pin.span_close)
            .into_iter()
            .collect();
        for s in &pin.slots {
            out.extend(semantic(PinCapturePort::Latch(s.id), &s.latch));
            out.extend(semantic(PinCapturePort::Discharge(s.id), &s.discharge));
            out.extend(semantic(PinCapturePort::Read(s.id), &s.read));
            if let PinReadout::CapturedLocus { locus } = &s.readout {
                out.push(at(PinCapturePort::Readout(s.id), *locus));
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadwindGuard {
    Failed,
    Passed,
    Background,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
    use crate::ir::{regalloc::allocate_neural_registers, IrDocument, Locus, Organ};
    use crate::lowering::{
        ArchivedStage, ArchivedStagePass, CaptureBankSpan, CaptureHistory, CaptureRegistry,
        InputHistories, ReceiverInput, RuleCaptureData, StageEvidenceArchive, StageReplay,
    };
    use crate::numerics::StateMatrix;
    use crate::solvers::mlp::headwind::{HeadwindEvidence, HeadwindWorldRow};
    use portia_arch::wire::{PinIntentSlot, RailInitPolicy};
    use portia_core::CartridgeBank;

    #[test]
    fn independent_banked_headwinds_own_distinct_replayable_slot_pairs() {
        use crate::ir::{Circuit, HostSpan};
        use crate::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
        use portia_core::{MountPolicy, WireBankKey};
        let bank = CartridgeBank::ThinkingStance;
        let layer = LayerIndex::new(1);
        let brake = || Locus::new().drives(Organ::DampHeadwind {
            layer, passed_twin: Locus::new(), wrong_minus_right: vec![],
            max_channels: 1, epsilon_bg: 0.02,
        });
        let program = Circuit::all([brake().named("cold"), brake().named("warm")])
            .mounted_on(HostSpan::new(MountPolicy::DynamicBank(bank)));
        assert!(allocate_neural_registers(&program, 3).is_err());
        let allocation = allocate_neural_registers(&program, 4).unwrap();
        let mut manifest = WireCartridgeManifestJson { base_intermediate_size: 8, widened_slots: 4, ..Default::default() };
        let entries = manifest.banks.entry(WireBankKey(bank)).or_default().entry(layer).or_default();
        for (i,group) in allocation.coalesced_groups.iter().enumerate() {
            assert_eq!(group.rel_slot_lo..group.rel_slot_hi, i*2..i*2+2);
            entries.push(WireSlotEntryJson { slot_lo:8+group.rel_slot_lo, slot_hi:8+group.rel_slot_hi, ..Default::default() });
        }
        for group in &allocation.coalesced_groups {
            let selected = crate::lowering::project_stage_manifest(&manifest, &allocation, &[group.group_id].into()).unwrap().unwrap();
            let actual = &selected.banks[&WireBankKey(bank)][&layer];
            assert_eq!(actual.len(),1);
            assert_eq!(actual[0].slot_lo,8+group.rel_slot_lo);
        }
        assert!(allocate_neural_registers(&Circuit::all([brake(),brake()]), 4).is_err());
    }

    fn matrix(value: f64) -> StateMatrix {
        StateMatrix::from_rows("native fixture", &[vec![value, -value]]).unwrap()
    }

    #[test]
    fn phase_carrier_replay_requires_active_and_disarmed_requested_cursors_in_each_arm() {
        use crate::ir::HostSpan;
        use portia_arch::wire::{deployment::recurrent::ShutterRole, DarkReadoutClaim, OmegaDarkFrame};
        use portia_core::Mode;
        let layer = LayerIndex::new(0);
        let locus = Locus::new();
        let active = CartridgeBank::ModePayload(Mode::Read);
        let passive = CartridgeBank::ThinkingStance;
        let circuit = locus.drives(Organ::PhaseCarrier {
            installed_slot: ClipboardSlotId::new_local(),
            role: ShutterRole::WriteRead,
            frame: OmegaDarkFrame { claim: DarkReadoutClaim::CheckedLowLeakage, rail: vec![1., 0.], wires: vec![] },
            probe_count: 1, amplitude: 1.,
        }).mounted_on(HostSpan::dynamic_bank(active));
        let allocation = allocate_neural_registers(&circuit, 2).unwrap();
        let stages = circuit.capture_plan().unwrap().stages;
        let stage = &stages[0];
        let mut registry = CaptureRegistry::new();
        registry.bind_locus_slice(locus, layer, RuleCaptureData::standard_positive(
            matrix(1.), matrix(2.), matrix(3.), Default::default(),
        ));
        registry.bind_off_residuals(locus.into(), layer, matrix(4.));
        let check = |positive, negative, installed: bool| {
            let sha = installed.then_some("physical");
            let banks = if installed { [active].into() } else { Default::default() };
            let histories = stage.receiver_inputs(&allocation).into_iter().map(|input| {
                let (requested_bank, role) = match input {
                    ReceiverInput::On(..) | ReceiverInput::Residual(..) => (positive, EvidenceRole::Positive),
                    ReceiverInput::Off(..) | ReceiverInput::OffResidual(..) => (negative, EvidenceRole::Negative),
                    _ => unreachable!(),
                };
                let bank = if installed && requested_bank == active { active } else { CartridgeBank::Base };
                let history = serde_json::from_value(serde_json::json!({
                    "world_id": "world-1", "pack": "phase", "fold": "guard", "role": role,
                    "spans": [{ "requested_bank": requested_bank, "bank": bank, "token_ids": [15] }],
                })).unwrap();
                InputHistories { input, rows: vec![history] }
            }).collect();
            StageReplay { executable_sha256: sha.map(str::to_owned), histories }
                .verify(sha, &banks, stage, &registry, &stages, &allocation)
        };
        for installed in [false, true] {
            check(active, passive, installed).unwrap();
            assert!(check(passive, active, installed).unwrap_err().to_string().contains("wrong receiver bank"));
            assert!(check(active, active, installed).unwrap_err().to_string().contains("carrier control"));
        }
        // One shared matrix cannot simultaneously represent the carrier's disarmed controls
        // and the measured contrast of an ordinary leaf in its active bank.
        let ordinary = locus.drives(Organ::ResidualRotation { layer, target_dir: vec![0., 1.], angle: crate::numerics::sod::ChordalAngleRad::try_new(0.1).unwrap() })
            .mounted_on(HostSpan::dynamic_bank(active));
        let allocation = allocate_neural_registers(&ordinary, 2).unwrap();
        let ordinary_stage = ordinary.capture_plan().unwrap().stages.remove(0);
        let policy = ordinary_stage.receiver_cursors(&allocation).unwrap();
        assert!(policy[&ReceiverInput::Off(locus.into(), layer)].verify(passive, &allocation).is_err());
        let shared = circuit.and(ordinary);
        let allocation = allocate_neural_registers(&shared, 4).unwrap();
        let stage = shared.capture_plan().unwrap().stages.remove(0);
        assert!(stage.receiver_cursors(&allocation).unwrap_err().to_string().contains("incompatible"));
    }

    #[test]
    fn phase_carrier_replay_binds_a_disarmed_control_to_one_slot_across_its_declared_banks() {
        use crate::ir::HostSpan;
        use portia_arch::wire::{deployment::recurrent::ShutterRole, DarkReadoutClaim, OmegaDarkFrame};
        use portia_core::Mode;

        let first = Locus::new();
        let other = Locus::new();
        let slot = ClipboardSlotId::new_local();
        let second_slot = ClipboardSlotId::new_local();
        let read = CartridgeBank::ModePayload(Mode::Read);
        let write = CartridgeBank::ModePayload(Mode::Write);
        let carrier = |locus: Locus, installed_slot, bank| locus.drives(Organ::PhaseCarrier {
            installed_slot, role: ShutterRole::WriteRead,
            frame: OmegaDarkFrame { claim: DarkReadoutClaim::CheckedLowLeakage, rail: vec![1., 0.], wires: vec![] },
            probe_count: 1, amplitude: 1.,
        }).mounted_on(HostSpan::dynamic_bank(bank));
        let off = ReceiverInput::Off(first.into(), LayerIndex::new(0));
        for (second, is_disarmed) in [(slot, false), (second_slot, true)] {
            let c = carrier(first, slot, read).and(carrier(other, second, write));
            let alloc = allocate_neural_registers(&c, 4).unwrap();
            let stage = c.capture_plan().unwrap().stages.remove(0);
            assert_eq!(stage.receiver_cursors(&alloc).unwrap()[&off].verify(write, &alloc).is_ok(), is_disarmed);
        }
        let c = carrier(first, slot, read).and(carrier(first, second_slot, read));
        let alloc = allocate_neural_registers(&c, 4).unwrap();
        let stage = c.capture_plan().unwrap().stages.remove(0);
        assert!(stage.receiver_cursors(&alloc).unwrap_err().to_string().contains("incompatible"));
    }

    #[test]
    fn actual_semantic_ports_keep_slot_identity_and_use_distinct_native_hooks() {
        let declaration = Locus::new();
        let sensor = Locus::new();
        let readout = Locus::new();
        let lexical = |id| PulseDriver::Layer0Lexical {
            tokens: [(format!("p{id}"), id)].into(),
        };
        let slot = |a| PinIntentSlot {
            phase_roles: Default::default(),
            id: ClipboardSlotId::new_local(),
            latch: PulseDriver::SemanticTwinDiode { locus: sensor.id() },
            discharge: lexical(a),
            read: lexical(a + 1),
            readout: PinReadout::CapturedLocus {
                locus: readout.id(),
            },
        };
        let pin = PinIntentSpec {
            layer: 2.into(),
            rail_init: RailInitPolicy::Token0SwiGlu,
            span_close: PulseDriver::SemanticTwinDiode {
                locus: Locus::new().id(),
            },
            slots: vec![slot(1), slot(3)],
        };
        let program = declaration
            .drives(Organ::PinIntent {
                clipboard: pin.clone(),
            })
            .named("clipboard");
        let allocation = allocate_neural_registers(&program, 16).unwrap();
        let stage = program.capture_plan().unwrap().stages.remove(0);
        let receivers: Vec<_> = stage
            .receiver_inputs(&allocation)
            .into_iter()
            .filter_map(|k| match k {
                ReceiverInput::Pin(p) => Some(p),
                _ => None,
            })
            .collect();
        assert_eq!(receivers.len(), 5);
        assert_eq!(receivers[0].port, PinCapturePort::SpanClose);
        assert_eq!(receivers[1].port, PinCapturePort::Latch(pin.slots[0].id));
        assert_eq!(receivers[3].port, PinCapturePort::Latch(pin.slots[1].id));
        assert_eq!(receivers[1].locus, sensor.id());
        assert_eq!(receivers[2].locus, readout.id());
        assert_eq!(
            receivers[1].hook(),
            PinCaptureHook::RecurrentInputAfterLayerNorm
        );
        assert_eq!(receivers[2].hook(), PinCaptureHook::ResidualAfterAttention);
        let mut registry = CaptureRegistry::new();
        registry.bind_pin_receiver(receivers[1], matrix(3.));
        assert!(registry.pin_receiver(receivers[3]).is_err());
        assert!(registry.pin_receiver(receivers[2]).is_err());
        let mut document = IrDocument::new();
        let json = document.serialize_circuit_json(&program).unwrap();
        let other = IrDocument::new().deserialize_circuit_json(&json).unwrap();
        let other_allocation = allocate_neural_registers(&other, 16).unwrap();
        assert_eq!(
            allocation.physical_sha256().unwrap(),
            other_allocation.physical_sha256().unwrap()
        );
    }

    #[test]
    fn headwind_guard_states_reopen_from_heldout_worlds_and_reject_a_relabelled_history() {
        let failed = Locus::new();
        let passed = Locus::new();
        let layer = LayerIndex::new(2);
        let axis = vec![1., -1.];
        let program = failed
            .drives(Organ::DampHeadwind {
                layer,
                passed_twin: passed,
                wrong_minus_right: Vec::new(),
                max_channels: 1,
                epsilon_bg: 0.01,
            })
            .named("brake");
        let allocation = allocate_neural_registers(&program, 8).unwrap();
        let stage = program.capture_plan().unwrap().stages.remove(0);
        let mut registry = CaptureRegistry::new();
        for (t, v) in [(failed, 1.), (passed, 2.)] {
            registry.bind_locus_slice(
                t,
                layer,
                RuleCaptureData::standard_positive(
                    matrix(v),
                    matrix(8.),
                    matrix(3.),
                    Default::default(),
                ),
            );
            registry.bind_off_residuals(t.into(), layer, matrix(9.));
        }
        let world = |name: &str, v| vec![HeadwindWorldRow::measure(name.into(), matrix(v).row(0))];
        registry
            .bind_target_direction("brake", layer, axis.clone())
            .unwrap();
        let source = HeadwindEvidence {
            wrong_minus_right_sha256: HeadwindWorldRow::digest(&axis),
            fit_failed: world("fit", 1.),
            fit_passed: world("fit", 2.),
            fit_background: world("fit_bg", 3.),
            guard_failed: world("guard", 4.),
            guard_passed: world("guard", 5.),
            guard_background: world("guard_bg", 6.),
        };
        let bound = source
            .bind_rows(matrix(4.), matrix(5.), matrix(6.))
            .unwrap();
        registry.bind_headwind(failed.into(), layer, bound);
        let tape = StageReplay {
            executable_sha256: None,
            histories: stage
                .receiver_inputs(&allocation)
                .into_iter()
                .map(|input| {
                    let (id, fold, role, token) = match input {
                        ReceiverInput::HeadwindGuard(_, _, HeadwindGuard::Failed) => {
                            ("guard", EvidenceFold::Guard, EvidenceRole::Positive, 4)
                        }
                        ReceiverInput::HeadwindGuard(_, _, HeadwindGuard::Passed) => {
                            ("guard", EvidenceFold::Guard, EvidenceRole::Negative, 5)
                        }
                        ReceiverInput::HeadwindGuard(_, _, HeadwindGuard::Background) => {
                            ("guard_bg", EvidenceFold::Guard, EvidenceRole::Background, 6)
                        }
                        ReceiverInput::Off(..) | ReceiverInput::OffResidual(..) => {
                            ("fit_bg", EvidenceFold::Fit, EvidenceRole::Background, 3)
                        }
                        ReceiverInput::On(t, _) | ReceiverInput::Residual(t, _) => (
                            "fit",
                            EvidenceFold::Fit,
                            EvidenceRole::Positive,
                            if t == failed.into() { 1 } else { 2 },
                        ),
                        _ => unreachable!(),
                    };
                    InputHistories {
                        input,
                        rows: vec![CaptureHistory { intervention: None,
                            world_id: id.into(),
                            fold,
                            role,
                            pack: "brake".into(),
                            spans: vec![CaptureBankSpan {
                                requested_bank: CartridgeBank::Base,
                                bank: CartridgeBank::Base,
                                token_ids: vec![token],
                            }],
                        }],
                    }
                })
                .collect(),
        };
        let tmp = tempfile::tempdir().unwrap();
        let mut histories = vec![];
        let arm = ArchivedStagePass::record(
            &stage,
            &allocation,
            &registry,
            &tape,
            &mut histories,
            tmp.path(),
        )
        .unwrap();
        let mut archive = StageEvidenceArchive {
            selection: Default::default(),
            fit_batches: Vec::new(),
            frozen_executable_sha256: None,
            retained_groups: None,
            plan_sha256: "a".repeat(64),
            checkpoint_config_sha256: "b".repeat(64),
            allocation_sha256: allocation.physical_sha256().unwrap(),
            histories,
            stages: vec![ArchivedStage {
                receiver_groups: stage.receiver_groups.clone(),
                predecessor: arm,
                deployed: None,
            }],
        };
        let read = |a: &StageEvidenceArchive| {
            a.predecessor_fit_rows(
                &program,
                &allocation,
                0,
                tmp.path(),
                &a.plan_sha256,
                &a.checkpoint_config_sha256,
            )
        };
        let rows = read(&archive).unwrap();
        let off = &rows.native
            [&ReceiverInput::HeadwindGuard(failed.into(), layer, HeadwindGuard::Background)][0];
        assert_eq!(off.values, matrix(6.).row(0));
        archive.histories[off.history_index].world_id = "alien".into();
        assert!(read(&archive).is_err());
    }
}
