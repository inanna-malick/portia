use super::*;
use crate::{
    ir::{regalloc::allocate_neural_registers, Circuit, Locus, WireLeaf},
    lowering::{ArchivedStage, ArchivedStagePass, CaptureBankSpan, RuleCaptureData, StageReplay},
    numerics::{sod::ChordalAngleRad, StateMatrix},
};
use portia_arch::{
    ir_id::ClipboardSlotId,
    wire::{PinIntentSlot, PinIntentSpec, PinReadout, RailInitPolicy},
};
use portia_core::CartridgeBank;
use std::num::NonZeroU64;

#[test]
fn scoped_sensor_target_roundtrips_mounted_archive_and_rejects_a_relabelled_duty() -> Result<()> {
    let l = Locus::new();
    let reader = WireLeaf::new(
        l.into(),
        Organ::ResidualRotation {
            layer: LayerIndex::new(1),
            target_dir: vec![],
            angle: ChordalAngleRad::new(0.1),
        },
    )
    .with_name("reader");
    let driver = || PulseDriver::SemanticTwinDiode { locus: l.id() };
    let id = ClipboardSlotId::sql_recipe(NonZeroU64::new(12).unwrap());
    let slot = PinIntentSlot {
        id,
        latch: driver(),
        discharge: driver(),
        read: driver(),
        readout: PinReadout::CapturedLocus { locus: l.id() },
        phase_roles: Default::default(),
    };
    let pin = WireLeaf::new(
        Locus::new().into(),
        Organ::PinIntent {
            clipboard: PinIntentSpec {
                layer: LayerIndex::new(2),
                span_close: driver(),
                slots: vec![slot],
                rail_init: RailInitPolicy::Token0SwiGlu,
            },
        },
    )
    .with_name("slot");
    let circuit = (Circuit::wire(reader) >> Circuit::wire(pin)).scoped("obligation");
    let allocation = allocate_neural_registers(&circuit, 8)?;
    let sensor = &allocation.allocated_wires[0];
    let program = FitProgram {
        kernels: vec![PlannedKernel {
            key: "control".into(),
            layer: LayerIndex::new(2),
            kernel: FitKernel::SemanticDarkControl {
                ridge: 0.1,
                margin: 1.,
            },
            receivers: vec![FitReceiver::Clipboard {
                leaf: allocation.allocated_wires[1].label.clone(),
                slot: IrDocument::from_allocation(&allocation)
                    .published_id(id)
                    .unwrap(),
            }],
            inputs: Default::default(),
            depends_on: vec![],
        }],
        ..Default::default()
    };
    let mut ev = FitEvidence::default();
    let mut observations = vec![];
    for (i, (world, fold)) in [("fit", EvidenceFold::Fit), ("guard", EvidenceFold::Guard)]
        .into_iter()
        .enumerate()
    {
        for (j, role) in [EvidenceRole::Positive, EvidenceRole::Negative]
            .into_iter()
            .enumerate()
        {
            observations.push(CaptureHistory {
                world_id: world.into(),
                pack: "clipboard".into(),
                fold,
                role,
                spans: vec![CaptureBankSpan {
                    requested_bank: CartridgeBank::OrientTrunk,
                    bank: CartridgeBank::Base,
                    token_ids: vec![10 + (i * 2 + j) as u32],
                }],
                intervention: None,
            });
        }
    }
    ev.physical_histories.tapes = observations.clone();
    ev.physical_histories
        .rows
        .insert(sensor.label.clone(), (0..4).map(Some).collect());
    ev.stages.insert(
        sensor.label.clone(),
        observations
            .iter()
            .enumerate()
            .map(|(i, h)| EvidenceRow::from_history(i, h))
            .collect(),
    );
    ev.physical_histories.semantic_twins.insert(
        "control".into(),
        SemanticControlHistories {
            sensors: BTreeMap::from([(sensor.label.clone(), vec![[0, 1], [2, 3]])]),
            ..Default::default()
        },
    );
    let plan = circuit.capture_plan()?;
    let stage = &plan.stages[0];
    let layer = LayerIndex::new(1);
    let rows = |x: &[[f64; 2]]| {
        StateMatrix::from_rows("fixture", &x.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
    };
    let mut registry = CaptureRegistry::new();
    registry.bind_locus_slice(
        l,
        layer,
        RuleCaptureData::standard_positive(
            rows(&[[0., 8.], [0., 9.]])?,
            rows(&[[5., 4.], [9., 7.]])?,
            rows(&[[0., -8.], [0., -9.]])?,
            Default::default(),
        ),
    );
    registry.bind_off_residuals(l.into(), layer, rows(&[[3., 4.], [1., 8.]])?);
    let inputs: Vec<_> = stage
        .receiver_inputs(&allocation)
        .into_iter()
        .map(|input| {
            let on = matches!(input, ReceiverInput::On(..) | ReceiverInput::Residual(..));
            InputHistories {
                input,
                rows: observations
                    .iter()
                    .filter(|h| (h.role == EvidenceRole::Positive) == on)
                    .cloned()
                    .collect(),
            }
        })
        .collect();
    ev.bind_semantic_sensor_targets(&program, &allocation, stage, &mut registry, &inputs, false)?;
    let mut wrong = inputs.clone();
    wrong
        .iter_mut()
        .find(|i| matches!(i.input, ReceiverInput::OffResidual(..)))
        .unwrap()
        .input = ReceiverInput::OffResidual(l.into(), LayerIndex::new(0));
    assert!(ev
        .bind_semantic_sensor_targets(&program, &allocation, stage, &mut registry, &wrong, false)
        .is_err());
    let temp = tempfile::tempdir()?;
    let mut tapes = vec![];
    let arm = ArchivedStagePass::record(
        stage,
        &allocation,
        &registry,
        &StageReplay {
            executable_sha256: None,
            histories: inputs,
        },
        &mut tapes,
        temp.path(),
    )?;
    let sha = "ab".repeat(32);
    let archive = StageEvidenceArchive {
        selection: Default::default(),
        fit_batches: Vec::new(),
        frozen_executable_sha256: None,
        plan_sha256: sha.clone(),
        checkpoint_config_sha256: sha.clone(),
        allocation_sha256: allocation.physical_sha256()?,
        retained_groups: None,
        histories: tapes,
        stages: vec![ArchivedStage {
            receiver_groups: stage.receiver_groups.clone(),
            predecessor: arm,
            deployed: None,
        }],
    };
    let mut captured = archive.predecessor_fit_rows(
        &circuit,
        &allocation,
        sensor.coalesce_group_id,
        temp.path(),
        &sha,
        &sha,
    )?;
    ev.stage_replay = Some(archive);
    let pairs = SensorPairs::resolve(&program, &ev, &allocation)?;
    let mut witness = BTreeMap::new();
    assert_eq!(
        pairs.archived_target(sensor, &ev, Some(&captured), &mut witness)?,
        Some(vec![1., 0.])
    );
    assert_eq!(
        witness[&format!("fit.{}.sensor.pairs", sensor.label)][1],
        vec![2., 3., 1., 8.]
    );
    assert_eq!(
        witness[&format!("fit.{}.sensor.fit_norm", sensor.label)],
        vec![vec![2.]]
    );
    let source_sha = &witness[&format!("fit.{}.sensor.source_sha256", sensor.label)][0];
    // Independently encoded from the four physical histories, their exact f64 rows,
    // and the canonical stage sidecar at this allocated hook.
    let expected: [u8; 32] = [
        0x1b, 0xb8, 0xdf, 0x2a, 0x6d, 0x45, 0xa3, 0x23, 0xe4, 0xa3, 0x63, 0x22, 0x04, 0x78, 0x05,
        0x26, 0x98, 0x3c, 0x63, 0xdb, 0x06, 0xf3, 0x5f, 0x87, 0x90, 0x38, 0xbd, 0x70, 0x00, 0xb7,
        0x0f, 0x60,
    ];
    assert_eq!(source_sha, &expected.map(f64::from));
    captured
        .measured_targets
        .insert(sensor.label.clone(), vec![0., 1.]);
    assert!(pairs
        .archived_target(sensor, &ev, Some(&captured), &mut BTreeMap::new())
        .is_err());
    let op = ev
        .physical_histories
        .semantic_twins
        .get_mut("control")
        .unwrap();
    op.sensors.insert("foreign/reader".into(), vec![[0, 1]]);
    assert!(SensorPairs::resolve(&program, &ev, &allocation).is_err());
    Ok(())
}
