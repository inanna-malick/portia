use super::*;
use crate::cartridge_compile::gpu_fit::EvidenceRow;
use crate::ir::{regalloc::allocate_neural_registers, HostSpan, Locus};
use crate::lowering::{CaptureBankSpan, CaptureHistory};
use crate::numerics::sod::ChordalAngleRad;
use portia_core::{CartridgeBank, Mode};

fn sibling_circuit() -> crate::ir::Circuit {
    let trigger = Locus::new();
    let angle = ChordalAngleRad::new(0.1);
    let bank = HostSpan::dynamic_bank(CartridgeBank::OrientTrunk);
    trigger
        .rotates_to(3.into(), vec![1., 0.], angle)
        .named("R8a")
        .mounted_on(bank.clone())
        .and(
            trigger
                .rotates_to(3.into(), vec![0., 1.], angle)
                .named("peer")
                .mounted_on(bank),
        )
        .then(
            Locus::new()
                .rotates_to(4.into(), vec![1., 0.], angle)
                .named("downstream"),
        )
}

#[test]
fn rapid_leaf_disable_splits_only_the_omitted_member_without_more_capacity() -> Result<()> {
    let circuit = sibling_circuit();
    let original = allocate_neural_registers(&circuit, 2)?;
    assert_eq!(
        original.allocated_wires[0].coalesce_group_id,
        original.allocated_wires[1].coalesce_group_id
    );
    let selection = FitSelection {
        disable: ["R8a".to_owned()].into(),
        ..Default::default()
    };
    let omitted = FitEvidence::default().rapid_omitted_leaves(&original, &selection)?;
    assert_eq!(omitted, [0].into());
    let split = allocate_neural_registers(&circuit.with_rapid_omissions(&omitted), 2)?;
    let omitted_wire = &split.allocated_wires[0];
    let peer = &split.allocated_wires[1];
    assert_ne!(omitted_wire.coalesce_group_id, peer.coalesce_group_id);
    assert_eq!((omitted_wire.rel_slot_lo, omitted_wire.rel_slot_hi), (0, 0));
    assert_eq!((peer.rel_slot_lo, peer.rel_slot_hi), (0, 2));
    assert_eq!(
        split.max_widened_slots_used,
        original.max_widened_slots_used
    );
    let unavailable = BTreeMap::from([(
        omitted_wire.coalesce_group_id,
        FitOmission::OperatorDisabled,
    )]);
    let producers = super::super::selection::physical_producers(&split, &FitProgram::default())?;
    let retained = selection.retained(&split, &producers, &unavailable)?;
    assert!(retained.contains(&peer.coalesce_group_id));
    assert!(retained.contains(&split.allocated_wires[2].coalesce_group_id));
    assert!(!retained.contains(&omitted_wire.coalesce_group_id));

    let bank_disable = FitSelection {
        disable: ["OrientTrunk".to_owned()].into(),
        ..Default::default()
    };
    let bank_omitted = FitEvidence::default().rapid_omitted_leaves(&original, &bank_disable)?;
    assert!(bank_omitted.is_empty());
    let bank_alloc = allocate_neural_registers(&circuit.with_rapid_omissions(&bank_omitted), 2)?;
    assert_eq!(bank_alloc, original);
    let ids = FitSelection::ids(&bank_disable.disable, &bank_alloc)?;
    assert!(ids.contains(&original.allocated_wires[0].coalesce_group_id));
    Ok(())
}

fn dml_circuit(name: &str) -> crate::ir::Circuit {
    Locus::new()
        .rotates_to(3.into(), vec![1., 0.], ChordalAngleRad::new(0.1))
        .named(name)
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::ModePayload(
            Mode::Write,
        )))
}

fn dml_wire(name: &str) -> AllocatedWireLeaf {
    allocate_neural_registers(&dml_circuit(name), 2)
        .unwrap()
        .allocated_wires
        .remove(0)
}

fn evidence(name: &str, specs: &[(EvidenceFold, &str, u32)]) -> FitEvidence {
    let mut evidence = FitEvidence::default();
    for (i, &(fold, world, token)) in specs.iter().enumerate() {
        let tape = CaptureHistory {
            world_id: world.into(),
            pack: "pack".into(),
            fold,
            role: EvidenceRole::Positive,
            spans: vec![CaptureBankSpan {
                requested_bank: CartridgeBank::ModePayload(Mode::Write),
                bank: CartridgeBank::Base,
                token_ids: vec![token],
            }],
            intervention: None,
        };
        evidence
            .stages
            .entry(name.into())
            .or_default()
            .push(EvidenceRow::from_history(i, &tape));
        evidence
            .physical_histories
            .rows
            .entry(name.into())
            .or_default()
            .push(Some(i));
        evidence.physical_histories.tapes.push(tape);
    }
    evidence
}

#[test]
fn dml_requires_distinct_cursors_and_disjoint_fit_guard_worlds() -> Result<()> {
    use EvidenceFold::{Fit, Guard};
    let delete = dml_wire("payload_write_opener_1");
    let update = dml_wire("payload_write_opener_2");
    let sparse = evidence(
        &delete.label,
        &[
            (Fit, "f1", 1),
            (Fit, "f1", 1),
            (Fit, "f2", 2),
            (Guard, "g1", 3),
        ],
    );
    assert_eq!(
        sparse.dml_support_omission(&delete)?,
        Some(FitOmission::InsufficientSupport {
            fit_histories: 2,
            fit_worlds: 2,
            guard_histories: 1,
            guard_worlds: 1,
        })
    );
    let supported = evidence(
        &update.label,
        &[
            (Fit, "f1", 1),
            (Fit, "f1", 2),
            (Fit, "f2", 3),
            (Guard, "g1", 4),
            (Guard, "g1", 5),
            (Guard, "g2", 6),
        ],
    );
    assert_eq!(supported.dml_support_omission(&update)?, None);
    let supported_allocation = allocate_neural_registers(&dml_circuit(&update.label), 2)?;
    supported.require_sealed_dml_support(&supported_allocation, CompilationMode::ReleaseSealed)?;
    let overlap = evidence(
        &update.label,
        &[
            (Fit, "same", 1),
            (Fit, "f2", 2),
            (Fit, "f2", 3),
            (Guard, "same", 4),
            (Guard, "g2", 5),
            (Guard, "g2", 6),
        ],
    );
    assert!(overlap
        .dml_support_omission(&update)
        .unwrap_err()
        .to_string()
        .contains("crosses Fit and Guard"));
    Ok(())
}

#[test]
fn sealed_dml_admission_uses_the_rapid_cursor_floor_without_discarding_its_sibling() -> Result<()> {
    use EvidenceFold::{Fit, Guard};
    let trigger = Locus::new();
    let bank = CartridgeBank::ModePayload(Mode::Write);
    let leaf = |name: &str, axis| {
        trigger
            .rotates_to(3.into(), axis, ChordalAngleRad::new(0.1))
            .named(name)
            .mounted_on(HostSpan::dynamic_bank(bank))
    };
    let circuit = leaf("payload_write_opener_1", vec![1., 0.])
        .and(leaf("payload_write_opener_2", vec![0., 1.]))
        .scoped("sql");
    let allocation = allocate_neural_registers(&circuit, 2)?;
    let [sparse, peer] = allocation.allocated_wires.as_slice() else {
        panic!("expected two write openers");
    };
    assert_eq!(sparse.coalesce_group_id, peer.coalesce_group_id);
    let threshold = [
        (Fit, "f1", 1),
        (Fit, "f1", 2),
        (Fit, "f2", 3),
        (Guard, "g1", 4),
        (Guard, "g1", 5),
        (Guard, "g2", 6),
    ];
    let mut signed = evidence(
        &sparse.label,
        &[
            (Fit, "f1", 1),
            (Fit, "f1", 1),
            (Fit, "f2", 3),
            (Guard, "g1", 4),
            (Guard, "g1", 5),
            (Guard, "g1", 6),
        ],
    );
    let mut peer_evidence = evidence(&peer.label, &threshold);
    let negative = CaptureHistory {
        role: EvidenceRole::Negative,
        ..peer_evidence.physical_histories.tapes[0].clone()
    };
    peer_evidence
        .stages
        .get_mut(&peer.label)
        .unwrap()
        .push(EvidenceRow::from_history(6, &negative));
    peer_evidence
        .physical_histories
        .rows
        .get_mut(&peer.label)
        .unwrap()
        .push(Some(6));
    peer_evidence.physical_histories.tapes.push(negative);
    let offset = signed.physical_histories.tapes.len();
    signed.stages.append(&mut peer_evidence.stages);
    signed.physical_histories.rows.insert(
        peer.label.clone(),
        peer_evidence
            .physical_histories
            .rows
            .remove(&peer.label)
            .unwrap()
            .into_iter()
            .map(|id| id.map(|i| i + offset))
            .collect(),
    );
    signed
        .physical_histories
        .tapes
        .extend(peer_evidence.physical_histories.tapes);

    let mode = CompilationMode::ReleaseSealed;
    let program = FitProgram::default();
    let selection = FitSelection::default();
    let err = signed
        .uninhabited_groups(&program, &circuit, &allocation, mode, &selection)
        .unwrap_err()
        .to_string();
    assert!(err.contains(&sparse.label));
    for count in [
        "fit_histories: 2",
        "fit_worlds: 2",
        "guard_histories: 3",
        "guard_worlds: 1",
    ] {
        assert!(err.contains(count), "{err}");
    }
    let split =
        circuit.with_rapid_omissions(&signed.rapid_omitted_leaves(&allocation, &selection)?);
    let allocation = allocate_neural_registers(&split, 2)?;
    let missing = signed.uninhabited_groups(
        &program,
        &split,
        &allocation,
        CompilationMode::WindTunnelRapid,
        &selection,
    )?;
    let [sparse, peer] = allocation.allocated_wires.as_slice() else {
        panic!("expected two write openers");
    };
    assert_eq!(
        missing,
        BTreeMap::from([(
            sparse.coalesce_group_id,
            FitOmission::InsufficientSupport {
                fit_histories: 2,
                fit_worlds: 2,
                guard_histories: 3,
                guard_worlds: 1,
            },
        )])
    );
    assert_eq!((peer.rel_slot_lo, peer.rel_slot_hi), (0, 2));
    Ok(())
}

#[test]
fn frozen_rapid_census_keeps_original_coalescing_and_pre_floor_support() -> Result<()> {
    let dml = "payload_write_opener_1";
    let circuit = sibling_circuit().and(
        Locus::new()
            .rotates_to(3.into(), vec![1., 0.], ChordalAngleRad::new(0.1))
            .named(dml)
            .mounted_on(HostSpan::dynamic_bank(CartridgeBank::ModePayload(
                Mode::Write,
            ))),
    );
    let original = allocate_neural_registers(&circuit, 2)?;
    let selection = FitSelection {
        disable: ["R8a".to_owned()].into(),
        ..Default::default()
    };
    let mut evidence = FitEvidence::default();
    for wire in &original.allocated_wires {
        let MountPolicy::DynamicBank(bank) = wire.span.mount else {
            continue;
        };
        for (fold, role, world) in [
            (EvidenceFold::Fit, EvidenceRole::Positive, "fit"),
            (EvidenceFold::Fit, EvidenceRole::Negative, "fit"),
            (EvidenceFold::Guard, EvidenceRole::Positive, "guard"),
        ] {
            let history = CaptureHistory {
                world_id: world.into(),
                pack: "pack".into(),
                fold,
                role,
                spans: vec![CaptureBankSpan {
                    requested_bank: bank,
                    bank: CartridgeBank::Base,
                    token_ids: vec![evidence.physical_histories.tapes.len() as u32 + 1],
                }],
                intervention: None,
            };
            let rows = evidence.stages.entry(wire.label.clone()).or_default();
            rows.push(EvidenceRow::from_history(rows.len(), &history));
            evidence
                .physical_histories
                .rows
                .entry(wire.label.clone())
                .or_default()
                .push(Some(evidence.physical_histories.tapes.len()));
            evidence.physical_histories.tapes.push(history);
        }
    }
    let mode = CompilationMode::WindTunnelRapid;
    let program = FitProgram::default();
    let group = |allocation: &RegisterAllocationPlan, name: &str| {
        allocation
            .allocated_wires
            .iter()
            .find(|wire| wire.label == name)
            .unwrap()
            .coalesce_group_id
    };
    let old = evidence.uninhabited_groups_with_semantics(
        &program,
        &circuit,
        &original,
        mode,
        &selection,
        RapidSemantics::FrozenCoalesced,
    )?;
    assert_eq!(group(&original, "R8a"), group(&original, "peer"));
    assert_eq!(
        old[&group(&original, "peer")],
        FitOmission::OperatorDisabled
    );
    assert!(!old.contains_key(&group(&original, dml)));
    assert!(selection
        .publication_receipt_with_semantics(
            &original,
            &program,
            &old,
            RapidSemantics::FrozenCoalesced
        )?
        .is_some());
    assert!(selection
        .publication_receipt(&original, &program, &old)
        .is_err());

    let authored =
        circuit.with_rapid_omissions(&evidence.rapid_omitted_leaves(&original, &selection)?);
    let split = allocate_neural_registers(&authored, 2)?;
    let new = evidence.uninhabited_groups(&program, &authored, &split, mode, &selection)?;
    assert_ne!(group(&split, "R8a"), group(&split, "peer"));
    assert!(!new.contains_key(&group(&split, "peer")));
    assert!(matches!(
        new[&group(&split, dml)],
        FitOmission::InsufficientSupport { .. }
    ));
    Ok(())
}
