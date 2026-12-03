//! Rapid selectors name allocated leaves or banks. Sequential composition orders
//! fitting; physical operand edges decide which producers must remain.
use super::*;
use crate::ir::regalloc::RegisterAllocationPlan;
use portia_arch::wire::fitting::{AutomaticProducer, RapidSelectionReceipt};
use serde::Deserialize;
type PhysicalProducers = Vec<BTreeMap<usize, BTreeSet<String>>>;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitSelection {
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub enable: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub disable: BTreeSet<String>,
}

impl FitSelection {
    pub fn is_empty(&self) -> bool {
        self.enable.is_empty() && self.disable.is_empty()
    }

    pub(super) fn ids(
        names: &BTreeSet<String>,
        allocation: &RegisterAllocationPlan,
    ) -> Result<BTreeSet<usize>> {
        let mut ids = BTreeSet::new();
        for name in names {
            let leaves: BTreeSet<_> = allocation
                .allocated_wires
                .iter()
                .filter(|w| &w.label == name)
                .map(|w| w.coalesce_group_id)
                .collect();
            let banks: BTreeSet<_> = allocation
                .coalesced_groups
                .iter()
                .filter(|g| g.mount_policy.wire_key() == name)
                .map(|g| g.group_id)
                .collect();
            ensure!(
                leaves.is_empty() || banks.is_empty(),
                "ambiguous bank and scoped leaf {name:?}"
            );
            ensure!(
                !leaves.is_empty() || !banks.is_empty(),
                "unknown physical bank or scoped leaf {name:?}"
            );
            ids.extend(leaves);
            ids.extend(banks);
        }
        Ok(ids)
    }

    #[cfg(test)]
    pub(super) fn retained(
        &self,
        a: &RegisterAllocationPlan,
        producers: &[BTreeMap<usize, BTreeSet<String>>],
        missing: &BTreeMap<usize, FitOmission>,
    ) -> Result<BTreeSet<usize>> {
        self.retained_with_semantics(a, producers, missing, RapidSemantics::ScopedLeaf)
    }

    pub(super) fn retained_with_semantics(
        &self,
        a: &RegisterAllocationPlan,
        producers: &[BTreeMap<usize, BTreeSet<String>>],
        missing: &BTreeMap<usize, FitOmission>,
        rapid_semantics: RapidSemantics,
    ) -> Result<BTreeSet<usize>> {
        Ok(self.resolve(a, producers, missing, rapid_semantics)?.0)
    }

    fn disabled_ids(&self, a: &RegisterAllocationPlan) -> Result<BTreeSet<usize>> {
        let ids = Self::ids(&self.disable, a)?;
        for &id in &ids {
            let group = &a.coalesced_groups[id];
            ensure!(
                self.disable.contains(group.mount_policy.wire_key())
                    || group.member_wire_indices.iter().all(|&i| self.disable.contains(&a.allocated_wires[i].label)),
                "scoped leaf disable requires splitting physical group {} before selection", group.group_label,
            );
        }
        Ok(ids)
    }

    /// Reconstruct the public explanation from the same typed producer graph and
    /// original allocation used by staged admission. Omission reasons remain in the
    /// stage census, including requested leaves without physical measurements.
    pub fn publication_receipt(
        &self,
        allocation: &RegisterAllocationPlan,
        program: &FitProgram,
        unavailable: &BTreeMap<usize, FitOmission>,
    ) -> Result<Option<RapidSelectionReceipt>> {
        self.publication_receipt_with_semantics(allocation, program, unavailable, RapidSemantics::ScopedLeaf)
    }

    pub(super) fn publication_receipt_with_semantics(
        &self,
        allocation: &RegisterAllocationPlan,
        program: &FitProgram,
        unavailable: &BTreeMap<usize, FitOmission>,
        rapid_semantics: RapidSemantics,
    ) -> Result<Option<RapidSelectionReceipt>> {
        if self.is_empty() {
            return Ok(None);
        }
        ensure!(
            unavailable
                .keys()
                .all(|&id| id < allocation.coalesced_groups.len()),
            "unknown group in physical omission census"
        );
        let producers = physical_producers(allocation, program)?;
        let (resolved, receipt) = self.resolve(allocation, &producers, unavailable, rapid_semantics)?;
        let admitted = (0..allocation.coalesced_groups.len())
            .filter(|id| !unavailable.contains_key(id))
            .collect::<BTreeSet<_>>();
        ensure!(
            resolved == admitted,
            "Rapid selection closure differs from the verified physical group census"
        );
        Ok(Some(receipt))
    }

    fn resolve(
        &self,
        a: &RegisterAllocationPlan,
        producers: &[BTreeMap<usize, BTreeSet<String>>],
        missing: &BTreeMap<usize, FitOmission>,
        rapid_semantics: RapidSemantics,
    ) -> Result<(BTreeSet<usize>, RapidSelectionReceipt)> {
        let label = |id: usize| {
            a.coalesced_groups[id]
                .member_wire_indices
                .iter()
                .map(|&n| a.allocated_wires[n].label.as_str())
                .collect::<Vec<_>>()
                .join(" + ")
        };
        let enabled = Self::ids(&self.enable, a)?;
        let disabled = match rapid_semantics {
            RapidSemantics::ScopedLeaf => self.disabled_ids(a)?,
            RapidSemantics::FrozenCoalesced => Self::ids(&self.disable, a)?,
        };
        let mut pending: Vec<_> = if enabled.is_empty() {
            (0..producers.len())
                .filter(|id| !disabled.contains(id) && !missing.contains_key(id))
                .collect()
        } else {
            enabled
                .iter()
                .copied()
                .filter(|id| !missing.contains_key(id))
                .collect()
        };
        let mut retained = BTreeSet::new();
        let mut automatic = BTreeSet::new();
        while let Some(id) = pending.pop() {
            if !retained.insert(id) {
                continue;
            }
            for (&producer, requirements) in &producers[id] {
                if disabled.contains(&producer)
                    || (!self.is_empty() && missing.contains_key(&producer))
                {
                    let reason = if disabled.contains(&producer) {
                        "explicitly disabled"
                    } else {
                        "unavailable"
                    };
                    let carriers = requirements.iter().cloned().collect::<Vec<_>>().join(", ");
                    bail!(
                        "physical receiver {} requires {reason} producer {} for {carriers}",
                        label(id),
                        label(producer)
                    );
                }
                if !enabled.is_empty() && !enabled.contains(&producer) {
                    for requirement in requirements {
                        automatic.insert(AutomaticProducer {
                            group: producer,
                            consumer: id,
                            requirement: requirement.clone(),
                        });
                    }
                }
                pending.push(producer);
            }
        }
        ensure!(
            enabled.is_disjoint(&disabled),
            "explicitly disabled requested physical receiver(s): {:?}",
            enabled
                .intersection(&disabled)
                .map(|&id| label(id))
                .collect::<Vec<_>>()
        );
        let receipt = RapidSelectionReceipt {
            enabled: self.enable.clone(),
            disabled: self.disable.clone(),
            explicitly_selected_groups: enabled,
            automatic_producers: automatic.into_iter().collect(),
        };
        Ok((retained, receipt))
    }
}

pub(super) fn physical_producers(
    a: &RegisterAllocationPlan,
    p: &FitProgram,
) -> Result<PhysicalProducers> {
    let mut producers = crate::ir::capture_plan::structural_producers(a);
    let mut names = BTreeMap::<&str, BTreeSet<usize>>::new();
    for w in &a.allocated_wires {
        names
            .entry(&w.label)
            .or_default()
            .insert(w.coalesce_group_id);
        if let Some(local) = &w.wire.leaf_name {
            names.entry(local).or_default().insert(w.coalesce_group_id);
        }
    }
    for kernel in p.kernels.iter().filter(|k| !k.receivers.is_empty()) {
        let mut members = BTreeSet::<usize>::new();
        for operand in &kernel.receivers {
            let ids = names
                .get(operand.leaf())
                .context("analytical receiver lacks its physical allocation")?;
            ensure!(
                ids.len() == 1,
                "ambiguous physical receiver {}",
                operand.leaf()
            );
            members.extend(ids);
        }
        for &member in &members {
            for &other in &members {
                producers[member]
                    .entry(other)
                    .or_default()
                    .insert(format!("joint fit {}", kernel.key));
            }
        }
        names.insert(&kernel.key, members);
    }
    for kernel in &p.kernels {
        for dep in &kernel.depends_on {
            let upstream = names
                .get(dep.as_str())
                .with_context(|| format!("unknown fit dependency {dep:?}"))?;
            let users = names
                .get(kernel.key.as_str())
                .context("fit dependency has no physical consumer")?;
            ensure!(
                upstream.len() == 1
                    || p.kernels
                        .iter()
                        .any(|k| &k.key == dep && !k.receivers.is_empty()),
                "ambiguous physical producer {dep:?}"
            );
            for &user in users {
                for &producer in upstream {
                    producers[user]
                        .entry(producer)
                        .or_default()
                        .insert(format!("declared fit operand {dep}"));
                }
            }
        }
    }
    for (id, required) in producers.iter_mut().enumerate() {
        required.remove(&id);
    }
    Ok(producers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::gqa_bus::EpistemicAxis;
    use crate::ir::{
        regalloc::allocate_neural_registers, EpistemicBus, GqaWindow, HostSpan, Locus,
        NonEmptyHeads,
    };
    use crate::numerics::sod::ChordalAngleRad;
    use portia_core::CartridgeBank::{OrientTrunk, ThinkingStance};

    #[test]
    fn rapid_bus_read_includes_its_typed_stamp_and_refuses_a_disabled_axis() -> Result<()> {
        let angle = ChordalAngleRad::new(0.1);
        let bus = EpistemicBus::new(
            GqaWindow::before_gqa(LayerIndex::new(3))?,
            NonEmptyHeads::try_new([0])?,
        );
        let stamp = bus
            .stamp(EpistemicAxis::Provenance, Locus::new(), angle)
            .named("fact")
            .mounted_on(HostSpan::dynamic_bank(ThinkingStance));
        let read = bus
            .read(EpistemicAxis::Provenance, Locus::new(), angle)
            .named("plan")
            .mounted_on(HostSpan::dynamic_bank(OrientTrunk));
        let graph = stamp.and(read);
        let a = allocate_neural_registers(&graph, 8)?;
        let alone = BTreeSet::from([a.allocated_wires[1].coalesce_group_id]);
        assert!(graph
            .capture_plan_for_groups(Some(&alone))
            .unwrap_err()
            .to_string()
            .contains("Provenance"));
        let producers = physical_producers(&a, &FitProgram::default())?;
        let mut selection = FitSelection {
            enable: BTreeSet::from(["OrientTrunk".to_owned()]),
            ..Default::default()
        };
        assert_eq!(
            selection.retained(&a, &producers, &BTreeMap::new())?,
            (0..2).collect()
        );
        selection.disable.insert("fact".into());
        let message = selection
            .retained(&a, &producers, &BTreeMap::new())
            .unwrap_err()
            .to_string();
        assert!(
            [
                "fact",
                "plan",
                "bus",
                "Provenance",
                "explicitly disabled producer"
            ]
            .iter()
            .all(|s| message.contains(*s)),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn rapid_receipt_replays_joint_and_transitive_wires_without_orphaning_producers() -> Result<()>
    {
        let angle = ChordalAngleRad::new(0.1);
        let bus = EpistemicBus::new(
            GqaWindow::before_gqa(3.into())?,
            NonEmptyHeads::try_new([0])?,
        );
        let key = bus
            .stamp(EpistemicAxis::Provenance, Locus::new(), angle)
            .named("key")
            .mounted_on(HostSpan::dynamic_bank(ThinkingStance));
        let query = bus
            .read(EpistemicAxis::Provenance, Locus::new(), angle)
            .named("query")
            .mounted_on(HostSpan::dynamic_bank(OrientTrunk));
        let rotation = |name: &str| {
            Locus::new()
                .rotates_to(4.into(), vec![1., 0.], angle)
                .named(name)
        };
        let graph = key
            .and(query)
            .then(rotation("motor"))
            .and(rotation("control"));
        let alloc = allocate_neural_registers(&graph, 16)?;
        let id = |name: &str| {
            alloc
                .allocated_wires
                .iter()
                .find(|w| w.label == name)
                .unwrap()
                .coalesce_group_id
        };
        let program = FitProgram {
            kernels: vec![
                PlannedKernel {
                    key: "bridge".into(),
                    layer: 2.into(),
                    kernel: FitKernel::NopeRelationalBridge {
                        rank: 1,
                        gqa_layer: 3.into(),
                        copy_heads: vec![0],
                    },
                    inputs: Default::default(),
                    depends_on: vec![],
                    receivers: vec![
                        FitReceiver::Key {
                            leaf: "key".into(),
                            channel: 0,
                        },
                        FitReceiver::Query {
                            leaf: "query".into(),
                            channel: 0,
                        },
                    ],
                },
                PlannedKernel {
                    key: "motor".into(),
                    layer: 4.into(),
                    kernel: FitKernel::FisherDiode {
                        slots: 2,
                        angle_rad: 0.1,
                        target_column: None,
                    },
                    inputs: Default::default(),
                    depends_on: vec!["query".into()],
                    receivers: vec![],
                },
            ],
            ..Default::default()
        };
        let selection = FitSelection {
            enable: BTreeSet::from(["motor".into(), "control".into()]),
            ..Default::default()
        };
        let receipt = selection
            .publication_receipt(&alloc, &program, &BTreeMap::new())?
            .unwrap();
        assert_eq!(
            receipt.explicitly_selected_groups,
            BTreeSet::from([id("motor"), id("control")])
        );
        let edges = &receipt.automatic_producers;
        assert_eq!(edges.len(), 4);
        let matches = |p, c, r: &str| {
            edges
                .iter()
                .any(|e| e.group == id(p) && e.consumer == id(c) && e.requirement.contains(r))
        };
        assert!(
            matches("key", "query", "Provenance") && matches("key", "query", "joint fit bridge")
        );
        assert!(
            matches("query", "key", "joint fit bridge")
                && matches("query", "motor", "declared fit operand query")
        );
        let raw_missing = BTreeMap::from([(id("motor"), FitOmission::NoFitPositive)]);
        assert_eq!(
            selection.retained(&alloc, &physical_producers(&alloc, &program)?, &raw_missing)?,
            BTreeSet::from([id("control")])
        );
        // The initial evidence omission is independent of operator pruning.
        // A producer included only for that missing root cannot enter the candidate.
        let mut final_missing = raw_missing;
        assert!(selection
            .publication_receipt(&alloc, &program, &final_missing)
            .is_err());
        for name in ["query", "key"] {
            final_missing.insert(id(name), FitOmission::OperatorDisabled);
        }
        let sparse = selection
            .publication_receipt(&alloc, &program, &final_missing)?
            .unwrap();
        assert_eq!(
            sparse.explicitly_selected_groups,
            receipt.explicitly_selected_groups
        );
        assert!(sparse.automatic_producers.is_empty());
        let disabled = FitSelection {
            disable: BTreeSet::from(["control".into()]),
            ..Default::default()
        };
        let receipt = disabled
            .publication_receipt(
                &alloc,
                &program,
                &BTreeMap::from([(id("control"), FitOmission::OperatorDisabled)]),
            )?
            .unwrap();
        assert!(
            receipt.explicitly_selected_groups.is_empty() && receipt.automatic_producers.is_empty()
        );
        Ok(())
    }

    #[test]
    fn rapid_clipboard_selection_follows_exact_sensor_and_phase_slot() -> Result<()> {
        use crate::ir::Organ;
        use crate::wire::{
            DarkReadoutClaim, OmegaDarkFrame, PinIntentSlot, PinIntentSpec, PinReadout,
            PulseDriver, RailInitPolicy,
        };
        use portia_arch::ir_id::{ClipboardSlotId, IrScope};
        use portia_arch::wire::deployment::recurrent::ShutterRole;
        use std::num::NonZeroU64;
        let sensor = Locus::new();
        let detector = sensor
            .rotates_to(1.into(), vec![], ChordalAngleRad::new(0.1))
            .named("sensor");
        let lexical = |id: u32| PulseDriver::Layer0Lexical {
            tokens: BTreeMap::from([(format!("tok{id}"), id)]),
        };
        let p = PinIntentSpec {
            layer: 2.into(),
            rail_init: RailInitPolicy::Token0SwiGlu,
            span_close: lexical(7),
            slots: vec![
                PinIntentSlot {
                    id: ClipboardSlotId::new_local(),
                    phase_roles: BTreeMap::from([(ThinkingStance, ShutterRole::WriteRead)]),
                    latch: PulseDriver::SemanticTwinDiode { locus: sensor.id() },
                    discharge: lexical(2),
                    read: lexical(3),
                    readout: PinReadout::CapturedLocus {
                        locus: Locus::new().id(),
                    },
                },
                PinIntentSlot {
                    id: ClipboardSlotId::new_local(),
                    phase_roles: BTreeMap::new(),
                    latch: lexical(4),
                    discharge: lexical(5),
                    read: lexical(6),
                    readout: PinReadout::CapturedLocus {
                        locus: Locus::new().id(),
                    },
                },
            ],
        };
        p.validate(2)?;
        let clipboard = Locus::new()
            .drives(Organ::PinIntent { clipboard: p })
            .named("clipboard");
        let carrier = |id, name: &str| {
            Locus::new()
                .drives(Organ::PhaseCarrier {
                    installed_slot: ClipboardSlotId::local(
                        IrScope::DOCUMENT,
                        NonZeroU64::new(id).unwrap(),
                    ),
                    role: ShutterRole::WriteRead,
                    frame: OmegaDarkFrame {
                        claim: DarkReadoutClaim::CheckedLowLeakage,
                        rail: vec![0., 1.],
                        wires: vec![],
                    },
                    probe_count: 1,
                    amplitude: 0.5,
                })
                .named(name)
                .mounted_on(HostSpan::dynamic_bank(ThinkingStance))
        };
        let circuit = carrier(1, "rail")
            .and(carrier(2, "other-rail"))
            .and(detector)
            .then(clipboard);
        let a = allocate_neural_registers(&circuit, 16)?;
        let producers = physical_producers(&a, &FitProgram::default())?;
        let mut selection = FitSelection {
            enable: BTreeSet::from(["clipboard".into()]),
            ..Default::default()
        };
        let ids = selection.retained(&a, &producers, &BTreeMap::new())?;
        let names: BTreeSet<_> = a
            .allocated_wires
            .iter()
            .filter(|w| ids.contains(&w.coalesce_group_id))
            .map(|w| w.label.as_str())
            .collect();
        assert_eq!(names, BTreeSet::from(["sensor", "rail", "clipboard"]));
        for (disabled, carrier) in [
            ("rail", "u₀ carrier for clipboard slot"),
            ("sensor", "clipboard slot"),
        ] {
            selection.disable = BTreeSet::from([disabled.into()]);
            let err = selection
                .retained(&a, &producers, &BTreeMap::new())
                .unwrap_err()
                .to_string();
            assert!(err.contains(disabled) && err.contains(carrier), "{err}");
        }
        Ok(())
    }

    #[test]
    fn rapid_schedule_only_edges_preserve_ordinals_across_leading_and_middle_holes() -> Result<()> {
        let leaf = |layer, name: &str, bank| {
            Locus::new()
                .rotates_to(
                    LayerIndex::new(layer),
                    vec![1., 0.],
                    ChordalAngleRad::new(0.1),
                )
                .named(name)
                .mounted_on(HostSpan::dynamic_bank(bank))
        };
        let circuit = leaf(1, "A", OrientTrunk)
            .then(leaf(2, "B", ThinkingStance))
            .then(leaf(3, "C", OrientTrunk));
        let a = allocate_neural_registers(&circuit, 8)?;
        let producers = physical_producers(&a, &FitProgram::default())?;
        let cases: &[(&[&str], &[usize])] = &[
            (&["B"], &[1]),
            (&["A", "C"], &[0, 2]),
            (&["C"], &[2]),
            (&["OrientTrunk", "ThinkingStance"], &[0, 1, 2]),
        ];
        for (names, stages) in cases {
            let sel = FitSelection {
                enable: names.iter().map(|s| (*s).to_owned()).collect(),
                ..Default::default()
            };
            let ids = sel.retained(&a, &producers, &BTreeMap::new())?;
            let subset = circuit.capture_plan_for_groups(Some(&ids))?;
            assert_eq!(
                subset
                    .stages
                    .iter()
                    .map(|s| s.stage_index)
                    .collect::<Vec<_>>(),
                *stages
            );
            assert!(subset
                .stages
                .iter()
                .all(|s| s.predecessor_groups.is_subset(&ids)));
            if *stages == [1] {
                assert!(subset.stages[0].predecessor_groups.is_empty());
            }
            if *stages == [0, 2] {
                assert_eq!(
                    subset.stages[1].predecessor_groups,
                    subset.stages[0].receiver_groups
                );
            }
        }
        Ok(())
    }
}
