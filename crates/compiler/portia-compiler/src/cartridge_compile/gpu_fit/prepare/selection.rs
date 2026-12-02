//! Rapid selectors name allocated leaves or banks. Sequential composition orders
//! fitting; physical operand edges decide which producers must remain.
use super::*;
use crate::ir::regalloc::RegisterAllocationPlan;
use serde::Deserialize;
type PhysicalProducers = Vec<BTreeMap<usize, String>>;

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

    fn ids(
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

    pub(super) fn retained(
        &self,
        a: &RegisterAllocationPlan,
        producers: &[BTreeMap<usize, String>],
        missing: &BTreeMap<usize, FitOmission>,
    ) -> Result<BTreeSet<usize>> {
        let label = |id: usize| {
            a.coalesced_groups[id]
                .member_wire_indices
                .iter()
                .map(|&n| a.allocated_wires[n].label.as_str())
                .collect::<Vec<_>>()
                .join(" + ")
        };
        let enabled = Self::ids(&self.enable, a)?;
        let disabled = Self::ids(&self.disable, a)?;
        let mut pending: Vec<_> = if enabled.is_empty() {
            (0..producers.len())
                .filter(|id| !disabled.contains(id) && !missing.contains_key(id))
                .collect()
        } else {
            enabled.iter().copied().collect()
        };
        let mut retained = BTreeSet::new();
        while let Some(id) = pending.pop() {
            if !retained.insert(id) {
                continue;
            }
            for (&producer, carrier) in &producers[id] {
                let user = label(id);
                let name = label(producer);
                ensure!(!disabled.contains(&producer), "physical receiver {user} requires explicitly disabled producer {name} for {carrier}");
                if !self.is_empty() && !missing.contains_key(&id) {
                    ensure!(!missing.contains_key(&producer), "physical receiver {user} requires unavailable producer {name} for {carrier}");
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
        Ok(retained)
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
                    .or_insert_with(|| format!("joint fit {}", kernel.key));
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
                        .or_insert_with(|| format!("declared fit operand {dep}"));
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
