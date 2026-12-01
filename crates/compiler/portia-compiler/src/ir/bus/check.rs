//! `EpistemicBus` completeness, 3-case self-stamp inhibition law, & `(gqa_layer, kv_head, axis)`
//! channel-collision verifier (`ir::bus_check`).

use crate::discovery::gqa_bus::EpistemicAxis;
use crate::error::V2CompilerError;
use crate::ir::bus::EpistemicBus;
use crate::ir::regalloc::PendingWire;
use crate::ir::{HostSpan, Organ, TriggerHandle};
use portia_core::MountPolicy;
use std::collections::{BTreeMap, BTreeSet};
use portia_arch::ir_id::EpistemicBusId;

#[derive(Clone)]
struct BusStampRef {
    wire_idx: usize,
    uid: usize,
    label: String,
    trigger: TriggerHandle,
    mount: MountPolicy,
    axis: EpistemicAxis,
}

#[derive(Clone)]
struct BusReaderRef {
    uid: usize,
    label: String,
    trigger: TriggerHandle,
    mount: MountPolicy,
    axes: Vec<EpistemicAxis>,
}

struct GatheredBus {
    bus: EpistemicBus,
    stamps: Vec<BusStampRef>,
    readers: Vec<BusReaderRef>,
}

/// Validate all [`EpistemicBus`] invariants and inject Case-2 co-mounted self-stamp reader
/// inhibition edges directly into `wires[*].inhibited_by_uids`.
///
/// Exact 3-Case Self-Stamp Inhibition Law (for every `(stamp s, reader r)` on the same `bus`):
/// 1. `!s.mount.co_mounted_with(r.mount)`: `0` inhibition edges added (disjoint dynamic banks).
/// 2. `s.mount.co_mounted_with(r.mount) && s.trigger != r.trigger`: auto-inhibit `s` by `r.uid`.
/// 3. `s.mount.co_mounted_with(r.mount) && s.trigger == r.trigger`: fail-closed
///    [`V2CompilerError::SelfInhibitingStampReaderConflict`].
pub(crate) fn validate_buses_and_inject_self_inhibition(
    wires: &mut [PendingWire],
    labels_and_spans: &[(String, HostSpan)],
    kv_group_sizes_by_gqa: Option<&BTreeMap<usize, usize>>,
) -> Result<(), V2CompilerError> {
    let mut buses: BTreeMap<EpistemicBusId, GatheredBus> = BTreeMap::new();

    for (idx, w) in wires.iter().enumerate() {
        let (ref label, ref span) = labels_and_spans[idx];
        match w.wire.organ() {
            Organ::EpistemicStamp { bus, axis, .. } => {
                let entry = buses.entry(bus.id()).or_insert_with(|| GatheredBus {
                    bus: bus.clone(),
                    stamps: Vec::new(),
                    readers: Vec::new(),
                });
                verify_same_bus_geometry(&entry.bus, bus)?;
                entry.stamps.push(BusStampRef {
                    wire_idx: idx,
                    uid: w.uid,
                    label: label.clone(),
                    trigger: w.wire.trigger(),
                    mount: span.mount,
                    axis: *axis,
                });
            }
            Organ::EpistemicRead {
                bus, projection, ..
            } => {
                projection.validate()?;
                let entry = buses.entry(bus.id()).or_insert_with(|| GatheredBus {
                    bus: bus.clone(),
                    stamps: Vec::new(),
                    readers: Vec::new(),
                });
                verify_same_bus_geometry(&entry.bus, bus)?;
                entry.readers.push(BusReaderRef {
                    uid: w.uid,
                    label: label.clone(),
                    trigger: w.wire.trigger(),
                    mount: span.mount,
                    axes: projection.iter().map(|(ax, _)| ax).collect(),
                });
            }
            Organ::ResidualRotation { .. }
            | Organ::SubmergedPointer { .. }
            | Organ::DeltaNetControl { .. }
            | Organ::DampHeadwind { .. } | Organ::PinIntent { .. } | Organ::PhaseCarrier { .. } | Organ::MarginAssist { .. } | Organ::ReflexGateClamp { .. } => {}
        }
    }

    // Channel collision check across distinct `EpistemicBus` IDs keyed by `(gqa_layer, kv_head, axis)`:
    // When `kv_group_sizes_by_gqa` is not yet provided (pre-model AST check), `grp = 1` still catches
    // exact query-head + axis collisions; `lowering` re-runs with exact `gqa.kv_group_size()`.
    let mut channel_owners: BTreeMap<(usize, usize, EpistemicAxis), (EpistemicBusId, String)> =
        BTreeMap::new();

    for (&bus_id, gb) in &buses {
        let gqa_layer = gb.bus.window().target_gqa().get();
        let bus_name = gb.bus.to_string();
        if gb.readers.is_empty() {
            return Err(V2CompilerError::UnreadEpistemicBus {
                bus: bus_name,
                gqa_layer,
            });
        }

        let mut stamped_axes = BTreeSet::new();
        for (i, s1) in gb.stamps.iter().enumerate() {
            stamped_axes.insert(s1.axis);
            for s2 in &gb.stamps[i + 1..] {
                if s1.axis == s2.axis
                    && s1.trigger == s2.trigger
                    && s1.mount.co_mounted_with(s2.mount)
                {
                    return Err(V2CompilerError::DuplicateCoMountedEpistemicStamp {
                        bus: bus_name,
                        axis: s1.axis.to_string(),
                        trigger: s1.trigger.to_string(),
                    });
                }
            }
            let _ = s1.uid;
            let _ = &s1.label;
        }

        for r in &gb.readers {
            for &ax in &r.axes {
                if !stamped_axes.contains(&ax) {
                    return Err(V2CompilerError::UnstampedEpistemicAxis {
                        bridge: bus_name,
                        reader: r.label.clone(),
                        axis: ax.to_string(),
                    });
                }
            }
        }

        let kv_grp = kv_group_sizes_by_gqa
            .and_then(|m| m.get(&gqa_layer).copied())
            .unwrap_or(1)
            .max(1);
        for &ax in &stamped_axes {
            for &qh in gb.bus.symbolic_copy_heads().as_slice() {
                let kv_head = qh / kv_grp;
                let key = (gqa_layer, kv_head, ax);
                if let Some((prev_id, prev_name)) = channel_owners.get(&key) {
                    if *prev_id != bus_id {
                        return Err(V2CompilerError::EpistemicBusChannelCollision {
                            gqa_layer,
                            kv_head,
                            axis: ax.to_string(),
                            bus_a: prev_name.clone(),
                            bus_b: bus_name,
                        });
                    }
                } else {
                    channel_owners.insert(key, (bus_id, bus_name.clone()));
                }
            }
        }

        // 3-Case Self-Stamp Inhibition Matrix:
        let host_layer = gb.bus.host_mlp_layer().get();
        for s in &gb.stamps {
            for r in &gb.readers {
                if !s.mount.co_mounted_with(r.mount) {
                    continue;
                }
                if s.trigger == r.trigger {
                    return Err(V2CompilerError::SelfInhibitingStampReaderConflict {
                        bus: bus_name,
                        trigger: s.trigger.to_string(),
                        layer: host_layer,
                    });
                }
                let inhibs = &mut wires[s.wire_idx].inhibited_by_uids;
                if !inhibs.contains(&r.uid) {
                    inhibs.push(r.uid);
                }
            }
        }
    }

    Ok(())
}

pub(in crate::ir) fn verify_same_bus_geometry(expected: &EpistemicBus, actual: &EpistemicBus) -> Result<(), V2CompilerError> {
    if expected.window() != actual.window()
        || expected.symbolic_copy_heads() != actual.symbolic_copy_heads()
    {
        return Err(V2CompilerError::InvalidConfig {
            context: "EpistemicBus",
            reason: format!(
                "conflicting window/heads for bus id {} (`{expected}` vs `{actual}`)",
                expected.id()
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Circuit, GqaWindow, Locus, NonEmptyHeads};
    use crate::numerics::sod::ChordalAngleRad;
    use portia_core::LayerIndex;

    fn bus() -> EpistemicBus {
        EpistemicBus::new(
            GqaWindow::before_gqa(LayerIndex::new(3)).unwrap(),
            NonEmptyHeads::try_new([0]).unwrap(),
        )
    }

    fn pair(stamp: &EpistemicBus, read: &EpistemicBus) -> Circuit {
        let angle = ChordalAngleRad::new(0.1);
        stamp
            .stamp(EpistemicAxis::Provenance, Locus::new(), angle)
            .named("stamp")
            .and(
                read.read(EpistemicAxis::Provenance, Locus::new(), angle)
                    .named("read"),
            )
    }

    #[test]
    fn independently_imported_buses_cannot_share_a_physical_channel() {
        let original = bus();
        let document = serde_json::to_vec(&pair(&original, &original)).unwrap();
        let left: Circuit = serde_json::from_slice(&document).unwrap();
        let right: Circuit = serde_json::from_slice(&document).unwrap();
        assert_eq!(left.capture_plan().unwrap().epistemic_buses.len(), 1);
        assert_eq!(right.capture_plan().unwrap().epistemic_buses.len(), 1);
        assert_channel_collision(left, right);
    }

    fn assert_channel_collision(left: Circuit, right: Circuit) {
        let combined = left.scoped("left").and(right.scoped("right"));
        assert!(matches!(
            combined.capture_plan(),
            Err(V2CompilerError::EpistemicBusChannelCollision {
                gqa_layer: 3,
                kv_head: 0,
                ..
            })
        ));
    }

    #[test]
    fn same_recipe_ordinal_in_distinct_scopes_does_not_merge_bus_ownership() {
        use portia_arch::ir_id::IrScope;
        use std::num::NonZeroU64;

        let build = |scope| {
            let bus = EpistemicBus::in_scope(
                scope,
                NonZeroU64::MIN,
                GqaWindow::before_gqa(LayerIndex::new(3)).unwrap(),
                NonEmptyHeads::try_new([0]).unwrap(),
            );
            pair(&bus, &bus)
        };
        assert_channel_collision(
            build(IrScope::recipe("test/bus/left")),
            build(IrScope::recipe("test/bus/right")),
        );
    }

    #[test]
    fn repeated_bus_definition_must_agree_on_geometry() {
        let original = bus();
        let moved = original.with_upstream(LayerIndex::new(1)).unwrap();
        assert_eq!(original.id(), moved.id());
        let fixed = pair(&original, &moved);
        let band = crate::ir::StageBand::new(
            portia_core::RecurrentLoopTopology::feed_forward(4),
            portia_core::VisitStepIndex::new(0),
            portia_core::VisitStepIndex::new(2),
        )
        .unwrap();
        let guided = fixed
            .map_wires(&mut |leaf| {
                Ok::<_, std::convert::Infallible>(leaf.clone().with_placement(
                    crate::ir::StagePlacement::ProfileGuided {
                        role: crate::ir::OrganRole::Readability,
                        constraint: band,
                    },
                ))
            })
            .unwrap();
        for circuit in [fixed, guided] {
            assert!(matches!(
                circuit.capture_plan(),
                Err(V2CompilerError::InvalidConfig {
                    context: "EpistemicBus",
                    ..
                })
            ));
        }
    }
}
