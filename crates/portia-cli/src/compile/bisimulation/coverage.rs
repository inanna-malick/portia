//! Executable-slot coverage: every compiled entry must be claimed by an obligation.

use anyhow::{bail, Result};
use portia_compiler::wire::{parse_mount_policy_and_pen, WireCartridgeManifestJson};
use portia_core::{LayerIndex, MountPolicy};
use std::collections::BTreeSet;

/// Where a claimed slot entry lives: the static map or a named dynamic bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CoveredEntrySource {
    PermanentStaticMap,
    BankMap(MountPolicy),
}

/// `(source, layer, slot_lo, slot_hi)` identity of one claimed executable entry.
pub(super) type CoveredEntry = (CoveredEntrySource, LayerIndex, usize, usize);

/// Fail closed on any executable slot entry that no obligation accounted for, in either map.
pub(super) fn audit_entries_covered(
    cartridge: &WireCartridgeManifestJson,
    covered: &BTreeSet<CoveredEntry>,
) -> Result<()> {
    for (layer_idx, entries) in &cartridge.permanent_static {
        for entry in entries {
            if !covered.contains(&(
                CoveredEntrySource::PermanentStaticMap,
                *layer_idx,
                entry.slot_lo,
                entry.slot_hi,
            )) {
                bail!(
                    "Unaccounted executable slot entry [{}..{}) in permanent_static layer {layer_idx:?}",
                    entry.slot_lo,
                    entry.slot_hi
                );
            }
        }
    }
    for (bank_name, layer_map) in &cartridge.banks {
        let (_, mp, _) = parse_mount_policy_and_pen(bank_name)?;
        for (layer_idx, entries) in layer_map {
            for entry in entries {
                if !covered.contains(&(
                    CoveredEntrySource::BankMap(mp),
                    *layer_idx,
                    entry.slot_lo,
                    entry.slot_hi,
                )) {
                    bail!(
                        "Unaccounted executable slot entry [{}..{}) in bank {bank_name:?} layer {layer_idx:?}",
                        entry.slot_lo,
                        entry.slot_hi
                    );
                }
            }
        }
    }
    Ok(())
}
