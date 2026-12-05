//! Bounded 6-slot LRU KV/DeltaNet prefix cache (`"cal_pfx_0" .. "cal_pfx_5"`) for
//! [`super::drive_calibration_turn_with_prefix_cache`].

use super::CalibrationHistoryEntry;
use crate::error::Result;
use crate::stdio_client::WorkerTransport;
use crate::wire::EpisodeWireSpan;
use portia_core::relay::BankResolutionPolicy;

/// Maximum number of named KV prefix slots retained per world during calibration capture.
pub const MAX_CALIBRATION_PREFIX_SLOTS: usize = 6;

const CALIBRATION_PREFIX_SLOT_NAMES: [&str; MAX_CALIBRATION_PREFIX_SLOTS] = [
    "cal_pfx_0",
    "cal_pfx_1",
    "cal_pfx_2",
    "cal_pfx_3",
    "cal_pfx_4",
    "cal_pfx_5",
];

#[derive(Debug, Clone)]
struct CachedPrefixSlotEntry {
    slot_id: String,
    pinned: bool,
    entries: Vec<CalibrationHistoryEntry>,
    tape: Vec<EpisodeWireSpan>,
    provenance: crate::RuntimeProvenance,
    policy: BankResolutionPolicy,
    last_used_tick: u64,
}

/// Bounded 6-slot (`"cal_pfx_0" .. "cal_pfx_5"`) LRU cache storing worker KV/DeltaNet snapshots
/// of completed [`CalibrationHistoryEntry`] prefixes so multi-turn and sibling calibration branches
/// reuse `SHOW TABLES -> DESCRIBE -> SELECT` prefixes without redundant worker RPCs.
#[derive(Debug, Clone, Default)]
pub struct CalibrationPrefixSlotCache {
    entries: Vec<CachedPrefixSlotEntry>,
    tick: u64,
}

impl CalibrationPrefixSlotCache {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            tick: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inspect the cached [`CalibrationHistoryEntry`] slice currently stored in `slot_id`.
    #[must_use]
    pub fn slot_entries(&self, slot_id: &str) -> Option<&[CalibrationHistoryEntry]> {
        self.entries
            .iter()
            .find(|e| e.slot_id == slot_id)
            .map(|e| e.entries.as_slice())
    }

    /// Drop all `"cal_pfx_0" .. "cal_pfx_5"` slots on `worker` and clear the local LRU table.
    pub fn reset_world_cache<W: WorkerTransport + ?Sized>(&mut self, worker: &mut W) -> Result<()> {
        for slot_name in CALIBRATION_PREFIX_SLOT_NAMES {
            let _ = worker.drop_kv_slot(slot_name)?;
        }
        for extra in &self.entries {
            if !CALIBRATION_PREFIX_SLOT_NAMES.contains(&extra.slot_id.as_str()) {
                let _ = worker.drop_kv_slot(&extra.slot_id)?;
            }
        }
        self.entries.clear();
        self.tick = 0;
        worker.select_kv_slot("default");
        Ok(())
    }

    /// Ensure `"default"` is the active KV slot on `worker`, locate the longest exact prefix
    /// `history[..k]` (`1 <= k <= history.len()`) in the cache, and clone that slot into `"default"`.
    /// On a live clone hit, returns the entry count and original wire spans. A miss or
    /// a worker without clone support returns an empty prefix.
    pub(super) fn restore_longest_prefix_into_default<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        history: &[CalibrationHistoryEntry],
    ) -> Result<(usize, Vec<EpisodeWireSpan>)> {
        worker.select_kv_slot("default");
        let policy = worker.bank_resolution_policy();
        let provenance = worker.provenance();
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                let k = entry.entries.len();
                entry.policy == policy
                    && entry.provenance == provenance
                    && k >= 1
                    && k <= history.len()
                    && history[..k] == entry.entries[..]
            })
            .max_by_key(|(_, entry)| (entry.entries.len(), entry.last_used_tick))
            .map(|(idx, _)| idx);

        let Some(idx) = best_idx else {
            return Ok((0, Vec::new()));
        };
        let src_slot = self.entries[idx].slot_id.clone();
        let k = self.entries[idx].entries.len();
        if worker.clone_kv_slot(&src_slot, "default")? {
            self.tick = self.tick.wrapping_add(1);
            self.entries[idx].last_used_tick = self.tick;
            Ok((k, self.entries[idx].tape.clone()))
        } else {
            Ok((0, Vec::new()))
        }
    }

    /// Snapshot `"default"` (holding the fully prefilled `history` right before `[MODE:`) into a
    /// free `"cal_pfx_0" .. "cal_pfx_5"` slot or evict the least-recently-used slot.
    pub(super) fn snapshot_default_into_lru<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        history: &[CalibrationHistoryEntry],
        tape: &[EpisodeWireSpan],
    ) -> Result<Option<String>> {
        if history.is_empty() {
            return Ok(None);
        }

        let policy = worker.bank_resolution_policy();
        let provenance = worker.provenance();
        if let Some(existing_idx) = self
            .entries
            .iter()
            .position(|e| e.entries == history && e.policy == policy && e.provenance == provenance)
        {
            let slot_id = self.entries[existing_idx].slot_id.clone();
            if worker.clone_kv_slot("default", &slot_id)? {
                self.tick = self.tick.wrapping_add(1);
                self.entries[existing_idx].last_used_tick = self.tick;
                self.entries[existing_idx].tape = tape.to_vec();
                return Ok(Some(slot_id));
            }
            return Ok(None);
        }

        if self.entries.iter().filter(|e| !e.pinned).count() < MAX_CALIBRATION_PREFIX_SLOTS {
            let free_slot = CALIBRATION_PREFIX_SLOT_NAMES
                .iter()
                .find(|&&cand| self.entries.iter().all(|e| e.slot_id != cand))
                .copied()
                .unwrap_or(CALIBRATION_PREFIX_SLOT_NAMES[0]);
            if worker.clone_kv_slot("default", free_slot)? {
                self.tick = self.tick.wrapping_add(1);
                let owned_id = free_slot.to_string();
                self.entries.push(CachedPrefixSlotEntry {
                    slot_id: owned_id.clone(),
                    pinned: false,
                    entries: history.to_vec(),
                    tape: tape.to_vec(),
                    policy,
                    provenance,
                    last_used_tick: self.tick,
                });
                return Ok(Some(owned_id));
            }
            return Ok(None);
        }

        let victim_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.pinned)
            .min_by(|(_, a), (_, b)| {
                a.last_used_tick
                    .cmp(&b.last_used_tick)
                    .then_with(|| a.slot_id.cmp(&b.slot_id))
            })
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let slot_id = self.entries[victim_idx].slot_id.clone();
        if worker.clone_kv_slot("default", &slot_id)? {
            self.tick = self.tick.wrapping_add(1);
            self.entries[victim_idx] = CachedPrefixSlotEntry {
                slot_id: slot_id.clone(),
                pinned: false,
                entries: history.to_vec(),
                tape: tape.to_vec(),
                policy,
                provenance,
                last_used_tick: self.tick,
            };
            Ok(Some(slot_id))
        } else {
            Ok(None)
        }
    }

    /// Prefill `history` onto `"default"` (reusing any cached prefix) and clone it into a pinned
    /// named `slot_name` outside the 6-slot LRU pool so sibling `ObservationFork` arms can fork
    /// directly after a shared `SELECT` before their differing `<tool_response>` observations.
    pub fn prime_named_prefix<W: WorkerTransport + ?Sized>(
        &mut self,
        worker: &mut W,
        slot_name: &str,
        history: &[CalibrationHistoryEntry],
    ) -> Result<Vec<EpisodeWireSpan>> {
        if slot_name.is_empty()
            || slot_name == "default"
            || CALIBRATION_PREFIX_SLOT_NAMES.contains(&slot_name)
        {
            return Err(crate::RuntimeError::invalid_transition(format!(
                "pinned calibration slot name {slot_name:?} must be distinct from default and LRU slots"
            )));
        }
        let tape = super::history::prefill_history_without_snapshot(worker, Some(self), history)?;
        if history.is_empty() {
            return Ok(tape);
        }
        let policy = worker.bank_resolution_policy();
        let provenance = worker.provenance();
        if worker.clone_kv_slot("default", slot_name)? {
            self.tick = self.tick.wrapping_add(1);
            if let Some(existing) = self.entries.iter_mut().find(|e| e.slot_id == slot_name) {
                existing.pinned = true;
                existing.entries = history.to_vec();
                existing.tape = tape.clone();
                existing.policy = policy;
                existing.provenance = provenance;
                existing.last_used_tick = self.tick;
            } else {
                self.entries.push(CachedPrefixSlotEntry {
                    slot_id: slot_name.to_owned(),
                    pinned: true,
                    entries: history.to_vec(),
                    tape: tape.clone(),
                    policy,
                    provenance,
                    last_used_tick: self.tick,
                });
            }
        }
        Ok(tape)
    }
}
