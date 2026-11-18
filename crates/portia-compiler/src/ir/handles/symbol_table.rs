//! Scoped boundary `WireSymbolTable` (`0` global `OnceLock` state) (`ir::symbol_table`).

use crate::error::V2CompilerError;
use crate::ir::handles::{mint_nonzero_id, Axis, KeySpanLocus, Locus};
use crate::ir::Circuit;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::num::NonZeroU64;

thread_local! {
    static ACTIVE_SYMBOL_TABLE: RefCell<Option<WireSymbolTable>> = const { RefCell::new(None) };
}

struct SymbolScopeGuard<'a> {
    target: &'a mut WireSymbolTable,
    prev: Option<WireSymbolTable>,
}

impl Drop for SymbolScopeGuard<'_> {
    fn drop(&mut self) {
        let updated = ACTIVE_SYMBOL_TABLE.with(|slot| slot.replace(self.prev.take()));
        if let Some(tbl) = updated {
            *self.target = tbl;
        }
    }
}

pub(crate) fn with_active_symbol_table<R>(
    f: impl FnOnce(Option<&mut WireSymbolTable>) -> R,
) -> R {
    ACTIVE_SYMBOL_TABLE.with(|slot| f(slot.borrow_mut().as_mut()))
}

pub(crate) fn with_ephemeral_symbol_table_if_unset<R>(f: impl FnOnce() -> R) -> R {
    let already_active = ACTIVE_SYMBOL_TABLE.with(|slot| slot.borrow().is_some());
    if already_active {
        return f();
    }
    let mut ephemeral = WireSymbolTable::new();
    ephemeral.with_scope(f)
}

pub(crate) fn intern_or_mint_bus_id(key: &str) -> NonZeroU64 {
    with_active_symbol_table(|opt| match opt {
        Some(tbl) => tbl.bus_id_for_key(key),
        None => mint_nonzero_id(),
    })
}

pub(crate) fn record_bus_id_in_scope(key: &str, id: NonZeroU64) {
    with_active_symbol_table(|opt| {
        if let Some(tbl) = opt {
            tbl.buses.entry(key.to_string()).or_insert(id);
        }
    });
}

/// Scoped boundary symbol table translating JSON wire string keys into hygienic handles (`0` globals).
#[derive(Debug, Default)]
pub struct WireSymbolTable {
    pub(crate) loci: BTreeMap<String, Locus>,
    pub(crate) axes: BTreeMap<String, Axis>,
    pub(crate) key_spans: BTreeMap<String, KeySpanLocus>,
    pub(crate) buses: BTreeMap<String, NonZeroU64>,
}

impl WireSymbolTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_scope<R>(&mut self, f: impl FnOnce() -> R) -> R {
        let taken = std::mem::take(self);
        let prev = ACTIVE_SYMBOL_TABLE.with(|slot| slot.replace(Some(taken)));
        let _guard = SymbolScopeGuard { target: self, prev };
        f()
    }

    pub fn serialize_circuit_json(&mut self, circuit: &Circuit) -> Result<String, V2CompilerError> {
        self.with_scope(|| {
            serde_json::to_string(circuit).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
        })
    }

    pub fn deserialize_circuit_json(&mut self, json: &str) -> Result<Circuit, V2CompilerError> {
        self.with_scope(|| {
            serde_json::from_str(json).map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))
        })
    }

    pub fn locus_for_key(&mut self, key: &str) -> Locus {
        if let Some(&existing) = self.loci.get(key) {
            return existing;
        }
        let minted = key
            .strip_prefix("locus#")
            .and_then(|s| s.parse::<NonZeroU64>().ok())
            .filter(|cand| !self.loci.values().any(|l| l.id() == *cand))
            .map_or_else(Locus::new_wire, Locus::deterministic_wire);
        self.loci.insert(key.to_string(), minted);
        minted
    }

    pub fn axis_for_key(&mut self, key: &str) -> Axis {
        *self
            .axes
            .entry(key.to_string())
            .or_insert_with(Axis::new_wire)
    }

    pub fn key_span_for_key(&mut self, key: &str) -> KeySpanLocus {
        *self
            .key_spans
            .entry(key.to_string())
            .or_insert_with(KeySpanLocus::new_wire)
    }

    pub(crate) fn bus_id_for_key(&mut self, key: &str) -> NonZeroU64 {
        *self
            .buses
            .entry(key.to_string())
            .or_insert_with(mint_nonzero_id)
    }
}
