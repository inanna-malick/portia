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

/// Keep a bijection so authored names survive a scoped round trip and a newly
/// constructed handle cannot claim a name already bound to a different handle.
#[derive(Debug, Default)]
pub(super) struct Symbols<H> {
    by_name: BTreeMap<String, H>,
    by_handle: BTreeMap<H, String>,
}

impl<H: Copy + Ord> Symbols<H> {
    fn intern(&mut self, key: &str, allocate: impl FnOnce() -> H) -> H {
        if let Some(&handle) = self.by_name.get(key) {
            return handle;
        }
        let handle = allocate();
        self.by_name.insert(key.to_owned(), handle);
        self.by_handle.insert(handle, key.to_owned());
        handle
    }

    pub(super) fn name_for(&mut self, handle: H, default_name: impl FnOnce() -> String) -> String {
        if let Some(key) = self.by_handle.get(&handle) {
            return key.clone();
        }
        let mut key = default_name();
        while self.by_name.contains_key(&key) {
            key.push('~');
        }
        self.by_name.insert(key.clone(), handle);
        self.by_handle.insert(handle, key.clone());
        key
    }
}

/// Scoped boundary symbol table translating JSON wire string keys into hygienic handles (`0` globals).
#[derive(Debug, Default)]
pub struct WireSymbolTable {
    pub(super) loci: Symbols<Locus>,
    pub(super) axes: Symbols<Axis>,
    pub(super) key_spans: Symbols<KeySpanLocus>,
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
        self.loci.intern(key, || {
            key.strip_prefix("locus#")
                .and_then(|number| {
                    let id: NonZeroU64 = number.parse().ok()?;
                    (number == id.to_string()).then_some(id)
                })
                .map_or_else(Locus::new_wire, Locus::deterministic_wire)
        })
    }

    pub fn axis_for_key(&mut self, key: &str) -> Axis {
        self.axes.intern(key, Axis::new_wire)
    }

    pub fn key_span_for_key(&mut self, key: &str) -> KeySpanLocus {
        self.key_spans.intern(key, KeySpanLocus::new_wire)
    }

    pub(crate) fn bus_id_for_key(&mut self, key: &str) -> NonZeroU64 {
        *self
            .buses
            .entry(key.to_string())
            .or_insert_with(mint_nonzero_id)
    }
}
