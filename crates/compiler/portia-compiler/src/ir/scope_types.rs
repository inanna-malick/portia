//! Type-level scope witnesses (`ir::scope_types`).

mod sealed {
    pub trait Sealed {}
}

/// Marker trait indexing whether a cartridge specification targets harness-free static weights
/// ([`StaticPermanentScope`]) or phase-scoped runtime spans ([`DynamicSpanScope`]).
pub trait CartridgeScope: sealed::Sealed + Copy + Clone {
    /// Maximum background off-cursor SwiGLU leakage (`||Δh||_2`) permitted on this scope.
    fn leak_ceiling(&self) -> f64;
}

/// Harness-free static `.safetensors` scope (`0` runtime hooks, `0` `llguidance` grammar masks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticPermanentScope {
    pub max_bg_rss_leakage: f64,
}

/// Phase-scoped runtime `SpanCartridge` scope (`ΔW_slots × GrammarCartridgeSpec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DynamicSpanScope;

impl sealed::Sealed for StaticPermanentScope {}
impl sealed::Sealed for DynamicSpanScope {}
impl CartridgeScope for StaticPermanentScope {
    #[inline]
    fn leak_ceiling(&self) -> f64 {
        self.max_bg_rss_leakage
    }
}
impl CartridgeScope for DynamicSpanScope {
    #[inline]
    fn leak_ceiling(&self) -> f64 {
        crate::wire::DEFAULT_SWIGLU_LEAK_CEILING
    }
}

/// Scope-indexed wrapper around [`super::Circuit`].
#[derive(Debug, Clone)]
pub struct ScopedCircuit<S: CartridgeScope> {
    pub scope: S,
    pub circuit: super::Circuit,
}

pub type ScopedIntentProgram<S> = ScopedCircuit<S>;

impl ScopedCircuit<DynamicSpanScope> {
    #[must_use]
    pub fn new_dynamic(circuit: super::Circuit) -> Self {
        Self {
            scope: DynamicSpanScope,
            circuit,
        }
    }
}

impl ScopedCircuit<StaticPermanentScope> {
    #[must_use]
    pub fn new_static(circuit: super::Circuit, max_bg_rss_leakage: f64) -> Self {
        Self {
            scope: StaticPermanentScope { max_bg_rss_leakage },
            circuit,
        }
    }
}
