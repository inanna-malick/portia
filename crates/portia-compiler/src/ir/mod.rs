//! Compositional All-Isometric 6-Organ `Circuit` Algebra (`Define ⊥ Compose ⊥ Link`),
//! parameterized via `recursion::MappableFrame` (`ir`).

mod bus_check;
pub mod capture_plan;
mod circuit_serde;
pub mod epistemic_bus;
pub mod gqa_window;
pub mod handles;
pub mod organ;
pub mod pointer_actuation;
pub mod regalloc;
mod regalloc_slots;
pub mod scope_types;
mod symbol_table;

pub use capture_plan::{CapturePlan, CaptureStageSpec, EpistemicBusPlan};
pub use epistemic_bus::{EpistemicBridgeAudit, EpistemicBus, Sign};
pub use gqa_window::{GqaWindow, HeadPartition, NonEmptyHeads, PointerActuation};
pub use handles::{Axis, KeySpanLocus, Locus, TriggerHandle, WireSymbolTable};
pub use organ::{
    DeltaNetActuation, DeltaNetWindow, DownstreamMlpTarget, HostSpan, ModeGrammarBinding, Organ,
};

use crate::error::V2CompilerError;
use portia_core::hylo::{Collapsible, Expandable, MappableFrame, PartiallyApplied};
use portia_core::LayerIndex;
use serde::{Deserialize, Serialize};
use std::ops::{BitAnd, BitOr, Shr};

/// Single-locus 2-slot `SO(d)` wire (`trigger` + `organ` + optional leaf name).
/// Both `Locus` (`0 / +θ`) and `Axis` (`-θ / 0 / +θ`) drive any `Organ` uniformly!
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireLeaf {
    pub trigger: TriggerHandle,
    pub organ: Organ,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_name: Option<String>,
}

impl WireLeaf {
    #[must_use]
    pub const fn new(trigger: TriggerHandle, organ: Organ) -> Self {
        Self {
            trigger,
            organ,
            leaf_name: None,
        }
    }

    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.leaf_name = Some(name.into());
        self
    }

    #[inline]
    #[must_use]
    pub const fn trigger(&self) -> TriggerHandle {
        self.trigger
    }

    #[inline]
    #[must_use]
    pub const fn organ(&self) -> &Organ {
        &self.organ
    }

    #[inline]
    #[must_use]
    pub fn leaf_name(&self) -> Option<&str> {
        self.leaf_name.as_deref()
    }

    #[inline]
    #[must_use]
    pub const fn host_mlp_layer(&self) -> LayerIndex {
        self.organ.host_mlp_layer()
    }

    #[inline]
    #[must_use]
    pub const fn required_slot_span(&self) -> usize {
        self.organ.required_slot_span()
    }
}

/// Functor frame `CircuitFrame<Child>` for stack-safe catamorphisms via `recursion`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CircuitFrame<Child> {
    Wire(Box<WireLeaf>),
    Parallel(Child, Child),
    Seq(Child, Child),
    Inhibit {
        high: Child,
        low: Child,
    },
    Mounted {
        span: HostSpan,
        inner: Child,
    },
    #[serde(alias = "Named")]
    Scoped {
        #[serde(alias = "label")]
        segment: String,
        inner: Child,
    },
}

impl MappableFrame for CircuitFrame<PartiallyApplied> {
    type Frame<X> = CircuitFrame<X>;

    fn map_frame<A, B>(input: Self::Frame<A>, mut f: impl FnMut(A) -> B) -> Self::Frame<B> {
        match input {
            CircuitFrame::Wire(w) => CircuitFrame::Wire(w),
            CircuitFrame::Parallel(a, b) => CircuitFrame::Parallel(f(a), f(b)),
            CircuitFrame::Seq(a, b) => CircuitFrame::Seq(f(a), f(b)),
            CircuitFrame::Inhibit { high, low } => CircuitFrame::Inhibit {
                high: f(high),
                low: f(low),
            },
            CircuitFrame::Mounted { span, inner } => CircuitFrame::Mounted {
                span,
                inner: f(inner),
            },
            CircuitFrame::Scoped { segment, inner } => CircuitFrame::Scoped {
                segment,
                inner: f(inner),
            },
        }
    }
}

/// Compositional 6-Organ `Circuit` AST (`recursion`-backed).
#[derive(Debug, Clone, PartialEq)]
pub enum Circuit {
    Wire(Box<WireLeaf>),
    Parallel(Box<Circuit>, Box<Circuit>),
    Seq(Box<Circuit>, Box<Circuit>),
    Inhibit {
        high: Box<Circuit>,
        low: Box<Circuit>,
    },
    Mounted {
        span: HostSpan,
        inner: Box<Circuit>,
    },
    Scoped {
        segment: String,
        inner: Box<Circuit>,
    },
}

/// Unified alias so existing `IntentExpr` callers share the exact same `Circuit` AST (`ΔNodes <= 0`).
pub type IntentExpr = Circuit;
pub type IntentExprFrame<Child> = CircuitFrame<Child>;

impl Circuit {
    #[must_use]
    pub fn wire(leaf: WireLeaf) -> Self {
        Self::Wire(Box::new(leaf))
    }

    #[must_use]
    pub fn and(self, rhs: Self) -> Self {
        Self::Parallel(Box::new(self), Box::new(rhs))
    }

    /// Compose a non-empty collection of sub-circuits in `Parallel` (`&`).
    #[must_use]
    pub fn all(circuits: impl IntoIterator<Item = Self>) -> Self {
        Self::try_all(circuits).expect("Circuit::all requires at least one sub-circuit")
    }

    pub fn try_all(circuits: impl IntoIterator<Item = Self>) -> Result<Self, V2CompilerError> {
        let mut iter = circuits.into_iter();
        let Some(first) = iter.next() else {
            return Err(V2CompilerError::InvalidConfig {
                context: "Circuit::try_all",
                reason: "parallel circuit collection must be non-empty".to_string(),
            });
        };
        Ok(iter.fold(first, Self::and))
    }

    /// Causal sequential composition (`upstream < downstream` + `AfterUpstreamStages` provenance).
    #[must_use]
    pub fn then(self, downstream: Self) -> Self {
        Self::Seq(Box::new(self), Box::new(downstream))
    }

    /// Priority inhibition (`high` clamps co-mounted `low` gates `<= -8.0` on `high` cursors).
    #[must_use]
    pub fn inhibits(self, low: Self) -> Self {
        Self::Inhibit {
            high: Box::new(self),
            low: Box::new(low),
        }
    }

    /// Attach a [`HostSpan`] (`MountPolicy` + optional `ModeGrammarBinding`) to this subtree.
    #[must_use]
    pub fn mounted_on(self, span: HostSpan) -> Self {
        Self::Mounted {
            span,
            inner: Box::new(self),
        }
    }

    /// Distributive monoid namespace prefix (`(a & b).scoped("ns") == a.scoped("ns") & b.scoped("ns")`).
    #[must_use]
    pub fn scoped(self, segment: impl Into<String>) -> Self {
        Self::Scoped {
            segment: segment.into(),
            inner: Box::new(self),
        }
    }

    fn try_set_single_leaf_name(&mut self, label: &str) -> bool {
        match self {
            Self::Wire(leaf) => {
                if leaf.leaf_name.is_none() {
                    leaf.leaf_name = Some(label.to_string());
                    true
                } else {
                    false
                }
            }
            Self::Mounted { inner, .. } => inner.try_set_single_leaf_name(label),
            Self::Parallel(_, _) | Self::Seq(_, _) | Self::Inhibit { .. } | Self::Scoped { .. } => {
                false
            }
        }
    }

    /// Name a single `Wire` leaf directly (commuting cleanly through `Mounted`), or attach a
    /// distributive `.scoped(...)` namespace on composite subtrees.
    #[must_use]
    pub fn named(mut self, label: impl Into<String>) -> Self {
        let label = label.into();
        if self.try_set_single_leaf_name(&label) {
            self
        } else {
            self.scoped(label)
        }
    }

    /// Extract static topological capture stages, required handles, & bus plans before forward passes.
    pub fn capture_plan(&self) -> Result<CapturePlan, V2CompilerError> {
        capture_plan::build_capture_plan(self)
    }
}

impl Expandable for Circuit {
    type FrameToken = CircuitFrame<PartiallyApplied>;

    fn from_frame(val: CircuitFrame<Self>) -> Self {
        match val {
            CircuitFrame::Wire(w) => Self::Wire(w),
            CircuitFrame::Parallel(a, b) => Self::Parallel(Box::new(a), Box::new(b)),
            CircuitFrame::Seq(a, b) => Self::Seq(Box::new(a), Box::new(b)),
            CircuitFrame::Inhibit { high, low } => Self::Inhibit {
                high: Box::new(high),
                low: Box::new(low),
            },
            CircuitFrame::Mounted { span, inner } => Self::Mounted {
                span,
                inner: Box::new(inner),
            },
            CircuitFrame::Scoped { segment, inner } => Self::Scoped {
                segment,
                inner: Box::new(inner),
            },
        }
    }
}

impl Collapsible for &Circuit {
    type FrameToken = CircuitFrame<PartiallyApplied>;

    fn into_frame(self) -> CircuitFrame<Self> {
        match self {
            Circuit::Wire(w) => CircuitFrame::Wire(w.clone()),
            Circuit::Parallel(a, b) => CircuitFrame::Parallel(a.as_ref(), b.as_ref()),
            Circuit::Seq(a, b) => CircuitFrame::Seq(a.as_ref(), b.as_ref()),
            Circuit::Inhibit { high, low } => CircuitFrame::Inhibit {
                high: high.as_ref(),
                low: low.as_ref(),
            },
            Circuit::Mounted { span, inner } => CircuitFrame::Mounted {
                span: span.clone(),
                inner: inner.as_ref(),
            },
            Circuit::Scoped { segment, inner } => CircuitFrame::Scoped {
                segment: segment.clone(),
                inner: inner.as_ref(),
            },
        }
    }
}

impl Shr for Circuit {
    type Output = Self;
    fn shr(self, rhs: Self) -> Self::Output {
        self.then(rhs)
    }
}

impl BitOr for Circuit {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        self.inhibits(rhs)
    }
}

impl BitAnd for Circuit {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        self.and(rhs)
    }
}
