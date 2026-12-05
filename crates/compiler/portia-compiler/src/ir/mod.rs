//! Compositional All-Isometric 6-Organ `Circuit` Algebra (`Define ⊥ Compose ⊥ Link`),
//! parameterized via `recursion::MappableFrame` (`ir`).
//!
//! ## Conjunctive $\mathfrak{so}(d)$ Organ Coalescing vs. Multi-Locus Sub-Cone Unions
//!
//! [`Circuit::Parallel`] (`&` / [`Circuit::and`]) has two distinct lowering behaviors determined
//! strictly by whether parallel leaves share a [`TriggerHandle`]:
//! - **Shared `Locus` + Multiple `Organ`s (`loc.drives(o1) & loc.drives(o2)` $\to$ `2` slots):**
//!   Leaves sharing `(TriggerHandle, MountPolicy, host_mlp_layer, inhibited_by)` coalesce in the
//!   Lie algebra $\mathfrak{so}(d)$ (`regalloc` + `lowering::extract::coalesce`), summing their
//!   tangent generators into **one** 2-slot `SubmergedFiberFrame` rotation.
//! - **Distinct Unimodal `Locus` Sub-Cones + Shared `Organ` ([`Circuit::subcone_union`] /
//!   [`Circuit::named_subcone_union`] $\to$ `2K` slots):**
//!   Non-convex mode regions on [`HostSpan::orient_trunk()`] — such as an XOR parity square where
//!   `R0_chitchat_ask` `(Turn 0, non-SQL)` and `R6_ask_ambiguous` `(Turn 3, ambiguous SQL)` are
//!   separated by `R1_probe` `(Turn 0, SQL)` and `R4_result` `(Turn 3, clear SQL)` — cannot be
//!   carved by one half-space `w_gate · x >= 3.2`. Composing $K$ distinct unimodal [`Locus`]
//!   handles via [`Circuit::subcone_union`] allocates $K$ independent 2-slot `StiefelChordalFrame`
//!   diodes (`2K` slots), each calibrated to its own sub-cone residual frame $\overline{\mathbf{h}}_k$
//!   and reverse-biased (`w_gate <= -8.0`) on sibling sub-cones so at most one diode fires per state.

pub mod bus;
pub mod capture_plan;
pub use capture_plan::placement;
pub mod gqa;
pub mod handles;
pub mod lowered_plan;
pub mod organ;
pub mod regalloc;
pub mod scope_types;
pub mod synapse;

pub use bus as epistemic_bus;
pub use gqa as gqa_window;
pub use gqa::pointer_actuation;

pub use crate::wire::placement::{OrganRole, PlacementProfileReceipt, StageBand, StagePlacement};
pub use capture_plan::{CapturePlan, CaptureStageSpec, EpistemicBusPlan};
pub use epistemic_bus::{EpistemicBridgeAudit, EpistemicBus, Sign};
pub use gqa_window::{GqaWindow, HeadPartition, NonEmptyHeads, PointerActuation};
pub use handles::{Axis, KeySpanLocus, Locus, TriggerHandle, IrBindings, IrDocument};
pub use lowered_plan::{
    bind_and_verify_activation_sidecar, CircuitDomainSpec, CircuitPlacementKind,
    LoweredCircuitPlan, PlanTopologyWitness, SidecarBindingReceipt, StaticPlacementMode,
    CIRCUIT_PLAN_V2_SCHEMA_VERSION,
};
pub use organ::{
    DeltaNetActuation, DeltaNetWindow, DownstreamMlpTarget, HostSpan, ModeGrammarBinding, Organ,
    SlotFootprint,
};
pub use synapse::{
    BallastSlotPlan, DiagonalSynapse, LoweredBallastLatch, LoweredNoPe16Route, LoweredSynapsePlan,
    NoPeTag16, PkFkRole4b, SqlColType4b, SynapseLoweringInput, SynapsePhaseCoord, SynapseTransport,
};

use crate::error::V2CompilerError;
use portia_core::hylo::{Collapsible, Expandable, MappableFrame, PartiallyApplied};
use portia_core::{LayerIndex, LoopSiteCoord};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ops::{BitAnd, BitOr, Shr};

/// Maximum absolute displacement of a deployed BF16 receiver coordinate on matched replay rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from="f64", into="f64")]
pub struct ReceiverInputBound(f64);

impl TryFrom<f64> for ReceiverInputBound {
    type Error = &'static str;
    fn try_from(x:f64) -> Result<Self,Self::Error> {
        if x.is_finite() && x>=0.0 { Ok(Self(x)) } else {Err("receiver input bound must be finite and nonnegative")}
    }
}
impl From<ReceiverInputBound> for f64 {
    fn from(x:ReceiverInputBound) -> Self {x.0}
}

/// Single-locus 2-slot `SO(d)` wire (`trigger` + `organ` + optional leaf name).
/// Both `Locus` (`0 / +θ`) and `Axis` (`-θ / 0 / +θ`) drive any `Organ` uniformly!
#[derive(Debug, Clone, PartialEq)]
pub struct WireLeaf<P = StagePlacement> {
    pub placement: P,
    /// Derived from the Rapid selection and signed evidence. Authored plans never supply it.
    pub(crate) rapid_omitted: bool,
    pub receiver_input_bound: ReceiverInputBound,
    pub trigger: TriggerHandle,
    pub organ: Organ,
    pub leaf_name: Option<String>,
}

impl<P> Serialize for WireLeaf<P> where P: Serialize + PartialEq + From<LoopSiteCoord> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let canonical = P::from(self.organ.host_mlp_layer().into());
        let mut state = serializer.serialize_struct("WireLeaf", 2 + usize::from(self.receiver_input_bound.0 != 0.) + usize::from(self.placement != canonical) + usize::from(self.leaf_name.is_some()))?;
        if self.receiver_input_bound.0!=0. { state.serialize_field("receiver_input_bound",&self.receiver_input_bound)?; }
        state.serialize_field("trigger", &self.trigger)?;
        state.serialize_field("organ", &self.organ)?;
        if let Some(name) = &self.leaf_name { state.serialize_field("leaf_name", name)?; }
        if self.placement != canonical { state.serialize_field("placement", &self.placement)?; }
        state.end()
    }
}

impl<'de,P: Deserialize<'de> + From<LoopSiteCoord>> Deserialize<'de> for WireLeaf<P> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self,D::Error> {
        #[derive(Deserialize)]
        struct Raw<P> { #[serde(default)] receiver_input_bound: ReceiverInputBound, trigger: TriggerHandle, organ: Organ, leaf_name: Option<String>, placement: Option<P> }
        let raw = Raw::<P>::deserialize(d)?;
        let placement = raw.placement.unwrap_or_else(|| P::from(raw.organ.host_mlp_layer().into()));
        Ok(Self { placement, rapid_omitted: false, receiver_input_bound:raw.receiver_input_bound, trigger: raw.trigger, organ: raw.organ, leaf_name: raw.leaf_name })
    }
}

impl WireLeaf {
    #[must_use]
    pub const fn new(trigger: TriggerHandle, organ: Organ) -> Self {
        Self {
            placement: StagePlacement::Fixed {site: LoopSiteCoord::from_layer(organ.host_mlp_layer())},
            rapid_omitted: false,
            receiver_input_bound: ReceiverInputBound(0.),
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
    pub fn host_mlp_layer(&self) -> Result<LayerIndex, V2CompilerError> {
        match self.requested_placement() {
            StagePlacement::Fixed { site } if site.visit.get() == 0 && site.layer == self.organ.host_mlp_layer() => Ok(site.layer),
            _ => Err(placement::error("placement must be bound to physical checkpoint geometry before allocation")),
        }
    }

    pub fn requested_placement(&self) -> StagePlacement {
        self.placement
    }

    pub fn with_placement(mut self, placement: StagePlacement) -> Self {
        self.placement = placement;
        self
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
pub enum Circuit<P = StagePlacement> {
    Wire(Box<WireLeaf<P>>),
    Parallel(Box<Self>, Box<Self>),
    Seq(Box<Self>, Box<Self>),
    Inhibit {
        high: Box<Self>,
        low: Box<Self>,
    },
    Mounted {
        span: HostSpan,
        inner: Box<Self>,
    },
    Scoped {
        segment: String,
        inner: Box<Self>,
    },
}

/// Unified alias so existing `IntentExpr` callers share the exact same `Circuit` AST (`ΔNodes <= 0`).
pub type IntentExpr = Circuit;
pub type IntentExprFrame<Child> = CircuitFrame<Child>;

/// A named span unblends competing habits before a measured read and a causal handoff.
pub struct Stance {
    name: String,
}
pub struct ReleasedStance {
    name: String,
    brake: Circuit,
}
pub struct ReadStance {
    name: String,
    brake: Circuit,
    reader: Circuit,
}

impl Stance {
    pub fn release(self, brake: Circuit) -> ReleasedStance {
        ReleasedStance {
            name: self.name,
            brake,
        }
    }
}
impl ReleasedStance {
    pub fn read(self, reader: Circuit) -> ReadStance {
        ReadStance {
            name: self.name,
            brake: self.brake,
            reader,
        }
    }
}
impl ReadStance {
    pub fn handoff(self, action: Circuit) -> Result<Circuit, V2CompilerError> {
        let mut release_count = 0;
        for leaf in self.brake.leaves() {
            match leaf.organ() {
                Organ::DampHeadwind { .. } => release_count += 1,
                _ => {
                    return Err(V2CompilerError::WireIntegrity(
                        "stance release requires headwind damping".into(),
                    ))
                }
            }
        }
        if release_count == 0 || self.name.trim().is_empty() {
            return Err(V2CompilerError::WireIntegrity(
                "stance needs a name and a headwind release".into(),
            ));
        }
        let program = self.brake.then(self.reader).then(action).scoped(self.name);
        program.capture_plan()?;
        Ok(program)
    }
}

impl<P> Circuit<P> {
    pub(crate) fn map_wires<Q, E>(&self, f: &mut impl FnMut(&WireLeaf<P>) -> Result<WireLeaf<Q>, E>) -> Result<Circuit<Q>, E> {
        Ok(match self {
            Self::Wire(w) => Circuit::Wire(Box::new(f(w)?)),
            Self::Parallel(a,b) => Circuit::Parallel(Box::new(a.map_wires(f)?), Box::new(b.map_wires(f)?)),
            Self::Seq(a,b) => Circuit::Seq(Box::new(a.map_wires(f)?), Box::new(b.map_wires(f)?)),
            Self::Inhibit {high,low} => Circuit::Inhibit {high:Box::new(high.map_wires(f)?),low:Box::new(low.map_wires(f)?)},
            Self::Mounted {span,inner} => Circuit::Mounted {span:span.clone(),inner:Box::new(inner.map_wires(f)?)},
            Self::Scoped {segment,inner} => Circuit::Scoped {segment:segment.clone(),inner:Box::new(inner.map_wires(f)?)},
        })
    }
}

impl Circuit<LoopSiteCoord> {
    /// A physical layer manifest has no representation for an additional loop visit.
    pub fn into_physical(&self) -> Result<Circuit, V2CompilerError> {
        self.map_wires(&mut |w| {
            let site = w.placement;
            if site.visit.get() != 0 { return Err(placement::error("physical layer manifest cannot address a nonzero loop visit")); }
            Ok(WireLeaf { placement: StagePlacement::Fixed {site}, rapid_omitted: w.rapid_omitted, receiver_input_bound:w.receiver_input_bound, trigger: w.trigger, organ: w.organ.at_layer(site.layer)?, leaf_name: w.leaf_name.clone() })
        })
    }
}

impl Circuit {
    pub(crate) fn with_rapid_omissions(&self, omitted: &BTreeSet<usize>) -> Self {
        let mut index = 0;
        let mapped = self.map_wires(&mut |wire| {
            let mut wire = wire.clone();
            wire.rapid_omitted = omitted.contains(&index);
            index += 1;
            Ok::<_, std::convert::Infallible>(wire)
        });
        mapped.unwrap_or_else(|never| match never {})
    }

    pub fn stance(name: impl Into<String>) -> Stance {
        Stance { name: name.into() }
    }

    /// Apply one measured decision at the same pivot through consecutive physical stages.
    pub fn adiabatic(
        trigger: TriggerHandle,
        stages: impl IntoIterator<Item = (LayerIndex, Vec<f64>, crate::numerics::sod::ChordalAngleRad)>,
    ) -> Result<Self, V2CompilerError> {
        let stages: Vec<_> = stages.into_iter().collect();
        if !(2..=4).contains(&stages.len())
            || stages
                .windows(2)
                .any(|w| w[0].0.get().checked_add(1) != Some(w[1].0.get()))
            || stages.iter().any(|(_, d, a)| {
                d.is_empty()
                    || d.iter().any(|v| !v.is_finite())
                    || !(3.0_f64.to_radians()..=5.0_f64.to_radians()).contains(&a.radians())
            })
        {
            return Err(V2CompilerError::WireIntegrity(
                "adiabatic assist needs 2–4 consecutive measured sites with 3–5 degree turns"
                    .into(),
            ));
        }
        stages
            .into_iter()
            .map(|(layer, target_dir, angle)| {
                Self::wire(WireLeaf::new(
                    trigger,
                    Organ::MarginAssist {
                        layer,
                        target_dir,
                        angle,
                    },
                ))
            })
            .reduce(Self::then)
            .ok_or_else(|| V2CompilerError::WireIntegrity("empty adiabatic sequence".into()))
    }

    /// Leaves in deterministic, left-to-right document order.
    pub fn leaves(&self) -> Vec<&WireLeaf> {
        let mut leaves = Vec::new();
        let mut pending = vec![self];
        while let Some(node) = pending.pop() {
            match node {
                Self::Wire(wire) => leaves.push(wire.as_ref()),
                Self::Seq(a, b) | Self::Parallel(a, b) | Self::Inhibit { high: a, low: b } => {
                    pending.push(b);
                    pending.push(a);
                }
                Self::Scoped { inner, .. } | Self::Mounted { inner, .. } => pending.push(inner),
            }
        }
        leaves
    }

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

    /// Compose a non-empty piecewise-linear **OR-union** of distinct unimodal [`Locus`] sub-cones
    /// driving the same [`Organ`] (`2K` slots across $K$ per-subcone `StiefelChordalFrame`s).
    ///
    /// Fails closed if `loci` is empty or repeats a [`Locus`] handle (preventing accidental
    /// $\mathfrak{so}(d)$ same-locus coalescing that would double the rotation angle to $2\theta$).
    pub fn try_subcone_union(
        loci: impl IntoIterator<Item = Locus>,
        organ: Organ,
    ) -> Result<Self, V2CompilerError> {
        let mut seen = std::collections::BTreeSet::new();
        let mut wires = Vec::new();
        for locus in loci {
            if !seen.insert(locus) {
                return Err(V2CompilerError::InvalidConfig {
                    context: "Circuit::try_subcone_union",
                    reason: format!(
                        "duplicate Locus `{locus}` in sub-cone union would coalesce to 2*theta instead of forming a disjoint sub-cone union"
                    ),
                });
            }
            wires.push(locus.drives(organ.clone()));
        }
        if wires.is_empty() {
            return Err(V2CompilerError::InvalidConfig {
                context: "Circuit::try_subcone_union",
                reason: "sub-cone union requires at least one unimodal Locus".to_string(),
            });
        }
        Self::try_all(wires)
    }

    /// Infallible convenience wrapper around [`Self::try_subcone_union`] for static/known-distinct
    /// unimodal [`Locus`] collections.
    #[must_use]
    pub fn subcone_union(loci: impl IntoIterator<Item = Locus>, organ: Organ) -> Self {
        Self::try_subcone_union(loci, organ)
            .expect("Circuit::subcone_union requires >= 1 distinct unimodal Locus handles")
    }

    /// Compose a non-empty piecewise-linear **OR-union** of named unimodal `(Locus, rule_name)`
    /// sub-cones driving the same [`Organ`] (e.g. `[(r0, "R0_chitchat_ask"), (r6, "R6_ask_ambiguous")]`
    /// on [`HostSpan::orient_trunk()`]).
    ///
    /// Fails closed on empty input, duplicate [`Locus`] handles, or blank/duplicate rule names.
    pub fn try_named_subcone_union<S: Into<String>>(
        subcones: impl IntoIterator<Item = (Locus, S)>,
        organ: Organ,
    ) -> Result<Self, V2CompilerError> {
        let mut seen_loci = std::collections::BTreeSet::new();
        let mut seen_names = std::collections::BTreeSet::new();
        let mut wires = Vec::new();
        for (locus, raw_name) in subcones {
            let name = raw_name.into();
            if name.trim().is_empty() || !seen_names.insert(name.clone()) {
                return Err(V2CompilerError::DuplicateRuleName { rule: name });
            }
            if !seen_loci.insert(locus) {
                return Err(V2CompilerError::InvalidConfig {
                    context: "Circuit::try_named_subcone_union",
                    reason: format!(
                        "duplicate Locus `{locus}` (`{name}`) in sub-cone union would coalesce to 2*theta"
                    ),
                });
            }
            wires.push(locus.drives(organ.clone()).named(name));
        }
        if wires.is_empty() {
            return Err(V2CompilerError::InvalidConfig {
                context: "Circuit::try_named_subcone_union",
                reason: "named sub-cone union requires at least one (Locus, name) pair".to_string(),
            });
        }
        Self::try_all(wires)
    }

    /// Infallible convenience wrapper around [`Self::try_named_subcone_union`].
    #[must_use]
    pub fn named_subcone_union<S: Into<String>>(
        subcones: impl IntoIterator<Item = (Locus, S)>,
        organ: Organ,
    ) -> Self {
        Self::try_named_subcone_union(subcones, organ).expect(
            "Circuit::named_subcone_union requires >= 1 distinct (Locus, rule_name) sub-cones",
        )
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
        capture_plan::build_capture_plan(self, None)
    }

    /// Keep the original physical addresses and stage ordinals of a causally closed diagnostic subset.
    pub fn capture_plan_for_groups(&self, groups: Option<&std::collections::BTreeSet<usize>>) -> Result<CapturePlan, V2CompilerError> {
        capture_plan::build_capture_plan(self, groups)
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
