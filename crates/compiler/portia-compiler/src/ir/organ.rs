//! Unified 6-Organ All-Isometric 2-Slot `SO(d)` [`Organ`] Algebra & [`HostSpan`] Scopes (`ir::organ`).
//!
//! Every [`Organ`] denotes a tangent generator in $T_{\mathbf{h}} S^{d-1}$ lowered via a 2-slot
//! isometric `SO(d)` Stiefel rotation, so both unipolar [`Locus`] (`0 / +θ`) and bipolar
//! [`Axis`](crate::ir::Axis) (`-θ / 0 / +θ`) drive all 6 organs uniformly (`|WireLeaf| == |ValidStates|`).

use crate::discovery::gqa_bus::{EpistemicAxis, EpistemicProjection};
use crate::error::V2CompilerError;
use crate::ir::bus::{EpistemicBus, Sign};
use crate::ir::gqa::{GqaWindow, PointerActuation};
use crate::ir::handles::Locus;
use crate::numerics::sod::ChordalAngleRad;
use portia_core::{
    CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, MountPolicy, PrefillSegmentKind,
    SpanGrammarSource,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Deserialize)]
struct RawDeltaNetWindow {
    upstream_mlp: LayerIndex,
    target_deltanet: LayerIndex,
}

/// Sealed causal `(MLP u -> DeltaNet d)` window enforcing `upstream_mlp < target_deltanet`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawDeltaNetWindow")]
pub struct DeltaNetWindow {
    upstream_mlp: LayerIndex,
    target_deltanet: LayerIndex,
}

impl DeltaNetWindow {
    pub fn new(
        upstream_mlp: LayerIndex,
        target_deltanet: LayerIndex,
    ) -> Result<Self, V2CompilerError> {
        if upstream_mlp >= target_deltanet {
            return Err(V2CompilerError::NonCausalLayerHop {
                rule: "DeltaNetWindow".to_string(),
                upstream: upstream_mlp.get(),
                downstream: target_deltanet.get(),
            });
        }
        Ok(Self {
            upstream_mlp,
            target_deltanet,
        })
    }

    pub fn before_deltanet(target_deltanet: LayerIndex) -> Result<Self, V2CompilerError> {
        let d = target_deltanet.get();
        if d == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "DeltaNetWindow::before_deltanet",
                reason: "target_deltanet must be >= 1".to_string(),
            });
        }
        Self::new(LayerIndex::new(d - 1), target_deltanet)
    }

    #[inline]
    #[must_use]
    pub const fn upstream_mlp(self) -> LayerIndex {
        self.upstream_mlp
    }

    #[inline]
    #[must_use]
    pub const fn target_deltanet(self) -> LayerIndex {
        self.target_deltanet
    }
}

impl TryFrom<RawDeltaNetWindow> for DeltaNetWindow {
    type Error = V2CompilerError;
    fn try_from(raw: RawDeltaNetWindow) -> Result<Self, Self::Error> {
        Self::new(raw.upstream_mlp, raw.target_deltanet)
    }
}

/// Typed actuation for [`Organ::DeltaNetControl`]: `DecayScrub` (`in_proj_a`, `A_log`/`dt_bias`-weighted)
/// and `WriteShield` (`in_proj_b`, shielded against `in_proj_a`, `in_proj_z`, and unshielded heads).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeltaNetActuation {
    DecayScrub {
        flush_heads: Vec<usize>,
        lock_heads: Vec<usize>,
    },
    AutoIdleDecayScrub {
        max_flush_heads: usize,
        max_lock_heads: usize,
    },
    WriteShield {
        shield_heads: Vec<usize>,
    },
}

#[derive(Deserialize)]
struct RawDownstreamMlpTarget {
    upstream_mlp: LayerIndex,
    target_mlp: LayerIndex,
}

/// Sealed causal `(MLP u -> MLP m)` target enforcing `upstream_mlp < target_mlp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "RawDownstreamMlpTarget")]
pub struct DownstreamMlpTarget {
    upstream_mlp: LayerIndex,
    target_mlp: LayerIndex,
}

impl DownstreamMlpTarget {
    pub fn new(upstream_mlp: LayerIndex, target_mlp: LayerIndex) -> Result<Self, V2CompilerError> {
        if upstream_mlp >= target_mlp {
            return Err(V2CompilerError::NonCausalLayerHop {
                rule: "DownstreamMlpTarget".to_string(),
                upstream: upstream_mlp.get(),
                downstream: target_mlp.get(),
            });
        }
        Ok(Self {
            upstream_mlp,
            target_mlp,
        })
    }

    #[inline]
    #[must_use]
    pub const fn adjacent_after(upstream_mlp: LayerIndex) -> Self {
        Self {
            upstream_mlp,
            target_mlp: LayerIndex::new(upstream_mlp.get() + 1),
        }
    }

    #[inline]
    #[must_use]
    pub const fn upstream_mlp(self) -> LayerIndex {
        self.upstream_mlp
    }

    #[inline]
    #[must_use]
    pub const fn target_mlp(self) -> LayerIndex {
        self.target_mlp
    }
}

impl TryFrom<RawDownstreamMlpTarget> for DownstreamMlpTarget {
    type Error = V2CompilerError;
    fn try_from(raw: RawDownstreamMlpTarget) -> Result<Self, Self::Error> {
        Self::new(raw.upstream_mlp, raw.target_mlp)
    }
}

/// Register file addressed by a leaf before optional collateral-qualified spare-lane fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotFootprint {
    WidenedPair,
    PhaseCarrier { probes: usize },
    InPlaceNative,
    RecurrentClipboard,
}

/// All-isometric 2-slot `SO(d)` 6-Organ hardware mechanism algebra (`OneSlotOrgan` eliminated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Organ {
    /// Release 2–8 native false-alarm channels using paired, same-hook twins.
    DampHeadwind {
        layer: LayerIndex,
        passed_twin: Locus,
        wrong_minus_right: Vec<f64>,
        max_channels: u8,
        epsilon_bg: f64,
    },
    /// Widen dedicated DeltaNet registers for clause obligations.
    PinIntent {
        #[serde(deserialize_with = "read_clipboard_declaration")]
        clipboard: crate::wire::PinIntentSpec,
    },
    /// Emit the declared homogeneous rail on every token in the mounted bank.
    /// The installed slot belongs to the source checkpoint and keeps its published identity.
    PhaseCarrier {
        installed_slot: portia_arch::ir_id::ClipboardSlotId,
        role: portia_arch::wire::deployment::recurrent::ShutterRole,
        frame: portia_arch::wire::OmegaDarkFrame,
        probe_count: usize,
        amplitude: f32,
    },
    /// A 3–5 degree, one-token assist proportional to a calibrated native margin deficit.
    MarginAssist {
        layer: LayerIndex,
        target_dir: Vec<f64>,
        angle: ChordalAngleRad,
    },
    /// 1. 2-slot `SO(d)` residual tangent rotation (`0 / +θ` on `Locus`; `-θ / 0 / +θ` on `Axis`).
    #[serde(alias = "SignedTernaryFork")]
    ResidualRotation {
        #[serde(alias = "layer_idx")]
        layer: LayerIndex,
        #[serde(alias = "branch_axis_dir")]
        target_dir: Vec<f64>,
        angle: ChordalAngleRad,
    },
    /// 2. 2-slot `SO(d)` submerged GQA pointer-bus query / head-gate steering (`∈ ker(W_V ∪ W_U)`).
    #[serde(alias = "SubmergedPointerRoute")]
    SubmergedPointer {
        window: GqaWindow,
        actuation: PointerActuation,
        angle: ChordalAngleRad,
    },
    /// 3. 2-slot `SO(d)` submerged `W_K` epistemic axis stamp on a shared [`EpistemicBus`].
    EpistemicStamp {
        bus: EpistemicBus,
        axis: EpistemicAxis,
        polarity_sign: Sign,
        angle: ChordalAngleRad,
    },
    /// 4. 2-slot `SO(d)` submerged biorthogonal `W_Q` epistemic projection reader on [`EpistemicBus`].
    EpistemicRead {
        bus: EpistemicBus,
        projection: EpistemicProjection,
        angle: ChordalAngleRad,
    },
    /// 5. 2-slot `SO(d)` Gated-DeltaNet controller (`DecayScrub` or `WriteShield`).
    DeltaNetControl {
        window: DeltaNetWindow,
        actuation: DeltaNetActuation,
        angle: ChordalAngleRad,
    },
    /// 6. 2-slot `SO(d)` contrastive cotangent downstream `SwiGLU` reflex-neuron gate clamp.
    ReflexGateClamp {
        target: DownstreamMlpTarget,
        reflex_readout_dir: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        benign_contrast: Option<Locus>,
        top_k_neurons: usize,
        angle: ChordalAngleRad,
    },
}

// Historical circuit declarations identified clipboard cells only by their position
// inside this declaration. Modern executable manifests require explicit semantic IDs.
fn read_clipboard_declaration<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<crate::wire::PinIntentSpec, D::Error> {
    use serde::de::Error;
    let mut raw = serde_json::Value::deserialize(d)?;
    if let Some(slots) = raw
        .get_mut("slots")
        .and_then(serde_json::Value::as_array_mut)
    {
        let without_id = slots.iter().filter(|slot| slot.get("id").is_none()).count();
        if without_id != 0 {
            if without_id != slots.len() {
                return Err(D::Error::custom(
                    "mixed positional and scoped clipboard IDs",
                ));
            }
            for slot in slots {
                let fields = slot
                    .as_object_mut()
                    .ok_or_else(|| D::Error::custom("expected a clipboard slot"))?;
                fields.insert(
                    "id".into(),
                    serde_json::Value::String(
                        portia_arch::ir_id::ClipboardSlotId::new_local().to_string(),
                    ),
                );
            }
        }
    }
    serde_json::from_value(raw).map_err(D::Error::custom)
}

impl Organ {
    /// Physical MLP layer hosting the compiled 2-slot `SO(d)` SwiGLU pair.
    #[inline]
    #[must_use]
    pub const fn host_mlp_layer(&self) -> LayerIndex {
        match self {
            Self::MarginAssist { layer, .. }
            | Self::ResidualRotation { layer, .. }
            | Self::DampHeadwind { layer, .. } => *layer,
            Self::PinIntent { clipboard } => clipboard.layer,
            Self::PhaseCarrier { .. } => LayerIndex::new(0),
            Self::SubmergedPointer { window, .. } => window.upstream_mlp(),
            Self::EpistemicStamp { bus, .. } | Self::EpistemicRead { bus, .. } => {
                bus.host_mlp_layer()
            }
            Self::DeltaNetControl { window, .. } => window.upstream_mlp(),
            Self::ReflexGateClamp { target, .. } => target.upstream_mlp(),
        }
    }

    pub(crate) fn upstream_of(&self) -> Option<LayerIndex> {
        match self {
            Self::DampHeadwind{..} | Self::PinIntent{..} | Self::PhaseCarrier { .. } | Self::MarginAssist{..} | Self::ResidualRotation { .. } => None,
            Self::SubmergedPointer { window, .. } => Some(window.target_gqa()),
            Self::EpistemicStamp {bus,..} | Self::EpistemicRead {bus,..} => Some(bus.window().target_gqa()),
            Self::DeltaNetControl {window,..} => Some(window.target_deltanet()),
            Self::ReflexGateClamp {target,..} => Some(target.target_mlp()),
        }
    }

    pub(crate) fn at_layer(&self, host: LayerIndex) -> Result<Self, V2CompilerError> {
        let mut organ = self.clone();
        match &mut organ {
            Self::DampHeadwind{layer,..} | Self::MarginAssist{layer,..} | Self::ResidualRotation { layer, .. } => *layer = host,
            Self::PhaseCarrier { .. } if host != LayerIndex::new(0) => {
                return Err(V2CompilerError::WireIntegrity("a phase carrier is an L0 MLP producer".into()));
            }
            Self::PhaseCarrier { .. } => {}
            Self::PinIntent { clipboard } => {
                if host != clipboard.layer {
                    return Err(V2CompilerError::WireIntegrity("PinIntent calibration names its physical DeltaNet host".into()));
                }
            }
            Self::SubmergedPointer { window, .. } => *window = super::GqaWindow::new(host, window.target_gqa())?,
            Self::EpistemicStamp { bus, .. } | Self::EpistemicRead { bus, .. } => *bus = bus.with_upstream(host)?,
            Self::DeltaNetControl { window, .. } => *window = DeltaNetWindow::new(host, window.target_deltanet())?,
            Self::ReflexGateClamp { target, .. } => *target = DownstreamMlpTarget::new(host, target.target_mlp())?,
        }
        Ok(organ)
    }

    /// Geodesic chordal rotation angle $\theta \in (0, 1.40]$ of this organ leaf.
    #[inline]
    #[must_use]
    pub const fn angle(&self) -> Option<ChordalAngleRad> {
        match self {
            Self::MarginAssist { angle, .. }
            | Self::ResidualRotation { angle, .. }
            | Self::SubmergedPointer { angle, .. }
            | Self::EpistemicStamp { angle, .. }
            | Self::EpistemicRead { angle, .. }
            | Self::DeltaNetControl { angle, .. }
            | Self::ReflexGateClamp { angle, .. } => Some(*angle),
            Self::DampHeadwind { .. } | Self::PinIntent { .. } | Self::PhaseCarrier { .. } => None,
        }
    }

    /// Number of widened MLP channels required by this declaration.
    #[inline]
    #[must_use]
    pub const fn required_slot_span(&self) -> usize {
        match self.footprint() {
            SlotFootprint::WidenedPair => 2,
            SlotFootprint::PhaseCarrier { probes } => probes.saturating_mul(2),
            SlotFootprint::InPlaceNative | SlotFootprint::RecurrentClipboard => 0,
        }
    }

    pub const fn footprint(&self) -> SlotFootprint {
        match self {
            Self::DampHeadwind { .. } => SlotFootprint::InPlaceNative,
            Self::PinIntent { .. } => SlotFootprint::RecurrentClipboard,
            Self::PhaseCarrier { probe_count, .. } => SlotFootprint::PhaseCarrier { probes: *probe_count },
            _ => SlotFootprint::WidenedPair,
        }
    }

    /// Drive this [`Organ`] across a piecewise-linear OR-union of distinct unimodal [`Locus`]
    /// sub-cones (`2K` slots), failing closed on empty or duplicate [`Locus`] handles.
    pub fn try_driven_by_subcones(
        self,
        loci: impl IntoIterator<Item = Locus>,
    ) -> Result<crate::ir::Circuit, V2CompilerError> {
        crate::ir::Circuit::try_subcone_union(loci, self)
    }

    /// Infallible convenience wrapper around [`Self::try_driven_by_subcones`].
    #[must_use]
    pub fn driven_by_subcones(self, loci: impl IntoIterator<Item = Locus>) -> crate::ir::Circuit {
        crate::ir::Circuit::subcone_union(loci, self)
    }
}

/// Paired `(Mode, GrammarCartridgeSpec)` binding inside [`HostSpan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeGrammarBinding {
    pub mode: Mode,
    pub grammar: GrammarCartridgeSpec,
}

impl ModeGrammarBinding {
    #[must_use]
    pub const fn new(mode: Mode, grammar: GrammarCartridgeSpec) -> Self {
        Self { mode, grammar }
    }
}

/// Compositional mounting scope attached to a [`super::Circuit`] subtree via `.mounted_on(...)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSpan {
    pub mount: MountPolicy,
    /// Earlier-layer edits in these phases can change this receiver on its recorded token history.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub fit_history_banks: BTreeSet<CartridgeBank>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_grammar: Option<ModeGrammarBinding>,
}

impl Default for HostSpan {
    fn default() -> Self {
        Self::permanent_static()
    }
}

impl HostSpan {
    #[must_use]
    pub const fn permanent_static() -> Self {
        Self::new(MountPolicy::PermanentStatic)
    }

    #[must_use]
    pub const fn new(mount: MountPolicy) -> Self {
        Self {
            mount,
            fit_history_banks: BTreeSet::new(),
            mode_grammar: None,
        }
    }

    #[must_use]
    pub const fn dynamic_bank(bank: CartridgeBank) -> Self {
        Self::new(MountPolicy::DynamicBank(bank))
    }

    #[must_use]
    pub const fn orient_trunk() -> Self {
        Self::dynamic_bank(CartridgeBank::OrientTrunk)
    }

    #[must_use]
    pub const fn prefill_segment(segment: PrefillSegmentKind) -> Self {
        Self::dynamic_bank(CartridgeBank::PrefillSegment(segment))
    }

    #[must_use]
    pub const fn mode_plan(mode: Mode) -> Self {
        Self::dynamic_bank(CartridgeBank::ModePlan(mode))
    }

    #[must_use]
    pub const fn mode_payload(mode: Mode) -> Self {
        Self::dynamic_bank(CartridgeBank::ModePayload(mode))
    }

    /// Attach a **static embedded** [`GrammarCartridgeSpec`] (`SpanGrammarSource::StaticEmbeddedManifest`)
    /// directly into `WireCartridgeManifestJson::mode_grammars` for fixed-vocabulary standalone circuits.
    ///
    /// Note: schema-agnostic cartridges (such as `portia-sql` / `oracle-capture`) intentionally use
    /// [`portia_core::SpanGrammarSource::TurnStatefulAutomaton`] instead so one compiled weight
    /// manifest works across any database while `EpistemicSqlGrammarCartridge` specializes Lark per turn.
    #[must_use]
    pub fn with_mode_grammar(mut self, mode: Mode, grammar: GrammarCartridgeSpec) -> Self {
        self.mode_grammar = if grammar.is_constrained() {
            Some(ModeGrammarBinding { mode, grammar })
        } else {
            None
        };
        self
    }

    /// Return whether this [`HostSpan`] embeds a fixed grammar directly into `mode_grammars`
    /// ([`SpanGrammarSource::StaticEmbeddedManifest`]) or defers to a turn-time
    /// [`portia_core::PayloadGrammarAutomaton`] ([`SpanGrammarSource::TurnStatefulAutomaton`]).
    #[must_use]
    pub const fn grammar_source(&self) -> SpanGrammarSource {
        if self.mode_grammar.is_some() {
            SpanGrammarSource::StaticEmbeddedManifest
        } else {
            SpanGrammarSource::TurnStatefulAutomaton
        }
    }

    /// Project a dynamic-bank [`HostSpan`] onto its runtime [`portia_core::SpanCartridge`]
    /// (`None` on [`MountPolicy::PermanentStatic`], which is permanently welded rather than phase-switched).
    #[must_use]
    pub fn to_span_cartridge(&self) -> Option<portia_core::SpanCartridge> {
        match self.mount {
            MountPolicy::PermanentStatic => None,
            MountPolicy::DynamicBank(bank) => {
                let grammar = self
                    .mode_grammar
                    .as_ref()
                    .map_or(GrammarCartridgeSpec::Unconstrained, |mg| mg.grammar.clone());
                Some(portia_core::SpanCartridge::new(bank, grammar))
            }
        }
    }
}
