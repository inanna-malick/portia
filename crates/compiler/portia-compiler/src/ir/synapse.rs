//! Diagonal `(Space x Time)` Synapse IR & Bijective `16`-Bit `NoPE` Relational Tag (`ir::synapse`).
//!
//! Unifies vertical same-span residual steering, cross-span `SilentCarrierBallast` DeltaNet latches,
//! and `16`-bit `<table_hash_8b, col_type_4b, pk_fk_role_4b>` `NoPE [64..256) ∩ ker(W_V ∪ W_U)` QK
//! tags with `|Type| == |ValidStates|` and zero wildcard match arms.

use crate::error::V2CompilerError;
use crate::ir::gqa::{GqaWindow, NonEmptyHeads};
use crate::ir::handles::Locus;
use crate::ir::organ::{DeltaNetWindow, HostSpan, Organ};
use crate::ir::{Circuit, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use crate::solvers::deltanet::ballast_ram::{BallastDataSlot, BallastWriteKind};
use portia_core::{CartridgeBank, LayerIndex, Mode, PrefillSegmentKind};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Closed `4`-bit relational column type (`0..=15`, exact bijection with a nibble).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SqlColType4b {
    Integer = 0,
    Real = 1,
    Text = 2,
    Boolean = 3,
    Timestamp = 4,
    Json = 5,
    Blob = 6,
    Decimal = 7,
    Uuid = 8,
    Date = 9,
    Time = 10,
    Interval = 11,
    EnumLabel = 12,
    Array = 13,
    Composite = 14,
    Opaque = 15,
}

impl SqlColType4b {
    #[must_use]
    pub const fn as_nibble(self) -> u8 { self as u8 }

    #[must_use]
    pub const fn from_nibble(nibble: u8) -> Self {
        match nibble & 0x0F {
            0 => Self::Integer,
            1 => Self::Real,
            2 => Self::Text,
            3 => Self::Boolean,
            4 => Self::Timestamp,
            5 => Self::Json,
            6 => Self::Blob,
            7 => Self::Decimal,
            8 => Self::Uuid,
            9 => Self::Date,
            10 => Self::Time,
            11 => Self::Interval,
            12 => Self::EnumLabel,
            13 => Self::Array,
            14 => Self::Composite,
            15 => Self::Opaque,
            16..=u8::MAX => unreachable!(),
        }
    }
}

/// Closed `4`-bit primary/foreign-key & relational column role (`0..=15`, exact nibble bijection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PkFkRole4b {
    OrdinaryAttribute = 0,
    PrimaryKey = 1,
    ForeignKey = 2,
    PrimaryAndForeignKey = 3,
    UniqueKey = 4,
    CompositePrimaryMember = 5,
    CompositeForeignMember = 6,
    SelfReferentialForeign = 7,
    NaturalLookupKey = 8,
    StatusDiscriminator = 9,
    AuditTimestamp = 10,
    MeasureOperand = 11,
    TenantScopeKey = 12,
    SoftDeleteFlag = 13,
    VersionEpoch = 14,
    GeneratedComputed = 15,
}

impl PkFkRole4b {
    #[must_use]
    pub const fn as_nibble(self) -> u8 { self as u8 }

    #[must_use]
    pub const fn from_nibble(nibble: u8) -> Self {
        match nibble & 0x0F {
            0 => Self::OrdinaryAttribute,
            1 => Self::PrimaryKey,
            2 => Self::ForeignKey,
            3 => Self::PrimaryAndForeignKey,
            4 => Self::UniqueKey,
            5 => Self::CompositePrimaryMember,
            6 => Self::CompositeForeignMember,
            7 => Self::SelfReferentialForeign,
            8 => Self::NaturalLookupKey,
            9 => Self::StatusDiscriminator,
            10 => Self::AuditTimestamp,
            11 => Self::MeasureOperand,
            12 => Self::TenantScopeKey,
            13 => Self::SoftDeleteFlag,
            14 => Self::VersionEpoch,
            15 => Self::GeneratedComputed,
            16..=u8::MAX => unreachable!(),
        }
    }
}

/// Bijective `16`-bit `<table_hash_8b, col_type_4b, pk_fk_role_4b>` associative `NoPE` tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NoPeTag16 {
    pub table_hash_8b: u8,
    pub col_type_4b: SqlColType4b,
    pub pk_fk_role_4b: PkFkRole4b,
}

impl NoPeTag16 {
    #[must_use]
    pub const fn new(table_hash_8b: u8, col_type_4b: SqlColType4b, pk_fk_role_4b: PkFkRole4b) -> Self {
        Self { table_hash_8b, col_type_4b, pk_fk_role_4b }
    }

    #[must_use]
    pub fn from_schema_column(table_name: &str, col_type_4b: SqlColType4b, pk_fk_role_4b: PkFkRole4b) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"portia_nope16_table_v1:");
        hasher.update(table_name.trim().to_ascii_lowercase().as_bytes());
        let digest = hasher.finalize();
        Self { table_hash_8b: digest[0], col_type_4b, pk_fk_role_4b }
    }

    #[must_use]
    pub const fn pack_u16(self) -> u16 {
        ((self.table_hash_8b as u16) << 8)
            | ((self.col_type_4b.as_nibble() as u16) << 4)
            | (self.pk_fk_role_4b.as_nibble() as u16)
    }

    #[must_use]
    pub const fn unpack_u16(bits: u16) -> Self {
        let table_hash_8b = (bits >> 8) as u8;
        let col_type_4b = SqlColType4b::from_nibble(((bits >> 4) & 0x0F) as u8);
        let pk_fk_role_4b = PkFkRole4b::from_nibble((bits & 0x0F) as u8);
        Self { table_hash_8b, col_type_4b, pk_fk_role_4b }
    }

    /// Bipolar `{-1.0, +1.0}` sign of bit `bit_idx in 0..16`.
    #[must_use]
    pub const fn bit_sign(self, bit_idx: usize) -> f64 {
        if ((self.pack_u16() >> bit_idx) & 1) == 1 { 1.0 } else { -1.0 }
    }

    #[must_use]
    pub const fn hamming_distance(self, other: Self) -> u32 {
        (self.pack_u16() ^ other.pack_u16()).count_ones()
    }
}

/// Ordered causal protocol phase coordinate on the OODA turn timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SynapsePhaseCoord {
    PrefillSchema,
    PrefillUser,
    PrefillToolObs,
    ThinkingStance,
    OrientTrunk,
    ModePlan(Mode),
    ModePayload(Mode),
}

impl SynapsePhaseCoord {
    #[must_use]
    pub const fn temporal_rank(self) -> u8 {
        match self {
            Self::PrefillSchema => 0,
            Self::PrefillUser => 1,
            Self::PrefillToolObs => 2,
            Self::ThinkingStance => 3,
            Self::OrientTrunk => 4,
            Self::ModePlan(_) => 5,
            Self::ModePayload(_) => 6,
        }
    }

    #[must_use]
    pub const fn to_cartridge_bank(self) -> CartridgeBank {
        match self {
            Self::PrefillSchema => CartridgeBank::PrefillSegment(PrefillSegmentKind::Schema),
            Self::PrefillUser => CartridgeBank::PrefillSegment(PrefillSegmentKind::User),
            Self::PrefillToolObs => CartridgeBank::PrefillSegment(PrefillSegmentKind::ToolObs),
            Self::ThinkingStance => CartridgeBank::ThinkingStance,
            Self::OrientTrunk => CartridgeBank::OrientTrunk,
            Self::ModePlan(mode) => CartridgeBank::ModePlan(mode),
            Self::ModePayload(mode) => CartridgeBank::ModePayload(mode),
        }
    }

    #[must_use]
    pub fn host_span(self) -> HostSpan { HostSpan::dynamic_bank(self.to_cartridge_bank()) }
}

/// Validated `SilentCarrierBallast` recurrent latch plan for [`SynapseTransport::BallastLatch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BallastSlotPlan {
    pub window: DeltaNetWindow,
    pub head: usize,
    pub slot: BallastDataSlot,
    pub query_mix_phi_rad: f32,
    pub write_kind: BallastWriteKind,
}

impl BallastSlotPlan {
    pub fn validate(&self) -> Result<(), V2CompilerError> {
        let phi = f64::from(self.query_mix_phi_rad);
        if !phi.is_finite() || phi <= 0.0 || phi >= std::f64::consts::FRAC_PI_2 {
            return Err(V2CompilerError::InvalidConfig {
                context: "BallastSlotPlan::validate",
                reason: format!("query_mix_phi_rad ({phi}) must lie in (0, pi/2)"),
            });
        }
        let _ = self.write_kind.to_payload_vec()?;
        Ok(())
    }
}

/// Closed transport mechanism across the `(Layer x Span)` causal grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SynapseTransport {
    VerticalResidual {
        depth_gain: f32,
    },
    BallastLatch {
        slot_plan: BallastSlotPlan,
    },
    AssociativeNoPE16 {
        tag_bits: NoPeTag16,
        window: GqaWindow,
        copy_heads: NonEmptyHeads,
    },
}

/// Validated `(Space x Time)` causal synapse connecting `(src_layer, src_span) -> (dst_layer, dst_span)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagonalSynapse {
    src_layer: LayerIndex,
    src_span: SynapsePhaseCoord,
    dst_layer: LayerIndex,
    dst_span: SynapsePhaseCoord,
    transport: SynapseTransport,
    angle: ChordalAngleRad,
}

impl DiagonalSynapse {
    pub fn try_new(
        src_layer: LayerIndex,
        src_span: SynapsePhaseCoord,
        dst_layer: LayerIndex,
        dst_span: SynapsePhaseCoord,
        transport: SynapseTransport,
        angle: ChordalAngleRad,
    ) -> Result<Self, V2CompilerError> {
        match &transport {
            SynapseTransport::VerticalResidual { depth_gain } => {
                if !depth_gain.is_finite() || *depth_gain <= 0.0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "DiagonalSynapse::VerticalResidual",
                        reason: "depth_gain must be finite and > 0".into(),
                    });
                }
                if src_span != dst_span || src_layer >= dst_layer {
                    return Err(V2CompilerError::NonCausalLayerHop {
                        rule: "DiagonalSynapse::VerticalResidual".into(),
                        upstream: src_layer.get(),
                        downstream: dst_layer.get(),
                    });
                }
            }
            SynapseTransport::BallastLatch { slot_plan } => {
                slot_plan.validate()?;
                if src_layer != slot_plan.window.upstream_mlp() {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "DiagonalSynapse::BallastLatch",
                        reason: "src_layer must match slot_plan.window.upstream_mlp()".into(),
                    });
                }
                if src_span.temporal_rank() >= dst_span.temporal_rank() {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "DiagonalSynapse::BallastLatch",
                        reason: "BallastLatch requires strictly causal src_span < dst_span".into(),
                    });
                }
            }
            SynapseTransport::AssociativeNoPE16 { window, .. } => {
                if src_layer != window.upstream_mlp() || dst_layer < window.upstream_mlp() {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "DiagonalSynapse::AssociativeNoPE16",
                        reason: "AssociativeNoPE16 requires src_layer == window.upstream_mlp() <= dst_layer".into(),
                    });
                }
                if src_span.temporal_rank() >= dst_span.temporal_rank() {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "DiagonalSynapse::AssociativeNoPE16",
                        reason: "AssociativeNoPE16 requires strictly causal src_span < dst_span".into(),
                    });
                }
            }
        }
        Ok(Self { src_layer, src_span, dst_layer, dst_span, transport, angle })
    }

    #[must_use]
    pub const fn src_layer(&self) -> LayerIndex { self.src_layer }
    #[must_use]
    pub const fn src_span(&self) -> SynapsePhaseCoord { self.src_span }
    #[must_use]
    pub const fn dst_layer(&self) -> LayerIndex { self.dst_layer }
    #[must_use]
    pub const fn dst_span(&self) -> SynapsePhaseCoord { self.dst_span }
    #[must_use]
    pub const fn transport(&self) -> &SynapseTransport { &self.transport }
    #[must_use]
    pub const fn angle(&self) -> ChordalAngleRad { self.angle }

    /// Lower a `VerticalResidual` or pre-encoded `AssociativeNoPE16` `(stamp, query)` pair to `Circuit`.
    pub fn lower_pair_to_circuit(
        &self,
        src_locus: Locus,
        dst_locus: Locus,
        src_dir: Vec<f64>,
        dst_dir: Vec<f64>,
        name_prefix: &str,
    ) -> Result<Circuit, V2CompilerError> {
        match &self.transport {
            SynapseTransport::VerticalResidual { depth_gain } => {
                let dst_angle = ChordalAngleRad::try_new((self.angle.radians() * f64::from(*depth_gain)).clamp(1e-4, ChordalAngleRad::SAFE_GEODESIC_MAX_RAD))?;
                let up = Circuit::Wire(Box::new(WireLeaf::new(
                    src_locus.into(),
                    Organ::ResidualRotation { layer: self.src_layer, target_dir: src_dir, angle: self.angle },
                ).with_name(format!("{name_prefix}_src"))));
                let down = Circuit::Wire(Box::new(WireLeaf::new(
                    dst_locus.into(),
                    Organ::ResidualRotation { layer: self.dst_layer, target_dir: dst_dir, angle: dst_angle },
                ).with_name(format!("{name_prefix}_dst"))));
                Ok((up >> down).mounted_on(self.src_span.host_span()))
            }
            SynapseTransport::BallastLatch { .. } | SynapseTransport::AssociativeNoPE16 { .. } => {
                let write = Circuit::Wire(Box::new(WireLeaf::new(
                    src_locus.into(),
                    Organ::ResidualRotation { layer: self.src_layer, target_dir: src_dir, angle: self.angle },
                ).with_name(format!("{name_prefix}_write")))).mounted_on(self.src_span.host_span());
                let read = Circuit::Wire(Box::new(WireLeaf::new(
                    dst_locus.into(),
                    Organ::ResidualRotation { layer: self.dst_layer, target_dir: dst_dir, angle: self.angle },
                ).with_name(format!("{name_prefix}_read")))).mounted_on(self.dst_span.host_span());
                Ok(write & read)
            }
        }
    }
}
