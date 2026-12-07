//! Diagonal `(Space x Time)` Synapse IR & Bijective `16`-Bit `NoPE` Relational Tag (`ir::synapse`).
//!
//! Unifies vertical same-span (`src_layer < dst_layer`) and causal cross-span (`src_span < dst_span`,
//! `src_layer <= dst_layer`) residual steering, cross-span `SilentCarrierBallast` DeltaNet latches,
//! and `16`-bit `<table_hash_8b, col_type_4b, pk_fk_role_4b>` `NoPE [64..256) ∩ ker(W_V ∪ W_U)` QK
//! tags with `|Type| == |ValidStates|` and zero wildcard match arms.

use crate::discovery::gqa_bus::nope16::NoPe16Codebook;
use crate::error::V2CompilerError;
use crate::ir::gqa::{GqaWindow, NonEmptyHeads, PointerActuation};
use crate::ir::handles::Locus;
use crate::ir::organ::{DeltaNetActuation, DeltaNetWindow, HostSpan, Organ};
use crate::ir::{Circuit, WireLeaf};
use crate::numerics::sod::ChordalAngleRad;
use crate::numerics::{dot_f64, l2_norm, normalize_unit_vec};
use crate::solvers::deltanet::ballast_ram::{
    mixed_query_bf16, normalize_silu_key_bf16, slot_pre_silu_key, BallastDataSlot,
    BallastWriteKind, SilentCarrierBallast, BALLAST_CARRIER_DIM, BALLAST_HEAD_DIM,
};
use half::bf16;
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
                if src_span == dst_span {
                    if src_layer >= dst_layer {
                        return Err(V2CompilerError::NonCausalLayerHop {
                            rule: "DiagonalSynapse::VerticalResidual".into(),
                            upstream: src_layer.get(),
                            downstream: dst_layer.get(),
                        });
                    }
                } else {
                    if src_span.temporal_rank() >= dst_span.temporal_rank() {
                        return Err(V2CompilerError::InvalidConfig {
                            context: "DiagonalSynapse::VerticalResidual",
                            reason: "cross-span VerticalResidual requires strictly causal src_span < dst_span"
                                .into(),
                        });
                    }
                    if src_layer > dst_layer {
                        return Err(V2CompilerError::NonCausalLayerHop {
                            rule: "DiagonalSynapse::VerticalResidual".into(),
                            upstream: src_layer.get(),
                            downstream: dst_layer.get(),
                        });
                    }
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

    fn dst_host_span(&self) -> HostSpan {
        let mut span = self.dst_span.host_span();
        if self.src_span != self.dst_span {
            span.fit_history_banks.insert(self.src_span.to_cartridge_bank());
        }
        span
    }

    /// Lower this [`DiagonalSynapse`] into a validated [`LoweredSynapsePlan`] consuming its concrete
    /// transport geometry (`depth_gain`, `BallastSlotPlan` + [`SilentCarrierBallast`], or
    /// `NoPeTag16` + [`NoPe16Codebook`]) with zero discarded parameters.
    pub fn lower(
        &self,
        input: SynapseLoweringInput<'_>,
        name_prefix: &str,
    ) -> Result<LoweredSynapsePlan, V2CompilerError> {
        match (&self.transport, input) {
            (
                SynapseTransport::VerticalResidual { depth_gain },
                SynapseLoweringInput::VerticalResidual {
                    src_locus,
                    dst_locus,
                    src_dir,
                    dst_dir,
                },
            ) => {
                let dst_angle = ChordalAngleRad::try_new(
                    (self.angle.radians() * f64::from(*depth_gain))
                        .clamp(1e-4, ChordalAngleRad::SAFE_GEODESIC_MAX_RAD),
                )?;
                let up = Circuit::Wire(Box::new(
                    WireLeaf::new(
                        src_locus.into(),
                        Organ::ResidualRotation {
                            layer: self.src_layer,
                            target_dir: src_dir,
                            angle: self.angle,
                        },
                    )
                    .with_name(format!("{name_prefix}_src")),
                ));
                let down = Circuit::Wire(Box::new(
                    WireLeaf::new(
                        dst_locus.into(),
                        Organ::ResidualRotation {
                            layer: self.dst_layer,
                            target_dir: dst_dir,
                            angle: dst_angle,
                        },
                    )
                    .with_name(format!("{name_prefix}_dst")),
                ));
                let circuit = if self.src_span == self.dst_span {
                    (up >> down).mounted_on(self.src_span.host_span())
                } else {
                    up.mounted_on(self.src_span.host_span()) & down.mounted_on(self.dst_host_span())
                };
                Ok(LoweredSynapsePlan::VerticalResidual {
                    circuit,
                    dst_angle,
                })
            }
            (
                SynapseTransport::BallastLatch { slot_plan },
                SynapseLoweringInput::BallastLatch {
                    write_locus,
                    read_locus,
                    ballast,
                },
            ) => {
                slot_plan.validate()?;
                let payload = slot_plan.write_kind.to_payload_vec()?;
                let mut head_write_value = [0.0_f64; BALLAST_HEAD_DIM];
                head_write_value[BALLAST_CARRIER_DIM..].copy_from_slice(&payload);
                let normalized_write_key_bf16 =
                    normalize_silu_key_bf16(&slot_pre_silu_key(slot_plan.slot));
                let phi = f64::from(slot_plan.query_mix_phi_rad);
                let mixed_query_key_bf16 = mixed_query_bf16(slot_plan.slot, phi);

                let y_payload = ballast.analytical_payload_response(phi, &payload);
                let mut y_head = [0.0_f64; BALLAST_HEAD_DIM];
                y_head[BALLAST_CARRIER_DIM..].copy_from_slice(&y_payload);
                let raw_readout: Vec<f64> = (0..ballast.w_out.nrows())
                    .map(|r| dot_f64(ballast.w_out.row(r), &y_head))
                    .collect();
                let analytical_readout_dir = normalize_unit_vec(&raw_readout).ok_or_else(|| {
                    V2CompilerError::DegenerateProjectedTarget {
                        rule: format!("{name_prefix}_ballast_readout"),
                        norm: l2_norm(&raw_readout),
                    }
                })?;

                let write = Circuit::Wire(Box::new(
                    WireLeaf::new(
                        write_locus.into(),
                        Organ::DeltaNetControl {
                            window: slot_plan.window,
                            actuation: DeltaNetActuation::DecayScrub {
                                flush_heads: Vec::new(),
                                lock_heads: vec![slot_plan.head],
                            },
                            angle: self.angle,
                        },
                    )
                    .with_name(format!("{name_prefix}_ballast_lock")),
                ))
                .mounted_on(self.src_span.host_span());

                let read_organ = if self.dst_layer == slot_plan.window.upstream_mlp() {
                    Organ::DeltaNetControl {
                        window: slot_plan.window,
                        actuation: DeltaNetActuation::WriteShield {
                            shield_heads: vec![slot_plan.head],
                        },
                        angle: self.angle,
                    }
                } else {
                    Organ::ResidualRotation {
                        layer: self.dst_layer,
                        target_dir: analytical_readout_dir.clone(),
                        angle: self.angle,
                    }
                };
                let read = Circuit::Wire(Box::new(
                    WireLeaf::new(read_locus.into(), read_organ)
                        .with_name(format!("{name_prefix}_ballast_read")),
                ))
                .mounted_on(self.dst_host_span());

                Ok(LoweredSynapsePlan::BallastLatch {
                    circuit: write & read,
                    latch: Box::new(LoweredBallastLatch {
                        window: slot_plan.window,
                        head: slot_plan.head,
                        slot: slot_plan.slot,
                        active_pins: slot_plan.slot.pins(),
                        normalized_write_key_bf16,
                        mixed_query_key_bf16,
                        head_write_value,
                        analytical_readout_dir,
                    }),
                })
            }
            (
                SynapseTransport::AssociativeNoPE16 {
                    tag_bits,
                    window,
                    copy_heads,
                },
                SynapseLoweringInput::AssociativeNoPE16 {
                    stamp_locus,
                    query_locus,
                    codebook,
                    downstream_effector,
                },
            ) => {
                if codebook.gqa_layer != window.target_gqa().get() {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "DiagonalSynapse::lower(AssociativeNoPE16)",
                        reason: format!(
                            "codebook gqa_layer ({}) != synapse window.target_gqa ({})",
                            codebook.gqa_layer,
                            window.target_gqa().get()
                        ),
                    });
                }
                let key_stamp_dir = codebook.encode_key_stamp(*tag_bits)?;
                let query_selector_dir = codebook.encode_query_selector(*tag_bits)?;
                let passthrough_delta = codebook.encode_passthrough_delta(*tag_bits)?;

                let stamp = Circuit::Wire(Box::new(
                    WireLeaf::new(
                        stamp_locus.into(),
                        Organ::ResidualRotation {
                            layer: self.src_layer,
                            target_dir: key_stamp_dir.clone(),
                            angle: self.angle,
                        },
                    )
                    .with_name(format!("{name_prefix}_key_stamp")),
                ))
                .mounted_on(self.src_span.host_span());

                let pointer = Circuit::Wire(Box::new(
                    WireLeaf::new(
                        query_locus.into(),
                        Organ::SubmergedPointer {
                            window: *window,
                            actuation: PointerActuation::GazePull {
                                symbolic_copy_heads: copy_heads.clone(),
                                passthrough_delta: passthrough_delta.clone(),
                            },
                            angle: self.angle,
                        },
                    )
                    .with_name(format!("{name_prefix}_query_pointer")),
                ));

                let read_branch = if self.dst_layer == window.upstream_mlp() {
                    if downstream_effector.is_some() {
                        return Err(V2CompilerError::InvalidConfig {
                            context: "DiagonalSynapse::lower(AssociativeNoPE16)",
                            reason: "downstream_effector requires dst_layer > window.upstream_mlp()"
                                .into(),
                        });
                    }
                    pointer.mounted_on(self.dst_host_span())
                } else {
                    let Some((eff_locus, eff_dir)) = downstream_effector else {
                        return Err(V2CompilerError::InvalidConfig {
                            context: "DiagonalSynapse::lower(AssociativeNoPE16)",
                            reason: format!(
                                "dst_layer ({}) > window.upstream_mlp ({}) requires downstream_effector",
                                self.dst_layer.get(),
                                window.upstream_mlp().get()
                            ),
                        });
                    };
                    let eff = Circuit::Wire(Box::new(
                        WireLeaf::new(
                            eff_locus.into(),
                            Organ::ResidualRotation {
                                layer: self.dst_layer,
                                target_dir: eff_dir,
                                angle: self.angle,
                            },
                        )
                        .with_name(format!("{name_prefix}_dst_effector")),
                    ));
                    (pointer >> eff).mounted_on(self.dst_host_span())
                };

                Ok(LoweredSynapsePlan::AssociativeNoPE16 {
                    circuit: stamp & read_branch,
                    route: Box::new(LoweredNoPe16Route {
                        tag_bits: *tag_bits,
                        window: *window,
                        copy_heads: copy_heads.clone(),
                        key_stamp_dir,
                        query_selector_dir,
                        passthrough_delta,
                    }),
                })
            }
            (
                SynapseTransport::VerticalResidual { .. },
                SynapseLoweringInput::BallastLatch { .. }
                | SynapseLoweringInput::AssociativeNoPE16 { .. },
            )
            | (
                SynapseTransport::BallastLatch { .. },
                SynapseLoweringInput::VerticalResidual { .. }
                | SynapseLoweringInput::AssociativeNoPE16 { .. },
            )
            | (
                SynapseTransport::AssociativeNoPE16 { .. },
                SynapseLoweringInput::VerticalResidual { .. }
                | SynapseLoweringInput::BallastLatch { .. },
            ) => Err(V2CompilerError::InvalidConfig {
                context: "DiagonalSynapse::lower",
                reason: "SynapseLoweringInput variant does not match DiagonalSynapse transport"
                    .into(),
            }),
        }
    }
}

/// Transport-matched lowering witness for [`DiagonalSynapse::lower`].
pub enum SynapseLoweringInput<'a> {
    VerticalResidual {
        src_locus: Locus,
        dst_locus: Locus,
        src_dir: Vec<f64>,
        dst_dir: Vec<f64>,
    },
    BallastLatch {
        write_locus: Locus,
        read_locus: Locus,
        ballast: &'a SilentCarrierBallast,
    },
    AssociativeNoPE16 {
        stamp_locus: Locus,
        query_locus: Locus,
        codebook: &'a NoPe16Codebook,
        downstream_effector: Option<(Locus, Vec<f64>)>,
    },
}

/// Lowered `SilentCarrierBallast` recurrent register plan emitted by [`SynapseTransport::BallastLatch`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredBallastLatch {
    pub window: DeltaNetWindow,
    pub head: usize,
    pub slot: BallastDataSlot,
    pub active_pins: [usize; 2],
    pub normalized_write_key_bf16: [bf16; BALLAST_HEAD_DIM],
    pub mixed_query_key_bf16: [bf16; BALLAST_HEAD_DIM],
    pub head_write_value: [f64; BALLAST_HEAD_DIM],
    pub analytical_readout_dir: Vec<f64>,
}

/// Lowered `16`-bit `NoPE` associative route emitted by [`SynapseTransport::AssociativeNoPE16`].
#[derive(Debug, Clone, PartialEq)]
pub struct LoweredNoPe16Route {
    pub tag_bits: NoPeTag16,
    pub window: GqaWindow,
    pub copy_heads: NonEmptyHeads,
    pub key_stamp_dir: Vec<f64>,
    pub query_selector_dir: Vec<f64>,
    pub passthrough_delta: Vec<f64>,
}

/// Typed lowering output of [`DiagonalSynapse::lower`].
#[derive(Debug, Clone, PartialEq)]
pub enum LoweredSynapsePlan {
    VerticalResidual {
        circuit: Circuit,
        dst_angle: ChordalAngleRad,
    },
    BallastLatch {
        circuit: Circuit,
        latch: Box<LoweredBallastLatch>,
    },
    AssociativeNoPE16 {
        circuit: Circuit,
        route: Box<LoweredNoPe16Route>,
    },
}

impl LoweredSynapsePlan {
    #[must_use]
    pub const fn circuit(&self) -> &Circuit {
        match self {
            Self::VerticalResidual { circuit, .. }
            | Self::BallastLatch { circuit, .. }
            | Self::AssociativeNoPE16 { circuit, .. } => circuit,
        }
    }

    #[must_use]
    pub fn into_circuit(self) -> Circuit {
        match self {
            Self::VerticalResidual { circuit, .. }
            | Self::BallastLatch { circuit, .. }
            | Self::AssociativeNoPE16 { circuit, .. } => circuit,
        }
    }
}
