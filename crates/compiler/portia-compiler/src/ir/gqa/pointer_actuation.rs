//! Typed pointer actuation (`PointerActuation`) with compile-time distinct [`KeySpanLocus`] (`ir::pointer_actuation`).

use crate::error::V2CompilerError;
use crate::ir::gqa::{HeadPartition, NonEmptyHeads};
use crate::ir::handles::KeySpanLocus;
use serde::{Deserialize, Serialize};

/// Typed pointer actuation for [`crate::ir::Organ::SubmergedPointer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PointerActuation {
    /// Pure `W_Q` passthrough gaze steering across `symbolic_copy_heads`.
    GazePull {
        #[serde(alias = "copy_heads")]
        symbolic_copy_heads: NonEmptyHeads,
        passthrough_delta: Vec<f64>,
    },
    /// Pure `W_{Q,gate}` sigmoid head-gate opening on `boost_symbolic_copy_heads` and squelching on `squelch_broad_semantic_heads`.
    #[serde(alias = "GateAntiGlare")]
    FocusHeadGates {
        #[serde(alias = "boost_copy_heads")]
        boost_symbolic_copy_heads: Vec<usize>,
        #[serde(alias = "squelch_distractor_heads")]
        squelch_broad_semantic_heads: NonEmptyHeads,
    },
    /// Coupled `W_Q` gaze pull + `W_{Q,gate}` symbolic-copy boost / broad-semantic squelch.
    CoupledGazeAndGate {
        #[serde(alias = "copy_heads")]
        symbolic_copy_heads: NonEmptyHeads,
        #[serde(alias = "distractor_heads")]
        broad_semantic_heads: Vec<usize>,
        passthrough_delta: Vec<f64>,
        query_weight: f64,
        gate_weight: f64,
    },
    /// Contrastive natural-key query synthesis pulling `symbolic_copy_heads` toward `key_span` (`t_key < t_cursor`)
    /// per KV-head fiber in `[rotary_dim .. head_dim)` with zero embedded `StateMatrix` blobs in `Circuit`.
    AttendNaturalKeys {
        #[serde(alias = "copy_heads")]
        symbolic_copy_heads: NonEmptyHeads,
        key_span: KeySpanLocus,
    },
    /// Checkpoint-ranked NoPE copy/parrot head gate cloak (`sigma(W_{Q,gate}[h*] x) -> 0`).
    AutoCloakCopyHeads {
        max_heads: usize,
    },
}

impl PointerActuation {
    pub const DEFAULT_QUERY_WEIGHT: f64 = 0.65;
    pub const DEFAULT_GATE_WEIGHT: f64 = 0.35;

    pub fn coupled_default(
        heads: &HeadPartition,
        passthrough_delta: Vec<f64>,
    ) -> Result<Self, V2CompilerError> {
        let symbolic_copy_heads = NonEmptyHeads::try_new(heads.symbolic_copy().iter().copied())?;
        Ok(Self::CoupledGazeAndGate {
            symbolic_copy_heads,
            broad_semantic_heads: heads.broad_semantic().to_vec(),
            passthrough_delta,
            query_weight: Self::DEFAULT_QUERY_WEIGHT,
            gate_weight: Self::DEFAULT_GATE_WEIGHT,
        })
    }

    pub fn validate_for(
        &self,
        num_q_heads: usize,
        passthrough_dim: usize,
    ) -> Result<(), V2CompilerError> {
        match self {
            Self::GazePull {
                symbolic_copy_heads,
                passthrough_delta,
            } => {
                symbolic_copy_heads.validate_for(num_q_heads)?;
                if passthrough_delta.len() != passthrough_dim {
                    return Err(V2CompilerError::DimensionMismatch {
                        context: "PointerActuation::GazePull",
                        expected: passthrough_dim,
                        actual: passthrough_delta.len(),
                    });
                }
                Ok(())
            }
            Self::FocusHeadGates {
                boost_symbolic_copy_heads,
                squelch_broad_semantic_heads,
            } => {
                squelch_broad_semantic_heads.validate_for(num_q_heads)?;
                let _ = HeadPartition::new(
                    boost_symbolic_copy_heads.clone(),
                    squelch_broad_semantic_heads.as_slice().to_vec(),
                    num_q_heads,
                )?;
                Ok(())
            }
            Self::CoupledGazeAndGate {
                symbolic_copy_heads,
                broad_semantic_heads,
                passthrough_delta,
                query_weight,
                gate_weight,
            } => {
                symbolic_copy_heads.validate_for(num_q_heads)?;
                let _ = HeadPartition::new(
                    symbolic_copy_heads.as_slice().to_vec(),
                    broad_semantic_heads.clone(),
                    num_q_heads,
                )?;
                if passthrough_delta.len() != passthrough_dim {
                    return Err(V2CompilerError::DimensionMismatch {
                        context: "PointerActuation::CoupledGazeAndGate",
                        expected: passthrough_dim,
                        actual: passthrough_delta.len(),
                    });
                }
                if !query_weight.is_finite()
                    || !gate_weight.is_finite()
                    || (*query_weight <= 0.0 && *gate_weight <= 0.0)
                {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "PointerActuation::CoupledGazeAndGate",
                        reason: "query_weight and gate_weight must be finite with at least one > 0"
                            .to_string(),
                    });
                }
                Ok(())
            }
            Self::AttendNaturalKeys {
                symbolic_copy_heads,
                key_span: _,
            } => {
                symbolic_copy_heads.validate_for(num_q_heads)?;
                Ok(())
            }
            Self::AutoCloakCopyHeads { max_heads } => {
                if *max_heads == 0 || num_q_heads == 0 {
                    return Err(V2CompilerError::InvalidConfig {
                        context: "PointerActuation::AutoCloakCopyHeads",
                        reason: "max_heads and num_q_heads must be >= 1".to_string(),
                    });
                }
                Ok(())
            }
        }
    }
}
