//! 2-slot `SO(d)` bilinear `SwiGLU` Stiefel pair compiler, separable fast-path, sibling sub-cone
//! partitioner, & branch polarity.

pub mod polarity;
pub(crate) mod separable;
pub(crate) mod sibling_subcones;
pub mod slot_ablation;
pub mod ternary;
