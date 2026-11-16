//! 2-slot `SO(d)` bilinear `SwiGLU` Stiefel pair compiler, separable fast-path, & branch polarity.

pub mod polarity;
pub(crate) mod separable;
pub mod ternary;
