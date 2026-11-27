//! Shared numerical primitives and compiler-specific checkpoint/evaluation adapters.

pub use portia_numerics::*;
pub mod checkpoint;
pub mod eval;
pub mod stratify;
pub use checkpoint::{io as safetensors_io, qwen_config};
pub use eval::deltanet as deltanet_eval;
