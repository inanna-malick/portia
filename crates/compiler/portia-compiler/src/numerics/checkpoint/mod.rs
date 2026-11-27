//! Pure-Rust HuggingFace `.safetensors` checkpoint readers, Hub cache resolution,
//! streaming `W_U` randomized SVD, Qwen3 tool-token verification, & Qwen3 / Qwen3.5 weight-geometry extraction.

pub use portia_numerics::hf_cache;
pub mod io;
pub mod qwen_config;
pub mod qwen_geometry;
pub mod rows;
pub mod tool_tokens;
pub mod wu_svd;
