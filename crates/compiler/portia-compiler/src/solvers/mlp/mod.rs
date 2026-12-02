//! Sign-fixed contrastive `ReflexGateClamp` downstream `SwiGLU` solver & receipt audit.

pub use portia_arch::wire::audit::reflex as audit;
pub(crate) mod actuation;
pub mod control;
pub mod headwind;
pub mod margin;
