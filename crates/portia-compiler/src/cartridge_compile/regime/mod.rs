//! Input sidecar hydration, schema column bindings, & `RegimeExpr` obligation specialization
//! (`cartridge_compile::regime`).

pub(crate) mod derive_bindings;
pub(crate) mod obligations;
pub mod schema_bindings;
pub(crate) mod sidecar_hydration;
pub mod slot_mount;
pub mod sources;

pub(crate) use obligations::{prepare_compile_inputs, PreparedCompileSpec};
pub use schema_bindings::SchemaColumnBindings;
pub use sidecar_hydration::compute_canonical_capture_sha256;
pub use slot_mount::{MountTarget, SlotRange, SlotSpan};
pub use sources::ObligationSource;
