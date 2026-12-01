//! Input sidecar hydration, mount/slot parsing, & mutability-scoped obligation preparation
//! (`cartridge_compile::prepare`).

pub(crate) mod obligations;
mod readouts;
pub(crate) mod sidecar_hydration;
pub mod slot_mount;
pub mod sources;

pub(crate) use obligations::{prepare_compile_inputs, PreparedCompileSpec};
pub use sidecar_hydration::{compute_canonical_capture_sha256, hydrate_and_verify_sql_sidecar};
pub use slot_mount::{MountTarget, SlotRange, SlotSpan};
pub use sources::ObligationSource;
