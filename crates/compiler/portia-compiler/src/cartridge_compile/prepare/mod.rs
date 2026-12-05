//! Input sidecar hydration, readout verification, and mount/slot parsing (`cartridge_compile::prepare`).

mod readouts;
pub(crate) mod sidecar_hydration;
pub mod slot_mount;

pub use sidecar_hydration::{compute_canonical_capture_sha256, hydrate_and_verify_sql_sidecar};
pub use slot_mount::{MountTarget, SlotRange, SlotSpan};
