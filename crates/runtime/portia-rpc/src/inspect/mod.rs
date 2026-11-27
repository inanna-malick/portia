//! Forensic context-window inspection (`session.inspect`), AoS span ledger (`SessionContextLedger`),
//! shared `CartridgeBank` epoch coalescer (`epochs`), `Qwen3.5` & `Inkling2Loop` architecture scale
//! geometry (`ModelScaleSpec`), and runtime layer/site cartridge manifest probes.

pub mod cartridge_probe;
pub mod epochs;
mod forensics;
pub mod scale_profile;
pub mod span_ledger;

pub use cartridge_probe::{
    discover_candidate_cartridge_paths, CartridgeTopologyProbe, SlotSpanProbe,
};
pub use epochs::{
    coalesce_span_epochs, describe_coalesced_epoch_summary, describe_epoch_mount_trigger,
    CoalescedCartridgeEpoch, EpochCoalesceableSpan, EpochSpanOrigin,
};
pub use scale_profile::{
    compact_badge_from_family, resolve_qwen_scale_band, ArchitectureProfileKind, ModelScaleSpec,
    QwenScaleBand,
};
pub use span_ledger::{RecordedContextSpan, SessionContextLedger, SessionSpanKind};
