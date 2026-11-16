//! Forensic context-window inspection (`session.inspect`), AoS span ledger (`SessionContextLedger`),
//! canonical `Qwen` scale geometry (`ModelScaleSpec`), and runtime cartridge manifest probes.

pub mod cartridge_probe;
mod forensics;
pub mod scale_profile;
pub mod span_ledger;

pub use cartridge_probe::{
    discover_candidate_cartridge_paths, CartridgeTopologyProbe, SlotSpanProbe,
};
pub use scale_profile::{
    compact_badge_from_family, resolve_qwen_scale_band, ModelScaleSpec, QwenScaleBand,
};
pub use span_ledger::{RecordedContextSpan, SessionContextLedger, SessionSpanKind};
