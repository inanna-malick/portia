//! Shared structured tabular output for the relay and domain drivers.

mod result;
pub use result::*;

mod affordance;
mod mode;
mod rule;
mod session;
pub use affordance::{ModeAffordanceSpec, SessionAffordanceTemplate};
pub use mode::{Mode, RouteTag, RouterSlotPair};
pub use rule::{EpistemicRuleTag, SqlRuleModes};
pub use session::{
    InteractionChannel, InvalidIsoDate, IsoDate, SessionAccessMode, SqlDialectKind,
    SqlSessionSocket, UnknownCaller,
};

#[cfg(feature = "sql-parser")]
pub mod lexer;
