//! Shared structured tabular output for the relay and domain drivers.

mod result;
pub use result::*;

mod rule;
mod session;
pub use rule::{EpistemicRuleTag, SqlRuleModes};
pub use session::{InteractionChannel, SessionAccessMode, SqlDialectKind, SqlSessionSocket, UnknownCaller};

#[cfg(feature = "sql-parser")]
pub mod lexer;
