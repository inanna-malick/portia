//! Relational catalog and foreign-key metadata.

mod catalog;
mod foreign_key;
#[cfg(test)]
mod tests;

pub use catalog::*;
pub use foreign_key::*;
