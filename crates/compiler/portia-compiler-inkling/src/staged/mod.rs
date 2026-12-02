//! Causal mounted-prefix fitting for the 48-visit Inkling model.
mod capture;
#[cfg(test)]
mod sealed_tests;
mod selection;
#[cfg(test)]
mod tests;
mod traversal;
pub use capture::*;
pub use selection::*;
pub use traversal::*;

use crate::InklingCompilerError;
fn invalid(reason: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::InvalidSpec {
        context: "Inkling stage traversal",
        reason: reason.into(),
    }
}
fn digest(value: &impl serde::Serialize) -> Result<String, InklingCompilerError> {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(value).map_err(|e| invalid(e.to_string()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}
