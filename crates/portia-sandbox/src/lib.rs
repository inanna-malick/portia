//! Transactional workspaces and guest execution, independent of agent policy.
#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod error;
pub mod sandbox;
pub mod types;

pub use error::{ActorIdError, GuestToolError, RelPathError, SandboxError};
pub use portia_core::{ExportedWorkspacePatch, GitCommitSha, JjOpId, PatchExportOrigin};
pub use sandbox::*;
pub use types::*;
