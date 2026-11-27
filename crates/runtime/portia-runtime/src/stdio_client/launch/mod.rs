//! Default Python worker asset discovery, `.venv` `uv sync` bootstrap, and provenance-verified
//! worker launcher (`spawn_default`, `spawn_default_with_options`, `spawn_configured_worker`).

use super::http_client::{ConfiguredWorkerClient, HttpInklingWorkerClient};
use super::mount_state::{
    is_unpatched_base_or_stock_sentinel, resolve_effective_cartridge_request_spec,
    MountedCartridgeState,
};
use super::pipes::apply_runtime_ld_library_path;
use super::StdioQwenWorkerClient;
use crate::error::{Result, RuntimeError};
use portia_arch::model_identity::{
    default_cartridge_filename, is_inkling_model_identifier, normalize_model_identifier,
    resolve_model_family, ModelIdentityError, RuntimeProvenance, WorkerLaunchOptions,
};
use portia_arch::model_identity::{inspect_cartridge, InspectedCartridge};
use portia_core::{
    CartridgeBank, CartridgeRequestSpec, GrammarCartridgeSpec, Mode, ModelFamily,
    WorkerEndpointSpec,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(test)]
mod tests;

mod assets;
use assets::{
    build_worker_argv_with_resolved, candidate_asset_roots, ensure_pinned_worker_venv_if_needed,
    is_local_inkling_checkpoint_dir, normalize_launch_options_family,
    resolve_worker_cartridge_path_from_spec,
};
pub use assets::{
    resolve_default_cartridge_label, resolve_default_cartridge_label_for_model,
    resolve_default_worker_argv, resolve_default_worker_command,
    resolve_explicit_cartridge_against_roots,
};
mod cartridge;
use cartridge::resolve_and_inspect_worker_cartridge_with_roots;
pub use cartridge::{resolve_and_inspect_worker_cartridge, ResolvedWorkerCartridge};
mod connect;
pub use connect::{
    connect_configured_http_worker, connect_worker_from_specs, is_inkling_worker_model,
    spawn_configured_worker, spawn_configured_worker_any, spawn_configured_worker_with_resolved,
};
