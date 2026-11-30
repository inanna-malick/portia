use anyhow::{Context, Result};
use serde::Serialize;
use std::io::Write;
use std::path::Path;

/// Atomically serialize `value` as pretty JSON into `dest_path` via `tempfile::NamedTempFile` +
/// `.persist(dest_path)` so crashed sweeps never leave truncated JSON reports.
pub fn write_json_atomic_persist<T: Serialize>(dest_path: &Path, value: &T) -> Result<()> {
    let mut rendered = serde_json::to_vec_pretty(value)?;
    rendered.push(b'\n');
    persist_bytes(dest_path, &rendered, None)
}

/// Publish exact JSON bytes while preserving the permissions of an existing destination.
pub fn write_json_bytes_atomic(dest_path: &Path, bytes: &[u8]) -> Result<()> {
    let permissions = match std::fs::metadata(dest_path) {
        Ok(metadata) => Some(metadata.permissions()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                Some(std::fs::Permissions::from_mode(0o644))
            }
            #[cfg(not(unix))]
            {
                None
            }
        }
        Err(error) => {
            return Err(error).with_context(|| format!("checking {}", dest_path.display()))
        }
    };
    persist_bytes(dest_path, bytes, permissions)
}

fn persist_bytes(
    dest_path: &Path,
    bytes: &[u8],
    permissions: Option<std::fs::Permissions>,
) -> Result<()> {
    let parent = dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create_dir_all({}) failed", parent.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("NamedTempFile::new_in({}) failed", parent.display()))?;
    if let Some(permissions) = permissions {
        tmp.as_file().set_permissions(permissions)?;
    }
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dest_path)
        .map_err(|e| anyhow::Error::new(e.error))
        .with_context(|| format!("atomic persist to {} failed", dest_path.display()))?;
    Ok(())
}
