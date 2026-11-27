use anyhow::{Context, Result};
use serde::Serialize;
use std::io::Write;
use std::path::Path;

/// Atomically serialize `value` as pretty JSON into `dest_path` via `tempfile::NamedTempFile` +
/// `.persist(dest_path)` so crashed sweeps never leave truncated JSON reports.
pub fn write_json_atomic_persist<T: Serialize>(dest_path: &Path, value: &T) -> Result<()> {
    let parent = dest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create_dir_all({}) failed", parent.display()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("NamedTempFile::new_in({}) failed", parent.display()))?;
    let mut rendered = serde_json::to_string_pretty(value)?;
    rendered.push('\n');
    tmp.write_all(rendered.as_bytes())?;
    tmp.as_file().sync_all()?;
    tmp.persist(dest_path)
        .map_err(|e| anyhow::Error::new(e.error))
        .with_context(|| format!("atomic persist to {} failed", dest_path.display()))?;
    Ok(())
}
