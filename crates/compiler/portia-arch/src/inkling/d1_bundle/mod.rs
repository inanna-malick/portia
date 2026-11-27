//! D1 state slabs and their shared append/publication lock.

pub mod lock;
pub mod hydrated;
pub mod states_io;
pub use lock::acquire_d1_bundle_lock;
use super::InklingCompilerError;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
static TMP_SEQ_COUNTER: AtomicU64 = AtomicU64::new(0);
pub const D1_BUNDLE_SCHEMA_VERSION: &str = "portia-exo-bundle-v2.3";

pub fn bundle_io_err(path: &Path, detail: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::SkeletonIo {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

pub fn sibling_tmp_path(dest: &Path) -> PathBuf {
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("bundle.artifact");
    let seq = TMP_SEQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tid = format!("{:?}", std::thread::current().id());
    let tid_digits: String = tid.chars().filter(char::is_ascii_alphanumeric).collect();
    dest.with_file_name(format!(
        ".{file_name}.tmp.{}.{tid_digits}.{seq}",
        std::process::id()
    ))
}
