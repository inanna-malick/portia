//! Portable `SUN_LEN <= 103` path validation and POSIX `flock(LOCK_EX)` sidecar lockfile guards
//! shared across Unix domain socket server binding and detached client auto-spawn.

use anyhow::{bail, Context, Result};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// Maximum UTF-8/OS byte length of a portable Unix domain socket path: Darwin's `sockaddr_un.sun_path`
/// (`SUN_LEN`) is `104` bytes including the trailing NUL byte (`103` path bytes max).
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 103;

const LOCK_EX: std::os::raw::c_int = 2;
const LOCK_UN: std::os::raw::c_int = 8;

unsafe extern "C" {
    fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int;
}

/// Advisory `flock(LOCK_EX)` file guard used to serialize daemon auto-spawn and socket bind.
pub struct AdvisoryFlockGuard {
    file: File,
}

impl AdvisoryFlockGuard {
    pub fn acquire(lock_path: &Path) -> Result<Self> {
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed creating lock parent directory {:?}", parent)
                })?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(lock_path)
            .with_context(|| format!("failed opening advisory lockfile {:?}", lock_path))?;
        loop {
            // SAFETY: `file.as_raw_fd()` is a live open file descriptor owned by `file`.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                return Ok(Self { file });
            }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err).with_context(|| format!("flock(LOCK_EX) failed on {:?}", lock_path));
        }
    }
}

impl Drop for AdvisoryFlockGuard {
    fn drop(&mut self) {
        // SAFETY: `self.file.as_raw_fd()` remains valid until `self.file` drops after `Drop::drop`.
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

#[must_use]
pub fn socket_sidecar_lock_path(socket_path: &Path, suffix: &str) -> PathBuf {
    let mut os = socket_path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Validate `socket_path` is non-empty and fits Darwin's `104`-byte `sockaddr_un.sun_path` (`<= 103` bytes).
pub fn validate_unix_socket_path_len(socket_path: &Path) -> Result<()> {
    let raw_bytes = socket_path.as_os_str().as_encoded_bytes();
    if raw_bytes.is_empty() {
        bail!("Unix domain socket path must not be empty");
    }
    if raw_bytes.len() > MAX_UNIX_SOCKET_PATH_BYTES {
        bail!(
            "Unix domain socket path {:?} is {} bytes, exceeding Darwin/macOS SUN_LEN limit of 104 bytes ({} path bytes + NUL); use a shorter path such as /tmp/portia-<id>.sock",
            socket_path,
            raw_bytes.len(),
            MAX_UNIX_SOCKET_PATH_BYTES
        );
    }
    Ok(())
}
