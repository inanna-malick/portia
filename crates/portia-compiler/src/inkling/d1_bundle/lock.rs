//! Zero-leak in-process reentrant lock table (`Weak<InprocD1LockEntry>` + `Condvar`) paired with
//! cross-process OS `flock` on `<bundle_dir>/.d1.lock` (`[R2-30c]`, `0` `Box::leak`, `0` `unsafe`).

use super::bundle_io_err;
use crate::inkling::InklingCompilerError;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
use std::thread::ThreadId;

pub(crate) const D1_LOCK_FILENAME: &str = ".d1.lock";

struct InprocD1LockState {
    owner: Option<ThreadId>,
    depth: usize,
}

struct InprocD1LockEntry {
    state: Mutex<InprocD1LockState>,
    cvar: Condvar,
}

fn inproc_d1_lock_table() -> &'static Mutex<HashMap<PathBuf, Weak<InprocD1LockEntry>>> {
    static TABLE: OnceLock<Mutex<HashMap<PathBuf, Weak<InprocD1LockEntry>>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Number of live (currently held or contended) entries in the process-local D1 lock table.
#[must_use]
pub fn inproc_d1_lock_table_live_len() -> usize {
    let tbl = inproc_d1_lock_table()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    tbl.values().filter(|w| w.strong_count() > 0).count()
}

/// Number of entries (including any dead `Weak` entries) in the process-local D1 lock table
/// whose canonical lock path lies under `dir_prefix`.
#[must_use]
pub fn inproc_d1_lock_table_entries_under(dir_prefix: &Path) -> usize {
    let canon_prefix = std::fs::canonicalize(dir_prefix).unwrap_or_else(|_| dir_prefix.to_path_buf());
    let tbl = inproc_d1_lock_table()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    tbl.keys().filter(|k| k.starts_with(&canon_prefix)).count()
}

#[cfg(test)]
pub(crate) fn inproc_d1_lock_table_total_entries() -> usize {
    let tbl = inproc_d1_lock_table()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    tbl.len()
}

/// RAII guard holding thread-reentrant process-local ownership and outermost cross-process `.d1.lock` `flock`.
pub struct D1BundleLockGuard {
    lock_key: PathBuf,
    entry: Option<Arc<InprocD1LockEntry>>,
    lock_file: Option<File>,
}

impl Drop for D1BundleLockGuard {
    fn drop(&mut self) {
        // 1. Unlock the OS file lock while our thread still owns `entry.state` so no sibling
        //    in-process waiter can race into `flock` before our fd releases it.
        if let Some(f) = self.lock_file.take() {
            let _ = f.unlock();
        }

        // 2. Release reentrant ownership on `entry.state` without holding the global table mutex.
        if let Some(ref entry) = self.entry {
            let mut st = entry.state.lock().unwrap_or_else(PoisonError::into_inner);
            if st.depth > 1 {
                st.depth -= 1;
            } else {
                st.depth = 0;
                st.owner = None;
                entry.cvar.notify_one();
            }
        }

        // 3. Drop our `Arc<InprocD1LockEntry>` while holding the global table mutex so dead `Weak`
        //    entries are evacuated atomically with zero split-brain race against `Weak::upgrade`.
        let mut tbl = inproc_d1_lock_table()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        drop(self.entry.take());
        if tbl
            .get(&self.lock_key)
            .is_some_and(|weak| weak.strong_count() == 0)
        {
            tbl.remove(&self.lock_key);
        }
    }
}

/// Acquire both thread-reentrant in-process mutex ownership and cross-process `.d1.lock` `flock`
/// on `bundle_dir`, evacuating the lock-table entry automatically once the last guard drops.
pub fn acquire_d1_bundle_lock(bundle_dir: &Path) -> Result<D1BundleLockGuard, InklingCompilerError> {
    std::fs::create_dir_all(bundle_dir).map_err(|e| bundle_io_err(bundle_dir, e.to_string()))?;
    let raw_lock = bundle_dir.join(D1_LOCK_FILENAME);
    if !raw_lock.exists() {
        let _ = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&raw_lock);
    }
    let lock_key = std::fs::canonicalize(&raw_lock).unwrap_or_else(|_| raw_lock.clone());

    let entry = {
        let mut tbl = inproc_d1_lock_table()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = tbl.get(&lock_key).and_then(Weak::upgrade) {
            existing
        } else {
            if tbl.len() >= 64 {
                tbl.retain(|_, w| w.strong_count() > 0);
            }
            let created = Arc::new(InprocD1LockEntry {
                state: Mutex::new(InprocD1LockState {
                    owner: None,
                    depth: 0,
                }),
                cvar: Condvar::new(),
            });
            tbl.insert(lock_key.clone(), Arc::downgrade(&created));
            created
        }
    };

    let current_tid = std::thread::current().id();
    let is_outermost = {
        let mut st = entry.state.lock().unwrap_or_else(PoisonError::into_inner);
        while st.owner.is_some_and(|tid| tid != current_tid) {
            st = entry.cvar.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        if st.owner == Some(current_tid) {
            st.depth += 1;
            false
        } else {
            st.owner = Some(current_tid);
            st.depth = 1;
            true
        }
    };

    // Arm the RAII guard immediately so any error opening or flocking `.d1.lock` unwinds
    // `entry.state` and evacuates `inproc_d1_lock_table` cleanly.
    let mut guard = D1BundleLockGuard {
        lock_key,
        entry: Some(entry),
        lock_file: None,
    };

    if is_outermost {
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&raw_lock)
            .map_err(|e| bundle_io_err(&raw_lock, format!("opening .d1.lock: {e}")))?;
        lock_file
            .lock()
            .map_err(|e| bundle_io_err(&raw_lock, format!("acquiring flock on .d1.lock: {e}")))?;
        guard.lock_file = Some(lock_file);
    }

    Ok(guard)
}
