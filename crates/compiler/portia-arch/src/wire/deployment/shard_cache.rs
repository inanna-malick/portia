//! Process-private cache for an installed checkpoint's resident fingerprint verifier.
use super::invalid;
use crate::error::V2CompilerError;
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{File, Metadata};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    device: u64,
    inode: u64,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Stamp {
    #[cfg(unix)]
    fn from_metadata(metadata: &Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        (metadata.is_file() && metadata.ino() != 0 && metadata.ctime_nsec() != 0).then(|| Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            size: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        })
    }

    #[cfg(not(unix))]
    fn from_metadata(_metadata: &Metadata) -> Option<Self> {
        None
    }
}

type ShardDigests = BTreeMap<PathBuf, (Stamp, String)>;
thread_local! {
    static DIGESTS: RefCell<Option<ShardDigests>> = const { RefCell::new(None) };
}

/// Enable digest reuse only on the resident verifier's calling thread.
#[doc(hidden)]
pub fn with_resident_shard_cache<T>(run: impl FnOnce() -> T) -> T {
    DIGESTS.with_borrow_mut(|slot| {
        assert!(slot.is_none(), "resident verifier scopes must not overlap");
        *slot = Some(ShardDigests::new());
    });
    struct ClearCache;
    impl Drop for ClearCache {
        fn drop(&mut self) {
            DIGESTS.with_borrow_mut(|slot| *slot = None);
        }
    }
    let _clear = ClearCache;
    run()
}

/// A resident verifier must still describe the physical checkpoint it first authenticated.
#[doc(hidden)]
pub fn verify_resident_shard_stamps() -> Result<(), V2CompilerError> {
    DIGESTS.with_borrow(|slot| {
        if let Some(entries) = slot {
            for (path, (expected, _)) in entries {
                check_stamp(path, *expected, std::fs::metadata(path))?;
            }
        }
        Ok(())
    })
}

fn check_stamp(
    path: &Path,
    expected: Stamp,
    observed: std::io::Result<Metadata>,
) -> Result<(), V2CompilerError> {
    if observed.ok().and_then(|m| Stamp::from_metadata(&m)) != Some(expected) {
        return Err(invalid(format!(
            "installed checkpoint shard changed: {}",
            path.display()
        )));
    }
    Ok(())
}

pub(super) fn hash_checkpoint_file(path: &Path, shard: bool) -> Result<String, V2CompilerError> {
    let mut input = File::open(path).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    let hash = |file: &mut File| {
        let mut hash = Sha256::new();
        std::io::copy(file, &mut hash).map_err(invalid)?;
        Ok(format!("{:x}", hash.finalize()))
    };
    if shard {
        DIGESTS.with_borrow_mut(|slot| {
            if let Some(entries) = slot {
                return cached_hash(entries, path, &mut input, hash);
            }
            hash(&mut input)
        })
    } else {
        hash(&mut input)
    }
}

fn cached_hash(
    entries: &mut ShardDigests,
    path: &Path,
    file: &mut File,
    hash: impl FnOnce(&mut File) -> Result<String, V2CompilerError>,
) -> Result<String, V2CompilerError> {
    if let Some((stamp, digest)) = entries.get(path) {
        check_stamp(path, *stamp, file.metadata())?;
        return Ok(digest.clone());
    }
    let stamp = file.metadata().ok().and_then(|m| Stamp::from_metadata(&m));
    let digest = hash(file)?;
    if let Some(stamp) = stamp {
        check_stamp(path, stamp, file.metadata())?;
        check_stamp(path, stamp, std::fs::metadata(path))?;
        entries.insert(path.to_owned(), (stamp, digest.clone()));
    }
    Ok(digest)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn resident_shard_cache_reads_once_and_rejects_replaced_shard() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        std::fs::write(&shard, b"base").unwrap();
        let mut entries = ShardDigests::new();
        let digest = || format!("{:x}", Sha256::digest(b"base"));
        let mut input = File::open(&shard).unwrap();
        let first = cached_hash(&mut entries, &shard, &mut input, |file| {
            let mut hasher = Sha256::new();
            assert_eq!(std::io::copy(file, &mut hasher).unwrap(), 4);
            Ok(format!("{:x}", hasher.finalize()))
        })
        .unwrap();
        assert_eq!(first, digest());
        assert_eq!(entries.len(), 1);
        let mut input = File::open(&shard).unwrap();
        assert_eq!(
            cached_hash(&mut entries, &shard, &mut input, |_| panic!(
                "shard must not be reread"
            ))
            .unwrap(),
            first
        );

        // Same length with a different inode is still a different substrate.
        let replacement = dir.path().join("replacement");
        std::fs::write(&replacement, b"edit").unwrap();
        std::fs::rename(replacement, &shard).unwrap();
        let mut input = File::open(&shard).unwrap();
        assert!(
            cached_hash(&mut entries, &shard, &mut input, |_| panic!(
                "must fail closed before hashing"
            ))
            .unwrap_err()
            .to_string()
            .contains("installed checkpoint shard changed")
        );

        // Ordinary one-shot fingerprints still compute the bytes present now.
        assert_eq!(
            hash_checkpoint_file(&shard, true).unwrap(),
            format!("{:x}", Sha256::digest(b"edit"))
        );
    }
}
