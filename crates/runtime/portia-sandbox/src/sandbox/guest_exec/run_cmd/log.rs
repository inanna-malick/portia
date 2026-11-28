use super::{ExecOutput, StreamingPipeCapture};
use crate::sandbox::guest_exec::vcs_jj;
use std::collections::BTreeMap;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Seek};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tempfile::NamedTempFile;

static OWNED: Mutex<BTreeMap<PathBuf, String>> = Mutex::new(BTreeMap::new());

fn identity(metadata: Metadata) -> io::Result<String> {
    if !metadata.is_file() || metadata.nlink() != 1 {
        return Err(io::Error::other("expected a single-link regular log"));
    }
    Ok(format!(
        "{}:{}:{}:{}:{}",
        metadata.dev(),
        metadata.ino(),
        metadata.ctime(),
        metadata.ctime_nsec(),
        metadata.len()
    ))
}

fn open_existing(path: &Path, write: bool) -> io::Result<File> {
    OpenOptions::new()
        .read(!write)
        .write(write)
        .custom_flags(nix::libc::O_NOFOLLOW | nix::libc::O_NONBLOCK)
        .open(path)
}

pub(super) fn publish(
    ws: &Path,
    _primary: Option<&Path>,
    stdout: &StreamingPipeCapture,
    stderr: &StreamingPipeCapture,
) -> io::Result<()> {
    let mut stdout = stdout.reader()?;
    let mut stderr = stderr.reader()?;
    let dir = ws.join(".exo_spill");
    fs::create_dir_all(&dir)?;
    if !dir.symlink_metadata()?.is_dir() {
        return Err(io::Error::other("invalid spill directory"));
    }
    let destination = ws.join(ExecOutput::TEST_LOG);
    let mut staged = NamedTempFile::new_in(&dir)?;
    io::copy(&mut stdout, &mut staged)?;
    io::copy(&mut stderr, &mut staged)?;
    let mut owned = OWNED
        .lock()
        .map_err(|_| io::Error::other("unavailable log ownership"))?;
    if vcs_jj::path_is_tracked(ws, ExecOutput::TEST_LOG).map_err(io::Error::other)? {
        return Err(io::Error::other("tracked log"));
    }
    let published = match destination.symlink_metadata() {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            staged.persist_noclobber(&destination)?
        }
        Err(err) => return Err(err),
        Ok(metadata) => {
            let prior_id = owned
                .get(&destination)
                .ok_or_else(|| io::Error::other("unknown log owner"))?;
            if &identity(metadata)? != prior_id {
                return Err(io::Error::other("unverified log"));
            }
            let mut file = open_existing(&destination, true)?;
            if &identity(file.metadata()?)? != prior_id {
                return Err(io::Error::other("log changed"));
            }
            staged.rewind()?;
            let size = io::copy(&mut staged, &mut file)?;
            file.set_len(size)?;
            file
        }
    };
    let published_id = identity(published.metadata()?)?;
    if identity(destination.symlink_metadata()?)? != published_id {
        return Err(io::Error::other("log replaced"));
    }
    owned.insert(destination, published_id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacing_a_log_requires_matching_executor_ownership_identity() {
        let workspace = tempfile::tempdir().unwrap();
        let ws = workspace.path();
        let mut stdout = StreamingPipeCapture::new(ws.into(), "stdout", 0, None);
        let stderr = StreamingPipeCapture::new(ws.into(), "stderr", 0, None);
        stdout.ingest(b"first");
        let path = ws.join(ExecOutput::TEST_LOG);
        publish(ws, None, &stdout, &stderr).unwrap();
        stdout.ingest(b" modified");
        let prior = OWNED.lock().unwrap().remove(&path).unwrap();
        assert!(publish(ws, None, &stdout, &stderr).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"first");
        OWNED.lock().unwrap().insert(path.clone(), format!("{prior}:tampered"));
        assert!(publish(ws, None, &stdout, &stderr).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"first");
        OWNED.lock().unwrap().insert(path.clone(), prior);
        publish(ws, None, &stdout, &stderr).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"first modified");
        OWNED.lock().unwrap().remove(&path);
    }
}
