use super::Tick;
use anyhow::{ensure, Context, Result};
use std::fs::{self, File, Metadata};
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use tempfile::NamedTempFile;

#[derive(Clone, Debug)]
pub struct ProgressSidecar {
    path: PathBuf,
    owned: Arc<Mutex<Option<File>>>,
}

fn same_inode(left: &Metadata, right: &Metadata) -> bool {
    (left.dev(), left.ino()) == (right.dev(), right.ino())
}

fn destination(path: &Path, links_left: usize) -> io::Result<PathBuf> {
    let mut resolved = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::CurDir => (),
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Prefix(_) | Component::RootDir => resolved.push(component.as_os_str()),
            Component::Normal(part) => {
                resolved.push(part);
                match fs::read_link(&resolved) {
                    Ok(target) => {
                        let remaining = links_left
                            .checked_sub(1)
                            .ok_or_else(|| io::Error::other("too many symbolic links"))?;
                        resolved.pop();
                        resolved = destination(&resolved.join(target), remaining)?;
                    }
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::InvalidInput
                        ) => {}
                    Err(err) => return Err(err),
                }
            }
        }
    }
    Ok(resolved)
}

impl ProgressSidecar {
    pub(crate) fn prepare<'a>(
        report: &Path,
        outputs: [(&str, Option<&Path>); 2],
        reserved: impl IntoIterator<Item = &'a Path>,
    ) -> Result<Option<Self>> {
        let path = report.with_added_extension("progress");
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("create report directory {}", parent.display()))?;
        let sidecar = Self {
            path,
            owned: Arc::default(),
        };
        for (flag, other) in outputs {
            if let Some(other) = other {
                ensure!(
                    !sidecar.aliases(other)?,
                    "{flag} {} conflicts with progress sidecar {}",
                    other.display(),
                    sidecar.path.display()
                );
            }
        }
        for other in reserved {
            if sidecar.aliases(other)? {
                return Ok(None);
            }
        }
        Ok(Some(sidecar))
    }

    pub(in crate::nursery_cmd::scenario_tree) fn aliases(&self, other: &Path) -> Result<bool> {
        let resolved = |path: &Path| {
            destination(path, 40).with_context(|| format!("resolve {}", path.display()))
        };
        Ok(resolved(&self.path)? == resolved(other)?
            || fs::metadata(&self.path)
                .is_ok_and(|meta| fs::metadata(other).is_ok_and(|other| same_inode(&meta, &other))))
    }

    fn check_owner(&self, file: &File) -> io::Result<()> {
        if same_inode(&file.metadata()?, &fs::symlink_metadata(&self.path)?) {
            Ok(())
        } else {
            Err(io::Error::other("sidecar was replaced by another file"))
        }
    }

    pub(super) fn publish(&self, tick: &Tick) -> Result<()> {
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut staged = NamedTempFile::new_in(parent)?;
        serde_json::to_writer_pretty(&mut staged, tick)?;
        staged.write_all(b"\n")?;
        staged.as_file().sync_all()?;
        let mut owned = self.owned.lock().expect("progress ownership lock");
        *owned = Some(if let Some(previous) = owned.as_ref() {
            self.check_owner(previous)?;
            staged.persist(&self.path)?
        } else {
            staged.persist_noclobber(&self.path)?
        });
        Ok(())
    }

    pub(super) fn writer(&self) -> impl FnMut(Tick) + '_ {
        let mut enabled = true;
        move |tick| {
            if enabled {
                if let Err(err) = self.publish(&tick) {
                    enabled = false;
                    eprintln!(
                        "[nursery] could not publish {}: {err:#}",
                        self.path.display()
                    );
                }
            }
        }
    }

    pub(crate) fn cleanup(&self) {
        if let Some(file) = self.owned.lock().expect("progress ownership lock").take() {
            if let Err(err) = self
                .check_owner(&file)
                .and_then(|()| fs::remove_file(&self.path))
            {
                if err.kind() != io::ErrorKind::NotFound {
                    eprintln!("[nursery] could not remove {}: {err}", self.path.display());
                }
            }
        }
    }
}
