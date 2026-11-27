use super::*;

fn read_u16_endian(bytes: &[u8], little_endian: bool) -> u16 {
    let arr = [bytes[0], bytes[1]];
    if little_endian {
        u16::from_le_bytes(arr)
    } else {
        u16::from_be_bytes(arr)
    }
}

fn read_u32_endian(bytes: &[u8], little_endian: bool) -> u32 {
    let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if little_endian {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    }
}

fn read_u64_endian(bytes: &[u8], little_endian: bool) -> u64 {
    let arr = [
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ];
    if little_endian {
        u64::from_le_bytes(arr)
    } else {
        u64::from_be_bytes(arr)
    }
}

/// Verify in pure Rust (`0` symlinks, `0` `PT_INTERP`) that `path` is a regular executable static
/// ELF binary safe to bind-mount into non-Nix `DeepSWE` containers (`Alpha P0-1`).
pub fn verify_static_elf_binary(path: &Path) -> Result<(), GymError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: path.display().to_string(),
        detail: format!("missing binary: {e}"),
    })?;
    if meta.file_type().is_symlink() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail:
                "binary is a symlink (dangling /nix/store symlinks break inside non-Nix Docker)"
                    .to_string(),
        });
    }
    if !meta.file_type().is_file() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "entry is not a regular file".to_string(),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: "binary does not have executable permission bits set".to_string(),
            });
        }
    }
    if meta.len() < 64 {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!(
                "file too small ({} bytes) to be a valid ELF binary",
                meta.len()
            ),
        });
    }

    let mut file = std::fs::File::open(path).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: path.display().to_string(),
        detail: format!("failed opening ELF header: {e}"),
    })?;
    let mut hdr = [0u8; 64];
    file.read_exact(&mut hdr)
        .map_err(|e| GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("failed reading 64-byte ELF header: {e}"),
        })?;

    if hdr[0..4] != ELF_MAGIC {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "invalid ELF magic header (expected \\x7fELF)".to_string(),
        });
    }

    let ei_class = hdr[4];
    let little_endian = match hdr[5] {
        1 => true,
        2 => false,
        other => {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: format!("invalid ELF endianness byte EI_DATA={other}"),
            });
        }
    };

    let (e_phoff, e_phentsize, e_phnum) = match ei_class {
        2 => (
            read_u64_endian(&hdr[32..40], little_endian),
            usize::from(read_u16_endian(&hdr[54..56], little_endian)),
            usize::from(read_u16_endian(&hdr[56..58], little_endian)),
        ),
        1 => (
            u64::from(read_u32_endian(&hdr[28..32], little_endian)),
            usize::from(read_u16_endian(&hdr[42..44], little_endian)),
            usize::from(read_u16_endian(&hdr[44..46], little_endian)),
        ),
        other => {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: format!("unsupported ELF class EI_CLASS={other}"),
            });
        }
    };

    if e_phnum == 0 {
        return Ok(());
    }
    if !(32..=1024).contains(&e_phentsize) || e_phnum > 4096 {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("malformed ELF program header dimensions (phentsize={e_phentsize}, phnum={e_phnum})"),
        });
    }

    let table_bytes = e_phentsize.saturating_mul(e_phnum);
    if e_phoff.saturating_add(table_bytes as u64) > meta.len() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: "ELF program header table extends past EOF".to_string(),
        });
    }

    file.seek(SeekFrom::Start(e_phoff))
        .map_err(|e| GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("failed seeking to e_phoff={e_phoff}: {e}"),
        })?;
    let mut ph_buf = vec![0u8; table_bytes];
    file.read_exact(&mut ph_buf)
        .map_err(|e| GymError::InvalidStaticBinsBundle {
            path: path.display().to_string(),
            detail: format!("failed reading ELF program headers: {e}"),
        })?;

    for idx in 0..e_phnum {
        let off = idx * e_phentsize;
        let p_type = read_u32_endian(&ph_buf[off..off + 4], little_endian);
        if p_type == ELF_PT_INTERP {
            return Err(GymError::InvalidStaticBinsBundle {
                path: path.display().to_string(),
                detail: "ELF binary is dynamically linked (contains PT_INTERP program header)"
                    .to_string(),
            });
        }
    }
    Ok(())
}

/// Verify that `bins_dir` exists and contains all 4 required dereferenced static ELF binaries
/// (`{portia-exo-guest, jj, rg, fd}`) with `0` symlinks and `0` `PT_INTERP` headers (`Alpha P0-1`).
pub fn verify_exo_static_bins_dir(bins_dir: &Path) -> Result<(), GymError> {
    if !bins_dir.is_dir() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: bins_dir.display().to_string(),
            detail: "bundle directory does not exist or is not a directory".to_string(),
        });
    }
    for bin_name in REQUIRED_EXO_STATIC_BINS {
        verify_static_elf_binary(&bins_dir.join(bin_name))?;
    }
    Ok(())
}

fn copy_dereferenced_executable_atomic(
    src: &Path,
    dest_dir: &Path,
    bin_name: &str,
) -> Result<PathBuf, GymError> {
    let src_meta = std::fs::metadata(src).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: src.display().to_string(),
        detail: format!("missing source binary for `{bin_name}`: {e}"),
    })?;
    if !src_meta.is_file() {
        return Err(GymError::InvalidStaticBinsBundle {
            path: src.display().to_string(),
            detail: format!("source for `{bin_name}` is not a regular file"),
        });
    }
    let src_mtime = src_meta.modified().ok();
    std::fs::create_dir_all(dest_dir)?;
    let target = dest_dir.join(bin_name);
    let tmp = dest_dir.join(format!(
        ".{bin_name}.stage.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    let bytes = std::fs::read(src).map_err(|e| GymError::InvalidStaticBinsBundle {
        path: src.display().to_string(),
        detail: format!("failed reading `{bin_name}` from {}: {e}", src.display()),
    })?;
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        if let Some(mtime) = src_mtime {
            let _ = f.set_modified(mtime);
        }
        f.sync_all()?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))?;
        if let Some(mtime) = src_mtime {
            if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&tmp) {
                let _ = f.set_modified(mtime);
            }
        }
    }
    std::fs::rename(&tmp, &target)?;
    Ok(target)
}

fn refresh_staged_guest_if_changed(musl_guest: &Path, bundle_dir: &Path) -> Result<(), GymError> {
    let Ok(src_meta) = std::fs::metadata(musl_guest) else {
        return Ok(());
    };
    if !src_meta.is_file() || !bundle_dir.is_dir() {
        return Ok(());
    }
    let staged_guest = bundle_dir.join("portia-exo-guest");
    let needs_refresh = match std::fs::symlink_metadata(&staged_guest) {
        Ok(dst_meta) => {
            dst_meta.file_type().is_symlink()
                || !dst_meta.is_file()
                || dst_meta.len() != src_meta.len()
                || dst_meta.modified().ok() != src_meta.modified().ok()
        }
        Err(_) => true,
    };
    if needs_refresh {
        copy_dereferenced_executable_atomic(musl_guest, bundle_dir, "portia-exo-guest")?;
    }
    Ok(())
}

/// Stage dereferenced `{jj, rg, fd}` from `static_tools_dir` + static-`musl` `portia-exo-guest`
/// from `guest_musl_bin` into `dest_bundle_dir` (`0755` regular files, `0` symlinks) and verify
/// pure-Rust ELF headers (`PT_INTERP == None`, `!is_symlink()`, `Alpha P0-1`).
pub fn stage_static_exo_bins_dir(
    static_tools_dir: &Path,
    guest_musl_bin: &Path,
    dest_bundle_dir: &Path,
) -> Result<PathBuf, GymError> {
    std::fs::create_dir_all(dest_bundle_dir)?;
    for tool in ["jj", "rg", "fd"] {
        copy_dereferenced_executable_atomic(&static_tools_dir.join(tool), dest_bundle_dir, tool)?;
    }
    copy_dereferenced_executable_atomic(guest_musl_bin, dest_bundle_dir, "portia-exo-guest")?;
    verify_exo_static_bins_dir(dest_bundle_dir)?;
    Ok(dest_bundle_dir.to_path_buf())
}

/// Parameterized inner implementation of [`resolve_and_verify_exo_static_bins_dir`], allowing
/// deterministic unit tests to exercise `CARGO_TARGET_DIR` resolution and rebuilt `portia-exo-guest`
/// refresh without mutating process-global environment variables.
pub fn resolve_and_verify_exo_static_bins_dir_with_env(
    cargo_target_dir: Option<&Path>,
    portia_exo_bins_dir: Option<&Path>,
    static_tools_dirs: &[&Path],
) -> Result<PathBuf, GymError> {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."));
    let target_root = cargo_target_dir
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| ws_root.join("target"));
    let default_bundle = target_root.join("exo-static-bins");
    let musl_guest = target_root.join("x86_64-unknown-linux-musl/release/portia-exo-guest");

    if let Some(p) = portia_exo_bins_dir.filter(|p| !p.as_os_str().is_empty()) {
        if p == default_bundle {
            refresh_staged_guest_if_changed(&musl_guest, p)?;
        }
        verify_exo_static_bins_dir(p)?;
        return Ok(p.to_path_buf());
    }

    for &candidate in static_tools_dirs {
        if candidate.as_os_str().is_empty() {
            continue;
        }
        if candidate == default_bundle {
            refresh_staged_guest_if_changed(&musl_guest, candidate)?;
        }
        if verify_exo_static_bins_dir(candidate).is_ok() {
            return Ok(candidate.to_path_buf());
        }
        if candidate.is_dir() && musl_guest.is_file() {
            if default_bundle.is_dir() && verify_exo_static_bins_dir(&default_bundle).is_ok() {
                refresh_staged_guest_if_changed(&musl_guest, &default_bundle)?;
                verify_exo_static_bins_dir(&default_bundle)?;
                return Ok(default_bundle);
            }
            return stage_static_exo_bins_dir(candidate, &musl_guest, &default_bundle);
        }
    }

    if default_bundle.is_dir() {
        refresh_staged_guest_if_changed(&musl_guest, &default_bundle)?;
        verify_exo_static_bins_dir(&default_bundle)?;
        return Ok(default_bundle);
    }

    Err(GymError::InvalidStaticBinsBundle {
        path: default_bundle.display().to_string(),
        detail: "no verified static-musl /opt/exo/bin bundle found; build the guest binary via `CARGO_BUILD_JOBS=2 cargo build --release --target x86_64-unknown-linux-musl -p portia-sandbox --bin portia-exo-guest` and stage exo-static-bins via nix/static-bins.nix (or set PORTIA_EXO_BINS_DIR)".to_string(),
    })
}

/// Resolve and strictly verify the static-`musl` `/opt/exo/bin` bundle directory, honoring
/// `CARGO_TARGET_DIR`, refreshing `portia-exo-guest` whenever `x86_64-unknown-linux-musl/release/portia-exo-guest`
/// differs in `mtime` or byte length, and failing closed otherwise (`Alpha P0-1`).
pub fn resolve_and_verify_exo_static_bins_dir() -> Result<PathBuf, GymError> {
    let cargo_target = std::env::var("CARGO_TARGET_DIR")
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty());
    let explicit_bins = std::env::var("PORTIA_EXO_BINS_DIR")
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty());
    let tools_dirs: Vec<PathBuf> = ["EXO_STATIC_TOOLS_DIR", "EXO_STATIC_BINS_DIR"]
        .into_iter()
        .filter_map(|k| std::env::var(k).ok())
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    let tool_refs: Vec<&Path> = tools_dirs.iter().map(PathBuf::as_path).collect();
    resolve_and_verify_exo_static_bins_dir_with_env(
        cargo_target.as_deref(),
        explicit_bins.as_deref(),
        &tool_refs,
    )
}
