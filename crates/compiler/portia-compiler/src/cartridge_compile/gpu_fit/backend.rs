//! Resolve the Python sources used by a fit and its physical observation fingerprint.
use anyhow::{ensure, Context, Result};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct FitterBackend {
    scripts: PathBuf,
    executable: PathBuf,
}

impl FitterBackend {
    pub fn discover() -> Result<Self> {
        Self::discover_entry("mech_interp/circuit_gpu_fitter/__main__.py")
    }

    pub fn discover_entry(entry: &str) -> Result<Self> {
        Self::resolve(
            entry,
            std::env::var_os("PORTIA_SCRIPTS_DIR"),
            std::env::current_exe()?,
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts"),
        )
    }

    fn resolve(
        entry: &str,
        configured: Option<OsString>,
        executable: PathBuf,
        source: &Path,
    ) -> Result<Self> {
        let root = if let Some(dir) = configured {
            PathBuf::from(dir)
        } else {
            let packaged = executable
                .parent()
                .context("missing binary directory")?
                .join("../scripts");
            if packaged.join(entry).is_file() {
                packaged
            } else {
                source.to_owned()
            }
        };
        ensure!(
            root.join(entry).is_file(),
            "missing {entry} at {}; supply its scripts directory via PORTIA_SCRIPTS_DIR",
            root.display()
        );
        Ok(Self {
            scripts: root.canonicalize()?,
            executable,
        })
    }

    pub fn scripts(&self) -> &Path {
        &self.scripts
    }

    pub fn command(&self) -> Result<Command> {
        let mut paths = vec![self.scripts.clone()];
        if let Some(previous) = std::env::var_os("PYTHONPATH") {
            paths.extend(std::env::split_paths(&previous));
        }
        let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
        let mut cmd = Command::new(python);
        cmd.env("PYTHONPATH", std::env::join_paths(paths)?)
            .env("PYTHONSAFEPATH", "1");
        if self.executable.file_stem() == Some(std::ffi::OsStr::new("portia-cli")) {
            cmd.env("PORTIA_CLI_BIN", &self.executable);
        }
        Ok(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_package(root: &Path) -> Result<()> {
        let package = root.join("mech_interp/circuit_gpu_fitter");
        fs::create_dir_all(&package)?;
        fs::write(root.join("mech_interp/__init__.py"), "")?;
        fs::write(package.join("__init__.py"), "")?;
        fs::write(
            package.join("__main__.py"),
            "from pathlib import Path\nprint(Path(__file__).resolve().parents[2])\n",
        )?;
        Ok(())
    }

    #[test]
    fn hosted_geometry_and_forward_import_the_packaged_fitter_with_no_source_checkout() -> Result<()>
    {
        let host = tempfile::tempdir()?;
        let root = host.path();
        let packaged = root.join("scripts");
        let override_dir = root.join("explicit");
        let cwd = root.join("unrelated-project");
        for tree in [&packaged, &override_dir, &cwd] {
            write_package(tree)?;
        }
        let bin = root.join("bin");
        fs::create_dir(&bin)?;
        let executable = bin.join("portia-cli");
        let missing_build_tree = root.join("unavailable/build/scripts");
        for (configured, expected) in [
            (None, &packaged),
            (Some(override_dir.clone().into_os_string()), &override_dir),
        ] {
            let backend = FitterBackend::resolve(
                "mech_interp/circuit_gpu_fitter/__main__.py",
                configured,
                executable.clone(),
                &missing_build_tree,
            )?;
            for argv in [
                vec!["-c", "from pathlib import Path; import mech_interp.circuit_gpu_fitter as m; print(Path(m.__file__).resolve().parents[2])"],
                vec!["-m", "mech_interp.circuit_gpu_fitter"],
            ] {
                let output = backend.command()?.current_dir(&cwd).args(argv).output()?;
                ensure!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
                assert_eq!(Path::new(String::from_utf8(output.stdout)?.trim()), expected.canonicalize()?);
            }
        }
        assert!(FitterBackend::resolve(
            "mech_interp/circuit_gpu_fitter/__main__.py",
            Some(missing_build_tree.clone().into_os_string()),
            executable,
            &packaged
        )
        .is_err());
        Ok(())
    }
}
