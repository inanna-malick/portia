//! Portable identities for local Python workers with explicit argument vectors.
use super::source::digest;
use anyhow::{Context, Result};
use portia_runtime::{hash_local_file_sha256, RuntimeProvenance};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Serialize)]
enum Argument {
    Word(String),
    File { name: String, sha256: String },
    InstalledCheckpoint,
    ScriptsDirectory,
    ScriptsDirectoryAtStartup,
    Assignment(String, Box<Argument>),
}

fn file(path: &Path) -> Result<Argument> {
    Ok(Argument::File {
        name: path
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid worker argument filename")?
            .into(),
        sha256: hash_local_file_sha256(path)?.0,
    })
}

fn executable(name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    if path.components().count() != 1 {
        return path.is_file().then(|| path.to_owned());
    }
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(path))
        .find(|p| p.is_file())
}

fn python_module(path: &Path) -> bool {
    matches!(path.extension().and_then(|ext| ext.to_str()), Some("py" | "pyc" | "so"))
        && path.is_file()
}

fn package(root: &Path, dir: &Path, files: &mut BTreeMap<PathBuf, String>) -> Result<bool> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_symlink() && path.is_dir() {
            // importlib can follow this edge outside the measured package, or round a cycle.
            return Ok(false);
        }
        if kind.is_dir() && path.join("__init__.py").is_file() {
            if !package(root, &path, files)? {
                return Ok(false);
            }
        } else if python_module(&path) {
            files.insert(
                path.strip_prefix(root)?.to_owned(),
                hash_local_file_sha256(&path)?.0,
            );
        }
    }
    Ok(true)
}

const ENVIRONMENT: &[&str] = &[
    "PORTIA_ALLOW_WIND_TUNNEL",
    "PORTIA_ATTN_IMPLEMENTATION",
    "PORTIA_CARTRIDGE_JSON",
    "PORTIA_CLI_BIN",
    "PORTIA_DEVICE",
    "PORTIA_SCRIPTS_DIR",
    "PYTHONPATH",
    "PORTIA_DISABLE_TORCH_COMPILE",
    "PORTIA_DTYPE",
    "PORTIA_EXPERT_GPU_CACHE_MB",
    "PORTIA_LAZY_EXPERTS",
    "PORTIA_PLACEMENT_EVIDENCE_PATH",
    "PORTIA_PLACEMENT_EVIDENCE_SHA256",
    "PORTIA_RECURRENT_SHUTTER_SHA256",
    "PORTIA_REQUIRE_CAUSAL_CONV1D",
    "CUDA_VISIBLE_DEVICES",
    "FLASH_ATTENTION_DETERMINISTIC",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "TOKENIZERS_PARALLELISM",
    "TRITON_DEFAULT_FP_FUSION",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
];

fn option_value(value: &str, checkpoint: &Path) -> Result<Option<Argument>> {
    let path = Path::new(value);
    if path.is_file() {
        return Ok(Some(file(path)?));
    }
    if path.is_dir() {
        return Ok((path.canonicalize()? == checkpoint).then_some(Argument::InstalledCheckpoint));
    }
    Ok(Some(Argument::Word(value.to_owned())))
}

fn setting(name: &str, value: &str, checkpoint: &Path, scripts: &Path) -> Result<Option<Argument>> {
    if matches!(name, "PORTIA_SCRIPTS_DIR" | "PYTHONPATH") {
        let matches_root = |path: &Path| {
            !path.as_os_str().is_empty() && path.canonicalize().is_ok_and(|dir| dir == scripts)
        };
        let portable = if name == "PYTHONPATH" {
            !value.is_empty() && std::env::split_paths(value).all(|path| matches_root(&path))
        } else {
            matches_root(Path::new(value))
        };
        return Ok(portable.then_some(Argument::ScriptsDirectory));
    }
    if matches!(
        name,
        "PORTIA_CARTRIDGE_JSON" | "PORTIA_CLI_BIN" | "PORTIA_PLACEMENT_EVIDENCE_PATH"
    ) {
        option_value(value, checkpoint)
    } else {
        Ok(Some(Argument::Word(value.to_owned())))
    }
}

/// Interpret only a local Python entry point and simple literal shell quoting.
/// Shell expressions, modules loaded via `-m`, SSH and arbitrary executable wrappers
/// cannot promise the same producer after relocation and get private invocation storage.
pub(super) fn portable_source(
    launch: &[String],
    measured: &RuntimeProvenance,
    checkpoint: &Path,
    installed_sha256: &str,
) -> Result<Option<String>> {
    let words = match launch {
        [sh, flag, command] if sh == "sh" && flag == "-c" => {
            if command.contains(|c: char| "$`;&|<>*?[](){}~#\\\n\r".contains(c)) {
                return Ok(None);
            }
            let Some(parts) = shlex::split(command) else {
                return Ok(None);
            };
            parts
        }
        direct => direct.to_vec(),
    };
    let checkpoint = checkpoint.canonicalize()?;
    let mut words = words.iter().peekable();
    let mut arguments = Vec::new();
    let mut overrides = BTreeMap::new();
    let has_env = words.next_if(|word| word.as_str() == "env").is_some();
    let shell_launch = matches!(launch, [sh, flag, _] if sh == "sh" && flag == "-c");
    if has_env || shell_launch {
        while let Some((name, value)) = words.peek().and_then(|word| word.split_once('=')) {
            if !ENVIRONMENT.contains(&name) {
                return Ok(None);
            }
            overrides.insert(name, value);
            words.next();
        }
    }
    let Some(interpreter) = words.next().and_then(|w| executable(w)) else {
        return Ok(None);
    };
    let is_python = interpreter
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("python"))
        .is_some_and(|v| v.bytes().all(|b| b.is_ascii_digit() || b == b'.'));
    if !is_python {
        return Ok(None);
    }
    arguments.push(file(&interpreter)?);
    while words.peek().is_some_and(|s| {
        matches!(
            s.as_str(),
            "-u" | "-B" | "-O" | "-OO" | "-I" | "-E" | "-s" | "-S"
        )
    }) {
        arguments.push(Argument::Word(
            words.next().expect("peeked Python option").clone(),
        ));
    }
    let Some(script) = words.next().map(Path::new) else {
        return Ok(None);
    };
    if !script.is_file() || script.extension().is_none_or(|ext| ext != "py") {
        return Ok(None);
    }
    arguments.push(file(script)?);
    let root = script.canonicalize()?;
    let root = root.parent().context("worker entrypoint has no parent")?;
    let mut environment = BTreeMap::new();
    for &name in ENVIRONMENT {
        let value = overrides.get(name).map(std::ffi::OsString::from)
            .or_else(|| std::env::var_os(name));
        if let Some(value) = value {
            let Some(value) = value.to_str() else { return Ok(None) };
            let Some(argument) = setting(name, value, &checkpoint, root)? else { return Ok(None) };
            environment.insert(name, argument);
        }
    }
    let mut files = BTreeMap::new();
    if script
        .file_name()
        .is_some_and(|name| name == "portia_qwen_stdio_worker.py")
    {
        for name in ["worker_common", "qwen_worker", "portia_schemas"] {
            if !package(root, &root.join(name), &mut files)? {
                return Ok(None);
            }
        }
        // Root modules can shadow imports on PYTHONPATH. Python can also load
        // sitecustomize and usercustomize before the entrypoint imports anything.
        for entry in std::fs::read_dir(root)? {
            let path = entry?.path();
            if python_module(&path) {
                files.insert(path.strip_prefix(root)?.to_owned(), hash_local_file_sha256(&path)?.0);
            }
        }
    } else if !package(root, root, &mut files)? {
        return Ok(None);
    }
    if ["sitecustomize", "usercustomize"].iter().any(|name| root.join(name).is_dir()) {
        return Ok(None);
    }
    // The script directory is implicit on a direct launch. PYTHONPATH also exposes it
    // during interpreter initialization, when a local startup hook can already run.
    let on_startup_path = environment.remove("PYTHONPATH").is_some() && files.keys().any(|path| {
        let module = path.iter().next().and_then(|s| s.to_str()).and_then(|s| s.split('.').next());
        matches!(module, Some("sitecustomize" | "usercustomize"))
    });
    environment.insert("PORTIA_SCRIPTS_DIR", if on_startup_path {
        Argument::ScriptsDirectoryAtStartup
    } else {
        Argument::ScriptsDirectory
    });
    for word in words {
        if let Some((option, value)) = word
            .split_once('=')
            .filter(|(option, _)| option.starts_with("--"))
        {
            let Some(value) = option_value(value, &checkpoint)? else {
                return Ok(None);
            };
            arguments.push(Argument::Assignment(option.to_string(), Box::new(value)));
        } else {
            let Some(arg) = option_value(word, &checkpoint)? else {
                return Ok(None);
            };
            arguments.push(arg);
        }
    }
    let mut physical = measured.clone();
    for model in std::iter::once(&mut physical.requested_model)
        .chain(physical.resolved_model_path.iter_mut())
    {
        let path = Path::new(model);
        if path.is_dir() {
            if path.canonicalize()? != checkpoint {
                return Ok(None);
            }
            *model = format!("installed:{installed_sha256}");
        }
    }
    if let Some(path) = physical.cartridge_path.as_mut() {
        if Path::new(path).is_file() {
            let sha = hash_local_file_sha256(Path::new(path))?.0;
            if physical
                .cartridge_sha256
                .as_deref()
                .is_some_and(|expected| expected != sha)
            {
                anyhow::bail!("mounted cartridge changed after the worker handshake");
            }
            *path = format!("mounted:{sha}");
        }
    }
    Ok(Some(digest(&(
        "python-worker-v1",
        installed_sha256,
        arguments,
        files,
        environment,
        physical,
    ))?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_arch::wire::deployment::InstalledSubstrate;
    use std::fs;

    fn fixture(root: &Path) -> Result<()> {
        let model = root.join("checkpoint");
        fs::create_dir_all(&model)?;
        fs::write(model.join("config.json"), br#"{"intermediate_size":4}"#)?;
        fs::write(model.join("tokenizer.json"), b"{}")?;
        fs::write(model.join("model.safetensors"), b"weights")?;
        fs::create_dir(root.join("worker"))?;
        fs::write(root.join("worker/run.py"), b"import numerical")?;
        fs::write(root.join("worker/numerical.py"), b"# implementation")?;
        fs::write(root.join("evidence.json"), b"measured evidence")?;
        fs::write(root.join("cartridge.json"), b"mounted cartridge")?;
        Ok(())
    }

    fn fingerprint(root: &Path, option: &str) -> Result<String> {
        let checkpoint = root.join("checkpoint");
        let cartridge = root.join("cartridge.json");
        let provenance = RuntimeProvenance {
            actual_model_loaded: true,
            requested_model: checkpoint.display().to_string(),
            resolved_model_path: Some(checkpoint.display().to_string()),
            cartridge_path: Some(cartridge.display().to_string()),
            cartridge_sha256: Some(hash_local_file_sha256(&cartridge)?.0),
            ..Default::default()
        };
        let args = vec![
            "env".into(),
            format!("PYTHONPATH={}", root.join("worker").display()),
            format!("PORTIA_SCRIPTS_DIR={}", root.join("worker").display()),
            "python3".to_owned(),
            root.join("worker/run.py").display().to_string(),
            "--model-path".into(),
            checkpoint.display().to_string(),
            "--cartridge-json".into(),
            cartridge.display().to_string(),
            "--evidence".into(),
            root.join("evidence.json").display().to_string(),
            option.into(),
        ];
        portable_source(
            &args,
            &provenance,
            &checkpoint,
            &InstalledSubstrate::read(&checkpoint)?.sha256,
        )?
        .context("explicit local worker must have a portable identity")
    }

    #[test]
    fn stock_worker_binds_offline_options_and_imported_schema_modules() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let scripts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts");
        let entry = "portia_qwen_stdio_worker.py";
        for relative in [
            entry,
            "qwen_worker/__init__.py",
            "worker_common/banks.py",
            "worker_common/tensor_vm/__init__.py",
            "portia_schemas/_json.py",
            "portia_schemas/capture_and_plan.py",
        ] {
            let path = dir.path().join(relative);
            fs::create_dir_all(path.parent().unwrap())?;
            fs::write(path, fs::read(scripts.join(relative))?)?;
        }
        let checkpoint = dir.path().join("checkpoint");
        fs::create_dir(&checkpoint)?;
        let source = |settings: &[&str]| {
            let mut launch = vec![
                "env".into(),
                format!("PYTHONPATH={}", dir.path().display()),
                format!("PORTIA_SCRIPTS_DIR={}", dir.path().display()),
                "HF_HUB_OFFLINE=1".into(),
            ];
            launch.extend(settings.iter().map(|setting| (*setting).to_owned()));
            launch.extend([
                "python3".into(),
                dir.path().join(entry).display().to_string(),
            ]);
            portable_source(
                &launch,
                &RuntimeProvenance::default(),
                &checkpoint,
                "installed",
            )
        };
        let stock_source = |prefix: &str, paths: &str| {
            let command = format!("{prefix} PORTIA_SCRIPTS_DIR={root} PYTHONPATH='{paths}' python3 -u {root}/{entry} --model Qwen/Qwen3.5-2B",
                root=dir.path().display());
            portable_source(&["sh".into(), "-c".into(), command], &RuntimeProvenance::default(), &checkpoint, "installed")
        };
        let scripts_dir = dir.path().to_str().unwrap();
        let bare = stock_source("", scripts_dir)?.context("bare shell assignments")?;
        assert_eq!(Some(bare.clone()), stock_source("env", scripts_dir)?);
        assert_eq!(Some(bare), stock_source("", &format!("{scripts_dir}:{scripts_dir}"))?);
        for bad in ["", "/nonexistent", &format!("{scripts_dir}:"), &format!("{scripts_dir}:/tmp")] {
            assert!(stock_source("", bad)?.is_none(), "{bad:?}");
        }
        let offline = ["TRANSFORMERS_OFFLINE=1"];
        let baseline = source(&offline)?.context("offline stock launch must be reusable")?;
        for hook in ["sitecustomize.py", "usercustomize.pyc", "sitecustomize.abi3.so"] {
            let startup = dir.path().join(hook);
            fs::write(&startup, b"interpreter initialization")?;
            assert_ne!(source(&offline)?.context("stock worker with startup hook")?, baseline);
            fs::remove_file(startup)?;
        }
        #[cfg(unix)]
        {
            let link = dir.path().join("qwen_worker/linked_module");
            std::os::unix::fs::symlink(dir.path().join("portia_schemas"), &link)?;
            assert!(source(&offline)?.is_none());
            fs::remove_file(link)?;
        }
        let online = source(&["TRANSFORMERS_OFFLINE=0"])?.context("online stock launch")?;
        assert_ne!(baseline, online);
        let numerical_source = |attention, deterministic| {
            source(&[offline[0], attention, deterministic])?
                .context("literal numerical options must retain a reusable stock worker identity")
        };
        let fa2 = "PORTIA_ATTN_IMPLEMENTATION=flash_attention_2";
        let sdpa = "PORTIA_ATTN_IMPLEMENTATION=sdpa";
        let deterministic = "FLASH_ATTENTION_DETERMINISTIC=1";
        let unforced = "FLASH_ATTENTION_DETERMINISTIC=0";
        assert_ne!(numerical_source(fa2, deterministic)?, numerical_source(sdpa, deterministic)?);
        assert_ne!(numerical_source(fa2, deterministic)?, numerical_source(fa2, unforced)?);
        assert!(source(&["UNREGISTERED_VARIABLE=1"])?.is_none());
        for relative in [
            "portia_schemas/_json.py",
            "portia_schemas/capture_and_plan.py",
        ] {
            let path = dir.path().join(relative);
            fs::write(&path, b"# changed schema")?;
            assert_ne!(
                source(&offline)?.context("stock worker source")?,
                baseline,
                "{relative}"
            );
            fs::write(path, fs::read(scripts.join(relative))?)?;
        }
        Ok(())
    }

    #[test]
    fn relocated_worker_and_reference_inputs_keep_identity_only_for_matching_content_and_options(
    ) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = dir.path().join("original");
        let b = dir.path().join("relocated");
        fixture(&a)?;
        fixture(&b)?;
        let baseline = fingerprint(&a, "--deterministic")?;
        assert_eq!(fingerprint(&b, "--deterministic")?, baseline);
        assert_ne!(fingerprint(&b, "--quantized")?, baseline);
        for changed in [
            "checkpoint/model.safetensors",
            "worker/run.py",
            "worker/numerical.py",
            "evidence.json",
            "cartridge.json",
        ] {
            let file = b.join(changed);
            let original = fs::read(&file)?;
            fs::write(&file, b"changed")?;
            assert_ne!(fingerprint(&b, "--deterministic")?, baseline, "{changed}");
            fs::write(file, original)?;
        }
        let checkpoint = a.join("checkpoint");
        for invocation in [
            "ssh host run",
            "python3 run.py && other",
            "python3 \"$WORKER_SCRIPT\"",
        ] {
            let shell = ["sh".into(), "-c".into(), invocation.into()];
            assert!(
                portable_source(&shell, &RuntimeProvenance::default(), &checkpoint, "unused")?
                    .is_none()
            );
        }
        Ok(())
    }
}
