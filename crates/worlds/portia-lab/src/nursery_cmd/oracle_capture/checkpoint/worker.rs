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

fn package(root: &Path, dir: &Path, files: &mut BTreeMap<PathBuf, String>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() && path.join("__init__.py").is_file() {
            package(root, &path, files)?;
        } else if path.extension().is_some_and(|ext| ext == "py") && path.is_file() {
            files.insert(
                path.strip_prefix(root)?.to_owned(),
                hash_local_file_sha256(&path)?.0,
            );
        }
    }
    Ok(())
}

const ENVIRONMENT: &[&str] = &[
    "PORTIA_ALLOW_WIND_TUNNEL",
    "PORTIA_CARTRIDGE_JSON",
    "PORTIA_CLI_BIN",
    "PORTIA_DEVICE",
    "PORTIA_DISABLE_TORCH_COMPILE",
    "PORTIA_DTYPE",
    "PORTIA_EXPERT_GPU_CACHE_MB",
    "PORTIA_LAZY_EXPERTS",
    "PORTIA_PLACEMENT_EVIDENCE_PATH",
    "PORTIA_PLACEMENT_EVIDENCE_SHA256",
    "PORTIA_RECURRENT_SHUTTER_SHA256",
    "PORTIA_REQUIRE_CAUSAL_CONV1D",
    "CUDA_VISIBLE_DEVICES",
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

fn setting(name: &str, value: &str, checkpoint: &Path) -> Result<Option<Argument>> {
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
    let mut environment = BTreeMap::new();
    for &name in ENVIRONMENT {
        if let Some(value) = std::env::var_os(name) {
            let Some(value) = setting(
                name,
                value.to_str().context("non-UTF-8 worker setting")?,
                &checkpoint,
            )?
            else {
                return Ok(None);
            };
            environment.insert(name.to_owned(), value);
        }
    }
    if words.peek().is_some_and(|s| s.as_str() == "env") {
        words.next();
        while let Some((name, val)) = words.peek().and_then(|w| w.split_once('=')) {
            if !ENVIRONMENT.contains(&name) {
                return Ok(None);
            }
            let Some(value) = setting(name, val, &checkpoint)? else {
                return Ok(None);
            };
            environment.insert(name.to_owned(), value);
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
    if !script.is_file() || !script.extension().is_some_and(|ext| ext == "py") {
        return Ok(None);
    }
    arguments.push(file(script)?);
    let root = script.canonicalize()?;
    let root = root.parent().context("worker entrypoint has no parent")?;
    let mut files = BTreeMap::new();
    if script
        .file_name()
        .is_some_and(|name| name == "portia_qwen_stdio_worker.py")
    {
        for name in ["worker_common", "qwen_worker", "portia_schemas"] {
            package(root, &root.join(name), &mut files)?;
        }
    } else {
        package(root, root, &mut files)?;
    }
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
            fs::copy(scripts.join(relative), path)?;
        }
        let checkpoint = dir.path().join("checkpoint");
        fs::create_dir(&checkpoint)?;
        let source = |setting: &str| {
            let launch = [
                "env".into(),
                "HF_HUB_OFFLINE=1".into(),
                setting.into(),
                "python3".into(),
                dir.path().join(entry).display().to_string(),
            ];
            portable_source(
                &launch,
                &RuntimeProvenance::default(),
                &checkpoint,
                "installed",
            )
        };
        let offline = "TRANSFORMERS_OFFLINE=1";
        let baseline = source(offline)?.context("offline stock launch must be reusable")?;
        let online = source("TRANSFORMERS_OFFLINE=0")?.context("online stock launch")?;
        assert_ne!(baseline, online);
        assert!(source("UNREGISTERED_VARIABLE=1")?.is_none());
        for relative in [
            "portia_schemas/_json.py",
            "portia_schemas/capture_and_plan.py",
        ] {
            let path = dir.path().join(relative);
            fs::write(&path, b"# changed schema")?;
            assert_ne!(
                source(offline)?.context("stock worker source")?,
                baseline,
                "{relative}"
            );
            fs::copy(scripts.join(relative), path)?;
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
