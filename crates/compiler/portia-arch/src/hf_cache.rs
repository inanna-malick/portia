//! HuggingFace Hub cache-root & snapshot directory resolution.
//!
//! Resolves RunPod / Linux / macOS HuggingFace caches in canonical Hub precedence order:
//! `HF_HUB_CACHE` -> `HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` -> `$HOME/.cache/huggingface/hub`,
//! preferring `refs/main` when it points to a complete snapshot for the requested artifacts.

use crate::model_identity::SnapshotProvenanceError;
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

fn non_empty_trimmed(val: Option<&str>) -> Option<&str> {
    val.map(str::trim).filter(|s| !s.is_empty())
}

/// Pure 4-step HuggingFace Hub cache-root precedence resolver (`HF_HUB_CACHE` ->
/// `HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` -> `$HOME/.cache/huggingface/hub`).
#[must_use]
pub fn resolve_hf_hub_cache_root_from_vars(
    hf_hub_cache: Option<&str>,
    huggingface_hub_cache: Option<&str>,
    hf_home: Option<&str>,
    home: Option<&str>,
) -> Option<PathBuf> {
    cache_roots_from_vars(hf_hub_cache, huggingface_hub_cache, hf_home, home)
        .into_iter()
        .next()
}

fn cache_roots_from_vars(
    hub: Option<&str>,
    legacy: Option<&str>,
    hf_home: Option<&str>,
    home: Option<&str>,
) -> Vec<PathBuf> {
    let home = non_empty_trimmed(home).map(Path::new);
    let mut roots = Vec::new();
    for path in [
        non_empty_trimmed(hub).map(PathBuf::from),
        non_empty_trimmed(legacy).map(PathBuf::from),
        non_empty_trimmed(hf_home).map(|root| Path::new(root).join("hub")),
        home.map(|root| root.join(".cache/huggingface/hub")),
    ]
    .into_iter()
    .flatten()
    {
        let path = match (path.strip_prefix("~"), home) {
            (Ok(rest), Some(home)) => home.join(rest),
            (Err(_), _) | (Ok(_), None) => path,
        };
        if !roots.contains(&path) {
            roots.push(path);
        }
    }
    roots
}

/// Resolve the active HuggingFace Hub cache root from process environment variables.
#[must_use]
pub fn resolve_hf_hub_cache_root() -> Option<PathBuf> {
    cache_roots().into_iter().next()
}

fn cache_roots() -> Vec<PathBuf> {
    let hf_hub_cache = std::env::var("HF_HUB_CACHE").ok();
    let huggingface_hub_cache = std::env::var("HUGGINGFACE_HUB_CACHE").ok();
    let hf_home = std::env::var("HF_HOME").ok();
    let home = std::env::var("HOME").ok();
    cache_roots_from_vars(
        hf_hub_cache.as_deref(),
        huggingface_hub_cache.as_deref(),
        hf_home.as_deref(),
        home.as_deref(),
    )
}

pub(super) fn validated_index_shards(
    dir: &Path,
) -> Result<BTreeSet<String>, SnapshotProvenanceError> {
    let path = dir.join("model.safetensors.index.json");
    let invalid = |detail| SnapshotProvenanceError::InvalidWeightIndex {
        path: path.clone(),
        detail,
    };
    let shards = safetensors_surgeon::discover_checkpoint_shards(dir)
        .map_err(|err| invalid(err.to_string()))?;
    if shards.weight_map.is_empty() {
        return Err(invalid("missing or empty weight_map object".into()));
    }
    for name in &shards.shard_filenames {
        if !name.ends_with(".safetensors") {
            return Err(invalid(format!("not a safetensors shard: {name}")));
        }
        if !dir.join(name).is_file() {
            return Err(SnapshotProvenanceError::MissingWeightShard {
                index_path: path,
                shard: name.clone(),
            });
        }
    }
    Ok(shards.shard_filenames)
}

/// An index is authoritative: a stray weight file cannot mask a missing indexed shard.
#[must_use]
pub fn has_checkpoint_weights(dir: &Path, allow_pytorch_bin: bool) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    let index = dir.join("model.safetensors.index.json");
    if index.symlink_metadata().is_ok() {
        return index.is_file() && validated_index_shards(dir).is_ok();
    }
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.filter_map(Result::ok).any(|entry| {
            let path = entry.path();
            path.extension()
                .is_some_and(|ext| ext == "safetensors" || (allow_pytorch_bin && ext == "bin"))
                && path.is_file()
        })
    })
}

/// Search each configured cache in order, including when an earlier root contains only partial snapshots.
#[must_use]
pub fn resolve_cached_snapshot_with(
    model: &str,
    has_artifacts: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    resolve_in_roots(&cache_roots(), model, has_artifacts)
}

fn resolve_in_roots(
    roots: &[PathBuf],
    model: &str,
    has_artifacts: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    roots
        .iter()
        .find_map(|root| resolve_snapshot_with(root, model, &has_artifacts))
}

fn single_component(value: &str) -> bool {
    !value.is_empty()
        && !value.contains(['/', '\\'])
        && matches!(
            Path::new(value).components().next(),
            Some(Component::Normal(_))
        )
}

/// Prefer `refs/main`, otherwise select the lexically last snapshot containing all requested artifacts.
#[must_use]
pub fn resolve_snapshot_with(
    cache_root: &Path,
    model: &str,
    has_artifacts: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let model = model.trim();
    let folder = match model.split_once('/') {
        Some((org, repo)) if single_component(org) && single_component(repo) => {
            format!("models--{org}--{repo}")
        }
        None if single_component(model) && model.starts_with("models--") => model.to_owned(),
        None if single_component(model) => format!("models--{model}"),
        Some(_) | None => return None,
    };
    let repository = cache_root.join(folder);
    let snapshots = repository.join("snapshots");
    let valid = |dir: &Path| dir.is_dir() && has_artifacts(dir);
    if let Ok(reference) = std::fs::read_to_string(repository.join("refs/main")) {
        let revision = reference.trim();
        if single_component(revision) {
            let preferred = snapshots.join(revision);
            if valid(&preferred) {
                return Some(preferred);
            }
        }
    }
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|dir| valid(dir))
        .max()
}

#[test]
fn partial_higher_priority_cache_does_not_mask_complete_lower_cache() {
    let home = tempfile::tempdir().unwrap();
    let roots = cache_roots_from_vars(
        Some("~/explicit"),
        Some("~/explicit"),
        Some("~/hf"),
        home.path().to_str(),
    );
    assert_eq!(
        roots,
        [
            home.path().join("explicit"),
            home.path().join("hf/hub"),
            home.path().join(".cache/huggingface/hub")
        ]
    );
    let revisions = roots
        .iter()
        .map(|root| root.join("models--org--model/snapshots/revision"))
        .collect::<Vec<_>>();
    for revision in &revisions {
        std::fs::create_dir_all(revision).unwrap();
        std::fs::write(revision.join("config.json"), "{}").unwrap();
        std::fs::write(
            revision.join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"part.safetensors"}}"#,
        )
        .unwrap();
    }
    for revision in &revisions[1..] {
        std::fs::write(revision.join("part.safetensors"), []).unwrap();
    }
    let resolve = || resolve_in_roots(&roots, "org/model", |dir| has_checkpoint_weights(dir, true));
    assert_eq!(resolve().as_ref(), Some(&revisions[1]));
    std::fs::remove_file(revisions[1].join("part.safetensors")).unwrap();
    assert_eq!(resolve().as_ref(), Some(&revisions[2]));
}

#[test]
fn selection_requires_all_requested_artifacts_in_one_revision() {
    let cache = tempfile::tempdir().unwrap();
    let repo = cache.path().join("models--org--model");
    let complete = repo.join("snapshots/a");
    let partial = repo.join("snapshots/z");
    for snapshot in [&complete, &partial] {
        std::fs::create_dir_all(snapshot).unwrap();
        std::fs::write(snapshot.join("config.json"), "{}").unwrap();
    }
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), "z").unwrap();
    for file in ["model.safetensors", "tokenizer.json"] {
        std::fs::write(complete.join(file), []).unwrap();
    }
    let find = || {
        resolve_snapshot_with(cache.path(), "org/model", |dir| {
            ["config.json", "tokenizer.json", "model.safetensors"]
                .iter()
                .all(|file| dir.join(file).is_file())
        })
    };
    assert_eq!(find().as_ref(), Some(&complete));
    std::fs::rename(
        complete.join("tokenizer.json"),
        partial.join("tokenizer.json"),
    )
    .unwrap();
    assert_eq!(find(), None);
}
