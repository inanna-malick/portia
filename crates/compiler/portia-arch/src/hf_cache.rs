//! HuggingFace Hub cache-root & snapshot directory resolution.
//!
//! Resolves RunPod / Linux / macOS HuggingFace caches in canonical Hub precedence order:
//! `HF_HUB_CACHE` -> `HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` -> `$HOME/.cache/huggingface/hub`,
//! preferring `refs/main` when it points to a complete snapshot for the requested artifacts.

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
    if let Some(hub) = non_empty_trimmed(hf_hub_cache) {
        return Some(PathBuf::from(hub));
    }
    if let Some(hub) = non_empty_trimmed(huggingface_hub_cache) {
        return Some(PathBuf::from(hub));
    }
    if let Some(hf_root) = non_empty_trimmed(hf_home) {
        return Some(PathBuf::from(hf_root).join("hub"));
    }
    non_empty_trimmed(home).map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
}

/// Resolve the active HuggingFace Hub cache root from process environment variables.
#[must_use]
pub fn resolve_hf_hub_cache_root() -> Option<PathBuf> {
    let hf_hub_cache = std::env::var("HF_HUB_CACHE").ok();
    let huggingface_hub_cache = std::env::var("HUGGINGFACE_HUB_CACHE").ok();
    let hf_home = std::env::var("HF_HOME").ok();
    let home = std::env::var("HOME").ok();
    resolve_hf_hub_cache_root_from_vars(
        hf_hub_cache.as_deref(),
        huggingface_hub_cache.as_deref(),
        hf_home.as_deref(),
        home.as_deref(),
    )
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
        None if single_component(model) => model.to_owned(),
        _ => return None,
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
