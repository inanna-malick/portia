//! HuggingFace Hub cache-root & snapshot directory resolution (`numerics::hf_cache`).
//!
//! Resolves RunPod / Linux / macOS HuggingFace caches in canonical Hub precedence order:
//! `HF_HUB_CACHE` -> `HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` -> `$HOME/.cache/huggingface/hub`,
//! preferring `refs/main` when it points to a complete snapshot (`config.json` + `.safetensors` / index).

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

/// Return `true` when `dir` contains `config.json` and either `model.safetensors.index.json`
/// or at least one `.safetensors` weight file (following HF Hub blob symlinks).
#[must_use]
pub fn is_valid_hf_snapshot_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors.index.json").is_file() {
        return true;
    }
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.filter_map(Result::ok).any(|entry| {
            let p = entry.path();
            p.extension().is_some_and(|ext| ext == "safetensors") && p.is_file()
        })
    })
}

fn is_single_normal_component(rev: &str) -> bool {
    let mut comps = Path::new(rev).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

/// Resolve a HuggingFace repository snapshot inside an explicit `cache_root`.
#[must_use]
pub fn resolve_hf_snapshot_in_cache_root(cache_root: &Path, repo_dir_name: &str) -> Option<PathBuf> {
    let trimmed = repo_dir_name.trim();
    let hub_dir = if trimmed.starts_with("models--") {
        trimmed.to_string()
    } else if let Some((org, repo)) = trimmed.split_once('/') {
        format!("models--{org}--{repo}")
    } else {
        trimmed.to_string()
    };
    let repo_dir = cache_root.join(hub_dir);
    let snaps_dir = repo_dir.join("snapshots");
    if !snaps_dir.is_dir() {
        return None;
    }
    if let Ok(raw_ref) = std::fs::read_to_string(repo_dir.join("refs/main")) {
        let rev = raw_ref.trim();
        if is_single_normal_component(rev) {
            let preferred = snaps_dir.join(rev);
            if is_valid_hf_snapshot_dir(&preferred) {
                return Some(preferred);
            }
        }
    }
    let mut valid_dirs: Vec<PathBuf> = std::fs::read_dir(snaps_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| is_valid_hf_snapshot_dir(p))
        .collect();
    valid_dirs.sort();
    valid_dirs.pop()
}

/// Locate the active cached HuggingFace snapshot directory for `repo_dir_name`
/// (`"models--Qwen--Qwen3.5-0.8B-Base"` or `"Qwen/Qwen3.5-0.8B-Base"`).
#[must_use]
pub fn find_latest_hf_snapshot(repo_dir_name: &str) -> Option<PathBuf> {
    let cache_root = resolve_hf_hub_cache_root()?;
    resolve_hf_snapshot_in_cache_root(&cache_root, repo_dir_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_hub_cache_precedence_matches_huggingface_hub_spec() {
        assert_eq!(
            resolve_hf_hub_cache_root_from_vars(
                Some("/runpod-volume/hf_hub"),
                Some("/alt/hub"),
                Some("/workspace/hf"),
                Some("/root"),
            ),
            Some(PathBuf::from("/runpod-volume/hf_hub"))
        );
        assert_eq!(
            resolve_hf_hub_cache_root_from_vars(
                Some("  "),
                Some("/alt/hub"),
                Some("/workspace/hf"),
                Some("/root"),
            ),
            Some(PathBuf::from("/alt/hub"))
        );
        assert_eq!(
            resolve_hf_hub_cache_root_from_vars(None, None, Some("/workspace/hf"), Some("/root")),
            Some(PathBuf::from("/workspace/hf/hub"))
        );
        assert_eq!(
            resolve_hf_hub_cache_root_from_vars(None, None, Some(""), Some("/home/inanna")),
            Some(PathBuf::from("/home/inanna/.cache/huggingface/hub"))
        );
    }

    #[test]
    fn snapshot_resolution_prefers_valid_refs_main_and_skips_incomplete_dirs() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let repo = tmp.path().join("models--Qwen--Qwen3.5-9B-Base");
        let snaps = repo.join("snapshots");
        let refs = repo.join("refs");
        std::fs::create_dir_all(&snaps).unwrap();
        std::fs::create_dir_all(&refs).unwrap();

        let snap_ref = snaps.join("1111aaaa");
        std::fs::create_dir_all(&snap_ref).unwrap();
        std::fs::write(snap_ref.join("config.json"), b"{}").unwrap();
        std::fs::write(snap_ref.join("model.safetensors.index.json"), b"{}").unwrap();

        let snap_other_valid = snaps.join("8888bbbb");
        std::fs::create_dir_all(&snap_other_valid).unwrap();
        std::fs::write(snap_other_valid.join("config.json"), b"{}").unwrap();
        std::fs::write(snap_other_valid.join("model.safetensors"), b"stub").unwrap();

        let snap_incomplete = snaps.join("zzzz9999");
        std::fs::create_dir_all(&snap_incomplete).unwrap();
        std::fs::write(snap_incomplete.join("config.json"), b"{}").unwrap();

        std::fs::write(refs.join("main"), "1111aaaa\n").unwrap();
        assert_eq!(
            resolve_hf_snapshot_in_cache_root(tmp.path(), "Qwen/Qwen3.5-9B-Base"),
            Some(snap_ref)
        );

        // Stale or path-traversal `refs/main` falls back to latest valid snapshot, skipping `zzzz9999`:
        std::fs::write(refs.join("main"), "../outside").unwrap();
        assert_eq!(
            resolve_hf_snapshot_in_cache_root(tmp.path(), "models--Qwen--Qwen3.5-9B-Base"),
            Some(snap_other_valid)
        );
    }
}
