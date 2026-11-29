//! Checkpoint-weight artifact policy for the shared HF cache resolver.
use portia_arch::hf_cache::resolve_snapshot_with;
pub use portia_arch::hf_cache::{resolve_hf_hub_cache_root, resolve_hf_hub_cache_root_from_vars};
use std::path::{Path, PathBuf};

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

#[must_use]
pub fn resolve_hf_snapshot_in_cache_root(cache_root: &Path, model: &str) -> Option<PathBuf> {
    resolve_snapshot_with(cache_root, model, is_valid_hf_snapshot_dir)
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
