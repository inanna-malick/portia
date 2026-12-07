use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Deserialize)]
struct Metadata {
    workspace_root: PathBuf,
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    manifest_path: PathBuf,
    dependencies: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    kind: Option<String>,
    path: Option<PathBuf>,
}

fn tier<'a>(package: &'a Package, crates: &Path) -> &'a str {
    let mut parts = package.manifest_path.strip_prefix(crates).unwrap().iter();
    let tier = parts.next().unwrap().to_str().unwrap();
    assert!(matches!(
        tier,
        "foundation" | "compiler" | "runtime" | "cartridges" | "worlds"
    ));
    assert_eq!(parts.next().unwrap(), package.name.as_str());
    assert_eq!(parts.next().unwrap(), "Cargo.toml");
    assert_eq!(parts.next(), None);
    tier
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RuntimeRole {
    Substrate,
    SessionShell,
    CliEntrypoint,
}

impl RuntimeRole {
    fn of(name: &str) -> Self {
        match name {
            "portia-runtime" | "portia-sandbox" => Self::Substrate,
            "portia-rpc" | "portia-tui" => Self::SessionShell,
            "portia-cli" => Self::CliEntrypoint,
            _ => panic!("assign a RuntimeRole to {name}"),
        }
    }
}

fn allows(source: &str, from: &str, target: &str, to: &str) -> bool {
    match from {
        "foundation" => to == "foundation",
        "compiler" if source == "portia-arch" => to == "foundation",
        "compiler" => matches!(to, "foundation" | "compiler"),
        "runtime" => {
            let role = RuntimeRole::of(source);
            match to {
                "foundation" => true,
                "compiler" => target == "portia-arch" || role == RuntimeRole::CliEntrypoint,
                "runtime" => RuntimeRole::of(target) <= role,
                "cartridges" => {
                    role == RuntimeRole::CliEntrypoint
                        || (role == RuntimeRole::SessionShell && target == "portia-sql")
                }
                _ => false,
            }
        }
        "cartridges" | "worlds" => {
            matches!(to, "foundation" | "compiler" | "cartridges")
                || (to == "runtime" && RuntimeRole::of(target) == RuntimeRole::Substrate)
                || (to == "worlds" && from == "worlds")
        }
        _ => false,
    }
}

fn closure_violations(roots: &[&str], forbidden: &[&str]) -> Vec<String> {
    assert!(!roots.is_empty());
    let mut cargo = Command::new(env!("CARGO"));
    cargo.current_dir(env!("CARGO_MANIFEST_DIR")).args([
        "tree",
        "--locked",
        "--edges",
        "no-dev",
        "--target",
        "all",
        "--all-features",
        "--prefix",
        "none",
        "--format",
        "{p}",
        "--color",
        "never",
    ]);
    for root in roots {
        cargo.args(["-p", root]);
    }
    let output = cargo.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let tree = String::from_utf8(output.stdout).unwrap();
    let reached: BTreeSet<_> = tree
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    for root in roots {
        assert!(reached.contains(root), "missing root {root} in cargo tree");
    }
    forbidden
        .iter()
        .filter(|&&name| reached.contains(name))
        .map(|name| format!("{roots:?} reach forbidden package {name}"))
        .collect()
}

#[test]
fn workspace_normal_dependencies_respect_tiers() {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--no-deps", "--locked", "--format-version", "1"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Metadata = serde_json::from_slice(&output.stdout).unwrap();
    let crates = metadata.workspace_root.join("crates");
    let mut packages = BTreeMap::new();
    for package in &metadata.packages {
        packages.insert(
            package.manifest_path.parent().unwrap(),
            (package, tier(package, &crates)),
        );
    }
    let mut violations = Vec::new();
    for (package, from) in packages.values() {
        for dependency in &package.dependencies {
            if dependency.kind.is_some() {
                if dependency.kind.as_deref() == Some("dev")
                    && dependency.name == "portia-compiler"
                    && matches!(
                        package.name.as_str(),
                        "portia-runtime" | "portia-rpc" | "portia-tui"
                    )
                {
                    violations.push(format!("{} -> {} (dev)", package.name, dependency.name));
                }
                continue;
            }
            if let Some(path) = &dependency.path {
                let (other, to) = packages[path.as_path()];
                if !allows(&package.name, from, &other.name, to) {
                    violations.push(format!("{from}/{} -> {to}/{}", package.name, other.name));
                }
            }
        }
    }
    let mut solver_free = Vec::new();
    let mut worlds = Vec::new();
    for (package, tier) in packages.values() {
        let name = package.name.as_str();
        if *tier == "foundation"
            || name == "portia-arch"
            || (*tier == "runtime" && RuntimeRole::of(name) != RuntimeRole::CliEntrypoint)
        {
            solver_free.push(name);
        }
        if *tier == "worlds" {
            worlds.push(name);
        }
    }
    let closures: [(&[&str], &[&str]); 6] = [
        (&["portia-core"], &["sqlparser"]),
        (
            &solver_free,
            &[
                "portia-compiler",
                "portia-compiler-inkling",
                "portia-numerics",
                "portia-tensor-vm",
                "clarabel",
                "faer",
            ],
        ),
        (
            &["portia-wsm"],
            &[
                "portia-sql",
                "portia-exo",
                "portia-sandbox",
                "jj-lib",
                "gix",
                "sqlx",
            ],
        ),
        (&["portia-cli"], &worlds),
        (
            &["portia-tensor-vm"],
            &[
                "portia-compiler",
                "portia-compiler-inkling",
                "portia-numerics",
                "clarabel",
                "faer",
            ],
        ),
        (
            &["portia-worlds-extra"],
            &["portia-sql", "portia-exo", "sqlx"],
        ),
    ];
    std::thread::scope(|scope| {
        let checks = closures
            .map(|(roots, forbidden)| scope.spawn(move || closure_violations(roots, forbidden)));
        for check in checks {
            violations.extend(check.join().unwrap());
        }
    });
    assert!(
        violations.is_empty(),
        "forbidden dependencies:\n{}",
        violations.join("\n")
    );
}

// Movable visibility tripwire ceiling per source directory.
const MAX_SOURCE_FILES_PER_DIR: usize = 8;

fn check_directory(dir: &Path, extension: &str, in_source: bool) {
    let mut count = 0;
    for entry in dir.read_dir().unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            let name = entry.file_name();
            if name.as_encoded_bytes().starts_with(b".")
                || name == "target"
                || name == "__pycache__"
            {
                continue;
            }
            check_directory(
                &entry.path(),
                extension,
                in_source || entry.file_name() == "src",
            );
        } else if in_source && entry.path().extension().is_some_and(|ext| ext == extension) {
            count += 1;
        }
    }
    assert!(
        count <= MAX_SOURCE_FILES_PER_DIR,
        "{} contains {count} .{extension} files (ceiling {MAX_SOURCE_FILES_PER_DIR}); \
         movable visibility tripwire: exists to make growth visible; carve a focused \
         submodule directory or bump with a 1-line rationale comment for intentional \
         structural changes rather than golfing production code",
        dir.display()
    );
}

#[test]
fn source_directories_have_at_most_eight_files_per_language() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap();
    check_directory(&root.join("crates"), "rs", false);
    check_directory(&root.join("scripts"), "py", true);
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() {
        return;
    }
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() {
            if !entry.file_name().as_encoded_bytes().starts_with(b".") {
                collect_files_recursive(&path, out);
            }
        } else if entry.file_type().unwrap().is_file() {
            out.push(path);
        }
    }
}

fn extract_markdown_link_targets_outside_code(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut targets = Vec::new();
    let mut i = 0usize;
    let mut in_code = false;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            in_code = !in_code;
            i += 1;
            continue;
        }
        if !in_code && bytes[i] == b']' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            let start = i + 2;
            let mut end = start;
            let mut depth = 1usize;
            while end < bytes.len() && depth > 0 {
                match bytes[end] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                if depth > 0 {
                    end += 1;
                }
            }
            if depth == 0 && end > start {
                targets.push(&line[start..end]);
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    targets
}

#[test]
fn docs_and_notebooks_have_valid_relative_links_and_no_local_paths() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .unwrap();
    let mut md_files = BTreeSet::new();
    for top in ["README.md", "LLMs.txt"] {
        let p = root.join(top);
        if p.is_file() {
            md_files.insert(p);
        }
    }
    let entries = ignore::WalkBuilder::new(root)
        .standard_filters(false)
        .git_ignore(true)
        .require_git(false)
        .follow_links(false)
        .filter_entry(|entry| entry.file_name() != ".git")
        .build();
    for entry in entries {
        let entry = entry.expect("walk repository maps");
        if entry.file_name() == "AGENTS.md" && entry.file_type().is_some_and(|kind| kind.is_file())
        {
            md_files.insert(entry.into_path());
        }
    }
    let mut docs_all = Vec::new();
    collect_files_recursive(&root.join("docs"), &mut docs_all);
    docs_all.sort();
    for p in &docs_all {
        if p.extension().and_then(|s| s.to_str()) == Some("md") {
            md_files.insert(p.clone());
        }
    }

    let mut broken_links = Vec::new();
    for md_path in &md_files {
        let text = std::fs::read_to_string(md_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", md_path.display()));
        let parent = md_path.parent().unwrap();
        let mut in_fence = false;
        for (line_idx, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("```") {
                in_fence = !in_fence;
                continue;
            }
            if in_fence {
                continue;
            }
            for raw_target in extract_markdown_link_targets_outside_code(line) {
                let token = raw_target
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c| c == '<' || c == '>');
                if token.is_empty()
                    || token.starts_with("http://")
                    || token.starts_with("https://")
                    || token.starts_with("mailto:")
                    || token.starts_with('#')
                {
                    continue;
                }
                let rel_part = token
                    .split('#')
                    .next()
                    .unwrap_or("")
                    .split('?')
                    .next()
                    .unwrap_or("");
                if rel_part.is_empty() {
                    continue;
                }
                if !parent.join(rel_part).exists() {
                    broken_links.push(format!(
                        "{}:{} -> {}",
                        md_path.strip_prefix(root).unwrap().display(),
                        line_idx + 1,
                        raw_target
                    ));
                }
            }
        }
    }
    assert!(
        broken_links.is_empty(),
        "broken relative markdown links:\n{}",
        broken_links.join("\n")
    );

    let mut local_path_files = docs_all;
    collect_files_recursive(&root.join("notebooks"), &mut local_path_files);
    local_path_files.sort();
    let mut local_path_hits = Vec::new();
    let home_needle = concat!("/", "home", "/");
    let srv_needle = concat!("/", "srv", "/");
    for p in &local_path_files {
        if let Ok(txt) = std::fs::read_to_string(p) {
            for (line_idx, line) in txt.lines().enumerate() {
                if line.contains(home_needle) || line.contains(srv_needle) {
                    local_path_hits.push(format!(
                        "{}:{}",
                        p.strip_prefix(root).unwrap().display(),
                        line_idx + 1
                    ));
                }
            }
        }
    }
    assert!(
        local_path_hits.is_empty(),
        "forbidden local filesystem paths found in docs/ or notebooks/:\n{}",
        local_path_hits.join("\n")
    );
}
