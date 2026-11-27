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
    let closures: [(&[&str], &[&str]); 5] = [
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
        count <= 8,
        "{} contains {count} .{extension} files; maximum is 8",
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
