#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::Path;
use std::process::{Command, Output, Stdio};

const SCRIPT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../scripts/package_portable_linux_bins.sh"
);
const OUT: &str = "-portable";
const FILES: [&str; 3] = ["portia-cli", "portia-lab", "SHA256SUMS"];

fn package(cwd: &Path, src: &str) -> Command {
    let mut command = Command::new(SCRIPT);
    command
        .current_dir(cwd)
        .args(["--src-dir", src, "--out-dir", OUT]);
    command
}

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn rejected(output: Output, reason: &str) {
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(reason), "expected {reason:?} in {stderr}");
}

#[test]
fn preflight_protects_existing_files_without_building_any_elfs() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join(OUT);
    fs::create_dir(&out).unwrap();
    let cli = out.join("portia-cli");
    let lab = out.join("portia-lab");
    fs::write(&cli, b"old CLI").unwrap();
    fs::write(&lab, b"old lab").unwrap();
    let check = |path: &Path| {
        rejected(
            package(root.path(), "missing-source").output().unwrap(),
            path.to_str().unwrap(),
        );
        assert_eq!(fs::read(&cli).unwrap(), b"old CLI");
        assert_eq!(fs::read(&lab).unwrap(), b"old lab");
    };
    let sums = out.join("SHA256SUMS");
    fs::create_dir(&sums).unwrap();
    check(&sums);
    fs::remove_dir(&sums).unwrap();
    symlink("missing", &sums).unwrap();
    check(&sums);
    assert!(sums.is_symlink());
    fs::remove_file(&sums).unwrap();
    let unrelated = out.join(".notes");
    fs::write(&unrelated, b"private notes").unwrap();
    check(&unrelated);
    assert_eq!(fs::read(unrelated).unwrap(), b"private notes");
    let target = root.path().join("dedicated");
    fs::create_dir(&target).unwrap();
    fs::write(target.join(FILES[0]), b"do not replace").unwrap();
    symlink(&target, root.path().join("link")).unwrap();
    for spelling in ["link", "link/.", "link/.//./"] {
        rejected(
            Command::new(SCRIPT)
                .current_dir(root.path())
                .args(["--src-dir", "missing-source", "--out-dir", spelling])
                .output()
                .unwrap(),
            "Not a writable package directory",
        );
        assert_eq!(fs::read(target.join(FILES[0])).unwrap(), b"do not replace");
    }
}

fn elf_tools_available() -> bool {
    for tool in ["cc", "patchelf", "ldd", "sha256sum"] {
        if Command::new(tool).arg("--version").output().is_err() {
            eprintln!("real ELF packaging test requires {tool}");
            return false;
        }
    }
    true
}

#[test]
fn invalid_parent_cannot_redirect_publication_to_an_existing_package() {
    let root = tempfile::tempdir().unwrap();
    let out = root.path().join(OUT);
    fs::create_dir(&out).unwrap();
    for name in FILES {
        fs::write(out.join(name), name).unwrap();
    }
    let before = generation(&out);
    fs::write(root.path().join("Cargo.toml"), b"regular file").unwrap();
    let output = Command::new(SCRIPT)
        .current_dir(root.path())
        .args(["--out-dir", &format!("Cargo.toml/../{OUT}")])
        .output()
        .unwrap();
    rejected(output, "Invalid output parent");
    assert_eq!(generation(&out), before);
}

fn exchange_available() -> bool {
    let help = success(Command::new("mv").arg("--help").output().unwrap());
    if !help.contains("--exchange") || !help.contains("--no-copy") {
        eprintln!("real ELF packaging test requires GNU mv with atomic exchange support");
        return false;
    }
    true
}

fn build_pair(dir: &Path, code: &str, link: &[&str]) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("main.c"), code).unwrap();
    success(
        Command::new("cc")
            .current_dir(dir)
            .arg("main.c")
            .args(link)
            .args(["-o", FILES[0]])
            .output()
            .unwrap(),
    );
    fs::copy(dir.join(FILES[0]), dir.join(FILES[1])).unwrap();
    fs::write(
        dir.join("static_stub.s"),
        ".globl _start\n_start:\n    mov $60, %eax\n    xor %edi, %edi\n    syscall\n",
    )
    .unwrap();
    success(
        Command::new("cc")
            .current_dir(dir)
            .args(["-nostdlib", "-static", "static_stub.s", "-o", "pueue"])
            .output()
            .unwrap(),
    );
    fs::copy(dir.join("pueue"), dir.join("pueued")).unwrap();
}

fn generation(out: &Path) -> [Vec<u8>; 3] {
    FILES.map(|name| fs::read(out.join(name)).unwrap())
}

fn package_with_mv(cwd: &Path, src: &str, shim: &str) -> Command {
    let real = success(
        Command::new("sh")
            .args(["-c", "command -v mv"])
            .output()
            .unwrap(),
    );
    let path = cwd.join("mv");
    fs::write(
        &path,
        format!("#!/usr/bin/env bash\nset -eu\n{shim}\nexec \"$REAL_MV\" \"$@\"\n"),
    )
    .unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    let mut paths = vec![cwd.to_owned()];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    let mut cmd = package(cwd, src);
    cmd.env("PATH", std::env::join_paths(paths).unwrap())
        .env("REAL_MV", real.trim_end());
    cmd
}

#[test]
fn fresh_package_does_not_need_exchange_and_replacement_checks_support_first() {
    if !elf_tools_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let cwd = root.path();
    build_pair(&cwd.join("src"), "int main(void) { return 0; }", &[]);
    let old_mv = r#"for arg do case "$arg" in --exchange|--no-copy) exit 2 ;; esac; done"#;
    success(package_with_mv(cwd, "src", old_mv).output().unwrap());
    let out = cwd.join(OUT);
    let before = generation(&out);
    fs::rename(&out, cwd.join("first-package")).unwrap();
    fs::create_dir(&out).unwrap();
    fs::set_permissions(&out, fs::Permissions::from_mode(0o750)).unwrap();
    success(package_with_mv(cwd, "src", old_mv).output().unwrap());
    assert_eq!(generation(&out), before);
    assert_eq!(fs::metadata(&out).unwrap().mode() & 0o777, 0o750);
    rejected(
        package_with_mv(cwd, "absent-source", old_mv)
            .output()
            .unwrap(),
        "fresh --out-dir",
    );
    assert_eq!(generation(&out), before);
    assert!(!fs::read_dir(cwd).unwrap().any(|entry| entry
        .unwrap()
        .file_name()
        .as_encoded_bytes()
        .starts_with(b".exchange.")));
}

#[test]
fn real_elf_generations_survive_competing_publishers_and_a_failed_exchange() {
    if !elf_tools_available() || !exchange_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let cwd = root.path();
    let out = cwd.join(OUT);
    build_pair(&cwd.join("first"), "int main(void) { return 1; }", &[]);
    build_pair(&cwd.join("second"), "int main(void) { return 2; }", &[]);
    success(package(cwd, "first").output().unwrap());
    let first = generation(&out);
    let inode = fs::metadata(&out).unwrap().ino();
    success(package(cwd, "second").output().unwrap());
    let second = generation(&out);
    assert_ne!(first[0], second[0]);
    assert_ne!(inode, fs::metadata(&out).unwrap().ino());

    let writers =
        ["first", "second"].map(|src| package(cwd, src).stderr(Stdio::piped()).spawn().unwrap());
    for writer in writers {
        success(writer.wait_with_output().unwrap());
    }
    let before = generation(&out);
    assert!(before == first || before == second);
    for bin in &FILES[..2] {
        let interp = success(
            Command::new("patchelf")
                .arg("--print-interpreter")
                .arg(out.join(bin))
                .output()
                .unwrap(),
        );
        assert_eq!(interp.trim_end(), "/lib64/ld-linux-x86-64.so.2");
    }
    success(
        Command::new("sha256sum")
            .current_dir(&out)
            .args(["--check", FILES[2]])
            .output()
            .unwrap(),
    );

    let other = if before == first { "second" } else { "first" };
    let failing_mv = r#"if [[ ${!#} == */-portable ]]; then echo 'injected publication failure' >&2; exit 1; fi"#;
    rejected(
        package_with_mv(cwd, other, failing_mv).output().unwrap(),
        "injected publication failure",
    );
    assert_eq!(generation(&out), before);

    let add_notes = r#"if [[ ${!#} == */-portable ]]; then echo 'keep me' > "${!#}/.notes"; fi"#;
    let output = package_with_mv(cwd, other, add_notes).output().unwrap();
    let displaced = fs::read_dir(cwd)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|entry| entry.join(".notes").exists())
        .expect("late file must survive exchange");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains(&format!(
            "Warning: leftover files preserved in {}",
            displaced.display()
        )),
        "{stderr}"
    );
    assert_eq!(fs::read(displaced.join(".notes")).unwrap(), b"keep me\n");
    assert_eq!(
        generation(&out),
        if other == "first" { first } else { second }
    );
}

#[test]
fn host_library_path_cannot_make_a_nonstandard_dependency_portable() {
    if !elf_tools_available() {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let cwd = root.path();
    let src = cwd.join("src");
    fs::create_dir(&src).unwrap();
    fs::write(src.join("fixture.c"), "int fixture(void) { return 0; }").unwrap();
    success(
        Command::new("cc")
            .current_dir(&src)
            .args([
                "-shared",
                "-fPIC",
                "fixture.c",
                "-Wl,-soname,libfixture.so.1",
                "-o",
                "libfixture.so.1",
            ])
            .output()
            .unwrap(),
    );
    build_pair(
        &src,
        "int fixture(void); int main(void) { return fixture(); }",
        &["-L.", "-l:libfixture.so.1"],
    );
    let resolved = success(
        Command::new("ldd")
            .env("LD_LIBRARY_PATH", &src)
            .arg(src.join(FILES[0]))
            .output()
            .unwrap(),
    );
    assert!(
        resolved.contains(&format!(
            "libfixture.so.1 => {}",
            src.join("libfixture.so.1").display()
        )),
        "{resolved}"
    );
    rejected(
        package(cwd, "src")
            .env("LD_LIBRARY_PATH", src)
            .output()
            .unwrap(),
        "libfixture.so.1",
    );
    assert!(!cwd.join(OUT).exists());
}

fn git_fixture(cwd: &Path, args: &[&str]) {
    success(
        Command::new("git")
            .current_dir(cwd)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .args(args)
            .output()
            .unwrap(),
    );
}

#[test]
fn scripts_only_stages_scripts_and_grammars_with_zero_elfs_and_atomic_exchange() {
    let root = tempfile::tempdir().unwrap();
    let cwd = root.path();
    let repo = cwd.join("repo");
    fs::create_dir(&repo).unwrap();
    git_fixture(&repo, &["init", "--template="]);
    let included = [
        "scripts/worker.py",
        "scripts/qwen_worker/mod.py",
        "scripts/qwen_worker/odd\nname.json",
        "grammars/portable_sql_expr_core.lark",
    ];
    let excluded = [
        "scripts/tests/fixture.json",
        "scripts/test_top.py",
        "scripts/qwen_worker/test_nested.py",
        "scripts/qwen_worker/tests/fixture.json",
        "scripts/qwen_worker/__pycache__/embedded.py",
        "scripts/bench_qwen_frontier.py",
        "scripts/tracked.pyc",
        "grammars/not_grammar.json",
    ];
    for file in included.iter().chain(excluded.iter()) {
        let path = repo.join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"fixture\n").unwrap();
    }
    git_fixture(&repo, &["add", "."]);
    for file in ["scripts/untracked.pyc", "scripts/untracked.py"] {
        fs::write(repo.join(file), b"untracked").unwrap();
    }
    let scripts = |mut command: Command| {
        command.args(["--repo-root", "repo", "--scripts-only"]);
        command
    };
    let pack = || scripts(package(cwd, "absent-dir")).output().unwrap();
    let out = cwd.join(OUT);
    success(pack());
    let verify = || {
        let mut top = fs::read_dir(&out)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        top.sort_unstable();
        assert_eq!(top, ["SHA256SUMS", "grammars", "scripts"]);
        for file in included {
            let data = fs::read(out.join(file)).unwrap();
            assert!(!data.starts_with(b"\x7fELF"));
        }
        for file in excluded
            .into_iter()
            .chain(["scripts/untracked.pyc", "scripts/untracked.py"])
        {
            assert!(!out.join(file).exists(), "{file}");
        }
        let checks = success(
            Command::new("sha256sum")
                .current_dir(&out)
                .args(["--check", "SHA256SUMS"])
                .output()
                .unwrap(),
        );
        assert_eq!(checks.lines().count(), included.len(), "{checks}");
        fs::read(out.join("SHA256SUMS")).unwrap()
    };
    let first = verify();

    let disguised_elf = "scripts/qwen_worker/odd\nelf.py";
    fs::write(repo.join(disguised_elf), b"\x7fELF\0").unwrap();
    git_fixture(&repo, &["add", "--", disguised_elf]);
    rejected(pack(), "ELF content in tracked runtime file");
    assert_eq!(verify(), first);
    git_fixture(&repo, &["rm", "-f", "--", disguised_elf]);

    let conflict = scripts(package(cwd, "absent-dir"))
        .arg("--with-scripts")
        .output()
        .unwrap();
    assert_eq!(conflict.status.code(), Some(2));

    if exchange_available() {
        let inode = fs::metadata(&out).unwrap().ino();
        success(pack());
        assert_ne!(fs::metadata(&out).unwrap().ino(), inode);
        assert_eq!(verify(), first);
        assert!(!fs::read_dir(cwd).unwrap().any(|entry| entry
            .unwrap()
            .file_name()
            .as_encoded_bytes()
            .starts_with(b".package.")));

        fs::write(repo.join(included[0]), b"updated\n").unwrap();
        let add_notes = r#"if [[ ${!#} == */-portable ]]; then
            echo 'keep me' > "${!#}/scripts/.late"
        fi"#;
        let output = scripts(package_with_mv(cwd, "absent-dir", add_notes))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        success(output);
        let displaced = fs::read_dir(cwd)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|entry| entry.join("scripts/.late").exists())
            .expect("late nested file must survive exchange");
        assert!(stderr.contains(&format!(
            "Warning: leftover files preserved in {}",
            displaced.display()
        )));
        assert_eq!(
            fs::read(displaced.join("scripts/.late")).unwrap(),
            b"keep me\n"
        );
        assert!(!displaced.join("grammars").exists());
        assert!(!displaced.join("SHA256SUMS").exists());
        assert_eq!(fs::read(out.join(included[0])).unwrap(), b"updated\n");
        assert_ne!(verify(), first);
    }

    for name in ["portia-cli", "portia-lab", "bin", ".notes"] {
        fs::write(out.join(name), b"do not replace").unwrap();
        rejected(pack(), "Unrelated package entry");
        assert_eq!(fs::read(out.join(name)).unwrap(), b"do not replace");
        fs::remove_file(out.join(name)).unwrap();
    }
    fs::remove_dir_all(out.join("grammars")).unwrap();
    symlink(repo.join("grammars"), out.join("grammars")).unwrap();
    rejected(pack(), "Not a package directory");
    assert!(out.join("grammars").is_symlink());
}
