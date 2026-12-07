#!/usr/bin/env bash
set -euo pipefail
src=target/release pueue_dir= out=target/portable-linux-x86_64 interp=/lib64/ld-linux-x86-64.so.2
with_scripts=false scripts_only=false repo_root= published=false
rust_bins=(portia-cli portia-lab) static_bins=(pueue pueued)
all_bins=(portia-cli portia-lab pueue pueued) exchange=() entries=() displaced=()
die() { echo "$*" >&2; exit 1; }
usage() {
    echo "Usage: ${0##*/} [--src-dir DIR] [--pueue-dir DIR] [--out-dir DIR] [--repo-root DIR] [--with-scripts | --scripts-only]"
}
while (($#)); do
    case $1 in
        --src-dir|--pueue-dir|--out-dir|--repo-root)
            [[ -n ${2:-} && $2 != --* ]] || { usage >&2; exit 2; }
            case $1 in
                --src-dir) src=$2 ;;
                --pueue-dir) pueue_dir=$2 ;;
                --out-dir) out=$2 ;;
                --repo-root) repo_root=$2 ;;
            esac
            shift 2 ;;
        --scripts-only) scripts_only=true; shift ;;
        --with-scripts) with_scripts=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if "$scripts_only" && "$with_scripts"; then usage >&2; exit 2; fi
[[ $out == /* ]] || out=$PWD/$out
while [[ $out != / && ( $out == */ || $out == */. ) ]]; do out=${out%/}; out=${out%/.}; done
parent=${out%/*}/; mkdir -p -- "$parent" || die "Invalid output parent: $parent"
IFS= read -rd '' parent < <(realpath -ze -- "$parent") || die "Invalid output parent: $parent"
out=${parent%/}/${out##*/}
[[ $out != / && ! $out -ef / ]] && { "$scripts_only" || [[ ! $src -ef $out ]]; } || die 'Output must be a dedicated package directory'
exec 9<"$parent"; flock -x 9
shopt -s dotglob nullglob
preflight() {
    [[ -d $out && ! -L $out && -r $out && -w $out && -x $out ]] || die "Not a writable package directory: $out"
    entries=("$out"/*)
    if "$with_scripts" && ((${#entries[@]})); then
        die "Choose a fresh or empty --out-dir for a package with scripts"
    fi
    for dest in "${entries[@]}"; do
        name=${dest##*/}
        case $name in
            scripts|grammars)
                "$scripts_only" || die "Unrelated package entry: $dest"
                [[ -d $dest && ! -L $dest ]] || die "Not a package directory: $dest"
                ;;
            bin)
                ! "$scripts_only" || die "Unrelated package entry: $dest"
                [[ -d $dest && ! -L $dest ]] || die "Not a package directory: $dest"
                for sub in "$dest"/*; do
                    case ${sub##*/} in
                        portia-cli|portia-lab|pueue|pueued)
                            [[ -f $sub && ! -L $sub ]] || die "Not a regular package destination: $sub"
                            ;;
                        *) die "Unrelated package entry: $sub" ;;
                    esac
                done
                ;;
            portia-cli|portia-lab|pueue|pueued)
                ! "$scripts_only" || die "Unrelated package entry: $dest"
                [[ (-f $dest && ! -L $dest) || (-L $dest && $(readlink -- "$dest") == "bin/$name") ]] ||
                    die "Not a regular package destination: $dest"
                ;;
            BUILD_INFO.json)
                ! "$scripts_only" || die "Unrelated package entry: $dest"
                [[ -f $dest && ! -L $dest ]] || die "Not a regular package destination: $dest"
                ;;
            SHA256SUMS)
                [[ -f $dest && ! -L $dest ]] || die "Not a regular package destination: $dest"
                ;;
            *) die "Unrelated package entry: $dest" ;;
        esac
    done
}
if [[ -e $out || -L $out ]]; then preflight; fi
if ((${#entries[@]})); then
    exchange=(--exchange --no-copy)
    probe=$(mktemp -d -- "$parent/.exchange.XXXXXXXX"); trap 'rmdir -- "$probe"/{a,b} "$probe"' EXIT
    mkdir -- "$probe"/{a,b}; mv -T "${exchange[@]}" -- "$probe/a" "$probe/b" 2>/dev/null || die 'Atomic replacement unavailable; choose a fresh --out-dir'
    rmdir -- "$probe"/{a,b} "$probe"; trap - EXIT
fi
stage=$(mktemp -d -- "$parent/.package.XXXXXXXX")
cleanup() {
    [[ -d $stage && ! -L $stage ]] || return 0
    if ! "$published"; then
        rm -rf -- "$stage"
        return
    fi
    if "$scripts_only"; then
        # Only remove entries seen before exchange. Unrelated late files survive,
        # including entries added inside the displaced scripts or grammars.
        local -A known=()
        local -a files=() dirs=()
        for entry in "${displaced[@]}"; do known["$entry"]=1; done
        while IFS= read -rd '' entry; do
            [[ ${known[$entry]:-} ]] || continue
            if [[ -d $stage/$entry && ! -L $stage/$entry ]]; then
                dirs+=("$stage/$entry")
            else
                files+=("$stage/$entry")
            fi
        done < <(find "$stage" -mindepth 1 -depth -printf '%P\0')
        if ((${#files[@]})); then printf '%s\0' "${files[@]}" | xargs -0 rm --; fi
        if ((${#dirs[@]})); then printf '%s\0' "${dirs[@]}" | xargs -0 rmdir -- 2>/dev/null || :; fi
    else
        for name in "${all_bins[@]}"; do
            if [[ -f $stage/bin/$name && ! -L $stage/bin/$name ]]; then rm -- "$stage/bin/$name"; fi
            if [[ (-f $stage/$name && ! -L $stage/$name) || (-L $stage/$name && $(readlink -- "$stage/$name") == "bin/$name") ]]; then
                rm -- "$stage/$name"
            fi
        done
        if [[ -d $stage/bin && ! -L $stage/bin ]]; then rmdir -- "$stage/bin" 2>/dev/null || :; fi
        for meta in BUILD_INFO.json SHA256SUMS; do
            if [[ -f $stage/$meta && ! -L $stage/$meta ]]; then rm -- "$stage/$meta"; fi
        done
    fi
    rmdir -- "$stage" 2>/dev/null || echo "Warning: leftover files preserved in $stage" >&2
}
trap 'cleanup || :' EXIT

resolve_pueue_dir() {
    if [[ -n $pueue_dir ]]; then
        [[ -f $pueue_dir/pueue && -x $pueue_dir/pueue && -f $pueue_dir/pueued && -x $pueue_dir/pueued ]] ||
            die "Missing static pueue/pueued in --pueue-dir: $pueue_dir"
        printf '%s\n' "$pueue_dir"
        return 0
    fi
    if [[ -f $src/pueue && -x $src/pueue && -f $src/pueued && -x $src/pueued ]]; then
        printf '%s\n' "$src"
        return 0
    fi
    if [[ -n ${PORTIA_STATIC_PUEUE_DIR:-} && -f ${PORTIA_STATIC_PUEUE_DIR}/pueue && -x ${PORTIA_STATIC_PUEUE_DIR}/pueue && -f ${PORTIA_STATIC_PUEUE_DIR}/pueued && -x ${PORTIA_STATIC_PUEUE_DIR}/pueued ]]; then
        printf '%s\n' "$PORTIA_STATIC_PUEUE_DIR"
        return 0
    fi
    local cache_base="${XDG_CACHE_HOME:-${HOME:-/tmp}/.cache}/portia-portable-bins"
    local cache_link="$cache_base/pkgsStatic-pueue"
    if [[ -x $cache_link/bin/pueue && -x $cache_link/bin/pueued ]]; then
        printf '%s\n' "$cache_link/bin"
        return 0
    fi
    if command -v nix-build >/dev/null 2>&1; then
        local built=
        if mkdir -p -- "$cache_base" 2>/dev/null && built=$(nix-build '<nixpkgs>' -A pkgsStatic.pueue --out-link "$cache_link" 2>/dev/null); then
            printf '%s\n' "$built/bin"
            return 0
        fi
        if built=$(nix-build '<nixpkgs>' -A pkgsStatic.pueue --no-out-link 2>/dev/null); then
            printf '%s\n' "$built/bin"
            return 0
        fi
    fi
    die "Missing static pueue/pueued executables (run inside nix-shell, set PORTIA_STATIC_PUEUE_DIR, or pass --pueue-dir)"
}

if [[ ! $repo_root ]]; then repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P); fi

if ! "$scripts_only"; then
    for bin in "${rust_bins[@]}"; do
        [[ -f $src/$bin && -x $src/$bin ]] || die "Missing executable: $src/$bin"
    done
    resolved_pueue_dir=$(resolve_pueue_dir)
    mkdir -p -- "$stage/bin"
    allowed='^(libc[.]so[.]6|libm[.]so[.]6|libgcc_s[.]so[.]1|libpthread[.]so[.]0|libdl[.]so[.]2)$'
    for bin in "${all_bins[@]}"; do
        if [[ $bin == pueue || $bin == pueued ]]; then
            origin=$resolved_pueue_dir/$bin
        else
            origin=$src/$bin
        fi
        [[ -f $origin && -x $origin ]] || die "Missing executable: $origin"
        copy=$stage/bin/$bin; cp -L -- "$origin" "$copy"; chmod 0755 "$copy"
        if command -v strip >/dev/null 2>&1; then strip --strip-debug "$copy"; fi
        prog_hdrs=$(LC_ALL=C readelf -l "$copy") || die "Not a valid ELF executable: $bin"
        if grep -Eq '^[[:space:]]*(PT_)?INTERP([[:space:]]|$)' <<<"$prog_hdrs"; then
            patchelf --set-interpreter "$interp" --remove-rpath "$copy"
            [[ $(patchelf --print-interpreter "$copy") == "$interp" ]] || die "Wrong interpreter: $bin"
            patchelf --print-needed "$copy" | awk -v ok="$allowed" -v loader="${interp##*/}" '$0 !~ ok && $0 != loader { print "Unexpected dependency: " $0 > "/dev/stderr"; exit 1 }'
            LC_ALL=C ldd "$copy" | awk -v ok="$allowed" -v interp="$interp" '
                $2 == "=>" && $3 == "not" && $4 == "found" && NF == 4 { print $0 > "/dev/stderr"; exit 1 }
                $1 == "linux-vdso.so.1" || $1 == interp || ($2 == "=>" && $1 ~ ok) { next }
                { print "Unexpected dependency: " $0 > "/dev/stderr"; exit 1 }
            '
        else
            dyn_sec=$(LC_ALL=C readelf -d "$copy") || die "Cannot inspect ELF dynamic section: $bin"
            if grep -q '(NEEDED)' <<<"$dyn_sec"; then
                grep '(NEEDED)' <<<"$dyn_sec" >&2
                die "Static ELF $bin must have zero NEEDED dynamic libraries"
            fi
        fi
    done
    python3 - "$repo_root" "$stage" "${all_bins[@]}" <<'PYTHON'
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

repo_root = Path(sys.argv[1])
stage = Path(sys.argv[2])
bins = sys.argv[3:]
c_env = {**os.environ, "LC_ALL": "C"}
MAX_FLOOR = (2, 35)
UND_RE = re.compile(r"^[0-9a-fA-F]+\s(.{7})\s+\*UND\*\s+[0-9a-fA-F]+\s+(?:(\(?[A-Za-z0-9_.]+\)?)\s+)?(\S+)")
GLIBC_VER_RE = re.compile(r"^GLIBC_(\d+)\.(\d+)(?:\.(\d+))?$")

max_ver_tuple = None
max_ver_str = None
binaries_sha256 = {}

for name in bins:
    elf_path = stage / "bin" / name
    digest = hashlib.sha256(elf_path.read_bytes()).hexdigest()
    binaries_sha256[f"bin/{name}"] = digest
    ph = subprocess.check_output(["readelf", "-l", str(elf_path)], text=True, env=c_env)
    if not re.search(r"^\s*(?:PT_)?INTERP\b", ph, re.MULTILINE):
        continue
    sym_out = subprocess.check_output(["objdump", "-T", str(elf_path)], text=True, env=c_env)
    for line in sym_out.splitlines():
        if "*UND*" not in line:
            continue
        if "GLIBC_PRIVATE" in line:
            sys.exit(f"Forbidden GLIBC_PRIVATE symbol in {name}: {line.strip()}")
        m = UND_RE.match(line)
        if not m:
            continue
        flags, raw_ver, sym_name = m.group(1), (m.group(2) or "").strip("()"), m.group(3)
        if "w" in flags or not raw_ver:
            continue
        vm = GLIBC_VER_RE.match(raw_ver)
        if not vm:
            continue
        vt = (int(vm.group(1)), int(vm.group(2)), int(vm.group(3) or 0))
        if vt[:2] > MAX_FLOOR:
            sys.exit(
                f"Symbol {sym_name} in {name} requires {raw_ver} > GLIBC_{MAX_FLOOR[0]}.{MAX_FLOOR[1]} (Ubuntu 22.04 floor)"
            )
        if max_ver_tuple is None or vt > max_ver_tuple:
            max_ver_tuple = vt
            max_ver_str = raw_ver

git_sha = "unknown"
git_dirty = False
try:
    sha_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if sha_proc.returncode == 0 and sha_proc.stdout.strip():
        git_sha = sha_proc.stdout.strip()
        st_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        )
        if st_proc.returncode == 0:
            git_dirty = bool(st_proc.stdout.strip())
except OSError:
    pass

build_info = {
    "git_sha": git_sha,
    "git_dirty": git_dirty,
    "max_glibc": max_ver_str,
    "binaries": binaries_sha256,
}
(stage / "BUILD_INFO.json").write_text(json.dumps(build_info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PYTHON
    if ! "$with_scripts"; then
        for bin in "${all_bins[@]}"; do
            ln -s -- "bin/$bin" "$stage/$bin"
        done
    fi
fi

if "$with_scripts" || "$scripts_only"; then
    python3 - "$repo_root" "$stage" "$scripts_only" <<'PYTHON'
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

root = Path(sys.argv[1]).resolve(strict=True)
stage = Path(sys.argv[2])
scripts_only = sys.argv[3] == 'true'
mask = os.umask(0)
os.umask(mask)

def stage_runtime(directory, *pathspecs):
    source_root = root / directory
    target_root = stage / directory
    target_root.mkdir()
    paths = subprocess.check_output(['git', 'ls-files', '-z', '--', *pathspecs], cwd=source_root)
    for raw in paths.split(b'\0'):
        if not raw:
            continue
        file = Path(os.fsdecode(raw))
        source = source_root / file
        if file.is_absolute() or '..' in file.parts or source.resolve(strict=True) != source:
            sys.exit(f'Not a regular tracked file: {source}')
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as reader:
            mode = os.fstat(reader.fileno()).st_mode
            if not stat.S_ISREG(mode):
                sys.exit(f'Not a regular tracked file: {source}')
            prefix = reader.read(4)
            if scripts_only and prefix == b'\x7fELF':
                sys.exit(f'ELF content in tracked runtime file: {source}')
            target = target_root / file
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('wb') as writer:
                writer.write(prefix)
                shutil.copyfileobj(reader, writer)
                os.fchmod(writer.fileno(), stat.S_IMODE(mode) & 0o777 & ~mask)

try:
    stage_runtime('scripts', '*.py', '*.lark', '*.json',
                  ':(exclude,glob)**/tests/**', ':(exclude,glob)**/test_*.py',
                  ':(exclude)bench_qwen_frontier.py', ':(exclude,glob)**/__pycache__/**',
                  ':(exclude,glob)**/*.pyc')
    stage_runtime('grammars', '*.lark')
except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
    sys.exit(f'Cannot stage runtime files: {exc}')
PYTHON
    manifest_items=(scripts grammars)
    if "$with_scripts"; then
        manifest_items=(BUILD_INFO.json bin "${manifest_items[@]}")
    fi
    (cd -- "$stage" && find "${manifest_items[@]}" -type f -print0 | LC_ALL=C sort -z | xargs -r -0 sha256sum -- > SHA256SUMS)
else
    (cd -- "$stage" && find BUILD_INFO.json bin -type f -print0 | LC_ALL=C sort -z | xargs -r -0 sha256sum -- > SHA256SUMS)
fi
if [[ -e $out || -L $out ]]; then
    preflight
    chmod --reference="$out" "$stage"
    if "$scripts_only" && ((${#exchange[@]})); then
        mapfile -d '' -t displaced < <(find "$out" -mindepth 1 -printf '%P\0')
    fi
else
    chmod 0755 "$stage"
fi
mv -T "${exchange[@]}" -- "$stage" "$out"
published=true
