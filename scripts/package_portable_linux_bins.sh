#!/usr/bin/env bash
set -euo pipefail
src=target/release out=target/portable-linux-x86_64 interp=/lib64/ld-linux-x86-64.so.2
with_scripts=false scripts_only=false repo_root= published=false
bins=(portia-cli portia-lab) exchange=() entries=() displaced=()
die() { echo "$*" >&2; exit 1; }
usage() { echo "Usage: ${0##*/} [--src-dir DIR] [--out-dir DIR] [--repo-root DIR] [--with-scripts | --scripts-only]"; }
while (($#)); do
    case $1 in
        --src-dir|--out-dir|--repo-root)
            [[ -n ${2:-} && $2 != --* ]] || { usage >&2; exit 2; }
            case $1 in --src-dir) src=$2 ;; --out-dir) out=$2 ;; --repo-root) repo_root=$2 ;; esac; shift 2 ;;
        --scripts-only) scripts_only=true; shift ;;
        --with-scripts) with_scripts=true; shift ;;
        -h|--help) usage; exit 0 ;; *) usage >&2; exit 2 ;;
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
        case ${dest##*/} in
            scripts|grammars)
                "$scripts_only" || die "Unrelated package entry: $dest"
                [[ -d $dest && ! -L $dest ]] || die "Not a package directory: $dest"
                ;;
            portia-cli|portia-lab)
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
        for entry in "$stage"/{portia-cli,portia-lab,SHA256SUMS}; do
            if [[ -f $entry && ! -L $entry ]]; then rm -- "$entry"; fi
        done
    fi
    rmdir -- "$stage" 2>/dev/null || echo "Warning: leftover files preserved in $stage" >&2
}
trap 'cleanup || :' EXIT
if ! "$scripts_only"; then
    allowed='^(libc[.]so[.]6|libm[.]so[.]6|libgcc_s[.]so[.]1|libpthread[.]so[.]0|libdl[.]so[.]2)$'
    for bin in "${bins[@]}"; do
        [[ -f $src/$bin && -x $src/$bin ]] || die "Missing executable: $src/$bin"
        copy=$stage/$bin; cp -- "$src/$bin" "$copy"; chmod u+w "$copy"
        if command -v strip >/dev/null 2>&1; then strip --strip-debug "$copy"; fi
        patchelf --set-interpreter "$interp" --remove-rpath "$copy"
        [[ $(patchelf --print-interpreter "$copy") == "$interp" ]] || die "Wrong interpreter: $bin"
        patchelf --print-needed "$copy" | awk -v ok="$allowed" -v loader="${interp##*/}" '$0 !~ ok && $0 != loader { print "Unexpected dependency: " $0 > "/dev/stderr"; exit 1 }'
        LC_ALL=C ldd "$copy" | awk -v ok="$allowed" -v interp="$interp" '
            $2 == "=>" && $3 == "not" && $4 == "found" && NF == 4 { print $0 > "/dev/stderr"; exit 1 }
            $1 == "linux-vdso.so.1" || $1 == interp || ($2 == "=>" && $1 ~ ok) { next }
            { print "Unexpected dependency: " $0 > "/dev/stderr"; exit 1 }
        '
    done
fi
if "$with_scripts" || "$scripts_only"; then
    if [[ ! $repo_root ]]; then repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P); fi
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
    manifest_dirs=(scripts grammars)
    if "$with_scripts"; then
        mkdir -- "$stage/bin"
        for bin in "${bins[@]}"; do mv -- "$stage/$bin" "$stage/bin/"; done
        manifest_dirs=(bin "${manifest_dirs[@]}")
    fi
    (cd -- "$stage" && find "${manifest_dirs[@]}" -type f -print0 | LC_ALL=C sort -z | xargs -r -0 sha256sum -- > SHA256SUMS)
else
    (cd -- "$stage" && sha256sum "${bins[@]}" > SHA256SUMS)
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
