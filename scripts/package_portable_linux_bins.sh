#!/usr/bin/env bash
set -euo pipefail

src=target/release
out=target/portable-linux-x86_64
interp=/lib64/ld-linux-x86-64.so.2
bins=(portia-cli portia-lab)
usage() { echo "Usage: ${0##*/} [--src-dir DIR] [--out-dir DIR]"; }
while (($#)); do
    case $1 in
        --src-dir|--out-dir)
            [[ -n ${2:-} && $2 != --* ]] || { usage >&2; exit 2; }
            if [[ $1 == --src-dir ]]; then src=$2; else out=$2; fi
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

mkdir -p -- "$out"
[[ ! "$src" -ef "$out" ]] || { echo 'Source and output must differ' >&2; exit 1; }
stage=$(mktemp -d -- "$out/.package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for bin in "${bins[@]}"; do
    [[ -f $src/$bin && -x $src/$bin ]] || { echo "Missing executable: $src/$bin" >&2; exit 1; }
    copy=$stage/$bin
    cp -- "$src/$bin" "$copy"
    chmod u+w "$copy"
    patchelf --set-interpreter "$interp" --remove-rpath "$copy"
    [[ $(patchelf --print-interpreter "$copy") == "$interp" ]] || { echo "Wrong interpreter: $bin" >&2; exit 1; }
    LC_ALL=C ldd "$copy" | awk -v bin="$bin" -v interp="$interp" '
        /[[:space:]]+=>[[:space:]]+not found[[:space:]]*$/ { print bin ": " $0 > "/dev/stderr"; bad=1; next }
        /\/nix\/store\// && $1 != interp && $1 !~ /^(libc\.so\.6|libm\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2)$/ {
            print bin ": unexpected Nix dependency: " $0 > "/dev/stderr"; bad=1
        }
        END { exit bad }
    '
done
(cd -- "$stage" && sha256sum "${bins[@]}" > SHA256SUMS)
files=("${bins[@]}" SHA256SUMS)
for file in "${files[@]}"; do
    dest=$out/$file
    if [[ -L $dest || ( -e $dest && ! -f $dest ) ]]; then
        echo "Not a regular package destination: $dest" >&2; exit 1
    fi
done
for file in "${files[@]}"; do mv -fT -- "$stage/$file" "$out/$file"; done
