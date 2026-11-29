#!/usr/bin/env bash
set -euo pipefail

src=target/release
out=target/portable-linux-x86_64
interp=/lib64/ld-linux-x86-64.so.2
bins=(portia-cli portia-lab)
die() { echo "$*" >&2; exit 1; }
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

while [[ $out != / && $out == */ ]]; do out=${out%/}; done
[[ ! -L $out ]] || die "Not a package directory: $out"
IFS= read -rd '' out < <(realpath -zm -- "$out")
[[ $out != / && ! $src -ef $out ]] || die 'Output must be a dedicated package directory'
parent=${out%/*}/
mkdir -p -- "$parent"
exec 9<"$parent"; flock -x 9
exchange=()
if [[ -e $out || -L $out ]]; then
    [[ -d $out && ! -L $out && -r $out && -w $out && -x $out ]] || die "Not a writable package directory: $out"
    shopt -s dotglob nullglob
    for dest in "$out"/*; do
        case ${dest##*/} in portia-cli|portia-lab|SHA256SUMS) ;; *) die "Unrelated package entry: $dest" ;; esac
        [[ -f $dest && ! -L $dest ]] || die "Not a regular package destination: $dest"
    done
    exchange=(--exchange)
fi
stage=$(mktemp -d -- "${parent}.package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
allowed='^(libc[.]so[.]6|libm[.]so[.]6|libgcc_s[.]so[.]1|libpthread[.]so[.]0|libdl[.]so[.]2)$'
for bin in "${bins[@]}"; do
    [[ -f $src/$bin && -x $src/$bin ]] || die "Missing executable: $src/$bin"
    copy=$stage/$bin
    cp -- "$src/$bin" "$copy"
    chmod u+w "$copy"
    patchelf --set-interpreter "$interp" --remove-rpath "$copy"
    [[ $(patchelf --print-interpreter "$copy") == "$interp" ]] || die "Wrong interpreter: $bin"
    patchelf --print-needed "$copy" | awk -v ok="$allowed" -v loader="${interp##*/}" '$0 !~ ok && $0 != loader { print "Unexpected dependency: " $0 > "/dev/stderr"; exit 1 }'
    LC_ALL=C ldd "$copy" | awk -v ok="$allowed" -v interp="$interp" '
        $2 == "=>" && $3 == "not" && $4 == "found" && NF == 4 { print $0 > "/dev/stderr"; exit 1 }
        $1 == "linux-vdso.so.1" || $1 == interp || ($2 == "=>" && $1 ~ ok) { next }
        { print "Unexpected dependency: " $0 > "/dev/stderr"; exit 1 }
    '
done
(cd -- "$stage" && sha256sum "${bins[@]}" > SHA256SUMS)
if [[ -d $out ]]; then chmod --reference="$out" "$stage"; fi
mv --no-copy -T "${exchange[@]}" -- "$stage" "$out"
