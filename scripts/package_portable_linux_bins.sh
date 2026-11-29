#!/usr/bin/env bash
set -euo pipefail
src=target/release out=target/portable-linux-x86_64 interp=/lib64/ld-linux-x86-64.so.2
bins=(portia-cli portia-lab) exchange=() entries=()
die() { echo "$*" >&2; exit 1; }
usage() { echo "Usage: ${0##*/} [--src-dir DIR] [--out-dir DIR]"; }
while (($#)); do
    case $1 in
        --src-dir|--out-dir)
            [[ -n ${2:-} && $2 != --* ]] || { usage >&2; exit 2; }
            if [[ $1 == --src-dir ]]; then src=$2; else out=$2; fi; shift 2 ;;
        -h|--help) usage; exit 0 ;; *) usage >&2; exit 2 ;;
    esac
done
[[ $out == /* ]] || out=$PWD/$out
while [[ $out != / && ( $out == */ || $out == */. ) ]]; do out=${out%/}; out=${out%/.}; done
parent=${out%/*}/; mkdir -p -- "$parent" || die "Invalid output parent: $parent"
IFS= read -rd '' parent < <(realpath -ze -- "$parent") || die "Invalid output parent: $parent"
out=${parent%/}/${out##*/}
[[ $out != / && ! $out -ef / && ! $src -ef $out ]] || die 'Output must be a dedicated package directory'
exec 9<"$parent"; flock -x 9
shopt -s dotglob nullglob
preflight() {
    [[ -d $out && ! -L $out && -r $out && -w $out && -x $out ]] || die "Not a writable package directory: $out"
    entries=("$out"/*); for dest in "${entries[@]}"; do
        case ${dest##*/} in portia-cli|portia-lab|SHA256SUMS) ;; *) die "Unrelated package entry: $dest" ;; esac
        [[ -f $dest && ! -L $dest ]] || die "Not a regular package destination: $dest"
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
    for entry in "$stage"/{portia-cli,portia-lab,SHA256SUMS}; do if [[ -f $entry && ! -L $entry ]]; then rm -- "$entry"; fi; done
    rmdir -- "$stage" 2>/dev/null || echo "Warning: leftover files preserved in $stage" >&2
}
trap 'cleanup || :' EXIT
allowed='^(libc[.]so[.]6|libm[.]so[.]6|libgcc_s[.]so[.]1|libpthread[.]so[.]0|libdl[.]so[.]2)$'
for bin in "${bins[@]}"; do
    [[ -f $src/$bin && -x $src/$bin ]] || die "Missing executable: $src/$bin"
    copy=$stage/$bin; cp -- "$src/$bin" "$copy"; chmod u+w "$copy"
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
if [[ -e $out || -L $out ]]; then preflight; chmod --reference="$out" "$stage"; else chmod 0755 "$stage"; fi
mv -T "${exchange[@]}" -- "$stage" "$out"
