{ pkgs }:
let
  inherit (pkgs) lib;
  libraryPath = lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib pkgs.glib ];
  python = import ./test-python.nix { inherit pkgs libraryPath; };
  registrySources = pkgs.rustPlatform.importCargoLock { lockFile = ../Cargo.lock; };
  # The project worker bind-mounts every store path reachable from cargoHome.
  # Dereference the vendor farm's top-level links once, keeping symlinks inside
  # each crate intact. No original store references may escape into the output.
  vendor = pkgs.runCommand "portia-cargo-vendor" { allowedReferences = [ ]; } ''
    mkdir -p "$out"
    shopt -s dotglob
    cp -aH --reflink=auto --target-directory="$out" -- ${registrySources}/*
  '';
  cargoHome = pkgs.writeTextDir "config.toml" ''
    [net]
    offline = true
    [source.crates-io]
    replace-with = "vendored-sources"
    [source.vendored-sources]
    directory = "${vendor}"
  '';
  staticTools = pkgs.linkFarm "portia-static-guest-tools" (map (entry: {
    name = "bin/${entry.exe}";
    path = "${entry.pkg}/bin/${entry.exe}";
  }) [
    { pkg = pkgs.pkgsStatic.jujutsu; exe = "jj"; }
    { pkg = pkgs.pkgsStatic.ripgrep; exe = "rg"; }
    { pkg = pkgs.pkgsStatic.fd; exe = "fd"; }
  ]);
  # The host worker sandbox intentionally omits host /etc. PostgreSQL's initdb
  # and Git need a passwd record for the real sandbox UID. Supply exactly that
  # account from the service, independently of the machine's account database.
  bubblewrap = pkgs.writeShellScriptBin "bwrap" ''
    set -eu
    uid=$(${pkgs.coreutils}/bin/id -u)
    gid=$(${pkgs.coreutils}/bin/id -g)
    exec {pw}< <(printf 'portia:x:%s:%s:Portia:/homeless:/bin/sh\n' "$uid" "$gid")
    exec {gr}< <(printf 'portia:x:%s:\n' "$gid")
    exec ${pkgs.bubblewrap}/bin/bwrap --dir /etc \
      --ro-bind-data "$pw" /etc/passwd --ro-bind-data "$gr" /etc/group \
      --dir /bin --symlink ${pkgs.bash}/bin/bash /bin/bash \
      --symlink ${pkgs.coreutils}/bin/true /bin/true "$@"
  '';
in
{
  inherit libraryPath python cargoHome staticTools bubblewrap;
  tools = with pkgs; [
    postgresql_17 git jujutsu ripgrep fd patchelf glibc.bin
    procps util-linux coreutils-full openssh file uv
  ];
}
