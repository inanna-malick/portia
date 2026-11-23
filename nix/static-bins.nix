{ pkgs ? import <nixpkgs> {} }:

let
  staticPkgs = pkgs.pkgsStatic;
  exoStaticTools = pkgs.symlinkJoin {
    name = "portia-exo-static-bins";
    paths = [
      staticPkgs.jujutsu
      staticPkgs.ripgrep
      staticPkgs.fd
    ];
  };
in
pkgs.mkShell ({
  name = "portia-exo-static-shell";

  buildInputs = [
    pkgs.rustc
    pkgs.cargo
    pkgs.clippy
    pkgs.rustfmt
    pkgs.sccache
    pkgs.clang
    pkgs.lld
    pkgs.pkg-config
    pkgs.rustPlatform.bindgenHook
    pkgs.libclang
    pkgs.jujutsu
    pkgs.ripgrep
    pkgs.fd
    exoStaticTools
  ] ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
    pkgs.mold
    pkgs.pkgsCross.musl64.stdenv.cc
  ];

  LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.libclang}/lib";
  EXO_STATIC_BINS_DIR = "${exoStaticTools}/bin";

  shellHook = ''
    ${pkgs.lib.optionalString pkgs.stdenv.isLinux ''
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-cc"
    ''}
    export SCCACHE_DIR="''${SCCACHE_DIR:-$HOME/.cache/sccache}"
    mkdir -p "$SCCACHE_DIR"
    TMPDIR=/tmp "${pkgs.sccache}/bin/sccache" --start-server >/dev/null 2>&1 || true
    export RUSTC_WRAPPER="${pkgs.sccache}/bin/sccache"
  '';
} // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
  CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER = "${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-cc";
})
