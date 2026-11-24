{ pkgs ? import <nixpkgs> {} }:

let
  staticPkgs = pkgs.pkgsStatic;
  muslBuildPkgs = pkgs.pkgsCross.musl64.buildPackages;
  muslCc = "${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-cc";
  exoStaticTools = pkgs.runCommand "portia-exo-static-tools" {} ''
    mkdir -p $out/bin
    cp -L ${staticPkgs.jujutsu}/bin/jj ${staticPkgs.ripgrep}/bin/rg ${staticPkgs.fd}/bin/fd $out/bin/
    chmod 0755 $out/bin/*
  '';
in
pkgs.mkShell ({
  name = "portia-exo-static-shell";

  buildInputs = [
    muslBuildPkgs.rustc
    muslBuildPkgs.cargo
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
  EXO_STATIC_TOOLS_DIR = "${exoStaticTools}/bin";
  EXO_STATIC_BINS_DIR = "${exoStaticTools}/bin";

  shellHook = ''
    ${pkgs.lib.optionalString pkgs.stdenv.isLinux ''
      export CC_x86_64_unknown_linux_musl="${muslCc}"
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="${muslCc}"
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C target-feature=+crt-static ''${CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS:-}"
    ''}
    export SCCACHE_DIR="''${SCCACHE_DIR:-$HOME/.cache/sccache}"
    mkdir -p "$SCCACHE_DIR"
    TMPDIR=/tmp "${pkgs.sccache}/bin/sccache" --start-server >/dev/null 2>&1 || true
    export RUSTC_WRAPPER="${pkgs.sccache}/bin/sccache"
  '';
} // pkgs.lib.optionalAttrs pkgs.stdenv.isLinux {
  CC_x86_64_unknown_linux_musl = muslCc;
  CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER = muslCc;
  CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS = "-C target-feature=+crt-static";
})
