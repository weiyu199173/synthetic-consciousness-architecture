#!/usr/bin/env bash
set -euo pipefail
cd "${1:-/workspace}"
export RUSTUP_HOME=$PWD/rt-rustup CARGO_HOME=$PWD/rt-cargo
base=https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu
curl -fsSLO "$base/rustup-init"
curl -fsSLO "$base/rustup-init.sha256"
sha256sum -c rustup-init.sha256
chmod +x rustup-init
./rustup-init -y --no-modify-path --profile minimal --default-toolchain nightly-2026-08-15
export PATH="$CARGO_HOME/bin:$PATH"
rustc --version --verbose
rustup target add x86_64-unknown-linux-musl
(cd rattle/antt && cargo --version)
