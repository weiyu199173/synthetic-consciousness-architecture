#!/usr/bin/env bash
set -euo pipefail
cd "${1:-/workspace}"
export RUSTUP_HOME=$PWD/rt-rustup CARGO_HOME=$PWD/rt-cargo PATH=$PWD/rt-cargo/bin:$PATH
src=rattle/rattle/tests/dialect/compound_assignments/src/main.rs
sha256sum "$src"
rustc -V
rustc --edition=2024 -C overflow-checks=yes -C panic=abort "$src" -o rt-smoke
./rt-smoke
echo 'rustc dialect smoke exit=0'
