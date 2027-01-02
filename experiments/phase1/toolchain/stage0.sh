#!/usr/bin/env bash
set -euo pipefail
cd "${1:-/workspace}"
export RUSTUP_HOME=$PWD/rt-rustup CARGO_HOME=$PWD/rt-cargo PATH=$PWD/rt-cargo/bin:$PATH
cd rattle/rattle
test "$(git rev-parse HEAD)" = 3237c1496bb7566637d2bacf51c67d8c984d4e56
source bootstrap/steps.sh
export CARGO_BUILD_JOBS=2 CARGO_NET_RETRY=1
build_antt --config profile.release.lto=false --config profile.release.codegen-units=16 --config profile.release.opt-level=0
antt --help
