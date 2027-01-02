#!/usr/bin/env bash
set -euo pipefail
cd "${1:-/workspace}"
v=$(cat rattle/rattle/.bazelversion)
test "$v" = 9.3.1
base="https://releases.bazel.build/$v/release/bazel-$v-linux-x86_64"
curl -fsSLO "$base.sha256"
curl -fsSLO "$base"
sha256sum -c "bazel-$v-linux-x86_64.sha256"
chmod +x "bazel-$v-linux-x86_64"
"./bazel-$v-linux-x86_64" --version
