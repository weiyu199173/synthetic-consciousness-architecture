#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=${1:-/workspace}
testdir=$(mktemp -d "$base"/wrong-endpoint.XXXXXX)
mkdir "$testdir/src"
cp antt-project.json "$testdir/"
sed 's/λ i. readout (path i)/λ _. readout a/' src/Lib.antt > "$testdir/src/Lib.antt"
cd "$testdir"
cat src/Lib.antt
status=0
"$base/rattle/rattle/build/cargo/release/antt" check --no-cache src || status=$?
echo "negative check exit=$status"
test "$status" -eq 1
