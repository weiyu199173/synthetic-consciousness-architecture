#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=${1:-/workspace}
out=${2:?supply a new output directory}
mkdir "$out"
upstream="$base/rattle/rattle"
test "$(git -C "$upstream" rev-parse HEAD)" = 3237c1496bb7566637d2bacf51c67d8c984d4e56
bazel="$base/bazel-9.3.1-linux-x86_64"
"$bazel" --batch --output_user_root="$base/bazel-p1" build --override_module=rattle="$upstream" --lockfile_mode=off --jobs=1 //pulse //edit "${@:3}"
if [[ " $* " == *" --nobuild "* ]]; then exit 0; fi
bazel-bin/pulse/pulse > "$out/raw.csv"
bazel-bin/edit/edit > "$out/edit.csv"
python3 verify.py "$out/raw.csv" > "$out/readout.csv"
python3 check_edit.py "$out/edit.csv"
for f in raw.csv readout.csv edit.csv; do cmp "results/$f" "$out/$f"; done
