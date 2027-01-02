#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?new output directory}
base=${2:-/workspace/foundation}
mkdir "$out"
(cd "$base/sdk" && sha256sum -c -) < ../phase1/foundation/sdk.sha256 > "$out/build.log"
isolate() { bash ../phase1/foundation/run.sh "$base" "$@"; }
isolate sh -ec 'rattle --version; cd "$(mktemp -d /work/p13.XXXXXXXX)"; cargo-rattle new encoding --no-agents; cd encoding; cat >src/main.rt; cargo-rattle build; echo "$PWD/target/debug/encoding"' <src/main.rt >>"$out/build.log" 2>&1
exe=$(tail -1 "$out/build.log")
[[ $exe =~ ^/work/p13\.[a-zA-Z0-9]+/encoding/target/debug/encoding$ ]]
{ time isolate "$exe" | gzip -n > "$out/states.csv.gz"; } 2>"$out/runtime.log"
python3 analyze.py "$out"
