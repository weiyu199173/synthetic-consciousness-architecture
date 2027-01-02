#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?new output directory}
base=${2:-/workspace/foundation}
source_file=${3:-src/main.rt}
mkdir "$out"
(cd "$base/sdk" && sha256sum -c -) < ../phase1/foundation/sdk.sha256 > "$out/build.log"
isolate() { bash ../phase1/foundation/run.sh "$base" "$@"; }
isolate sh -ec 'rattle --version; cd "$(mktemp -d /work/memory.XXXXXXXX)"; cargo-rattle new retention --no-agents; cd retention; cat >src/main.rt; cargo-rattle build; echo "$PWD/target/debug/retention"' <"$source_file" >>"$out/build.log" 2>&1
exe=$(tail -1 "$out/build.log")
[[ $exe =~ ^/work/memory\.[a-zA-Z0-9]+/retention/target/debug/retention$ ]]
{ time isolate "$exe" | gzip -n > "$out/states.csv.gz"; } 2>"$out/runtime.log"
