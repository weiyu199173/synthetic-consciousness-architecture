#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(realpath -m "${1:?new output directory}")
base=$(realpath "${2:?absolute Foundation SDK parent}")
method=${3:-bwrap}
mkdir "$out"
(cd "$base/sdk" && sha256sum -c -) < ../phase1/foundation/sdk.sha256 > "$out/build.log"
case "$method" in
 bwrap) isolate() { bash ../phase1/foundation/run.sh "$base" "$@"; }; prefix=/work ;;
 direct) prefix="$base/work"; isolate() { (cd "$base/work" && env -i HOME="$base/work" PATH="$base/sdk:$base/sdk/bin:/usr/bin:/bin" "$@"); }; printf '%s\n' 'Direct local invocation; bubblewrap unavailable, no claim of inner sandbox isolation.' >> "$out/build.log" ;;
 *) exit 2 ;;
esac
isolate sh -ec 'rattle --version; cargo-rattle --version; cd "$(mktemp -d "$1/fields.XXXXXXXX")"; cargo-rattle new fields --no-agents; cd fields; cat >src/main.rt; cargo-rattle build; echo "$PWD/target/debug/fields"' sh "$prefix" <src/main.rt >>"$out/build.log" 2>&1
exe=$(tail -1 "$out/build.log")
[[ "$exe" == "$prefix"/fields.*/fields/target/debug/fields ]]
{ time isolate "$exe" 2>"$out/weights.csv" | gzip -n >"$out/states.csv.gz"; } 2>"$out/runtime.log"
python3 -B analyze.py "$out" > "$out/verify.log"
