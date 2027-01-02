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
build() {
  isolate sh -ec 'rattle --version; cargo-rattle --version; cd "$(mktemp -d "$1/storage.XXXXXXXX")"; cargo-rattle new "$2" --no-agents; cd "$2"; cat >src/main.rt; cargo-rattle build; echo "$PWD/target/debug/$2"' sh "$prefix" "$1" >>"$out/build.log" 2>&1
  tail -1 "$out/build.log"
}
replay=$(python3 -B make_replay.py | build storage_replay)
[[ "$replay" == "$prefix"/storage.*/storage_replay/target/debug/storage_replay ]]
{ time isolate "$replay" 2>"$out/replay-weights.csv" | gzip -n >"$out/replay.csv.gz"; } 2>"$out/replay-runtime.log"
# Explicit mandatory gate: only after exact historical reproduction proceed to independent holdout.
python3 -B verify_replay.py "$out" >"$out/replay-verification.log"
exe=$(build storage <src/main.rt)
[[ "$exe" == "$prefix"/storage.*/storage/target/debug/storage ]]
{ time isolate "$exe" 2>"$out/weights.csv" | python3 -B split_raw.py "$out"; } 2>"$out/runtime.log"
python3 -B analyze.py "$out" >"$out/verify.log"
