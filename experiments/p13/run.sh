#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
out=${1:?new output directory}
base=${2:-/workspace/foundation}
amp=${3:-8}
case "$amp" in
    8) source_file=src/main.rt ;;
    7|9|holdout) source_file="$out/main.rt" ;;
    *) exit 2 ;;
esac
mkdir "$out"
if [[ $amp == holdout ]]; then
    seeds=$(python3 paths.py)
    sed -e "s/0,11,23,47,71,97/$seeds/" \
        -e 's/in \[1,16\]/in [16]/' -e 's/in \[0,2,8,32\]/in [32]/' src/main.rt > "$source_file"
elif [[ $amp != 8 ]]; then
    sed -e "s/{ 8 } else { -8 }/{ $amp } else { -$amp }/" \
        -e 's/in \[1,16\]/in [16]/' -e 's/in \[0,2,8,32\]/in [32]/' src/main.rt > "$source_file"
fi
(cd "$base/sdk" && sha256sum -c -) < ../phase1/foundation/sdk.sha256 > "$out/build.log"
isolate() { bash ../phase1/foundation/run.sh "$base" "$@"; }
isolate sh -ec 'rattle --version; cd "$(mktemp -d /work/p13.XXXXXXXX)"; cargo-rattle new encoding --no-agents; cd encoding; cat >src/main.rt; cargo-rattle build; echo "$PWD/target/debug/encoding"' <"$source_file" >>"$out/build.log" 2>&1
exe=$(tail -1 "$out/build.log")
[[ $exe =~ ^/work/p13\.[a-zA-Z0-9]+/encoding/target/debug/encoding$ ]]
{ time isolate "$exe" | gzip -n > "$out/states.csv.gz"; } 2>"$out/runtime.log"
python3 analyze.py "$out" "$amp"
