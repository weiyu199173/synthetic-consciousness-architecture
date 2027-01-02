#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=${1:?supply an absolute path to a new directory}
[[ "$base" == /* ]]
mkdir "$base" "$base/sdk" "$base/work"
curl -fsSL --retry 2 -o "$base/rt.tar.xz" https://github.com/rattle-foundation/rattle/releases/download/v0.1.0/rattle-x86_64-linux.tar.xz
echo "0c0d88eb9463ae985c1b6c8ad1cec70fd7b8b2e40870dc09d3365bae72830979  $base/rt.tar.xz" | sha256sum -c -
xz -T2 -dc "$base/rt.tar.xz" | tar -xf - -C "$base/sdk" --no-same-owner --no-same-permissions --strip-components=1 --exclude='*/prove/*'
(cd "$base/sdk" && sha256sum -c -) < sdk.sha256
bash run.sh "$base" sh -ec 'cargo-rattle --version; cargo-rattle new pulse --no-agents; cd pulse; cargo-rattle run'
bash run.sh "$base" sh -ec 'cat >pulse/src/main.rt; cd pulse; cargo-rattle run' < ../pulse/src/main.rt > "$base/native.csv" 2> "$base/native.log"
cmp "$base/native.csv" ../results/raw.csv
python3 ../verify.py "$base/native.csv" > "$base/readout.csv"
cmp "$base/readout.csv" ../results/readout.csv
