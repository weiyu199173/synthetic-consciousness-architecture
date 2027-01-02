#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?supply a new output directory}
mkdir "$out"
rustc -Vv > "$out/compiler.txt"
sed '1{/^#!\[dialect(Rust)\]$/d;}' pulse/src/main.rt > "$out/main.rs"
rustc --edition=2024 -C overflow-checks=yes -C panic=abort "$out/main.rs" -o "$out/pulse"
"$out/pulse" > "$out/raw.csv"
python3 verify.py "$out/raw.csv" > "$out/readout.csv"
sed '1{/^#!\[dialect(Rust)\]$/d;}' edit/src/main.rt > "$out/edit.rs"
rustc --edition=2024 -C overflow-checks=yes -C panic=abort "$out/edit.rs" -o "$out/edit"
"$out/edit" > "$out/edit.csv"
python3 check_edit.py "$out/edit.csv"
