#!/usr/bin/env bash
# Run in a trusted, pinned upstream checkout. No compilation or changes there.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1/rattle"
test "$(git rev-parse HEAD)" = 3237c1496bb7566637d2bacf51c67d8c984d4e56
git diff --quiet HEAD -- bootstrap/steps.sh
work=$(mktemp -d "$here/run.XXXXXXXX")
patch --silent -o "$work/serial.sh" bootstrap/steps.sh < "$here/jobs.patch"
for version in upstream serial; do
  (
    if [ "$version" = upstream ]; then source bootstrap/steps.sh; else source "$work/serial.sh"; fi
    export JOBS=1
    crates() { echo 'a b c d'; }
    mock() {
      echo "+ $1 $2" >> "$work/$version"
      sleep 0.03
      echo "- $1 $2" >> "$work/$version"
    }
    source_step() { mock "$3" "$4"; }
    optimize_crate() { mock "$3" optimize; }
    start=$EPOCHREALTIME
    compile compiler folder root >/dev/null
    optimize compiler folder >/dev/null
    awk -v t="$start" -v end="$EPOCHREALTIME" -v v="$version" '
      $1=="+" { if (++n>peak) peak=n }
      $1=="-" { n-- }
      END { print v, "calls", NR/2, "peak", peak, "elapsed_s", end-t; if(n!=0 || NR!=56 || (v=="serial" && peak!=1)) exit 1 }
    ' "$work/$version"
    sort "$work/$version" > "$work/$version.sorted"
  )
done
diff -u "$work/upstream.sorted" "$work/serial.sorted"
echo "same call multiset"
cat "$work/upstream" "$work/serial"
# Keep only unique temporary files on failure.
unlink "$work/serial.sorted"
unlink "$work/upstream.sorted"
unlink "$work/serial"
unlink "$work/serial.sh"
unlink "$work/upstream"
rmdir "$work"
