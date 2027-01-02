#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
antt="${1:-/workspace}/rattle/rattle/build/cargo/release/antt"
sha256sum src/Lib.antt "$antt"
"$antt" check --no-cache src
"$antt" print --no-cache --standalone src/Lib.antt collision
