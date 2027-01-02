#!/bin/bash
set -eu
cd "${1:?supply absolute SDK parent directory}"
shift
exec bwrap --unshare-all --die-with-parent --new-session --clearenv --ro-bind /usr /usr --symlink usr/lib lib --symlink usr/lib64 lib64 --symlink usr/bin bin --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$PWD/sdk" /sdk --bind "$PWD/work" /work --chdir /work --setenv HOME /work --setenv PATH /sdk:/sdk/bin:/usr/bin:/bin "$@"
