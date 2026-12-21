#!/usr/bin/env bash
set -euo pipefail

# Git can move a new test into the right directory while leaving its includes
# unchanged. Catch stale paths even when this build omits the affected target.
for dir in src/asahi src/gallium/{drivers,winsys}/asahi; do
  if [[ -e "$dir" || -L "$dir" ]]; then
    echo "Retired driver path $dir. Port the change to ${dir%/*}/aurora." >&2
    exit 1
  fi
done
if grep -rnE --include='*.'{c,cc,cpp,h,hpp,cl} \
    '^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"](\.\.?/)*(src/)?(gallium/)?((drivers|winsys)/)?asahi/' src; then
  echo "Update these includes to the relocated Aurora driver." >&2
  exit 1
elif [[ $? != 1 ]]; then
  echo "Could not check Aurora driver includes." >&2
  exit 1
fi

export CC="ccache clang" CXX="ccache clang++"
export CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}"
export CCACHE_COMPILERCHECK=content
export CCACHE_NAMESPACE=mesa-asahi

meson setup build \
  -Dgallium-drivers=aurora -Dvulkan-drivers=aurora \
  -Dplatforms=wayland,x11 -Dbuild-tests=true -Dtools=drm-shim
meson compile -C build
# Per-test timeouts only catch hangs. The default ones (30 s for most tests) are
# close to the compile-heavy unit tests' runtime on a loaded shared runner, where
# several of them time out together and pass on re-run, so give them 3x.
meson test -C build --suite asahi --suite poly --num-processes "$(nproc)" \
  --timeout-multiplier 3 --print-errorlogs
ccache --show-stats
