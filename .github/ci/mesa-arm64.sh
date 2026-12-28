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
ccache --zero-stats

meson setup build \
  -Dgallium-drivers=aurora -Dvulkan-drivers=aurora \
  -Dplatforms=wayland,x11 -Dbuild-tests=true -Dtools=drm-shim
meson compile -C build
# Per-test timeouts only catch hangs. The default ones (30 s for most tests) are
# close to the compile-heavy unit tests' runtime on a loaded shared runner, where
# several of them time out together and pass on re-run, so give them 3x.
meson test -C build --suite asahi --suite poly --suite gallivm --suite vulkan \
  --suite nir --suite glsl \
  --num-processes "$(nproc)" \
  --timeout-multiplier 3 --print-errorlogs

# Test Lavapipe in a build of its own, as the runtime package is made from the
# one above.
meson setup build-lavapipe \
  -Dgallium-drivers= -Dvulkan-drivers=swrast -Dplatforms= \
  -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
  -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dbuild-tests=true
meson test -C build-lavapipe --suite lavapipe \
  --timeout-multiplier 3 --print-errorlogs

# Borealis tests that run its shaders on Lavapipe use eight lanes or fewer above,
# on Fedora's Lavapipe. Run them with 16 on this one: Mesa releases without
# 06cfd2aee769 overflow the stack there. The wrapper replaces the width that
# Meson sets.
meson compile -C build-lavapipe vulkan_lvp lvp_devenv_icd
meson devenv -C build-lavapipe \
  meson test -C "$PWD/build" --no-rebuild --suite lavapipe \
  --wrapper 'env LP_NATIVE_VECTOR_WIDTH=512' --logbase lavapipe-16-lanes \
  --num-processes "$(nproc)" --timeout-multiplier 3 --print-errorlogs
# They skip if there is no Lavapipe or it lacks a feature, which Meson accepts.
if grep '"result": "SKIP"' build/meson-logs/lavapipe-16-lanes-env.json; then
  echo "Borealis tests did not run on Lavapipe with 16 lanes." >&2
  exit 1
elif [[ $? != 1 ]]; then
  echo "Could not check the Borealis tests with 16 lanes." >&2
  exit 1
fi

ccache --show-stats
# Hits refresh an object's timestamp, so this keeps what the current tree uses
# and drops the rest. Otherwise the saved cache grows to its 5 GiB limit, and two
# copies fill the repository's 10 GB.
ccache --evict-older-than "$((SECONDS + 60))s"
ccache --show-stats
