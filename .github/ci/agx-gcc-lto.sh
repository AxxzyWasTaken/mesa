#!/usr/bin/env bash
set -euo pipefail

# The C occupancy table and its C++ callers must be optimized together.
# Clang and non-LTO builds both missed the GCC 16 regression in Mesa #2747.
export CC=gcc CXX=g++
export CFLAGS="-O2 -flto=auto"
export CXXFLAGS="$CFLAGS -D_GLIBCXX_ASSERTIONS"
export LDFLAGS="-flto=auto"

gcc --version
g++ --version
meson setup build-gcc \
  -Dgallium-drivers=aurora -Dvulkan-drivers=aurora \
  -Dplatforms= -Dglx=disabled -Dbuild-tests=true \
  -Doptimization=2 -Ddebug=false -Db_ndebug=true
ninja -C build-gcc -j "$(nproc)" src/aurora/compiler/agx_tests
# The timeout only catches hangs. On a slow runner the tests take almost all of
# the default, so give them 3x, as mesa-arm64.sh does.
meson test -C build-gcc --no-rebuild --timeout-multiplier 3 \
  --print-errorlogs agx_tests

# asahi.yml skips this script for pull requests that only change sources
# agx_tests does not use. Check that list against what the build really read.
if [[ -n ${AGX_TESTS_UNUSED:-} ]]; then
  sources=$(cd build-gcc && {
    ninja -t inputs src/aurora/compiler/agx_tests
    ninja -t deps
  } | sed '/: #deps /d; /^ *$/d; s/^ *//' | sort -u |
    xargs -d '\n' realpath -m --relative-to=.. | sort -u)
  if ! grep -q '^src/aurora/compiler/.*\.h$' <<< "$sources"; then
    echo "Could not list the sources of agx_tests." >&2
    exit 1
  fi
  if grep -E "$AGX_TESTS_UNUSED" <<< "$sources" | grep -vE "$AGX_TESTS_USED"; then
    echo "agx_tests uses the files above: add them to AGX_TESTS_USED in asahi.yml." >&2
    exit 1
  fi
fi
