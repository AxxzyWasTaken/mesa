#!/usr/bin/env bash
set -euo pipefail

# The C occupancy table and its C++ callers must be optimized together.
# Clang and non-LTO builds both missed the GCC 16 regression in Mesa #2747.
export CC=gcc CXX=g++
export CFLAGS="-O2 -flto=auto -ffat-lto-objects"
export CXXFLAGS="$CFLAGS -D_GLIBCXX_ASSERTIONS"
export LDFLAGS="-flto=auto"

gcc --version
g++ --version
meson setup build-gcc \
  -Dgallium-drivers=aurora -Dvulkan-drivers=aurora \
  -Dplatforms= -Dglx=disabled -Dbuild-tests=true \
  -Doptimization=2 -Ddebug=false -Db_ndebug=true
ninja -C build-gcc -j "$(nproc)" src/aurora/compiler/agx_tests
meson test -C build-gcc --no-rebuild --print-errorlogs agx_tests
