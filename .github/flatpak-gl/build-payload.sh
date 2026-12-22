#!/bin/bash
# build-payload.sh COMMIT OUTPUT.tar
#
# Builds the Flatpak GL extension for every supported Freedesktop runtime from
# one Mesa commit and packs the OSTree repository as OUTPUT.tar (top directory
# "repo"). Runs as root in a privileged fedora:44 aarch64 container; the build
# itself runs as an ordinary user, because bubblewrap needs one.
# /var/tmp/gl-work/state is build state worth keeping for the next build: mount
# /var/tmp/gl-work and put the old state there to start warm.
# AURORA_LIBVA_COMMIT and AURORA_LIBVA_SHA256 name the video driver (plan.py).
set -euo pipefail
commit=${1:?Mesa commit}
output=$(realpath -m "${2:?output tar}")
[[ $commit =~ ^[0-9a-f]{40}$ ]]
: "${AURORA_LIBVA_COMMIT:?}" "${AURORA_LIBVA_SHA256:?}"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
branches=(25.08 26.08)

if [[ $(id -u) == 0 ]]; then
  # dnf stays on a mirror that sends 1 kB/s; one held a build up for 28 minutes.
  printf 'minrate=200k\ntimeout=15\n' >> /etc/dnf/dnf.conf
  dnf install -y -q ccache flatpak flatpak-builder ostree dbus-daemon python3 git tar gzip curl
  useradd -m glbuilder
  # flatpak-builder names a cache ref after this path: letters and dashes only.
  install -d -o glbuilder "$(dirname "$output")" /var/tmp/gl-work
  chown -R glbuilder: /var/tmp/gl-work
  exec runuser -u glbuilder -- env HOME=/home/glbuilder \
    dbus-run-session -- bash "$here/build-payload.sh" "$commit" "$output"
fi

retry() {
  local attempt
  for attempt in 1 2 3; do
    "$@" && return 0
    sleep $((attempt * 10))
  done
  return 1
}

work=/var/tmp/gl-work
export AURORA_MESA_COMMIT=$commit AURORA_MESA_ARCHIVE=$work/mesa-$commit.tar.gz
retry curl -fsSL -o "$AURORA_MESA_ARCHIVE" \
  "https://codeload.github.com/aurora-silicon/mesa/tar.gz/$commit"
retry flatpak remote-add --user --if-not-exists flathub \
  https://dl.flathub.org/repo/flathub.flatpakrepo
for branch in "${branches[@]}"; do
  state=$work/state/$branch
  refs=("org.freedesktop.Platform/aarch64/$branch"
        "org.freedesktop.Sdk/aarch64/$branch"
        "org.freedesktop.Sdk.Extension.llvm22/aarch64/$branch")
  retry flatpak install --user --noninteractive --no-related -y flathub "${refs[@]}"
  # Nothing built with another runtime, SDK or LLVM is reused: start empty.
  stamp=$(for ref in "${refs[@]}"; do flatpak info --user --show-commit "$ref" || exit 1; done)
  if [[ $(cat "$state/built-with" 2>/dev/null) != "$stamp" ]]; then
    echo "Flatpak $branch: no state from this runtime, building everything"
    rm -rf "$state"
  fi
  mkdir -p "$state/ccache"
  echo "$stamp" > "$state/built-with"
  echo 'max_size = 1G' > "$state/ccache/ccache.conf"
done

# Both runtimes at once: each build has long single-threaded parts.
pids=()
for branch in "${branches[@]}"; do
  AURORA_STATE_DIR=$work/state/$branch bash "$here/build-extension.sh" \
    "$branch" "$work/repo" "$work/work-$branch" > >(sed -u "s/^/[$branch] /") 2>&1 &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
for branch in "${branches[@]}"; do
  rm -rf "$work/work-$branch" "$work/state/$branch/build"
  CCACHE_DIR=$work/state/$branch/ccache ccache -s | sed "s/^/[$branch ccache] /"
done
python3 "$here/validate-repository.py" --repo "$work/repo" --commit "$commit"
# ostree checkout leaves an uncompressed cache that is not part of the payload.
rm -rf "$work/repo/uncompressed-objects-cache"
tar --sort=name --owner=0 --group=0 --numeric-owner -cf "$output" -C "$work" repo
sha256sum "$output"
