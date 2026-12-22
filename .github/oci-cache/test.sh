#!/bin/bash
# Local test against a throwaway registry on localhost:5599.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d "$here/t.XXXX"); trap 'docker rm -f oci-cache-test >/dev/null 2>&1; rm -rf -- "${T:?}"' EXIT
docker run -d --rm --name oci-cache-test -p 127.0.0.1:5599:5000 registry:2 >/dev/null || exit 1; sleep 2
c=$here/oci-cache; img=localhost:5599/x/cc; bad=0
ok(){ if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; bad=1; fi; }
mkdir -p "$T/a/0"; head -c 600000000 /dev/urandom > "$T/a/0/big"; echo hi > "$T/a/s"
$c pack "$T/a" "$T/o"; $c push "$T/o" $img:a
$c restore $img:a "$T/b" --unverified; ok "600 MB comes back identical (3 parts)" 'diff -r "$T/a" "$T/b" && [ $(ls "$T/o"/part-* | wc -l) = 3 ]'
$c push "$T/o" $img:a; ok "second push works" 'true'
# The refusals retry with pauses, so they run side by side.
(r=$($c restore $img:none "$T/n1" --unverified); echo "$? $r" > "$T/r1") &
(r=$($c restore localhost:5598/x/cc:a "$T/n2" --unverified); echo "$? $r" > "$T/r2") &
(r=$($c restore $img:a "$T/n3" --repo aurora-silicon/mesa --workflow flatpak-gl.yml); echo "$? $r" > "$T/r3") &
wait
ok "missing: warning, exit 0, no directory" 'grep -q "^0 .*none yet" "$T/r1" && [ ! -e "$T/n1" ]'
ok "server down: warning, exit 0, no directory" 'grep -q "^0 .*warning" "$T/r2" && [ ! -e "$T/n2" ]'
ok "no attestation: refused" 'grep -q "^0 .*not attested" "$T/r3" && [ ! -e "$T/n3" ]'
r=$($c restore $img:a "$T/b" --unverified); ok "non-empty target is left alone" '[[ $r == *"not empty"* ]] && diff -r "$T/a" "$T/b"'
d=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["layers"][1]["digest"][7:])' "$T/o/manifest.json")
f=/var/lib/registry/docker/registry/v2/blobs/sha256/${d:0:2}/$d/data
docker exec oci-cache-test sh -c "printf DAMAGED | dd of=$f bs=1 seek=1000 conv=notrunc 2>/dev/null"
got=$(curl -s "http://localhost:5599/v2/x/cc/blobs/sha256:$d" | sha256sum | cut -c1-64)
ok "test really serves a damaged part" '[ -n "$got" ] && [ "$got" != "$d" ]'
r=$($c restore $img:a "$T/n4" --unverified); ok "damaged part: refused, no directory" '[[ $r == *"is damaged"* ]] && [ ! -e "$T/n4" ]'; echo "$r"
ok "no leftovers" '[ -z "$(ls "$T" | grep restore)" ]'
exit $bad
