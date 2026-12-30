# SPDX-License-Identifier: MIT
"""Replay submitted hardware waits through test-hk-sync-dag on the CPU.

Example: python3 replay-hk-sync.py /path/to/test-hk-sync-dag trace.log 4496
For multi-ioctl submissions pass --chunk 64 (or the actual slice length).
This input format cannot reconstruct individual Vulkan barriers, addresses
or shader accesses. Historical ordinals remain opaque across ioctl cuts.
"""

import argparse
from pathlib import Path
import re
import subprocess


def packets(log, submit, chunk):
    count = [0, 0]
    before = [0, 0]
    rows = []
    expected = None
    for line in log:
        if not re.match(rf"^[SRC] s={submit} ", line):
            continue
        if line[0] == "S":
            if expected is not None or "dropped=0 " not in line:
                raise ValueError("ambiguous or dropped submit")
            expected = int(re.search(r" recs=(\d+)", line)[1])
            continue
        i = int(re.search(r" i=(\d+)", line)[1])
        if i != len(rows):
            raise ValueError(f"expected packet {len(rows)}, got {i}")
        if chunk and i % chunk == 0:
            before = count.copy()
        sq = int(line[0] == "C")
        m = re.search(r" bar=v(-|\d+),c(-|\d+)", line)
        if not m:
            raise ValueError(f"missing barrier for packet {i}")
        # The header is relative to its slice. The tiling fields were
        # recorded before ioctl splitting and are relative to the submit.
        full = [int(x) + before[j] if x != "-" else -1
                for j, x in enumerate(m.groups())]
        m = re.search(r" prior=v(\d+),c(\d+)", line)
        prior = list(map(int, m.groups())) if m else [0, 0]
        if sq == 0:
            m = re.search(r" ta=[S=]:v(-?\d+),c(-?\d+):pv(\d+),pc(\d+)", line)
            if not m:
                raise ValueError(f"missing render tiling fields for packet {i}")
            ta = list(map(int, m.groups()))
        else:
            ta = full + prior
            m = re.search(r" ta=v(\d+)", line)
            if m:
                ta[0], ta[2] = -1, int(m[1])
        rt = re.search(r" (?:rt|rq|as_build|m5_rq|m5_as_build|m5_as_update|"
                       r"m5_rt_trace_rays|m5_rt_inline_rq)=[1-9]", line)
        rows.append([sq] + full + prior + ta + [int(bool(rt))])
        count[sq] += 1
    if not rows or len(rows) != expected:
        raise ValueError(f"expected {expected} records, got {len(rows)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("submit", type=int)
    parser.add_argument("--chunk", type=int, default=0)
    args = parser.parse_args()
    with args.log.open(errors="replace") as log:
        rows = packets(log, args.submit, args.chunk)
    data = "".join(" ".join(map(str, row)) + "\n" for row in rows)
    subprocess.run([args.test.resolve(), "--replay"], input=data,
                   text=True, check=True)


if __name__ == "__main__":
    main()
