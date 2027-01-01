#!/usr/bin/env python3
"""Run a Gallium test binary under the asahi no-op DRM shim.

The shim intercepts open() through LD_PRELOAD, so it has to be in the
environment of the process itself; meson's test env cannot name a build target
path portably from the test declaration alone. usage: run-shim.py <shim.so>
<binary> [args...]
"""
import os
import resource
import signal
import subprocess
import sys

shim, binary = sys.argv[1], sys.argv[2]
env = dict(os.environ)
preload = env.get("LD_PRELOAD")
env["LD_PRELOAD"] = shim + (":" + preload if preload else "")
env.setdefault("ASAHI_SHIM_CHIP", "g17p")
status = subprocess.call([binary] + sys.argv[3:], env=env)
if status < 0:
    # Preserve a native crash as a signal, not a modulo-256 exit status.
    # Keep subprocess's default signal restoration and fd handling for the test.
    signum = -status
    # The test process already had its own chance to write a core dump.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if signum not in (signal.SIGKILL, signal.SIGSTOP):
        signal.signal(signum, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signum})
    os.kill(os.getpid(), signum)
sys.exit(status)
