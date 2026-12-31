# Copyright 2026 Aurora Silicon
# SPDX-License-Identifier: MIT
"""Check which emulation hints the next runs of a program recall."""

import os
import subprocess
import sys
import tempfile
import unittest

TEST = os.path.abspath(sys.argv.pop(1))
BACKENDS = ("MULTI_FILE", "SINGLE_FILE", "DATABASE")

# Two bits for each hint that is a mask.
HINTS = {"min_lod": 1 << 23 | 1, "sparse_bda": 1, "lod_bias": 3,
         "long_texel": 3, "store_window": 3}
NONE = dict.fromkeys(HINTS, 0)


class Hints:
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("MESA_", "BRL_", "HK_"))}
        self.env["MESA_SHADER_CACHE_DIR"] = self.directory
        for backend in BACKENDS:
            self.env["MESA_DISK_CACHE_" + backend] = str(backend == self.backend).lower()

    def run_program(self, name, build=1, gpu="16S", env={}, old_long_texel=False,
                    old_border=False, **hints):
        """Set hints in one process and return those that it started with."""
        # Wine passes the Windows path of the program as argv[0].
        argv = [f"Z:\\Games\\{name}", str(build), gpu]
        if name is None:
            argv.append("--no-name")
        if old_long_texel:
            argv.append("--old-long-texel")
        if old_border:
            argv.append("--old-border")
        argv += [f"{hint}={bits}" for hint, bits in hints.items()]
        output = subprocess.run(argv, executable=TEST, env=self.env | env,
                                check=True, stdout=subprocess.PIPE, text=True).stdout
        recalled = dict(line.split() for line in output.splitlines())
        self.build = recalled.pop("build")
        return {hint: int(bits) for hint, bits in recalled.items()}

    def test_next_run(self):
        for hint, bits in HINTS.items():
            with self.subTest(hint):
                program = hint + ".exe"
                self.assertEqual(self.run_program(program, **{hint: bits}), NONE)
                self.assertEqual(self.run_program(program), NONE | {hint: bits})

    def test_other_program(self):
        self.run_program("a.exe", **HINTS)
        self.assertEqual(self.run_program("b.exe"), NONE)
        self.assertEqual(self.run_program("a.exe"), HINTS)

    def test_new_driver_build(self):
        self.run_program("a.exe", build=1, **HINTS)
        old = self.build
        self.assertEqual(self.run_program("a.exe", build=2), HINTS)
        self.assertNotEqual(self.build, old)
        self.assertEqual(self.run_program("b.exe", build=2), NONE)

    def test_mask_grows(self):
        self.run_program("a.exe", lod_bias=2, min_lod=1, long_texel=2,
                         store_window=1)
        self.assertEqual(self.run_program("a.exe"),
                         NONE | {"lod_bias": 2, "min_lod": 1, "long_texel": 2,
                                 "store_window": 1})
        self.run_program("a.exe", lod_bias=1, min_lod=1 << 23, long_texel=1,
                         store_window=2)
        self.assertEqual(self.run_program("a.exe"),
                         NONE | {"lod_bias": 3, "min_lod": 1 << 23 | 1,
                                 "long_texel": 3, "store_window": 3})

    def test_old_long_texel(self):
        # It does not say which types were long, so it must not become a bit.
        self.run_program("a.exe", old_long_texel=True)
        self.assertEqual(self.run_program("a.exe"), NONE)
        self.run_program("a.exe", long_texel=2)
        self.assertEqual(self.run_program("a.exe"), NONE | {"long_texel": 2})

    def test_old_border_ignored(self):
        # Border emulation is descriptor-scoped; stale "border" hints must be ignored.
        self.run_program("a.exe", old_border=True)
        self.assertEqual(self.run_program("a.exe"), NONE)

    def test_unnamed_program(self):
        for name in ("", None):
            with self.subTest(name):
                self.run_program(name, **HINTS)
                self.assertEqual(self.run_program(name), NONE)
        self.assertEqual(self.run_program("a.exe"), NONE)

    def test_other_gpu(self):
        self.run_program("a.exe", gpu="16S", **HINTS)
        self.assertEqual(self.run_program("a.exe", gpu="17C"), NONE)

    def test_environment(self):
        noborder = {"BRL_PERFTEST": "noborder"}
        self.run_program("a.exe", **HINTS)
        self.assertEqual(self.run_program("a.exe", env=noborder), NONE)

    def test_cache_disabled(self):
        disabled = {"MESA_SHADER_CACHE_DISABLE": "true"}
        self.assertEqual(self.run_program("a.exe", env=disabled, **HINTS), NONE)
        self.assertEqual(os.listdir(self.directory), [])
        self.assertEqual(self.run_program("a.exe", **HINTS), NONE)
        self.assertEqual(self.run_program("a.exe", env=disabled), NONE)


for backend in BACKENDS:
    globals()[backend] = type(backend, (Hints, unittest.TestCase),
                              {"backend": backend})

if __name__ == "__main__":
    unittest.main()
