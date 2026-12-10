#!/usr/bin/env python3
"""Load every DTK library used by hiprc and report failures.

Requires DTKROOT and an env.sh-shaped LD_LIBRARY_PATH. No device is touched.
"""

import ctypes
import os
import sys

LIBS = [
    "libhipblas.so.3",
    "libhipblaslt.so.0",
    "libhipfft.so.0",
    "libhiprand.so.1",
    "libhipsolver.so.0",
    "libhipsparse.so.1",
    "librocblas.so.5",
    "librocsolver.so.0",
    "libMIOpen.so.1",
    "librccl.so.1",
    "libroctx64.so.1",
    "libgalaxyhip.so.5",
]


def main() -> int:
    root = os.environ.get("DTKROOT")
    if not root:
        print("set DTKROOT to the DTK prefix", file=sys.stderr)
        return 2
    failed = 0
    for name in LIBS:
        path = os.path.join(root, "lib", name)
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        else:
            print(f"OK   {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
