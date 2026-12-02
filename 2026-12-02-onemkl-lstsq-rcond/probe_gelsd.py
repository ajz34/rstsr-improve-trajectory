#!/usr/bin/env python3
"""Probe DGELSD's rank for rstsr's rank-deficient lstsq fixture on one library.

Usage: probe_gelsd.py <library> [<fixtures-dir>]

The fixtures dir defaults to $RSTSR_RESOURCES and must hold rstsr-test-manifest's
`a-f64.npy` / `b-f64.npy`. The matrix is a-f64.npy reshaped 1024x512 with column 2
replaced by column 0 + column 1 (exact rank 511); b is the first 1024 entries of
b-f64.npy; nrhs = 1.

RCOND_MODE selects the cutoff (default `def`, i.e. rstsr's eps * max(m, n)):
def | eps | e16 | e13 | half | zero | one | two | tiny.
"""

import ctypes
import os
import sys

import numpy as np

RCONDS = {
    "def": 1024 * np.finfo(np.float64).eps,
    "eps": np.finfo(np.float64).eps,
    "e16": 1e-16,
    "e13": 1e-13,
    "half": 0.5,
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "tiny": 1e-20,
}

lib_path = sys.argv[1]
fixtures = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("RSTSR_RESOURCES")
if not fixtures:
    sys.exit("give the fixtures directory as argument 2 or set RSTSR_RESOURCES")

mode = os.environ.get("RCOND_MODE", "def")
rcond_value = RCONDS[mode]

lib = ctypes.CDLL(lib_path)
dgelsd = lib.dgelsd_

m, n, nrhs = 1024, 512, 1
lda, ldb = m, m

a_row = np.load(f"{fixtures}/a-f64.npy")[: m * n].reshape(m, n)
a_row[:, 2] = a_row[:, 0] + a_row[:, 1]
b_row = np.load(f"{fixtures}/b-f64.npy")[:m]

i32 = ctypes.c_int
d = ctypes.c_double
s = np.zeros(n)
iwork = np.zeros(3 * n * 5 + 11 * n, dtype=np.int32)
rcond = d(rcond_value)


def call(a_row, rcond, work, lwork):
    a = np.asfortranarray(a_row)
    b = np.zeros((ldb, nrhs), order="F")
    b[:m, 0] = b_row
    rank, info = i32(0), i32(0)
    work_ptr = work.ctypes.data_as(ctypes.POINTER(d)) if isinstance(work, np.ndarray) else ctypes.byref(work)
    dgelsd(
        ctypes.byref(i32(m)), ctypes.byref(i32(n)), ctypes.byref(i32(nrhs)),
        a.ctypes.data_as(ctypes.POINTER(d)), ctypes.byref(i32(lda)),
        b.ctypes.data_as(ctypes.POINTER(d)), ctypes.byref(i32(ldb)),
        s.ctypes.data_as(ctypes.POINTER(d)), ctypes.byref(rcond),
        ctypes.byref(rank), work_ptr,
        ctypes.byref(i32(lwork)), iwork.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(info),
    )
    return rank.value, info.value


query = d(0.0)
_, info = call(a_row, rcond, query, -1)
assert info == 0, f"workspace query info={info}"
rank, info = call(a_row, rcond, np.zeros(int(query.value)), int(query.value))
assert info == 0, f"dgelsd info={info}"

cutoff = rcond_value * s[0]
print(f"lib    : {os.path.basename(lib_path)}")
print(f"rcond  : {mode} = {rcond_value:.17e}")
print(f"info   : {info}   rank: {rank}")
print(f"s[0]   : {s[0]:.17e}")
print(f"s[510] : {s[-2]:.17e}")
print(f"s[511] : {s[-1]:.17e}")
print(f"cutoff : {cutoff:.17e}   s[511] > cutoff: {s[-1] > cutoff}")
