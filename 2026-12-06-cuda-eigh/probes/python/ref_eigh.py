"""NumPy/SciPy reference for the eigh probes: processes a job file, one job per line.

    std <a.npy> <UPLO> <w.npy> <v.npy>
    gen <a.npy> <b.npy> <itype> <UPLO> <w.npy> <v.npy>

Inputs are (n, n) arrays (real or complex, any order flag; the Rust side writes
them Fortran-ordered). Outputs: `w` (float64, ascending) and `v` saved as the
C-order array `v.T`, i.e. the raw bytes are the column-major eigenvector matrix
V (eigenvector k in column k) - the layout the Rust probes read back.
"""
import sys

import numpy as np
import scipy.linalg as sla


def main(jobfile):
    with open(jobfile) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "std":
                _, a_path, uplo, w_path, v_path = parts
                a = np.load(a_path)
                w, v = np.linalg.eigh(a, UPLO="L" if uplo == "L" else "U")
            elif parts[0] == "gen":
                _, a_path, b_path, itype, uplo, w_path, v_path = parts
                a = np.load(a_path)
                b = np.load(b_path)
                w, v = sla.eigh(a, b, type=int(itype), lower=(uplo == "L"))
            else:
                raise ValueError(parts[0])
            np.save(w_path, np.ascontiguousarray(w, dtype=np.float64))
            np.save(v_path, np.ascontiguousarray(v.T))


if __name__ == "__main__":
    main(sys.argv[1])
