# Commands and observed outputs

Local values used below:

```sh
export DTK=/home/a/dtk/dtk-26.10/dtk-26.10
export SCRATCH=/home/a/dtk/hiprc-dtk-eval
export HEADERS=/home/a/dtk/hiprc-dtk-headers
```

The scratch copy is a copy of hiprc `ddd08c2` with `target/`, `.git/`, and
local records excluded. The real checkout was not modified.

## 1. Header snapshot for the generator

The generator's manifest format is `version<TAB>include-root`. A label of
`7.2.4` is used deliberately to exercise the existing `rocm-07020` gates:

```sh
mkdir -p "$HEADERS"
printf '7.2.4\t%s\n' "$DTK/include" > "$HEADERS/manifest.tsv"
cat "$HEADERS/manifest.tsv"
```

## 2. Generate DTK bindings

```sh
cd "$SCRATCH"
cargo run -q -p bindings_generator -- \
  --headers-dir "$HEADERS" --only hip
```

Raw output: `$SCRATCH/target/bindings/hip-7.2.4.rs`.
For the full module set, run without `--only`, or repeat with:

```sh
for m in hiprtc hipblas hipblaslt hipfft hiprand hipsolver hipsparse \
         rocblas rocsolver miopen rccl roctx; do
  cargo run -q -p bindings_generator -- --headers-dir "$HEADERS" --only "$m"
done
```

Two generation failures appeared before the scratch reuse patches:

```text
Error: hipblaslt: 'hipblasOperation_t' duplicates a type owned by 'hipblas_common';
       add it to the reuse table or exclude it from the bindings
Error: hipsparse: 'hipLibraryPropertyType' duplicates a type owned by 'hip';
       add it to the reuse table or exclude it from the bindings
```

They were fixed only in the scratch copy (see `../patches/generator-reuse.md`).

## 3. Compile against DTK-generated sys

```sh
cd "$SCRATCH"
cargo check --lib --examples \
  -F rocm-07020,hipfft,hipsolver,hipsparse,rocblas,rocsolver,miopen,rccl,roctx
```

Observed: `Finished dev profile ...` and exit 0. This covers all 13
DTK-present modules; `hiptensor`, `hipfile`, `hipsparselt`, and
`rocprofiler` are excluded because DTK has no headers for them.

The all-targets check still fails the shape-regression test:

```sh
cargo check --all-targets -F rocm-07020
```

Observed (5 errors, all in `tests/pre_v7_ffi_types.rs`):

```text
error[E0308]: mismatched types
  hipCtxGetApiVersion: expected *mut u32, found *mut i32
error[E0560]: struct `hipblaslt_f8` has no field named `__x`
  available fields are: `data`
error[E0560]: struct `hipblaslt_f8_fnuz` has no field named `__x`
error[E0560]: struct `hipblaslt_bf8` has no field named `__x`
error[E0560]: struct `hipblaslt_bf8_fnuz` has no field named `__x`
```

The scratch copy maps the device-properties pair to DTK's `_v2` API (see
`../patches/hip-sys-shim.md`); this is what makes the library compile.

## 4. Build detection under DTK environment

```sh
cd /home/a/rstsr_pack/hiprc
export PATH="$DTK/hip/bin:$PATH"
export HIP_PATH="$DTK/hip"
export ROCM_PATH="$DTK"
cargo check --no-default-features -vv 2>&1 |
  grep -E 'HIPRC_ABI_NODE|HIPRC_DETECTED|HIPRC_BUILD_LIB_DIR'
```

Observed:

```text
cargo:rustc-env=HIPRC_ABI_NODE=rocm-07020
cargo:rustc-env=HIPRC_DETECTED_VERSION=7.2.26365
cargo:rustc-env=HIPRC_DETECTED_ROOT=$DTK/hip
cargo:rustc-env=HIPRC_BUILD_LIB_DIR=$DTK/hip/lib
```

The root is `<DTK>/hip`, not `<DTK>`; the math libraries are not in
`<DTK>/hip/lib`.

## 5. `--from-install` on a DTK root

```sh
cd /home/a/rstsr_pack/hiprc
HIPRC_HEADERS_DIR=/home/a/dtk/dtk-header-test \
  bash scripts/fetch-rocm-headers.sh --from-install "$DTK"
```

Observed:

```text
prepared ROCm 7.2.26365 headers from $DTK in
  /home/a/dtk/dtk-header-test/rocm-7.2.26365/include
manifest: /home/a/dtk/dtk-header-test/manifest.tsv
```

It exits 0 but produces a broken snapshot:

```text
include/hip -> ../hip/include/hip        (dangling)
include/roctracer -> ../roctracer/include (dangling)
204 files, 14 MB, SHA256SUMS lacks hip headers
```

The dereferenced `$DTK/include` is 49 MB. Do not use this output for DTK.

## 6. Library load probe

The probe is `probe/load_dtk_libs.py`:

```sh
export DTKROOT="$DTK"
export LD_LIBRARY_PATH="$DTK/lib:$DTK/hip/lib:$DTK/.hyhal/lib:$DTK/.hyhal/lib64:$DTK/.hyhal/rocm_smi/lib:$DTK/dcc/lib:$DTK/dcc/gcvm/lib:$DTK/hsa/lib"
export HYHAL_PATH="$DTK/.hyhal"
python3 probe/load_dtk_libs.py
```

Observed: all 12 libraries load (`hipblas`, `hipblaslt`, `hipfft`,
`hiprand`, `hipsolver`, `hipsparse`, `rocblas`, `rocsolver`, `MIOpen`,
`rccl`, `roctx64`, `galaxyhip`), with a one-line
`get hyhal driver version error!` on stderr. Without
`$DTK/dcc/lib:$DTK/.hyhal/rocm_smi/lib`, four of them fail on
`libomp.so` / `librocm_smi64.so.2`.

Device probe:

```python
import ctypes, os
lib = ctypes.CDLL(os.path.join(os.environ["DTKROOT"], "hip/lib/libamdhip64.so"))
print(lib.hipInit(0))            # 100
n = ctypes.c_int()
print(lib.hipGetDeviceCount(ctypes.byref(n)), n.value)  # 100 0
```

## 7. Symbol audit

Functions used by hand-written hiprc code versus symbols exported by DTK:

```sh
cd "$SCRATCH"
python3 - <<'PY'
import re, subprocess, pathlib
D = pathlib.Path('/home/a/dtk/dtk-26.10/dtk-26.10')
libs = {
 'hip': D/'hip/lib/libgalaxyhip.so.5.2.26365.2328-0599bcb4',
 'hiprtc': D/'hip/lib/libgalaxyhip.so.5.2.26365.2328-0599bcb4',
 'hipblas': D/'lib/libhipblas.so.3',
 'hipblaslt': D/'lib/libhipblaslt.so.0',
 'hipfft': D/'lib/libhipfft.so.0',
 'hiprand': D/'lib/libhiprand.so.1',
 'hipsolver': D/'lib/libhipsolver.so.0',
 'hipsparse': D/'lib/libhipsparse.so.1',
 'rocblas': D/'lib/librocblas.so.5',
 'rocsolver': D/'lib/librocsolver.so.0',
 'miopen': D/'lib/libMIOpen.so.1',
 'rccl': D/'lib/librccl.so.1',
 'roctx': D/'lib/libroctx64.so.1',
}
for mod, lib in libs.items():
    raw = pathlib.Path('target/bindings') / f'{mod}-7.2.4.rs'
    funcs = set(re.findall(r'pub (?:unsafe )?fn ([A-Za-z_][A-Za-z0-9_]*)', raw.read_text()))
    used = set()
    for p in (pathlib.Path('src')/mod).rglob('*.rs'):
        if 'sys' in p.parts:
            continue
        used |= set(re.findall(r'sys::([A-Za-z_][A-Za-z0-9_]*)', p.read_text()))
    used &= funcs
    out = subprocess.check_output(['nm','-D','--defined-only',str(lib)], text=True)
    exports = {l.split()[2].split('@')[0] for l in out.splitlines() if len(l.split()) >= 3}
    missing = sorted(n for n in used if n not in exports)
    print(f'{mod}\t{len(used)}\t{len(missing)}\t{",".join(missing)}')
PY
```

Observed:

```text
hip     100 0
hiprtc  13  0
hipblas 32  0
hipblaslt 13 0
hipfft  52  0
hiprand 26  0
hipsolver 802 0
hipsparse 563 0
rocblas 1243 3 rocblas_dgemm_kernel_name,rocblas_hgemm_kernel_name,rocblas_sgemm_kernel_name
rocsolver 927 0
miopen  228 0
rccl    22  0
roctx   5   0
```

The `hip` count excludes `hipGetDevicePropertiesR0600`, which is not declared
in the DTK raw file; counting it gives 101 used / 1 missing.

## 8. ABI probes

```sh
readelf -d "$DTK/hip/lib/libgalaxyhip.so.5" |
  grep -E 'SONAME|RUNPATH'
objdump -T "$DTK/hip/lib/libgalaxyhip.so.5" |
  grep ' hipGetDeviceProperties'
objdump -T "$DTK/hip/lib/libgalaxyhip.so.5" |
  grep -oE 'hip_[0-9]+\.[0-9]+' | sort -u   # empty: no hip_* nodes
```

Observed SONAME: `libgalaxyhip.so.5`; RUNPATH:
`/opt/dtk/lib:/opt/dtk/lib64:/opt/hyhal/lib`. The two device-properties
symbols are `hipGetDeviceProperties` and `hipGetDeviceProperties_v2`, both
versioned `HIP`.

Struct comparison used bindgen output and a field-list diff; the key result
is `hipDeviceProp_t_v2` 108 fields vs `hipDeviceProp_tR0600` 107, with
`gcnArch` appended, and `hipXtDesc_t` gaining `outsize[64]` before
`hipXtState`.

## 9. ROCm 7.2.3 headers (follow-up)

No additional DTK package was downloaded. Official ROCm 7.2.3 headers were
fetched with the project script:

```sh
cd /home/a/rstsr_pack/hiprc
HIPRC_HEADERS_DIR=/home/a/rocm/downloads/hiprc-rocm-headers \
  bash scripts/fetch-rocm-headers.sh 7.2.3
```

Observed:

```text
downloading hip-dev7.2.3_7.2.53211.70203-90~24.04_amd64.deb
...
prepared ROCm 7.2.3 headers from packages in
  /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.3/include
```

The script keeps one snapshot per minor in `manifest.tsv`; the 7.2.4
directory remains but its manifest entry is replaced. For the comparison,
two temporary manifests were used:

```sh
mkdir -p /home/a/rocm/headers-7.2.3 /home/a/rocm/headers-7.2.4
printf '7.2.3\t%s\n' /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.3/include \
  > /home/a/rocm/headers-7.2.3/manifest.tsv
printf '7.2.4\t%s\n' /home/a/rocm/downloads/hiprc-rocm-headers/rocm-7.2.4/include \
  > /home/a/rocm/headers-7.2.4/manifest.tsv
```

Header comparison: 307 files each, three differing
(`hip/hip_version.h`, `miopen/config.h`, `roctracer/hsa_prof_str.h`); the
full diff is `../data/rocm-7.2.3-7.2.4-header.diff`.

Raw bindings were generated in a throwaway copy of hiprc with the same
generator for both snapshots:

```sh
cd /home/a/rocm/hiprc-rocm-723-eval
for m in hip hiprtc hipblas hipblaslt hipfft hiprand hipsolver hipsparse \
         rocblas rocsolver miopen rccl roctx; do
  cargo run -q -p bindings_generator -- \
    --headers-dir /home/a/rocm/headers-7.2.3 --only "$m"
done
```

All 13 generated `*-7.2.3.rs` files are byte-identical to the corresponding
`*-7.2.4.rs` files; no function-set difference. The current generator rejects
both snapshots on `hipsolver: reuse table lists 'hipblasDiagType_t' ...`;
the throwaway copy relaxed only that validation, which does not affect the
emitted declarations. See `../data/rocm-7.2.3-vs-7.2.4.md` for details.
