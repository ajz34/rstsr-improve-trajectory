# Header-only access to DTK

Date: 2026-12-10. Question: can the DTK headers be downloaded without the
full multi-gigabyte toolkit tarball?

## 1. There is no official header-only package

The public mirror exposes one monolithic tarball per OS, for example:

    https://download.sourcefind.cn:65024/file/1/DTK-26.10/Ubuntu22.04/DTK-26.10-Ubuntu22.04-x86_64.tar.gz

The file-list API returns only that tarball and its `.md5`:

    https://download.sourcefind.cn:65024/api-static/file/ListFile?CategoryID=1&Path=/DTK-26.10/Ubuntu22.04

`compiler/` contains DCC packages, `dtk_extension_packages/` contains only
hipDNN/DuImageCodec, and there is no `headers`, `include`, `dev` or `-devel`
tarball. Directory listings do not support zip/tar-on-demand, and there is no
per-file endpoint inside the tarball.

## 2. What HTTP Range can do

The server supports byte ranges (`Accept-Ranges: bytes`, `206`). However,
the tarball is one gzip stream, so an arbitrary member cannot be decompressed
on its own.

Measured on the Ubuntu 24.04 DTK 26.10 tarball (3,653,732,295 bytes):

| Point | Compressed offset |
| --- | ---: |
| `dtk-26.10/hip` starts | 85,327,882 |
| `dtk-26.10/hip/include` starts | 89,915,402 |
| merged `dtk-26.10/include` starts | 3,649,306,634 |
| end of archive | 3,653,732,295 |

The complete HIP header directory is early in the archive. A 130 MiB prefix
(136,314,880 bytes) extracts all 105 files of `hip/include/hip`, and a
recursive diff against the full extraction is empty. Verified recipe:

```bash
curl -sS -r 0-136314879 -o dtk-prefix.tar.gz "$URL"
# tar reports a truncated stream at EOF; the hip headers are complete
tar xzf dtk-prefix.tar.gz --wildcards '*/hip/include/*' 2>/dev/null || true
```

This yields HIP/HIPRTC headers only, not hipBLAS/rocBLAS/hipFFT/etc. It also
works on the 26.04.2 DCC package, but see the caveat below.

The merged `include/` tree is the opposite case: it is the last 4.4 MB of the
same gzip stream. Its first bytes are not a gzip member, and raw inflate from
that offset fails (`invalid stored block lengths`). A tail-only range request
therefore cannot extract it; one would need the whole prefix or a separately
built gzip random-access index.

## 3. Header bundle from the already extracted DTK 26.10

A self-contained subset was created from the local DTK 26.10 extraction:

    /home/a/dtk/dtk-26.10-hiprc-headers.tar.gz
    5,425,496 bytes
    sha256 31eeab2d07d64d2f9c146d32b86f9268bc1cc0343cb5a25a2c26be7fbe064580

Contents: the merged `include/` tree (all 13 hiprc modules, including
`hipblaslt`, `miopen`, `rccl` and `hip/hiprtc.h`) plus `roctracer/include/`
(`roctx.h` is reachable as `<roctracer/roctx.h>`). Symlinks were dereferenced,
so the bundle does not depend on the DTK directory layout. It is not an
official Hygon artifact and contains no libraries or compiler.

## 4. 26.04.2 DCC caveat

The `compiler/` tree does contain packages labelled 26.04.2:

    compiler/DTK-26.04.2-DCC_26.04/
    compiler/DTK-26.04.2-DCC_26.06/

A 130 MiB prefix of the DCC 26.06 Ubuntu 20.04 tarball yields complete
`hip/include` headers, but they are **HIP 6.3.26332** (githash `9b6a210c`),
not the HIP 7.2.26365 used by the DTK 26.10 toolkit. DCC is a compiler
package line, not the 7.2 DTK stack. The full DTK 26.04.2 toolkit is still
not listed in the main DTK directory.

## 5. Recommendation

- For hiprc header/bindgen work, use the 5.2 MB bundle above.
- To inspect only HIP headers of a new DTK release, use the 130 MiB prefix
  range recipe and extract `hip/include`.
- For the math libraries, there is no public header-only shortcut: download
  the full tarball once, or ask the vendor for a split `-dev`/headers package.
