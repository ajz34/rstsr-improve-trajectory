# Evaluation-only device-properties shim

Appended to the scratch copy's generated `src/hip/sys/mod.rs` (never to the
real generated file). It maps the name hiprc already uses onto DTK's modern
pair, so the safe layer and examples compile unchanged:

```rust
// Evaluation-only shims for DTK headers (scratch copy, not hiprc).
pub type hipDeviceProp_tR0600 = hipDeviceProp_t_v2;
pub unsafe fn hipGetDevicePropertiesR0600(
    prop: *mut hipDeviceProp_tR0600,
    deviceId: ::std::os::raw::c_int,
) -> hipError_t {
    unsafe { hipGetDeviceProperties_v2(prop, deviceId) }
}
```

Type facts:

- DTK `hipDeviceProp_t_v2` has 108 fields; ROCm `hipDeviceProp_tR0600` has
  107. The extra field is `int gcnArch`, appended after `asicRevision`, so
  the first 107 fields have the same layout. The C sizes are 1480 vs 1472
  bytes, so a caller must allocate the DTK size. Mapping `R0600` to `_v2`
  does that; the reverse (passing a 1472-byte R0600 buffer to DTK `_v2`)
  would overflow by 8 bytes.
- DTK exports `hipGetDeviceProperties_v2` and **not**
  `hipGetDevicePropertiesR0600`. The wrapper above is a compile-time proof
  that the mapping fits hiprc's call site; it was not executed on a DCU.

The alternative is a cfg branch in `src/hip/safe/core.rs` /
`src/hip/result.rs` that calls `_v2` directly under `dtk-*`. That avoids
renaming generated declarations but changes the public return type or adds a
conversion; the generator-level mapping keeps the existing API shape.
