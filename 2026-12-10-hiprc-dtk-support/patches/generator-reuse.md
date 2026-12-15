# Evaluation-only generator reuse changes

These two edits were applied in the scratch copy
(`/home/a/dtk/hiprc-dtk-eval`) only, to let the DTK headers generate. They are
not a proposed permanent configuration: a real DTK variant still needs a
DTK-aware ownership decision for these types.

```diff
--- a/bindings_generator/src/modules.rs
+++ b/bindings_generator/src/modules.rs
@@ -155,7 +155,7 @@
             },
             Reuse {
                 owner: "hipblas_common",
-                types: &["hipblasStatus_t", "hipblasComputeType_t"],
+                types: &["hipblasStatus_t", "hipblasComputeType_t", "hipblasOperation_t"],
             },
         ],
     },
@@ -402,6 +402,7 @@
                     "hipStream_t",
                     "ihipStream_t",
                     "hipDataType",
+                    "hipLibraryPropertyType",
                     "__BindgenOpaqueArray8",
                     "__BindgenOpaqueArray16",
                     "float2",
```

Why they are needed:

- DTK hipBLASLt declares `hipblasOperation_t` inline rather than importing it
  from a `hipblas-common` header (DTK has no such header). The generator's
  duplicate-type check otherwise rejects the module.
- DTK hipSPARSE declares `hipLibraryPropertyType`, which the reuse table
  assigns to `hip`; without the entry the duplicate check rejects hipSPARSE.

For a real DTK variant, the cleaner fix is a DTK-specific module layout:
either let DTK hipBLAS/hipBLASLt own these types directly, or provide a small
DTK `hipblas_common` shim. Reusing the ROCm-generated enum is acceptable for
the shared 0–10 values, but it cannot represent the fact that DTK lacks the
FP8 values 100–103.
