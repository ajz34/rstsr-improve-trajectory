---
name: CUDA indexing family implementation
description: Architecture and semantic contracts for nonzero/mask/fancy indexing and duplicate index_put delivered in rstsr #216.
metadata: type: reference
---

Merged rstsr #216 as `1034c73e` (2026-12-17), implementing F13-F16 and C3 on CUDA+HIP. Nonzero and mask_select share fixed-grid count/scan/emit compaction (256 threads, at most 256 blocks, no atomics). mask_select writes canonical device-order output: Row `j*B+t`, Col `j+count*t`; the same PR fixes the pre-existing CPU serial/rayon ColMajor block-placement bug. mask_fill is separate elementwise masked write and rejects broadcast destinations and bool mask/destination raw storage aliases after empty early return.

Fancy indexing uses a host FancyPlan plus u64 descriptor table and separate gather/scatter kernels. base_layout is authoritative because Insert adds stride-0 axes and Select folds integer selections into offset; do not derive its rank as la.rank-indexers. Empty bulk skips indexer bounds/reads (empty [99] is valid), but empty base still validates. Indexer layouts support offset, negative/broadcast/mixed ranks; scratch/read guards must outlive launch.

array_index_assign is parallel over disjoint base positions and serial over bulk in device order, exactly reproducing duplicate last-wins without atomics. index_put instead builds sorted (destination,last source k) pairs on host and writes each unique destination once; selection size is indices.len*n_rest, not unique*n_rest. mask_select output capacity is caller-guaranteed at least count*B and not host-validated; count==0 accepts any buffer and writes nothing, so do not retain true-mask under-capacity error tests. Direct scatter/index_put/mask_fill trait docs carry no-alias preconditions; safe tensor COW normally detaches.

Core also gained mask_fill broadcast rejection and strict post-broadcast value shape checks for array-valued assignment and index_put (Basic indexing keeps assign_f behavior). mask_assign and broadcast acceptance can be order-dependent; do not label them order-independent. Accepted costs: host staging/count readback, serial trailing emission and bulk-serial duplicate loops; no performance claims. F17/F18, sort family, batched/fallible resolution and optimized compaction/scatter remain deferred. Final matrices: CUDA 360 lib/27 doc/422 row/434 develop; HIP 350/14/422/347; CPU serial/Faer 733, OpenBLAS 565. Incremental and final combined reviews plus independent re-reviews passed.
