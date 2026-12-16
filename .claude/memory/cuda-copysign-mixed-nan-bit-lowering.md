---
name: CUDA copysign mixed-NaN bit lowering
description: CUDA mixed-width copysign can lose NaN sign through arithmetic lowering; use verified bit composition, with f64 hi/lo words.
metadata: type: reference
---

Verified on RTX 5070 / CUDA 13.4 during rstsr #215 (squash `00977b77`): generated `copysign(f64_nan, (double)f32_sign)` could lower to arithmetic DADD `±|x|`, preserving the NaN magnitude's original sign and ignoring y. A 64-bit `__double_as_longlong` mask could fold back into the same arithmetic. The working f64 expression uses `__double2hiint`/`__double2loint`/`__hiloint2double` with high-word masks, producing integer register operations; f32 uses `__float_as_uint`/`__uint_as_float`. Compose x magnitude bits with only y's sign after casting both to the output width. Exact shared CPU/CUDA/HIP tests cover NaN payload/sign, mixed scalar roles, zeros and finite values; HIP hardware also passed. Do not normalize the sign-mask token or replace this with a libdevice call without rerunning generated-source and hardware evidence. A host-side expression-string pin is optional deferred follow-up, not a substitute for the exact hardware regression.
