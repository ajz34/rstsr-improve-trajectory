---
name: rstsr-cuda-alpha-policy
description: Owner states rstsr-cuda is unreleased and will stay alpha for some time; large behavior changes are accepted across the whole CUBIN/NVRTC grill (2026-12-08).
metadata:
  type: user
---

Owner statement, 2026-12-08, in the CUBIN/NVRTC grill:

> rstsr-cuda has not been released yet, and will stay alpha for several time.
> So large behavior change is accepted; this comment not only applied to this
> question, but the whole grill session.

Applies to the whole CUBIN/NVRTC decision, not just the env-selector question.
Consequence: staging for downstream backward compatibility is unnecessary;
correctness evidence and a revertible history still are.
