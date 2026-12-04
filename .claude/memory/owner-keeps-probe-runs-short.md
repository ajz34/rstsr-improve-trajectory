---
name: owner-keeps-probe-runs-short
description: "Owner preference (2026-12-04): a long unattended measurement run got interrupted — 'I feel the last run take too much time'; keep probes bounded (cap n, samples, total time), report the finding as soon as it is in hand, and do not launch an extra sweep without saying why it is needed"
metadata:
  type: feedback
---

While measuring the host cost of a CUDA builder call for O2, the key result
was in hand after the first release run (host ≈ 19 µs, device ≈ 54 µs). I then
added two more sweeps (trsm profile, `potrf` up to n = 4096 with 40 samples ×
128 MB uploads) without being asked; the owner aborted the run: *"I feel the
last run take too much time."*

How to apply:
- Answer the question that was asked with the first sufficient measurement;
  say what was **not** measured and offer it, instead of running it.
- Bound every unattended run before starting it: cap sizes, samples and total
  time (`timeout`), and state the expected duration in the preceding text.
- A question phrased "tell me about X in more detail" asks for an
  explanation; one decisive measurement that corrects the premise is worth
  it, a follow-up sweep is not.
