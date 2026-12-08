---
name: oncelock-reporting-inside-init
description: A "current value" accessor backed by OnceLock::get returns empty/default while it is called from inside its own get_or_init closure — pass the local value to panics raised during initialisation
metadata:
  type: reference
---

Found in the B0 review (2026-12-06, `2026-12-06-ffi-binding-style/results/B0-review.md` R1): the generated loader's `panic_condition_not_met()` rendered `loaded_library_paths()`, i.e. `LIBS.get()`, but it runs inside `LIBS.get_or_init(|| ..)` — the cell is still unset, so the panic said `Found libraries: []` where today's code printed the loaded paths. `OnceLock::get` does not deadlock or panic on re-entry (plain atomic load), it just answers `None`, which makes the bug silent.

Rule: inside an initialisation closure never report state through the public getter of the cell being initialised; hand the local data to the failure path (`panic_condition_not_met(&libs)`). Test each panic path by running it — a missing-symbol run (raised after initialisation) showed the right list and hid the bug; the probe-failure run (only a library without the probe loads) exposed it.
