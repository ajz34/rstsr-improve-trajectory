# Grilling: architecture of hiprc's cudarc-compatible wrapper

Started 2026-12-12, after the feasibility study in this directory (`README.md`).
The record of the design decisions belongs in hiprc `docs/decisions/` once
settled; this directory holds the grilling only.

## Initial prompt (user, verbatim)

> Good. On existing code (not the cudarc-compatible wrapper), we are probably
> either not going to change a lot on safe wrapper, or increase safe wrapper.
> FFI is generally considered to not be changed, unless very important
> situation.
> On cudarc-compatible wrapper, we usually use `use ... as ...`, but we allow
> difference, especially at safe wrapper. The cudarc-compatible wrapper of ffi
> part must be auto-generated, but safe wrapper can be parity check, not
> necessarily strict but better to be strict.
> Given on this assumption, you are going to /grill-me architecture decision.

## Constraints read from it

- Native FFI (`src/*/sys/mod.rs`): frozen; changes only in "very important"
  situations.
- Native safe wrappers: not reworked; may grow.
- Compat wrapper, FFI tier: `use … as …` usual; must be auto-generated.
- Compat wrapper, safe tier: differences allowed; a parity check, strictness
  preferred but not required.

## Follow-up (user, verbatim)

> You are going to update the grill files if necessary. I only wait on files
> stabilized then answer them. See also AGENTS.md on workspace and trajectory.

Handling: round 1 was rewritten in place as one stabilized file (numbering
unchanged, fact base folded in). Answers are expected in
`GRILL-R1-ANSWERS.md`.
