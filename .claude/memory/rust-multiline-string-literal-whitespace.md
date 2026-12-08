---
name: rust-multiline-string-literal-whitespace
description: rustfmt may replace a `\n` escape in a long string literal with a real line break plus indentation; Rust strips the whitespace after an unescaped line break, so the string value is unchanged
metadata:
  type: reference
---

Seen in the B0 generated loader (2026-12-06): the template's
`format!("Failed to load `{candidate}`: {e}\n")` came out of `rustfmt`
(`use_small_heuristics = "Max"`, 100 columns) as a literal that spans two
source lines — `{e`, newline, 20 spaces, `"`. Rust ignores the line break's
following whitespace for unescaped breaks in string literals, so the value
still ends in exactly one `\n` (verified with `cat -A` on the panic output:
`…directory$`, next line starts at column 0).

Do not "fix" such a literal by hand (regeneration restores it) and do not
report it as a text change; compare the printed message, not the source.
A `\` at the end of the line is the other multi-line form (continuation
escape, drops the break entirely).
