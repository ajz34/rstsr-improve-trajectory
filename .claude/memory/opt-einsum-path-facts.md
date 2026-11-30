---
name: opt-einsum-path-facts
description: opt-einsum-path 0.2.0 (the tblis dependency, workspace crate) facts for anyone writing an einsum executor on it - parser::parse_einsum_input is public (whitespace, ellipsis -> generated unicode labels with the broadcast dims first in an implicit output, implicit output = labels occurring exactly once sorted, output labels unique and in the inputs, operand/label counts checked; repeated labels inside an operand accepted = diagonal); contract_path returns ONE step for one or two operands (so a single-operand einsum reaches the executor as a one-operand step) and pairwise steps otherwise, each einsum_str "in1,in2->out" whose out drops the labels the step sums (cuTENSOR's contraction rule) and orders the kept labels by first appearance (last step = the user's output); extents checked only in contract_path (one extent per label, extent 1 broadcasts); PlanOptimizer impls for bool/&str/PathType/Auto/Greedy/Optimal/DP/BranchBound/RandomGreedy
metadata:
  type: reference
---

Read from `~/.cargo/registry/src/*/opt-einsum-path-0.2.0/src/{parser.rs,contract.rs,typing.rs}`
on 2026-11-29 for the CUDA einsum grill (`2026-11-27-cuda-einsum-cutensor/GRILL-R3-QUESTIONS.md`).

- `parser::parse_einsum_input(subscripts, &[Vec<usize>]) -> Result<(String, String, Vec<Vec<usize>>), String>`
  is the whole NumPy-style parser: whitespace stripped, at most one `->`, `...` replaced by generated
  symbols (52 letters first, then unicode from U+00C0; an operand with fewer `...` dims gets fewer
  symbols), implicit output = `find_output_str` (labels occurring exactly once, `BTreeSet` order)
  behind the ellipsis dims; an output label occurring twice or in no input is an error; the operand
  count and each operand's label count are checked. Repeated labels *inside* an operand are left
  alone (diagonal semantics).
- `contract::contract_path(subscripts, shapes, optimize, memory_limit) -> Result<(PathType, PathInfo), String>`:
  builds the size dict with broadcasting (extent 1 vs n allowed, anything else an error), then
  `num_ops <= 2` -> `path = [(0..num_ops)]`: **one step covering all operands**, so `ij,jk->ik` and
  the single-operand `ij->j` both arrive as a one-entry `contraction_list` with
  `einsum_str = "<all inputs>-><output>"`; the executor must classify that step (contract / reduce /
  permute / copy). For three or more operands the optimizer runs; each step's `einsum_str` is
  `"in1,in2->out"` with `out` = the labels of the two inputs that the final output or a later
  operand still needs (labels only these two have and the output drops are summed in that step =
  cuTENSOR's rule), ordered by first appearance in `in1 ++ in2`; the last step's `out` is the
  user's output subscript. `ContractionType { indices, idx_rm, einsum_str, remaining, do_blas }`.
- Step bookkeeping (verified against `contract_path` output 2026-11-29): `ContractionType.indices`
  are ASCENDING operand indices into the shrinking operand list, and the step's subscript terms
  are ALSO ascending (contract_path removes right-to-left then reverses `tmp_inputs` to normal
  order before building `einsum_str`) — an executor removes `indices` right-to-left, reverses, and
  pairs `terms[i]` with `taken[i]`. opt_einsum-path PANICS (`.unwrap()` in find_output_shape) when
  an output label occurs in no input for multi-operand cases; its parser rejects those outright
  anyway, so the NumPy-only broadcast-up form (`i->ij`) is unservable through it.
- `typing: SizeLimitType { None, MaxInput, Size(f64) }` with `From<bool /* true = MaxInput */>`,
  `From<f64>`, `From<Option<f64>>`; `PathOptimizer` is implemented for `bool`, `&str`,
  `OptimizeKind`, `PathType` (an explicit path), `Auto`, `AutoHq`, `Greedy`, `Optimal`,
  `DynamicProgramming`, `BranchBound`, `RandomGreedy`.
- Labels are `char`s: map them to cuTENSOR `i32` modes through the executor's own label table;
  the generated ellipsis symbols are ordinary chars there.
