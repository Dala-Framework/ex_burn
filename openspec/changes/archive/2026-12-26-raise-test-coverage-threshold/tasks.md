# Tasks

## 1. Runtime and dispatch coverage

- [x] 1.1 Add runtime coverage tests for `ExBurn.Runtime.resolve/1` (map/fallback clauses), `execute/3` error normalization (`%ExBurn.Error{}`, plain reason, invalid runtime response, raised exception), `execute!/3` error raising, and `supports?/2` using a test-only fake runtime module; verify `mix test test/runtime_test.exs` passes.
- [x] 1.2 Add `ExBurn.Backend.Dispatch` tests that call the accessor/registry functions (`binary_nif_ops/0`, `unary_nif_ops/0`, `nx_binary_ops/0`, `nx_unary_ops/0`, `special_ops/0`, and `supported_ops/0`/`handler_for/1` as needed) to cover missed dispatch lines; verify `mix test test/backend_dispatch_test.exs` passes.

## 2. Persistence and small-miss module coverage

- [x] 2.1 Add persistence tests covering missed `ExBurn.Model.Persistence` branches (export/import format paths, unsupported format errors, JSON non-tensor value fallback, and uncovered `nx_type_to_string`/`parse_nx_type` mappings) with temp-file round trips; verify the chosen persistence test file (e.g. `mix test test/model_coverage_test.exs`) passes.
- [x] 2.2 Add deterministic tests for remaining easy uncovered lines in small-miss modules (`ExBurn.Training.Schedule` catch-all clause, `ExBurn.Dataset` missed branches, `ExBurn.Training.Optimizer` missed branch, `ExBurn.Tensor` missed branch, and `ExBurn.Training.ReduceLROnPlateauCallback` missed branches) in existing relevant test files; verify the targeted test files pass.

## 3. Threshold update and coverage verification

- [x] 3.1 Update `mix.exs` `test_coverage.summary.threshold` to `90` and refresh the threshold rationale comment to reflect the new baseline while keeping existing structural exclusions documented; verify `mix.exs` contains `threshold: 90` and the updated rationale.
- [x] 3.2 Run the full coverage suite and confirm the new threshold passes; verify `mix test --cover` exits 0 and reports total coverage >= 90.00%.
