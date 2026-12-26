# Proposal

## Why

`mix test --cover` currently reports **87.70%** total coverage (1651/1884 relevant lines), which fails the configured **88%** threshold in `mix.exs`. The project needs a small, focused coverage lift and a higher threshold (90%) so coverage guardrails stay meaningful without claiming coverage for structurally unreachable NIF/OS failure branches.

## What Changes

- Raise the `test_coverage` summary threshold in `mix.exs` from `88` to `90`.
- Add targeted tests to cover practical uncovered branches in low-coverage modules, prioritizing high-yield, deterministic cases (no hardware/NIF fault injection).
- Update the coverage-threshold rationale comment in `mix.exs` to reflect the new 90% target and the remaining structural exclusions.
- Keep `ExBurn.Nif` ignored in coverage (Rustler load-bearing stubs).

## Capabilities

### New Capabilities

<!-- None. This change does not introduce new spec-level runtime behavior. -->

### Modified Capabilities

<!-- None. No existing spec-level requirements change; this is a test/coverage guardrail change. -->

## Impact

- **Tests**: `test/runtime_test.exs` (or a focused runtime coverage test), `test/backend_dispatch_test.exs`, `test/model_*`/persistence-focused tests, and small additions for low-miss modules such as `ExBurn.Dataset`, `ExBurn.Training.Schedule`, `ExBurn.Training.Optimizer`, `ExBurn.Tensor`, and callback modules as needed to reach >=90%.
- **Config**: `mix.exs` `test_coverage.summary.threshold` and its rationale comment.
- **Code under test (no intended behavior change)**: primarily `ExBurn.Runtime`, `ExBurn.Backend.Dispatch`, `ExBurn.Model.Persistence`, with possible small test-only touchpoints around `ExBurn.Training`, `ExBurn.Backend`, `ExBurn.BurnBridge`/`ExBurn.NifHelper` only where practical and deterministic.
- **APIs/dependencies**: no public API or dependency changes.
