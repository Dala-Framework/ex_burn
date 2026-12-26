# Design

## Context

<!-- Current state and constraints that shape the approach. See proposal.md for motivation - don't restate it -->

See `proposal.md` (Why/What Changes). Current coverage (from `mix test --cover`) is 87.70% total (1651/1884 lines), below the 88% threshold configured in `mix.exs`. The lowest modules by coverage are `ExBurn.Runtime` (17/29), `ExBurn.Backend.Dispatch` (8/13), `ExBurn.Model.Persistence` (32/50), `ExBurn.Defn.Compiler` (119/175), `ExBurn.CubeclBridge` (97/130), `ExBurn.BurnBridge` (112/133), and `ExBurn.NifHelper` (52/61). `mix.exs` already documents structurally unreachable lines (Defn.Compiler nx 0.12-compat dispatch clauses, CubeclBridge OS/hardware probing branches, and NIF-failure raise branches in Backend/BurnBridge/NifHelper) and ignores `ExBurn.Nif`.

The change is test/config-only: no runtime behavior or public API changes.

## Goals / Non-Goals

**Goals:**
- Raise `test_coverage.summary.threshold` to 90 and make `mix test --cover` pass at >=90%.
- Add deterministic tests that cover real, reachable branches in low-coverage modules.
- Keep coverage rationale in `mix.exs` accurate for the new threshold.

**Non-Goals:**
- No NIF fault injection, native crash simulation, or OS-specific hardware mocking to chase unreachable/error-only branches.
- No changes to public APIs, runtime behavior, or dependency versions.
- No attempt to maximize coverage beyond what is needed/practical for a stable 90% threshold.

## Decisions

### 1) Reach 90% with high-yield deterministic module tests
- **Decision:** Target modules with reachable uncovered lines and low test complexity first: `ExBurn.Runtime`, `ExBurn.Backend.Dispatch`, `ExBurn.Model.Persistence`, plus small 1-2 miss modules (`ExBurn.Training.Schedule`, `ExBurn.Dataset`, `ExBurn.Training.Optimizer`, `ExBurn.Tensor`, `ExBurn.Training.ReduceLROnPlateauCallback`) as needed. Use `ExBurn.NifHelper`/`ExBurn.BurnBridge` only for branches that can be exercised without native failure injection.
- **Rationale:** Reaching 90% requires ~+45 covered lines overall. The identified easy clusters alone provide enough headroom (Runtime 12, Backend.Dispatch 5, Model.Persistence 18, plus several 1-2 line modules) while keeping tests stable.
- **Alternatives considered:**
  - *Push Defn.Compiler/CubeclBridge/BurnBridge to high coverage*: rejected for this change because many misses are structural/compatibility or environment-dependent branches and would create brittle tests.
  - *Lower/keep threshold and only add a few tests*: rejected; user requested raising threshold to 90%.

### 2) Test Runtime via a fake runtime module
- **Decision:** Cover `ExBurn.Runtime` error/edge branches with a small test-only runtime module (or inline defmodule in test) that returns `{:error, reason}`, `{:error, %ExBurn.Error{}}`, invalid responses, or raises. Exercise `resolve/1` map/fallback clauses, `execute/3` error normalization/rescue paths, `execute!/3` raise path, and `supports?/2`.
- **Rationale:** These branches are currently missed but are pure Elixir control flow and deterministic.
- **Alternative:** Mocking/global runtime config hacks without a fake module; less clear and risks leaking config.

### 3) Cover Persistence type/format branches with real temp-file round trips
- **Decision:** Extend persistence tests to cover export/import format validation (`:json`/unsupported format), non-tensor JSON encoding fallback, and `nx_type_to_string`/`parse_nx_type` mappings by using tensors/values that hit uncovered clauses.
- **Rationale:** Missed lines are straightforward data-shape branches; temp-file tests are deterministic and align with existing test style.
- **Alternative:** Refactor persistence to expose private helpers; unnecessary behavior-neutral churn.

### 4) Update threshold with an explicit rationale
- **Decision:** Set `summary: [threshold: 90]` and revise the comment to state the new baseline and remaining structural exclusions (NIF load stubs ignored; NIF-failure/OS-hardware/compat branches still not fully coverable).
- **Rationale:** Keeps the guardrail strict but honest about why 100% is not the target.
- **Alternative:** Raise threshold without comment update; leaves stale rationale.

## Risks / Trade-offs

- [Coverage gains are offset by future code additions] → Keep a small buffer above 90% by covering a few extra easy misses (not just the bare minimum).
- [Some "easy" misses may be less reachable than expected in CI/runtime] → Prefer pure-Elixir branches and verify with `mix test --cover` before finalizing.
- [Tests become coupled to internal error details] → Assert on stable fields/reasons (error struct type/op/reason category) rather than incidental message formatting where possible.
- [Threshold increase can fail if NIF/native environment behaves differently] → Avoid environment-dependent branches; keep existing `ExBurn.Nif` ignore.
