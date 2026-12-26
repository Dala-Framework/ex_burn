# Design

## Context

See `proposal.md` for motivation. Current deps allow Nx `>= 0.12.0 and < 2.0.0` but lock resolves to Nx 0.13.1. Serving already uses the `Nx.Serving` execute callback shape; Defn.Compiler implements Nx.Defn.Compiler callbacks and uses Nx.Defn.Expr/Tree/Composite internals. Nx 1.1.0 may require callback/signature or behavior adjustments.

## Goals / Non-Goals

**Goals:**
- Make Defn.Compiler and Serving pass tests on Nx 1.1.0.
- Add regression tests for the Nx 1.1.0-relevant code paths changed.
- Adjust Nx dependency constraint/lock only as needed.

**Non-Goals:**
- Broad backend feature expansion unrelated to Nx 1.1.0 compatibility.
- Rewriting serving/compiler architecture.

## Decisions

### 1. Verify against Nx 1.1.0 and fix by failing tests
**Decision:** Update Nx dependency/lock to Nx 1.1.0 (or allow resolving it), run targeted defn/serving tests and full `mix test`, then fix incompatibilities in Defn.Compiler/Serving.

**Rationale:** User-requested acceptance is tests passing on Nx 1.1.0.

**Alternatives considered:**
- *Only bump constraint without verification*: no proof. Rejected.

### 2. Allow minimum Nx bump if required
**Decision:** If Nx 1.1.0-compatible code requires APIs unavailable in older Nx, raise the minimum Nx version (documented as breaking dependency change). Prefer the narrowest constraint that supports Nx 1.1.0.

**Rationale:** User allowed dropping old Nx versions if needed.

**Alternatives considered:**
- *Keep all old versions with conditional code*: added complexity; only if trivial.

### 3. Focused compatibility tests
**Decision:** Add/adjust tests in defn compiler and serving suites for behaviors affected by Nx 1.1.0 (compilation/execution, serving run/batching path). Keep tests deterministic and local.

**Rationale:** Meets "add new test cases for new code".

## Risks / Trade-offs

- [Nx 1.1.0 changes Defn.Compiler internals] → Adapt compiler to new callbacks/structs; gate by version only when unavoidable.
- [Dependency bump breaks other Nx ecosystem deps] → Update lock consistently and run full test suite.
- [Dropping old Nx versions affects users] → Record as breaking dependency note in proposal/tasks.

## Migration Plan

1. Bump/update Nx dependency to include/target 1.1.0 and refresh lock.
2. Run defn/serving tests on Nx 1.1.0, fix compile/runtime incompatibilities.
3. Add/update tests for changed paths.
4. Run `mix format --check-formatted` and `mix test`.
5. Rollback by reverting dep/code changes.
