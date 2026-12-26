# Design

## Context

See `proposal.md` for motivation and the delta specs in `specs/` for required behavior.

Current state (relevant): runtime execution is centralized in `ExBurn.Runtime`/`ExBurn.Runtime.BurnNif`, but error normalization is inconsistent across `ExBurn.Nif` (raises), `ExBurn.NifHelper` (`{:ok|:error}`), `ExBurn.BurnBridge` (raises), and dispatch sites in `ExBurn.Backend`/`ExBurn.Defn.Compiler`. Some paths preserve only string messages and lose operation/input context. Hot paths in backend/defn still use Nx conversion/fallbacks (`to_nx`/`from_binary`/binary re-materialization and generic Nx round trips) for cases that could stay on the ExBurn runtime path.

Constraints:
- Keep public APIs/signatures/return shapes stable.
- Scope includes NIF/runtime bridge, backend/defn compiler, and benchmark coverage.
- No new external dependencies.

## Goals / Non-Goals

**Goals:**
- Make runtime/dispatch/NIF failures consistently surface as `ExBurn.Error` with operation identity and actionable context.
- Improve NIF failure messages with operation and safe argument context.
- Reduce avoidable host round trips in backend/defn hot paths while preserving results.
- Provide a repeatable benchmark for representative backend/defn hot paths.

**Non-Goals:**
- New tensor ops, dtype support expansion, or training algorithm changes.
- Breaking public API/return contract changes.
- A guaranteed numeric performance SLA (no target provided).

## Decisions

### 1. Single error normalization boundary
**Decision:** Normalize failures to `ExBurn.Error` at runtime/dispatch boundaries (`ExBurn.Runtime.execute/3`, backend/defn dispatch handlers, BurnBridge/NifHelper wrappers) with fields:
- `op`: failing operation
- `reason`: underlying error/message (string or structured term)
- `details`: safe context map (e.g. shapes, dtype, runtime/adapter, argument arity) when available

`NifHelper` will continue returning `{:ok, result} | {:error, reason}` for API compatibility, but the reason will be derived from normalized `ExBurn.Error` (preserving message/context) rather than ad-hoc strings. Raising APIs (`BurnBridge`, backend/defn internal raises) will raise `ExBurn.Error`.

**Rationale:** Keeps external contracts stable while making errors consistent and diagnosable.

**Alternatives considered:**
- *Change all APIs to return `%ExBurn.Error{}` structs directly*: clearer but breaks compatibility. Rejected.
- *Only improve strings in Rust*: misses Elixir dispatch/runtime context. Rejected.

### 2. NIF boundary context wrapping
**Decision:** Keep `ExBurn.Nif` as Rustler binding surface but wrap NIF calls to attach op/context on failure (operation name, arg shape/dtype metadata where cheap/safe). Rust NIF functions/modules will produce clearer panic/error messages for invalid shapes/dtypes/unsupported cases; Elixir wrapper converts raised NIF errors into normalized `ExBurn.Error` with the underlying NIF message preserved.

No tensor contents/binaries are included in error details.

**Rationale:** Satisfies "better NIF failure messages/context" without changing NIF signatures.

**Alternatives considered:**
- *Return `{ok,err}` tuples from every Rust NIF*: invasive ABI/signature churn. Rejected.
- *Log-only context*: not available to callers/tests. Rejected.

### 3. Hot-path direct execution (fewer round trips)
**Decision:** Prefer direct ExBurn runtime/backend paths when operands are already `ExBurn.Backend` tensors and the op is supported:
- Backend: avoid `to_nx`/`from_nx` fallback for supported binary/unary/reduction/shape ops when direct NIF/runtime handling is possible; keep Nx fallback only for unsupported/complex cases.
- Defn compiler: reduce unnecessary wrapping/materialization by passing through backend refs, avoiding redundant conversions in `eval_apply`/`execute_op` argument normalization, and reusing backend callback results directly.
- Shared helper(s) will centralize "backend ref" extraction/wrapping to avoid repeated shape/type conversions.

All optimizations must preserve existing results.

**Rationale:** Targets backend/defn hot paths with minimal risk by removing conversions on already-supported paths.

**Alternatives considered:**
- *Rewrite compiler/backend fully*: high regression risk. Rejected.
- *Only Rust-side optimization*: misses Elixir-side round trips called out by request. Rejected.

### 4. Benchmark coverage
**Decision:** Add/update a focused benchmark under `bench/` (runnable with `mix run`) covering representative backend/defn hot paths (elementwise/binary + small defn/compile execution path) and report baseline/after timings. The task will record the command and output summary; no fixed SLA.

**Rationale:** Meets "benchmark" success criteria with repeatable evidence.

**Alternatives considered:**
- *Only micro-tests*: no performance evidence. Rejected.

## Risks / Trade-offs

- [More context increases error payload size] → Include only small metadata (op/shapes/dtype/arity), never tensor data.
- [Hot-path refactor changes semantics] → Keep fallback for unsupported cases; add/keep targeted backend+defn tests and compare outputs.
- [NIF message format changes break brittle tests] → Update tests to assert structured error/op/context presence, not exact full strings where unnecessary.
- [Cross-layer wrapping double-wraps errors] → `ExBurn.Error` normalization keeps existing `%ExBurn.Error{}` and only fills missing op/details.

## Migration Plan

1. Add/adjust error normalization helpers and apply to runtime/NifHelper/BurnBridge.
2. Improve backend/defn dispatch unsupported-op and failure wrapping to consistent `ExBurn.Error`.
3. Add NIF boundary context wrapping and Rust-side clearer failure messages for touched paths.
4. Optimize backend/defn hot-path conversion points (supported direct paths first).
5. Add/update benchmark script and run targeted tests/benchmark command.
6. Run format/tests; record benchmark command/results.

Rollback: revert the change set (no data migration, public API preserved).

## Open Questions

- Benchmark command/script name can be finalized during implementation as long as it is under `bench/` and exercises backend/defn hot paths (recorded in tasks).
