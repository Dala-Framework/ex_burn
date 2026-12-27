# Design

## Context

ExBurn exposes `ExBurn.Backend` (`Nx.Backend`) and `ExBurn.Defn.Compiler` (`Nx.Defn.Compiler`) on top of a Rust NIF runtime that stores f32 tensor data. Current gaps are visible in code: `backend_copy`/`backend_transfer` only handle ExBurn tensors, `to_batched/3` is unimplemented, pointer callbacks are unsupported, and several backend callbacks raise `ExBurn.Error` "not implemented". `ExBurn.Serving` provides basic `Nx.Serving.new`/`run` wrapping but has limited ergonomics. Nx.LinAlg functions may lower to existing Nx ops or to unsupported callbacks.

See `proposal.md` for motivation and `specs/` for behavior contracts.

Constraints:
- Nx dependency is `~> 1.1`; no new external deps expected.
- Runtime tensor storage is f32/binary-oriented; no new Rust/CubeCL kernels are assumed for this change.
- Existing public API must remain callable (project has `public-api-compatibility` spec).

## Goals / Non-Goals

**Goals:**
- Make ExBurn tensors interoperable with binary-compatible Nx backends for copy/transfer and batched workflows.
- Support representative Nx.LinAlg workflows that decompose to existing ExBurn capabilities.
- Improve ExBurn.Serving ergonomics without breaking existing `build/2`/`run/2`.
- Keep unsupported operations explicit via `ExBurn.Error`.

**Non-Goals:**
- Native pointer interop (`from_pointer`/`to_pointer`).
- New NIF kernels for matrix decompositions/solvers, FFT, sort, window ops, or indexed write ops.
- Sharding/distributed Nx support.
- Full Nx.LinAlg parity; unsupported decompositions/solvers remain explicit capability boundaries.

## Decisions

### 1. Binary-boundary cross-backend transfer
**Decision:** Implement cross-backend `backend_copy`/`backend_transfer` through the existing tensor binary representation (`to_binary`/`from_binary`/Nx backend transfer primitives) rather than device-pointer sharing.

**Rationale:** ExBurn already has reliable binary import/export and stores f32 data. This gives correct interop with `Nx.BinaryBackend` and other binary-compatible backends without new native code.

**Alternatives considered:**
- Pointer-based zero-copy transfer: rejected (no stable pointer support in backend and out of scope).
- Supporting only `Nx.BinaryBackend` special cases: rejected as too narrow; binary boundary can be generic while still tested against BinaryBackend.

### 2. `to_batched` via leading-axis slicing
**Decision:** Implement `to_batched/3` by splitting the leading axis into ordered batch tensors, including a final partial batch when needed.

**Rationale:** Nx.Serving and batch workflows need deterministic batch enumeration. Existing slice/shape operations are sufficient.

**Alternatives considered:**
- Leaving `to_batched` unimplemented and relying on users to pre-batch: rejected because it blocks normal Nx serving/batching interop.

### 3. Nx.LinAlg as "supported when lowered to supported ops" + explicit boundaries
**Decision:** Treat Nx.LinAlg support as feasible-operation coverage: ensure backend/defn compiler paths used by representative LinAlg functions (norm/matmul-adjacent) work on ExBurn; keep decomposition/solver APIs that need missing kernels as explicit `ExBurn.Error` boundaries.

**Rationale:** Current NIF surface has no solver/decomposition kernels. Implementing them natively would require Rust/CubeCL work and new numerical validation. Explicit boundaries avoid silent wrong results.

**Alternatives considered:**
- Full native LinAlg kernels: rejected (out of scope/risky).
- Implicit BinaryBackend fallback inside every unsupported callback: rejected as hidden behavior that can surprise performance/device expectations; may be reconsidered as an explicit opt-in in a follow-up.

### 4. Serving improvements stay API-compatible
**Decision:** Keep `ExBurn.Serving.build/2`, `run/2`, and struct fields compatible; improve internal batching/result handling and add tests for real serving flows. Any new option is additive.

**Rationale:** `public-api-compatibility` requires existing signatures to remain callable.

**Alternatives considered:**
- Reworking Serving into a new API: rejected due to migration cost and compatibility risk.

### 5. Compiler/backend op coverage expands through existing dispatch rules
**Decision:** Add missing op handlers only where they map to existing runtime capabilities and register them in the existing dispatch structure, keeping unsupported ops structured.

**Rationale:** Matches `operation-dispatch` spec and keeps coverage explicit.

## Risks / Trade-offs

- [Binary transfer copies data] → Acceptable for interop boundary; document as copy/transfer semantics and avoid pointer promises.
- [LinAlg scope may be narrower than users expect] → Cover representative supported cases in tests and return explicit `ExBurn.Error` for unsupported decompositions/solvers.
- [to_batched on large tensors may copy/slice repeatedly] → Use existing slice primitives; optimize only if profiling shows a problem.
- [Nx 1.1 callback shape differences] → Add regression tests for the touched serving/defn/backend paths.

## Migration Plan

1. Add/adjust backend callbacks and compiler handlers with tests first for new behavior.
2. Run targeted tests (`mix test` for affected files) then broader suite/lint as project practice requires.
3. Rollback is code revert; no data/schema migration.

## Open Questions

- Which specific Nx.LinAlg functions beyond norms/matmul-adjacent paths should be considered "representative" for CI in this repo's supported Nx version? (Implementation should pick from functions available in Nx ~> 1.1 and record them in tests.)
