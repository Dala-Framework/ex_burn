# Proposal

## Why

ExBurn supports core Nx 1.1 defn and serving workflows, but several Nx backend callbacks and integration paths still raise "not implemented/not supported" or only work for ExBurn-owned tensors. This limits real `Nx.Serving` pipelines and `Nx.LinAlg`-based workloads from using ExBurn as a drop-in Nx backend/compiler.

## What Changes

- Add cross-backend tensor interop in `ExBurn.Backend`, including `backend_copy`/`backend_transfer` to and from `Nx.BinaryBackend` (and binary-compatible Nx backends) so tensors can move in and out of ExBurn.
- Implement `to_batched/3` in `ExBurn.Backend` so batched Nx/Serving workflows can split ExBurn-backed tensors.
- Broaden `ExBurn.Defn.Compiler` and `ExBurn.Backend` operation coverage for Nx operations needed by serving and LinAlg-oriented workloads, prioritizing ops that map to existing ExBurn NIF/runtime capabilities.
- Improve `ExBurn.Serving` integration for practical inference use (batch/result handling and streaming-friendly execution paths) while keeping the existing `build/2` and `run/2` API callable.
- Add `Nx.LinAlg` support for feasible operations by ensuring ExBurn backend/compiler handles the Nx ops they lower to; where a LinAlg operation cannot be implemented with current NIF/runtime capabilities, return a clear `ExBurn.Error` capability boundary (no silent wrong results).
- Add/extend tests for cross-backend transfer, batching, serving, and LinAlg behavior.

**Assumptions (user delegated scope judgment):**
- Nx.LinAlg scope is "feasible with current runtime": prioritize `Nx.LinAlg` functions that decompose to already-supported tensor ops (e.g. norm/dot-adjacent paths) and verify selected representative functions. Matrix-decomposition/solver operations that require missing NIF kernels (`triangular_solve`, `lu`, `qr`, `svd`, `cholesky`, `eigh`, `solve`) are out of scope for native implementation in this change; they must fail with explicit unsupported-operation errors unless a safe binary fallback is implemented.
- No new Rust/CubeCL kernels except small wiring needed to expose an already-existing runtime capability.
- No `from_pointer`/`to_pointer`, FFT, sorting, window ops, indexed write/scatter ops, or sharding support in this change.

## Capabilities

### New Capabilities
- `nx-backend-interop`: Cross-backend tensor transfer/copy and batch splitting behavior for ExBurn tensors in Nx and Serving workflows.
- `nx-linalg-support`: Predictable support and capability boundaries for Nx.LinAlg operations executed through ExBurn.

### Modified Capabilities
- None.

## Impact

- Affected code: `lib/ex_burn/backend.ex`, `lib/ex_burn/defn_compiler.ex`, `lib/ex_burn/serving.ex`, `lib/ex_burn/serving/server.ex`, related NIF/helper modules only if needed for existing-capability wiring.
- Affected APIs: Nx.Backend callbacks (`backend_copy`, `backend_transfer`, `to_batched`) and ExBurn.Serving behavior; existing public API remains callable.
- Dependencies/systems: Nx ~> 1.1 / Nx.Serving behavior, ExUnit tests, no new external dependency expected.
