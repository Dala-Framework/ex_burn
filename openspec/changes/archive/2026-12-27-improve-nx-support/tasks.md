# Tasks

## 1. Backend interop (transfer and batching)

- [x] 1.1 Add/extend backend tests for cross-backend `backend_copy`/`backend_transfer` (ExBurn <-> `Nx.BinaryBackend`) preserving shape/type/values, and verify the new tests fail before implementation.
- [x] 1.2 Implement binary-boundary cross-backend copy/transfer in `ExBurn.Backend` (including transfer-into-ExBurn from binary-compatible backends) and verify the transfer tests pass.
- [x] 1.3 Add/extend backend tests for `to_batched/3` covering even splits and a final partial batch, and verify they fail before implementation.
- [x] 1.4 Implement `to_batched/3` in `ExBurn.Backend` with deterministic batch ordering and verify the batching tests pass.
- [x] 1.5 Document any ExBurn interop capability boundaries touched by this group (e.g. pointer callbacks remain unsupported) in relevant API docs/comments and verify `mix docs` or module doc references remain consistent.

## 2. Nx.Serving integration

- [x] 2.1 Add/extend serving tests for `ExBurn.Serving.build/2`/`run/2` covering batched inference on ExBurn-backed models and existing API compatibility; verify new tests fail before implementation.
- [x] 2.2 Update `ExBurn.Serving`/`ExBurn.Serving.Server` to support the serving flows required by the specs (including batch/result handling needed for real Nx.Serving pipelines) while keeping existing signatures callable, and verify serving tests pass.
- [x] 2.3 Add a regression test for the Nx 1.1 serving path touched by this change and verify `mix test test/ex_burn/serving_test.exs` (or the affected serving test file) passes.

## 3. Nx.LinAlg support and boundaries

- [x] 3.1 Identify representative Nx ~> 1.1 LinAlg operations feasible with current ExBurn capabilities (at least one norm/matmul-adjacent path) and add tests that run them through ExBurn; verify the new tests fail or expose the current gap.
- [x] 3.2 Implement/adjust backend and defn-compiler op coverage needed for the selected feasible Nx.LinAlg operations, using existing dispatch/handler patterns, and verify the new LinAlg support tests pass.
- [x] 3.3 Add tests confirming unsupported Nx.LinAlg decomposition/solver operations fail with explicit `ExBurn.Error` capability boundaries, and verify those tests pass.
- [x] 3.4 Update Nx support documentation (README/guides as appropriate) to list supported LinAlg/interop behavior and explicit non-goals, and verify examples/commands referenced in the docs are accurate.

## 4. Verification

- [x] 4.1 Run targeted tests for changed backend/defn compiler/serving/LinAlg areas and verify they pass.
- [x] 4.2 Run `mix lint` (or project-standard lint command for touched files) and verify no new lint/format issues are introduced by the change.
