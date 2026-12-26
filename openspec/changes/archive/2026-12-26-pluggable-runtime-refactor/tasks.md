# Tasks

## 1. Runtime adapter foundation

- [x] 1.1 Define the `ExBurn.Runtime` behaviour (adapter contract) and runtime resolver (explicit option/app config/default) and verify unit tests confirm default resolves to `ExBurn.Runtime.BurnNif` and an injected adapter is selected.
- [x] 1.2 Implement `ExBurn.Runtime.BurnNif` delegating current tensor creation/inspection/arithmetic/reduction/linalg/shape/device/resource operations to the existing NIF layer and verify adapter-focused tests pass for representative operations and structured error propagation.
- [x] 1.3 Add a test mock/stub runtime adapter and verify tests demonstrate ExBurn can execute a supported operation through a non-default adapter without changing caller-facing API.

## 2. NIF bridge and compatibility facades

- [x] 2.1 Refactor `ExBurn.NifHelper` to route through the runtime adapter boundary while preserving `{:ok, result} | {:error, reason}` behavior and verify existing NifHelper-related tests pass.
- [x] 2.2 Refactor `ExBurn.BurnBridge` to use runtime/facade boundaries for tensor and device operations while preserving public function signatures/returns and verify existing BurnBridge tests pass.
- [x] 2.3 Keep `ExBurn.Nif` as the stable Rustler binding surface (or add wrappers where needed), add `@deprecated` annotations/docs for any moved public entry points, and verify compatibility tests confirm old entry points delegate to new implementations.

## 3. Backend operation dispatch modularization

- [x] 3.1 Introduce backend dispatch registry/handler modules grouped by operation category (creation/conversion, elementwise, reduction, linalg, shape/indexing, type/device) and verify unit tests assert supported ops resolve to handlers.
- [x] 3.2 Migrate `ExBurn.Backend` callbacks to use modular dispatch handlers/runtime context instead of monolithic inline logic and verify existing backend tests pass unchanged.
- [x] 3.3 Add backend dispatch coverage/error tests for an unsupported operation and at least one representative op per category, and verify failures include operation context.

## 4. Defn compiler dispatch modularization

- [x] 4.1 Introduce defn compiler dispatch registry/handler modules for supported expression ops/categories aligned with backend/runtime operation coverage and verify unit tests assert supported ops resolve to handlers.
- [x] 4.2 Refactor `ExBurn.Defn.Compiler` to evaluate expressions through modular dispatch units while preserving compiler behavior and verify existing defn compiler tests pass.
- [x] 4.3 Add defn dispatch tests for unsupported-op errors and representative covered expression ops, and verify error messages identify the operation.

## 5. Model and training decomposition

- [x] 5.1 Extract focused internal modules for model responsibilities (parameter/state handling, compilation/predict preparation, loss/metric helpers, serialization/persistence) while keeping `ExBurn.Model` public functions/signatures as delegates and verify existing model tests pass.
- [x] 5.2 Extract focused internal modules for training responsibilities (step/loop orchestration, optimizer updates, scheduler/callback handling, evaluation/batching helpers) while keeping `ExBurn.Training` public functions/signatures as delegates and verify existing training tests pass.
- [x] 5.3 Add/adjust tests for extracted extension points (optimizer/loss/scheduler/callback boundaries) and document any new internal module layout in developer-facing docs/comments where needed, verifying tests pass and docs reference the preserved public entry points.

## 6. Native NIF modularization

- [x] 6.1 Split `native/ex_burn_nif/src/lib.rs` into Rust modules by concern (creation/conversion, elementwise, reductions, linalg, shape ops, device/memory) while keeping NIF function names/signatures exported from `lib.rs`, and verify `cargo check`/`mix compile` succeeds for the NIF crate.
- [x] 6.2 Add or update Rust-side unit tests/module organization checks where practical and verify `cargo test` (or crate test target used by the project) passes for the refactored native modules.
- [x] 6.3 Verify Elixir NIF smoke/bridge tests still pass against the refactored native exports (including existing NIF/runtime tests) with no public NIF signature changes.

## 7. Integration and compatibility verification

- [x] 7.1 Run targeted compatibility tests proving preserved public APIs (`ExBurn`, `ExBurn.BurnBridge`, `ExBurn.Backend`, `ExBurn.Defn.Compiler`, `ExBurn.Model`, `ExBurn.Training`, `ExBurn.Serving` entry points) still work and verify all pass.
- [x] 7.2 Run project quality checks (`mix test`, and `mix lint`/`mix format --check-formatted` as configured) and verify they pass or report only pre-existing unrelated issues.
