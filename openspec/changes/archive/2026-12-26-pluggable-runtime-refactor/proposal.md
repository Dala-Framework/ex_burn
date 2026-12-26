# Proposal

## Why

ExBurn's core Elixir modules (`ExBurn.Backend`, `ExBurn.Defn.Compiler`, `ExBurn.Model`, `ExBurn.Training`) and the NIF bridge (`ExBurn.Nif` / `ExBurn.NifHelper` / `ExBurn.BurnBridge`) have grown into large, tightly coupled units with hard-wired operation dispatch and a fixed Burn/NIF runtime path. This makes new ops, runtimes, and model/training features expensive to add and hard to test in isolation. The refactor establishes clean module boundaries and a pluggable runtime/dispatch architecture while preserving the existing public API.

## What Changes

- Introduce a pluggable tensor runtime adapter boundary for tensor execution (creation, inspection, elementwise ops, reductions, linalg, shape ops, device/memory), with the current Burn NIF implementation as the default adapter.
- Refactor the NIF bridge so `ExBurn.Nif`/`ExBurn.NifHelper`/`ExBurn.BurnBridge` use the runtime adapter contract instead of ad-hoc direct coupling, and organize the native Rust NIF code into clear modules by responsibility.
- Modularize Nx backend operation dispatch (`ExBurn.Backend`) into cohesive, extensible operation modules/registries so new backend ops can be added without expanding a monolithic callback surface.
- Modularize defn compiler operation dispatch (`ExBurn.Defn.Compiler`) into cohesive, extensible dispatch units aligned with the backend/runtime operation model.
- Decompose large training/model orchestration code into focused modules (e.g. parameter/state handling, optimizer/loss/scheduler concerns, training loop steps) with explicit extension points for new optimizers/losses/schedulers/models.
- Preserve existing public functions/signatures and return-shape expectations for current users; add deprecation wrappers/adapters only where module moves are necessary.
- Improve testability by allowing runtime/dispatch components to be exercised independently (including mock/stub runtime adapters in tests).

## Capabilities

### New Capabilities
- `tensor-runtime`: Pluggable runtime adapter contract for tensor execution and device operations, with the Burn NIF runtime as the default implementation.
- `operation-dispatch`: Modular, extensible operation dispatch for the Nx backend and defn compiler covering the supported tensor operation surface.
- `public-api-compatibility`: Compatibility guarantees for existing public ExBurn APIs while internals are modularized.

### Modified Capabilities
<!-- None. No existing openspec/specs requirements change; this project has no established spec baseline yet. -->

## Impact

- Affected Elixir code: `lib/ex_burn.ex`, `lib/ex_burn/backend.ex`, `lib/ex_burn/defn_compiler.ex`, `lib/ex_burn/burn_bridge.ex`, `lib/ex_burn/nif.ex`, `lib/ex_burn/nif_helper.ex`, `lib/ex_burn/tensor.ex`, `lib/ex_burn/model.ex`, `lib/ex_burn/training.ex`, `lib/ex_burn/serving.ex`, `lib/ex_burn/serving/server.ex`, and new internal modules under `lib/ex_burn/`.
- Affected native code: `native/ex_burn_nif/src/lib.rs` (split into Rust modules; NIF function surface preserved).
- Affected tests: `test/` will be updated/extended to cover adapter boundaries, dispatch registration/coverage, and compatibility wrappers.
- APIs: existing public functions/signatures remain available; internal module layout changes may add deprecations but not required migration for current call sites.
- Dependencies/systems: no new external dependency expected; Rustler/Nx/Axon integration remains. Build and CI behavior should remain compatible.
