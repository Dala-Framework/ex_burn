# Proposal

## Why

ExBurn's runtime/dispatch errors are only partially normalized today: some failures lose operation context or surface inconsistent reason shapes across the NIF bridge, runtime adapter, backend, and defn compiler. At the same time, backend/defn hot paths still pay avoidable host round-trip costs (tensor binary conversions and Nx fallbacks), which limits throughput for common execution paths.

## What Changes

- Standardize runtime and dispatch failure handling so NIF/runtime/backend/defn failures surface consistent `ExBurn.Error` contracts with operation identity and actionable context (including NIF failure details where available).
- Improve NIF boundary error messages to include operation and input/context details without changing successful return values or public function signatures.
- Reduce avoidable tensor host round trips in backend/defn hot paths by preferring direct runtime/NIF operations and minimizing unnecessary `Nx` conversion/re-materialization on supported paths.
- Add/adjust benchmark coverage for representative backend/defn hot paths so before/after performance can be compared (assumption: use existing `bench/` scripts or add a focused benchmark script runnable via `mix run`; no fixed numeric SLA provided).
- Preserve existing public APIs/signatures/return shapes; no **BREAKING** API changes.

## Capabilities

### New Capabilities
<!-- None. This change strengthens existing runtime/dispatch behavior and optimizes internal hot paths without introducing a new standalone capability. -->

### Modified Capabilities
- `tensor-runtime`: Strengthen runtime/NIF failure behavior so errors carry consistent `ExBurn.Error` operation/context information and clearer NIF failure messages.
- `operation-dispatch`: Strengthen backend/defn unsupported-operation and dispatch failure behavior so errors are consistently structured and include operation context.

## Impact

- Affected Elixir code: `lib/ex_burn/error.ex`, `lib/ex_burn/runtime.ex`, `lib/ex_burn/runtime/burn_nif.ex`, `lib/ex_burn/nif.ex`, `lib/ex_burn/nif_helper.ex`, `lib/ex_burn/burn_bridge.ex`, `lib/ex_burn/backend.ex`, `lib/ex_burn/backend/dispatch.ex`, `lib/ex_burn/defn_compiler.ex`, `lib/ex_burn/defn_compiler/dispatch.ex`, and related tests.
- Affected native code: `native/ex_burn_nif/src/*.rs` for clearer error context/panic-to-error mapping where safe.
- Affected benchmarks: `bench/` scripts (add/update focused backend/defn hot-path benchmark).
- APIs: public APIs remain compatible; error messages/details may become more specific.
- Dependencies/systems: no new external dependencies expected.
