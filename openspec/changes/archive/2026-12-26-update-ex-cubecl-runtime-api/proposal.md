# Proposal

## Why

ExBurn depends on `ex_cubecl` (now updated to 0.9.0), which added a runtime selection/info API and changed runtime semantics (CPU fallback is the default runtime; `ExCubecl.available?/0` reports NIF/runtime responsiveness). ExBurn's `CubeclBridge` still exposes only the pre-0.8.0 surface and cannot select or report runtimes, so the codebase cannot use the new feature and its availability semantics are ambiguous relative to ExCubecl 0.9.0.

## What Changes

- Add ExCubecl runtime support to `ExBurn.CubeclBridge`: expose `runtime_info/0` and `select_runtime/1` (delegating to `ExCubecl.runtime_info/0` / `ExCubecl.select_runtime/1`).
- Make `ExBurn.CubeclBridge.init/2` actually select the requested backend/runtime (mapping supported backend atoms to ExCubecl runtime selectors) instead of ignoring the backend argument; return a clear error for unsupported/unknown runtimes or selection failures.
- Surface active runtime/backend information through CubeCL bridge device/capability/summary outputs (so callers can observe the runtime selected by ExCubecl).
- **BREAKING (behavior):** Align `ExBurn.CubeclBridge.available?/0` and `ExBurn.CubeclBridge.cuda_available?/0` with ExCubecl 0.9.0 runtime-responsive semantics (NIF/runtime usable), as chosen for this change (option B). `ExBurn.cuda_available?/0` follows the same semantics because it delegates to `CubeclBridge`.
- Add top-level convenience wrappers `ExBurn.runtime_info/0` and `ExBurn.select_runtime/1` (assumption: convenience wrappers are wanted; signatures delegate to `CubeclBridge`).
- Update tests/docs/guides to cover the new runtime API and the clarified availability semantics.

## Capabilities

### New Capabilities
- `cubecl-runtime`: Select and inspect the active ExCubecl runtime/backend through ExBurn, and report CubeCL runtime availability consistently with ExCubecl 0.9.0.

### Modified Capabilities
- None.

## Impact

- Affected code: `lib/ex_burn/cubecl_bridge.ex`, `lib/ex_burn.ex` (convenience wrappers), possibly small doc touch in `lib/ex_burn/burn_bridge.ex`/guides/README where CubeCL availability semantics are described.
- Affected tests: `test/cubecl_bridge_test.exs`, `test/bridge_coverage_test.exs`, `test/cuda_test.exs`, `test/ex_burn_edge_case_test.exs`, and any tests asserting previous GPU-only availability meaning.
- Dependencies: `ex_cubecl` 0.9.0 API (`runtime_info/0`, `select_runtime/1`, runtime-aware `device_info/0`, CPU-fallback default). No dependency version bump required (lock already at 0.9.0; mix.exs range already allows 0.9.x).
- External API: new functions added; existing `available?/0` / `cuda_available?/0` / `init/2` signatures remain callable but `available?/cuda_available?` semantics change (documented as breaking behavior) and `init/2` gains real backend selection behavior.
