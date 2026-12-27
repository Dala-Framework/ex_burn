# Tasks

## 1. CubeCL bridge runtime API

- [x] 1.1 Add `ExBurn.CubeclBridge.runtime_info/0` and `select_runtime/1` delegating to ExCubecl (with a clear error when ExCubecl is not loaded), and update `init/2` to select the requested backend/runtime before returning `{:ok, context}`; verify with unit tests that cover success, unsupported runtime, and ExCubecl-unavailable paths.
- [x] 1.2 Update `ExBurn.CubeclBridge.available?/0` and `cuda_available?/0` to use ExCubecl runtime responsiveness semantics (option B, no hardware probing), and surface active runtime/backend in device capabilities/summary outputs; verify with updated CubeCL bridge tests asserting runtime-responsive availability and runtime fields.
- [x] 1.3 Update CubeCL bridge moduledoc/typespecs to document runtime selection/info and the breaking availability semantics; verify docs reflect the new API and option B meaning.

## 2. Top-level ExBurn runtime convenience

- [x] 2.1 Add `ExBurn.runtime_info/0` and `ExBurn.select_runtime/1` convenience wrappers in `ExBurn` delegating to `ExBurn.CubeclBridge`; verify with ExUnit tests that top-level results match bridge behavior (including error passthrough).
- [x] 2.2 Update ExBurn moduledoc/README/guides references that describe CubeCL availability/runtime usage to mention runtime selection/info and the clarified availability semantics; verify the documented examples/signatures match the implemented API.

## 3. Verification

- [x] 3.1 Run targeted tests for CubeCL bridge/ExBurn API (`test/cubecl_bridge_test.exs`, `test/bridge_coverage_test.exs`, `test/cuda_test.exs`, and any updated ExBurn edge-case tests) and confirm they pass.
- [x] 3.2 Run `mix test` (and project lint checks if required by CI) to confirm no regressions from the API/semantics change.

## Workflow follow-up

- When the user asks to implement, start the openspec-apply-change workflow for `update-ex-cubecl-runtime-api`.
- Archive the change after implementation and review requirements are satisfied.
