# Tasks

## 1. BurnBridge optional ExCubecl guard

- [x] 1.1 In `lib/ex_burn/burn_bridge.ex`, add the optional-ExCubecl compile guard (`@compile {:no_warn_undefined, ExCubecl}`) and a `Code.ensure_loaded?(ExCubecl)` availability check following `lib/ex_burn/cubecl_bridge.ex`; update `buffer/3`, `buffer!/3`, `read_buffer/1`, `buffer_shape/1`, and `buffer_size/1` to raise a clear `ExBurn.Error` when ExCubecl is unavailable, otherwise delegate unchanged. Verify by confirming the module has no direct unguarded ExCubecl call path and by running `mix test test/burn_bridge_test.exs`.

## 2. Model optional Axon warning suppression

- [x] 2.1 In `lib/ex_burn/model.ex`, add module-level warning suppression for the optional Axon modules (`Axon`, `Axon.ModelState`) so the reported struct/function undefined-module warnings are not emitted when Axon is not present. Verify by confirming the module compiles with the guard in place and by running `mix test test/model_test.exs`.

## 3. Regression verification

- [x] 3.1 Run `mix compile --force --warnings-as-errors` and confirm it exits cleanly (no warnings, including the previously reported ExCubecl/Axon undefined-module warnings). Verify by the command exit code/output showing successful compilation.
- [x] 3.2 Run `mix test test/burn_bridge_test.exs test/model_test.exs` (or the closest existing targeted tests if names differ) and confirm they pass. Verify by passing test output.
