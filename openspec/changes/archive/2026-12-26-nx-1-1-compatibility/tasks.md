# Tasks

## 1. Nx dependency update

- [x] 1.1 Update `mix.exs`/lock to resolve Nx 1.1.0 (bumping minimum Nx version only if required) and verify `mix deps.get`/`mix compile` succeeds.

## 2. Defn compiler compatibility

- [x] 2.1 Fix `ExBurn.Defn.Compiler` incompatibilities with Nx 1.1.0 and add/update defn compiler tests for changed behavior, verifying targeted `mix test test/defn_compiler_test.exs` passes.
- [x] 2.2 Run broader defn compiler test files touched by Nx 1.1.0 behavior and verify they pass.

## 3. Serving compatibility

- [x] 3.1 Fix `ExBurn.Serving`/`ExBurn.Serving.Server` incompatibilities with Nx 1.1.0 and add/update serving tests for changed behavior, verifying targeted serving tests pass.

## 4. Verification

- [x] 4.1 Run `mix format --check-formatted` and `mix test` on Nx 1.1.0 and verify all tests pass (or report any pre-existing unrelated failures).
