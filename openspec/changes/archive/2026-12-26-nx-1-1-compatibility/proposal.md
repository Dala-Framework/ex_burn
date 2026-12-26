# Proposal

## Why

ExBurn currently depends on Nx `>= 0.12.0 and < 2.0.0` and is locked/tested against Nx 0.13.x. Users targeting Nx 1.1.0 need Defn.Compiler and Serving integration to work without API mismatches, and the project needs test coverage that proves Nx 1.1.0 compatibility.

## What Changes

- Verify and fix `ExBurn.Defn.Compiler` compatibility with Nx 1.1.0 (compiler callbacks, defn expression handling, and any Nx API changes affecting compilation/execution).
- Verify and fix `ExBurn.Serving` / `ExBurn.Serving.Server` compatibility with Nx 1.1.0 serving behavior.
- Update Nx dependency constraints/lock strategy as needed for Nx 1.1.0 (may **BREAKING**-drop older Nx versions if required by Nx 1.1.0 support).
- Add/update tests covering Nx 1.1.0-relevant Defn.Compiler and Serving behavior (new cases for newly supported/changed code paths).
- Run `mix test` as the acceptance check (with Nx 1.1.0).

## Capabilities

### New Capabilities
- `nx-compatibility`: ExBurn's Nx-facing compiler and serving integrations work with supported Nx versions including Nx 1.1.0.

### Modified Capabilities
<!-- None. -->

## Impact

- Affected code: `lib/ex_burn/defn_compiler.ex`, `lib/ex_burn/defn_compiler/dispatch.ex`, `lib/ex_burn/serving.ex`, `lib/ex_burn/serving/server.ex`, and any minimal supporting backend/runtime hooks required by Nx 1.1.0.
- Affected deps/config: `mix.exs`, `mix.lock` (Nx version selection).
- Affected tests: `test/defn_compiler_*`, `test/serving_*`, plus new Nx 1.1.0 compatibility/regression tests.
- APIs: public ExBurn APIs remain stable; dependency minimum Nx version may be raised if required.
