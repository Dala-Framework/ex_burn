# Proposal

## Why

When `ex_burn` is compiled as a dependency in an app that does not include the optional `ex_cubecl` or `axon` packages, the compiler emits undefined-module warnings from `ExBurn.BurnBridge` (ExCubecl calls) and `ExBurn.Model` (Axon/Axon.ModelState struct and function references). These warnings break clean builds in consuming projects (including cases that treat warnings as errors) even though the optional integrations are intentionally unused.

## What Changes

- Suppress optional-dependency compile warnings in `ExBurn.BurnBridge` for `ExCubecl` references, following the existing `ExBurn.CubeclBridge` pattern.
- Make `ExBurn.BurnBridge` ExCubecl-backed buffer helpers fail with a clear runtime error when ExCubecl is unavailable (consistent with the existing bridge pattern), rather than calling an undefined module.
- Suppress optional-dependency compile warnings in `ExBurn.Model` for `Axon` and `Axon.ModelState` references so Axon-optional compilation is warning-free.
- Add/adjust tests only as needed to cover the BurnBridge unavailable-ExCubecl guard behavior; no public API signature changes.

## Capabilities

### New Capabilities

- (none)

### Modified Capabilities

- (none - `skip_specs: true`; no spec-level behavior/requirement changes. This is a compile-time hygiene fix for optional dependency integration.)

## Impact

- Affected code: `lib/ex_burn/burn_bridge.ex`, `lib/ex_burn/model.ex` (and possibly small test coverage for the BurnBridge guard path).
- APIs: no public function signature changes; BurnBridge buffer helpers will return/raise a clearer "ExCubecl is not available" error when the optional dependency is missing instead of an undefined-module failure.
- Dependencies: no dependency changes (`axon` and `ex_cubecl` remain optional in `mix.exs`).
- Systems/build: removes the reported compiler warnings when compiling `ex_burn` in downstream apps that omit optional deps.
