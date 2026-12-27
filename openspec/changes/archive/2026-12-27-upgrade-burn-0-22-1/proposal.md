# Proposal

## Why

ExBurn's native NIF is pinned to Burn 0.21.0, while Burn 0.22.0/0.22.1 introduces major runtime/API changes and new ML capabilities (new tensor/NN ops, LoRA/QLoRA, parameter groups/multi-optimizer, graph capture). Upgrading now keeps ExBurn compatible with the current Burn ecosystem and unlocks the requested feature set.

## What Changes

- **BREAKING (native dependency/runtime):** Upgrade native Burn crates from `=0.21.0` to `0.22.1` (`burn`, `burn-cubecl`, `burn-autodiff`, `burn-tensor`, `burn-ndarray`) and adapt Rust NIF code to Burn 0.22 API changes (backend-generic tensor/device model changes, renamed/moved APIs as applicable).
- Preserve existing ExBurn tensor/NIF behavior and public Elixir APIs while adapting internals to Burn 0.22.1.
- Add new tensor math/activation/loss operations supported by Burn 0.22.x that fit ExBurn's existing NIF + Elixir API pattern (scope A; exact op list finalized in design, default candidates: `hypot`, `mish`, `silu`/`swish`, `log_sigmoid`, `hard_tanh`/`hardtanh`, `rrelu`, `threshold`, plus selected loss/module ops such as cosine/pairwise distance or margin losses where feasible).
- Add LoRA/QLoRA adapter support (scope B): ability to define/apply/train LoRA (and QLoRA where Burn supports it on selected backends) for supported model layers through ExBurn APIs.
- Add parameter-group and multi-optimizer training support (scope C): configure optimizer settings per parameter group and run training with multiple optimizers/param groups.
- Add graph capture/runtime feature support (scope D): expose Burn graph-capture capable execution path where supported by the active backend/runtime, with clear fallback/error behavior when unsupported.
- Update docs/tests/guides for the new Burn version and new capabilities.

## Capabilities

### New Capabilities
- `burn-native-runtime`: Native ExBurn runtime compiles and runs against Burn 0.22.1 with compatible tensor/device behavior for existing operations.
- `extended-tensor-ops`: ExBurn exposes selected Burn 0.22.x tensor/activation/loss operations through NIF and Elixir APIs.
- `lora-adapters`: ExBurn supports LoRA/QLoRA adapter configuration, application, and training for supported layers.
- `training-parameter-groups`: Training supports parameter groups and multi-optimizer configuration.
- `graph-capture`: ExBurn exposes graph-capture execution where supported, with defined unsupported-backend behavior.

### Modified Capabilities
- None. (Existing tensor/runtime/public API behavior remains compatible; Burn 0.22.1 adaptation is implementation-level.)

## Impact

- Affected code: `native/ex_burn_nif/Cargo.toml`, `native/ex_burn_nif/src/*.rs` (tensor/backend/device API migration), `lib/ex_burn/nif.ex`, `lib/ex_burn/nif_helper.ex`, `lib/ex_burn/runtime/*`, `lib/ex_burn/backend.ex`/op dispatch, `lib/ex_burn/training*.ex`, `lib/ex_burn/model*.ex`, `lib/ex_burn/nn*` (as needed for new ops/adapters), tests and guides.
- Dependencies: Rust Burn crates to 0.22.1; possible lockfile/Cargo.lock updates; no Elixir dependency changes expected.
- APIs: existing APIs preserved; new APIs added for extended ops, LoRA/QLoRA, parameter groups/multi-optimizer, and graph capture.
- Risk/assumptions: Burn 0.22 backend-generic removal is a wide internal refactor; some requested features (LoRA/QLoRA, graph capture) may be backend-specific or require phased delivery. Design will define exact supported feature matrix and unsupported-case behavior.
