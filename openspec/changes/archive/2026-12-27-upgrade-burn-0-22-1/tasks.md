# Tasks

## 1. Burn 0.22.1 dependency and native migration

- [x] 1.1 Bump native Burn crates (`burn`, `burn-cubecl`, `burn-autodiff`, `burn-tensor`, `burn-ndarray`) to `0.22.1` in `native/ex_burn_nif/Cargo.toml` and refresh `Cargo.lock`; verify `cargo check` succeeds for the default NIF build.
- [x] 1.2 Migrate `native/ex_burn_nif/src` to Burn 0.22.1 tensor/device/backend APIs (remove 0.21 backend-generic assumptions, keep Autodiff/runtime behavior) while preserving existing NIF function names/signatures; verify existing Rust/Elixir NIF tests compile and pass for unchanged operations.
- [x] 1.3 Update native/runtime docs and version notes for Burn 0.22.1 (README/guides/native comments as needed); verify docs mention 0.22.1 and build instructions remain accurate.

## 2. Extended tensor/activation/loss ops (scope A)

- [x] 2.1 Add native NIF implementations and Elixir wrappers for selected Burn 0.22.x math/activation ops (`hypot`, `mish`, `silu`/`swish`, `log_sigmoid`, `hard_tanh`, `rrelu`, `threshold` as supported); verify unit tests cover success cases and invalid-parameter errors for each exposed op.
- [x] 2.2 Add selected Burn 0.22.x loss/distance ops to the NIF/Elixir loss APIs (per design-confirmed list) with ExBurn-style error handling; verify tests cover representative success and incompatible-input error cases.
- [x] 2.3 Document the new ops in API docs/guides; verify documented examples/signatures match the implemented Elixir API.

## 3. Parameter groups and multi-optimizer training (scope C)

- [x] 3.1 Extend training configuration/model state to represent parameter groups and per-group optimizer settings; verify tests cover valid grouping and validation errors for unknown/invalid groups.
- [x] 3.2 Implement multi-optimizer training-step coordination (disjoint group updates, clear mapping validation) in the training loop; verify tests show each optimizer updates only its assigned group and overlapping/incomplete mappings fail clearly.
- [x] 3.3 Document parameter-group/multi-optimizer usage in training docs; verify a documented example runs in tests or as a runnable snippet.

## 4. LoRA / QLoRA adapters (scope B)

- [x] 4.1 Add LoRA adapter configuration/application for supported layers/parameters (rank/alpha/scaling/dropout as designed) with base weights frozen by default; verify tests cover config validation, adapter parameter creation, and base-parameter freeze behavior.
- [x] 4.2 Integrate LoRA adapter parameters into training/optimizer updates (including parameter-group compatibility); verify training tests show adapter params change while frozen base params remain unchanged.
- [x] 4.3 Add QLoRA enablement for supported quantized paths and explicit unsupported-capability errors elsewhere; verify tests cover supported-path behavior (or mocked capability gate) and unsupported-backend/layer errors.
- [x] 4.4 Document LoRA/QLoRA API and supported matrix/limitations; verify docs match implemented behavior and error cases.

## 5. Graph capture (scope D)

- [x] 5.1 Add graph-capture start/end/replay API surface with runtime capability detection for the Burn 0.22.1 stack; verify tests cover supported capture/replay flow or a capability-gated stub path as implemented.
- [x] 5.2 Implement/route unsupported graph-capture paths to clear unsupported-capability errors without runtime-state corruption; verify tests cover unsupported runtime/backend and incompatible replay inputs.
- [x] 5.3 Document graph-capture support/limitations and backend matrix; verify docs align with runtime capability checks.

## 6. Integration verification

- [x] 6.1 Run targeted native/Elixir tests for migrated runtime, new ops, training groups, LoRA/QLoRA, and graph capture; verify all targeted suites pass.
- [x] 6.2 Run `mix test` (and project lint/format checks required by CI) and fix regressions from this change; verify the full suite passes.

## Workflow follow-up

- When the user asks to implement, start the openspec-apply-change workflow for `upgrade-burn-0-22-1`.
- Archive the change after implementation and review requirements are satisfied.
